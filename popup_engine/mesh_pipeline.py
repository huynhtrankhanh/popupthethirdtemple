"""Uniform 2D-to-3D Slice Finalizer & Double-Sided OBJ Mesh Pipeline (Card-Agnostic).

Shared by ALL cards in `cards/<card_id>/artwork.py`:
  - Nearest-neighbor full-bleed color dilation (zero white halos in print or 3D)
  - Raised corbel buttress mirror-cloning (zero white gaps on stepped corbel ears)
  - Exact polygon silhouette & archway hole clipping
  - Crisp double-sided UV-mapped 3D OBJ mesh generation for slices & base/cover sheets
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from scipy import ndimage

from popup_engine.schema import CardPaths, EnvelopeSpec, SliceSpec

PX_PER_MM = 12  # ~305 DPI crisp architectural resolution


def load_serif_font(size_px: int, bold: bool = False, italic: bool = False):
    if bold and italic:
        cands = ["/usr/share/fonts/truetype/dejavu/DejaVuSerif-BoldItalic.ttf"]
    elif bold:
        cands = ["/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"]
    elif italic:
        cands = ["/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf"]
    else:
        cands = ["/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"]
    for p in cands:
        if os.path.exists(p):
            return ImageFont.truetype(p, size_px)
    return ImageFont.load_default()


def draw_centered_text(draw: ImageDraw.ImageDraw, cx: float, y: float, text: str, font, fill):
    bb = draw.textbbox((0, 0), text, font=font)
    draw.text((cx - 0.5 * (bb[2] - bb[0]), y), text, font=font, fill=fill)


def dilate_colors(rgb: np.ndarray, valid_mask: np.ndarray, max_dist: int = 36) -> np.ndarray:
    """Nearest-neighbor color bleed outward from painted pixels so zero white edge halo ever shows."""
    out = rgb.copy()
    if valid_mask.all() or not valid_mask.any():
        return out
    dist, idx = ndimage.distance_transform_edt(~valid_mask, return_indices=True)
    filled = rgb[idx[0], idx[1]]
    mask = (~valid_mask) & (dist <= max_dist)
    out[mask] = filled[mask]
    return out


def build_slice_mask(W: int, H: int, sl: SliceSpec) -> np.ndarray:
    img = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(img)
    s_min = sl.s_min_mm
    full_w = sl.full_width_mm

    def to_px(poly):
        return [(((s - s_min) / full_w) * (W - 1), (1.0 - z / sl.max_height_mm) * (H - 1)) for (s, z) in poly]

    draw.polygon(to_px(sl.outer_polygon_sz()), fill=255)
    for h in sl.holes:
        draw.polygon(to_px(h.polygon()), fill=0)
    return np.array(img) > 127


def add_corbel_ear(canvas: np.ndarray, sl: SliceSpec, px_per_mm: int = PX_PER_MM) -> np.ndarray:
    """Extend canvas leftward by corbel_ext_mm using mirror-cloned edge masonry texture (zero white gap!)."""
    if sl.corbel_ext_mm <= 1e-6:
        return canvas
    corb_px = int(round(sl.corbel_ext_mm * px_per_mm))
    H, W, _ = canvas.shape
    out = np.full((H, W + corb_px, 3), 255, dtype=np.uint8)
    out[:, corb_px:, :] = canvas
    strip = canvas[:, :corb_px, :][:, ::-1, :]
    out[:, :corb_px, :] = np.clip(strip.astype(np.float32) * 0.94, 0, 255).astype(np.uint8)
    return out


def build_double_sided_slice_mesh(obj_path: str, sl: SliceSpec, cut_mask: np.ndarray, paper_thick_mm: float = 0.35):
    """Build crisp double-sided UV-mapped 3D OBJ mesh in local slice coordinates (meters):
      Local X in [-corbel_ext_mm, +length_mm] (so X = 0.0 is ALWAYS the exact s = 0 grid axis!)
      Local Y in [-t/2, +t/2]                 (cardstock thickness)
      Local Z in [0, max_height_mm]           (vertical upward along v_up!)
    """
    H_img, W_img = cut_mask.shape
    nx = max(56, int(round(sl.full_width_mm / 1.25)))
    nz = max(20, int(round(sl.max_height_mm / 1.25)))

    occ = np.zeros((nz, nx), dtype=bool)
    for iz in range(nz):
        py = min(H_img - 1, max(0, int(round((1.0 - (iz + 0.5) / nz) * (H_img - 1)))))
        for ix in range(nx):
            px_i = min(W_img - 1, max(0, int(round(((ix + 0.5) / nx) * (W_img - 1)))))
            occ[iz, ix] = bool(cut_mask[py, px_i])

    s_min_m = sl.s_min_mm / 1000.0
    fw_m = sl.full_width_mm / 1000.0
    h_m = sl.max_height_mm / 1000.0
    ht = (paper_thick_mm / 1000.0) * 0.5

    f_vid, b_vid = {}, {}
    verts, uvs, faces = [], [], []

    def get_v(is_front: bool, ix: int, iz: int) -> int:
        tbl = f_vid if is_front else b_vid
        k = (ix, iz)
        if k not in tbl:
            x = s_min_m + (ix / nx) * fw_m
            z = (iz / nz) * h_m
            y = +ht if is_front else -ht
            u = ix / nx
            v = iz / nz
            verts.append((x, y, z))
            uvs.append((u, v))
            tbl[k] = len(verts)
        return tbl[k]

    for iz in range(nz):
        for ix in range(nx):
            if not occ[iz, ix]:
                continue
            f00 = get_v(True, ix, iz);         f10 = get_v(True, ix + 1, iz)
            f11 = get_v(True, ix + 1, iz + 1); f01 = get_v(True, ix, iz + 1)
            b00 = get_v(False, ix, iz);        b10 = get_v(False, ix + 1, iz)
            b11 = get_v(False, ix + 1, iz + 1); b01 = get_v(False, ix, iz + 1)
            faces.append((f00, f01, f11)); faces.append((f00, f11, f10))
            faces.append((b00, b10, b11)); faces.append((b00, b11, b01))
            if ix == 0 or not occ[iz, ix - 1]:
                faces.append((b00, b01, f01)); faces.append((b00, f01, f00))
            if ix == nx - 1 or not occ[iz, ix + 1]:
                faces.append((f10, f11, b11)); faces.append((f10, b11, b10))
            if iz == 0 or not occ[iz - 1, ix]:
                faces.append((b00, f00, f10)); faces.append((b00, f10, b10))
            if iz == nz - 1 or not occ[iz + 1, ix]:
                faces.append((f01, b01, b11)); faces.append((f01, b11, f11))

    with open(obj_path, "w") as f:
        for x, y, z in verts:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for u, v in uvs:
            f.write(f"vt {u:.5f} {v:.5f}\n")
        for a, b, c in faces:
            f.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
    return len(verts), len(faces)


def finalize_slice_outputs(
    sl: SliceSpec,
    canvas: np.ndarray,
    paths: CardPaths,
    paper_thick_mm: float = 0.35,
    px_per_mm: int = PX_PER_MM,
    color_boost: float = 1.10,
    contrast_boost: float = 1.05,
):
    """Uniformly extend raised corbel ear, clip to exact polygon, bleed colors, and export RGBA + MuJoCo RGB + OBJ."""
    paths.ensure_dirs()
    canvas_ext = add_corbel_ear(canvas, sl, px_per_mm=px_per_mm)
    H_e, W_e, _ = canvas_ext.shape
    cut_mask = build_slice_mask(W_e, H_e, sl)
    painted = ((canvas_ext[:, :, 0] < 238) | (canvas_ext[:, :, 1] < 238) | (canvas_ext[:, :, 2] < 238)) & cut_mask
    bled = dilate_colors(canvas_ext, painted, max_dist=32)

    im_rgb = Image.fromarray(bled)
    if abs(color_boost - 1.0) > 1e-3:
        im_rgb = ImageEnhance.Color(im_rgb).enhance(color_boost)
    if abs(contrast_boost - 1.0) > 1e-3:
        im_rgb = ImageEnhance.Contrast(im_rgb).enhance(contrast_boost)
    final_rgb = np.array(im_rgb)

    rgba = np.zeros((H_e, W_e, 4), dtype=np.uint8)
    rgba[:, :, :3] = final_rgb
    rgba[:, :, 3] = np.where(cut_mask, 255, 0).astype(np.uint8)
    Image.fromarray(rgba, mode="RGBA").save(os.path.join(paths.processed_dir, f"cutout_{sl.code}.png"))

    mj_rgb = dilate_colors(final_rgb, painted, max_dist=80)
    Image.fromarray(mj_rgb, mode="RGB").save(os.path.join(paths.processed_dir, f"mj_{sl.code}.png"))

    obj_path = os.path.join(paths.meshes_dir, f"slice_{sl.code}.obj")
    nv, nf = build_double_sided_slice_mesh(obj_path, sl, cut_mask, paper_thick_mm=paper_thick_mm)
    print(f"  [{paths.card_id}] {sl.code:16s}: art=({W_e}x{H_e}), mesh=({nv}v, {nf}f)")


def write_box_quad_obj(
    obj_path: str,
    x0_mm: float, x1_mm: float,
    y0_mm: float, y1_mm: float,
    z0_mm: float, z1_mm: float,
    flip_u: bool = False, flip_v: bool = False,
):
    x0, x1 = x0_mm / 1000.0, x1_mm / 1000.0
    y0, y1 = y0_mm / 1000.0, y1_mm / 1000.0
    z0, z1 = z0_mm / 1000.0, z1_mm / 1000.0
    verts = [
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
    ]
    u0, u1 = (1.0, 0.0) if flip_u else (0.0, 1.0)
    v_top, v_bot = (0.0, 1.0) if flip_v else (1.0, 0.0)
    uvs = [
        (u0, v_top), (u1, v_top), (u1, v_bot), (u0, v_bot),
        (u0, v_top), (u1, v_top), (u1, v_bot), (u0, v_bot),
    ]
    faces = [
        (4, 3, 2), (4, 2, 1),
        (5, 6, 7), (5, 7, 8),
        (4, 8, 7), (4, 7, 3),
        (3, 7, 6), (3, 6, 2),
        (2, 6, 5), (2, 5, 1),
        (1, 5, 8), (1, 8, 4),
    ]
    with open(obj_path, "w") as f:
        for x, y, z in verts:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for u, v in uvs:
            f.write(f"vt {u:.5f} {v:.5f}\n")
        for a, b, c in faces:
            f.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")


def save_spread_and_cover_outputs(
    spread_img: Image.Image,
    front_cover_img: Image.Image,
    back_cover_img: Image.Image,
    paths: CardPaths,
    env: EnvelopeSpec,
):
    """Uniformly split & orient landscape spread + portrait covers and emit the 4 base/cover OBJ meshes."""
    paths.ensure_dirs()
    W, H = spread_img.size
    half_W = W // 2

    spread_img.save(os.path.join(paths.processed_dir, "tex_spread_full.png"))
    spread_mj = spread_img.rotate(180)
    sp_L = spread_mj.crop((0, 0, half_W, H))
    sp_R = spread_mj.crop((half_W, 0, W, H))
    sp_L.save(os.path.join(paths.processed_dir, "tex_spread_L.png"))
    sp_R.save(os.path.join(paths.processed_dir, "tex_spread_R.png"))
    sp_L.save(os.path.join(paths.processed_dir, "mj_spread_L.png"))
    sp_R.save(os.path.join(paths.processed_dir, "mj_spread_R.png"))

    front_cover_img.save(os.path.join(paths.processed_dir, "tex_front_cover.png"))
    front_cover_img.save(os.path.join(paths.processed_dir, "mj_front_cover.png"))
    back_cover_img.save(os.path.join(paths.processed_dir, "tex_back_cover.png"))
    back_cover_img.save(os.path.join(paths.processed_dir, "mj_back_cover.png"))

    t = env.paper_thickness_mm
    write_box_quad_obj(os.path.join(paths.meshes_dir, "base_page_L.obj"),
                       -env.half_w_mm, 0.0, -env.half_h_mm, env.half_h_mm, -t, 0.0, flip_u=False, flip_v=True)
    write_box_quad_obj(os.path.join(paths.meshes_dir, "base_page_R.obj"),
                       0.0, env.half_w_mm, -env.half_h_mm, env.half_h_mm, -t, 0.0, flip_u=False, flip_v=True)
    write_box_quad_obj(os.path.join(paths.meshes_dir, "base_cover_L.obj"),
                       -env.half_w_mm, 0.0, -env.half_h_mm, env.half_h_mm, -2.2 * t, -1.1 * t, flip_u=False, flip_v=False)
    write_box_quad_obj(os.path.join(paths.meshes_dir, "base_cover_R.obj"),
                       0.0, env.half_w_mm, -env.half_h_mm, env.half_h_mm, -2.2 * t, -1.1 * t, flip_u=True, flip_v=False)
    print(f"  [{paths.card_id}] Spread, covers & 4 base/cover OBJ meshes saved.")
