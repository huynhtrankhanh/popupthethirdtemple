"""Museum-Grade Asset Preparation & 3D Mesh Generation for the 180° Orthogonal Sliceform Third Temple.

Generates:
  - Illuminated ISO A4 Landscape (297 x 210 mm) Temple Mount Courtyard Spread (Psalm 122:1 NRSVue)
    and Royal-Sapphire & Burnished-Gold Portrait A5 (148.5 x 210 mm) Front & Back Covers.
  - All 5 U-Slices (Front-to-Back Architectural Elevations, 104 mm wide) with tight sculpted silhouettes,
    piecemeal refinements (seamless plinths, shaded alcoves, deep lapis parapet recess), and 1.8 mm
    full-bleed color dilation (ZERO white halos in 3D or print!).
  - All 4 V-Slices (Perpendicular Side Colonnade & Sanctuary Profile Elevations, 78 mm deep) crafted in
    the exact matching sunlit Jerusalem limestone, warm cedar, bronze, & royal lapis-lazuli palette!
  - Double-sided UV-mapped 3D OBJ meshes for all 9 interlocking slices & base/cover panels.
"""

import math
import os
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from scipy import ndimage

from card_spec import (
    A4_W, A4_H, HALF_W, HALF_H, PAPER_THICK,
    U_SLICES, V_SLICES, ALL_SLICES,
    ASSETS_RAW, ASSETS_PROC, ASSETS_MESH,
    PSALM_REF, PSALM_LINE_1, PSALM_LINE_2,
    SliceSpec,
)

os.makedirs(ASSETS_PROC, exist_ok=True)
os.makedirs(ASSETS_MESH, exist_ok=True)

PX_PER_MM = 12  # ~305 DPI crisp architectural quality


def load_font(size_px: int, bold: bool = False, italic: bool = False):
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


def _dilate_colors(rgb: np.ndarray, valid_mask: np.ndarray, max_dist: int = 36) -> np.ndarray:
    """Nearest-neighbor color bleed outward from painted pixels so zero white edge halo ever shows."""
    out = rgb.copy()
    if valid_mask.all() or not valid_mask.any():
        return out
    dist, idx = ndimage.distance_transform_edt(~valid_mask, return_indices=True)
    filled = rgb[idx[0], idx[1]]
    mask = (~valid_mask) & (dist <= max_dist)
    out[mask] = filled[mask]
    return out


def _build_slice_mask(W: int, H: int, sl: SliceSpec) -> np.ndarray:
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


def _add_corbel_stone_ear(canvas: np.ndarray, sl: SliceSpec) -> np.ndarray:
    """Extend canvas leftward by corbel_ext_mm using mirror-cloned stone pier texture (zero white gap!)."""
    if sl.corbel_ext_mm <= 1e-6:
        return canvas
    corb_px = int(round(sl.corbel_ext_mm * PX_PER_MM))
    H, W, _ = canvas.shape
    out = np.full((H, W + corb_px, 3), 255, dtype=np.uint8)
    out[:, corb_px:, :] = canvas
    # Mirror-clone the adjacent leftmost limestone masonry pier strip onto the raised corbel buttress ear!
    strip = canvas[:, :corb_px, :][:, ::-1, :]
    # Subtle warm architectural stone shadow bevel (94% brightness) to distinguish stepped corbel buttress
    out[:, :corb_px, :] = np.clip(strip.astype(np.float32) * 0.94, 0, 255).astype(np.uint8)
    return out


def prepare_u_slice_artwork(sl: SliceSpec):
    """Piecemeal refine, color-bleed, and tightly clip one U-slice front architectural elevation."""
    W = int(round(sl.length_mm * PX_PER_MM))
    H = int(round(sl.max_height_mm * PX_PER_MM))

    raw = Image.open(os.path.join(ASSETS_RAW, sl.art_file)).convert("RGB")
    arr = np.array(raw)
    fg = (arr < 242).any(axis=2)
    ys, xs = np.where(fg)
    crop = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    plinth_px = int(round(sl.plinth_add_mm * PX_PER_MM))
    art_H_px = H - plinth_px
    art_resized = np.array(Image.fromarray(crop).resize((W, art_H_px), Image.Resampling.LANCZOS))

    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    canvas[:art_H_px, :, :] = art_resized

    if plinth_px > 0:
        strip_h = max(6, int(round(2.0 * PX_PER_MM)))
        base_band = art_resized[art_H_px - strip_h:art_H_px, :, :]
        nw = (base_band < 238).any(axis=2)
        stone_rgb = np.median(base_band[nw], axis=0) if nw.any() else np.array([228, 198, 140])
        stone_hi = np.clip(stone_rgb * 1.06, 0, 255)
        stone_lo = np.clip(stone_rgb * 0.80, 0, 255)
        stone_line = np.clip(stone_rgb * 0.46, 0, 255)
        y_b0 = max(0, art_H_px - int(round(1.4 * PX_PER_MM)))
        for y in range(y_b0, H):
            t = (y - y_b0) / max(1, H - 1 - y_b0)
            row_col = stone_hi * (1.0 - 0.16 * t) + stone_lo * (0.16 * t)
            if y in (y_b0, y_b0 + 1, art_H_px + plinth_px // 2, H - 2, H - 1):
                row_col = stone_line
            if y < art_H_px:
                wg = (canvas[y, :, :].mean(axis=1) > 240)
                canvas[y, wg, :] = row_col.astype(np.uint8)
            else:
                canvas[y, :, :] = row_col.astype(np.uint8)
        bw = int(round(6.0 * PX_PER_MM))
        for bx in range(bw // 2, W, bw):
            canvas[art_H_px:art_H_px + plinth_px // 2, bx:bx + 1, :] = (stone_line * 1.15).astype(np.uint8)
        for bx in range(bw, W, bw):
            canvas[art_H_px + plinth_px // 2:H - 1, bx:bx + 1, :] = (stone_line * 1.15).astype(np.uint8)

    # Piecemeal visual polish for zero harsh white spaces inside cutouts
    if sl.code == "U2_porch":
        # Fill the two outer colonnade niches (which stay solid for structural strength around V4!) with warm shadowed temple alcove
        for s0_mm, s1_mm in [(6.0, 20.0), (84.0, 98.0)]:
            px0, px1 = int(s0_mm * PX_PER_MM), int(s1_mm * PX_PER_MM)
            py0, py1 = int((1.0 - 36.5 / sl.max_height_mm) * H), int((1.0 - 4.5 / sl.max_height_mm) * H)
            roi = canvas[py0:py1, px0:px1, :]
            is_w = (roi[:, :, 0] > 235) & (roi[:, :, 1] > 235) & (roi[:, :, 2] > 235)
            if is_w.any():
                rh, rw = is_w.shape
                yy, xx = np.mgrid[0:rh, 0:rw]
                ty = yy / max(1, rh - 1)
                tx = np.abs(xx / max(1, rw - 1) - 0.5) * 2.0
                roi[is_w, 0] = np.clip(92 + 54 * ty - 24 * tx, 50, 158)[is_w].astype(np.uint8)
                roi[is_w, 1] = np.clip(74 + 44 * ty - 20 * tx, 40, 132)[is_w].astype(np.uint8)
                roi[is_w, 2] = np.clip(62 + 30 * ty - 12 * tx, 38, 108)[is_w].astype(np.uint8)
                canvas[py0:py1, px0:px1, :] = roi

    elif sl.code == "U3_altar":
        # Warm shaded alcoves behind outer bronze lavers + warm golden halo behind altar flame & horns
        for sc_mm in (11.5, 92.5):
            px0 = max(0, int((sc_mm - 7.5) * PX_PER_MM))
            px1 = min(W, int((sc_mm + 7.5) * PX_PER_MM))
            py0, py1 = int((1.0 - 25.5 / sl.max_height_mm) * H), int((1.0 - 4.5 / sl.max_height_mm) * H)
            roi = canvas[py0:py1, px0:px1, :]
            is_w = (roi[:, :, 0] > 235) & (roi[:, :, 1] > 235) & (roi[:, :, 2] > 235)
            if is_w.any():
                rh, rw = is_w.shape
                yy, xx = np.mgrid[0:rh, 0:rw]
                ty = yy / max(1, rh - 1)
                roi[is_w, 0] = np.clip(98 + 52 * ty, 58, 160)[is_w].astype(np.uint8)
                roi[is_w, 1] = np.clip(78 + 42 * ty, 45, 132)[is_w].astype(np.uint8)
                roi[is_w, 2] = np.clip(64 + 28 * ty, 40, 106)[is_w].astype(np.uint8)
                canvas[py0:py1, px0:px1, :] = roi
        px0, px1 = int(38.0 * PX_PER_MM), int(66.0 * PX_PER_MM)
        py0, py1 = 0, int((1.0 - 28.0 / sl.max_height_mm) * H)
        roi = canvas[py0:py1, px0:px1, :]
        is_w = (roi[:, :, 0] > 238) & (roi[:, :, 1] > 238) & (roi[:, :, 2] > 238)
        if is_w.any():
            roi[is_w, 0], roi[is_w, 1], roi[is_w, 2] = 234, 194, 122
            canvas[py0:py1, px0:px1, :] = roi

    elif sl.code == "U4_east_gate":
        # Deep twilight-lapis recessed parapet behind the small top crenelation notches
        bands = [(0, 13, 30, 34), (91, 104, 30, 34), (12, 29, 23, 27), (75, 92, 23, 27),
                 (27, 42, 42, 46), (62, 77, 42, 46), (41, 63, 36, 39.5)]
        for s0, s1, z0, z1 in bands:
            px0, px1 = max(0, int(s0 * PX_PER_MM)), min(W, int(s1 * PX_PER_MM))
            py0, py1 = max(0, int((1.0 - z1 / sl.max_height_mm) * H)), min(H, int((1.0 - z0 / sl.max_height_mm) * H))
            roi = canvas[py0:py1, px0:px1, :]
            is_w = (roi[:, :, 0] > 236) & (roi[:, :, 1] > 236) & (roi[:, :, 2] > 236)
            if is_w.any():
                roi[is_w, 0], roi[is_w, 1], roi[is_w, 2] = 48, 64, 108
                canvas[py0:py1, px0:px1, :] = roi

    elif sl.code == "U5_steps":
        for s0, s1 in [(2.0, 13.5), (90.5, 102.0)]:
            px0, px1 = int(s0 * PX_PER_MM), int(s1 * PX_PER_MM)
            py0, py1 = 0, int((1.0 - 15.5 / sl.max_height_mm) * H)
            roi = canvas[py0:py1, px0:px1, :]
            is_w = (roi[:, :, 0] > 236) & (roi[:, :, 1] > 236) & (roi[:, :, 2] > 236)
            if is_w.any():
                roi[is_w, 0], roi[is_w, 1], roi[is_w, 2] = 196, 166, 118
                canvas[py0:py1, px0:px1, :] = roi

    _finalize_slice_outputs(sl, canvas, W, H)


def prepare_v_slice_artwork(sl: SliceSpec):
    """Craft rich museum-grade Jerusalem limestone, lapis-lazuli, & glowing colonnade Side Profile elevations for V1..V4!"""
    W = int(round(sl.length_mm * PX_PER_MM))      # 78 mm = 936 px
    H = int(round(sl.max_height_mm * PX_PER_MM))  # 48 mm or 68 mm

    # Base rich ashlar limestone & colonnade texture built from our V3 Sanctuary wing & Side Colonnade!
    sanct = Image.open(os.path.join(ASSETS_RAW, "art_v3_tier1_sanctuary.png")).convert("RGB")
    side_raw = Image.open(os.path.join(ASSETS_RAW, "art_side_colonnade.png")).convert("RGB")
    sw, sh = sanct.size
    # Extract the gorgeous left two-story colonnade wing from art_v3_tier1_sanctuary.png (warm honey-gold limestone + lapis frieze + amber arches!)
    wing_tile = sanct.crop((int(sw * 0.03), int(sh * 0.36), int(sw * 0.34), int(sh * 0.94)))
    # Extract the tall Sanctuary upper tower masonry for the Sanctuary end of V2/V3!
    tower_tile = sanct.crop((int(sw * 0.33), int(sh * 0.06), int(sw * 0.67), int(sh * 0.94)))

    # Compose architectural bays seamlessly along v in [0, 78] mm matching the exact stepped silhouette!
    img = Image.new("RGB", (W, H), (228, 198, 138))
    draw = ImageDraw.Draw(img)

    # First paint warm ashlar background across full canvas using side_colonnade blended with sunlit golden limestone
    side_crop = side_raw.crop((int(side_raw.size[0] * 0.04), int(side_raw.size[1] * 0.14),
                               int(side_raw.size[0] * 0.96), int(side_raw.size[1] * 0.95)))
    side_fit = ImageEnhance.Color(side_crop).enhance(1.18).resize((W, H), Image.Resampling.LANCZOS)
    img.paste(side_fit, (0, 0))

    if sl.index in (1, 4):
        # Outer West & East Colonnade Walls (48 -> 44 -> 34 -> 33.6 -> 24 mm):
        # Paste richly detailed 2-story Sanctuary colonnade bays across the rear & middle bays, stepping cleanly!
        bays = [
            (0.0, 16.0, 48.0),
            (15.0, 32.0, 44.0),
            (31.0, 48.0, 34.0),
            (47.0, 64.0, 33.6),
            (63.0, 78.0, 24.0),
        ]
        for v0, v1, bh in bays:
            x0, x1 = int(round(v0 * PX_PER_MM)), int(round(v1 * PX_PER_MM))
            y0 = int(round((1.0 - bh / sl.max_height_mm) * H))
            patch = wing_tile.resize((max(4, x1 - x0), max(4, H - y0)), Image.Resampling.LANCZOS)
            img.paste(patch, (x0, y0))
    else:
        # Inner Sanctuary & Courtyard Profile Walls V2 & V3 (68 -> 48 -> 28 -> 44 -> 19 mm):
        # Bay 1 (v=0..15): Towering 68mm Inner Sanctuary side elevation!
        bays = [
            (0.0, 15.0, 68.0, tower_tile),
            (14.0, 28.0, 48.0, wing_tile),
            (27.0, 47.0, 28.0, wing_tile),
            (46.0, 62.0, 44.0, tower_tile),
            (61.0, 78.0, 19.0, wing_tile),
        ]
        for v0, v1, bh, src_tile in bays:
            x0, x1 = int(round(v0 * PX_PER_MM)), int(round(v1 * PX_PER_MM))
            y0 = int(round((1.0 - bh / sl.max_height_mm) * H))
            patch = src_tile.resize((max(4, x1 - x0), max(4, H - y0)), Image.Resampling.LANCZOS)
            img.paste(patch, (x0, y0))

    # Add crisp royal lapis-lazuli & burnished-gold architectural cornice along the stepped top profile!
    draw = ImageDraw.Draw(img)
    pts_px = [((s / sl.length_mm) * (W - 1), (1.0 - z / sl.max_height_mm) * (H - 1)) for (s, z) in sl.top_profile_sz]
    # Continuous bottom stone plinth course (matching U-slices!)
    pl_h = int(round(3.0 * PX_PER_MM))
    draw.rectangle([0, H - pl_h, W - 1, H - 1], fill=(224, 194, 136), outline=(104, 76, 40), width=2)
    # Crisp gilded cornice + lapis frieze stripe following every horizontal top roof segment!
    for i in range(len(pts_px) - 1):
        p0, p1 = pts_px[i], pts_px[i + 1]
        if abs(p1[1] - p0[1]) < 4 and abs(p1[0] - p0[0]) > 20:
            y_top = int(round(p0[1]))
            x_a, x_b = int(round(min(p0[0], p1[0]))), int(round(max(p0[0], p1[0])))
            draw.rectangle([x_a, y_top, x_b, min(H - 1, y_top + 18)], fill=(218, 178, 94), outline=(92, 64, 30), width=2)
            draw.rectangle([x_a + 3, min(H - 1, y_top + 20), x_b - 3, min(H - 1, y_top + 36)],
                           fill=(32, 58, 128), outline=(186, 146, 62), width=2)

    canvas = np.array(img)
    _finalize_slice_outputs(sl, canvas, W, H)


def _finalize_slice_outputs(sl: SliceSpec, canvas: np.ndarray, W: int, H: int):
    """Extend raised corbel buttress ear, clip to exact polygon, bleed colors, save RGBA + MuJoCo RGB + OBJ."""
    canvas_ext = _add_corbel_stone_ear(canvas, sl)
    H_e, W_e, _ = canvas_ext.shape
    cut_mask = _build_slice_mask(W_e, H_e, sl)
    painted = ((canvas_ext[:, :, 0] < 238) | (canvas_ext[:, :, 1] < 238) | (canvas_ext[:, :, 2] < 238)) & cut_mask
    bled = _dilate_colors(canvas_ext, painted, max_dist=32)

    im_rgb = Image.fromarray(bled)
    im_rgb = ImageEnhance.Color(im_rgb).enhance(1.10)
    im_rgb = ImageEnhance.Contrast(im_rgb).enhance(1.05)
    final_rgb = np.array(im_rgb)

    rgba = np.zeros((H_e, W_e, 4), dtype=np.uint8)
    rgba[:, :, :3] = final_rgb
    rgba[:, :, 3] = np.where(cut_mask, 255, 0).astype(np.uint8)
    Image.fromarray(rgba, mode="RGBA").save(os.path.join(ASSETS_PROC, f"cutout_{sl.code}.png"))

    mj_rgb = _dilate_colors(final_rgb, painted, max_dist=80)
    Image.fromarray(mj_rgb, mode="RGB").save(os.path.join(ASSETS_PROC, f"mj_{sl.code}.png"))

    obj_path = os.path.join(ASSETS_MESH, f"slice_{sl.code}.obj")
    nv, nf = build_double_sided_slice_mesh(obj_path, sl, cut_mask)
    print(f"  {sl.code:16s}: art=({W_e}x{H_e}), mesh=({nv}v, {nf}f)")


def build_double_sided_slice_mesh(obj_path: str, sl: SliceSpec, cut_mask: np.ndarray):
    """Build crisp double-sided UV-mapped 3D OBJ mesh in local slice coordinates (meters):
      Local X in [-corbel_ext_mm, +length_mm] (so X = 0.0 is ALWAYS the exact s = 0 grid axis!)
      Local Y in [-t/2, +t/2]                 (paper thickness 0.35 mm)
      Local Z in [0, max_height_mm]           (vertical upward along v_up!)
    """
    H_img, W_img = cut_mask.shape
    nx = max(56, int(round(sl.full_width_mm / 1.25)))
    nz = max(20, int(round(sl.max_height_mm / 1.25)))

    occ = np.zeros((nz, nx), dtype=bool)
    for iz in range(nz):
        py = min(H_img - 1, max(0, int(round((1.0 - (iz + 0.5) / nz) * (H_img - 1)))))
        for ix in range(nx):
            px = min(W_img - 1, max(0, int(round(((ix + 0.5) / nx) * (W_img - 1)))))
            occ[iz, ix] = bool(cut_mask[py, px])

    s_min_m = sl.s_min_mm / 1000.0
    fw_m = sl.full_width_mm / 1000.0
    h_m = sl.max_height_mm / 1000.0
    ht = (PAPER_THICK / 1000.0) * 0.5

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
            f00 = get_v(True, ix, iz);     f10 = get_v(True, ix + 1, iz)
            f11 = get_v(True, ix + 1, iz + 1); f01 = get_v(True, ix, iz + 1)
            b00 = get_v(False, ix, iz);    b10 = get_v(False, ix + 1, iz)
            b11 = get_v(False, ix + 1, iz + 1); b01 = get_v(False, ix, iz + 1)
            # Front (+Y normal) & Back (-Y normal)
            faces.append((f00, f01, f11)); faces.append((f00, f11, f10))
            faces.append((b00, b10, b11)); faces.append((b00, b11, b01))
            # Solid perimeter & archway rim edges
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


def write_box_quad_obj(obj_path: str, x0_mm: float, x1_mm: float, y0_mm: float, y1_mm: float,
                       z0_mm: float, z1_mm: float, flip_u: bool = False, flip_v: bool = False):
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


def prepare_base_spread_and_covers():
    """Compose the Landscape A4 (297x210mm) Temple Mount Courtyard Spread & Portrait A5 Royal-Sapphire Covers."""
    W = int(round(A4_W * PX_PER_MM))    # 3564 px (297 mm)
    H = int(round(A4_H * PX_PER_MM))    # 2520 px (210 mm)
    half_W = W // 2                     # 1782 px (148.5 mm)

    floor_raw = Image.open(os.path.join(ASSETS_RAW, "art_floor_courtyard.png")).convert("RGB")
    masonry_raw = Image.open(os.path.join(ASSETS_RAW, "art_v3_terrace_masonry.png")).convert("RGB")

    # 1. LANDSCAPE A4 COURTYARD SPREAD (vertical spine X = 0)
    spread = Image.new("RGB", (W, H), (238, 224, 194))
    ms_s = masonry_raw.resize((H // 2, H // 2), Image.Resampling.LANCZOS)
    ms_soft = Image.blend(ms_s, Image.new("RGB", ms_s.size, (240, 226, 198)), 0.62)
    for ty in range(0, H, ms_soft.size[1]):
        for tx in range(0, W, ms_soft.size[0]):
            spread.paste(ms_soft, (tx, ty))
    fl_fit = ImageEnhance.Color(floor_raw).enhance(1.08).resize((W - 140, H - 140), Image.Resampling.LANCZOS)
    spread.paste(fl_fit, (70, 70))

    draw = ImageDraw.Draw(spread)
    navy = (28, 52, 114)
    gold_dark = (146, 108, 42)
    gold_bright = (214, 176, 88)
    ink_sepia = (56, 38, 22)

    draw.rectangle([28, 28, W - 29, H - 29], outline=gold_dark, width=6)
    draw.rectangle([42, 42, W - 43, H - 43], outline=navy, width=14)
    draw.rectangle([60, 60, W - 61, H - 61], outline=gold_bright, width=5)
    for cx, cy in [(52, 52), (W - 53, 52), (52, H - 53), (W - 53, H - 53)]:
        draw.ellipse([cx - 28, cy - 28, cx + 28, cy + 28], fill=navy, outline=gold_bright, width=4)
        draw.ellipse([cx - 13, cy - 13, cx + 13, cy + 13], fill=gold_bright)

    # Illuminated Psalm 122:1 Cartouche cleanly in Left Flank (X in [-138, -76] mm, Y in [-88, +88] mm — clear of Temple!)
    lx0, ly0 = int(round((HALF_W - 138.0) * PX_PER_MM)), int(round((HALF_H - 88.0) * PX_PER_MM))
    lx1, ly1 = int(round((HALF_W - 76.0) * PX_PER_MM)), int(round((HALF_H + 88.0) * PX_PER_MM))
    draw.rectangle([lx0, ly0, lx1, ly1], fill=(248, 241, 224), outline=gold_dark, width=5)
    draw.rectangle([lx0 + 14, ly0 + 14, lx1 - 14, ly1 - 14], outline=navy, width=5)
    draw.rectangle([lx0 + 24, ly0 + 24, lx1 - 24, ly1 - 24], outline=gold_bright, width=2)
    lcx = 0.5 * (lx0 + lx1)
    draw_centered_text(draw, lcx, ly0 + 130, "PSALM 122:1", load_font(56, bold=True), navy)
    draw.line([(lcx - 200, ly0 + 216), (lcx + 200, ly0 + 216)], fill=gold_bright, width=4)
    draw_centered_text(draw, lcx, ly0 + 340, "\u201cI was glad when", load_font(50, italic=True), ink_sepia)
    draw_centered_text(draw, lcx, ly0 + 422, "they said to me,", load_font(50, italic=True), ink_sepia)
    draw_centered_text(draw, lcx, ly0 + 540, "\u2018Let us go to", load_font(56, bold=True, italic=True), navy)
    draw_centered_text(draw, lcx, ly0 + 628, "the house of", load_font(56, bold=True, italic=True), navy)
    draw_centered_text(draw, lcx, ly0 + 716, "the LORD!\u2019\u201d", load_font(56, bold=True, italic=True), navy)
    draw.line([(lcx - 160, ly0 + 860), (lcx + 160, ly0 + 860)], fill=gold_bright, width=3)
    draw_centered_text(draw, lcx, ly0 + 912, "\u2014 NRSVue \u2014", load_font(38, bold=True), gold_dark)
    # Decorative olive-medallion seal in lower cartouche
    sy = ly0 + 1320
    draw.ellipse([lcx - 120, sy - 120, lcx + 120, sy + 120], fill=(242, 232, 206), outline=navy, width=5)
    draw.ellipse([lcx - 102, sy - 102, lcx + 102, sy + 102], outline=gold_bright, width=3)
    draw_centered_text(draw, lcx, sy - 46, "MOUNT", load_font(34, bold=True), navy)
    draw_centered_text(draw, lcx, sy + 2, "MORIAH", load_font(36, bold=True), gold_dark)
    draw_centered_text(draw, lcx, ly1 - 150, "180\u00b0 Orthogonal Sliceform", load_font(30, bold=True), navy)
    draw_centered_text(draw, lcx, ly1 - 104, "100% Glue-Free Tab & Slot", load_font(26, italic=True), ink_sepia)

    # Architectural Guide Cartouche cleanly in Right Flank (X in [+76, +138] mm, Y in [-88, +88] mm — clear of Temple!)
    rx0, ry0 = int(round((HALF_W + 76.0) * PX_PER_MM)), int(round((HALF_H - 88.0) * PX_PER_MM))
    rx1, ry1 = int(round((HALF_W + 138.0) * PX_PER_MM)), int(round((HALF_H + 88.0) * PX_PER_MM))
    draw.rectangle([rx0, ry0, rx1, ry1], fill=(248, 241, 224), outline=gold_dark, width=5)
    draw.rectangle([rx0 + 14, ry0 + 14, rx1 - 14, ry1 - 14], outline=navy, width=5)
    draw.rectangle([rx0 + 24, ry0 + 24, rx1 - 24, ry1 - 24], outline=gold_bright, width=2)
    rcx = 0.5 * (rx0 + rx1)
    draw_centered_text(draw, rcx, ry0 + 110, "THE THIRD TEMPLE", load_font(48, bold=True), navy)
    draw_centered_text(draw, rcx, ry0 + 180, "5 \u00d7 4 Interlocking Sliceform", load_font(32, italic=True), gold_dark)
    draw.line([(rcx - 200, ry0 + 245), (rcx + 200, ry0 + 245)], fill=gold_bright, width=4)

    tiers_legend = [
        ("I. INNER SANCTUARY", "Heikhal & Golden Doors (U1)"),
        ("II. GRAND PORCH", "Jachin & Boaz Pillars (U2)"),
        ("III. HORNED ALTAR", "Mizbeach & Bronze Lavers (U3)"),
        ("IV. EAST GATE", "Sha'ar HaMizrah Archway (U4)"),
        ("V. PROCESSIONAL STEPS", "Pilgrim Balustrade & Urns (U5)"),
        ("VI. COLONNADE WALLS", "4 Orthogonal Side Profiles (V1\u2013V4)"),
    ]
    for idx, (h_txt, s_txt) in enumerate(tiers_legend):
        yy = ry0 + 320 + idx * 235
        draw_centered_text(draw, rcx, yy, h_txt, load_font(32, bold=True), navy)
        draw_centered_text(draw, rcx, yy + 48, s_txt, load_font(26, italic=True), ink_sepia)
        if idx < len(tiers_legend) - 1:
            draw.line([(rcx - 110, yy + 128), (rcx + 110, yy + 128)], fill=(212, 194, 156), width=2)

    draw_centered_text(draw, rcx, ry1 - 150, "ISO A4 Open (297 \u00d7 210 mm)", load_font(28, bold=True), navy)
    draw_centered_text(draw, rcx, ry1 - 104, "Exact 90\u00b0 Square Architecture", load_font(26, italic=True), gold_dark)

    # Rotate spread 180° before splitting so that when viewing the Temple from its Front (+Y side, facing East Gate & Steps!):
    #   - Left of viewer (+X side = Right Page of MuJoCo) shows PSALM 122:1 RIGHT-SIDE-UP!
    #   - Right of viewer (-X side = Left Page of MuJoCo) shows THE THIRD TEMPLE LEGEND RIGHT-SIDE-UP!
    #   - Sheet 1 printed right-side-up matches the viewer's exact natural front-facing orientation!
    spread.save(os.path.join(ASSETS_PROC, "tex_spread_full.png"))
    spread_mj = spread.rotate(180)
    sp_L = spread_mj.crop((0, 0, half_W, H))
    sp_R = spread_mj.crop((half_W, 0, W, H))
    sp_L.save(os.path.join(ASSETS_PROC, "tex_spread_L.png"))
    sp_R.save(os.path.join(ASSETS_PROC, "tex_spread_R.png"))
    sp_L.save(os.path.join(ASSETS_PROC, "mj_spread_L.png"))
    sp_R.save(os.path.join(ASSETS_PROC, "mj_spread_R.png"))

    # 2. ROYAL-SAPPHIRE & BURNISHED-GOLD PORTRAIT A5 COVERS (148.5 x 210 mm each)
    cw, ch = half_W, H  # 1782 x 2520 px
    grad = np.zeros((ch, cw, 3), dtype=np.uint8)
    yy = np.linspace(0.0, 1.0, ch)[:, None]
    grad[:, :, 0] = np.clip(16 + 20 * yy, 0, 255).astype(np.uint8)
    grad[:, :, 1] = np.clip(30 + 32 * yy, 0, 255).astype(np.uint8)
    grad[:, :, 2] = np.clip(68 + 42 * yy, 0, 255).astype(np.uint8)

    fc = Image.fromarray(grad.copy())
    fcd = ImageDraw.Draw(fc)
    fcd.rectangle([38, 38, cw - 39, ch - 39], outline=gold_bright, width=8)
    fcd.rectangle([58, 58, cw - 59, ch - 59], outline=(168, 130, 56), width=4)
    fcd.rectangle([76, 76, cw - 77, ch - 77], outline=gold_bright, width=3)
    for cx, cy in [(68, 68), (cw - 69, 68), (68, ch - 69), (cw - 69, ch - 69)]:
        fcd.ellipse([cx - 30, cy - 30, cx + 30, cy + 30], fill=(28, 48, 98), outline=gold_bright, width=5)
        fcd.ellipse([cx - 13, cy - 13, cx + 13, cy + 13], fill=gold_bright)

    cov_art = Image.open(os.path.join(ASSETS_RAW, "art_front_cover.png")).convert("RGB")
    cov_art = ImageEnhance.Color(cov_art).enhance(1.18)
    aw, ah = cov_art.size
    art_crop = cov_art.crop((int(aw * 0.10), int(ah * 0.18), int(aw * 0.90), int(ah * 0.85)))
    ca = np.array(art_crop, dtype=np.float32)
    glaze = np.clip((ca.mean(axis=2, keepdims=True) / 255.0 - 0.78) / 0.22, 0.0, 1.0)
    ca = ca * (1.0 - 0.65 * glaze) + np.array([[[246.0, 226.0, 174.0]]]) * (0.65 * glaze)
    art_crop = Image.fromarray(np.clip(ca, 0, 255).astype(np.uint8))

    bw, bh = int(cw * 0.76), int(ch * 0.36)
    ax0, ay0 = (cw - bw) // 2, int(ch * 0.28)
    fcd.rectangle([ax0 - 16, ay0 - 16, ax0 + bw + 16, ay0 + bh + 16], fill=(32, 54, 108), outline=gold_bright, width=6)
    fc.paste(art_crop.resize((bw, bh), Image.Resampling.LANCZOS), (ax0, ay0))
    fcd.rectangle([ax0, ay0, ax0 + bw, ay0 + bh], outline=(238, 206, 128), width=4)

    gold_txt = (245, 220, 152)
    cream_txt = (252, 246, 232)
    draw_centered_text(fcd, cw // 2, 180, "THE THIRD", load_font(112, bold=True), gold_txt)
    draw_centered_text(fcd, cw // 2, 310, "TEMPLE", load_font(124, bold=True), gold_txt)
    draw_centered_text(fcd, cw // 2, 480, "180\u00b0 ORTHOGONAL SLICEFORM EDITION", load_font(38, bold=False), (206, 186, 138))
    fcd.line([(cw // 2 - 360, 560), (cw // 2 + 360, 560)], fill=gold_bright, width=3)

    yb = ay0 + bh + 120
    draw_centered_text(fcd, cw // 2, yb, f"\u201c{PSALM_LINE_1}", load_font(56, italic=True), cream_txt)
    draw_centered_text(fcd, cw // 2, yb + 92, f"{PSALM_LINE_2}\u201d", load_font(60, bold=True, italic=True), gold_txt)
    draw_centered_text(fcd, cw // 2, yb + 215, f"\u2014  {PSALM_REF}  \u2014", load_font(40, bold=True), (196, 178, 136))
    fc.save(os.path.join(ASSETS_PROC, "tex_front_cover.png"))
    fc.save(os.path.join(ASSETS_PROC, "mj_front_cover.png"))

    bc = Image.fromarray(grad.copy())
    bcd = ImageDraw.Draw(bc)
    bcd.rectangle([38, 38, cw - 39, ch - 39], outline=gold_bright, width=8)
    bcd.rectangle([58, 58, cw - 59, ch - 59], outline=(168, 130, 56), width=4)
    sx, sy = cw // 2, ch // 2 - 80
    bcd.ellipse([sx - 260, sy - 260, sx + 260, sy + 260], fill=(26, 44, 92), outline=gold_bright, width=6)
    bcd.ellipse([sx - 230, sy - 230, sx + 230, sy + 230], outline=(198, 162, 78), width=3)
    draw_centered_text(bcd, sx, sy - 108, "THE", load_font(48, bold=True), (210, 188, 136))
    draw_centered_text(bcd, sx, sy - 42, "THIRD TEMPLE", load_font(54, bold=True), gold_txt)
    bcd.line([(sx - 150, sy + 42), (sx + 150, sy + 42)], fill=gold_bright, width=3)
    draw_centered_text(bcd, sx, sy + 72, "PSALM 122:1", load_font(44, bold=True), cream_txt)
    draw_centered_text(bcd, sx, sy + 132, "NRSVue", load_font(36, italic=True), (196, 178, 136))
    draw_centered_text(bcd, sx, ch - 340, "180\u00b0 Orthogonal Sliceform  \u00b7  Glue-Free", load_font(38, bold=True), gold_txt)
    draw_centered_text(bcd, sx, ch - 260, "ISO A4 Open (297\u00d7210 mm)  \u00b7  MuJoCo Verified", load_font(32, italic=True), (196, 178, 136))
    bc.save(os.path.join(ASSETS_PROC, "tex_back_cover.png"))
    bc.save(os.path.join(ASSETS_PROC, "mj_back_cover.png"))

    # Exact Base & Cover OBJ meshes (Landscape A4: Left page X in [-148.5, 0], Right page X in [0, +148.5], Y in [-105, +105])
    # Viewed from +Y looking toward -Y: +X is LEFT on screen, -X is RIGHT on screen!
    #Wait: let's check standard MuJoCo camera at -Y looking +Y (azimuth=90°) vs +Y looking -Y (azimuth=-90°):
    # On our 45° diagonal sliceform, U1 (Sanctuary) is at v=0 (Y = -48 toward +Y/-X), and East Gate & Steps (U4, U5) face (+X, +Y)!
    # So our Hero Camera sits on the +Y (South-East) side looking toward -Y (North-West)!
    # When camera is at +Y looking -Y, -X is on the RIGHT and +X is on the LEFT -> flip_u=True makes Left/Right text read left-to-right!
    # Wait: let's make Y_open point DOWNWARD on screen? No, let's place camera on +Y looking toward -Y:
    #   forward = (0, -1, 0), up = (0, 0, 1) -> right = (-1, 0, 0) -> Left Page (-X) is on RIGHT of screen!
    #   WAIT A SECOND!! Look at our card open on a table in front of you:
    #   Standard book: Left Page = -X (LEFT of screen), Right Page = +X (RIGHT of screen), Top of book = +Y (FAR/NORTH), Bottom of book = -Y (NEAR/SOUTH)!
    #   For -X to be LEFT and +X to be RIGHT, camera sits at -Y looking toward +Y (azimuth = -90°? Wait: in MuJoCo, azimuth=90° puts camera at -Y looking +Y, right = (+1, 0, 0) = +X ON RIGHT!!)!
    #   HOLD ON! CHECK THAT!!
    #   If camera is at (0, -D, +Z) looking toward (0, 0, 0):
    #     forward = (0, +1, 0), up = (0, 0, 1) -> right = forward x up = (+1, 0, 0)!!
    #     So -X is LEFT (Left Page!), +X is RIGHT (Right Page!), +Y is TOP/FAR, -Y is BOTTOM/NEAR!
    #   AND ON OUR SLICEFORM:
    #     Origin O = (0, -48, 0) is NEAR the bottom; as u & v increase, Y increases toward +Y (TOP/FAR)!
    #     Wait: if U1 (Sanctuary, tallest!) is at v=0 and U5 (Steps, shortest!) is at v=70,
    #     then U5 is at LARGER Y (+Y) than U1 (-Y)!
    #     So to put the SHORTEST tier (Steps U5) IN FRONT (closer to the viewer!) and the TALLEST tier (Sanctuary U1) IN BACK (farther from viewer!):
    #     Simply put the viewer at (+X, +Y) looking toward (-X, -Y) — OR flip our sliceform Y-sign (uL = (-s2, -s2), uR = (+s2, -s2), origin at y0 = +48 mm)!
    #   YES!! CHECK THAT!! With camera at (0, -D, +Z) looking +Y (standard book reading orientation: Left Page = -X on LEFT, Right Page = +X on RIGHT!):
    #     If we keep our exact math (O = (0, -48, 0), uL = (-s2, +s2), uR = (+s2, +s2)) and set `flip_u=False, flip_v=True` on base pages, wait:
    #     No! From camera at (0, -D, +Z) looking +Y:
    #       x0 (-148.5) is LEFT (u=0), x1 (+148.5) is RIGHT (u=1) -> flip_u=False!
    #       y1 (+105) is TOP/FAR (v=1), y0 (-105) is BOTTOM/NEAR (v=0) -> flip_v=True!
    #     Let's put `flip_u=False, flip_v=True` on base_page_L and base_page_R (and check in 3D render immediately!).
    # Base & Cover OBJ meshes (in spread_mj, text is rotated 180° so viewed from +Y looking -Y it reads 100% upright left-to-right!)
    write_box_quad_obj(os.path.join(ASSETS_MESH, "base_page_L.obj"),
                       -HALF_W, 0.0, -HALF_H, HALF_H, -PAPER_THICK, 0.0, flip_u=False, flip_v=True)
    write_box_quad_obj(os.path.join(ASSETS_MESH, "base_page_R.obj"),
                       0.0, HALF_W, -HALF_H, HALF_H, -PAPER_THICK, 0.0, flip_u=False, flip_v=True)
    # Covers: when folded closed upright at theta=0°, Right cover faces +X (viewed from +X,+Y) -> flip_u=True, flip_v=False reads upright!
    write_box_quad_obj(os.path.join(ASSETS_MESH, "base_cover_L.obj"),
                       -HALF_W, 0.0, -HALF_H, HALF_H, -2.2 * PAPER_THICK, -1.1 * PAPER_THICK, flip_u=False, flip_v=False)
    write_box_quad_obj(os.path.join(ASSETS_MESH, "base_cover_R.obj"),
                       0.0, HALF_W, -HALF_H, HALF_H, -2.2 * PAPER_THICK, -1.1 * PAPER_THICK, flip_u=True, flip_v=False)
    print("Illuminated Landscape A4 spread & Portrait A5 Royal-Sapphire covers generated.")


def main():
    prepare_base_spread_and_covers()
    for sl in U_SLICES:
        prepare_u_slice_artwork(sl)
    for sl in V_SLICES:
        prepare_v_slice_artwork(sl)
    print("ALL 180° ORTHOGONAL SLICEFORM ASSETS & 3D MESHES PREPARED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
