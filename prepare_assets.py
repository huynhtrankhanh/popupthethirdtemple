"""Museum-Grade Asset Preparation & 3D Mesh Generation for Upright Orthogonal 180° Third Temple.

Key visual & realizability craft ("zoo nkauj" + 100% realizable):
  - Tightly sculpted contours hugging the V3 elevations within ~0.5 mm (ZERO excess white slabs).
  - Piecemeal architectural refinements on generated imagery:
      * Seamless cloned limestone plinth extensions (+3.5 mm) under T2 & T4 arches.
      * Warm shadowed temple alcove shading behind T3's outer bronze lavers & gentle amber halo
        behind T3's sculpted flame crown/horns (zero harsh white gaps).
      * Deep royal-lapis recessed parapet shadow behind T4's 2.5 mm battlements (clean straight top cut).
      * Warm limestone pedestal backing behind T5's bronze urn bases.
      * 1.8 mm outward edge-color bleed around cut contours & archways (ZERO white halos!).
  - Coffered Jerusalem limestone, cedar, & lapis-gold textures extracted from art_v3_terrace_masonry.png
    for ALL 6 horizontal terrace roofs and ALL 4 carved stone 3-4-5 courtyard drive ramps.
  - Illuminated A4 Portrait (210 x 297 mm) Temple Mount Courtyard Spread with crisp Psalm 122:1 (NRSVue)
    parchment cartouche and Luxury Landscape A5 (210 x 148.5 mm) Royal-Sapphire & Gold Front Cover.
  - Double-sided UV-mapped 3D OBJ meshes for MuJoCo (zero plain white/grey backsides from any 360° angle!).
"""

import math
import os
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from scipy import ndimage

from card_spec import (
    A4_W, A4_H, HALF_W, HALF_H, PAPER_THICK,
    DRIVE_L, TIERS, ROOFS, RAMPS,
    ASSETS_RAW, ASSETS_PROC, ASSETS_MESH,
    PSALM_REF, PSALM_LINE_1, PSALM_LINE_2,
    TierSpec, RoofSpec, RampDriveSpec,
)

os.makedirs(ASSETS_PROC, exist_ok=True)
os.makedirs(ASSETS_MESH, exist_ok=True)

PX_PER_MM = 12  # 12 px/mm (~305 DPI) crisp print & render resolution


def load_font(size_px: int, bold: bool = False, italic: bool = False):
    candidates = []
    if bold and italic:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-BoldItalic.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf",
        ]
    elif bold:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        ]
    elif italic:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
        ]
    else:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        ]
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size_px)
    return ImageFont.load_default()


def draw_centered_text(draw: ImageDraw.ImageDraw, cx: float, y: float, text: str, font, fill):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    draw.text((cx - tw / 2.0, y), text, font=font, fill=fill)


def _dilate_colors_into_white(rgb: np.ndarray, valid_mask: np.ndarray, iterations: int = 24) -> np.ndarray:
    """Propagate nearest architectural RGB colors into white/background border pixels (zero white halo!)."""
    out = rgb.copy()
    if valid_mask.all() or not valid_mask.any():
        return out
    # Fast exact nearest-neighbor color fill via distance transform indices
    _, indices = ndimage.distance_transform_edt(~valid_mask, return_indices=True)
    filled = rgb[indices[0], indices[1]]
    dist = ndimage.distance_transform_edt(~valid_mask)
    blend = (~valid_mask) & (dist <= iterations)
    out[blend] = filled[blend]
    return out


def _build_poly_mask(W: int, H: int, w_mm: float, h_mm: float, outer_xz, holes_xz) -> np.ndarray:
    """Rasterize exact (x, z) polygon mask (row 0 = top z=h_mm, row H-1 = bottom z=0)."""
    img = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(img)

    def to_px(poly):
        return [((x / w_mm + 0.5) * (W - 1), (1.0 - z / h_mm) * (H - 1)) for (x, z) in poly]

    draw.polygon(to_px(outer_xz), fill=255)
    for hpoly in holes_xz:
        draw.polygon(to_px(hpoly), fill=0)
    return np.array(img) > 127


def prepare_tier_artwork(tier: TierSpec):
    """Piecemeal refine, color-bleed, and tightly clip each V3 upright tier elevation."""
    W = int(round(tier.width * PX_PER_MM))
    H = int(round(tier.height * PX_PER_MM))

    raw = Image.open(os.path.join(ASSETS_RAW, tier.art_file)).convert("RGB")
    arr = np.array(raw)
    fg = (arr < 242).any(axis=2)
    ys, xs = np.where(fg)
    crop = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    # Reserve bottom plinth_add_mm if needed (T2 & T4 seamless stone stylobate extension)
    plinth_px = int(round(tier.plinth_add_mm * PX_PER_MM))
    art_H_px = H - plinth_px
    art_resized = np.array(Image.fromarray(crop).resize((W, art_H_px), Image.Resampling.LANCZOS))

    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    canvas[:art_H_px, :, :] = art_resized

    if plinth_px > 0:
        # Seamlessly clone & sculpt a matching warm Jerusalem limestone stepped plinth at the bottom
        # Sample warm stone colors from the existing lower stone base strip
        strip_h = max(8, int(round(2.6 * PX_PER_MM)))
        base_band = art_resized[art_H_px - strip_h:art_H_px, :, :]
        # Compute median warm golden limestone RGB from non-white pixels in base_band
        nw = (base_band < 238).any(axis=2)
        stone_rgb = np.median(base_band[nw], axis=0) if nw.any() else np.array([228, 198, 140])
        stone_hi = np.clip(stone_rgb * 1.07, 0, 255)
        stone_lo = np.clip(stone_rgb * 0.80, 0, 255)
        stone_line = np.clip(stone_rgb * 0.45, 0, 255)

        # Fill plinth with two stepped ashlar courses + crisp architectural ink mortar lines
        # Also bridge cleanly across the bottom of the doorway arches!
        bridge_rows = int(round(1.6 * PX_PER_MM))
        y_bridge0 = max(0, art_H_px - bridge_rows)
        for y in range(y_bridge0, H):
            t = (y - y_bridge0) / max(1, H - 1 - y_bridge0)
            row_col = stone_hi * (1.0 - 0.16 * t) + stone_lo * (0.16 * t)
            # Subtle horizontal stone bevel steps
            if y in (y_bridge0, y_bridge0 + 1, art_H_px + plinth_px // 2, H - 2, H - 1):
                row_col = stone_line
            elif y == y_bridge0 + 2 or y == art_H_px + plinth_px // 2 + 1:
                row_col = np.clip(stone_hi * 1.08, 0, 255)
            # Only overwrite pure-white arch gap above art_H_px; fill full width below art_H_px
            if y < art_H_px:
                white_gap = (canvas[y, :, :].mean(axis=1) > 240)
                canvas[y, white_gap, :] = row_col.astype(np.uint8)
            else:
                canvas[y, :, :] = row_col.astype(np.uint8)
        # Subtle vertical ashlar masonry block joints along the plinth
        block_w = int(round(7.5 * PX_PER_MM))
        for bx in range(block_w // 2, W, block_w):
            canvas[art_H_px:art_H_px + plinth_px // 2, bx:bx + 1, :] = (stone_line * 1.15).astype(np.uint8)
        for bx in range(block_w, W, block_w):
            canvas[art_H_px + plinth_px // 2:H - 1, bx:bx + 1, :] = (stone_line * 1.15).astype(np.uint8)

    # ------------------------------------------------------------------
    # PIECEMEAL VISUAL REFINEMENTS (Eliminate harsh internal white gaps!)
    # ------------------------------------------------------------------
    if tier.code == "tier3_altar":
        # 1. Warm shadowed temple alcove gradient inside the two outer Bronze Laver Pavilion niches
        #    (so bronze lavers gleam cleanly against richly shaded stone instead of stark white!)
        for sgn in (-1.0, +1.0):
            x0_px = int(round(((sgn * 58.0 - 9.0) / tier.width + 0.5) * W))
            x1_px = int(round(((sgn * 58.0 + 9.0) / tier.width + 0.5) * W))
            y0_px = int(round((1.0 - 33.5 / tier.height) * H))
            y1_px = int(round((1.0 - 6.0 / tier.height) * H))
            roi = canvas[y0_px:y1_px, x0_px:x1_px, :]
            is_w = (roi[:, :, 0] > 235) & (roi[:, :, 1] > 235) & (roi[:, :, 2] > 235)
            if is_w.any():
                rh, rw = is_w.shape
                yy, xx = np.mgrid[0:rh, 0:rw]
                # Deep warm amber-umber stone alcove shadow (darker under arch top, warmer near laver)
                ty = yy / max(1, rh - 1)
                tx = np.abs(xx / max(1, rw - 1) - 0.5) * 2.0
                r_col = np.clip(98 + 56 * ty - 28 * tx, 52, 165)
                g_col = np.clip(78 + 46 * ty - 24 * tx, 42, 138)
                b_col = np.clip(64 + 30 * ty - 14 * tx, 38, 108)
                roi[is_w, 0] = r_col[is_w].astype(np.uint8)
                roi[is_w, 1] = g_col[is_w].astype(np.uint8)
                roi[is_w, 2] = b_col[is_w].astype(np.uint8)
                canvas[y0_px:y1_px, x0_px:x1_px, :] = roi

        # 2. Luminous warm golden-amber sanctuary glow behind any small white pixels inside
        #    the sculpted altar flame crown / horns so ZERO stark white triangles remain!
        x0_px = int(round(((-19.0) / tier.width + 0.5) * W))
        x1_px = int(round(((+19.0) / tier.width + 0.5) * W))
        y0_px = 0
        y1_px = int(round((1.0 - 38.0 / tier.height) * H))
        roi = canvas[y0_px:y1_px, x0_px:x1_px, :]
        is_w = (roi[:, :, 0] > 238) & (roi[:, :, 1] > 238) & (roi[:, :, 2] > 238)
        if is_w.any():
            rh, rw = is_w.shape
            yy, xx = np.mgrid[0:rh, 0:rw]
            ty = yy / max(1, rh - 1)
            # Warm sunlit honey-gold aura (softly matching Jerusalem limestone & sacred flame)
            roi[is_w, 0] = np.clip(236 - 12 * (1 - ty), 215, 245)[is_w].astype(np.uint8)
            roi[is_w, 1] = np.clip(198 - 22 * (1 - ty), 165, 212)[is_w].astype(np.uint8)
            roi[is_w, 2] = np.clip(126 - 24 * (1 - ty), 90, 142)[is_w].astype(np.uint8)
            canvas[y0_px:y1_px, x0_px:x1_px, :] = roi

    elif tier.code == "tier4_east_gate":
        # Fill the tiny 2.5mm recessed crenelation notches along the top battlements with deep royal-lapis
        # recessed parapet shadow so the battlements stand out in crisp 3D relief with ZERO white sky notches!
        bands = [
            (-71.5, -55.0, 41.5, 45.2), (55.0, 71.5, 41.5, 45.2),
            (-55.0, -33.5, 31.8, 35.3), (33.5, 55.0, 31.8, 35.3),
            (-33.5, -15.0, 58.2, 62.0), (15.0, 33.5, 58.2, 62.0),
            (-15.0,  15.0, 49.0, 52.6),
        ]
        for bx0, bx1, bz0, bz1 in bands:
            px0 = max(0, int(round((bx0 / tier.width + 0.5) * W)))
            px1 = min(W, int(round((bx1 / tier.width + 0.5) * W)))
            py0 = max(0, int(round((1.0 - bz1 / tier.height) * H)))
            py1 = min(H, int(round((1.0 - bz0 / tier.height) * H)))
            roi = canvas[py0:py1, px0:px1, :]
            is_w = (roi[:, :, 0] > 236) & (roi[:, :, 1] > 236) & (roi[:, :, 2] > 236)
            if is_w.any():
                # Deep warm twilight-lapis shadow behind merlons
                roi[is_w, 0] = 52
                roi[is_w, 1] = 66
                roi[is_w, 2] = 108
                canvas[py0:py1, px0:px1, :] = roi

    elif tier.code == "tier5_steps":
        # Warm carved limestone backing behind the outer bronze urn pedestal necks (zero white notches!)
        for sgn in (-1.0, +1.0):
            px0 = max(0, int(round(((sgn * 56.0 - 6.5) / tier.width + 0.5) * W)))
            px1 = min(W, int(round(((sgn * 56.0 + 6.5) / tier.width + 0.5) * W)))
            py0 = max(0, int(round((1.0 - 36.0 / tier.height) * H)))
            py1 = min(H, int(round((1.0 - 24.0 / tier.height) * H)))
            roi = canvas[py0:py1, px0:px1, :]
            is_w = (roi[:, :, 0] > 236) & (roi[:, :, 1] > 236) & (roi[:, :, 2] > 236)
            if is_w.any():
                roi[is_w, 0] = 198
                roi[is_w, 1] = 168
                roi[is_w, 2] = 118
                canvas[py0:py1, px0:px1, :] = roi

    # Build exact cut mask (tightly sculpted outer polygon minus exact open arch holes)
    outer_xz = tier.outer_polygon_xz()
    holes_xz = [h.polygon() for h in tier.holes]
    cut_mask = _build_poly_mask(W, H, tier.width, tier.height, outer_xz, holes_xz)

    # Full-bleed edge-color dilation: replace any remaining near-white pixel INSIDE cut_mask
    # (within 22px = 1.8mm of real painted stone/gold!) with nearest architectural color -> ZERO white halo!
    painted_mask = ((canvas[:, :, 0] < 238) | (canvas[:, :, 1] < 238) | (canvas[:, :, 2] < 238)) & cut_mask
    canvas_bled = _dilate_colors_into_white(canvas, painted_mask, iterations=28)

    # Slightly enrich color warmth & contrast so MuJoCo & print look jewel-toned and never washed out
    im_rgb = Image.fromarray(canvas_bled)
    im_rgb = ImageEnhance.Color(im_rgb).enhance(1.12)
    im_rgb = ImageEnhance.Contrast(im_rgb).enhance(1.06)
    canvas_final = np.array(im_rgb)

    # Save RGBA cutout PNG (transparent outside cut_mask & inside arch holes) for cutout sheets
    rgba = np.zeros((H, W, 4), dtype=np.uint8)
    rgba[:, :, :3] = canvas_final
    rgba[:, :, 3] = np.where(cut_mask, 255, 0).astype(np.uint8)
    cutout_path = os.path.join(ASSETS_PROC, f"cutout_{tier.code}.png")
    Image.fromarray(rgba, mode="RGBA").save(cutout_path)

    # Save MuJoCo RGB texture (dilate from painted_mask so ZERO white edge sliver ever appears in 3D!)
    mj_rgb = _dilate_colors_into_white(canvas_final, painted_mask, iterations=80)
    mj_path = os.path.join(ASSETS_PROC, f"mj_{tier.code}.png")
    Image.fromarray(mj_rgb, mode="RGB").save(mj_path)

    # Generate double-sided UV-mapped 3D OBJ mesh with true see-through arch holes!
    obj_path = os.path.join(ASSETS_MESH, f"{tier.code}.obj")
    nv, nf = build_double_sided_tier_mesh(obj_path, tier, cut_mask)
    print(f"  {tier.code:18s}: art=({W}x{H}), mesh=({nv}v, {nf}f)")


def build_double_sided_tier_mesh(obj_path: str, tier: TierSpec, cut_mask: np.ndarray):
    """Build a crisp double-sided 3D OBJ slab (thickness = PAPER_THICK) with true cut-out arch holes.

    Local coordinates (meters, for MuJoCo):
      X in [-width/2, +width/2]  (left to right)
      Y in [-t/2, +t/2]          (back face at -t/2, front face at +t/2 facing +Y viewer!)
      Z in [0, height]           (bottom hinge at Z=0, upright along +Z!)
    Both front (+Y) and back (-Y) faces map cleanly onto the architectural elevation texture
    (back face mirrored in u so doors/arches line up front-to-back!) so 360° views are museum-grade.
    """
    H_img, W_img = cut_mask.shape
    # High-resolution cell grid (~1.4 mm cells -> crisp smooth arched doorways & stepped crowns)
    nx = max(60, int(round(tier.width / 1.4)))
    nz = max(24, int(round(tier.height / 1.4)))

    # Sample cell occupancy from cut_mask
    occ = np.zeros((nz, nx), dtype=bool)
    for iz in range(nz):
        z_norm = (iz + 0.5) / nz  # 0 at bottom, 1 at top
        py = min(H_img - 1, max(0, int(round((1.0 - z_norm) * (H_img - 1)))))
        for ix in range(nx):
            x_norm = (ix + 0.5) / nx
            px = min(W_img - 1, max(0, int(round(x_norm * (W_img - 1)))))
            occ[iz, ix] = bool(cut_mask[py, px])

    w_m = tier.width / 1000.0
    h_m = tier.height / 1000.0
    ht = (PAPER_THICK / 1000.0) * 0.5

    # Only emit vertices used by occupied cells
    front_vid = {}
    back_vid = {}
    verts = []
    uvs = []
    faces = []

    def get_v(is_front: bool, ix: int, iz: int) -> int:
        table = front_vid if is_front else back_vid
        key = (ix, iz)
        if key not in table:
            x = (ix / nx - 0.5) * w_m
            z = (iz / nz) * h_m
            y = +ht if is_front else -ht
            u = ix / nx
            v = iz / nz  # OBJ v=0 bottom, v=1 top
            verts.append((x, y, z))
            uvs.append((u, v))
            table[key] = len(verts)  # 1-based OBJ index
        return table[key]

    for iz in range(nz):
        for ix in range(nx):
            if not occ[iz, ix]:
                continue
            # Front face (+Y normal): CCW when viewed from +Y -> (ix,iz), (ix+1,iz), (ix+1,iz+1), (ix,iz+1)?
            # Wait: (v1-v0)x(v2-v0) = (+x)x(+z) = -Y! So for +Y normal use (ix,iz), (ix,iz+1), (ix+1,iz+1), (ix+1,iz)!
            f00 = get_v(True, ix, iz)
            f10 = get_v(True, ix + 1, iz)
            f11 = get_v(True, ix + 1, iz + 1)
            f01 = get_v(True, ix, iz + 1)
            faces.append((f00, f01, f11))
            faces.append((f00, f11, f10))

            # Back face (-Y normal): (+x)x(+z) = -Y -> (b00, b10, b11), (b00, b11, b01)
            b00 = get_v(False, ix, iz)
            b10 = get_v(False, ix + 1, iz)
            b11 = get_v(False, ix + 1, iz + 1)
            b01 = get_v(False, ix, iz + 1)
            faces.append((b00, b10, b11))
            faces.append((b00, b11, b01))

            # Clean closed side rim edges around outer perimeter & archways (looks like real solid cardstock!)
            if ix == 0 or not occ[iz, ix - 1]:
                faces.append((b00, b01, f01)); faces.append((b00, f01, f00))
            if ix == nx - 1 or not occ[iz, ix + 1]:
                faces.append((f10, f11, b11)); faces.append((f10, b11, b10))
            if iz == 0 or not occ[iz - 1, ix]:
                faces.append((b00, f00, f10)); faces.append((b00, f10, b10))
            if iz == nz - 1 or not occ[iz + 1, ix]:
                faces.append((f01, b01, b11)); faces.append((f01, b11, f11))

    with open(obj_path, "w") as f:
        f.write(f"# Upright orthogonal Temple tier: {tier.code}\n")
        for x, y, z in verts:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for u, v in uvs:
            f.write(f"vt {u:.5f} {v:.5f}\n")
        for a, b, c in faces:
            f.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
    return len(verts), len(faces)


def write_box_quad_obj(obj_path: str, x0_mm: float, x1_mm: float, y0_mm: float, y1_mm: float,
                       z0_mm: float, z1_mm: float, flip_u: bool = False, flip_v: bool = False):
    """Write a clean UV-mapped thin rectangular 3D panel OBJ (meters)."""
    x0, x1 = x0_mm / 1000.0, x1_mm / 1000.0
    y0, y1 = y0_mm / 1000.0, y1_mm / 1000.0
    z0, z1 = z0_mm / 1000.0, z1_mm / 1000.0
    verts = [
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),  # 1..4 top (+Z)
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),  # 5..8 bottom (-Z)
    ]
    u0, u1 = (1.0, 0.0) if flip_u else (0.0, 1.0)
    v_top, v_bot = (0.0, 1.0) if flip_v else (1.0, 0.0)
    uvs = [
        (u0, v_top), (u1, v_top), (u1, v_bot), (u0, v_bot),
        (u0, v_top), (u1, v_top), (u1, v_bot), (u0, v_bot),
    ]
    faces = [
        # Top (+Z normal): (x0,y1)->(x1,y1)->(x1,y0)->(x0,y0) => (4,3,2), (4,2,1)
        (4, 3, 2), (4, 2, 1),
        # Bottom (-Z normal)
        (5, 6, 7), (5, 7, 8),
        # 4 narrow sides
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


def prepare_roofs_and_ramps():
    """Extract rich coffered limestone/cedar/lapis textures & OBJ meshes for all 6 roofs and 4 ramps."""
    src = Image.open(os.path.join(ASSETS_RAW, "art_v3_terrace_masonry.png")).convert("RGB")
    src = ImageEnhance.Color(src).enhance(1.10)
    sw, sh = src.size

    # 1. Coffered cedar & limestone roof tile crop (square rich tile with lapis-gold trim!)
    # Top-left coffered panel + lapis trim spans cleanly across [0..512, 0..512]
    roof_tile = src.crop((0, 0, int(sw * 0.66), int(sh * 0.50)))

    # 2. Carved limestone stair-tread texture crop for the 4 3-4-5 ceremonial stone ramps!
    # Look at the clean horizontal carved stair treads in art_v3_terrace_masonry.png at y in [0.18..0.38], x in [0.18..0.32]
    # Better: compose a crisp repeating carved stone step & lapis-bordered ramp texture!
    step_strip = src.crop((int(sw * 0.195), int(sh * 0.21), int(sw * 0.305), int(sh * 0.44)))
    ramp_W = int(round(16.0 * PX_PER_MM))
    ramp_H = int(round(DRIVE_L * PX_PER_MM))
    ramp_img = Image.new("RGB", (ramp_W, ramp_H), (222, 192, 138))
    # Tile carved horizontal steps vertically along the 30mm ramp
    tile_r = step_strip.resize((ramp_W - 24, ramp_H // 2), Image.Resampling.LANCZOS)
    ramp_img.paste(tile_r, (12, 0))
    ramp_img.paste(tile_r, (12, ramp_H // 2))
    rdraw = ImageDraw.Draw(ramp_img)
    # Royal lapis-lazuli & gold stone parapet borders on both left & right edges of each stone ramp
    rdraw.rectangle([0, 0, 11, ramp_H - 1], fill=(198, 162, 104), outline=(92, 68, 38), width=2)
    rdraw.rectangle([ramp_W - 12, 0, ramp_W - 1, ramp_H - 1], fill=(198, 162, 104), outline=(92, 68, 38), width=2)
    rdraw.rectangle([3, 4, 8, ramp_H - 5], fill=(38, 66, 138))
    rdraw.rectangle([ramp_W - 9, 4, ramp_W - 4, ramp_H - 5], fill=(38, 66, 138))
    # Crisp carved step shadow lines
    for s in range(1, 10):
        sy = int(round(s * ramp_H / 10.0))
        rdraw.line([(12, sy), (ramp_W - 13, sy)], fill=(125, 92, 52), width=2)
        rdraw.line([(12, sy + 2), (ramp_W - 13, sy + 2)], fill=(246, 226, 180), width=1)
    ramp_img.save(os.path.join(ASSETS_PROC, "tex_ramp_drive.png"))
    ramp_img.save(os.path.join(ASSETS_PROC, "mj_ramp_drive.png"))

    tiers_by_id = {t.id: t for t in TIERS}
    # Generate roof textures & exact rectangular OBJ meshes (local frame: X in [-w/2, +w/2], Y in [0, dy], Z in [-ht, +ht])
    for roof in ROOFS:
        t_r = tiers_by_id[roof.rear_tier_id]
        t_f = tiers_by_id[roof.front_tier_id]
        dy = abs(t_f.y_pos - t_r.y_pos)
        rw_px = int(round(roof.width_x * PX_PER_MM))
        rh_px = int(round(dy * PX_PER_MM))
        rt = roof_tile.resize((rw_px, rh_px), Image.Resampling.LANCZOS)
        # Add crisp gilded-lapis architectural parapet border around each roof deck
        dr = ImageDraw.Draw(rt)
        dr.rectangle([0, 0, rw_px - 1, rh_px - 1], outline=(110, 78, 38), width=4)
        dr.rectangle([6, 6, rw_px - 7, rh_px - 7], outline=(36, 62, 134), width=5)
        dr.rectangle([13, 13, rw_px - 14, rh_px - 14], outline=(212, 174, 86), width=3)
        rt.save(os.path.join(ASSETS_PROC, f"tex_roof_{roof.code}.png"))
        rt.save(os.path.join(ASSETS_PROC, f"mj_roof_{roof.code}.png"))

        for side in ("L", "R"):
            obj_p = os.path.join(ASSETS_MESH, f"roof_{roof.code}_{side}.obj")
            write_box_quad_obj(
                obj_p,
                -0.5 * roof.width_x, +0.5 * roof.width_x,
                0.0, dy,
                -0.5 * PAPER_THICK, +0.5 * PAPER_THICK,
            )

    # Ramp OBJ meshes (local frame: X in [-w/2, +w/2], Y in [0, DRIVE_L] along ramp from base hinge to wall tip!)
    for rmp in RAMPS:
        obj_p = os.path.join(ASSETS_MESH, f"ramp_{rmp.code}.obj")
        write_box_quad_obj(
            obj_p,
            -0.5 * rmp.width_x, +0.5 * rmp.width_x,
            0.0, DRIVE_L,
            -0.5 * PAPER_THICK, +0.5 * PAPER_THICK,
        )
    print("Coffered limestone/cedar roof & carved stone ramp textures + OBJs generated.")


def prepare_base_spread_and_covers():
    """Compose the museum-grade 210x297mm Portrait A4 Courtyard Spread & 210x148.5mm Luxury A5 Covers."""
    W = int(round(A4_W * PX_PER_MM))    # 2520 px (210 mm)
    H = int(round(A4_H * PX_PER_MM))    # 3564 px (297 mm)
    half_H = H // 2                     # 1782 px (148.5 mm)

    # ------------------------------------------------------------------
    # 1. INTERIOR A4 PORTRAIT COURTYARD SPREAD (210 x 297 mm, horizontal spine at Y=0)
    # ------------------------------------------------------------------
    floor_raw = Image.open(os.path.join(ASSETS_RAW, "art_floor_courtyard.png")).convert("RGB")
    masonry_raw = Image.open(os.path.join(ASSETS_RAW, "art_v3_terrace_masonry.png")).convert("RGB")

    # Warm, luminous tiled limestone courtyard background (rich inlaid flags, zero harsh white!)
    spread = Image.new("RGB", (W, H), (236, 222, 192))
    # Place rotated/fitted rich courtyard pavement in center + subtly warm-tiled masonry border
    fl_tile = floor_raw.resize((W - 140, int(H * 0.72)), Image.Resampling.LANCZOS)
    fl_tile = ImageEnhance.Color(fl_tile).enhance(1.08)
    fl_tile = ImageEnhance.Brightness(fl_tile).enhance(1.03)
    # Tile subtle golden-limestone base across full sheet first
    ms_small = masonry_raw.resize((W // 2, W // 2), Image.Resampling.LANCZOS)
    ms_soft = Image.blend(ms_small, Image.new("RGB", ms_small.size, (238, 224, 196)), 0.58)
    for ty in range(0, H, ms_soft.size[1]):
        for tx in range(0, W, ms_soft.size[0]):
            spread.paste(ms_soft, (tx, ty))
    # Composite warm marble courtyard pavement cleanly in the central temple precinct
    spread.paste(fl_tile, (70, int(H * 0.10)))

    draw = ImageDraw.Draw(spread)
    # Exquisite royal lapis-lazuli & burnished antique gold architectural perimeter border
    navy_lapis = (30, 54, 118)
    gold_dark = (146, 108, 42)
    gold_bright = (212, 174, 86)
    ink_sepia = (56, 38, 22)

    draw.rectangle([28, 28, W - 29, H - 29], outline=gold_dark, width=6)
    draw.rectangle([42, 42, W - 43, H - 43], outline=navy_lapis, width=14)
    draw.rectangle([60, 60, W - 61, H - 61], outline=gold_bright, width=5)
    draw.rectangle([70, 70, W - 71, H - 71], outline=gold_dark, width=3)

    # Corner royal lapis-and-gold rosette medallions
    for cx, cy in [(52, 52), (W - 53, 52), (52, H - 53), (W - 53, H - 53)]:
        draw.ellipse([cx - 28, cy - 28, cx + 28, cy + 28], fill=navy_lapis, outline=gold_bright, width=4)
        draw.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=gold_bright, outline=gold_dark, width=2)

    # Golden ceremonial processional runner axis running vertically down the center (X = 0)
    cx_px = W // 2
    runner_w = int(round(22.0 * PX_PER_MM))
    y_sanct_px = int(round((HALF_H - 58.0) * PX_PER_MM))
    y_cart_top = int(round((HALF_H + 58.0) * PX_PER_MM))
    draw.rectangle([cx_px - runner_w, y_sanct_px, cx_px + runner_w, y_cart_top],
                   fill=(228, 206, 162), outline=gold_dark, width=3)
    draw.rectangle([cx_px - runner_w + 14, y_sanct_px + 8, cx_px + runner_w - 14, y_cart_top - 8],
                   outline=navy_lapis, width=4)

    # Subtle inlaid Temple Precinct Sanctuary dais behind T1 (Y in [-132, -48] mm — visible from aerial & rear!)
    y_top_frame0 = int(round((HALF_H - 134.0) * PX_PER_MM))
    y_top_frame1 = int(round((HALF_H - 102.0) * PX_PER_MM))
    draw.rectangle([120, y_top_frame0, W - 120, y_top_frame1], fill=(246, 238, 220), outline=gold_dark, width=4)
    draw.rectangle([132, y_top_frame0 + 10, W - 132, y_top_frame1 - 10], outline=navy_lapis, width=3)
    f_hdr = load_font(56, bold=True)
    f_sub = load_font(34, italic=True)
    draw_centered_text(draw, cx_px, y_top_frame0 + 52, "THE THIRD TEMPLE  \u00b7  MOUNT MORIAH", f_hdr, navy_lapis)
    draw_centered_text(draw, cx_px, y_top_frame0 + 132,
                       "Inner Sanctuary  \u2022  Grand Porch (Ulam)  \u2022  Great Horned Altar  \u2022  Monumental East Gate  \u2022  Processional Steps",
                       f_sub, ink_sepia)
    draw_centered_text(draw, cx_px, y_top_frame0 + 198,
                       "180\u00b0 Upright Architectural Pop-Up  \u00b7  100% Glue-Free Tab-and-Slot Engineering  \u00b7  ISO A4",
                       load_font(28, bold=False), gold_dark)

    # Grand Illuminated Psalm 122:1 (NRSVue) Scripture Cartouche in Lower Foreground (Y in [+60, +134] mm)
    y_c0 = int(round((HALF_H + 62.0) * PX_PER_MM))
    y_c1 = int(round((HALF_H + 134.0) * PX_PER_MM))
    draw.rectangle([118, y_c0, W - 118, y_c1], fill=(248, 241, 224), outline=gold_dark, width=5)
    draw.rectangle([132, y_c0 + 12, W - 132, y_c1 - 12], outline=navy_lapis, width=6)
    draw.rectangle([144, y_c0 + 22, W - 144, y_c1 - 22], outline=gold_bright, width=3)

    # Decorative gilded divider stars inside cartouche
    f_ref = load_font(48, bold=True)
    f_v1 = load_font(62, italic=True)
    f_v2 = load_font(68, bold=True, italic=True)
    f_tr = load_font(36, bold=False)

    draw_centered_text(draw, cx_px, y_c0 + 78, "P S A L M   1 2 2 : 1", f_ref, navy_lapis)
    draw.line([(cx_px - 340, y_c0 + 158), (cx_px + 340, y_c0 + 158)], fill=gold_bright, width=4)
    draw_centered_text(draw, cx_px, y_c0 + 218, f"\u201c{PSALM_LINE_1}", f_v1, ink_sepia)
    draw_centered_text(draw, cx_px, y_c0 + 318, f"{PSALM_LINE_2}\u201d", f_v2, navy_lapis)
    draw.line([(cx_px - 220, y_c0 + 444), (cx_px + 220, y_c0 + 444)], fill=gold_bright, width=3)
    draw_centered_text(draw, cx_px, y_c0 + 480, "\u2014 New Revised Standard Version Updated Edition (NRSVue) \u2014", f_tr, gold_dark)
    draw_centered_text(draw, cx_px, y_c0 + 574, "N  \u2191  NORTH (SANCTUARY)   \u00b7   SOUTH (EAST GATE APPROACH)  \u2193  S",
                       load_font(28, bold=True), (110, 86, 54))

    spread.save(os.path.join(ASSETS_PROC, "tex_spread_full.png"))
    # Split cleanly at horizontal midline (Y = 0): Back (top half, Y < 0) & Front (bottom half, Y > 0)
    spread_back = spread.crop((0, 0, W, half_H))
    spread_front = spread.crop((0, half_H, W, H))
    spread_back.save(os.path.join(ASSETS_PROC, "tex_spread_back.png"))
    spread_front.save(os.path.join(ASSETS_PROC, "tex_spread_front.png"))
    spread_back.save(os.path.join(ASSETS_PROC, "mj_spread_back.png"))
    spread_front.save(os.path.join(ASSETS_PROC, "mj_spread_front.png"))

    # ------------------------------------------------------------------
    # 2. LUXURY ILLUMINATED LANDSCAPE A5 FRONT & BACK COVERS (210 x 148.5 mm each)
    # ------------------------------------------------------------------
    fc_W, fc_H = W, half_H  # 2520 x 1782 px (Landscape A5!)
    fc = Image.new("RGB", (fc_W, fc_H), (19, 34, 74))
    # Subtle royal twilight-sapphire vertical gradient
    grad = np.zeros((fc_H, fc_W, 3), dtype=np.uint8)
    yy = np.linspace(0.0, 1.0, fc_H)[:, None]
    grad[:, :, 0] = np.clip(16 + 22 * yy, 0, 255).astype(np.uint8)
    grad[:, :, 1] = np.clip(30 + 34 * yy, 0, 255).astype(np.uint8)
    grad[:, :, 2] = np.clip(68 + 44 * yy, 0, 255).astype(np.uint8)
    fc = Image.fromarray(grad)

    # Frame the glowing Temple Mount front cover artwork in an arched golden-lapis medallion!
    cov_art = Image.open(os.path.join(ASSETS_RAW, "art_front_cover.png")).convert("RGB")
    cov_art = ImageEnhance.Color(cov_art).enhance(1.18)
    cov_art = ImageEnhance.Contrast(cov_art).enhance(1.08)
    # Crop rich temple focal region & softly warm-tint the white sky into luminous antique golden parchment!
    aw, ah = cov_art.size
    art_crop = cov_art.crop((int(aw * 0.10), int(ah * 0.18), int(aw * 0.90), int(ah * 0.85)))
    # Replace pure-white outer glow with warm golden-parchment sunlit halo so there is zero harsh white box on sapphire cover
    ca = np.array(art_crop, dtype=np.float32)
    # Subtle golden warm glaze across bright sky pixels
    lum = ca.mean(axis=2, keepdims=True) / 255.0
    glaze = np.clip((lum - 0.78) / 0.22, 0.0, 1.0)
    warm_gold = np.array([[[246.0, 226.0, 174.0]]], dtype=np.float32)
    ca = ca * (1.0 - 0.65 * glaze) + warm_gold * (0.65 * glaze)
    art_crop = Image.fromarray(np.clip(ca, 0, 255).astype(np.uint8))
    box_w, box_h = int(fc_W * 0.56), int(fc_H * 0.44)
    art_fit = art_crop.resize((box_w, box_h), Image.Resampling.LANCZOS)
    ax0 = (fc_W - box_w) // 2
    ay0 = int(fc_H * 0.25)

    fcd = ImageDraw.Draw(fc)
    # Ornate burnished-gold & royal-lapis manuscript cover border
    fcd.rectangle([38, 38, fc_W - 39, fc_H - 39], outline=gold_bright, width=8)
    fcd.rectangle([58, 58, fc_W - 59, fc_H - 59], outline=(168, 130, 56), width=4)
    fcd.rectangle([76, 76, fc_W - 77, fc_H - 77], outline=gold_bright, width=3)
    for cx, cy in [(68, 68), (fc_W - 69, 68), (68, fc_H - 69), (fc_W - 69, fc_H - 69)]:
        fcd.ellipse([cx - 32, cy - 32, cx + 32, cy + 32], fill=(28, 48, 98), outline=gold_bright, width=5)
        fcd.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=gold_bright)

    # Illuminated gilded inner frame around the Temple artwork
    fcd.rectangle([ax0 - 16, ay0 - 16, ax0 + box_w + 16, ay0 + box_h + 16], fill=(32, 54, 108), outline=gold_bright, width=6)
    fc.paste(art_fit, (ax0, ay0))
    fcd.rectangle([ax0, ay0, ax0 + box_w, ay0 + box_h], outline=(238, 206, 128), width=4)

    # Gilded calligraphy header & Psalm 122:1 footer on Front Cover
    gold_text = (245, 220, 152)
    cream_text = (252, 246, 232)
    draw_centered_text(fcd, fc_W // 2, 122, "THE THIRD TEMPLE", load_font(104, bold=True), gold_text)
    draw_centered_text(fcd, fc_W // 2, 248, "AN ARCHITECTURAL 180\u00b0 POP-UP EDITION", load_font(38, bold=False), (206, 186, 138))
    fcd.line([(fc_W // 2 - 420, 314), (fc_W // 2 + 420, 314)], fill=gold_bright, width=3)

    y_bot = ay0 + box_h + 52
    draw_centered_text(fcd, fc_W // 2, y_bot, f"\u201c{PSALM_LINE_1}", load_font(56, italic=True), cream_text)
    draw_centered_text(fcd, fc_W // 2, y_bot + 78, f"{PSALM_LINE_2}\u201d", load_font(62, bold=True, italic=True), gold_text)
    draw_centered_text(fcd, fc_W // 2, y_bot + 174, f"\u2014  {PSALM_REF}  \u2014", load_font(38, bold=True), (196, 178, 136))

    fc.save(os.path.join(ASSETS_PROC, "tex_front_cover.png"))
    fc.save(os.path.join(ASSETS_PROC, "mj_front_cover.png"))

    # Matching Royal-Sapphire & Gold Back Cover (colophon & seal)
    bc = Image.fromarray(grad.copy())
    bcd = ImageDraw.Draw(bc)
    bcd.rectangle([38, 38, fc_W - 39, fc_H - 39], outline=gold_bright, width=8)
    bcd.rectangle([58, 58, fc_W - 59, fc_H - 59], outline=(168, 130, 56), width=4)
    # Central architectural seal medallion
    sx, sy = fc_W // 2, fc_H // 2 - 40
    bcd.ellipse([sx - 230, sy - 230, sx + 230, sy + 230], fill=(26, 44, 92), outline=gold_bright, width=6)
    bcd.ellipse([sx - 202, sy - 202, sx + 202, sy + 202], outline=(198, 162, 78), width=3)
    draw_centered_text(bcd, sx, sy - 96, "THE", load_font(44, bold=True), (210, 188, 136))
    draw_centered_text(bcd, sx, sy - 38, "THIRD TEMPLE", load_font(52, bold=True), gold_text)
    bcd.line([(sx - 130, sy + 36), (sx + 130, sy + 36)], fill=gold_bright, width=3)
    draw_centered_text(bcd, sx, sy + 64, "PSALM 122:1", load_font(42, bold=True), cream_text)
    draw_centered_text(bcd, sx, sy + 120, "NRSVue", load_font(34, italic=True), (196, 178, 136))

    draw_centered_text(bcd, sx, fc_H - 280, "180\u00b0 Upright Orthogonal Pop-Up Card  \u00b7  100% Glue-Free Tab-and-Slot",
                       load_font(38, bold=True), gold_text)
    draw_centered_text(bcd, sx, fc_H - 210, "ISO A4 Open (210 \u00d7 297 mm)  \u00b7  ISO A5 Folded (210 \u00d7 148.5 mm)  \u00b7  MuJoCo Verified",
                       load_font(32, italic=True), (196, 178, 136))
    bc.save(os.path.join(ASSETS_PROC, "tex_back_cover.png"))
    bc.save(os.path.join(ASSETS_PROC, "mj_back_cover.png"))

    # Generate exact Base & Cover OBJ meshes (meters)
    # Viewing from +Y toward -Y has +X on LEFT and -X on RIGHT -> flip_u=True makes text read cleanly left-to-right!
    write_box_quad_obj(os.path.join(ASSETS_MESH, "base_page_back.obj"),
                       -HALF_W, HALF_W, -HALF_H, 0.0, -PAPER_THICK, 0.0, flip_u=True, flip_v=False)
    write_box_quad_obj(os.path.join(ASSETS_MESH, "base_page_front.obj"),
                       -HALF_W, HALF_W, 0.0, HALF_H, -PAPER_THICK, 0.0, flip_u=True, flip_v=False)
    # Outer cover sleeve: when closed upright (theta=0°), front cover faces +Y with outer edge (+148.5) at TOP (v=1) -> flip_v=True!
    write_box_quad_obj(os.path.join(ASSETS_MESH, "base_cover_back.obj"),
                       -HALF_W, HALF_W, -HALF_H, 0.0, -2.2 * PAPER_THICK, -1.1 * PAPER_THICK, flip_u=False, flip_v=False)
    write_box_quad_obj(os.path.join(ASSETS_MESH, "base_cover_front.obj"),
                       -HALF_W, HALF_W, 0.0, HALF_H, -2.2 * PAPER_THICK, -1.1 * PAPER_THICK, flip_u=True, flip_v=True)
    print("Illuminated Portrait A4 courtyard spread & Royal-Sapphire Landscape A5 covers generated.")


def main():
    prepare_base_spread_and_covers()
    for t in TIERS:
        prepare_tier_artwork(t)
    prepare_roofs_and_ramps()
    print("ALL V3 MUSEUM-GRADE UPRIGHT ORTHOGONAL 180° ASSETS PREPARED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
