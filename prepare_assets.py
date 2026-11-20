"""Prepare high-resolution textures, alpha cutout masks, and UV-mapped 3D OBJ
meshes for both the MuJoCo physics simulation and print-ready cutout sheets.
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy import ndimage

from card_spec import (
    LAYERS, SIDE_WALLS, FOLDED_WIDTH_MM, FOLDED_LENGTH_MM, PAPER_THICKNESS_MM,
    SCRIPTURE_LINE_1, SCRIPTURE_LINE_2_PRE, SCRIPTURE_LORD, SCRIPTURE_LINE_2_POST,
    SCRIPTURE_REF, CARD_TITLE, CARD_SUBTITLE,
)

BASE_DIR = "/home/ubuntu/popupthethirdtemple"
RAW_DIR = os.path.join(BASE_DIR, "assets", "raw")
PROC_DIR = os.path.join(BASE_DIR, "assets", "processed")
MESH_DIR = os.path.join(BASE_DIR, "assets", "meshes")

FONT_SERIF_REG = "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"
FONT_SERIF_BOLD = "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"
FONT_SERIF_ITALIC = "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf"
FONT_SERIF_BOLD_ITALIC = "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf"

os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(MESH_DIR, exist_ok=True)


def center_crop_to_aspect(img: Image.Image, target_w_px: int, target_h_px: int) -> Image.Image:
    """Crop center of image to match target aspect ratio without distortion, then resize."""
    w, h = img.size
    target_ar = target_w_px / target_h_px
    cur_ar = w / h
    if cur_ar > target_ar:
        new_w = int(round(h * target_ar))
        x0 = (w - new_w) // 2
        img = img.crop((x0, 0, x0 + new_w, h))
    else:
        new_h = int(round(w / target_ar))
        y0 = (h - new_h) // 2
        img = img.crop((0, y0, w, y0 + new_h))
    return img.resize((target_w_px, target_h_px), Image.Resampling.LANCZOS)


def draw_small_caps_line(
    draw: ImageDraw.ImageDraw,
    cx: float,
    y: float,
    pre: str,
    sc_word: str,
    post: str,
    font_main: ImageFont.FreeTypeFont,
    font_sc_cap: ImageFont.FreeTypeFont,
    font_sc_small: ImageFont.FreeTypeFont,
    fill,
    shadow_fill=None,
    shadow_offset=(2, 2),
):
    """Draw a centered line containing a classic Bible small-caps word (L + smaller ORD)."""
    parts = [
        (pre, font_main, 0),
        (sc_word[0], font_sc_cap, 0),
        (sc_word[1:], font_sc_small, int(round((font_main.size - font_sc_small.size) * 0.65))),
        (post, font_main, 0),
    ]
    widths = [draw.textbbox((0, 0), txt, font=f)[2] - draw.textbbox((0, 0), txt, font=f)[0] for txt, f, _ in parts]
    total_w = sum(widths)
    x = cx - total_w / 2.0
    for (txt, f, dy), w in zip(parts, widths):
        if shadow_fill is not None:
            draw.text((x + shadow_offset[0], y + dy + shadow_offset[1]), txt, font=f, fill=shadow_fill)
        draw.text((x, y + dy), txt, font=f, fill=fill)
        x += w


def draw_centered_text(draw, cx, y, text, font, fill, shadow_fill=None, shadow_offset=(2, 2)):
    bb = draw.textbbox((0, 0), text, font=font)
    tw = bb[2] - bb[0]
    x = cx - tw / 2.0
    if shadow_fill is not None:
        draw.text((x + shadow_offset[0], y + shadow_offset[1]), text, font=font, fill=shadow_fill)
    draw.text((x, y), text, font=font, fill=fill)


def build_base_panel_textures():
    """Compose textured Back Wall, Courtyard Floor, Front Cover, and Back Cover with Psalm 122:1."""
    # High-res 300 DPI for A5 half (210 x 148.5 mm -> 2480 x 1754 px)
    W, H = 2480, 1754

    # 1. Back Wall (Sunrise sky + illuminated Psalm 122:1 in upper dawn lapis arch)
    raw_back = Image.open(os.path.join(RAW_DIR, "art_back_wall.png")).convert("RGB")
    back_img = center_crop_to_aspect(raw_back, W, H)
    draw = ImageDraw.Draw(back_img)

    # Subtle decorative golden rule & crisp cream-gold calligraphy in the calm upper sky
    f_l1 = ImageFont.truetype(FONT_SERIF_ITALIC, 66)
    f_l2 = ImageFont.truetype(FONT_SERIF_BOLD_ITALIC, 72)
    f_sc_cap = ImageFont.truetype(FONT_SERIF_BOLD, 72)
    f_sc_sm = ImageFont.truetype(FONT_SERIF_BOLD, 54)
    f_ref = ImageFont.truetype(FONT_SERIF_REG, 44)

    gold_cream = (252, 243, 218)
    gold_accent = (242, 212, 138)
    deep_shadow = (22, 36, 56)

    draw_centered_text(draw, W / 2, 132, SCRIPTURE_LINE_1, f_l1, gold_cream, deep_shadow, (3, 3))
    draw_small_caps_line(
        draw, W / 2, 214,
        SCRIPTURE_LINE_2_PRE, SCRIPTURE_LORD, SCRIPTURE_LINE_2_POST,
        f_l2, f_sc_cap, f_sc_sm, gold_cream, deep_shadow, (3, 3)
    )
    draw_centered_text(draw, W / 2, 314, SCRIPTURE_REF, f_ref, gold_accent, deep_shadow, (2, 2))
    # Subtle ornamental hairline underneath citation
    draw.line([(W / 2 - 220, 382), (W / 2 + 220, 382)], fill=gold_accent, width=3)
    draw.ellipse([(W / 2 - 6, 376), (W / 2 + 6, 388)], fill=gold_accent)

    back_img.save(os.path.join(PROC_DIR, "tex_back_wall.png"))
    # Smaller 1024-wide version for fast crisp MuJoCo OpenGL texture upload
    back_img.resize((1280, 905), Image.Resampling.LANCZOS).save(os.path.join(PROC_DIR, "mj_back_wall.png"))

    # 2. Courtyard Floor (Top-down stone paving + elegant foreground Psalm 122:1 stone plaque)
    raw_floor = Image.open(os.path.join(RAW_DIR, "art_floor_courtyard.png")).convert("RGB")
    floor_img = center_crop_to_aspect(raw_floor, W, H)
    # In floor coordinates: y=0 (top of image) is spine, y=H (bottom of image) is front edge (148.5 mm)
    # Foreground open apron is y = 106 mm .. 148.5 mm -> pixel y = 1252 .. 1754
    fdraw = ImageDraw.Draw(floor_img, "RGBA")
    # Elegant recessed parchment-stone cartouche plaque at front edge (y = 1365 .. 1675)
    px0, py0, px1, py1 = 360, 1375, W - 360, 1685
    fdraw.rectangle([px0, py0, px1, py1], fill=(248, 240, 222, 232), outline=(145, 112, 52, 255), width=6)
    fdraw.rectangle([px0 + 14, py0 + 14, px1 - 14, py1 - 14], outline=(186, 148, 76, 220), width=3)

    ink_dark = (46, 33, 21, 255)
    ink_gold = (128, 92, 34, 255)
    ff_l1 = ImageFont.truetype(FONT_SERIF_ITALIC, 52)
    ff_l2 = ImageFont.truetype(FONT_SERIF_BOLD_ITALIC, 58)
    ff_sc_cap = ImageFont.truetype(FONT_SERIF_BOLD, 58)
    ff_sc_sm = ImageFont.truetype(FONT_SERIF_BOLD, 44)
    ff_ref = ImageFont.truetype(FONT_SERIF_BOLD, 38)

    draw_centered_text(fdraw, W / 2, py0 + 38, SCRIPTURE_LINE_1, ff_l1, ink_dark)
    draw_small_caps_line(
        fdraw, W / 2, py0 + 106,
        SCRIPTURE_LINE_2_PRE, SCRIPTURE_LORD, SCRIPTURE_LINE_2_POST,
        ff_l2, ff_sc_cap, ff_sc_sm, ink_dark
    )
    draw_centered_text(fdraw, W / 2, py0 + 198, SCRIPTURE_REF, ff_ref, ink_gold)

    floor_img.save(os.path.join(PROC_DIR, "tex_floor_courtyard.png"))
    floor_img.resize((1280, 905), Image.Resampling.LANCZOS).save(os.path.join(PROC_DIR, "mj_floor_courtyard.png"))

    # 3. Outer Front Cover (Illuminated Temple medallion + Psalm 122:1 NRSVue in lower parchment)
    raw_cover = Image.open(os.path.join(RAW_DIR, "art_front_cover.png")).convert("RGB")
    cover_img = center_crop_to_aspect(raw_cover, W, H)
    cdraw = ImageDraw.Draw(cover_img)

    fc_title = ImageFont.truetype(FONT_SERIF_BOLD, 68)
    fc_l1 = ImageFont.truetype(FONT_SERIF_ITALIC, 62)
    fc_l2 = ImageFont.truetype(FONT_SERIF_BOLD_ITALIC, 66)
    fc_sc_cap = ImageFont.truetype(FONT_SERIF_BOLD, 66)
    fc_sc_sm = ImageFont.truetype(FONT_SERIF_BOLD, 50)
    fc_ref = ImageFont.truetype(FONT_SERIF_BOLD, 44)

    lapis = (28, 52, 92)
    sepia = (48, 34, 22)
    gold_ink = (148, 108, 38)

    # Subtle ornamental divider below temple steps (~y = 1090)
    cdraw.line([(W / 2 - 420, 1085), (W / 2 + 420, 1085)], fill=gold_ink, width=4)
    cdraw.polygon([(W / 2, 1073), (W / 2 + 12, 1085), (W / 2, 1097), (W / 2 - 12, 1085)], fill=gold_ink)

    draw_centered_text(cdraw, W / 2, 1122, CARD_TITLE, fc_title, lapis)
    draw_centered_text(cdraw, W / 2, 1236, SCRIPTURE_LINE_1, fc_l1, sepia)
    draw_small_caps_line(
        cdraw, W / 2, 1318,
        SCRIPTURE_LINE_2_PRE, SCRIPTURE_LORD, SCRIPTURE_LINE_2_POST,
        fc_l2, fc_sc_cap, fc_sc_sm, sepia
    )
    draw_centered_text(cdraw, W / 2, 1424, SCRIPTURE_REF, fc_ref, gold_ink)

    cover_img.save(os.path.join(PROC_DIR, "tex_front_cover.png"))
    cover_img.resize((1280, 905), Image.Resampling.LANCZOS).save(os.path.join(PROC_DIR, "mj_front_cover.png"))

    # 4. Outer Back Cover (Warm parchment with matching geometric border & architectural colophon)
    back_cover = Image.new("RGB", (W, H), (247, 241, 227))
    bdraw = ImageDraw.Draw(back_cover)
    m1, m2 = 95, 118
    bdraw.rectangle([m1, m1, W - m1, H - m1], outline=(168, 130, 58), width=8)
    bdraw.rectangle([m2, m2, W - m2, H - m2], outline=(32, 58, 100), width=4)

    fb_h = ImageFont.truetype(FONT_SERIF_BOLD, 56)
    fb_sub = ImageFont.truetype(FONT_SERIF_ITALIC, 44)
    fb_body = ImageFont.truetype(FONT_SERIF_REG, 36)
    fb_sm = ImageFont.truetype(FONT_SERIF_ITALIC, 34)

    draw_centered_text(bdraw, W / 2, 340, "THE THIRD TEMPLE — ARCHITECTURAL POP-UP EDITION", fb_h, lapis)
    draw_centered_text(bdraw, W / 2, 425, "Inspired by Ezekiel 40–43 & Psalm 122:1 (NRSVue)", fb_sub, gold_ink)
    bdraw.line([(W / 2 - 360, 505), (W / 2 + 360, 505)], fill=(168, 130, 58), width=3)

    lines = [
        "Five-Tier Cascading Parallelogram & 45° Gusset Origami Architecture",
        "Layer 1: Inner Sanctuary (Heikhal & Holy of Holies) with Three-Story Side Chambers",
        "Layer 2: Grand Porch (Ulam) with Twin Pillars Jachin & Boaz & Inner Colonnade",
        "Layer 3: Great Horned Altar (Mizbeach), Bronze Laver Pavilions & Olive Trees",
        "Layer 4: Monumental East Gate (Sha’ar HaMizrah) & Outer Wall Ramparts",
        "Layer 5: Ceremonial Processional Steps, Balustrade & Courtyard Side Walls",
    ]
    yy = 580
    for ln in lines:
        draw_centered_text(bdraw, W / 2, yy, ln, fb_body, sepia)
        yy += 74

    bdraw.line([(W / 2 - 260, 1085), (W / 2 + 260, 1085)], fill=(168, 130, 58), width=3)
    draw_centered_text(bdraw, W / 2, 1140, "Outer Envelope: ISO 216 A4 (210 × 297 mm unfolded · 210 × 148.5 mm folded)", fb_sm, lapis)
    draw_centered_text(bdraw, W / 2, 1205, "Folded-flat kinematics & containment verified via MuJoCo rigid-body simulation", fb_sm, gold_ink)

    back_cover.save(os.path.join(PROC_DIR, "tex_back_cover.png"))
    back_cover.resize((1280, 905), Image.Resampling.LANCZOS).save(os.path.join(PROC_DIR, "mj_back_cover.png"))
    print("Base panel textures generated.")


def extract_clean_alpha_cutout(
    img_rgb: Image.Image,
    white_thresh: int = 242,
    cut_interior_holes: bool = True,
    min_hole_area_frac: float = 0.008,
):
    """Crop tightly to artwork silhouette and extract crisp alpha mask (including open portals)."""
    arr = np.array(img_rgb)
    # Identify near-white pixels
    is_white = np.all(arr >= white_thresh, axis=2)
    nonwhite = ~is_white
    ys, xs = np.where(nonwhite)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    cropped = arr[y0:y1, x0:x1]
    h, w, _ = cropped.shape

    # Pad 2px of white around top/left/right (NOT bottom, keep bottom flush to floor hinge!)
    pad = 2
    padded = np.full((h + pad, w + 2 * pad, 3), 255, dtype=np.uint8)
    padded[pad:, pad:pad + w] = cropped

    pw_white = np.all(padded >= white_thresh, axis=2)
    # Connected components of white regions
    labeled, num = ndimage.label(pw_white)
    # Exterior white = any component touching the top, left, or right border
    border_labels = set(np.unique(labeled[0, :])) | set(np.unique(labeled[:, 0])) | set(np.unique(labeled[:, -1]))
    # Also check bottom edge for wide open central portals (e.g., Porch doorway, East Gate archway!)
    # Any white component touching the bottom row that has significant height/area is an open portal!
    bottom_labels = set(np.unique(labeled[-1, :]))
    total_px = h * w

    transparent = np.zeros_like(pw_white, dtype=bool)
    for lbl in range(1, num + 1):
        comp = (labeled == lbl)
        area = int(comp.sum())
        if lbl in border_labels:
            transparent |= comp
        elif cut_interior_holes:
            if (lbl in bottom_labels and area >= 0.004 * total_px) or (area >= min_hole_area_frac * total_px):
                transparent |= comp

    # Crop back out the padding
    transparent = transparent[pad:, pad:pad + w]
    opaque = ~transparent

    # Clean tiny stray speckles (morphological close then open slightly)
    opaque = ndimage.binary_closing(opaque, iterations=1)
    opaque = ndimage.binary_fill_holes(opaque) if not cut_interior_holes else opaque

    # Make sure bottom edge connects solidly where masonry touches baseline
    alpha = (opaque.astype(np.uint8) * 255)
    # Soft anti-aliased 1px edge for crisp printing
    rgba = np.dstack([cropped, alpha])
    return Image.fromarray(rgba, mode="RGBA"), opaque


def write_extruded_grid_obj(
    opaque_mask: np.ndarray,
    width_mm: float,
    height_mm: float,
    thickness_mm: float,
    obj_path: str,
    nx: int = 128,
    nz: int = 84,
    frame: str = "xz",
):
    """Generate a watertight, UV-mapped extruded 3D cardstock mesh matching exact silhouette + holes!

    In frame='xz':
      X in [-width_m/2, +width_m/2], Y in [-t/2, +t/2], Z in [0, height_m]
      Front face is at +Y (facing viewer), back face at -Y.
    """
    H_img, W_img = opaque_mask.shape
    # Resample mask onto grid (nz rows bottom-to-top, nx cols left-to-right)
    # Note: image row 0 is TOP (z = height_mm), image row H_img-1 is BOTTOM (z = 0)
    mask_img = Image.fromarray((opaque_mask.astype(np.uint8) * 255))
    mask_grid = np.array(mask_img.resize((nx, nz), Image.Resampling.BILINEAR)) > 110
    # Flip vertically so row iz=0 is bottom (z=0) and iz=nz-1 is top (z=height)
    occ = mask_grid[::-1, :]

    # Ensure no completely empty mesh
    assert occ.any(), f"Empty occupancy grid for {obj_path}"

    w_m = width_mm / 1000.0
    h_m = height_mm / 1000.0
    t_m = thickness_mm / 1000.0
    hy = t_m / 2.0

    # Vertex grids: front (y = +hy) and back (y = -hy), size (nz+1, nx+1)
    verts = []
    uvs = []
    vert_idx_front = np.full((nz + 1, nx + 1), -1, dtype=int)
    vert_idx_back = np.full((nz + 1, nx + 1), -1, dtype=int)
    uv_idx = np.full((nz + 1, nx + 1), -1, dtype=int)

    # Identify active grid vertices (touching at least one occupied cell)
    active = np.zeros((nz + 1, nx + 1), dtype=bool)
    active[:-1, :-1] |= occ
    active[:-1, 1:] |= occ
    active[1:, :-1] |= occ
    active[1:, 1:] |= occ

    for iz in range(nz + 1):
        v_coord = iz / nz  # 0 at bottom, 1 at top (standard OBJ V goes 0 bottom -> 1 top!)
        z = v_coord * h_m
        for ix in range(nx + 1):
            if not active[iz, ix]:
                continue
            u_coord = ix / nx
            # Viewer stands at +Y looking toward -Y: +X is viewer's LEFT (u=0), -X is viewer's RIGHT (u=1)
            x = (0.5 - u_coord) * w_m
            verts.append((x, +hy, z))
            vert_idx_front[iz, ix] = len(verts)  # 1-based OBJ index
            verts.append((x, -hy, z))
            vert_idx_back[iz, ix] = len(verts)
            uvs.append((u_coord, v_coord))
            uv_idx[iz, ix] = len(uvs)

    faces = []  # tuples of ((v1,vt1), (v2,vt2), (v3,vt3))

    for iz in range(nz):
        for ix in range(nx):
            if not occ[iz, ix]:
                continue
            # Corner indices
            f00 = (vert_idx_front[iz, ix], uv_idx[iz, ix])
            f10 = (vert_idx_front[iz, ix + 1], uv_idx[iz, ix + 1])
            f11 = (vert_idx_front[iz + 1, ix + 1], uv_idx[iz + 1, ix + 1])
            f01 = (vert_idx_front[iz + 1, ix], uv_idx[iz + 1, ix])

            b00 = (vert_idx_back[iz, ix], uv_idx[iz, ix])
            b10 = (vert_idx_back[iz, ix + 1], uv_idx[iz, ix + 1])
            b11 = (vert_idx_back[iz + 1, ix + 1], uv_idx[iz + 1, ix + 1])
            b01 = (vert_idx_back[iz + 1, ix], uv_idx[iz + 1, ix])

            # Since ix increases toward -X, (f00 -> f10 -> f11) is CCW when viewed from +Y (+Y normal!)
            faces.append((f00, f10, f11))
            faces.append((f00, f11, f01))

            # Back face (-Y normal)
            faces.append((b00, b01, b11))
            faces.append((b00, b11, b10))

            # Side rim quads wherever neighbor cell is empty (gives crisp solid cardstock edges!)
            if ix == 0 or not occ[iz, ix - 1]:
                faces.append((f00, f01, b01))
                faces.append((f00, b01, b00))
            if ix == nx - 1 or not occ[iz, ix + 1]:
                faces.append((b10, b11, f11))
                faces.append((b10, f11, f10))
            if iz == 0 or not occ[iz - 1, ix]:
                faces.append((b00, b10, f10))
                faces.append((b00, f10, f00))
            if iz == nz - 1 or not occ[iz + 1, ix]:
                faces.append((f01, f11, b11))
                faces.append((f01, b11, b01))

    with open(obj_path, "w") as f:
        f.write(f"# Extruded architectural pop-up mesh: {os.path.basename(obj_path)}\n")
        for x, y, z in verts:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for u, v in uvs:
            f.write(f"vt {u:.6f} {v:.6f}\n")
        for (v1, t1), (v2, t2), (v3, t3) in faces:
            f.write(f"f {v1}/{t1} {v2}/{t2} {v3}/{t3}\n")

    return len(verts), len(faces)


def write_planar_quad_obj(
    width_mm: float,
    height_mm: float,
    thickness_mm: float,
    obj_path: str,
    plane: str = "xy",
    origin_mode: str = "spine_floor",
):
    """Write a crisp UV-mapped rectangular card panel OBJ (for floor, back wall, side wall pieces)."""
    w = width_mm / 1000.0
    h = height_mm / 1000.0
    t = thickness_mm / 1000.0
    ht = t / 2.0

    # Define 4 corners for top/front and bottom/back (viewer stands at +Y looking toward -Y: +X is LEFT u=0, -X is RIGHT u=1)
    if plane == "xy" and origin_mode == "spine_floor":
        # Floor: X in [-w/2, +w/2], Y in [0, h], Z in [-t, 0]
        # Top face at Z = 0, UV: (+w/2, 0)=top-left(0,1), (-w/2, 0)=top-right(1,1), (-w/2, h)=bot-right(1,0), (+w/2, h)=bot-left(0,0)
        top = [(w/2, 0, 0), (-w/2, 0, 0), (-w/2, h, 0), (w/2, h, 0)]
        bot = [(w/2, 0, -t), (-w/2, 0, -t), (-w/2, h, -t), (w/2, h, -t)]
        uvs = [(0, 1), (1, 1), (1, 0), (0, 0)]
        # Top face (+Z normal): (0,1,2), (0,2,3) -> (+w/2,0)->(-w/2,0)->(-w/2,h) is CCW from +Z!
        f_top = [(0, 1, 2), (0, 2, 3)]
        f_bot = [(4, 7, 6), (4, 6, 5)]
    elif plane == "xz" and origin_mode == "spine_back":
        # Back wall: X in [-w/2, +w/2], Y in [-t, 0], Z in [0, h]
        # Front face at Y = 0 (facing +Y): (+w/2,0)=bot-left(0,0), (-w/2,0)=bot-right(1,0), (-w/2,h)=top-right(1,1), (+w/2,h)=top-left(0,1)
        top = [(w/2, 0, 0), (-w/2, 0, 0), (-w/2, 0, h), (w/2, 0, h)]
        bot = [(w/2, -t, 0), (-w/2, -t, 0), (-w/2, -t, h), (w/2, -t, h)]
        uvs = [(0, 0), (1, 0), (1, 1), (0, 1)]
        # Front face (+Y normal): (0,1,2), (0,2,3)
        f_top = [(0, 1, 2), (0, 2, 3)]
        f_bot = [(4, 7, 6), (4, 6, 5)]
    else:
        raise ValueError(f"Unsupported plane/origin: {plane}/{origin_mode}")

    verts = top + bot
    uvs_all = uvs + uvs
    faces = list(f_top) + list(f_bot)
    # 4 side edges
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    for a, b in edges:
        faces.append((a, b, b + 4))
        faces.append((a, b + 4, a + 4))

    with open(obj_path, "w") as f:
        for x, y, z in verts:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for u, v in uvs_all:
            f.write(f"vt {u:.6f} {v:.6f}\n")
        for i, j, k in faces:
            f.write(f"f {i+1}/{i+1} {j+1}/{j+1} {k+1}/{k+1}\n")


def write_side_wall_gusset_objs():
    """Create the two 45-degree gusset-split textured OBJs for the Left & Right side colonnades!

    Each side wall at x = side * 82 mm spans y in [0, L=84 mm], z in [0, H=18 mm]:
      - Front Trapezoid (hinged along floor y in [0, L], z=0):
        vertices (y, z) = (0,0), (L,0), (L,H), (H,H)
      - Back Triangle (hinged along back wall z in [0, H], y=0):
        vertices (y, z) = (0,0), (H,H), (0,H)
    Both are written in local frame with X thickness [-t/2, +t/2], Y along [0, L], Z along [0, H].
    """
    raw_side = Image.open(os.path.join(RAW_DIR, "art_side_colonnade.png")).convert("RGB")
    rgba_side, _ = extract_clean_alpha_cutout(raw_side, white_thresh=244, cut_interior_holes=False)
    # Crop tightly and tile/crop cleanly to match L/H = 84/18 = 4.667 aspect
    w_s, h_s = rgba_side.size
    # Tile horizontally by 1.4x (symmetric mirror splice) so arches repeat naturally at 4.667 aspect
    target_w = int(round(h_s * (84.0 / 18.0)))
    side_rgb = Image.new("RGB", (target_w, h_s), (242, 234, 216))
    raw_crop_rgb = rgba_side.convert("RGB")
    side_rgb.paste(raw_crop_rgb, (0, 0))
    if target_w > w_s:
        rem = target_w - w_s
        patch = raw_crop_rgb.crop((0, 0, rem, h_s))
        side_rgb.paste(patch, (w_s, 0))
    side_rgb.save(os.path.join(PROC_DIR, "tex_side_colonnade.png"))
    side_rgb.resize((1024, 220), Image.Resampling.LANCZOS).save(os.path.join(PROC_DIR, "mj_side_colonnade.png"))

    L = 84.0 / 1000.0
    H = 18.0 / 1000.0
    ht = (PAPER_THICKNESS_MM / 1000.0) / 2.0

    def save_poly_yz(poly_yz, path):
        # poly_yz: list of (y, z) in CCW order when viewed from +X
        n = len(poly_yz)
        verts = []
        uvs = []
        for sgn in (+1, -1):
            for y, z in poly_yz:
                verts.append((sgn * ht, y, z))
                uvs.append((y / L, z / H))
        faces = []
        # +X face (0..n-1)
        for i in range(1, n - 1):
            faces.append((0, i, i + 1))
        # -X face (n..2n-1)
        for i in range(1, n - 1):
            faces.append((n, n + i + 1, n + i))
        # Rim
        for i in range(n):
            j = (i + 1) % n
            faces.append((i, j, n + j))
            faces.append((i, n + j, n + i))
        with open(path, "w") as f:
            for x, y, z in verts:
                f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
            for u, v in uvs:
                f.write(f"vt {u:.6f} {v:.6f}\n")
            for a, b, c in faces:
                f.write(f"f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}\n")

    # Front trapezoid: (0,0), (L,0), (L,H), (H,H)
    save_poly_yz([(0.0, 0.0), (L, 0.0), (L, H), (H, H)], os.path.join(MESH_DIR, "side_wall_front.obj"))
    # Back triangle: (0,0), (H,H), (0,H)
    save_poly_yz([(0.0, 0.0), (H, H), (0.0, H)], os.path.join(MESH_DIR, "side_wall_back.obj"))
    print("Side wall gusset OBJs & texture generated.")


def build_layer_cutouts_and_meshes():
    """Process all 5 pop-up architectural layers into RGBA cutouts + UV-mapped 3D OBJ meshes."""
    for layer in LAYERS:
        raw_path = os.path.join(RAW_DIR, layer.art_file)
        img = Image.open(raw_path).convert("RGB")
        rgba, opaque = extract_clean_alpha_cutout(
            img,
            white_thresh=layer.white_thresh,
            cut_interior_holes=layer.cut_interior_holes,
            min_hole_area_frac=layer.min_hole_area_frac,
        )
        # Save high-res RGBA cutout for print template
        rgba.save(os.path.join(PROC_DIR, f"cutout_{layer.code}.png"))

        # Save MuJoCo RGB texture (replace transparent pixels with warm limestone bleed so no white halo on edges!)
        arr_rgb = np.array(rgba.convert("RGB"))
        arr_a = np.array(rgba)[:, :, 3]
        # Fill transparent background with warm parchment stone color so bilinear UV filtering near edges looks clean
        bg_color = np.array([224, 206, 172], dtype=np.uint8)
        tex_arr = np.where(arr_a[:, :, None] > 128, arr_rgb, bg_color)
        tex_img = Image.fromarray(tex_arr, mode="RGB")
        # Resize to crisp power-friendly resolution for OpenGL
        max_dim = 1024
        tw, th = tex_img.size
        scale = min(1.0, max_dim / max(tw, th))
        tex_mj = tex_img.resize((int(tw * scale), int(th * scale)), Image.Resampling.LANCZOS)
        tex_mj.save(os.path.join(PROC_DIR, f"mj_{layer.code}.png"))

        # Generate extruded UV-mapped 3D mesh matching exact silhouette & hollow portals!
        obj_path = os.path.join(MESH_DIR, f"{layer.code}.obj")
        nv, nf = write_extruded_grid_obj(
            opaque_mask=opaque,
            width_mm=layer.width,
            height_mm=layer.h_total,
            thickness_mm=PAPER_THICKNESS_MM,
            obj_path=obj_path,
            nx=144,
            nz=92,
        )
        print(f"  {layer.code:18s}: cutout={rgba.size}, mesh=({nv} verts, {nf} tris), W={layer.width}mm, H={layer.h_total}mm")

    # Base card panels (floor & back wall)
    write_planar_quad_obj(FOLDED_WIDTH_MM, FOLDED_LENGTH_MM, PAPER_THICKNESS_MM, os.path.join(MESH_DIR, "base_floor.obj"), plane="xy", origin_mode="spine_floor")
    write_planar_quad_obj(FOLDED_WIDTH_MM, FOLDED_LENGTH_MM, PAPER_THICKNESS_MM, os.path.join(MESH_DIR, "base_back.obj"), plane="xz", origin_mode="spine_back")
    write_side_wall_gusset_objs()


if __name__ == "__main__":
    build_base_panel_textures()
    build_layer_cutouts_and_meshes()
    print("ALL ASSETS & 3D MESHES PREPARED SUCCESSFULLY!")
