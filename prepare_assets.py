"""Prepare high-resolution textures, alpha cutout masks, and UV-mapped 3D OBJ
meshes for the 180-degree Third Temple Pop-Up Card (MuJoCo + print cutouts).
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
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
    draw, cx, y, pre, sc_word, post, font_main, font_sc_cap, font_sc_small,
    fill, shadow_fill=None, shadow_offset=(2, 2),
):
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


def build_base_and_backdrop_textures():
    """Compose textures for 180-degree card:
    - Page A (flat back half of 180-deg spread): Illuminated Jerusalem Dedication & Scripture Page
    - Page B (flat front half of 180-deg spread): Courtyard Limestone Floor + Psalm 122:1 Stone Plaque
    - Standing Layer 0 (Sky Backdrop, 194 x 124 mm): Golden Dawn Jerusalem Sky + Psalm 122:1 Arch
    - Outer Front Cover & Back Cover
    """
    W, H = 2480, 1754  # 300 DPI for 210 x 148.5 mm

    lapis = (28, 52, 92)
    sepia = (48, 34, 22)
    gold_ink = (152, 112, 38)

    # 1. Standing Layer 0: Golden Dawn Sky Backdrop (194.0 x 124.0 mm -> 2291 x 1465 px at 300 DPI)
    W0, H0 = 2291, 1465
    raw_back = Image.open(os.path.join(RAW_DIR, "art_back_wall.png")).convert("RGB")
    bd_img = center_crop_to_aspect(raw_back, W0, H0)
    bdraw = ImageDraw.Draw(bd_img)

    f_l1 = ImageFont.truetype(FONT_SERIF_ITALIC, 60)
    f_l2 = ImageFont.truetype(FONT_SERIF_BOLD_ITALIC, 66)
    f_sc_cap = ImageFont.truetype(FONT_SERIF_BOLD, 66)
    f_sc_sm = ImageFont.truetype(FONT_SERIF_BOLD, 50)
    f_ref = ImageFont.truetype(FONT_SERIF_REG, 40)

    gold_cream = (252, 243, 218)
    gold_accent = (242, 212, 138)
    deep_shadow = (22, 36, 56)

    draw_centered_text(bdraw, W0 / 2, 102, SCRIPTURE_LINE_1, f_l1, gold_cream, deep_shadow, (3, 3))
    draw_small_caps_line(
        bdraw, W0 / 2, 176,
        SCRIPTURE_LINE_2_PRE, SCRIPTURE_LORD, SCRIPTURE_LINE_2_POST,
        f_l2, f_sc_cap, f_sc_sm, gold_cream, deep_shadow, (3, 3)
    )
    draw_centered_text(bdraw, W0 / 2, 266, SCRIPTURE_REF, f_ref, gold_accent, deep_shadow, (2, 2))
    bdraw.line([(W0 / 2 - 210, 326), (W0 / 2 + 210, 326)], fill=gold_accent, width=3)
    bdraw.ellipse([(W0 / 2 - 6, 320), (W0 / 2 + 6, 332)], fill=gold_accent)

    bd_img.save(os.path.join(PROC_DIR, "tex_backdrop_panel.png"))
    bd_img.convert("RGBA").save(os.path.join(PROC_DIR, "cutout_layer0_backdrop.png"))
    bd_img.resize((1280, 818), Image.Resampling.LANCZOS).save(os.path.join(PROC_DIR, "mj_layer0_backdrop.png"))

    # 2. Page A (Flat Back Half of 180-deg Open Spread): Warm Limestone & Illuminated Dedication
    # Blend subtle sandstone stone texture around perimeter with a clean illuminated parchment tablet
    raw_floor = Image.open(os.path.join(RAW_DIR, "art_floor_courtyard.png")).convert("RGB")
    page_a = center_crop_to_aspect(raw_floor, W, H)
    # Soft warm ivory wash in center-upper area so Page A looks like a refined 180-deg spread partner
    padraw = ImageDraw.Draw(page_a, "RGBA")
    m = 115
    padraw.rectangle([m, m, W - m, H - 150], fill=(249, 243, 230, 232), outline=(165, 126, 52, 255), width=8)
    padraw.rectangle([m + 22, m + 22, W - m - 22, H - 172], outline=(32, 58, 100, 230), width=4)
    # Corner rosettes
    for cx_c in (m + 58, W - m - 58):
        for cy_c in (m + 58, H - 208):
            padraw.ellipse([cx_c - 18, cy_c - 18, cx_c + 18, cy_c + 18], outline=(165, 126, 52, 255), width=3, fill=(242, 224, 178, 255))
            padraw.ellipse([cx_c - 6, cy_c - 6, cx_c + 6, cy_c + 6], fill=(32, 58, 100, 255))

    fa_kicker = ImageFont.truetype(FONT_SERIF_ITALIC, 44)
    fa_title = ImageFont.truetype(FONT_SERIF_BOLD, 76)
    fa_l1 = ImageFont.truetype(FONT_SERIF_ITALIC, 62)
    fa_l2 = ImageFont.truetype(FONT_SERIF_BOLD_ITALIC, 68)
    fa_sc_cap = ImageFont.truetype(FONT_SERIF_BOLD, 68)
    fa_sc_sm = ImageFont.truetype(FONT_SERIF_BOLD, 50)
    fa_ref = ImageFont.truetype(FONT_SERIF_BOLD, 46)
    fa_note = ImageFont.truetype(FONT_SERIF_REG, 36)

    draw_centered_text(padraw, W / 2, 250, "A SONG OF ASCENTS · JERUSALEM", fa_kicker, gold_ink)
    draw_centered_text(padraw, W / 2, 325, CARD_TITLE, fa_title, lapis)
    padraw.line([(W / 2 - 420, 442), (W / 2 + 420, 442)], fill=(165, 126, 52, 255), width=4)
    padraw.polygon([(W / 2, 430), (W / 2 + 12, 442), (W / 2, 454), (W / 2 - 12, 442)], fill=(165, 126, 52, 255))

    draw_centered_text(padraw, W / 2, 505, SCRIPTURE_LINE_1, fa_l1, sepia)
    draw_small_caps_line(
        padraw, W / 2, 592,
        SCRIPTURE_LINE_2_PRE, SCRIPTURE_LORD, SCRIPTURE_LINE_2_POST,
        fa_l2, fa_sc_cap, fa_sc_sm, sepia
    )
    draw_centered_text(padraw, W / 2, 702, SCRIPTURE_REF, fa_ref, gold_ink)

    padraw.line([(W / 2 - 280, 795), (W / 2 + 280, 795)], fill=(185, 150, 82, 220), width=3)
    notes = [
        "Open flat to 180° to raise the six-tier Sanctuary of Ezekiel 40–43:",
        "Processional Steps · Monumental East Gate · Great Horned Altar · Grand Porch (Jachin & Boaz)",
        "Inner Sanctuary (Heikhal & Holy of Holies) · Golden Dawn over Mount Moriah",
    ]
    yy = 845
    for n in notes:
        draw_centered_text(padraw, W / 2, yy, n, fa_note, (72, 58, 42, 255))
        yy += 62

    # Clean light dedication rule lines in lower third (above spine drive tabs)
    for ly in (1150, 1240, 1330):
        padraw.line([(W / 2 - 580, ly), (W / 2 + 580, ly)], fill=(195, 178, 148, 200), width=2)

    page_a.save(os.path.join(PROC_DIR, "tex_page_a_spread.png"))
    page_a.resize((1280, 905), Image.Resampling.LANCZOS).save(os.path.join(PROC_DIR, "mj_page_a_spread.png"))

    # 3. Page B (Flat Front Half of 180-deg Open Spread): Courtyard Limestone Floor + Front Plaque
    floor_img = center_crop_to_aspect(raw_floor, W, H)
    fdraw = ImageDraw.Draw(floor_img, "RGBA")
    px0, py0, px1, py1 = 360, 1375, W - 360, 1685
    fdraw.rectangle([px0, py0, px1, py1], fill=(248, 240, 222, 236), outline=(145, 112, 52, 255), width=6)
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

    # 4. Outer Front Cover (Illuminated Temple vignette + Psalm 122:1 NRSVue)
    raw_cover = Image.open(os.path.join(RAW_DIR, "art_front_cover.png")).convert("RGB")
    cover_img = center_crop_to_aspect(raw_cover, W, H)
    cdraw = ImageDraw.Draw(cover_img)

    fc_title = ImageFont.truetype(FONT_SERIF_BOLD, 68)
    fc_l1 = ImageFont.truetype(FONT_SERIF_ITALIC, 62)
    fc_l2 = ImageFont.truetype(FONT_SERIF_BOLD_ITALIC, 66)
    fc_sc_cap = ImageFont.truetype(FONT_SERIF_BOLD, 66)
    fc_sc_sm = ImageFont.truetype(FONT_SERIF_BOLD, 50)
    fc_ref = ImageFont.truetype(FONT_SERIF_BOLD, 44)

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

    # 5. Outer Back Cover (Colophon for 180-deg Flat-Open Pop-Up Edition)
    back_cover = Image.new("RGB", (W, H), (247, 241, 227))
    bdraw = ImageDraw.Draw(back_cover)
    m1, m2 = 95, 118
    bdraw.rectangle([m1, m1, W - m1, H - m1], outline=(168, 130, 58), width=8)
    bdraw.rectangle([m2, m2, W - m2, H - m2], outline=(32, 58, 100), width=4)

    fb_h = ImageFont.truetype(FONT_SERIF_BOLD, 54)
    fb_sub = ImageFont.truetype(FONT_SERIF_ITALIC, 42)
    fb_body = ImageFont.truetype(FONT_SERIF_REG, 35)
    fb_sm = ImageFont.truetype(FONT_SERIF_ITALIC, 33)

    draw_centered_text(bdraw, W / 2, 300, "THE THIRD TEMPLE — 180° FLAT-OPEN POP-UP EDITION", fb_h, lapis)
    draw_centered_text(bdraw, W / 2, 382, "Inspired by Ezekiel 40–43 & Psalm 122:1 (NRSVue)", fb_sub, gold_ink)
    bdraw.line([(W / 2 - 380, 460), (W / 2 + 380, 460)], fill=(168, 130, 58), width=3)

    lines = [
        "180° Flat-Open 3-4-5 Drive Buttress · Six-Tier Cascading Parallelogram Architecture",
        "Layer 0: Standing Golden Dawn Jerusalem Sky Backdrop (Psalm 122:1 NRSVue)",
        "Layer 1: Inner Sanctuary (Heikhal & Holy of Holies) & Three-Story Side Chambers",
        "Layer 2: Grand Porch (Ulam) with Twin Pillars Jachin & Boaz & Inner Colonnade",
        "Layer 3: Great Horned Altar (Mizbeach), Bronze Laver Pavilions & Olive Trees",
        "Layer 4: Monumental East Gate (Sha’ar HaMizrah) & Outer Wall Ramparts",
        "Layer 5: Ceremonial Processional Steps, Balustrade & 45° Gusset Side Walls",
    ]
    yy = 520
    for ln in lines:
        draw_centered_text(bdraw, W / 2, yy, ln, fb_body, sepia)
        yy += 70

    bdraw.line([(W / 2 - 280, 1065), (W / 2 + 280, 1065)], fill=(168, 130, 58), width=3)
    draw_centered_text(bdraw, W / 2, 1118, "Outer Envelope: ISO 216 A4 (210 × 297 mm open at 180° · 210 × 148.5 mm folded at 0°)", fb_sm, lapis)
    draw_centered_text(bdraw, W / 2, 1182, "Full 0°–180° kinematics & folded containment verified via MuJoCo physics simulation", fb_sm, gold_ink)

    back_cover.save(os.path.join(PROC_DIR, "tex_back_cover.png"))
    back_cover.resize((1280, 905), Image.Resampling.LANCZOS).save(os.path.join(PROC_DIR, "mj_back_cover.png"))
    print("Base spread, backdrop, and cover textures generated.")


def extract_clean_alpha_cutout(
    img_rgb: Image.Image,
    white_thresh: int = 242,
    cut_interior_holes: bool = True,
    min_hole_area_frac: float = 0.008,
):
    arr = np.array(img_rgb)
    is_white = np.all(arr >= white_thresh, axis=2)
    nonwhite = ~is_white
    ys, xs = np.where(nonwhite)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    cropped = arr[y0:y1, x0:x1]
    h, w, _ = cropped.shape

    pad = 2
    padded = np.full((h + pad, w + 2 * pad, 3), 255, dtype=np.uint8)
    padded[pad:, pad:pad + w] = cropped

    pw_white = np.all(padded >= white_thresh, axis=2)
    labeled, num = ndimage.label(pw_white)
    border_labels = set(np.unique(labeled[0, :])) | set(np.unique(labeled[:, 0])) | set(np.unique(labeled[:, -1]))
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

    transparent = transparent[pad:, pad:pad + w]
    opaque = ~transparent
    opaque = ndimage.binary_closing(opaque, iterations=1)
    opaque = ndimage.binary_fill_holes(opaque) if not cut_interior_holes else opaque

    alpha = (opaque.astype(np.uint8) * 255)
    rgba = np.dstack([cropped, alpha])
    return Image.fromarray(rgba, mode="RGBA"), opaque


def write_extruded_grid_obj(
    opaque_mask: np.ndarray,
    width_mm: float,
    height_mm: float,
    thickness_mm: float,
    obj_path: str,
    nx: int = 144,
    nz: int = 92,
):
    mask_img = Image.fromarray((opaque_mask.astype(np.uint8) * 255))
    mask_grid = np.array(mask_img.resize((nx, nz), Image.Resampling.BILINEAR)) > 110
    occ = mask_grid[::-1, :]
    assert occ.any(), f"Empty occupancy grid for {obj_path}"

    w_m = width_mm / 1000.0
    h_m = height_mm / 1000.0
    t_m = thickness_mm / 1000.0
    hy = t_m / 2.0

    verts, uvs = [], []
    vert_idx_front = np.full((nz + 1, nx + 1), -1, dtype=int)
    vert_idx_back = np.full((nz + 1, nx + 1), -1, dtype=int)
    uv_idx = np.full((nz + 1, nx + 1), -1, dtype=int)

    active = np.zeros((nz + 1, nx + 1), dtype=bool)
    active[:-1, :-1] |= occ
    active[:-1, 1:] |= occ
    active[1:, :-1] |= occ
    active[1:, 1:] |= occ

    for iz in range(nz + 1):
        v_coord = iz / nz
        z = v_coord * h_m
        for ix in range(nx + 1):
            if not active[iz, ix]:
                continue
            u_coord = ix / nx
            x = (0.5 - u_coord) * w_m  # Viewer at +Y: +X is LEFT (u=0), -X is RIGHT (u=1)
            verts.append((x, +hy, z))
            vert_idx_front[iz, ix] = len(verts)
            verts.append((x, -hy, z))
            vert_idx_back[iz, ix] = len(verts)
            uvs.append((u_coord, v_coord))
            uv_idx[iz, ix] = len(uvs)

    faces = []
    for iz in range(nz):
        for ix in range(nx):
            if not occ[iz, ix]:
                continue
            f00 = (vert_idx_front[iz, ix], uv_idx[iz, ix])
            f10 = (vert_idx_front[iz, ix + 1], uv_idx[iz, ix + 1])
            f11 = (vert_idx_front[iz + 1, ix + 1], uv_idx[iz + 1, ix + 1])
            f01 = (vert_idx_front[iz + 1, ix], uv_idx[iz + 1, ix])

            b00 = (vert_idx_back[iz, ix], uv_idx[iz, ix])
            b10 = (vert_idx_back[iz, ix + 1], uv_idx[iz, ix + 1])
            b11 = (vert_idx_back[iz + 1, ix + 1], uv_idx[iz + 1, ix + 1])
            b01 = (vert_idx_back[iz + 1, ix], uv_idx[iz + 1, ix])

            faces.append((f00, f10, f11))
            faces.append((f00, f11, f01))
            faces.append((b00, b01, b11))
            faces.append((b00, b11, b10))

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


def write_planar_quad_obj(width_mm: float, height_mm: float, thickness_mm: float, obj_path: str, mode: str):
    """Write UV-mapped cardstock panel OBJs for Page B floor, Page A flat back half, Outer Cover, and L0 Backdrop."""
    w = width_mm / 1000.0
    h = height_mm / 1000.0
    t = thickness_mm / 1000.0
    ht = t / 2.0

    if mode == "page_b_floor":
        # X in [-w/2, +w/2], Y in [0, +h], Z in [-t, 0]; top face Z=0 (+Z normal)
        top = [(w/2, 0, 0), (-w/2, 0, 0), (-w/2, h, 0), (w/2, h, 0)]
        bot = [(w/2, 0, -t), (-w/2, 0, -t), (-w/2, h, -t), (w/2, h, -t)]
        uvs = [(0, 1), (1, 1), (1, 0), (0, 0)]
        f_top = [(0, 1, 2), (0, 2, 3)]
        f_bot = [(4, 7, 6), (4, 6, 5)]
    elif mode == "page_a_spread":
        # Authored in 180-deg flat-open pose: Y in [-h, 0], Z in [-t, 0]; top face Z=0 (+Z normal)
        # Viewer at +Y looking -Y: top-left=(+w/2, -h), top-right=(-w/2, -h), bot-right=(-w/2, 0), bot-left=(+w/2, 0)
        top = [(w/2, -h, 0), (-w/2, -h, 0), (-w/2, 0, 0), (w/2, 0, 0)]
        bot = [(w/2, -h, -t), (-w/2, -h, -t), (-w/2, 0, -t), (w/2, 0, -t)]
        uvs = [(0, 1), (1, 1), (1, 0), (0, 0)]
        f_top = [(0, 1, 2), (0, 2, 3)]
        f_bot = [(4, 7, 6), (4, 6, 5)]
    elif mode == "page_a_outer_cover":
        # Thin outer cover skin mounted on the UNDERSIDE of Page A (z = -t - eps, facing -Z when open at 180 deg,
        # so when Page A rotates +180 deg around -X to close flat at theta=0, this face points +Z UP and reads upright!)
        z0 = -t - 0.00004
        z1 = z0 - 0.00008
        # When rotated +180 deg around -X: (x, y, z) -> (x, -y, -z).
        # So y=0 (spine) stays y=0 (TOP of closed cover, v=1), y=-h becomes y=+h (BOTTOM of closed cover, v=0)!
        # Viewer looking down from +Z with +Y down and +X left: (+w/2, 0) is top-left (u=0, v=1), (-w/2, 0) is top-right (u=1, v=1).
        top = [(w/2, 0, z1), (-w/2, 0, z1), (-w/2, -h, z1), (w/2, -h, z1)]
        bot = [(w/2, 0, z0), (-w/2, 0, z0), (-w/2, -h, z0), (w/2, -h, z0)]
        uvs = [(0, 1), (1, 1), (1, 0), (0, 0)]
        # Outward face is -Z normal on top[] -> (0, 1, 2), (0, 2, 3) check: (0->1)=(-w,0,0), (0->2)=(-w,-h,0), cross = (0,0,+wh) (+Z!) -> flip for -Z!
        f_top = [(0, 2, 1), (0, 3, 2)]
        f_bot = [(4, 5, 6), (4, 6, 7)]
    elif mode == "layer0_backdrop":
        # Vertical standing backdrop in XZ plane: X in [-w/2, +w/2], Y in [-ht, +ht], Z in [0, h]
        top = [(w/2, ht, 0), (-w/2, ht, 0), (-w/2, ht, h), (w/2, ht, h)]
        bot = [(w/2, -ht, 0), (-w/2, -ht, 0), (-w/2, -ht, h), (w/2, -ht, h)]
        uvs = [(0, 0), (1, 0), (1, 1), (0, 1)]
        f_top = [(0, 1, 2), (0, 2, 3)]
        f_bot = [(4, 7, 6), (4, 6, 5)]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    verts = top + bot
    uvs_all = uvs + uvs
    faces = list(f_top) + list(f_bot)
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 0)]:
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
    """Create 45-deg gusset-split textured OBJs for Left & Right side walls (L = 72 mm, H = 18 mm)."""
    sw = SIDE_WALLS[0]
    L_mm, H_mm = sw.y_length, sw.height  # 72.0 x 18.0 mm (aspect 4.0)

    raw_side = Image.open(os.path.join(RAW_DIR, "art_side_colonnade.png")).convert("RGB")
    rgba_side, _ = extract_clean_alpha_cutout(raw_side, white_thresh=244, cut_interior_holes=False)
    w_s, h_s = rgba_side.size
    target_w = int(round(h_s * (L_mm / H_mm)))
    side_rgb = Image.new("RGB", (target_w, h_s), (242, 234, 216))
    raw_crop_rgb = rgba_side.convert("RGB")
    side_rgb.paste(raw_crop_rgb, (0, 0))
    if target_w > w_s:
        rem = target_w - w_s
        side_rgb.paste(raw_crop_rgb.crop((0, 0, rem, h_s)), (w_s, 0))
    side_rgb.save(os.path.join(PROC_DIR, "tex_side_colonnade.png"))
    side_rgb.resize((1024, 256), Image.Resampling.LANCZOS).save(os.path.join(PROC_DIR, "mj_side_colonnade.png"))

    L = L_mm / 1000.0
    H = H_mm / 1000.0
    ht = (PAPER_THICKNESS_MM / 1000.0) / 2.0

    def save_poly_yz(poly_yz, path):
        n = len(poly_yz)
        verts, uvs = [], []
        for sgn in (+1, -1):
            for y, z in poly_yz:
                verts.append((sgn * ht, y, z))
                uvs.append((y / L, z / H))
        faces = []
        for i in range(1, n - 1):
            faces.append((0, i, i + 1))
            faces.append((n, n + i + 1, n + i))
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

    save_poly_yz([(0.0, 0.0), (L, 0.0), (L, H), (H, H)], os.path.join(MESH_DIR, "side_wall_front.obj"))
    save_poly_yz([(0.0, 0.0), (H, H), (0.0, H)], os.path.join(MESH_DIR, "side_wall_back.obj"))
    print(f"Side wall gusset OBJs generated ({L_mm} x {H_mm} mm).")


def build_all_meshes():
    # Standing Layer 0 (Sky Backdrop)
    l0 = LAYERS[0]
    write_planar_quad_obj(l0.width, l0.h_total, PAPER_THICKNESS_MM, os.path.join(MESH_DIR, f"{l0.code}.obj"), mode="layer0_backdrop")
    print(f"  {l0.code:18s}: planar mesh W={l0.width}mm, H={l0.h_total}mm")

    # Sculpted Layers 1..5
    for layer in LAYERS[1:]:
        raw_path = os.path.join(RAW_DIR, layer.art_file)
        img = Image.open(raw_path).convert("RGB")
        rgba, opaque = extract_clean_alpha_cutout(
            img,
            white_thresh=layer.white_thresh,
            cut_interior_holes=layer.cut_interior_holes,
            min_hole_area_frac=layer.min_hole_area_frac,
        )
        rgba.save(os.path.join(PROC_DIR, f"cutout_{layer.code}.png"))

        arr_rgb = np.array(rgba.convert("RGB"))
        arr_a = np.array(rgba)[:, :, 3]
        bg_color = np.array([224, 206, 172], dtype=np.uint8)
        tex_img = Image.fromarray(np.where(arr_a[:, :, None] > 128, arr_rgb, bg_color), mode="RGB")
        tw, th = tex_img.size
        scale = min(1.0, 1024 / max(tw, th))
        tex_img.resize((int(tw * scale), int(th * scale)), Image.Resampling.LANCZOS).save(
            os.path.join(PROC_DIR, f"mj_{layer.code}.png")
        )

        obj_path = os.path.join(MESH_DIR, f"{layer.code}.obj")
        nv, nf = write_extruded_grid_obj(opaque, layer.width, layer.h_total, PAPER_THICKNESS_MM, obj_path)
        print(f"  {layer.code:18s}: cutout={rgba.size}, mesh=({nv} verts, {nf} tris), W={layer.width}mm, H={layer.h_total}mm")

    # Base A4 panels (Page B floor, Page A flat spread, Outer Front Cover)
    write_planar_quad_obj(FOLDED_WIDTH_MM, FOLDED_LENGTH_MM, PAPER_THICKNESS_MM, os.path.join(MESH_DIR, "base_floor.obj"), mode="page_b_floor")
    write_planar_quad_obj(FOLDED_WIDTH_MM, FOLDED_LENGTH_MM, PAPER_THICKNESS_MM, os.path.join(MESH_DIR, "base_page_a.obj"), mode="page_a_spread")
    write_planar_quad_obj(FOLDED_WIDTH_MM, FOLDED_LENGTH_MM, PAPER_THICKNESS_MM, os.path.join(MESH_DIR, "base_outer_cover.obj"), mode="page_a_outer_cover")
    write_side_wall_gusset_objs()


if __name__ == "__main__":
    build_base_and_backdrop_textures()
    build_all_meshes()
    print("ALL 180-DEGREE ASSETS & 3D MESHES PREPARED SUCCESSFULLY!")
