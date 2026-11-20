"""Prepare high-resolution textures, segmented V-fold/W-fold cutouts, and UV-mapped
3D OBJ meshes for the TRUE 180-degree Freestanding 360°-Viewable Third Temple Pop-Up Card.
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from card_spec import (
    VOLUMES, SPREAD_WIDTH_MM, SPREAD_DEPTH_MM, FOLDED_R_MAX_MM, FOLDED_HALF_Y_MM,
    PAPER_THICKNESS_MM,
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


def build_spread_and_cover_textures():
    """Compose the full 297 x 210 mm 180° Landscape Book Spread (Left & Right Courtyard Pages)
    and the Portrait A5 (148.5 x 210 mm) Front & Back Covers!
    """
    # Full spread at 300 DPI: 297 x 210 mm -> 3508 x 2480 px (half page = 1754 x 2480 px)
    W_HALF, H_FULL = 1754, 2480
    W_FULL = W_HALF * 2

    lapis = (28, 52, 92)
    sepia = (48, 34, 22)
    gold_ink = (148, 108, 36)

    # 1. Seamless 297 x 210 mm Temple Mount Courtyard Floor Spread
    raw_floor = Image.open(os.path.join(RAW_DIR, "art_floor_courtyard.png")).convert("RGB")
    spread = center_crop_to_aspect(raw_floor, W_FULL, H_FULL)
    sdraw = ImageDraw.Draw(spread, "RGBA")

    # Refined outer golden + lapis framing border around the entire 297 x 210 mm spread
    bm = 38
    sdraw.rectangle([bm, bm, W_FULL - bm, H_FULL - bm], outline=(168, 128, 52, 255), width=8)
    sdraw.rectangle([bm + 18, bm + 18, W_FULL - bm - 18, H_FULL - bm - 18], outline=(32, 58, 100, 220), width=4)

    # Left & Right Illuminated Courtyard Tablets sitting cleanly OUTSIDE |X| = 64 mm (x in [-142,-72] & [+72,+142] mm)!
    # Map mm -> px: x_px = (x_mm + 148.5) * (W_FULL / 297.0), y_px = (y_mm + 105.0) * (H_FULL / 210.0)
    # Note: y_mm = -105 (West/top of image) .. +105 (East/bottom of image)
    sx = W_FULL / SPREAD_WIDTH_MM
    sy = H_FULL / SPREAD_DEPTH_MM

    def rect_mm(x0, y0, x1, y1):
        return [int(round((x0 + 148.5) * sx)), int(round((y0 + 105.0) * sy)),
                int(round((x1 + 148.5) * sx)), int(round((y1 + 105.0) * sy))]

    # LEFT COURTYARD TABLET (North Wing: x in [-140, -74] mm, y in [-84, +84] mm) — Psalm 122:1 (NRSVue)
    lt = rect_mm(-139.0, -78.0, -73.0, 78.0)
    sdraw.rectangle(lt, fill=(249, 243, 229, 238), outline=(156, 118, 48, 255), width=6)
    sdraw.rectangle([lt[0] + 16, lt[1] + 16, lt[2] - 16, lt[3] - 16], outline=(32, 58, 100, 210), width=3)

    lcx = (lt[0] + lt[2]) / 2.0
    f_k = ImageFont.truetype(FONT_SERIF_ITALIC, 34)
    f_t = ImageFont.truetype(FONT_SERIF_BOLD, 48)
    f_l1 = ImageFont.truetype(FONT_SERIF_ITALIC, 44)
    f_l2 = ImageFont.truetype(FONT_SERIF_BOLD_ITALIC, 46)
    f_sc_c = ImageFont.truetype(FONT_SERIF_BOLD, 46)
    f_sc_s = ImageFont.truetype(FONT_SERIF_BOLD, 34)
    f_ref = ImageFont.truetype(FONT_SERIF_BOLD, 36)
    f_sm = ImageFont.truetype(FONT_SERIF_REG, 28)

    draw_centered_text(sdraw, lcx, lt[1] + 140, "A SONG OF ASCENTS", f_k, gold_ink)
    draw_centered_text(sdraw, lcx, lt[1] + 205, "PSALM 122:1", f_t, lapis)
    sdraw.line([(lcx - 220, lt[1] + 295), (lcx + 220, lt[1] + 295)], fill=(165, 126, 52, 255), width=3)

    draw_centered_text(sdraw, lcx, lt[1] + 380, "I was glad when", f_l1, sepia)
    draw_centered_text(sdraw, lcx, lt[1] + 445, "they said to me,", f_l1, sepia)
    draw_centered_text(sdraw, lcx, lt[1] + 545, "“Let us go to", f_l2, sepia)
    draw_small_caps_line(sdraw, lcx, lt[1] + 615, "the house of the ", SCRIPTURE_LORD, "!”", f_l2, f_sc_c, f_sc_s, sepia)

    sdraw.line([(lcx - 160, lt[1] + 735), (lcx + 160, lt[1] + 735)], fill=(165, 126, 52, 255), width=3)
    draw_centered_text(sdraw, lcx, lt[1] + 785, "— Psalm 122:1 (NRSVue)", f_ref, gold_ink)

    # Decorative golden olive/compass medallion in lower portion of left tablet
    mc_y = lt[1] + 1190
    sdraw.ellipse([lcx - 110, mc_y - 110, lcx + 110, mc_y + 110], outline=(165, 126, 52, 230), width=4, fill=(244, 233, 206, 220))
    sdraw.ellipse([lcx - 86, mc_y - 86, lcx + 86, mc_y + 86], outline=(32, 58, 100, 180), width=2)
    draw_centered_text(sdraw, lcx, mc_y - 42, "MOUNT", ImageFont.truetype(FONT_SERIF_BOLD, 30), lapis)
    draw_centered_text(sdraw, lcx, mc_y + 2, "MORIAH", ImageFont.truetype(FONT_SERIF_BOLD, 30), gold_ink)
    draw_centered_text(sdraw, lcx, lt[3] - 180, "Ezekiel 40–43 · Jerusalem", f_k, sepia)
    draw_centered_text(sdraw, lcx, lt[3] - 120, "180° Freestanding Sculpture", f_sm, lapis)

    # RIGHT COURTYARD TABLET (South Wing: x in [+73, +139] mm, y in [-78, +78] mm) — Temple Key
    rt = rect_mm(73.0, -78.0, 139.0, 78.0)
    sdraw.rectangle(rt, fill=(249, 243, 229, 238), outline=(156, 118, 48, 255), width=6)
    sdraw.rectangle([rt[0] + 16, rt[1] + 16, rt[2] - 16, rt[3] - 16], outline=(32, 58, 100, 210), width=3)
    rcx = (rt[0] + rt[2]) / 2.0

    draw_centered_text(sdraw, rcx, rt[1] + 140, "EZEKIEL’S VISION", f_k, gold_ink)
    draw_centered_text(sdraw, rcx, rt[1] + 205, "THE THIRD TEMPLE", ImageFont.truetype(FONT_SERIF_BOLD, 42), lapis)
    sdraw.line([(rcx - 230, rt[1] + 295), (rcx + 230, rt[1] + 295)], fill=(165, 126, 52, 255), width=3)

    legend_items = [
        ("I. INNER SANCTUARY", "Heikhal & Holy of Holies", "Cedar & Gold Doors · Palm Crown"),
        ("II. GRAND PORCH (ULAM)", "Twin Pillars Jachin & Boaz", "Open Arched Colonnade Portal"),
        ("III. GREAT HORNED ALTAR", "Mizbeach of Burnt Offering", "Four Stepped Limestone Tiers"),
        ("IV. EAST GATE & PRECINCT", "Sha’ar HaMizrah Ramparts", "Enclosing Outer Colonnades"),
        ("V. PROCESSIONAL STEPS", "Pilgrim Ascent & Braziers", "Ceremonial Eastern Approach"),
    ]
    yy = rt[1] + 355
    f_lh = ImageFont.truetype(FONT_SERIF_BOLD, 30)
    f_ls = ImageFont.truetype(FONT_SERIF_ITALIC, 28)
    f_ld = ImageFont.truetype(FONT_SERIF_REG, 25)
    for h1, h2, h3 in legend_items:
        draw_centered_text(sdraw, rcx, yy, h1, f_lh, lapis)
        draw_centered_text(sdraw, rcx, yy + 38, h2, f_ls, gold_ink)
        draw_centered_text(sdraw, rcx, yy + 74, h3, f_ld, sepia)
        yy += 210

    draw_centered_text(sdraw, rcx, rt[3] - 165, "N ←   WEST  ·  EAST   → S", ImageFont.truetype(FONT_SERIF_BOLD, 26), gold_ink)
    draw_centered_text(sdraw, rcx, rt[3] - 115, "ISO A4 · 297 × 210 mm Flat Open", f_sm, lapis)

    # Save full spread + split Left & Right half pages
    spread.save(os.path.join(PROC_DIR, "tex_spread_full.png"))
    left_page = spread.crop((0, 0, W_HALF, H_FULL))
    right_page = spread.crop((W_HALF, 0, W_FULL, H_FULL))
    left_page.save(os.path.join(PROC_DIR, "tex_spread_left.png"))
    right_page.save(os.path.join(PROC_DIR, "tex_spread_right.png"))
    left_page.resize((905, 1280), Image.Resampling.LANCZOS).save(os.path.join(PROC_DIR, "mj_spread_left.png"))
    right_page.resize((905, 1280), Image.Resampling.LANCZOS).save(os.path.join(PROC_DIR, "mj_spread_right.png"))

    # 2. Portrait A5 Outer Front Cover (148.5 x 210.0 mm -> 1754 x 2480 px)
    front_cov = Image.new("RGB", (W_HALF, H_FULL), (247, 241, 227))
    cdraw = ImageDraw.Draw(front_cov)
    m1, m2 = 72, 94
    cdraw.rectangle([m1, m1, W_HALF - m1, H_FULL - m1], outline=(168, 128, 52), width=10)
    cdraw.rectangle([m2, m2, W_HALF - m2, H_FULL - m2], outline=(30, 56, 98), width=5)

    # Embed our exquisite illuminated Temple vignette cleanly inside the upper-middle portrait cover
    raw_cov = Image.open(os.path.join(RAW_DIR, "art_front_cover.png")).convert("RGB")
    # Crop inside raw_cov border to extract the radiant Temple & sunbeams cleanly
    rw, rh = raw_cov.size
    vignette = raw_cov.crop((int(rw * 0.12), int(rh * 0.10), int(rw * 0.88), int(rh * 0.65)))
    vw = W_HALF - 260
    vh = int(round(vw * vignette.size[1] / vignette.size[0]))
    vignette_r = vignette.resize((vw, vh), Image.Resampling.LANCZOS)
    front_cov.paste(vignette_r, ((W_HALF - vw) // 2, 230))

    draw_centered_text(cdraw, W_HALF / 2, 140, "A 180° ARCHITECTURAL POP-UP EDITION", ImageFont.truetype(FONT_SERIF_ITALIC, 38), gold_ink)
    y_div = 230 + vh + 55
    cdraw.line([(W_HALF / 2 - 420, y_div), (W_HALF / 2 + 420, y_div)], fill=gold_ink, width=4)
    cdraw.polygon([(W_HALF / 2, y_div - 12), (W_HALF / 2 + 12, y_div), (W_HALF / 2, y_div + 12), (W_HALF / 2 - 12, y_div)], fill=gold_ink)

    draw_centered_text(cdraw, W_HALF / 2, y_div + 45, CARD_TITLE, ImageFont.truetype(FONT_SERIF_BOLD, 88), lapis)
    draw_centered_text(cdraw, W_HALF / 2, y_div + 160, "Ezekiel’s Vision · Jerusalem", ImageFont.truetype(FONT_SERIF_ITALIC, 44), gold_ink)

    f_cl1 = ImageFont.truetype(FONT_SERIF_ITALIC, 58)
    f_cl2 = ImageFont.truetype(FONT_SERIF_BOLD_ITALIC, 62)
    f_csc_c = ImageFont.truetype(FONT_SERIF_BOLD, 62)
    f_csc_s = ImageFont.truetype(FONT_SERIF_BOLD, 46)
    f_cref = ImageFont.truetype(FONT_SERIF_BOLD, 44)

    draw_centered_text(cdraw, W_HALF / 2, y_div + 295, SCRIPTURE_LINE_1, f_cl1, sepia)
    draw_small_caps_line(cdraw, W_HALF / 2, y_div + 380, SCRIPTURE_LINE_2_PRE, SCRIPTURE_LORD, SCRIPTURE_LINE_2_POST, f_cl2, f_csc_c, f_csc_s, sepia)
    draw_centered_text(cdraw, W_HALF / 2, y_div + 495, SCRIPTURE_REF, f_cref, gold_ink)

    draw_centered_text(cdraw, W_HALF / 2, H_FULL - 210, "Open Flat to 180° for 360° Freestanding View", ImageFont.truetype(FONT_SERIF_REG, 34), lapis)

    front_cov.save(os.path.join(PROC_DIR, "tex_front_cover.png"))
    front_cov.resize((905, 1280), Image.Resampling.LANCZOS).save(os.path.join(PROC_DIR, "mj_front_cover.png"))

    # 3. Portrait A5 Outer Back Cover (Colophon)
    back_cov = Image.new("RGB", (W_HALF, H_FULL), (247, 241, 227))
    bdraw = ImageDraw.Draw(back_cov)
    bdraw.rectangle([m1, m1, W_HALF - m1, H_FULL - m1], outline=(168, 128, 52), width=10)
    bdraw.rectangle([m2, m2, W_HALF - m2, H_FULL - m2], outline=(30, 56, 98), width=5)

    draw_centered_text(bdraw, W_HALF / 2, 420, "THE THIRD TEMPLE", ImageFont.truetype(FONT_SERIF_BOLD, 68), lapis)
    draw_centered_text(bdraw, W_HALF / 2, 515, "True 180° Freestanding Pop-Up Card", ImageFont.truetype(FONT_SERIF_ITALIC, 44), gold_ink)
    bdraw.line([(W_HALF / 2 - 360, 600), (W_HALF / 2 + 360, 600)], fill=gold_ink, width=4)

    clines = [
        "Five Freestanding Twin-Parallelogram 3D Volumes",
        "Zero Backboard · Zero Kickstand · Viewable 360°",
        "",
        "V1: Inner Sanctuary Tower (Heikhal & Holy of Holies)",
        "V2: Grand Porch (Ulam), Jachin & Boaz & Colonnade",
        "V3: Great Horned Altar of Burnt Offering (Mizbeach)",
        "V4: Monumental East Gate & Enclosing Colonnades",
        "V5: Ceremonial Processional Steps & Balustrade",
        "",
        "Open Spread: ISO A4 (297 × 210 mm at 180°)",
        "Folded Envelope: 148.5 × 210 mm at 0° (MuJoCo Verified)",
    ]
    yy = 680
    fb = ImageFont.truetype(FONT_SERIF_REG, 38)
    for ln in clines:
        if ln:
            draw_centered_text(bdraw, W_HALF / 2, yy, ln, fb, sepia)
        yy += 78

    draw_centered_text(bdraw, W_HALF / 2, H_FULL - 260, SCRIPTURE_REF, ImageFont.truetype(FONT_SERIF_BOLD, 42), gold_ink)

    back_cov.save(os.path.join(PROC_DIR, "tex_back_cover.png"))
    back_cov.resize((905, 1280), Image.Resampling.LANCZOS).save(os.path.join(PROC_DIR, "mj_back_cover.png"))
    print("180° Spread & Portrait A5 Cover textures generated.")


def extract_clean_alpha_cutout(
    img_rgb: Image.Image,
    white_thresh: int = 242,
    cut_interior_holes: bool = True,
    min_hole_area_frac: float = 0.008,
    x_crop_frac: tuple = None,
):
    arr = np.array(img_rgb)
    if x_crop_frac is not None:
        w0 = arr.shape[1]
        arr = arr[:, int(round(w0 * x_crop_frac[0])):int(round(w0 * x_crop_frac[1]))]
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
    if not cut_interior_holes:
        opaque = ndimage.binary_fill_holes(opaque)

    alpha = (opaque.astype(np.uint8) * 255)
    rgba = np.dstack([cropped, alpha])
    return Image.fromarray(rgba, mode="RGBA"), opaque


def write_extruded_subpanel_obj(
    opaque_mask: np.ndarray,
    panel_idx: int,
    n_panels: int,
    total_width_mm: float,
    height_mm: float,
    thickness_mm: float,
    obj_path: str,
    nx_sub: int = 44,
    nz: int = 76,
):
    """Write a hinge-local UV-mapped extruded 3D mesh for ONE vertical fold sub-panel of a facade!

    Local coordinates of sub-panel `k` (width pw = total_width / n_panels):
      - X_local in [0, pw] (hinge edge at X_local = 0!)
      - Y_local in [-t/2, +t/2]
      - Z_local in [0, height]
    UVs map seamlessly into [k/n_panels, (k+1)/n_panels] x [0, 1] of the full facade texture!
    """
    H_img, W_img = opaque_mask.shape
    # Extract slice of mask for sub-panel k (left-to-right in image = -X to +X when facing East +Y!)
    # Wait: viewer standing at +Y (East) looking toward -Y (West):
    #   Viewer's LEFT is +X (u=0), Viewer's RIGHT is -X (u=1)!
    # Let panel_idx = 0 be the -X leftmost-in-world (viewer's RIGHT) OR let's index left-to-right in world X:
    #   panel_idx = 0: X in [-W/2, -W/2 + pw] -> u in [1 - 1/n, 1] (rightmost slice of image!)
    #   Wait: even simpler! In world coordinates, when viewing from +Y (South/East):
    #   +X is viewer's LEFT, -X is viewer's RIGHT.
    #   For symmetric facades (ALL 5 facades are left-right symmetric!), u0 = panel_idx / n, u1 = (panel_idx+1)/n works identically AND is clean!
    #   Still, let's keep exact orientation consistent: u = 1.0 - (panel_idx + fx) / n_panels so image left maps to +X!
    x_img_1 = int(round((1.0 - panel_idx / n_panels) * W_img))
    x_img_0 = int(round((1.0 - (panel_idx + 1) / n_panels) * W_img))
    sub_mask = opaque_mask[:, max(0, x_img_0):min(W_img, x_img_1)]
    # Flip horizontally because local X runs from -X toward +X while image X runs from +X toward -X!
    sub_mask_lr = sub_mask[:, ::-1]

    mask_img = Image.fromarray((sub_mask_lr.astype(np.uint8) * 255))
    occ = (np.array(mask_img.resize((nx_sub, nz), Image.Resampling.BILINEAR)) > 110)[::-1, :]
    # Guarantee a solid 2-row base/edge bridge where needed so mesh is never empty
    if not occ.any():
        occ[0:4, :] = True

    pw_m = (total_width_mm / n_panels) / 1000.0
    h_m = height_mm / 1000.0
    hy = (thickness_mm / 1000.0) / 2.0

    verts, uvs = [], []
    vf = np.full((nz + 1, nx_sub + 1), -1, dtype=int)
    vb = np.full((nz + 1, nx_sub + 1), -1, dtype=int)
    uvi = np.full((nz + 1, nx_sub + 1), -1, dtype=int)

    active = np.zeros((nz + 1, nx_sub + 1), dtype=bool)
    active[:-1, :-1] |= occ
    active[:-1, 1:] |= occ
    active[1:, :-1] |= occ
    active[1:, 1:] |= occ

    for iz in range(nz + 1):
        v_coord = iz / nz
        z = v_coord * h_m
        for ix in range(nx_sub + 1):
            if not active[iz, ix]:
                continue
            fx = ix / nx_sub
            x = fx * pw_m
            u_coord = 1.0 - (panel_idx + fx) / n_panels
            verts.append((x, +hy, z))
            vf[iz, ix] = len(verts)
            verts.append((x, -hy, z))
            vb[iz, ix] = len(verts)
            uvs.append((u_coord, v_coord))
            uvi[iz, ix] = len(uvs)

    faces = []
    for iz in range(nz):
        for ix in range(nx_sub):
            if not occ[iz, ix]:
                continue
            f00, f10 = (vf[iz, ix], uvi[iz, ix]), (vf[iz, ix + 1], uvi[iz, ix + 1])
            f11, f01 = (vf[iz + 1, ix + 1], uvi[iz + 1, ix + 1]), (vf[iz + 1, ix], uvi[iz + 1, ix])
            b00, b10 = (vb[iz, ix], uvi[iz, ix]), (vb[iz, ix + 1], uvi[iz, ix + 1])
            b11, b01 = (vb[iz + 1, ix + 1], uvi[iz + 1, ix + 1]), (vb[iz + 1, ix], uvi[iz + 1, ix])

            # +Y front face: x increases (+X), z increases (+Z) -> cross(+X, +Z) = -Y, so CCW from +Y is (00, 01, 11), (00, 11, 10)
            faces.append((f00, f01, f11))
            faces.append((f00, f11, f10))
            faces.append((b00, b10, b11))
            faces.append((b00, b11, b01))

            if ix == 0 or not occ[iz, ix - 1]:
                faces.append((b00, b01, f01))
                faces.append((b00, f01, f00))
            if ix == nx_sub - 1 or not occ[iz, ix + 1]:
                faces.append((f10, f11, b11))
                faces.append((f10, b11, b10))
            if iz == 0 or not occ[iz - 1, ix]:
                faces.append((b00, f00, f10))
                faces.append((b00, f10, b10))
            if iz == nz - 1 or not occ[iz + 1, ix]:
                faces.append((f01, b01, b11))
                faces.append((f01, b11, f11))

    with open(obj_path, "w") as f:
        for x, y, z in verts:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for u, v in uvs:
            f.write(f"vt {u:.6f} {v:.6f}\n")
        for (v1, t1), (v2, t2), (v3, t3) in faces:
            f.write(f"f {v1}/{t1} {v2}/{t2} {v3}/{t3}\n")
    return len(verts), len(faces)


def write_quad_obj(corners_top, corners_bot, uvs, obj_path, flip_top=False):
    verts = corners_top + corners_bot
    uvs_all = uvs + uvs
    if not flip_top:
        faces = [(0, 1, 2), (0, 2, 3), (4, 7, 6), (4, 6, 5)]
    else:
        faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]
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


def build_base_book_meshes():
    """Build Left Page, Right Page, Front Cover, and Back Cover OBJs for the 180° A4 book spread."""
    w = FOLDED_R_MAX_MM / 1000.0    # 0.1485 m
    hy = FOLDED_HALF_Y_MM / 1000.0  # 0.1050 m
    t = PAPER_THICKNESS_MM / 1000.0
    eps = 0.00005

    # Viewer looks down from +Z with West (-Y) at TOP (v=1), East (+Y) at BOTTOM (v=0), Left (-X) at u=0, Right (+X) at u=1!
    # Wait: check standard top-down orientation from East (+Y looking toward -Y, or West):
    # Stand at +Y (East, in front of the East Gate!) looking toward -Y (West, Sanctuary):
    #   Viewer's LEFT is +X! Viewer's RIGHT is -X!
    # Wait: let's make the coordinate system match standard architectural plan when viewed from East (+Y):
    #   Left Page = x in [-w, 0], Right Page = x in [0, +w].
    #   WAIT: if viewer stands at +Y (East, looking toward -Y), then +X is viewer's LEFT and -X is viewer's RIGHT!
    #   OR if viewer stands at -Y (South) looking toward +Y (North), then -X is viewer's LEFT and +X is viewer's RIGHT!
    #   Let's check which side our East Gate is on!
    #   East Gate is at y = +72 mm, Processional Steps at y = +96 mm, Sanctuary at y = -84..-40 mm!
    #   So the FRONT of the Temple faces +Y!
    #   Therefore, when a viewer stands in FRONT of the Temple (at +Y, looking toward -Y):
    #     - Far edge (top of floor image, v=1) is y = -105 mm (-hy)
    #     - Near edge (bottom of floor image, v=0) is y = +105 mm (+hy)
    #     - Viewer's LEFT (u=0 of full spread!) is x = +148.5 mm (+w) -> Right-X Page!
    #     - Viewer's RIGHT (u=1 of full spread!) is x = -148.5 mm (-w) -> Left-X Page!
    #   Let's map tex_spread_left (Psalm 122:1!) onto the viewer's LEFT page (x in [0, +w]),
    #   and tex_spread_right (Temple Legend!) onto the viewer's RIGHT page (x in [-w, 0])!
    #   That way, looking at the open Temple from the front (+Y), Psalm 122:1 sits cleanly on your LEFT
    #   and reads 100% upright & left-to-right!!

    # Viewer's LEFT page: X in [0, +w], Y in [-hy, +hy], top face Z=0 (+Z normal)
    # Top-left=(+w, -hy) uv=(0,1), Top-right=(0, -hy) uv=(1,1), Bot-right=(0, +hy) uv=(1,0), Bot-left=(+w, +hy) uv=(0,0)
    write_quad_obj(
        [(w, -hy, 0), (0, -hy, 0), (0, hy, 0), (w, hy, 0)],
        [(w, -hy, -t), (0, -hy, -t), (0, hy, -t), (w, hy, -t)],
        [(0, 1), (1, 1), (1, 0), (0, 0)],
        os.path.join(MESH_DIR, "base_page_pos_x.obj"),
    )
    # Viewer's RIGHT page: X in [-w, 0], Y in [-hy, +hy], top face Z=0 (+Z normal)
    # Top-left=(0, -hy) uv=(0,1), Top-right=(-w, -hy) uv=(1,1), Bot-right=(-w, +hy) uv=(1,0), Bot-left=(0, +hy) uv=(0,0)
    write_quad_obj(
        [(0, -hy, 0), (-w, -hy, 0), (-w, hy, 0), (0, hy, 0)],
        [(0, -hy, -t), (-w, -hy, -t), (-w, hy, -t), (0, hy, -t)],
        [(0, 1), (1, 1), (1, 0), (0, 0)],
        os.path.join(MESH_DIR, "base_page_neg_x.obj"),
    )

    # Outer Front Cover on underside of Viewer's LEFT page (X in [0, +w], Z = -t - eps, outward normal -Z!)
    # When book closes (both pages fold UP to +Z around Y-axis, closing together like a real book!):
    #   Viewer's LEFT page (pos_x) folds UP so its underside (-Z) faces OUTWARD toward +X (Front Cover of closed book!)
    #   At closed angle: x=0 is spine (LEFT edge of closed cover, u=0), x=+w is fore-edge (RIGHT edge of closed cover, u=1),
    #   y=-hy is TOP of cover (v=1), y=+hy is BOTTOM of cover (v=0)!
    z0, z1 = -t - eps, -t - 2 * eps
    write_quad_obj(
        [(0, -hy, z1), (w, -hy, z1), (w, hy, z1), (0, hy, z1)],
        [(0, -hy, z0), (w, -hy, z0), (w, hy, z0), (0, hy, z0)],
        [(0, 1), (1, 1), (1, 0), (0, 0)],
        os.path.join(MESH_DIR, "base_cover_front.obj"),
        flip_top=False,  # check: (0->1)=(+w,0,0), (0->2)=(+w,+2hy,0), cross=(0,0,+2why)... wait: flip_top=True gives -Z normal!
    )
    # Fix normal cleanly: (-w,0,0) x (0, +2hy, 0) = (0,0,-2why) = -Z!
    write_quad_obj(
        [(w, -hy, z1), (0, -hy, z1), (0, hy, z1), (w, hy, z1)],
        [(w, -hy, z0), (0, -hy, z0), (0, hy, z0), (w, hy, z0)],
        [(1, 1), (0, 1), (0, 0), (1, 0)],
        os.path.join(MESH_DIR, "base_cover_front.obj"),
        flip_top=True,
    )
    # Back cover on underside of neg_x page
    write_quad_obj(
        [(0, -hy, z1), (-w, -hy, z1), (-w, hy, z1), (0, hy, z1)],
        [(0, -hy, z0), (-w, -hy, z0), (-w, hy, z0), (0, hy, z0)],
        [(1, 1), (0, 1), (0, 0), (1, 0)],
        os.path.join(MESH_DIR, "base_cover_back.obj"),
        flip_top=True,
    )


def build_side_wall_textures_and_meshes():
    """Generate dedicated limestone architectural side-wall textures & OBJs for all 5 volumes."""
    raw_sanc = Image.open(os.path.join(RAW_DIR, "art_layer1_sanctuary.png")).convert("RGB")
    raw_side = Image.open(os.path.join(RAW_DIR, "art_side_colonnade.png")).convert("RGB")
    raw_altar = Image.open(os.path.join(RAW_DIR, "art_layer3_altar.png")).convert("RGB")
    raw_steps = Image.open(os.path.join(RAW_DIR, "art_layer5_steps.png")).convert("RGB")

    # Extract clean cropped side textures
    rgba_side, _ = extract_clean_alpha_cutout(raw_side, white_thresh=244, cut_interior_holes=False)
    col_rgb = rgba_side.convert("RGB")

    # 1. Sanctuary side wall: 3-story limestone masonry + arched windows + gilded top parapet (from left wing of Sanctuary!)
    sw, sh = raw_sanc.size
    wing = raw_sanc.crop((int(sw * 0.04), int(sh * 0.34), int(sw * 0.32), int(sh * 0.95)))
    # Stack slightly taller to match 44 x 78 mm architectural tower side elevation cleanly
    sanc_side_tex = center_crop_to_aspect(wing, 512, 908)
    sanc_side_tex.save(os.path.join(PROC_DIR, "tex_side_sanctuary_side.png"))

    # 2. Porch colonnade side wall (28 x 44 mm)
    porch_side_tex = center_crop_to_aspect(col_rgb.crop((0, 0, int(col_rgb.size[0] * 0.32), col_rgb.size[1])), 512, 804)
    porch_side_tex.save(os.path.join(PROC_DIR, "tex_side_colonnade_tall.png"))

    # 3. Horned Altar side wall (28 x 28 mm: clean stepped limestone altar masonry from center of art_layer3_altar!)
    aw, ah = raw_altar.size
    altar_crop = raw_altar.crop((int(aw * 0.35), int(ah * 0.36), int(aw * 0.65), int(ah * 0.87)))
    altar_side_tex = center_crop_to_aspect(altar_crop, 512, 512)
    altar_side_tex.save(os.path.join(PROC_DIR, "tex_side_altar_side.png"))

    # 4. Long Outer Courtyard Colonnade Wall (164 x 24 mm -> aspect 6.833: tile crisp rhythmic arches!)
    cw, ch = col_rgb.size
    target_w = int(round(ch * (164.0 / 24.0)))
    long_col = Image.new("RGB", (target_w, ch), (242, 234, 216))
    x_cur = 0
    while x_cur < target_w:
        chunk = min(cw, target_w - x_cur)
        long_col.paste(col_rgb.crop((0, 0, chunk, ch)), (x_cur, 0))
        x_cur += chunk
    long_col.resize((1600, 234), Image.Resampling.LANCZOS).save(os.path.join(PROC_DIR, "tex_side_colonnade_long.png"))

    # 5. Processional Steps side balustrade (18 x 14 mm)
    stw, sth = raw_steps.size
    st_crop = raw_steps.crop((int(stw * 0.05), int(sth * 0.43), int(stw * 0.30), int(sth * 0.80)))
    steps_side_tex = center_crop_to_aspect(st_crop, 512, 398)
    steps_side_tex.save(os.path.join(PROC_DIR, "tex_side_steps_side.png"))

    # Write local-frame side-wall OBJ for every volume: X in [-ht, +ht], Y in [y_min, y_max], Z in [0, h_side_wall]
    ht = (PAPER_THICKNESS_MM / 1000.0) / 2.0
    for v in VOLUMES:
        y0, y1 = v.y_min / 1000.0, v.y_max / 1000.0
        h = v.h_side_wall / 1000.0
        # +X face & -X face
        top = [(+ht, y0, 0), (+ht, y1, 0), (+ht, y1, h), (+ht, y0, h)]
        bot = [(-ht, y0, 0), (-ht, y1, 0), (-ht, y1, h), (-ht, y0, h)]
        uvs = [(0, 0), (1, 0), (1, 1), (0, 1)]
        write_quad_obj(top, bot, uvs, os.path.join(MESH_DIR, f"{v.code}_side_wall.obj"))


def build_facade_cutouts_and_submeshes():
    """Extract clean alpha cutouts and segmented V-fold / W-fold 3D sub-panel OBJs for every facade."""
    # Optional clean center crops for compact 3D volumes (Sanctuary Tower & Horned Altar Cube)
    crop_map = {
        "v1_east_front": (0.30, 0.70),   # Central Sanctuary Tower with cedar doors & palm-frond crown!
        "v1_west_rear":  (0.30, 0.70),   # Matching Holy of Holies Tower rear elevation!
        "v3_altar_east": (0.34, 0.66),   # Central Great Horned Altar & golden flame!
        "v3_altar_west": (0.34, 0.66),   # Matching rear Horned Altar!
    }

    for v in VOLUMES:
        for fac in v.facades:
            raw_path = os.path.join(RAW_DIR, fac.art_file)
            img = Image.open(raw_path).convert("RGB")
            rgba, opaque = extract_clean_alpha_cutout(
                img,
                white_thresh=242,
                cut_interior_holes=fac.cut_interior_holes,
                min_hole_area_frac=fac.min_hole_area_frac,
                x_crop_frac=crop_map.get(fac.code, None),
            )
            rgba.save(os.path.join(PROC_DIR, f"cutout_{fac.code}.png"))

            # MuJoCo RGB texture (fill transparent border with warm limestone bleed)
            arr_rgb = np.array(rgba.convert("RGB"))
            arr_a = np.array(rgba)[:, :, 3]
            bg = np.array([224, 206, 172], dtype=np.uint8)
            tex_img = Image.fromarray(np.where(arr_a[:, :, None] > 128, arr_rgb, bg), mode="RGB")
            tw, th = tex_img.size
            sc = min(1.0, 1024 / max(tw, th))
            tex_img.resize((int(tw * sc), int(th * sc)), Image.Resampling.LANCZOS).save(
                os.path.join(PROC_DIR, f"mj_{fac.code}.png")
            )

            # Build `n_panels` separate hinge-local extruded sub-panel OBJs!
            tot_v, tot_f = 0, 0
            for k in range(fac.n_panels):
                obj_p = os.path.join(MESH_DIR, f"{fac.code}_p{k}.obj")
                nv, nf = write_extruded_subpanel_obj(
                    opaque, k, fac.n_panels, fac.width, fac.height, PAPER_THICKNESS_MM, obj_p,
                    nx_sub=48 if fac.n_panels == 2 else 36, nz=76,
                )
                tot_v += nv
                tot_f += nf
            print(f"  {fac.code:16s} ({fac.n_panels}-panel): W={fac.width}mm, H={fac.height}mm, total=({tot_v} verts, {tot_f} tris)")


if __name__ == "__main__":
    build_spread_and_cover_textures()
    build_base_book_meshes()
    build_side_wall_textures_and_meshes()
    build_facade_cutouts_and_submeshes()
    print("ALL TRUE 180° FREESTANDING 3D VOLUMETRIC ASSETS & MESHES PREPARED!")
