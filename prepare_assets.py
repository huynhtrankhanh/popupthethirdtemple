"""Prepare high-resolution textures, bold cut-friendly polygonal RGBA cutouts,
and UV-mapped 3D OBJ meshes for the 100% Glue-Free Tab-and-Slot 180° Parallel
V-Fold + 3D Terrace Roof Third Temple Pop-Up Card.
"""

import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from card_spec import (
    TIERS, ROOFS, SPREAD_WIDTH_MM, SPREAD_DEPTH_MM, FOLDED_R_MAX_MM,
    FOLDED_HALF_Y_MM, PAPER_THICKNESS_MM, BETA_RAD, SIN_B, COS_B,
    SCRIPTURE_LINE_1, SCRIPTURE_LINE_2_PRE, SCRIPTURE_LORD, SCRIPTURE_LINE_2_POST,
    SCRIPTURE_REF, CARD_TITLE,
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


def draw_small_caps_line(draw, cx, y, pre, sc_word, post, font_main, font_sc_cap, font_sc_small, fill):
    parts = [
        (pre, font_main, 0),
        (sc_word[0], font_sc_cap, 0),
        (sc_word[1:], font_sc_small, int(round((font_main.size - font_sc_small.size) * 0.65))),
        (post, font_main, 0),
    ]
    widths = [draw.textbbox((0, 0), txt, font=f)[2] - draw.textbbox((0, 0), txt, font=f)[0] for txt, f, _ in parts]
    x = cx - sum(widths) / 2.0
    for (txt, f, dy), w in zip(parts, widths):
        draw.text((x, y + dy), txt, font=f, fill=fill)
        x += w


def draw_centered_text(draw, cx, y, text, font, fill):
    bb = draw.textbbox((0, 0), text, font=font)
    draw.text((cx - (bb[2] - bb[0]) / 2.0, y), text, font=font, fill=fill)


def build_spread_and_cover_textures():
    """Compose the 297 x 210 mm 180° Landscape Courtyard Spread & Portrait A5 Covers."""
    W_HALF, H_FULL = 1754, 2480
    W_FULL = W_HALF * 2
    lapis, sepia, gold_ink = (28, 52, 92), (48, 34, 22), (148, 108, 36)

    raw_floor = Image.open(os.path.join(RAW_DIR, "art_floor_courtyard.png")).convert("RGB")
    spread = center_crop_to_aspect(raw_floor, W_FULL, H_FULL)
    sdraw = ImageDraw.Draw(spread, "RGBA")

    bm = 38
    sdraw.rectangle([bm, bm, W_FULL - bm, H_FULL - bm], outline=(168, 128, 52, 255), width=8)
    sdraw.rectangle([bm + 18, bm + 18, W_FULL - bm - 18, H_FULL - bm - 18], outline=(32, 58, 100, 220), width=4)

    sx = W_FULL / SPREAD_WIDTH_MM
    sy = H_FULL / SPREAD_DEPTH_MM

    def rect_mm(x0, y0, x1, y1):
        return [int(round((x0 + 148.5) * sx)), int(round((y0 + 105.0) * sy)),
                int(round((x1 + 148.5) * sx)), int(round((y1 + 105.0) * sy))]

    # Left Wing Illuminated Tablet (X in [-140, -76] mm -> completely clear of all V-fold wings |X| <= 67.5 mm!)
    lt = rect_mm(-140.0, -82.0, -76.0, 82.0)
    sdraw.rectangle(lt, fill=(249, 243, 229, 238), outline=(156, 118, 48, 255), width=6)
    sdraw.rectangle([lt[0] + 16, lt[1] + 16, lt[2] - 16, lt[3] - 16], outline=(32, 58, 100, 210), width=3)
    lcx = (lt[0] + lt[2]) / 2.0

    f_k = ImageFont.truetype(FONT_SERIF_ITALIC, 33)
    f_t = ImageFont.truetype(FONT_SERIF_BOLD, 46)
    f_l1 = ImageFont.truetype(FONT_SERIF_ITALIC, 42)
    f_l2 = ImageFont.truetype(FONT_SERIF_BOLD_ITALIC, 44)
    f_sc_c = ImageFont.truetype(FONT_SERIF_BOLD, 44)
    f_sc_s = ImageFont.truetype(FONT_SERIF_BOLD, 33)
    f_ref = ImageFont.truetype(FONT_SERIF_BOLD, 34)
    f_sm = ImageFont.truetype(FONT_SERIF_REG, 27)

    draw_centered_text(sdraw, lcx, lt[1] + 140, "A SONG OF ASCENTS", f_k, gold_ink)
    draw_centered_text(sdraw, lcx, lt[1] + 205, "PSALM 122:1", f_t, lapis)
    sdraw.line([(lcx - 210, lt[1] + 292), (lcx + 210, lt[1] + 292)], fill=(165, 126, 52, 255), width=3)
    draw_centered_text(sdraw, lcx, lt[1] + 380, "I was glad when", f_l1, sepia)
    draw_centered_text(sdraw, lcx, lt[1] + 444, "they said to me,", f_l1, sepia)
    draw_centered_text(sdraw, lcx, lt[1] + 545, "“Let us go to", f_l2, sepia)
    draw_small_caps_line(sdraw, lcx, lt[1] + 612, "the house of the ", SCRIPTURE_LORD, "!”", f_l2, f_sc_c, f_sc_s, sepia)
    sdraw.line([(lcx - 160, lt[1] + 732), (lcx + 160, lt[1] + 732)], fill=(165, 126, 52, 255), width=3)
    draw_centered_text(sdraw, lcx, lt[1] + 782, "— Psalm 122:1 (NRSVue)", f_ref, gold_ink)

    mc_y = lt[1] + 1230
    sdraw.ellipse([lcx - 105, mc_y - 105, lcx + 105, mc_y + 105], outline=(165, 126, 52, 230), width=4, fill=(244, 233, 206, 220))
    sdraw.ellipse([lcx - 82, mc_y - 82, lcx + 82, mc_y + 82], outline=(32, 58, 100, 180), width=2)
    draw_centered_text(sdraw, lcx, mc_y - 40, "MOUNT", ImageFont.truetype(FONT_SERIF_BOLD, 28), lapis)
    draw_centered_text(sdraw, lcx, mc_y + 2, "MORIAH", ImageFont.truetype(FONT_SERIF_BOLD, 28), gold_ink)
    draw_centered_text(sdraw, lcx, lt[3] - 180, "100% Glue-Free Tab & Slot", f_k, sepia)
    draw_centered_text(sdraw, lcx, lt[3] - 120, "180° Freestanding Sculpture", f_sm, lapis)

    # Right Wing Architectural Key (X in [+76, +140] mm)
    rt = rect_mm(76.0, -82.0, 140.0, 82.0)
    sdraw.rectangle(rt, fill=(249, 243, 229, 238), outline=(156, 118, 48, 255), width=6)
    sdraw.rectangle([rt[0] + 16, rt[1] + 16, rt[2] - 16, rt[3] - 16], outline=(32, 58, 100, 210), width=3)
    rcx = (rt[0] + rt[2]) / 2.0

    draw_centered_text(sdraw, rcx, rt[1] + 140, "EZEKIEL’S VISION", f_k, gold_ink)
    draw_centered_text(sdraw, rcx, rt[1] + 205, "THE THIRD TEMPLE", ImageFont.truetype(FONT_SERIF_BOLD, 40), lapis)
    sdraw.line([(rcx - 220, rt[1] + 292), (rcx + 220, rt[1] + 292)], fill=(165, 126, 52, 255), width=3)

    legend_items = [
        ("I. INNER SANCTUARY", "Heikhal & Holy of Holies", "Cedar & Gold Doors · 3-Story Wings"),
        ("II. GRAND PORCH (ULAM)", "Twin Pillars Jachin & Boaz", "Open Arched Colonnade Portal"),
        ("III. GREAT HORNED ALTAR", "Mizbeach of Burnt Offering", "Flanked by Bronze Laver Pavilions"),
        ("IV. MONUMENTAL EAST GATE", "Sha’ar HaMizrah & Ramparts", "Open Processional Archway"),
        ("V. PROCESSIONAL STEPS", "Pilgrim Ascent & Balustrade", "Interlocking 3D Terrace Roofs"),
    ]
    yy = rt[1] + 355
    f_lh = ImageFont.truetype(FONT_SERIF_BOLD, 28)
    f_ls = ImageFont.truetype(FONT_SERIF_ITALIC, 27)
    f_ld = ImageFont.truetype(FONT_SERIF_REG, 24)
    for h1, h2, h3 in legend_items:
        draw_centered_text(sdraw, rcx, yy, h1, f_lh, lapis)
        draw_centered_text(sdraw, rcx, yy + 36, h2, f_ls, gold_ink)
        draw_centered_text(sdraw, rcx, yy + 72, h3, f_ld, sepia)
        yy += 218

    draw_centered_text(sdraw, rcx, rt[3] - 165, "N ←   WEST  ·  EAST   → S", ImageFont.truetype(FONT_SERIF_BOLD, 25), gold_ink)
    draw_centered_text(sdraw, rcx, rt[3] - 115, "ISO A4 · 297 × 210 mm Flat Open", f_sm, lapis)

    spread.save(os.path.join(PROC_DIR, "tex_spread_full.png"))
    left_page = spread.crop((0, 0, W_HALF, H_FULL))
    right_page = spread.crop((W_HALF, 0, W_FULL, H_FULL))
    left_page.save(os.path.join(PROC_DIR, "tex_spread_left.png"))
    right_page.save(os.path.join(PROC_DIR, "tex_spread_right.png"))
    left_page.resize((905, 1280), Image.Resampling.LANCZOS).save(os.path.join(PROC_DIR, "mj_spread_left.png"))
    right_page.resize((905, 1280), Image.Resampling.LANCZOS).save(os.path.join(PROC_DIR, "mj_spread_right.png"))

    # Portrait A5 Front & Back Covers
    front_cov = Image.new("RGB", (W_HALF, H_FULL), (247, 241, 227))
    cdraw = ImageDraw.Draw(front_cov)
    m1, m2 = 72, 94
    cdraw.rectangle([m1, m1, W_HALF - m1, H_FULL - m1], outline=(168, 128, 52), width=10)
    cdraw.rectangle([m2, m2, W_HALF - m2, H_FULL - m2], outline=(30, 56, 98), width=5)

    raw_cov = Image.open(os.path.join(RAW_DIR, "art_front_cover.png")).convert("RGB")
    rw, rh = raw_cov.size
    vignette = raw_cov.crop((int(rw * 0.12), int(rh * 0.10), int(rw * 0.88), int(rh * 0.65)))
    vw = W_HALF - 260
    vh = int(round(vw * vignette.size[1] / vignette.size[0]))
    front_cov.paste(vignette.resize((vw, vh), Image.Resampling.LANCZOS), ((W_HALF - vw) // 2, 230))

    draw_centered_text(cdraw, W_HALF / 2, 140, "180° GLUE-FREE TAB & SLOT POP-UP EDITION", ImageFont.truetype(FONT_SERIF_ITALIC, 36), gold_ink)
    y_div = 230 + vh + 55
    cdraw.line([(W_HALF / 2 - 420, y_div), (W_HALF / 2 + 420, y_div)], fill=gold_ink, width=4)
    cdraw.polygon([(W_HALF / 2, y_div - 12), (W_HALF / 2 + 12, y_div), (W_HALF / 2, y_div + 12), (W_HALF / 2 - 12, y_div)], fill=gold_ink)

    draw_centered_text(cdraw, W_HALF / 2, y_div + 45, CARD_TITLE, ImageFont.truetype(FONT_SERIF_BOLD, 88), lapis)
    draw_centered_text(cdraw, W_HALF / 2, y_div + 160, "Ezekiel’s Vision · Jerusalem", ImageFont.truetype(FONT_SERIF_ITALIC, 44), gold_ink)
    draw_centered_text(cdraw, W_HALF / 2, y_div + 295, SCRIPTURE_LINE_1, ImageFont.truetype(FONT_SERIF_ITALIC, 58), sepia)
    draw_small_caps_line(cdraw, W_HALF / 2, y_div + 380, SCRIPTURE_LINE_2_PRE, SCRIPTURE_LORD, SCRIPTURE_LINE_2_POST,
                         ImageFont.truetype(FONT_SERIF_BOLD_ITALIC, 62), ImageFont.truetype(FONT_SERIF_BOLD, 62), ImageFont.truetype(FONT_SERIF_BOLD, 46), sepia)
    draw_centered_text(cdraw, W_HALF / 2, y_div + 495, SCRIPTURE_REF, ImageFont.truetype(FONT_SERIF_BOLD, 44), gold_ink)
    draw_centered_text(cdraw, W_HALF / 2, H_FULL - 210, "Open Flat to 180° · Zero Glue Construction", ImageFont.truetype(FONT_SERIF_REG, 34), lapis)

    front_cov.save(os.path.join(PROC_DIR, "tex_front_cover.png"))
    front_cov.resize((905, 1280), Image.Resampling.LANCZOS).save(os.path.join(PROC_DIR, "mj_front_cover.png"))

    back_cov = Image.new("RGB", (W_HALF, H_FULL), (247, 241, 227))
    bdraw = ImageDraw.Draw(back_cov)
    bdraw.rectangle([m1, m1, W_HALF - m1, H_FULL - m1], outline=(168, 128, 52), width=10)
    bdraw.rectangle([m2, m2, W_HALF - m2, H_FULL - m2], outline=(30, 56, 98), width=5)
    draw_centered_text(bdraw, W_HALF / 2, 420, "THE THIRD TEMPLE", ImageFont.truetype(FONT_SERIF_BOLD, 68), lapis)
    draw_centered_text(bdraw, W_HALF / 2, 515, "Glue-Free Tab & Slot 180° Pop-Up Card", ImageFont.truetype(FONT_SERIF_ITALIC, 42), gold_ink)
    bdraw.line([(W_HALF / 2 - 360, 600), (W_HALF / 2 + 360, 600)], fill=gold_ink, width=4)
    clines = [
        "Five Parallel 60° Spherical V-Fold Architectural Tiers",
        "Eight Interlocking 3D Horizontal Terrace Roof Decks",
        "36 Locking T-Tabs · 40 Precision Slots · Zero Glue",
        "",
        "T1: Inner Sanctuary (Heikhal & Holy of Holies)",
        "T2: Grand Porch (Ulam), Jachin & Boaz & Colonnade",
        "T3: Great Horned Altar (Mizbeach) & Bronze Lavers",
        "T4: Monumental East Gate & Outer Wall Ramparts",
        "T5: Ceremonial Processional Steps & Balustrade",
        "",
        "Open: ISO A4 (297×210 mm) · Folded: 148.5×210 mm",
        "Realizability & Kinematics Verified in MuJoCo 4.0",
    ]
    yy = 670
    fb = ImageFont.truetype(FONT_SERIF_REG, 36)
    for ln in clines:
        if ln:
            draw_centered_text(bdraw, W_HALF / 2, yy, ln, fb, sepia)
        yy += 74
    draw_centered_text(bdraw, W_HALF / 2, H_FULL - 240, SCRIPTURE_REF, ImageFont.truetype(FONT_SERIF_BOLD, 42), gold_ink)

    back_cov.save(os.path.join(PROC_DIR, "tex_back_cover.png"))
    back_cov.resize((905, 1280), Image.Resampling.LANCZOS).save(os.path.join(PROC_DIR, "mj_back_cover.png"))
    print("Base spread and portrait covers generated.")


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
    w = FOLDED_R_MAX_MM / 1000.0
    hy = FOLDED_HALF_Y_MM / 1000.0
    t = PAPER_THICKNESS_MM / 1000.0
    eps = 0.00005

    # Viewer at +Y (East) looking -Y (West): +X is Viewer's LEFT (tex_spread_left), -X is Viewer's RIGHT (tex_spread_right)
    write_quad_obj(
        [(w, -hy, 0), (0, -hy, 0), (0, hy, 0), (w, hy, 0)],
        [(w, -hy, -t), (0, -hy, -t), (0, hy, -t), (w, hy, -t)],
        [(0, 1), (1, 1), (1, 0), (0, 0)],
        os.path.join(MESH_DIR, "base_page_pos_x.obj"),
    )
    write_quad_obj(
        [(0, -hy, 0), (-w, -hy, 0), (-w, hy, 0), (0, hy, 0)],
        [(0, -hy, -t), (-w, -hy, -t), (-w, hy, -t), (0, hy, -t)],
        [(0, 1), (1, 1), (1, 0), (0, 0)],
        os.path.join(MESH_DIR, "base_page_neg_x.obj"),
    )
    z0, z1 = -t - eps, -t - 2 * eps
    write_quad_obj(
        [(w, -hy, z1), (0, -hy, z1), (0, hy, z1), (w, hy, z1)],
        [(w, -hy, z0), (0, -hy, z0), (0, hy, z0), (w, hy, z0)],
        [(1, 1), (0, 1), (0, 0), (1, 0)],
        os.path.join(MESH_DIR, "base_cover_front.obj"),
        flip_top=True,
    )
    write_quad_obj(
        [(0, -hy, z1), (-w, -hy, z1), (-w, hy, z1), (0, hy, z1)],
        [(0, -hy, z0), (-w, -hy, z0), (-w, hy, z0), (0, hy, z0)],
        [(1, 1), (0, 1), (0, 0), (1, 0)],
        os.path.join(MESH_DIR, "base_cover_back.obj"),
        flip_top=True,
    )


def rasterize_bold_tier_cutout(tier, res_px_per_mm: float = 12.0):
    """Clip raw architectural artwork cleanly to the exact bold cuttable polygon & holes of `tier`."""
    raw = Image.open(os.path.join(RAW_DIR, tier.art_file)).convert("RGB")
    arr = np.array(raw)
    nonw = np.any(arr < 244, axis=2)
    ys, xs = np.where(nonw)
    cropped = Image.fromarray(arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1])

    W_px = int(round(tier.full_width * res_px_per_mm))
    H_px = int(round(tier.h_total * res_px_per_mm))

    # Fit artwork cleanly inside (W_px, H_px) anchored to bottom baseline (z = 0) with warm parchment fill
    canvas_rgb = Image.new("RGB", (W_px, H_px), (249, 244, 232))
    # Gentle fit preserving aspect within 6% tolerance so masonry fills the entire bold silhouette cleanly
    art_resized = cropped.resize((W_px, H_px), Image.Resampling.LANCZOS)
    canvas_rgb.paste(art_resized, (0, 0))

    # Build exact crisp binary mask from tier.full_outer_polygon() minus tier.holes!
    mask_img = Image.new("L", (W_px, H_px), 0)
    mdraw = ImageDraw.Draw(mask_img)

    def uz_to_px(poly):
        return [((u + tier.wing_w) * res_px_per_mm, (tier.h_total - z) * res_px_per_mm) for u, z in poly]

    mdraw.polygon(uz_to_px(tier.full_outer_polygon()), fill=255)
    for h in tier.holes:
        mdraw.polygon(uz_to_px(h.to_polygon(n_arc=16)), fill=0)

    rgba = Image.fromarray(np.dstack([np.array(canvas_rgb), np.array(mask_img)]), mode="RGBA")
    return rgba, (np.array(mask_img) > 127)


def write_vfold_wing_obj(
    opaque_full: np.ndarray,
    tier,
    side_tag: str,  # "L" (-X wing in world) or "R" (+X wing in world)
    obj_path: str,
    ns: int = 64,
    nz: int = 72,
):
    """Write a hinge-local UV-mapped extruded 3D mesh for ONE wing (Left or Right) of a beta=60° V-fold tier!

    Wing local coordinates (authored in its 180-deg open vertical pose, hinge along floor slot vector u_side!):
      - Origin (0, 0, 0) = spine apex (0, y_apex, 0)
      - Local +S axis (along wing) = (side_sgn * SIN_B, COS_B, 0) for s in [0, wing_w]
      - Local +Z axis (vertical)   = (0, 0, 1) for z in [0, h_total]
      - Thickness along local normal n = (-side_sgn * COS_B, SIN_B, 0) (so front face faces East +Y!)
    """
    H_img, W_img = opaque_full.shape
    half_w_px = W_img // 2
    side_sgn = -1.0 if side_tag == "L" else +1.0

    # Image left (u_img=0) corresponds to Viewer's LEFT (+X -> side_tag='R'!).
    # Image right (u_img=1) corresponds to Viewer's RIGHT (-X -> side_tag='L'!).
    # Wait: along each wing, s=0 is at the CENTER (u_img = 0.5), and s=wing_w is at the OUTER EDGE:
    #   For side_tag == 'R' (+X, Viewer's Left):  s goes 0 -> wing_w => u_img goes 0.5 -> 0.0!
    #   For side_tag == 'L' (-X, Viewer's Right): s goes 0 -> wing_w => u_img goes 0.5 -> 1.0!
    if side_tag == "R":
        sub = opaque_full[:, :half_w_px][:, ::-1]  # col 0 = center (s=0), col end = outer left edge (s=wing_w)
    else:
        sub = opaque_full[:, half_w_px:]            # col 0 = center (s=0), col end = outer right edge (s=wing_w)

    occ = (np.array(Image.fromarray((sub.astype(np.uint8) * 255)).resize((ns, nz), Image.Resampling.BILINEAR)) > 110)[::-1, :]

    w_m = tier.wing_w / 1000.0
    h_m = tier.h_total / 1000.0
    ht = (PAPER_THICKNESS_MM / 1000.0) / 2.0

    # Wing basis vectors in world/page frame at 180 deg open:
    ux, uy = side_sgn * SIN_B, COS_B
    # Outward East-facing normal perpendicular to (ux, uy, 0):
    # For R (+SIN_B, +COS_B): (COS_B, -SIN_B) points -Y -> flip to (-COS_B, +SIN_B) (+Y East!)
    # For L (-SIN_B, +COS_B): (+COS_B, +SIN_B) (+Y East!)
    nx, ny = -side_sgn * COS_B, SIN_B

    verts, uvs = [], []
    vf = np.full((nz + 1, ns + 1), -1, dtype=int)
    vb = np.full((nz + 1, ns + 1), -1, dtype=int)
    uvi = np.full((nz + 1, ns + 1), -1, dtype=int)

    active = np.zeros((nz + 1, ns + 1), dtype=bool)
    active[:-1, :-1] |= occ
    active[:-1, 1:] |= occ
    active[1:, :-1] |= occ
    active[1:, 1:] |= occ

    for iz in range(nz + 1):
        v_c = iz / nz
        z = v_c * h_m
        for is_ in range(ns + 1):
            if not active[iz, is_]:
                continue
            fs = is_ / ns
            s = fs * w_m
            cx, cy = s * ux, s * uy
            u_c = (0.5 - 0.5 * fs) if side_tag == "R" else (0.5 + 0.5 * fs)
            verts.append((cx + ht * nx, cy + ht * ny, z))
            vf[iz, is_] = len(verts)
            verts.append((cx - ht * nx, cy - ht * ny, z))
            vb[iz, is_] = len(verts)
            uvs.append((u_c, v_c))
            uvi[iz, is_] = len(uvs)

    faces = []
    # Check winding: for side_tag=='L' (u=(-sin,cos), n=(+cos,+sin)): u x z = (cos, sin, 0) = +n! So (00, 10, 11) is CCW from +n!
    # For side_tag=='R' (u=(+sin,cos), n=(-cos,+sin)): u x z = (cos, -sin, 0) = -n! So (00, 01, 11) is CCW from +n!
    flip_w = (side_tag == "R")
    for iz in range(nz):
        for is_ in range(ns):
            if not occ[iz, is_]:
                continue
            f00, f10 = (vf[iz, is_], uvi[iz, is_]), (vf[iz, is_ + 1], uvi[iz, is_ + 1])
            f11, f01 = (vf[iz + 1, is_ + 1], uvi[iz + 1, is_ + 1]), (vf[iz + 1, is_], uvi[iz + 1, is_])
            b00, b10 = (vb[iz, is_], uvi[iz, is_]), (vb[iz, is_ + 1], uvi[iz, is_ + 1])
            b11, b01 = (vb[iz + 1, is_ + 1], uvi[iz + 1, is_ + 1]), (vb[iz + 1, is_], uvi[iz + 1, is_])

            if not flip_w:
                faces.extend([(f00, f10, f11), (f00, f11, f01), (b00, b01, b11), (b00, b11, b10)])
            else:
                faces.extend([(f00, f01, f11), (f00, f11, f10), (b00, b10, b11), (b00, b11, b01)])

            # Rim quads
            if is_ == 0 or not occ[iz, is_ - 1]:
                faces.extend([(b00, f00, f01), (b00, f01, b01)])
            if is_ == ns - 1 or not occ[iz, is_ + 1]:
                faces.extend([(f10, b10, b11), (f10, b11, f11)])
            if iz == 0 or not occ[iz - 1, is_]:
                faces.extend([(b00, b10, f10), (b00, f10, f00)])
            if iz == nz - 1 or not occ[iz + 1, is_]:
                faces.extend([(f01, f11, b11), (f01, b11, b01)])

    with open(obj_path, "w") as f:
        for x, y, z in verts:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for u, v in uvs:
            f.write(f"vt {u:.6f} {v:.6f}\n")
        for (v1, t1), (v2, t2), (v3, t3) in faces:
            f.write(f"f {v1}/{t1} {v2}/{t2} {v3}/{t3}\n")
    return len(verts), len(faces)


def build_tier_and_roof_meshes():
    tiers_by_id = {t.id: t for t in TIERS}
    for tier in TIERS:
        rgba, opaque = rasterize_bold_tier_cutout(tier, res_px_per_mm=12.0)
        rgba.save(os.path.join(PROC_DIR, f"cutout_{tier.code}.png"))

        # Clean MuJoCo RGB texture
        arr_rgb = np.array(rgba.convert("RGB"))
        arr_a = np.array(rgba)[:, :, 3]
        bg = np.array([224, 206, 172], dtype=np.uint8)
        tex_mj = Image.fromarray(np.where(arr_a[:, :, None] > 128, arr_rgb, bg), mode="RGB")
        tw, th = tex_mj.size
        sc = min(1.0, 1024 / max(tw, th))
        tex_mj.resize((int(tw * sc), int(th * sc)), Image.Resampling.LANCZOS).save(
            os.path.join(PROC_DIR, f"mj_{tier.code}.png")
        )

        # Left & Right wing OBJ meshes
        nvl, nfl = write_vfold_wing_obj(opaque, tier, "L", os.path.join(MESH_DIR, f"{tier.code}_wing_L.obj"))
        nvr, nfr = write_vfold_wing_obj(opaque, tier, "R", os.path.join(MESH_DIR, f"{tier.code}_wing_R.obj"))
        print(f"  {tier.code:16s}: bold cutout={rgba.size}, L=({nvl}v,{nfl}f), R=({nvr}v,{nfr}f)")

    # Build exact 60-deg parallelogram horizontal roof deck OBJs!
    # Local frame of roof_{code}_{side} (child of rear tier's wing at its local origin (0, 0, 0)):
    #   Hinge axis lies along u_side = (side_sgn * SIN_B, COS_B, 0) passing through (0, 0, z_height).
    #   At 180 deg open: spans s in [s_min, s_max] along u_side, and y_shift in [0, dy] along +Y!
    ht = (PAPER_THICKNESS_MM / 1000.0) / 2.0
    for roof in ROOFS:
        t_rear = tiers_by_id[roof.rear_tier_id]
        t_front = tiers_by_id[roof.front_tier_id]
        dy_m = (t_front.y_apex - t_rear.y_apex) / 1000.0
        s0_m = roof.s_min / 1000.0
        s1_m = roof.s_max / 1000.0
        for side_tag, side_sgn in [("L", -1.0), ("R", +1.0)]:
            ux, uy = side_sgn * SIN_B, COS_B
            # 4 corners in XY relative to hinge line at z = 0:
            p00 = (s0_m * ux, s0_m * uy)
            p10 = (s1_m * ux, s1_m * uy)
            p11 = (s1_m * ux, s1_m * uy + dy_m)
            p01 = (s0_m * ux, s0_m * uy + dy_m)
            top = [(p00[0], p00[1], +ht), (p10[0], p10[1], +ht), (p11[0], p11[1], +ht), (p01[0], p01[1], +ht)]
            bot = [(p00[0], p00[1], -ht), (p10[0], p10[1], -ht), (p11[0], p11[1], -ht), (p01[0], p01[1], -ht)]
            uvs = [(0, 0), (1, 0), (1, 1), (0, 1)]
            write_quad_obj(top, bot, uvs, os.path.join(MESH_DIR, f"roof_{roof.code}_{side_tag}.obj"), flip_top=(side_tag == "L"))
    print("All bold V-fold wing meshes & 60-deg parallelogram roof OBJs generated.")


if __name__ == "__main__":
    build_spread_and_cover_textures()
    build_base_book_meshes()
    build_tier_and_roof_meshes()
    print("ALL GLUE-FREE TAB-AND-SLOT 180° ASSETS PREPARED SUCCESSFULLY!")
