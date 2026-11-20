"""Generate 1:1 exact-scale printable A4 cutout sheets (multi-page PDF + 300 DPI PNGs)
for the Third Temple Pop-Up Card (Psalm 122:1, NRSVue).

All geometry is imported directly from `card_spec.py` so the physical paper
cutouts match the MuJoCo 3D physics simulation down to 0.1 mm.
"""

import os
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from reportlab.pdfgen import canvas as rl_canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm as RL_MM
from reportlab.lib import colors

from card_spec import (
    LAYERS, SIDE_WALLS, A4_WIDTH_MM, A4_HEIGHT_MM, FOLDED_WIDTH_MM,
    FOLDED_LENGTH_MM, HALF_W_MM, GLUE_TAB_MM,
    SCRIPTURE_FULL, SCRIPTURE_REF, CARD_TITLE,
)

BASE_DIR = "/home/ubuntu/popupthethirdtemple"
PROC_DIR = os.path.join(BASE_DIR, "assets", "processed")
CUTOUT_DIR = os.path.join(BASE_DIR, "cutouts")
os.makedirs(CUTOUT_DIR, exist_ok=True)

DPI = 300
PX_PER_MM = DPI / 25.4
A4_W_PX = int(round(A4_WIDTH_MM * PX_PER_MM))    # 2480 px
A4_H_PX = int(round(A4_HEIGHT_MM * PX_PER_MM))   # 3508 px

FONT_REG = "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"
FONT_ITAL = "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf"
FONT_SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_SANS_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# Standard paper-craft line color palette
COL_CUT = (196, 30, 36, 255)        # Solid crimson red = CUT
COL_VALLEY = (24, 92, 178, 255)     # Blue dash-dot = VALLEY FOLD
COL_MOUNTAIN = (28, 128, 68, 255)   # Green dashed = MOUNTAIN FOLD
COL_TAB_FILL = (238, 230, 212, 255) # Warm hatched glue tab
COL_TAB_HATCH = (195, 180, 150, 255)
COL_INK = (38, 30, 22, 255)
COL_MUTED = (105, 92, 76, 255)
COL_GOLD = (162, 122, 42, 255)


def mm_px(v: float) -> int:
    return int(round(v * PX_PER_MM))


def draw_dashed_line(draw: ImageDraw.ImageDraw, p0, p1, color, width=3, dash=18, gap=10, dot=False):
    """Draw a crisp dashed (mountain) or dash-dot (valley) fold line."""
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    dist = (dx * dx + dy * dy) ** 0.5
    if dist < 1e-3:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(pos + dash, dist)
        draw.line([(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)], fill=color, width=width)
        pos = end + gap
        if dot and pos < dist:
            dend = min(pos + max(4, width + 1), dist)
            draw.line([(x0 + ux * pos, y0 + uy * pos), (x0 + ux * dend, y0 + uy * dend)], fill=color, width=width)
            pos = dend + gap


def draw_hatched_tab(draw: ImageDraw.ImageDraw, x0, y0, x1, y1, label: str, font, border_col=COL_CUT, skip_side="top"):
    """Draw a beveled cardstock glue tab with diagonal hatch lines and clear label."""
    bevel = min(mm_px(2.5), int(abs(x1 - x0) * 0.15), int(abs(y1 - y0) * 0.4))
    if skip_side == "top":
        poly = [(x0, y0), (x1, y0), (x1 - bevel, y1), (x0 + bevel, y1)]
    elif skip_side == "bottom":
        poly = [(x0 + bevel, y0), (x1 - bevel, y0), (x1, y1), (x0, y1)]
    elif skip_side == "left":
        poly = [(x0, y0), (x1, y0 + bevel), (x1, y1 - bevel), (x0, y1)]
    elif skip_side == "right":
        poly = [(x0, y0 + bevel), (x1, y0), (x1, y1), (x0, y1 - bevel)]
    else:
        poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    draw.polygon(poly, fill=COL_TAB_FILL)
    # Subtle diagonal hatching clipped visually inside rect
    step = 18
    for hx in range(int(x0) - int(y1 - y0), int(x1) + int(y1 - y0), step):
        lx0, ly0 = hx, y0
        lx1, ly1 = hx + (y1 - y0), y1
        # Clip to inner box roughly
        cx0 = max(x0 + bevel, lx0)
        cx1 = min(x1 - bevel, lx1)
        if cx1 > cx0:
            t0 = (cx0 - lx0) / max(1, lx1 - lx0)
            t1 = (cx1 - lx0) / max(1, lx1 - lx0)
            draw.line(
                [(cx0, ly0 + t0 * (ly1 - ly0)), (cx1, ly0 + t1 * (ly1 - ly0))],
                fill=COL_TAB_HATCH, width=2
            )

    # Cut outline on the 3 outer edges (hinge edge gets drawn separately as fold line)
    for i in range(4):
        a, b = poly[i], poly[(i + 1) % 4]
        is_skip = (
            (skip_side == "top" and i == 0)
            or (skip_side == "bottom" and i == 2)
            or (skip_side == "left" and i == 3)
            or (skip_side == "right" and i == 1)
        )
        if not is_skip:
            draw.line([a, b], fill=border_col, width=4)

    if label:
        bb = draw.textbbox((0, 0), label, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0
        draw.text((cx - tw / 2.0, cy - th / 2.0 - 2), label, font=font, fill=COL_INK)


def draw_calibration_ruler(draw: ImageDraw.ImageDraw, x_mm: float, y_mm: float, length_mm: float = 100.0):
    """Draw a precise 0-100 mm print scale verification bar."""
    x0 = mm_px(x_mm)
    y0 = mm_px(y_mm)
    w = mm_px(length_mm)
    h = mm_px(4.5)
    f_sm = ImageFont.truetype(FONT_SANS, 22)
    f_b = ImageFont.truetype(FONT_SANS_B, 24)

    draw.rectangle([x0, y0, x0 + w, y0 + h], outline=COL_INK, width=3, fill=(255, 255, 255, 255))
    for cm in range(int(length_mm // 10)):
        cx0 = x0 + mm_px(cm * 10)
        cx1 = x0 + mm_px((cm + 1) * 10)
        if cm % 2 == 0:
            draw.rectangle([cx0, y0, cx1, y0 + h // 2], fill=COL_INK)
        draw.line([(cx0, y0), (cx0, y0 + h + 8)], fill=COL_INK, width=2)
        draw.text((cx0 - 8, y0 + h + 10), f"{cm}", font=f_sm, fill=COL_INK)
    draw.line([(x0 + w, y0), (x0 + w, y0 + h + 8)], fill=COL_INK, width=2)
    draw.text((x0 + w - 18, y0 + h + 10), f"{int(length_mm//10)} cm", font=f_sm, fill=COL_INK)
    draw.text((x0, y0 - 34), "PRINT SCALE CHECK: Print A4 at 100% / Actual Size (Do NOT Fit to Page)", font=f_b, fill=COL_CUT)


def draw_legend_bar(draw: ImageDraw.ImageDraw, x_mm: float, y_mm: float):
    """Draw compact cut / valley-fold / mountain-fold / glue legend."""
    f = ImageFont.truetype(FONT_SANS_B, 23)
    x = mm_px(x_mm)
    y = mm_px(y_mm)
    items = [
        ("CUT (Solid Red)", "cut"),
        ("VALLEY FOLD (Blue Dash-Dot)", "valley"),
        ("MOUNTAIN FOLD (Green Dash)", "mountain"),
        ("GLUE TAB (Hatched)", "tab"),
    ]
    for txt, kind in items:
        if kind == "cut":
            draw.line([(x, y + 14), (x + 70, y + 14)], fill=COL_CUT, width=5)
        elif kind == "valley":
            draw_dashed_line(draw, (x, y + 14), (x + 70, y + 14), COL_VALLEY, width=5, dash=20, gap=9, dot=True)
        elif kind == "mountain":
            draw_dashed_line(draw, (x, y + 14), (x + 70, y + 14), COL_MOUNTAIN, width=5, dash=18, gap=10, dot=False)
        elif kind == "tab":
            draw.rectangle([x, y + 2, x + 70, y + 26], fill=COL_TAB_FILL, outline=COL_CUT, width=3)
            draw.line([(x + 10, y + 2), (x + 34, y + 26)], fill=COL_TAB_HATCH, width=2)
            draw.line([(x + 36, y + 2), (x + 60, y + 26)], fill=COL_TAB_HATCH, width=2)
        draw.text((x + 84, y), txt, font=f, fill=COL_INK)
        bb = draw.textbbox((0, 0), txt, font=f)
        x += (bb[2] - bb[0]) + 130


def draw_sheet_header(draw: ImageDraw.ImageDraw, sheet_num: int, total_sheets: int, title: str, subtitle: str):
    f_t = ImageFont.truetype(FONT_BOLD, 42)
    f_s = ImageFont.truetype(FONT_ITAL, 28)
    f_p = ImageFont.truetype(FONT_SANS_B, 26)
    draw.text((mm_px(10), mm_px(7)), title, font=f_t, fill=(28, 52, 92, 255))
    draw.text((mm_px(10), mm_px(12.5)), subtitle, font=f_s, fill=COL_GOLD)
    pg = f"Sheet {sheet_num} of {total_sheets}  |  A4 1:1 Scale"
    bb = draw.textbbox((0, 0), pg, font=f_p)
    draw.text((A4_W_PX - mm_px(10) - (bb[2] - bb[0]), mm_px(8)), pg, font=f_p, fill=COL_INK)
    draw.line([(mm_px(10), mm_px(17.5)), (A4_W_PX - mm_px(10), mm_px(17.5))], fill=COL_GOLD, width=4)


def overlay_cutout_with_red_contour(
    sheet: Image.Image,
    cutout_rgba: Image.Image,
    dest_x_mm: float,
    dest_y_top_mm: float,
    width_mm: float,
    height_mm: float,
    contour_offset_px: int = 8,
):
    """Paste an RGBA cutout at exact 1:1 mm dimensions and draw crisp red outer+interior cut lines."""
    tw = mm_px(width_mm)
    th = mm_px(height_mm)
    resized = cutout_rgba.resize((tw, th), Image.Resampling.LANCZOS)
    alpha = np.array(resized)[:, :, 3] > 128

    # Dilate slightly (0.7 mm bleed halo) so cutting along the red line leaves a clean paper edge
    dil = ndimage.binary_dilation(alpha, iterations=contour_offset_px)
    # 4-pixel-thick red contour = boundary of dilated mask
    eroded = ndimage.binary_erosion(dil, iterations=4)
    contour = dil & (~eroded)

    # Create overlay image with warm cream paper bleed inside dil + artwork + red cut contour
    overlay = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    arr_ov = np.zeros((th, tw, 4), dtype=np.uint8)
    # Fill bleed region with clean ivory cardstock
    arr_ov[dil] = [252, 249, 242, 255]
    # Draw crisp red cut line
    arr_ov[contour] = list(COL_CUT)
    overlay = Image.fromarray(arr_ov, mode="RGBA")
    # Composite artwork cleanly over the ivory bleed (preserving red contour on outside)
    composed = Image.alpha_composite(overlay, resized)
    # Re-stamp red contour on top so cut line is always crisp and uninterrupted
    c_arr = np.array(composed)
    c_arr[contour] = list(COL_CUT)
    composed = Image.fromarray(c_arr, mode="RGBA")

    x_px = mm_px(dest_x_mm)
    y_px = mm_px(dest_y_top_mm)
    sheet.paste(composed, (x_px, y_px), composed)
    return x_px, y_px, tw, th


def build_sheet_1_base_inside():
    """Sheet 1: Exact 210 x 297 mm A4 Base Card Inside (Back Wall + Floor Courtyard + Glue Guides)."""
    sheet = Image.new("RGBA", (A4_W_PX, A4_H_PX), (255, 255, 255, 255))
    back = Image.open(os.path.join(PROC_DIR, "tex_back_wall.png")).convert("RGBA").resize((A4_W_PX, A4_H_PX // 2), Image.Resampling.LANCZOS)
    floor = Image.open(os.path.join(PROC_DIR, "tex_floor_courtyard.png")).convert("RGBA").resize((A4_W_PX, A4_H_PX - A4_H_PX // 2), Image.Resampling.LANCZOS)

    sheet.paste(back, (0, 0))
    sheet.paste(floor, (0, A4_H_PX // 2))

    draw = ImageDraw.Draw(sheet, "RGBA")
    f_guide = ImageFont.truetype(FONT_SANS_B, 22)
    f_tiny = ImageFont.truetype(FONT_SANS, 19)

    spine_y = mm_px(FOLDED_LENGTH_MM)

    # Central horizontal spine VALLEY FOLD line
    draw_dashed_line(draw, (0, spine_y), (A4_W_PX, spine_y), COL_VALLEY, width=5, dash=26, gap=12, dot=True)
    # Small edge tags for spine fold
    draw.rectangle([mm_px(2), spine_y - 28, mm_px(36), spine_y - 2], fill=(255, 255, 255, 210))
    draw.text((mm_px(3.5), spine_y - 26), "VALLEY FOLD (SPINE)", font=f_tiny, fill=COL_VALLEY)

    # Glue target guides on FLOOR for Layers 1..5 (tabs fold backward toward spine: [d - 8mm, d])
    for layer in LAYERS:
        y_hinge = spine_y + mm_px(layer.d_floor)
        y_tab_top = spine_y + mm_px(layer.d_floor - GLUE_TAB_MM)
        x0 = mm_px(HALF_W_MM - layer.width / 2.0)
        x1 = mm_px(HALF_W_MM + layer.width / 2.0)
        # Translucent target strip so artwork still looks lovely even if slightly visible
        draw.rectangle([x0, y_tab_top, x1, y_hinge], fill=(255, 252, 240, 125), outline=(140, 90, 40, 195), width=2)
        draw.line([(x0, y_hinge), (x1, y_hinge)], fill=COL_VALLEY, width=3)
        lbl = f"GLUE TAB L{layer.id} ({layer.short_label}) — Hinge at {layer.d_floor:.0f} mm"
        bb = draw.textbbox((0, 0), lbl, font=f_tiny)
        draw.text(((x0 + x1) / 2.0 - (bb[2] - bb[0]) / 2.0, (y_tab_top + y_hinge) / 2.0 - 11), lbl, font=f_tiny, fill=(72, 42, 18, 220))

    # Glue target guides on BACK WALL for Layer 1 roof bridges (tabs fold DOWNWARD: [z - 8mm, z])
    layer1 = LAYERS[0]
    for b in layer1.bridges:
        y_hinge = spine_y - mm_px(b.z_height)
        y_tab_bot = spine_y - mm_px(b.z_height - GLUE_TAB_MM)
        x0 = mm_px(HALF_W_MM + b.x_min)
        x1 = mm_px(HALF_W_MM + b.x_max)
        draw.rectangle([x0, y_hinge, x1, y_tab_bot], fill=(255, 252, 240, 145), outline=(140, 90, 40, 210), width=2)
        draw.line([(x0, y_hinge), (x1, y_hinge)], fill=COL_VALLEY, width=3)
        short_b = b.name.replace("bridge", "B").upper()
        bb = draw.textbbox((0, 0), short_b, font=f_tiny)
        draw.text(((x0 + x1) / 2.0 - (bb[2] - bb[0]) / 2.0, (y_hinge + y_tab_bot) / 2.0 - 11), short_b, font=f_tiny, fill=(72, 42, 18, 230))

    # Glue target guides for Left & Right Side Walls (tabs fold OUTWARD away from center)
    for sw in SIDE_WALLS:
        x_hinge = mm_px(HALF_W_MM + sw.x_pos)
        x_tab = mm_px(HALF_W_MM + sw.x_pos + sw.side * GLUE_TAB_MM)
        xa, xb = min(x_hinge, x_tab), max(x_hinge, x_tab)
        # Floor strip
        y_f0 = spine_y
        y_f1 = spine_y + mm_px(sw.y_length)
        draw.rectangle([xa, y_f0, xb, y_f1], fill=(255, 252, 240, 140), outline=(140, 90, 40, 200), width=2)
        draw.line([(x_hinge, y_f0), (x_hinge, y_f1)], fill=COL_VALLEY, width=3)
        # Back-wall strip
        y_b0 = spine_y - mm_px(sw.height)
        y_b1 = spine_y
        draw.rectangle([xa, y_b0, xb, y_b1], fill=(255, 252, 240, 140), outline=(140, 90, 40, 200), width=2)
        draw.line([(x_hinge, y_b0), (x_hinge, y_b1)], fill=COL_VALLEY, width=3)
        tag = "SW-L" if sw.side < 0 else "SW-R"
        draw.text((xa + 8, spine_y + mm_px(35)), tag, font=f_guide, fill=(72, 42, 18, 230))

    out = os.path.join(CUTOUT_DIR, "sheet_01_base_card_inside.png")
    sheet.convert("RGB").save(out, dpi=(DPI, DPI))
    return out


def build_sheet_2_base_outside():
    """Sheet 2: Exact 210 x 297 mm A4 Base Card Outside (Front Cover + Back Cover)."""
    sheet = Image.new("RGBA", (A4_W_PX, A4_H_PX), (247, 241, 227, 255))
    front = Image.open(os.path.join(PROC_DIR, "tex_front_cover.png")).convert("RGBA").resize((A4_W_PX, A4_H_PX // 2), Image.Resampling.LANCZOS)
    back = Image.open(os.path.join(PROC_DIR, "tex_back_cover.png")).convert("RGBA").resize((A4_W_PX, A4_H_PX - A4_H_PX // 2), Image.Resampling.LANCZOS)

    # Rotate Front Cover 180 deg in top half so when Sheet 1 & Sheet 2 are printed duplex (long-edge flip)
    # and folded in half along midline, Front Cover faces right-side-up on the folded front!
    front_rot = front.rotate(180)
    sheet.paste(front_rot, (0, 0))
    sheet.paste(back, (0, A4_H_PX // 2))

    draw = ImageDraw.Draw(sheet, "RGBA")
    spine_y = mm_px(FOLDED_LENGTH_MM)
    draw_dashed_line(draw, (0, spine_y), (A4_W_PX, spine_y), COL_MOUNTAIN, width=4, dash=24, gap=14, dot=False)

    out = os.path.join(CUTOUT_DIR, "sheet_02_base_card_outside.png")
    sheet.convert("RGB").save(out, dpi=(DPI, DPI))
    return out


def build_sheet_3_cutouts_a():
    """Sheet 3: Cutout Parts A — Layer 1 (Inner Sanctuary) & Layer 2 (Grand Porch & Pillars)."""
    sheet = Image.new("RGBA", (A4_W_PX, A4_H_PX), (255, 255, 255, 255))
    draw = ImageDraw.Draw(sheet, "RGBA")
    f_lbl = ImageFont.truetype(FONT_SANS_B, 28)
    f_tab = ImageFont.truetype(FONT_SANS_B, 21)
    f_sm = ImageFont.truetype(FONT_SANS, 20)

    draw_sheet_header(
        draw, 3, 5,
        "CUTOUT PARTS A — Inner Sanctuary (L1) & Grand Porch (L2)",
        f"{CARD_TITLE} Pop-Up Card · {SCRIPTURE_REF}"
    )
    draw_legend_bar(draw, 10, 20.5)

    # --- Layer 1: Inner Sanctuary (154.0 x 96.8 mm) ---
    l1 = LAYERS[0]
    x1_mm = (A4_WIDTH_MM - l1.width) / 2.0
    y1_mm = 36.0
    draw.text((mm_px(x1_mm), mm_px(y1_mm - 5.5)), f"PART 1 — {l1.name}  ({l1.width:.0f} × {l1.h_total:.1f} mm)", font=f_lbl, fill=COL_INK)

    img1 = Image.open(os.path.join(PROC_DIR, f"cutout_{l1.code}.png")).convert("RGBA")
    x1_px, y1_px, w1_px, h1_px = overlay_cutout_with_red_contour(sheet, img1, x1_mm, y1_mm, l1.width, l1.h_total)
    # Bottom glue tab (folds BACKWARD = MOUNTAIN FOLD from front face!)
    tab1_y0 = y1_px + h1_px
    tab1_y1 = tab1_y0 + mm_px(GLUE_TAB_MM)
    draw_hatched_tab(draw, x1_px + mm_px(4), tab1_y0, x1_px + w1_px - mm_px(4), tab1_y1, "TAB T1-FLOOR: Fold BACK (Mountain) & Glue to Floor L1 (22 mm)", f_tab, skip_side="top")
    draw_dashed_line(draw, (x1_px + mm_px(4), tab1_y0), (x1_px + w1_px - mm_px(4), tab1_y0), COL_MOUNTAIN, width=4, dash=18, gap=10)

    # Clean outside-margin height callouts showing where Layer 2 roof bridges attach (z = 48 mm) without marring artwork
    by_l2 = y1_px + h1_px - mm_px(48.0)
    draw.line([(x1_px - mm_px(18), by_l2), (x1_px - mm_px(2), by_l2)], fill=COL_VALLEY, width=3)
    draw.text((x1_px - mm_px(24), by_l2 - 28), "B2-L (48mm)", font=f_sm, fill=COL_VALLEY)
    draw.line([(x1_px + w1_px + mm_px(2), by_l2), (x1_px + w1_px + mm_px(18), by_l2)], fill=COL_VALLEY, width=3)
    draw.text((x1_px + w1_px + mm_px(2), by_l2 - 28), "B2-R (48mm)", font=f_sm, fill=COL_VALLEY)

    # --- Layer 2: Grand Porch & Twin Pillars (154.0 x 82.0 mm) ---
    l2 = LAYERS[1]
    x2_mm = (A4_WIDTH_MM - l2.width) / 2.0
    y2_mm = 158.0
    draw.text((mm_px(x2_mm), mm_px(y2_mm - 5.5)), f"PART 2 — {l2.name}  ({l2.width:.0f} × {l2.h_total:.1f} mm)", font=f_lbl, fill=COL_INK)

    img2 = Image.open(os.path.join(PROC_DIR, f"cutout_{l2.code}.png")).convert("RGBA")
    x2_px, y2_px, w2_px, h2_px = overlay_cutout_with_red_contour(sheet, img2, x2_mm, y2_mm, l2.width, l2.h_total)
    # Mark hollow portal & arch cutouts cleanly centered inside the pure-white openings
    bbp = draw.textbbox((0, 0), "CUT OUT PORTAL", font=f_tab)
    draw.text((x2_px + w2_px // 2 - (bbp[2] - bbp[0]) // 2, y2_px + int(h2_px * 0.60)), "CUT OUT PORTAL", font=f_tab, fill=COL_CUT)
    for frac_x in (0.068, 0.168, 0.268, 0.732, 0.832, 0.932):
        bbc = draw.textbbox((0, 0), "CUT", font=f_sm)
        draw.text((x2_px + int(w2_px * frac_x) - (bbc[2] - bbc[0]) // 2, y2_px + int(h2_px * 0.68)), "CUT", font=f_sm, fill=COL_CUT)

    tab2_y0 = y2_px + h2_px
    tab2_y1 = tab2_y0 + mm_px(GLUE_TAB_MM)
    draw_hatched_tab(draw, x2_px + mm_px(4), tab2_y0, x2_px + w2_px - mm_px(4), tab2_y1, "TAB T2-FLOOR: Fold BACK (Mountain) & Glue to Floor L2 (44 mm)", f_tab, skip_side="top")
    draw_dashed_line(draw, (x2_px + mm_px(4), tab2_y0), (x2_px + w2_px - mm_px(4), tab2_y0), COL_MOUNTAIN, width=4, dash=18, gap=10)

    # Calibration ruler at bottom
    draw_calibration_ruler(draw, 15.0, 274.0, 100.0)

    out = os.path.join(CUTOUT_DIR, "sheet_03_cutouts_layers_1_2.png")
    sheet.convert("RGB").save(out, dpi=(DPI, DPI))
    return out


def build_sheet_4_cutouts_b():
    """Sheet 4: Cutout Parts B — Layers 3, 4, 5 + Left & Right 45° Gusseted Side Colonnade Walls."""
    sheet = Image.new("RGBA", (A4_W_PX, A4_H_PX), (255, 255, 255, 255))
    draw = ImageDraw.Draw(sheet, "RGBA")
    f_lbl = ImageFont.truetype(FONT_SANS_B, 27)
    f_tab = ImageFont.truetype(FONT_SANS_B, 20)
    f_sm = ImageFont.truetype(FONT_SANS, 19)

    draw_sheet_header(
        draw, 4, 5,
        "CUTOUT PARTS B — Altar (L3), East Gate (L4), Steps (L5) & Side Walls",
        f"{CARD_TITLE} Pop-Up Card · {SCRIPTURE_REF}"
    )
    draw_legend_bar(draw, 10, 20.5)

    # --- Layer 3: Horned Altar & Pavilions (148.0 x 61.2 mm) ---
    l3 = LAYERS[2]
    x3_mm = (A4_WIDTH_MM - l3.width) / 2.0
    y3_mm = 34.0
    draw.text((mm_px(x3_mm), mm_px(y3_mm - 5.2)), f"PART 3 — {l3.name}  ({l3.width:.0f} × {l3.h_total:.1f} mm)", font=f_lbl, fill=COL_INK)
    img3 = Image.open(os.path.join(PROC_DIR, f"cutout_{l3.code}.png")).convert("RGBA")
    x3_px, y3_px, w3_px, h3_px = overlay_cutout_with_red_contour(sheet, img3, x3_mm, y3_mm, l3.width, l3.h_total)
    t3_y0 = y3_px + h3_px
    draw_hatched_tab(draw, x3_px + mm_px(4), t3_y0, x3_px + w3_px - mm_px(4), t3_y0 + mm_px(GLUE_TAB_MM), "TAB T3-FLOOR: Fold BACK (Mountain) & Glue to Floor L3 (66 mm)", f_tab, skip_side="top")
    draw_dashed_line(draw, (x3_px + mm_px(4), t3_y0), (x3_px + w3_px - mm_px(4), t3_y0), COL_MOUNTAIN, width=4)

    # --- Layer 4: East Gate & Ramparts (136.0 x 56.5 mm) ---
    l4 = LAYERS[3]
    x4_mm = (A4_WIDTH_MM - l4.width) / 2.0
    y4_mm = 114.0
    draw.text((mm_px(x4_mm), mm_px(y4_mm - 5.2)), f"PART 4 — {l4.name}  ({l4.width:.0f} × {l4.h_total:.1f} mm)", font=f_lbl, fill=COL_INK)
    img4 = Image.open(os.path.join(PROC_DIR, f"cutout_{l4.code}.png")).convert("RGBA")
    x4_px, y4_px, w4_px, h4_px = overlay_cutout_with_red_contour(sheet, img4, x4_mm, y4_mm, l4.width, l4.h_total)
    draw.text((x4_px + w4_px // 2 - 68, y4_px + int(h4_px * 0.65)), "CUT OUT", font=f_tab, fill=COL_CUT)
    draw.text((x4_px + w4_px // 2 - 78, y4_px + int(h4_px * 0.75)), "EAST GATE", font=f_sm, fill=COL_CUT)
    t4_y0 = y4_px + h4_px
    draw_hatched_tab(draw, x4_px + mm_px(4), t4_y0, x4_px + w4_px - mm_px(4), t4_y0 + mm_px(GLUE_TAB_MM), "TAB T4-FLOOR: Fold BACK (Mountain) & Glue to Floor L4 (84 mm)", f_tab, skip_side="top")
    draw_dashed_line(draw, (x4_px + mm_px(4), t4_y0), (x4_px + w4_px - mm_px(4), t4_y0), COL_MOUNTAIN, width=4)

    # --- Layer 5: Processional Steps (128.0 x 28.0 mm) ---
    l5 = LAYERS[4]
    x5_mm = (A4_WIDTH_MM - l5.width) / 2.0
    y5_mm = 188.0
    draw.text((mm_px(x5_mm), mm_px(y5_mm - 5.0)), f"PART 5 — {l5.name}  ({l5.width:.0f} × {l5.h_total:.1f} mm)", font=f_lbl, fill=COL_INK)
    img5 = Image.open(os.path.join(PROC_DIR, f"cutout_{l5.code}.png")).convert("RGBA")
    x5_px, y5_px, w5_px, h5_px = overlay_cutout_with_red_contour(sheet, img5, x5_mm, y5_mm, l5.width, l5.h_total)
    t5_y0 = y5_px + h5_px
    draw_hatched_tab(draw, x5_px + mm_px(4), t5_y0, x5_px + w5_px - mm_px(4), t5_y0 + mm_px(GLUE_TAB_MM), "TAB T5-FLOOR: Fold BACK (Mountain) & Glue to Floor L5 (106 mm)", f_tab, skip_side="top")
    draw_dashed_line(draw, (x5_px + mm_px(4), t5_y0), (x5_px + w5_px - mm_px(4), t5_y0), COL_MOUNTAIN, width=4)

    # --- Parts 6L & 6R: Mirror-Symmetric Left & Right 45-Degree Gusseted Side Colonnade Walls ---
    side_tex = Image.open(os.path.join(PROC_DIR, "tex_side_colonnade.png")).convert("RGBA")
    y_sw_mm = 236.0
    for idx, sw in enumerate(SIDE_WALLS):
        sx_mm = 8.0 if idx == 0 else 118.0
        w_sw = mm_px(sw.y_length)
        h_sw = mm_px(sw.height)
        x_px = mm_px(sx_mm)
        y_px = mm_px(y_sw_mm)
        is_left = (sw.side < 0)
        part_tag = "PART 6L — Left Side Wall (Mirrored)" if is_left else "PART 6R — Right Side Wall"
        draw.text((x_px, y_px - mm_px(5.0)), f"{part_tag} ({sw.y_length:.0f} × {sw.height:.0f} mm)", font=f_tab, fill=COL_INK)

        panel = side_tex.resize((w_sw, h_sw), Image.Resampling.LANCZOS)
        if is_left:
            panel = panel.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        sheet.paste(panel, (x_px, y_px))
        # Outer red cut border on top edge
        draw.line([(x_px, y_px), (x_px + w_sw, y_px)], fill=COL_CUT, width=4)

        # Bottom floor glue tab (folds OUTWARD -> Mountain fold from inside artwork face!)
        draw_hatched_tab(draw, x_px, y_px + h_sw, x_px + w_sw, y_px + h_sw + mm_px(GLUE_TAB_MM), f"SW-{'L' if is_left else 'R'} FLOOR TAB (Fold Back / Outward)", f_sm, skip_side="top")
        draw_dashed_line(draw, (x_px, y_px + h_sw), (x_px + w_sw, y_px + h_sw), COL_MOUNTAIN, width=4)

        if is_left:
            # Left Side Wall viewed from inside courtyard: Back Wall edge is on RIGHT!
            draw.line([(x_px, y_px), (x_px, y_px + h_sw)], fill=COL_CUT, width=4)
            draw_hatched_tab(draw, x_px + w_sw, y_px, x_px + w_sw + mm_px(GLUE_TAB_MM), y_px + h_sw, "", f_sm, skip_side="left")
            draw_dashed_line(draw, (x_px + w_sw, y_px), (x_px + w_sw, y_px + h_sw), COL_MOUNTAIN, width=4)
            # 45-deg diagonal gusset from bottom-right (spine corner) up-left!
            draw_dashed_line(draw, (x_px + w_sw, y_px + h_sw), (x_px + w_sw - h_sw, y_px), COL_VALLEY, width=5, dash=14, gap=8, dot=True)
            draw.text((x_px + w_sw - mm_px(9.0), y_px + mm_px(2.0)), "45°", font=f_sm, fill=COL_VALLEY)
        else:
            # Right Side Wall viewed from inside courtyard: Back Wall edge is on LEFT!
            draw.line([(x_px + w_sw, y_px), (x_px + w_sw, y_px + h_sw)], fill=COL_CUT, width=4)
            draw_hatched_tab(draw, x_px - mm_px(GLUE_TAB_MM), y_px, x_px, y_px + h_sw, "", f_sm, skip_side="right")
            draw_dashed_line(draw, (x_px, y_px), (x_px, y_px + h_sw), COL_MOUNTAIN, width=4)
            # 45-deg diagonal gusset from bottom-left (spine corner) up-right!
            draw_dashed_line(draw, (x_px, y_px + h_sw), (x_px + h_sw, y_px), COL_VALLEY, width=5, dash=14, gap=8, dot=True)
            draw.text((x_px + mm_px(2.5), y_px + mm_px(2.0)), "45°", font=f_sm, fill=COL_VALLEY)

    draw.text((mm_px(10), mm_px(274)), "Tip: Score all fold lines firmly with a butter knife or bone folder + ruler BEFORE cutting out parts.", font=f_tab, fill=COL_GOLD)

    out = os.path.join(CUTOUT_DIR, "sheet_04_cutouts_layers_3_4_5_sides.png")
    sheet.convert("RGB").save(out, dpi=(DPI, DPI))
    return out


def build_sheet_5_bridges_and_instructions():
    """Sheet 5: All 10 Horizontal Roof Bridges + Illustrated Step-by-Step Assembly Instructions."""
    sheet = Image.new("RGBA", (A4_W_PX, A4_H_PX), (255, 255, 255, 255))
    draw = ImageDraw.Draw(sheet, "RGBA")
    f_h = ImageFont.truetype(FONT_BOLD, 34)
    f_lbl = ImageFont.truetype(FONT_SANS_B, 22)
    f_sm = ImageFont.truetype(FONT_SANS, 19)
    f_body = ImageFont.truetype(FONT_REG, 24)
    f_body_b = ImageFont.truetype(FONT_BOLD, 24)

    draw_sheet_header(
        draw, 5, 5,
        "CUTOUT PARTS C — Roof Bridges (10 Pcs) & Assembly Guide",
        f"{CARD_TITLE} Pop-Up Card · {SCRIPTURE_REF}"
    )
    draw_legend_bar(draw, 10, 20.5)

    # Pack all 10 horizontal roof bridges cleanly into rows in the upper half (y = 30 .. 168 mm)
    all_bridges = []
    for layer in LAYERS:
        for b in layer.bridges:
            all_bridges.append((layer, b))

    cur_x_mm = 12.0
    cur_y_mm = 31.0
    row_max_h_mm = 0.0

    for layer, b in all_bridges:
        bw_mm = b.x_max - b.x_min
        bd_mm = layer.bridge_depth
        tot_h_mm = bd_mm + 2.0 * GLUE_TAB_MM  # top tab + bridge span + bottom tab

        if cur_x_mm + bw_mm > A4_WIDTH_MM - 10.0:
            cur_x_mm = 12.0
            cur_y_mm += row_max_h_mm + 8.5
            row_max_h_mm = 0.0

        row_max_h_mm = max(row_max_h_mm, tot_h_mm)

        x0 = mm_px(cur_x_mm)
        x1 = mm_px(cur_x_mm + bw_mm)
        y_t0 = mm_px(cur_y_mm)
        y_b0 = mm_px(cur_y_mm + GLUE_TAB_MM)
        y_b1 = mm_px(cur_y_mm + GLUE_TAB_MM + bd_mm)
        y_t1 = mm_px(cur_y_mm + 2.0 * GLUE_TAB_MM + bd_mm)

        code_short = b.name.replace("bridge", "B").upper()
        parent_lbl = "BACK WALL" if layer.parent_code == "back_wall" else f"L{layer.id - 1} FRONT"
        f_tab_dyn = ImageFont.truetype(FONT_SANS, 14 if bw_mm < 28 else 18)
        f_lbl_dyn = ImageFont.truetype(FONT_SANS_B, 17 if bw_mm < 28 else 22)
        f_sub_dyn = ImageFont.truetype(FONT_SANS, 15 if bw_mm < 28 else 18)

        # Rear tab (glues DOWN onto parent layer / back wall -> VALLEY fold down)
        rear_txt = f"-> {parent_lbl}" if bw_mm < 28 else f"Glue -> {parent_lbl} (z={b.z_height:.0f}mm)"
        front_txt = f"-> L{layer.id} BACK" if bw_mm < 28 else f"Glue -> L{layer.id} BACK (z={b.z_height:.0f}mm)"
        draw_hatched_tab(draw, x0, y_t0, x1, y_b0, rear_txt, f_tab_dyn, skip_side="bottom")
        # Bridge main body (warm limestone roof deck!)
        r, g, bl, _ = b.color_rgba
        roof_col = (int(r * 255), int(g * 255), int(bl * 255), 255)
        draw.rectangle([x0, y_b0, x1, y_b1], fill=roof_col, outline=COL_CUT, width=4)
        # Front tab (glues DOWN onto back of Layer i -> VALLEY fold down)
        draw_hatched_tab(draw, x0, y_b1, x1, y_t1, front_txt, f_tab_dyn, skip_side="top")

        # Fold lines
        draw_dashed_line(draw, (x0, y_b0), (x1, y_b0), COL_VALLEY, width=4, dot=True)
        draw_dashed_line(draw, (x0, y_b1), (x1, y_b1), COL_VALLEY, width=4, dot=True)

        # Center bridge label
        c1 = f"{code_short}" if bw_mm < 28 else f"{code_short} ({bw_mm:.0f}×{bd_mm:.0f}mm)"
        c2 = f"{bw_mm:.0f}×{bd_mm:.0f} z={b.z_height:.0f}" if bw_mm < 28 else f"X:[{b.x_min:+.0f},{b.x_max:+.0f}] z={b.z_height:.0f}mm"
        bb1 = draw.textbbox((0, 0), c1, font=f_lbl_dyn)
        bb2 = draw.textbbox((0, 0), c2, font=f_sub_dyn)
        cx = (x0 + x1) / 2.0
        cy = (y_b0 + y_b1) / 2.0
        draw.text((cx - (bb1[2] - bb1[0]) / 2.0, cy - 22), c1, font=f_lbl_dyn, fill=COL_INK)
        draw.text((cx - (bb2[2] - bb2[0]) / 2.0, cy + 4), c2, font=f_sub_dyn, fill=COL_MUTED)

        cur_x_mm += bw_mm + 6.5

    # --- Assembly Instructions Box (Bottom Half: y = 175 .. 285 mm) ---
    ay0 = mm_px(174.0)
    ay1 = mm_px(287.0)
    ax0 = mm_px(10.0)
    ax1 = A4_W_PX - mm_px(10.0)
    draw.rectangle([ax0, ay0, ax1, ay1], fill=(250, 246, 236, 255), outline=COL_GOLD, width=5)

    draw.text((ax0 + 36, ay0 + 24), "STEP-BY-STEP ASSEMBLY GUIDE — CUT, FOLD & GLUE", font=f_h, fill=(28, 52, 92, 255))
    draw.line([(ax0 + 36, ay0 + 74), (ax1 - 36, ay0 + 74)], fill=COL_GOLD, width=3)

    steps = [
        ("1. Print & Verify Scale:", "Print Sheets 1–5 on A4 cardstock (220–300 gsm) at 100% / Actual Size. Check the 10 cm scale bar on Sheet 3. (Optional: Print Sheet 2 on the back of Sheet 1 via long-edge duplex, or glue them back-to-back.)"),
        ("2. Score & Cut:", "Score all blue (valley) and green (mountain) fold lines using a ruler and bone folder/dull knife before cutting. Cut cleanly along all solid red lines, including the open archways inside Parts 2, 3, and 4 using a craft knife."),
        ("3. Fold the Base Card:", "Fold Sheet 1 along the horizontal midline (VALLEY FOLD) so the golden sky and courtyard face inward. Verify crisp 90° opening."),
        ("4. Attach Side Walls (Parts 6L & 6R):", "Pre-fold each 45° diagonal mountain crease and its two valley glue tabs. Glue SW-L and SW-R onto the left/right edges (±82 mm) so they fold OUTWARD cleanly when closing the card."),
        ("5. Build Back-to-Front (L1 → L5):", "Glue Part 1 (Sanctuary) floor tab to line L1 (22 mm), then glue Bridges B1-C, B1-L, B1-R between the Back Wall and the back of L1. Test-fold the card flat! Repeat in order: L2 (44 mm + B2-L/R), L3 (66 mm + B3-L/R/Altar), L4 (84 mm + B4-L/R), and L5 (106 mm + B5-Terrace)."),
        ("6. Final Flat-Fold Check:", "Close the card gently to 0° and press lightly under a book for 5 minutes. Every temple tower, arch, and side wall nests strictly inside the 210 × 148.5 mm folded A4 envelope (≥ 5 mm clearance on all edges)."),
    ]

    yy = ay0 + 94
    max_text_w = (ax1 - ax0) - 80
    for head, body in steps:
        draw.text((ax0 + 36, yy), head, font=f_body_b, fill=(138, 92, 24, 255))
        bbh = draw.textbbox((0, 0), head, font=f_body_b)
        start_x = ax0 + 36 + (bbh[2] - bbh[0]) + 14
        # Word wrap body
        words = body.split()
        line = ""
        first_line = True
        cur_x = start_x
        for w in words:
            test = (line + " " + w).strip()
            limit = (ax1 - 36 - cur_x) if first_line else max_text_w
            tw = draw.textbbox((0, 0), test, font=f_body)[2]
            if tw <= limit:
                line = test
            else:
                draw.text((cur_x, yy), line, font=f_body, fill=COL_INK)
                yy += 32
                first_line = False
                cur_x = ax0 + 52
                line = w
        if line:
            draw.text((cur_x, yy), line, font=f_body, fill=COL_INK)
            yy += 42

    # Crisp MuJoCo Folded-Flat Containment Verification Table right below step 6
    yy += 18
    draw.line([(ax0 + 36, yy), (ax1 - 36, yy)], fill=COL_GOLD, width=2)
    yy += 16
    f_th = ImageFont.truetype(FONT_SANS_B, 20)
    f_td = ImageFont.truetype(FONT_SANS, 19)
    draw.text((ax0 + 36, yy), "MUJOCO PHYSICS FOLDED-ENVELOPE VERIFICATION (A4 Folded Bounds: 210.0 × 148.5 mm, θ = 0°)", font=f_th, fill=(28, 52, 92, 255))
    yy += 34
    cols_x = [ax0 + 40, ax0 + 620, ax0 + 910, ax0 + 1180, ax0 + 1480, ax0 + 1810]
    headers = ["Component", "Floor Pos d", "Height H", "Folded Reach (d+H)", "Folded |X| Max", "Status / Margin"]
    for cx, htxt in zip(cols_x, headers):
        draw.text((cx, yy), htxt, font=f_th, fill=(115, 76, 20, 255))
    yy += 30
    rows_data = [
        ("L1: Inner Sanctuary (Heikhal)", "22.0 mm", "96.8 mm", "118.8 mm (≤ 148.5)", "77.0 mm (≤ 105)", "PASS (29.7 mm)"),
        ("L2: Grand Porch & Twin Pillars", "44.0 mm", "82.0 mm", "126.0 mm (≤ 148.5)", "77.0 mm (≤ 105)", "PASS (22.5 mm)"),
        ("L3: Great Horned Altar & Pavilions", "66.0 mm", "61.2 mm", "127.2 mm (≤ 148.5)", "74.0 mm (≤ 105)", "PASS (21.3 mm)"),
        ("L4: Monumental East Gate & Walls", "84.0 mm", "56.5 mm", "140.5 mm (≤ 148.5)", "68.0 mm (≤ 105)", "PASS (8.0 mm)"),
        ("L5: Ceremonial Processional Steps", "106.0 mm", "28.0 mm", "134.0 mm (≤ 148.5)", "64.0 mm (≤ 105)", "PASS (14.5 mm)"),
        ("Parts 6L & 6R: Side Colonnades", "0–84 mm", "18.0 mm", "84.0 mm (≤ 148.5)", "100.0 mm (≤ 105)", "PASS (5.0 mm)"),
    ]
    for rdata in rows_data:
        for i_c, (cx, cell) in enumerate(zip(cols_x, rdata)):
            col_c = (24, 122, 58, 255) if i_c == 5 else COL_INK
            draw.text((cx, yy), cell, font=f_th if i_c == 5 else f_td, fill=col_c)
        yy += 29

    # Footer scripture line
    foot = f"{SCRIPTURE_FULL}  {SCRIPTURE_REF}"
    bbf = draw.textbbox((0, 0), foot, font=f_body_b)
    draw.text(((ax0 + ax1) / 2.0 - (bbf[2] - bbf[0]) / 2.0, ay1 - 50), foot, font=f_body_b, fill=(28, 52, 92, 255))

    out = os.path.join(CUTOUT_DIR, "sheet_05_roof_bridges_and_instructions.png")
    sheet.convert("RGB").save(out, dpi=(DPI, DPI))
    return out


def compile_multipage_a4_pdf(sheet_paths):
    """Combine all 5 exact 300-DPI A4 cutout sheets into one print-ready 1:1 A4 PDF."""
    pdf_path = os.path.join(CUTOUT_DIR, "Third_Temple_Popup_Card_A4_Print_Kit.pdf")
    c = rl_canvas.Canvas(pdf_path, pagesize=A4)
    c.setTitle("The Third Temple A4 Pop-Up Card — Cut, Fold & Glue Kit (Psalm 122:1 NRSVue)")
    c.setAuthor("Antigravity Paper Engineering & MuJoCo Verification")
    c.setSubject("1:1 Exact Scale A4 Pop-Up Card Cutout Kit")

    for path in sheet_paths:
        c.drawImage(path, 0, 0, width=A4_WIDTH_MM * RL_MM, height=A4_HEIGHT_MM * RL_MM, preserveAspectRatio=False)
        c.showPage()
    c.save()
    return pdf_path


def build_cutout_overview_preview(sheet_paths):
    """Create a crisp 5-sheet thumbnail overview contact sheet for quick visual inspection."""
    tw, th = 496, 702  # A4 aspect
    pad = 24
    overview = Image.new("RGB", (tw * 5 + pad * 6, th + 130), (32, 29, 26))
    draw = ImageDraw.Draw(overview)
    ft = ImageFont.truetype(FONT_BOLD, 38)
    fl = ImageFont.truetype(FONT_SANS_B, 22)
    draw.text((pad, 22), "Printable 1:1 A4 Cutout Card Kit — 5 Sheets (Cut, Fold & Glue)", font=ft, fill=(244, 226, 184))

    labels = [
        "Sheet 1: Base Card (Inside)",
        "Sheet 2: Base Card (Cover)",
        "Sheet 3: L1 Sanctuary & L2 Porch",
        "Sheet 4: L3 Altar, L4 Gate, L5, Sides",
        "Sheet 5: Roof Bridges & Guide",
    ]
    for i, (p, lbl) in enumerate(zip(sheet_paths, labels)):
        im = Image.open(p).resize((tw, th), Image.Resampling.LANCZOS)
        x0 = pad + i * (tw + pad)
        y0 = 84
        overview.paste(im, (x0, y0))
        draw.rectangle([x0, y0 + th + 6, x0 + tw, y0 + th + 38], fill=(48, 43, 38))
        draw.text((x0 + 12, y0 + th + 10), lbl, font=fl, fill=(245, 232, 200))

    out = os.path.join(CUTOUT_DIR, "cutout_kit_overview.png")
    overview.save(out)
    return out


if __name__ == "__main__":
    s1 = build_sheet_1_base_inside()
    print("Generated:", s1)
    s2 = build_sheet_2_base_outside()
    print("Generated:", s2)
    s3 = build_sheet_3_cutouts_a()
    print("Generated:", s3)
    s4 = build_sheet_4_cutouts_b()
    print("Generated:", s4)
    s5 = build_sheet_5_bridges_and_instructions()
    print("Generated:", s5)
    pdf = compile_multipage_a4_pdf([s1, s2, s3, s4, s5])
    print("Generated PDF:", pdf)
    ov = build_cutout_overview_preview([s1, s2, s3, s4, s5])
    print("Generated Overview:", ov)
    print("ALL PRINT-READY A4 CUTOUT CARDS GENERATED SUCCESSFULLY!")
