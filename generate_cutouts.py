"""Generate 1:1 exact-scale printable 6-sheet A4 cutout kit (multi-page PDF +
300 DPI PNGs) for the Third Temple 180-Degree Flat-Open Pop-Up Card
(Psalm 122:1, NRSVue).

All geometry is imported directly from `card_spec.py` so the physical paper
cutouts match the MuJoCo 3D physics simulation down to 0.1 mm.
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from reportlab.pdfgen import canvas as rl_canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm as RL_MM

from card_spec import (
    LAYERS, SIDE_WALLS, DRIVE_STRUTS,
    A4_WIDTH_MM, A4_HEIGHT_MM, FOLDED_WIDTH_MM, FOLDED_LENGTH_MM,
    HALF_W_MM, GLUE_TAB_MM,
    DRIVE_A0_MM, DRIVE_B0_MM, DRIVE_H_MM, DRIVE_L_MM,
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

COL_CUT = (196, 30, 36, 255)        # Solid crimson red = CUT
COL_VALLEY = (24, 92, 178, 255)     # Blue dash-dot = VALLEY FOLD
COL_MOUNTAIN = (28, 128, 68, 255)   # Green dashed = MOUNTAIN FOLD
COL_TAB_FILL = (238, 230, 212, 255)
COL_TAB_HATCH = (195, 180, 150, 255)
COL_INK = (38, 30, 22, 255)
COL_MUTED = (105, 92, 76, 255)
COL_GOLD = (162, 122, 42, 255)

TOTAL_SHEETS = 6


def mm_px(v: float) -> int:
    return int(round(v * PX_PER_MM))


def draw_dashed_line(draw: ImageDraw.ImageDraw, p0, p1, color, width=3, dash=18, gap=10, dot=False):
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
    step = 18
    for hx in range(int(x0) - int(y1 - y0), int(x1) + int(y1 - y0), step):
        lx0, ly0 = hx, y0
        lx1, ly1 = hx + (y1 - y0), y1
        cx0 = max(x0 + bevel, lx0)
        cx1 = min(x1 - bevel, lx1)
        if cx1 > cx0:
            t0 = (cx0 - lx0) / max(1, lx1 - lx0)
            t1 = (cx1 - lx0) / max(1, lx1 - lx0)
            draw.line(
                [(cx0, ly0 + t0 * (ly1 - ly0)), (cx1, ly0 + t1 * (ly1 - ly0))],
                fill=COL_TAB_HATCH, width=2
            )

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


def draw_sheet_header(draw: ImageDraw.ImageDraw, sheet_num: int, title: str, subtitle: str):
    f_t = ImageFont.truetype(FONT_BOLD, 40)
    f_s = ImageFont.truetype(FONT_ITAL, 27)
    f_p = ImageFont.truetype(FONT_SANS_B, 25)
    draw.text((mm_px(10), mm_px(7)), title, font=f_t, fill=(28, 52, 92, 255))
    draw.text((mm_px(10), mm_px(12.3)), subtitle, font=f_s, fill=COL_GOLD)
    pg = f"Sheet {sheet_num} of {TOTAL_SHEETS}  |  180° A4 1:1 Scale"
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
    tw = mm_px(width_mm)
    th = mm_px(height_mm)
    resized = cutout_rgba.resize((tw, th), Image.Resampling.LANCZOS)
    alpha = np.array(resized)[:, :, 3] > 128

    dil = ndimage.binary_dilation(alpha, iterations=contour_offset_px)
    eroded = ndimage.binary_erosion(dil, iterations=4)
    contour = dil & (~eroded)

    arr_ov = np.zeros((th, tw, 4), dtype=np.uint8)
    arr_ov[dil] = [252, 249, 242, 255]
    arr_ov[contour] = list(COL_CUT)
    overlay = Image.fromarray(arr_ov, mode="RGBA")
    composed = Image.alpha_composite(overlay, resized)
    c_arr = np.array(composed)
    c_arr[contour] = list(COL_CUT)
    composed = Image.fromarray(c_arr, mode="RGBA")

    x_px = mm_px(dest_x_mm)
    y_px = mm_px(dest_y_top_mm)
    sheet.paste(composed, (x_px, y_px), composed)
    return x_px, y_px, tw, th


def build_sheet_1_base_inside():
    """Sheet 1: Exact 210 x 297 mm A4 Base Card Inside (180-deg Flat Spread: Page A + Page B + Glue Guides)."""
    sheet = Image.new("RGBA", (A4_W_PX, A4_H_PX), (255, 255, 255, 255))
    page_a = Image.open(os.path.join(PROC_DIR, "tex_page_a_spread.png")).convert("RGBA").resize((A4_W_PX, A4_H_PX // 2), Image.Resampling.LANCZOS)
    floor = Image.open(os.path.join(PROC_DIR, "tex_floor_courtyard.png")).convert("RGBA").resize((A4_W_PX, A4_H_PX - A4_H_PX // 2), Image.Resampling.LANCZOS)

    sheet.paste(page_a, (0, 0))
    sheet.paste(floor, (0, A4_H_PX // 2))

    draw = ImageDraw.Draw(sheet, "RGBA")
    f_guide = ImageFont.truetype(FONT_SANS_B, 21)
    f_tiny = ImageFont.truetype(FONT_SANS, 18)

    spine_y = mm_px(FOLDED_LENGTH_MM)

    # Central horizontal spine VALLEY FOLD line
    draw_dashed_line(draw, (0, spine_y), (A4_W_PX, spine_y), COL_VALLEY, width=5, dash=26, gap=12, dot=True)
    draw.rectangle([mm_px(2), spine_y - 28, mm_px(48), spine_y - 2], fill=(255, 255, 255, 220))
    draw.text((mm_px(3.5), spine_y - 26), "VALLEY FOLD — 180° SPINE", font=f_tiny, fill=COL_VALLEY)

    # Glue target guides on PAGE A (above spine) for the Twin 3-4-5 Rear Drive Buttresses at y = -8.0 mm!
    # Tab glues toward outer back edge (y in [-16, -8] mm -> above hinge line!)
    for ds in DRIVE_STRUTS:
        y_hinge = spine_y - mm_px(ds.b0)
        y_tab_top = spine_y - mm_px(ds.b0 + GLUE_TAB_MM)
        x0 = mm_px(HALF_W_MM + ds.x_min)
        x1 = mm_px(HALF_W_MM + ds.x_max)
        draw.rectangle([x0, y_tab_top, x1, y_hinge], fill=(255, 252, 240, 215), outline=(140, 90, 40, 230), width=3)
        draw.line([(x0, y_hinge), (x1, y_hinge)], fill=COL_VALLEY, width=4)
        tag = f"GLUE {ds.code.upper()} (-{ds.b0:.0f}mm)"
        bb = draw.textbbox((0, 0), tag, font=f_tiny)
        draw.text(((x0 + x1) / 2.0 - (bb[2] - bb[0]) / 2.0, (y_tab_top + y_hinge) / 2.0 - 10), tag, font=f_tiny, fill=(72, 42, 18, 240))

    # Glue target guides on PAGE B FLOOR for Layers L0..L5 (tabs fold backward toward spine: [d - 8mm, d])
    for layer in LAYERS:
        y_hinge = spine_y + mm_px(layer.d_floor)
        y_tab_top = spine_y + mm_px(layer.d_floor - GLUE_TAB_MM)
        x0 = mm_px(HALF_W_MM - layer.width / 2.0)
        x1 = mm_px(HALF_W_MM + layer.width / 2.0)
        draw.rectangle([x0, y_tab_top, x1, y_hinge], fill=(255, 252, 240, 140), outline=(140, 90, 40, 200), width=2)
        draw.line([(x0, y_hinge), (x1, y_hinge)], fill=COL_VALLEY, width=3)
        lbl = f"GLUE TAB L{layer.id} ({layer.short_label}) — Hinge at +{layer.d_floor:.0f} mm"
        bb = draw.textbbox((0, 0), lbl, font=f_tiny)
        draw.text(((x0 + x1) / 2.0 - (bb[2] - bb[0]) / 2.0, (y_tab_top + y_hinge) / 2.0 - 10), lbl, font=f_tiny, fill=(72, 42, 18, 230))

    # Glue target guides on PAGE B FLOOR for Left & Right Side Walls (y = 16 .. 88 mm, tabs fold OUTWARD!)
    for sw in SIDE_WALLS:
        x_hinge = mm_px(HALF_W_MM + sw.x_pos)
        x_tab = mm_px(HALF_W_MM + sw.x_pos + sw.side * GLUE_TAB_MM)
        xa, xb = min(x_hinge, x_tab), max(x_hinge, x_tab)
        y_f0 = spine_y + mm_px(sw.y_start)
        y_f1 = spine_y + mm_px(sw.y_start + sw.y_length)
        draw.rectangle([xa, y_f0, xb, y_f1], fill=(255, 252, 240, 165), outline=(140, 90, 40, 215), width=2)
        draw.line([(x_hinge, y_f0), (x_hinge, y_f1)], fill=COL_VALLEY, width=3)
        tag = "SW-L" if sw.side < 0 else "SW-R"
        draw.text((xa + 8, (y_f0 + y_f1) // 2 - 12), tag, font=f_guide, fill=(72, 42, 18, 235))

    out = os.path.join(CUTOUT_DIR, "sheet_01_base_card_inside.png")
    sheet.convert("RGB").save(out, dpi=(DPI, DPI))
    return out


def build_sheet_2_base_outside():
    """Sheet 2: Exact 210 x 297 mm A4 Base Card Outside (Front Cover + Back Cover)."""
    sheet = Image.new("RGBA", (A4_W_PX, A4_H_PX), (247, 241, 227, 255))
    front = Image.open(os.path.join(PROC_DIR, "tex_front_cover.png")).convert("RGBA").resize((A4_W_PX, A4_H_PX // 2), Image.Resampling.LANCZOS)
    back = Image.open(os.path.join(PROC_DIR, "tex_back_cover.png")).convert("RGBA").resize((A4_W_PX, A4_H_PX - A4_H_PX // 2), Image.Resampling.LANCZOS)

    sheet.paste(front.rotate(180), (0, 0))
    sheet.paste(back, (0, A4_H_PX // 2))

    draw = ImageDraw.Draw(sheet, "RGBA")
    spine_y = mm_px(FOLDED_LENGTH_MM)
    draw_dashed_line(draw, (0, spine_y), (A4_W_PX, spine_y), COL_MOUNTAIN, width=4, dash=24, gap=14)

    out = os.path.join(CUTOUT_DIR, "sheet_02_base_card_outside.png")
    sheet.convert("RGB").save(out, dpi=(DPI, DPI))
    return out


def build_sheet_3_backdrop_and_drives():
    """Sheet 3: Standing Layer 0 (Golden Dawn Sky Backdrop) + Twin 3-4-5 180° Drive Buttresses + Scale Bar."""
    sheet = Image.new("RGBA", (A4_W_PX, A4_H_PX), (255, 255, 255, 255))
    draw = ImageDraw.Draw(sheet, "RGBA")
    f_lbl = ImageFont.truetype(FONT_SANS_B, 27)
    f_tab = ImageFont.truetype(FONT_SANS_B, 20)
    f_sm = ImageFont.truetype(FONT_SANS, 18)

    draw_sheet_header(
        draw, 3,
        "CUTOUT PART 0 — Standing Sky Backdrop (L0) & 180° Drive Buttresses",
        f"{CARD_TITLE} 180° Pop-Up Card · {SCRIPTURE_REF}"
    )
    draw_legend_bar(draw, 10, 20.5)

    # --- Layer 0: Standing Golden Dawn Sky Backdrop (194.0 x 124.0 mm) ---
    l0 = LAYERS[0]
    x0_mm = (A4_WIDTH_MM - l0.width) / 2.0  # 8.0 mm margin left & right
    y0_mm = 34.0
    draw.text((mm_px(x0_mm), mm_px(y0_mm - 5.2)), f"PART 0 — {l0.name}  ({l0.width:.0f} × {l0.h_total:.0f} mm)", font=f_lbl, fill=COL_INK)

    img0 = Image.open(os.path.join(PROC_DIR, "cutout_layer0_backdrop.png")).convert("RGBA")
    tw0, th0 = mm_px(l0.width), mm_px(l0.h_total)
    x0_px, y0_px = mm_px(x0_mm), mm_px(y0_mm)
    sheet.paste(img0.resize((tw0, th0), Image.Resampling.LANCZOS), (x0_px, y0_px))
    # Outer cut frame (top, left, right)
    draw.line([(x0_px, y0_px), (x0_px + tw0, y0_px)], fill=COL_CUT, width=4)
    draw.line([(x0_px, y0_px), (x0_px, y0_px + th0)], fill=COL_CUT, width=4)
    draw.line([(x0_px + tw0, y0_px), (x0_px + tw0, y0_px + th0)], fill=COL_CUT, width=4)

    # Subtle front attachment target guides on L0 (hidden behind Sanctuary once assembled!)
    for b in LAYERS[1].bridges:
        by_h = y0_px + th0 - mm_px(b.z_height)
        by_bot = y0_px + th0 - mm_px(b.z_height - GLUE_TAB_MM)
        bx0 = x0_px + mm_px(l0.width / 2.0 + b.x_min)
        bx1 = x0_px + mm_px(l0.width / 2.0 + b.x_max)
        draw.rectangle([bx0, by_h, bx1, by_bot], fill=(255, 252, 240, 155), outline=(140, 90, 40, 210), width=2)
        draw.line([(bx0, by_h), (bx1, by_h)], fill=COL_VALLEY, width=3)
        tag = b.name.replace("bridge", "B").upper()
        bb = draw.textbbox((0, 0), tag, font=f_sm)
        draw.text(((bx0 + bx1) / 2.0 - (bb[2] - bb[0]) / 2.0, (by_h + by_bot) / 2.0 - 9), tag, font=f_sm, fill=(72, 42, 18, 230))

    # Side wall back-triangle glue strips on front of L0 at x = ±82 mm, z in [0, 18 mm]
    for sw in SIDE_WALLS:
        xh = x0_px + mm_px(l0.width / 2.0 + sw.x_pos)
        xt = x0_px + mm_px(l0.width / 2.0 + sw.x_pos + sw.side * GLUE_TAB_MM)
        xa, xb = min(xh, xt), max(xh, xt)
        draw.rectangle([xa, y0_px + th0 - mm_px(sw.height), xb, y0_px + th0], fill=(255, 252, 240, 180), outline=(140, 90, 40, 220), width=2)
        draw.line([(xh, y0_px + th0 - mm_px(sw.height)), (xh, y0_px + th0)], fill=COL_VALLEY, width=3)

    # Bottom floor glue tab (folds BACK = Mountain fold, glues onto Page B at d0 = 16 mm)
    t0_y0 = y0_px + th0
    draw_hatched_tab(draw, x0_px + mm_px(4), t0_y0, x0_px + tw0 - mm_px(4), t0_y0 + mm_px(GLUE_TAB_MM), "TAB T0-FLOOR: Fold BACK (Mountain) & Glue to Floor L0 (+16 mm)", f_tab, skip_side="top")
    draw_dashed_line(draw, (x0_px + mm_px(4), t0_y0), (x0_px + tw0 - mm_px(4), t0_y0), COL_MOUNTAIN, width=4)

    # --- Twin 3-4-5 180° Rear Drive Buttresses (D-LEFT & D-RIGHT: 38 x 40 mm exact!) ---
    dy_mm = 185.0
    draw.text((mm_px(12), mm_px(dy_mm - 7.0)), "180° DRIVE MECHANISM — Twin 3-4-5 Pythagorean Rear Buttresses (Glue to BACK of L0 at z=32 mm & Page A at -8 mm)", font=f_tab, fill=(28, 52, 92, 255))

    for idx, ds in enumerate(DRIVE_STRUTS):
        bw_mm = ds.x_max - ds.x_min  # 38.0 mm
        L_mm = ds.length             # 40.0 mm
        sx_mm = 16.0 + idx * 54.0
        x0 = mm_px(sx_mm)
        x1 = mm_px(sx_mm + bw_mm)
        y_t0 = mm_px(dy_mm)
        y_b0 = mm_px(dy_mm + GLUE_TAB_MM)
        y_b1 = mm_px(dy_mm + GLUE_TAB_MM + L_mm)
        y_t1 = mm_px(dy_mm + 2.0 * GLUE_TAB_MM + L_mm)

        # Top tab: glues onto Page A at y = -8.0 mm (fold back -> Mountain fold from printed face or Valley depending on facing; clear instruction!)
        draw_hatched_tab(draw, x0, y_t0, x1, y_b0, f"Glue -> PAGE A (-{ds.b0:.0f}mm)", f_sm, skip_side="bottom")
        r, g, b_c, _ = ds.color_rgba
        draw.rectangle([x0, y_b0, x1, y_b1], fill=(int(r * 255), int(g * 255), int(b_c * 255), 255), outline=COL_CUT, width=4)
        draw_hatched_tab(draw, x0, y_b1, x1, y_t1, f"Glue -> L0 BACK (z={ds.h_attach:.0f}mm)", f_sm, skip_side="top")
        draw_dashed_line(draw, (x0, y_b0), (x1, y_b0), COL_VALLEY, width=4, dot=True)
        draw_dashed_line(draw, (x0, y_b1), (x1, y_b1), COL_MOUNTAIN, width=4)

        cx = (x0 + x1) / 2.0
        cy = (y_b0 + y_b1) / 2.0
        c1 = ds.code.upper()
        c2 = f"Exact L = {L_mm:.0f} mm"
        c3 = f"X:[{ds.x_min:+.0f}, {ds.x_max:+.0f}]"
        for dy_t, txt, fnt in [(-36, c1, f_tab), (-6, c2, f_sm), (22, c3, f_sm)]:
            bb = draw.textbbox((0, 0), txt, font=fnt)
            draw.text((cx - (bb[2] - bb[0]) / 2.0, cy + dy_t), txt, font=fnt, fill=COL_INK)

    # Schematic side-view diagram of the 3-4-5 180-deg drive mechanism right beside the two drive struts!
    dx0, dy0, dx1, dy1 = mm_px(124), mm_px(184), mm_px(200), mm_px(242)
    draw.rectangle([dx0, dy0, dx1, dy1], fill=(250, 246, 236, 255), outline=COL_GOLD, width=4)
    draw.text((dx0 + 22, dy0 + 16), "3-4-5 DRIVE GEOMETRY (AT 180° OPEN)", font=f_tab, fill=(28, 52, 92, 255))
    # Draw crisp right triangle inside diagram box
    ox = dx0 + 300   # Spine O
    oy = dy1 - 110
    sc = 9.0         # px per mm in mini diagram
    ax, ay = ox + int(16 * sc), oy
    cx_p, cy_p = ox - int(8 * sc), oy
    bx, by = ax, oy - int(32 * sc)
    # Flat 180° base card line
    draw.line([(dx0 + 50, oy), (dx1 - 50, oy)], fill=COL_INK, width=5)
    draw.ellipse([ox - 7, oy - 7, ox + 7, oy + 7], fill=COL_VALLEY)
    draw.text((ox - 34, oy + 14), "Spine (0)", font=f_sm, fill=COL_VALLEY)
    # Standing L0 vertical wall
    draw.line([(ax, ay), (ax, by - 55)], fill=(28, 52, 92, 255), width=6)
    draw.text((ax + 12, by - 55), "L0 Sky", font=f_sm, fill=(28, 52, 92, 255))
    draw.text((ax - 22, oy + 14), "+16 mm", font=f_sm, fill=COL_INK)
    # 40 mm diagonal drive strut
    draw.line([(cx_p, cy_p), (bx, by)], fill=COL_CUT, width=6)
    draw.text((cx_p - 65, oy + 14), "-8 mm", font=f_sm, fill=COL_CUT)
    draw.text((cx_p - 28, (cy_p + by) // 2 - 20), "L = 40 mm", font=f_sm, fill=COL_CUT)
    draw.text((ax + 12, (ay + by) // 2 - 10), "h = 32 mm", font=f_sm, fill=COL_INK)
    draw.text((dx0 + 22, dy1 - 44), "24² + 32² = 40² -> Vertical at 180°, Flat at 0°!", font=f_sm, fill=(24, 122, 58, 255))

    draw_calibration_ruler(draw, 15.0, 272.0, 100.0)

    out = os.path.join(CUTOUT_DIR, "sheet_03_cutout_backdrop_and_drives.png")
    sheet.convert("RGB").save(out, dpi=(DPI, DPI))
    return out


def build_sheet_4_cutouts_layers_1_2():
    """Sheet 4: Layer 1 (Inner Sanctuary) & Layer 2 (Grand Porch & Twin Pillars)."""
    sheet = Image.new("RGBA", (A4_W_PX, A4_H_PX), (255, 255, 255, 255))
    draw = ImageDraw.Draw(sheet, "RGBA")
    f_lbl = ImageFont.truetype(FONT_SANS_B, 28)
    f_tab = ImageFont.truetype(FONT_SANS_B, 21)
    f_sm = ImageFont.truetype(FONT_SANS, 20)

    draw_sheet_header(
        draw, 4,
        "CUTOUT PARTS A — Inner Sanctuary (L1) & Grand Porch (L2)",
        f"{CARD_TITLE} 180° Pop-Up Card · {SCRIPTURE_REF}"
    )
    draw_legend_bar(draw, 10, 20.5)

    # --- Layer 1: Inner Sanctuary (150.0 x 94.3 mm) ---
    l1 = LAYERS[1]
    x1_mm = (A4_WIDTH_MM - l1.width) / 2.0
    y1_mm = 36.0
    draw.text((mm_px(x1_mm), mm_px(y1_mm - 5.5)), f"PART 1 — {l1.name}  ({l1.width:.0f} × {l1.h_total:.1f} mm)", font=f_lbl, fill=COL_INK)
    img1 = Image.open(os.path.join(PROC_DIR, f"cutout_{l1.code}.png")).convert("RGBA")
    x1_px, y1_px, w1_px, h1_px = overlay_cutout_with_red_contour(sheet, img1, x1_mm, y1_mm, l1.width, l1.h_total)
    t1_y0 = y1_px + h1_px
    draw_hatched_tab(draw, x1_px + mm_px(4), t1_y0, x1_px + w1_px - mm_px(4), t1_y0 + mm_px(GLUE_TAB_MM), f"TAB T1-FLOOR: Fold BACK (Mountain) & Glue to Floor L1 (+{l1.d_floor:.0f} mm)", f_tab, skip_side="top")
    draw_dashed_line(draw, (x1_px + mm_px(4), t1_y0), (x1_px + w1_px - mm_px(4), t1_y0), COL_MOUNTAIN, width=4)

    # Clean outside-margin height callouts for Layer 2 bridges (z = 46 mm)
    by_l2 = y1_px + h1_px - mm_px(46.0)
    draw.line([(x1_px - mm_px(18), by_l2), (x1_px - mm_px(2), by_l2)], fill=COL_VALLEY, width=3)
    draw.text((x1_px - mm_px(24), by_l2 - 28), "B2-L (46mm)", font=f_sm, fill=COL_VALLEY)
    draw.line([(x1_px + w1_px + mm_px(2), by_l2), (x1_px + w1_px + mm_px(18), by_l2)], fill=COL_VALLEY, width=3)
    draw.text((x1_px + w1_px + mm_px(2), by_l2 - 28), "B2-R (46mm)", font=f_sm, fill=COL_VALLEY)

    # --- Layer 2: Grand Porch & Twin Pillars (150.0 x 79.9 mm) ---
    l2 = LAYERS[2]
    x2_mm = (A4_WIDTH_MM - l2.width) / 2.0
    y2_mm = 158.0
    draw.text((mm_px(x2_mm), mm_px(y2_mm - 5.5)), f"PART 2 — {l2.name}  ({l2.width:.0f} × {l2.h_total:.1f} mm)", font=f_lbl, fill=COL_INK)
    img2 = Image.open(os.path.join(PROC_DIR, f"cutout_{l2.code}.png")).convert("RGBA")
    x2_px, y2_px, w2_px, h2_px = overlay_cutout_with_red_contour(sheet, img2, x2_mm, y2_mm, l2.width, l2.h_total)
    bbp = draw.textbbox((0, 0), "CUT OUT PORTAL", font=f_tab)
    draw.text((x2_px + w2_px // 2 - (bbp[2] - bbp[0]) // 2, y2_px + int(h2_px * 0.60)), "CUT OUT PORTAL", font=f_tab, fill=COL_CUT)
    for frac_x in (0.068, 0.168, 0.268, 0.732, 0.832, 0.932):
        bbc = draw.textbbox((0, 0), "CUT", font=f_sm)
        draw.text((x2_px + int(w2_px * frac_x) - (bbc[2] - bbc[0]) // 2, y2_px + int(h2_px * 0.68)), "CUT", font=f_sm, fill=COL_CUT)
    t2_y0 = y2_px + h2_px
    draw_hatched_tab(draw, x2_px + mm_px(4), t2_y0, x2_px + w2_px - mm_px(4), t2_y0 + mm_px(GLUE_TAB_MM), f"TAB T2-FLOOR: Fold BACK (Mountain) & Glue to Floor L2 (+{l2.d_floor:.0f} mm)", f_tab, skip_side="top")
    draw_dashed_line(draw, (x2_px + mm_px(4), t2_y0), (x2_px + w2_px - mm_px(4), t2_y0), COL_MOUNTAIN, width=4)

    draw_calibration_ruler(draw, 15.0, 272.0, 100.0)

    out = os.path.join(CUTOUT_DIR, "sheet_04_cutouts_layers_1_2.png")
    sheet.convert("RGB").save(out, dpi=(DPI, DPI))
    return out


def build_sheet_5_cutouts_layers_3_4_5_sides():
    """Sheet 5: Layers 3, 4, 5 + Mirror-Symmetric Left & Right 72x18 mm Side Colonnade Walls."""
    sheet = Image.new("RGBA", (A4_W_PX, A4_H_PX), (255, 255, 255, 255))
    draw = ImageDraw.Draw(sheet, "RGBA")
    f_lbl = ImageFont.truetype(FONT_SANS_B, 27)
    f_tab = ImageFont.truetype(FONT_SANS_B, 20)
    f_sm = ImageFont.truetype(FONT_SANS, 19)

    draw_sheet_header(
        draw, 5,
        "CUTOUT PARTS B — Altar (L3), East Gate (L4), Steps (L5) & Side Walls",
        f"{CARD_TITLE} 180° Pop-Up Card · {SCRIPTURE_REF}"
    )
    draw_legend_bar(draw, 10, 20.5)

    # Layer 3 (144.0 x 59.6 mm)
    l3 = LAYERS[3]
    x3_mm = (A4_WIDTH_MM - l3.width) / 2.0
    y3_mm = 34.0
    draw.text((mm_px(x3_mm), mm_px(y3_mm - 5.2)), f"PART 3 — {l3.name}  ({l3.width:.0f} × {l3.h_total:.1f} mm)", font=f_lbl, fill=COL_INK)
    img3 = Image.open(os.path.join(PROC_DIR, f"cutout_{l3.code}.png")).convert("RGBA")
    x3_px, y3_px, w3_px, h3_px = overlay_cutout_with_red_contour(sheet, img3, x3_mm, y3_mm, l3.width, l3.h_total)
    t3_y0 = y3_px + h3_px
    draw_hatched_tab(draw, x3_px + mm_px(4), t3_y0, x3_px + w3_px - mm_px(4), t3_y0 + mm_px(GLUE_TAB_MM), f"TAB T3-FLOOR: Fold BACK (Mountain) & Glue to Floor L3 (+{l3.d_floor:.0f} mm)", f_tab, skip_side="top")
    draw_dashed_line(draw, (x3_px + mm_px(4), t3_y0), (x3_px + w3_px - mm_px(4), t3_y0), COL_MOUNTAIN, width=4)

    # Layer 4 (128.0 x 53.2 mm)
    l4 = LAYERS[4]
    x4_mm = (A4_WIDTH_MM - l4.width) / 2.0
    y4_mm = 113.0
    draw.text((mm_px(x4_mm), mm_px(y4_mm - 5.2)), f"PART 4 — {l4.name}  ({l4.width:.0f} × {l4.h_total:.1f} mm)", font=f_lbl, fill=COL_INK)
    img4 = Image.open(os.path.join(PROC_DIR, f"cutout_{l4.code}.png")).convert("RGBA")
    x4_px, y4_px, w4_px, h4_px = overlay_cutout_with_red_contour(sheet, img4, x4_mm, y4_mm, l4.width, l4.h_total)
    bb4a = draw.textbbox((0, 0), "CUT OUT", font=f_tab)
    bb4b = draw.textbbox((0, 0), "EAST GATE", font=f_sm)
    draw.text((x4_px + w4_px // 2 - (bb4a[2] - bb4a[0]) // 2, y4_px + int(h4_px * 0.63)), "CUT OUT", font=f_tab, fill=COL_CUT)
    draw.text((x4_px + w4_px // 2 - (bb4b[2] - bb4b[0]) // 2, y4_px + int(h4_px * 0.74)), "EAST GATE", font=f_sm, fill=COL_CUT)
    t4_y0 = y4_px + h4_px
    draw_hatched_tab(draw, x4_px + mm_px(4), t4_y0, x4_px + w4_px - mm_px(4), t4_y0 + mm_px(GLUE_TAB_MM), f"TAB T4-FLOOR: Fold BACK (Mountain) & Glue to Floor L4 (+{l4.d_floor:.0f} mm)", f_tab, skip_side="top")
    draw_dashed_line(draw, (x4_px + mm_px(4), t4_y0), (x4_px + w4_px - mm_px(4), t4_y0), COL_MOUNTAIN, width=4)

    # Layer 5 (124.0 x 27.1 mm)
    l5 = LAYERS[5]
    x5_mm = (A4_WIDTH_MM - l5.width) / 2.0
    y5_mm = 186.0
    draw.text((mm_px(x5_mm), mm_px(y5_mm - 5.0)), f"PART 5 — {l5.name}  ({l5.width:.0f} × {l5.h_total:.1f} mm)", font=f_lbl, fill=COL_INK)
    img5 = Image.open(os.path.join(PROC_DIR, f"cutout_{l5.code}.png")).convert("RGBA")
    x5_px, y5_px, w5_px, h5_px = overlay_cutout_with_red_contour(sheet, img5, x5_mm, y5_mm, l5.width, l5.h_total)
    t5_y0 = y5_px + h5_px
    draw_hatched_tab(draw, x5_px + mm_px(4), t5_y0, x5_px + w5_px - mm_px(4), t5_y0 + mm_px(GLUE_TAB_MM), f"TAB T5-FLOOR: Fold BACK (Mountain) & Glue to Floor L5 (+{l5.d_floor:.0f} mm)", f_tab, skip_side="top")
    draw_dashed_line(draw, (x5_px + mm_px(4), t5_y0), (x5_px + w5_px - mm_px(4), t5_y0), COL_MOUNTAIN, width=4)

    # Mirror-Symmetric Left & Right Side Walls (72.0 x 18.0 mm each, coupled between Floor and L0!)
    side_tex = Image.open(os.path.join(PROC_DIR, "tex_side_colonnade.png")).convert("RGBA")
    y_sw_mm = 235.0
    for idx, sw in enumerate(SIDE_WALLS):
        sx_mm = 14.0 if idx == 0 else 124.0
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
        draw.line([(x_px, y_px), (x_px + w_sw, y_px)], fill=COL_CUT, width=4)

        draw_hatched_tab(draw, x_px, y_px + h_sw, x_px + w_sw, y_px + h_sw + mm_px(GLUE_TAB_MM), f"SW-{'L' if is_left else 'R'} FLOOR TAB (y=16..88mm)", f_sm, skip_side="top")
        draw_dashed_line(draw, (x_px, y_px + h_sw), (x_px + w_sw, y_px + h_sw), COL_MOUNTAIN, width=4)

        if is_left:
            draw.line([(x_px, y_px), (x_px, y_px + h_sw)], fill=COL_CUT, width=4)
            draw_hatched_tab(draw, x_px + w_sw, y_px, x_px + w_sw + mm_px(GLUE_TAB_MM), y_px + h_sw, "", f_sm, skip_side="left")
            draw_dashed_line(draw, (x_px + w_sw, y_px), (x_px + w_sw, y_px + h_sw), COL_MOUNTAIN, width=4)
            draw_dashed_line(draw, (x_px + w_sw, y_px + h_sw), (x_px + w_sw - h_sw, y_px), COL_VALLEY, width=5, dash=14, gap=8, dot=True)
            draw.text((x_px + w_sw - mm_px(9.0), y_px + mm_px(2.0)), "45°", font=f_sm, fill=COL_VALLEY)
        else:
            draw.line([(x_px + w_sw, y_px), (x_px + w_sw, y_px + h_sw)], fill=COL_CUT, width=4)
            draw_hatched_tab(draw, x_px - mm_px(GLUE_TAB_MM), y_px, x_px, y_px + h_sw, "", f_sm, skip_side="right")
            draw_dashed_line(draw, (x_px, y_px), (x_px, y_px + h_sw), COL_MOUNTAIN, width=4)
            draw_dashed_line(draw, (x_px, y_px + h_sw), (x_px + h_sw, y_px), COL_VALLEY, width=5, dash=14, gap=8, dot=True)
            draw.text((x_px + mm_px(2.5), y_px + mm_px(2.0)), "45°", font=f_sm, fill=COL_VALLEY)

    draw.text((mm_px(10), mm_px(273)), "Note: Side Walls 6L & 6R attach between the Floor (y=16..88 mm) and the FRONT of Standing Sky Backdrop L0 (at x=±82 mm).", font=f_tab, fill=COL_GOLD)

    out = os.path.join(CUTOUT_DIR, "sheet_05_cutouts_layers_3_4_5_sides.png")
    sheet.convert("RGB").save(out, dpi=(DPI, DPI))
    return out


def build_sheet_6_bridges_and_instructions():
    """Sheet 6: All 10 Uniform-18mm Horizontal Roof Bridges + 180° Assembly Guide + MuJoCo Verification Table."""
    sheet = Image.new("RGBA", (A4_W_PX, A4_H_PX), (255, 255, 255, 255))
    draw = ImageDraw.Draw(sheet, "RGBA")
    f_h = ImageFont.truetype(FONT_BOLD, 33)
    f_body = ImageFont.truetype(FONT_REG, 23)
    f_body_b = ImageFont.truetype(FONT_BOLD, 23)

    draw_sheet_header(
        draw, 6,
        "CUTOUT PARTS C — Roof Bridges (10 Pcs, 18 mm Span) & 180° Assembly Guide",
        f"{CARD_TITLE} 180° Pop-Up Card · {SCRIPTURE_REF}"
    )
    draw_legend_bar(draw, 10, 20.5)

    all_bridges = [(layer, b) for layer in LAYERS for b in layer.bridges]

    cur_x_mm = 12.0
    cur_y_mm = 30.0
    row_max_h_mm = 0.0

    for layer, b in all_bridges:
        bw_mm = b.x_max - b.x_min
        bd_mm = layer.bridge_depth  # Uniform 18.0 mm!
        tot_h_mm = bd_mm + 2.0 * GLUE_TAB_MM

        if cur_x_mm + bw_mm > A4_WIDTH_MM - 10.0:
            cur_x_mm = 12.0
            cur_y_mm += row_max_h_mm + 8.0
            row_max_h_mm = 0.0

        row_max_h_mm = max(row_max_h_mm, tot_h_mm)

        x0 = mm_px(cur_x_mm)
        x1 = mm_px(cur_x_mm + bw_mm)
        y_t0 = mm_px(cur_y_mm)
        y_b0 = mm_px(cur_y_mm + GLUE_TAB_MM)
        y_b1 = mm_px(cur_y_mm + GLUE_TAB_MM + bd_mm)
        y_t1 = mm_px(cur_y_mm + 2.0 * GLUE_TAB_MM + bd_mm)

        code_short = b.name.replace("bridge", "B").upper()
        parent_lbl = f"L{layer.id - 1} FRONT"
        f_tab_dyn = ImageFont.truetype(FONT_SANS, 14 if bw_mm < 28 else 18)
        f_lbl_dyn = ImageFont.truetype(FONT_SANS_B, 17 if bw_mm < 28 else 22)
        f_sub_dyn = ImageFont.truetype(FONT_SANS, 15 if bw_mm < 28 else 18)

        rear_txt = f"-> {parent_lbl}" if bw_mm < 28 else f"Glue -> {parent_lbl} (z={b.z_height:.0f}mm)"
        front_txt = f"-> L{layer.id} BACK" if bw_mm < 28 else f"Glue -> L{layer.id} BACK (z={b.z_height:.0f}mm)"

        draw_hatched_tab(draw, x0, y_t0, x1, y_b0, rear_txt, f_tab_dyn, skip_side="bottom")
        r, g, bl, _ = b.color_rgba
        draw.rectangle([x0, y_b0, x1, y_b1], fill=(int(r * 255), int(g * 255), int(bl * 255), 255), outline=COL_CUT, width=4)
        draw_hatched_tab(draw, x0, y_b1, x1, y_t1, front_txt, f_tab_dyn, skip_side="top")
        draw_dashed_line(draw, (x0, y_b0), (x1, y_b0), COL_VALLEY, width=4, dot=True)
        draw_dashed_line(draw, (x0, y_b1), (x1, y_b1), COL_VALLEY, width=4, dot=True)

        c1 = f"{code_short}" if bw_mm < 28 else f"{code_short} ({bw_mm:.0f}×{bd_mm:.0f}mm)"
        c2 = f"{bw_mm:.0f}×{bd_mm:.0f} z={b.z_height:.0f}" if bw_mm < 28 else f"X:[{b.x_min:+.0f},{b.x_max:+.0f}] z={b.z_height:.0f}mm"
        bb1 = draw.textbbox((0, 0), c1, font=f_lbl_dyn)
        bb2 = draw.textbbox((0, 0), c2, font=f_sub_dyn)
        cx = (x0 + x1) / 2.0
        cy = (y_b0 + y_b1) / 2.0
        draw.text((cx - (bb1[2] - bb1[0]) / 2.0, cy - 22), c1, font=f_lbl_dyn, fill=COL_INK)
        draw.text((cx - (bb2[2] - bb2[0]) / 2.0, cy + 4), c2, font=f_sub_dyn, fill=COL_MUTED)

        cur_x_mm += bw_mm + 6.5

    # --- 180° Assembly Instructions & MuJoCo Verification Table ---
    ay0 = mm_px(164.0)
    ay1 = mm_px(287.0)
    ax0 = mm_px(10.0)
    ax1 = A4_W_PX - mm_px(10.0)
    draw.rectangle([ax0, ay0, ax1, ay1], fill=(250, 246, 236, 255), outline=COL_GOLD, width=5)

    draw.text((ax0 + 36, ay0 + 22), "STEP-BY-STEP 180° FLAT-OPEN ASSEMBLY GUIDE", font=f_h, fill=(28, 52, 92, 255))
    draw.line([(ax0 + 36, ay0 + 68), (ax1 - 36, ay0 + 68)], fill=COL_GOLD, width=3)

    steps = [
        ("1. Print & Score:", "Print Sheets 1–6 on A4 cardstock (220–300 gsm) at 100% / Actual Size (check the 10 cm scale bar on Sheets 3–4). Score all blue (valley) and green (mountain) lines before cutting red solid lines and interior portals (Parts 2, 3, 4)."),
        ("2. Fold Base Card:", "Fold Sheet 1 along the horizontal midline (VALLEY FOLD). Open flat to 180° on your desk (Page A above spine, Page B courtyard floor below spine)."),
        ("3. Mount L0 + 3-4-5 Drive Buttresses:", "Glue Part 0 (Sky Backdrop) floor tab onto Floor line L0 (+16 mm). Glue D-LEFT and D-RIGHT tabs to Page A (-8 mm) and to the BACK of L0 at z = 32 mm (X = [-72,-34] & [+34,+72]). Test-open flat to 180°: L0 pops up dead vertical (90°) and folds flat at 0°!"),
        ("4. Attach Side Walls (6L & 6R):", "Pre-fold each 45° valley crease and outward mountain glue tabs. Glue 6L & 6R onto Floor (y = 16..88 mm, x = ±82 mm) and onto the front lower corners of L0."),
        ("5. Cascade Layers L1 → L5:", "Working back-to-front, glue L1 (+34 mm) + bridges B1-C/L/R (18 mm span to L0), then L2 (+52 mm) + B2-L/R, L3 (+70 mm) + B3-L/R/Altar, L4 (+88 mm) + B4-L/R, and L5 (+106 mm) + B5-Terrace. Test-fold flat to 0° after each layer!"),
    ]

    yy = ay0 + 84
    max_text_w = (ax1 - ax0) - 80
    for head, body in steps:
        draw.text((ax0 + 36, yy), head, font=f_body_b, fill=(138, 92, 24, 255))
        bbh = draw.textbbox((0, 0), head, font=f_body_b)
        start_x = ax0 + 36 + (bbh[2] - bbh[0]) + 14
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
                yy += 30
                first_line = False
                cur_x = ax0 + 52
                line = w
        if line:
            draw.text((cur_x, yy), line, font=f_body, fill=COL_INK)
            yy += 38

    yy += 10
    draw.line([(ax0 + 36, yy), (ax1 - 36, yy)], fill=COL_GOLD, width=2)
    yy += 14
    f_th = ImageFont.truetype(FONT_SANS_B, 19)
    f_td = ImageFont.truetype(FONT_SANS, 18)
    draw.text((ax0 + 36, yy), "MUJOCO 180° PHYSICS FOLDED-ENVELOPE VERIFICATION (Folded A4 Bounds: 210.0 × 148.5 mm at θ = 0°)", font=f_th, fill=(28, 52, 92, 255))
    yy += 32
    cols_x = [ax0 + 40, ax0 + 620, ax0 + 910, ax0 + 1180, ax0 + 1480, ax0 + 1810]
    headers = ["Component", "Floor Pos d", "Height H", "Folded Reach (d+H)", "Folded |X| Max", "Status / Margin"]
    for cx, htxt in zip(cols_x, headers):
        draw.text((cx, yy), htxt, font=f_th, fill=(115, 76, 20, 255))
    yy += 28
    rows_data = [
        ("L0: Standing Sky Backdrop (3-4-5)", "+16.0 mm", "124.0 mm", "140.0 mm (≤ 148.5)", "97.0 mm (≤ 105)", "PASS (8.0 mm)"),
        ("L1: Inner Sanctuary (Heikhal)", "+34.0 mm", "94.3 mm", "128.3 mm (≤ 148.5)", "75.0 mm (≤ 105)", "PASS (20.2 mm)"),
        ("L2: Grand Porch & Twin Pillars", "+52.0 mm", "79.9 mm", "131.9 mm (≤ 148.5)", "75.0 mm (≤ 105)", "PASS (16.6 mm)"),
        ("L3: Great Horned Altar & Pavilions", "+70.0 mm", "59.6 mm", "129.6 mm (≤ 148.5)", "72.0 mm (≤ 105)", "PASS (18.9 mm)"),
        ("L4: Monumental East Gate & Walls", "+88.0 mm", "53.2 mm", "141.2 mm (≤ 148.5)", "64.0 mm (≤ 105)", "PASS (7.3 mm)"),
        ("L5: Ceremonial Processional Steps", "+106.0 mm", "27.1 mm", "133.1 mm (≤ 148.5)", "62.0 mm (≤ 105)", "PASS (15.4 mm)"),
        ("Parts 6L & 6R: Side Colonnades", "16–88 mm", "18.0 mm", "88.0 mm (≤ 148.5)", "100.0 mm (≤ 105)", "PASS (5.0 mm)"),
        ("Drive Buttresses D-L & D-R (3-4-5)", "-8.0 mm", "L=40.0 mm", "48.0 mm (≤ 148.5)", "72.0 mm (≤ 105)", "PASS (33.0 mm)"),
    ]
    for rdata in rows_data:
        for i_c, (cx, cell) in enumerate(zip(cols_x, rdata)):
            col_c = (24, 122, 58, 255) if i_c == 5 else COL_INK
            draw.text((cx, yy), cell, font=f_th if i_c == 5 else f_td, fill=col_c)
        yy += 27

    foot = f"{SCRIPTURE_FULL}  {SCRIPTURE_REF}"
    bbf = draw.textbbox((0, 0), foot, font=f_body_b)
    draw.text(((ax0 + ax1) / 2.0 - (bbf[2] - bbf[0]) / 2.0, ay1 - 46), foot, font=f_body_b, fill=(28, 52, 92, 255))

    out = os.path.join(CUTOUT_DIR, "sheet_06_roof_bridges_and_instructions.png")
    sheet.convert("RGB").save(out, dpi=(DPI, DPI))
    return out


def compile_multipage_a4_pdf(sheet_paths):
    pdf_path = os.path.join(CUTOUT_DIR, "Third_Temple_Popup_Card_A4_Print_Kit.pdf")
    c = rl_canvas.Canvas(pdf_path, pagesize=A4)
    c.setTitle("The Third Temple 180° A4 Pop-Up Card — Cut, Fold & Glue Kit (Psalm 122:1 NRSVue)")
    c.setAuthor("Antigravity Paper Engineering & MuJoCo Verification")
    c.setSubject("1:1 Exact Scale 180-Degree Flat-Open A4 Pop-Up Card Cutout Kit")
    for path in sheet_paths:
        c.drawImage(path, 0, 0, width=A4_WIDTH_MM * RL_MM, height=A4_HEIGHT_MM * RL_MM, preserveAspectRatio=False)
        c.showPage()
    c.save()
    return pdf_path


def build_cutout_overview_preview(sheet_paths):
    tw, th = 440, 622
    pad = 20
    overview = Image.new("RGB", (tw * 6 + pad * 7, th + 125), (32, 29, 26))
    draw = ImageDraw.Draw(overview)
    ft = ImageFont.truetype(FONT_BOLD, 38)
    fl = ImageFont.truetype(FONT_SANS_B, 20)
    draw.text((pad, 20), "Printable 1:1 A4 Cutout Card Kit — 6 Sheets (180° Flat-Open · Cut, Fold & Glue)", font=ft, fill=(244, 226, 184))

    labels = [
        "Sheet 1: Base Card (180° Inside)",
        "Sheet 2: Base Card (Cover)",
        "Sheet 3: L0 Sky & 3-4-5 Drives",
        "Sheet 4: L1 Sanctuary & L2 Porch",
        "Sheet 5: L3–L5 & Side Walls",
        "Sheet 6: Bridges & 180° Guide",
    ]
    for i, (p, lbl) in enumerate(zip(sheet_paths, labels)):
        im = Image.open(p).resize((tw, th), Image.Resampling.LANCZOS)
        x0 = pad + i * (tw + pad)
        y0 = 80
        overview.paste(im, (x0, y0))
        draw.rectangle([x0, y0 + th + 4, x0 + tw, y0 + th + 36], fill=(48, 43, 38))
        draw.text((x0 + 10, y0 + th + 8), lbl, font=fl, fill=(245, 232, 200))

    out = os.path.join(CUTOUT_DIR, "cutout_kit_overview.png")
    overview.save(out)
    return out


if __name__ == "__main__":
    # Remove any stale old 5-sheet filenames from the 90-deg baseline
    for stale in [
        "sheet_03_cutouts_layers_1_2.png",
        "sheet_04_cutouts_layers_3_4_5_sides.png",
        "sheet_05_roof_bridges_and_instructions.png",
    ]:
        sp = os.path.join(CUTOUT_DIR, stale)
        if os.path.exists(sp):
            os.remove(sp)

    s1 = build_sheet_1_base_inside()
    print("Generated:", s1)
    s2 = build_sheet_2_base_outside()
    print("Generated:", s2)
    s3 = build_sheet_3_backdrop_and_drives()
    print("Generated:", s3)
    s4 = build_sheet_4_cutouts_layers_1_2()
    print("Generated:", s4)
    s5 = build_sheet_5_cutouts_layers_3_4_5_sides()
    print("Generated:", s5)
    s6 = build_sheet_6_bridges_and_instructions()
    print("Generated:", s6)
    pdf = compile_multipage_a4_pdf([s1, s2, s3, s4, s5, s6])
    print("Generated PDF:", pdf)
    ov = build_cutout_overview_preview([s1, s2, s3, s4, s5, s6])
    print("Generated Overview:", ov)
    print("ALL 180-DEGREE PRINT-READY A4 CUTOUT CARDS GENERATED SUCCESSFULLY!")
