"""1:1 Printable A4 Cutout Card Kit Generator for the 180° Orthogonal 5x4 Sliceform Third Temple.

Produces 5 exact 1:1 ISO A4 (300 DPI) printable sheets + a combined 5-page print-ready PDF:
  - Sheet 1 (Landscape A4, 297x210 mm): Interior Temple Courtyard Spread — ONLY 4 base slots + Psalm 122:1!
  - Sheet 2 (Landscape A4, 297x210 mm): Outer Royal-Sapphire & Gold Cover Sleeve (corner pockets or perimeter bond)
  - Sheet 3 (Portrait  A4, 210x297 mm): Slices U1 (Sanctuary), U2 (Grand Porch), U3 (Horned Altar)
  - Sheet 4 (Portrait  A4, 210x297 mm): Slices U4 (East Gate), U5 (Steps), V1 (West Colonnade), V4 (East Colonnade)
  - Sheet 5 (Portrait  A4, 210x297 mm): Slices V2 & V3 (Inner Sanctuary Profiles) + 4-Step Sliceform Assembly Guide
"""

import math
import os
from typing import List
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfgen import canvas as rl_canvas

from card_spec import (
    ASSETS_PROC, CUTOUTS_DIR,
    A4_W, A4_H, HALF_W, HALF_H, SHEET_PORTRAIT_W, SHEET_PORTRAIT_H,
    ORIGIN_Y, S2,
    TAB_NECK_W, TAB_WING_W, TAB_DEPTH, SLOT_LEN, SLOT_W,
    VTAB_NECK_W, VTAB_WING_W, VTAB_DEPTH, VSLOT_LEN, VSLOT_W, HALF_SLOT_W,
    U_SLICES, V_SLICES, ALL_SLICES,
    PSALM_REF, PSALM_LINE_1, PSALM_LINE_2,
    SliceSpec, get_half_slot_intersections, solve_sliceform_kinematics,
)

os.makedirs(CUTOUTS_DIR, exist_ok=True)
DPI = 300.0
MM_TO_PX = DPI / 25.4

COL_CUT = (204, 24, 24)
COL_SLOT = (145, 14, 14)
COL_HSLOT = (180, 20, 120)     # Bold magenta-red half-slot slide-together cut!
COL_VALLEY = (22, 82, 188)
COL_MOUNTAIN = (22, 132, 68)
COL_TAB_FILL = (242, 232, 208)
COL_INK = (24, 34, 62)
COL_GOLD = (146, 108, 42)


def px(mm_val: float) -> float:
    return mm_val * MM_TO_PX


def load_font(pt: float, bold: bool = False, italic: bool = False):
    sz = max(10, int(round(pt * DPI / 72.0)))
    if bold and italic:
        cands = ["/usr/share/fonts/truetype/dejavu/DejaVuSerif-BoldItalic.ttf"]
    elif bold:
        cands = ["/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
    elif italic:
        cands = ["/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf"]
    else:
        cands = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"]
    for p in cands:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def draw_dashed_line(draw, p0, p1, color, width=3, dash_mm=3.5, gap_mm=2.2):
    x0, y0 = p0; x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1e-3:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    d_px, g_px = px(dash_mm), px(gap_mm)
    cur = 0.0
    while cur < dist:
        nxt = min(dist, cur + d_px)
        draw.line([(x0 + ux * cur, y0 + uy * cur), (x0 + ux * nxt, y0 + uy * nxt)], fill=color, width=width)
        cur += d_px + g_px


def draw_dashdot_line(draw, p0, p1, color, width=3):
    x0, y0 = p0; x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1e-3:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    pat = [px(4.5), px(1.8), px(1.0), px(1.8)]
    cur, idx = 0.0, 0
    while cur < dist:
        nxt = min(dist, cur + pat[idx % 4])
        if idx % 2 == 0:
            draw.line([(x0 + ux * cur, y0 + uy * cur), (x0 + ux * nxt, y0 + uy * nxt)], fill=color, width=width)
        cur = nxt; idx += 1


def draw_oriented_slot_mm(draw, p0_mm, p1_mm, width_mm: float, color=COL_SLOT, label: str = None, lbl_off_mm=(0, -3.5)):
    """Draw a precision slot rectangle centered along segment p0_mm -> p1_mm."""
    x0, y0 = p0_mm; x1, y1 = p1_mm
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    if L < 1e-6:
        return
    nx, ny = -dy / L * 0.5 * width_mm, dx / L * 0.5 * width_mm
    poly = [(px(x0 + nx), px(y0 + ny)), (px(x1 + nx), px(y1 + ny)),
            (px(x1 - nx), px(y1 - ny)), (px(x0 - nx), px(y0 - ny))]
    draw.polygon(poly, fill=color, outline=COL_CUT)
    if label:
        f = load_font(5.4, bold=True)
        cx, cy = 0.5 * (x0 + x1) + lbl_off_mm[0], 0.5 * (y0 + y1) + lbl_off_mm[1]
        bb = draw.textbbox((0, 0), label, font=f)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        lx, ly = px(cx) - tw / 2, px(cy) - th / 2
        draw.rectangle([lx - 4, ly - 2, lx + tw + 4, ly + th + 2], fill=(255, 252, 244))
        draw.text((lx, ly), label, fill=color, font=f)


def draw_bottom_t_tab_mm(draw, cx_mm: float, y_hinge_mm: float, label: str):
    hn, hw = 0.5 * TAB_NECK_W, 0.5 * TAB_WING_W
    pts = [
        (cx_mm - hn, y_hinge_mm), (cx_mm - hn, y_hinge_mm + 2.0),
        (cx_mm - hw, y_hinge_mm + 2.8), (cx_mm - hw + 1.2, y_hinge_mm + TAB_DEPTH),
        (cx_mm + hw - 1.2, y_hinge_mm + TAB_DEPTH), (cx_mm + hw, y_hinge_mm + 2.8),
        (cx_mm + hn, y_hinge_mm + 2.0), (cx_mm + hn, y_hinge_mm),
    ]
    pts_px = [(px(x), px(y)) for x, y in pts]
    draw.polygon(pts_px, fill=COL_TAB_FILL)
    for i in range(len(pts_px) - 1):
        draw.line([pts_px[i], pts_px[i + 1]], fill=COL_CUT, width=3)
    draw_dashed_line(draw, pts_px[0], pts_px[-1], COL_VALLEY, width=3, dash_mm=1.8, gap_mm=1.1)
    f = load_font(5.2, bold=True)
    bb = draw.textbbox((0, 0), label, font=f)
    draw.text((px(cx_mm) - 0.5 * (bb[2] - bb[0]), px(y_hinge_mm + 4.2) - 0.5 * (bb[3] - bb[1])), label, fill=COL_INK, font=f)


def draw_left_vertical_t_tab_mm(draw, x_hinge_mm: float, cy_mm: float, label: str):
    """Draw a vertical locking T-tab protruding LEFT (-x) from the s=0 vertical edge of U2..U5 or V2..V4!"""
    hn, hw = 0.5 * VTAB_NECK_W, 0.5 * VTAB_WING_W
    pts = [
        (x_hinge_mm, cy_mm - hn), (x_hinge_mm - 1.8, cy_mm - hn),
        (x_hinge_mm - 2.4, cy_mm - hw), (x_hinge_mm - VTAB_DEPTH, cy_mm - hw + 1.0),
        (x_hinge_mm - VTAB_DEPTH, cy_mm + hw - 1.0), (x_hinge_mm - 2.4, cy_mm + hw),
        (x_hinge_mm - 1.8, cy_mm + hn), (x_hinge_mm, cy_mm + hn),
    ]
    pts_px = [(px(x), px(y)) for x, y in pts]
    draw.polygon(pts_px, fill=COL_TAB_FILL)
    for i in range(len(pts_px) - 1):
        draw.line([pts_px[i], pts_px[i + 1]], fill=COL_CUT, width=3)
    draw_dashed_line(draw, pts_px[0], pts_px[-1], COL_VALLEY, width=3, dash_mm=1.6, gap_mm=1.0)
    f = load_font(4.6, bold=True)
    bb = draw.textbbox((0, 0), label, font=f)
    draw.text((px(x_hinge_mm - 3.6) - 0.5 * (bb[2] - bb[0]), px(cy_mm) - 0.5 * (bb[3] - bb[1])), label, fill=COL_INK, font=f)


def draw_header_and_scale_bar(draw, W_px: int, H_px: int, sheet_num: int, title: str):
    f_t = load_font(12.0, bold=True)
    f_s = load_font(7.2, italic=True)
    f_l = load_font(6.8, bold=True)
    draw.text((px(10), px(7)), title, fill=COL_INK, font=f_t)
    draw.text((px(10), px(13.2)), f"THE THIRD TEMPLE  \u00b7  {PSALM_REF}  \u00b7  180\u00b0 Orthogonal 5\u00d74 Sliceform (Glue-Free)",
              fill=COL_GOLD, font=f_s)
    badge = f"Sheet {sheet_num} of 5  |  1:1 A4"
    bb = draw.textbbox((0, 0), badge, font=f_l)
    draw.text((W_px - px(10) - (bb[2] - bb[0]), px(8)), badge, fill=COL_INK, font=f_l)

    ly = px(20.5)
    draw.line([(px(10), ly), (px(17), ly)], fill=COL_CUT, width=4)
    draw.text((px(18.5), ly - px(1.5)), "CUT (Red)", fill=COL_INK, font=f_l)
    draw.rectangle([px(38), ly - px(0.6), px(46), ly + px(0.6)], fill=COL_HSLOT)
    draw.text((px(47.5), ly - px(1.5)), "HALF-SLOT (1.0mm Slide)", fill=COL_INK, font=f_l)
    draw.rectangle([px(92), ly - px(0.6), px(100), ly + px(0.6)], fill=COL_SLOT)
    draw.text((px(101.5), ly - px(1.5)), "T-TAB SLOT", fill=COL_INK, font=f_l)
    draw_dashed_line(draw, (px(128), ly), (px(136), ly), COL_VALLEY, width=3)
    draw.text((px(137.5), ly - px(1.5)), "VALLEY FOLD", fill=COL_INK, font=f_l)

    rx0, ry0 = px(14), px(279)
    draw.text((rx0, ry0 - px(4.5)), "PRINT SCALE CHECK: Print A4 at 100% / Actual Size (Do NOT Fit to Page)", fill=COL_CUT, font=f_l)
    for cm in range(10):
        c0, c1 = rx0 + px(cm * 10), rx0 + px((cm + 1) * 10)
        draw.rectangle([c0, ry0, c1, ry0 + px(3.2)], fill=(COL_INK if cm % 2 == 0 else (255, 255, 255)), outline=COL_INK, width=2)
    f_r = load_font(6.2)
    for cm in range(11):
        draw.text((rx0 + px(cm * 10) - 6, ry0 + px(3.8)), f"{cm} cm" if cm == 10 else str(cm), fill=COL_INK, font=f_r)


def generate_sheet_01_base_spread() -> str:
    """Sheet 1 (Landscape A4 297x210mm): Courtyard Spread with ONLY 4 base slots (2 for U1, 2 for V1)!"""
    W_px, H_px = int(round(px(A4_W))), int(round(px(A4_H)))
    base = Image.open(os.path.join(ASSETS_PROC, "tex_spread_full.png")).convert("RGB").resize((W_px, H_px), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(base)

    draw.rectangle([1, 1, W_px - 2, H_px - 2], outline=COL_CUT, width=3)
    draw_dashed_line(draw, (px(HALF_W), px(4)), (px(HALF_W), px(A4_H - 4)), COL_VALLEY, width=5, dash_mm=5.0, gap_mm=2.5)

    # Sheet 1 matches viewer's natural front-facing orientation (East Gate & Steps facing viewer, Sanctuary behind,
    # Psalm 122:1 upright on Left Page, Architectural Legend upright on Right Page -> card (cx, cy) rotated 180°!)
    def card_to_sheet(cx, cy):
        return (HALF_W - cx, HALF_H + cy)

    uL, uR, _, _, _ = solve_sliceform_kinematics(180.0)
    # Draw subtle dashed square footprint outline of the 104x78mm Sliceform Temple on the courtyard!
    corners = [
        card_to_sheet(0.0, ORIGIN_Y),
        card_to_sheet(104.0 * uL[0], ORIGIN_Y + 104.0 * uL[1]),
        card_to_sheet(104.0 * uL[0] + 78.0 * uR[0], ORIGIN_Y + 104.0 * uL[1] + 78.0 * uR[1]),
        card_to_sheet(78.0 * uR[0], ORIGIN_Y + 78.0 * uR[1]),
    ]
    for i in range(4):
        p0, p1 = corners[i], corners[(i + 1) % 4]
        draw_dashed_line(draw, (px(p0[0]), px(p0[1])), (px(p1[0]), px(p1[1])), COL_GOLD, width=2, dash_mm=3.0, gap_mm=2.0)

    # ONLY 4 BASE SLOTS ON THE ENTIRE CARD!
    u1 = U_SLICES[0]
    for idx, cs in enumerate(u1.base_tab_centers_s, start=1):
        p0 = card_to_sheet((cs - 0.5 * SLOT_LEN) * uL[0], ORIGIN_Y + (cs - 0.5 * SLOT_LEN) * uL[1])
        p1 = card_to_sheet((cs + 0.5 * SLOT_LEN) * uL[0], ORIGIN_Y + (cs + 0.5 * SLOT_LEN) * uL[1])
        draw_oriented_slot_mm(draw, p0, p1, SLOT_W, COL_SLOT, label=f"U1-{idx}", lbl_off_mm=(-7.5, 4.5))

    v1 = V_SLICES[0]
    for idx, cs in enumerate(v1.base_tab_centers_s, start=1):
        p0 = card_to_sheet((cs - 0.5 * SLOT_LEN) * uR[0], ORIGIN_Y + (cs - 0.5 * SLOT_LEN) * uR[1])
        p1 = card_to_sheet((cs + 0.5 * SLOT_LEN) * uR[0], ORIGIN_Y + (cs + 0.5 * SLOT_LEN) * uR[1])
        draw_oriented_slot_mm(draw, p0, p1, SLOT_W, COL_SLOT, label=f"V1-{idx}", lbl_off_mm=(+7.5, 4.5))

    out = os.path.join(CUTOUTS_DIR, "sheet_01_base_spread_slots_landscape.png")
    base.save(out, dpi=(DPI, DPI))
    print(f"Generated: {out}")
    return out


def generate_sheet_02_outer_cover() -> str:
    """Sheet 2 (Landscape A4 297x210mm): Back Cover Left + Front Cover Right + optional corner pocket slits."""
    W_px, H_px = int(round(px(A4_W))), int(round(px(A4_H)))
    half_W = W_px // 2
    sheet = Image.new("RGB", (W_px, H_px), (20, 34, 72))
    bc = Image.open(os.path.join(ASSETS_PROC, "tex_back_cover.png")).convert("RGB").resize((half_W, H_px), Image.Resampling.LANCZOS)
    fc = Image.open(os.path.join(ASSETS_PROC, "tex_front_cover.png")).convert("RGB").resize((W_px - half_W, H_px), Image.Resampling.LANCZOS)
    sheet.paste(bc, (0, 0))
    sheet.paste(fc, (half_W, 0))
    draw = ImageDraw.Draw(sheet)
    draw.rectangle([1, 1, W_px - 2, H_px - 2], outline=COL_CUT, width=3)
    draw_dashdot_line(draw, (px(HALF_W), px(4)), (px(HALF_W), px(A4_H - 4)), COL_MOUNTAIN, width=5)

    # 4 subtle diagonal corner pocket slits (or optionally glue/staple along outer perimeter border!)
    for (x0, y0), (x1, y1) in [((-140, -82), (-124, -98)), ((124, -98), (140, -82)),
                                ((-140, 82), (-124, 98)), ((124, 98), (140, 82))]:
        draw.line([(px(HALF_W + x0), px(HALF_H - y0)), (px(HALF_W + x1), px(HALF_H - y1))], fill=(240, 110, 110), width=5)

    out = os.path.join(CUTOUTS_DIR, "sheet_02_outer_cover_sleeve_landscape.png")
    sheet.save(out, dpi=(DPI, DPI))
    print(f"Generated: {out}")
    return out


def draw_slice_on_sheet(sheet: Image.Image, draw: ImageDraw.ImageDraw, sl: SliceSpec, half_slots: List[dict]):
    sx0, sy0 = sl.sheet_origin_mm
    w_px = int(round(px(sl.length_mm)))
    h_px = int(round(px(sl.max_height_mm)))
    art = Image.open(os.path.join(ASSETS_PROC, f"cutout_{sl.code}.png")).convert("RGBA").resize((w_px, h_px), Image.Resampling.LANCZOS)
    sheet.paste(art, (int(round(px(sx0))), int(round(px(sy0)))), art)

    def pt(s_mm, z_mm):
        return (px(sx0 + s_mm), px(sy0 + sl.max_height_mm - z_mm))

    # Outer red cut contour
    outer = sl.outer_polygon_sz()
    outer_px = [pt(s, z) for (s, z) in outer]
    for i in range(len(outer_px)):
        draw.line([outer_px[i], outer_px[(i + 1) % len(outer_px)]], fill=COL_CUT, width=3)

    # Base T-tabs (ONLY on U1 and V1!)
    y_bot = sy0 + sl.max_height_mm
    for idx, cs in enumerate(sl.base_tab_centers_s, start=1):
        draw.line([(px(sx0 + cs - 0.5 * TAB_NECK_W), px(y_bot)), (px(sx0 + cs + 0.5 * TAB_NECK_W), px(y_bot))], fill=COL_TAB_FILL, width=5)
        draw_bottom_t_tab_mm(draw, sx0 + cs, y_bot, f"{sl.family}{sl.index}-{idx}")

    # Vertical perimeter T-tab on left edge s=0 (on U2..U5 into V1, and V2..V4 into U1!)
    if sl.end_vtab_z_center > 0:
        cy = sy0 + sl.max_height_mm - sl.end_vtab_z_center
        draw.line([(px(sx0), px(cy - 0.5 * VTAB_NECK_W)), (px(sx0), px(cy + 0.5 * VTAB_NECK_W))], fill=COL_TAB_FILL, width=5)
        tgt = "V1" if sl.family == "U" else "U1"
        draw_left_vertical_t_tab_mm(draw, sx0, cy, tgt)

    # Interior cutout archways
    f_cut = load_font(5.5, bold=True)
    for h in sl.holes:
        hpts = [pt(s, z) for (s, z) in h.polygon()]
        for i in range(len(hpts)):
            draw.line([hpts[i], hpts[(i + 1) % len(hpts)]], fill=COL_CUT, width=3)
        cpx, cpy = pt(0.5 * (h.s0 + h.s1), 0.5 * (h.z0 + h.z1))
        bb = draw.textbbox((0, 0), "CUT", font=f_cut)
        draw.text((cpx - 0.5 * (bb[2] - bb[0]), cpy - 0.5 * (bb[3] - bb[1])), "CUT", fill=COL_CUT, font=f_cut)

    # Vertical locking T-tab slots on U1 (receiving V2..V4) and V1 (receiving U2..U5)
    if sl.code == "U1_sanctuary":
        for vs in V_SLICES[1:]:
            zc = vs.end_vtab_z_center
            p0 = (sx0 + vs.grid_pos_mm, sy0 + sl.max_height_mm - (zc + 0.5 * VSLOT_LEN))
            p1 = (sx0 + vs.grid_pos_mm, sy0 + sl.max_height_mm - (zc - 0.5 * VSLOT_LEN))
            draw_oriented_slot_mm(draw, p0, p1, VSLOT_W, COL_SLOT, label=f"V{vs.index}", lbl_off_mm=(0, -6.0))
    elif sl.code == "V1_outer_west":
        for us in U_SLICES[1:]:
            zc = us.end_vtab_z_center
            p0 = (sx0 + us.grid_pos_mm, sy0 + sl.max_height_mm - (zc + 0.5 * VSLOT_LEN))
            p1 = (sx0 + us.grid_pos_mm, sy0 + sl.max_height_mm - (zc - 0.5 * VSLOT_LEN))
            draw_oriented_slot_mm(draw, p0, p1, VSLOT_W, COL_SLOT, label=f"U{us.index}", lbl_off_mm=(0, -6.0))

    # Crisp 0.60 mm slide-together HALF-SLOTS! (Top-down on U2..U5; Bottom-up on V2..V4!)
    for hs in half_slots:
        if sl.code == hs["u_code"]:
            # Top-down from z = h_u down to z_mid!
            p0 = (sx0 + hs["u_mm"], sy0 + sl.max_height_mm - hs["h_u_mm"])
            p1 = (sx0 + hs["u_mm"], sy0 + sl.max_height_mm - hs["z_mid_mm"])
            draw_oriented_slot_mm(draw, p0, p1, HALF_SLOT_W, COL_HSLOT,
                                  label=f"\u2193V{hs['v_code'][1]}", lbl_off_mm=(0, -4.5))
        elif sl.code == hs["v_code"]:
            # Bottom-up from z = 0 up to z_mid!
            p0 = (sx0 + hs["v_mm"], sy0 + sl.max_height_mm)
            p1 = (sx0 + hs["v_mm"], sy0 + sl.max_height_mm - hs["z_mid_mm"])
            draw_oriented_slot_mm(draw, p0, p1, HALF_SLOT_W, COL_HSLOT,
                                  label=f"\u2191U{hs['u_code'][1]}", lbl_off_mm=(0, +4.5))

    # Clean part title above slice
    draw.text((px(sx0), px(sy0 - 4.8)),
              f"{sl.short_label}  ({sl.length_mm:.0f} \u00d7 {sl.max_height_mm:.0f} mm)",
              fill=COL_INK, font=load_font(7.5, bold=True))


def generate_slice_sheets() -> List[str]:
    half_slots = get_half_slot_intersections()
    W_px, H_px = int(round(px(SHEET_PORTRAIT_W))), int(round(px(SHEET_PORTRAIT_H)))
    configs = [
        (3, "sheet_03_slices_U1_U2_U3.png", "SLICES U1, U2 & U3 \u2014 Sanctuary, Porch & Altar"),
        (4, "sheet_04_slices_U4_U5_V1_V4.png", "SLICES U4, U5, V1 & V4 \u2014 Gate, Steps & Outer Colonnades"),
        (5, "sheet_05_slices_V2_V3_and_guide.png", "SLICES V2 & V3 \u2014 Inner Sanctuary Walls & Assembly Guide"),
    ]
    outs = []
    for snum, fname, title in configs:
        sheet = Image.new("RGB", (W_px, H_px), (255, 255, 255))
        draw = ImageDraw.Draw(sheet)
        draw_header_and_scale_bar(draw, W_px, H_px, snum, title)
        for sl in ALL_SLICES:
            if sl.sheet_num == snum:
                draw_slice_on_sheet(sheet, draw, sl, half_slots)

        if snum == 5:
            # Super-simple 4-Step Sliceform Assembly Guide (y = 122..268 mm)!
            gx0, gy0, gx1, gy1 = px(14), px(124), px(196), px(266)
            draw.rectangle([gx0, gy0, gx1, gy1], fill=(248, 244, 234), outline=COL_INK, width=3)
            draw.rectangle([gx0 + 6, gy0 + 6, gx1 - 6, gy1 - 6], outline=COL_GOLD, width=2)
            draw.text((gx0 + px(6), gy0 + px(5)), "SUPER-SIMPLE 4-STEP SLICEFORM ASSEMBLY GUIDE (ZERO GLUE ON TEMPLE!)",
                      fill=COL_INK, font=load_font(9.0, bold=True))

            steps = [
                ("STEP 1 — PRINT & CUT (9 FLAT SLICES, ZERO FOLDS ON BUILDINGS!)",
                 "Print Sheets 1\u20135 on 250\u2013300 gsm cardstock at 100% A4 scale. Cut outer red lines, arch openings,"),
                ("", "the 4 base slots on Sheet 1, the 7 vertical T-tab slots on U1/V1, and the 12 magenta 1.0mm half-slots."),
                ("STEP 2 — SLIDE THE EGG-CRATE TOGETHER (30 SECONDS!)",
                 "Hold U2, U3, U4, U5 upright (top-down half-slots facing UP). Slide V2, V3, V4 straight DOWN into the"),
                ("", "matching U-slice half-slots (\u2193V2/\u2191U2, etc.) until all bottom edges sit flush! That forms your 3D Temple core."),
                ("STEP 3 — LOCK THE PERIMETER WALLS (U1 & V1)",
                 "Insert the left-end vertical T-tabs of U2\u2013U5 through V1's slots (unfold wings flat on the outside of V1)."),
                ("", "Insert the rear-end vertical T-tabs of V2\u2013V4 through U1's slots (unfold wings flat behind U1)."),
                ("STEP 4 — LOCK INTO SHEET 1 (ONLY 4 BASE SLOTS!) & COVER",
                 "Insert U1's 2 bottom T-tabs into Sheet 1 Left Page slots (U1-1, U1-2) and V1's 2 bottom T-tabs into Right"),
                ("", "Page slots (V1-1, V1-2). Fold wings flat underneath. Close card gently: the 90\u00b0 square Temple collapses dead flat!"),
                ("OUTER COVER SLEEVE (SHEET 2)",
                 "Mountain-fold Sheet 2. Tuck Sheet 1's corners into the 4 corner pocket slits (100% glue-free), OR lightly"),
                ("", "bond / staple Sheet 1 to Sheet 2 along the outer perimeter border to seal the 4 tucked base tabs completely flat."),
            ]
            y_cur = gy0 + px(15)
            for hdr, body in steps:
                if hdr:
                    y_cur += px(3.5)
                    draw.text((gx0 + px(6), y_cur), hdr, fill=(30, 56, 122), font=load_font(7.4, bold=True))
                    y_cur += px(5.2)
                draw.text((gx0 + px(8), y_cur), body, fill=COL_INK, font=load_font(6.8))
                y_cur += px(5.2)

        out = os.path.join(CUTOUTS_DIR, fname)
        sheet.save(out, dpi=(DPI, DPI))
        print(f"Generated: {out}")
        outs.append(out)
    return outs


def generate_pdf_and_overview(sheet_paths: List[str]):
    """Combine Landscape Sheets 1-2 + Portrait Sheets 3-5 into exact 1:1 A4 PDF + crisp Overview."""
    pdf_path = os.path.join(CUTOUTS_DIR, "Third_Temple_Popup_Card_A4_Print_Kit.pdf")
    c = rl_canvas.Canvas(pdf_path, pagesize=landscape(A4))
    for idx, sp in enumerate(sheet_paths):
        is_land = (idx < 2)
        psize = landscape(A4) if is_land else A4
        c.setPageSize(psize)
        c.drawImage(sp, 0, 0, width=psize[0], height=psize[1])
        c.showPage()
    c.save()
    print(f"Generated PDF: {pdf_path}")

    # Overview contact sheet (normalized height 520px across all 5 sheets)
    h_box = 520
    thumbs = []
    labels = ["Sheet 1: Base Spread (4 Slots)", "Sheet 2: Cover Sleeve", "Sheet 3: U1, U2, U3", "Sheet 4: U4, U5, V1, V4", "Sheet 5: V2, V3 & Guide"]
    for sp in sheet_paths:
        im = Image.open(sp).convert("RGB")
        w_t = int(round(im.size[0] * (h_box / im.size[1])))
        thumbs.append(im.resize((w_t, h_box), Image.Resampling.LANCZOS))
    total_w = sum(t.size[0] for t in thumbs) + 16 * (len(thumbs) + 1)
    ov = Image.new("RGB", (total_w, h_box + 145), (16, 22, 38))
    draw = ImageDraw.Draw(ov)
    f_t = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 34)
    f_s = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf", 22)
    f_l = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    draw.text((24, 18), "THE THIRD TEMPLE  \u00b7  5-Sheet 1:1 Printable A4 Sliceform Cutout Kit (180\u00b0 Upright, Glue-Free)",
              fill=(242, 218, 152), font=f_t)
    draw.text((24, 62), f"\u201c{PSALM_LINE_1} {PSALM_LINE_2}\u201d  \u2014  {PSALM_REF}",
              fill=(186, 198, 224), font=f_s)
    x_cur = 16
    for idx, t_im in enumerate(thumbs):
        ov.paste(t_im, (x_cur, 126))
        draw.rectangle([x_cur, 126, x_cur + t_im.size[0], 126 + h_box], outline=(212, 174, 86), width=2)
        draw.text((x_cur + 6, 98), labels[idx], fill=(242, 218, 152), font=f_l)
        x_cur += t_im.size[0] + 16
    ov_path = os.path.join(CUTOUTS_DIR, "cutout_kit_overview.png")
    ov.save(ov_path)
    print(f"Generated Overview: {ov_path}")


def main():
    s1 = generate_sheet_01_base_spread()
    s2 = generate_sheet_02_outer_cover()
    s3, s4, s5 = generate_slice_sheets()
    generate_pdf_and_overview([s1, s2, s3, s4, s5])
    print("ALL 180° ORTHOGONAL SLICEFORM A4 CUTOUT CARDS GENERATED!")


if __name__ == "__main__":
    main()
