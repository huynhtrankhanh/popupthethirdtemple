"""1:1 Printable A4 Cutout Card Kit Generator — Zero-Bend 180° Orthogonal 5x4 Sliceform Third Temple.

ZERO-BENDING ATTACHMENT DESIGN:
  - ALL 19/19 U x V intersections are 100% PURE FLAT SLIDE-TOGETHER HALF-SLOTS (1.00 mm wide):
      * U1..U5 have ONLY top-down (↓) half-slots.
      * V1..V4 have ONLY bottom-up (↑) half-slots.
      * 7 slices (U2, U3, U4, U5, V2, V3, V4) have ZERO tabs and ZERO fold lines anywhere!
  - ONLY 4 ZERO-CURL BAYONET L-HOOKS on the entire card (2 on U1 -> Left Page, 2 on V1 -> Right Page):
      * Drop straight down through straight bayonet slots on Sheet 1 (ZERO wing curling!), slide +5 mm
        away from spine to lock under the cardstock lip, and interlock the 19-slot egg-crate so neither
        U1 nor V1 can ever slide backward!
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
    ORIGIN_Y, HOOK_DEPTH, SLOT_CLEARANCE, SLOT_W, HALF_SLOT_W,
    U_SLICES, V_SLICES, ALL_SLICES,
    PSALM_REF, PSALM_LINE_1, PSALM_LINE_2,
    SliceSpec, BayonetHookSpec, get_half_slot_intersections, solve_sliceform_kinematics,
)

os.makedirs(CUTOUTS_DIR, exist_ok=True)
DPI = 300.0
MM_TO_PX = DPI / 25.4

COL_CUT = (204, 24, 24)
COL_SLOT = (145, 14, 14)
COL_HSLOT = (180, 20, 120)     # Bold magenta 1.0 mm slide-together half-slot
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
        f = load_font(5.2, bold=True)
        cx, cy = 0.5 * (x0 + x1) + lbl_off_mm[0], 0.5 * (y0 + y1) + lbl_off_mm[1]
        bb = draw.textbbox((0, 0), label, font=f)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        lx, ly = px(cx) - tw / 2, px(cy) - th / 2
        draw.rectangle([lx - 4, ly - 2, lx + tw + 4, ly + th + 2], fill=(255, 252, 244))
        draw.text((lx, ly), label, fill=color, font=f)


def draw_outside_slot_label_mm(draw, mouth_mm, label_mm, label: str, color=COL_HSLOT):
    """Draw a slot callout strictly in the white waste margin OUTSIDE the cut contour, with a fine waste-only leader."""
    f = load_font(5.0, bold=True)
    bb = draw.textbbox((0, 0), label, font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    lx, ly = px(label_mm[0]) - tw / 2, px(label_mm[1]) - th / 2
    # Fine leader line exclusively in the discarded white margin (stops 0.6 mm short of the red cut boundary!)
    mx, my = mouth_mm
    dx, dy = label_mm[0] - mx, label_mm[1] - my
    dist = math.hypot(dx, dy)
    if dist > 1.8:
        ux, uy = dx / dist, dy / dist
        p_start = (px(mx + ux * 0.7), px(my + uy * 0.7))
        p_end = (px(label_mm[0] - ux * 1.6), px(label_mm[1] - uy * 1.6))
        draw_dashed_line(draw, p_start, p_end, color, width=2, dash_mm=1.1, gap_mm=0.9)
    draw.text((lx, ly), label, fill=color, font=f)


def draw_bayonet_l_hook_mm(draw, x_neck0_mm: float, y_hinge_mm: float, hk: BayonetHookSpec, label: str):
    """Draw a zero-bend slide-in Bayonet L-Hook below z=0 (neck [x0, x0+neck_w], foot extending +5.0 mm RIGHT!)."""
    x0 = x_neck0_mm
    x1 = x0 + hk.neck_width
    xf = x1 + hk.foot_width
    d_n = 2.0
    d_tot = hk.depth
    pts = [
        (x0, y_hinge_mm),
        (x0, y_hinge_mm + d_tot),
        (xf - 1.0, y_hinge_mm + d_tot),
        (xf, y_hinge_mm + d_n + 0.8),
        (x1, y_hinge_mm + d_n),
        (x1, y_hinge_mm),
    ]
    pts_px = [(px(x), px(y)) for x, y in pts]
    draw.polygon(pts_px, fill=COL_TAB_FILL)
    for i in range(len(pts_px) - 1):
        draw.line([pts_px[i], pts_px[i + 1]], fill=COL_CUT, width=3)
    draw_dashed_line(draw, pts_px[0], pts_px[-1], COL_VALLEY, width=3, dash_mm=1.8, gap_mm=1.1)
    f = load_font(5.0, bold=True)
    bb = draw.textbbox((0, 0), label, font=f)
    cx = x0 + 0.5 * (hk.neck_width + 0.5 * hk.foot_width)
    draw.text((px(cx) - 0.5 * (bb[2] - bb[0]), px(y_hinge_mm + 4.2) - 0.5 * (bb[3] - bb[1])), label, fill=COL_INK, font=f)


def draw_header_and_scale_bar(draw, W_px: int, H_px: int, sheet_num: int, title: str):
    f_t = load_font(12.0, bold=True)
    f_s = load_font(7.2, italic=True)
    f_l = load_font(6.8, bold=True)
    draw.text((px(10), px(7)), title, fill=COL_INK, font=f_t)
    draw.text((px(10), px(13.2)), f"THE THIRD TEMPLE  \u00b7  {PSALM_REF}  \u00b7  Zero-Bend 180\u00b0 5\u00d74 Sliceform",
              fill=COL_GOLD, font=f_s)
    badge = f"Sheet {sheet_num} of 5  |  1:1 A4"
    bb = draw.textbbox((0, 0), badge, font=f_l)
    draw.text((W_px - px(10) - (bb[2] - bb[0]), px(8)), badge, fill=COL_INK, font=f_l)

    ly = px(20.5)
    draw.line([(px(10), ly), (px(17), ly)], fill=COL_CUT, width=4)
    draw.text((px(18.5), ly - px(1.5)), "CUT (Red)", fill=COL_INK, font=f_l)
    draw.rectangle([px(38), ly - px(0.6), px(46), ly + px(0.6)], fill=COL_HSLOT)
    draw.text((px(47.5), ly - px(1.5)), "HALF-SLOT (1.0mm Slide)", fill=COL_INK, font=f_l)
    draw.rectangle([px(94), ly - px(0.6), px(102), ly + px(0.6)], fill=COL_SLOT)
    draw.text((px(103.5), ly - px(1.5)), "BAYONET BASE SLOT", fill=COL_INK, font=f_l)
    draw_dashed_line(draw, (px(143), ly), (px(151), ly), COL_VALLEY, width=3)
    draw.text((px(152.5), ly - px(1.5)), "VALLEY FOLD", fill=COL_INK, font=f_l)

    rx0, ry0 = px(14), px(279)
    draw.text((rx0, ry0 - px(4.5)), "PRINT SCALE CHECK: Print A4 at 100% / Actual Size (Do NOT Fit to Page)", fill=COL_CUT, font=f_l)
    for cm in range(10):
        c0, c1 = rx0 + px(cm * 10), rx0 + px((cm + 1) * 10)
        draw.rectangle([c0, ry0, c1, ry0 + px(3.2)], fill=(COL_INK if cm % 2 == 0 else (255, 255, 255)), outline=COL_INK, width=2)
    f_r = load_font(6.2)
    for cm in range(11):
        draw.text((rx0 + px(cm * 10) - 6, ry0 + px(3.8)), f"{cm} cm" if cm == 10 else str(cm), fill=COL_INK, font=f_r)


def generate_sheet_01_base_spread() -> str:
    """Sheet 1 (Landscape A4 297x210mm): Clean Courtyard Spread with 4 Precision Bayonet Base Slots (ZERO visible slot labels!)."""
    W_px, H_px = int(round(px(A4_W))), int(round(px(A4_H)))
    base = Image.open(os.path.join(ASSETS_PROC, "tex_spread_full.png")).convert("RGB").resize((W_px, H_px), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(base)

    draw.rectangle([1, 1, W_px - 2, H_px - 2], outline=COL_CUT, width=3)
    draw_dashed_line(draw, (px(HALF_W), px(4)), (px(HALF_W), px(A4_H - 4)), COL_VALLEY, width=4, dash_mm=5.0, gap_mm=2.5)

    def card_to_sheet(cx, cy):
        return (HALF_W - cx, HALF_H + cy)

    uL, uR, _, _, _ = solve_sliceform_kinematics(180.0)

    # ONLY 4 ZERO-BEND BAYONET BASE SLOTS ON THE ENTIRE CARD (no text printed on visible courtyard tiles — see Sheet 5 key!)
    for sl, u_vec in [(U_SLICES[0], uL), (V_SLICES[0], uR)]:
        for hk in sl.base_hooks:
            s_sl0 = max(1.0, hk.s_neck_start - hk.foot_width - 0.5 * SLOT_CLEARANCE)
            s_sl1 = s_sl0 + hk.slot_length
            p0 = card_to_sheet(s_sl0 * u_vec[0], ORIGIN_Y + s_sl0 * u_vec[1])
            p1 = card_to_sheet(s_sl1 * u_vec[0], ORIGIN_Y + s_sl1 * u_vec[1])
            draw_oriented_slot_mm(draw, p0, p1, SLOT_W, COL_SLOT, label=None)

    out = os.path.join(CUTOUTS_DIR, "sheet_01_base_spread_slots_landscape.png")
    base.save(out, dpi=(DPI, DPI))
    print(f"Generated: {out}")
    return out


def generate_sheet_02_outer_cover() -> str:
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

    for (x0, y0), (x1, y1) in [((-140, -82), (-124, -98)), ((124, -98), (140, -82)),
                                ((-140, 82), (-124, 98)), ((124, 98), (140, 82))]:
        draw.line([(px(HALF_W + x0), px(HALF_H - y0)), (px(HALF_W + x1), px(HALF_H - y1))], fill=(240, 110, 110), width=5)

    out = os.path.join(CUTOUTS_DIR, "sheet_02_outer_cover_sleeve_landscape.png")
    sheet.save(out, dpi=(DPI, DPI))
    print(f"Generated: {out}")
    return out


def draw_slice_on_sheet(sheet: Image.Image, draw: ImageDraw.ImageDraw, sl: SliceSpec, half_slots: List[dict]):
    sx0, sy0 = sl.sheet_origin_mm  # sheet x coordinate of s = 0.0!
    x_paste_mm = sx0 - sl.corbel_ext_mm
    w_px = int(round(px(sl.full_width_mm)))
    h_px = int(round(px(sl.max_height_mm)))
    art = Image.open(os.path.join(ASSETS_PROC, f"cutout_{sl.code}.png")).convert("RGBA").resize((w_px, h_px), Image.Resampling.LANCZOS)
    sheet.paste(art, (int(round(px(x_paste_mm))), int(round(px(sy0)))), art)

    def pt(s_mm, z_mm):
        return (px(sx0 + s_mm), px(sy0 + sl.max_height_mm - z_mm))

    outer = sl.outer_polygon_sz()
    outer_px = [pt(s, z) for (s, z) in outer]
    for i in range(len(outer_px)):
        draw.line([outer_px[i], outer_px[(i + 1) % len(outer_px)]], fill=COL_CUT, width=3)

    # ONLY U1 & V1 have 2 Zero-Bend Bayonet L-Hooks along z = 0!
    y_bot = sy0 + sl.max_height_mm
    for idx, hk in enumerate(sl.base_hooks, start=1):
        draw.line([(px(sx0 + hk.s_neck_start), px(y_bot)), (px(sx0 + hk.s_neck_end), px(y_bot))], fill=COL_TAB_FILL, width=5)
        draw_bayonet_l_hook_mm(draw, sx0 + hk.s_neck_start, y_bot, hk, f"{sl.family}{sl.index}-{idx}\u2192")

    f_cut = load_font(5.5, bold=True)
    for h in sl.holes:
        hpts = [pt(s, z) for (s, z) in h.polygon()]
        for i in range(len(hpts)):
            draw.line([hpts[i], hpts[(i + 1) % len(hpts)]], fill=COL_CUT, width=3)
        cpx, cpy = pt(0.5 * (h.s0 + h.s1), 0.5 * (h.z0 + h.z1))
        bb = draw.textbbox((0, 0), "CUT", font=f_cut)
        draw.text((cpx - 0.5 * (bb[2] - bb[0]), cpy - 0.5 * (bb[3] - bb[1])), "CUT", fill=COL_CUT, font=f_cut)

    # ALL 19 SLIDE-TOGETHER 1.00 mm HALF-SLOTS!
    # Cut slots inside the slice (removed when cut), with ALL text callouts placed strictly OUTSIDE in the white waste margin!
    def clear_top_z(s_pos: float) -> float:
        samples = [sl.height_at(max(0.0, min(sl.length_mm, s_pos + dx))) for dx in (-3.6, -2.0, 0.0, 2.0, 3.6)]
        return max(samples)

    for hs in half_slots:
        if sl.code == hs["u_code"]:
            s_pos = hs["u_mm"]
            if hs.get("u_cut_dir", "down") == "down":
                p0 = (sx0 + s_pos, sy0 + sl.max_height_mm - hs["h_u_mm"])
                p1 = (sx0 + s_pos, sy0 + sl.max_height_mm - hs["z_mid_mm"])
                draw_oriented_slot_mm(draw, p0, p1, HALF_SLOT_W, COL_HSLOT, label=None)
                z_lbl = clear_top_z(s_pos) + 2.6
                draw_outside_slot_label_mm(draw, p0, (sx0 + s_pos, sy0 + sl.max_height_mm - z_lbl),
                                           f"\u2193V{hs['v_code'][1]}", COL_HSLOT)
            else:
                p0 = (sx0 + s_pos, sy0 + sl.max_height_mm - hs["z_bot_u_mm"])
                p1 = (sx0 + s_pos, sy0 + sl.max_height_mm - hs["z_mid_mm"])
                draw_oriented_slot_mm(draw, p0, p1, HALF_SLOT_W, COL_HSLOT, label=None)
                # Raised corbel pocket (s < 0, z < corbel_z_min) is 100% white waste paper!
                lbl_pos = (sx0 - 4.4, sy0 + sl.max_height_mm - (hs["z_bot_u_mm"] - 3.6))
                draw_outside_slot_label_mm(draw, p0, lbl_pos, f"\u2191V{hs['v_code'][1]}", COL_HSLOT)
        elif sl.code == hs["v_code"]:
            s_pos = hs["v_mm"]
            if hs.get("v_cut_dir", "up") == "up":
                p0 = (sx0 + s_pos, sy0 + sl.max_height_mm - hs["z_bot_v_mm"])
                p1 = (sx0 + s_pos, sy0 + sl.max_height_mm - hs["z_mid_mm"])
                draw_oriented_slot_mm(draw, p0, p1, HALF_SLOT_W, COL_HSLOT, label=None)
                if hs["z_bot_v_mm"] > 0.0:
                    lbl_pos = (sx0 - 4.4, sy0 + sl.max_height_mm - (hs["z_bot_v_mm"] - 3.6))
                else:
                    lbl_pos = (sx0 + s_pos, sy0 + sl.max_height_mm + 3.2)
                draw_outside_slot_label_mm(draw, p0, lbl_pos, f"\u2191U{hs['u_code'][1]}", COL_HSLOT)
            else:
                p0 = (sx0 + s_pos, sy0 + sl.max_height_mm - hs["h_v_mm"])
                p1 = (sx0 + s_pos, sy0 + sl.max_height_mm - hs["z_mid_mm"])
                draw_oriented_slot_mm(draw, p0, p1, HALF_SLOT_W, COL_HSLOT, label=None)
                z_lbl = clear_top_z(s_pos) + 2.6
                draw_outside_slot_label_mm(draw, p0, (sx0 + s_pos, sy0 + sl.max_height_mm - z_lbl),
                                           f"\u2193U{hs['u_code'][1]}", COL_HSLOT)

    draw.text((px(x_paste_mm), px(sy0 - 7.8)),
              f"{sl.short_label}  ({sl.full_width_mm:.0f} \u00d7 {sl.max_height_mm:.0f} mm)"
              + ("  [FLAT — ZERO TABS!]" if not sl.base_hooks else "  [2 Bayonet L-Hooks]"),
              fill=COL_INK, font=load_font(7.2, bold=True))


def generate_slice_sheets() -> List[str]:
    half_slots = get_half_slot_intersections()
    W_px, H_px = int(round(px(SHEET_PORTRAIT_W))), int(round(px(SHEET_PORTRAIT_H)))
    configs = [
        (3, "sheet_03_slices_U1_U2_U3.png", "SLICES U1, U2 & U3 \u2014 Sanctuary, Porch & Altar"),
        (4, "sheet_04_slices_U4_U5_V1_V4.png", "SLICES U4, U5, V1 & V4 \u2014 Gate, Steps & Outer Colonnades"),
        (5, "sheet_05_slices_V2_V3_and_guide.png", "SLICES V2 & V3 \u2014 Inner Sanctuary Walls & Zero-Bend Guide"),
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
            gx0, gy0, gx1, gy1 = px(14), px(124), px(196), px(266)
            draw.rectangle([gx0, gy0, gx1, gy1], fill=(248, 244, 234), outline=COL_INK, width=3)
            draw.rectangle([gx0 + 6, gy0 + 6, gx1 - 6, gy1 - 6], outline=COL_GOLD, width=2)
            draw.text((gx0 + px(6), gy0 + px(5)), "3-STEP ZERO-BEND SLICEFORM ASSEMBLY GUIDE (ZERO GLUE ON TEMPLE!)",
                      fill=COL_INK, font=load_font(8.8, bold=True))

            steps = [
                ("STEP 1 — ANCHOR BASE CRADLE U1 & V1 ONTO SHEET 1 (ZERO WING CURLING!)",
                 "Cut all 9 flat slices, 19 magenta 1.0 mm half-slots (all labels sit outside the cut lines!), and Sheet 1's 4 base slots."),
                ("", "Score ONLY the 4 bottom fold lines on U1 & V1's Bayonet L-Hooks. On Sheet 1 (clean courtyard, no text printed on tiles):"),
                ("", "  • Right-of-spine pair (15.8 mm) = U1-1 & U1-2  |  Left-of-spine pair (13.8 mm) = V1-1 & V1-2."),
                ("", "Drop U1 & V1 flat into their slots, slide +5 mm away from the spine to lock, and fold hook feet flat underneath."),
                ("STEP 2 — PRE-SLIDE THE 7 ZERO-TAB SLICES TOGETHER IN YOUR HANDS (10 SECONDS!)",
                 "Stand flat slices U2, U3, U4, U5 upright and lower V2, V3, V4 straight DOWN into the 12 interior half-slots (\u2193V/\u2191U)."),
                ("", "All 7 perimeter stone corbel ears (U2\u2013U5 \u2191V1 and V2\u2013V4 \u2191U1) face DOWNWARD with zero tabs and zero folds!"),
                ("STEP 3 — GRAVITY-DROP THE 7-SLICE GRID ONTO U1 + V1 (LOCKS EVERYTHING!)",
                 "Lower the pre-slid 7-slice Temple grid STRAIGHT DOWN onto the U1 + V1 cradle until all 7 corbel half-slots seat flush."),
                ("", "Once seated, the 19-slot egg-crate positively prevents both U1 and V1 from ever sliding back out of their bayonet slots!"),
                ("OUTER COVER SLEEVE (SHEET 2)",
                 "Mountain-fold Sheet 2. Tuck Sheet 1's corners into the 4 corner pocket slits (100% glue-free), OR lightly"),
                ("", "bond / staple Sheet 1 to Sheet 2 around the outer perimeter border to seal the 4 tucked hooks completely flat."),
            ]
            y_cur = gy0 + px(14)
            for hdr, body in steps:
                if hdr:
                    y_cur += px(3.2)
                    draw.text((gx0 + px(6), y_cur), hdr, fill=(30, 56, 122), font=load_font(7.3, bold=True))
                    y_cur += px(5.0)
                draw.text((gx0 + px(8), y_cur), body, fill=COL_INK, font=load_font(6.6))
                y_cur += px(5.0)

        out = os.path.join(CUTOUTS_DIR, fname)
        sheet.save(out, dpi=(DPI, DPI))
        print(f"Generated: {out}")
        outs.append(out)
    return outs


def generate_pdf_and_overview(sheet_paths: List[str]):
    pdf_path = os.path.join(CUTOUTS_DIR, "Third_Temple_Popup_Card_A4_Print_Kit.pdf")
    c = rl_canvas.Canvas(pdf_path, pagesize=landscape(A4))
    for idx, sp in enumerate(sheet_paths):
        psize = landscape(A4) if idx < 2 else A4
        c.setPageSize(psize)
        c.drawImage(sp, 0, 0, width=psize[0], height=psize[1])
        c.showPage()
    c.save()
    print(f"Generated PDF: {pdf_path}")

    h_box = 520
    thumbs = []
    labels = ["Sheet 1: Base Spread (4 Bayonet Slots)", "Sheet 2: Cover Sleeve", "Sheet 3: U1, U2, U3", "Sheet 4: U4, U5, V1, V4", "Sheet 5: V2, V3 & Guide"]
    for sp in sheet_paths:
        im = Image.open(sp).convert("RGB")
        thumbs.append(im.resize((int(round(im.size[0] * (h_box / im.size[1]))), h_box), Image.Resampling.LANCZOS))
    total_w = sum(t.size[0] for t in thumbs) + 16 * (len(thumbs) + 1)
    ov = Image.new("RGB", (total_w, h_box + 145), (16, 22, 38))
    draw = ImageDraw.Draw(ov)
    f_t = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 34)
    f_s = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf", 22)
    f_l = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    draw.text((24, 18), "THE THIRD TEMPLE  \u00b7  Zero-Bend 180\u00b0 5\u00d74 Sliceform A4 Cutout Kit (19 Half-Slots + 4 Bayonet Hooks)",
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
    print("ALL ZERO-BEND 180° ORTHOGONAL SLICEFORM A4 CUTOUT CARDS GENERATED!")


if __name__ == "__main__":
    main()
