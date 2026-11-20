"""1:1 Printable A4 Cutout Card Kit Generator (100% Glue-Free Tab-and-Slot, Upright 180° Third Temple).

Produces 5 exact 1:1 ISO A4 (210 x 297 mm, 300 DPI) printable sheets + a combined 5-page PDF:
  - Sheet 1 (Portrait A4): Interior Temple Courtyard Spread (19 straight horizontal T-tab slots + Psalm 122:1)
  - Sheet 2 (Portrait A4): Outer Royal-Sapphire & Gold Cover Sleeve (4 glue-free corner pocket slits)
  - Sheet 3 (Portrait A4): Tiers 1 & 2 (Inner Sanctuary & Grand Porch — zero vertical fold creases, tight cuts!)
  - Sheet 4 (Portrait A4): Tiers 3, 4 & 5 (Horned Altar, East Gate & Processional Steps)
  - Sheet 5 (Portrait A4): 6 Coffered Rectangular Terrace Roofs + 4 Carved Stone 3-4-5 Drive Ramps + Assembly Guide
"""

import math
import os
from typing import List, Tuple
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas as rl_canvas

from card_spec import (
    ROOT_DIR, ASSETS_PROC, CUTOUTS_DIR,
    A4_W, A4_H, HALF_W, HALF_H,
    DRIVE_A, DRIVE_B, DRIVE_H, DRIVE_L,
    TAB_NECK_W, TAB_WING_W, TAB_DEPTH, SLOT_LEN, SLOT_W,
    TIERS, ROOFS, RAMPS,
    PSALM_REF, PSALM_LINE_1, PSALM_LINE_2,
    get_sheet5_layout,
)

os.makedirs(CUTOUTS_DIR, exist_ok=True)
DPI = 300.0
MM_TO_PX = DPI / 25.4  # 11.8110236 px/mm

# Print-shop standard die-cut line colors
COL_CUT = (204, 24, 24)        # Solid Red = Cut
COL_SLOT = (145, 14, 14)       # Filled Dark Red slit = Precision T-Tab Slot (10.8 x 0.8 mm)
COL_VALLEY = (22, 82, 188)     # Dashed Blue = Valley Fold (fold toward viewer)
COL_MOUNTAIN = (22, 132, 68)   # Dash-Dot Green = Mountain Fold (fold away from viewer)
COL_TAB_FILL = (242, 232, 208) # Warm parchment tint for locking T-tabs
COL_INK = (26, 36, 62)         # Royal deep navy typography
COL_GOLD = (146, 108, 42)


def px(mm_val: float) -> float:
    return mm_val * MM_TO_PX


def load_font(pt: float, bold: bool = False, italic: bool = False):
    size_px = max(10, int(round(pt * DPI / 72.0)))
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
            return ImageFont.truetype(p, size_px)
    return ImageFont.load_default()


def draw_dashed_line(draw: ImageDraw.ImageDraw, p0, p1, color, width=3, dash_mm=3.5, gap_mm=2.2):
    x0, y0 = p0
    x1, y1 = p1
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


def draw_dashdot_line(draw: ImageDraw.ImageDraw, p0, p1, color, width=3):
    x0, y0 = p0
    x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1e-3:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    pat = [px(4.5), px(1.8), px(1.0), px(1.8)]
    cur = 0.0
    idx = 0
    while cur < dist:
        seg = pat[idx % 4]
        nxt = min(dist, cur + seg)
        if idx % 2 == 0:
            draw.line([(x0 + ux * cur, y0 + uy * cur), (x0 + ux * nxt, y0 + uy * nxt)], fill=color, width=width)
        cur = nxt
        idx += 1


def draw_slot_mm(draw: ImageDraw.ImageDraw, cx_mm: float, cy_mm: float, label: str = None,
                 slot_len_mm: float = SLOT_LEN, slot_w_mm: float = SLOT_W, label_above: bool = True):
    """Draw a precision horizontal T-tab slot (10.8 x 0.8 mm) with crisp dark-red outline + clear label."""
    x0, x1 = px(cx_mm - 0.5 * slot_len_mm), px(cx_mm + 0.5 * slot_len_mm)
    y0, y1 = px(cy_mm - 0.5 * slot_w_mm), px(cy_mm + 0.5 * slot_w_mm)
    draw.rectangle([x0, y0, x1, y1], fill=COL_SLOT, outline=COL_CUT, width=2)
    if label:
        f = load_font(5.5, bold=True)
        bb = draw.textbbox((0, 0), label, font=f)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        lx = px(cx_mm) - tw / 2.0
        ly = (y0 - th - 6) if label_above else (y1 + 5)
        draw.rectangle([lx - 4, ly - 2, lx + tw + 4, ly + th + 2], fill=(255, 252, 244))
        draw.text((lx, ly), label, fill=COL_SLOT, font=f)


def draw_t_tab_mm(draw: ImageDraw.ImageDraw, cx_mm: float, y_hinge_mm: float, direction: int, label: str = ""):
    """Draw a locking T-tab protruding vertically (+1 downward or -1 upward) from a horizontal hinge edge."""
    hn = 0.5 * TAB_NECK_W
    hw = 0.5 * TAB_WING_W
    d_neck = 2.0
    d_tot = TAB_DEPTH
    s = float(direction)  # +1 = downward (+y on sheet), -1 = upward (-y on sheet)
    pts_mm = [
        (cx_mm - hn, y_hinge_mm),
        (cx_mm - hn, y_hinge_mm + s * d_neck),
        (cx_mm - hw, y_hinge_mm + s * (d_neck + 0.8)),
        (cx_mm - hw + 1.2, y_hinge_mm + s * d_tot),
        (cx_mm + hw - 1.2, y_hinge_mm + s * d_tot),
        (cx_mm + hw, y_hinge_mm + s * (d_neck + 0.8)),
        (cx_mm + hn, y_hinge_mm + s * d_neck),
        (cx_mm + hn, y_hinge_mm),
    ]
    pts_px = [(px(x), px(y)) for (x, y) in pts_mm]
    draw.polygon(pts_px, fill=COL_TAB_FILL)
    # Cut outer perimeter of T-tab (excluding hinge edge)
    for i in range(len(pts_px) - 1):
        draw.line([pts_px[i], pts_px[i + 1]], fill=COL_CUT, width=3)
    # Valley fold right across the hinge neck!
    draw_dashed_line(draw, pts_px[0], pts_px[-1], COL_VALLEY, width=3, dash_mm=2.0, gap_mm=1.2)
    if label:
        f = load_font(5.5, bold=True)
        bb = draw.textbbox((0, 0), label, font=f)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        draw.text((px(cx_mm) - tw / 2.0, px(y_hinge_mm + s * 4.2) - th / 2.0), label, fill=COL_INK, font=f)


def draw_header_and_scale_bar(draw: ImageDraw.ImageDraw, W_px: int, H_px: int, sheet_num: int, title: str):
    """Add crisp sheet header, die-cut legend, and exact 10 cm calibration ruler."""
    f_t = load_font(12.5, bold=True)
    f_s = load_font(7.5, italic=True)
    f_l = load_font(7.0, bold=True)
    draw.text((px(10), px(7)), title, fill=COL_INK, font=f_t)
    draw.text((px(10), px(13.5)), f"THE THIRD TEMPLE  \u00b7  {PSALM_REF}  \u00b7  180\u00b0 Upright Orthogonal Glue-Free Pop-Up",
              fill=COL_GOLD, font=f_s)
    badge = f"Sheet {sheet_num} of 5  |  100% Glue-Free A4 1:1"
    bb = draw.textbbox((0, 0), badge, font=f_l)
    draw.text((W_px - px(10) - (bb[2] - bb[0]), px(8)), badge, fill=COL_INK, font=f_l)

    # Legend bar at y = 19.5 mm
    ly = px(20.5)
    draw.line([(px(10), ly), (px(18), ly)], fill=COL_CUT, width=4)
    draw.text((px(19.5), ly - px(1.5)), "CUT (Red)", fill=COL_INK, font=f_l)
    draw.rectangle([px(42), ly - px(0.6), px(51), ly + px(0.6)], fill=COL_SLOT, outline=COL_CUT, width=1)
    draw.text((px(52.5), ly - px(1.5)), "T-TAB SLOT (Dark Red)", fill=COL_INK, font=f_l)
    draw_dashed_line(draw, (px(94), ly), (px(103), ly), COL_VALLEY, width=3)
    draw.text((px(104.5), ly - px(1.5)), "VALLEY FOLD (Blue)", fill=COL_INK, font=f_l)
    draw_dashdot_line(draw, (px(143), ly), (px(152), ly), COL_MOUNTAIN, width=3)
    draw.text((px(153.5), ly - px(1.5)), "MOUNTAIN FOLD (Green)", fill=COL_INK, font=f_l)

    # 10 cm calibration ruler at bottom-left (y = 278..284 mm)
    rx0, ry0 = px(14), px(279)
    draw.text((rx0, ry0 - px(4.5)), "PRINT SCALE CHECK: Print A4 at 100% / Actual Size (Do NOT Fit to Page)", fill=COL_CUT, font=f_l)
    for cm in range(10):
        c0 = rx0 + px(cm * 10)
        c1 = rx0 + px((cm + 1) * 10)
        fill = COL_INK if cm % 2 == 0 else (255, 255, 255)
        draw.rectangle([c0, ry0, c1, ry0 + px(3.2)], fill=fill, outline=COL_INK, width=2)
    f_r = load_font(6.5)
    for cm in range(11):
        lbl = f"{cm} cm" if cm == 10 else str(cm)
        draw.text((rx0 + px(cm * 10) - 6, ry0 + px(3.8)), lbl, fill=COL_INK, font=f_r)


def generate_sheet_01_base_spread() -> str:
    """Sheet 1 (Portrait A4 210x297mm): Interior Courtyard Spread + 19 horizontal T-tab slots + Valley Spine."""
    W_px, H_px = int(round(px(A4_W))), int(round(px(A4_H)))
    base = Image.open(os.path.join(ASSETS_PROC, "tex_spread_full.png")).convert("RGB").resize((W_px, H_px), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(base)

    # Outer trim border + center horizontal valley fold at Y = 0 (sheet y = 148.5 mm)
    draw.rectangle([1, 1, W_px - 2, H_px - 2], outline=COL_CUT, width=3)
    draw_dashed_line(draw, (px(4), px(HALF_H)), (px(A4_W - 4), px(HALF_H)), COL_VALLEY, width=5, dash_mm=5.0, gap_mm=2.5)
    f_sp = load_font(7.0, bold=True)
    draw.rectangle([px(HALF_W - 34), px(HALF_H - 3.2), px(HALF_W + 34), px(HALF_H + 3.2)], fill=(248, 242, 226), outline=COL_VALLEY, width=2)
    bb = draw.textbbox((0, 0), "CENTER SPINE — VALLEY FOLD", font=f_sp)
    draw.text((px(HALF_W) - (bb[2] - bb[0]) / 2, px(HALF_H) - (bb[3] - bb[1]) / 2 - 2),
              "CENTER SPINE — VALLEY FOLD", fill=COL_VALLEY, font=f_sp)

    # 15 horizontal tier base slots (3 per tier)
    for t in TIERS:
        sy = HALF_H + t.y_pos
        for idx, cx in enumerate(t.base_tab_centers_x, start=1):
            draw_slot_mm(draw, HALF_W + cx, sy, label=f"T{t.id}-{idx}", label_above=(t.page == "back"))

    # 4 horizontal 3-4-5 drive ramp base slots (D_back at Y=+6, D_front at Y=-6)
    for rmp in RAMPS:
        y_s = +DRIVE_B if rmp.page == "back" else -DRIVE_B
        draw_slot_mm(draw, HALF_W + rmp.x_center, HALF_H + y_s, label=rmp.code.replace("D_", "D"),
                     label_above=(rmp.page == "front"))

    out = os.path.join(CUTOUTS_DIR, "sheet_01_base_spread_slots_portrait.png")
    base.save(out, dpi=(DPI, DPI))
    print(f"Generated: {out}")
    return out


def generate_sheet_02_outer_cover_sleeve() -> str:
    """Sheet 2 (Portrait A4 210x297mm): Outer Cover Sleeve (Back Cover top, Front Cover bottom + 4 corner slits)."""
    W_px, H_px = int(round(px(A4_W))), int(round(px(A4_H)))
    half_H_px = H_px // 2
    sheet = Image.new("RGB", (W_px, H_px), (20, 34, 72))

    # Top half (Y < 0): Back Cover rotated 180° so when folded over along horizontal spine it reads right-side up!
    bc = Image.open(os.path.join(ASSETS_PROC, "tex_back_cover.png")).convert("RGB").resize((W_px, half_H_px), Image.Resampling.LANCZOS)
    bc_rot = bc.rotate(180)
    # Bottom half (Y > 0): Front Cover upright!
    fc = Image.open(os.path.join(ASSETS_PROC, "tex_front_cover.png")).convert("RGB").resize((W_px, H_px - half_H_px), Image.Resampling.LANCZOS)

    sheet.paste(bc_rot, (0, 0))
    sheet.paste(fc, (0, half_H_px))
    draw = ImageDraw.Draw(sheet)

    draw.rectangle([1, 1, W_px - 2, H_px - 2], outline=COL_CUT, width=3)
    draw_dashdot_line(draw, (px(4), px(HALF_H)), (px(A4_W - 4), px(HALF_H)), COL_MOUNTAIN, width=5)

    # 4 diagonal glue-free corner pocket slits (captures corners of Sheet 1, concealing all folded T-tab wings!)
    pockets = [
        ((-97.0, -124.0), (-81.0, -140.0)),
        (( 81.0, -140.0), ( 97.0, -124.0)),
        ((-97.0,  124.0), (-81.0,  140.0)),
        (( 81.0,  140.0), ( 97.0,  124.0)),
    ]
    for (x0, y0), (x1, y1) in pockets:
        draw.line([(px(HALF_W + x0), px(HALF_H + y0)), (px(HALF_W + x1), px(HALF_H + y1))], fill=(255, 86, 86), width=6)

    out = os.path.join(CUTOUTS_DIR, "sheet_02_outer_cover_sleeve_portrait.png")
    sheet.save(out, dpi=(DPI, DPI))
    print(f"Generated: {out}")
    return out


def draw_tier_part_on_sheet(sheet: Image.Image, draw: ImageDraw.ImageDraw, tier):
    """Composite one tightly sculpted upright tier cutout + red die-cut lines + locking T-tabs + wall slots."""
    sx0, sy0 = tier.sheet_origin_mm
    w_px = int(round(px(tier.width)))
    h_px = int(round(px(tier.height)))

    art = Image.open(os.path.join(ASSETS_PROC, f"cutout_{tier.code}.png")).convert("RGBA").resize((w_px, h_px), Image.Resampling.LANCZOS)
    sheet.paste(art, (int(round(px(sx0))), int(round(px(sy0)))), art)

    def pt_px(x_local, z_local):
        return (px(sx0 + 0.5 * tier.width + x_local), px(sy0 + tier.height - z_local))

    # Draw outer cut polygon (hugging the sculpted architecture!)
    outer = tier.outer_polygon_xz()
    outer_px = [pt_px(x, z) for (x, z) in outer]
    # Draw bottom base hinge segments interrupted cleanly by locking T-tabs
    for i in range(len(outer_px)):
        draw.line([outer_px[i], outer_px[(i + 1) % len(outer_px)]], fill=COL_CUT, width=3)

    # Draw locking T-tabs protruding below z = 0 (at sheet y = sy0 + tier.height)
    y_base_mm = sy0 + tier.height
    for idx, cx in enumerate(tier.base_tab_centers_x, start=1):
        # Erase red cut line right across the T-tab neck (replaced by blue valley fold!)
        draw.line([(px(sx0 + 0.5 * tier.width + cx - 0.5 * TAB_NECK_W), px(y_base_mm)),
                   (px(sx0 + 0.5 * tier.width + cx + 0.5 * TAB_NECK_W), px(y_base_mm))], fill=COL_TAB_FILL, width=5)
        draw_t_tab_mm(draw, sx0 + 0.5 * tier.width + cx, y_base_mm, direction=+1, label=f"T{tier.id}-{idx}")

    # Draw exact interior cutout archways
    f_cut = load_font(6.0, bold=True)
    for h in tier.holes:
        hpts = [pt_px(x, z) for (x, z) in h.polygon()]
        for i in range(len(hpts)):
            draw.line([hpts[i], hpts[(i + 1) % len(hpts)]], fill=COL_CUT, width=3)
        cx_h, cz_h = 0.5 * (h.x0 + h.x1), 0.5 * (h.z0 + h.z1)
        px_c, py_c = pt_px(cx_h, cz_h)
        bb = draw.textbbox((0, 0), "CUT", font=f_cut)
        draw.text((px_c - (bb[2] - bb[0]) / 2, py_c - (bb[3] - bb[1]) / 2), "CUT", fill=COL_CUT, font=f_cut)

    # Draw precision horizontal roof slots & ramp slots on this wall
    for roof in ROOFS:
        if tier.id in (roof.rear_tier_id, roof.front_tier_id):
            for side_tag, sgn in [("L", -1.0), ("R", +1.0)]:
                cx_mm = sx0 + 0.5 * tier.width + sgn * roof.tab_center_x_abs
                cy_mm = sy0 + tier.height - roof.z_height
                draw_slot_mm(draw, cx_mm, cy_mm, label=f"{roof.code}-{side_tag}", label_above=True)

    for rmp in RAMPS:
        if tier.id == rmp.driven_tier_id:
            cx_mm = sx0 + 0.5 * tier.width + rmp.x_center
            cy_mm = sy0 + tier.height - DRIVE_H
            draw_slot_mm(draw, cx_mm, cy_mm, label=rmp.code.replace("D_", "D"), label_above=True)

    # Part title caption cleanly above part
    f_lbl = load_font(8.0, bold=True)
    draw.text((px(sx0), px(sy0 - 5.2)),
              f"PART T{tier.id} \u2014 {tier.name}  ({tier.width:.0f} \u00d7 {tier.height:.0f} mm)",
              fill=COL_INK, font=f_lbl)


def generate_tier_sheets() -> List[str]:
    outs = []
    sheet_configs = [
        (3, "sheet_03_tiers_1_2_sanctuary_porch.png", "TIERS 1 & 2 \u2014 Inner Sanctuary & Grand Porch"),
        (4, "sheet_04_tiers_3_4_5_altar_gate_steps.png", "TIERS 3, 4 & 5 \u2014 Altar, East Gate & Steps"),
    ]
    W_px, H_px = int(round(px(A4_W))), int(round(px(A4_H)))
    for snum, fname, title in sheet_configs:
        sheet = Image.new("RGB", (W_px, H_px), (255, 255, 255))
        draw = ImageDraw.Draw(sheet)
        draw_header_and_scale_bar(draw, W_px, H_px, snum, title)
        for t in TIERS:
            if t.sheet_num == snum:
                draw_tier_part_on_sheet(sheet, draw, t)
        out = os.path.join(CUTOUTS_DIR, fname)
        sheet.save(out, dpi=(DPI, DPI))
        print(f"Generated: {out}")
        outs.append(out)
    return outs


def generate_sheet_05_roofs_ramps_guide() -> str:
    """Sheet 5 (Portrait A4): 6 Coffered Rectangular Terrace Roofs + 4 Carved Stone 3-4-5 Ramps + Assembly Guide."""
    W_px, H_px = int(round(px(A4_W))), int(round(px(A4_H)))
    sheet = Image.new("RGB", (W_px, H_px), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw_header_and_scale_bar(draw, W_px, H_px, 5,
                              "ROOFS, 3-4-5 STONE RAMPS & ASSEMBLY GUIDE")

    roof_items, ramp_items = get_sheet5_layout()
    f_p = load_font(7.0, bold=True)

    # 1. Six Coffered Rectangular Terrace Roofs (textured from art_v3_terrace_masonry.png — ZERO blank white!)
    for item in roof_items:
        roof = item["roof"]
        x0, y0, w, h = item["x0_mm"], item["y0_mm"], item["w_mm"], item["h_mm"]
        tex = Image.open(os.path.join(ASSETS_PROC, f"tex_roof_{roof.code}.png")).convert("RGB")
        tex_r = tex.resize((int(round(px(w))), int(round(px(h)))), Image.Resampling.LANCZOS)
        sheet.paste(tex_r, (int(round(px(x0))), int(round(px(y0)))))
        # Outer red cut rectangle
        draw.rectangle([px(x0), px(y0), px(x0 + w), px(y0 + h)], outline=COL_CUT, width=3)
        # Locking T-tabs on top (rear tier) and bottom (front tier)
        cx = x0 + 0.5 * w
        draw.line([(px(cx - 0.5 * TAB_NECK_W), px(y0)), (px(cx + 0.5 * TAB_NECK_W), px(y0))], fill=COL_TAB_FILL, width=5)
        draw_t_tab_mm(draw, cx, y0, direction=-1, label=f"T{roof.rear_tier_id}")
        draw.line([(px(cx - 0.5 * TAB_NECK_W), px(y0 + h)), (px(cx + 0.5 * TAB_NECK_W), px(y0 + h))], fill=COL_TAB_FILL, width=5)
        draw_t_tab_mm(draw, cx, y0 + h, direction=+1, label=f"T{roof.front_tier_id}")
        draw.text((px(x0 + w + 3.0), px(y0 + 3.0)), f"{item['id']}", fill=COL_INK, font=f_p)
        draw.text((px(x0 + w + 3.0), px(y0 + 7.5)), f"{w:.0f}\u00d7{h:.0f}mm", fill=COL_GOLD, font=load_font(6.0))
        draw.text((px(x0 + w + 3.0), px(y0 + 11.5)), f"Z={roof.z_height:.1f}mm", fill=COL_INK, font=load_font(6.0))

    # 2. Four Carved Stone 3-4-5 Drive Ramps (16 x 30 mm each)
    ramp_tex = Image.open(os.path.join(ASSETS_PROC, "tex_ramp_drive.png")).convert("RGB")
    for item in ramp_items:
        rmp = item["ramp"]
        x0, y0, w, h = item["x0_mm"], item["y0_mm"], item["w_mm"], item["h_mm"]
        rt = ramp_tex.resize((int(round(px(w))), int(round(px(h)))), Image.Resampling.LANCZOS)
        sheet.paste(rt, (int(round(px(x0))), int(round(px(y0)))))
        draw.rectangle([px(x0), px(y0), px(x0 + w), px(y0 + h)], outline=COL_CUT, width=3)
        cx = x0 + 0.5 * w
        draw.line([(px(cx - 0.5 * TAB_NECK_W), px(y0)), (px(cx + 0.5 * TAB_NECK_W), px(y0))], fill=COL_TAB_FILL, width=5)
        draw_t_tab_mm(draw, cx, y0, direction=-1, label=f"T{rmp.driven_tier_id}")
        draw.line([(px(cx - 0.5 * TAB_NECK_W), px(y0 + h)), (px(cx + 0.5 * TAB_NECK_W), px(y0 + h))], fill=COL_TAB_FILL, width=5)
        draw_t_tab_mm(draw, cx, y0 + h, direction=+1, label="BASE")
        draw.text((px(x0 + w + 2.5), px(y0 + 6.0)), item["id"], fill=COL_INK, font=f_p)
        draw.text((px(x0 + w + 2.5), px(y0 + 11.0)), f"3-4-5 Drive", fill=COL_GOLD, font=load_font(6.0))
        draw.text((px(x0 + w + 2.5), px(y0 + 15.5)), f"16\u00d730 mm", fill=COL_INK, font=load_font(6.0))

    # 3. Clear 6-Step 100% Glue-Free Assembly Guide Box (y = 200..271 mm)
    gx0, gy0, gx1, gy1 = px(12), px(202), px(198), px(271)
    draw.rectangle([gx0, gy0, gx1, gy1], fill=(248, 244, 234), outline=COL_INK, width=3)
    draw.rectangle([gx0 + 6, gy0 + 6, gx1 - 6, gy1 - 6], outline=COL_GOLD, width=2)
    draw.text((gx0 + px(5), gy0 + px(3.5)), "100% GLUE-FREE TAB-AND-SLOT ASSEMBLY GUIDE (ZERO ADHESIVE NEEDED)",
              fill=COL_INK, font=load_font(8.5, bold=True))

    steps = [
        "1. PRINT & SCORE: Print Sheets 1\u20135 on 250\u2013300 gsm cardstock at 100% A4 scale (verify 10 cm bar below). Score all Blue/Green lines.",
        "2. CUT SLOTS & ARCHES: Using a metal ruler + craft knife, cut all 39 straight horizontal slots (dark red) and arch openings cleanly.",
        "3. LOCK 5 UPRIGHT TIERS: Fold each tier's 3 bottom T-tabs 90\u00b0. Curl the 16 mm T-tab wings gently, push through matching Sheet 1 slots,",
        "   and unfold wings flat underneath (T1\u2013T3 on Back page; T4\u2013T5 on Front page). All 5 walls stand completely straight & flat (no V-bend!).",
        "4. LOCK 6 COFFERED ROOFS: Insert R12 (T1\u2194T2), R23 (T2\u2194T3), and R45 (T4\u2194T5) horizontal T-tabs into matching wall slots and unfold wings.",
        "5. LOCK 4 STONE 3-4-5 RAMPS: Lock D_back_L/R (T3 Z=24mm \u2194 Front Y=+6mm) & D_front_L/R (T4 Z=24mm \u2194 Back Y=-6mm). Test smooth 180\u00b0\u21940\u00b0 fold!",
        "6. SLIP INTO OUTER COVER SLEEVE: Mountain-fold Sheet 2, cut its 4 diagonal corner slits, and tuck Sheet 1's four corners neatly inside!",
    ]
    f_st = load_font(6.8)
    for idx, line in enumerate(steps):
        draw.text((gx0 + px(5), gy0 + px(11.5 + idx * 7.6)), line, fill=COL_INK, font=f_st)

    out = os.path.join(CUTOUTS_DIR, "sheet_05_roofs_ramps_and_guide.png")
    sheet.save(out, dpi=(DPI, DPI))
    print(f"Generated: {out}")
    return out


def generate_pdf_and_overview(sheet_paths: List[str]):
    """Combine all 5 exact 1:1 Portrait A4 sheets into a print-ready PDF + 5-panel overview."""
    pdf_path = os.path.join(CUTOUTS_DIR, "Third_Temple_Popup_Card_A4_Print_Kit.pdf")
    c = rl_canvas.Canvas(pdf_path, pagesize=A4)
    pw, ph = A4  # 595.27 x 841.89 pt = exact 210 x 297 mm!
    for sp in sheet_paths:
        c.setPageSize(A4)
        c.drawImage(sp, 0, 0, width=pw, height=ph)
        c.showPage()
    c.save()
    print(f"Generated PDF: {pdf_path}")

    # Overview contact sheet (5 sheets in a clean horizontal gallery with explicit screen-px fonts)
    tw, th = 420, 594
    ov = Image.new("RGB", (tw * 5 + 96, th + 145), (16, 22, 38))
    draw = ImageDraw.Draw(ov)
    f_ov_t = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 34)
    f_ov_s = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf", 22)
    f_ov_l = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    draw.text((24, 18), "THE THIRD TEMPLE  \u00b7  5-Sheet 1:1 Printable A4 Glue-Free Tab-and-Slot Kit (Upright 180\u00b0)",
              fill=(242, 218, 152), font=f_ov_t)
    draw.text((24, 62), f"\u201c{PSALM_LINE_1} {PSALM_LINE_2}\u201d  \u2014  {PSALM_REF}",
              fill=(186, 198, 224), font=f_ov_s)
    labels = ["Sheet 1: Base Spread", "Sheet 2: Cover Sleeve", "Sheet 3: Tiers 1 & 2", "Sheet 4: Tiers 3, 4 & 5", "Sheet 5: Roofs, Ramps & Guide"]
    for idx, sp in enumerate(sheet_paths):
        im = Image.open(sp).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        x0 = 16 + idx * (tw + 16)
        ov.paste(im, (x0, 126))
        draw.rectangle([x0, 126, x0 + tw, 126 + th], outline=(212, 174, 86), width=2)
        draw.text((x0 + 6, 98), labels[idx], fill=(242, 218, 152), font=f_ov_l)
    ov_path = os.path.join(CUTOUTS_DIR, "cutout_kit_overview.png")
    ov.save(ov_path)
    print(f"Generated Overview: {ov_path}")


def main():
    s1 = generate_sheet_01_base_spread()
    s2 = generate_sheet_02_outer_cover_sleeve()
    s3, s4 = generate_tier_sheets()
    s5 = generate_sheet_05_roofs_ramps_guide()
    generate_pdf_and_overview([s1, s2, s3, s4, s5])
    print("ALL 100% GLUE-FREE UPRIGHT 180° A4 CUTOUT CARDS GENERATED!")


if __name__ == "__main__":
    main()
