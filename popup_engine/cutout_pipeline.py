"""Uniform 1:1 Printable A4 Cutout Kit & Multi-Page PDF Pipeline (Card-Agnostic).

Consumes ONLY the Common Interchange Format (`build/design_manifest.json`) + `build/processed/` textures!
Enforces the clean-cutout rule uniformly across ALL cards:
  - ZERO engineering text labels anywhere on visible cut-out structures (courtyard floor or Temple/building slices)
  - ALL half-slot callouts sit strictly OUTSIDE red cut contours in discarded white waste margins
  - Bayonet L-Hook labels sit only on underside folded hook feet hidden between Sheet 1 and Sheet 2
  - Archway "CUT" labels sit only inside discarded waste arch cutouts
"""

import math
import os
from typing import List
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfgen import canvas as rl_canvas

from popup_engine.schema import CardPaths, load_interchange_manifest, slice_height_from_profile

DPI = 300.0
MM_TO_PX = DPI / 25.4

COL_CUT = (204, 24, 24)
COL_SLOT = (145, 14, 14)
COL_HSLOT = (180, 20, 120)
COL_VALLEY = (22, 82, 188)
COL_MOUNTAIN = (22, 132, 68)
COL_TAB_FILL = (242, 232, 208)
COL_INK = (24, 34, 62)
COL_GOLD = (146, 108, 42)


def _px(mm_val: float) -> float:
    return mm_val * MM_TO_PX


def _load_font(pt: float, bold: bool = False, italic: bool = False):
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


def _draw_dashed_line(draw, p0, p1, color, width=3, dash_mm=3.5, gap_mm=2.2):
    x0, y0 = p0; x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1e-3:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    d_px, g_px = _px(dash_mm), _px(gap_mm)
    cur = 0.0
    while cur < dist:
        nxt = min(dist, cur + d_px)
        draw.line([(x0 + ux * cur, y0 + uy * cur), (x0 + ux * nxt, y0 + uy * nxt)], fill=color, width=width)
        cur += d_px + g_px


def _draw_dashdot_line(draw, p0, p1, color, width=3):
    x0, y0 = p0; x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1e-3:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    pat = [_px(4.5), _px(1.8), _px(1.0), _px(1.8)]
    cur, idx = 0.0, 0
    while cur < dist:
        nxt = min(dist, cur + pat[idx % 4])
        if idx % 2 == 0:
            draw.line([(x0 + ux * cur, y0 + uy * cur), (x0 + ux * nxt, y0 + uy * nxt)], fill=color, width=width)
        cur = nxt; idx += 1


def _draw_oriented_slot_mm(draw, p0_mm, p1_mm, width_mm: float, color=COL_SLOT):
    x0, y0 = p0_mm; x1, y1 = p1_mm
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    if L < 1e-6:
        return
    nx, ny = -dy / L * 0.5 * width_mm, dx / L * 0.5 * width_mm
    poly = [(_px(x0 + nx), _px(y0 + ny)), (_px(x1 + nx), _px(y1 + ny)),
            (_px(x1 - nx), _px(y1 - ny)), (_px(x0 - nx), _px(y0 - ny))]
    draw.polygon(poly, fill=color, outline=COL_CUT)


def _draw_outside_slot_label_mm(draw, mouth_mm, label_mm, label: str, color=COL_HSLOT):
    """Draw a slot callout strictly in the white waste margin OUTSIDE the cut contour."""
    f = _load_font(5.0, bold=True)
    bb = draw.textbbox((0, 0), label, font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    lx, ly = _px(label_mm[0]) - tw / 2, _px(label_mm[1]) - th / 2
    mx, my = mouth_mm
    dx, dy = label_mm[0] - mx, label_mm[1] - my
    dist = math.hypot(dx, dy)
    if dist > 1.8:
        ux, uy = dx / dist, dy / dist
        p_start = (_px(mx + ux * 0.7), _px(my + uy * 0.7))
        p_end = (_px(label_mm[0] - ux * 1.6), _px(label_mm[1] - uy * 1.6))
        _draw_dashed_line(draw, p_start, p_end, color, width=2, dash_mm=1.1, gap_mm=0.9)
    draw.text((lx, ly), label, fill=color, font=f)


def _draw_bayonet_l_hook_mm(draw, x_neck0_mm: float, y_hinge_mm: float, tab: dict, upward: bool = False):
    x0 = x_neck0_mm
    x1 = x0 + float(tab["neck_width_mm"])
    xf = x1 + float(tab["foot_width_mm"])
    is_flat = (tab.get("kind") == "flat_keyed_l_hook")
    d_n = float(tab.get("notch_gap_mm", 1.0 if is_flat else 2.0))
    d_tot = float(tab["depth_mm"])
    sgn = -1.0 if upward else +1.0
    pts = [
        (x0, y_hinge_mm),
        (x0, y_hinge_mm + sgn * d_tot),
        (xf - 1.0, y_hinge_mm + sgn * d_tot),
        (xf, y_hinge_mm + sgn * (d_n + 0.8)),
        (x1, y_hinge_mm + sgn * d_n),
        (x1, y_hinge_mm),
    ]
    pts_px = [(_px(x), _px(y)) for x, y in pts]
    draw.polygon(pts_px, fill=COL_TAB_FILL)
    for i in range(len(pts_px) - 1):
        draw.line([pts_px[i], pts_px[i + 1]], fill=COL_CUT, width=3)
    if not is_flat:
        # Permitted underside fold crease along the notch line (z = -d_n, strictly below Sheet 1 underside)
        _draw_dashed_line(
            draw,
            (_px(x0), _px(y_hinge_mm + sgn * d_n)),
            (_px(x1), _px(y_hinge_mm + sgn * d_n)),
            COL_VALLEY, width=3, dash_mm=1.8, gap_mm=1.1,
        )
    label = tab.get("label", tab["id"])
    f = _load_font(4.8, bold=True)
    bb = draw.textbbox((0, 0), label, font=f)
    cx = x0 + 0.5 * (float(tab["neck_width_mm"]) + 0.5 * float(tab["foot_width_mm"]))
    draw.text((_px(cx) - 0.5 * (bb[2] - bb[0]), _px(y_hinge_mm + sgn * (0.55 * d_tot)) - 0.5 * (bb[3] - bb[1])), label, fill=COL_INK, font=f)


def _draw_header_and_scale_bar(draw, W_px: int, sheet_num: int, total_sheets: int, title: str, subtitle: str, half_slot_w_mm: float = 1.20):
    f_t = _load_font(12.0, bold=True)
    f_s = _load_font(7.2, italic=True)
    f_l = _load_font(6.8, bold=True)
    draw.text((_px(10), _px(7)), title, fill=COL_INK, font=f_t)
    draw.text((_px(10), _px(13.2)), subtitle, fill=COL_GOLD, font=f_s)
    badge = f"Sheet {sheet_num} of {total_sheets}  |  1:1 A4"
    bb = draw.textbbox((0, 0), badge, font=f_l)
    draw.text((W_px - _px(10) - (bb[2] - bb[0]), _px(8)), badge, fill=COL_INK, font=f_l)

    ly = _px(20.5)
    draw.line([(_px(10), ly), (_px(17), ly)], fill=COL_CUT, width=4)
    draw.text((_px(18.5), ly - _px(1.5)), "CUT (Red)", fill=COL_INK, font=f_l)
    draw.rectangle([_px(38), ly - _px(0.6), _px(46), ly + _px(0.6)], fill=COL_HSLOT)
    draw.text((_px(47.5), ly - _px(1.5)), f"HALF-SLOT ({half_slot_w_mm:.1f}mm Slide)", fill=COL_INK, font=f_l)
    draw.rectangle([_px(94), ly - _px(0.6), _px(102), ly + _px(0.6)], fill=COL_SLOT)
    draw.text((_px(103.5), ly - _px(1.5)), "BASE LOCK SLOT", fill=COL_INK, font=f_l)
    _draw_dashed_line(draw, (_px(143), ly), (_px(151), ly), COL_VALLEY, width=3)
    draw.text((_px(152.5), ly - _px(1.5)), "VALLEY FOLD", fill=COL_INK, font=f_l)

    rx0, ry0 = _px(14), _px(279)
    draw.text((rx0, ry0 - _px(4.5)), "PRINT SCALE CHECK: Print A4 at 100% / Actual Size (Do NOT Fit to Page)", fill=COL_CUT, font=f_l)
    for cm in range(10):
        c0, c1 = rx0 + _px(cm * 10), rx0 + _px((cm + 1) * 10)
        draw.rectangle([c0, ry0, c1, ry0 + _px(3.2)], fill=(COL_INK if cm % 2 == 0 else (255, 255, 255)), outline=COL_INK, width=2)
    f_r = _load_font(6.2)
    for cm in range(11):
        draw.text((rx0 + _px(cm * 10) - 6, ry0 + _px(3.8)), f"{cm} cm" if cm == 10 else str(cm), fill=COL_INK, font=f_r)


def _draw_slice_on_sheet(sheet: Image.Image, draw: ImageDraw.ImageDraw, sl: dict, half_slots: List[dict], paths: CardPaths):
    sx0, sy0 = sl["sheet_origin_mm"]
    s_start = float(sl.get("s_start_mm", 0.0))
    corb_ext = float(sl.get("corbel_ext_mm", 0.0))
    length_mm = float(sl["length_mm"])
    s_end = float(sl.get("s_end_mm", s_start + length_mm))
    s_min = s_start - corb_ext
    max_h = float(sl["max_height_mm"])
    full_w = length_mm + corb_ext
    x_paste_mm = sx0 + s_min

    art_path = os.path.join(paths.build_dir, sl["assets"]["cutout_png"])
    art = Image.open(art_path).convert("RGBA").resize((int(round(_px(full_w))), int(round(_px(max_h)))), Image.Resampling.LANCZOS)
    sheet.paste(art, (int(round(_px(x_paste_mm))), int(round(_px(sy0)))), art)

    def pt(s_mm, z_mm):
        return (_px(sx0 + s_mm), _px(sy0 + max_h - z_mm))

    outer_px = [pt(s, z) for (s, z) in sl["outer_polygon_mm"]]
    for i in range(len(outer_px)):
        draw.line([outer_px[i], outer_px[(i + 1) % len(outer_px)]], fill=COL_CUT, width=3)

    y_bot = sy0 + max_h
    has_top_tab = False
    for tab in sl.get("tabs", []):
        s0 = float(tab["edge_p0_mm"][0])
        s1 = float(tab["edge_p1_mm"][0])
        is_top = (tab.get("edge", "bottom") == "top")
        if is_top:
            has_top_tab = True
            draw.line([(_px(sx0 + s0), _px(sy0)), (_px(sx0 + s1), _px(sy0))], fill=COL_TAB_FILL, width=5)
            _draw_bayonet_l_hook_mm(draw, sx0 + s0, sy0, tab, upward=True)
        else:
            draw.line([(_px(sx0 + s0), _px(y_bot)), (_px(sx0 + s1), _px(y_bot))], fill=COL_TAB_FILL, width=5)
            _draw_bayonet_l_hook_mm(draw, sx0 + s0, y_bot, tab, upward=False)

    f_cut = _load_font(5.5, bold=True)
    for hpoly in sl.get("interior_holes_mm", []):
        hpts = [pt(s, z) for (s, z) in hpoly]
        for i in range(len(hpts)):
            draw.line([hpts[i], hpts[(i + 1) % len(hpts)]], fill=COL_CUT, width=3)
        cs = 0.5 * (min(p[0] for p in hpoly) + max(p[0] for p in hpoly))
        cz = 0.5 * (min(p[1] for p in hpoly) + max(p[1] for p in hpoly))
        cpx, cpy = pt(cs, cz)
        bb = draw.textbbox((0, 0), "CUT", font=f_cut)
        draw.text((cpx - 0.5 * (bb[2] - bb[0]), cpy - 0.5 * (bb[3] - bb[1])), "CUT", fill=COL_CUT, font=f_cut)

    top_prof = sl["top_profile_sz_mm"]

    def clear_top_z(s_pos: float) -> float:
        return max(slice_height_from_profile(top_prof, max(s_start, min(s_end, s_pos + dx)))
                   for dx in (-3.6, -2.0, 0.0, 2.0, 3.6))

    for hs in half_slots:
        sw = float(hs["slot_width_mm"])
        if sl["id"] == hs["u_code"]:
            s_pos = float(hs["u_mm"])
            v_lbl = f"V{hs['v_index']}"
            if hs.get("u_cut_dir", "down") == "down":
                p0 = (sx0 + s_pos, sy0 + max_h - float(hs["h_u_mm"]))
                p1 = (sx0 + s_pos, sy0 + max_h - float(hs["z_mid_mm"]))
                _draw_oriented_slot_mm(draw, p0, p1, sw, COL_HSLOT)
                z_lbl = clear_top_z(s_pos) + 2.6
                _draw_outside_slot_label_mm(draw, p0, (sx0 + s_pos, sy0 + max_h - z_lbl), f"\u2193{v_lbl}", COL_HSLOT)
            else:
                z_bot = float(hs["z_bot_u_mm"])
                z_cut = float(hs.get("z_bot_cut_u_mm", z_bot))
                p0 = (sx0 + s_pos, sy0 + max_h - z_cut)
                p1 = (sx0 + s_pos, sy0 + max_h - float(hs["z_mid_mm"]))
                _draw_oriented_slot_mm(draw, p0, p1, sw, COL_HSLOT)
                lbl_pos = (sx0 + s_start - 4.4, sy0 + max_h - (z_bot - 3.6))
                _draw_outside_slot_label_mm(draw, (sx0 + s_pos, sy0 + max_h - z_bot), lbl_pos, f"\u2191{v_lbl}", COL_HSLOT)
        elif sl["id"] == hs["v_code"]:
            s_pos = float(hs["v_mm"])
            u_lbl = f"U{hs['u_index']}"
            if hs.get("v_cut_dir", "up") == "up":
                z_bot = float(hs["z_bot_v_mm"])
                z_cut = float(hs.get("z_bot_cut_v_mm", z_bot))
                p0 = (sx0 + s_pos, sy0 + max_h - z_cut)
                p1 = (sx0 + s_pos, sy0 + max_h - float(hs["z_mid_mm"]))
                _draw_oriented_slot_mm(draw, p0, p1, sw, COL_HSLOT)
                lbl_pos = (sx0 + s_start - 4.4, sy0 + max_h - (z_bot - 3.6)) if z_bot > 0.0 else (sx0 + s_pos, sy0 + max_h + 3.2)
                _draw_outside_slot_label_mm(draw, (sx0 + s_pos, sy0 + max_h - z_bot), lbl_pos, f"\u2191{u_lbl}", COL_HSLOT)
            else:
                p0 = (sx0 + s_pos, sy0 + max_h - float(hs["h_v_mm"]))
                p1 = (sx0 + s_pos, sy0 + max_h - float(hs["z_mid_mm"]))
                _draw_oriented_slot_mm(draw, p0, p1, sw, COL_HSLOT)
                z_lbl = clear_top_z(s_pos) + 2.6
                _draw_outside_slot_label_mm(draw, p0, (sx0 + s_pos, sy0 + max_h - z_lbl), f"\u2193{u_lbl}", COL_HSLOT)

    n_hooks = len(sl.get("tabs", []))
    badge = "  [FLAT — NO TABS]" if n_hooks == 0 else f"  [{n_hooks} Locking Tabs]"
    title_str = f"{sl['short_label']}  ({full_w:.0f} \u00d7 {max_h:.0f} mm){badge}"
    f_title = _load_font(7.0, bold=True)
    bb_t = draw.textbbox((0, 0), title_str, font=f_title)
    tx = min(_px(x_paste_mm), sheet.width - _px(10.0) - (bb_t[2] - bb_t[0]))
    title_y_mm = sy0 - (11.5 if has_top_tab else 7.8)
    draw.text((max(_px(10.0), tx), _px(title_y_mm)), title_str, fill=COL_INK, font=f_title)


def _draw_bayonet_l_hook_side_mm(draw, x_hinge_mm: float, y_center_mm: float, tab: dict, leftward: bool = False):
    """Draw a horizontal-extending locking tab or radial twist-lock ear on the left/right rim of a circular disc."""
    neck = float(tab["neck_width_mm"])
    foot = float(tab["foot_width_mm"])
    tkind = tab.get("kind", "flat_keyed_l_hook")
    d_tot = float(tab["depth_mm"])
    sgn = -1.0 if leftward else +1.0
    y0 = y_center_mm - 0.5 * neck
    y1 = y_center_mm + 0.5 * neck
    if tkind == "bayonet_twist_ear":
        pts = [
            (x_hinge_mm, y0),
            (x_hinge_mm + sgn * d_tot, y0),
            (x_hinge_mm + sgn * d_tot, y1),
            (x_hinge_mm, y1),
        ]
        pts_px = [(_px(x), _px(y)) for x, y in pts]
        draw.polygon(pts_px, fill=COL_TAB_FILL)
        for i in range(len(pts_px) - 1):
            draw.line([pts_px[i], pts_px[i + 1]], fill=COL_CUT, width=3)
        label = tab.get("label", tab["id"])
        f = _load_font(4.0, bold=True)
        bb = draw.textbbox((0, 0), label, font=f)
        cx = x_hinge_mm + sgn * (0.50 * d_tot)
        draw.text((_px(cx) - 0.5 * (bb[2] - bb[0]), _px(y_center_mm) - 0.5 * (bb[3] - bb[1])), label, fill=COL_INK, font=f)
        return
    is_flat = (tkind == "flat_keyed_l_hook")
    d_n = float(tab.get("notch_gap_mm", 1.0 if is_flat else 2.0))
    # Foot extends UPWARD (-py = +Y_world) so Sheet 1's printed tabs match Sheet 2's printed border slots 1:1!
    yf = y0 - foot
    pts = [
        (x_hinge_mm, y1),
        (x_hinge_mm + sgn * d_tot, y1),
        (x_hinge_mm + sgn * d_tot, yf + 1.0),
        (x_hinge_mm + sgn * (d_n + 0.8), yf),
        (x_hinge_mm + sgn * d_n, y0),
        (x_hinge_mm, y0),
    ]
    pts_px = [(_px(x), _px(y)) for x, y in pts]
    draw.polygon(pts_px, fill=COL_TAB_FILL)
    for i in range(len(pts_px) - 1):
        draw.line([pts_px[i], pts_px[i + 1]], fill=COL_CUT, width=3)
    if not is_flat:
        _draw_dashed_line(
            draw,
            (_px(x_hinge_mm + sgn * d_n), _px(y0)),
            (_px(x_hinge_mm + sgn * d_n), _px(y1)),
            COL_VALLEY, width=3, dash_mm=1.8, gap_mm=1.1,
        )
    label = tab.get("label", tab["id"])
    f = _load_font(4.4, bold=True)
    bb = draw.textbbox((0, 0), label, font=f)
    cy = y1 - 0.5 * (neck + 0.45 * foot)
    cx = x_hinge_mm + sgn * (0.52 * d_tot)
    draw.text((_px(cx) - 0.5 * (bb[2] - bb[0]), _px(cy) - 0.5 * (bb[3] - bb[1])), label, fill=COL_INK, font=f)


def _draw_circular_disc_on_sheet(sheet: Image.Image, draw: ImageDraw.ImageDraw, disc: dict, paths: CardPaths):
    """Draw a true circular cake top disc with center crease, precision slots, and outward rim locking tabs."""
    cx, cy = disc["sheet_center_mm"]
    R = float(disc["radius_mm"])
    d_px = int(round(_px(2.0 * R)))
    art_path = os.path.join(paths.build_dir, disc["assets"]["cutout_png"])
    art = Image.open(art_path).convert("RGBA").resize((d_px, d_px), Image.Resampling.LANCZOS)
    sheet.paste(art, (int(round(_px(cx - R))), int(round(_px(cy - R)))), art)

    # Outer red circular cut line
    pts_px = [(_px(cx + x), _px(cy - y)) for (x, y) in disc["outer_polygon_mm"]]
    for i in range(len(pts_px)):
        draw.line([pts_px[i], pts_px[(i + 1) % len(pts_px)]], fill=COL_CUT, width=3)

    # Outward rim locking tabs (left & right edges of disc -> horizontal slots in enclosing cylinder drum!)
    for tab in disc.get("tabs", []):
        edge = tab.get("edge", "right")
        x_h = cx + float(tab["edge_p0_mm"][0])
        y_mid = cy - 0.5 * (float(tab["edge_p0_mm"][1]) + float(tab["edge_p1_mm"][1]))
        neck = float(tab["neck_width_mm"])
        draw.line([(_px(x_h), _px(y_mid - 0.5 * neck)), (_px(x_h), _px(y_mid + 0.5 * neck))], fill=COL_TAB_FILL, width=5)
        _draw_bayonet_l_hook_side_mm(draw, x_h, y_mid, tab, leftward=(edge == "left"))

    # Center crease (X = 0: blue dashed valley OR green dash-dot mountain!)
    for fl in disc.get("fold_lines", []):
        p0 = (_px(cx + fl["p0_mm"][0]), _px(cy - fl["p0_mm"][1]))
        p1 = (_px(cx + fl["p1_mm"][0]), _px(cy - fl["p1_mm"][1]))
        if fl.get("kind") == "mountain":
            _draw_dashdot_line(draw, p0, p1, COL_MOUNTAIN, width=4)
        else:
            _draw_dashed_line(draw, p0, p1, COL_VALLEY, width=4, dash_mm=3.5, gap_mm=2.0)

    # Precision vertical locking slots (ZERO text inside visible frosted disc!)
    for slt in disc.get("slots", []):
        p0 = (cx + slt["p0_mm"][0], cy - slt["p0_mm"][1])
        p1 = (cx + slt["p1_mm"][0], cy - slt["p1_mm"][1])
        _draw_oriented_slot_mm(draw, p0, p1, float(slt["width_mm"]), COL_SLOT)

    n_tabs = len(disc.get("tabs", []))
    tab_txt = f"  |  {n_tabs} Rim Tabs" if n_tabs else ""
    title_str = f"{disc['short_label']}  (\u00d8 {2.0*R:.0f} mm True Circle  |  {len(disc.get('slots', []))} Slots{tab_txt})"
    f_title = _load_font(7.0, bold=True)
    bb_t = draw.textbbox((0, 0), title_str, font=f_title)
    tx = max(_px(10.0), min(_px(cx) - 0.5 * (bb_t[2] - bb_t[0]), sheet.width - _px(10.0) - (bb_t[2] - bb_t[0])))
    draw.text((tx, _px(cy - R - 7.5)), title_str, fill=COL_INK, font=f_title)


def _draw_cylinder_band_on_sheet(sheet: Image.Image, draw: ImageDraw.ImageDraw, band: dict, slit_locks: List[dict], paths: CardPaths):
    """Draw a flat curved cylinder drum band, stabilizer pillar, or sculpted flame topper with zero text inside cut contours."""
    sx0, sy0 = band["sheet_origin_mm"]
    L = float(band["length_mm"])
    H = float(band["max_height_mm"])
    art_path = os.path.join(paths.build_dir, band["assets"]["cutout_png"])
    art = Image.open(art_path).convert("RGBA").resize((int(round(_px(L))), int(round(_px(H)))), Image.Resampling.LANCZOS)
    sheet.paste(art, (int(round(_px(sx0))), int(round(_px(sy0)))), art)

    def pt(s_mm, z_mm):
        return (_px(sx0 + s_mm), _px(sy0 + H - z_mm))

    outer_px = [pt(s, z) for (s, z) in band["outer_polygon_mm"]]
    for i in range(len(outer_px)):
        draw.line([outer_px[i], outer_px[(i + 1) % len(outer_px)]], fill=COL_CUT, width=3)

    # Open-top L-shaped twist-lock chutes & horizontal rim channels receiving circular disc ears (ZERO text inside artwork!)
    for slt in band.get("slots", []):
        p0 = (sx0 + float(slt["p0_mm"][0]), sy0 + H - float(slt["p0_mm"][1]))
        p1 = (sx0 + float(slt["p1_mm"][0]), sy0 + H - float(slt["p1_mm"][1]))
        _draw_oriented_slot_mm(draw, p0, p1, float(slt["width_mm"]), COL_SLOT)
        if slt.get("kind") == "open_top_bayonet_chute":
            sc = float(slt["s_chute_mm"])
            cw = float(slt["chute_width_mm"])
            z_ch = float(slt["p0_mm"][1])
            # Draw white cutout notch from top rim down to horizontal channel with crisp red cut outline!
            x_c0, x_c1 = _px(sx0 + sc - 0.5 * cw), _px(sx0 + sc + 0.5 * cw)
            y_c0, y_c1 = _px(sy0), _px(sy0 + H - z_ch + 0.5 * float(slt["width_mm"]))
            draw.rectangle([x_c0, y_c0 - 2, x_c1, y_c1], fill=(255, 255, 255))
            draw.line([(x_c0, y_c0), (x_c0, y_c1)], fill=COL_CUT, width=3)
            draw.line([(x_c1, y_c0), (x_c1, y_c1)], fill=COL_CUT, width=3)
            draw.line([(x_c0, y_c1), (x_c1, y_c1)], fill=COL_CUT, width=3)
            _draw_outside_slot_label_mm(draw, (sx0 + sc, sy0), (sx0 + sc, sy0 - 3.2), f"\u2193{slt.get('label', 'D')}", COL_SLOT)

    has_top_tab = False
    for tab in band.get("tabs", []):
        s0 = float(tab["edge_p0_mm"][0])
        s1 = float(tab["edge_p1_mm"][0])
        if tab.get("edge", "bottom") == "top":
            has_top_tab = True
            draw.line([(_px(sx0 + s0), _px(sy0)), (_px(sx0 + s1), _px(sy0))], fill=COL_TAB_FILL, width=5)
            _draw_bayonet_l_hook_mm(draw, sx0 + s0, sy0, tab, upward=True)
        else:
            draw.line([(_px(sx0 + s0), _px(sy0 + H)), (_px(sx0 + s1), _px(sy0 + H))], fill=COL_TAB_FILL, width=5)
            _draw_bayonet_l_hook_mm(draw, sx0 + s0, sy0 + H, tab, upward=False)

    # Vertical drum slit-locks (callouts strictly OUTSIDE cut contours!)
    for slk in slit_locks:
        sw = float(slk["slot_width_mm"])
        s_pos = float(slk["s_mm"])
        z_mid = float(slk["z_mid_mm"])
        if band["id"] == slk["l_code"]:
            p0 = (sx0 + s_pos, sy0)
            p1 = (sx0 + s_pos, sy0 + H - z_mid)
            _draw_oriented_slot_mm(draw, p0, p1, sw, COL_HSLOT)
            _draw_outside_slot_label_mm(draw, p0, (sx0 + s_pos, sy0 - 3.2), f"\u2193C{slk['layer_index']}R", COL_HSLOT)
        elif band["id"] == slk["r_code"]:
            p0 = (sx0 + s_pos, sy0 + H)
            p1 = (sx0 + s_pos, sy0 + H - z_mid)
            _draw_oriented_slot_mm(draw, p0, p1, sw, COL_HSLOT)
            _draw_outside_slot_label_mm(draw, p0, (sx0 + s_pos, sy0 + H + 3.4), f"\u2191C{slk['layer_index']}L", COL_HSLOT)

    # Flame stem vertical locking slit + zero-bend horizontal capture notches at D1 & D2!
    if band.get("part_kind") == "flame_topper":
        s_mid = 0.5 * L
        # Upper slit sits cleanly below the flame base (inside C3's candle cavity)
        z_slit_bot = max(0.0, H - 28.0)
        p0 = (sx0 + s_mid, sy0 + H - z_slit_bot)
        p1 = (sx0 + s_mid, sy0 + H - (z_slit_bot + 8.5))
        _draw_oriented_slot_mm(draw, p0, p1, 1.00, COL_HSLOT)
        _draw_outside_slot_label_mm(draw, p0, (sx0 + L + 4.0, sy0 + H - (z_slit_bot + 4.2)), "\u2191C3", COL_HSLOT)
        for nt in band.get("core_notches_mm", []):
            zn = float(nt["z_mm"])
            pn0 = (sx0 + float(nt["s_outer_mm"]), sy0 + H - zn)
            pn1 = (sx0 + float(nt["s_inner_mm"]), sy0 + H - zn)
            _draw_oriented_slot_mm(draw, pn0, pn1, float(nt["notch_h_mm"]), COL_HSLOT)
            _draw_outside_slot_label_mm(draw, pn0, (sx0 + L + 4.2, sy0 + H - zn), nt.get("label", "LOCK"), COL_HSLOT)

    title_str = f"{band['short_label']} ({L:.0f}\u00d7{H:.0f}mm)"
    f_title = _load_font(6.2 if L < 35.0 else 7.0, bold=True)
    bb_t = draw.textbbox((0, 0), title_str, font=f_title)
    tx = max(_px(10.0), min(_px(sx0), sheet.width - _px(10.0) - (bb_t[2] - bb_t[0])))
    title_y_mm = sy0 - (10.5 if has_top_tab else 6.8)
    draw.text((tx, _px(title_y_mm)), title_str, fill=COL_INK, font=f_title)


def run_cutout_pipeline(paths: CardPaths) -> List[str]:
    """Generate all 1:1 printable A4 sheets, multi-page PDF, and overview strictly from `design_manifest.json`."""
    paths.ensure_dirs()
    manifest = load_interchange_manifest(paths.manifest_path)
    env = manifest["envelope"]
    rp = manifest["render_profile"]

    # IP hygiene guard: ensure internal simulation & engineering terminology never leaks onto printable cutout artifacts
    forbidden_terms = (
        "mujoco", "sliceform", "deformable", "flexcomp", "elastic",
        "zero-bend", "bayonet", "egg-crate", "corbel", "orthogonal",
    )
    printable_texts = [
        rp.get("banner_title", ""),
        rp.get("banner_subtitle", ""),
        rp.get("cutout_subtitle", ""),
        *[sm.get("title", "") for sm in manifest.get("sheets", [])],
        *[sm.get("short_overview_label", "") for sm in manifest.get("sheets", [])],
        *[p.get("short_label", "") for p in manifest.get("parts", [])],
        *[txt for pair in manifest.get("assembly_guide_steps", []) for txt in pair],
    ]
    for txt in printable_texts:
        low = str(txt).lower()
        for term in forbidden_terms:
            if term in low:
                raise ValueError(f"Cutout IP hygiene violation: forbidden term '{term}' found in printable text: {txt!r}")
    open_w, open_h = float(env["open_w_mm"]), float(env["open_h_mm"])
    half_w, half_h = 0.5 * open_w, 0.5 * open_h
    pw, ph = float(env["sheet_portrait_w_mm"]), float(env["sheet_portrait_h_mm"])

    part_map = {p["id"]: p for p in manifest["parts"]}
    s1_part = part_map["sheet1_base_spread"]
    s2_part = part_map["sheet2_outer_cover"]
    slice_parts = [p for p in manifest["parts"] if not p.get("is_base_sheet")]
    half_slots = manifest["kinematics"].get("half_slot_intersections", [])
    slit_locks = manifest["kinematics"].get("slit_lock_joints", [])
    mech_type = manifest["kinematics"].get("mechanism_type", "diagonal_sliceform_45")

    # Sheet 1: Clean Base Spread (274 x 200 mm) with precision base slots & 4 perimeter fold-down lock tabs!
    W_px, H_px = int(round(_px(open_w))), int(round(_px(open_h)))
    base = Image.new("RGB", (W_px, H_px), (255, 255, 255))
    s1_poly = s1_part["outer_polygon_mm"]
    s1_x0 = min(p[0] for p in s1_poly)
    s1_x1 = max(p[0] for p in s1_poly)
    s1_y0 = min(p[1] for p in s1_poly)
    s1_y1 = max(p[1] for p in s1_poly)
    sw1_px = int(round(_px(s1_x1 - s1_x0)))
    sh1_px = int(round(_px(s1_y1 - s1_y0)))
    ox1_px = int(round(_px(half_w + s1_x0)))
    oy1_px = int(round(_px(half_h - s1_y1)))
    spread_art = Image.open(os.path.join(paths.build_dir, s1_part["assets"]["spread_full_png"])).convert("RGB").resize((sw1_px, sh1_px), Image.Resampling.LANCZOS)
    base.paste(spread_art, (ox1_px, oy1_px))
    d1 = ImageDraw.Draw(base)
    d1.rectangle([ox1_px, oy1_px, ox1_px + sw1_px, oy1_px + sh1_px], outline=COL_CUT, width=3)
    _draw_dashed_line(d1, (_px(half_w), _px(half_h - s1_y1 + 4)), (_px(half_w), _px(half_h - s1_y0 - 4)), COL_VALLEY, width=4, dash_mm=5.0, gap_mm=2.5)
    for tab in s1_part.get("tabs", []):
        edge = tab.get("edge", "right")
        x_h = half_w + float(tab["edge_p0_mm"][0])
        y_mid = half_h - 0.5 * (float(tab["edge_p0_mm"][1]) + float(tab["edge_p1_mm"][1]))
        neck = float(tab["neck_width_mm"])
        # Open cut boundary at tab edge & draw dual-crease perimeter L-hook!
        d1.line([(_px(x_h), _px(y_mid - 0.5 * neck)), (_px(x_h), _px(y_mid + 0.5 * neck))], fill=COL_TAB_FILL, width=5)
        _draw_bayonet_l_hook_side_mm(d1, x_h, y_mid, tab, leftward=(edge == "left"))
        if tab.get("fold_line_edge_local_mm"):
            _draw_dashed_line(d1, (_px(x_h), _px(y_mid - 0.5 * neck)), (_px(x_h), _px(y_mid + 0.5 * neck)), COL_VALLEY, width=3, dash_mm=1.8, gap_mm=1.1)
    for slt in s1_part["slots"]:
        p0 = (half_w - slt["p0_mm"][0], half_h + slt["p0_mm"][1])
        p1 = (half_w - slt["p1_mm"][0], half_h + slt["p1_mm"][1])
        _draw_oriented_slot_mm(d1, p0, p1, float(slt["width_mm"]), COL_SLOT)
    s1_path = os.path.join(paths.cutouts_dir, "sheet_01_base_spread_slots_landscape.png")
    base.save(s1_path, dpi=(DPI, DPI))

    # Sheet 2: Outer Cover Sleeve with 4 precision border lock slots receiving Sheet 1's 4 perimeter L-hooks
    half_W_px = W_px // 2
    s2_img = Image.new("RGB", (W_px, H_px), (20, 34, 72))
    bc = Image.open(os.path.join(paths.build_dir, s2_part["assets"]["back_cover_png"])).convert("RGB").resize((half_W_px, H_px), Image.Resampling.LANCZOS)
    fc = Image.open(os.path.join(paths.build_dir, s2_part["assets"]["front_cover_png"])).convert("RGB").resize((W_px - half_W_px, H_px), Image.Resampling.LANCZOS)
    s2_img.paste(bc, (0, 0))
    s2_img.paste(fc, (half_W_px, 0))
    d2 = ImageDraw.Draw(s2_img)
    d2.rectangle([1, 1, W_px - 2, H_px - 2], outline=COL_CUT, width=3)
    _draw_dashdot_line(d2, (_px(half_w), _px(4)), (_px(half_w), _px(open_h - 4)), COL_MOUNTAIN, width=5)
    for slt in s2_part["slots"]:
        p0 = (half_w + float(slt["p0_mm"][0]), half_h - float(slt["p0_mm"][1]))
        p1 = (half_w + float(slt["p1_mm"][0]), half_h - float(slt["p1_mm"][1]))
        _draw_oriented_slot_mm(d2, p0, p1, float(slt["width_mm"]), COL_SLOT)
    s2_path = os.path.join(paths.cutouts_dir, "sheet_02_outer_cover_sleeve_landscape.png")
    s2_img.save(s2_path, dpi=(DPI, DPI))

    # Sheets 3..N: Dynamic Portrait Slice Sheets
    sheet_metas = manifest["sheets"]
    total_sheets = 2 + len(sheet_metas)
    PW_px, PH_px = int(round(_px(pw))), int(round(_px(ph)))
    sheet_paths = [s1_path, s2_path]
    ov_labels = ["Sheet 1: Base Spread", "Sheet 2: Cover Sleeve"]

    for sm in sheet_metas:
        snum = int(sm["sheet_num"])
        sheet = Image.new("RGB", (PW_px, PH_px), (255, 255, 255))
        draw = ImageDraw.Draw(sheet)
        _draw_header_and_scale_bar(draw, PW_px, snum, total_sheets, sm["title"], rp["cutout_subtitle"],
                                   half_slot_w_mm=float(manifest["joinery"]["half_slot_w_mm"]))
        for sl in slice_parts:
            if int(sl["sheet_num"]) == snum:
                pkind = sl.get("part_kind", "slice")
                if pkind == "circular_disc":
                    _draw_circular_disc_on_sheet(sheet, draw, sl, paths)
                elif pkind in ("cylinder_band", "stabilizer_pillar", "flame_topper"):
                    _draw_cylinder_band_on_sheet(sheet, draw, sl, slit_locks, paths)
                else:
                    _draw_slice_on_sheet(sheet, draw, sl, half_slots, paths)

        if sm.get("include_assembly_guide") and manifest.get("assembly_guide_steps"):
            gy0_mm = float(sm.get("guide_box_y0_mm", 124.0))
            gx0, gy0, gx1, gy1 = _px(14), _px(gy0_mm), _px(196), _px(266)
            draw.rectangle([gx0, gy0, gx1, gy1], fill=(248, 244, 234), outline=COL_INK, width=3)
            draw.rectangle([gx0 + 6, gy0 + 6, gx1 - 6, gy1 - 6], outline=COL_GOLD, width=2)
            guide_hdr = (
                "3-STEP ROUND POP-UP ASSEMBLY GUIDE (100% GLUE-FREE)"
                if mech_type == "deformable_cylinders_180"
                else "4-STEP POP-UP CARD ASSEMBLY GUIDE (100% GLUE-FREE)"
            )
            draw.text((gx0 + _px(6), gy0 + _px(5)), guide_hdr,
                      fill=COL_INK, font=_load_font(8.4, bold=True))
            y_cur = gy0 + _px(14)
            for hdr, body in manifest["assembly_guide_steps"]:
                if hdr:
                    y_cur += _px(3.2)
                    draw.text((gx0 + _px(6), y_cur), hdr, fill=(30, 56, 122), font=_load_font(7.3, bold=True))
                    y_cur += _px(5.0)
                draw.text((gx0 + _px(8), y_cur), body, fill=COL_INK, font=_load_font(6.6))
                y_cur += _px(5.0)

        out_p = os.path.join(paths.cutouts_dir, sm["filename"])
        sheet.save(out_p, dpi=(DPI, DPI))
        sheet_paths.append(out_p)
        ov_labels.append(sm["short_overview_label"])

    # Multi-page 1:1 A4 PDF
    pdf_path = os.path.join(paths.cutouts_dir, rp["pdf_filename"])
    c = rl_canvas.Canvas(pdf_path, pagesize=landscape(A4))
    for idx, sp in enumerate(sheet_paths):
        psize = landscape(A4) if idx < 2 else A4
        c.setPageSize(psize)
        c.drawImage(sp, 0, 0, width=psize[0], height=psize[1])
        c.showPage()
    c.save()

    # Kit Overview Banner
    h_box = 520
    thumbs = []
    for sp in sheet_paths:
        im = Image.open(sp).convert("RGB")
        thumbs.append(im.resize((int(round(im.size[0] * (h_box / im.size[1]))), h_box), Image.Resampling.LANCZOS))
    total_w = sum(t.size[0] for t in thumbs) + 16 * (len(thumbs) + 1)
    ov = Image.new("RGB", (total_w, h_box + 145), (16, 22, 38))
    od = ImageDraw.Draw(ov)
    f_t = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 34)
    f_s = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf", 22)
    f_l = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    od.text((24, 18), rp["banner_title"], fill=(242, 218, 152), font=f_t)
    od.text((24, 62), rp["banner_subtitle"], fill=(186, 198, 224), font=f_s)
    x_cur = 16
    for idx, t_im in enumerate(thumbs):
        ov.paste(t_im, (x_cur, 126))
        od.rectangle([x_cur, 126, x_cur + t_im.size[0], 126 + h_box], outline=(212, 174, 86), width=2)
        od.text((x_cur + 6, 98), ov_labels[idx], fill=(242, 218, 152), font=f_l)
        x_cur += t_im.size[0] + 16
    ov.save(os.path.join(paths.cutouts_dir, "cutout_kit_overview.png"))
    print(f"  [{manifest['card_id']}] Generated {len(sheet_paths)} 1:1 A4 sheets + {rp['pdf_filename']} + overview.")
    return sheet_paths
