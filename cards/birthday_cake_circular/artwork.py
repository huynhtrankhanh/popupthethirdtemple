"""Procedural Patisserie Artwork Composer: Circular-Base 3-Tier Birthday Cake & 3D Pop-Up Candle.

Renders a distinct Tiffany-Mint, Champagne-Ivory, Dark-Ganache, Raspberry-Rose & Burnished-Gold
celebration palette across all 10 variable-width circular chord slices, concentric circular doily
spread, and emerald-teal & gold portrait covers — zero external raw assets required!
"""

import math
import numpy as np
from PIL import Image, ImageDraw

from popup_engine.mesh_pipeline import (
    PX_PER_MM,
    draw_centered_text,
    finalize_slice_outputs,
    load_serif_font,
    save_spread_and_cover_outputs,
)
from popup_engine.schema import CardDefinition, CardPaths, SliceSpec


def _mm_to_y(z_mm: float, max_h_mm: float, H: int) -> int:
    return int(round((1.0 - z_mm / max_h_mm) * (H - 1)))


def _s_to_x(s_mm: float, sl: SliceSpec, W: int) -> int:
    return int(round(((s_mm - sl.s_start_mm) / sl.length_mm) * (W - 1)))


def _draw_frosting_drips(draw: ImageDraw.ImageDraw, x0: int, x1: int, y_top: int, base_h: int,
                         drip_col, hi_col, seed: int = 0):
    if x1 - x0 < 16:
        return
    draw.rectangle([x0, y_top, x1, y_top + int(base_h * 0.55)], fill=drip_col)
    step = max(22, (x1 - x0) // 11)
    idx = 0
    for cx in range(x0 + step // 2, x1 - step // 4, step):
        drop = int(base_h * (0.72 + 0.52 * ((idx * 7 + seed * 3) % 5) / 4.0))
        r = max(9, int(step * 0.34))
        draw.rectangle([cx - r, y_top + 2, cx + r, y_top + drop], fill=drip_col)
        draw.ellipse([cx - r, y_top + drop - r, cx + r, y_top + drop + r], fill=drip_col)
        draw.ellipse([cx - r // 2, y_top + drop - r // 2, cx, y_top + drop + r // 3], fill=hi_col)
        idx += 1


def _draw_piped_pearls(draw: ImageDraw.ImageDraw, x0: int, x1: int, y_mid: int, r: int, col, outline):
    for cx in range(x0 + r, x1 - r + 1, int(r * 1.9)):
        draw.ellipse([cx - r, y_mid - r, cx + r, y_mid + r], fill=col, outline=outline, width=2)


def _draw_sprinkles(draw: ImageDraw.ImageDraw, x0: int, x1: int, y0: int, y1: int, seed: int = 1):
    if x1 - x0 < 36 or y1 - y0 < 30:
        return
    palette = [(226, 66, 112), (242, 194, 58), (52, 174, 168), (248, 144, 72), (176, 88, 196)]
    rng = np.random.default_rng(seed)
    n = max(14, ((x1 - x0) * (y1 - y0)) // 4200)
    for i in range(n):
        sx = int(rng.integers(x0 + 14, max(x0 + 15, x1 - 14)))
        sy = int(rng.integers(y0 + 12, max(y0 + 13, y1 - 12)))
        ang = float(rng.uniform(0, math.pi))
        dx, dy = int(round(9 * math.cos(ang))), int(round(9 * math.sin(ang)))
        draw.line([(sx - dx, sy - dy), (sx + dx, sy + dy)], fill=palette[i % len(palette)], width=5)


def _paint_circular_cake_slice(sl: SliceSpec, card: CardDefinition, paths: CardPaths):
    W = int(round(sl.length_mm * PX_PER_MM))
    H = int(round(sl.max_height_mm * PX_PER_MM))
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    mh = sl.max_height_mm
    center_mm = 42.0
    delta = abs(sl.grid_pos_mm - center_mm)

    # --- LAYER 1 (Bottom Circular Mint-Pistachio Buttercream Layer: z = 0..26 mm) ---
    y_t1_top = _mm_to_y(26.0, mh, H)
    y_plinth = _mm_to_y(3.4, mh, H)
    draw.rectangle([0, y_t1_top, W - 1, H - 1], fill=(198, 236, 224))
    y_mid1 = _mm_to_y(14.5, mh, H)
    draw.rectangle([0, y_mid1 - 18, W - 1, y_mid1 + 18], fill=(254, 248, 236))
    draw.rectangle([0, y_mid1 - 6, W - 1, y_mid1 + 6], fill=(214, 58, 96))
    _draw_sprinkles(draw, 8, W - 8, y_t1_top + 52, y_plinth - 16, seed=100 + sl.index + (10 if sl.family == "V" else 0))
    _draw_frosting_drips(draw, 0, W - 1, y_t1_top, 56, (74, 42, 34), (132, 86, 72), seed=sl.index)
    _draw_piped_pearls(draw, 4, W - 4, y_plinth - 9, 12, (255, 250, 240), (162, 198, 184))
    # Burnished-gold circular cake stand rim (z = 0..3.4 mm)
    draw.rectangle([0, y_plinth, W - 1, H - 1], fill=(224, 182, 86), outline=(132, 92, 32), width=3)
    draw.line([(0, y_plinth + 10), (W - 1, y_plinth + 10)], fill=(250, 226, 146), width=4)

    # --- LAYER 2 (Upper Circular Champagne-Vanilla & Raspberry-Rose Layer: R2 = 33.0 mm, z = 26..48 mm) ---
    if delta < 33.0 - 0.5:
        hw2 = math.sqrt(33.0 * 33.0 - delta * delta)
        x2_0 = max(0, _s_to_x(center_mm - hw2, sl, W))
        x2_1 = min(W - 1, _s_to_x(center_mm + hw2, sl, W))
        y_t2_top = _mm_to_y(48.0, mh, H)
        draw.rectangle([x2_0, y_t2_top, x2_1, y_t1_top], fill=(254, 244, 218), outline=(188, 148, 86), width=3)
        y_rib2 = _mm_to_y(35.5, mh, H)
        draw.rectangle([x2_0 + 2, y_rib2 - 16, x2_1 - 2, y_rib2 + 16], fill=(28, 122, 116))
        draw.line([(x2_0 + 2, y_rib2 - 16), (x2_1 - 2, y_rib2 - 16)], fill=(238, 198, 96), width=3)
        draw.line([(x2_0 + 2, y_rib2 + 16), (x2_1 - 2, y_rib2 + 16)], fill=(238, 198, 96), width=3)
        for gx in range(x2_0 + 28, x2_1 - 20, 44):
            draw.ellipse([gx - 7, y_rib2 - 7, gx + 7, y_rib2 + 7], fill=(250, 222, 132))
        _draw_sprinkles(draw, x2_0 + 8, x2_1 - 8, y_t2_top + 48, y_rib2 - 20, seed=210 + sl.index)
        _draw_frosting_drips(draw, x2_0, x2_1, y_t2_top, 48, (222, 82, 122), (248, 152, 182), seed=30 + sl.index)
        _draw_piped_pearls(draw, x2_0 + 4, x2_1 - 4, y_t1_top - 10, 11, (255, 250, 240), (192, 158, 128))
        # Ruby strawberries perched symmetrically on Layer 2 shoulders
        if x2_1 - x2_0 > 300:
            for bx in (x2_0 + 68, x2_1 - 68):
                draw.ellipse([bx - 18, y_t2_top - 10, bx + 18, y_t2_top + 22], fill=(208, 36, 68), outline=(126, 20, 42), width=2)
                draw.polygon([(bx - 13, y_t2_top - 8), (bx + 13, y_t2_top - 8), (bx, y_t2_top + 3)], fill=(48, 148, 92))

    # --- MANDATORY 3D POP-UP STRIPED BIRTHDAY CANDLE & FLAME (Center Diameter Slices U3 & V3: z = 48..86 mm!) ---
    if delta < 0.5:
        y_t2_top = _mm_to_y(48.0, mh, H)
        xc_0 = _s_to_x(center_mm - 5.5, sl, W)
        xc_1 = _s_to_x(center_mm + 5.5, sl, W)
        y_c_top = _mm_to_y(72.0, mh, H)
        draw.rectangle([xc_0, y_c_top, xc_1, y_t2_top + 4], fill=(255, 250, 240), outline=(28, 118, 112), width=3)
        for idx, ys in enumerate(range(y_c_top - 60, y_t2_top + 40, 34)):
            col = (28, 148, 138) if idx % 3 == 0 else ((224, 62, 108) if idx % 3 == 1 else (238, 188, 66))
            draw.polygon([(xc_0 + 2, ys), (xc_1 - 2, ys - 26), (xc_1 - 2, ys - 12), (xc_0 + 2, ys + 14)], fill=col)
        draw.rectangle([xc_0, y_c_top, xc_0 + 10, y_t2_top], fill=(214, 232, 228))
        draw.rectangle([xc_0 - 4, y_t2_top - 14, xc_1 + 4, y_t2_top + 6], fill=(252, 236, 188), outline=(194, 146, 62), width=2)
        draw.rectangle([xc_0, y_c_top, xc_1, y_t2_top], outline=(28, 104, 98), width=3)

        cx = _s_to_x(center_mm, sl, W)
        y_f_top = _mm_to_y(86.0, mh, H)
        y_f_mid = _mm_to_y(78.5, mh, H)
        draw.polygon([
            (cx - 56, y_c_top + 4), (cx - 60, y_f_mid), (cx - 32, y_f_top + 22), (cx, y_f_top - 4),
            (cx + 32, y_f_top + 22), (cx + 60, y_f_mid), (cx + 56, y_c_top + 4),
        ], fill=(246, 138, 28))
        draw.polygon([
            (cx - 34, y_c_top - 4), (cx - 38, y_f_mid + 6), (cx - 18, y_f_top + 38), (cx, y_f_top + 18),
            (cx + 18, y_f_top + 38), (cx + 38, y_f_mid + 6), (cx + 34, y_c_top - 4),
        ], fill=(254, 210, 54))
        draw.ellipse([cx - 16, y_f_mid - 10, cx + 16, y_c_top - 16], fill=(255, 250, 224))
        draw.rectangle([cx - 3, y_c_top - 22, cx + 3, y_c_top + 4], fill=(56, 36, 28))

    finalize_slice_outputs(sl, np.array(img), paths, paper_thick_mm=card.envelope.paper_thickness_mm, color_boost=1.08, contrast_boost=1.04)


def _prepare_spread_and_covers(card: CardDefinition, paths: CardPaths):
    env = card.envelope
    W = int(round(env.open_w_mm * PX_PER_MM))
    H = int(round(env.open_h_mm * PX_PER_MM))
    half_W = W // 2

    teal = (22, 92, 92)
    berry = (206, 56, 102)
    gold_dark = (156, 114, 42)
    gold_bright = (232, 192, 92)
    cream = (252, 248, 238)
    ink = (36, 54, 54)

    # 1. CHAMPAGNE-MINT PATISSERIE SPREAD (Landscape A4)
    spread = Image.new("RGB", (W, H), (242, 246, 240))
    draw = ImageDraw.Draw(spread)

    for x in range(90, W - 90, 96):
        draw.line([(x, 76), (x, H - 76)], fill=(226, 236, 230), width=2)
    for y in range(90, H - 90, 96):
        draw.line([(76, y), (W - 76, y)], fill=(226, 236, 230), width=2)

    # Exact Circular Scalloped Golden Cake Platter Doily centered right beneath the circular cake!
    # Cake center in world coords: Y = ORIGIN_Y + 42*sqrt(2) = -36 + 59.4 = +23.4 mm -> sheet y = HALF_H + 23.4 mm!
    dcx = half_W
    dcy = int(round((env.half_h_mm + 23.4) * PX_PER_MM))
    r_doily = int(round(56.0 * PX_PER_MM))  # 56 mm doily framing the 47.5 mm circular cake!
    for k in range(40):
        ang = 2.0 * math.pi * k / 40.0
        sx = dcx + int(round(r_doily * math.cos(ang)))
        sy = dcy + int(round(r_doily * math.sin(ang)))
        draw.ellipse([sx - 46, sy - 46, sx + 46, sy + 46], fill=(254, 250, 240), outline=gold_bright, width=3)
    draw.ellipse([dcx - r_doily + 18, dcy - r_doily + 18, dcx + r_doily - 18, dcy + r_doily - 18],
                 fill=(254, 251, 242), outline=gold_dark, width=5)
    for r_ring_mm, col_r in [(47.5, gold_bright), (33.0, (216, 228, 222))]:
        rr = int(round(r_ring_mm * PX_PER_MM))
        draw.ellipse([dcx - rr, dcy - rr, dcx + rr, dcy + rr], outline=col_r, width=3)

    # Emerald-Teal & Gold Frame
    draw.rectangle([28, 28, W - 29, H - 29], outline=gold_dark, width=6)
    draw.rectangle([42, 42, W - 43, H - 43], outline=teal, width=14)
    draw.rectangle([60, 60, W - 61, H - 61], outline=gold_bright, width=5)
    for cx, cy in [(52, 52), (W - 53, 52), (52, H - 53), (W - 53, H - 53)]:
        draw.ellipse([cx - 28, cy - 28, cx + 28, cy + 28], fill=teal, outline=gold_bright, width=4)
        draw.ellipse([cx - 13, cy - 13, cx + 13, cy + 13], fill=gold_bright)

    # Left Cartouche: Happy Birthday Greeting
    lx0, ly0 = int(round((env.half_w_mm - 138.0) * PX_PER_MM)), int(round((env.half_h_mm - 88.0) * PX_PER_MM))
    lx1, ly1 = int(round((env.half_w_mm - 76.0) * PX_PER_MM)), int(round((env.half_h_mm + 88.0) * PX_PER_MM))
    draw.rectangle([lx0, ly0, lx1, ly1], fill=cream, outline=gold_dark, width=5)
    draw.rectangle([lx0 + 14, ly0 + 14, lx1 - 14, ly1 - 14], outline=teal, width=5)
    draw.rectangle([lx0 + 24, ly0 + 24, lx1 - 24, ly1 - 24], outline=gold_bright, width=2)
    lcx = 0.5 * (lx0 + lx1)
    draw_centered_text(draw, lcx, ly0 + 130, "HAPPY", load_serif_font(66, bold=True), teal)
    draw_centered_text(draw, lcx, ly0 + 216, "BIRTHDAY!", load_serif_font(62, bold=True), berry)
    draw.line([(lcx - 200, ly0 + 320), (lcx + 200, ly0 + 320)], fill=gold_bright, width=4)
    draw_centered_text(draw, lcx, ly0 + 440, "\u201cMake a wish", load_serif_font(52, italic=True), ink)
    draw_centered_text(draw, lcx, ly0 + 522, "and blow out", load_serif_font(52, italic=True), ink)
    draw_centered_text(draw, lcx, ly0 + 604, "the candle!\u201d", load_serif_font(56, bold=True, italic=True), teal)
    draw.line([(lcx - 160, ly0 + 750), (lcx + 160, ly0 + 750)], fill=gold_bright, width=3)
    draw_centered_text(draw, lcx, ly0 + 818, "Celebrate every bright", load_serif_font(38, italic=True), ink)
    draw_centered_text(draw, lcx, ly0 + 882, "circle around the sun!", load_serif_font(38, italic=True), ink)
    sy = ly0 + 1320
    draw.ellipse([lcx - 120, sy - 120, lcx + 120, sy + 120], fill=(236, 246, 242), outline=teal, width=5)
    draw.ellipse([lcx - 102, sy - 102, lcx + 102, sy + 102], outline=gold_bright, width=3)
    draw_centered_text(draw, lcx, sy - 46, "ROUND", load_serif_font(34, bold=True), teal)
    draw_centered_text(draw, lcx, sy + 2, "CAKE", load_serif_font(40, bold=True), berry)
    draw_centered_text(draw, lcx, ly1 - 150, "180\u00b0 Circular Sliceform", load_serif_font(30, bold=True), teal)
    draw_centered_text(draw, lcx, ly1 - 104, "100% Glue-Free Tab & Slot", load_serif_font(26, italic=True), ink)

    # Right Cartouche: Concentric Circular Tiers Guide
    rx0, ry0 = int(round((env.half_w_mm + 76.0) * PX_PER_MM)), int(round((env.half_h_mm - 88.0) * PX_PER_MM))
    rx1, ry1 = int(round((env.half_w_mm + 138.0) * PX_PER_MM)), int(round((env.half_h_mm + 88.0) * PX_PER_MM))
    draw.rectangle([rx0, ry0, rx1, ry1], fill=cream, outline=gold_dark, width=5)
    draw.rectangle([rx0 + 14, ry0 + 14, rx1 - 14, ry1 - 14], outline=teal, width=5)
    draw.rectangle([rx0 + 24, ry0 + 24, rx1 - 24, ry1 - 24], outline=gold_bright, width=2)
    rcx = 0.5 * (rx0 + rx1)
    draw_centered_text(draw, rcx, ry0 + 110, "CIRCULAR", load_serif_font(48, bold=True), teal)
    draw_centered_text(draw, rcx, ry0 + 176, "PATISSERIE CAKE", load_serif_font(42, bold=True), berry)
    draw.line([(rcx - 200, ry0 + 258), (rcx + 200, ry0 + 258)], fill=gold_bright, width=4)
    tiers = [
        ("I. PISTACHIO BASE", "\u00d8 95 mm Round Ganache Layer"),
        ("II. VANILLA VELVET", "\u00d8 66 mm Round Berry Layer"),
        ("III. 3D POP-UP CANDLE", "Centered Crossed Shaft & Flame"),
    ]
    for idx, (ht, st) in enumerate(tiers):
        yy = ry0 + 420 + idx * 400
        draw_centered_text(draw, rcx, yy, ht, load_serif_font(34, bold=True), teal)
        draw_centered_text(draw, rcx, yy + 54, st, load_serif_font(28, italic=True), ink)
        if idx < len(tiers) - 1:
            draw.line([(rcx - 110, yy + 200), (rcx + 110, yy + 200)], fill=(204, 222, 216), width=2)
    draw_centered_text(draw, rcx, ry1 - 150, "ISO A4 Open (297 \u00d7 210 mm)", load_serif_font(28, bold=True), teal)
    draw_centered_text(draw, rcx, ry1 - 104, "5 \u00d7 5 Concentric Circular Grid", load_serif_font(26, italic=True), gold_dark)

    # 2. EMERALD-TEAL & BURNISHED-GOLD PORTRAIT A5 COVERS
    cw, ch = half_W, H
    grad = np.zeros((ch, cw, 3), dtype=np.uint8)
    yy = np.linspace(0.0, 1.0, ch)[:, None]
    grad[:, :, 0] = np.clip(14 + 18 * yy, 0, 255).astype(np.uint8)
    grad[:, :, 1] = np.clip(62 + 44 * yy, 0, 255).astype(np.uint8)
    grad[:, :, 2] = np.clip(66 + 40 * yy, 0, 255).astype(np.uint8)

    fc = Image.fromarray(grad.copy())
    fcd = ImageDraw.Draw(fc)
    fcd.rectangle([38, 38, cw - 39, ch - 39], outline=gold_bright, width=8)
    fcd.rectangle([58, 58, cw - 59, ch - 59], outline=(182, 140, 62), width=4)
    fcd.rectangle([76, 76, cw - 77, ch - 77], outline=gold_bright, width=3)
    for cx, cy in [(68, 68), (cw - 69, 68), (68, ch - 69), (cw - 69, ch - 69)]:
        fcd.ellipse([cx - 30, cy - 30, cx + 30, cy + 30], fill=teal, outline=gold_bright, width=5)
        fcd.ellipse([cx - 13, cy - 13, cx + 13, cy + 13], fill=gold_bright)

    ecx, ecy = cw // 2, int(ch * 0.48)
    fcd.ellipse([ecx - 340, ecy - 340, ecx + 340, ecy + 340], fill=(18, 76, 78), outline=gold_bright, width=7)
    fcd.ellipse([ecx - 310, ecy - 310, ecx + 310, ecy + 310], outline=(218, 178, 92), width=3)
    # Concentric 2-layer circular cake emblem + glowing candle!
    for rx, ry, y_off, col in [(220, 62, 145, (198, 236, 224)), (152, 46, 36, (254, 244, 218))]:
        fcd.rectangle([ecx - rx, ecy + y_off - 82, ecx + rx, ecy + y_off], fill=col, outline=gold_bright, width=4)
        fcd.ellipse([ecx - rx, ecy + y_off - ry, ecx + rx, ecy + y_off + ry], fill=col, outline=gold_bright, width=4)
        fcd.ellipse([ecx - rx, ecy + y_off - 82 - ry, ecx + rx, ecy + y_off - 82 + ry], fill=col, outline=gold_bright, width=4)
    fcd.rectangle([ecx - 26, ecy - 186, ecx + 26, ecy - 46], fill=(224, 62, 108), outline=gold_bright, width=4)
    fcd.polygon([(ecx - 36, ecy - 198), (ecx, ecy - 290), (ecx + 36, ecy - 198), (ecx, ecy - 182)], fill=(254, 204, 54))
    fcd.ellipse([ecx - 15, ecy - 238, ecx + 15, ecy - 192], fill=(255, 250, 224))

    gold_txt, cream_txt = (248, 222, 152), (254, 248, 238)
    draw_centered_text(fcd, cw // 2, 170, "HAPPY", load_serif_font(120, bold=True), gold_txt)
    draw_centered_text(fcd, cw // 2, 305, "BIRTHDAY!", load_serif_font(118, bold=True), cream_txt)
    draw_centered_text(fcd, cw // 2, 470, "CIRCULAR 2-LAYER CAKE & CANDLE EDITION", load_serif_font(38), (212, 226, 218))
    fcd.line([(cw // 2 - 360, 548), (cw // 2 + 360, 548)], fill=gold_bright, width=3)
    draw_centered_text(fcd, cw // 2, 1840, "\u201cCelebrate every bright circle around the sun!\u201d", load_serif_font(48, italic=True), cream_txt)
    draw_centered_text(fcd, cw // 2, 1945, "180\u00b0 Zero-Bend Circular Sliceform", load_serif_font(42, bold=True), gold_txt)

    bc = Image.fromarray(grad.copy())
    bcd = ImageDraw.Draw(bc)
    bcd.rectangle([38, 38, cw - 39, ch - 39], outline=gold_bright, width=8)
    bcd.rectangle([58, 58, cw - 59, ch - 59], outline=(182, 140, 62), width=4)
    sx, sy = cw // 2, ch // 2 - 80
    bcd.ellipse([sx - 250, sy - 250, sx + 250, sy + 250], fill=(18, 76, 78), outline=gold_bright, width=6)
    draw_centered_text(bcd, sx, sy - 76, "CIRCULAR", load_serif_font(54, bold=True), gold_txt)
    draw_centered_text(bcd, sx, sy + 2, "BIRTHDAY CAKE", load_serif_font(44, bold=True), cream_txt)
    bcd.line([(sx - 150, sy + 82), (sx + 150, sy + 82)], fill=gold_bright, width=3)
    draw_centered_text(bcd, sx, ch - 340, "5 \u00d7 5 Circular Sliceform  \u00b7  Glue-Free", load_serif_font(38, bold=True), gold_txt)
    draw_centered_text(bcd, sx, ch - 260, "ISO A4 Open (297\u00d7210 mm)  \u00b7  MuJoCo Verified", load_serif_font(32, italic=True), (206, 224, 218))

    save_spread_and_cover_outputs(spread, fc, bc, paths, env)


def build_card_assets(card: CardDefinition, paths: CardPaths):
    _prepare_spread_and_covers(card, paths)
    for sl in card.all_slices:
        _paint_circular_cake_slice(sl, card, paths)
