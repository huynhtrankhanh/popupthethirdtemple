"""Procedural Luxury Bakery Artwork Composer: 3-Tier Birthday Cake & 3D Pop-Up Candle.

Requires ZERO external raw image files — deterministically renders 305-DPI festive artwork
(champagne-ivory celebration spread, royal plum & gold birthday covers, 3-tier berry-buttercream
cake slices, diagonal candy-striped candle shaft, and multi-layered luminous flame) and hands off
to the uniform `popup_engine.mesh_pipeline`!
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


def _draw_frosting_drips(draw: ImageDraw.ImageDraw, x0: int, x1: int, y_top: int, base_h: int,
                         drip_col, hi_col, seed: int = 0):
    """Draw scalloped glossy buttercream/chocolate frosting drips along a cake tier top edge."""
    draw.rectangle([x0, y_top, x1, y_top + int(base_h * 0.55)], fill=drip_col)
    step = max(24, (x1 - x0) // 11)
    idx = 0
    for cx in range(x0 + step // 2, x1 - step // 4, step):
        drop = int(base_h * (0.75 + 0.55 * ((idx * 7 + seed * 3) % 5) / 4.0))
        r = max(10, int(step * 0.34))
        draw.rectangle([cx - r, y_top + 2, cx + r, y_top + drop], fill=drip_col)
        draw.ellipse([cx - r, y_top + drop - r, cx + r, y_top + drop + r], fill=drip_col)
        # Glossy specular highlight on each drip
        draw.ellipse([cx - r // 2, y_top + drop - r // 2, cx, y_top + drop + r // 3], fill=hi_col)
        idx += 1


def _draw_piped_pearls(draw: ImageDraw.ImageDraw, x0: int, x1: int, y_mid: int, r: int, col, outline):
    for cx in range(x0 + r, x1 - r + 1, int(r * 1.9)):
        draw.ellipse([cx - r, y_mid - r, cx + r, y_mid + r], fill=col, outline=outline, width=2)


def _draw_sprinkles(draw: ImageDraw.ImageDraw, x0: int, x1: int, y0: int, y1: int, seed: int = 1):
    palette = [(232, 68, 118), (242, 192, 56), (62, 168, 214), (112, 196, 118), (182, 92, 206)]
    rng = np.random.default_rng(seed)
    n = max(18, ((x1 - x0) * (y1 - y0)) // 4200)
    for i in range(n):
        sx = int(rng.integers(x0 + 16, max(x0 + 17, x1 - 16)))
        sy = int(rng.integers(y0 + 14, max(y0 + 15, y1 - 14)))
        ang = float(rng.uniform(0, math.pi))
        dx, dy = int(round(10 * math.cos(ang))), int(round(10 * math.sin(ang)))
        draw.line([(sx - dx, sy - dy), (sx + dx, sy + dy)], fill=palette[i % len(palette)], width=5)


def _paint_cake_slice(sl: SliceSpec, card: CardDefinition, paths: CardPaths):
    W = int(round(sl.length_mm * PX_PER_MM))
    H = int(round(sl.max_height_mm * PX_PER_MM))
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    mh = sl.max_height_mm
    is_center = (sl.index == 2)

    # --- TIER 1 (Bottom Celebration Tier: z = 0..24 mm, full width s = 0..76 mm) ---
    y_t1_top = _mm_to_y(24.0, mh, H)
    y_plinth = _mm_to_y(3.2, mh, H)
    # Warm strawberry-blush buttercream body
    draw.rectangle([0, y_t1_top, W - 1, H - 1], fill=(248, 210, 218))
    # Horizontal cake-layer cream ribbon & berry jam stripe
    y_mid1 = _mm_to_y(13.5, mh, H)
    draw.rectangle([0, y_mid1 - 16, W - 1, y_mid1 + 16], fill=(255, 246, 234))
    draw.rectangle([0, y_mid1 - 5, W - 1, y_mid1 + 5], fill=(208, 56, 98))
    # Subtle scalloped cream swag garlands
    _draw_sprinkles(draw, 8, W - 8, y_t1_top + 48, y_plinth - 16, seed=10 + sl.index)
    # Glossy rich berry-chocolate frosting drips along top of Tier 1
    _draw_frosting_drips(draw, 0, W - 1, y_t1_top, 52, (118, 44, 72), (168, 86, 114), seed=sl.index)
    # Whipped cream piped pearl border along bottom & top of Tier 1
    _draw_piped_pearls(draw, 4, W - 4, y_plinth - 8, 12, (255, 248, 238), (206, 168, 146))
    # Burnished-gold cake stand plinth (z = 0..3.2 mm)
    draw.rectangle([0, y_plinth, W - 1, H - 1], fill=(224, 182, 86), outline=(132, 92, 32), width=3)
    draw.line([(0, y_plinth + 10), (W - 1, y_plinth + 10)], fill=(250, 224, 144), width=4)

    # --- TIER 2 (Middle Vanilla-Gold Tier: z = 24..42 mm) ---
    s2_0, s2_1 = (11.0, 65.0) if is_center else (12.0, 64.0)
    x2_0, x2_1 = int(round((s2_0 - sl.s_start_mm) * PX_PER_MM)), int(round((s2_1 - sl.s_start_mm) * PX_PER_MM))
    y_t2_top = _mm_to_y(42.0, mh, H)
    draw.rectangle([x2_0, y_t2_top, x2_1, y_t1_top], fill=(254, 238, 206), outline=(188, 146, 86), width=3)
    # Festive plum-berry ribbon band & gold dots across Tier 2
    y_rib2 = _mm_to_y(32.0, mh, H)
    draw.rectangle([x2_0 + 2, y_rib2 - 14, x2_1 - 2, y_rib2 + 14], fill=(166, 46, 98))
    draw.line([(x2_0 + 2, y_rib2 - 14), (x2_1 - 2, y_rib2 - 14)], fill=(236, 194, 92), width=3)
    draw.line([(x2_0 + 2, y_rib2 + 14), (x2_1 - 2, y_rib2 + 14)], fill=(236, 194, 92), width=3)
    for gx in range(x2_0 + 28, x2_1 - 20, 44):
        draw.ellipse([gx - 7, y_rib2 - 7, gx + 7, y_rib2 + 7], fill=(248, 218, 126))
    _draw_frosting_drips(draw, x2_0, x2_1, y_t2_top, 42, (226, 96, 138), (248, 162, 190), seed=20 + sl.index)
    _draw_piped_pearls(draw, x2_0 + 4, x2_1 - 4, y_t1_top - 10, 11, (255, 250, 240), (196, 152, 134))

    # --- TIER 3 + 3D POP-UP BIRTHDAY CANDLE (ONLY on Center Cross-Slices U2 & V2!) ---
    if is_center:
        x3_0, x3_1 = int(round(22.0 * PX_PER_MM)), int(round(54.0 * PX_PER_MM))
        y_t3_top = _mm_to_y(56.0, mh, H)
        # Cream-ivory & royal-gold celebration top tier
        draw.rectangle([x3_0, y_t3_top, x3_1, y_t2_top], fill=(252, 244, 228), outline=(192, 150, 88), width=3)
        _draw_sprinkles(draw, x3_0 + 6, x3_1 - 6, y_t3_top + 36, y_t2_top - 18, seed=99)
        _draw_frosting_drips(draw, x3_0, x3_1, y_t3_top, 36, (238, 186, 78), (254, 228, 146), seed=33)
        _draw_piped_pearls(draw, x3_0 + 4, x3_1 - 4, y_t2_top - 9, 10, (255, 248, 238), (204, 160, 128))
        # Ruby strawberries perched on the shoulders of Tier 3!
        for bx_mm in (26.5, 49.5):
            bx = int(round(bx_mm * PX_PER_MM))
            draw.ellipse([bx - 16, y_t3_top - 10, bx + 16, y_t3_top + 20], fill=(208, 36, 68), outline=(126, 20, 42), width=2)
            draw.polygon([(bx - 12, y_t3_top - 8), (bx + 12, y_t3_top - 8), (bx, y_t3_top + 2)], fill=(58, 146, 72))

        # --- GRAND STRIPED POP-UP BIRTHDAY CANDLE (z = 56..76 mm, width 11 mm centered at s = 38 mm) ---
        xc_0, xc_1 = int(round(32.5 * PX_PER_MM)), int(round(43.5 * PX_PER_MM))
        y_c_top = _mm_to_y(76.0, mh, H)
        draw.rectangle([xc_0, y_c_top, xc_1, y_t3_top + 4], fill=(255, 248, 236), outline=(154, 52, 92), width=3)
        # Diagonal candy stripes (royal magenta + burnished gold) climbing the candle shaft
        stripe_h = 34
        for idx, ys in enumerate(range(y_c_top - 60, y_t3_top + 40, stripe_h)):
            col = (212, 48, 106) if idx % 2 == 0 else (238, 186, 66)
            poly = [(xc_0 + 2, ys), (xc_1 - 2, ys - 26), (xc_1 - 2, ys - 12), (xc_0 + 2, ys + 14)]
            draw.polygon(poly, fill=col)
        # Re-clip candle side shading & base wax collar
        draw.rectangle([xc_0, y_c_top, xc_0 + 10, y_t3_top], fill=(234, 198, 192))
        draw.rectangle([xc_0 - 4, y_t3_top - 14, xc_1 + 4, y_t3_top + 6], fill=(252, 236, 188), outline=(194, 146, 62), width=2)
        draw.rectangle([xc_0, y_c_top, xc_1, y_t3_top], outline=(146, 46, 84), width=3)

        # --- LUMINOUS 3D SCULPTED FLAME (z = 76..90 mm) ---
        cx = int(round(38.0 * PX_PER_MM))
        y_f_top = _mm_to_y(90.0, mh, H)
        y_f_mid = _mm_to_y(82.5, mh, H)
        # Warm outer golden-orange flame aura filling the entire sculpted flame polygon
        draw.polygon([
            (cx - 56, y_c_top + 4), (cx - 60, y_f_mid), (cx - 32, y_f_top + 22), (cx, y_f_top - 4),
            (cx + 32, y_f_top + 22), (cx + 60, y_f_mid), (cx + 56, y_c_top + 4),
        ], fill=(246, 138, 28))
        # Mid bright saffron-gold flame body
        draw.polygon([
            (cx - 34, y_c_top - 4), (cx - 38, y_f_mid + 6), (cx - 18, y_f_top + 38), (cx, y_f_top + 18),
            (cx + 18, y_f_top + 38), (cx + 38, y_f_mid + 6), (cx + 34, y_c_top - 4),
        ], fill=(254, 208, 52))
        # Glowing white-cream inner flame core
        draw.ellipse([cx - 16, y_f_mid - 10, cx + 16, y_c_top - 16], fill=(255, 250, 224))
        # Dark braided wick at base of flame
        draw.rectangle([cx - 3, y_c_top - 22, cx + 3, y_c_top + 4], fill=(56, 36, 28))

    finalize_slice_outputs(sl, np.array(img), paths, paper_thick_mm=card.envelope.paper_thickness_mm, color_boost=1.08, contrast_boost=1.04)


def _prepare_spread_and_covers(card: CardDefinition, paths: CardPaths):
    env = card.envelope
    W = int(round(env.open_w_mm * PX_PER_MM))
    H = int(round(env.open_h_mm * PX_PER_MM))
    half_W = W // 2

    plum = (74, 24, 68)
    rose = (206, 62, 114)
    gold_dark = (156, 114, 42)
    gold_bright = (232, 192, 92)
    cream = (252, 245, 232)
    ink = (64, 34, 48)

    # 1. CHAMPAGNE-CREAM CELEBRATION SPREAD (Landscape A4)
    spread = Image.new("RGB", (W, H), (248, 238, 222))
    draw = ImageDraw.Draw(spread)

    # Soft damask grid & celebratory pastel confetti border pattern
    for x in range(90, W - 90, 96):
        draw.line([(x, 76), (x, H - 76)], fill=(238, 224, 202), width=2)
    for y in range(90, H - 90, 96):
        draw.line([(76, y), (W - 76, y)], fill=(238, 224, 202), width=2)

    # Scalloped golden doily medallion centered around the cake footprint
    dcx, dcy = half_W, int(round((env.half_h_mm + 24.0) * PX_PER_MM))
    for k in range(36):
        ang = 2.0 * math.pi * k / 36.0
        sx = dcx + int(round(520 * math.cos(ang)))
        sy = dcy + int(round(520 * math.sin(ang)))
        draw.ellipse([sx - 48, sy - 48, sx + 48, sy + 48], fill=(254, 248, 236), outline=gold_bright, width=3)
    draw.ellipse([dcx - 500, dcy - 500, dcx + 500, dcy + 500], fill=(254, 249, 238), outline=gold_dark, width=4)
    draw.ellipse([dcx - 465, dcy - 465, dcx + 465, dcy + 465], outline=(232, 204, 146), width=3)

    # Rich plum & gold outer frame
    draw.rectangle([28, 28, W - 29, H - 29], outline=gold_dark, width=6)
    draw.rectangle([42, 42, W - 43, H - 43], outline=plum, width=14)
    draw.rectangle([60, 60, W - 61, H - 61], outline=gold_bright, width=5)
    for cx, cy in [(52, 52), (W - 53, 52), (52, H - 53), (W - 53, H - 53)]:
        draw.ellipse([cx - 28, cy - 28, cx + 28, cy + 28], fill=plum, outline=gold_bright, width=4)
        draw.ellipse([cx - 13, cy - 13, cx + 13, cy + 13], fill=gold_bright)

    # Left Cartouche: Happy Birthday Greeting
    lx0, ly0 = int(round((env.half_w_mm - 138.0) * PX_PER_MM)), int(round((env.half_h_mm - 88.0) * PX_PER_MM))
    lx1, ly1 = int(round((env.half_w_mm - 76.0) * PX_PER_MM)), int(round((env.half_h_mm + 88.0) * PX_PER_MM))
    draw.rectangle([lx0, ly0, lx1, ly1], fill=cream, outline=gold_dark, width=5)
    draw.rectangle([lx0 + 14, ly0 + 14, lx1 - 14, ly1 - 14], outline=plum, width=5)
    draw.rectangle([lx0 + 24, ly0 + 24, lx1 - 24, ly1 - 24], outline=gold_bright, width=2)
    lcx = 0.5 * (lx0 + lx1)
    draw_centered_text(draw, lcx, ly0 + 130, "HAPPY", load_serif_font(66, bold=True), plum)
    draw_centered_text(draw, lcx, ly0 + 216, "BIRTHDAY!", load_serif_font(62, bold=True), rose)
    draw.line([(lcx - 200, ly0 + 320), (lcx + 200, ly0 + 320)], fill=gold_bright, width=4)
    draw_centered_text(draw, lcx, ly0 + 440, "\u201cMake a wish", load_serif_font(52, italic=True), ink)
    draw_centered_text(draw, lcx, ly0 + 522, "and blow out", load_serif_font(52, italic=True), ink)
    draw_centered_text(draw, lcx, ly0 + 604, "the candle!\u201d", load_serif_font(56, bold=True, italic=True), plum)
    draw.line([(lcx - 160, ly0 + 750), (lcx + 160, ly0 + 750)], fill=gold_bright, width=3)
    draw_centered_text(draw, lcx, ly0 + 818, "Wishing you joy, light,", load_serif_font(38, italic=True), ink)
    draw_centered_text(draw, lcx, ly0 + 882, "and sweet celebrations!", load_serif_font(38, italic=True), ink)
    sy = ly0 + 1320
    draw.ellipse([lcx - 120, sy - 120, lcx + 120, sy + 120], fill=(250, 236, 224), outline=plum, width=5)
    draw.ellipse([lcx - 102, sy - 102, lcx + 102, sy + 102], outline=gold_bright, width=3)
    draw_centered_text(draw, lcx, sy - 46, "MAKE A", load_serif_font(34, bold=True), plum)
    draw_centered_text(draw, lcx, sy + 2, "WISH", load_serif_font(42, bold=True), rose)
    draw_centered_text(draw, lcx, ly1 - 150, "180\u00b0 3D Pop-Up Card", load_serif_font(30, bold=True), plum)
    draw_centered_text(draw, lcx, ly1 - 104, "100% Glue-Free Assembly", load_serif_font(26, italic=True), ink)

    # Right Cartouche: Celebration Cake Tiers Legend
    rx0, ry0 = int(round((env.half_w_mm + 76.0) * PX_PER_MM)), int(round((env.half_h_mm - 88.0) * PX_PER_MM))
    rx1, ry1 = int(round((env.half_w_mm + 138.0) * PX_PER_MM)), int(round((env.half_h_mm + 88.0) * PX_PER_MM))
    draw.rectangle([rx0, ry0, rx1, ry1], fill=cream, outline=gold_dark, width=5)
    draw.rectangle([rx0 + 14, ry0 + 14, rx1 - 14, ry1 - 14], outline=plum, width=5)
    draw.rectangle([rx0 + 24, ry0 + 24, rx1 - 24, ry1 - 24], outline=gold_bright, width=2)
    rcx = 0.5 * (rx0 + rx1)
    draw_centered_text(draw, rcx, ry0 + 110, "CELEBRATION", load_serif_font(46, bold=True), plum)
    draw_centered_text(draw, rcx, ry0 + 176, "CAKE & CANDLE", load_serif_font(44, bold=True), rose)
    draw.line([(rcx - 200, ry0 + 258), (rcx + 200, ry0 + 258)], fill=gold_bright, width=4)
    tiers = [
        ("I. BERRY CREAM BASE", "Scalloped Sponge & Plinth"),
        ("II. VANILLA RIBBON TIER", "Rose Icing Drips & Gold"),
        ("III. CROWN CELEBRATION", "Whipped Rosettes & Berries"),
        ("IV. 3D POP-UP CANDLE", "Crossed Striped Shaft & Flame"),
    ]
    for idx, (ht, st) in enumerate(tiers):
        yy = ry0 + 360 + idx * 320
        draw_centered_text(draw, rcx, yy, ht, load_serif_font(32, bold=True), plum)
        draw_centered_text(draw, rcx, yy + 52, st, load_serif_font(26, italic=True), ink)
        if idx < len(tiers) - 1:
            draw.line([(rcx - 110, yy + 165), (rcx + 110, yy + 165)], fill=(224, 198, 174), width=2)
    draw_centered_text(draw, rcx, ry1 - 150, "ISO A4 Open (297 \u00d7 210 mm)", load_serif_font(28, bold=True), plum)
    draw_centered_text(draw, rcx, ry1 - 104, "3-Tier 3D Celebration Cake", load_serif_font(26, italic=True), gold_dark)

    # 2. ROYAL PLUM & BURNISHED-GOLD PORTRAIT A5 COVERS
    cw, ch = half_W, H
    grad = np.zeros((ch, cw, 3), dtype=np.uint8)
    yy = np.linspace(0.0, 1.0, ch)[:, None]
    grad[:, :, 0] = np.clip(58 + 38 * yy, 0, 255).astype(np.uint8)
    grad[:, :, 1] = np.clip(18 + 18 * yy, 0, 255).astype(np.uint8)
    grad[:, :, 2] = np.clip(54 + 34 * yy, 0, 255).astype(np.uint8)

    fc = Image.fromarray(grad.copy())
    fcd = ImageDraw.Draw(fc)
    fcd.rectangle([38, 38, cw - 39, ch - 39], outline=gold_bright, width=8)
    fcd.rectangle([58, 58, cw - 59, ch - 59], outline=(182, 140, 62), width=4)
    fcd.rectangle([76, 76, cw - 77, ch - 77], outline=gold_bright, width=3)
    for cx, cy in [(68, 68), (cw - 69, 68), (68, ch - 69), (cw - 69, ch - 69)]:
        fcd.ellipse([cx - 30, cy - 30, cx + 30, cy + 30], fill=plum, outline=gold_bright, width=5)
        fcd.ellipse([cx - 13, cy - 13, cx + 13, cy + 13], fill=gold_bright)

    # Stylized gold & rose cake + glowing candle emblem on Front Cover
    ecx, ecy = cw // 2, int(ch * 0.48)
    fcd.ellipse([ecx - 340, ecy - 340, ecx + 340, ecy + 340], fill=(92, 32, 82), outline=gold_bright, width=7)
    fcd.ellipse([ecx - 310, ecy - 310, ecx + 310, ecy + 310], outline=(218, 178, 92), width=3)
    # Tier 1, 2, 3 emblem
    fcd.rectangle([ecx - 210, ecy + 90, ecx + 210, ecy + 190], fill=(248, 206, 214), outline=gold_bright, width=5)
    fcd.rectangle([ecx - 150, ecy + 4, ecx + 150, ecy + 90], fill=(254, 238, 206), outline=gold_bright, width=5)
    fcd.rectangle([ecx - 92, ecy - 70, ecx + 92, ecy + 4], fill=(252, 246, 232), outline=gold_bright, width=5)
    # Candle & Flame emblem
    fcd.rectangle([ecx - 26, ecy - 184, ecx + 26, ecy - 70], fill=(224, 62, 114), outline=gold_bright, width=4)
    fcd.polygon([(ecx - 34, ecy - 196), (ecx, ecy - 284), (ecx + 34, ecy - 196), (ecx, ecy - 180)], fill=(254, 198, 52))
    fcd.ellipse([ecx - 14, ecy - 234, ecx + 14, ecy - 192], fill=(255, 250, 224))

    gold_txt, cream_txt = (248, 222, 152), (254, 246, 234)
    draw_centered_text(fcd, cw // 2, 170, "HAPPY", load_serif_font(120, bold=True), gold_txt)
    draw_centered_text(fcd, cw // 2, 305, "BIRTHDAY!", load_serif_font(118, bold=True), cream_txt)
    draw_centered_text(fcd, cw // 2, 470, "3-TIER POP-UP CAKE & CANDLE EDITION", load_serif_font(38), (222, 196, 148))
    fcd.line([(cw // 2 - 360, 548), (cw // 2 + 360, 548)], fill=gold_bright, width=3)
    draw_centered_text(fcd, cw // 2, 1840, "\u201cMake a wish and blow out the candle!\u201d", load_serif_font(52, italic=True), cream_txt)
    draw_centered_text(fcd, cw // 2, 1945, "180\u00b0 3D Pop-Up Celebration Card", load_serif_font(42, bold=True), gold_txt)

    bc = Image.fromarray(grad.copy())
    bcd = ImageDraw.Draw(bc)
    bcd.rectangle([38, 38, cw - 39, ch - 39], outline=gold_bright, width=8)
    bcd.rectangle([58, 58, cw - 59, ch - 59], outline=(182, 140, 62), width=4)
    sx, sy = cw // 2, ch // 2 - 80
    bcd.ellipse([sx - 250, sy - 250, sx + 250, sy + 250], fill=(92, 32, 82), outline=gold_bright, width=6)
    draw_centered_text(bcd, sx, sy - 76, "BIRTHDAY", load_serif_font(56, bold=True), gold_txt)
    draw_centered_text(bcd, sx, sy + 2, "CAKE & CANDLE", load_serif_font(44, bold=True), cream_txt)
    bcd.line([(sx - 150, sy + 82), (sx + 150, sy + 82)], fill=gold_bright, width=3)
    draw_centered_text(bcd, sx, ch - 340, "180\u00b0 3D Pop-Up Card  \u00b7  Glue-Free", load_serif_font(38, bold=True), gold_txt)
    draw_centered_text(bcd, sx, ch - 260, "ISO A4 Open (297\u00d7210 mm)  \u00b7  1:1 Printable Edition", load_serif_font(32, italic=True), (218, 192, 152))

    save_spread_and_cover_outputs(spread, fc, bc, paths, env)


def build_card_assets(card: CardDefinition, paths: CardPaths):
    _prepare_spread_and_covers(card, paths)
    for sl in card.all_slices:
        _paint_cake_slice(sl, card, paths)
