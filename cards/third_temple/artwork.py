"""Card-Specific Artwork Composer: The Third Temple (using uniform `popup_engine.mesh_pipeline`)."""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

from popup_engine.mesh_pipeline import (
    PX_PER_MM,
    draw_centered_text,
    finalize_slice_outputs,
    load_serif_font,
    save_spread_and_cover_outputs,
)
from popup_engine.schema import CardDefinition, CardPaths, SliceSpec


def _prepare_u_slice(sl: SliceSpec, card: CardDefinition, paths: CardPaths):
    W = int(round(sl.length_mm * PX_PER_MM))
    H = int(round(sl.max_height_mm * PX_PER_MM))

    raw = Image.open(os.path.join(paths.raw_assets_dir, sl.art_file)).convert("RGB")
    arr = np.array(raw)
    fg = (arr < 242).any(axis=2)
    ys, xs = np.where(fg)
    crop = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    plinth_px = int(round(sl.plinth_add_mm * PX_PER_MM))
    art_H_px = H - plinth_px
    art_resized = np.array(Image.fromarray(crop).resize((W, art_H_px), Image.Resampling.LANCZOS))

    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    canvas[:art_H_px, :, :] = art_resized

    if plinth_px > 0:
        strip_h = max(6, int(round(2.0 * PX_PER_MM)))
        base_band = art_resized[art_H_px - strip_h:art_H_px, :, :]
        nw = (base_band < 238).any(axis=2)
        stone_rgb = np.median(base_band[nw], axis=0) if nw.any() else np.array([228, 198, 140])
        stone_hi = np.clip(stone_rgb * 1.06, 0, 255)
        stone_lo = np.clip(stone_rgb * 0.80, 0, 255)
        stone_line = np.clip(stone_rgb * 0.46, 0, 255)
        y_b0 = max(0, art_H_px - int(round(1.4 * PX_PER_MM)))
        for y in range(y_b0, H):
            t = (y - y_b0) / max(1, H - 1 - y_b0)
            row_col = stone_hi * (1.0 - 0.16 * t) + stone_lo * (0.16 * t)
            if y in (y_b0, y_b0 + 1, art_H_px + plinth_px // 2, H - 2, H - 1):
                row_col = stone_line
            if y < art_H_px:
                wg = (canvas[y, :, :].mean(axis=1) > 240)
                canvas[y, wg, :] = row_col.astype(np.uint8)
            else:
                canvas[y, :, :] = row_col.astype(np.uint8)
        bw = int(round(6.0 * PX_PER_MM))
        for bx in range(bw // 2, W, bw):
            canvas[art_H_px:art_H_px + plinth_px // 2, bx:bx + 1, :] = (stone_line * 1.15).astype(np.uint8)
        for bx in range(bw, W, bw):
            canvas[art_H_px + plinth_px // 2:H - 1, bx:bx + 1, :] = (stone_line * 1.15).astype(np.uint8)

    if sl.code == "U2_porch":
        for s0_mm, s1_mm in [(6.0, 20.0), (84.0, 98.0)]:
            px0, px1 = int(s0_mm * PX_PER_MM), int(s1_mm * PX_PER_MM)
            py0, py1 = int((1.0 - 36.5 / sl.max_height_mm) * H), int((1.0 - 4.5 / sl.max_height_mm) * H)
            roi = canvas[py0:py1, px0:px1, :]
            is_w = (roi[:, :, 0] > 235) & (roi[:, :, 1] > 235) & (roi[:, :, 2] > 235)
            if is_w.any():
                rh, rw = is_w.shape
                yy, xx = np.mgrid[0:rh, 0:rw]
                ty = yy / max(1, rh - 1)
                tx = np.abs(xx / max(1, rw - 1) - 0.5) * 2.0
                roi[is_w, 0] = np.clip(92 + 54 * ty - 24 * tx, 50, 158)[is_w].astype(np.uint8)
                roi[is_w, 1] = np.clip(74 + 44 * ty - 20 * tx, 40, 132)[is_w].astype(np.uint8)
                roi[is_w, 2] = np.clip(62 + 30 * ty - 12 * tx, 38, 108)[is_w].astype(np.uint8)
                canvas[py0:py1, px0:px1, :] = roi
    elif sl.code == "U3_altar":
        for sc_mm in (11.5, 92.5):
            px0 = max(0, int((sc_mm - 7.5) * PX_PER_MM))
            px1 = min(W, int((sc_mm + 7.5) * PX_PER_MM))
            py0, py1 = int((1.0 - 25.5 / sl.max_height_mm) * H), int((1.0 - 4.5 / sl.max_height_mm) * H)
            roi = canvas[py0:py1, px0:px1, :]
            is_w = (roi[:, :, 0] > 235) & (roi[:, :, 1] > 235) & (roi[:, :, 2] > 235)
            if is_w.any():
                rh, rw = is_w.shape
                yy, _ = np.mgrid[0:rh, 0:rw]
                ty = yy / max(1, rh - 1)
                roi[is_w, 0] = np.clip(98 + 52 * ty, 58, 160)[is_w].astype(np.uint8)
                roi[is_w, 1] = np.clip(78 + 42 * ty, 45, 132)[is_w].astype(np.uint8)
                roi[is_w, 2] = np.clip(64 + 28 * ty, 40, 106)[is_w].astype(np.uint8)
                canvas[py0:py1, px0:px1, :] = roi
        px0, px1 = int(38.0 * PX_PER_MM), int(66.0 * PX_PER_MM)
        py0, py1 = 0, int((1.0 - 28.0 / sl.max_height_mm) * H)
        roi = canvas[py0:py1, px0:px1, :]
        is_w = (roi[:, :, 0] > 238) & (roi[:, :, 1] > 238) & (roi[:, :, 2] > 238)
        if is_w.any():
            roi[is_w, 0], roi[is_w, 1], roi[is_w, 2] = 234, 194, 122
            canvas[py0:py1, px0:px1, :] = roi
    elif sl.code == "U4_east_gate":
        bands = [(0, 13, 30, 34), (91, 104, 30, 34), (12, 29, 23, 27), (75, 92, 23, 27),
                 (27, 42, 42, 46), (62, 77, 42, 46), (41, 63, 36, 39.5)]
        for s0, s1, z0, z1 in bands:
            px0, px1 = max(0, int(s0 * PX_PER_MM)), min(W, int(s1 * PX_PER_MM))
            py0, py1 = max(0, int((1.0 - z1 / sl.max_height_mm) * H)), min(H, int((1.0 - z0 / sl.max_height_mm) * H))
            roi = canvas[py0:py1, px0:px1, :]
            is_w = (roi[:, :, 0] > 236) & (roi[:, :, 1] > 236) & (roi[:, :, 2] > 236)
            if is_w.any():
                roi[is_w, 0], roi[is_w, 1], roi[is_w, 2] = 48, 64, 108
                canvas[py0:py1, px0:px1, :] = roi
    elif sl.code == "U5_steps":
        for s0, s1 in [(2.0, 13.5), (90.5, 102.0)]:
            px0, px1 = int(s0 * PX_PER_MM), int(s1 * PX_PER_MM)
            py0, py1 = 0, int((1.0 - 15.5 / sl.max_height_mm) * H)
            roi = canvas[py0:py1, px0:px1, :]
            is_w = (roi[:, :, 0] > 236) & (roi[:, :, 1] > 236) & (roi[:, :, 2] > 236)
            if is_w.any():
                roi[is_w, 0], roi[is_w, 1], roi[is_w, 2] = 196, 166, 118
                canvas[py0:py1, px0:px1, :] = roi

    finalize_slice_outputs(sl, canvas, paths, paper_thick_mm=card.envelope.paper_thickness_mm)


def _prepare_v_slice(sl: SliceSpec, card: CardDefinition, paths: CardPaths):
    W = int(round(sl.length_mm * PX_PER_MM))
    H = int(round(sl.max_height_mm * PX_PER_MM))

    sanct = Image.open(os.path.join(paths.raw_assets_dir, "art_v3_tier1_sanctuary.png")).convert("RGB")
    side_raw = Image.open(os.path.join(paths.raw_assets_dir, "art_side_colonnade.png")).convert("RGB")
    sw, sh = sanct.size
    wing_tile = sanct.crop((int(sw * 0.03), int(sh * 0.36), int(sw * 0.34), int(sh * 0.94)))
    tower_tile = sanct.crop((int(sw * 0.33), int(sh * 0.06), int(sw * 0.67), int(sh * 0.94)))

    img = Image.new("RGB", (W, H), (228, 198, 138))
    side_crop = side_raw.crop((int(side_raw.size[0] * 0.04), int(side_raw.size[1] * 0.14),
                               int(side_raw.size[0] * 0.96), int(side_raw.size[1] * 0.95)))
    img.paste(ImageEnhance.Color(side_crop).enhance(1.18).resize((W, H), Image.Resampling.LANCZOS), (0, 0))

    if sl.index in (1, 4):
        bays = [(0.0, 16.0, 48.0), (15.0, 32.0, 44.0), (31.0, 48.0, 34.0), (47.0, 64.0, 33.6), (63.0, 78.0, 24.0)]
        for v0, v1, bh in bays:
            x0, x1 = int(round(v0 * PX_PER_MM)), int(round(v1 * PX_PER_MM))
            y0 = int(round((1.0 - bh / sl.max_height_mm) * H))
            img.paste(wing_tile.resize((max(4, x1 - x0), max(4, H - y0)), Image.Resampling.LANCZOS), (x0, y0))
    else:
        bays = [(0.0, 15.0, 68.0, tower_tile), (14.0, 28.0, 48.0, wing_tile), (27.0, 47.0, 28.0, wing_tile),
                (46.0, 62.0, 44.0, tower_tile), (61.0, 78.0, 19.0, wing_tile)]
        for v0, v1, bh, src_tile in bays:
            x0, x1 = int(round(v0 * PX_PER_MM)), int(round(v1 * PX_PER_MM))
            y0 = int(round((1.0 - bh / sl.max_height_mm) * H))
            img.paste(src_tile.resize((max(4, x1 - x0), max(4, H - y0)), Image.Resampling.LANCZOS), (x0, y0))

    draw = ImageDraw.Draw(img)
    pts_px = [((s / sl.length_mm) * (W - 1), (1.0 - z / sl.max_height_mm) * (H - 1)) for (s, z) in sl.top_profile_sz]
    pl_h = int(round(3.0 * PX_PER_MM))
    draw.rectangle([0, H - pl_h, W - 1, H - 1], fill=(224, 194, 136), outline=(104, 76, 40), width=2)
    for i in range(len(pts_px) - 1):
        p0, p1 = pts_px[i], pts_px[i + 1]
        if abs(p1[1] - p0[1]) < 4 and abs(p1[0] - p0[0]) > 20:
            y_top = int(round(p0[1]))
            x_a, x_b = int(round(min(p0[0], p1[0]))), int(round(max(p0[0], p1[0])))
            draw.rectangle([x_a, y_top, x_b, min(H - 1, y_top + 18)], fill=(218, 178, 94), outline=(92, 64, 30), width=2)
            draw.rectangle([x_a + 3, min(H - 1, y_top + 20), x_b - 3, min(H - 1, y_top + 36)],
                           fill=(32, 58, 128), outline=(186, 146, 62), width=2)

    finalize_slice_outputs(sl, np.array(img), paths, paper_thick_mm=card.envelope.paper_thickness_mm)


def _prepare_spread_and_covers(card: CardDefinition, paths: CardPaths):
    env = card.envelope
    W = int(round(env.open_w_mm * PX_PER_MM))
    H = int(round(env.open_h_mm * PX_PER_MM))
    half_W = W // 2

    floor_raw = Image.open(os.path.join(paths.raw_assets_dir, "art_floor_courtyard.png")).convert("RGB")
    masonry_raw = Image.open(os.path.join(paths.raw_assets_dir, "art_v3_terrace_masonry.png")).convert("RGB")

    spread = Image.new("RGB", (W, H), (238, 224, 194))
    ms_s = masonry_raw.resize((H // 2, H // 2), Image.Resampling.LANCZOS)
    ms_soft = Image.blend(ms_s, Image.new("RGB", ms_s.size, (240, 226, 198)), 0.62)
    for ty in range(0, H, ms_soft.size[1]):
        for tx in range(0, W, ms_soft.size[0]):
            spread.paste(ms_soft, (tx, ty))
    fl_fit = ImageEnhance.Color(floor_raw).enhance(1.08).resize((W - 140, H - 140), Image.Resampling.LANCZOS)
    spread.paste(fl_fit, (70, 70))

    draw = ImageDraw.Draw(spread)
    navy, gold_dark, gold_bright, ink_sepia = (28, 52, 114), (146, 108, 42), (214, 176, 88), (56, 38, 22)
    draw.rectangle([28, 28, W - 29, H - 29], outline=gold_dark, width=6)
    draw.rectangle([42, 42, W - 43, H - 43], outline=navy, width=14)
    draw.rectangle([60, 60, W - 61, H - 61], outline=gold_bright, width=5)
    for cx, cy in [(52, 52), (W - 53, 52), (52, H - 53), (W - 53, H - 53)]:
        draw.ellipse([cx - 28, cy - 28, cx + 28, cy + 28], fill=navy, outline=gold_bright, width=4)
        draw.ellipse([cx - 13, cy - 13, cx + 13, cy + 13], fill=gold_bright)

    lx0, ly0 = int(round((env.half_w_mm - 138.0) * PX_PER_MM)), int(round((env.half_h_mm - 88.0) * PX_PER_MM))
    lx1, ly1 = int(round((env.half_w_mm - 76.0) * PX_PER_MM)), int(round((env.half_h_mm + 88.0) * PX_PER_MM))
    draw.rectangle([lx0, ly0, lx1, ly1], fill=(248, 241, 224), outline=gold_dark, width=5)
    draw.rectangle([lx0 + 14, ly0 + 14, lx1 - 14, ly1 - 14], outline=navy, width=5)
    draw.rectangle([lx0 + 24, ly0 + 24, lx1 - 24, ly1 - 24], outline=gold_bright, width=2)
    lcx = 0.5 * (lx0 + lx1)
    draw_centered_text(draw, lcx, ly0 + 130, "PSALM 122:1", load_serif_font(56, bold=True), navy)
    draw.line([(lcx - 200, ly0 + 216), (lcx + 200, ly0 + 216)], fill=gold_bright, width=4)
    draw_centered_text(draw, lcx, ly0 + 340, "\u201cI was glad when", load_serif_font(50, italic=True), ink_sepia)
    draw_centered_text(draw, lcx, ly0 + 422, "they said to me,", load_serif_font(50, italic=True), ink_sepia)
    draw_centered_text(draw, lcx, ly0 + 540, "\u2018Let us go to", load_serif_font(56, bold=True, italic=True), navy)
    draw_centered_text(draw, lcx, ly0 + 628, "the house of", load_serif_font(56, bold=True, italic=True), navy)
    draw_centered_text(draw, lcx, ly0 + 716, "the LORD!\u2019\u201d", load_serif_font(56, bold=True, italic=True), navy)
    draw.line([(lcx - 160, ly0 + 860), (lcx + 160, ly0 + 860)], fill=gold_bright, width=3)
    draw_centered_text(draw, lcx, ly0 + 912, "\u2014 NRSVue \u2014", load_serif_font(38, bold=True), gold_dark)
    sy = ly0 + 1320
    draw.ellipse([lcx - 120, sy - 120, lcx + 120, sy + 120], fill=(242, 232, 206), outline=navy, width=5)
    draw.ellipse([lcx - 102, sy - 102, lcx + 102, sy + 102], outline=gold_bright, width=3)
    draw_centered_text(draw, lcx, sy - 46, "MOUNT", load_serif_font(34, bold=True), navy)
    draw_centered_text(draw, lcx, sy + 2, "MORIAH", load_serif_font(36, bold=True), gold_dark)
    draw_centered_text(draw, lcx, ly1 - 150, "180\u00b0 Orthogonal Sliceform", load_serif_font(30, bold=True), navy)
    draw_centered_text(draw, lcx, ly1 - 104, "100% Glue-Free Tab & Slot", load_serif_font(26, italic=True), ink_sepia)

    rx0, ry0 = int(round((env.half_w_mm + 76.0) * PX_PER_MM)), int(round((env.half_h_mm - 88.0) * PX_PER_MM))
    rx1, ry1 = int(round((env.half_w_mm + 138.0) * PX_PER_MM)), int(round((env.half_h_mm + 88.0) * PX_PER_MM))
    draw.rectangle([rx0, ry0, rx1, ry1], fill=(248, 241, 224), outline=gold_dark, width=5)
    draw.rectangle([rx0 + 14, ry0 + 14, rx1 - 14, ry1 - 14], outline=navy, width=5)
    draw.rectangle([rx0 + 24, ry0 + 24, rx1 - 24, ry1 - 24], outline=gold_bright, width=2)
    rcx = 0.5 * (rx0 + rx1)
    draw_centered_text(draw, rcx, ry0 + 110, "THE THIRD TEMPLE", load_serif_font(48, bold=True), navy)
    draw_centered_text(draw, rcx, ry0 + 180, "5 \u00d7 4 Interlocking Sliceform", load_serif_font(32, italic=True), gold_dark)
    draw.line([(rcx - 200, ry0 + 245), (rcx + 200, ry0 + 245)], fill=gold_bright, width=4)
    tiers_legend = [
        ("I. INNER SANCTUARY", "Heikhal & Golden Doors (U1)"),
        ("II. GRAND PORCH", "Jachin & Boaz Pillars (U2)"),
        ("III. HORNED ALTAR", "Mizbeach & Bronze Lavers (U3)"),
        ("IV. EAST GATE", "Sha'ar HaMizrah Archway (U4)"),
        ("V. PROCESSIONAL STEPS", "Pilgrim Balustrade & Urns (U5)"),
        ("VI. COLONNADE WALLS", "4 Orthogonal Side Profiles (V1\u2013V4)"),
    ]
    for idx, (h_txt, s_txt) in enumerate(tiers_legend):
        yy = ry0 + 320 + idx * 235
        draw_centered_text(draw, rcx, yy, h_txt, load_serif_font(32, bold=True), navy)
        draw_centered_text(draw, rcx, yy + 48, s_txt, load_serif_font(26, italic=True), ink_sepia)
        if idx < len(tiers_legend) - 1:
            draw.line([(rcx - 110, yy + 128), (rcx + 110, yy + 128)], fill=(212, 194, 156), width=2)
    draw_centered_text(draw, rcx, ry1 - 150, "ISO A4 Open (297 \u00d7 210 mm)", load_serif_font(28, bold=True), navy)
    draw_centered_text(draw, rcx, ry1 - 104, "Exact 90\u00b0 Square Architecture", load_serif_font(26, italic=True), gold_dark)

    cw, ch = half_W, H
    grad = np.zeros((ch, cw, 3), dtype=np.uint8)
    yy = np.linspace(0.0, 1.0, ch)[:, None]
    grad[:, :, 0] = np.clip(16 + 20 * yy, 0, 255).astype(np.uint8)
    grad[:, :, 1] = np.clip(30 + 32 * yy, 0, 255).astype(np.uint8)
    grad[:, :, 2] = np.clip(68 + 42 * yy, 0, 255).astype(np.uint8)

    fc = Image.fromarray(grad.copy())
    fcd = ImageDraw.Draw(fc)
    fcd.rectangle([38, 38, cw - 39, ch - 39], outline=gold_bright, width=8)
    fcd.rectangle([58, 58, cw - 59, ch - 59], outline=(168, 130, 56), width=4)
    fcd.rectangle([76, 76, cw - 77, ch - 77], outline=gold_bright, width=3)
    for cx, cy in [(68, 68), (cw - 69, 68), (68, ch - 69), (cw - 69, ch - 69)]:
        fcd.ellipse([cx - 30, cy - 30, cx + 30, cy + 30], fill=(28, 48, 98), outline=gold_bright, width=5)
        fcd.ellipse([cx - 13, cy - 13, cx + 13, cy + 13], fill=gold_bright)

    cov_art = ImageEnhance.Color(Image.open(os.path.join(paths.raw_assets_dir, "art_front_cover.png")).convert("RGB")).enhance(1.18)
    aw, ah = cov_art.size
    art_crop = cov_art.crop((int(aw * 0.10), int(ah * 0.18), int(aw * 0.90), int(ah * 0.85)))
    ca = np.array(art_crop, dtype=np.float32)
    glaze = np.clip((ca.mean(axis=2, keepdims=True) / 255.0 - 0.78) / 0.22, 0.0, 1.0)
    ca = ca * (1.0 - 0.65 * glaze) + np.array([[[246.0, 226.0, 174.0]]]) * (0.65 * glaze)
    art_crop = Image.fromarray(np.clip(ca, 0, 255).astype(np.uint8))

    bw, bh = int(cw * 0.76), int(ch * 0.36)
    ax0, ay0 = (cw - bw) // 2, int(ch * 0.28)
    fcd.rectangle([ax0 - 16, ay0 - 16, ax0 + bw + 16, ay0 + bh + 16], fill=(32, 54, 108), outline=gold_bright, width=6)
    fc.paste(art_crop.resize((bw, bh), Image.Resampling.LANCZOS), (ax0, ay0))
    fcd.rectangle([ax0, ay0, ax0 + bw, ay0 + bh], outline=(238, 206, 128), width=4)

    gold_txt, cream_txt = (245, 220, 152), (252, 246, 232)
    draw_centered_text(fcd, cw // 2, 180, "THE THIRD", load_serif_font(112, bold=True), gold_txt)
    draw_centered_text(fcd, cw // 2, 310, "TEMPLE", load_serif_font(124, bold=True), gold_txt)
    draw_centered_text(fcd, cw // 2, 480, "180\u00b0 ORTHOGONAL SLICEFORM EDITION", load_serif_font(38), (206, 186, 138))
    fcd.line([(cw // 2 - 360, 560), (cw // 2 + 360, 560)], fill=gold_bright, width=3)
    yb = ay0 + bh + 120
    draw_centered_text(fcd, cw // 2, yb, f"\u201c{card.citation_lines[0]}", load_serif_font(56, italic=True), cream_txt)
    draw_centered_text(fcd, cw // 2, yb + 92, f"{card.citation_lines[1]}\u201d", load_serif_font(60, bold=True, italic=True), gold_txt)
    draw_centered_text(fcd, cw // 2, yb + 215, f"\u2014  {card.citation_ref}  \u2014", load_serif_font(40, bold=True), (196, 178, 136))

    bc = Image.fromarray(grad.copy())
    bcd = ImageDraw.Draw(bc)
    bcd.rectangle([38, 38, cw - 39, ch - 39], outline=gold_bright, width=8)
    bcd.rectangle([58, 58, cw - 59, ch - 59], outline=(168, 130, 56), width=4)
    sx, sy = cw // 2, ch // 2 - 80
    bcd.ellipse([sx - 260, sy - 260, sx + 260, sy + 260], fill=(26, 44, 92), outline=gold_bright, width=6)
    bcd.ellipse([sx - 230, sy - 230, sx + 230, sy + 230], outline=(198, 162, 78), width=3)
    draw_centered_text(bcd, sx, sy - 108, "THE", load_serif_font(48, bold=True), (210, 188, 136))
    draw_centered_text(bcd, sx, sy - 42, "THIRD TEMPLE", load_serif_font(54, bold=True), gold_txt)
    bcd.line([(sx - 150, sy + 42), (sx + 150, sy + 42)], fill=gold_bright, width=3)
    draw_centered_text(bcd, sx, sy + 72, "PSALM 122:1", load_serif_font(44, bold=True), cream_txt)
    draw_centered_text(bcd, sx, sy + 132, "NRSVue", load_serif_font(36, italic=True), (196, 178, 136))
    draw_centered_text(bcd, sx, ch - 340, "180\u00b0 Orthogonal Sliceform  \u00b7  Glue-Free", load_serif_font(38, bold=True), gold_txt)
    draw_centered_text(bcd, sx, ch - 260, "ISO A4 Open (297\u00d7210 mm)  \u00b7  1:1 Printable Edition", load_serif_font(32, italic=True), (196, 178, 136))

    save_spread_and_cover_outputs(spread, fc, bc, paths, env)


def build_card_assets(card: CardDefinition, paths: CardPaths):
    _prepare_spread_and_covers(card, paths)
    for sl in card.u_slices:
        _prepare_u_slice(sl, card, paths)
    for sl in card.v_slices:
        _prepare_v_slice(sl, card, paths)
