"""Procedural 305-DPI Patisserie Artwork & Deformable Mesh Composer: Smooth 360° Round 2-Layer Cake & Round Candle.

Generates crisp UV-mapped textures + MuJoCo 4.0 `<flexcomp>` curved half-cylinder OBJs + circular overhanging
cake-top disc OBJs + sculpted teardrop flame OBJ + circular doily landscape spread + emerald-teal portrait covers!
"""

import math
import os
import numpy as np
from PIL import Image, ImageDraw

from popup_engine.mesh_pipeline import (
    PX_PER_MM,
    build_flame_obj,
    build_half_cylinder_flex_obj,
    build_half_disc_obj,
    draw_centered_text,
    load_serif_font,
    save_spread_and_cover_outputs,
)
from popup_engine.schema import CardDefinition, CardPaths, CylinderLayerSpec, FlameTopperSpec


def _draw_seamless_frosting_drips(draw: ImageDraw.ImageDraw, W: int, base_h: int, drip_col, hi_col, n_drips: int = 16, seed: int = 0):
    draw.rectangle([0, 0, W - 1, int(base_h * 0.56)], fill=drip_col)
    step = W / n_drips
    for i in range(n_drips):
        cx = int(round((i + 0.5) * step))
        drop = int(base_h * (0.68 + 0.55 * ((i * 5 + seed * 3) % 5) / 4.0))
        r = max(10, int(step * 0.34))
        draw.rectangle([cx - r, 2, cx + r, drop], fill=drip_col)
        draw.ellipse([cx - r, drop - r, cx + r, drop + r], fill=drip_col)
        draw.ellipse([cx - r // 2, drop - r // 2, cx, drop + r // 3], fill=hi_col)


def _draw_piped_pearls(draw: ImageDraw.ImageDraw, W: int, y_mid: int, r: int, col, outline):
    for cx in range(r, W - r + 1, int(r * 1.85)):
        draw.ellipse([cx - r, y_mid - r, cx + r, y_mid + r], fill=col, outline=outline, width=2)


def _draw_sprinkles(draw: ImageDraw.ImageDraw, x0: int, x1: int, y0: int, y1: int, seed: int = 1):
    if x1 - x0 < 30 or y1 - y0 < 24:
        return
    palette = [(226, 66, 112), (242, 194, 58), (52, 174, 168), (248, 144, 72), (176, 88, 196)]
    rng = np.random.default_rng(seed)
    n = max(18, ((x1 - x0) * (y1 - y0)) // 3800)
    for i in range(n):
        sx = int(rng.integers(x0 + 12, max(x0 + 13, x1 - 12)))
        sy = int(rng.integers(y0 + 10, max(y0 + 11, y1 - 10)))
        ang = float(rng.uniform(0, math.pi))
        dx, dy = int(round(9 * math.cos(ang))), int(round(9 * math.sin(ang)))
        draw.line([(sx - dx, sy - dy), (sx + dx, sy + dy)], fill=palette[i % len(palette)], width=5)


def _paint_cylinder_band(lay: CylinderLayerSpec, side: str, card: CardDefinition, paths: CardPaths):
    W = int(round(lay.band_length_mm * PX_PER_MM))
    H = int(round(lay.height_mm * PX_PER_MM))
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    seed = lay.index * 31 + (7 if side == "R" else 0)

    if lay.index == 1:
        # Layer 1: Pistachio-Mint Buttercream + Dark Chocolate Ganache Drips + Gold Plinth Rim
        plinth_y = H - int(round(3.4 * PX_PER_MM))
        draw.rectangle([0, 0, W - 1, H - 1], fill=(196, 236, 224))
        ym = int(H * 0.56)
        draw.rectangle([0, ym - 18, W - 1, ym + 18], fill=(254, 248, 236))
        draw.rectangle([0, ym - 6, W - 1, ym + 6], fill=(214, 58, 96))
        _draw_sprinkles(draw, 10, W - 10, int(H * 0.28), plinth_y - 18, seed=seed)
        _draw_seamless_frosting_drips(draw, W, int(H * 0.24), (72, 40, 32), (132, 86, 72), n_drips=16, seed=seed)
        _draw_piped_pearls(draw, W, plinth_y - 10, 12, (255, 250, 240), (156, 194, 180))
        draw.rectangle([0, plinth_y, W - 1, H - 1], fill=(224, 182, 86), outline=(136, 96, 34), width=3)
        draw.line([(0, plinth_y + 10), (W - 1, plinth_y + 10)], fill=(250, 226, 146), width=4)
    elif lay.index == 2:
        # Layer 2: Champagne-Vanilla Buttercream + Raspberry-Rose Drips + Teal-Gold Satin Ribbon
        draw.rectangle([0, 0, W - 1, H - 1], fill=(254, 244, 218))
        y_rib = int(H * 0.62)
        draw.rectangle([0, y_rib - 16, W - 1, y_rib + 16], fill=(24, 118, 112))
        draw.line([(0, y_rib - 16), (W - 1, y_rib - 16)], fill=(238, 198, 96), width=3)
        draw.line([(0, y_rib + 16), (W - 1, y_rib + 16)], fill=(238, 198, 96), width=3)
        for gx in range(28, W - 20, 44):
            draw.ellipse([gx - 7, y_rib - 7, gx + 7, y_rib + 7], fill=(250, 222, 132))
        _draw_sprinkles(draw, 10, W - 10, int(H * 0.28), y_rib - 20, seed=seed)
        _draw_seamless_frosting_drips(draw, W, int(H * 0.26), (222, 76, 118), (248, 152, 182), n_drips=12, seed=seed)
        _draw_piped_pearls(draw, W, H - 12, 11, (255, 250, 240), (196, 162, 126))
    else:
        # Layer 3: Round Candy-Striped Birthday Candle (Teal, Raspberry-Rose, Champagne-Gold spirals on Ivory Wax!)
        draw.rectangle([0, 0, W - 1, H - 1], fill=(255, 250, 240))
        colors = [(26, 146, 138), (224, 62, 108), (238, 188, 66)]
        stripe_w = 24
        for idx, sx in enumerate(range(-H, W + H, 48)):
            col = colors[idx % 3]
            draw.polygon([(sx, 0), (sx + stripe_w, 0), (sx + stripe_w + int(H * 0.7), H), (sx + int(H * 0.7), H)], fill=col)
        # Warm melted wax drips at top rim & golden candle collar at bottom
        _draw_seamless_frosting_drips(draw, W, 24, (255, 244, 212), (255, 252, 238), n_drips=5, seed=seed)
        draw.rectangle([0, H - 22, W - 1, H - 1], fill=(242, 204, 112), outline=(176, 126, 46), width=2)

    bid = f"{lay.code}_{side}"
    rgba = img.convert("RGBA")
    rgba.save(os.path.join(paths.processed_dir, f"cutout_{bid}.png"))

    # Crop exact pi*R visual arc (excluding 5mm slit-lock overlaps) for seamless 360° MuJoCo UV texture!
    ov_px = int(round(lay.slit_overlap_mm * PX_PER_MM))
    mj_img = img.crop((ov_px, 0, W - ov_px, H))
    mj_img.save(os.path.join(paths.processed_dir, f"mj_{bid}.png"))

    obj_path = os.path.join(paths.meshes_dir, f"flex_{bid}.obj")
    nv, nf = build_half_cylinder_flex_obj(
        obj_path,
        radius_mm=lay.radius_mm,
        z_bottom_mm=lay.z_bottom_mm,
        height_mm=lay.height_mm,
        side=side,
        y_center_mm=card.origin_y_mm,
        nu=lay.flex_nu,
        nv=lay.flex_nv,
    )
    print(f"  [{paths.card_id}] {bid:18s}: band=({W}x{H}), flex_mesh=({nv}v, {nf}f)")


def _paint_circular_disc(lay: CylinderLayerSpec, card: CardDefinition, paths: CardPaths):
    D_px = int(round(2.0 * lay.disc_radius_mm * PX_PER_MM))
    cx = D_px // 2
    cy = D_px // 2
    R_px = D_px // 2 - 2

    img = Image.new("RGB", (D_px, D_px), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    if lay.index == 1:
        # Layer 1 Circular Top: Rich Glossy Dark-Chocolate Ganache + Piped Cream Rosette Rim + Strawberries!
        draw.ellipse([0, 0, D_px - 1, D_px - 1], fill=(72, 40, 32))
        draw.ellipse([18, 18, D_px - 19, D_px - 19], fill=(84, 48, 38), outline=(122, 74, 56), width=4)
        # Concentric ganache gloss swirl rings
        for r_frac in (0.90, 0.80, 0.68, 0.52):
            rr = int(R_px * r_frac)
            draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=(104, 62, 48), width=3)
        # Piped whipped-cream rosettes around the outer overhang ring (r = 38.5 mm, visible outside Layer 2!)
        r_ring = int(R_px * 0.85)
        for k in range(28):
            ang = 2.0 * math.pi * k / 28.0
            rx = cx + int(round(r_ring * math.cos(ang)))
            ry = cy + int(round(r_ring * math.sin(ang)))
            draw.ellipse([rx - 22, ry - 22, rx + 22, ry + 22], fill=(255, 250, 240), outline=(218, 198, 170), width=2)
            draw.ellipse([rx - 10, ry - 10, rx + 10, ry + 10], fill=(252, 240, 214))
            if k % 4 == 0:
                draw.ellipse([rx - 11, ry - 11, rx + 11, ry + 11], fill=(214, 38, 68), outline=(138, 22, 44), width=2)
                draw.ellipse([rx - 4, ry - 6, rx + 2, ry], fill=(252, 168, 184))
            elif k % 4 == 2:
                draw.ellipse([rx - 7, ry - 7, rx + 7, ry + 7], fill=(238, 194, 78))
    else:
        # Layer 2 Circular Top: Lush Raspberry-Rose Frosting + Whipped Cream Swirls + Berries + Gold Stars!
        draw.ellipse([0, 0, D_px - 1, D_px - 1], fill=(224, 78, 120))
        draw.ellipse([16, 16, D_px - 17, D_px - 17], fill=(234, 96, 136), outline=(248, 152, 182), width=4)
        for r_frac in (0.86, 0.70, 0.50, 0.30):
            rr = int(R_px * r_frac)
            draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=(244, 134, 166), width=3)
        # Outer whipped cream & berry crown (r = 27 mm)
        r_ring = int(R_px * 0.80)
        for k in range(20):
            ang = 2.0 * math.pi * k / 20.0
            rx = cx + int(round(r_ring * math.cos(ang)))
            ry = cy + int(round(r_ring * math.sin(ang)))
            draw.ellipse([rx - 20, ry - 20, rx + 20, ry + 20], fill=(255, 250, 240), outline=(228, 182, 196), width=2)
            if k % 2 == 0:
                draw.ellipse([rx - 11, ry - 11, rx + 11, ry + 11], fill=(208, 34, 66), outline=(132, 18, 38), width=2)
            else:
                draw.ellipse([rx - 9, ry - 9, rx + 9, ry + 9], fill=(56, 86, 168), outline=(34, 52, 112), width=2)
        # Golden candle halo medallion around center candle (r = 12 mm)
        r_halo = int(R_px * 0.34)
        draw.ellipse([cx - r_halo, cy - r_halo, cx + r_halo, cy + r_halo], fill=(254, 244, 212), outline=(228, 184, 78), width=4)
        for k in range(12):
            ang = 2.0 * math.pi * k / 12.0
            rx = cx + int(round(int(R_px * 0.56) * math.cos(ang)))
            ry = cy + int(round(int(R_px * 0.56) * math.sin(ang)))
            draw.ellipse([rx - 7, ry - 7, rx + 7, ry + 7], fill=(250, 220, 112))

    # Full-bleed RGB for MuJoCo (zero white halo around circular UV edges!)
    img.save(os.path.join(paths.processed_dir, f"mj_{lay.disc_code}.png"))

    # Crisp circular alpha cutout PNG for Sheet 4
    mask_img = Image.new("L", (D_px, D_px), 0)
    ImageDraw.Draw(mask_img).ellipse([1, 1, D_px - 2, D_px - 2], fill=255)
    rgba = img.convert("RGBA")
    rgba.putalpha(mask_img)
    rgba.save(os.path.join(paths.processed_dir, f"cutout_{lay.disc_code}.png"))

    t = card.envelope.paper_thickness_mm
    nvL, nfL = build_half_disc_obj(
        os.path.join(paths.meshes_dir, f"disc_{lay.disc_code}_L.obj"),
        disc_radius_mm=lay.disc_radius_mm, side="L", anchor_x_mm=-lay.radius_mm, paper_thick_mm=t,
    )
    nvR, nfR = build_half_disc_obj(
        os.path.join(paths.meshes_dir, f"disc_{lay.disc_code}_R.obj"),
        disc_radius_mm=lay.disc_radius_mm, side="R", anchor_x_mm=+lay.radius_mm, paper_thick_mm=t,
    )
    print(f"  [{paths.card_id}] {lay.disc_code:18s}: disc=({D_px}x{D_px}), meshes=({nvL}v/{nfL}f L+R)")


def _paint_stabilizers(lay: CylinderLayerSpec, paths: CardPaths):
    if lay.stabilizer_x_mm <= 0.0 or not lay.disc_code:
        return
    W = int(round(lay.stabilizer_width_mm * PX_PER_MM))
    H = int(round(lay.height_mm * PX_PER_MM))
    col = (232, 242, 238) if lay.index == 1 else (252, 244, 228)
    for side in ("L", "R"):
        sid = f"S{lay.index}_{side}"
        im = Image.new("RGBA", (W, H), col + (255,))
        im.save(os.path.join(paths.processed_dir, f"cutout_{sid}.png"))


def _paint_flame(fl: FlameTopperSpec, card: CardDefinition, paths: CardPaths):
    # 1. Cutout PNG (stem + teardrop flame)
    W = int(round(fl.width_mm * PX_PER_MM))
    H_tot = int(round((fl.stem_height_mm + fl.height_mm) * PX_PER_MM))
    H_fl = int(round(fl.height_mm * PX_PER_MM))
    img = Image.new("RGB", (W, H_tot), (255, 248, 224))
    draw = ImageDraw.Draw(img)
    cx = W // 2
    # White wax stem (hidden inside candle)
    draw.rectangle([0, H_fl, W - 1, H_tot - 1], fill=(250, 242, 224))
    # Glowing multi-layer teardrop flame (top H_fl pixels)
    draw.rectangle([0, 0, W - 1, H_fl], fill=(246, 134, 24))
    draw.ellipse([int(W * 0.14), int(H_fl * 0.22), int(W * 0.86), int(H_fl * 0.96)], fill=(254, 206, 48))
    draw.ellipse([int(W * 0.30), int(H_fl * 0.44), int(W * 0.70), int(H_fl * 0.90)], fill=(255, 252, 228))
    draw.rectangle([cx - 3, H_fl - 22, cx + 3, H_fl + 8], fill=(64, 40, 28))

    # Clip cutout alpha to stepped spine-core + candle-stem + flame polygon
    mask_im = Image.new("L", (W, H_tot), 0)
    md = ImageDraw.Draw(mask_im)
    sh, fh = fl.stem_height_mm, fl.height_mm
    sw_top = 2.8
    if sh > 45.0:
        sw_core = min(4.2, 0.5 * fl.width_mm - 0.3)
        half_r = [
            (sw_core, 0.0), (sw_core, 39.0), (sw_top, 41.5), (sw_top, sh),
            (0.32 * fl.width_mm, sh + 0.16 * fh), (0.48 * fl.width_mm, sh + 0.40 * fh),
            (0.42 * fl.width_mm, sh + 0.66 * fh), (0.22 * fl.width_mm, sh + 0.86 * fh),
            (0.0, sh + fh),
        ]
    else:
        half_r = [
            (sw_top, 0.0), (sw_top, sh), (0.32 * fl.width_mm, sh + 0.16 * fh),
            (0.48 * fl.width_mm, sh + 0.40 * fh), (0.42 * fl.width_mm, sh + 0.66 * fh),
            (0.22 * fl.width_mm, sh + 0.86 * fh), (0.0, sh + fh),
        ]
    poly_sz = [(0.5 * fl.width_mm + x, z) for (x, z) in half_r] + [(0.5 * fl.width_mm - x, z) for (x, z) in reversed(half_r[:-1])]
    poly_px = [(s / fl.width_mm * (W - 1), (1.0 - z / (sh + fh)) * (H_tot - 1)) for (s, z) in poly_sz]
    md.polygon(poly_px, fill=255)
    rgba = img.convert("RGBA")
    rgba.putalpha(mask_im)
    rgba.save(os.path.join(paths.processed_dir, f"cutout_{fl.code}.png"))

    # MuJoCo flame texture (flame portion only, full bleed)
    mj_fl = img.crop((0, 0, W, H_fl))
    mj_fl.save(os.path.join(paths.processed_dir, f"mj_{fl.code}.png"))

    nv, nf = build_flame_obj(
        os.path.join(paths.meshes_dir, f"flame_{fl.code}.obj"),
        width_mm=fl.width_mm, height_mm=fl.height_mm, paper_thick_mm=card.envelope.paper_thickness_mm,
    )
    print(f"  [{paths.card_id}] {fl.code:18s}: flame=({W}x{H_tot}), mesh=({nv}v, {nf}f)")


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

    # 1. CHAMPAGNE-MINT PATISSERIE SPREAD (Landscape A4 — Scalloped Doily Centered at origin_y=0!)
    spread = Image.new("RGB", (W, H), (242, 246, 240))
    draw = ImageDraw.Draw(spread)

    for x in range(90, W - 90, 96):
        draw.line([(x, 76), (x, H - 76)], fill=(226, 236, 230), width=2)
    for y in range(90, H - 90, 96):
        draw.line([(76, y), (W - 76, y)], fill=(226, 236, 230), width=2)

    dcx = half_W
    dcy = int(round((env.half_h_mm + card.origin_y_mm) * PX_PER_MM))
    r_doily = int(round(38.0 * PX_PER_MM))
    for k in range(40):
        ang = 2.0 * math.pi * k / 40.0
        sx = dcx + int(round(r_doily * math.cos(ang)))
        sy = dcy + int(round(r_doily * math.sin(ang)))
        draw.ellipse([sx - 34, sy - 34, sx + 34, sy + 34], fill=(254, 250, 240), outline=gold_bright, width=3)
    draw.ellipse([dcx - r_doily + 14, dcy - r_doily + 14, dcx + r_doily - 14, dcy + r_doily - 14],
                 fill=(254, 251, 242), outline=gold_dark, width=5)
    for r_ring_mm, col_r in [(27.0, gold_bright), (18.0, (216, 228, 222))]:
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
    draw_centered_text(draw, lcx, ly1 - 150, "180\u00b0 Curved Cylinders", load_serif_font(30, bold=True), teal)
    draw_centered_text(draw, lcx, ly1 - 104, "100% Glue-Free Tab & Slot", load_serif_font(26, italic=True), ink)

    # Right Cartouche: Round Patisserie Tiers
    rx0, ry0 = int(round((env.half_w_mm + 76.0) * PX_PER_MM)), int(round((env.half_h_mm - 88.0) * PX_PER_MM))
    rx1, ry1 = int(round((env.half_w_mm + 138.0) * PX_PER_MM)), int(round((env.half_h_mm + 88.0) * PX_PER_MM))
    draw.rectangle([rx0, ry0, rx1, ry1], fill=cream, outline=gold_dark, width=5)
    draw.rectangle([rx0 + 14, ry0 + 14, rx1 - 14, ry1 - 14], outline=teal, width=5)
    draw.rectangle([rx0 + 24, ry0 + 24, rx1 - 24, ry1 - 24], outline=gold_bright, width=2)
    rcx = 0.5 * (rx0 + rx1)
    draw_centered_text(draw, rcx, ry0 + 110, "SMOOTH ROUND", load_serif_font(44, bold=True), teal)
    draw_centered_text(draw, rcx, ry0 + 174, "PATISSERIE CAKE", load_serif_font(42, bold=True), berry)
    draw.line([(rcx - 200, ry0 + 258), (rcx + 200, ry0 + 258)], fill=gold_bright, width=4)
    tiers = [
        ("I. PISTACHIO BASE", "\u00d8 54 mm Smooth Ganache Tier"),
        ("II. VANILLA VELVET", "\u00d8 36 mm Smooth Berry Tier"),
        ("III. ROUND CANDLE", "\u00d8 11 mm Striped Wax & Flame"),
    ]
    for idx, (ht, st) in enumerate(tiers):
        yy = ry0 + 420 + idx * 400
        draw_centered_text(draw, rcx, yy, ht, load_serif_font(34, bold=True), teal)
        draw_centered_text(draw, rcx, yy + 54, st, load_serif_font(28, italic=True), ink)
        if idx < len(tiers) - 1:
            draw.line([(rcx - 110, yy + 200), (rcx + 110, yy + 200)], fill=(204, 222, 216), width=2)
    draw_centered_text(draw, rcx, ry1 - 150, "ISO A4 Open (297 \u00d7 210 mm)", load_serif_font(28, bold=True), teal)
    draw_centered_text(draw, rcx, ry1 - 104, "360\u00b0 Smooth Round 3D Pop-Up", load_serif_font(26, italic=True), gold_dark)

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
    draw_centered_text(fcd, cw // 2, 470, "SMOOTH 360\u00b0 ROUND 2-LAYER CAKE EDITION", load_serif_font(38), (212, 226, 218))
    fcd.line([(cw // 2 - 360, 548), (cw // 2 + 360, 548)], fill=gold_bright, width=3)
    draw_centered_text(fcd, cw // 2, 1840, "\u201cCelebrate every bright circle around the sun!\u201d", load_serif_font(48, italic=True), cream_txt)
    draw_centered_text(fcd, cw // 2, 1945, "180\u00b0 Smooth Round 3D Pop-Up", load_serif_font(42, bold=True), gold_txt)

    bc = Image.fromarray(grad.copy())
    bcd = ImageDraw.Draw(bc)
    bcd.rectangle([38, 38, cw - 39, ch - 39], outline=gold_bright, width=8)
    bcd.rectangle([58, 58, cw - 59, ch - 59], outline=(182, 140, 62), width=4)
    sx, sy = cw // 2, ch // 2 - 80
    bcd.ellipse([sx - 250, sy - 250, sx + 250, sy + 250], fill=(18, 76, 78), outline=gold_bright, width=6)
    draw_centered_text(bcd, sx, sy - 76, "SMOOTH ROUND", load_serif_font(48, bold=True), gold_txt)
    draw_centered_text(bcd, sx, sy + 2, "BIRTHDAY CAKE", load_serif_font(44, bold=True), cream_txt)
    bcd.line([(sx - 150, sy + 82), (sx + 150, sy + 82)], fill=gold_bright, width=3)
    draw_centered_text(bcd, sx, ch - 340, "360\u00b0 Smooth Round Pop-Up  \u00b7  Glue-Free", load_serif_font(38, bold=True), gold_txt)
    draw_centered_text(bcd, sx, ch - 260, "ISO A4 Open (297\u00d7210 mm)  \u00b7  1:1 Printable Edition", load_serif_font(32, italic=True), (206, 224, 218))

    save_spread_and_cover_outputs(spread, fc, bc, paths, env)


def build_card_assets(card: CardDefinition, paths: CardPaths):
    paths.ensure_dirs()
    _prepare_spread_and_covers(card, paths)
    for lay in card.cylinder_layers:
        for side in ("L", "R"):
            _paint_cylinder_band(lay, side, card, paths)
        if lay.disc_code:
            _paint_circular_disc(lay, card, paths)
        _paint_stabilizers(lay, paths)
    if card.flame_topper is not None:
        _paint_flame(card.flame_topper, card, paths)
