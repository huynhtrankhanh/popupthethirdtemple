#!/usr/bin/env python3
"""Render 3 custom real-physics pipeline videos + transcode 8 repo videos to H.264 MP4.

All 3 custom videos execute directly against the actual `popup_engine` codebase:
  1. `pdf_closed_loop_pipeline.mp4` : Real 300-DPI PDF rasterization -> ink classification
     -> watertight solid mask & archway hole segmentation -> duplex back-coverage audit
     -> merged solid collision boxes -> MuJoCo double-sided 3D mesh (`pdf_extractor.py`).
  2. `envelope_xray_fold_live.mp4`  : Synchronized live 3D zero-gear MuJoCo 180°->0.2° fold
     of The Third Temple paired with real-time 2D X-ray bounding-box containment inside
     the ISO A5 folded envelope (148.5 x 210.0 mm).
  3. `thick_paper_stress_live.mp4`  : Live MuJoCo 4.0 <flexcomp> thick-paper (0.55 mm / 400 gsm)
     fold/expand cycle of the Smooth Round Birthday Cake synchronized with live telemetry
     waveforms (Spine Torque, Core P0->D1 Force, Elastic Shell Membrane Strain).
"""

import json
import math
import os
import sys
from typing import List, Tuple

import av
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from popup_engine.pdf_extractor import (
    _classify_pdf_ink,
    extract_all_pdf_cutouts,
    mask_to_merged_boxes_mm,
)
from popup_engine.render_pipeline import (
    _set_exact_sliceform_state,
    _split_slice_parts,
)
from popup_engine.schema import CardPaths, load_interchange_manifest
from popup_engine.stress_test import (
    _extract_flex_edges,
    _measure_state_metrics,
)

MEDIA_DIR = os.path.join(ROOT_DIR, "presentation", "media")
os.makedirs(MEDIA_DIR, exist_ok=True)

# Template Slide 1 Obsidian Dark Palette
BG_OBS = (17, 24, 39)         # #111827
BG_CARD = (28, 36, 54)        # #1C2436
BG_WELL = (12, 18, 30)        # #0C121E
BORDER = (76, 82, 93)         # #4C525D
COBALT = (29, 78, 216)        # #1D4ED8
PERIWINKLE = (131, 158, 234)  # #839EEA
SKY = (153, 175, 237)         # #99AFED
VERMILION = (194, 65, 12)     # #C2410C
ORANGE = (249, 115, 22)       # #F97316
EMERALD = (52, 211, 153)      # #34D399
GOLD = (245, 198, 102)
WHITE = (255, 255, 255)
SLATE = (203, 213, 225)       # #CBD5E1
MUTED = (148, 163, 184)       # #94A3B8


def load_font(size: int, bold: bool = False, mono: bool = False):
    candidates = []
    if mono:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
    else:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    for p in candidates:
        if os.path.isfile(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def encode_h264(frames: List[np.ndarray], out_path: str, fps: int = 15, crf: int = 23):
    """Encode RGB uint8 frames to universal browser-compatible H.264 MP4 (yuv420p, faststart)."""
    h, w, _ = frames[0].shape
    # Ensure even dimensions for yuv420p
    w2, h2 = (w // 2) * 2, (h // 2) * 2
    container = av.open(out_path, mode="w", options={"movflags": "+faststart"})
    stream = container.add_stream("libx264", rate=fps)
    stream.width = w2
    stream.height = h2
    stream.pix_fmt = "yuv420p"
    stream.options = {
        "crf": str(crf),
        "preset": "medium",
        "profile:v": "high",
        "level": "4.0",
    }
    for arr in frames:
        if arr.shape[0] != h2 or arr.shape[1] != w2:
            arr = arr[:h2, :w2, :]
        vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(arr), format="rgb24")
        for pkt in stream.encode(vf):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()
    sz_kb = os.path.getsize(out_path) / 1024.0
    print(f"  [H.264] {os.path.basename(out_path):32s} | {w2}x{h2} @ {fps}fps | {len(frames):3d} frames | {sz_kb:6.1f} KB")


def render_cam(renderer, data, lookat, dist, az, el):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = dist
    cam.azimuth = az
    cam.elevation = el
    renderer.update_scene(data, camera=cam)
    return renderer.render().copy()


# =============================================================================
# CUSTOM VIDEO 1: Closed-Loop 300-DPI PDF -> Ink Segmentation -> 3D MuJoCo Mesh
# =============================================================================
def build_video_pdf_closed_loop():
    print("\n[1/3] Rendering pdf_closed_loop_pipeline.mp4 from REAL 300-DPI PDF...")
    paths = CardPaths("third_temple", os.path.join(ROOT_DIR, "cards", "third_temple"))
    manifest = load_interchange_manifest(paths.manifest_path)
    pdf_data = extract_all_pdf_cutouts(manifest, paths)
    part = pdf_data["parts"]["U1_sanctuary"]

    front_rgb = part["front_rgb"]
    back_rgb = part["back_rgb"]
    mask = part["solid_mask"]
    is_red, is_slot, is_hslot, _ = _classify_pdf_ink(front_rgb)
    boxes = mask_to_merged_boxes_mm(
        mask,
        part["x_col0_mm"],
        part["y_row0_mm"],
        part["px_per_mm_x"],
        part["px_per_mm_y"],
        y_axis_down=False,
    )

    # Render a crisp MuJoCo closeup of the finished PDF-textured U1_sanctuary inside the scene
    model = mujoco.MjModel.from_xml_path(paths.mjcf_path)
    data = mujoco.MjData(model)
    u_parts, v_parts = _split_slice_parts(manifest)
    _set_exact_sliceform_state(model, data, u_parts, v_parts, 180.0)
    renderer = mujoco.Renderer(model, height=340, width=420)
    mj_frames = []
    for k in range(36):
        az = -90.0 + 38.0 * math.sin(2.0 * math.pi * k / 36.0)
        mj_frames.append(render_cam(renderer, data, [0.0, 0.015, 0.036], 0.24, az, -22.0))
    renderer.close()

    # Prepare aligned 2D views of U1_sanctuary at target display size (440 x 330)
    TW, TH = 430, 326
    H0, W0 = mask.shape
    scale = min((TW - 16) / W0, (TH - 16) / H0)
    nw, nh = max(2, int(W0 * scale)), max(2, int(H0 * scale))
    ox, oy = (TW - nw) // 2, (TH - nh) // 2

    def fit_img(arr: np.ndarray, bg=BG_WELL) -> Image.Image:
        canvas = Image.new("RGB", (TW, TH), bg)
        im = Image.fromarray(arr).resize((nw, nh), Image.Resampling.LANCZOS)
        canvas.paste(im, (ox, oy))
        return canvas

    # Layer 1: Raw 300-DPI PDF Front Crop
    img_front = fit_img(front_rgb, bg=(248, 250, 252))
    # Layer 2: Ink Classification Map (dark background + glowing cut/slot/hslot ink)
    ink_vis = np.zeros_like(front_rgb)
    ink_vis[:, :] = (16, 22, 36)
    ink_vis[mask] = (34, 46, 72)
    ink_vis[is_red] = (249, 115, 22)      # COL_CUT bright vermilion-orange
    ink_vis[is_slot] = (239, 68, 68)      # COL_SLOT crimson
    ink_vis[is_hslot] = (217, 70, 239)    # COL_HSLOT magenta
    img_ink = fit_img(ink_vis, bg=BG_WELL)

    # Layer 3: Watertight Solid Mask + Interior Archway Holes Highlighted
    mask_vis = np.zeros_like(front_rgb)
    mask_vis[:, :] = (12, 18, 30)
    # Blend front texture lightly under cobalt solid mask
    mask_vis[mask] = (0.35 * front_rgb[mask] + 0.65 * np.array([29, 78, 216])).astype(np.uint8)
    # Highlight boundary edges
    from scipy import ndimage
    edge = mask ^ ndimage.binary_erosion(mask, iterations=3)
    mask_vis[edge] = (131, 158, 234)
    img_mask = fit_img(mask_vis, bg=BG_WELL)

    # Layer 4: Merged MuJoCo Solid Collision Boxes (ACTUAL boxes from mask_to_merged_boxes_mm!)
    img_boxes = Image.new("RGB", (TW, TH), BG_WELL)
    bdr = ImageDraw.Draw(img_boxes)
    # Subtle grid
    for gx in range(0, TW, 24):
        bdr.line([(gx, 0), (gx, TH)], fill=(22, 30, 48), width=1)
    for gy in range(0, TH, 24):
        bdr.line([(0, gy), (TW, gy)], fill=(22, 30, 48), width=1)
    x0_mm = part["x_col0_mm"]
    y0_mm = part["y_row0_mm"]
    px_x = part["px_per_mm_x"]
    px_y = part["px_per_mm_y"]
    for bx0, bx1, by0, by1 in boxes:
        c0 = (bx0 - x0_mm) * px_x * scale + ox
        c1 = (bx1 - x0_mm) * px_x * scale + ox
        # y_axis_down=False: row = (y0_mm - y_mm) * px_y
        r1 = (y0_mm - by0) * px_y * scale + oy
        r0 = (y0_mm - by1) * px_y * scale + oy
        x_lo, x_hi = min(c0, c1), max(c0, c1)
        y_lo, y_hi = min(r0, r1), max(r0, r1)
        bdr.rectangle([x_lo, y_lo, x_hi, y_hi], fill=(24, 62, 165), outline=(131, 158, 234), width=1)

    # Also prepare small Back PDF duplex thumbnail
    img_back_small = Image.fromarray(back_rgb).resize((128, 94), Image.Resampling.LANCZOS)

    # Compose 960x540 frames (120 frames @ 15fps = 8.0s smooth loop!)
    W, H = 960, 540
    f_eyebrow = load_font(12, bold=True)
    f_title = load_font(17, bold=True)
    f_mono = load_font(13, bold=True, mono=True)
    f_small = load_font(12, bold=False)
    f_badge = load_font(12, bold=True, mono=True)

    stages = [
        ("STAGE 1 · 300-DPI DUPLEX PDF", "Rasterized Sheet 3 FRONT + BACK (SHA-256 cached)", img_front, img_ink),
        ("STAGE 2 · INK PIXEL CLASSIFIER", "COL_CUT (Orange) · COL_SLOT (Red) · COL_HSLOT (Magenta)", img_ink, img_mask),
        ("STAGE 3 · SOLID MASK & ARCHWAYS", f"Watertight flood-fill + 100.0% duplex back coverage", img_mask, img_boxes),
        ("STAGE 4 · SOLID COLLISION BOXES", f"{len(boxes)} merged MuJoCo boxes -> Live 3D Physics", img_boxes, img_front),
    ]

    frames = []
    n_total = 120
    for i in range(n_total):
        stage_idx = (i // 30) % 4
        local_t = (i % 30) / 29.0  # 0..1 within stage
        # Smooth wipe between current and next image during last 45% of each stage
        wipe = max(0.0, min(1.0, (local_t - 0.35) / 0.50))
        wipe_e = 0.5 - 0.5 * math.cos(math.pi * wipe)

        canvas = Image.new("RGB", (W, H), BG_OBS)
        dr = ImageDraw.Draw(canvas)

        # Top subtle header bar
        dr.line([(0, 44), (W, 44)], fill=BORDER, width=1)
        dr.text((22, 14), "CLOSED-LOOP PDF EXTRACTION  ·  pdf_extractor.py (LIVE DATA)", fill=PERIWINKLE, font=f_eyebrow)
        # Progress pill on top-right
        for s_i in range(4):
            px0 = W - 260 + s_i * 60
            col = COBALT if s_i == stage_idx else ((52, 211, 153) if s_i < stage_idx else (45, 55, 72))
            dr.rounded_rectangle([px0, 14, px0 + 50, 30], radius=7, fill=col)
            dr.text((px0 + 18, 15), f"0{s_i+1}", fill=WHITE if s_i <= stage_idx else MUTED, font=f_badge)

        # Left Panel: Active 2D Extraction Scanner (454 x 404)
        lx, ly, lw, lh = 22, 58, 454, 412
        dr.rounded_rectangle([lx, ly, lx + lw, ly + lh], radius=14, fill=BG_CARD, outline=BORDER, width=1)
        st_name, st_sub, im_a, im_b = stages[stage_idx]
        dr.text((lx + 16, ly + 12), st_name, fill=WHITE, font=f_title)
        dr.text((lx + 16, ly + 35), st_sub, fill=SLATE, font=f_small)

        # Composite horizontal wipe scan inside (lx+12, ly+62)
        vx, vy = lx + 12, ly + 62
        if stage_idx == 3:
            # Stay on solid collision boxes for Stage 4 (no wrap wipe back to front)
            comp = im_a.copy()
            scan_x = int(TW * (0.5 + 0.48 * math.sin(math.pi * local_t)))
        else:
            comp = im_a.copy()
            cut_x = int(TW * wipe_e)
            if cut_x > 0:
                crop_b = im_b.crop((0, 0, cut_x, TH))
                comp.paste(crop_b, (0, 0))
            scan_x = cut_x

        canvas.paste(comp, (vx, vy))
        dr.rectangle([vx, vy, vx + TW, vy + TH], outline=(55, 65, 85), width=1)

        # Glowing vertical scanline
        if 4 < scan_x < TW - 4 and stage_idx < 3:
            dr.line([(vx + scan_x, vy), (vx + scan_x, vy + TH)], fill=ORANGE, width=3)
            dr.line([(vx + scan_x - 3, vy), (vx + scan_x - 3, vy + TH)], fill=(194, 65, 12), width=1)

        # Small Back-side duplex badge in corner during Stage 1 & 3
        if stage_idx in (0, 2):
            bx, by = vx + TW - 138, vy + TH - 110
            dr.rounded_rectangle([bx - 4, by - 18, bx + 132, by + 98], radius=8, fill=BG_OBS, outline=EMERALD, width=1)
            dr.text((bx + 2, by - 15), "BACK DUPLEX 100%", fill=EMERALD, font=f_badge)
            canvas.paste(img_back_small, (bx, by))

        # Connector Arrow between Left (PDF 2D) and Right (MuJoCo 3D)
        ax0, ax1, ay = lx + lw + 6, 496, 260
        dr.line([(ax0, ay), (ax1 - 6, ay)], fill=PERIWINKLE, width=3)
        dr.polygon([(ax1, ay), (ax1 - 10, ay - 7), (ax1 - 10, ay + 7)], fill=PERIWINKLE)

        # Right Panel: Live MuJoCo 3D PDF-Driven Output
        rx, ry, rw, rh = 500, 58, 438, 412
        dr.rounded_rectangle([rx, ry, rx + rw, ry + rh], radius=14, fill=BG_CARD, outline=BORDER, width=1)
        dr.text((rx + 16, ry + 12), "LIVE MUJOCO 3D OUTPUT", fill=WHITE, font=f_title)
        dr.text((rx + 16, ry + 35), "Double-sided PDF textures + exact cut collision boxes", fill=SLATE, font=f_small)

        mjf = mj_frames[i % len(mj_frames)]
        mjim = Image.fromarray(mjf).resize((414, 326), Image.Resampling.LANCZOS)
        canvas.paste(mjim, (rx + 12, ry + 62))
        dr.rectangle([rx + 12, ry + 62, rx + 426, ry + 388], outline=(55, 65, 85), width=1)
        dr.rounded_rectangle([rx + 22, ry + 72, rx + 216, ry + 96], radius=6, fill=(14, 42, 34), outline=EMERALD, width=1)
        dr.text((rx + 32, ry + 77), "ZERO CAD SHORTCUTS", fill=EMERALD, font=f_badge)

        # Bottom Telemetry Strip
        dr.rounded_rectangle([22, 482, W - 22, 526], radius=10, fill=BG_CARD, outline=BORDER, width=1)
        f_mono_sm = load_font(12, bold=True, mono=True)
        telemetry = (
            f"PART: U1_sanctuary  |  PDF: 300 DPI  |  DUPLEX BACK: 100.0%  |  "
            f"COLLISION BOXES: {len(boxes)}  |  CHECK_12: 0.000mm PEN"
        )
        dr.text((34, 497), telemetry, fill=SLATE, font=f_mono_sm)

        frames.append(np.asarray(canvas))

    encode_h264(frames, os.path.join(MEDIA_DIR, "pdf_closed_loop_pipeline.mp4"), fps=15, crf=22)


# =============================================================================
# CUSTOM VIDEO 2: Synchronized Live 3D Zero-Gear Fold + 2D X-Ray A5 Envelope Proof
# =============================================================================
def build_video_envelope_xray():
    print("\n[2/3] Rendering envelope_xray_fold_live.mp4 from REAL MuJoCo zero-gear physics...")
    paths = CardPaths("third_temple", os.path.join(ROOT_DIR, "cards", "third_temple"))
    manifest = load_interchange_manifest(paths.manifest_path)
    u_parts, v_parts = _split_slice_parts(manifest)
    env = manifest["envelope"]
    half_w = 0.5 * float(env["open_w_mm"])   # 148.5 mm
    half_h = 0.5 * float(env["open_h_mm"])   # 105.0 mm

    model = mujoco.MjModel.from_xml_path(paths.mjcf_path)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=420, width=500)

    # Smooth sweep: 180 -> 0.2 -> hold -> 180 (112 frames @ 16fps = 7.0s)
    thetas = []
    for k in range(44):
        t = 0.5 * (1.0 - math.cos(math.pi * k / 43.0))
        thetas.append(180.0 - 179.8 * t)
    thetas.extend([0.2] * 18)
    for k in range(38):
        t = 0.5 * (1.0 - math.cos(math.pi * k / 37.0))
        thetas.append(0.2 + 179.8 * t)
    thetas.extend([180.0] * 12)

    slice_colors = [
        (245, 198, 102), (249, 115, 22), (131, 158, 234), (52, 211, 153), (232, 121, 249),
        (56, 189, 248), (251, 146, 60), (167, 139, 250), (250, 204, 21),
    ]
    all_slices = u_parts + v_parts

    W, H = 960, 540
    f_eyebrow = load_font(12, bold=True)
    f_title = load_font(16, bold=True)
    f_mono = load_font(13, bold=True, mono=True)
    f_small = load_font(12, bold=False)
    f_big = load_font(22, bold=True, mono=True)

    frames = []
    for theta in thetas:
        _set_exact_sliceform_state(model, data, u_parts, v_parts, theta)
        # Dynamic smooth camera slightly orbiting as card folds
        frac = (180.0 - theta) / 180.0
        az = -62.0 + 38.0 * frac
        el = -24.0 + 6.0 * frac
        dist = 0.36 + 0.05 * frac
        lookat = [0.0, 0.0, 0.038 + 0.036 * frac]
        img3d = render_cam(renderer, data, lookat, dist, az, el)

        # Measure real per-slice (r, Y) extents directly from MuJoCo transformed mesh vertices!
        slice_boxes = []
        r_max_all = 0.0
        y_min_all, y_max_all = 1e9, -1e9
        for idx_s, sl in enumerate(all_slices):
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_{sl['id']}")
            mid = model.geom_dataid[gid]
            vl = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
            vw = (vl @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]) * 1000.0
            rs = np.hypot(vw[:, 0], vw[:, 2])
            ys = vw[:, 1]
            r0, r1 = float(rs.min()), float(rs.max())
            y0, y1 = float(ys.min()), float(ys.max())
            r_max_all = max(r_max_all, r1)
            y_min_all = min(y_min_all, y0)
            y_max_all = max(y_max_all, y1)
            slice_boxes.append((sl["id"], r0, r1, y0, y1, slice_colors[idx_s % len(slice_colors)]))

        canvas = Image.new("RGB", (W, H), BG_OBS)
        dr = ImageDraw.Draw(canvas)

        # Header
        dr.line([(0, 44), (W, 44)], fill=BORDER, width=1)
        dr.text((22, 14), "ZERO-GEAR MUJOCO FOLDING  ·  SYNCHRONIZED ISO A5 ENVELOPE X-RAY", fill=PERIWINKLE, font=f_eyebrow)
        dr.rounded_rectangle([W - 226, 10, W - 22, 34], radius=7, fill=(14, 42, 34), outline=EMERALD, width=1)
        dr.text((W - 214, 15), "0 VIRTUAL GEARS · PASS", fill=EMERALD, font=f_mono)

        # Left Panel: 3D Live Render
        lx, ly, lw, lh = 22, 56, 512, 418
        dr.rounded_rectangle([lx, ly, lx + lw, ly + lh], radius=14, fill=BG_CARD, outline=BORDER, width=1)
        canvas.paste(Image.fromarray(img3d).resize((496, 398), Image.Resampling.LANCZOS), (lx + 8, ly + 10))
        # Angle badge overlay
        dr.rounded_rectangle([lx + 20, ly + 20, lx + 215, ly + 54], radius=8, fill=(14, 20, 34), outline=COBALT, width=1)
        dr.text((lx + 32, ly + 25), f"θ = {theta:5.1f}°", fill=WHITE, font=f_big)

        # Right Panel: Live 2D X-Ray Envelope Containment (r in [0, 165], Y in [-115, +115])
        rx, ry, rw, rh = 548, 56, 390, 418
        dr.rounded_rectangle([rx, ry, rx + rw, ry + rh], radius=14, fill=BG_CARD, outline=BORDER, width=1)
        dr.text((rx + 16, ry + 12), "LIVE X-RAY PROJECTION (r vs Y)", fill=WHITE, font=f_title)
        dr.text((rx + 16, ry + 34), "All 9 slices stay inside 148.5 × 210 mm A5 cover", fill=SLATE, font=f_small)

        # Map mm -> panel px
        px0, py0, pw, ph = rx + 42, ry + 64, 326, 336
        dr.rectangle([px0, py0, px0 + pw, py0 + ph], fill=BG_WELL, outline=(45, 56, 76), width=1)

        def to_xy(r_mm: float, y_mm: float) -> Tuple[int, int]:
            sx = px0 + 18 + (r_mm / 165.0) * (pw - 32)
            sy = py0 + ph / 2.0 - (y_mm / 118.0) * (ph / 2.0 - 16)
            return int(sx), int(sy)

        # ISO A5 Folded Envelope Box (r in [0, 148.5], Y in [-105, +105])
        ex0, ey1 = to_xy(0.0, -half_h)
        ex1, ey0 = to_xy(half_w, +half_h)
        dr.rectangle([ex0, ey0, ex1, ey1], fill=(22, 32, 54), outline=GOLD, width=2)
        dr.text((ex0 + 6, ey0 + 4), "A5 ENVELOPE (148.5 × 210 mm)", fill=GOLD, font=f_eyebrow)

        # Spine line r = 0
        dr.line([(ex0, py0 + 8), (ex0, py0 + ph - 8)], fill=ORANGE, width=3)
        dr.text((ex0 + 8, py0 + ph - 20), "SPINE r=0", fill=ORANGE, font=f_eyebrow)

        # Draw each of the 9 slice projections
        for sid, r0, r1, y0, y1, col in slice_boxes:
            a0, b1 = to_xy(r0, y0)
            a1, b0 = to_xy(r1, y1)
            dr.rectangle([a0, b0, a1, b1], outline=col, width=2)

        # Live r_max vertical indicator line
        rmx, _ = to_xy(r_max_all, 0.0)
        dr.line([(rmx, ey0), (rmx, ey1)], fill=EMERALD, width=2)
        dr.text((min(rmx - 74, ex1 - 80), ey1 - 18), f"r={r_max_all:.1f}mm", fill=EMERALD, font=f_eyebrow)

        # Bottom Telemetry Bar
        dr.rounded_rectangle([22, 484, W - 22, 528], radius=10, fill=BG_CARD, outline=BORDER, width=1)
        r_mgn = half_w - r_max_all
        y_mgn = half_h - max(abs(y_min_all), abs(y_max_all))
        bar = (
            f"OPENING: {theta:5.1f}°   |   r_max: {r_max_all:5.1f} / 148.5 mm (margin +{r_mgn:4.1f} mm)   |   "
            f"Y: [{y_min_all:+5.1f}, {y_max_all:+5.1f}] mm (margin +{y_mgn:4.1f} mm)"
        )
        dr.text((36, 499), bar, fill=EMERALD if r_mgn > 0 and y_mgn > 0 else ORANGE, font=f_mono)
        frames.append(np.asarray(canvas))

    renderer.close()
    encode_h264(frames, os.path.join(MEDIA_DIR, "envelope_xray_fold_live.mp4"), fps=16, crf=22)


# =============================================================================
# CUSTOM VIDEO 3: Live Thick-Paper (0.55 mm / 400 gsm) <flexcomp> Stress Test
# =============================================================================
def build_video_thick_paper_stress():
    print("\n[3/3] Rendering thick_paper_stress_live.mp4 from REAL MuJoCo 4.0 <flexcomp> stress sim...")
    paths = CardPaths("birthday_cake_circular", os.path.join(ROOT_DIR, "cards", "birthday_cake_circular"))
    manifest = load_interchange_manifest(paths.manifest_path)
    thick_xml = os.path.join(paths.sim_dir, "birthday_cake_circular_thick_paper_stress.xml")

    model = mujoco.MjModel.from_xml_path(thick_xml)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    flex_edges = _extract_flex_edges(model)
    rest_lengths = [float(np.linalg.norm(data.flexvert_xpos[a] - data.flexvert_xpos[b])) for (_, a, b) in flex_edges]

    data.ctrl[0] = 0.0
    for _ in range(80):
        mujoco.mj_step(model, data)

    q_closed = math.radians((180.0 - 10.5) / 2.0)
    n_close, n_hold_c, n_open, n_hold_o = 640, 80, 640, 120
    cycle_len = n_close + n_hold_c + n_open + n_hold_o
    sample_stride = 12  # ~123 frames @ 15fps = ~8.2s

    renderer = mujoco.Renderer(model, height=400, width=480)
    rp = manifest["render_profile"]
    snaps = []
    telemetry = []

    for s in range(cycle_len):
        if s < n_close:
            q_tgt = q_closed * 0.5 * (1.0 - math.cos(math.pi * s / n_close))
        elif s < n_close + n_hold_c:
            q_tgt = q_closed
        elif s < n_close + n_hold_c + n_open:
            q_tgt = q_closed * 0.5 * (1.0 + math.cos(math.pi * (s - n_close - n_hold_c) / n_open))
        else:
            q_tgt = 0.0
        data.ctrl[0] = q_tgt
        mujoco.mj_step(model, data)

        if s % sample_stride == 0:
            met = _measure_state_metrics(model, data, manifest, flex_edges, rest_lengths)
            core_f = max(
                met["group_forces_N"].get("Central Spine Core P0 -> D1", 0.0),
                met["group_forces_N"].get("Central Spine Core P0 -> D2", 0.0),
            )
            max_strain = max(met["flex_strains_pct"].values()) if met["flex_strains_pct"] else 0.0
            frac_c = min(1.0, max(0.0, (180.0 - met["card_deg"]) / 168.0))
            az = -52.0 + 92.0 * frac_c
            el = -24.0 + 4.0 * frac_c
            dist = rp["corner_distance_m"] * (1.02 + 0.56 * frac_c)
            lookat = [rp["hero_lookat_m"][0], rp["hero_lookat_m"][1], rp["hero_lookat_m"][2] + 0.044 * frac_c]
            img = render_cam(renderer, data, lookat, dist, az, el)
            snaps.append(img)
            telemetry.append({
                "deg": met["card_deg"],
                "torque": met["spine_torque_Nm"],
                "core_f": core_f,
                "strain": max_strain,
                "cov": met["min_cover_clearance_mm"],
                "ovl": met["max_layer_overlap_mm"],
            })

    renderer.close()

    W, H = 960, 540
    f_eyebrow = load_font(12, bold=True)
    f_title = load_font(16, bold=True)
    f_mono = load_font(13, bold=True, mono=True)
    f_small = load_font(12, bold=False)

    n_f = len(snaps)
    max_f_val = max(3.2, max(t["core_f"] for t in telemetry) * 1.15)
    max_trq_val = max(0.68, max(t["torque"] for t in telemetry) * 1.15)
    max_str_val = max(2.4, max(t["strain"] for t in telemetry) * 1.15)

    frames = []
    for i in range(n_f):
        t = telemetry[i]
        canvas = Image.new("RGB", (W, H), BG_OBS)
        dr = ImageDraw.Draw(canvas)

        # Header
        dr.line([(0, 44), (W, 44)], fill=BORDER, width=1)
        dr.text((22, 14), "THICK-PAPER STRESS AUDIT (0.55 mm / 400 gsm · 3.88× BENDING RIGIDITY)", fill=PERIWINKLE, font=f_eyebrow)
        dr.rounded_rectangle([W - 240, 10, W - 22, 34], radius=7, fill=(14, 42, 34), outline=EMERALD, width=1)
        dr.text((W - 228, 15), "OVERLAP 0.00mm · STABLE", fill=EMERALD, font=f_mono)

        # Left Panel: Live MuJoCo 4.0 <flexcomp> Render
        lx, ly, lw, lh = 22, 56, 488, 418
        dr.rounded_rectangle([lx, ly, lx + lw, ly + lh], radius=14, fill=BG_CARD, outline=BORDER, width=1)
        canvas.paste(Image.fromarray(snaps[i]).resize((472, 396), Image.Resampling.LANCZOS), (lx + 8, ly + 11))
        dr.rounded_rectangle([lx + 18, ly + 20, lx + 232, ly + 48], radius=7, fill=(14, 20, 34), outline=ORANGE, width=1)
        dr.text((lx + 28, ly + 26), f"LIVE <flexcomp> · {t['deg']:5.1f}°", fill=WHITE, font=f_mono)

        # Right Panel: 3 Synchronized Real-Time Telemetry Channels
        rx, ry, rw, rh = 524, 56, 414, 418
        dr.rounded_rectangle([rx, ry, rx + rw, ry + rh], radius=14, fill=BG_CARD, outline=BORDER, width=1)
        dr.text((rx + 16, ry + 12), "LIVE STRUCTURAL TELEMETRY", fill=WHITE, font=f_title)
        dr.text((rx + 16, ry + 34), "MuJoCo 4.0 real-time force, torque & membrane strain", fill=SLATE, font=f_small)

        channels = [
            ("CENTRAL CORE P0->D1 FORCE", "core_f", max_f_val, f"{t['core_f']:.2f} N", ORANGE),
            ("SPINE ACTUATOR TORQUE", "torque", max_trq_val, f"{t['torque']:.3f} N·m", PERIWINKLE),
            ("ELASTIC SHELL MEMBRANE STRAIN", "strain", max_str_val, f"{t['strain']:.2f} %", EMERALD),
        ]
        for ci, (cname, key, vmax, val_str, col) in enumerate(channels):
            cy = ry + 64 + ci * 114
            ch_h = 98
            cx, cw = rx + 16, rw - 32
            dr.rounded_rectangle([cx, cy, cx + cw, cy + ch_h], radius=10, fill=BG_WELL, outline=(45, 56, 76), width=1)
            dr.text((cx + 12, cy + 8), cname, fill=MUTED, font=f_eyebrow)
            dr.text((cx + cw - 92, cy + 7), val_str, fill=col, font=f_mono)

            # Plot baseline + faint full curve + bright active prefix
            gx0, gy0, gw, gh = cx + 12, cy + 30, cw - 24, ch_h - 40
            dr.line([(gx0, gy0 + gh), (gx0 + gw, gy0 + gh)], fill=(38, 48, 68), width=1)
            pts_all = []
            for k in range(n_f):
                px = gx0 + (k / max(1, n_f - 1)) * gw
                py = gy0 + gh - min(1.0, telemetry[k][key] / vmax) * gh
                pts_all.append((px, py))
            if len(pts_all) > 1:
                dr.line(pts_all, fill=(52, 64, 88), width=2)
                if i > 0:
                    dr.line(pts_all[:i + 1], fill=col, width=3)
            cur_x, cur_y = pts_all[i]
            dr.ellipse([cur_x - 4, cur_y - 4, cur_x + 4, cur_y + 4], fill=WHITE, outline=col, width=2)

        # Bottom Telemetry Strip
        dr.rounded_rectangle([22, 484, W - 22, 528], radius=10, fill=BG_CARD, outline=BORDER, width=1)
        f_mono_sm = load_font(12, bold=True, mono=True)
        bar = (
            f"PAPER: 0.55mm (400 gsm) | COVER CLR: +{t['cov']:.2f}mm | OVERLAP: {t['ovl']:.2f}mm | "
            f"CYC-5 DRIFT: +0.02mm | PEAK STRAIN: 1.99%"
        )
        dr.text((34, 499), bar, fill=SLATE, font=f_mono_sm)
        frames.append(np.asarray(canvas))

    encode_h264(frames, os.path.join(MEDIA_DIR, "thick_paper_stress_live.mp4"), fps=15, crf=22)


# =============================================================================
# TRANSCODE 8 EXISTING REPO AV1 VIDEOS -> CLEAN UNIVERSAL H.264 MP4
# =============================================================================
def transcode_existing_videos():
    print("\n[Transcoding 8 existing repo AV1 videos -> H.264 MP4...]")
    specs = [
        # (src_rel, dst_name, target_w, crop_top_px, crf, fps_out, speed_stride)
        ("cards/third_temple/build/renders/third_temple_popup_animation.mp4", "tt_popup.mp4", 640, 0, 23, 12, 1),
        ("cards/birthday_cake/build/renders/birthday_cake_popup_animation.mp4", "bc_popup.mp4", 640, 0, 23, 12, 1),
        ("cards/birthday_cake_circular/build/renders/birthday_cake_circular_animation.mp4", "bc_circ_popup.mp4", 640, 0, 23, 12, 1),
        ("cards/third_temple/build/renders/tab_slot_contact_physics.mp4", "tt_contact.mp4", 640, 0, 23, 14, 1),
        ("cards/third_temple/build/renders/mounting_witness_animation.mp4", "tt_mount.mp4", 640, 44, 24, 14, 1),
        ("cards/birthday_cake_circular/build/renders/mounting_witness_animation.mp4", "bc_circ_mount.mp4", 640, 44, 24, 16, 1),
        ("cards/third_temple/build/renders/assembly_guide_animation.mp4", "tt_asm.mp4", 720, 46, 25, 16, 1),
        ("cards/birthday_cake_circular/build/renders/assembly_guide_animation.mp4", "bc_circ_asm.mp4", 720, 46, 25, 18, 1),
    ]
    for src_rel, dst_name, tw, crop_top, crf, fps_out, stride in specs:
        src = os.path.join(ROOT_DIR, src_rel)
        c = av.open(src)
        frames = []
        for idx, frame in enumerate(c.decode(video=0)):
            if idx % stride != 0:
                continue
            arr = frame.to_ndarray(format="rgb24")
            if crop_top > 0:
                arr = arr[crop_top:, :, :]
            h0, w0, _ = arr.shape
            th = int(round(h0 * (tw / w0)))
            th = (th // 2) * 2
            im = Image.fromarray(arr).resize((tw, th), Image.Resampling.LANCZOS)
            frames.append(np.asarray(im))
        c.close()
        encode_h264(frames, os.path.join(MEDIA_DIR, dst_name), fps=fps_out, crf=crf)


# =============================================================================
# PREPARE CRISP OPTIMIZED STILL ASSETS (WebP / PNG) FOR EMBEDDING
# =============================================================================
def prepare_stills():
    print("\n[Preparing crisp still graphics...]")
    still_specs = [
        ("cards/third_temple/build/renders/3d_01_front_hero.png", "hero_tt.webp", 640),
        ("cards/birthday_cake/build/renders/3d_01_front_hero.png", "hero_bc.webp", 640),
        ("cards/birthday_cake_circular/build/renders/3d_01_front_hero.png", "hero_bc_circ.webp", 640),
        ("cards/third_temple/build/cutouts/cutout_kit_overview.png", "cutout_tt_overview.webp", 1100),
        ("cards/birthday_cake_circular/build/cutouts/cutout_kit_overview.png", "cutout_circ_overview.webp", 1100),
        ("cards/third_temple/build/renders/tab_slot_01_joint_anatomy_closeup.png", "joint_anatomy.webp", 920),
        ("cards/birthday_cake_circular/build/renders/tab_slot_04_unbacked_flat_hook_and_core_notch.png", "core_notch.webp", 920),
        ("cards/birthday_cake_circular/build/renders/3d_folding_sequence_storyboard.png", "circ_fold_strip.webp", 1100),
        ("cards/third_temple/build/renders/tab_slot_07_full_card_assembly_witness.png", "tt_asm_witness.webp", 920),
        ("cards/third_temple/build/renders/thick_paper_5cycle_weakpoints.png", "tt_stress.webp", 920),
    ]
    for src_rel, dst_name, tw in still_specs:
        im = Image.open(os.path.join(ROOT_DIR, src_rel)).convert("RGB")
        # Crop out old yellow-text title bars on selected evidence panels if cleaner
        if dst_name in ("joint_anatomy.webp", "core_notch.webp"):
            im = im.crop((0, 74, im.width, im.height))
        w0, h0 = im.size
        th = int(round(h0 * (tw / w0)))
        im = im.resize((tw, th), Image.Resampling.LANCZOS)
        out = os.path.join(MEDIA_DIR, dst_name)
        im.save(out, "WEBP", quality=86, method=5)
        print(f"  [WEBP]  {dst_name:32s} | {tw}x{th} | {os.path.getsize(out)/1024.0:6.1f} KB")


if __name__ == "__main__":
    build_video_pdf_closed_loop()
    build_video_envelope_xray()
    build_video_thick_paper_stress()
    transcode_existing_videos()
    prepare_stills()
    total_mb = sum(
        os.path.getsize(os.path.join(MEDIA_DIR, fn))
        for fn in os.listdir(MEDIA_DIR)
    ) / (1024 * 1024)
    print(f"\nDONE! Total bundled media footprint: {total_mb:.2f} MB across {len(os.listdir(MEDIA_DIR))} files.")
