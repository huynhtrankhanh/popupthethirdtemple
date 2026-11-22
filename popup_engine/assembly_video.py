"""Uniform Card-Agnostic 3D Step-by-Step Assembly Video & Storyboard Pipeline (`popup_engine`).

Consumes ONLY `build/design_manifest.json` + existing 3D textured OBJ meshes in `build/meshes/` & `build/processed/`
to render an explicit, zero-bend, glue-free step-by-step 3D assembly animation (`assembly_guide_animation.mp4`)
and 6-panel visual storyboard (`assembly_guide_storyboard.png`) for ANY card in the platform.

Supports both mechanisms seamlessly:
  - Interlocking panel grids (`diagonal_sliceform_45`):
      1. Open Base Spread -> 2. Zero-Bend Drop & Slide Base Panels U1 & V1 ->
      3. Interlock Upper Panels (U2..Un + V2..Vm straight vertical slide) ->
      4. Lower Upper Frame onto Base Cradle -> 5. 360° Completed Inspection Orbit
  - Smooth round nested cylinders (`deformable_cylinders_180`):
      1. Open Base Spread -> 2. Mount Base Round Drum C1 (L/R) & Circular Top D1 (Drop & +4mm Slide) ->
      3. Mount Layer 2 Drum C2 & Circular Top D2 -> 4. Mount Round Candle C3 & Drop/Slide Central Core F1 ->
      5. 360° Completed Inspection Orbit
"""

import math
import os
from typing import Dict, List, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from popup_engine.schema import CardPaths, load_interchange_manifest
from popup_engine.video import encode_av1_video


def _mm(v: float) -> float:
    return v / 1000.0


def _ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 0.5 * (1.0 - math.cos(math.pi * t))


def _load_hud_fonts():
    try:
        f_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 22)
        f_step = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
        f_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except Exception:
        f_title = f_step = f_sub = ImageFont.load_default()
    return f_title, f_step, f_sub


def _annotate_frame(rgb: np.ndarray, card_title: str, step_badge: str, caption: str, fonts) -> np.ndarray:
    """Overlay clean, consumer-friendly top & bottom assembly HUD bars (zero internal IP jargon)."""
    f_title, f_step, f_sub = fonts
    im = Image.fromarray(rgb)
    w, h = im.size
    draw = ImageDraw.Draw(im)
    # Top title banner
    draw.rectangle([0, 0, w, 46], fill=(16, 22, 38))
    draw.line([(0, 46), (w, 46)], fill=(214, 178, 92), width=2)
    draw.text((16, 10), card_title, fill=(244, 220, 156), font=f_title)
    # Bottom instruction bar
    draw.rectangle([0, h - 62, w, h], fill=(16, 22, 38))
    draw.line([(0, h - 62), (w, h - 62)], fill=(214, 178, 92), width=2)
    draw.text((16, h - 54), step_badge, fill=(146, 232, 176), font=f_step)
    draw.text((16, h - 28), caption, fill=(224, 230, 242), font=f_sub)
    return np.array(im)


def _render_cam(renderer, data, lookat, dist, az, el) -> np.ndarray:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = dist
    cam.azimuth = az
    cam.elevation = el
    renderer.update_scene(data, camera=cam)
    return renderer.render().copy()


def _save_storyboard(panels: List[Tuple[str, np.ndarray]], banner: str, out_path: str):
    if not panels:
        return
    try:
        f_t = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 26)
        f_c = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 19)
    except Exception:
        f_t = f_c = ImageFont.load_default()
    tw, th = 640, 480
    n_cols = 3
    n_rows = max(1, math.ceil(len(panels) / n_cols))
    board = Image.new("RGB", (tw * n_cols + 32, th * n_rows + 104), (14, 18, 30))
    bd = ImageDraw.Draw(board)
    bb = bd.textbbox((0, 0), banner, font=f_t)
    if (bb[2] - bb[0]) > (board.width - 44):
        try:
            f_t = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 21)
        except Exception:
            pass
    bd.text((22, 24), banner, fill=(242, 218, 152), font=f_t)
    for idx, (lbl, arr) in enumerate(panels[: n_cols * n_rows]):
        rr, cc = divmod(idx, n_cols)
        x0 = 8 + cc * (tw + 8)
        y0 = 86 + rr * (th + 8)
        board.paste(Image.fromarray(arr).resize((tw, th), Image.Resampling.LANCZOS), (x0, y0))
        bd.rectangle([x0, y0, x0 + tw, y0 + 34], fill=(16, 22, 38))
        bd.text((x0 + 10, y0 + 6), lbl, fill=(154, 228, 176), font=f_c)
    board.save(out_path)


def _run_sliceform_assembly_video(manifest: dict, paths: CardPaths) -> str:
    proc_dir = paths.processed_dir
    mesh_dir = paths.meshes_dir
    kin = manifest["kinematics"]
    origin_y = float(kin["origin_y_mm"])
    rp = manifest["render_profile"]
    u_parts = sorted([p for p in manifest["parts"] if p.get("family") == "U"], key=lambda p: p["index"])
    v_parts = sorted([p for p in manifest["parts"] if p.get("family") == "V"], key=lambda p: p["index"])
    all_slices = u_parts + v_parts

    s2 = math.sqrt(0.5)
    u_dir = np.array([-s2, +s2, 0.0])  # direction along U slice (135 deg)
    v_dir = np.array([+s2, +s2, 0.0])  # direction along V slice (45 deg)

    asset_lines = [
        '    <texture type="skybox" builtin="gradient" rgb1="0.10 0.14 0.24" rgb2="0.03 0.04 0.08" width="512" height="512"/>',
        '    <texture name="tex_table" type="2d" builtin="checker" rgb1="0.17 0.14 0.12" rgb2="0.15 0.12 0.10" width="512" height="512"/>',
        '    <material name="mat_table" texture="tex_table" texrepeat="12 12" reflectance="0.06" specular="0.18" shininess="0.15"/>',
        f'    <texture name="tex_spread_L" type="2d" file="{proc_dir}/mj_spread_L.png"/>',
        f'    <texture name="tex_spread_R" type="2d" file="{proc_dir}/mj_spread_R.png"/>',
        '    <material name="mat_spread_L" texture="tex_spread_L" specular="0.05" shininess="0.05" reflectance="0.0"/>',
        '    <material name="mat_spread_R" texture="tex_spread_R" specular="0.05" shininess="0.05" reflectance="0.0"/>',
        f'    <mesh name="mesh_base_L" file="{mesh_dir}/base_page_L.obj"/>',
        f'    <mesh name="mesh_base_R" file="{mesh_dir}/base_page_R.obj"/>',
    ]
    body_lines = []
    home_pos: Dict[str, np.ndarray] = {}
    mocap_idx: Dict[str, int] = {}

    for sl in all_slices:
        cid = sl["id"]
        asset_lines.append(f'    <texture name="tex_{cid}" type="2d" file="{proc_dir}/mj_{cid}.png"/>')
        asset_lines.append(f'    <material name="mat_{cid}" texture="tex_{cid}" specular="0.05" shininess="0.05" reflectance="0.0"/>')
        asset_lines.append(f'    <mesh name="mesh_{cid}" file="{mesh_dir}/slice_{cid}.obj"/>')
        gp = float(sl["grid_pos_mm"])
        if sl["family"] == "U":
            hp = np.array([_mm(gp * v_dir[0]), _mm(origin_y + gp * v_dir[1]), 0.0])
            euler = "0 0 135"
        else:
            hp = np.array([_mm(gp * u_dir[0]), _mm(origin_y + gp * u_dir[1]), 0.0])
            euler = "0 0 45"
        home_pos[cid] = hp
        mocap_idx[cid] = len(mocap_idx)
        body_lines.append(
            f'    <body name="asm_{cid}" mocap="true" pos="{hp[0]:.6f} {hp[1]:.6f} {hp[2]:.6f}" euler="{euler}">\n'
            f'      <geom name="g_{cid}" type="mesh" mesh="mesh_{cid}" material="mat_{cid}" contype="0" conaffinity="0"/>\n'
            f'    </body>'
        )

    xml_path = os.path.join(paths.sim_dir, "assembly_guide_scene.xml")
    xml = f"""<mujoco model="{manifest['card_id']}_assembly_guide">
  <compiler angle="degree" coordinate="local"/>
  <visual>
    <global offwidth="960" offheight="720" fovy="38"/>
    <headlight ambient="0.38 0.36 0.34" diffuse="0.36 0.34 0.30" specular="0.08 0.08 0.08"/>
    <rgba haze="0.06 0.08 0.14 1"/>
  </visual>
  <asset>
{chr(10).join(asset_lines)}
  </asset>
  <worldbody>
    <light pos="0.28 0.28 0.44" dir="-0.50 -0.50 -0.75" directional="true" diffuse="0.72 0.67 0.58" castshadow="true"/>
    <light pos="-0.30 -0.25 0.34" dir="0.55 0.48 -0.62" directional="true" diffuse="0.32 0.36 0.46" castshadow="false"/>
    <geom name="table_floor" type="plane" pos="0 0 -0.0020" size="1.5 1.5 0.01" material="mat_table" contype="0" conaffinity="0"/>
    <geom name="geom_base_L" type="mesh" mesh="mesh_base_L" material="mat_spread_L" contype="0" conaffinity="0"/>
    <geom name="geom_base_R" type="mesh" mesh="mesh_base_R" material="mat_spread_R" contype="0" conaffinity="0"/>
{chr(10).join(body_lines)}
  </worldbody>
</mujoco>
"""
    with open(xml_path, "w") as f:
        f.write(xml)

    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=720, width=960)
    fonts = _load_hud_fonts()
    card_title = f"{rp['banner_title']}  |  Zero-Bend Assembly Guide"
    ctr = list(rp["hero_lookat_m"])
    dist = float(rp["corner_distance_m"]) * 1.12
    hide = np.array([0.0, 0.0, 2.5])

    u1_id = u_parts[0]["id"]
    v1_id = v_parts[0]["id"]
    u_upper = [p["id"] for p in u_parts[1:]]
    v_upper = [p["id"] for p in v_parts[1:]]
    slide_u = -_mm(5.0) * u_dir  # pre-slide offset (-5 mm back toward spine)
    slide_v = -_mm(5.0) * v_dir

    frames: List[np.ndarray] = []
    sb_panels: List[Tuple[str, np.ndarray]] = []

    def set_poses(offsets: Dict[str, np.ndarray]):
        for cid, midx in mocap_idx.items():
            if cid in offsets:
                data.mocap_pos[midx] = home_pos[cid] + offsets[cid]
            else:
                data.mocap_pos[midx] = hide
        mujoco.mj_forward(model, data)

    def push_frame(step_badge: str, caption: str, az: float, el: float, d_scale: float = 1.0, save_sb: str = ""):
        raw = _render_cam(renderer, data, ctr, dist * d_scale, az, el)
        if save_sb:
            sb_panels.append((save_sb, raw.copy()))
        frames.append(_annotate_frame(raw, card_title, step_badge, caption, fonts))

    # Stage 0: Open Base Spread (Sheet 1)
    set_poses({})
    for k in range(10):
        push_frame("STEP 0 — OPEN BASE SPREAD (SHEET 1)",
                   "Lay Sheet 1 flat with its 4 precision base lock slots ready (100% glue-free, zero bending).",
                   -110.0 + 1.0 * k, -26.0, save_sb="1. Base Spread Ready" if k == 5 else "")

    # Stage 1A: Drop & +5 mm Slide Base Panel U1
    for k in range(22):
        t = _ease(k / 13.0) if k <= 13 else 1.0
        ts = _ease((k - 13) / 8.0) if k > 13 else 0.0
        off_u1 = (1.0 - ts) * slide_u + np.array([0.0, 0.0, _mm(65.0) * (1.0 - t)])
        set_poses({u1_id: off_u1})
        cap = "Drop U1 straight down into Sheet 1's slots (zero bending!)" if k <= 13 else "Slide U1 +5 mm away from spine to lock tabs underneath."
        push_frame("STEP 1A — MOUNT BASE PANEL U1", cap, -100.0 + 0.5 * k, -24.0,
                   save_sb="2. Drop & Slide Base U1" if k == 10 else "")

    # Stage 1B: Drop & +5 mm Slide Base Panel V1
    for k in range(22):
        t = _ease(k / 13.0) if k <= 13 else 1.0
        ts = _ease((k - 13) / 8.0) if k > 13 else 0.0
        off_v1 = (1.0 - ts) * slide_v + np.array([0.0, 0.0, _mm(65.0) * (1.0 - t)])
        set_poses({u1_id: np.zeros(3), v1_id: off_v1})
        cap = "Drop V1 straight down into Sheet 1's right-hand slots (zero bending!)" if k <= 13 else "Slide V1 +5 mm away from spine to lock base cradle."
        push_frame("STEP 1B — MOUNT BASE PANEL V1", cap, -89.0 - 0.5 * k, -24.0,
                   save_sb="3. Lock Base Cradle U1 + V1" if k == 20 else "")

    # Stage 2: Pre-Interlock Upper Panels (U2..Un stand above cradle, V2..Vm slide straight DOWN into half-slots)
    lift_grid = np.array([0.0, 0.0, _mm(52.0)])
    for k in range(16):
        t = _ease(k / 15.0)
        poses = {u1_id: np.zeros(3), v1_id: np.zeros(3)}
        for uid in u_upper:
            poses[uid] = lift_grid + np.array([0.0, 0.0, _mm(45.0) * (1.0 - t)])
        set_poses(poses)
        push_frame("STEP 2A — ALIGN UPPER PANELS",
                   f"Hold upper panels ({len(u_upper)} flat pieces, no tabs!) upright above the base cradle.",
                   -100.0, -22.0, d_scale=1.12)

    for k in range(20):
        t = _ease(k / 19.0)
        poses = {u1_id: np.zeros(3), v1_id: np.zeros(3)}
        for uid in u_upper:
            poses[uid] = lift_grid
        for vid in v_upper:
            poses[vid] = lift_grid + np.array([0.0, 0.0, _mm(65.0) * (1.0 - t)])
        set_poses(poses)
        push_frame("STEP 2B — SLIDE CROSS-PANELS STRAIGHT DOWN",
                   f"Lower cross-panels ({len(v_upper)} flat pieces) straight into the half-slots (zero bending!).",
                   -100.0 - 0.6 * k, -22.0, d_scale=1.12,
                   save_sb="4. Slide Upper Half-Slots" if k == 10 else "")

    # Stage 3: Gravity-Drop Upper Frame straight down onto U1 + V1 Base Cradle (Locks everything!)
    for k in range(22):
        t = _ease(k / 18.0)
        z_cur = lift_grid * (1.0 - t)
        poses = {u1_id: np.zeros(3), v1_id: np.zeros(3)}
        for pid in u_upper + v_upper:
            poses[pid] = z_cur
        set_poses(poses)
        push_frame("STEP 3 — LOWER ASSEMBLED FRAME ONTO BASE CRADLE",
                   "Lower the interlocked upper frame straight down onto U1 + V1 — locks the entire structure!",
                   -112.0 - 0.8 * k, -22.0, d_scale=1.12 - 0.12 * t,
                   save_sb="5. Gravity-Drop Lock onto Base" if k == 10 else "")

    # Stage 4: 360° Completed Inspection Orbit
    set_poses({sl["id"]: np.zeros(3) for sl in all_slices})
    for k in range(36):
        az = -130.0 + 360.0 * k / 36.0
        el = -21.0 - 5.0 * math.sin(2.0 * math.pi * k / 36.0)
        push_frame("COMPLETE — 100% GLUE-FREE & ZERO-BEND POP-UP CARD",
                   "Folds completely flat inside the A5 cover sleeve and opens smoothly to 180°.",
                   az, el, d_scale=0.95,
                   save_sb="6. Complete 180° Pop-Up" if k == 2 else "")

    vid_path = os.path.join(paths.renders_dir, "assembly_guide_animation.mp4")
    encode_av1_video(frames, vid_path, fps=14, crf=28, preset=8)
    _save_storyboard(sb_panels, f"{rp['banner_title']} — Step-by-Step Zero-Bend Assembly Storyboard",
                     os.path.join(paths.renders_dir, "assembly_guide_storyboard.png"))
    sz_kb = os.path.getsize(vid_path) / 1024.0
    print(f"  [{manifest['card_id']}] Rendered assembly guide AV1 MP4 ({len(frames)} frames, {sz_kb:.1f} KB) + storyboard.")
    return vid_path


def _run_cylinder_assembly_video(manifest: dict, paths: CardPaths) -> str:
    proc_dir = paths.processed_dir
    mesh_dir = paths.meshes_dir
    kin = manifest["kinematics"]
    origin_y = float(kin.get("origin_y_mm", 0.0))
    layers = sorted(kin["cylinder_layers"], key=lambda l: l["index"])
    fl = kin.get("flame_topper")
    rp = manifest["render_profile"]
    t_paper = float(manifest["envelope"]["paper_thickness_mm"])

    asset_lines = [
        '    <texture type="skybox" builtin="gradient" rgb1="0.10 0.14 0.24" rgb2="0.03 0.04 0.08" width="512" height="512"/>',
        '    <texture name="tex_table" type="2d" builtin="checker" rgb1="0.17 0.14 0.12" rgb2="0.15 0.12 0.10" width="512" height="512"/>',
        '    <material name="mat_table" texture="tex_table" texrepeat="12 12" reflectance="0.06" specular="0.18" shininess="0.15"/>',
        f'    <texture name="tex_spread_L" type="2d" file="{proc_dir}/mj_spread_L.png"/>',
        f'    <texture name="tex_spread_R" type="2d" file="{proc_dir}/mj_spread_R.png"/>',
        '    <material name="mat_spread_L" texture="tex_spread_L" specular="0.05" shininess="0.05" reflectance="0.0"/>',
        '    <material name="mat_spread_R" texture="tex_spread_R" specular="0.05" shininess="0.05" reflectance="0.0"/>',
        f'    <mesh name="mesh_base_L" file="{mesh_dir}/base_page_L.obj"/>',
        f'    <mesh name="mesh_base_R" file="{mesh_dir}/base_page_R.obj"/>',
    ]
    body_lines = []
    home_pos: Dict[str, np.ndarray] = {}
    mocap_idx: Dict[str, int] = {}

    for lay in layers:
        code = lay["code"]
        R = float(lay["radius_mm"])
        z0 = float(lay["z_bottom_mm"])
        seat_h = float(lay.get("disc_seat_h_mm", lay["height_mm"]))
        for side in ("L", "R"):
            bid = f"{code}_{side}"
            asset_lines.append(f'    <texture name="tex_{bid}" type="2d" file="{proc_dir}/mj_{bid}.png"/>')
            asset_lines.append(f'    <material name="mat_{bid}" texture="tex_{bid}" specular="0.08" shininess="0.08" reflectance="0.0"/>')
            asset_lines.append(f'    <mesh name="mesh_{bid}" file="{mesh_dir}/flex_{bid}.obj"/>')
            hp = np.zeros(3)
            home_pos[bid] = hp
            mocap_idx[bid] = len(mocap_idx)
            body_lines.append(
                f'    <body name="asm_{bid}" mocap="true" pos="0 0 0">\n'
                f'      <geom name="g_{bid}" type="mesh" mesh="mesh_{bid}" material="mat_{bid}" contype="0" conaffinity="0"/>\n'
                f'    </body>'
            )
        if lay.get("disc_code"):
            dc = lay["disc_code"]
            asset_lines.append(f'    <texture name="tex_{dc}" type="2d" file="{proc_dir}/mj_{dc}.png"/>')
            asset_lines.append(f'    <material name="mat_{dc}" texture="tex_{dc}" specular="0.10" shininess="0.10" reflectance="0.0"/>')
            asset_lines.append(f'    <mesh name="mesh_{dc}_L" file="{mesh_dir}/disc_{dc}_L.obj"/>')
            asset_lines.append(f'    <mesh name="mesh_{dc}_R" file="{mesh_dir}/disc_{dc}_R.obj"/>')
            z_disc = z0 + seat_h
            for side, sgn in (("L", -1.0), ("R", +1.0)):
                did = f"{dc}_{side}"
                hp = np.array([_mm(sgn * R), _mm(origin_y), _mm(z_disc)])
                home_pos[did] = hp
                mocap_idx[did] = len(mocap_idx)
                body_lines.append(
                    f'    <body name="asm_{did}" mocap="true" pos="{hp[0]:.6f} {hp[1]:.6f} {hp[2]:.6f}">\n'
                    f'      <geom name="g_{did}" type="mesh" mesh="mesh_{did}" material="mat_{dc}" contype="0" conaffinity="0"/>\n'
                    f'    </body>'
                )

    if fl is not None:
        fc = fl["code"]
        z_fl = float(fl["z_bottom_mm"])
        stem_h = float(fl["stem_height_mm"])
        asset_lines.append(f'    <texture name="tex_{fc}" type="2d" file="{proc_dir}/mj_{fc}.png"/>')
        asset_lines.append(f'    <material name="mat_{fc}" texture="tex_{fc}" emission="0.35" specular="0.05" shininess="0.05"/>')
        asset_lines.append(f'    <mesh name="mesh_{fc}" file="{mesh_dir}/flame_{fc}.obj"/>')
        hp = np.array([0.0, _mm(origin_y), 0.0])
        home_pos[fc] = hp
        mocap_idx[fc] = len(mocap_idx)
        body_lines.append(
            f'    <body name="asm_{fc}" mocap="true" pos="0 {_mm(origin_y):.6f} 0">\n'
            f'      <geom name="g_core_stem" type="box" pos="0 0 {_mm(0.5*stem_h):.6f}" size="{_mm(0.5*t_paper):.6f} {_mm(3.8):.6f} {_mm(0.5*stem_h):.6f}" rgba="0.96 0.92 0.80 1" contype="0" conaffinity="0"/>\n'
            f'      <geom name="g_{fc}" type="mesh" mesh="mesh_{fc}" pos="0 0 {_mm(z_fl):.6f}" material="mat_{fc}" contype="0" conaffinity="0"/>\n'
            f'    </body>'
        )

    xml_path = os.path.join(paths.sim_dir, "assembly_guide_scene.xml")
    xml = f"""<mujoco model="{manifest['card_id']}_assembly_guide">
  <compiler angle="degree" coordinate="local"/>
  <visual>
    <global offwidth="960" offheight="720" fovy="38"/>
    <headlight ambient="0.38 0.36 0.34" diffuse="0.36 0.34 0.30" specular="0.08 0.08 0.08"/>
    <rgba haze="0.06 0.08 0.14 1"/>
  </visual>
  <asset>
{chr(10).join(asset_lines)}
  </asset>
  <worldbody>
    <light pos="0.28 0.28 0.44" dir="-0.50 -0.50 -0.75" directional="true" diffuse="0.72 0.67 0.58" castshadow="true"/>
    <light pos="-0.30 -0.25 0.34" dir="0.55 0.48 -0.62" directional="true" diffuse="0.32 0.36 0.46" castshadow="false"/>
    <geom name="table_floor" type="plane" pos="0 0 -0.0020" size="1.5 1.5 0.01" material="mat_table" contype="0" conaffinity="0"/>
    <geom name="geom_base_L" type="mesh" mesh="mesh_base_L" material="mat_spread_L" contype="0" conaffinity="0"/>
    <geom name="geom_base_R" type="mesh" mesh="mesh_base_R" material="mat_spread_R" contype="0" conaffinity="0"/>
{chr(10).join(body_lines)}
  </worldbody>
</mujoco>
"""
    with open(xml_path, "w") as f:
        f.write(xml)

    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=720, width=960)
    fonts = _load_hud_fonts()
    card_title = f"{rp['banner_title']}  |  Zero-Bend Assembly Guide"
    ctr = list(rp["hero_lookat_m"])
    dist = float(rp["corner_distance_m"]) * 1.15
    hide = np.array([0.0, 0.0, 2.5])

    frames: List[np.ndarray] = []
    sb_panels: List[Tuple[str, np.ndarray]] = []
    placed: Dict[str, np.ndarray] = {}

    def apply_poses(active: Dict[str, np.ndarray]):
        for cid, midx in mocap_idx.items():
            if cid in active:
                data.mocap_pos[midx] = home_pos[cid] + active[cid]
            elif cid in placed:
                data.mocap_pos[midx] = home_pos[cid] + placed[cid]
            else:
                data.mocap_pos[midx] = hide
        mujoco.mj_forward(model, data)

    def push_frame(step_badge: str, caption: str, az: float, el: float, d_scale: float = 1.0, save_sb: str = ""):
        raw = _render_cam(renderer, data, ctr, dist * d_scale, az, el)
        if save_sb:
            sb_panels.append((save_sb, raw.copy()))
        frames.append(_annotate_frame(raw, card_title, step_badge, caption, fonts))

    # Stage 0: Open Base Spread
    apply_poses({})
    for k in range(10):
        push_frame("STEP 0 — OPEN BASE SPREAD (SHEET 1)",
                   "Lay Sheet 1 flat with its precision base lock slots ready (100% glue-free, zero bending).",
                   -70.0 + 1.0 * k, -26.0, save_sb="1. Base Spread Ready" if k == 5 else "")

    # Stages 1..3: Each concentric round drum (C1, C2, C3) + circular top disc (D1, D2)
    sb_idx = 2
    for li, lay in enumerate(layers):
        code = lay["code"]
        bL, bR = f"{code}_L", f"{code}_R"
        lbl = f"Layer {lay['index']} Round Drum (C{lay['index']})" if lay["index"] < 3 else "Round Striped Candle (C3)"
        # Curl & join L/R drum -> straight drop -> +4mm slide lock!
        for k in range(22):
            t_in = _ease(k / 13.0) if k <= 13 else 1.0
            t_sl = _ease((k - 13) / 8.0) if k > 13 else 0.0
            off_y = -_mm(4.0) * (1.0 - t_sl)
            off_z = _mm(55.0) * (1.0 - t_in)
            off_x = _mm(18.0) * (1.0 - t_in)
            apply_poses({
                bL: np.array([-off_x, off_y, off_z]),
                bR: np.array([+off_x, off_y, off_z]),
            })
            cap = f"Join {lbl} vertical end slits & drop straight onto slots (zero bending!)." if k <= 13 else f"Slide {lbl} +4 mm forward to lock flat bottom tabs."
            save_tag = f"{sb_idx}. Mount {lbl}" if (k == 12 and sb_idx <= 4) else ""
            push_frame(f"STEP {li + 1}A — MOUNT {lbl.upper()}", cap, -60.0 + 4.0 * li - 0.5 * k, -24.0, save_sb=save_tag)
        placed[bL] = np.zeros(3)
        placed[bR] = np.zeros(3)
        if sb_idx <= 4:
            sb_idx += 1

        if lay.get("disc_code"):
            dc = lay["disc_code"]
            dL, dR = f"{dc}_L", f"{dc}_R"
            for k in range(18):
                t_in = _ease(k / 10.0) if k <= 10 else 1.0
                t_sl = _ease((k - 10) / 7.0) if k > 10 else 0.0
                off = np.array([0.0, -_mm(4.0) * (1.0 - t_sl), _mm(48.0) * (1.0 - t_in)])
                apply_poses({dL: off, dR: off})
                cap = f"Lower Circular Top D{lay['index']} inside C{lay['index']}'s rim (zero tab bending!)." if k <= 10 else f"Slide D{lay['index']} +4 mm forward so its flat rim tabs lock through C{lay['index']}'s rim slots."
                save_tag = f"{sb_idx}. Lock Circular Top D{lay['index']}" if (k == 16 and sb_idx <= 4) else ""
                push_frame(f"STEP {li + 1}B — LOCK CIRCULAR TOP D{lay['index']}", cap, -70.0 - 0.4 * k, -26.0, save_sb=save_tag)
            placed[dL] = np.zeros(3)
            placed[dR] = np.zeros(3)
            if sb_idx <= 4:
                sb_idx += 1

    # Stage 4: Drop & Slide Central Spine Core & Glowing Candle Flame F1 (Locks ALL tiers!)
    if fl is not None:
        fc = fl["code"]
        for k in range(24):
            t_in = _ease(k / 15.0) if k <= 15 else 1.0
            t_sl = _ease((k - 15) / 8.0) if k > 15 else 0.0
            off = np.array([0.0, -_mm(4.0) * (1.0 - t_sl), _mm(72.0) * (1.0 - t_in)])
            apply_poses({fc: off})
            cap = "Drop Central Spine Core + Flame F1 straight down through C3, D2, D1 & Sheet 1 (zero bending!)." if k <= 15 else "Slide F1 +4 mm forward to lock its notches onto D1 & D2 and key the whole cake!"
            push_frame("STEP 4 — DROP & LOCK CENTRAL CORE + FLAME F1", cap, -78.0 + 0.6 * k, -22.0,
                       save_sb="5. Drop & Lock Spine Core F1" if k == 10 else "")
        placed[fc] = np.zeros(3)

    # Stage 5: 360° Completed Inspection Orbit
    apply_poses({})
    for k in range(36):
        az = -64.0 + 360.0 * k / 36.0
        el = -21.0 - 5.0 * math.sin(2.0 * math.pi * k / 36.0)
        push_frame("COMPLETE — 360° SMOOTH ROUND POP-UP CAKE & CANDLE",
                   "100% glue-free, zero bending-to-fit. Folds flat inside the A5 covers and pops right back round!",
                   az, el, d_scale=0.92,
                   save_sb="6. Complete 360° Round Cake" if k == 2 else "")

    vid_path = os.path.join(paths.renders_dir, "assembly_guide_animation.mp4")
    encode_av1_video(frames, vid_path, fps=14, crf=28, preset=8)
    _save_storyboard(sb_panels, f"{rp['banner_title']} — Step-by-Step Zero-Bend Assembly Storyboard",
                     os.path.join(paths.renders_dir, "assembly_guide_storyboard.png"))
    sz_kb = os.path.getsize(vid_path) / 1024.0
    print(f"  [{manifest['card_id']}] Rendered assembly guide AV1 MP4 ({len(frames)} frames, {sz_kb:.1f} KB) + storyboard.")
    return vid_path


def run_assembly_video_pipeline(paths: CardPaths) -> str:
    """Render the explicit 3D zero-bend assembly animation & 6-panel storyboard for any card."""
    paths.ensure_dirs()
    manifest = load_interchange_manifest(paths.manifest_path)
    mech = manifest.get("kinematics", {}).get("mechanism_type", "diagonal_sliceform_45")
    if mech == "deformable_cylinders_180":
        return _run_cylinder_assembly_video(manifest, paths)
    return _run_sliceform_assembly_video(manifest, paths)
