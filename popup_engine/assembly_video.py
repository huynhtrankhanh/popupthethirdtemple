"""Uniform Card-Agnostic 3D Step-by-Step Assembly & Tab-Mounting Video Pipeline (`popup_engine`).

Consumes ONLY `build/design_manifest.json` + existing 3D textured OBJ meshes in `build/meshes/` & `build/processed/`
to render explicit, physically faithful zero-bend 3D assembly animations (`assembly_guide_animation.mp4`) and
6-panel storyboards (`assembly_guide_storyboard.png`) showing EVERY real physical step:
  - Visible dark-red precision slots drawn directly onto Sheet 1, circular discs, and cylinder rims
  - Real 3D L-hook tabs (neck + undercut L-foot) attached to every tabbed part
  - Zero-bend straight drop-in -> straight +4/+5 mm sideways slide-lock -> underside camera view showing
    Sheet-1 base L-hook feet physically folding 90 deg flat underneath Sheet 1
  - For round cylinder cards: flat cutout strips physically curling into 360 deg round drums, vertical
    slit-locks engaging, circular tops D1 & D2 physically folding along their blue valley creases before
    locking their flat (unfolded) rim tabs through C1/C2's rim slots, and notched Spine Core F1 dropping
    straight down through C3 -> D2 -> D1 -> Sheet 1 and sliding +4 mm to lock
  - For interlocking panel cards: staggered straight vertical half-slot sliding + gravity-drop onto U1/V1
  - Mountain-folding Outer Cover Sleeve (Sheet 2) seating behind Sheet 1 to seal the underside tabs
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
        f_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 21)
        f_step = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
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
    draw.rectangle([0, 0, w, 44], fill=(16, 22, 38))
    draw.line([(0, 44), (w, 44)], fill=(214, 178, 92), width=2)
    draw.text((14, 10), card_title, fill=(244, 220, 156), font=f_title)
    draw.rectangle([0, h - 60, w, h], fill=(16, 22, 38))
    draw.line([(0, h - 60), (w, h - 60)], fill=(214, 178, 92), width=2)
    draw.text((14, h - 52), step_badge, fill=(146, 232, 176), font=f_step)
    draw.text((14, h - 27), caption, fill=(224, 230, 242), font=f_sub)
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


def _slot_boxes_xml(slots: List[dict], z_mm: float = 0.0, thickness_mm: float = 0.55, prefix: str = "s1slot") -> str:
    """Emit crisp dark-crimson 3D slot marker boxes visible on BOTH top and bottom of a cardstock sheet."""
    lines = []
    for idx, sl in enumerate(slots):
        x0, y0 = float(sl["p0_mm"][0]), float(sl["p0_mm"][1])
        x1, y1 = float(sl["p1_mm"][0]), float(sl["p1_mm"][1])
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        L = max(1.0, math.hypot(x1 - x0, y1 - y0))
        ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
        w = max(1.1, float(sl.get("width_mm", 0.95)))
        lines.append(
            f'      <geom name="{prefix}_{idx}" type="box" pos="{_mm(cx):.6f} {_mm(cy):.6f} {_mm(z_mm):.6f}" '
            f'euler="0 0 {ang:.2f}" size="{_mm(0.5*L):.6f} {_mm(0.5*w):.6f} {_mm(0.5*thickness_mm):.6f}" '
            f'rgba="0.58 0.06 0.06 1" contype="0" conaffinity="0"/>'
        )
    return "\n".join(lines)


def _lhook_child_xml(tab: dict, t_paper: float, fold_hinge: bool, indent: str = "      ") -> Tuple[str, str]:
    """Build explicit 3D L-hook neck + undercut L-foot (with optional underside 90 deg fold hinge!)."""
    s0 = float(tab["edge_p0_mm"][0])
    s1 = float(tab["edge_p1_mm"][0])
    s_mid = 0.5 * (s0 + s1)
    neck = float(tab["neck_width_mm"])
    foot = float(tab["foot_width_mm"])
    depth = float(tab["depth_mm"])
    ngap = float(tab.get("notch_gap_mm", 1.0))
    foot_h = max(1.5, depth - ngap)
    tid = tab["id"]
    jname = f"j_fold_{tid}" if fold_hinge else ""
    # Neck sits at [s0, s1], z in [-ngap, 0]; L-foot extends +foot along +X (direction of slide!) at z in [-depth, -ngap]
    foot_cx = 0.5 * foot
    foot_hx = 0.5 * (neck + foot)
    if fold_hinge:
        xml = f"""
{indent}<geom name="g_neck_{tid}" type="box" pos="{_mm(s_mid):.6f} 0 {_mm(-0.5*ngap):.6f}" size="{_mm(0.5*neck):.6f} {_mm(0.5*t_paper):.6f} {_mm(0.5*ngap):.6f}" rgba="0.88 0.56 0.22 1" contype="0" conaffinity="0"/>
{indent}<body name="b_foot_{tid}" pos="{_mm(s_mid):.6f} 0 {_mm(-ngap):.6f}">
{indent}  <joint name="{jname}" type="hinge" axis="1 0 0" range="-95 95"/>
{indent}  <geom name="g_foot_{tid}" type="box" pos="{_mm(foot_cx):.6f} 0 {_mm(-0.5*foot_h):.6f}" size="{_mm(foot_hx):.6f} {_mm(0.5*t_paper):.6f} {_mm(0.5*foot_h):.6f}" rgba="0.86 0.24 0.18 1" contype="0" conaffinity="0"/>
{indent}</body>"""
    else:
        xml = f"""
{indent}<geom name="g_neck_{tid}" type="box" pos="{_mm(s_mid):.6f} 0 {_mm(-0.5*ngap):.6f}" size="{_mm(0.5*neck):.6f} {_mm(0.5*t_paper):.6f} {_mm(0.5*ngap):.6f}" rgba="0.88 0.56 0.22 1" contype="0" conaffinity="0"/>
{indent}<geom name="g_foot_{tid}" type="box" pos="{_mm(s_mid + foot_cx):.6f} 0 {_mm(-ngap - 0.5*foot_h):.6f}" size="{_mm(foot_hx):.6f} {_mm(0.5*t_paper):.6f} {_mm(0.5*foot_h):.6f}" rgba="0.86 0.24 0.18 1" contype="0" conaffinity="0"/>"""
    return xml, jname


def _set_joint(model, data, jname: str, val: float):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    if jid >= 0:
        data.qpos[model.jnt_qposadr[jid]] = val


def _run_sliceform_assembly_video(manifest: dict, paths: CardPaths) -> str:
    proc_dir = paths.processed_dir
    mesh_dir = paths.meshes_dir
    kin = manifest["kinematics"]
    origin_y = float(kin["origin_y_mm"])
    t_paper = float(manifest["envelope"]["paper_thickness_mm"])
    rp = manifest["render_profile"]
    s1_part = next(p for p in manifest["parts"] if p["id"] == "sheet1_base_spread")
    u_parts = sorted([p for p in manifest["parts"] if p.get("family") == "U"], key=lambda p: p["index"])
    v_parts = sorted([p for p in manifest["parts"] if p.get("family") == "V"], key=lambda p: p["index"])
    all_slices = u_parts + v_parts

    s2 = math.sqrt(0.5)
    u_dir = np.array([-s2, +s2, 0.0])  # along U slice (135 deg)
    v_dir = np.array([+s2, +s2, 0.0])  # along V slice (45 deg)

    asset_lines = [
        '    <texture type="skybox" builtin="gradient" rgb1="0.10 0.14 0.24" rgb2="0.03 0.04 0.08" width="512" height="512"/>',
        f'    <texture name="tex_spread_L" type="2d" file="{proc_dir}/mj_spread_L.png"/>',
        f'    <texture name="tex_spread_R" type="2d" file="{proc_dir}/mj_spread_R.png"/>',
        f'    <texture name="tex_front_cover" type="2d" file="{proc_dir}/mj_front_cover.png"/>',
        f'    <texture name="tex_back_cover" type="2d" file="{proc_dir}/mj_back_cover.png"/>',
        '    <material name="mat_spread_L" texture="tex_spread_L" specular="0.05" shininess="0.05" reflectance="0.0"/>',
        '    <material name="mat_spread_R" texture="tex_spread_R" specular="0.05" shininess="0.05" reflectance="0.0"/>',
        '    <material name="mat_front_cover" texture="tex_front_cover" specular="0.08" shininess="0.08" reflectance="0.0"/>',
        '    <material name="mat_back_cover" texture="tex_back_cover" specular="0.08" shininess="0.08" reflectance="0.0"/>',
        f'    <mesh name="mesh_base_L" file="{mesh_dir}/base_page_L.obj"/>',
        f'    <mesh name="mesh_base_R" file="{mesh_dir}/base_page_R.obj"/>',
        f'    <mesh name="mesh_cover_L" file="{mesh_dir}/base_cover_L.obj"/>',
        f'    <mesh name="mesh_cover_R" file="{mesh_dir}/base_cover_R.obj"/>',
    ]
    body_lines = []
    foot_joints_u1: List[str] = []
    foot_joints_v1: List[str] = []

    for sl in all_slices:
        cid = sl["id"]
        asset_lines.append(f'    <texture name="tex_{cid}" type="2d" file="{proc_dir}/mj_{cid}.png"/>')
        asset_lines.append(f'    <material name="mat_{cid}" texture="tex_{cid}" specular="0.05" shininess="0.05" reflectance="0.0"/>')
        asset_lines.append(f'    <mesh name="mesh_{cid}" file="{mesh_dir}/slice_{cid}.obj"/>')
        gp = float(sl["grid_pos_mm"])
        if sl["family"] == "U":
            hx, hy = _mm(gp * v_dir[0]), _mm(origin_y + gp * v_dir[1])
            euler = "0 0 135"
        else:
            hx, hy = _mm(gp * u_dir[0]), _mm(origin_y + gp * u_dir[1])
            euler = "0 0 45"
        tabs_xml = []
        for tab in sl.get("tabs", []):
            tx, jn = _lhook_child_xml(tab, t_paper, fold_hinge=True)
            tabs_xml.append(tx)
            if sl["family"] == "U":
                foot_joints_u1.append(jn)
            else:
                foot_joints_v1.append(jn)
        body_lines.append(f"""
    <body name="asm_{cid}" pos="{hx:.6f} {hy:.6f} 0" euler="{euler}">
      <joint name="jx_{cid}" type="slide" axis="1 0 0"/>
      <joint name="jy_{cid}" type="slide" axis="0 1 0"/>
      <joint name="jz_{cid}" type="slide" axis="0 0 1"/>
      <geom name="g_{cid}" type="mesh" mesh="mesh_{cid}" material="mat_{cid}" contype="0" conaffinity="0"/>{"".join(tabs_xml)}
    </body>""")

    s1_slots_xml = _slot_boxes_xml(s1_part.get("slots", []), z_mm=0.0, thickness_mm=0.55, prefix="s1slot")
    xml_path = os.path.join(paths.sim_dir, "assembly_guide_scene.xml")
    xml = f"""<mujoco model="{manifest['card_id']}_explicit_assembly">
  <compiler angle="degree" coordinate="local" boundmass="0.001" boundinertia="1e-6"/>
  <visual>
    <global offwidth="960" offheight="720" fovy="38"/>
    <headlight ambient="0.42 0.40 0.38" diffuse="0.36 0.34 0.30" specular="0.08 0.08 0.08"/>
    <rgba haze="0.06 0.08 0.14 1"/>
  </visual>
  <asset>
{chr(10).join(asset_lines)}
  </asset>
  <worldbody>
    <light pos="0.28 0.28 0.44" dir="-0.50 -0.50 -0.75" directional="true" diffuse="0.72 0.67 0.58" castshadow="true"/>
    <light pos="-0.25 -0.25 -0.35" dir="0.45 0.45 0.72" directional="true" diffuse="0.55 0.56 0.62" castshadow="false"/>
    <body name="sheet1_root" pos="0 0 0">
      <geom name="geom_base_L" type="mesh" mesh="mesh_base_L" material="mat_spread_L" contype="0" conaffinity="0"/>
      <geom name="geom_base_R" type="mesh" mesh="mesh_base_R" material="mat_spread_R" contype="0" conaffinity="0"/>
{s1_slots_xml}
    </body>
    <body name="sheet2_cover_asm" pos="0 0 -0.00105">
      <joint name="jz_sheet2" type="slide" axis="0 0 1"/>
      <body name="s2_L" pos="0 0 0">
        <joint name="j_s2_L" type="hinge" axis="0 1 0"/>
        <geom name="geom_cover_L" type="mesh" mesh="mesh_cover_L" material="mat_back_cover" contype="0" conaffinity="0"/>
      </body>
      <body name="s2_R" pos="0 0 0">
        <joint name="j_s2_R" type="hinge" axis="0 -1 0"/>
        <geom name="geom_cover_R" type="mesh" mesh="mesh_cover_R" material="mat_front_cover" contype="0" conaffinity="0"/>
      </body>
    </body>
{"".join(body_lines)}
  </worldbody>
</mujoco>
"""
    with open(xml_path, "w") as f:
        f.write(xml)

    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=720, width=960)
    fonts = _load_hud_fonts()
    card_title = f"{rp['banner_title']}  |  Explicit Assembly & Tab Mounting"
    ctr = list(rp["hero_lookat_m"])
    dist = float(rp["corner_distance_m"]) * 1.08

    u1_id, v1_id = u_parts[0]["id"], v_parts[0]["id"]
    u_upper = [p["id"] for p in u_parts[1:]]
    v_upper = [p["id"] for p in v_parts[1:]]
    # Focus point directly over U1/V1 base slots for close-up tab mounting!
    slot_pts = [s["p0_mm"] for s in s1_part.get("slots", [])]
    slot_ctr = [_mm(float(np.mean([p[0] for p in slot_pts]))), _mm(float(np.mean([p[1] for p in slot_pts]))), 0.008]

    frames: List[np.ndarray] = []
    sb_panels: List[Tuple[str, np.ndarray]] = []

    def set_state(slice_local_offsets: Dict[str, Tuple[float, float, float]],
                  u1_fold_deg: float = 0.0, v1_fold_deg: float = 0.0,
                  s2_z_m: float = -2.5, s2_fold_deg: float = 0.0):
        for sl in all_slices:
            cid = sl["id"]
            if cid in slice_local_offsets:
                ox, oy, oz = slice_local_offsets[cid]
            else:
                ox, oy, oz = (0.0, 0.0, 2.5)
            _set_joint(model, data, f"jx_{cid}", ox)
            _set_joint(model, data, f"jy_{cid}", oy)
            _set_joint(model, data, f"jz_{cid}", oz)
        for jn in foot_joints_u1:
            _set_joint(model, data, jn, math.radians(u1_fold_deg))
        for jn in foot_joints_v1:
            _set_joint(model, data, jn, math.radians(v1_fold_deg))
        _set_joint(model, data, "jz_sheet2", s2_z_m)
        _set_joint(model, data, "j_s2_L", math.radians(s2_fold_deg))
        _set_joint(model, data, "j_s2_R", math.radians(s2_fold_deg))
        mujoco.mj_forward(model, data)

    def push(badge: str, cap: str, lookat, d: float, az: float, el: float, sb_lbl: str = ""):
        raw = _render_cam(renderer, data, lookat, d, az, el)
        if sb_lbl:
            sb_panels.append((sb_lbl, raw.copy()))
        frames.append(_annotate_frame(raw, card_title, badge, cap, fonts))

    # STEP 1A: Close-up Zero-Bend Drop-In + +5mm Slide of Base Panel U1 (Visible Red L-Hooks!)
    for k in range(26):
        if k < 15:
            t = _ease(k / 14.0)
            # Local -X along U1 moves back toward spine; drop straight through slots at dx = -5.0 mm (0 bending!)
            set_state({u1_id: (_mm(-5.0), 0.0, _mm(36.0 * (1.0 - t)))})
            cap = "Align U1's flat locking tabs above Sheet 1's dark-red slots & drop straight down (ZERO bending!)."
        else:
            ts = _ease((k - 15) / 10.0)
            set_state({u1_id: (_mm(-5.0 * (1.0 - ts)), 0.0, 0.0)})
            cap = f"Slide U1 +{5.0*ts:.1f} mm away from spine so both L-feet hook securely beneath Sheet 1!"
        push("STEP 1A — MOUNT BASE PANEL U1 (ZERO-BEND DROP & SLIDE)", cap,
             slot_ctr, 0.16, -68.0 + 0.5 * k, -18.0, sb_lbl="1. Drop & Slide U1 Tabs" if k == 9 else "")

    # STEP 1B: Close-up Zero-Bend Drop-In + +5mm Slide of Base Panel V1
    for k in range(24):
        if k < 14:
            t = _ease(k / 13.0)
            set_state({u1_id: (0.0, 0.0, 0.0), v1_id: (_mm(-5.0), 0.0, _mm(36.0 * (1.0 - t)))})
            cap = "Drop V1's flat locking tabs straight down through Sheet 1's right-side slots (ZERO bending!)."
        else:
            ts = _ease((k - 14) / 9.0)
            set_state({u1_id: (0.0, 0.0, 0.0), v1_id: (_mm(-5.0 * (1.0 - ts)), 0.0, 0.0)})
            cap = f"Slide V1 +{5.0*ts:.1f} mm away from spine to lock both base cradle panels."
        push("STEP 1B — MOUNT BASE PANEL V1 (ZERO-BEND DROP & SLIDE)", cap,
             slot_ctr, 0.18, -55.0 - 1.2 * k, -18.0)

    # STEP 1C: UNDERSIDE CAMERA VIEW — Watch ALL 4 L-Hook Feet Physically Fold 90 deg Flat Under Sheet 1!
    for k in range(28):
        if k < 8:
            tc = _ease(k / 7.0)
            el = -18.0 + 50.0 * tc  # swing smoothly below Sheet 1 (el = +32 deg looking UP!)
            fold = 0.0
            cap = "Inspect underneath Sheet 1: all 4 hooked tab feet protrude cleanly through the base slots."
        else:
            el = 32.0
            fold = 90.0 * _ease((k - 8) / 16.0)
            cap = f"Fold all 4 locking feet flat against the underside of Sheet 1 ({fold:.0f}° -> 90° flat!)."
        set_state({u1_id: (0.0, 0.0, 0.0), v1_id: (0.0, 0.0, 0.0)}, u1_fold_deg=fold, v1_fold_deg=-fold)
        push("STEP 1C — UNDERSIDE VIEW: FOLD L-HOOK FEET FLAT", cap,
             [slot_ctr[0], slot_ctr[1], -0.004], 0.17, -84.0 - 0.8 * k, el,
             sb_lbl="2. Underside: Fold Tabs Flat" if k == 18 else "")

    # STEP 2: Staggered Interlock of Upper Flat Panels (U2..Un + V2..Vm sliding straight DOWN into half-slots!)
    lift_z = _mm(46.0)
    for k in range(14):
        t = _ease(k / 13.0)
        el = 32.0 - 54.0 * t
        st = {u1_id: (0.0, 0.0, 0.0), v1_id: (0.0, 0.0, 0.0)}
        for uid in u_upper:
            st[uid] = (0.0, 0.0, lift_z + _mm(40.0) * (1.0 - t))
        set_state(st, u1_fold_deg=90.0, v1_fold_deg=-90.0)
        push("STEP 2A — POSITION UPPER FLAT PANELS (NO TABS)",
             f"Stand upper panels ({len(u_upper)} flat pieces) upright above the locked U1 + V1 base cradle.",
             ctr, dist * (0.65 + 0.45 * t), -106.0, el)

    # Slide each V cross-panel straight DOWN one-by-one (staggered!) so user sees each half-slot interlock!
    n_vu = len(v_upper)
    steps_per_v = 9
    for vi in range(n_vu):
        for s_k in range(steps_per_v):
            t = _ease(s_k / (steps_per_v - 1.0))
            st = {u1_id: (0.0, 0.0, 0.0), v1_id: (0.0, 0.0, 0.0)}
            for uid in u_upper:
                st[uid] = (0.0, 0.0, lift_z)
            for jv in range(vi):
                st[v_upper[jv]] = (0.0, 0.0, lift_z)
            st[v_upper[vi]] = (0.0, 0.0, lift_z + _mm(58.0) * (1.0 - t))
            set_state(st, u1_fold_deg=90.0, v1_fold_deg=-90.0)
            push(f"STEP 2B — INTERLOCK HALF-SLOTS (PANEL V{vi+2} OF V{n_vu+1})",
                 f"Slide flat panel V{vi+2} straight DOWN into the interior half-slots (zero bending!).",
                 ctr, dist * 1.10, -106.0 - 1.0 * (vi * steps_per_v + s_k), -22.0,
                 sb_lbl="3. Slide Upper Half-Slots" if (vi == n_vu // 2 and s_k == 4) else "")

    # STEP 3: Gravity-Drop Assembled Upper Frame onto U1 + V1 Base Cradle (Locks Everything!)
    for k in range(20):
        t = _ease(k / 16.0)
        st = {u1_id: (0.0, 0.0, 0.0), v1_id: (0.0, 0.0, 0.0)}
        for pid in u_upper + v_upper:
            st[pid] = (0.0, 0.0, lift_z * (1.0 - t))
        set_state(st, u1_fold_deg=90.0, v1_fold_deg=-90.0)
        push("STEP 3 — LOWER UPPER FRAME ONTO BASE CRADLE",
             "Lower the interlocked upper grid straight down onto U1 + V1 — locks U1 & V1 against sliding back!",
             ctr, dist * (1.10 - 0.08 * t), -126.0 - 0.4 * k, -22.0,
             sb_lbl="4. Drop-Lock Frame onto Base" if k == 8 else "")

    # STEP 4: Mountain-Fold Outer Cover Sleeve (Sheet 2) & Seat Beneath Sheet 1 (Seals Folded Tabs!)
    full_st = {sl["id"]: (0.0, 0.0, 0.0) for sl in all_slices}
    for k in range(24):
        if k < 12:
            # Show Sheet 2 pre-creasing mountain-fold (-28 deg -> 0 deg) just beneath Sheet 1
            t = k / 11.0
            ang_m = -28.0 * math.sin(math.pi * t)
            set_state(full_st, u1_fold_deg=90.0, v1_fold_deg=-90.0, s2_z_m=_mm(-24.0), s2_fold_deg=ang_m)
            cap = "Mountain-crease Outer Cover Sleeve (Sheet 2) along its center spine."
        else:
            t = _ease((k - 12) / 11.0)
            set_state(full_st, u1_fold_deg=90.0, v1_fold_deg=-90.0, s2_z_m=_mm(-24.0 * (1.0 - t)), s2_fold_deg=0.0)
            cap = "Seat Sheet 1 into Sheet 2's corner pockets — seals all 4 folded L-hook feet completely flat!"
        push("STEP 4 — FOLD & ATTACH OUTER COVER SLEEVE (SHEET 2)", cap,
             ctr, dist * 1.05, -134.0 + 0.8 * k, -15.0,
             sb_lbl="5. Seal Cover Sleeve (Sheet 2)" if k == 8 else "")

    # STEP 5: 360 deg Completed Inspection Orbit
    set_state(full_st, u1_fold_deg=90.0, v1_fold_deg=-90.0, s2_z_m=0.0, s2_fold_deg=0.0)
    for k in range(32):
        az = -115.0 + 360.0 * k / 32.0
        el = -21.0 - 5.0 * math.sin(2.0 * math.pi * k / 32.0)
        push("COMPLETE — 100% GLUE-FREE & ZERO-BEND POP-UP CARD",
             "Every tab dropped straight in, slid to lock, folded flat, and sealed by Sheet 2!",
             ctr, dist * 0.94, az, el, sb_lbl="6. Complete 180° Pop-Up" if k == 2 else "")

    vid_path = os.path.join(paths.renders_dir, "assembly_guide_animation.mp4")
    encode_av1_video(frames, vid_path, fps=14, crf=28, preset=8)
    _save_storyboard(sb_panels, f"{rp['banner_title']} — Explicit Assembly & Tab Mounting Storyboard",
                     os.path.join(paths.renders_dir, "assembly_guide_storyboard.png"))
    sz_kb = os.path.getsize(vid_path) / 1024.0
    print(f"  [{manifest['card_id']}] Rendered explicit assembly AV1 MP4 ({len(frames)} frames, {sz_kb:.1f} KB) + storyboard.")
    return vid_path


def _build_curling_band_chain_xml(name_prefix: str, radius_mm: float, height_mm: float, side: str,
                                  rgba_main: str, rgba_top: str, n_seg: int = 12, t_paper: float = 0.35) -> Tuple[str, List[str]]:
    """Build an N-segment hinged flat-to-curved paper strip that rolls smoothly from 0 deg (flat!) to 180 deg (semicircle)!"""
    arc_len = math.pi * radius_mm
    seg_w = arc_len / n_seg
    sgn = -1.0 if side == "L" else +1.0
    # Center segment sits at x = sgn * R, y = 0 (aligned with Y); left/right halves hinge from mid outward!
    half = n_seg // 2
    jnames: List[str] = []

    def build_wing(direction: int, depth_rem: int, idx_start: int, indent: str) -> str:
        if depth_rem <= 0:
            return ""
        jnm = f"j_{name_prefix}_{'p' if direction > 0 else 'm'}_{idx_start}"
        jnames.append(jnm)
        # Pivot at end of previous segment along Y; rotate around Z to curl inward toward X=0!
        y_piv = _mm(direction * seg_w) if idx_start > 1 else _mm(direction * 0.5 * seg_w)
        y_box = _mm(direction * 0.5 * seg_w)
        # Slit-lock magenta stripe on outermost end segment!
        slit_xml = ""
        if depth_rem == 1:
            slit_z = _mm(0.75 * height_mm) if side == "L" else _mm(0.25 * height_mm)
            slit_xml = (
                f'\n{indent}  <geom name="g_{jnm}_slit" type="box" pos="0 {_mm(direction * (seg_w - 1.2)):.6f} {slit_z:.6f}" '
                f'size="{_mm(0.75*t_paper):.6f} {_mm(0.7):.6f} {_mm(0.25*height_mm):.6f}" rgba="0.72 0.08 0.48 1" contype="0" conaffinity="0"/>'
            )
        nxt = build_wing(direction, depth_rem - 1, idx_start + 1, indent + "  ")
        return f"""
{indent}<body name="b_{jnm}" pos="0 {y_piv:.6f} 0">
{indent}  <joint name="{jnm}" type="hinge" axis="0 0 1"/>
{indent}  <geom name="g_{jnm}_m" type="box" pos="0 {y_box:.6f} {_mm(0.38*height_mm):.6f}" size="{_mm(0.5*t_paper):.6f} {_mm(0.51*seg_w):.6f} {_mm(0.38*height_mm):.6f}" rgba="{rgba_main}" contype="0" conaffinity="0"/>
{indent}  <geom name="g_{jnm}_t" type="box" pos="0 {y_box:.6f} {_mm(0.88*height_mm):.6f}" size="{_mm(0.52*t_paper):.6f} {_mm(0.51*seg_w):.6f} {_mm(0.12*height_mm):.6f}" rgba="{rgba_top}" contype="0" conaffinity="0"/>{slit_xml}{nxt}
{indent}</body>"""

    wing_pos = build_wing(+1, half, 1, "        ")
    wing_neg = build_wing(-1, half, 1, "        ")
    # Center segment includes visible 3D bottom L-hook tab!
    xml = f"""
    <body name="curl_{name_prefix}" pos="{_mm(sgn * radius_mm):.6f} 0 0">
      <joint name="jx_curl_{name_prefix}" type="slide" axis="1 0 0"/>
      <joint name="jy_curl_{name_prefix}" type="slide" axis="0 1 0"/>
      <joint name="jz_curl_{name_prefix}" type="slide" axis="0 0 1"/>
      <geom name="g_{name_prefix}_c0" type="box" pos="0 0 {_mm(0.38*height_mm):.6f}" size="{_mm(0.5*t_paper):.6f} {_mm(0.51*seg_w):.6f} {_mm(0.38*height_mm):.6f}" rgba="{rgba_main}" contype="0" conaffinity="0"/>
      <geom name="g_{name_prefix}_ct" type="box" pos="0 0 {_mm(0.88*height_mm):.6f}" size="{_mm(0.52*t_paper):.6f} {_mm(0.51*seg_w):.6f} {_mm(0.12*height_mm):.6f}" rgba="{rgba_top}" contype="0" conaffinity="0"/>
      <geom name="g_{name_prefix}_tabn" type="box" pos="0 0 {_mm(-0.5):.6f}" size="{_mm(0.5*t_paper):.6f} {_mm(2.0):.6f} {_mm(0.5):.6f}" rgba="0.88 0.56 0.22 1" contype="0" conaffinity="0"/>
      <geom name="g_{name_prefix}_tabf" type="box" pos="0 {_mm(2.0):.6f} {_mm(-3.25):.6f}" size="{_mm(0.5*t_paper):.6f} {_mm(4.0):.6f} {_mm(2.25):.6f}" rgba="0.86 0.24 0.18 1" contype="0" conaffinity="0"/>{wing_pos}{wing_neg}
    </body>"""
    return xml, jnames


def _run_cylinder_assembly_video(manifest: dict, paths: CardPaths) -> str:
    proc_dir = paths.processed_dir
    mesh_dir = paths.meshes_dir
    kin = manifest["kinematics"]
    origin_y = float(kin.get("origin_y_mm", 0.0))
    layers = sorted(kin["cylinder_layers"], key=lambda l: l["index"])
    fl = kin.get("flame_topper")
    rp = manifest["render_profile"]
    t_paper = float(manifest["envelope"]["paper_thickness_mm"])
    s1_part = next(p for p in manifest["parts"] if p["id"] == "sheet1_base_spread")
    part_map = {p["id"]: p for p in manifest["parts"]}

    asset_lines = [
        '    <texture type="skybox" builtin="gradient" rgb1="0.10 0.14 0.24" rgb2="0.03 0.04 0.08" width="512" height="512"/>',
        f'    <texture name="tex_spread_L" type="2d" file="{proc_dir}/mj_spread_L.png"/>',
        f'    <texture name="tex_spread_R" type="2d" file="{proc_dir}/mj_spread_R.png"/>',
        f'    <texture name="tex_front_cover" type="2d" file="{proc_dir}/mj_front_cover.png"/>',
        f'    <texture name="tex_back_cover" type="2d" file="{proc_dir}/mj_back_cover.png"/>',
        '    <material name="mat_spread_L" texture="tex_spread_L" specular="0.05" shininess="0.05" reflectance="0.0"/>',
        '    <material name="mat_spread_R" texture="tex_spread_R" specular="0.05" shininess="0.05" reflectance="0.0"/>',
        '    <material name="mat_front_cover" texture="tex_front_cover" specular="0.08" shininess="0.08" reflectance="0.0"/>',
        '    <material name="mat_back_cover" texture="tex_back_cover" specular="0.08" shininess="0.08" reflectance="0.0"/>',
        f'    <mesh name="mesh_base_L" file="{mesh_dir}/base_page_L.obj"/>',
        f'    <mesh name="mesh_base_R" file="{mesh_dir}/base_page_R.obj"/>',
        f'    <mesh name="mesh_cover_L" file="{mesh_dir}/base_cover_L.obj"/>',
        f'    <mesh name="mesh_cover_R" file="{mesh_dir}/base_cover_R.obj"/>',
    ]
    body_lines = []

    # 1. Explicit Flat-to-Curled 12-segment animated C1_L & C1_R strips (so user watches flat paper roll into a 360 deg drum!)
    lay1 = layers[0]
    curl_xml_L, curl_jL = _build_curling_band_chain_xml("C1_L", float(lay1["radius_mm"]), float(lay1["height_mm"]), "L",
                                                        "0.77 0.93 0.88 1", "0.28 0.16 0.12 1", n_seg=12, t_paper=t_paper)
    curl_xml_R, curl_jR = _build_curling_band_chain_xml("C1_R", float(lay1["radius_mm"]), float(lay1["height_mm"]), "R",
                                                        "0.77 0.93 0.88 1", "0.28 0.16 0.12 1", n_seg=12, t_paper=t_paper)
    body_lines.extend([curl_xml_L, curl_xml_R])

    # 2. Full textured assembled drum bodies (with real 3D L-hooks + horizontal rim slot markers!) + valley-hinged circular discs!
    c1_foot_joints: List[str] = []
    for li, lay in enumerate(layers):
        code = lay["code"]
        R = float(lay["radius_mm"])
        z0 = float(lay["z_bottom_mm"])
        seat_h = float(lay.get("disc_seat_h_mm", lay["height_mm"]))
        for side, sgn in (("L", -1.0), ("R", +1.0)):
            bid = f"{code}_{side}"
            asset_lines.append(f'    <texture name="tex_{bid}" type="2d" file="{proc_dir}/mj_{bid}.png"/>')
            asset_lines.append(f'    <material name="mat_{bid}" texture="tex_{bid}" specular="0.08" shininess="0.08" reflectance="0.0"/>')
            asset_lines.append(f'    <mesh name="mesh_{bid}" file="{mesh_dir}/flex_{bid}.obj"/>')
            # Real 3D bottom L-hook tab at (sgn*R, origin_y, z0)
            p_info = part_map.get(bid, {})
            tab0 = p_info.get("tabs", [{}])[0]
            neck = float(tab0.get("neck_width_mm", 4.0))
            foot = float(tab0.get("foot_width_mm", 4.0))
            depth = float(tab0.get("depth_mm", 5.5))
            ngap = float(tab0.get("notch_gap_mm", 1.0))
            foot_h = max(1.5, depth - ngap)
            # Horizontal rim slot marker on C1 & C2 walls!
            rim_slot_xml = ""
            if lay.get("disc_code"):
                rim_slot_xml = (
                    f'\n      <geom name="g_rslot_{bid}" type="box" pos="{_mm(sgn * R):.6f} {_mm(origin_y):.6f} {_mm(z0 + seat_h):.6f}" '
                    f'size="{_mm(0.85*t_paper):.6f} {_mm(4.4):.6f} {_mm(0.55):.6f}" rgba="0.58 0.06 0.06 1" contype="0" conaffinity="0"/>'
                )
            if li == 0:
                jfn = f"j_fold_{bid}_bot"
                c1_foot_joints.append(jfn)
                tab_xml = f"""
      <geom name="g_tabn_{bid}" type="box" pos="{_mm(sgn * R):.6f} {_mm(origin_y):.6f} {_mm(z0 - 0.5*ngap):.6f}" size="{_mm(0.5*t_paper):.6f} {_mm(0.5*neck):.6f} {_mm(0.5*ngap):.6f}" rgba="0.88 0.56 0.22 1" contype="0" conaffinity="0"/>
      <body name="b_foot_{bid}" pos="{_mm(sgn * R):.6f} {_mm(origin_y):.6f} {_mm(z0 - ngap):.6f}">
        <joint name="{jfn}" type="hinge" axis="0 1 0" range="-95 95"/>
        <geom name="g_foot_{bid}" type="box" pos="0 {_mm(0.5*foot):.6f} {_mm(-0.5*foot_h):.6f}" size="{_mm(0.5*t_paper):.6f} {_mm(0.5*(neck+foot)):.6f} {_mm(0.5*foot_h):.6f}" rgba="0.86 0.24 0.18 1" contype="0" conaffinity="0"/>
      </body>"""
            else:
                # Floating C2/C3 flat_keyed_l_hook stays 100% FLAT (zero fold!)
                tab_xml = f"""
      <geom name="g_tabn_{bid}" type="box" pos="{_mm(sgn * R):.6f} {_mm(origin_y):.6f} {_mm(z0 - 0.5*ngap):.6f}" size="{_mm(0.5*t_paper):.6f} {_mm(0.5*neck):.6f} {_mm(0.5*ngap):.6f}" rgba="0.88 0.56 0.22 1" contype="0" conaffinity="0"/>
      <geom name="g_foot_{bid}" type="box" pos="{_mm(sgn * R):.6f} {_mm(origin_y + 0.5*foot):.6f} {_mm(z0 - ngap - 0.5*foot_h):.6f}" size="{_mm(0.5*t_paper):.6f} {_mm(0.5*(neck+foot)):.6f} {_mm(0.5*foot_h):.6f}" rgba="0.86 0.24 0.18 1" contype="0" conaffinity="0"/>"""
            body_lines.append(f"""
    <body name="asm_{bid}" pos="0 0 0">
      <joint name="jx_{bid}" type="slide" axis="1 0 0"/>
      <joint name="jy_{bid}" type="slide" axis="0 1 0"/>
      <joint name="jz_{bid}" type="slide" axis="0 0 1"/>
      <geom name="g_{bid}" type="mesh" mesh="mesh_{bid}" material="mat_{bid}" contype="0" conaffinity="0"/>{rim_slot_xml}{tab_xml}
    </body>""")

        if lay.get("disc_code"):
            dc = lay["disc_code"]
            d_info = part_map.get(dc, {})
            R_d = float(lay["disc_radius_mm"])
            z_disc = z0 + seat_h
            asset_lines.append(f'    <texture name="tex_{dc}" type="2d" file="{proc_dir}/mj_{dc}.png"/>')
            asset_lines.append(f'    <material name="mat_{dc}" texture="tex_{dc}" specular="0.10" shininess="0.10" reflectance="0.0"/>')
            asset_lines.append(f'    <mesh name="mesh_{dc}_L" file="{mesh_dir}/disc_{dc}_L.obj"/>')
            asset_lines.append(f'    <mesh name="mesh_{dc}_R" file="{mesh_dir}/disc_{dc}_R.obj"/>')
            # Split slots onto L and R halves + add outward flat rim L-tabs (D1L/R, D2L/R) + blue valley crease line!
            slots_L = [s for s in d_info.get("slots", []) if float(s["p0_mm"][0]) < -0.1]
            slots_R = [s for s in d_info.get("slots", []) if float(s["p0_mm"][0]) > +0.1]
            slots_C = [s for s in d_info.get("slots", []) if abs(float(s["p0_mm"][0])) <= 0.1]
            sL_xml = _slot_boxes_xml(slots_L, z_mm=0.0, thickness_mm=0.55, prefix=f"dsL_{dc}")
            sR_xml = _slot_boxes_xml(slots_R + slots_C, z_mm=0.0, thickness_mm=0.55, prefix=f"dsR_{dc}")
            # Note: disc_{dc}_L.obj has local origin at x=-R (so center crease x=0 is at +R in mesh frame; shift geom by -R so hinge is at X=0!)
            body_lines.append(f"""
    <body name="asm_{dc}" pos="0 {_mm(origin_y):.6f} {_mm(z_disc):.6f}">
      <joint name="jy_{dc}" type="slide" axis="0 1 0"/>
      <joint name="jz_{dc}" type="slide" axis="0 0 1"/>
      <joint name="j_twist_{dc}" type="hinge" axis="0 0 1"/>
      <geom name="g_crease_{dc}" type="box" pos="0 0 {_mm(0.25):.6f}" size="{_mm(0.35):.6f} {_mm(R_d):.6f} {_mm(0.12):.6f}" rgba="0.12 0.36 0.82 1" contype="0" conaffinity="0"/>
      <body name="b_{dc}_L" pos="0 0 0">
        <joint name="j_vfold_{dc}_L" type="hinge" axis="0 1 0"/>
        <geom name="g_{dc}_L" type="mesh" mesh="mesh_{dc}_L" pos="{_mm(-R):.6f} 0 0" material="mat_{dc}" contype="0" conaffinity="0"/>
        <geom name="g_rtab_{dc}_Lf" type="box" pos="{_mm(-R_d - 1.75):.6f} 0 0" size="{_mm(1.75):.6f} {_mm(2.0):.6f} {_mm(0.5*t_paper):.6f}" rgba="0.86 0.24 0.18 1" contype="0" conaffinity="0"/>
{sL_xml}
      </body>
      <body name="b_{dc}_R" pos="0 0 0">
        <joint name="j_vfold_{dc}_R" type="hinge" axis="0 -1 0"/>
        <geom name="g_{dc}_R" type="mesh" mesh="mesh_{dc}_R" pos="{_mm(+R):.6f} 0 0" material="mat_{dc}" contype="0" conaffinity="0"/>
        <geom name="g_rtab_{dc}_Rf" type="box" pos="{_mm(+R_d + 1.75):.6f} 0 0" size="{_mm(1.75):.6f} {_mm(2.0):.6f} {_mm(0.5*t_paper):.6f}" rgba="0.86 0.24 0.18 1" contype="0" conaffinity="0"/>
{sR_xml}
      </body>
    </body>""")

    f1_foot_j = ""
    if fl is not None:
        fc = fl["code"]
        z_fl = float(fl["z_bottom_mm"])
        stem_h = float(fl["stem_height_mm"])
        f_info = part_map.get(fc, {})
        asset_lines.append(f'    <texture name="tex_{fc}" type="2d" file="{proc_dir}/mj_{fc}.png"/>')
        asset_lines.append(f'    <material name="mat_{fc}" texture="tex_{fc}" emission="0.35" specular="0.05" shininess="0.05"/>')
        asset_lines.append(f'    <mesh name="mesh_{fc}" file="{mesh_dir}/flame_{fc}.obj"/>')
        notch_xml = []
        for ni, nt in enumerate(f_info.get("core_notches_mm", [])):
            zn = float(nt["z_mm"])
            y_in = float(nt.get("y_inner_mm", 2.4))
            y_out = float(nt.get("y_outer_mm", 6.2))
            notch_xml.append(
                f'      <geom name="g_f1_nt_{ni}" type="box" pos="0 {_mm(0.5*(y_in+y_out)):.6f} {_mm(zn):.6f}" '
                f'size="{_mm(0.8*t_paper):.6f} {_mm(0.5*(y_out-y_in)):.6f} {_mm(0.6):.6f}" rgba="0.72 0.08 0.48 1" contype="0" conaffinity="0"/>'
            )
        f1_foot_j = f"j_fold_{fc}_bot"
        body_lines.append(f"""
    <body name="asm_{fc}" pos="0 {_mm(origin_y):.6f} 0">
      <joint name="jy_{fc}" type="slide" axis="0 1 0"/>
      <joint name="jz_{fc}" type="slide" axis="0 0 1"/>
      <geom name="g_core_low" type="box" pos="0 {_mm(2.0):.6f} {_mm(20.0):.6f}" size="{_mm(0.5*t_paper):.6f} {_mm(4.2):.6f} {_mm(19.8):.6f}" rgba="0.96 0.92 0.80 1" contype="0" conaffinity="0"/>
      <geom name="g_core_stem" type="box" pos="0 {_mm(0.1):.6f} {_mm(0.5*(39.8+stem_h)):.6f}" size="{_mm(0.5*t_paper):.6f} {_mm(2.3):.6f} {_mm(0.5*(stem_h-39.8)):.6f}" rgba="0.96 0.92 0.80 1" contype="0" conaffinity="0"/>
{chr(10).join(notch_xml)}
      <geom name="g_{fc}" type="mesh" mesh="mesh_{fc}" pos="0 0 {_mm(z_fl):.6f}" material="mat_{fc}" contype="0" conaffinity="0"/>
      <geom name="g_tabn_{fc}" type="box" pos="0 {_mm(-0.2):.6f} {_mm(-0.5):.6f}" size="{_mm(0.5*t_paper):.6f} {_mm(2.0):.6f} {_mm(0.5):.6f}" rgba="0.88 0.56 0.22 1" contype="0" conaffinity="0"/>
      <body name="b_foot_{fc}" pos="0 {_mm(-0.2):.6f} {_mm(-1.0):.6f}">
        <joint name="{f1_foot_j}" type="hinge" axis="0 1 0" range="-95 95"/>
        <geom name="g_foot_{fc}" type="box" pos="0 {_mm(2.0):.6f} {_mm(-2.25):.6f}" size="{_mm(0.5*t_paper):.6f} {_mm(4.0):.6f} {_mm(2.25):.6f}" rgba="0.86 0.24 0.18 1" contype="0" conaffinity="0"/>
      </body>
    </body>""")

    s1_slots_xml = _slot_boxes_xml(s1_part.get("slots", []), z_mm=0.0, thickness_mm=0.55, prefix="s1slot")
    xml_path = os.path.join(paths.sim_dir, "assembly_guide_scene.xml")
    xml = f"""<mujoco model="{manifest['card_id']}_explicit_assembly">
  <compiler angle="degree" coordinate="local" boundmass="0.001" boundinertia="1e-6"/>
  <visual>
    <global offwidth="960" offheight="720" fovy="38"/>
    <headlight ambient="0.42 0.40 0.38" diffuse="0.36 0.34 0.30" specular="0.08 0.08 0.08"/>
    <rgba haze="0.06 0.08 0.14 1"/>
  </visual>
  <asset>
{chr(10).join(asset_lines)}
  </asset>
  <worldbody>
    <light pos="0.28 0.28 0.44" dir="-0.50 -0.50 -0.75" directional="true" diffuse="0.72 0.67 0.58" castshadow="true"/>
    <light pos="-0.25 -0.25 -0.35" dir="0.45 0.45 0.72" directional="true" diffuse="0.55 0.56 0.62" castshadow="false"/>
    <body name="sheet1_root" pos="0 0 0">
      <geom name="geom_base_L" type="mesh" mesh="mesh_base_L" material="mat_spread_L" contype="0" conaffinity="0"/>
      <geom name="geom_base_R" type="mesh" mesh="mesh_base_R" material="mat_spread_R" contype="0" conaffinity="0"/>
{s1_slots_xml}
    </body>
    <body name="sheet2_cover_asm" pos="0 0 -0.00105">
      <joint name="jz_sheet2" type="slide" axis="0 0 1"/>
      <body name="s2_L" pos="0 0 0">
        <joint name="j_s2_L" type="hinge" axis="0 1 0"/>
        <geom name="geom_cover_L" type="mesh" mesh="mesh_cover_L" material="mat_back_cover" contype="0" conaffinity="0"/>
      </body>
      <body name="s2_R" pos="0 0 0">
        <joint name="j_s2_R" type="hinge" axis="0 -1 0"/>
        <geom name="geom_cover_R" type="mesh" mesh="mesh_cover_R" material="mat_front_cover" contype="0" conaffinity="0"/>
      </body>
    </body>
{"".join(body_lines)}
  </worldbody>
</mujoco>
"""
    with open(xml_path, "w") as f:
        f.write(xml)

    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=720, width=960)
    fonts = _load_hud_fonts()
    card_title = f"{rp['banner_title']}  |  Explicit Assembly & Tab Mounting"
    ctr = list(rp["hero_lookat_m"])
    dist = float(rp["corner_distance_m"]) * 1.12

    frames: List[np.ndarray] = []
    sb_panels: List[Tuple[str, np.ndarray]] = []
    placed_drums = set()
    placed_discs = set()
    placed_f1 = False

    def reset_hide_all():
        for i in range(model.nq):
            data.qpos[i] = 0.0
        _set_joint(model, data, "jz_curl_C1_L", 2.5)
        _set_joint(model, data, "jz_curl_C1_R", 2.5)
        for lay in layers:
            for side in ("L", "R"):
                bid = f"{lay['code']}_{side}"
                _set_joint(model, data, f"jz_{bid}", 0.0 if bid in placed_drums else 2.5)
            if lay.get("disc_code"):
                dc = lay["disc_code"]
                _set_joint(model, data, f"jz_{dc}", 0.0 if dc in placed_discs else 2.5)
        if fl is not None:
            _set_joint(model, data, f"jz_{fl['code']}", 0.0 if placed_f1 else 2.5)
        _set_joint(model, data, "jz_sheet2", -2.5)

    def set_curl_band(prefix: str, side: str, jlist: List[str], curl_frac: float, ox: float, oy: float, oz: float):
        _set_joint(model, data, f"jx_curl_{prefix}", ox)
        _set_joint(model, data, f"jy_curl_{prefix}", oy)
        _set_joint(model, data, f"jz_curl_{prefix}", oz)
        sgn_side = -1.0 if side == "L" else +1.0
        step_rad = curl_frac * (math.pi / 12.0)
        for jnm in jlist:
            # '+p' wing curls inward toward x=0 (-sgn_side in X), '-m' wing curls opposite sign!
            sgn_w = -1.0 if "_p_" in jnm else +1.0
            _set_joint(model, data, jnm, sgn_side * sgn_w * step_rad)

    def push(badge: str, cap: str, lookat, d: float, az: float, el: float, sb_lbl: str = ""):
        mujoco.mj_forward(model, data)
        raw = _render_cam(renderer, data, lookat, d, az, el)
        if sb_lbl:
            sb_panels.append((sb_lbl, raw.copy()))
        frames.append(_annotate_frame(raw, card_title, badge, cap, fonts))

    # STEP 1A: FLAT PAPER BANDS -> CURL INTO 360 DEG ROUND DRUM & INTERLOCK MAGENTA VERTICAL SLIT-LOCKS!
    for k in range(28):
        reset_hide_all()
        if k < 16:
            cf = _ease(k / 15.0)
            sep_x = _mm(16.0 * (1.0 - 0.5 * cf))
            set_curl_band("C1_L", "L", curl_jL, cf, -sep_x, _mm(-4.0), _mm(22.0))
            set_curl_band("C1_R", "R", curl_jR, cf, +sep_x, _mm(-4.0), _mm(22.0))
            cap = f"Roll flat cutout strips C1(L) & C1(R) gently into smooth curves ({int(cf*100)}% curved)."
        else:
            ts = _ease((k - 16) / 11.0)
            sep_x = _mm(8.0 * (1.0 - ts))
            dz_R = _mm(24.0 * (1.0 - ts))  # C1_R (cut UP from bottom) slides straight DOWN into C1_L (cut DOWN from top)!
            set_curl_band("C1_L", "L", curl_jL, 1.0, -sep_x, _mm(-4.0), _mm(22.0))
            set_curl_band("C1_R", "R", curl_jR, 1.0, +sep_x, _mm(-4.0), _mm(22.0) + dz_R)
            cap = "Slide C1(R) straight DOWN into C1(L)'s magenta vertical end slits (↓R into ↑L, zero solid penetration)!"
        push("STEP 1A — CURL FLAT BANDS & LOCK VERTICAL SLIT-LOCKS", cap,
             [0.0, 0.0, 0.032], 0.21, -66.0 + 0.5 * k, -26.0,
             sb_lbl="1. Curl Flat Strips & Slit-Lock" if k == 8 else "")

    # STEP 1B: CLOSE-UP ZERO-BEND DROP & +4mm SLIDE OF C1 ONTO SHEET 1 + UNDERSIDE FOLD-FLAT!
    c1L, c1R = f"{lay1['code']}_L", f"{lay1['code']}_R"
    for k in range(22):
        reset_hide_all()
        if k < 12:
            t = _ease(k / 11.0)
            _set_joint(model, data, f"jz_{c1L}", _mm(24.0 * (1.0 - t)))
            _set_joint(model, data, f"jz_{c1R}", _mm(24.0 * (1.0 - t)))
            _set_joint(model, data, f"jy_{c1L}", _mm(-4.0))
            _set_joint(model, data, f"jy_{c1R}", _mm(-4.0))
            cap = "Drop C1's flat bottom L-tabs straight through Sheet 1's dark-red slots (ZERO bending!)."
        else:
            ts = _ease((k - 12) / 9.0)
            _set_joint(model, data, f"jz_{c1L}", 0.0)
            _set_joint(model, data, f"jz_{c1R}", 0.0)
            _set_joint(model, data, f"jy_{c1L}", _mm(-4.0 * (1.0 - ts)))
            _set_joint(model, data, f"jy_{c1R}", _mm(-4.0 * (1.0 - ts)))
            cap = f"Slide C1 +{4.0*ts:.1f} mm forward so both bottom L-feet hook securely under Sheet 1!"
        push("STEP 1B — DROP & SLIDE C1 BASE TABS INTO SHEET 1", cap,
             [0.0, 0.0, 0.010], 0.16, -56.0 - 0.6 * k, -18.0,
             sb_lbl="2. Drop & Slide C1 Tabs" if k == 6 else "")
    placed_drums.update({c1L, c1R})

    # STEP 1C: UNDERSIDE CAMERA VIEW — Watch C1's Bottom L-Hook Feet Fold 90 deg Flat Under Sheet 1!
    for k in range(24):
        reset_hide_all()
        if k < 8:
            tc = _ease(k / 7.0)
            el = -18.0 + 48.0 * tc
            fold = 0.0
            cap = "Look underneath Sheet 1: C1's two bottom L-hook feet sit hooked under the cardstock."
        else:
            el = 30.0
            fold = 90.0 * _ease((k - 8) / 14.0)
            cap = f"Fold C1's bottom locking feet flat against the underside of Sheet 1 ({fold:.0f}° -> 90° flat!)."
        _set_joint(model, data, c1_foot_joints[0], math.radians(+fold))
        _set_joint(model, data, c1_foot_joints[1], math.radians(-fold))
        push("STEP 1C — UNDERSIDE VIEW: FOLD C1 FEET FLAT", cap,
             [0.0, 0.0, -0.004], 0.16, -72.0 - 0.8 * k, el,
             sb_lbl="3. Underside: Fold Base Feet" if k == 16 else "")

    # STEP 2: VALLEY-FOLD CIRCULAR TOP D1 + RIGID DROP-AND-TWIST LOCK INTO C1'S OPEN-TOP L-CHUTES!
    dc1 = lay1["disc_code"]
    tw1 = round(math.degrees(5.2 / float(lay1["radius_mm"])), 1)
    for k in range(28):
        reset_hide_all()
        _set_joint(model, data, c1_foot_joints[0], math.radians(+90.0))
        _set_joint(model, data, c1_foot_joints[1], math.radians(-90.0))
        if k < 12:
            ang_v = 48.0 * math.sin(math.pi * k / 11.0)
            _set_joint(model, data, f"jz_{dc1}", _mm(34.0))
            _set_joint(model, data, f"j_twist_{dc1}", math.radians(-tw1))
            _set_joint(model, data, f"j_vfold_{dc1}_L", math.radians(ang_v))
            _set_joint(model, data, f"j_vfold_{dc1}_R", math.radians(ang_v))
            cap = f"Score & pre-fold D1 along its BLUE center valley crease ({ang_v:.0f}° fold test)."
            el = -24.0
        elif k < 20:
            t = _ease((k - 12) / 7.0)
            _set_joint(model, data, f"jz_{dc1}", _mm(34.0 * (1.0 - t)))
            _set_joint(model, data, f"j_twist_{dc1}", math.radians(-tw1))
            cap = f"Drop flat rigid D1 straight down into C1's open-top L-chutes at -{tw1:.1f}° (ZERO bending!)."
            el = -24.0
        else:
            ts = _ease((k - 20) / 7.0)
            _set_joint(model, data, f"jz_{dc1}", 0.0)
            _set_joint(model, data, f"j_twist_{dc1}", math.radians(-tw1 * (1.0 - ts)))
            cap = f"Twist D1 +{tw1*ts:.1f}° CCW so both flat rim ears lock inside C1's horizontal L-channels!"
            el = -24.0
        push("STEP 2 — VALLEY-FOLD D1 & DROP-AND-TWIST LOCK", cap,
             [0.0, 0.0, 0.028], 0.19, -76.0 + 0.5 * k, el,
             sb_lbl="4. Valley-Fold D1 & Twist-Lock" if k == 6 else "")
    placed_discs.add(dc1)

    # STEP 3: MOUNT LAYER 2 DRUM C2 + VALLEY-FOLD D2 + MOUNT ROUND CANDLE C3 (ALL FLAT KEYED L-HOOKS!)
    for li in (1, 2):
        lay = layers[li]
        bL, bR = f"{lay['code']}_L", f"{lay['code']}_R"
        lbl = "Layer 2 Drum C2" if li == 1 else "Round Candle C3"
        parent_lbl = "D1" if li == 1 else "D2"
        for k in range(18):
            reset_hide_all()
            _set_joint(model, data, c1_foot_joints[0], math.radians(+90.0))
            _set_joint(model, data, c1_foot_joints[1], math.radians(-90.0))
            if k < 10:
                t = _ease(k / 9.0)
                _set_joint(model, data, f"jz_{bL}", _mm(34.0 * (1.0 - t)))
                _set_joint(model, data, f"jz_{bR}", _mm(34.0 * (1.0 - t)))
                _set_joint(model, data, f"jy_{bL}", _mm(-4.0))
                _set_joint(model, data, f"jy_{bR}", _mm(-4.0))
                cap = f"Drop {lbl}'s flat bottom L-tabs straight through {parent_lbl}'s vertical slots (ZERO bending!)."
            else:
                ts = _ease((k - 10) / 7.0)
                _set_joint(model, data, f"jz_{bL}", 0.0)
                _set_joint(model, data, f"jz_{bR}", 0.0)
                _set_joint(model, data, f"jy_{bL}", _mm(-4.0 * (1.0 - ts)))
                _set_joint(model, data, f"jy_{bR}", _mm(-4.0 * (1.0 - ts)))
                cap = f"Slide {lbl} +{4.0*ts:.1f} mm forward — flat L-hooks catch underneath {parent_lbl}!"
            push(f"STEP 3{chr(65+li-1)} — MOUNT {lbl.upper()} ONTO {parent_lbl}", cap,
                 [0.0, 0.0, 0.036], 0.21, -64.0 - 0.5 * k, -22.0)
        placed_drums.update({bL, bR})

        if lay.get("disc_code"):
            dc = lay["disc_code"]
            tw_k = round(math.degrees(5.2 / float(lay["radius_mm"])), 1)
            for k in range(18):
                reset_hide_all()
                _set_joint(model, data, c1_foot_joints[0], math.radians(+90.0))
                _set_joint(model, data, c1_foot_joints[1], math.radians(-90.0))
                if k < 7:
                    ang_v = 44.0 * math.sin(math.pi * k / 6.0)
                    _set_joint(model, data, f"jz_{dc}", _mm(26.0))
                    _set_joint(model, data, f"j_twist_{dc}", math.radians(-tw_k))
                    _set_joint(model, data, f"j_vfold_{dc}_L", math.radians(ang_v))
                    _set_joint(model, data, f"j_vfold_{dc}_R", math.radians(ang_v))
                    cap = "Score & valley-fold Circular Top D2 along its blue center crease."
                elif k < 13:
                    t = _ease((k - 7) / 5.0)
                    _set_joint(model, data, f"jz_{dc}", _mm(26.0 * (1.0 - t)))
                    _set_joint(model, data, f"j_twist_{dc}", math.radians(-tw_k))
                    cap = f"Drop flat rigid D2 straight down into C2's open-top L-chutes at -{tw_k:.1f}° (ZERO bending!)."
                else:
                    ts = _ease((k - 13) / 4.0)
                    _set_joint(model, data, f"jz_{dc}", 0.0)
                    _set_joint(model, data, f"j_twist_{dc}", math.radians(-tw_k * (1.0 - ts)))
                    cap = f"Twist D2 +{tw_k*ts:.1f}° CCW to lock both flat rim ears into C2's L-channels!"
                push("STEP 3B — VALLEY-FOLD & DROP-AND-TWIST LOCK D2", cap,
                     [0.0, 0.0, 0.042], 0.20, -72.0 + 0.5 * k, -26.0)
            placed_discs.add(dc)

    # STEP 4: DROP & +4mm SLIDE NOTCHED CENTRAL SPINE CORE + FLAME F1 (KEYS ENTIRE CAKE!) + SEAL SHEET 2!
    if fl is not None:
        fc = fl["code"]
        for k in range(26):
            reset_hide_all()
            _set_joint(model, data, c1_foot_joints[0], math.radians(+90.0))
            _set_joint(model, data, c1_foot_joints[1], math.radians(-90.0))
            if k < 15:
                t = _ease(k / 14.0)
                _set_joint(model, data, f"jz_{fc}", _mm(64.0 * (1.0 - t)))
                _set_joint(model, data, f"jy_{fc}", _mm(-4.0))
                cap = "Drop Notched Spine Core + Flame F1 straight through C3, D2, D1 & Sheet 1 (ZERO bending!)."
            else:
                ts = _ease((k - 15) / 10.0)
                _set_joint(model, data, f"jz_{fc}", 0.0)
                _set_joint(model, data, f"jy_{fc}", _mm(-4.0 * (1.0 - ts)))
                _set_joint(model, data, f1_foot_j, math.radians(90.0 * ts))
                cap = f"Slide F1 +{4.0*ts:.1f} mm forward -> notches lock D1 & D2 and key ALL tiers against un-sliding!"
            push("STEP 4 — DROP & LOCK NOTCHED CORE F1 (KEYS ALL TIERS)", cap,
                 [0.0, 0.0, 0.040], 0.22, -74.0 + 0.5 * k, -20.0,
                 sb_lbl="5. Drop & Lock Notched Core F1" if k == 8 else "")
        placed_f1 = True

    # STEP 5: Mountain-Fold Outer Cover Sleeve (Sheet 2) & Seat Beneath Sheet 1 + 360 deg Orbit!
    for k in range(20):
        reset_hide_all()
        _set_joint(model, data, c1_foot_joints[0], math.radians(+90.0))
        _set_joint(model, data, c1_foot_joints[1], math.radians(-90.0))
        if f1_foot_j:
            _set_joint(model, data, f1_foot_j, math.radians(90.0))
        if k < 10:
            ang_m = -26.0 * math.sin(math.pi * k / 9.0)
            _set_joint(model, data, "jz_sheet2", _mm(-22.0))
            _set_joint(model, data, "j_s2_L", math.radians(ang_m))
            _set_joint(model, data, "j_s2_R", math.radians(ang_m))
            cap = "Mountain-fold Outer Cover Sleeve (Sheet 2) along its spine crease."
        else:
            t = _ease((k - 10) / 9.0)
            _set_joint(model, data, "jz_sheet2", _mm(-22.0 * (1.0 - t)))
            cap = "Seat Sheet 1 into Sheet 2's corner pockets — seals all underside base tabs completely flat!"
        push("STEP 5 — FOLD & ATTACH OUTER COVER SLEEVE (SHEET 2)", cap,
             ctr, dist * 1.05, -62.0 + 0.6 * k, -16.0)

    for k in range(30):
        reset_hide_all()
        _set_joint(model, data, c1_foot_joints[0], math.radians(+90.0))
        _set_joint(model, data, c1_foot_joints[1], math.radians(-90.0))
        if f1_foot_j:
            _set_joint(model, data, f1_foot_j, math.radians(90.0))
        _set_joint(model, data, "jz_sheet2", 0.0)
        az = -52.0 + 360.0 * k / 30.0
        el = -21.0 - 5.0 * math.sin(2.0 * math.pi * k / 30.0)
        push("COMPLETE — 360° SMOOTH ROUND POP-UP CAKE & CANDLE",
             "100% glue-free & zero bending-to-fit. Every tab, notch, and crease physically locked!",
             ctr, dist * 0.90, az, el, sb_lbl="6. Complete 360° Round Cake" if k == 2 else "")

    vid_path = os.path.join(paths.renders_dir, "assembly_guide_animation.mp4")
    encode_av1_video(frames, vid_path, fps=14, crf=28, preset=8)
    _save_storyboard(sb_panels, f"{rp['banner_title']} — Explicit Assembly & Tab Mounting Storyboard",
                     os.path.join(paths.renders_dir, "assembly_guide_storyboard.png"))
    sz_kb = os.path.getsize(vid_path) / 1024.0
    print(f"  [{manifest['card_id']}] Rendered explicit assembly AV1 MP4 ({len(frames)} frames, {sz_kb:.1f} KB) + storyboard.")
    return vid_path


def run_assembly_video_pipeline(paths: CardPaths) -> str:
    """Render the explicit 3D zero-bend assembly & tab-mounting animation + 6-panel storyboard for any card."""
    paths.ensure_dirs()
    manifest = load_interchange_manifest(paths.manifest_path)
    mech = manifest.get("kinematics", {}).get("mechanism_type", "diagonal_sliceform_45")
    if mech == "deformable_cylinders_180":
        return _run_cylinder_assembly_video(manifest, paths)
    return _run_sliceform_assembly_video(manifest, paths)
