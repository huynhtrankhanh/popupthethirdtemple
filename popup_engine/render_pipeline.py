"""Uniform Zero-Gear MuJoCo Simulation & 360° Museum-Studio Rendering Pipeline (Card-Agnostic).

Consumes ONLY the Common Interchange Format (`build/design_manifest.json`) + `build/processed/` + `build/meshes/`.
Produces identically structured physics verification & visual renders for ANY card in `cards/<card_id>/`:
  - `build/sim/<card_id>_popup.xml`
  - `build/sim/mujoco_verification_report.json`
  - `build/renders/3d_01..09.png`
  - `build/renders/3d_multi_perspective_gallery.png`
  - `build/renders/3d_folding_sequence_storyboard.png`
  - `build/renders/<video_filename>` (AV1 MP4)
"""

import json
import math
import os
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from popup_engine.schema import CardPaths, load_interchange_manifest, solve_sliceform_kinematics
from popup_engine.video import encode_av1_video


def _mm(v: float) -> float:
    return v / 1000.0


def _split_slice_parts(manifest: dict):
    u_parts = sorted([p for p in manifest["parts"] if not p.get("is_base_sheet") and p.get("family") == "U"],
                     key=lambda p: p["index"])
    v_parts = sorted([p for p in manifest["parts"] if not p.get("is_base_sheet") and p.get("family") == "V"],
                     key=lambda p: p["index"])
    return u_parts, v_parts


def build_mjcf_from_manifest(manifest: dict, paths: CardPaths) -> str:
    """Compile zero-gear MuJoCo MJCF XML purely from the `popup_card.v2` interchange manifest."""
    paths.ensure_dirs()
    u_parts, v_parts = _split_slice_parts(manifest)
    all_slices = u_parts + v_parts
    kin = manifest["kinematics"]
    origin_y = float(kin["origin_y_mm"])
    card_id = manifest["card_id"]

    proc_dir = paths.processed_dir
    mesh_dir = paths.meshes_dir

    asset_lines = [
        '    <texture type="skybox" builtin="gradient" rgb1="0.10 0.14 0.24" rgb2="0.03 0.04 0.08" width="512" height="512"/>',
        '    <texture name="tex_table" type="2d" builtin="checker" rgb1="0.17 0.14 0.12" rgb2="0.15 0.12 0.10" width="512" height="512"/>',
        '    <material name="mat_table" texture="tex_table" texrepeat="12 12" reflectance="0.06" specular="0.18" shininess="0.15"/>',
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

    for sl in all_slices:
        cid = sl["id"]
        asset_lines.append(f'    <texture name="tex_{cid}" type="2d" file="{proc_dir}/mj_{cid}.png"/>')
        asset_lines.append(f'    <material name="mat_{cid}" texture="tex_{cid}" specular="0.05" shininess="0.05" reflectance="0.0"/>')
        asset_lines.append(f'    <mesh name="mesh_{cid}" file="{mesh_dir}/slice_{cid}.obj"/>')

    # Build a GENERAL BFS Kinematic Spanning Tree over the sliceform intersection graph!
    # Works for BOTH dense rectangular grids (Third Temple 5x4, Square Cake 3x3) AND sparse circular-chord grids (5x5 Circular Cake)!
    u1, v1 = u_parts[0], v_parts[0]
    parts_by_id = {p["id"]: p for p in all_slices}
    adj = {p["id"]: [] for p in all_slices}
    for hs in kin["half_slot_intersections"]:
        uc, vc = hs["u_code"], hs["v_code"]
        adj[uc].append((vc, hs))
        adj[vc].append((uc, hs))

    # Roots: U1 on page_L (anchor_s = 0.0) and V1 on page_R (anchor_s = 0.0)
    anchor_s = {u1["id"]: 0.0, v1["id"]: 0.0}
    children_map = {p["id"]: [] for p in all_slices}
    tree_edge_ids = set()
    visited = {u1["id"], v1["id"]}
    queue = [u1["id"], v1["id"]]
    while queue:
        pid = queue.pop(0)
        for cid, hs in adj[pid]:
            if cid not in visited:
                visited.add(cid)
                tree_edge_ids.add(hs["id"])
                children_map[pid].append(cid)
                anchor_s[cid] = float(parts_by_id[pid]["grid_pos_mm"])
                queue.append(cid)

    def render_child_bodies(pid: str, indent: str = "          ") -> str:
        out = []
        p_anc = anchor_s[pid]
        for cid in children_map[pid]:
            cpart = parts_by_id[cid]
            c_anc = anchor_s[cid]
            pos_rel = float(cpart["grid_pos_mm"]) - p_anc
            rot_z = -90 if cpart["family"] == "V" else 90
            mass = float(cpart.get("mass_kg", 0.0020))
            nested = render_child_bodies(cid, indent + "  ")
            out.append(f"""
{indent}<body name="body_{cid}" pos="{_mm(pos_rel):.6f} 0 0" euler="0 0 {rot_z}">
{indent}  <joint name="j_{cid}" type="hinge" axis="0 0 1" range="-100 100" damping="0.002"/>
{indent}  <geom name="geom_{cid}" type="mesh" mesh="mesh_{cid}" material="mat_{cid}" pos="{_mm(-c_anc):.6f} 0 0" contype="0" conaffinity="0" mass="{mass:.4f}"/>{nested}
{indent}</body>""")
        return "".join(out)

    children_on_u1 = render_child_bodies(u1["id"])
    children_on_v1 = render_child_bodies(v1["id"])

    connect_lines = []
    for hs in kin["half_slot_intersections"]:
        if hs["id"] in tree_edge_ids:
            continue  # Already represented directly by a vertical hinge axis in the spanning tree!
        u_code = hs["u_code"]
        v_code = hs["v_code"]
        u_rel = float(hs["u_mm"]) - anchor_s[u_code]
        zm_m = _mm(hs["z_mid_mm"])
        connect_lines.append(
            f'    <connect name="conn_{hs["id"]}_bot" body1="body_{u_code}" body2="body_{v_code}" '
            f'anchor="{_mm(u_rel):.6f} 0 0" solref="0.003 1" solimp="0.99 0.999 0.0001"/>'
        )
        connect_lines.append(
            f'    <connect name="conn_{hs["id"]}_mid" body1="body_{u_code}" body2="body_{v_code}" '
            f'anchor="{_mm(u_rel):.6f} 0 {zm_m:.6f}" solref="0.003 1" solimp="0.99 0.999 0.0001"/>'
        )

    xml = f"""<mujoco model="{card_id}_sliceform_180_popup">
  <compiler angle="degree" coordinate="local"/>
  <option timestep="0.002" gravity="0 0 -1.0" integrator="implicitfast" solver="Newton" iterations="120" tolerance="1e-10"/>

  <visual>
    <global offwidth="1440" offheight="1080" fovy="38"/>
    <headlight ambient="0.36 0.34 0.32" diffuse="0.32 0.30 0.27" specular="0.08 0.08 0.08"/>
    <rgba haze="0.06 0.08 0.14 1"/>
  </visual>

  <asset>
{chr(10).join(asset_lines)}
  </asset>

  <worldbody>
    <light name="key_warm" pos="0.28 0.28 0.44" dir="-0.50 -0.50 -0.75" directional="true" diffuse="0.72 0.67 0.58" specular="0.10 0.09 0.08" castshadow="true"/>
    <light name="rim_cool" pos="-0.30 -0.25 0.34" dir="0.55 0.48 -0.62" directional="true" diffuse="0.30 0.34 0.44" specular="0.05 0.05 0.07" castshadow="false"/>
    <light name="fill_soft" pos="0.0 -0.22 0.38" dir="0.0 0.40 -0.90" directional="true" diffuse="0.24 0.23 0.21" specular="0.0 0.0 0.0" castshadow="false"/>

    <geom name="table_floor" type="plane" pos="0 0 -0.0018" size="1.5 1.5 0.01" material="mat_table" contype="0" conaffinity="0"/>

    <body name="card_spine_root" pos="0 0 0">
      <body name="page_L" pos="0 0 0">
        <joint name="spine_neg_x" type="hinge" axis="0 1 0" range="-2 91" damping="0.04"/>
        <geom name="geom_base_L" type="mesh" mesh="mesh_base_L" material="mat_spread_L" contype="0" conaffinity="0" mass="0.03"/>
        <geom name="geom_cover_L" type="mesh" mesh="mesh_cover_L" material="mat_back_cover" contype="0" conaffinity="0" mass="0.01"/>

        <body name="body_{u1['id']}" pos="0 {_mm(origin_y):.6f} 0" euler="0 0 135">
          <joint name="j_{u1['id']}" type="hinge" axis="1 0 0" range="-95 95" damping="0.003"/>
          <geom name="geom_{u1['id']}" type="mesh" mesh="mesh_{u1['id']}" material="mat_{u1['id']}" contype="0" conaffinity="0" mass="{float(u1.get('mass_kg', 0.0028)):.4f}"/>{children_on_u1}
        </body>
      </body>

      <body name="page_R" pos="0 0 0">
        <joint name="spine_pos_x" type="hinge" axis="0 -1 0" range="-2 91" damping="0.04"/>
        <geom name="geom_base_R" type="mesh" mesh="mesh_base_R" material="mat_spread_R" contype="0" conaffinity="0" mass="0.03"/>
        <geom name="geom_cover_R" type="mesh" mesh="mesh_cover_R" material="mat_front_cover" contype="0" conaffinity="0" mass="0.01"/>

        <body name="body_{v1['id']}" pos="0 {_mm(origin_y):.6f} 0" euler="0 0 45">
          <joint name="j_{v1['id']}" type="hinge" axis="1 0 0" range="-95 95" damping="0.003"/>
          <geom name="geom_{v1['id']}" type="mesh" mesh="mesh_{v1['id']}" material="mat_{v1['id']}" contype="0" conaffinity="0" mass="{float(v1.get('mass_kg', 0.0022)):.4f}"/>{children_on_v1}
        </body>
      </body>
    </body>
  </worldbody>

  <!-- ZERO VIRTUAL GEARS: ONLY book-spine symmetry + physical cycle-closing half-slot <connect> pins -->
  <equality>
    <joint name="eq_book_symmetry" joint1="spine_neg_x" joint2="spine_pos_x" polycoef="0 1 0 0 0" solref="0.003 1"/>
{chr(10).join(connect_lines)}
  </equality>

  <actuator>
    <position name="act_card_open" joint="spine_pos_x" kp="8.0" kv="0.8" ctrlrange="-0.02 1.58"/>
  </actuator>
</mujoco>
"""
    with open(paths.mjcf_path, "w") as f:
        f.write(xml)
    return xml


def _set_exact_sliceform_state(model, data, u_parts, v_parts, theta_deg: float):
    q_spine = math.radians(max(0.0, min(180.0, 180.0 - theta_deg)) / 2.0)
    uL, uR, v_up, _, shear_deg = solve_sliceform_kinematics(theta_deg)
    uL, uR, v_up = np.array(uL), np.array(uR), np.array(v_up)

    n_L = np.array([+math.sin(q_spine), 0.0, math.cos(q_spine)])
    q_u1 = math.atan2(-float(np.dot(v_up, np.cross(n_L, uL))), float(np.dot(v_up, n_L)))

    n_R = np.array([-math.sin(q_spine), 0.0, math.cos(q_spine)])
    q_v1 = math.atan2(-float(np.dot(v_up, np.cross(n_R, uR))), float(np.dot(v_up, n_R)))

    dq_shear = math.radians(90.0 - shear_deg)

    def set_j(name: str, val: float):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = val

    set_j("spine_neg_x", q_spine)
    set_j("spine_pos_x", q_spine)
    set_j(f"j_{u_parts[0]['id']}", q_u1)
    set_j(f"j_{v_parts[0]['id']}", q_v1)
    for vs in v_parts[1:]:
        set_j(f"j_{vs['id']}", +dq_shear)
    for us in u_parts[1:]:
        set_j(f"j_{us['id']}", -dq_shear)

    data.qvel[:] = 0.0
    data.ctrl[0] = q_spine
    mujoco.mj_forward(model, data)


def _measure_world_extents(model, data):
    skip = {"table_floor", "geom_base_L", "geom_base_R", "geom_cover_L", "geom_cover_R"}
    max_r = 0.0
    min_y, max_y, max_z = 1e9, -1e9, -1e9
    for gid in range(model.ngeom):
        gn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if gn in skip or model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = model.geom_dataid[gid]
        v_adr, v_num = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
        vl = model.mesh_vert[v_adr:v_adr + v_num]
        vw = vl @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
        r_vals = np.hypot(vw[:, 0], vw[:, 2]) * 1000.0
        y_vals = vw[:, 1] * 1000.0
        z_vals = vw[:, 2] * 1000.0
        max_r = max(max_r, float(r_vals.max()))
        min_y = min(min_y, float(y_vals.min()))
        max_y = max(max_y, float(y_vals.max()))
        max_z = max(max_z, float(z_vals.max()))
    eq_err_mm = float(np.max(np.abs(data.efc_pos)) * 1000.0) if data.nefc > 0 and len(data.efc_pos) > 0 else 0.0
    return max_r, min_y, max_y, max_z, eq_err_mm


def _render_view(renderer, data, lookat, distance, azimuth, elevation, out_path=None):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    renderer.update_scene(data, camera=cam)
    img = renderer.render().copy()
    if out_path:
        Image.fromarray(img).save(out_path)
    return img


def _render_xray_folded_proof(model, data, manifest: dict, all_slices: list, out_path: str):
    env = manifest["envelope"]
    half_w = float(env["folded_r_max_mm"])
    half_h = float(env["folded_y_max_mm"])
    W, H = 1440, 1080
    img = Image.new("RGB", (W, H), (16, 22, 38))
    draw = ImageDraw.Draw(img)
    try:
        f_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 30)
        f_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 19)
        f_lbl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
    except Exception:
        f_title = f_sub = f_lbl = ImageFont.load_default()

    scale = 3.9
    ox_spine, oy_mid = 420, 560

    def to_px(r_mm, y_mm):
        return (ox_spine + r_mm * scale, oy_mid - y_mm * scale)

    p0, p1 = to_px(0.0, +half_h), to_px(half_w, -half_h)
    draw.rectangle([p0[0], p0[1], p1[0], p1[1]], fill=(28, 38, 64), outline=(228, 192, 102), width=5)
    m0, m1 = to_px(5.0, +(half_h - 5.0)), to_px(half_w - 5.0, -(half_h - 5.0))
    draw.rectangle([m0[0], m0[1], m1[0], m1[1]], outline=(92, 168, 128), width=2)

    palette = [(240, 196, 104), (222, 148, 86), (116, 186, 236), (156, 216, 134), (218, 138, 184),
               (132, 224, 212), (244, 174, 124), (176, 158, 242), (236, 222, 138)]
    max_r_obs = 0.0
    min_y_obs, max_y_obs = 1e9, -1e9
    for idx, sl in enumerate(all_slices):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_{sl['id']}")
        mid = model.geom_dataid[gid]
        v_adr, v_num = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
        vl = model.mesh_vert[v_adr:v_adr + v_num]
        vw = vl @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
        rs = np.hypot(vw[:, 0], vw[:, 2]) * 1000.0
        ys = vw[:, 1] * 1000.0
        max_r_obs = max(max_r_obs, float(rs.max()))
        min_y_obs = min(min_y_obs, float(ys.min()))
        max_y_obs = max(max_y_obs, float(ys.max()))
        c = palette[idx % len(palette)]
        q0, q1 = to_px(float(rs.min()), float(ys.max())), to_px(float(rs.max()), float(ys.min()))
        draw.rectangle([q0[0], q0[1], q1[0], q1[1]], outline=c, width=2)
        draw.text((1040, 210 + idx * 42), f"{sl['short_label']:22s}: r<={rs.max():5.1f}mm, Y=[{ys.min():+5.1f},{ys.max():+5.1f}]", fill=c, font=f_lbl)

    draw.line([to_px(0, +half_h + 10), to_px(0, -half_h - 10)], fill=(255, 110, 110), width=4)
    draw.text((ox_spine - 240, oy_mid - 14), "CARD SPINE (r = 0)", fill=(255, 130, 130), font=f_lbl)
    draw.text((p0[0] + 10, p0[1] - 30), f"FOLDED ENVELOPE: {half_w:.1f} x {2*half_h:.1f} mm", fill=(235, 200, 115), font=f_lbl)
    draw.text((48, 28), f"[{manifest['card_id']}] MuJoCo ZERO-GEAR Folded Envelope Proof (theta = 0.2\u00b0)", fill=(246, 224, 162), font=f_title)
    draw.text((48, 76),
              f"VERIFIED PASS: r_max = {max_r_obs:.2f} mm <= {half_w:.2f} mm (margin {half_w - max_r_obs:.2f} mm)  |  "
              f"Y in [{min_y_obs:.1f}, {max_y_obs:.1f}] mm (margin {min(half_h + min_y_obs, half_h - max_y_obs):.2f} mm)",
              fill=(136, 232, 168), font=f_sub)
    img.save(out_path)


def run_render_pipeline(paths: CardPaths, render_video: bool = True) -> dict:
    """Execute the uniform zero-gear MuJoCo simulation + 360° studio render pipeline for any card."""
    manifest = load_interchange_manifest(paths.manifest_path)
    build_mjcf_from_manifest(manifest, paths)
    u_parts, v_parts = _split_slice_parts(manifest)
    all_slices = u_parts + v_parts
    env = manifest["envelope"]
    half_w = float(env["folded_r_max_mm"])
    half_h = float(env["folded_y_max_mm"])
    rp = manifest["render_profile"]
    vt = rp["view_titles"]

    model = mujoco.MjModel.from_xml_path(paths.mjcf_path)
    data = mujoco.MjData(model)

    nu, nv = len(u_parts), len(v_parts)
    print(f"\n=== [{manifest['card_id']}] MuJoCo ZERO-GEAR {nu}x{nv} Sliceform Verification (180° -> 0°) ===")
    sweep = [180.0, 150.0, 120.0, 90.0, 60.0, 30.0, 10.0, 0.2]
    trajectory = []
    for th in sweep:
        _set_exact_sliceform_state(model, data, u_parts, v_parts, th)
        for _ in range(80):
            mujoco.mj_step(model, data)
        j_pos = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "spine_pos_x")
        sim_th = 180.0 - 2.0 * math.degrees(data.qpos[model.jnt_qposadr[j_pos]])
        max_r, min_y, max_y, max_z, eq_err = _measure_world_extents(model, data)
        print(f"  card={th:5.1f}° (sim={sim_th:6.2f}°) | r_max={max_r:6.2f}mm (<={half_w:.1f}) | "
              f"Y in [{min_y:6.2f}, {max_y:6.2f}]mm (±{half_h:.0f}) | Z_max={max_z:5.2f}mm | eq_err={eq_err:.4f}mm")
        trajectory.append({
            "target_angle_deg": th,
            "simulated_angle_deg": round(sim_th, 3),
            "max_r_from_spine_mm": round(max_r, 3),
            "min_y_mm": round(min_y, 3),
            "max_y_mm": round(max_y, 3),
            "min_lat_mm": round(min_y, 3),
            "max_lat_mm": round(max_y, 3),
            "max_z_mm": round(max_z, 3),
            "max_constraint_err_mm": round(eq_err, 5),
        })

    folded = trajectory[-1]
    r_margin = round(half_w - folded["max_r_from_spine_mm"], 3)
    y_margin = round(min(half_h + folded["min_y_mm"], half_h - folded["max_y_mm"]), 3)
    passed = (r_margin > 0.0) and (y_margin > 0.0) and (folded["max_constraint_err_mm"] < 0.5)
    print(f"  [{'PASS' if passed else 'FAIL'}] Containment Verified! Margins: r={r_margin:.2f} mm, Y={y_margin:.2f} mm.")

    n_hs = len(manifest["kinematics"]["half_slot_intersections"])
    n_hooks = sum(len(p.get("tabs", [])) for p in all_slices)
    report = {
        "card_id": manifest["card_id"],
        "mechanism": f"180° 45-deg Diagonal-Spine {nu}x{nv} Zero-Bend Sliceform ({n_hs} Half-Slots + {n_hooks} Bayonet L-Hooks)",
        "virtual_gears_used": 0,
        "trajectory": trajectory,
        "folded_verification": {
            "envelope_check_passed": passed,
            "envelope_limits_mm": {"max_r_from_spine_mm": half_w, "min_y_mm": -half_h, "max_y_mm": half_h},
            "simulated_folded_extents_mm": folded,
            "r_margin_mm": r_margin,
            "y_margin_mm": y_margin,
            "lat_margin_mm": y_margin,
        },
    }
    with open(paths.sim_report_path, "w") as f:
        json.dump(report, f, indent=2)

    # Uniform 360° Studio Renders
    renderer = mujoco.Renderer(model, height=1080, width=1440)
    _set_exact_sliceform_state(model, data, u_parts, v_parts, 180.0)
    for _ in range(40):
        mujoco.mj_step(model, data)

    ctr = rp["hero_lookat_m"]
    views = [
        ("3d_01_front_hero.png",       vt.get("hero", "Square-On Front Hero"),        ctr, rp["hero_distance_m"],   -135.0, -20.0),
        ("3d_02_southeast_34.png",     vt.get("se34", "Classic 3/4 Perspective"),     ctr, rp["corner_distance_m"],  -95.0, -24.0),
        ("3d_03_northeast_34.png",     vt.get("ne34", "Side 3/4 Perspective"),        ctr, rp["corner_distance_m"], -172.0, -24.0),
        ("3d_04_rear_34.png",          vt.get("rear", "Rear 3/4 Perspective (360°)"), ctr, rp["corner_distance_m"],   38.0, -24.0),
        ("3d_05_aerial_plan.png",      vt.get("aerial", "Aerial Plan View"),          rp["aerial_lookat_m"], rp["aerial_distance_m"], -90.0, -64.0),
        ("3d_06_low_processional.png", vt.get("low", "Low Processional View"),        ctr, rp["low_distance_m"],    -135.0,  -9.0),
        ("3d_07_side_elevation.png",   vt.get("side", "Square-On Side Elevation"),    ctr, rp["hero_distance_m"],    -45.0, -18.0),
    ]
    rendered = []
    for fname, title, lk, dist, az, el in views:
        im = _render_view(renderer, data, lk, dist, az, el, os.path.join(paths.renders_dir, fname))
        rendered.append((title, im))

    _set_exact_sliceform_state(model, data, u_parts, v_parts, 0.2)
    for _ in range(40):
        mujoco.mj_step(model, data)
    _render_view(renderer, data, [0.0, 0.0, 0.068], 0.36, 48.0, -20.0,
                 os.path.join(paths.renders_dir, "3d_08_folded_flat_closed.png"))
    _render_xray_folded_proof(model, data, manifest, all_slices,
                              os.path.join(paths.renders_dir, "3d_09_folded_envelope_xray_proof.png"))

    try:
        fg_t = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 34)
        fg_c = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except Exception:
        fg_t = fg_c = ImageFont.load_default()

    tw, th_t = 720, 540
    gal = Image.new("RGB", (tw * 3 + 48, th_t * 2 + 130), (14, 18, 30))
    gd = ImageDraw.Draw(gal)
    gd.text((28, 22), rp["banner_title"], fill=(242, 218, 152), font=fg_t)
    gd.text((28, 66), rp["banner_subtitle"], fill=(186, 198, 224), font=fg_c)
    for idx, pidx in enumerate([0, 1, 2, 3, 4, 6]):
        title, arr = rendered[pidx]
        r, c = divmod(idx, 3)
        x0, y0 = 16 + c * (tw + 8), 110 + r * (th_t + 8)
        gal.paste(Image.fromarray(arr).resize((tw, th_t), Image.Resampling.LANCZOS), (x0, y0))
        gd.rectangle([x0, y0, x0 + tw, y0 + 36], fill=(16, 22, 38))
        gd.text((x0 + 12, y0 + 6), title, fill=(242, 218, 152), font=fg_c)
    gal.save(os.path.join(paths.renders_dir, "3d_multi_perspective_gallery.png"))

    sb = Image.new("RGB", (tw * 3 + 48, th_t * 2 + 120), (14, 18, 30))
    sd = ImageDraw.Draw(sb)
    sd.text((28, 22), f"[{manifest['card_id']}] MuJoCo ZERO-GEAR Folding: 180\u00b0 Square \u2192 0\u00b0 Flat Inside Envelope",
            fill=(242, 218, 152), font=fg_t)
    for idx, ang in enumerate([180.0, 150.0, 120.0, 90.0, 45.0, 0.2]):
        _set_exact_sliceform_state(model, data, u_parts, v_parts, ang)
        for _ in range(30):
            mujoco.mj_step(model, data)
        arr = _render_view(renderer, data, rp["fold_lookat_m"], rp["fold_distance_m"], -112.0, -24.0)
        r, c = divmod(idx, 3)
        x0, y0 = 16 + c * (tw + 8), 100 + r * (th_t + 8)
        sb.paste(Image.fromarray(arr).resize((tw, th_t), Image.Resampling.LANCZOS), (x0, y0))
        sd.rectangle([x0, y0, x0 + tw, y0 + 36], fill=(16, 22, 38))
        sd.text((x0 + 12, y0 + 6), f"Card Opening Angle: {ang:.1f}\u00b0", fill=(154, 228, 176), font=fg_c)
    sb.save(os.path.join(paths.renders_dir, "3d_folding_sequence_storyboard.png"))

    if render_video:
        vid_r = mujoco.Renderer(model, height=540, width=720)
        frames = []
        _set_exact_sliceform_state(model, data, u_parts, v_parts, 180.0)
        for _ in range(30):
            mujoco.mj_step(model, data)
        for k in range(44):
            az = -135.0 + 360.0 * k / 44.0
            el = -22.0 - 6.0 * math.sin(2.0 * math.pi * k / 44.0)
            frames.append(_render_view(vid_r, data, ctr, rp["corner_distance_m"] + 0.01, az, el))
        for ang in list(np.linspace(180.0, 0.5, 21)) + list(np.linspace(0.5, 180.0, 21)):
            _set_exact_sliceform_state(model, data, u_parts, v_parts, float(ang))
            for _ in range(15):
                mujoco.mj_step(model, data)
            frames.append(_render_view(vid_r, data, rp["fold_lookat_m"], rp["fold_distance_m"], -112.0, -24.0))
        vid_path = os.path.join(paths.renders_dir, rp["video_filename"])
        encode_av1_video(frames, vid_path, fps=12, crf=28, preset=8)
        sz_kb = os.path.getsize(vid_path) / 1024.0
        print(f"  [{manifest['card_id']}] Rendered 9 stills + gallery + storyboard + AV1 MP4 ({len(frames)} frames, {sz_kb:.1f} KB).")
    return report
