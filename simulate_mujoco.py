"""MuJoCo 4.0 physics simulation, folded-envelope verification, and 360° multi-angle
3D rendering for the 100% PHYSICALLY REALIZABLE, 100% GLUE-FREE (Tab-and-Slot)
TRUE 180-Degree Third Temple A4 Pop-Up Card.

ZERO VIRTUAL GEARS ON ANY POP-UP PART · ZERO GLUE · ZERO BACKBOARD · ZERO KICKSTAND!

Physics architecture:
- ISO A4 Landscape Book Spread (297.0 x 210.0 mm flat open at theta = 180 deg)
  hinged symmetrically around the central spine X = 0 (`act_book_open`).
- Five concentric parallel spherical V-fold architectural tiers (beta = 60 deg):
  Each tier's Left & Right wings are real physical hinges along their base T-tab
  slots (`axis = ±sin60, cos60, 0`), joined at their shared vertical center crease
  by a physical `<connect>` constraint (2 DOFs - 2 constraints = 0 free DOFs,
  ZERO artificial `polycoef` gears!).
- Eight interlocking 3D horizontal terrace roof decks:
  Each roof deck is a real physical hinge along its rear T-tab slot on Tier k,
  locked into its front T-tab slot on Tier k+1 via a physical `<connect>` constraint
  (1 DOF - 1 constraint = 0 free DOFs!).
"""

import os
import math
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio.v2 as imageio

os.environ.setdefault("MUJOCO_GL", "osmesa")
import mujoco

from card_spec import (
    TIERS, ROOFS, SPREAD_WIDTH_MM, SPREAD_DEPTH_MM, FOLDED_R_MAX_MM,
    FOLDED_HALF_Y_MM, PAPER_THICKNESS_MM, BETA_RAD, SIN_B, COS_B,
    solve_vfold_kinematics,
)

BASE_DIR = "/home/ubuntu/popupthethirdtemple"
PROC_DIR = os.path.join(BASE_DIR, "assets", "processed")
MESH_DIR = os.path.join(BASE_DIR, "assets", "meshes")
RENDER_DIR = os.path.join(BASE_DIR, "renders")
XML_PATH = os.path.join(BASE_DIR, "third_temple_popup.xml")

os.makedirs(RENDER_DIR, exist_ok=True)


def mm(v: float) -> float:
    return v / 1000.0


def build_mjcf_xml():
    """Generate the ZERO-GEAR MuJoCo MJCF XML for the Tab-and-Slot 180° V-Fold Temple."""
    tiers_by_id = {t.id: t for t in TIERS}

    assets = []
    tex_items = [
        ("tex_spread_left", "mj_spread_left.png", "mat_spread_left"),
        ("tex_spread_right", "mj_spread_right.png", "mat_spread_right"),
        ("tex_cover_front", "mj_front_cover.png", "mat_cover_front"),
        ("tex_cover_back", "mj_back_cover.png", "mat_cover_back"),
    ]
    for t in TIERS:
        tex_items.append((f"tex_{t.code}", f"mj_{t.code}.png", f"mat_{t.code}"))

    for tname, fname, mname in tex_items:
        fpath = os.path.join(PROC_DIR, fname)
        assets.append(f'    <texture name="{tname}" type="2d" file="{fpath}"/>')
        assets.append(
            f'    <material name="{mname}" texture="{tname}" specular="0.12" shininess="0.2" reflectance="0.02"/>'
        )
    assets.append('    <material name="mat_table" rgba="0.20 0.18 0.17 1" specular="0.04" shininess="0.1"/>')

    mesh_files = [
        ("mesh_page_pos_x", "base_page_pos_x.obj"),
        ("mesh_page_neg_x", "base_page_neg_x.obj"),
        ("mesh_cover_front", "base_cover_front.obj"),
        ("mesh_cover_back", "base_cover_back.obj"),
    ]
    for t in TIERS:
        mesh_files.append((f"mesh_{t.code}_wing_L", f"{t.code}_wing_L.obj"))
        mesh_files.append((f"mesh_{t.code}_wing_R", f"{t.code}_wing_R.obj"))
    for roof in ROOFS:
        mesh_files.append((f"mesh_roof_{roof.code}_L", f"roof_{roof.code}_L.obj"))
        mesh_files.append((f"mesh_roof_{roof.code}_R", f"roof_{roof.code}_R.obj"))

    for mname, fname in mesh_files:
        fpath = os.path.join(MESH_DIR, fname)
        assets.append(f'    <mesh name="{mname}" file="{fpath}"/>')

    page_neg_children = []
    page_pos_children = []
    equalities = []
    check_sites = []

    # Book cover opening symmetry (representing two hands opening the book symmetrically!)
    equalities.append(
        '    <joint name="eq_book_symmetry" joint1="spine_pos_x" joint2="spine_neg_x" '
        'polycoef="0 1 0 0 0" solref="0.0008 1" solimp="0.99 0.999 0.0001"/>'
    )

    # Group roofs by their rear host tier
    roofs_by_rear = {}
    for roof in ROOFS:
        roofs_by_rear.setdefault(roof.rear_tier_id, []).append(roof)

    for t in TIERS:
        ya_m = mm(t.y_apex)
        w_m = mm(t.wing_w)
        h_m = mm(t.h_total)
        z_top_center = dict((u, z) for u, z in t.half_profile_uz).get(0.0, t.h_total)
        hc_m = mm(z_top_center)

        # Build any horizontal terrace roofs hinged on this tier's Left & Right wings
        roof_xml_L, roof_xml_R = [], []
        for roof in roofs_by_rear.get(t.id, []):
            t_front = tiers_by_id[roof.front_tier_id]
            dy_m = mm(t_front.y_apex - t.y_apex)
            zr_m = mm(roof.z_height)
            sc_m = mm(roof.tab_s_center)
            rgba_s = " ".join(f"{c:.3f}" for c in roof.color_rgba)

            # Left wing roof (hinged along uL = (-SIN_B, COS_B, 0))
            roof_xml_L.append(f'''
        <body name="roof_{roof.code}_L" pos="0 0 {zr_m:.6f}">
          <joint name="j_roof_{roof.code}_L" type="hinge" axis="{-SIN_B:.6f} {COS_B:.6f} 0" range="-3.14 3.14" damping="0.0003"/>
          <geom name="geom_roof_{roof.code}_L" type="mesh" mesh="mesh_roof_{roof.code}_L" rgba="{rgba_s}" mass="0.0004" contype="0" conaffinity="0"/>
          <site name="site_roof_{roof.code}_L_front" pos="{-sc_m*SIN_B:.6f} {sc_m*COS_B + dy_m:.6f} 0" size="0.0003" rgba="0 0 0 0"/>
        </body>''')
            equalities.append(
                f'    <connect name="eq_roof_{roof.code}_L_slot" body1="roof_{roof.code}_L" body2="{t_front.code}_wing_L" '
                f'anchor="{-sc_m*SIN_B:.6f} {sc_m*COS_B + dy_m:.6f} 0" solref="0.001 1" solimp="0.98 0.998 0.0001"/>'
            )

            # Right wing roof (hinged along uR = (+SIN_B, COS_B, 0))
            roof_xml_R.append(f'''
        <body name="roof_{roof.code}_R" pos="0 0 {zr_m:.6f}">
          <joint name="j_roof_{roof.code}_R" type="hinge" axis="{SIN_B:.6f} {COS_B:.6f} 0" range="-3.14 3.14" damping="0.0003"/>
          <geom name="geom_roof_{roof.code}_R" type="mesh" mesh="mesh_roof_{roof.code}_R" rgba="{rgba_s}" mass="0.0004" contype="0" conaffinity="0"/>
          <site name="site_roof_{roof.code}_R_front" pos="{sc_m*SIN_B:.6f} {sc_m*COS_B + dy_m:.6f} 0" size="0.0003" rgba="0 0 0 0"/>
        </body>''')
            equalities.append(
                f'    <connect name="eq_roof_{roof.code}_R_slot" body1="roof_{roof.code}_R" body2="{t_front.code}_wing_R" '
                f'anchor="{sc_m*SIN_B:.6f} {sc_m*COS_B + dy_m:.6f} 0" solref="0.001 1" solimp="0.98 0.998 0.0001"/>'
            )

        # Build bounding check sites at EVERY profile vertex of this tier!
        sites_L, sites_R = [], []
        for vi, (u_v, z_v) in enumerate(t.half_profile_uz):
            s_m = mm(u_v)
            zv_m = mm(z_v)
            sn_l = f"site_{t.code}_L_v{vi}"
            sn_r = f"site_{t.code}_R_v{vi}"
            sites_L.append(f'<site name="{sn_l}" pos="{-s_m*SIN_B:.6f} {s_m*COS_B:.6f} {zv_m:.6f}" size="0.0003" rgba="0 0 0 0"/>')
            sites_R.append(f'<site name="{sn_r}" pos="{s_m*SIN_B:.6f} {s_m*COS_B:.6f} {zv_m:.6f}" size="0.0003" rgba="0 0 0 0"/>')
            check_sites.append((sn_l, t.code, f"L_v{vi}"))
            check_sites.append((sn_r, t.code, f"R_v{vi}"))

        # Left Wing on page_neg_x (base T-tab hinge axis = uL = (-SIN_B, COS_B, 0))
        page_neg_children.append(f'''
      <body name="{t.code}_wing_L" pos="0 {ya_m:.6f} 0">
        <joint name="j_{t.code}_wing_L" type="hinge" axis="{-SIN_B:.6f} {COS_B:.6f} 0" range="-3.14 3.14" damping="0.0006"/>
        <geom name="geom_{t.code}_wing_L" type="mesh" mesh="mesh_{t.code}_wing_L" material="mat_{t.code}" mass="0.0015" contype="0" conaffinity="0"/>
        {"".join(sites_L)}
        {"".join(roof_xml_L)}
      </body>''')

        # Right Wing on page_pos_x (base T-tab hinge axis = uR = (+SIN_B, COS_B, 0))
        page_pos_children.append(f'''
      <body name="{t.code}_wing_R" pos="0 {ya_m:.6f} 0">
        <joint name="j_{t.code}_wing_R" type="hinge" axis="{SIN_B:.6f} {COS_B:.6f} 0" range="-3.14 3.14" damping="0.0006"/>
        <geom name="geom_{t.code}_wing_R" type="mesh" mesh="mesh_{t.code}_wing_R" material="mat_{t.code}" mass="0.0015" contype="0" conaffinity="0"/>
        {"".join(sites_R)}
        {"".join(roof_xml_R)}
      </body>''')

        # Real physical center vertical crease joining wing_L and wing_R at (0, 0, hc_m)!
        equalities.append(
            f'    <connect name="eq_{t.code}_center_crease" body1="{t.code}_wing_L" body2="{t.code}_wing_R" '
            f'anchor="0 0 {hc_m:.6f}" solref="0.001 1" solimp="0.98 0.998 0.0001"/>'
        )

    xml = f'''<mujoco model="third_temple_tab_slot_180deg_popup">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="100" tolerance="1e-10"/>

  <visual>
    <global offwidth="1600" offheight="1200"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight diffuse="0.56 0.54 0.50" ambient="0.40 0.38 0.35" specular="0.14 0.13 0.11"/>
    <rgba haze="0.11 0.12 0.14 1"/>
    <map znear="0.01" zfar="5.0" shadowclip="0.7" shadowscale="0.4"/>
  </visual>

  <asset>
{chr(10).join(assets)}
  </asset>

  <worldbody>
    <light name="key_sun" pos="0.28 0.32 0.42" dir="-0.45 -0.50 -0.74" diffuse="0.88 0.83 0.74" specular="0.24 0.22 0.18" castshadow="true" directional="false"/>
    <light name="fill_west" pos="-0.30 -0.28 0.34" dir="0.55 0.50 -0.66" diffuse="0.42 0.43 0.46" specular="0.06 0.06 0.06" castshadow="false"/>
    <light name="fill_north" pos="-0.32 0.24 0.30" dir="0.68 -0.35 -0.64" diffuse="0.32 0.34 0.38" specular="0.04 0.04 0.04" castshadow="false"/>

    <geom name="table_top" type="box" size="0.60 0.60 0.01" pos="0 0 -0.0108" material="mat_table" contype="0" conaffinity="0"/>

    <!-- Book Page Neg-X (Viewer's Right Half: X in [-148.5, 0] mm) -->
    <body name="page_neg_x" pos="0 0 0">
      <joint name="spine_neg_x" type="hinge" axis="0 1 0" range="-0.02 1.5708" damping="0.015"/>
      <geom name="geom_page_neg_x" type="mesh" mesh="mesh_page_neg_x" material="mat_spread_right" mass="0.010" contype="0" conaffinity="0"/>
      <geom name="geom_cover_back" type="mesh" mesh="mesh_cover_back" material="mat_cover_back" mass="0.0005" contype="0" conaffinity="0"/>
{"".join(page_neg_children)}
    </body>

    <!-- Book Page Pos-X (Viewer's Left Half: X in [0, +148.5] mm) -->
    <body name="page_pos_x" pos="0 0 0">
      <joint name="spine_pos_x" type="hinge" axis="0 -1 0" range="-0.02 1.5708" damping="0.015"/>
      <geom name="geom_page_pos_x" type="mesh" mesh="mesh_page_pos_x" material="mat_spread_left" mass="0.010" contype="0" conaffinity="0"/>
      <geom name="geom_cover_front" type="mesh" mesh="mesh_cover_front" material="mat_cover_front" mass="0.0005" contype="0" conaffinity="0"/>
{"".join(page_pos_children)}
    </body>
  </worldbody>

  <equality>
{chr(10).join(equalities)}
  </equality>

  <actuator>
    <position name="act_book_open" joint="spine_neg_x" kp="22.0" kv="0.80"/>
  </actuator>
</mujoco>
'''
    with open(XML_PATH, "w") as f:
        f.write(xml)
    return check_sites


def _rot_y(vec, ang):
    c, s = math.cos(ang), math.sin(ang)
    return np.array([c * vec[0] + s * vec[2], vec[1], -s * vec[0] + c * vec[2]])


def _hinge_angle_around_axis(axis, v_ref, v_target):
    """Signed angle around unit `axis` rotating `v_ref` (perp to axis) onto `v_target` (perp to axis)."""
    e1 = v_ref - np.dot(v_ref, axis) * axis
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    t_perp = v_target - np.dot(v_target, axis) * axis
    t_perp /= np.linalg.norm(t_perp)
    return math.atan2(float(np.dot(t_perp, e2)), float(np.dot(t_perp, e1)))


def set_book_angle_and_settle(model, data, theta_deg: float, settle_steps: int = 160):
    """Drive single book actuator to theta_deg in [0.2, 180.0] and settle full MuJoCo physics!"""
    th = max(0.2, min(180.0, theta_deg))
    q = math.radians((180.0 - th) / 2.0)

    uL_w, uR_w, v_w, gamma = solve_vfold_kinematics(th)
    v_world = np.array(v_w)
    ey_world = np.array([0.0, 1.0, 0.0])

    # Compute exact local wing hinge angles phi_L (in page_neg_x) and phi_R (in page_pos_x)
    # page_neg_x rotates +q around +Y -> world-to-local is R_y(-q)
    uL_loc = np.array([-SIN_B, COS_B, 0.0])
    v_loc_L = _rot_y(v_world, -q)
    phi_L = _hinge_angle_around_axis(uL_loc, np.array([0.0, 0.0, 1.0]), v_loc_L)

    # page_pos_x rotates +q around -Y (= -q around +Y) -> world-to-local is R_y(+q)
    uR_loc = np.array([+SIN_B, COS_B, 0.0])
    v_loc_R = _rot_y(v_world, +q)
    phi_R = _hinge_angle_around_axis(uR_loc, np.array([0.0, 0.0, 1.0]), v_loc_R)

    # Compute exact roof hinge angle relative to rear wing around u_loc!
    # In wing's local frame (after page rot and wing rot), roof edge ey_world must point along ey_world!
    # Transform ey_world into wing_L frame: first R_y(-q), then rotate by -phi_L around uL_loc!
    def rodrigues(vec, axis, ang):
        c, s = math.cos(ang), math.sin(ang)
        return vec * c + np.cross(axis, vec) * s + axis * np.dot(axis, vec) * (1.0 - c)

    ey_in_wingL = rodrigues(_rot_y(ey_world, -q), uL_loc, -phi_L)
    psi_roof_L = _hinge_angle_around_axis(uL_loc, ey_world, ey_in_wingL)

    ey_in_wingR = rodrigues(_rot_y(ey_world, +q), uR_loc, -phi_R)
    psi_roof_R = _hinge_angle_around_axis(uR_loc, ey_world, ey_in_wingR)

    def set_j(name, val):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[model.jnt_qposadr[jid]] = val

    set_j("spine_neg_x", q)
    set_j("spine_pos_x", q)
    for t in TIERS:
        set_j(f"j_{t.code}_wing_L", phi_L)
        set_j(f"j_{t.code}_wing_R", phi_R)
    for roof in ROOFS:
        set_j(f"j_roof_{roof.code}_L", psi_roof_L)
        set_j(f"j_roof_{roof.code}_R", psi_roof_R)

    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    for _ in range(settle_steps):
        data.ctrl[0] = q
        mujoco.mj_step(model, data)

    mujoco.mj_forward(model, data)
    eq_mask = (data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) if data.nefc > 0 else np.array([], dtype=bool)
    max_eq_err = float(np.max(np.abs(data.efc_pos[eq_mask]))) if np.any(eq_mask) else 0.0
    jid_sn = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "spine_neg_x")
    sim_theta = 180.0 - 2.0 * math.degrees(float(data.qpos[model.jnt_qposadr[jid_sn]]))
    return sim_theta, max_eq_err


def run_simulation_and_render(check_sites):
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    angles_sweep = [180.0, 150.0, 120.0, 90.0, 60.0, 30.0, 10.0, 0.2]
    trajectory_log = []
    folded_report = None

    print("\n=== MuJoCo ZERO-GEAR Tab-and-Slot 180° V-Fold Verification (180° Flat Open -> 0° Closed Book) ===")
    for ang in angles_sweep:
        sim_theta, eq_err = set_book_angle_and_settle(model, data, ang, settle_steps=160)
        xs, ys, zs, rs = [], [], [], []
        per_tier = {}
        for sname, tcode, desc in check_sites:
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, sname)
            p = data.site_xpos[sid] * 1000.0
            r_sp = math.hypot(p[0], p[2])
            xs.append(abs(p[0]))
            ys.append(p[1])
            zs.append(p[2])
            rs.append(r_sp)
            if tcode not in per_tier:
                per_tier[tcode] = {"max_r_mm": 0.0, "min_y_mm": 1e9, "max_y_mm": -1e9, "max_z_mm": 0.0}
            per_tier[tcode]["max_r_mm"] = max(per_tier[tcode]["max_r_mm"], float(r_sp))
            per_tier[tcode]["min_y_mm"] = min(per_tier[tcode]["min_y_mm"], float(p[1]))
            per_tier[tcode]["max_y_mm"] = max(per_tier[tcode]["max_y_mm"], float(p[1]))
            per_tier[tcode]["max_z_mm"] = max(per_tier[tcode]["max_z_mm"], float(p[2]))

        rec = {
            "target_theta_deg": ang,
            "simulated_theta_deg": round(sim_theta, 2),
            "max_constraint_err_mm": round(eq_err * 1000.0, 4),
            "max_abs_x_mm": round(max(xs), 2),
            "min_y_mm": round(min(ys), 2),
            "max_y_mm": round(max(ys), 2),
            "max_z_mm": round(max(zs), 2),
            "max_r_from_spine_mm": round(max(rs), 2),
        }
        trajectory_log.append(rec)
        print(
            f"  card={ang:5.1f}° (sim={sim_theta:6.2f}°) | "
            f"r_max={rec['max_r_from_spine_mm']:6.2f}mm (<=148.5) | "
            f"Y in [{rec['min_y_mm']:6.2f}, {rec['max_y_mm']:6.2f}]mm (±105) | "
            f"Z_max={rec['max_z_mm']:6.2f}mm | eq_err={rec['max_constraint_err_mm']:.4f}mm"
        )
        if ang == 0.2:
            max_abs_y = max(abs(rec["min_y_mm"]), abs(rec["max_y_mm"]))
            folded_ok = bool(rec["max_r_from_spine_mm"] <= FOLDED_R_MAX_MM and max_abs_y <= FOLDED_HALF_Y_MM)
            folded_report = {
                "architecture": "100% Glue-Free Tab-and-Slot 180° Parallel V-Fold (60°) + Interlocking 3D Roofs",
                "envelope_bounds_mm": {"r_max": FOLDED_R_MAX_MM, "y_range": [-FOLDED_HALF_Y_MM, FOLDED_HALF_Y_MM]},
                "simulated_folded_extents_mm": rec,
                "per_tier_folded_mm": {
                    k: {kk: round(float(vv), 2) for kk, vv in val.items()} for k, val in per_tier.items()
                },
                "r_margin_mm": round(float(FOLDED_R_MAX_MM - rec["max_r_from_spine_mm"]), 2),
                "y_margin_mm": round(float(FOLDED_HALF_Y_MM - max_abs_y), 2),
                "envelope_check_passed": folded_ok,
            }

    assert folded_report["envelope_check_passed"], "FOLDED ENVELOPE EXCEEDED IN MUJOCO!"
    print(
        f"\n[PASS] MuJoCo ZERO-GEAR Tab-and-Slot 180° Containment Verified! "
        f"Margins: r={folded_report['r_margin_mm']} mm (<=148.5), Y={folded_report['y_margin_mm']} mm (±105)."
    )

    with open(os.path.join(BASE_DIR, "mujoco_verification_report.json"), "w") as f:
        json.dump({"trajectory": trajectory_log, "folded_verification": folded_report}, f, indent=2)

    # -----------------------------------------------------------------------
    # Multi-Perspective 360° 3D Renders (180° Flat Open)
    # -----------------------------------------------------------------------
    renderer = mujoco.Renderer(model, height=1080, width=1440)
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_STATIC] = True

    set_book_angle_and_settle(model, data, 180.0, settle_steps=180)

    def render_cam(out_fname: str, lookat, distance, azimuth, elevation):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat
        cam.distance = distance
        cam.azimuth = azimuth
        cam.elevation = elevation
        renderer.update_scene(data, camera=cam, scene_option=opt)
        pixels = renderer.render()
        out_path = os.path.join(RENDER_DIR, out_fname)
        Image.fromarray(pixels).save(out_path)
        return pixels, out_path

    perspectives = [
        ("3d_01_east_front_hero.png",     "East Front Elevation (180° Flat Open)",       [0.0,  0.032, 0.042], 0.375,  -90.0, -17.0),
        ("3d_02_southeast_34.png",        "Southeast 3/4 Perspective (360° Sculpture)",  [0.0,  0.028, 0.038], 0.400,  -48.0, -25.0),
        ("3d_03_northeast_34.png",        "Northeast 3/4 Perspective (Psalm 122:1)",     [0.0,  0.028, 0.038], 0.400, -132.0, -25.0),
        ("3d_04_west_rear_34.png",        "West Rear 3/4 (Sanctuary & Terrace Roofs)",   [0.0,  0.015, 0.038], 0.395,   52.0, -24.0),
        ("3d_05_aerial_plan.png",         "Aerial Isometric (Full 297×210 mm Spread)",   [0.0,  0.018, 0.024], 0.445,  -64.0, -54.0),
        ("3d_06_low_processional.png",    "Low Processional Vista (Through East Gate)",  [0.0,  0.035, 0.034], 0.305,  -85.0,  -9.0),
        ("3d_07_side_elevation.png",      "South Side Elevation (5 Parallel 60° Tiers)", [0.0,  0.026, 0.040], 0.365,    0.0, -11.0),
    ]

    rendered_views = []
    for fname, title, lookat, dist, az, el in perspectives:
        px, path = render_cam(fname, lookat=lookat, distance=dist, azimuth=az, elevation=el)
        rendered_views.append((title, px, path))
        print(f"  Rendered: {fname}")

    # Folded-Flat Containment Proof Renders (theta = 0.2 deg)
    set_book_angle_and_settle(model, data, 0.2, settle_steps=180)
    px_closed, closed_path = render_cam("3d_08_folded_flat_closed.png", lookat=[0.0, 0.0, 0.074], distance=0.335, azimuth=180.0, elevation=-2.0)
    Image.fromarray(px_closed).transpose(Image.Transpose.ROTATE_270).save(closed_path)

    gid_pp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "geom_page_pos_x")
    gid_cf = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "geom_cover_front")
    o_rp, o_rc = model.geom_rgba[gid_pp].copy(), model.geom_rgba[gid_cf].copy()
    o_mp, o_mc = model.geom_matid[gid_pp], model.geom_matid[gid_cf]
    model.geom_matid[gid_pp], model.geom_matid[gid_cf] = -1, -1
    model.geom_rgba[gid_pp], model.geom_rgba[gid_cf] = [1, 1, 1, 0], [1, 1, 1, 0]

    px_xray, xray_path = render_cam("3d_09_folded_envelope_xray_proof.png", lookat=[0.0, 0.0, 0.074], distance=0.335, azimuth=180.0, elevation=-2.0)
    xim = Image.fromarray(px_xray)
    xdraw = ImageDraw.Draw(xim)
    ft = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf", 27)
    fs = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
    xdraw.rectangle([20, 18, 1420, 108], fill=(20, 18, 16))
    xdraw.text((38, 25), "MuJoCo Glue-Free Tab-and-Slot 180° Temple — Folded-Flat (θ = 0.2°) X-Ray Proof", font=ft, fill=(244, 224, 178))
    xdraw.text(
        (38, 66),
        f"A4 Folded Envelope: 148.5 × 210.0 mm  |  Max r = {folded_report['simulated_folded_extents_mm']['max_r_from_spine_mm']:.2f} mm (margin {folded_report['r_margin_mm']:.2f} mm)  |  Y ∈ [{folded_report['simulated_folded_extents_mm']['min_y_mm']:.1f}, {folded_report['simulated_folded_extents_mm']['max_y_mm']:.1f}] mm (margin {folded_report['y_margin_mm']:.2f} mm)  |  PASS",
        font=fs, fill=(130, 232, 155),
    )
    xim.save(xray_path)
    model.geom_matid[gid_pp], model.geom_matid[gid_cf] = o_mp, o_mc
    model.geom_rgba[gid_pp], model.geom_rgba[gid_cf] = o_rp, o_rc
    print("  Rendered: 3d_08_folded_flat_closed.png & 3d_09_folded_envelope_xray_proof.png")

    # 6-Stage Opening Sequence Storyboard (0° -> 180°)
    story_angles = [0.2, 36.0, 72.0, 108.0, 144.0, 180.0]
    story_frames = []
    for ang in story_angles:
        set_book_angle_and_settle(model, data, ang, settle_steps=140)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.0, 0.020, 0.044]
        cam.distance = 0.420
        cam.azimuth = -48.0
        cam.elevation = -26.0
        renderer.update_scene(data, camera=cam, scene_option=opt)
        story_frames.append((ang, renderer.render()))

    tw, th = 720, 540
    sheet = Image.new("RGB", (tw * 3 + 40, th * 2 + 120), (24, 22, 20))
    sdraw = ImageDraw.Draw(sheet)
    ftitle = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf", 32)
    flab = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", 23)
    sdraw.text((28, 22), "MuJoCo Zero-Gear Physics Sequence — Glue-Free Tab & Slot 180° Third Temple (0° to 180° Flat)", font=ftitle, fill=(242, 224, 182))
    for idx, (ang, arr) in enumerate(story_frames):
        r, c = divmod(idx, 3)
        im = Image.fromarray(arr).resize((tw, th), Image.Resampling.LANCZOS)
        x0 = 10 + c * (tw + 10)
        y0 = 84 + r * (th + 16)
        sheet.paste(im, (x0, y0))
        if ang < 1.0:
            lbl = "θ = 0° (Closed Flat — Inside 148.5×210 mm A4)"
        elif ang >= 179.5:
            lbl = "θ = 180° (Flat Open · 360° Tab-and-Slot Temple)"
        else:
            lbl = f"θ = {ang:.0f}°  (Spherical V-Fold + Roofs)"
        sdraw.rectangle([x0 + 10, y0 + 10, x0 + 530, y0 + 48], fill=(20, 18, 16))
        sdraw.text((x0 + 20, y0 + 15), lbl, font=flab, fill=(245, 228, 188))
    sheet.save(os.path.join(RENDER_DIR, "3d_folding_sequence_storyboard.png"))

    gal = Image.new("RGB", (tw * 3 + 40, th * 2 + 120), (24, 22, 20))
    gdraw = ImageDraw.Draw(gal)
    gdraw.text((28, 22), "The Third Temple — Glue-Free Tab & Slot 180° Freestanding Sculpture (Psalm 122:1 NRSVue)", font=ftitle, fill=(242, 224, 182))
    for idx in range(6):
        title, arr, _ = rendered_views[idx]
        r, c = divmod(idx, 3)
        im = Image.fromarray(arr).resize((tw, th), Image.Resampling.LANCZOS)
        x0 = 10 + c * (tw + 10)
        y0 = 84 + r * (th + 16)
        gal.paste(im, (x0, y0))
        gdraw.rectangle([x0 + 10, y0 + 10, x0 + 530, y0 + 48], fill=(20, 18, 16))
        gdraw.text((x0 + 20, y0 + 15), title, font=flab, fill=(245, 228, 188))
    gal.save(os.path.join(RENDER_DIR, "3d_multi_perspective_gallery.png"))
    print("  Rendered: 3d_folding_sequence_storyboard.png & 3d_multi_perspective_gallery.png")

    # Full 360° Turntable + Opening/Closing GIF
    gif_renderer = mujoco.Renderer(model, height=480, width=640)
    gif_frames = []
    for ang in np.linspace(0.2, 180.0, 20):
        set_book_angle_and_settle(model, data, float(ang), settle_steps=70)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.0, 0.022, 0.042]
        cam.distance = 0.415
        cam.azimuth = -48.0
        cam.elevation = -26.0
        gif_renderer.update_scene(data, camera=cam, scene_option=opt)
        gif_frames.append(gif_renderer.render())
    set_book_angle_and_settle(model, data, 180.0, settle_steps=90)
    for az in np.linspace(-48.0, 312.0, 48, endpoint=False):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.0, 0.022, 0.042]
        cam.distance = 0.410
        cam.azimuth = float(az)
        cam.elevation = -25.0
        gif_renderer.update_scene(data, camera=cam, scene_option=opt)
        gif_frames.append(gif_renderer.render())
    for ang in np.linspace(180.0, 0.2, 18):
        set_book_angle_and_settle(model, data, float(ang), settle_steps=70)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.0, 0.022, 0.042]
        cam.distance = 0.415
        cam.azimuth = -48.0
        cam.elevation = -26.0
        gif_renderer.update_scene(data, camera=cam, scene_option=opt)
        gif_frames.append(gif_renderer.render())

    gif_path = os.path.join(RENDER_DIR, "third_temple_popup_animation.gif")
    imageio.mimsave(gif_path, gif_frames, duration=0.085, loop=0)
    print(f"  Rendered: {gif_path} ({len(gif_frames)} frames)")

    renderer.close()
    gif_renderer.close()


if __name__ == "__main__":
    sites = build_mjcf_xml()
    run_simulation_and_render(sites)
    print("\nMUJOCO ZERO-GEAR TAB-AND-SLOT 180° SIMULATION & 360° RENDERS COMPLETED!")
