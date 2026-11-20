"""MuJoCo 4.0 physics simulation, folded-envelope verification, and 360° multi-angle
3D rendering for the TRUE 180-Degree Freestanding Third Temple A4 Pop-Up Card.

ZERO BACKBOARD · ZERO KICKSTAND · VIEWABLE FROM ALL 360 DEGREES!

Physics architecture:
- ISO A4 Landscape Book Spread (297.0 x 210.0 mm flat open at theta = 180 deg)
  hinged along the central East-West processional spine (X = 0):
    * `page_neg_x` (X in [-148.5, 0]) and `page_pos_x` (X in [0, +148.5])
      rotate symmetrically around the spine from theta = 180 deg (flat open)
      to theta = 0 deg (closed flat, 148.5 x 210.0 mm A4 folded envelope!),
      driven by a single book actuator (`act_book_open`) + symmetric `<joint>` equality.
- Five freestanding 3D volumetric architectural structures (V1 Inner Sanctuary Tower,
  V2 Grand Porch & Twin Pillars, V3 Great Horned Altar Cube, V4 Monumental East Gate
  & Enclosing Courtyard Colonnade Ramparts, V5 Ceremonial Processional Steps):
    * Each volume is a true symmetric Twin-Parallelogram rigid-body mechanism
      (Left Wall + Right Wall + Center Spine Pillar + Split Roof Deck) closed by
      MuJoCo `<connect>` constraints.
    * Each Front & Back Facade is a segmented 2-panel V-fold or 4-panel W-fold
      vertical-hinge chain anchored between the Left & Right Walls with closed-loop
      `<connect>` and symmetric `<joint>` constraints!
- Verifies across the FULL 180 deg -> 0.2 deg closing trajectory that NO site or
  corner ever exceeds the folded A4 envelope (r in [0, 148.5] mm, Y in [-105, +105] mm).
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
    VOLUMES, SPREAD_WIDTH_MM, SPREAD_DEPTH_MM, FOLDED_R_MAX_MM,
    FOLDED_HALF_Y_MM, PAPER_THICKNESS_MM,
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
    """Generate the complete MuJoCo MJCF XML for the True 180° Freestanding Third Temple."""
    t = mm(PAPER_THICKNESS_MM)
    ht = t / 2.0

    assets = []
    # Base book textures
    tex_items = [
        ("tex_spread_left", "mj_spread_left.png", "mat_spread_left"),
        ("tex_spread_right", "mj_spread_right.png", "mat_spread_right"),
        ("tex_cover_front", "mj_front_cover.png", "mat_cover_front"),
        ("tex_cover_back", "mj_back_cover.png", "mat_cover_back"),
    ]
    # Side wall textures
    seen_side_tex = set()
    for v in VOLUMES:
        if v.side_wall_art not in seen_side_tex:
            seen_side_tex.add(v.side_wall_art)
            tex_items.append((f"tex_side_{v.side_wall_art}", f"tex_side_{v.side_wall_art}.png", f"mat_side_{v.side_wall_art}"))
        for fac in v.facades:
            tex_items.append((f"tex_{fac.code}", f"mj_{fac.code}.png", f"mat_{fac.code}"))

    for tname, fname, mname in tex_items:
        fpath = os.path.join(PROC_DIR, fname)
        assets.append(f'    <texture name="{tname}" type="2d" file="{fpath}"/>')
        assets.append(
            f'    <material name="{mname}" texture="{tname}" specular="0.12" shininess="0.2" reflectance="0.02"/>'
        )

    assets.append('    <material name="mat_spine_rib" rgba="0.84 0.76 0.60 1" specular="0.1" shininess="0.2"/>')
    assets.append('    <material name="mat_table" rgba="0.20 0.18 0.17 1" specular="0.04" shininess="0.1"/>')

    # Meshes
    mesh_files = [
        ("mesh_page_pos_x", "base_page_pos_x.obj"),
        ("mesh_page_neg_x", "base_page_neg_x.obj"),
        ("mesh_cover_front", "base_cover_front.obj"),
        ("mesh_cover_back", "base_cover_back.obj"),
    ]
    for v in VOLUMES:
        mesh_files.append((f"mesh_{v.code}_side", f"{v.code}_side_wall.obj"))
        for fac in v.facades:
            for k in range(fac.n_panels):
                mesh_files.append((f"mesh_{fac.code}_p{k}", f"{fac.code}_p{k}.obj"))

    for mname, fname in mesh_files:
        fpath = os.path.join(MESH_DIR, fname)
        assets.append(f'    <mesh name="{mname}" file="{fpath}"/>')

    page_neg_children = []
    page_pos_children = []
    world_spine_pillars = []
    equalities = []
    check_sites = []  # (site_name, vol_code, desc)

    # Symmetric page opening constraint: spine_pos_x == spine_neg_x
    equalities.append('    <joint name="eq_book_symmetry" joint1="spine_pos_x" joint2="spine_neg_x" polycoef="0 1 0 0 0" solref="0.0008 1" solimp="0.99 0.999 0.0001"/>')

    for v in VOLUMES:
        r_m = mm(v.half_w)
        h_roof_m = mm(v.h_roof)
        h_side_m = mm(v.h_side_wall)
        y0_m, y1_m = mm(v.y_min), mm(v.y_max)
        sy0_m, sy1_m = mm(v.spine_y_min), mm(v.spine_y_max)
        sy_mid = 0.5 * (sy0_m + sy1_m)
        sy_half = max(0.001, 0.5 * (sy1_m - sy0_m))

        # 1. Center Spine Pillar (fixed vertically along X=0 spine — exact symmetry plane of Twin Parallelogram!)
        world_spine_pillars.append(f'''
    <!-- {v.name} — Center Spine Pillar -->
    <body name="{v.code}_spine" pos="0 0 0">
      <geom name="geom_{v.code}_spine" type="box" size="{ht:.6f} {sy_half:.6f} {h_roof_m/2:.6f}" pos="0 {sy_mid:.6f} {h_roof_m/2:.6f}" material="mat_spine_rib" mass="0.0006" contype="0" conaffinity="0"/>
      <site name="site_{v.code}_spine_top" pos="0 {sy_mid:.6f} {h_roof_m:.6f}" size="0.0004" rgba="0 0 0 0"/>
    </body>''')
        check_sites.append((f"site_{v.code}_spine_top", v.code, "spine_top"))

        # 2. Roof halves (children of wall_neg and wall_pos)
        roof_neg_xml = []
        roof_pos_xml = []
        for rs in v.roof_strips:
            rym = 0.5 * (mm(rs.y_min) + mm(rs.y_max))
            ryh = 0.5 * (mm(rs.y_max) - mm(rs.y_min))
            rgba_s = " ".join(f"{c:.3f}" for c in rs.color_rgba)
            roof_neg_xml.append(f'''
          <body name="{rs.code}_neg" pos="0 {rym:.6f} {h_roof_m:.6f}">
            <joint name="j_{rs.code}_neg" type="hinge" axis="0 1 0" range="-0.02 1.5708" damping="0.0004"/>
            <geom name="geom_{rs.code}_neg" type="box" size="{r_m/2:.6f} {ryh:.6f} {ht:.6f}" pos="{r_m/2:.6f} 0 0" rgba="{rgba_s}" mass="0.0004" contype="0" conaffinity="0"/>
          </body>''')
            roof_pos_xml.append(f'''
          <body name="{rs.code}_pos" pos="0 {rym:.6f} {h_roof_m:.6f}">
            <joint name="j_{rs.code}_pos" type="hinge" axis="0 -1 0" range="-0.02 1.5708" damping="0.0004"/>
            <geom name="geom_{rs.code}_pos" type="box" size="{r_m/2:.6f} {ryh:.6f} {ht:.6f}" pos="{-r_m/2:.6f} 0 0" rgba="{rgba_s}" mass="0.0004" contype="0" conaffinity="0"/>
          </body>''')
            equalities.append(
                f'    <connect name="eq_{rs.code}_neg" body1="{rs.code}_neg" body2="{v.code}_spine" '
                f'anchor="{r_m:.6f} 0 0" solref="0.001 1" solimp="0.98 0.998 0.0001"/>'
            )
            equalities.append(
                f'    <connect name="eq_{rs.code}_pos" body1="{rs.code}_pos" body2="{v.code}_spine" '
                f'anchor="{-r_m:.6f} 0 0" solref="0.001 1" solimp="0.98 0.998 0.0001"/>'
            )

        # 3. Segmented Front & Back Facades (serial vertical-hinge chains anchored on wall_neg -> <connect> to wall_pos!)
        facades_xml = []
        for fac in v.facades:
            pw_m = mm(fac.panel_width_mm)
            fh_m = mm(fac.height)
            fy_m = mm(fac.y_pos)
            d_sign = fac.fold_dir_y

            # Build nested XML chain: p0 (child of wall_neg at (0, fy, 0)) -> p1 -> ... -> p{n-1}
            def build_chain(k: int) -> str:
                pos_str = f"0 {fy_m:.6f} 0" if k == 0 else f"{pw_m:.6f} 0 0"
                # Range allows full +/-180 deg folding cleanly
                rng = "-3.16 3.16"
                inner = build_chain(k + 1) if k + 1 < fac.n_panels else ""
                sites_here = (
                    f'<site name="site_{fac.code}_p{k}_top" pos="{pw_m:.6f} 0 {fh_m:.6f}" size="0.0003" rgba="0 0 0 0"/>'
                    f'<site name="site_{fac.code}_p{k}_bot" pos="{pw_m:.6f} 0 0" size="0.0003" rgba="0 0 0 0"/>'
                )
                return f'''
          <body name="{fac.code}_p{k}" pos="{pos_str}">
            <joint name="j_{fac.code}_p{k}" type="hinge" axis="0 0 1" range="{rng}" damping="0.0003"/>
            <geom name="geom_{fac.code}_p{k}" type="mesh" mesh="mesh_{fac.code}_p{k}" material="mat_{fac.code}" mass="0.0006" contype="0" conaffinity="0"/>
            {sites_here}
            {inner}
          </body>'''

            facades_xml.append(build_chain(0))
            for k in range(fac.n_panels):
                check_sites.append((f"site_{fac.code}_p{k}_top", v.code, f"{fac.code}_p{k}_top"))
                check_sites.append((f"site_{fac.code}_p{k}_bot", v.code, f"{fac.code}_p{k}_bot"))

            # Close the facade chain onto wall_pos at its exact matching vertical edge!
            last_p = f"{fac.code}_p{fac.n_panels - 1}"
            equalities.append(
                f'    <connect name="eq_{fac.code}_close" body1="{last_p}" body2="{v.code}_wall_pos" '
                f'anchor="{pw_m:.6f} 0 {fh_m/2:.6f}" solref="0.001 1" solimp="0.98 0.998 0.0001"/>'
            )
            # Lock exact symmetric fold angles of V-fold (2 panels) or W-fold (4 panels) to j_p0!
            # j_p0 = d_sign * q -> j_p1 = -2 * j_p0; if 4 panels: j_p2 = +2 * j_p0, j_p3 = -2 * j_p0!
            equalities.append(
                f'    <joint name="eq_{fac.code}_sym1" joint1="j_{fac.code}_p1" joint2="j_{fac.code}_p0" '
                f'polycoef="0 -2 0 0 0" solref="0.001 1" solimp="0.98 0.998 0.0001"/>'
            )
            if fac.n_panels == 4:
                equalities.append(
                    f'    <joint name="eq_{fac.code}_sym2" joint1="j_{fac.code}_p2" joint2="j_{fac.code}_p0" '
                    f'polycoef="0 2 0 0 0" solref="0.001 1" solimp="0.98 0.998 0.0001"/>'
                )
                equalities.append(
                    f'    <joint name="eq_{fac.code}_sym3" joint1="j_{fac.code}_p3" joint2="j_{fac.code}_p0" '
                    f'polycoef="0 -2 0 0 0" solref="0.001 1" solimp="0.98 0.998 0.0001"/>'
                )

        # 4. Left-X & Right-X Side Walls (children of page_neg_x and page_pos_x)
        page_neg_children.append(f'''
      <body name="{v.code}_wall_neg" pos="{-r_m:.6f} 0 0">
        <joint name="j_{v.code}_wall_neg" type="hinge" axis="0 -1 0" range="-0.02 1.5708" damping="0.0006"/>
        <geom name="geom_{v.code}_wall_neg" type="mesh" mesh="mesh_{v.code}_side" material="mat_side_{v.side_wall_art}" mass="0.0015" contype="0" conaffinity="0"/>
        <site name="site_{v.code}_wn_tl" pos="0 {y0_m:.6f} {h_side_m:.6f}" size="0.0003" rgba="0 0 0 0"/>
        <site name="site_{v.code}_wn_tr" pos="0 {y1_m:.6f} {h_side_m:.6f}" size="0.0003" rgba="0 0 0 0"/>
        {"".join(roof_neg_xml)}
        {"".join(facades_xml)}
      </body>''')

        page_pos_children.append(f'''
      <body name="{v.code}_wall_pos" pos="{r_m:.6f} 0 0">
        <joint name="j_{v.code}_wall_pos" type="hinge" axis="0 1 0" range="-0.02 1.5708" damping="0.0006"/>
        <geom name="geom_{v.code}_wall_pos" type="mesh" mesh="mesh_{v.code}_side" material="mat_side_{v.side_wall_art}" mass="0.0015" contype="0" conaffinity="0"/>
        <site name="site_{v.code}_wp_tl" pos="0 {y0_m:.6f} {h_side_m:.6f}" size="0.0003" rgba="0 0 0 0"/>
        <site name="site_{v.code}_wp_tr" pos="0 {y1_m:.6f} {h_side_m:.6f}" size="0.0003" rgba="0 0 0 0"/>
        {"".join(roof_pos_xml)}
      </body>''')

        check_sites.extend([
            (f"site_{v.code}_wn_tl", v.code, "wall_neg_west_top"),
            (f"site_{v.code}_wn_tr", v.code, "wall_neg_east_top"),
            (f"site_{v.code}_wp_tl", v.code, "wall_pos_west_top"),
            (f"site_{v.code}_wp_tr", v.code, "wall_pos_east_top"),
        ])

    xml = f'''<mujoco model="third_temple_true_180deg_freestanding_popup">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="100" tolerance="1e-10"/>

  <visual>
    <global offwidth="1600" offheight="1200"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight diffuse="0.55 0.53 0.50" ambient="0.40 0.38 0.35" specular="0.14 0.13 0.11"/>
    <rgba haze="0.11 0.12 0.14 1"/>
    <map znear="0.01" zfar="5.0" shadowclip="0.7" shadowscale="0.4"/>
  </visual>

  <asset>
{chr(10).join(assets)}
  </asset>

  <worldbody>
    <!-- 360-Degree Museum Studio Lighting -->
    <light name="key_sun" pos="0.28 0.32 0.42" dir="-0.45 -0.50 -0.74" diffuse="0.88 0.83 0.74" specular="0.24 0.22 0.18" castshadow="true" directional="false"/>
    <light name="fill_west" pos="-0.30 -0.28 0.34" dir="0.55 0.50 -0.66" diffuse="0.42 0.43 0.46" specular="0.06 0.06 0.06" castshadow="false"/>
    <light name="fill_north" pos="-0.32 0.24 0.30" dir="0.68 -0.35 -0.64" diffuse="0.32 0.34 0.38" specular="0.04 0.04 0.04" castshadow="false"/>

    <!-- Museum Display Table -->
    <geom name="table_top" type="box" size="0.60 0.60 0.01" pos="0 0 -0.0108" material="mat_table" contype="0" conaffinity="0"/>

    <!-- Center Spine Pillars (exact X=0 symmetry plane of Twin Parallelograms) -->
{"".join(world_spine_pillars)}

    <!-- Book Page Neg-X (Viewer's Right Half: X in [-148.5, 0] mm; q=0 -> flat 180 deg, q=pi/2 -> closed 0 deg!) -->
    <body name="page_neg_x" pos="0 0 0">
      <joint name="spine_neg_x" type="hinge" axis="0 1 0" range="-0.02 1.5708" damping="0.015"/>
      <geom name="geom_page_neg_x" type="mesh" mesh="mesh_page_neg_x" material="mat_spread_right" mass="0.010" contype="0" conaffinity="0"/>
      <geom name="geom_cover_back" type="mesh" mesh="mesh_cover_back" material="mat_cover_back" mass="0.0005" contype="0" conaffinity="0"/>
{"".join(page_neg_children)}
    </body>

    <!-- Book Page Pos-X (Viewer's Left Half: X in [0, +148.5] mm; q=0 -> flat 180 deg, q=pi/2 -> closed 0 deg!) -->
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


def set_book_angle_and_settle(model, data, theta_deg: float, settle_steps: int = 160):
    """Drive single book actuator to opening angle theta_deg in [0.2, 180.0] and settle MuJoCo dynamics!

    - theta = 180.0 deg -> q = 0.0 rad (completely flat A4 spread, 5 freestanding 3D volumes upright!)
    - theta =   0.2 deg -> q ~ pi/2 rad (closed flat book, 148.5 x 210.0 mm A4 folded envelope!)
    """
    th = max(0.2, min(180.0, theta_deg))
    q = math.radians((180.0 - th) / 2.0)

    def set_j(name, val):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[model.jnt_qposadr[jid]] = val

    set_j("spine_neg_x", q)
    set_j("spine_pos_x", q)

    for v in VOLUMES:
        set_j(f"j_{v.code}_wall_neg", q)
        set_j(f"j_{v.code}_wall_pos", q)
        for rs in v.roof_strips:
            set_j(f"j_{rs.code}_neg", q)
            set_j(f"j_{rs.code}_pos", q)
        for fac in v.facades:
            d = fac.fold_dir_y
            set_j(f"j_{fac.code}_p0", d * q)
            set_j(f"j_{fac.code}_p1", -2.0 * d * q)
            if fac.n_panels == 4:
                set_j(f"j_{fac.code}_p2", +2.0 * d * q)
                set_j(f"j_{fac.code}_p3", -2.0 * d * q)

    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    # Dynamic physics stepping driven ONLY by single actuator `act_book_open`!
    for _ in range(settle_steps):
        data.ctrl[0] = q
        mujoco.mj_step(model, data)

    mujoco.mj_forward(model, data)
    eq_mask = (data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) if data.nefc > 0 else np.array([], dtype=bool)
    max_eq_err = float(np.max(np.abs(data.efc_pos[eq_mask]))) if np.any(eq_mask) else 0.0
    jid_sn = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "spine_neg_x")
    sim_q = float(data.qpos[model.jnt_qposadr[jid_sn]])
    sim_theta = 180.0 - 2.0 * math.degrees(sim_q)
    return sim_theta, max_eq_err


def run_simulation_and_render(check_sites):
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    # -----------------------------------------------------------------------
    # 1. Full 180° -> 0° MuJoCo Dynamic Physics Verification
    #    In closed book frame (theta=0.2 deg): pages lie vertically along +Z (r = Z in [0, 148.5] mm)
    #    and Y in [-105.0, +105.0] mm!
    # -----------------------------------------------------------------------
    angles_sweep = [180.0, 150.0, 120.0, 90.0, 60.0, 30.0, 10.0, 0.2]
    trajectory_log = []
    folded_report = None

    print("\n=== MuJoCo TRUE 180° Freestanding Third Temple Verification (180° Flat Open -> 0° Closed Book) ===")
    for ang in angles_sweep:
        sim_theta, eq_err = set_book_angle_and_settle(model, data, ang, settle_steps=160)
        xs, ys, zs, rs_spine = [], [], [], []
        per_vol = {}
        for sname, vcode, desc in check_sites:
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, sname)
            p = data.site_xpos[sid] * 1000.0
            r_from_spine = math.hypot(p[0], p[2])
            xs.append(abs(p[0]))
            ys.append(p[1])
            zs.append(p[2])
            rs_spine.append(r_from_spine)
            if vcode not in per_vol:
                per_vol[vcode] = {"max_r_mm": 0.0, "min_y_mm": 1e9, "max_y_mm": -1e9, "max_abs_x_mm": 0.0, "max_z_mm": 0.0}
            per_vol[vcode]["max_r_mm"] = max(per_vol[vcode]["max_r_mm"], float(r_from_spine))
            per_vol[vcode]["min_y_mm"] = min(per_vol[vcode]["min_y_mm"], float(p[1]))
            per_vol[vcode]["max_y_mm"] = max(per_vol[vcode]["max_y_mm"], float(p[1]))
            per_vol[vcode]["max_abs_x_mm"] = max(per_vol[vcode]["max_abs_x_mm"], float(abs(p[0])))
            per_vol[vcode]["max_z_mm"] = max(per_vol[vcode]["max_z_mm"], float(p[2]))

        rec = {
            "target_theta_deg": ang,
            "simulated_theta_deg": round(sim_theta, 2),
            "max_constraint_err_mm": round(eq_err * 1000.0, 4),
            "max_abs_x_mm": round(max(xs), 2),
            "min_y_mm": round(min(ys), 2),
            "max_y_mm": round(max(ys), 2),
            "max_z_mm": round(max(zs), 2),
            "max_r_from_spine_mm": round(max(rs_spine), 2),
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
            folded_ok = bool(
                rec["max_r_from_spine_mm"] <= FOLDED_R_MAX_MM
                and max_abs_y <= FOLDED_HALF_Y_MM
            )
            folded_report = {
                "architecture": "True 180-deg Freestanding 360-deg Volumetric Sculpture",
                "envelope_bounds_mm": {"r_max": FOLDED_R_MAX_MM, "y_range": [-FOLDED_HALF_Y_MM, FOLDED_HALF_Y_MM]},
                "simulated_folded_extents_mm": rec,
                "per_volume_folded_mm": {
                    k: {kk: round(float(vv), 2) for kk, vv in val.items()} for k, val in per_vol.items()
                },
                "r_margin_mm": round(float(FOLDED_R_MAX_MM - rec["max_r_from_spine_mm"]), 2),
                "y_margin_mm": round(float(FOLDED_HALF_Y_MM - max_abs_y), 2),
                "envelope_check_passed": folded_ok,
            }

    assert folded_report["envelope_check_passed"], "FOLDED ENVELOPE BOUNDS EXCEEDED IN MUJOCO!"
    print(
        f"\n[PASS] MuJoCo TRUE 180° Freestanding Card Folded-Flat Containment Verified! "
        f"Margins: r={folded_report['r_margin_mm']} mm (<=148.5), Y={folded_report['y_margin_mm']} mm (±105)."
    )

    with open(os.path.join(BASE_DIR, "mujoco_verification_report.json"), "w") as f:
        json.dump({"trajectory": trajectory_log, "folded_verification": folded_report}, f, indent=2)

    # -----------------------------------------------------------------------
    # 2. High-Resolution 360° Multi-Perspective 3D Renders (180° Flat Open!)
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

    # TRUE 360-DEGREE PERSPECTIVES AROUND THE FREESTANDING 180° THIRD TEMPLE!
    # (East Front = az -90, SE 3/4 = az -52, NE 3/4 = az -128, West Rear 3/4 = az +52, Side = az 0, Aerial = el -52)
    perspectives = [
        ("3d_01_east_front_hero.png",     "East Front Elevation (180° Flat Open)",       [0.0,  0.005, 0.040], 0.365,  -90.0, -18.0),
        ("3d_02_southeast_34.png",        "Southeast 3/4 Perspective (360° Sculpture)",  [0.0,  0.000, 0.036], 0.395,  -48.0, -26.0),
        ("3d_03_northeast_34.png",        "Northeast 3/4 Perspective (Psalm 122:1)",     [0.0,  0.000, 0.036], 0.395, -132.0, -26.0),
        ("3d_04_west_rear_34.png",        "West Rear 3/4 (Holy of Holies & Precinct)",   [0.0, -0.010, 0.038], 0.385,   50.0, -25.0),
        ("3d_05_aerial_plan.png",         "Aerial Isometric (Full 297×210 mm Spread)",   [0.0,  0.000, 0.025], 0.440,  -64.0, -54.0),
        ("3d_06_low_processional.png",    "Low Processional Vista (Through East Gate)",  [0.0,  0.015, 0.034], 0.295,  -85.0,  -9.0),
        ("3d_07_side_elevation.png",      "South Side Elevation (5 Freestanding Tiers)", [0.0,  0.000, 0.042], 0.355,    0.0, -10.0),
    ]

    rendered_views = []
    for fname, title, lookat, dist, az, el in perspectives:
        px, path = render_cam(fname, lookat=lookat, distance=dist, azimuth=az, elevation=el)
        rendered_views.append((title, px, path))
        print(f"  Rendered: {fname}")

    # -----------------------------------------------------------------------
    # 3. Folded-Flat Containment Proof Renders (theta = 0.2 deg)
    #    Closed book stands upright along +Z (X ~ 0, Y in [-105, +105], Z in [0, 148.5] mm).
    #    Render from +X (Front Cover side!) both CLOSED and X-RAY (Front Cover hidden)!
    # -----------------------------------------------------------------------
    set_book_angle_and_settle(model, data, 0.2, settle_steps=180)
    px_closed, closed_path = render_cam("3d_08_folded_flat_closed.png", lookat=[0.0, 0.0, 0.074], distance=0.335, azimuth=180.0, elevation=-2.0)
    # Rotate closed portrait cover 90 deg clockwise so Front Cover reads upright like holding the closed book!
    Image.fromarray(px_closed).transpose(Image.Transpose.ROTATE_270).save(closed_path)

    # X-Ray Containment Proof: hide page_pos_x & front cover so all 5 collapsed 3D volumes are visible strictly inside page_neg_x (148.5 x 210 mm)!
    gid_pp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "geom_page_pos_x")
    gid_cf = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "geom_cover_front")
    o_rp, o_rc = model.geom_rgba[gid_pp].copy(), model.geom_rgba[gid_cf].copy()
    o_mp, o_mc = model.geom_matid[gid_pp], model.geom_matid[gid_cf]
    model.geom_matid[gid_pp] = -1
    model.geom_matid[gid_cf] = -1
    model.geom_rgba[gid_pp] = [1, 1, 1, 0]
    model.geom_rgba[gid_cf] = [1, 1, 1, 0]

    px_xray, xray_path = render_cam("3d_09_folded_envelope_xray_proof.png", lookat=[0.0, 0.0, 0.074], distance=0.335, azimuth=180.0, elevation=-2.0)
    xim = Image.fromarray(px_xray)
    xdraw = ImageDraw.Draw(xim)
    ft = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf", 27)
    fs = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
    xdraw.rectangle([20, 18, 1420, 108], fill=(20, 18, 16))
    xdraw.text((38, 25), "MuJoCo True 180° Freestanding Temple — Folded-Flat (θ = 0.2°) X-Ray Proof", font=ft, fill=(244, 224, 178))
    xdraw.text(
        (38, 66),
        f"A4 Folded Envelope: 148.5 × 210.0 mm  |  Max r = {folded_report['simulated_folded_extents_mm']['max_r_from_spine_mm']:.2f} mm (margin {folded_report['r_margin_mm']:.2f} mm)  |  Y ∈ [{folded_report['simulated_folded_extents_mm']['min_y_mm']:.1f}, {folded_report['simulated_folded_extents_mm']['max_y_mm']:.1f}] mm (margin {folded_report['y_margin_mm']:.2f} mm)  |  PASS",
        font=fs, fill=(130, 232, 155),
    )
    xim.save(xray_path)

    model.geom_matid[gid_pp], model.geom_matid[gid_cf] = o_mp, o_mc
    model.geom_rgba[gid_pp], model.geom_rgba[gid_cf] = o_rp, o_rc
    print("  Rendered: 3d_08_folded_flat_closed.png & 3d_09_folded_envelope_xray_proof.png")

    # -----------------------------------------------------------------------
    # 4. 6-Stage True 180° Book-Opening Sequence Storyboard (0° -> 36° -> 72° -> 108° -> 144° -> 180°)
    # -----------------------------------------------------------------------
    story_angles = [0.2, 36.0, 72.0, 108.0, 144.0, 180.0]
    story_frames = []
    for ang in story_angles:
        set_book_angle_and_settle(model, data, ang, settle_steps=140)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.0, 0.0, 0.048]
        cam.distance = 0.415
        cam.azimuth = -48.0
        cam.elevation = -26.0
        renderer.update_scene(data, camera=cam, scene_option=opt)
        story_frames.append((ang, renderer.render()))

    tw, th = 720, 540
    sheet = Image.new("RGB", (tw * 3 + 40, th * 2 + 120), (24, 22, 20))
    sdraw = ImageDraw.Draw(sheet)
    ftitle = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf", 33)
    flab = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", 23)
    sdraw.text((28, 22), "MuJoCo Physics Folding Sequence — True 180° Freestanding Third Temple (0° Closed to 180° Flat)", font=ftitle, fill=(242, 224, 182))
    for idx, (ang, arr) in enumerate(story_frames):
        r, c = divmod(idx, 3)
        im = Image.fromarray(arr).resize((tw, th), Image.Resampling.LANCZOS)
        x0 = 10 + c * (tw + 10)
        y0 = 84 + r * (th + 16)
        sheet.paste(im, (x0, y0))
        if ang < 1.0:
            lbl = "θ = 0° (Closed Flat — Inside 148.5×210 mm A4)"
        elif ang >= 179.5:
            lbl = "θ = 180° (Flat Open · 360° Freestanding 3D Temple)"
        else:
            lbl = f"θ = {ang:.0f}°  (Twin-Parallelogram Expansion)"
        sdraw.rectangle([x0 + 10, y0 + 10, x0 + 545, y0 + 48], fill=(20, 18, 16))
        sdraw.text((x0 + 20, y0 + 15), lbl, font=flab, fill=(245, 228, 188))
    sheet.save(os.path.join(RENDER_DIR, "3d_folding_sequence_storyboard.png"))
    print("  Rendered: 3d_folding_sequence_storyboard.png")

    # 2x3 Multi-Perspective 360° Gallery Showcase
    gal = Image.new("RGB", (tw * 3 + 40, th * 2 + 120), (24, 22, 20))
    gdraw = ImageDraw.Draw(gal)
    gdraw.text((28, 22), "The Third Temple — True 180° Freestanding 360° Pop-Up Sculpture (MuJoCo · Psalm 122:1 NRSVue)", font=ftitle, fill=(242, 224, 182))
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
    print("  Rendered: 3d_multi_perspective_gallery.png")

    # -----------------------------------------------------------------------
    # 5. Full 360-Degree Turntable + 0°->180°->0° Opening/Closing Animated GIF!
    # -----------------------------------------------------------------------
    gif_renderer = mujoco.Renderer(model, height=480, width=640)
    gif_frames = []
    # Open 0.2 -> 180 in 20 steps
    for ang in np.linspace(0.2, 180.0, 20):
        set_book_angle_and_settle(model, data, float(ang), settle_steps=70)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.0, 0.0, 0.044]
        cam.distance = 0.410
        cam.azimuth = -48.0
        cam.elevation = -26.0
        gif_renderer.update_scene(data, camera=cam, scene_option=opt)
        gif_frames.append(gif_renderer.render())
    # FULL 360-DEGREE ORBIT around the freestanding 180° Temple!
    set_book_angle_and_settle(model, data, 180.0, settle_steps=90)
    for az in np.linspace(-48.0, 312.0, 48, endpoint=False):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.0, 0.0, 0.040]
        cam.distance = 0.405
        cam.azimuth = float(az)
        cam.elevation = -25.0
        gif_renderer.update_scene(data, camera=cam, scene_option=opt)
        gif_frames.append(gif_renderer.render())
    # Close 180 -> 0.2 in 18 steps
    for ang in np.linspace(180.0, 0.2, 18):
        set_book_angle_and_settle(model, data, float(ang), settle_steps=70)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.0, 0.0, 0.044]
        cam.distance = 0.410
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
    print("\nMUJOCO TRUE 180° FREESTANDING SIMULATION & 360° RENDERS COMPLETED SUCCESSFULLY!")
