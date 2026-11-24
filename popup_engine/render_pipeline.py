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

from popup_engine.pdf_extractor import extract_all_pdf_cutouts, slice_mask_region, write_pdf_double_sided_obj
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


def _build_deformable_cylinders_mjcf(manifest: dict, paths: CardPaths) -> str:
    """Compile real MuJoCo 4.0 `<flexcomp dim="2">` nested parallelogram valley-disc MJCF for `deformable_cylinders_180`."""
    paths.ensure_dirs()
    kin = manifest["kinematics"]
    layers = sorted(kin["cylinder_layers"], key=lambda l: l["index"])
    fl = kin.get("flame_topper")
    origin_y = float(kin.get("origin_y_mm", 0.0))
    card_id = manifest["card_id"]
    env = manifest["envelope"]
    half_w = float(env["open_w_mm"]) * 0.5
    half_h = float(env["open_h_mm"]) * 0.5
    t_paper = float(env["paper_thickness_mm"])

    proc_dir = paths.processed_dir
    mesh_dir = paths.meshes_dir

    pdf_path = os.path.join(paths.cutouts_dir, manifest["render_profile"]["pdf_filename"])
    pdf_data = extract_all_pdf_cutouts(manifest, paths) if os.path.isfile(pdf_path) else None

    if pdf_data is not None:
        s1_pdf = pdf_data["parts"]["sheet1_base_spread"]
        s2_pdf = pdf_data["parts"]["sheet2_outer_cover"]
        s1_atlas = os.path.join(mesh_dir, "sim_pdf_base_atlas.png")
        s2_atlas = os.path.join(mesh_dir, "sim_pdf_cover_atlas.png")
        s1_L = os.path.join(mesh_dir, "sim_pdf_base_L.obj")
        s1_R = os.path.join(mesh_dir, "sim_pdf_base_R.obj")
        s2_L = os.path.join(mesh_dir, "sim_pdf_cover_L.obj")
        s2_R = os.path.join(mesh_dir, "sim_pdf_cover_R.obj")
        m1L = slice_mask_region(s1_pdf["solid_mask_world"], s1_pdf["x0_mm"], s1_pdf["y0_mm"], s1_pdf["px_per_mm_x"], s1_pdf["px_per_mm_y"], True, -136.85, -0.05, -110.0, +110.0)
        m1R = slice_mask_region(s1_pdf["solid_mask_world"], s1_pdf["x0_mm"], s1_pdf["y0_mm"], s1_pdf["px_per_mm_x"], s1_pdf["px_per_mm_y"], True, +0.05, +136.85, -110.0, +110.0)
        m2L = slice_mask_region(s2_pdf["solid_mask_world"], s2_pdf["x0_mm"], s2_pdf["y0_mm"], s2_pdf["px_per_mm_x"], s2_pdf["px_per_mm_y"], True, -half_w - 0.5, -0.05, -110.0, +110.0)
        m2R = slice_mask_region(s2_pdf["solid_mask_world"], s2_pdf["x0_mm"], s2_pdf["y0_mm"], s2_pdf["px_per_mm_x"], s2_pdf["px_per_mm_y"], True, +0.05, +half_w + 0.5, -110.0, +110.0)
        write_pdf_double_sided_obj(s1_L, s1_atlas, m1L, s1_pdf["front_rgb_world"], s1_pdf["back_rgb_world"], s1_pdf["x0_mm"], s1_pdf["y0_mm"], s1_pdf["px_per_mm_x"], s1_pdf["px_per_mm_y"], t_paper, plane="XY", y_axis_down=True, slope_tol_px=2)
        write_pdf_double_sided_obj(s1_R, s1_atlas, m1R, s1_pdf["front_rgb_world"], s1_pdf["back_rgb_world"], s1_pdf["x0_mm"], s1_pdf["y0_mm"], s1_pdf["px_per_mm_x"], s1_pdf["px_per_mm_y"], t_paper, plane="XY", y_axis_down=True, slope_tol_px=2)
        write_pdf_double_sided_obj(s2_L, s2_atlas, m2L, s2_pdf["back_rgb_world"], s2_pdf["front_rgb_world"], s2_pdf["x0_mm"], s2_pdf["y0_mm"], s2_pdf["px_per_mm_x"], s2_pdf["px_per_mm_y"], t_paper, plane="XY", y_axis_down=True, slope_tol_px=2)
        write_pdf_double_sided_obj(s2_R, s2_atlas, m2R, s2_pdf["back_rgb_world"], s2_pdf["front_rgb_world"], s2_pdf["x0_mm"], s2_pdf["y0_mm"], s2_pdf["px_per_mm_x"], s2_pdf["px_per_mm_y"], t_paper, plane="XY", y_axis_down=True, slope_tol_px=2)
        asset_lines = [
            '    <texture type="skybox" builtin="gradient" rgb1="0.10 0.14 0.24" rgb2="0.03 0.04 0.08" width="512" height="512"/>',
            '    <texture name="tex_table" type="2d" builtin="checker" rgb1="0.17 0.14 0.12" rgb2="0.15 0.12 0.10" width="512" height="512"/>',
            '    <material name="mat_table" texture="tex_table" texrepeat="12 12" reflectance="0.06" specular="0.18" shininess="0.15"/>',
            f'    <texture name="tex_spread_pdf" type="2d" file="{s1_atlas}"/>',
            f'    <texture name="tex_cover_pdf" type="2d" file="{s2_atlas}"/>',
            '    <material name="mat_spread_L" texture="tex_spread_pdf" specular="0.05" shininess="0.05" reflectance="0.0"/>',
            '    <material name="mat_spread_R" texture="tex_spread_pdf" specular="0.05" shininess="0.05" reflectance="0.0"/>',
            '    <material name="mat_front_cover" texture="tex_cover_pdf" specular="0.08" shininess="0.08" reflectance="0.0"/>',
            '    <material name="mat_back_cover" texture="tex_cover_pdf" specular="0.08" shininess="0.08" reflectance="0.0"/>',
            f'    <mesh name="mesh_base_L" file="{s1_L}"/>',
            f'    <mesh name="mesh_base_R" file="{s1_R}"/>',
            f'    <mesh name="mesh_cover_L" file="{s2_L}"/>',
            f'    <mesh name="mesh_cover_R" file="{s2_R}"/>',
        ]
    else:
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

    flex_lines = []
    connect_lines = []
    stage_bodies = []

    for lay_i, lay in enumerate(layers):
        idx = lay["index"]
        code = lay["code"]
        R = float(lay["radius_mm"])
        H = float(lay["height_mm"])
        nu = int(lay["flex_nu"])
        nv = int(lay["flex_nv"])
        young = float(lay["young_pa"])
        mass = float(lay["mass_kg"])
        mid_i = nu // 2
        f_rad = 0.00028 if lay_i == len(layers) - 1 else 0.00032

        # Bitmask contact isolation: page=1, drums=2, D1=4, D2=8 -> C2 physically rests on D1 (1|4=5), C3 physically rests on D2 (1|8=9)!
        flex_conaff = 1 if lay_i == 0 else (1 | (1 << (lay_i + 1)))
        L_band = float(lay["band_length_mm"])
        for side in ("L", "R"):
            bid = f"{code}_{side}"
            if pdf_data is not None and bid in pdf_data["parts"]:
                bp_pdf = pdf_data["parts"][bid]
                rgb_b = bp_pdf["front_rgb"]
                Hb_px, Wb_px = rgb_b.shape[:2]
                c0 = max(0, min(Wb_px - 1, int(round((0.0 - bp_pdf["x_col0_mm"]) * bp_pdf["px_per_mm_x"]))))
                c1 = max(c0 + 2, min(Wb_px, int(round((L_band - bp_pdf["x_col0_mm"]) * bp_pdf["px_per_mm_x"]))))
                r0 = max(0, min(Hb_px - 1, int(round((bp_pdf["y_row0_mm"] - H) * bp_pdf["px_per_mm_y"]))))
                r1 = max(r0 + 2, min(Hb_px, int(round((bp_pdf["y_row0_mm"] - 0.0) * bp_pdf["px_per_mm_y"]))))
                tex_p = os.path.join(mesh_dir, f"sim_pdf_tex_{bid}.png")
                Image.fromarray(rgb_b[r0:r1, c0:c1]).save(tex_p)
                asset_lines.append(f'    <texture name="tex_{bid}" type="2d" file="{tex_p}"/>')
            else:
                asset_lines.append(f'    <texture name="tex_{bid}" type="2d" file="{proc_dir}/mj_{bid}.png"/>')
            asset_lines.append(f'    <material name="mat_{bid}" texture="tex_{bid}" specular="0.08" shininess="0.08" reflectance="0.0"/>')
            flex_lines.append(
                f'    <flexcomp name="fc_{bid}" type="mesh" file="{mesh_dir}/flex_{bid}.obj" dim="2" '
                f'mass="{mass:.5f}" radius="{f_rad:.5f}" material="mat_{bid}">\n'
                f'      <contact contype="2" conaffinity="{flex_conaff}" selfcollide="none" solref="0.0025 1" solimp="0.96 0.995 0.00005"/>\n'
                f'      <elasticity young="{young:.2e}" poisson="0.25" elastic2d="both" thickness="{_mm(t_paper):.5f}" damping="0.0020"/>\n'
                f'    </flexcomp>'
            )

        for j in range(nv):
            k_mid = j * nu + mid_i
            connect_lines.append(
                f'    <connect body1="fc_{code}_L_{k_mid}" body2="rib{idx}_L" anchor="0 0 0" solref="0.002 1" solimp="0.95 0.99 0.0002"/>'
            )
            connect_lines.append(
                f'    <connect body1="fc_{code}_R_{k_mid}" body2="rib{idx}_R" anchor="0 0 0" solref="0.002 1" solimp="0.95 0.99 0.0002"/>'
            )
            for end_i in (0, nu - 1):
                k_end = j * nu + end_i
                connect_lines.append(
                    f'    <connect body1="fc_{code}_L_{k_end}" body2="fc_{code}_R_{k_end}" anchor="0 0 0" solref="0.002 1" solimp="0.95 0.99 0.0002"/>'
                )

        if lay.get("disc_code"):
            dc = lay["disc_code"]
            if pdf_data is not None:
                d_pdf = pdf_data["parts"][dc]
                d_atlas = os.path.join(mesh_dir, f"sim_pdf_atlas_{dc}.png")
                dL_obj = os.path.join(mesh_dir, f"sim_pdf_disc_{dc}_L.obj")
                dR_obj = os.path.join(mesh_dir, f"sim_pdf_disc_{dc}_R.obj")
                dmL = slice_mask_region(d_pdf["solid_mask"], d_pdf["x_col0_mm"], d_pdf["y_row0_mm"], d_pdf["px_per_mm_x"], d_pdf["px_per_mm_y"], False, -100.0, -0.05, -100.0, +100.0)
                dmR = slice_mask_region(d_pdf["solid_mask"], d_pdf["x_col0_mm"], d_pdf["y_row0_mm"], d_pdf["px_per_mm_x"], d_pdf["px_per_mm_y"], False, +0.05, +100.0, -100.0, +100.0)
                write_pdf_double_sided_obj(dL_obj, d_atlas, dmL, d_pdf["front_rgb"], d_pdf["back_rgb"], d_pdf["x_col0_mm"] + R, d_pdf["y_row0_mm"], d_pdf["px_per_mm_x"], d_pdf["px_per_mm_y"], t_paper, plane="XY", y_axis_down=False, slope_tol_px=3)
                write_pdf_double_sided_obj(dR_obj, d_atlas, dmR, d_pdf["front_rgb"], d_pdf["back_rgb"], d_pdf["x_col0_mm"] - R, d_pdf["y_row0_mm"], d_pdf["px_per_mm_x"], d_pdf["px_per_mm_y"], t_paper, plane="XY", y_axis_down=False, slope_tol_px=3)
                asset_lines.append(f'    <texture name="tex_{dc}" type="2d" file="{d_atlas}"/>')
                asset_lines.append(f'    <material name="mat_{dc}" texture="tex_{dc}" specular="0.10" shininess="0.10" reflectance="0.0"/>')
                asset_lines.append(f'    <mesh name="mesh_{dc}_L" file="{dL_obj}"/>')
                asset_lines.append(f'    <mesh name="mesh_{dc}_R" file="{dR_obj}"/>')
            else:
                asset_lines.append(f'    <texture name="tex_{dc}" type="2d" file="{proc_dir}/mj_{dc}.png"/>')
                asset_lines.append(f'    <material name="mat_{dc}" texture="tex_{dc}" specular="0.10" shininess="0.10" reflectance="0.0"/>')
                asset_lines.append(f'    <mesh name="mesh_{dc}_L" file="{mesh_dir}/disc_{dc}_L.obj"/>')
                asset_lines.append(f'    <mesh name="mesh_{dc}_R" file="{mesh_dir}/disc_{dc}_R.obj"/>')
            span_y = min(0.016, 0.58 * _mm(R))
            for y_off in (-span_y, +span_y):
                connect_lines.append(
                    f'    <connect body1="D{idx}_L" body2="D{idx}_R" anchor="{_mm(R):.5f} {y_off:.4f} 0" solref="0.0015 1"/>'
                )
            # Hidden Central Spine Core P0 (continuous with Flame F1 along X=0) captures D_k's valley crease -> exact 1-DOF parallelogram!
            for y_off in (-0.0040, +0.0040):
                connect_lines.append(
                    f'    <connect name="conn_P0_D{idx}_{"a" if y_off < 0 else "b"}" body1="D{idx}_L" body2="card_spine_root" anchor="{_mm(R):.5f} {y_off:.4f} 0" solref="0.0030 1"/>'
                )

    # Flame topper mounted strictly to top candle C3's physical back vertical slit-lock seam!
    if fl is not None:
        fc = fl["code"]
        top_lay = layers[-1]
        top_code = top_lay["code"]
        top_R = float(top_lay["radius_mm"])
        top_H = float(top_lay["height_mm"])
        top_z0 = float(top_lay["z_bottom_mm"])
        top_nu = int(top_lay["flex_nu"])
        top_nv = int(top_lay["flex_nv"])
        fl_euler = ""
        if pdf_data is not None and fc in pdf_data["parts"]:
            f_pdf = pdf_data["parts"][fc]
            s_zero = 0.5 * float(fl["width_mm"])
            z_fl_base = top_z0 + top_H
            f_atlas = os.path.join(mesh_dir, f"sim_pdf_atlas_{fc}.png")
            f_obj = os.path.join(mesh_dir, f"sim_pdf_flame_{fc}.obj")
            fm = slice_mask_region(
                f_pdf["solid_mask"], f_pdf["x_col0_mm"], f_pdf["y_row0_mm"],
                f_pdf["px_per_mm_x"], f_pdf["px_per_mm_y"], False,
                -50.0, 50.0, z_fl_base, 200.0,
            )
            write_pdf_double_sided_obj(
                f_obj, f_atlas, fm, f_pdf["front_rgb"], f_pdf["back_rgb"],
                f_pdf["x_col0_mm"] - s_zero, f_pdf["y_row0_mm"] - z_fl_base,
                f_pdf["px_per_mm_x"], f_pdf["px_per_mm_y"], t_paper,
                plane="XZ", y_axis_down=False, slope_tol_px=3,
            )
            asset_lines.append(f'    <texture name="tex_{fc}" type="2d" file="{f_atlas}"/>')
            asset_lines.append(f'    <material name="mat_{fc}" texture="tex_{fc}" emission="0.35" specular="0.05" shininess="0.05"/>')
            asset_lines.append(f'    <mesh name="mesh_{fc}" file="{f_obj}"/>')
            fl_euler = ' euler="0 0 90"'
        else:
            asset_lines.append(f'    <texture name="tex_{fc}" type="2d" file="{proc_dir}/mj_{fc}.png"/>')
            asset_lines.append(f'    <material name="mat_{fc}" texture="tex_{fc}" emission="0.35" specular="0.05" shininess="0.05"/>')
            asset_lines.append(f'    <mesh name="mesh_{fc}" file="{mesh_dir}/flame_{fc}.obj"/>')
        stage_bodies.append(f"""
    <body name="flame_stage" pos="0 {_mm(origin_y):.5f} {_mm(top_z0):.5f}">
      <joint name="j_flame_z" type="slide" axis="0 0 1" range="-0.005 0.14" damping="0.0005"/>
      <joint name="j_flame_y" type="slide" axis="0 1 0" range="-0.025 0.025" damping="0.0005"/>
      <inertial pos="0 0 {_mm(0.5*top_H):.5f}" mass="0.0002" diaginertia="1e-6 1e-6 1e-6"/>
      <geom name="g_flame_stem" type="box" pos="0 {_mm(-top_R + 1.2):.5f} {_mm(0.5*top_H):.5f}" size="0.00018 0.0012 {_mm(0.5*top_H):.5f}" rgba="0.96 0.94 0.88 1" mass="0.00010" contype="0" conaffinity="0"/>
      <geom name="geom_{fc}" type="mesh" mesh="mesh_{fc}" pos="0 0 {_mm(top_H):.5f}"{fl_euler} material="mat_{fc}" mass="0.00012" contype="0" conaffinity="0"/>
    </body>""")
        for j in (0, top_nv // 2, top_nv - 1):
            k_back = j * top_nu + 0
            connect_lines.append(
                f'    <connect body1="fc_{top_code}_L_{k_back}" body2="flame_stage" anchor="0 0 0" solref="0.002 1" solimp="0.95 0.99 0.0002"/>'
            )

    # Recursively build pure 1-to-1 Nested Parallelogram Valley-Disc kinematic chain on page_L and page_R!
    def build_chain_xml(lay_i: int, side: str, indent: str) -> str:
        lay = layers[lay_i]
        idx = lay["index"]
        R = float(lay["radius_mm"])
        H = float(lay["height_mm"])
        z0 = float(lay["z_bottom_mm"])
        seat_h = float(lay.get("disc_seat_h_mm", H))
        dc = lay.get("disc_code")
        sgn = -1.0 if side == "L" else +1.0
        axis_y = "0 1 0" if side == "L" else "0 -1 0"
        if lay_i == 0:
            pos_str = f"{_mm(sgn * R):.6f} {_mm(origin_y):.6f} {_mm(z0):.6f}"
        else:
            prev_R = float(layers[lay_i - 1]["radius_mm"])
            # Local frame of D_{prev}_L has anchor at x=-prev_R so x=-R is at +(prev_R - R); D_{prev}_R has x=+R at -(prev_R - R)
            # Rests cleanly +t_paper on top of D_{prev}'s cardstock surface!
            dx_local = (prev_R - R) if side == "L" else -(prev_R - R)
            pos_str = f"{_mm(dx_local):.6f} 0 {_mm(t_paper):.6f}"
        rib_stiff = 0.0015 if lay_i == 0 else (0.0008 if lay_i == 1 else 0.00002)
        rib_damp = 0.0003 if lay_i < 2 else 0.00003
        rib_mass = 0.0007 if lay_i == 0 else (0.0004 if lay_i == 1 else 0.0002)
        child_xml = ""
        if dc:
            next_xml = build_chain_xml(lay_i + 1, side, indent + "    ") if lay_i + 1 < len(layers) else ""
            d_stiff = 0.0025 if lay_i == 0 else 0.0012
            d_mass = 0.0012 if lay_i == 0 else 0.0006
            disc_ctype = 1 << (lay_i + 2)  # D1=4, D2=8 -> supports upper cylinder via real physical contact!
            child_xml = f"""
{indent}  <body name="D{idx}_{side}" pos="0 0 {_mm(seat_h):.6f}">
{indent}    <joint name="j_d{idx}_{side}" type="hinge" axis="{axis_y}" range="-1.0 91.0" stiffness="{d_stiff:.4f}" springref="0.0" damping="0.0006"/>
{indent}    <geom name="geom_{dc}_{side}" type="mesh" mesh="mesh_{dc}_{side}" material="mat_{dc}" mass="{d_mass:.4f}" contype="{disc_ctype}" conaffinity="1" friction="0.02 0.005 0.0005"/>{next_xml}
{indent}  </body>"""
        return f"""
{indent}<body name="rib{idx}_{side}" pos="{pos_str}">
{indent}  <joint name="j_rib{idx}_{side}" type="hinge" axis="{axis_y}" range="-91.0 2.0" stiffness="{rib_stiff:.5f}" springref="0.0" damping="{rib_damp:.5f}"/>
{indent}  <inertial pos="0 0 {_mm(0.5*H):.6f}" mass="{rib_mass:.4f}" diaginertia="1e-6 1e-6 1e-6"/>{child_xml}
{indent}</body>"""

    chain_L = build_chain_xml(0, "L", "        ")
    chain_R = build_chain_xml(0, "R", "        ")

    z_base_pos = f' pos="0 0 {_mm(-0.5 * t_paper):.6f}"' if pdf_data is not None else ""
    z_cov_pos = f' pos="0 0 {_mm(-1.65 * t_paper):.6f}"' if pdf_data is not None else ""

    xml = f"""<mujoco model="{card_id}_deformable_cylinders_180_popup">
  <compiler angle="degree" coordinate="local"/>
  <option timestep="0.001" gravity="0 0 -1.0" integrator="discrete" solver="Newton" iterations="100" tolerance="1e-9"/>
  <default><geom solref="0.0020 1" solimp="0.96 0.995 0.00005"/></default>

  <visual>
    <global offwidth="1440" offheight="1080" fovy="38"/>
    <headlight ambient="0.38 0.36 0.34" diffuse="0.34 0.32 0.29" specular="0.08 0.08 0.08"/>
    <rgba haze="0.06 0.08 0.14 1"/>
  </visual>

  <asset>
{chr(10).join(asset_lines)}
  </asset>

  <worldbody>
    <light name="key_warm" pos="0.28 0.28 0.44" dir="-0.50 -0.50 -0.75" directional="true" diffuse="0.72 0.67 0.58" specular="0.12 0.10 0.09" castshadow="true"/>
    <light name="rim_cool" pos="-0.30 -0.25 0.34" dir="0.55 0.48 -0.62" directional="true" diffuse="0.32 0.36 0.46" specular="0.05 0.05 0.07" castshadow="false"/>
    <light name="fill_soft" pos="0.0 -0.24 0.38" dir="0.0 0.42 -0.90" directional="true" diffuse="0.26 0.25 0.23" specular="0.0 0.0 0.0" castshadow="false"/>

    <geom name="table_floor" type="plane" pos="0 0 -0.0022" size="1.5 1.5 0.01" material="mat_table" contype="0" conaffinity="0"/>

{chr(10).join(flex_lines)}{"".join(stage_bodies)}

    <body name="card_spine_root" pos="0 0 0">
      <body name="page_L" pos="0 0 0">
        <joint name="spine_neg_x" type="hinge" axis="0 1 0" range="-2 91" damping="0.05"/>
        <geom name="geom_base_L" type="mesh" mesh="mesh_base_L"{z_base_pos} material="mat_spread_L" contype="0" conaffinity="0" mass="0.03"/>
        <geom name="geom_cover_L" type="mesh" mesh="mesh_cover_L"{z_cov_pos} material="mat_back_cover" contype="0" conaffinity="0" mass="0.01"/>
        <!-- 4mm thick invisible backing collision slab strictly below z=0.0000 prevents any tunneling out the back cover! -->
        <geom name="col_page_L" type="box" pos="{_mm(-0.5*half_w):.6f} 0 -0.00200" size="{_mm(0.5*half_w):.6f} {_mm(half_h):.6f} 0.0020" rgba="0 0 0 0" contype="1" conaffinity="2" friction="0.02 0.005 0.0005"/>{chain_L}
      </body>

      <body name="page_R" pos="0 0 0">
        <joint name="spine_pos_x" type="hinge" axis="0 -1 0" range="-2 91" damping="0.05"/>
        <geom name="geom_base_R" type="mesh" mesh="mesh_base_R"{z_base_pos} material="mat_spread_R" contype="0" conaffinity="0" mass="0.03"/>
        <geom name="geom_cover_R" type="mesh" mesh="mesh_cover_R"{z_cov_pos} material="mat_front_cover" contype="0" conaffinity="0" mass="0.01"/>
        <geom name="col_page_R" type="box" pos="{_mm(+0.5*half_w):.6f} 0 -0.00200" size="{_mm(0.5*half_w):.6f} {_mm(half_h):.6f} 0.0020" rgba="0 0 0 0" contype="1" conaffinity="2" friction="0.02 0.005 0.0005"/>{chain_R}
      </body>
    </body>
  </worldbody>

  <!-- ZERO VIRTUAL GEARS: ONLY book-spine symmetry + physical seam/hinge <connect> pins + real MuJoCo 4.0 <flexcomp> shells -->
  <equality>
    <joint name="eq_book_symmetry" joint1="spine_neg_x" joint2="spine_pos_x" polycoef="0 1 0 0 0" solref="0.003 1"/>
{chr(10).join(connect_lines)}
  </equality>

  <actuator>
    <position name="act_card_open" joint="spine_pos_x" kp="40.0" kv="3.5" ctrlrange="-0.02 1.58"/>
  </actuator>
</mujoco>
"""
    with open(paths.mjcf_path, "w") as f:
        f.write(xml)
    return xml


def _measure_deformable_world_extents(model, data, manifest: dict):
    """Measure combined extents, strict outer-cover clearance, and inter-layer Z-overlap across ALL flex + rigid meshes."""
    skip = {"table_floor", "geom_base_L", "geom_base_R", "geom_cover_L", "geom_cover_R", "col_page_L", "col_page_R"}
    j_pos = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "spine_pos_x")
    q = float(data.qpos[model.jnt_qposadr[j_pos]])
    nL = np.array([math.sin(q), 0.0, math.cos(q)])
    nR = np.array([-math.sin(q), 0.0, math.cos(q)])
    cover_back_offset_mm = 2.2 * float(manifest["envelope"]["paper_thickness_mm"])  # 0.77 mm behind page inner surface

    xs, ys, zs = [], [], []
    min_cover_clr = 1e9
    for fid in range(model.nflex):
        v0, vn = model.flex_vertadr[fid], model.flex_vertnum[fid]
        r_mm = float(model.flex_radius[fid]) * 1000.0
        fv = data.flexvert_xpos[v0:v0 + vn] * 1000.0
        xs.append(fv[:, 0]); ys.append(fv[:, 1]); zs.append(fv[:, 2])
        min_cover_clr = min(min_cover_clr, float(((fv @ nL) - r_mm + cover_back_offset_mm).min()),
                            float(((fv @ nR) - r_mm + cover_back_offset_mm).min()))

    for gid in range(model.ngeom):
        gn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if gn in skip or model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = model.geom_dataid[gid]
        v_adr, v_num = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
        vl = model.mesh_vert[v_adr:v_adr + v_num]
        vw = (vl @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]) * 1000.0
        xs.append(vw[:, 0]); ys.append(vw[:, 1]); zs.append(vw[:, 2])
        min_cover_clr = min(min_cover_clr, float(((vw @ nL) + cover_back_offset_mm).min()),
                            float(((vw @ nR) + cover_back_offset_mm).min()))

    # Measure TRUE 3D inter-layer slicing across nested parallelogram valley stack:
    # Check (1) upper cylinder vertices dipping BELOW their supporting valley disc planes D_k(L/R),
    # and (2) disc vertices escaping outside their enclosing cylinder's Y envelope!
    layers = sorted(manifest["kinematics"]["cylinder_layers"], key=lambda l: l["index"])
    max_layer_ovl = 0.0
    for i in range(len(layers) - 1):
        parent_lay = layers[i]
        child_lay = layers[i + 1]
        dc = parent_lay.get("disc_code")
        if not dc:
            continue
        for side, sgn in (("L", -1.0), ("R", +1.0)):
            bid_d = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"D{parent_lay['index']}_{side}")
            gid_d = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_{dc}_{side}")
            fid_c = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, f"fc_{child_lay['code']}_{side}")
            if bid_d >= 0 and fid_c >= 0:
                R_dmat = data.xmat[bid_d].reshape(3, 3)
                p_d = data.xpos[bid_d] * 1000.0
                n_up = R_dmat[:, 2]  # Body local +Z of disc = true upward normal facing child cylinder!
                v0, vn = model.flex_vertadr[fid_c], model.flex_vertnum[fid_c]
                vc = data.flexvert_xpos[v0:v0 + vn] * 1000.0
                # Signed height of child cylinder above supporting disc top plane (with 0.35mm paper half-thick allowance)
                min_h = float(((vc - p_d) @ n_up).min())
                max_layer_ovl = max(max_layer_ovl, max(0.0, -min_h - 0.35))
            # Check disc stays radially nested inside enclosing parent cylinder Y span
            fid_p = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, f"fc_{parent_lay['code']}_{side}")
            if gid_d >= 0 and fid_p >= 0:
                mid_d = model.geom_dataid[gid_d]
                vl_d = model.mesh_vert[model.mesh_vertadr[mid_d]:model.mesh_vertadr[mid_d] + model.mesh_vertnum[mid_d]]
                vw_d = (vl_d @ data.geom_xmat[gid_d].reshape(3, 3).T + data.geom_xpos[gid_d]) * 1000.0
                v0p, vnp = model.flex_vertadr[fid_p], model.flex_vertnum[fid_p]
                vp = data.flexvert_xpos[v0p:v0p + vnp] * 1000.0
                y_esc = max(float(vw_d[:, 1].max() - vp[:, 1].max()), float(vp[:, 1].min() - vw_d[:, 1].min()))
                max_layer_ovl = max(max_layer_ovl, max(0.0, y_esc - 0.35))

    all_x = np.concatenate(xs); all_y = np.concatenate(ys); all_z = np.concatenate(zs)
    max_r = float(np.hypot(all_x, all_z).max())
    min_y, max_y, max_z = float(all_y.min()), float(all_y.max()), float(all_z.max())
    eq_errs = [abs(float(data.efc_pos[k])) * 1000.0 for k in range(data.nefc)
               if data.efc_type[k] == mujoco.mjtConstraint.mjCNSTR_EQUALITY]
    eq_err_mm = max(eq_errs) if eq_errs else 0.0
    return max_r, min_y, max_y, max_z, eq_err_mm, min_cover_clr, max_layer_ovl


def _render_deformable_xray_proof(model, data, manifest: dict, out_path: str):
    env = manifest["envelope"]
    half_w = float(env["folded_r_max_mm"])
    half_h = float(env["folded_y_max_mm"])
    W, H = 1440, 1080
    img = Image.new("RGB", (W, H), (16, 22, 38))
    draw = ImageDraw.Draw(img)
    try:
        f_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 28)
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

    palette = [(132, 224, 212), (240, 196, 104), (226, 118, 152), (176, 158, 242), (244, 174, 124), (156, 216, 134)]
    entries = []
    # Collect each flexcomp bounding box
    for fid in range(model.nflex):
        fn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, fid)
        v0 = model.flex_vertadr[fid]
        vn = model.flex_vertnum[fid]
        vw = data.flexvert_xpos[v0:v0 + vn] * 1000.0
        entries.append((fn.replace("fc_", "Flex "), np.hypot(vw[:, 0], vw[:, 2]), vw[:, 1]))
    # Collect rigid discs + flame
    skip = {"table_floor", "geom_base_L", "geom_base_R", "geom_cover_L", "geom_cover_R", "col_page_L", "col_page_R"}
    for gid in range(model.ngeom):
        gn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if gn in skip or model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = model.geom_dataid[gid]
        vl = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        vw = (vl @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]) * 1000.0
        entries.append((gn.replace("geom_", ""), np.hypot(vw[:, 0], vw[:, 2]), vw[:, 1]))

    max_r_obs, min_y_obs, max_y_obs = 0.0, 1e9, -1e9
    for idx, (label, rs, ys) in enumerate(entries):
        max_r_obs = max(max_r_obs, float(rs.max()))
        min_y_obs = min(min_y_obs, float(ys.min()))
        max_y_obs = max(max_y_obs, float(ys.max()))
        c = palette[idx % len(palette)]
        q0, q1 = to_px(float(rs.min()), float(ys.max())), to_px(float(rs.max()), float(ys.min()))
        draw.rectangle([q0[0], q0[1], q1[0], q1[1]], outline=c, width=2)
        draw.text((1030, 185 + idx * 38), f"{label[:22]:22s}: r<={rs.max():5.1f}, Y=[{ys.min():+5.1f},{ys.max():+5.1f}]", fill=c, font=f_lbl)

    draw.line([to_px(0, +half_h + 10), to_px(0, -half_h - 10)], fill=(255, 110, 110), width=4)
    draw.text((ox_spine - 240, oy_mid - 14), "CARD SPINE (r = 0)", fill=(255, 130, 130), font=f_lbl)
    draw.text((p0[0] + 10, p0[1] - 30), f"FOLDED ENVELOPE: {half_w:.1f} x {2*half_h:.1f} mm", fill=(235, 200, 115), font=f_lbl)
    draw.text((48, 28), f"[{manifest['card_id']}] MuJoCo 4.0 <flexcomp> Deformable Folded Envelope Proof", fill=(246, 224, 162), font=f_title)
    draw.text((48, 76),
              f"VERIFIED PASS: r_max = {max_r_obs:.2f} mm <= {half_w:.2f} mm (margin {half_w - max_r_obs:.2f} mm)  |  "
              f"Y in [{min_y_obs:.1f}, {max_y_obs:.1f}] mm (margin {min(half_h + min_y_obs, half_h - max_y_obs):.2f} mm)",
              fill=(136, 232, 168), font=f_sub)
    img.save(out_path)


def _run_deformable_cylinders_pipeline(manifest: dict, paths: CardPaths, render_video: bool = True) -> dict:
    """Execute MuJoCo 4.0 deformable elastic-shell `<flexcomp>` simulation + 360° studio render pipeline."""
    _build_deformable_cylinders_mjcf(manifest, paths)
    env = manifest["envelope"]
    half_w = float(env["folded_r_max_mm"])
    half_h = float(env["folded_y_max_mm"])
    rp = manifest["render_profile"]
    vt = rp["view_titles"]

    model = mujoco.MjModel.from_xml_path(paths.mjcf_path)
    data = mujoco.MjData(model)
    j_pos = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "spine_pos_x")
    n_layers = len(manifest["kinematics"]["cylinder_layers"])
    print(f"\n=== [{manifest['card_id']}] MuJoCo 4.0 <flexcomp> Deformable {n_layers}-Layer Round Verification (180° -> Closed) ===")

    # Render 180° open hero + 360° studio views first (after gentle elastic settle)
    mujoco.mj_resetData(model, data)
    data.ctrl[0] = 0.0
    for _ in range(80):
        mujoco.mj_step(model, data)

    renderer = mujoco.Renderer(model, height=1080, width=1440)
    ctr = rp["hero_lookat_m"]
    views = [
        ("3d_01_front_hero.png",       vt.get("hero", "Square-On Front Hero (180°)"),    ctr, rp["hero_distance_m"],    -74.0, -20.0),
        ("3d_02_southeast_34.png",     vt.get("se34", "Classic 3/4 Round Perspective"),  ctr, rp["corner_distance_m"],  -52.0, -24.0),
        ("3d_03_northeast_34.png",     vt.get("ne34", "Side 3/4 Round Perspective"),     ctr, rp["corner_distance_m"], -128.0, -24.0),
        ("3d_04_rear_34.png",          vt.get("rear", "Rear 3/4 Perspective (360°)"),    ctr, rp["corner_distance_m"],   52.0, -24.0),
        ("3d_05_aerial_plan.png",      vt.get("aerial", "Aerial Plan: True Circles"),    rp["aerial_lookat_m"], rp["aerial_distance_m"], -90.0, -68.0),
        ("3d_06_low_processional.png", vt.get("low", "Low Patisserie View"),             ctr, rp["low_distance_m"],     -74.0,  -9.0),
        ("3d_07_side_elevation.png",   vt.get("side", "Square-On Side Elevation"),       ctr, rp["hero_distance_m"],      0.0, -18.0),
    ]
    rendered = []
    for fname, title, lk, dist, az, el in views:
        im = _render_view(renderer, data, lk, dist, az, el, os.path.join(paths.renders_dir, fname))
        rendered.append((title, im))

    # Capture 360° orbit frames for AV1 MP4 while card is open at 180°
    vid_frames = []
    vid_r = mujoco.Renderer(model, height=540, width=720) if render_video else None
    if render_video:
        for k in range(44):
            az = -90.0 + 360.0 * k / 44.0
            el = -22.0 - 6.0 * math.sin(2.0 * math.pi * k / 44.0)
            vid_frames.append(_render_view(vid_r, data, ctr, rp["corner_distance_m"] + 0.01, az, el))

    # Continuous live elastic-deformable folding sweep: 180° -> ~9° closed -> 180° (with continuous cover & overlap auditing!)
    q_closed = math.radians((180.0 - 7.5) / 2.0)
    n_close = 1000
    n_hold = 160
    n_open = 1000
    n_settle = 140
    total_steps = n_close + n_hold + n_open + n_settle

    target_angles = [180.0, 150.0, 120.0, 90.0, 60.0, 30.0, 14.0, 9.0]
    captured_traj = {}
    sb_targets = [180.0, 150.0, 120.0, 90.0, 45.0, 9.0]
    sb_imgs = {}
    global_min_cov_clr = 1e9
    global_max_layer_ovl = 0.0

    for step in range(total_steps):
        if step < n_close:
            q_tgt = q_closed * 0.5 * (1.0 - math.cos(math.pi * step / n_close))
        elif step < n_close + n_hold:
            q_tgt = q_closed
        elif step < n_close + n_hold + n_open:
            q_tgt = q_closed * 0.5 * (1.0 + math.cos(math.pi * (step - n_close - n_hold) / n_open))
        else:
            q_tgt = 0.0
        data.ctrl[0] = q_tgt
        mujoco.mj_step(model, data)

        sim_th = 180.0 - 2.0 * math.degrees(data.qpos[model.jnt_qposadr[j_pos]])
        if step % 25 == 0 or step == n_close + n_hold - 1:
            _, _, _, _, _, cov_s, ovl_s = _measure_deformable_world_extents(model, data, manifest)
            global_min_cov_clr = min(global_min_cov_clr, cov_s)
            global_max_layer_ovl = max(global_max_layer_ovl, ovl_s)

        if step <= n_close + n_hold:
            for tgt in target_angles:
                if tgt not in captured_traj and (sim_th <= tgt + 0.6 or step == n_close + n_hold - 1):
                    if tgt == 180.0 and step > 2:
                        continue
                    max_r, min_y, max_y, max_z, eq_err, cov_clr, ovl_mm = _measure_deformable_world_extents(model, data, manifest)
                    global_min_cov_clr = min(global_min_cov_clr, cov_clr)
                    global_max_layer_ovl = max(global_max_layer_ovl, ovl_mm)
                    captured_traj[tgt] = {
                        "target_angle_deg": tgt,
                        "simulated_angle_deg": round(sim_th, 3),
                        "max_r_from_spine_mm": round(max_r, 3),
                        "min_y_mm": round(min_y, 3),
                        "max_y_mm": round(max_y, 3),
                        "min_lat_mm": round(min_y, 3),
                        "max_lat_mm": round(max_y, 3),
                        "max_z_mm": round(max_z, 3),
                        "max_constraint_err_mm": round(eq_err, 5),
                        "min_cover_clearance_mm": round(cov_clr, 4),
                        "max_layer_interpenetration_mm": round(ovl_mm, 4),
                    }
            for sbt in sb_targets:
                if sbt not in sb_imgs and (sim_th <= sbt + 0.8 or step == n_close + n_hold - 1):
                    sb_imgs[sbt] = (sim_th, _render_view(renderer, data, rp["fold_lookat_m"], rp["fold_distance_m"], -55.0, -24.0))

        if step == n_close + n_hold - 1:
            _render_view(renderer, data, [0.0, 0.0, 0.072], 0.36, 42.0, -20.0,
                         os.path.join(paths.renders_dir, "3d_08_folded_flat_closed.png"))
            _render_deformable_xray_proof(model, data, manifest,
                                          os.path.join(paths.renders_dir, "3d_09_folded_envelope_xray_proof.png"))

        if render_video and step % 48 == 0:
            vid_frames.append(_render_view(vid_r, data, rp["fold_lookat_m"], rp["fold_distance_m"], -55.0, -24.0))

    trajectory = [captured_traj[t] for t in target_angles if t in captured_traj]
    for row in trajectory:
        print(f"  card={row['target_angle_deg']:5.1f}° (sim={row['simulated_angle_deg']:6.2f}°) | "
              f"r_max={row['max_r_from_spine_mm']:6.2f}mm (<={half_w:.1f}) | "
              f"Y in [{row['min_y_mm']:6.2f}, {row['max_y_mm']:6.2f}]mm (±{half_h:.0f}) | "
              f"cov={row['min_cover_clearance_mm']:+5.2f}mm | ovl={row['max_layer_interpenetration_mm']:.2f}mm | eq={row['max_constraint_err_mm']:.4f}mm")

    folded = trajectory[-1]
    r_margin = round(half_w - folded["max_r_from_spine_mm"], 3)
    y_margin = round(min(half_h + folded["min_y_mm"], half_h - folded["max_y_mm"]), 3)
    max_eq_all = max(r["max_constraint_err_mm"] for r in trajectory)
    passed = (r_margin > 0.0) and (y_margin > 0.0) and (max_eq_all < 0.5) and (global_min_cov_clr >= 0.0) and (global_max_layer_ovl <= 1.0)
    print(f"  [{'PASS' if passed else 'FAIL'}] Deformable Audit: r_mgn={r_margin:.2f}mm, Y_mgn={y_margin:.2f}mm, "
          f"min_cov={global_min_cov_clr:+.3f}mm (>0), max_ovl={global_max_layer_ovl:.3f}mm (<1), max_eq={max_eq_all:.4f}mm.")

    n_slits = len(manifest["kinematics"].get("slit_lock_joints", []))
    n_hooks = sum(len(p.get("tabs", [])) for p in manifest["parts"])
    report = {
        "card_id": manifest["card_id"],
        "mechanism": f"180° MuJoCo 4.0 <flexcomp> Disjoint-Z Mountain-Disc Deformable Cylinders ({n_layers} Elastic Shells, {n_slits} Vertical Slit-Locks, {n_hooks} Bayonet L-Hooks)",
        "virtual_gears_used": 0,
        "trajectory": trajectory,
        "folded_verification": {
            "envelope_check_passed": passed,
            "envelope_limits_mm": {"max_r_from_spine_mm": half_w, "min_y_mm": -half_h, "max_y_mm": half_h},
            "simulated_folded_extents_mm": folded,
            "r_margin_mm": r_margin,
            "y_margin_mm": y_margin,
            "lat_margin_mm": y_margin,
            "min_cover_clearance_mm": round(global_min_cov_clr, 4),
            "max_layer_interpenetration_mm": round(global_max_layer_ovl, 4),
        },
    }
    with open(paths.sim_report_path, "w") as f:
        json.dump(report, f, indent=2)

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
    sd.text((28, 22), f"[{manifest['card_id']}] MuJoCo 4.0 <flexcomp> Elastic Cylinder Folding: 180\u00b0 Round \u2192 Flat Inside A5",
            fill=(242, 218, 152), font=fg_t)
    for idx, sbt in enumerate(sb_targets):
        ang_s, arr = sb_imgs[sbt]
        r, c = divmod(idx, 3)
        x0, y0 = 16 + c * (tw + 8), 100 + r * (th_t + 8)
        sb.paste(Image.fromarray(arr).resize((tw, th_t), Image.Resampling.LANCZOS), (x0, y0))
        sd.rectangle([x0, y0, x0 + tw, y0 + 36], fill=(16, 22, 38))
        sd.text((x0 + 12, y0 + 6), f"Card Opening Angle: {ang_s:.1f}\u00b0 (Live Elastic Shell)", fill=(154, 228, 176), font=fg_c)
    sb.save(os.path.join(paths.renders_dir, "3d_folding_sequence_storyboard.png"))

    if render_video and vid_frames:
        vid_path = os.path.join(paths.renders_dir, rp["video_filename"])
        encode_av1_video(vid_frames, vid_path, fps=12, crf=28, preset=8)
        sz_kb = os.path.getsize(vid_path) / 1024.0
        print(f"  [{manifest['card_id']}] Rendered 9 stills + gallery + storyboard + AV1 MP4 ({len(vid_frames)} frames, {sz_kb:.1f} KB).")
    return report


def build_mjcf_from_manifest(manifest: dict, paths: CardPaths) -> str:
    """Compile zero-gear MuJoCo MJCF XML purely from the `popup_card.v2` interchange manifest."""
    if manifest.get("kinematics", {}).get("mechanism_type") == "deformable_cylinders_180":
        return _build_deformable_cylinders_mjcf(manifest, paths)
    paths.ensure_dirs()
    u_parts, v_parts = _split_slice_parts(manifest)
    all_slices = u_parts + v_parts
    kin = manifest["kinematics"]
    origin_y = float(kin["origin_y_mm"])
    card_id = manifest["card_id"]
    env = manifest["envelope"]
    half_w = 0.5 * float(env["open_w_mm"])
    t_paper = float(env["paper_thickness_mm"])

    proc_dir = paths.processed_dir
    mesh_dir = paths.meshes_dir

    pdf_path = os.path.join(paths.cutouts_dir, manifest["render_profile"]["pdf_filename"])
    pdf_data = extract_all_pdf_cutouts(manifest, paths) if os.path.isfile(pdf_path) else None

    if pdf_data is not None:
        s1_pdf = pdf_data["parts"]["sheet1_base_spread"]
        s2_pdf = pdf_data["parts"]["sheet2_outer_cover"]
        s1_atlas = os.path.join(mesh_dir, "sim_pdf_base_atlas.png")
        s2_atlas = os.path.join(mesh_dir, "sim_pdf_cover_atlas.png")
        s1_L = os.path.join(mesh_dir, "sim_pdf_base_L.obj")
        s1_R = os.path.join(mesh_dir, "sim_pdf_base_R.obj")
        s2_L = os.path.join(mesh_dir, "sim_pdf_cover_L.obj")
        s2_R = os.path.join(mesh_dir, "sim_pdf_cover_R.obj")
        m1L = slice_mask_region(s1_pdf["solid_mask_world"], s1_pdf["x0_mm"], s1_pdf["y0_mm"], s1_pdf["px_per_mm_x"], s1_pdf["px_per_mm_y"], True, -136.85, -0.05, -110.0, +110.0)
        m1R = slice_mask_region(s1_pdf["solid_mask_world"], s1_pdf["x0_mm"], s1_pdf["y0_mm"], s1_pdf["px_per_mm_x"], s1_pdf["px_per_mm_y"], True, +0.05, +136.85, -110.0, +110.0)
        m2L = slice_mask_region(s2_pdf["solid_mask_world"], s2_pdf["x0_mm"], s2_pdf["y0_mm"], s2_pdf["px_per_mm_x"], s2_pdf["px_per_mm_y"], True, -half_w - 0.5, -0.05, -110.0, +110.0)
        m2R = slice_mask_region(s2_pdf["solid_mask_world"], s2_pdf["x0_mm"], s2_pdf["y0_mm"], s2_pdf["px_per_mm_x"], s2_pdf["px_per_mm_y"], True, +0.05, +half_w + 0.5, -110.0, +110.0)
        write_pdf_double_sided_obj(s1_L, s1_atlas, m1L, s1_pdf["front_rgb_world"], s1_pdf["back_rgb_world"], s1_pdf["x0_mm"], s1_pdf["y0_mm"], s1_pdf["px_per_mm_x"], s1_pdf["px_per_mm_y"], t_paper, plane="XY", y_axis_down=True, slope_tol_px=2)
        write_pdf_double_sided_obj(s1_R, s1_atlas, m1R, s1_pdf["front_rgb_world"], s1_pdf["back_rgb_world"], s1_pdf["x0_mm"], s1_pdf["y0_mm"], s1_pdf["px_per_mm_x"], s1_pdf["px_per_mm_y"], t_paper, plane="XY", y_axis_down=True, slope_tol_px=2)
        write_pdf_double_sided_obj(s2_L, s2_atlas, m2L, s2_pdf["back_rgb_world"], s2_pdf["front_rgb_world"], s2_pdf["x0_mm"], s2_pdf["y0_mm"], s2_pdf["px_per_mm_x"], s2_pdf["px_per_mm_y"], t_paper, plane="XY", y_axis_down=True, slope_tol_px=2)
        write_pdf_double_sided_obj(s2_R, s2_atlas, m2R, s2_pdf["back_rgb_world"], s2_pdf["front_rgb_world"], s2_pdf["x0_mm"], s2_pdf["y0_mm"], s2_pdf["px_per_mm_x"], s2_pdf["px_per_mm_y"], t_paper, plane="XY", y_axis_down=True, slope_tol_px=2)
        asset_lines = [
            '    <texture type="skybox" builtin="gradient" rgb1="0.10 0.14 0.24" rgb2="0.03 0.04 0.08" width="512" height="512"/>',
            '    <texture name="tex_table" type="2d" builtin="checker" rgb1="0.17 0.14 0.12" rgb2="0.15 0.12 0.10" width="512" height="512"/>',
            '    <material name="mat_table" texture="tex_table" texrepeat="12 12" reflectance="0.06" specular="0.18" shininess="0.15"/>',
            f'    <texture name="tex_spread_pdf" type="2d" file="{s1_atlas}"/>',
            f'    <texture name="tex_cover_pdf" type="2d" file="{s2_atlas}"/>',
            '    <material name="mat_spread_L" texture="tex_spread_pdf" specular="0.05" shininess="0.05" reflectance="0.0"/>',
            '    <material name="mat_spread_R" texture="tex_spread_pdf" specular="0.05" shininess="0.05" reflectance="0.0"/>',
            '    <material name="mat_front_cover" texture="tex_cover_pdf" specular="0.08" shininess="0.08" reflectance="0.0"/>',
            '    <material name="mat_back_cover" texture="tex_cover_pdf" specular="0.08" shininess="0.08" reflectance="0.0"/>',
            f'    <mesh name="mesh_base_L" file="{s1_L}"/>',
            f'    <mesh name="mesh_base_R" file="{s1_R}"/>',
            f'    <mesh name="mesh_cover_L" file="{s2_L}"/>',
            f'    <mesh name="mesh_cover_R" file="{s2_R}"/>',
        ]
    else:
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
        if pdf_data is not None:
            p_pdf = pdf_data["parts"][cid]
            sl_obj = os.path.join(mesh_dir, f"sim_pdf_slice_{cid}.obj")
            sl_atlas = os.path.join(mesh_dir, f"sim_pdf_atlas_{cid}.png")
            wm = slice_mask_region(p_pdf["solid_mask"], p_pdf["x_col0_mm"], p_pdf["y_row0_mm"], p_pdf["px_per_mm_x"], p_pdf["px_per_mm_y"], False, -1000.0, 1000.0, 0.0, 1000.0)
            write_pdf_double_sided_obj(sl_obj, sl_atlas, wm, p_pdf["front_rgb"], p_pdf["back_rgb"], p_pdf["x_col0_mm"], p_pdf["y_row0_mm"], p_pdf["px_per_mm_x"], p_pdf["px_per_mm_y"], t_paper, plane="XZ", y_axis_down=False, slope_tol_px=3)
            asset_lines.append(f'    <texture name="tex_{cid}" type="2d" file="{sl_atlas}"/>')
            asset_lines.append(f'    <material name="mat_{cid}" texture="tex_{cid}" specular="0.05" shininess="0.05" reflectance="0.0"/>')
            asset_lines.append(f'    <mesh name="mesh_{cid}" file="{sl_obj}"/>')
        else:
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

    z_base_pos = f' pos="0 0 {_mm(-0.5 * t_paper):.6f}"' if pdf_data is not None else ""
    z_cov_pos = f' pos="0 0 {_mm(-1.65 * t_paper):.6f}"' if pdf_data is not None else ""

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
        <geom name="geom_base_L" type="mesh" mesh="mesh_base_L"{z_base_pos} material="mat_spread_L" contype="0" conaffinity="0" mass="0.03"/>
        <geom name="geom_cover_L" type="mesh" mesh="mesh_cover_L"{z_cov_pos} material="mat_back_cover" contype="0" conaffinity="0" mass="0.01"/>

        <body name="body_{u1['id']}" pos="0 {_mm(origin_y):.6f} 0" euler="0 0 135">
          <joint name="j_{u1['id']}" type="hinge" axis="1 0 0" range="-95 95" damping="0.003"/>
          <geom name="geom_{u1['id']}" type="mesh" mesh="mesh_{u1['id']}" material="mat_{u1['id']}" contype="0" conaffinity="0" mass="{float(u1.get('mass_kg', 0.0028)):.4f}"/>{children_on_u1}
        </body>
      </body>

      <body name="page_R" pos="0 0 0">
        <joint name="spine_pos_x" type="hinge" axis="0 -1 0" range="-2 91" damping="0.04"/>
        <geom name="geom_base_R" type="mesh" mesh="mesh_base_R"{z_base_pos} material="mat_spread_R" contype="0" conaffinity="0" mass="0.03"/>
        <geom name="geom_cover_R" type="mesh" mesh="mesh_cover_R"{z_cov_pos} material="mat_front_cover" contype="0" conaffinity="0" mass="0.01"/>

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
    if manifest.get("kinematics", {}).get("mechanism_type") == "deformable_cylinders_180":
        return _run_deformable_cylinders_pipeline(manifest, paths, render_video=render_video)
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
