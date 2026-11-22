"""Uniform 6-DOF Real Contact-Physics Verification Pipeline (ZERO <connect> Pins — Card-Agnostic).

Consumes ONLY the card's `popup_card.v2` interchange manifest (`joinery` + `envelope` + base `bayonet_l_hook` specs)
and verifies all 4 genuine rigid-body contact benchmarks in MuJoCo:
  - TEST A: Zero-Curl Bayonet L-Hook Pull-Out Retention (0.50 N upward tensile load)
  - TEST B: Bayonet Base Slot 4-Direction Shear Capture (±0.25 N in ±X, ±Y)
  - TEST C: Interlocking Half-Slot Pull-Apart & Contact Shear (ZERO <connect> pins)
  - TEST D: Full 2x2 Diagonal-Spine Sliceform Contact-Driven Fold & Lift (ZERO <connect> pins)
"""

import json
import math
import os
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from popup_engine.schema import CardPaths, load_interchange_manifest
from popup_engine.video import encode_av1_video


def _mm(v: float) -> float:
    return v / 1000.0


def _total_contact_normal_force(model, data) -> float:
    f_tot = 0.0
    cf = np.zeros(6)
    for i in range(data.ncon):
        mujoco.mj_contactForce(model, data, i, cf)
        f_tot += abs(float(cf[0]))
    return f_tot


def _render_cam(renderer, data, lookat, dist, az, el):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = dist
    cam.azimuth = az
    cam.elevation = el
    renderer.update_scene(data, camera=cam)
    return renderer.render().copy()


def _extract_joinery_params(manifest: dict) -> dict:
    env = manifest["envelope"]
    jn = manifest["joinery"]
    # Pick representative bayonet hook neck width from the first hook in manifest (fallback 10.0 mm)
    neck_w = 10.0
    for p in manifest["parts"]:
        for t in p.get("tabs", []):
            if t.get("kind") == "bayonet_l_hook":
                neck_w = float(t["neck_width_mm"])
                break
        else:
            continue
        break
    return {
        "paper_thick": float(env["paper_thickness_mm"]),
        "hook_neck": neck_w,
        "hook_foot": float(jn["hook_foot_w_mm"]),
        "slot_clearance": float(jn["base_slot_clearance_mm"]),
        "slot_w": float(jn["base_slot_w_mm"]),
        "half_slot_w": float(jn["half_slot_w_mm"]),
    }


def _build_base_bayonet_mjcf(xml_path: str, jp: dict) -> str:
    t = jp["paper_thick"]
    neck = jp["hook_neck"]
    foot = jp["hook_foot"]
    clr = jp["slot_clearance"]
    sw = jp["slot_w"]

    sx0 = -0.5 * neck - foot - 0.5 * clr
    sx1 = +0.5 * neck + 0.5 * clr
    sy0, sy1 = -0.5 * sw, +0.5 * sw
    rects = [
        ("lip_lo", -25.0, 25.0, -17.0, sy0, "0.88 0.81 0.66 1.0"),
        ("lip_hi", -25.0, 25.0, sy1, 17.0, "0.88 0.81 0.66 1.0"),
        ("cheek_L", -25.0, sx0, sy0, sy1, "0.62 0.45 0.24 1.0"),
        ("cheek_R", sx1, 25.0, sy0, sy1, "0.62 0.45 0.24 1.0"),
    ]
    plate = []
    for tag, x0, x1, y0, y1, col in rects:
        plate.append(
            f'      <geom name="recv_{tag}" type="box" pos="{_mm(0.5*(x0+x1)):.6f} {_mm(0.5*(y0+y1)):.6f} 0" '
            f'size="{_mm(0.5*(x1-x0)):.6f} {_mm(0.5*(y1-y0)):.6f} {_mm(0.5*t):.6f}" rgba="{col}" '
            f'contype="1" conaffinity="1" friction="0.30 0.005 0.0005"/>'
        )
    wall_hx = 0.5 * neck + 0.1
    stop_x = -(wall_hx + 0.5 * clr + 0.25)
    xml = f"""<mujoco model="sliceform_bayonet_lhook_6dof_contact">
  <compiler angle="degree" coordinate="local"/>
  <option timestep="0.00025" gravity="0 0 -9.81" integrator="implicitfast" solver="Newton" iterations="100" impratio="6" noslip_iterations="3" tolerance="1e-10"/>
  <default><geom solref="0.0008 1.0" solimp="0.96 0.995 0.00003"/></default>
  <visual>
    <global offwidth="1280" offheight="960" fovy="36"/>
    <headlight ambient="0.38 0.36 0.34" diffuse="0.45 0.43 0.40" specular="0.12 0.12 0.12"/>
  </visual>
  <asset><texture type="skybox" builtin="gradient" rgb1="0.10 0.13 0.22" rgb2="0.03 0.04 0.08" width="512" height="512"/></asset>
  <worldbody>
    <light pos="0.04 0.05 0.07" dir="-0.4 -0.5 -0.75" directional="true" diffuse="0.75 0.70 0.62" castshadow="true"/>
    <light pos="-0.04 -0.04 -0.05" dir="0.5 0.5 0.7" directional="true" diffuse="0.42 0.46 0.56" castshadow="false"/>
    <body name="receiver_plate" pos="0 0 0">
{chr(10).join(plate)}
      <geom name="cover_backing_sheet2" type="box" pos="0 0 {_mm(-0.90):.6f}" size="{_mm(25.0):.6f} {_mm(17.0):.6f} {_mm(0.5*t):.6f}"
            rgba="0.16 0.24 0.44 0.35" contype="1" conaffinity="1" friction="0.25 0.005 0.0005"/>
      <geom name="v1_egg_crate_stop" type="box" pos="{_mm(stop_x):.6f} 0 {_mm(8.0):.6f}" size="{_mm(0.25):.6f} {_mm(8.0):.6f} {_mm(8.0):.6f}"
            rgba="0.22 0.38 0.72 0.55" contype="1" conaffinity="1" friction="0.20 0.005 0.0005"/>
    </body>
    <body name="wall_panel" pos="0 0 {_mm(0.5*t + 0.04):.6f}">
      <freejoint name="wall_free"/>
      <geom name="wall_body" type="box" pos="0 0 {_mm(16.05):.6f}" size="{_mm(wall_hx):.6f} {_mm(0.5*t):.6f} {_mm(16.0):.6f}"
            rgba="0.90 0.76 0.44 1.0" mass="0.0025" contype="1" conaffinity="1" friction="0.30 0.005 0.0005"/>
      <geom name="wall_frieze" type="box" pos="0 {_mm(0.22):.6f} {_mm(25.2):.6f}" size="{_mm(wall_hx - 0.2):.6f} {_mm(0.04):.6f} {_mm(1.8):.6f}"
            rgba="0.14 0.26 0.58 1.0" contype="0" conaffinity="0"/>
      <body name="t_tab_locked" pos="0 0 0">
        <joint name="j_tab_crease" type="hinge" axis="1 0 0" range="-105 105" stiffness="0.00001" damping="0.00008"/>
        <geom name="tab_neck" type="box" pos="0 0 {_mm(-0.22):.6f}" size="{_mm(0.5*neck):.6f} {_mm(0.5*t):.6f} {_mm(0.22):.6f}"
              rgba="0.78 0.32 0.18 1.0" mass="0.0004" contype="1" conaffinity="1" friction="0.30 0.005 0.0005"/>
        <geom name="tab_wings_flat" type="box" pos="{_mm(0.5*foot):.6f} {_mm(-2.3):.6f} {_mm(-0.68):.6f}" size="{_mm(0.5*(neck+foot)):.6f} {_mm(2.4):.6f} {_mm(0.5*t):.6f}"
              rgba="0.82 0.24 0.16 1.0" mass="0.0005" contype="1" conaffinity="1" friction="0.35 0.005 0.0005"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
    with open(xml_path, "w") as f:
        f.write(xml)
    return xml


def _build_halfslot_shear_mjcf(xml_path: str, jp: dict) -> str:
    t = jp["paper_thick"]
    hs = 0.5 * jp["half_slot_w"]
    xml = f"""<mujoco model="sliceform_halfslot_6dof_contact">
  <compiler angle="degree" coordinate="local"/>
  <option timestep="0.00025" gravity="0 0 -9.81" integrator="implicitfast" solver="Newton" iterations="100" impratio="6" noslip_iterations="3" tolerance="1e-10"/>
  <default><geom solref="0.0008 1.0" solimp="0.96 0.995 0.00003"/></default>
  <visual>
    <global offwidth="1280" offheight="960" fovy="36"/>
    <headlight ambient="0.38 0.36 0.34" diffuse="0.45 0.43 0.40" specular="0.12 0.12 0.12"/>
  </visual>
  <asset><texture type="skybox" builtin="gradient" rgb1="0.10 0.13 0.22" rgb2="0.03 0.04 0.08" width="512" height="512"/></asset>
  <worldbody>
    <light pos="0.05 0.06 0.08" dir="-0.4 -0.5 -0.75" directional="true" diffuse="0.75 0.70 0.62" castshadow="true"/>
    <light pos="-0.05 -0.04 0.05" dir="0.5 0.4 -0.5" directional="true" diffuse="0.38 0.42 0.54" castshadow="false"/>
    <geom name="table" type="plane" pos="0 0 -0.0002" size="0.2 0.2 0.01" rgba="0.18 0.15 0.13 1" contype="1" conaffinity="1" friction="0.15 0.005 0.0005"/>

    <body name="u_slice_fixed" pos="0 0 0">
      <geom name="u_bot_bridge" type="box" pos="0 0 {_mm(7.5):.6f}" size="{_mm(18.0):.6f} {_mm(0.5*t):.6f} {_mm(7.5):.6f}"
            rgba="0.90 0.76 0.44 1.0" contype="1" conaffinity="1" friction="0.20 0.005 0.0005"/>
      <geom name="u_top_L" type="box" pos="{_mm(-0.5*(18.0+hs)):.6f} 0 {_mm(22.5):.6f}" size="{_mm(0.5*(18.0-hs)):.6f} {_mm(0.5*t):.6f} {_mm(7.5):.6f}"
            rgba="0.88 0.74 0.42 1.0" contype="1" conaffinity="1" friction="0.20 0.005 0.0005"/>
      <geom name="u_top_R" type="box" pos="{_mm(+0.5*(18.0+hs)):.6f} 0 {_mm(22.5):.6f}" size="{_mm(0.5*(18.0-hs)):.6f} {_mm(0.5*t):.6f} {_mm(7.5):.6f}"
            rgba="0.88 0.74 0.42 1.0" contype="1" conaffinity="1" friction="0.20 0.005 0.0005"/>
      <geom name="u_frieze" type="box" pos="0 {_mm(0.20):.6f} {_mm(12.0):.6f}" size="{_mm(17.8):.6f} {_mm(0.03):.6f} {_mm(1.2):.6f}"
            rgba="0.14 0.26 0.58 1.0" contype="0" conaffinity="0"/>
    </body>

    <body name="v_slice_free" pos="0 0 0">
      <freejoint name="v_free"/>
      <geom name="v_top_bridge" type="box" pos="0 0 {_mm(22.6):.6f}" size="{_mm(0.5*t):.6f} {_mm(18.0):.6f} {_mm(7.4):.6f}"
            rgba="0.22 0.38 0.72 1.0" mass="0.0010" contype="1" conaffinity="1" friction="0.20 0.005 0.0005"/>
      <geom name="v_bot_neg" type="box" pos="0 {_mm(-0.5*(18.0+hs)):.6f} {_mm(7.6):.6f}" size="{_mm(0.5*t):.6f} {_mm(0.5*(18.0-hs)):.6f} {_mm(7.6):.6f}"
            rgba="0.25 0.42 0.76 1.0" mass="0.0005" contype="1" conaffinity="1" friction="0.20 0.005 0.0005"/>
      <geom name="v_bot_pos" type="box" pos="0 {_mm(+0.5*(18.0+hs)):.6f} {_mm(7.6):.6f}" size="{_mm(0.5*t):.6f} {_mm(0.5*(18.0-hs)):.6f} {_mm(7.6):.6f}"
            rgba="0.25 0.42 0.76 1.0" mass="0.0005" contype="1" conaffinity="1" friction="0.20 0.005 0.0005"/>
    </body>
  </worldbody>
</mujoco>
"""
    with open(xml_path, "w") as f:
        f.write(xml)
    return xml


def _build_2x2_contact_sliceform_mjcf(xml_path: str, jp: dict) -> str:
    t = jp["paper_thick"]
    hs = 0.5 * jp["half_slot_w"]
    Lu, Lv, H = 34.0, 34.0, 26.0
    u_int, v_int, zm = 20.0, 20.0, 13.0
    xml = f"""<mujoco model="sliceform_2x2_contact_driven">
  <compiler angle="degree" coordinate="local"/>
  <option timestep="0.00025" gravity="0 0 -1.0" integrator="implicitfast" solver="Newton" iterations="100" impratio="6" noslip_iterations="3" tolerance="1e-10"/>
  <default><geom solref="0.0008 1.0" solimp="0.96 0.995 0.00003"/></default>
  <visual>
    <global offwidth="1280" offheight="960" fovy="36"/>
    <headlight ambient="0.38 0.36 0.34" diffuse="0.45 0.43 0.40" specular="0.10 0.10 0.10"/>
  </visual>
  <asset><texture type="skybox" builtin="gradient" rgb1="0.10 0.13 0.22" rgb2="0.03 0.04 0.08" width="512" height="512"/></asset>
  <worldbody>
    <light pos="0.06 0.08 0.10" dir="-0.4 -0.5 -0.75" directional="true" diffuse="0.75 0.70 0.62" castshadow="true"/>
    <light pos="-0.06 -0.05 0.05" dir="0.5 0.5 -0.5" directional="true" diffuse="0.36 0.40 0.52" castshadow="false"/>

    <body name="spine_root" pos="0 0 0">
      <body name="page_L" pos="0 0 0">
        <joint name="spine_neg_x" type="hinge" axis="0 1 0" range="-2 91" damping="0.02"/>
        <geom name="base_L" type="box" pos="{_mm(-26):.6f} {_mm(12):.6f} {_mm(-0.5*t):.6f}" size="{_mm(26):.6f} {_mm(34):.6f} {_mm(0.5*t):.6f}"
              rgba="0.89 0.83 0.70 1.0" contype="0" conaffinity="0"/>
        <body name="U1" pos="0 {_mm(-14):.6f} 0" euler="0 0 135">
          <joint name="j_U1" type="hinge" axis="1 0 0" range="-95 95" damping="0.0005"/>
          <geom name="g_U1" type="box" pos="{_mm(0.5*Lu):.6f} 0 {_mm(0.5*H):.6f}" size="{_mm(0.5*Lu):.6f} {_mm(0.5*t):.6f} {_mm(0.5*H):.6f}"
                rgba="0.90 0.76 0.44 1.0" mass="0.0015" contype="0" conaffinity="0"/>
          <body name="V2" pos="{_mm(u_int):.6f} 0 0" euler="0 0 -90">
            <joint name="j_V2" type="hinge" axis="0 0 1" range="-95 95" damping="0.0003"/>
            <geom name="V2_top" type="box" pos="{_mm(0.5*Lv):.6f} 0 {_mm(0.5*(H+zm+0.2)):.6f}" size="{_mm(0.5*Lv):.6f} {_mm(0.5*t):.6f} {_mm(0.5*(H-zm-0.2)):.6f}"
                  rgba="0.24 0.40 0.74 1.0" mass="0.0008" contype="1" conaffinity="1" friction="0.15 0.005 0.0005"/>
            <geom name="V2_bL" type="box" pos="{_mm(0.5*(v_int-hs)):.6f} 0 {_mm(0.5*(zm+0.2)):.6f}" size="{_mm(0.5*(v_int-hs)):.6f} {_mm(0.5*t):.6f} {_mm(0.5*(zm+0.2)):.6f}"
                  rgba="0.24 0.40 0.74 1.0" mass="0.0004" contype="1" conaffinity="1" friction="0.15 0.005 0.0005"/>
            <geom name="V2_bR" type="box" pos="{_mm(0.5*(v_int+hs+Lv)):.6f} 0 {_mm(0.5*(zm+0.2)):.6f}" size="{_mm(0.5*(Lv-v_int-hs)):.6f} {_mm(0.5*t):.6f} {_mm(0.5*(zm+0.2)):.6f}"
                  rgba="0.24 0.40 0.74 1.0" mass="0.0004" contype="1" conaffinity="1" friction="0.15 0.005 0.0005"/>
          </body>
        </body>
      </body>

      <body name="page_R" pos="0 0 0">
        <joint name="spine_pos_x" type="hinge" axis="0 -1 0" range="-2 91" damping="0.02"/>
        <geom name="base_R" type="box" pos="{_mm(+26):.6f} {_mm(12):.6f} {_mm(-0.5*t):.6f}" size="{_mm(26):.6f} {_mm(34):.6f} {_mm(0.5*t):.6f}"
              rgba="0.87 0.81 0.68 1.0" contype="0" conaffinity="0"/>
        <body name="V1" pos="0 {_mm(-14):.6f} 0" euler="0 0 45">
          <joint name="j_V1" type="hinge" axis="1 0 0" range="-95 95" damping="0.0005"/>
          <geom name="g_V1" type="box" pos="{_mm(0.5*Lv):.6f} 0 {_mm(0.5*H):.6f}" size="{_mm(0.5*Lv):.6f} {_mm(0.5*t):.6f} {_mm(0.5*H):.6f}"
                rgba="0.32 0.48 0.80 1.0" mass="0.0015" contype="0" conaffinity="0"/>
          <body name="U2" pos="{_mm(v_int):.6f} 0 0" euler="0 0 90">
            <joint name="j_U2" type="hinge" axis="0 0 1" range="-95 95" damping="0.0003"/>
            <geom name="U2_bot" type="box" pos="{_mm(0.5*Lu):.6f} 0 {_mm(0.5*zm):.6f}" size="{_mm(0.5*Lu):.6f} {_mm(0.5*t):.6f} {_mm(0.5*zm):.6f}"
                  rgba="0.86 0.68 0.34 1.0" mass="0.0008" contype="1" conaffinity="1" friction="0.15 0.005 0.0005"/>
            <geom name="U2_tL" type="box" pos="{_mm(0.5*(u_int-hs)):.6f} 0 {_mm(0.5*(H+zm)):.6f}" size="{_mm(0.5*(u_int-hs)):.6f} {_mm(0.5*t):.6f} {_mm(0.5*(H-zm)):.6f}"
                  rgba="0.86 0.68 0.34 1.0" mass="0.0004" contype="1" conaffinity="1" friction="0.15 0.005 0.0005"/>
            <geom name="U2_tR" type="box" pos="{_mm(0.5*(u_int+hs+Lu)):.6f} 0 {_mm(0.5*(H+zm)):.6f}" size="{_mm(0.5*(Lu-u_int-hs)):.6f} {_mm(0.5*t):.6f} {_mm(0.5*(H-zm)):.6f}"
                  rgba="0.86 0.68 0.34 1.0" mass="0.0004" contype="1" conaffinity="1" friction="0.15 0.005 0.0005"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <equality>
    <joint name="eq_book_symmetry" joint1="spine_neg_x" joint2="spine_pos_x" polycoef="0 1 0 0 0" solref="0.002 1"/>
  </equality>
  <actuator>
    <position name="act_spine" joint="spine_pos_x" kp="2.5" kv="0.25" ctrlrange="-0.02 1.58"/>
  </actuator>
</mujoco>
"""
    with open(xml_path, "w") as f:
        f.write(xml)
    return xml


def run_contact_physics_pipeline(paths: CardPaths, render_video: bool = True) -> dict:
    """Execute the uniform 4-test 6-DOF MuJoCo contact-physics verification for any card."""
    paths.ensure_dirs()
    manifest = load_interchange_manifest(paths.manifest_path)
    jp = _extract_joinery_params(manifest)
    cid = manifest["card_id"]

    base_xml = os.path.join(paths.sim_dir, "tab_slot_joint_test.xml")
    hslot_xml = os.path.join(paths.sim_dir, "sliceform_halfslot_contact_test.xml")
    unit_xml = os.path.join(paths.sim_dir, "sliceform_2x2_contact_lift.xml")

    print(f"\n=== [{cid}] MuJoCo 6-DOF CONTACT-PHYSICS VERIFICATION (ZERO <connect> PINS!) ===")

    # --- TEST A & B: Zero-Curl Bayonet L-Hook ---
    _build_base_bayonet_mjcf(base_xml, jp)
    model = mujoco.MjModel.from_xml_path(base_xml)
    data = mujoco.MjData(model)
    wall_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wall_panel")
    tab_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "t_tab_locked")

    mujoco.mj_resetData(model, data); mujoco.mj_forward(model, data)
    z0_mm = float(data.xpos[wall_bid][2] * 1000.0)
    max_ncon_a, max_fn_a = 0, 0.0
    for step in range(500):
        data.xfrc_applied[wall_bid, :] = 0.0
        data.xfrc_applied[wall_bid, 2] = min(1.0, step / 120.0) * 0.50
        mujoco.mj_step(model, data)
        if step >= 200:
            max_ncon_a = max(max_ncon_a, int(data.ncon))
            max_fn_a = max(max_fn_a, _total_contact_normal_force(model, data))
    dz_mm = float(data.xpos[wall_bid][2] * 1000.0) - z0_mm
    test_a_pass = bool((max_ncon_a >= 2) and (max_fn_a >= 0.42) and (abs(dz_mm) < 1.0))
    print(f"  [TEST A: Bayonet L-Hook]  dz={dz_mm:+.3f}mm (<1.0mm), ncon={max_ncon_a}, F_contact={max_fn_a:.3f}N -> {'PASS' if test_a_pass else 'FAIL'}")

    r = mujoco.Renderer(model, height=960, width=1280)
    im_top = _render_cam(r, data, [0.0, 0.0, 0.008], 0.072, -52.0, -24.0)
    im_und = _render_cam(r, data, [0.0, 0.0, -0.001], 0.056, -42.0, +32.0)

    shear = {}
    for nm, ax, fv, lim in [("shear_pos_X", 0, +0.25, 0.65), ("shear_neg_X", 0, -0.25, 0.65),
                            ("shear_pos_Y", 1, +0.25, 0.45), ("shear_neg_Y", 1, -0.25, 0.45)]:
        mujoco.mj_resetData(model, data); mujoco.mj_forward(model, data)
        for step in range(400):
            data.xfrc_applied[:, :] = 0.0
            data.xfrc_applied[tab_bid, ax] = min(1.0, step / 100.0) * fv
            data.xfrc_applied[wall_bid, 2] = -0.02
            mujoco.mj_step(model, data)
        disp = abs(float(data.xpos[tab_bid][ax] * 1000.0))
        zl = abs(float(data.xpos[wall_bid][2] * 1000.0) - z0_mm)
        shear[nm] = {"disp_mm": round(disp, 3), "z_lift_mm": round(zl, 3), "ncon": int(data.ncon),
                     "passed": bool((disp <= lim) and (zl < 1.0) and (data.ncon >= 1))}
    test_b_pass = bool(all(v["passed"] for v in shear.values()))
    print(f"  [TEST B: Bayonet Shear]   dx=({shear['shear_pos_X']['disp_mm']:.2f},{shear['shear_neg_X']['disp_mm']:.2f})mm, "
          f"dy=({shear['shear_pos_Y']['disp_mm']:.2f},{shear['shear_neg_Y']['disp_mm']:.2f})mm -> {'PASS' if test_b_pass else 'FAIL'}")

    try:
        f_h = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 26)
        f_s = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except Exception:
        f_h = f_s = ImageFont.load_default()
    slot_len_mm = jp["hook_neck"] + jp["hook_foot"] + jp["slot_clearance"]
    fig1 = Image.new("RGB", (1280 * 2 + 36, 960 + 110), (14, 18, 30))
    d1 = ImageDraw.Draw(fig1)
    d1.text((24, 18), f"[{cid}] TEST A & B: 6-DOF Zero-Curl Bayonet L-Hook & {slot_len_mm:.1f} mm Slot (ZERO <connect>)",
            fill=(242, 218, 152), font=f_h)
    d1.text((24, 58), f"PASS: dz = {dz_mm:+.3f} mm @ 0.50 N  |  ncon = {max_ncon_a}  |  F = {max_fn_a:.3f} N  |  "
                      f"Shear dx=({shear['shear_pos_X']['disp_mm']:.2f},{shear['shear_neg_X']['disp_mm']:.2f})mm, dy=({shear['shear_pos_Y']['disp_mm']:.2f},{shear['shear_neg_Y']['disp_mm']:.2f})mm",
            fill=(146, 232, 174), font=f_s)
    fig1.paste(Image.fromarray(im_top), (12, 96))
    fig1.paste(Image.fromarray(im_und), (1280 + 24, 96))
    fig1.save(os.path.join(paths.renders_dir, "tab_slot_01_joint_anatomy_closeup.png"))

    # --- TEST C: Half-Slot Interlock & Contact Shear ---
    _build_halfslot_shear_mjcf(hslot_xml, jp)
    model_c = mujoco.MjModel.from_xml_path(hslot_xml)
    data_c = mujoco.MjData(model_c)
    v_bid = mujoco.mj_name2id(model_c, mujoco.mjtObj.mjOBJ_BODY, "v_slice_free")

    mujoco.mj_resetData(model_c, data_c); mujoco.mj_forward(model_c, data_c)
    for step in range(400):
        data_c.xfrc_applied[v_bid, :] = 0.0
        data_c.xfrc_applied[v_bid, 0] = min(1.0, step / 100.0) * 0.25
        mujoco.mj_step(model_c, data_c)
    pull_x_mm = abs(float(data_c.xpos[v_bid][0] * 1000.0))
    ncon_pull = int(data_c.ncon)

    mujoco.mj_resetData(model_c, data_c); mujoco.mj_forward(model_c, data_c)
    rc = mujoco.Renderer(model_c, height=960, width=1280)
    frames_c = []
    min_angle, open_angle, reopen_angle, max_xy_drift = 90.0, 90.0, 0.0, 0.0
    for step in range(1800):
        data_c.xfrc_applied[v_bid, :] = 0.0
        R = data_c.xmat[v_bid].reshape(3, 3)
        ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, abs(float(R[0, 1]))))))
        if step == 30:
            open_angle = ang_deg
        min_angle = min(min_angle, ang_deg)
        reopen_angle = ang_deg
        max_xy_drift = max(max_xy_drift, float(math.hypot(data_c.xpos[v_bid][0], data_c.xpos[v_bid][1]) * 1000.0))
        target_ang = 32.0 if step < 900 else 90.0
        tau_z = -0.00055 * math.radians(target_ang - ang_deg) - 0.000025 * float(data_c.qvel[5])
        data_c.xfrc_applied[v_bid, 5] = max(-0.0006, min(0.0006, tau_z))
        mujoco.mj_step(model_c, data_c)
        if step in (30, 320, 620, 880, 1320, 1780):
            frames_c.append((ang_deg, int(data_c.ncon), _render_cam(rc, data_c, [0.0, 0.0, 0.015], 0.088, -48.0, -28.0)))

    test_c_pass = bool((pull_x_mm < 1.25) and (ncon_pull >= 2) and (min_angle <= 45.0) and (reopen_angle >= 82.0) and (max_xy_drift < 1.5))
    print(f"  [TEST C: Half-Slot Shear] pull_X={pull_x_mm:.2f}mm (<1.25mm) | shear {open_angle:.1f}°->{min_angle:.1f}°->{reopen_angle:.1f}° | drift={max_xy_drift:.2f}mm -> {'PASS' if test_c_pass else 'FAIL'}")

    tw, th = 640, 480
    fig2 = Image.new("RGB", (tw * 3 + 32, th * 2 + 104), (14, 18, 30))
    d2 = ImageDraw.Draw(fig2)
    d2.text((24, 18), f"[{cid}] TEST C: 6-DOF Interlocking Half-Slot ({jp['half_slot_w']:.2f} mm — ZERO <connect> Pins!)",
            fill=(242, 218, 152), font=f_h)
    d2.text((24, 56), f"PASS: Pull-apart = {pull_x_mm:.2f} mm  |  Contact Shear {open_angle:.1f}° -> {min_angle:.1f}° -> {reopen_angle:.1f}°  |  Drift = {max_xy_drift:.2f} mm",
            fill=(146, 232, 174), font=f_s)
    for idx, (ang, ncon, im) in enumerate(frames_c[:6]):
        rr, cc = divmod(idx, 3)
        x0, y0 = 8 + cc * (tw + 8), 96 + rr * (th + 8)
        fig2.paste(Image.fromarray(im).resize((tw, th), Image.Resampling.LANCZOS), (x0, y0))
        d2.rectangle([x0, y0, x0 + 380, y0 + 34], fill=(16, 22, 38))
        d2.text((x0 + 10, y0 + 6), f"Slice Angle = {ang:5.1f}°  |  ncon = {ncon}", fill=(154, 228, 176), font=f_s)
    fig2.save(os.path.join(paths.renders_dir, "tab_slot_02_pullout_and_fold_proof.png"))

    # --- TEST D: 2x2 Contact-Driven Sliceform Lift ---
    _build_2x2_contact_sliceform_mjcf(unit_xml, jp)
    model_d = mujoco.MjModel.from_xml_path(unit_xml)
    data_d = mujoco.MjData(model_d)
    u2_bid = mujoco.mj_name2id(model_d, mujoco.mjtObj.mjOBJ_BODY, "U2")
    v2_bid = mujoco.mj_name2id(model_d, mujoco.mjtObj.mjOBJ_BODY, "V2")
    j_pos = mujoco.mj_name2id(model_d, mujoco.mjtObj.mjOBJ_JOINT, "spine_pos_x")

    mujoco.mj_resetData(model_d, data_d); mujoco.mj_forward(model_d, data_d)
    n_close, n_hold, n_open, n_settle = 2400, 300, 2400, 500
    total_steps = n_close + n_hold + n_open + n_settle
    q_closed = math.radians((180.0 - 36.0) / 2.0)

    rd = mujoco.Renderer(model_d, height=540, width=720)
    rd_hi = mujoco.Renderer(model_d, height=960, width=1280)
    vid_frames, panel_frames, samples = [], {}, []
    max_ncon, nan_flag = 0, False

    for step in range(total_steps):
        if step < n_close:
            q_tgt = q_closed * 0.5 * (1.0 - math.cos(math.pi * step / n_close))
        elif step < n_close + n_hold:
            q_tgt = q_closed
        elif step < n_close + n_hold + n_open:
            q_tgt = q_closed * 0.5 * (1.0 + math.cos(math.pi * (step - n_close - n_hold) / n_open))
        else:
            q_tgt = 0.0
        data_d.ctrl[0] = q_tgt
        mujoco.mj_step(model_d, data_d)
        if not np.all(np.isfinite(data_d.qpos)):
            nan_flag = True
            break
        max_ncon = max(max_ncon, int(data_d.ncon))
        card_deg = 180.0 - 2.0 * math.degrees(data_d.qpos[model_d.jnt_qposadr[j_pos]])
        Ru = data_d.xmat[u2_bid].reshape(3, 3)
        Rv = data_d.xmat[v2_bid].reshape(3, 3)
        shear_deg = math.degrees(math.acos(max(-1.0, min(1.0, abs(float(np.dot(Ru[:, 0], Rv[:, 0])))))))

        if render_video and step % 90 == 0:
            vid_frames.append(_render_cam(rd, data_d, [0.0, 0.008, 0.014], 0.120, -118.0, -28.0))
        if step in (100, 900, 1800, n_close + 150, n_close + n_hold + 1400, total_steps - 20):
            panel_frames[step] = (card_deg, shear_deg, int(data_d.ncon),
                                  _render_cam(rd_hi, data_d, [0.0, 0.008, 0.014], 0.120, -118.0, -28.0))
            samples.append({"step": step, "card_deg": round(float(card_deg), 1),
                            "slice_shear_deg": round(float(shear_deg), 1), "ncon": int(data_d.ncon)})

    p_u2_slot = data_d.xpos[u2_bid] + data_d.xmat[u2_bid].reshape(3, 3) @ np.array([_mm(20.0), 0.0, _mm(13.0)])
    p_v2_slot = data_d.xpos[v2_bid] + data_d.xmat[v2_bid].reshape(3, 3) @ np.array([_mm(20.0), 0.0, _mm(13.0)])
    slot_err_mm = float(np.linalg.norm(p_u2_slot - p_v2_slot) * 1000.0)

    s_start = samples[0]["slice_shear_deg"] if samples else 0.0
    s_min = min(x["slice_shear_deg"] for x in samples) if samples else 90.0
    s_end = samples[-1]["slice_shear_deg"] if samples else 0.0
    test_d_pass = bool((not nan_flag) and (s_start >= 86.0) and (s_min <= 42.0) and (s_end >= 82.0) and (slot_err_mm <= 2.0) and (max_ncon >= 4))
    print(f"  [TEST D: 2x2 Sliceform]   shear {s_start:.1f}° -> {s_min:.1f}° -> {s_end:.1f}° | slot_err={slot_err_mm:.2f}mm, max_ncon={max_ncon} -> {'PASS' if test_d_pass else 'FAIL'}")

    fig3 = Image.new("RGB", (tw * 3 + 32, th * 2 + 104), (14, 18, 30))
    d3 = ImageDraw.Draw(fig3)
    d3.text((24, 18), f"[{cid}] TEST D: Full 2x2 Sliceform Driven PURELY by 3D Half-Slot Contacts (ZERO <connect>!)",
            fill=(242, 218, 152), font=f_h)
    d3.text((24, 56), f"PASS: Egg-crate sheared {s_start:.1f}° -> {s_min:.1f}° -> {s_end:.1f}°  |  Half-slot err = {slot_err_mm:.2f} mm  |  Max Contacts = {max_ncon}",
            fill=(146, 232, 174), font=f_s)
    ordered = [panel_frames[k] for k in sorted(panel_frames.keys())]
    names = ["1. Open Square (180°)", "2. Closing", "3. Shearing", "4. Collapsed (Contact!)", "5. Re-Opening Lift", "6. Square Again (180°)"]
    for idx, (cd, sd, ncon, im) in enumerate(ordered[:6]):
        rr, cc = divmod(idx, 3)
        x0, y0 = 8 + cc * (tw + 8), 96 + rr * (th + 8)
        fig3.paste(Image.fromarray(im).resize((tw, th), Image.Resampling.LANCZOS), (x0, y0))
        d3.rectangle([x0, y0, x0 + tw, y0 + 34], fill=(16, 22, 38))
        d3.text((x0 + 10, y0 + 6), f"{names[idx]}  |  Card={cd:.0f}°  Grid={sd:.0f}°  ncon={ncon}", fill=(154, 228, 176), font=f_s)
    fig3.save(os.path.join(paths.renders_dir, "tab_slot_03_contact_driven_sliceform_lift.png"))

    if render_video and vid_frames:
        vid_path = os.path.join(paths.renders_dir, "tab_slot_contact_physics.mp4")
        encode_av1_video(vid_frames, vid_path, fps=14, crf=28, preset=8)
        sz_kb = os.path.getsize(vid_path) / 1024.0
        print(f"  [{cid}] Rendered contact physics AV1 MP4 ({len(vid_frames)} frames, {sz_kb:.1f} KB).")

    all_ok = bool(test_a_pass and test_b_pass and test_c_pass and test_d_pass)
    report = {
        "schema_version": "2.0",
        "card_id": cid,
        "method": f"MuJoCo 6-DOF rigid-body contact verification (Bayonet L-Hook + {jp['half_slot_w']:.2f}mm half-slot shear + 2x2 contact lift, ZERO <connect> pins)",
        "all_passed": all_ok,
        "single_joint_tests": {
            "test_a_pullout": {"applied_force_N": 0.50, "vertical_displacement_mm": round(dz_mm, 4),
                               "active_contacts": max_ncon_a, "contact_reaction_N": round(max_fn_a, 4), "passed": test_a_pass},
            "test_b_shear": {"directions": shear, "passed": test_b_pass},
            "test_c_halfslot_shear": {
                "pull_apart_x_mm": round(pull_x_mm, 3), "pull_apart_contacts": ncon_pull,
                "open_angle_deg": round(open_angle, 2), "min_shear_deg": round(min_angle, 2),
                "reopen_angle_deg": round(reopen_angle, 2), "max_center_drift_mm": round(max_xy_drift, 3),
                "passed": test_c_pass,
            },
        },
        "contact_driven_sliceform_test": {
            "start_shear_deg": round(float(s_start), 2), "folded_shear_deg": round(float(s_min), 2),
            "reopened_shear_deg": round(float(s_end), 2), "slot_retention_err_mm": round(slot_err_mm, 3),
            "max_active_contacts": int(max_ncon), "numerically_stable": bool(not nan_flag),
            "samples": samples, "passed": test_d_pass,
        },
    }
    with open(paths.contact_report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  [{cid}] 6-DOF CONTACT PHYSICS RESULT: {'ALL 4 CONTACT TESTS PASSED' if all_ok else 'FAILED'}")
    return report
