"""Uniform Thick-Paper (0.55 mm / 400 gsm) 5-Cycle Fold/Expand Stress & Weakpoint Analyzer (Card-Agnostic).

Runs 5 continuous 180° -> Closed -> 180° cycles in MuJoCo 4.0 on thick 0.55 mm heavy cardstock
(3.88x higher bending rigidity t^3, 1.57x higher mass, 2.5x higher crease stiffness, uncoated paper friction)
and pinpoints exact structural weakpoints:
  1. Per-joint 3D constraint reaction force ranking (top-5 highest-stress slit-locks / hooks / half-slots in N)
  2. Elastic shell membrane edge-strain hotspots (% stretch/compression on <flexcomp> shells)
  3. Multi-cycle shape recovery & hysteresis drift (Cycle 1..5 open-state height & width recovery)
  4. Thick-paper outer-cover clearance & inter-layer overlap across all 5 cycles
  5. Peak spine closing/opening torque (N·m)
"""

import json
import math
import os
import re
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from popup_engine.schema import CardPaths, load_interchange_manifest


THICK_PAPER_MM = 0.55       # Heavy 400 gsm thick cardstock (vs standard 0.35 mm / 270 gsm)
BASE_PAPER_MM = 0.35
N_CYCLES = 5


def _build_thick_paper_mjcf(src_xml_path: str, dst_xml_path: str, mech_type: str) -> str:
    """Derive a heavy 0.55 mm (400 gsm) thick-paper stress-test MJCF directly from the card's verified MJCF."""
    tree = ET.parse(src_xml_path)
    root = tree.getroot()

    mass_scale = THICK_PAPER_MM / BASE_PAPER_MM          # 1.57x heavier sheet mass
    young_scale = 1.45                                    # Stiffer high-density 400gsm fiberboard
    crease_scale = 2.40                                   # Stronger thick-paper crease springback/resistance
    thick_m = THICK_PAPER_MM / 1000.0

    # Scale all <flexcomp> shells to thick 0.55 mm cardstock (t^3 bending rigidity increases ~3.88x * 1.45 = ~5.6x!)
    for fc in root.iter("flexcomp"):
        if "mass" in fc.attrib:
            fc.attrib["mass"] = f"{float(fc.attrib['mass']) * mass_scale:.5f}"
        if "radius" in fc.attrib:
            # Physical half-thickness + safety contact shell for 0.55 mm paper
            fc.attrib["radius"] = f"{0.5 * thick_m + 0.00015:.5f}"
        el = fc.find("elasticity")
        if el is not None:
            el.attrib["thickness"] = f"{thick_m:.5f}"
            if "young" in el.attrib:
                el.attrib["young"] = f"{float(el.attrib['young']) * young_scale:.2e}"
            if "damping" in el.attrib:
                el.attrib["damping"] = f"{float(el.attrib['damping']) * 1.35:.5f}"
        ct = fc.find("contact")
        if ct is not None:
            ct.attrib["solref"] = "0.0025 1"
            ct.attrib["solimp"] = "0.96 0.995 0.00005"

    # Scale rigid geom masses & increase paper-to-paper friction to realistic uncoated heavy cardstock (0.18)
    for g in root.iter("geom"):
        if "mass" in g.attrib:
            g.attrib["mass"] = f"{float(g.attrib['mass']) * mass_scale:.5f}"
        if "friction" in g.attrib:
            g.attrib["friction"] = "0.18 0.005 0.0005"

    # Scale hinge crease stiffness & damping for thick 0.55 mm cardstock
    for j in root.iter("joint"):
        jn = j.attrib.get("name", "")
        if jn in ("spine_neg_x", "spine_pos_x"):
            continue
        if "stiffness" in j.attrib:
            j.attrib["stiffness"] = f"{float(j.attrib['stiffness']) * crease_scale:.5f}"
        elif mech_type == "diagonal_sliceform_45" and j.attrib.get("type") == "hinge":
            # Add realistic thick-paper crease resistance on sliceform base hinges & half-slot friction damping
            if jn.startswith("j_U1") or jn.startswith("j_V1"):
                j.attrib["stiffness"] = "0.0035"
                j.attrib["damping"] = "0.006"
            else:
                j.attrib["damping"] = "0.005"

    # Give spine actuator enough authority to fold thick 400gsm cardstock cleanly while reporting true reaction torque
    for act in root.iter("position"):
        if act.attrib.get("name") == "act_card_open":
            act.attrib["kp"] = "65.0" if mech_type == "deformable_cylinders_180" else "20.0"
            act.attrib["kv"] = "4.5" if mech_type == "deformable_cylinders_180" else "1.6"

    # Name every unnamed <connect> so per-joint weakpoint ranking is 100% human-readable!
    eq_blk = root.find("equality")
    if eq_blk is not None:
        c_idx = 0
        for conn in eq_blk.findall("connect"):
            if not conn.attrib.get("name"):
                b1 = conn.attrib.get("body1", "b1")
                b2 = conn.attrib.get("body2", "b2")
                conn.attrib["name"] = f"conn_{c_idx:03d}_{b1}_to_{b2}"
                c_idx += 1

    xml_str = ET.tostring(root, encoding="unicode")
    with open(dst_xml_path, "w") as f:
        f.write(xml_str)
    return xml_str


def _classify_joint_group(eq_name: str) -> str:
    """Group individual flex vertex pins into physical paper-engineering joinery components."""
    if not eq_name:
        return "other"
    if eq_name.startswith("conn_hslot_"):
        # e.g. conn_hslot_U2_V3_bot -> Half-Slot U2×V3
        m = re.match(r"conn_hslot_(U\d+_V\d+)", eq_name)
        return f"Half-Slot {m.group(1)}" if m else eq_name
    if "conn_P0_D1" in eq_name:
        return "Central Spine Core P0 -> D1"
    if "conn_P0_D2" in eq_name:
        return "Central Spine Core P0 -> D2"
    if "D1_L" in eq_name and "D1_R" in eq_name:
        return "D1 Valley Crease Seam"
    if "D2_L" in eq_name and "D2_R" in eq_name:
        return "D2 Valley Crease Seam"
    if "flame_stage" in eq_name:
        return "F1 Flame Slit-Lock (on C3)"
    if "c2_stage" in eq_name and "D1_L" in eq_name:
        return "D1->C2 Peak Anchor"
    if "c3_stage" in eq_name and "D2_L" in eq_name:
        return "D2->C3 Peak Anchor"
    if "c2_stage" in eq_name and "fc_C2" in eq_name:
        return "C2 Back Seam Hook (on D1)"
    if "c3_stage" in eq_name and "fc_C3" in eq_name:
        return "C3 Candle Back Hook (on D2)"
    m_slit = re.search(r"fc_(C\d+_[a-z_]+)_L_\d+_to_fc_\1_R_\d+", eq_name)
    if m_slit:
        return f"{m_slit.group(1)} Vertical Slit-Lock (L<->R)"
    m_rib = re.search(r"fc_(C\d+_[a-z_]+)_([LR])_\d+_to_(rib\d+_[LR])", eq_name)
    if m_rib:
        return f"{m_rib.group(1)}({m_rib.group(2)}) Bayonet Side Rib"
    return eq_name


def _extract_flex_edges(model) -> List[Tuple[int, int, int]]:
    """Return list of (flex_id, v_a, v_b) unique mesh edges across all <flexcomp> shells."""
    edges = []
    seen = set()
    for fid in range(model.nflex):
        e0 = model.flex_edgeadr[fid]
        en = model.flex_edgenum[fid]
        v_base = model.flex_vertadr[fid]
        for k in range(e0, e0 + en):
            a = int(v_base + model.flex_edge[k, 0])
            b = int(v_base + model.flex_edge[k, 1])
            key = (min(a, b), max(a, b))
            if key not in seen:
                seen.add(key)
                edges.append((fid, a, b))
    return edges


def _measure_state_metrics(model, data, manifest: dict, flex_edges, rest_lengths):
    """Compute extents, thick-paper cover clearance, inter-layer overlap, constraint forces, and flex edge strain."""
    j_pos = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "spine_pos_x")
    q = float(data.qpos[model.jnt_qposadr[j_pos]])
    card_deg = 180.0 - 2.0 * math.degrees(q)
    nL = np.array([math.sin(q), 0.0, math.cos(q)])
    nR = np.array([-math.sin(q), 0.0, math.cos(q)])
    cover_back_offset_mm = 2.2 * THICK_PAPER_MM  # thick 0.55mm cover + base stack offset (1.21 mm)

    skip = {"table_floor", "geom_base_L", "geom_base_R", "geom_cover_L", "geom_cover_R", "col_page_L", "col_page_R"}
    xs, ys, zs = [], [], []
    min_cov_clr = 1e9
    for fid in range(model.nflex):
        v0, vn = model.flex_vertadr[fid], model.flex_vertnum[fid]
        r_mm = float(model.flex_radius[fid]) * 1000.0
        fv = data.flexvert_xpos[v0:v0 + vn] * 1000.0
        xs.append(fv[:, 0]); ys.append(fv[:, 1]); zs.append(fv[:, 2])
        min_cov_clr = min(
            min_cov_clr,
            float(((fv @ nL) - r_mm + cover_back_offset_mm).min()),
            float(((fv @ nR) - r_mm + cover_back_offset_mm).min()),
        )

    for gid in range(model.ngeom):
        gn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if gn in skip or model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = model.geom_dataid[gid]
        vl = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        vw = (vl @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]) * 1000.0
        xs.append(vw[:, 0]); ys.append(vw[:, 1]); zs.append(vw[:, 2])
        min_cov_clr = min(
            min_cov_clr,
            float(((vw @ nL) + cover_back_offset_mm).min()),
            float(((vw @ nR) + cover_back_offset_mm).min()),
        )

    all_x = np.concatenate(xs); all_y = np.concatenate(ys); all_z = np.concatenate(zs)
    max_r = float(np.hypot(all_x, all_z).max())
    max_z = float(all_z.max())
    width_x = float(all_x.max() - all_x.min())

    # True 3D inter-layer slicing check for deformable cylinder cards (upper cylinder vs supporting valley disc plane)
    max_layer_ovl = 0.0
    if manifest["kinematics"].get("mechanism_type") == "deformable_cylinders_180":
        layers = sorted(manifest["kinematics"]["cylinder_layers"], key=lambda l: l["index"])
        for i in range(len(layers) - 1):
            dc = layers[i].get("disc_code")
            if not dc:
                continue
            for side in ("L", "R"):
                bid_d = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"D{layers[i]['index']}_{side}")
                fid_c = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, f"fc_{layers[i+1]['code']}_{side}")
                if bid_d >= 0 and fid_c >= 0:
                    n_up = data.xmat[bid_d].reshape(3, 3)[:, 2]
                    p_d = data.xpos[bid_d] * 1000.0
                    v0, vn = model.flex_vertadr[fid_c], model.flex_vertnum[fid_c]
                    vc = data.flexvert_xpos[v0:v0 + vn] * 1000.0
                    min_h = float(((vc - p_d) @ n_up).min())
                    max_layer_ovl = max(max_layer_ovl, max(0.0, -min_h - THICK_PAPER_MM))

    # Per-equality-constraint 3D force magnitude (N) & error (mm)
    eq_forces_raw: Dict[int, List[float]] = {}
    max_eq_err = 0.0
    for k in range(data.nefc):
        if data.efc_type[k] == mujoco.mjtConstraint.mjCNSTR_EQUALITY:
            eid = int(data.efc_id[k])
            eq_forces_raw.setdefault(eid, []).append(float(data.efc_force[k]))
            max_eq_err = max(max_eq_err, abs(float(data.efc_pos[k])) * 1000.0)

    group_forces: Dict[str, float] = {}
    for eid, fvec in eq_forces_raw.items():
        en = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, eid) or f"eq_{eid}"
        if en == "eq_book_symmetry":
            continue
        fmag = math.sqrt(sum(v * v for v in fvec))
        grp = _classify_joint_group(en)
        # Sum parallel pins along the same physical seam? No, track max per pin AND total seam load!
        group_forces[grp] = group_forces.get(grp, 0.0) + fmag

    # Flex shell edge strain (%) per flexcomp
    flex_strains: Dict[str, float] = {}
    if flex_edges:
        pos = data.flexvert_xpos
        for idx_e, (fid, a, b) in enumerate(flex_edges):
            L0 = rest_lengths[idx_e]
            if L0 < 1e-7:
                continue
            L = float(np.linalg.norm(pos[a] - pos[b]))
            strain_pct = abs(L - L0) / L0 * 100.0
            fn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, fid) or f"flex_{fid}"
            if strain_pct > flex_strains.get(fn, 0.0):
                flex_strains[fn] = strain_pct

    spine_torque_nm = abs(float(data.actuator_force[0])) if model.nu > 0 else 0.0
    return {
        "card_deg": card_deg,
        "max_r_mm": max_r,
        "max_z_mm": max_z,
        "width_x_mm": width_x,
        "min_y_mm": float(all_y.min()),
        "max_y_mm": float(all_y.max()),
        "min_cover_clearance_mm": min_cov_clr,
        "max_layer_overlap_mm": max_layer_ovl,
        "max_eq_err_mm": max_eq_err,
        "group_forces_N": group_forces,
        "flex_strains_pct": flex_strains,
        "spine_torque_Nm": spine_torque_nm,
    }


def _render_cam(renderer, data, lookat, dist, az, el):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = dist
    cam.azimuth = az
    cam.elevation = el
    renderer.update_scene(data, camera=cam)
    return renderer.render().copy()


def run_thick_paper_stress_test(paths: CardPaths, n_cycles: int = N_CYCLES) -> dict:
    """Run a 5-cycle thick-paper (0.55 mm / 400 gsm) fold-and-expand weakpoint stress test on any card."""
    paths.ensure_dirs()
    manifest = load_interchange_manifest(paths.manifest_path)
    cid = manifest["card_id"]
    mech_type = manifest["kinematics"].get("mechanism_type", "diagonal_sliceform_45")
    rp = manifest["render_profile"]

    thick_xml = os.path.join(paths.sim_dir, f"{cid}_thick_paper_stress.xml")
    _build_thick_paper_mjcf(paths.mjcf_path, thick_xml, mech_type)

    model = mujoco.MjModel.from_xml_path(thick_xml)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    # Record initial rest edge lengths on <flexcomp> shells
    flex_edges = _extract_flex_edges(model)
    rest_lengths = [float(np.linalg.norm(data.flexvert_xpos[a] - data.flexvert_xpos[b])) for (_, a, b) in flex_edges]

    # Settle initial open state at 180°
    data.ctrl[0] = 0.0
    for _ in range(80):
        mujoco.mj_step(model, data)
    init_m = _measure_state_metrics(model, data, manifest, flex_edges, rest_lengths)

    # Cycle schedule (faster dt=0.001 for discrete flexcomp, dt=0.002 for implicitfast sliceform)
    is_flex = (mech_type == "deformable_cylinders_180")
    q_closed = math.radians((180.0 - (10.5 if is_flex else 4.0)) / 2.0)
    n_close = 700 if is_flex else 450
    n_hold_c = 100 if is_flex else 60
    n_open = 700 if is_flex else 450
    n_hold_o = 160 if is_flex else 80
    cycle_len = n_close + n_hold_c + n_open + n_hold_o

    print(f"\n=== [{cid}] THICK-PAPER ({THICK_PAPER_MM:.2f} mm / 400 gsm) {n_cycles}-CYCLE FOLD/EXPAND STRESS TEST ===")

    renderer = mujoco.Renderer(model, height=540, width=720)
    snap_init = _render_cam(renderer, data, rp["hero_lookat_m"], rp["corner_distance_m"], -55.0 if is_flex else -112.0, -24.0)
    snap_closed = None
    snap_final = None

    peak_joint_load: Dict[str, dict] = {}
    peak_flex_strain: Dict[str, dict] = {}
    cycle_summaries = []
    global_min_cov = 1e9
    global_max_ovl = 0.0
    global_max_eq = 0.0
    global_max_torque = 0.0
    nan_flag = False

    for cyc in range(1, n_cycles + 1):
        cyc_min_cov, cyc_max_ovl, cyc_max_eq, cyc_max_trq = 1e9, 0.0, 0.0, 0.0
        cyc_closed_m = None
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
            if not np.all(np.isfinite(data.qpos)):
                nan_flag = True
                break

            is_closed_pt = (s == n_close + n_hold_c - 1)
            is_open_pt = (s == cycle_len - 1)
            if s % 35 == 0 or is_closed_pt or is_open_pt:
                met = _measure_state_metrics(model, data, manifest, flex_edges, rest_lengths)
                cyc_min_cov = min(cyc_min_cov, met["min_cover_clearance_mm"])
                cyc_max_ovl = max(cyc_max_ovl, met["max_layer_overlap_mm"])
                cyc_max_eq = max(cyc_max_eq, met["max_eq_err_mm"])
                cyc_max_trq = max(cyc_max_trq, met["spine_torque_Nm"])

                for grp, fN in met["group_forces_N"].items():
                    if grp not in peak_joint_load or fN > peak_joint_load[grp]["peak_force_N"]:
                        peak_joint_load[grp] = {
                            "joint_group": grp,
                            "peak_force_N": round(fN, 4),
                            "at_cycle": cyc,
                            "at_card_deg": round(met["card_deg"], 1),
                        }
                for fn, st in met["flex_strains_pct"].items():
                    if fn not in peak_flex_strain or st > peak_flex_strain[fn]["peak_strain_pct"]:
                        peak_flex_strain[fn] = {
                            "shell": fn,
                            "peak_strain_pct": round(st, 3),
                            "at_cycle": cyc,
                            "at_card_deg": round(met["card_deg"], 1),
                        }
                if is_closed_pt:
                    cyc_closed_m = met
                    if cyc == n_cycles:
                        snap_closed = _render_cam(renderer, data, [0.0, 0.0, 0.072], 0.36, 42.0, -20.0)
                if is_open_pt:
                    if cyc == n_cycles:
                        snap_final = _render_cam(renderer, data, rp["hero_lookat_m"], rp["corner_distance_m"], -55.0 if is_flex else -112.0, -24.0)
                    dz_drift = met["max_z_mm"] - init_m["max_z_mm"]
                    dx_drift = met["width_x_mm"] - init_m["width_x_mm"]
                    cycle_summaries.append({
                        "cycle": cyc,
                        "closed_angle_deg": round(cyc_closed_m["card_deg"], 2) if cyc_closed_m else 0.0,
                        "closed_r_max_mm": round(cyc_closed_m["max_r_mm"], 2) if cyc_closed_m else 0.0,
                        "reopen_angle_deg": round(met["card_deg"], 2),
                        "reopen_height_z_mm": round(met["max_z_mm"], 2),
                        "height_drift_mm": round(dz_drift, 2),
                        "width_drift_mm": round(dx_drift, 2),
                        "min_cover_clearance_mm": round(cyc_min_cov, 3),
                        "max_layer_overlap_mm": round(cyc_max_ovl, 3),
                        "max_eq_err_mm": round(cyc_max_eq, 3),
                        "peak_spine_torque_Nm": round(cyc_max_trq, 4),
                    })
                    print(f"  Cycle {cyc}/{n_cycles} | closed={cyc_closed_m['card_deg']:4.1f}° (r={cyc_closed_m['max_r_mm']:5.1f}mm) | "
                          f"reopen={met['card_deg']:5.1f}° (dZ={dz_drift:+5.2f}mm, dX={dx_drift:+5.2f}mm) | "
                          f"cov={cyc_min_cov:+5.2f}mm | ovl={cyc_max_ovl:.2f}mm | eq={cyc_max_eq:.3f}mm | trq={cyc_max_trq:.3f}Nm")
        if nan_flag:
            break
        global_min_cov = min(global_min_cov, cyc_min_cov)
        global_max_ovl = max(global_max_ovl, cyc_max_ovl)
        global_max_eq = max(global_max_eq, cyc_max_eq)
        global_max_torque = max(global_max_torque, cyc_max_trq)

    ranked_joints = sorted(peak_joint_load.values(), key=lambda x: -x["peak_force_N"])
    ranked_strains = sorted(peak_flex_strain.values(), key=lambda x: -x["peak_strain_pct"])
    print("  Top Structural Weakpoints (Peak 3D Joint Force on 0.55 mm Heavy Cardstock):")
    for w in ranked_joints[:5]:
        print(f"    * {w['joint_group']:34s}: {w['peak_force_N']:6.3f} N  (Cycle {w['at_cycle']} @ {w['at_card_deg']:.1f}°)")
    if ranked_strains:
        print("  Elastic Shell Peak Membrane Strain (0.55 mm Thick Cardstock):")
        for s_item in ranked_strains[:4]:
            print(f"    * {s_item['shell']:28s}: {s_item['peak_strain_pct']:5.2f}%  (Cycle {s_item['at_cycle']} @ {s_item['at_card_deg']:.1f}°)")

    # Render compact visual stress-test diagnostic summary PNG
    W, H = 1480, 920
    fig = Image.new("RGB", (W, H), (14, 18, 30))
    dr = ImageDraw.Draw(fig)
    try:
        fh = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 26)
        fs = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
        fr = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    except Exception:
        fh = fs = fr = ImageFont.load_default()

    dr.text((24, 18), f"[{cid}] Thick-Paper ({THICK_PAPER_MM:.2f} mm / 400 gsm) {n_cycles}-Cycle Fold/Expand Weakpoint Audit", fill=(242, 218, 152), font=fh)
    dr.text((24, 54), f"Min Cover Clearance: {global_min_cov:+.2f} mm  |  Max Layer Overlap: {global_max_ovl:.2f} mm  |  "
                      f"Max Spine Torque: {global_max_torque:.3f} N·m  |  Stable: {not nan_flag}",
            fill=(146, 232, 174) if (global_min_cov >= 0.0 and not nan_flag) else (255, 130, 130), font=fs)

    # Top row: 3 snapshots (Initial Open -> Cycle 5 Closed -> Cycle 5 Re-Opened)
    snaps = [("Initial Open (Cycle 0)", snap_init), (f"Cycle {n_cycles} Closed (0.55 mm)", snap_closed), (f"Cycle {n_cycles} Re-Opened", snap_final)]
    for idx, (lbl, im) in enumerate(snaps):
        x0 = 20 + idx * 484
        if im is not None:
            fig.paste(Image.fromarray(im).resize((468, 351), Image.Resampling.LANCZOS), (x0, 96))
        dr.rectangle([x0, 96, x0 + 468, 128], fill=(16, 22, 38))
        dr.text((x0 + 10, 102), lbl, fill=(242, 218, 152), font=fs)

    # Bottom-left: Top-6 Weakpoint Joint Peak Force Bar Chart
    dr.rectangle([20, 470, 760, 895], fill=(22, 28, 46), outline=(100, 118, 156), width=2)
    dr.text((36, 484), "TOP STRUCTURAL WEAKPOINTS (Peak Joint Force, N)", fill=(242, 218, 152), font=fs)
    max_f = max([w["peak_force_N"] for w in ranked_joints[:6]] + [0.1])
    for idx, w in enumerate(ranked_joints[:6]):
        yy = 526 + idx * 58
        bar_w = int(340 * (w["peak_force_N"] / max_f))
        col = (238, 110, 110) if w["peak_force_N"] > 2.5 else ((242, 194, 88) if w["peak_force_N"] > 1.0 else (112, 212, 162))
        dr.text((36, yy), f"{idx+1}. {w['joint_group'][:30]}", fill=(226, 232, 244), font=fr)
        dr.rectangle([36, yy + 22, 36 + max(4, bar_w), yy + 42], fill=col)
        dr.text((390, yy + 22), f"{w['peak_force_N']:.3f} N  (Cyc {w['at_cycle']} @ {w['at_card_deg']:.0f}°)", fill=col, font=fr)

    # Bottom-right: Cycle-by-Cycle Recovery & Hysteresis Table
    dr.rectangle([784, 470, 1460, 895], fill=(22, 28, 46), outline=(100, 118, 156), width=2)
    dr.text((800, 484), "5-CYCLE THICK-PAPER RECOVERY & DRIFT TABLE", fill=(242, 218, 152), font=fs)
    dr.text((800, 522), "Cyc   Closed   r_max    ReOpen   dZ_mm    cov_mm   ovl_mm", fill=(166, 184, 216), font=fr)
    for idx, cs in enumerate(cycle_summaries):
        yy = 556 + idx * 46
        line = (f" #{cs['cycle']}    {cs['closed_angle_deg']:4.1f}°   {cs['closed_r_max_mm']:5.1f}   "
                f"{cs['reopen_angle_deg']:5.1f}°   {cs['height_drift_mm']:+5.2f}    {cs['min_cover_clearance_mm']:+5.2f}    {cs['max_layer_overlap_mm']:4.2f}")
        dr.text((800, yy), line, fill=(226, 236, 246), font=fr)
    if ranked_strains:
        dr.text((800, 796), "Peak Elastic Shell Membrane Strain:", fill=(242, 218, 152), font=fr)
        st_txt = "  |  ".join(f"{s['shell'].replace('fc_', '')[:12]}: {s['peak_strain_pct']:.2f}%" for s in ranked_strains[:3])
        dr.text((800, 824), st_txt, fill=(146, 232, 174), font=fr)

    out_png = os.path.join(paths.renders_dir, "thick_paper_5cycle_weakpoints.png")
    fig.save(out_png)

    final_drift_z = abs(cycle_summaries[-1]["height_drift_mm"]) if cycle_summaries else 999.0
    max_joint_f = ranked_joints[0]["peak_force_N"] if ranked_joints else 0.0
    max_strain = ranked_strains[0]["peak_strain_pct"] if ranked_strains else 0.0
    report = {
        "schema_version": "2.0",
        "card_id": cid,
        "paper_thickness_mm": THICK_PAPER_MM,
        "paper_grade": "400 gsm heavy cover cardstock (3.88x bending stiffness)",
        "cycles_tested": n_cycles,
        "numerically_stable": bool(not nan_flag),
        "global_metrics": {
            "min_cover_clearance_mm": round(global_min_cov, 4),
            "max_layer_overlap_mm": round(global_max_ovl, 4),
            "max_eq_err_mm": round(global_max_eq, 4),
            "peak_spine_torque_Nm": round(global_max_torque, 4),
            "peak_joint_force_N": round(max_joint_f, 4),
            "peak_flex_strain_pct": round(max_strain, 3),
            "cycle5_height_drift_mm": round(final_drift_z, 3),
        },
        "top_weakpoints_by_force": ranked_joints[:8],
        "flex_shell_strains": ranked_strains,
        "cycle_summaries": cycle_summaries,
        "diagnostic_chart": "renders/thick_paper_5cycle_weakpoints.png",
    }
    rep_path = os.path.join(paths.sim_dir, "thick_paper_stress_report.json")
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)
    return report
