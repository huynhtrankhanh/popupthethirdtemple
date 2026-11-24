"""Uniform 12-Check Physical Realizability Validator for the `popup_card.v2` Common Interchange Format.

NON-NEGOTIABLE ZERO-BEND & ZERO-SOLID-PENETRATION ASSEMBLY POLICY:
  1. Bending-to-fit uncreased cardstock is NEVER allowed. Every locking tab MUST drop cleanly
     through its receiving slot (`slot_length >= tab_wing_span + 0.3 mm`) with zero transient bending.
  2. Moving through solids during card assembly is STRICTLY DISALLOWED (0 solid contacts, 0.000 mm
     penetration across anti-tunneling <= 0.15 mm substeps on the FULL card with all parts present).
  3. Folding is explicitly distinct from bending: rigid-body folding IS permitted during or after
     insertion ONLY along explicitly declared permitted fold lines (`fold_lines` / `fold_line_local_mm`).

Consumes ANY card's `build/design_manifest.json` + MuJoCo MJCF + simulation report + 6-DOF contact report,
and outputs a deterministic 12-check `realizability_report.json` with exact diagnostics.

Checks:
  01. CHECK_01_ZERO_GLUE                     - 100% glue-free tab/hook-and-slot construction
  02. CHECK_02_TAB_SLOT_COMPATIBILITY        - Zero-bend drop-in interlock, permitted-fold audit, 3D registration & core notches
  03. CHECK_03_CUT_MANUFACTURABILITY         - Single connected polygons, min corner >= 30°, min web >= 4.5 mm
  04. CHECK_04_FOLD_REALIZABILITY            - Zero blind creases, sufficient solid cardstock bridge
  05. CHECK_05_RIGID_ISOMETRY                - Zero-stretch rigid isometry & page clearance (0°–180°)
  06. CHECK_06_ZERO_VIRTUAL_GEARS            - MuJoCo <equality> audit: zero artificial gears on pop-up walls
  07. CHECK_07_MONOTONIC_FOLDING             - Strict monotonic 90° -> 180° sweep & MuJoCo constraint accuracy
  08. CHECK_08_COLLISION_FREE                - Bay clearance, inter-layer clearance & solid bridges >= 4.5 mm
  09. CHECK_09_FOLDED_A4_ENVELOPE            - Analytical + MuJoCo folded containment inside envelope
  10. CHECK_10_CUTOUT_SHEET_FIT              - Printable A4 sheet margin (>= 5 mm) & part spacing (>= 2 mm)
  11. CHECK_11_MUJOCO_TAB_SLOT_CONTACTS      - Real 6-DOF MuJoCo contact-physics tests (ZERO <connect> pins)
  12. CHECK_12_ASSEMBLY_SOLID_NONPENETRATION - Full-card real-collision assembly witness (ZERO moving through solids, permitted folds only)
"""

import argparse
import json
import math
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from popup_engine.assembly_verifier import verify_full_card_assembly_witness
from popup_engine.schema import CardPaths


def _dist_pt_seg(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _orient(a, b, c) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_intersect(a0, a1, b0, b1) -> bool:
    o1 = _orient(a0, a1, b0)
    o2 = _orient(a0, a1, b1)
    o3 = _orient(b0, b1, a0)
    o4 = _orient(b0, b1, a1)
    return bool((o1 * o2 < -1e-9) and (o3 * o4 < -1e-9))


def _seg_seg_dist(a0, a1, b0, b1) -> float:
    if _segments_intersect(a0, a1, b0, b1):
        return 0.0
    return min(
        _dist_pt_seg(a0[0], a0[1], b0[0], b0[1], b1[0], b1[1]),
        _dist_pt_seg(a1[0], a1[1], b0[0], b0[1], b1[0], b1[1]),
        _dist_pt_seg(b0[0], b0[1], a0[0], a0[1], a1[0], a1[1]),
        _dist_pt_seg(b1[0], b1[1], a0[0], a0[1], a1[0], a1[1]),
    )


def _polygon_self_intersects(poly: List[Tuple[float, float]]) -> bool:
    n = len(poly)
    if n < 4:
        return False
    for i in range(n):
        a0, a1 = poly[i], poly[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            b0, b1 = poly[j], poly[(j + 1) % n]
            if _segments_intersect(a0, a1, b0, b1):
                return True
    return False


def _rasterize_part_mask(outer_poly, holes, res_mm: float = 0.25, pad_mm: float = 2.0):
    xs = [p[0] for p in outer_poly]
    ys = [p[1] for p in outer_poly]
    x0, x1 = min(xs) - pad_mm, max(xs) + pad_mm
    y0, y1 = min(ys) - pad_mm, max(ys) + pad_mm
    w_px = max(8, int(math.ceil((x1 - x0) / res_mm)) + 1)
    h_px = max(8, int(math.ceil((y1 - y0) / res_mm)) + 1)

    img = Image.new("L", (w_px, h_px), 0)
    draw = ImageDraw.Draw(img)

    def to_px(poly):
        return [((p[0] - x0) / res_mm, (p[1] - y0) / res_mm) for p in poly]

    draw.polygon(to_px(outer_poly), fill=255)
    for hpoly in holes:
        draw.polygon(to_px(hpoly), fill=0)

    mask = np.array(img) > 127
    return mask, x0, y0, res_mm


def _sample_solid_span_along_line(mask, x0, y0, res_mm, p0, p1) -> Tuple[float, float]:
    length = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    n_samples = max(20, int(math.ceil(length / (res_mm * 0.5))))
    step = length / n_samples
    h_px, w_px = mask.shape
    total_solid, max_run, cur_run = 0.0, 0.0, 0.0
    for i in range(n_samples + 1):
        t = i / n_samples
        x = p0[0] + t * (p1[0] - p0[0])
        y = p0[1] + t * (p1[1] - p0[1])
        ix = int(round((x - x0) / res_mm))
        iy = int(round((y - y0) / res_mm))
        if 0 <= ix < w_px and 0 <= iy < h_px and bool(mask[iy, ix]):
            total_solid += step
            cur_run += step
            max_run = max(max_run, cur_run)
        else:
            cur_run = 0.0
    return total_solid, max_run


def _min_distance_poly_to_poly(poly_a, poly_b) -> float:
    md = 1e9
    na, nb = len(poly_a), len(poly_b)
    for i in range(na):
        a0, a1 = poly_a[i], poly_a[(i + 1) % na]
        for j in range(nb):
            b0, b1 = poly_b[j], poly_b[(j + 1) % nb]
            md = min(md, _seg_seg_dist(a0, a1, b0, b1))
    return md


def validate_manifest_dict(
    manifest: dict,
    mjcf_path: Optional[str] = None,
    sim_report_path: Optional[str] = None,
    contact_report_path: Optional[str] = None,
    card_paths: Optional[CardPaths] = None,
) -> dict:
    """Run all 12 uniform physical realizability checks on a parsed interchange manifest (using actual 2-sided PDF when present)."""
    results = []
    env = manifest["envelope"]
    parts = manifest["parts"]

    def record(check_id: str, title: str, passed: bool, details: str, failures: Optional[List[str]] = None):
        results.append({
            "check_id": check_id,
            "title": title,
            "passed": bool(passed),
            "details": details,
            "failures": failures or [],
        })

    # CHECK 01: Zero Glue
    f1 = []
    mode = manifest.get("assembly_mode", "")
    if mode != "tab_and_slot_only":
        f1.append(f"assembly_mode is '{mode}', required 'tab_and_slot_only'")
    n_glue = len(manifest.get("glue_joints", [])) + int(manifest.get("glue_joints_count", 0))
    if n_glue != 0:
        f1.append(f"Found {n_glue} glue joints; must be 0")
    total_tabs = sum(len(p.get("tabs", [])) for p in parts)
    total_slots = sum(len(p.get("slots", [])) for p in parts)
    if total_tabs == 0 or total_slots == 0:
        f1.append(f"Insufficient interlocking hardware: tabs={total_tabs}, slots={total_slots}")
    record("CHECK_01_ZERO_GLUE", "100% Glue-Free Tab-and-Slot Assembly", len(f1) == 0,
           f"assembly_mode='{mode}', total_tabs={total_tabs}, total_slots={total_slots}, glue_joints=0", f1)

    # CHECK 02: Tab/Hook & Slot Mechanical Compatibility
    f2 = []
    t_paper = float(env["paper_thickness_mm"])
    slots_index = {}
    for p in parts:
        for sl in p.get("slots", []):
            slots_index[(p["id"], sl["id"])] = (p, sl)
            if sl["width_mm"] < 1.5 * t_paper:
                f2.append(f"{p['id']}.{sl['id']}: slot width {sl['width_mm']:.2f}mm < 1.5*t ({1.5*t_paper:.2f}mm)")
            for fl in p.get("fold_lines", []):
                if sl.get("kind") == "collinear_spine_slot":
                    # Allowed ONLY when strictly collinear along the crease AND >= 10mm solid crease remains on BOTH ends!
                    fx0, fy0 = float(fl["p0_mm"][0]), float(fl["p0_mm"][1])
                    fx1, fy1 = float(fl["p1_mm"][0]), float(fl["p1_mm"][1])
                    sx0, sy0 = float(sl["p0_mm"][0]), float(sl["p0_mm"][1])
                    sx1, sy1 = float(sl["p1_mm"][0]), float(sl["p1_mm"][1])
                    if abs(fx0 - fx1) < 1e-3 and abs(sx0 - fx0) < 0.05 and abs(sx1 - fx0) < 0.05:
                        rem_lo = min(sy0, sy1) - min(fy0, fy1)
                        rem_hi = max(fy0, fy1) - max(sy0, sy1)
                        if rem_lo >= 10.0 and rem_hi >= 10.0:
                            continue
                d_fl = _seg_seg_dist(sl["p0_mm"], sl["p1_mm"], fl["p0_mm"], fl["p1_mm"])
                if d_fl < 2.5:
                    f2.append(f"{p['id']}.{sl['id']} too close to fold '{fl['id']}' ({d_fl:.2f}mm < 2.5mm)")
        sls = p.get("slots", [])
        for i in range(len(sls)):
            for j in range(i + 1, len(sls)):
                d_ss = _seg_seg_dist(sls[i]["p0_mm"], sls[i]["p1_mm"], sls[j]["p0_mm"], sls[j]["p1_mm"])
                if d_ss < 4.0:
                    f2.append(f"{p['id']}: slots '{sls[i]['id']}' and '{sls[j]['id']}' only {d_ss:.2f}mm apart (< 4.0mm)")

    # Collect authoritative allowlist of ALL explicitly permitted fold lines (part fold_lines + tab fold_line_local_mm)
    permitted_fold_ids = set()
    for p in parts:
        for fl in p.get("fold_lines", []):
            if fl.get("id"):
                permitted_fold_ids.add(fl["id"])
        for tb in p.get("tabs", []):
            for key_name in ("fold_line_local_mm", "fold_line_edge_local_mm"):
                tfl = tb.get(key_name)
                if tfl and tfl.get("id"):
                    permitted_fold_ids.add(tfl["id"])

    matched_tabs = 0
    for p in parts:
        for tab in p.get("tabs", []):
            key = (tab["target_part_id"], tab["target_slot_id"])
            if key not in slots_index:
                f2.append(f"{p['id']}.{tab['id']}: missing target slot {key}")
                continue
            _, sl = slots_index[key]
            neck = float(tab["neck_width_mm"])
            wing = float(tab["wing_width_mm"])
            sl_len = float(sl["length_mm"])
            depth = float(tab["depth_mm"])
            tkind = tab.get("kind", "t_tab")
            if tkind in ("bayonet_l_hook", "flat_keyed_l_hook"):
                foot = float(tab.get("foot_width_mm", wing - neck))
                if not (wing + 0.3 <= sl_len <= wing + 2.0):
                    f2.append(
                        f"BENDING-TO-FIT VIOLATION {p['id']}.{tab['id']}: hook span {wing:.1f}mm "
                        f"incompatible with zero-bend drop-in slot {sl_len:.1f}mm (require slot >= wing + 0.3mm)!"
                    )
                if foot < 4.0:
                    f2.append(f"{p['id']}.{tab['id']}: locking L-foot {foot:.1f}mm < 4.0mm -> insufficient slide-lock overlap!")
                if tkind == "flat_keyed_l_hook":
                    ngap = float(tab.get("notch_gap_mm", 2.0))
                    if not (t_paper + 0.25 <= ngap <= 1.25):
                        f2.append(
                            f"{p['id']}.{tab['id']}: unbacked flat_keyed_l_hook notch_gap={ngap:.2f}mm "
                            f"outside snug range [{t_paper+0.25:.2f}, 1.25]mm!"
                        )
                if depth < 5.0:
                    f2.append(f"{p['id']}.{tab['id']}: tab depth {depth:.1f}mm < 5.0mm")
            elif tkind == "bayonet_twist_ear":
                if sl.get("kind") != "open_top_bayonet_chute":
                    f2.append(f"BENDING-TO-FIT VIOLATION {p['id']}.{tab['id']}: twist ear requires open_top_bayonet_chute on closed cylinder!")
                chute_w = float(sl.get("chute_width_mm", 0.0))
                roof_b = float(sl.get("roof_bridge_mm", 0.0))
                if chute_w < neck + 0.5:
                    f2.append(f"BENDING-TO-FIT VIOLATION {p['id']}.{tab['id']}: chute width {chute_w:.2f}mm < ear+0.5mm ({neck+0.5:.2f}mm)!")
                if roof_b < 4.0:
                    f2.append(f"{p['id']}.{tab['id']}: bayonet channel roof bridge {roof_b:.2f}mm < 4.0mm!")
                if depth < 3.0:
                    f2.append(f"{p['id']}.{tab['id']}: radial twist ear length {depth:.2f}mm < 3.0mm!")
            else:
                f2.append(
                    f"BENDING-TO-FIT VIOLATION {p['id']}.{tab['id']}: tab kind '{tkind}' requires bending to fit "
                    f"(strictly forbidden by engine Zero-Bend Assembly Policy; use drop-and-slide L-hook or drop-and-twist bayonet ear)!"
                )
            # Explicit Zero-Bend, Zero-Solid-Penetration Mounting Witness audit (permitted folds allowed ONLY at declared fold lines!)
            mw = tab.get("mounting_witness")
            if not mw:
                f2.append(f"{p['id']}.{tab['id']}: missing 'mounting_witness' in design_manifest.json!")
            else:
                if mw.get("requires_bending_to_fit", True) is not False:
                    f2.append(f"BENDING-TO-FIT VIOLATION {p['id']}.{tab['id']}: mounting_witness requires_bending_to_fit != False!")
                if mw.get("allow_solid_penetration", True) is not False:
                    f2.append(f"SOLID-PENETRATION POLICY VIOLATION {p['id']}.{tab['id']}: mounting_witness allow_solid_penetration != False!")
                # Folding (during or after insertion) is permitted ONLY along explicitly declared permitted fold lines!
                for fid in mw.get("permitted_fold_ids_used", []):
                    if fid not in permitted_fold_ids:
                        f2.append(f"UNPERMITTED FOLD VIOLATION {p['id']}.{tab['id']}: witness references undeclared fold '{fid}'!")
                if mw.get("requires_tab_fold_during_insert", False) and not mw.get("permitted_fold_ids_used"):
                    f2.append(f"UNPERMITTED FOLD VIOLATION {p['id']}.{tab['id']}: fold during insert without declared permitted_fold_ids_used!")
                if float(mw.get("drop_clearance_mm", 0.0)) < 0.30:
                    f2.append(f"{p['id']}.{tab['id']}: mounting_witness drop_clearance_mm < 0.30mm!")
                if float(mw.get("thickness_clearance_mm", 0.0)) < 0.25:
                    f2.append(f"{p['id']}.{tab['id']}: mounting_witness thickness_clearance_mm < 0.25mm!")
                wps = mw.get("waypoints_local_mm", [])
                phases = [w.get("phase") for w in wps]
                if tkind == "bayonet_twist_ear":
                    valid_seqs = (["approach", "drop_in", "twist_lock"],)
                elif tkind == "bayonet_l_hook":
                    valid_seqs = (["approach", "drop_in", "slide_lock", "fold_lock_foot"], ["approach", "drop_in", "slide_lock"])
                else:
                    valid_seqs = (["approach", "drop_in", "slide_lock"],)
                if phases not in valid_seqs:
                    f2.append(f"{p['id']}.{tab['id']}: mounting_witness phases {phases} not in {valid_seqs}!")
                for w in wps:
                    if w.get("fold_line_id") and w["fold_line_id"] not in permitted_fold_ids:
                        f2.append(f"UNPERMITTED FOLD VIOLATION {p['id']}.{tab['id']}: waypoint uses undeclared fold '{w['fold_line_id']}'!")
                if tkind == "bayonet_twist_ear" and float(mw.get("radial_clearance_mm", 0.0)) < 0.35:
                    f2.append(f"{p['id']}.{tab['id']}: whole-disc twist witness radial_clearance_mm < 0.35mm!")
                if not mw.get("cross_block_key"):
                    f2.append(f"{p['id']}.{tab['id']}: mounting_witness missing physical cross_block_key!")
            matched_tabs += 1

        # Verify physical horizontal capture notches on Central Spine Core (F1) at every supporting circular disc!
        if p.get("part_kind") == "flame_topper" and manifest.get("kinematics", {}).get("mechanism_type") == "deformable_cylinders_180":
            disc_codes = [l["disc_code"] for l in manifest["kinematics"].get("cylinder_layers", []) if l.get("disc_code")]
            notches = {nt["disc_code"]: nt for nt in p.get("core_notches_mm", [])}
            for dc in disc_codes:
                if dc not in notches:
                    f2.append(f"{p['id']}: missing zero-bend vertical capture notch for disc '{dc}'!")
                else:
                    nt = notches[dc]
                    nh = float(nt.get("notch_h_mm", 0.0))
                    nd = float(nt.get("depth_mm", 0.0))
                    rw = float(nt.get("remaining_web_mm", 0.0))
                    if not (t_paper + 0.35 <= nh <= 1.25):
                        f2.append(f"{p['id']}.{nt['id']}: capture notch height {nh:.2f}mm outside [{t_paper+0.35:.2f}, 1.25]mm!")
                    if nd < 2.0:
                        f2.append(f"{p['id']}.{nt['id']}: capture notch depth {nd:.2f}mm < 2.0mm!")
                    if rw < 4.5:
                        f2.append(f"{p['id']}.{nt['id']}: remaining core web {rw:.2f}mm < 4.5mm!")

    # Strict 3D Curved-Band & Circular-Disc Tab-to-Slot Registration Check (prevents misaligned cutout joinery!)
    kin_c2 = manifest.get("kinematics", {})
    if kin_c2.get("mechanism_type") == "deformable_cylinders_180":
        cyl_by_idx = {int(l["index"]): l for l in kin_c2.get("cylinder_layers", [])}
        origin_y_c2 = float(kin_c2.get("origin_y_mm", 0.0))
        for p in parts:
            pk = p.get("part_kind", "")
            if pk == "cylinder_band":
                lay = cyl_by_idx[int(p["layer_index"])]
                R_c = float(lay["radius_mm"])
                ov = float(lay["slit_overlap_mm"])
                sgn = -1.0 if p.get("side") == "L" else +1.0
                for tab in p.get("tabs", []):
                    key = (tab["target_part_id"], tab["target_slot_id"])
                    if key not in slots_index:
                        continue
                    tgt_p, sl = slots_index[key]
                    s_mid = 0.5 * (float(tab["edge_p0_mm"][0]) + float(tab["edge_p1_mm"][0]))
                    theta = (s_mid - ov) / R_c
                    # Curled 3D (x, y) position and unit tangent vector of the flat band at s_mid
                    y_off = origin_y_c2 if tgt_p["id"] == "sheet1_base_spread" else 0.0
                    xt = sgn * R_c * math.sin(theta)
                    yt = y_off - R_c * math.cos(theta)
                    tx, ty = sgn * math.cos(theta), math.sin(theta)
                    # Receiving slot locked-neck center & unit direction on target cutout part
                    if "lock_center_mm" in sl:
                        sx, sy = float(sl["lock_center_mm"][0]), float(sl["lock_center_mm"][1])
                    else:
                        sx = 0.5 * (float(sl["p0_mm"][0]) + float(sl["p1_mm"][0]))
                        sy = 0.5 * (float(sl["p0_mm"][1]) + float(sl["p1_mm"][1]))
                    sdx = float(sl["p1_mm"][0]) - float(sl["p0_mm"][0])
                    sdy = float(sl["p1_mm"][1]) - float(sl["p0_mm"][1])
                    slen = max(1e-9, math.hypot(sdx, sdy))
                    ux, uy = sdx / slen, sdy / slen
                    pos_err = math.hypot(xt - sx, yt - sy)
                    dot_t = min(1.0, abs(tx * ux + ty * uy))
                    ang_err = math.degrees(math.acos(dot_t))
                    # Also verify exact drop-in clearance at dy = -foot: [yt - 0.5*neck - foot, yt + 0.5*neck] strictly inside [p0_y, p1_y]!
                    neck_t = float(tab["neck_width_mm"])
                    foot_t = float(tab.get("foot_width_mm", 0.0))
                    sl_y0, sl_y1 = min(float(sl["p0_mm"][1]), float(sl["p1_mm"][1])), max(float(sl["p0_mm"][1]), float(sl["p1_mm"][1]))
                    drop_lo = (yt - 0.5 * neck_t - foot_t) - sl_y0
                    drop_hi = sl_y1 - (yt + 0.5 * neck_t)
                    if drop_lo < 0.25 or drop_hi < 0.25:
                        f2.append(
                            f"DROP-IN SOLID COLLISION {p['id']}.{tab['id']} -> {tgt_p['id']}.{sl['id']}: "
                            f"drop-in span [{yt - 0.5*neck_t - foot_t:.2f}, {yt + 0.5*neck_t:.2f}] vs slot [{sl_y0:.2f}, {sl_y1:.2f}] "
                            f"(clearances {drop_lo:.2f}mm, {drop_hi:.2f}mm < 0.25mm)!"
                        )
                    if pos_err > 0.50:
                        f2.append(
                            f"3D REGISTRATION ERROR {p['id']}.{tab['id']} -> {tgt_p['id']}.{sl['id']}: "
                            f"curled tab ({xt:.2f},{yt:.2f})mm vs slot ({sx:.2f},{sy:.2f})mm (err={pos_err:.2f}mm > 0.50mm)!"
                        )
                    if ang_err > 5.0:
                        f2.append(
                            f"3D TANGENT ANGLE ERROR {p['id']}.{tab['id']} -> {tgt_p['id']}.{sl['id']}: "
                            f"curved wall tangent misaligned from slot by {ang_err:.1f}° (> 5.0°)!"
                        )
            elif pk == "circular_disc":
                lay = cyl_by_idx[int(p["layer_index"])]
                R_c = float(lay["radius_mm"])
                R_d = float(p["radius_mm"])
                ov = float(lay["slit_overlap_mm"])
                seat_h = float(lay.get("disc_seat_h_mm", lay["height_mm"]))
                for tab in p.get("tabs", []):
                    key = (tab["target_part_id"], tab["target_slot_id"])
                    if key not in slots_index:
                        continue
                    tgt_p, sl = slots_index[key]
                    sgn = -1.0 if tab.get("edge") == "left" else +1.0
                    xt = 0.5 * (float(tab["edge_p0_mm"][0]) + float(tab["edge_p1_mm"][0]))
                    yt = 0.5 * (float(tab["edge_p0_mm"][1]) + float(tab["edge_p1_mm"][1]))
                    # Target horizontal slot / bayonet channel lock position on cylinder band in (s, z)
                    s_mid = float(sl.get("s_lock_mm", 0.5 * (float(sl["p0_mm"][0]) + float(sl["p1_mm"][0]))))
                    z_mid = 0.5 * (float(sl["p0_mm"][1]) + float(sl["p1_mm"][1]))
                    dz_sl = abs(float(sl["p1_mm"][1]) - float(sl["p0_mm"][1]))
                    theta = (s_mid - ov) / R_c
                    sx = sgn * R_c * math.sin(theta)
                    sy = -R_c * math.cos(theta)
                    rad_gap = abs(abs(sx) - abs(xt))
                    tang_err = abs(sy - yt)
                    z_err = abs(z_mid - seat_h)
                    if rad_gap > 0.75 or tang_err > 0.50 or z_err > 0.50 or dz_sl > 0.20:
                        f2.append(
                            f"3D DISC-RIM REGISTRATION ERROR {p['id']}.{tab['id']} -> {tgt_p['id']}.{sl['id']}: "
                            f"rad_gap={rad_gap:.2f}mm, tang_err={tang_err:.2f}mm, z_err={z_err:.2f}mm, dz={dz_sl:.2f}mm!"
                        )
                    # Verify CCW bayonet twist-lock chute handedness matches +s = +Y on BOTH L and R bands!
                    if sl.get("kind") == "open_top_bayonet_chute":
                        s_ch = float(sl["s_chute_mm"])
                        expected_sign = +1.0 if tab.get("edge") == "left" else -1.0
                        if (s_ch - s_mid) * expected_sign <= 0.5:
                            f2.append(
                                f"CHUTE HANDEDNESS ERROR {p['id']}.{tab['id']} -> {tgt_p['id']}.{sl['id']}: "
                                f"s_chute={s_ch:.2f}mm vs s_lock={s_mid:.2f}mm has wrong sign for CCW twist!"
                            )

    # Audit full-card assembly_witness schema & permitted-fold allowlist
    aw = manifest.get("assembly_witness")
    if not aw or not aw.get("steps"):
        f2.append("Missing full-card 'assembly_witness' in design_manifest.json!")
    else:
        if aw.get("allow_bending_to_fit", True) is not False:
            f2.append("assembly_witness must set allow_bending_to_fit=False!")
        if aw.get("allow_solid_penetration", True) is not False:
            f2.append("assembly_witness must set allow_solid_penetration=False!")
        covered_parts = set()
        for st in aw["steps"]:
            covered_parts.update(st.get("active_parts", []))
            for ph in st.get("phases", []):
                for fid in set(list(ph.get("folds_from_deg", {}).keys()) + list(ph.get("folds_to_deg", {}).keys())):
                    if fid not in permitted_fold_ids:
                        f2.append(f"UNPERMITTED FOLD in assembly_witness {st.get('step_id')}.{ph.get('phase')}: '{fid}' not in permitted fold lines!")
        missing_parts = [p["id"] for p in parts if p["id"] not in covered_parts]
        if missing_parts:
            f2.append(f"assembly_witness omits card part(s): {missing_parts}")
    record("CHECK_02_TAB_SLOT_COMPATIBILITY", "Locking Tab/Hook & Slot Mechanical Interlock", len(f2) == 0,
           f"Verified {matched_tabs}/{total_tabs} locking tabs/bayonet hooks against {total_slots} precision slots (zero crease-straddling & exact 3D registration).", f2)

    # CHECK 03: Cut Manufacturability
    f3 = []
    min_web_observed = 1e9
    min_angle_observed = 180.0
    for p in parts:
        outer = p["outer_polygon_mm"]
        holes = p.get("interior_holes_mm", [])
        if _polygon_self_intersects(outer):
            f3.append(f"{p['id']}: outer cut polygon self-intersects!")
        n = len(outer)
        for i in range(n):
            prev_p, cur_p, next_p = outer[(i - 1) % n], outer[i], outer[(i + 1) % n]
            v1 = (prev_p[0] - cur_p[0], prev_p[1] - cur_p[1])
            v2 = (next_p[0] - cur_p[0], next_p[1] - cur_p[1])
            l1, l2 = math.hypot(*v1), math.hypot(*v2)
            if l1 < 1.5 or l2 < 1.5:
                f3.append(f"{p['id']}: tiny cut edge ({min(l1, l2):.2f}mm < 1.5mm) at vertex {i}")
            else:
                cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))
                ang = math.degrees(math.acos(cos_a))
                min_angle_observed = min(min_angle_observed, ang)
                if ang < 30.0:
                    f3.append(f"{p['id']}: acute cut corner {ang:.1f}° (< 30°) at vertex {i}")

        mask, _, _, _ = _rasterize_part_mask(outer, holes, res_mm=0.25)
        _, n_comp = ndimage.label(mask)
        if n_comp != 1:
            f3.append(f"{p['id']}: cut shape breaks into {n_comp} disconnected pieces!")

        for hi, hpoly in enumerate(holes):
            if _polygon_self_intersects(hpoly):
                f3.append(f"{p['id']}: hole {hi} self-intersects!")
            d_ho = _min_distance_poly_to_poly(hpoly, outer)
            min_web_observed = min(min_web_observed, d_ho)
            if d_ho < 4.5:
                f3.append(f"{p['id']}: hole {hi} to outer edge web = {d_ho:.2f}mm (< 4.5mm)")
            for hj in range(hi + 1, len(holes)):
                d_hh = _min_distance_poly_to_poly(hpoly, holes[hj])
                min_web_observed = min(min_web_observed, d_hh)
                if d_hh < 4.5:
                    f3.append(f"{p['id']}: hole {hi} to hole {hj} web = {d_hh:.2f}mm (< 4.5mm)")

        for sl in p.get("slots", []):
            d_so = _min_distance_poly_to_poly([sl["p0_mm"], sl["p1_mm"]], outer)
            if d_so < 3.5:
                f3.append(f"{p['id']}.{sl['id']}: slot too close to outer edge ({d_so:.2f}mm < 3.5mm)")
            for hi, hpoly in enumerate(holes):
                d_sh = _min_distance_poly_to_poly([sl["p0_mm"], sl["p1_mm"]], hpoly)
                if d_sh < 3.5:
                    f3.append(f"{p['id']}.{sl['id']}: slot too close to hole {hi} ({d_sh:.2f}mm < 3.5mm)")

    web_txt = f"{min_web_observed:.2f}mm" if min_web_observed < 1e8 else "N/A (no holes)"
    record("CHECK_03_CUT_MANUFACTURABILITY", "Cut Manufacturability (No Impossible Cuts / Thin Struts)", len(f3) == 0,
           f"All {len(parts)} parts are single connected polygons; min corner={min_angle_observed:.1f}° (>=30°), min web={web_txt} (>=4.5mm).", f3)

    # CHECK 04: Fold Realizability
    f4 = []
    total_folds = 0
    for p in parts:
        outer = p["outer_polygon_mm"]
        holes = p.get("interior_holes_mm", [])
        mask, x0, y0, res = _rasterize_part_mask(outer, holes, res_mm=0.25)
        for fl in p.get("fold_lines", []):
            total_folds += 1
            p0, p1 = fl["p0_mm"], fl["p1_mm"]
            _, max_run = _sample_solid_span_along_line(mask, x0, y0, res, p0, p1)
            req = float(fl.get("min_solid_span_mm", 12.0))
            if max_run < req:
                f4.append(f"{p['id']}.{fl['id']}: longest solid span {max_run:.2f}mm (< {req:.1f}mm)")
            boundaries = [outer] + holes
            for end_name, ep in [("start", p0), ("end", p1)]:
                d_bnd = min(
                    _dist_pt_seg(ep[0], ep[1], b[i][0], b[i][1], b[(i + 1) % len(b)][0], b[(i + 1) % len(b)][1])
                    for b in boundaries for i in range(len(b))
                )
                if d_bnd > 1.0:
                    f4.append(f"{p['id']}.{fl['id']}: blind fold {end_name} ends {d_bnd:.2f}mm inside paper!")
    record("CHECK_04_FOLD_REALIZABILITY", "Fold Realizability (No Blind Creases / Air-Only Folds)", len(f4) == 0,
           f"Verified {total_folds} fold lines: all terminate cleanly on boundaries with solid bridge >= min_span.", f4)

    # CHECK 05: Rigid Origami Isometry & Raised Corbel Clearance
    f5 = []
    kin = manifest.get("kinematics", {})
    mech_type = kin.get("mechanism_type", "diagonal_sliceform_45")
    dihedrals = []
    if mech_type == "diagonal_sliceform_45":
        beta = math.radians(float(kin.get("beta_deg", 45.0)))
        max_ortho_err, min_page_clear = 0.0, 1e9
        for th_deg in [180.0, 150.0, 120.0, 90.0, 60.0, 30.0, 5.0, 0.2]:
            th = math.radians(th_deg)
            uL = np.array([-math.sin(beta) * math.sin(th / 2), math.cos(beta), math.sin(beta) * math.cos(th / 2)])
            uR = np.array([+math.sin(beta) * math.sin(th / 2), math.cos(beta), math.sin(beta) * math.cos(th / 2)])
            gamma = math.pi / 2.0 if abs(math.cos(th / 2)) < 1e-12 else math.atan2(math.cos(beta), -math.sin(beta) * math.cos(th / 2))
            if gamma < 0:
                gamma += math.pi
            v_vec = np.array([0.0, math.cos(gamma), math.sin(gamma)])
            max_ortho_err = max(max_ortho_err, abs(float(np.dot(uL, v_vec))), abs(float(np.dot(uR, v_vec))))
            n_L = np.array([math.cos(th / 2), 0.0, math.sin(th / 2)])
            n_R = np.array([-math.cos(th / 2), 0.0, math.sin(th / 2)])
            min_page_clear = min(min_page_clear, float(np.dot(uR, n_L)), float(np.dot(v_vec, n_L)))
            for ce in kin.get("corbel_ears", []):
                ext, zc, gp = float(ce["corbel_ext_mm"]), float(ce["corbel_z_min_mm"]), float(ce["grid_pos_mm"])
                P_ear = (-ext * uL + gp * uR + zc * v_vec) if ce["family"] == "U" else (gp * uL - ext * uR + zc * v_vec)
                min_page_clear = min(min_page_clear, float(np.dot(P_ear, n_L)), float(np.dot(P_ear, n_R)))
            shear = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(uL, uR))))))
            dihedrals.append(180.0 - shear)
        if max_ortho_err > 1e-6:
            f5.append(f"Sliceform rectangular isometry violated: |u.v|={max_ortho_err:.2e}")
        if min_page_clear < -1e-6:
            f5.append(f"Sliceform corbel/wall dips below folding page: min_dot={min_page_clear:.4f}")
        f5_detail = (
            f"45° Diagonal-Spine Sliceform: |uL.v|=|uR.v|={max_ortho_err:.1e}, "
            f"exact 90.00° square open -> 0.00° coplanar collapsed, min_page_dot={min_page_clear:.4f} (>=0)."
        )
    elif mech_type == "deformable_cylinders_180":
        cyl_layers = sorted(kin.get("cylinder_layers", []), key=lambda l: l["index"])
        if not cyl_layers:
            f5.append("deformable_cylinders_180 requires at least 1 cylinder_layers entry.")
        min_page_clear = 1e9
        max_para_err = 0.0
        for th_deg in [180.0, 150.0, 120.0, 90.0, 60.0, 30.0, 12.0, 0.2]:
            q = math.radians(0.5 * (180.0 - th_deg))
            # Exact Nested Parallelogram Valley-Disc Isometry:
            # Each layer k drum spans [z_base_k + R_k sin q, z_base_k + R_k sin q + H_k];
            # Each recessed valley disc D_k sits parallel to page_L/R at z_D(x) = z_base_k + H_seat_k + |x| tan q
            # strictly inside C_k (R_d < R_k), and layer k+1 sits strictly on/above D_k (z_bot >= z_D(x) for all |x| <= R_{k+1} cos q)!
            z_base = 0.0
            for idx, lay in enumerate(cyl_layers):
                R = float(lay["radius_mm"])
                H = float(lay["height_mm"])
                R_d = float(lay.get("disc_radius_mm", 0.0))
                seat_h = float(lay.get("disc_seat_h_mm", H))
                z_bot = z_base + R * math.sin(q)
                # Signed distance inward from page_L (normal n_L = (+sin q, +cos q)) at (-R cos q, z_bot):
                d_bot = (-R * math.cos(q)) * math.sin(q) + z_bot * math.cos(q)
                min_page_clear = min(min_page_clear, d_bot)
                if R_d > 0.0:
                    if R_d >= R + 0.01:
                        f5.append(f"{lay['code']}: valley disc R_d={R_d:.2f}mm >= drum R={R:.2f}mm -> cannot nest inside drum!")
                    # Valley crease center point (0, z_base + seat_h) clearance to page_L:
                    d_valley = (z_base + seat_h) * math.cos(q)
                    min_page_clear = min(min_page_clear, d_valley)
                    z_base += seat_h
                L_arc = math.pi * R
                L_band = float(lay["band_length_mm"]) - 2.0 * float(lay["slit_overlap_mm"])
                max_para_err = max(max_para_err, abs(L_band - L_arc))
            dihedrals.append(90.0 + math.degrees(q))
        if max_para_err > 0.1:
            f5.append(f"Cylinder band arc-length mismatch: err={max_para_err:.3f}mm (> 0.1mm)")
        if min_page_clear < -1e-6:
            f5.append(f"Cylinder/disc dips below closing page: min_clear={min_page_clear:.4f}mm")
        f5_detail = (
            f"180° Deformable Cylinders ({len(cyl_layers)} developable K=0 shells + nested valley discs): "
            f"arc_err={max_para_err:.3f}mm, min_page_clear={min_page_clear:.3f}mm (>=0), exact 90°->180° fold."
        )
    else:
        f5.append(f"Unsupported mechanism_type '{mech_type}'")
        f5_detail = f"Unsupported mechanism '{mech_type}'."
    record("CHECK_05_RIGID_ISOMETRY", "Zero-Stretch Rigid Origami Isometry (0°–180°)", len(f5) == 0, f5_detail, f5)

    # CHECK 06: Zero Virtual Gears
    f6 = []
    xml_checked = False
    allowed_spine_pairs = [{"spine_neg_x", "spine_pos_x"}, {"spine_back", "spine_front"}]
    if mjcf_path and os.path.exists(mjcf_path):
        xml_checked = True
        root = ET.parse(mjcf_path).getroot()
        eq = root.find("equality")
        if eq is not None:
            for j_eq in eq.findall("joint"):
                if {j_eq.attrib.get("joint1", ""), j_eq.attrib.get("joint2", "")} not in allowed_spine_pairs:
                    f6.append(f"Non-physical virtual gear '<joint name={j_eq.attrib.get('name')}>' found!")
    else:
        f6.append("MuJoCo MJCF XML missing for virtual-gear audit.")
    record("CHECK_06_ZERO_VIRTUAL_GEARS", "Zero Non-Physical Virtual Gears in MuJoCo Model", len(f6) == 0,
           "Audited MuJoCo <equality> block: ZERO artificial gear constraints on pop-up walls." if xml_checked else "Missing MJCF.", f6)

    # CHECK 07: Continuous Monotonic Folding
    f7 = []
    for i in range(len(dihedrals) - 1):
        if dihedrals[i + 1] <= dihedrals[i]:
            f7.append(f"Non-monotonic dihedral jump at step {i}: {dihedrals[i]:.2f}° -> {dihedrals[i+1]:.2f}°")
    if not dihedrals or abs(dihedrals[0] - 90.0) > 0.1 or abs(dihedrals[-1] - 180.0) > 0.5:
        f7.append("Endpoint dihedral mismatch (want 90° open -> 180° closed)")
    max_eq = None
    if sim_report_path and os.path.exists(sim_report_path):
        sim_rep = json.load(open(sim_report_path))
        max_eq = max(row["max_constraint_err_mm"] for row in sim_rep["trajectory"])
        if max_eq > 0.5:
            f7.append(f"MuJoCo kinematic constraint error {max_eq:.3f}mm (> 0.5mm)")
    record("CHECK_07_MONOTONIC_FOLDING", "Continuous Monotonic 0°–180° Folding (Zero Toggle)", len(f7) == 0,
           f"Wall angle sweeps strictly monotonically {dihedrals[0]:.1f}° -> {dihedrals[-1]:.2f}°"
           + (f"; MuJoCo max eq_err={max_eq:.4f}mm." if max_eq is not None else "."), f7)

    # CHECK 08: Collision-Free Spacing, Connectivity & Slit/Half-Slot Bridges
    f8 = []
    if mech_type == "deformable_cylinders_180":
        cyl_layers = sorted(kin.get("cylinder_layers", []), key=lambda l: l["index"])
        slit_list = kin.get("slit_lock_joints", [])
        min_bridge = 1e9
        min_end_margin = 1e9
        min_rad_clear = 1e9
        for lay in cyl_layers:
            if float(lay.get("stabilizer_x_mm", 0.0)) > 0.0:
                R = float(lay["radius_mm"])
                sx = float(lay["stabilizer_x_mm"])
                half_sw = 0.5 * float(lay.get("stabilizer_width_mm", 16.0))
                if sx >= R - 1.0:
                    f8.append(f"{lay['code']}: stabilizer_x={sx:.1f}mm outside drum R={R:.1f}mm!")
                else:
                    y_drum = math.sqrt(R * R - sx * sx)
                    clr = y_drum - half_sw
                    min_rad_clear = min(min_rad_clear, clr)
                    if clr < 4.0:
                        f8.append(f"{lay['code']}: stabilizer clearance to curved drum {clr:.2f}mm (< 4.0mm)")
        for i in range(len(cyl_layers) - 1):
            a, b = cyl_layers[i], cyl_layers[i + 1]
            if float(b["radius_mm"]) >= float(a["radius_mm"]) - 2.0:
                f8.append(f"Concentric tier {b['code']} (R={b['radius_mm']}) not nested inside {a['code']} (R={a['radius_mm']})")
            min_rad_clear = min(min_rad_clear, float(a["radius_mm"]) - float(b["radius_mm"]))
        for slk in slit_list:
            b_min = float(slk["solid_bridge_mm"])
            em = float(slk["end_margin_mm"])
            min_bridge = min(min_bridge, b_min)
            min_end_margin = min(min_end_margin, em)
            if b_min < 4.5:
                f8.append(f"{slk['id']}: vertical slit-lock solid bridge {b_min:.2f}mm (< 4.5mm)")
            if em < 4.5:
                f8.append(f"{slk['id']}: vertical slit-lock end margin {em:.2f}mm (< 4.5mm)")
            if float(slk["slot_width_mm"]) < t_paper + 0.10:
                f8.append(f"{slk['id']}: slit-lock width {slk['slot_width_mm']:.2f}mm too tight for {t_paper}mm cardstock!")
        ovl_txt = ""
        if sim_report_path and os.path.exists(sim_report_path):
            sim_rep = json.load(open(sim_report_path))
            fv = sim_rep.get("folded_verification", {})
            if "max_layer_interpenetration_mm" in fv:
                max_ovl = float(fv["max_layer_interpenetration_mm"])
                ovl_txt = f", max layer overlap={max_ovl:.2f}mm (<1.0mm)"
                if max_ovl > 1.0:
                    f8.append(f"MuJoCo inter-layer slicing/overlap {max_ovl:.2f}mm exceeds 1.0mm limit!")
        record("CHECK_08_COLLISION_FREE", "Collision-Free Concentric Cylinders, Disjoint Stacking & Slit-Lock Bridges", len(f8) == 0,
               f"{len(cyl_layers)} Concentric Deformable Cylinders ({len(slit_list)} slit-locks): "
               f"min radial clearance={min_rad_clear:.1f}mm, min bridge={min_bridge:.1f}mm, end margin={min_end_margin:.1f}mm{ovl_txt}.", f8)
    else:
        u_vs = sorted(kin.get("u_slice_v_mm", []))
        v_us = sorted(kin.get("v_slice_u_mm", []))
        gaps = [u_vs[i + 1] - u_vs[i] for i in range(len(u_vs) - 1)] + [v_us[i + 1] - v_us[i] for i in range(len(v_us) - 1)]
        min_gap = min(gaps) if gaps else 0.0
        if min_gap < 10.0 * t_paper:
            f8.append(f"Sliceform bay spacing {min_gap:.2f}mm too narrow!")
        hs_list = kin.get("half_slot_intersections", [])
        min_bridge = 1e9
        min_end_margin = 1e9
        slice_ids = [p["id"] for p in parts if not p.get("is_base_sheet")]
        adj = {sid: set() for sid in slice_ids}
        for hs in hs_list:
            adj.setdefault(hs["u_code"], set()).add(hs["v_code"])
            adj.setdefault(hs["v_code"], set()).add(hs["u_code"])
            b_min = min(float(hs["u_solid_bridge_mm"]), float(hs["v_solid_bridge_mm"]))
            min_bridge = min(min_bridge, b_min)
            if b_min < 4.5:
                f8.append(f"{hs['id']}: solid half-slot bridge {b_min:.2f}mm (< 4.5mm fragile!)")
            if "u_end_margin_mm" in hs and "v_end_margin_mm" in hs:
                em = min(float(hs["u_end_margin_mm"]), float(hs["v_end_margin_mm"]))
                min_end_margin = min(min_end_margin, em)
                if em < 4.5:
                    f8.append(f"{hs['id']}: half-slot end margin {em:.2f}mm (< 4.5mm fragile chord tip!)")
            if float(hs["slot_width_mm"]) < t_paper + 0.10:
                f8.append(f"{hs['id']}: half-slot width {hs['slot_width_mm']:.2f}mm too tight for {t_paper}mm cardstock!")
        if slice_ids:
            seen = {slice_ids[0]}
            q = [slice_ids[0]]
            while q:
                cur = q.pop(0)
                for nxt in adj.get(cur, ()):
                    if nxt not in seen:
                        seen.add(nxt)
                        q.append(nxt)
            if len(seen) != len(slice_ids):
                f8.append(f"Sliceform graph disconnected: reached {len(seen)}/{len(slice_ids)} slices!")
        nu, nv = len(u_vs), len(v_us)
        em_txt = f", min end margin={min_end_margin:.2f}mm" if min_end_margin < 1e8 else ""
        record("CHECK_08_COLLISION_FREE", "Collision-Free Slice Spacing, Connectivity & Half-Slot Bridges", len(f8) == 0,
               f"{nu}x{nv} Sliceform ({len(hs_list)} half-slots, connected): min bay gap={min_gap:.1f}mm >> {t_paper:.2f}mm, min bridge={min_bridge:.2f}mm{em_txt} (>=4.5mm).", f8)

    # CHECK 09: Folded Envelope Containment
    f9 = []
    r_lim = float(env["folded_r_max_mm"])
    lat_min_lim = float(env.get("folded_lat_min_mm", env["folded_y_min_mm"]))
    lat_max_lim = float(env.get("folded_lat_max_mm", env["folded_y_max_mm"]))
    ana = manifest.get("analytical_folded_extents_mm", {})
    if ana:
        if float(ana["max_r_mm"]) > r_lim:
            f9.append(f"Analytical folded r_max={ana['max_r_mm']:.2f}mm exceeds {r_lim}mm!")
        if float(ana.get("min_lat_mm", ana["min_y_mm"])) < lat_min_lim or float(ana.get("max_lat_mm", ana["max_y_mm"])) > lat_max_lim:
            f9.append("Analytical folded lateral extent exceeds envelope!")
    sim_txt = ""
    if sim_report_path and os.path.exists(sim_report_path):
        sim_rep = json.load(open(sim_report_path))
        fv = sim_rep["folded_verification"]
        sf = fv["simulated_folded_extents_mm"]
        if float(sf["max_r_from_spine_mm"]) > r_lim:
            f9.append(f"MuJoCo folded r_max={sf['max_r_from_spine_mm']:.2f}mm exceeds {r_lim}mm!")
        s_min = float(sf.get("min_lat_mm", sf["min_y_mm"]))
        s_max = float(sf.get("max_lat_mm", sf["max_y_mm"]))
        if s_min < lat_min_lim or s_max > lat_max_lim:
            f9.append(f"MuJoCo folded Y=[{s_min:.2f}, {s_max:.2f}] exceeds [{lat_min_lim}, {lat_max_lim}]mm!")
        cov_txt = ""
        if "min_cover_clearance_mm" in fv:
            min_cov = float(fv["min_cover_clearance_mm"])
            cov_txt = f", min_cover_clr={min_cov:+.2f}mm (>0)"
            if min_cov < 0.0:
                f9.append(f"MuJoCo piece penetrates outer card cover envelope: min_cover_clearance={min_cov:+.3f}mm (< 0.0mm)!")
        sim_txt = f" | MuJoCo: r_max={sf['max_r_from_spine_mm']:.2f}mm (margin {fv['r_margin_mm']:.2f}mm), Y=[{s_min:.1f}, {s_max:.1f}]mm (margin {fv['y_margin_mm']:.2f}mm){cov_txt}"
    record("CHECK_09_FOLDED_A4_ENVELOPE", "Folded Envelope Containment (0° Closed)", len(f9) == 0,
           f"Envelope: r <= {r_lim:.1f}mm, Y in [{lat_min_lim:.1f}, {lat_max_lim:.1f}]mm{sim_txt}", f9)

    # CHECK 10: Printable Sheet Margin & Non-Overlap
    f10 = []
    by_sheet: Dict[int, List[dict]] = {}
    for p in parts:
        if p.get("is_base_sheet", False):
            continue
        by_sheet.setdefault(int(p["sheet_num"]), []).append(p)
        sw, sh = p["sheet_size_mm"]
        bx0, by0, bx1, by1 = p["sheet_bbox_mm"]
        if bx0 < 5.0 or by0 < 5.0 or bx1 > sw - 5.0 or by1 > sh - 5.0:
            f10.append(f"Sheet {p['sheet_num']} part {p['id']}: bbox {[bx0, by0, bx1, by1]} violates 5mm margin on {sw}x{sh}mm")
    for snum, plist in by_sheet.items():
        for i in range(len(plist)):
            for j in range(i + 1, len(plist)):
                a, b = plist[i]["sheet_bbox_mm"], plist[j]["sheet_bbox_mm"]
                if not (a[2] + 2.0 <= b[0] or b[2] + 2.0 <= a[0] or a[3] + 2.0 <= b[1] or b[3] + 2.0 <= a[1]):
                    f10.append(f"Sheet {snum}: parts '{plist[i]['id']}' and '{plist[j]['id']}' overlap or closer than 2mm!")
    record("CHECK_10_CUTOUT_SHEET_FIT", "Printable A4 Sheet Margin & Non-Overlap Check", len(f10) == 0,
           f"Verified {sum(len(v) for v in by_sheet.values())} cutout parts across {len(by_sheet)} part sheets (>=5mm margin, >=2mm spacing).", f10)

    # CHECK 11: Real 6-DOF MuJoCo Contact-Physics Verification
    f11 = []
    c11_detail = "Missing tab_slot_contact_report.json."
    if contact_report_path and os.path.exists(contact_report_path):
        crep = json.load(open(contact_report_path))
        sj = crep.get("single_joint_tests", {})
        ta = sj.get("test_a_pullout", {})
        tb = sj.get("test_b_shear", {})
        tc = sj.get("test_c_halfslot_shear", {})
        td = crep.get("contact_driven_sliceform_test", {})
        te = sj.get("test_e_unbacked_flat_keyed_lhook")
        tf = sj.get("test_f_notched_spine_core_vertical")
        tg = sj.get("test_g_nobend_mounting_witness")
        th = sj.get("test_h_whole_disc_twist_witness")
        if not ta.get("passed", False):
            f11.append(f"TEST A (Pull-Out 0.50N) FAILED: dz={ta.get('vertical_displacement_mm')}mm")
        if not tb.get("passed", False):
            f11.append(f"TEST B (Shear Capture) FAILED: {tb.get('directions')}")
        if not tc.get("passed", False):
            f11.append(f"TEST C (Half-Slot Shear) FAILED: {tc}")
        if not td.get("passed", False):
            f11.append(f"TEST D (2x2 Contact Lift) FAILED: {td}")
        if not tg or not tg.get("passed", False):
            f11.append(f"TEST G (Zero-Bend Zero-Penetration Mounting Witness Replay) FAILED or missing: {tg}")
        else:
            for wr in tg.get("results", []):
                if int(wr.get("drop_contacts", 1)) != 0 or int(wr.get("slide_contacts", 1)) != 0 or int(wr.get("fold_contacts", 0)) != 0:
                    f11.append(f"TEST G SOLID PENETRATION on {wr.get('sample_tab_id')}: {wr}")
        extra_txt = f" No-Bend Witness={tg.get('archetypes_verified', 0)} archetype(s) 0-contact drop+slide+fold PASS." if tg else ""
        if mech_type == "deformable_cylinders_180":
            if not te or not te.get("passed", False):
                f11.append(f"TEST E (Unbacked Flat Keyed L-Hook 0.50N) FAILED or missing: {te}")
            if not tf or not tf.get("passed", False):
                f11.append(f"TEST F (Notched Spine Core +-3.50N) FAILED or missing: {tf}")
            if not th or not th.get("passed", False):
                f11.append(f"TEST H (Whole-Disc Closed-Cylinder Twist-Lock Witness) FAILED or missing: {th}")
            if te and tf and th:
                extra_txt += (
                    f" Unbacked Flat Hook dz={te.get('pullout_disp_mm', 0):+.3f}mm @ 0.50N; "
                    f"Notched Core dz=({tf.get('dz_up_mm', 0):+.3f},{tf.get('dz_down_mm', 0):+.3f})mm @ +-3.50N; "
                    f"Whole-Disc Twist Witness={th.get('discs_verified', 0)} disc(s) 0-contact drop+twist PASS."
                )
        c11_detail = (
            f"6-DOF Contacts (ZERO <connect>): Bayonet L-Hook dz={ta.get('vertical_displacement_mm', 0):+.3f}mm @ 0.50N; "
            f"Half-slot shear {tc.get('open_angle_deg', 90):.1f}°->{tc.get('min_shear_deg', 0):.1f}°->{tc.get('reopen_angle_deg', 90):.1f}°; "
            f"2x2 contact fold {td.get('start_shear_deg', 90):.1f}°->{td.get('folded_shear_deg', 0):.1f}°->{td.get('reopened_shear_deg', 90):.1f}° "
            f"(max_ncon={td.get('max_active_contacts', 0)}).{extra_txt}"
        )
    else:
        f11.append("6-DOF MuJoCo contact physics report not provided or missing.")
    record("CHECK_11_MUJOCO_TAB_SLOT_CONTACTS", "MuJoCo 6-DOF Real Contact-Physics Verification", len(f11) == 0, c11_detail, f11)

    # CHECK 12: Full-Card Assembly Solid-Non-Penetration Witness — EXECUTED LIVE DIRECTLY IN THE CHECKER!
    # Extracts ACTUAL 2-sided cutout shapes directly from the generated PDF (when `card_paths` is available) and
    # replays `manifest["assembly_witness"]` in real-collision MuJoCo (zero moving-through-solids, zero unpermitted folds!).
    f12 = []
    with tempfile.TemporaryDirectory(prefix="physreal_check12_") as tmp_sim_dir:
        ti = verify_full_card_assembly_witness(manifest, tmp_sim_dir, renders_dir=None, quiet=True, paths=card_paths)
    if not ti.get("passed", False):
        f12.append(
            f"LIVE CHECKER SOLID-COLLISION REPLAY FAILED: contacts={ti.get('total_solid_contacts')}, "
            f"max_pen={ti.get('max_solid_penetration_mm')}mm, sample={ti.get('sample_collisions', [])[:2]}"
        )
    if ti.get("geometry_source") == "actual_pdf_300dpi" and not ti.get("pdf_duplex_ok", False):
        f12.append(f"2-SIDED DUPLEX PDF DEFECT: {ti.get('pdf_duplex_errors')}")
    if int(ti.get("total_solid_contacts", 1)) != 0 or float(ti.get("max_solid_penetration_mm", 1.0)) > 0.0:
        f12.append(
            f"MOVING THROUGH SOLIDS DISALLOWED: {ti.get('total_solid_contacts')} inter-part solid contact(s), "
            f"max_pen={ti.get('max_solid_penetration_mm')}mm!"
        )
    if not ti.get("all_folds_permitted", False):
        f12.append(f"UNPERMITTED FOLDS USED (folding allowed ONLY at declared fold lines): {ti.get('unpermitted_folds')}")
    if not ti.get("continuous_ok", False):
        f12.append(f"DISCONTINUOUS / TELEPORTING ASSEMBLY: {ti.get('continuity_errors')}")
    if not ti.get("causal_entry_ok", False):
        f12.append(f"CAUSALLY INCONSISTENT ENTRY (part spawned inside existing assembly): {ti.get('causal_entry_errors')}")
    if not ti.get("final_seated_ok", False):
        f12.append(f"INCOMPLETE ASSEMBLY (parts/tabs not at final locked pose): {ti.get('final_pose_errors')}")
    if not ti.get("mechanically_connected", False):
        f12.append(f"INCOMPLETE ASSEMBLY (unattached floating part(s)): {ti.get('disconnected_parts')}")
    if float(ti.get("max_substep_mm", 99.0)) > 0.15:
        f12.append(f"Anti-tunneling step too coarse: max_substep_mm={ti.get('max_substep_mm')}mm (> 0.15mm)")
    if int(ti.get("parts_verified", 0)) != len(parts):
        f12.append(f"Incomplete card assembly: verified {ti.get('parts_verified')}/{len(parts)} parts!")
    # Cross-check cached contact report if provided
    if contact_report_path and os.path.exists(contact_report_path):
        crep = json.load(open(contact_report_path))
        ti_rep = crep.get("single_joint_tests", {}).get("test_i_full_card_assembly_witness")
        if not ti_rep or not ti_rep.get("passed", False):
            f12.append("Saved contact report TEST I missing or failed.")
    src_lbl = (
        f"ACTUAL 2-SIDED PDF ({ti.get('pdf_pages', 0)}p, back_cov>={ti.get('pdf_min_back_coverage_pct', 0):.1f}%)"
        if ti.get("geometry_source") == "actual_pdf_300dpi"
        else "manifest"
    )
    c12_detail = (
        f"Live checker MuJoCo replay [{src_lbl}] ({ti.get('total_substeps', 0)} substeps <= {ti.get('max_substep_mm', 0):.2f}mm): "
        f"solid_contacts={ti.get('total_solid_contacts')}, max_pen={ti.get('max_solid_penetration_mm', 0):.4f}mm, "
        f"continuous={ti.get('continuous_ok')}, causal_entry={ti.get('causal_entry_ok')}, "
        f"connected={ti.get('connected_parts')}/{ti.get('total_parts')}, seated={ti.get('final_seated_ok')}, "
        f"permitted_folds_only={ti.get('all_folds_permitted')}."
    )
    record("CHECK_12_ASSEMBLY_SOLID_NONPENETRATION", "Full-Card Assembly Zero Solid-Through-Solid Witness (Live PDF Checker)", len(f12) == 0, c12_detail, f12)

    all_passed = all(r["passed"] for r in results)
    return {
        "schema_version": "2.0",
        "card_id": manifest.get("card_id", "unknown"),
        "design_name": manifest.get("design_name", "Unnamed"),
        "all_passed": all_passed,
        "passed_count": sum(1 for r in results if r["passed"]),
        "total_checks": len(results),
        "checks": results,
    }


def validate_card(paths: CardPaths, verbose: bool = True) -> dict:
    with open(paths.manifest_path, "r") as f:
        manifest = json.load(f)
    report = validate_manifest_dict(
        manifest,
        mjcf_path=paths.mjcf_path,
        sim_report_path=paths.sim_report_path,
        contact_report_path=paths.contact_report_path,
        card_paths=paths,
    )
    with open(paths.realizability_report_path, "w") as f:
        json.dump(report, f, indent=2)
    if verbose:
        print_report(report)
    return report


def print_report(report: dict):
    print(f"\n=== PHYSICAL REALIZABILITY VALIDATION [{report['card_id']}]: {report['design_name']} ===")
    for chk in report["checks"]:
        tag = "PASS" if chk["passed"] else "FAIL"
        print(f"  [{tag}] {chk['check_id']:32s} | {chk['details']}")
        for fail in chk["failures"]:
            print(f"         -> ERROR: {fail}")
    verdict = "REALIZABLE" if report["all_passed"] else "NOT REALIZABLE"
    print(f"\nOVERALL RESULT [{report['card_id']}]: {report['passed_count']}/{report['total_checks']} CHECKS PASSED -> {verdict}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Uniform 11-check physical realizability validator (popup_card.v2).")
    ap.add_argument("manifest", help="Path to build/design_manifest.json")
    ap.add_argument("--mjcf", default=None)
    ap.add_argument("--sim-report", default=None)
    ap.add_argument("--contact-report", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    with open(args.manifest, "r") as f:
        m = json.load(f)
    rep = validate_manifest_dict(m, args.mjcf, args.sim_report, args.contact_report)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rep, f, indent=2)
    print_report(rep)
    sys.exit(0 if rep["all_passed"] else 1)
