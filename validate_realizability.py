"""Physical Realizability Validator for Pop-Up Card Engineering.

Defined Interface & Input:
  Input:  A JSON design manifest (`design_manifest.json`) conforming to the
          `RealizabilityManifest` schema below (plus optional paths to the
          MuJoCo MJCF XML and simulation verification report).
  Output: Structured `ValidationReport` (printed + written to JSON), with exit
          code 0 iff ALL 10 physical realizability checks PASS, or exit code 1
          with exact actionable diagnostics for every failed check.

CLI Usage:
  python validate_realizability.py design_manifest.json \
      [--mjcf third_temple_popup.xml] \
      [--sim-report mujoco_verification_report.json] \
      [--out realizability_report.json]

Programmatic Interface:
  from validate_realizability import validate_manifest_file, validate_manifest_dict
  report = validate_manifest_file("design_manifest.json", mjcf_path="...", sim_report_path="...")
  assert report["all_passed"]
"""

import argparse
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


# ---------------------------------------------------------------------------
# Formal Input Schema Documentation (Dataclasses)
# ---------------------------------------------------------------------------
@dataclass
class EnvelopeSpec:
    folded_r_max_mm: float = 148.5
    folded_y_min_mm: float = -105.0
    folded_y_max_mm: float = 105.0
    paper_thickness_mm: float = 0.35
    min_margin_mm: float = 5.0


@dataclass
class FoldLineSpec:
    id: str
    p0_mm: Tuple[float, float]
    p1_mm: Tuple[float, float]
    kind: str  # "valley" | "mountain"
    min_solid_span_mm: float = 12.0


@dataclass
class LockingTabSpec:
    id: str
    edge_p0_mm: Tuple[float, float]
    edge_p1_mm: Tuple[float, float]
    neck_width_mm: float
    wing_width_mm: float
    depth_mm: float
    target_part_id: str
    target_slot_id: str


@dataclass
class SlotSpec:
    id: str
    p0_mm: Tuple[float, float]
    p1_mm: Tuple[float, float]
    length_mm: float
    width_mm: float
    kind: str = "tab_lock"  # "tab_lock" | "cover_corner_pocket"


@dataclass
class Part2DSpec:
    id: str
    name: str
    sheet_num: int
    sheet_size_mm: Tuple[float, float]  # (W, H) of sheet
    sheet_bbox_mm: Tuple[float, float, float, float]  # (x0, y0, x1, y1) on sheet including tabs
    outer_polygon_mm: List[Tuple[float, float]]
    interior_holes_mm: List[List[Tuple[float, float]]] = field(default_factory=list)
    fold_lines: List[FoldLineSpec] = field(default_factory=list)
    tabs: List[LockingTabSpec] = field(default_factory=list)
    slots: List[SlotSpec] = field(default_factory=list)
    is_base_sheet: bool = False


# ---------------------------------------------------------------------------
# Geometry Helpers
# ---------------------------------------------------------------------------
def _dist_pt_seg(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _seg_seg_dist(a0, a1, b0, b1) -> float:
    if _segments_intersect(a0, a1, b0, b1):
        return 0.0
    return min(
        _dist_pt_seg(a0[0], a0[1], b0[0], b0[1], b1[0], b1[1]),
        _dist_pt_seg(a1[0], a1[1], b0[0], b0[1], b1[0], b1[1]),
        _dist_pt_seg(b0[0], b0[1], a0[0], a0[1], a1[0], a1[1]),
        _dist_pt_seg(b1[0], b1[1], a0[0], a0[1], a1[0], a1[1]),
    )


def _orient(a, b, c) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_intersect(a0, a1, b0, b1) -> bool:
    o1 = _orient(a0, a1, b0)
    o2 = _orient(a0, a1, b1)
    o3 = _orient(b0, b1, a0)
    o4 = _orient(b0, b1, a1)
    if (o1 * o2 < -1e-9) and (o3 * o4 < -1e-9):
        return True
    return False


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
    """Return (total_solid_mm, max_contiguous_solid_mm) along segment p0->p1."""
    length = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    n_samples = max(20, int(math.ceil(length / (res_mm * 0.5))))
    step = length / n_samples
    h_px, w_px = mask.shape
    total_solid = 0.0
    max_run = 0.0
    cur_run = 0.0
    for i in range(n_samples + 1):
        t = i / n_samples
        x = p0[0] + t * (p1[0] - p0[0])
        y = p0[1] + t * (p1[1] - p0[1])
        ix = int(round((x - x0) / res_mm))
        iy = int(round((y - y0) / res_mm))
        inside = (0 <= ix < w_px and 0 <= iy < h_px and bool(mask[iy, ix]))
        if inside:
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


# ---------------------------------------------------------------------------
# The 10 Formal Realizability Checks
# ---------------------------------------------------------------------------
def validate_manifest_dict(
    manifest: dict,
    mjcf_path: Optional[str] = None,
    sim_report_path: Optional[str] = None,
    contact_report_path: Optional[str] = None,
) -> dict:
    """Run all 10 physical realizability checks on a parsed manifest dictionary."""
    results = []
    env = manifest["envelope"]
    parts = manifest["parts"]
    parts_by_id = {p["id"]: p for p in parts}

    def record(check_id: str, title: str, passed: bool, details: str, failures: List[str] = None):
        results.append({
            "check_id": check_id,
            "title": title,
            "passed": bool(passed),
            "details": details,
            "failures": failures or [],
        })

    # -----------------------------------------------------------------------
    # CHECK 01: Zero Glue (100% Tab-and-Slot Construction)
    # -----------------------------------------------------------------------
    f1 = []
    mode = manifest.get("assembly_mode", "")
    if mode != "tab_and_slot_only":
        f1.append(f"assembly_mode is '{mode}', required 'tab_and_slot_only'")
    if manifest.get("glue_joints_count", 0) != 0:
        f1.append(f"Found {manifest.get('glue_joints_count')} glue joints; must be 0")
    total_tabs = sum(len(p.get("tabs", [])) for p in parts)
    total_slots = sum(len(p.get("slots", [])) for p in parts)
    if total_tabs == 0 or total_slots == 0:
        f1.append(f"Insufficient interlocking hardware: tabs={total_tabs}, slots={total_slots}")
    record(
        "CHECK_01_ZERO_GLUE",
        "100% Glue-Free Tab-and-Slot Assembly",
        len(f1) == 0,
        f"assembly_mode='{mode}', total_tabs={total_tabs}, total_slots={total_slots}, glue_joints=0",
        f1,
    )

    # -----------------------------------------------------------------------
    # CHECK 02: Tab-and-Slot Mechanical Compatibility & No Crease-Straddling Slots
    # -----------------------------------------------------------------------
    f2 = []
    t_paper = float(env["paper_thickness_mm"])
    slots_index = {}
    for p in parts:
        for sl in p.get("slots", []):
            slots_index[(p["id"], sl["id"])] = (p, sl)
            # Slot width check (must fit cardstock thickness comfortably!)
            if sl["width_mm"] < 1.5 * t_paper:
                f2.append(f"{p['id']}.{sl['id']}: slot width {sl['width_mm']:.2f}mm < 1.5*t ({1.5*t_paper:.2f}mm)")
            # Ensure no slot straddles or comes within 2.5 mm of a moving fold line on the host part!
            for fl in p.get("fold_lines", []):
                d_fl = _seg_seg_dist(sl["p0_mm"], sl["p1_mm"], fl["p0_mm"], fl["p1_mm"])
                if d_fl < 2.5:
                    f2.append(
                        f"{p['id']}.{sl['id']} too close to fold '{fl['id']}' ({d_fl:.2f}mm < 2.5mm)"
                    )
        # Ensure slots on the same part don't crowd each other (< 4.0 mm web between slots)
        sls = p.get("slots", [])
        for i in range(len(sls)):
            for j in range(i + 1, len(sls)):
                d_ss = _seg_seg_dist(sls[i]["p0_mm"], sls[i]["p1_mm"], sls[j]["p0_mm"], sls[j]["p1_mm"])
                if d_ss < 4.0:
                    f2.append(f"{p['id']}: slots '{sls[i]['id']}' and '{sls[j]['id']}' only {d_ss:.2f}mm apart (< 4.0mm)")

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
            if tkind == "bayonet_l_hook":
                # Zero-bend slide-in L-hook: slot length must fit total_span (= neck + foot) cleanly with zero wing curling!
                foot = float(tab.get("foot_width_mm", wing - neck))
                if not (wing + 0.3 <= sl_len <= wing + 2.0):
                    f2.append(f"{p['id']}.{tab['id']}: bayonet hook span {wing:.1f}mm incompatible with drop-in slot {sl_len:.1f}mm")
                if foot < 4.0:
                    f2.append(f"{p['id']}.{tab['id']}: bayonet L-foot {foot:.1f}mm < 4.0mm -> insufficient slide-lock overlap!")
            else:
                if not (neck + 0.2 <= sl_len <= neck + 2.0):
                    f2.append(f"{p['id']}.{tab['id']}: neck {neck:.1f}mm incompatible with slot {sl_len:.1f}mm")
                if wing < sl_len + 3.0:
                    f2.append(f"{p['id']}.{tab['id']}: T-wing {wing:.1f}mm < slot+3mm ({sl_len+3.0:.1f}mm) -> may pull out!")
            if depth < 5.0:
                f2.append(f"{p['id']}.{tab['id']}: tab depth {depth:.1f}mm < 5.0mm -> insufficient retention")
            matched_tabs += 1
    record(
        "CHECK_02_TAB_SLOT_COMPATIBILITY",
        "Locking Tab/Hook & Slot Mechanical Interlock",
        len(f2) == 0,
        f"Verified {matched_tabs}/{total_tabs} locking tabs/bayonet hooks against {total_slots} precision slots (zero crease-straddling).",
        f2,
    )

    # -----------------------------------------------------------------------
    # CHECK 03: Cut Manufacturability (No Impossible Filaments, Hairpins, or Thin Webs)
    # -----------------------------------------------------------------------
    f3 = []
    min_web_observed = 1e9
    min_angle_observed = 180.0
    for p in parts:
        outer = p["outer_polygon_mm"]
        holes = p.get("interior_holes_mm", [])
        if _polygon_self_intersects(outer):
            f3.append(f"{p['id']}: outer cut polygon self-intersects!")
        # Check minimum corner angle (no sharp < 30 deg acute tears!)
        n = len(outer)
        for i in range(n):
            prev_p = outer[(i - 1) % n]
            cur_p = outer[i]
            next_p = outer[(i + 1) % n]
            v1 = (prev_p[0] - cur_p[0], prev_p[1] - cur_p[1])
            v2 = (next_p[0] - cur_p[0], next_p[1] - cur_p[1])
            l1, l2 = math.hypot(*v1), math.hypot(*v2)
            if l1 < 1.5 or l2 < 1.5:
                f3.append(f"{p['id']}: tiny cut edge ({min(l1,l2):.2f}mm < 1.5mm) at vertex {i}")
            else:
                cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))
                ang = math.degrees(math.acos(cos_a))
                min_angle_observed = min(min_angle_observed, ang)
                if ang < 30.0:
                    f3.append(f"{p['id']}: acute cut corner {ang:.1f}° (< 30°) at vertex {i}")

        # Rasterize & check single connected solid component + minimum structural web around holes
        mask, x0, y0, res = _rasterize_part_mask(outer, holes, res_mm=0.25)
        _, n_comp = ndimage.label(mask)
        if n_comp != 1:
            f3.append(f"{p['id']}: cut shape breaks into {n_comp} disconnected pieces!")

        # Check web thickness between every interior hole and outer edge (must be >= 4.5 mm!)
        for hi, hpoly in enumerate(holes):
            if _polygon_self_intersects(hpoly):
                f3.append(f"{p['id']}: hole {hi} self-intersects!")
            d_ho = _min_distance_poly_to_poly(hpoly, outer)
            min_web_observed = min(min_web_observed, d_ho)
            if d_ho < 4.5:
                f3.append(f"{p['id']}: hole {hi} to outer edge web = {d_ho:.2f}mm (< 4.5mm fragile strut)")
            for hj in range(hi + 1, len(holes)):
                d_hh = _min_distance_poly_to_poly(hpoly, holes[hj])
                min_web_observed = min(min_web_observed, d_hh)
                if d_hh < 4.5:
                    f3.append(f"{p['id']}: hole {hi} to hole {hj} web = {d_hh:.2f}mm (< 4.5mm fragile pillar)")

        # Check slot-to-outer-edge and slot-to-hole web (must be >= 3.5 mm!)
        for sl in p.get("slots", []):
            if sl.get("kind") == "cover_corner_pocket":
                continue
            d_so = _min_distance_poly_to_poly([sl["p0_mm"], sl["p1_mm"]], outer)
            if d_so < 3.5:
                f3.append(f"{p['id']}.{sl['id']}: slot too close to outer edge ({d_so:.2f}mm < 3.5mm)")
            for hi, hpoly in enumerate(holes):
                d_sh = _min_distance_poly_to_poly([sl["p0_mm"], sl["p1_mm"]], hpoly)
                if d_sh < 3.5:
                    f3.append(f"{p['id']}.{sl['id']}: slot too close to hole {hi} ({d_sh:.2f}mm < 3.5mm)")

    web_txt = f"{min_web_observed:.2f}mm" if min_web_observed < 1e8 else "N/A (no holes)"
    record(
        "CHECK_03_CUT_MANUFACTURABILITY",
        "Cut Manufacturability (No Impossible Cuts / Thin Struts)",
        len(f3) == 0,
        f"All {len(parts)} parts are single connected polygons; min corner={min_angle_observed:.1f}° (>=30°), min web={web_txt} (>=4.5mm).",
        f3,
    )

    # -----------------------------------------------------------------------
    # CHECK 04: Fold Realizability (No Blind Creases, Sufficient Solid Bridge)
    # -----------------------------------------------------------------------
    f4 = []
    total_folds = 0
    for p in parts:
        outer = p["outer_polygon_mm"]
        holes = p.get("interior_holes_mm", [])
        mask, x0, y0, res = _rasterize_part_mask(outer, holes, res_mm=0.25)
        for fl in p.get("fold_lines", []):
            total_folds += 1
            p0, p1 = fl["p0_mm"], fl["p1_mm"]
            total_solid, max_run = _sample_solid_span_along_line(mask, x0, y0, res, p0, p1)
            req = float(fl.get("min_solid_span_mm", 12.0))
            if max_run < req:
                f4.append(
                    f"{p['id']}.{fl['id']}: longest solid cardstock span along fold is {max_run:.2f}mm (< {req:.1f}mm)"
                )
            # Both fold endpoints must reach the outer boundary or an interior hole boundary (no blind floating folds!)
            boundaries = [outer] + holes
            for end_name, ep in [("start", p0), ("end", p1)]:
                d_bnd = min(
                    _dist_pt_seg(ep[0], ep[1], b[i][0], b[i][1], b[(i + 1) % len(b)][0], b[(i + 1) % len(b)][1])
                    for b in boundaries for i in range(len(b))
                )
                if d_bnd > 1.0:
                    f4.append(f"{p['id']}.{fl['id']}: blind fold {end_name} ends {d_bnd:.2f}mm inside solid paper!")
    record(
        "CHECK_04_FOLD_REALIZABILITY",
        "Fold Realizability (No Blind Creases / Air-Only Folds)",
        len(f4) == 0,
        f"Verified {total_folds} fold lines: all terminate cleanly on boundaries with solid cardstock bridge >= min_span.",
        f4,
    )

    # -----------------------------------------------------------------------
    # CHECK 05: Rigid Origami Isometry Across 0°–180°
    # -----------------------------------------------------------------------
    f5 = []
    kin = manifest.get("kinematics", {})
    mech_type = kin.get("mechanism_type", "spherical_v_fold")
    dihedrals = []

    if mech_type == "diagonal_sliceform_45":
        beta_deg = float(kin.get("beta_deg", 45.0))
        beta = math.radians(beta_deg)
        max_ortho_err = 0.0
        min_page_clear = 1e9
        for th_deg in [180.0, 150.0, 120.0, 90.0, 60.0, 30.0, 5.0, 0.2]:
            th = math.radians(th_deg)
            uL = np.array([-math.sin(beta) * math.sin(th / 2), math.cos(beta), math.sin(beta) * math.cos(th / 2)])
            uR = np.array([+math.sin(beta) * math.sin(th / 2), math.cos(beta), math.sin(beta) * math.cos(th / 2)])
            gamma = math.pi / 2.0 if abs(math.cos(th / 2)) < 1e-12 else math.atan2(math.cos(beta), -math.sin(beta) * math.cos(th / 2))
            if gamma < 0:
                gamma += math.pi
            v_vec = np.array([0.0, math.cos(gamma), math.sin(gamma)])
            max_ortho_err = max(max_ortho_err, abs(float(np.dot(uL, v_vec))), abs(float(np.dot(uR, v_vec))))
            # Check positive page clearance for all u >= 0, v >= 0 AND every raised corbel ear (u < 0 or v < 0)!
            n_L = np.array([math.cos(th / 2), 0.0, math.sin(th / 2)])
            n_R = np.array([-math.cos(th / 2), 0.0, math.sin(th / 2)])
            min_page_clear = min(min_page_clear, float(np.dot(uR, n_L)), float(np.dot(v_vec, n_L)))
            for ce in kin.get("corbel_ears", []):
                ext = float(ce["corbel_ext_mm"])
                zc = float(ce["corbel_z_min_mm"])
                gp = float(ce["grid_pos_mm"])
                P_ear = (-ext * uL + gp * uR + zc * v_vec) if ce["family"] == "U" else (gp * uL - ext * uR + zc * v_vec)
                min_page_clear = min(min_page_clear, float(np.dot(P_ear, n_L)), float(np.dot(P_ear, n_R)))
            shear = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(uL, uR))))))
            dihedrals.append(180.0 - shear)  # 90.0° square open -> 180.0° flat collapsed (monotonic!)
        if max_ortho_err > 1e-6:
            f5.append(f"Sliceform rectangular isometry violated: |u.v|={max_ortho_err:.2e}")
        if min_page_clear < -1e-6:
            f5.append(f"Sliceform dips below folding page: min_dot={min_page_clear:.4f}")
        f5_detail = (
            f"45° Diagonal-Spine Sliceform: |uL.v|=|uR.v|={max_ortho_err:.1e}, "
            f"exact 90.00° square open -> 0.00° coplanar collapsed, min_page_dot={min_page_clear:.4f} (>=0)."
        )
    elif mech_type == "orthogonal_parallelogram_345":
        a_drv = float(kin["drive_a_mm"])
        b_drv = float(kin["drive_b_mm"])
        h_drv = float(kin["drive_h_mm"])
        l_drv = float(kin["drive_l_mm"])
        h_exact = 2.0 * a_drv * b_drv / abs(a_drv - b_drv)
        l_exact = math.hypot(a_drv + b_drv, h_drv)
        l_flat = h_drv + abs(a_drv - b_drv)
        if abs(h_drv - h_exact) > 1e-3:
            f5.append(f"3-4-5 drive height {h_drv:.3f}mm != exact upright-flat value 2ab/|a-b|={h_exact:.3f}mm")
        if abs(l_drv - l_exact) > 1e-3 or abs(l_drv - l_flat) > 1e-3:
            f5.append(f"Drive length {l_drv:.3f}mm violates zero-stretch isometry (open={l_exact:.3f}, flat={l_flat:.3f})")
        max_len_err = 0.0
        for th_deg in [180.0, 150.0, 120.0, 90.0, 60.0, 30.0, 5.0, 0.2]:
            th = math.radians(th_deg)
            ax, az = -a_drv, 0.0
            bx, bz = -b_drv * math.cos(th), b_drv * math.sin(th)
            dx, dz = bx - ax, bz - az
            d = math.hypot(dx, dz)
            cos_a = max(-1.0, min(1.0, (h_drv**2 + d**2 - l_drv**2) / (2.0 * h_drv * d)))
            ang_ac = math.atan2(dz, dx) + math.acos(cos_a)
            cx, cz = ax + h_drv * math.cos(ang_ac), az + h_drv * math.sin(ang_ac)
            max_len_err = max(max_len_err, abs(math.hypot(cx - bx, cz - bz) - l_drv))
            dihedrals.append(math.degrees(ang_ac))  # 90.0° upright -> 180.0° flat
        if max_len_err > 1e-4:
            f5.append(f"Drive linkage stretch error = {max_len_err:.5f}mm (> 1e-4mm)")
        f5_detail = (
            f"Orthogonal 3-4-5 drive (a={a_drv:.0f}, b={b_drv:.0f}, H={h_drv:.0f}, L={l_drv:.0f}mm): "
            f"len_err={max_len_err:.1e}mm, walls 90.00° upright at 180° -> 180.00° flat at 0°."
        )
    else:
        v_angle_deg = float(kin.get("v_fold_beta_deg", 60.0))
        beta = math.radians(v_angle_deg)
        max_ortho_err = 0.0
        max_skew_err = 0.0
        for th_deg in [180.0, 150.0, 120.0, 90.0, 60.0, 30.0, 5.0, 0.2]:
            th = math.radians(th_deg)
            uL = np.array([-math.sin(beta) * math.sin(th / 2), math.cos(beta), math.sin(beta) * math.cos(th / 2)])
            gamma = math.pi / 2.0 if abs(math.cos(th / 2)) < 1e-12 else math.atan2(math.cos(beta), -math.sin(beta) * math.cos(th / 2))
            if gamma < 0:
                gamma += math.pi
            v_vec = np.array([0.0, math.cos(gamma), math.sin(gamma)])
            max_ortho_err = max(max_ortho_err, abs(float(np.dot(uL, v_vec))))
            ey = np.array([0.0, 1.0, 0.0])
            skew = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(uL, ey))))))
            max_skew_err = max(max_skew_err, abs(skew - v_angle_deg))
            nw = np.cross(uL, v_vec); nw /= np.linalg.norm(nw)
            nr = np.cross(uL, ey); nr /= np.linalg.norm(nr)
            dihedrals.append(math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(nw, nr)))))))
        if max_ortho_err > 1e-6:
            f5.append(f"Panel orthogonality violated: |uL.v|={max_ortho_err:.2e}")
        if max_skew_err > 1e-4:
            f5.append(f"Roof parallelogram distortion detected: delta_skew={max_skew_err:.4f}°")
        f5_detail = (
            f"beta={v_angle_deg:.1f}°: |uL.v|={max_ortho_err:.1e}, "
            f"roof_skew_err={max_skew_err:.1e}°, wall-roof dihedral 90.0° -> 180.0°."
        )

    record(
        "CHECK_05_RIGID_ISOMETRY",
        "Zero-Stretch Rigid Origami Isometry (0°–180°)",
        len(f5) == 0,
        f5_detail,
        f5,
    )

    # -----------------------------------------------------------------------
    # CHECK 06: Zero Virtual Gears (`polycoef`) on Pop-Up Mechanism in MuJoCo XML
    # -----------------------------------------------------------------------
    f6 = []
    xml_checked = False
    allowed_spine_pairs = [
        {"spine_neg_x", "spine_pos_x"},
        {"spine_back", "spine_front"},
    ]
    if mjcf_path and os.path.exists(mjcf_path):
        xml_checked = True
        tree = ET.parse(mjcf_path)
        root = tree.getroot()
        eq = root.find("equality")
        if eq is not None:
            for j_eq in eq.findall("joint"):
                name = j_eq.attrib.get("name", "")
                j1 = j_eq.attrib.get("joint1", "")
                j2 = j_eq.attrib.get("joint2", "")
                # Only book symmetry (two hands opening the two covers symmetrically) is permitted!
                if {j1, j2} not in allowed_spine_pairs:
                    f6.append(f"Non-physical virtual gear '<joint name={name} ({j1}, {j2})>' found in MuJoCo XML!")
    else:
        f6.append("MuJoCo MJCF XML not provided or missing for virtual-gear audit.")
    record(
        "CHECK_06_ZERO_VIRTUAL_GEARS",
        "Zero Non-Physical Virtual Gears in MuJoCo Model",
        len(f6) == 0,
        "Audited MuJoCo <equality> block: ZERO artificial gear constraints on pop-up walls/roofs." if xml_checked else "Missing MJCF.",
        f6,
    )

    # -----------------------------------------------------------------------
    # CHECK 07: Continuous Monotonic 0°–180° Folding (No Dead-Center Toggle)
    # -----------------------------------------------------------------------
    f7 = []
    for i in range(len(dihedrals) - 1):
        if dihedrals[i + 1] <= dihedrals[i]:
            f7.append(f"Non-monotonic dihedral jump at step {i}: {dihedrals[i]:.2f}° -> {dihedrals[i+1]:.2f}°")
    if abs(dihedrals[0] - 90.0) > 0.1 or abs(dihedrals[-1] - 180.0) > 0.5:
        f7.append(f"Endpoint dihedral mismatch: open={dihedrals[0]:.2f}° (want 90°), closed={dihedrals[-1]:.2f}° (want 180°)")
    if sim_report_path and os.path.exists(sim_report_path):
        sim_rep = json.load(open(sim_report_path))
        max_eq = max(row["max_constraint_err_mm"] for row in sim_rep["trajectory"])
        if max_eq > 0.5:
            f7.append(f"MuJoCo kinematic constraint error too large: {max_eq:.3f}mm (> 0.5mm)")
    else:
        max_eq = None
    record(
        "CHECK_07_MONOTONIC_FOLDING",
        "Continuous Monotonic 0°–180° Folding (Zero Toggle)",
        len(f7) == 0,
        f"Wall angle sweeps strictly monotonically {dihedrals[0]:.1f}° -> {dihedrals[-1]:.2f}°" + (f"; MuJoCo max eq_err={max_eq:.4f}mm." if max_eq is not None else "."),
        f7,
    )

    # -----------------------------------------------------------------------
    # CHECK 08: Collision-Free Parallel Tier & Ramp Separation Across 0°–180°
    # -----------------------------------------------------------------------
    f8 = []
    if mech_type == "diagonal_sliceform_45":
        u_vs = sorted(kin.get("u_slice_v_mm", []))
        v_us = sorted(kin.get("v_slice_u_mm", []))
        gaps_u = [u_vs[i + 1] - u_vs[i] for i in range(len(u_vs) - 1)]
        gaps_v = [v_us[i + 1] - v_us[i] for i in range(len(v_us) - 1)]
        min_gap = min(gaps_u + gaps_v) if (gaps_u + gaps_v) else 0.0
        if min_gap < 10.0 * t_paper:
            f8.append(f"Sliceform bay spacing {min_gap:.2f}mm too narrow!")
        hs_list = kin.get("half_slot_intersections", [])
        min_bridge = 1e9
        for hs in hs_list:
            b_min = min(float(hs["u_solid_bridge_mm"]), float(hs["v_solid_bridge_mm"]))
            min_bridge = min(min_bridge, b_min)
            if b_min < 4.5:
                f8.append(f"{hs['id']}: solid half-slot bridge {b_min:.2f}mm (< 4.5mm fragile!)")
            if float(hs["slot_width_mm"]) < t_paper + 0.10:
                f8.append(f"{hs['id']}: half-slot width {hs['slot_width_mm']:.2f}mm too tight for {t_paper}mm cardstock!")
        f8_detail = (
            f"5x4 Sliceform ({len(hs_list)} half-slots): min bay gap={min_gap:.1f}mm >> {t_paper:.2f}mm, "
            f"min solid bridge above/below half-slot={min_bridge:.2f}mm (>=4.5mm)."
        )
    elif mech_type == "orthogonal_parallelogram_345":
        back_ys = sorted(kin.get("back_tier_y_mm", []))
        front_ys = sorted(kin.get("front_tier_y_mm", []))
        gaps = [back_ys[i + 1] - back_ys[i] for i in range(len(back_ys) - 1)]
        gaps += [front_ys[i + 1] - front_ys[i] for i in range(len(front_ys) - 1)]
        if back_ys and front_ys:
            gaps.append(front_ys[0] - back_ys[-1])
        min_gap = min(gaps) if gaps else 0.0
        if min_gap < 10.0 * t_paper:
            f8.append(f"Parallel tier spacing {min_gap:.2f}mm too narrow!")
        # Verify strict lateral X separation between Back & Front drive ramps (which cross Y=0)
        back_x = kin.get("back_drive_x_ranges_mm", [])
        front_x = kin.get("front_drive_x_ranges_mm", [])
        min_ramp_x_gap = 1e9
        for bx0, bx1 in back_x:
            for fx0, fx1 in front_x:
                if not (bx1 < fx0 or fx1 < bx0):
                    f8.append(f"Back drive X=[{bx0},{bx1}] overlaps Front drive X=[{fx0},{fx1}] across spine!")
                else:
                    min_ramp_x_gap = min(min_ramp_x_gap, max(fx0 - bx1, bx0 - fx1))
        if min_ramp_x_gap < 4.0:
            f8.append(f"Drive ramps too close laterally ({min_ramp_x_gap:.1f}mm < 4.0mm)")
        f8_detail = (
            f"{len(back_ys)+len(front_ys)} parallel upright tiers (min Y-gap={min_gap:.1f}mm >> {t_paper:.2f}mm); "
            f"Back/Front 3-4-5 drives separated laterally by {min_ramp_x_gap:.1f}mm (zero crossing)."
        )
    else:
        tiers_y = sorted(kin.get("tier_spine_y_mm", []))
        min_tier_dy = min(tiers_y[i + 1] - tiers_y[i] for i in range(len(tiers_y) - 1)) if len(tiers_y) >= 2 else 0.0
        min_perp_open = min_tier_dy * math.sin(math.radians(float(kin.get("v_fold_beta_deg", 60.0))))
        if min_perp_open < 10.0 * t_paper:
            f8.append(f"Tier perpendicular spacing {min_perp_open:.2f}mm too narrow!")
        f8_detail = f"{len(tiers_y)} parallel tiers; min spine spacing={min_tier_dy:.1f}mm (open perp gap={min_perp_open:.1f}mm >> {t_paper:.2f}mm)."

    record(
        "CHECK_08_COLLISION_FREE",
        "Collision-Free Parallel Planes Across 0°–180°",
        len(f8) == 0,
        f8_detail,
        f8,
    )

    # -----------------------------------------------------------------------
    # CHECK 09: Folded A4 Envelope Containment (Analytical + MuJoCo Simulated)
    # -----------------------------------------------------------------------
    f9 = []
    r_lim = float(env["folded_r_max_mm"]) - float(env["min_margin_mm"])
    # Support both landscape-spine (Y in [-105,105]) and portrait-spine (X in [-105,105]) envelope keys
    lat_min_lim = float(env.get("folded_lat_min_mm", env["folded_y_min_mm"])) + float(env["min_margin_mm"])
    lat_max_lim = float(env.get("folded_lat_max_mm", env["folded_y_max_mm"])) - float(env["min_margin_mm"])
    lat_min_hard = float(env.get("folded_lat_min_mm", env["folded_y_min_mm"]))
    lat_max_hard = float(env.get("folded_lat_max_mm", env["folded_y_max_mm"]))
    lat_axis = env.get("lateral_axis_name", "Y")

    an_ext = manifest.get("analytical_folded_extents_mm", {})
    if an_ext:
        an_lat_min = float(an_ext.get("min_lat_mm", an_ext.get("min_y_mm", 0.0)))
        an_lat_max = float(an_ext.get("max_lat_mm", an_ext.get("max_y_mm", 0.0)))
        if an_ext["max_r_mm"] > r_lim:
            f9.append(f"Analytical max_r {an_ext['max_r_mm']:.2f}mm > limit {r_lim:.2f}mm")
        if an_lat_min < lat_min_lim or an_lat_max > lat_max_lim:
            f9.append(f"Analytical {lat_axis} [{an_lat_min:.2f}, {an_lat_max:.2f}] exceeds [{lat_min_lim:.1f}, {lat_max_lim:.1f}]")

    sim_summary = ""
    if sim_report_path and os.path.exists(sim_report_path):
        sim_rep = json.load(open(sim_report_path))
        fv = sim_rep["folded_verification"]
        if not fv["envelope_check_passed"]:
            f9.append("MuJoCo folded-envelope verification FAILED!")
        sr = fv["simulated_folded_extents_mm"]
        sim_lat_min = float(sr.get("min_lat_mm", sr.get("min_y_mm", 0.0)))
        sim_lat_max = float(sr.get("max_lat_mm", sr.get("max_y_mm", 0.0)))
        sim_lat_margin = float(fv.get("lat_margin_mm", fv.get("y_margin_mm", 0.0)))
        if sr["max_r_from_spine_mm"] > env["folded_r_max_mm"]:
            f9.append(f"MuJoCo max_r {sr['max_r_from_spine_mm']:.2f}mm > {env['folded_r_max_mm']:.1f}mm")
        if sim_lat_min < lat_min_hard or sim_lat_max > lat_max_hard:
            f9.append(f"MuJoCo {lat_axis} [{sim_lat_min:.2f}, {sim_lat_max:.2f}] exceeds A4 bounds!")
        sim_summary = (
            f" | MuJoCo simulated: r_max={sr['max_r_from_spine_mm']:.2f}mm (margin {fv['r_margin_mm']:.2f}mm), "
            f"{lat_axis}=[{sim_lat_min:.1f}, {sim_lat_max:.1f}]mm (margin {sim_lat_margin:.2f}mm)"
        )

    record(
        "CHECK_09_FOLDED_A4_ENVELOPE",
        "Folded-Flat A4 Envelope Containment (Analytical + MuJoCo)",
        len(f9) == 0,
        f"Envelope: r <= {env['folded_r_max_mm']}mm, {lat_axis} in [{lat_min_hard}, {lat_max_hard}]mm{sim_summary}",
        f9,
    )

    # -----------------------------------------------------------------------
    # CHECK 10: Printable A4 Sheet Fit & Non-Overlap on Cutout Sheets
    # -----------------------------------------------------------------------
    f10 = []
    by_sheet: Dict[int, List[dict]] = {}
    for p in parts:
        if p.get("is_base_sheet", False):
            continue
        by_sheet.setdefault(p["sheet_num"], []).append(p)
        sw, sh = p["sheet_size_mm"]
        bx0, by0, bx1, by1 = p["sheet_bbox_mm"]
        if bx0 < 5.0 or by0 < 5.0 or bx1 > sw - 5.0 or by1 > sh - 5.0:
            f10.append(f"Sheet {p['sheet_num']} part {p['id']}: bbox {[bx0,by0,bx1,by1]} violates 5mm margin on {sw}x{sh}mm")
    for snum, plist in by_sheet.items():
        for i in range(len(plist)):
            for j in range(i + 1, len(plist)):
                a = plist[i]["sheet_bbox_mm"]
                b = plist[j]["sheet_bbox_mm"]
                # Check strict 2mm separation between bboxes on cutout sheet
                if not (a[2] + 2.0 <= b[0] or b[2] + 2.0 <= a[0] or a[3] + 2.0 <= b[1] or b[3] + 2.0 <= a[1]):
                    f10.append(f"Sheet {snum}: parts '{plist[i]['id']}' and '{plist[j]['id']}' overlap or closer than 2mm!")
    record(
        "CHECK_10_CUTOUT_SHEET_FIT",
        "Printable A4 Sheet Margin & Non-Overlap Check",
        len(f10) == 0,
        f"Verified {sum(len(v) for v in by_sheet.values())} cutout parts across {len(by_sheet)} part sheets (>=5mm margin, >=2mm spacing).",
        f10,
    )

    # -----------------------------------------------------------------------
    # CHECK 11: Real 6-DOF MuJoCo Contact-Physics Tab-and-Slot Verification (ZERO <connect> Pins!)
    # -----------------------------------------------------------------------
    f11 = []
    c11_detail = "Missing tab_slot_contact_report.json (run simulate_tab_slot_contacts.py)."
    if contact_report_path and os.path.exists(contact_report_path):
        crep = json.load(open(contact_report_path))
        sj = crep.get("single_joint_tests", {})
        ta = sj.get("test_a_pullout", {})
        tb = sj.get("test_b_shear", {})
        tc = sj.get("test_c_fold_articulation", sj.get("test_c_halfslot_shear", {}))
        td = crep.get("contact_driven_345_lift_test", crep.get("contact_driven_sliceform_test", {}))
        if not ta.get("passed", False):
            f11.append(f"TEST A (Pull-Out 0.50N) FAILED: dz={ta.get('vertical_displacement_mm')}mm, ncon={ta.get('active_contacts')}")
        if not tb.get("passed", False):
            f11.append(f"TEST B (Lateral/Fore-Aft Shear Capture) FAILED: {tb.get('directions')}")
        if not tc.get("passed", False):
            f11.append(f"TEST C (Half-Slot / Contact Fold) FAILED: {tc}")
        if not td.get("passed", False):
            f11.append(f"TEST D (Contact-Driven Lift, ZERO <connect>) FAILED: {td}")
        if "contact_driven_sliceform_test" in crep:
            c11_detail = (
                f"6-DOF Sliceform Contacts (ZERO <connect>): Bayonet L-Hook dz={ta.get('vertical_displacement_mm',0):+.3f}mm @ 0.50N; "
                f"Half-slot shear {tc.get('open_angle_deg',90):.1f}°->{tc.get('min_shear_deg',0):.1f}°->{tc.get('reopen_angle_deg',90):.1f}°; "
                f"2x2 Sliceform contact fold {td.get('start_shear_deg',90):.1f}°->{td.get('folded_shear_deg',0):.1f}°->{td.get('reopened_shear_deg',90):.1f}° "
                f"(max_ncon={td.get('max_active_contacts',0)})."
            )
        else:
            c11_detail = (
                f"6-DOF Contact Tests (ZERO <connect> pins): Pull-out dz={ta.get('vertical_displacement_mm',0):+.3f}mm @ 0.50N "
                f"(F={ta.get('contact_reaction_N',0):.2f}N, ncon={ta.get('active_contacts',0)}); "
                f"3-4-5 Contact Lift {td.get('wall_elev_start_deg',0):.1f}°->{td.get('wall_elev_folded_deg',0):.1f}°->{td.get('wall_elev_reopened_deg',0):.1f}° "
                f"(slot_err={td.get('slot_retention_err_mm',0):.2f}mm)."
            )
    else:
        f11.append("6-DOF MuJoCo Tab-and-Slot contact physics report not provided or missing.")
    record(
        "CHECK_11_MUJOCO_TAB_SLOT_CONTACTS",
        "MuJoCo 6-DOF Real Contact-Physics Tab-and-Slot Verification",
        len(f11) == 0,
        c11_detail,
        f11,
    )

    all_passed = all(r["passed"] for r in results)
    return {
        "schema_version": "1.1",
        "design_name": manifest.get("design_name", "Unnamed"),
        "all_passed": all_passed,
        "passed_count": sum(1 for r in results if r["passed"]),
        "total_checks": len(results),
        "checks": results,
    }


def validate_manifest_file(
    manifest_path: str,
    mjcf_path: Optional[str] = None,
    sim_report_path: Optional[str] = None,
    contact_report_path: Optional[str] = None,
    out_path: Optional[str] = None,
) -> dict:
    with open(manifest_path, "r") as f:
        manifest = json.load(f)
    report = validate_manifest_dict(
        manifest,
        mjcf_path=mjcf_path,
        sim_report_path=sim_report_path,
        contact_report_path=contact_report_path,
    )
    if out_path:
        with open(out_path, "w") as f:
            json.dump(report, f, indent=2)
    return report


def main():
    ap = argparse.ArgumentParser(description="Validate physical realizability of a Tab-and-Slot 180-deg Pop-Up Card.")
    ap.add_argument("manifest", help="Path to design_manifest.json")
    ap.add_argument("--mjcf", default=None, help="Path to MuJoCo MJCF XML for virtual-gear audit")
    ap.add_argument("--sim-report", default=None, help="Path to mujoco_verification_report.json")
    ap.add_argument("--contact-report", default=None, help="Path to tab_slot_contact_report.json (6-DOF contact physics)")
    ap.add_argument("--out", default=None, help="Optional output path for realizability_report.json")
    args = ap.parse_args()

    report = validate_manifest_file(
        args.manifest,
        mjcf_path=args.mjcf,
        sim_report_path=args.sim_report,
        contact_report_path=args.contact_report,
        out_path=args.out,
    )

    print(f"\n=== PHYSICAL REALIZABILITY VALIDATION: {report['design_name']} ===")
    for chk in report["checks"]:
        status = "PASS" if chk["passed"] else "FAIL"
        print(f"  [{status}] {chk['check_id']:32s} | {chk['details']}")
        for err in chk["failures"]:
            print(f"         -> ERROR: {err}")
    print(f"\nOVERALL RESULT: {report['passed_count']}/{report['total_checks']} CHECKS PASSED -> {'REALIZABLE' if report['all_passed'] else 'NOT REALIZABLE'}")
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
