"""Full-Card Real-Collision MuJoCo Solid-Non-Penetration Assembly Witness Verifier (`TEST I`).

Consumes ONLY `build/design_manifest.json` (`popup_card.v2`) and constructs a TRUE 3D solid-collision
MuJoCo scene (`contype="1" conaffinity="1"` on EVERY part — real cut polygons, real slots, real half-slots,
real open-top bayonet chutes, real vertical slit-locks, real core capture notches, real L-hooks, and
real hinge joints strictly at declared permitted `fold_lines` / `fold_line_local_mm`).

Replays EVERY step and phase of `manifest["assembly_witness"]` at dense anti-tunneling resolution
(`<= 0.12 mm` translation, `<= 0.5 deg` rotation per substep — strictly smaller than `0.5 * paper_thickness`)
and DISALLOWS:
  1. Moving through solids (ANY inter-part solid contact or penetration > 0.0 mm -> FAIL!)
  2. Bending uncreased paper (`allow_bending_to_fit` must be False)
  3. Folding at unpermitted places (every `fold_id` used in any phase must belong to the manifest's
     declared permitted fold allowlist -> undeclared fold -> FAIL!)
"""

import math
import os
from typing import Dict, List, Optional, Set, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from popup_engine.pdf_extractor import (
    extract_all_pdf_cutouts,
    extract_band_pdf_segments,
    mask_to_merged_boxes_mm,
    rotate_mask_45_uv,
    slice_mask_region,
)
from popup_engine.schema import CardPaths, slice_height_from_profile


def _mm(v: float) -> float:
    return v / 1000.0


def _collect_permitted_folds(manifest: dict) -> Dict[str, dict]:
    """Return authoritative allowlist `{fold_id: metadata}` of all explicitly permitted fold lines."""
    allowed: Dict[str, dict] = {}
    for p in manifest["parts"]:
        for fl in p.get("fold_lines", []):
            allowed[fl["id"]] = {"owner": p["id"], "kind": fl.get("kind", "valley"), "source": "part_fold_line"}
        for tb in p.get("tabs", []):
            for key_name in ("fold_line_local_mm", "fold_line_edge_local_mm"):
                tfl = tb.get(key_name)
                if tfl and tfl.get("id"):
                    allowed[tfl["id"]] = {
                        "owner": p["id"],
                        "tab_id": tb["id"],
                        "kind": tfl.get("kind", "valley"),
                        "max_angle_deg": float(tfl.get("max_angle_deg", 90.0)),
                        "source": key_name,
                    }
    return allowed


def _check_mechanical_connectivity(manifest: dict) -> Tuple[int, int, List[str]]:
    """Verify ALL card parts form a single mechanically connected graph (tabs->slots, half-slots, slit-locks, notches)."""
    parts = manifest.get("parts", [])
    all_ids = [p["id"] for p in parts]
    adj: Dict[str, Set[str]] = {pid: set() for pid in all_ids}
    for p in parts:
        pid = p["id"]
        for tb in p.get("tabs", []):
            tgt = tb.get("target_part_id")
            if tgt in adj:
                adj[pid].add(tgt)
                adj[tgt].add(pid)
        for nt in p.get("core_notches_mm", []):
            dc = nt.get("disc_code")
            if dc in adj:
                adj[pid].add(dc)
                adj[dc].add(pid)
    kin = manifest.get("kinematics", {})
    for hs in kin.get("half_slot_intersections", []):
        u, v = hs.get("u_code"), hs.get("v_code")
        if u in adj and v in adj:
            adj[u].add(v); adj[v].add(u)
    for sk in kin.get("slit_lock_joints", []):
        l_id, r_id = sk.get("l_code"), sk.get("r_code")
        if l_id in adj and r_id in adj:
            adj[l_id].add(r_id); adj[r_id].add(l_id)
    if not all_ids:
        return 0, 0, []
    root = "sheet1_base_spread" if "sheet1_base_spread" in adj else all_ids[0]
    seen = {root}
    queue = [root]
    while queue:
        cur = queue.pop(0)
        for nxt in adj[cur]:
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    disconnected = [pid for pid in all_ids if pid not in seen]
    return len(seen), len(all_ids), disconnected


def _build_sheet1_cover_tabs_xml(
    s1_part: dict,
    t_pap: float,
    reg_geom,
    fold_joints: Dict[str, List[str]],
    s1_pdf: Optional[dict] = None,
) -> str:
    """Build Sheet 1's 4 dual-hinged perimeter lock tabs in world XY (directly from actual PDF mask when available!)."""
    blocks = []
    for tb in s1_part.get("tabs", []):
        tid = tb["id"]
        edge = tb.get("edge", "right")
        sgn = -1.0 if edge == "left" else +1.0
        ax_y = -1.0 if edge == "left" else +1.0
        x_e = float(tb["edge_p0_mm"][0])
        y_c = 0.5 * (float(tb["edge_p0_mm"][1]) + float(tb["edge_p1_mm"][1]))
        neck = float(tb["neck_width_mm"])
        foot = float(tb["foot_width_mm"])
        depth = float(tb["depth_mm"])
        ngap = float(tb.get("notch_gap_mm", 2.20))
        f_down = tb["fold_line_edge_local_mm"]["id"]
        f_lock = tb["fold_line_local_mm"]["id"]
        j_down = f"jfold_{f_down}"
        j_lock = f"jfold_{f_lock}"
        fold_joints.setdefault(f_down, []).append(j_down)
        fold_joints.setdefault(f_lock, []).append(j_lock)

        neck_geoms = []
        foot_geoms = []
        if s1_pdf is not None:
            msk = s1_pdf["solid_mask_world"]
            x0, y0 = s1_pdf["x0_mm"], s1_pdf["y0_mm"]
            px_x, px_y = s1_pdf["px_per_mm_x"], s1_pdf["px_per_mm_y"]
            # Actual PDF neck region between edge crease (x_e) and lock crease (x_e + sgn*ngap)
            nx_lo = min(x_e + sgn * 0.22, x_e + sgn * (ngap - 0.18))
            nx_hi = max(x_e + sgn * 0.22, x_e + sgn * (ngap - 0.18))
            n_msk = slice_mask_region(msk, x0, y0, px_x, px_y, True, nx_lo, nx_hi, y_c - 14.0, y_c + 14.0)
            for bi, (xa, xb, ya, yb) in enumerate(mask_to_merged_boxes_mm(n_msk, x0, y0, px_x, px_y, y_axis_down=True, slope_tol_px=2)):
                gn = reg_geom(f"neck_{tid}_{bi}", "sheet1_base_spread")
                neck_geoms.append(
                    f'      <geom name="{gn}" type="box" pos="{_mm(0.5*(xa+xb)-x_e):.6f} {_mm(0.5*(ya+yb)-y_c):.6f} 0" '
                    f'size="{_mm(0.5*(xb-xa)):.6f} {_mm(0.5*(yb-ya)):.6f} {_mm(0.5*t_pap):.6f}" rgba="0.90 0.58 0.22 1" contype="1" conaffinity="1"/>'
                )
            # Actual PDF foot region strictly beyond lock crease (x_e + sgn*(ngap + 0.18))!
            fx_lo = min(x_e + sgn * (ngap + 0.18), x_e + sgn * (depth + 2.0))
            fx_hi = max(x_e + sgn * (ngap + 0.18), x_e + sgn * (depth + 2.0))
            f_msk = slice_mask_region(msk, x0, y0, px_x, px_y, True, fx_lo, fx_hi, y_c - 14.0, y_c + 14.0)
            for bi, (xa, xb, ya, yb) in enumerate(mask_to_merged_boxes_mm(f_msk, x0, y0, px_x, px_y, y_axis_down=True, slope_tol_px=2)):
                gn = reg_geom(f"foot_{tid}_{bi}", "sheet1_base_spread")
                foot_geoms.append(
                    f'        <geom name="{gn}" type="box" pos="{_mm(0.5*(xa+xb)-(x_e+sgn*ngap)):.6f} {_mm(0.5*(ya+yb)-y_c):.6f} 0" '
                    f'size="{_mm(0.5*(xb-xa)):.6f} {_mm(0.5*(yb-ya)):.6f} {_mm(0.5*t_pap):.6f}" rgba="0.86 0.24 0.18 1" contype="1" conaffinity="1"/>'
                )
        else:
            neck_len = max(0.5, ngap - 0.40)
            foot_len = max(1.5, depth - ngap - 0.15)
            gn_n = reg_geom(f"neck_{tid}", "sheet1_base_spread")
            gn_f = reg_geom(f"foot_{tid}", "sheet1_base_spread")
            neck_geoms.append(
                f'      <geom name="{gn_n}" type="box" pos="{_mm(sgn * (0.25 + 0.5 * neck_len)):.6f} 0 0" '
                f'size="{_mm(0.5 * neck_len):.6f} {_mm(0.5 * neck):.6f} {_mm(0.5 * t_pap):.6f}" rgba="0.90 0.58 0.22 1" contype="1" conaffinity="1"/>'
            )
            foot_geoms.append(
                f'        <geom name="{gn_f}" type="box" pos="{_mm(sgn * (0.15 + 0.5 * foot_len)):.6f} {_mm(0.5 * foot):.6f} 0" '
                f'size="{_mm(0.5 * foot_len):.6f} {_mm(0.5 * (neck + foot)):.6f} {_mm(0.5 * t_pap):.6f}" rgba="0.86 0.24 0.18 1" contype="1" conaffinity="1"/>'
            )

        blocks.append(f"""
    <body name="s1tab_{tid}" pos="{_mm(x_e):.6f} {_mm(y_c):.6f} 0">
      <joint name="{j_down}" type="hinge" axis="0 {ax_y:.0f} 0" range="-100 100"/>
{chr(10).join(neck_geoms)}
      <body name="s1foot_{tid}" pos="{_mm(sgn * ngap):.6f} 0 0">
        <joint name="{j_lock}" type="hinge" axis="0 {ax_y:.0f} 0" range="-100 100"/>
{chr(10).join(foot_geoms)}
      </body>
    </body>""")
    return "".join(blocks)


def _build_sheet2_slotted_cover_xml(
    s2_part: dict,
    half_w: float,
    half_h: float,
    t_pap: float,
    col_L: str,
    col_R: str,
    reg_geom,
    fold_joints: Dict[str, List[str]],
    s2_pdf: Optional[dict] = None,
) -> str:
    """Build Sheet 2 Outer Cover Sleeve with EXACT border lock slots (directly from actual PDF mask when available!)."""
    fold_joints["fold_cover_spine"] = ["jfold_cover_L", "jfold_cover_R"]
    if s2_pdf is not None:
        msk = s2_pdf["solid_mask_world"]
        x0, y0 = s2_pdf["x0_mm"], s2_pdf["y0_mm"]
        px_x, px_y = s2_pdf["px_per_mm_x"], s2_pdf["px_per_mm_y"]
        mL = slice_mask_region(msk, x0, y0, px_x, px_y, True, -half_w - 1.0, -0.08, -half_h - 1.0, +half_h + 1.0)
        mR = slice_mask_region(msk, x0, y0, px_x, px_y, True, +0.08, +half_w + 1.0, -half_h - 1.0, +half_h + 1.0)
        boxes_L = mask_to_merged_boxes_mm(mL, x0, y0, px_x, px_y, y_axis_down=True, slope_tol_px=2)
        boxes_R = mask_to_merged_boxes_mm(mR, x0, y0, px_x, px_y, y_axis_down=True, slope_tol_px=2)
    else:
        holes_L: List[Tuple[float, float, float, float]] = []
        holes_R: List[Tuple[float, float, float, float]] = []
        for sl in s2_part.get("slots", []):
            sx0 = min(float(sl["p0_mm"][0]), float(sl["p1_mm"][0])) - 0.5 * float(sl["width_mm"])
            sx1 = max(float(sl["p0_mm"][0]), float(sl["p1_mm"][0])) + 0.5 * float(sl["width_mm"])
            sy0 = min(float(sl["p0_mm"][1]), float(sl["p1_mm"][1]))
            sy1 = max(float(sl["p0_mm"][1]), float(sl["p1_mm"][1]))
            if 0.5 * (sx0 + sx1) < 0.0:
                holes_L.append((sx0, sx1, sy0, sy1))
            else:
                holes_R.append((sx0, sx1, sy0, sy1))
        boxes_L = _subtract_rects_grid(-half_w, -0.05, -half_h, +half_h, holes_L)
        boxes_R = _subtract_rects_grid(+0.05, +half_w, -half_h, +half_h, holes_R)
    gL = []
    for bi, (xa, xb, ya, yb) in enumerate(boxes_L):
        gn = reg_geom(f"s2_L_b{bi}", "sheet2_outer_cover")
        gL.append(
            f'        <geom name="{gn}" type="box" pos="{_mm(0.5*(xa+xb)):.6f} {_mm(0.5*(ya+yb)):.6f} 0" '
            f'size="{_mm(0.5*(xb-xa)):.6f} {_mm(0.5*(yb-ya)):.6f} {_mm(0.5*t_pap):.6f}" rgba="{col_L}" contype="1" conaffinity="1"/>'
        )
    gR = []
    for bi, (xa, xb, ya, yb) in enumerate(boxes_R):
        gn = reg_geom(f"s2_R_b{bi}", "sheet2_outer_cover")
        gR.append(
            f'        <geom name="{gn}" type="box" pos="{_mm(0.5*(xa+xb)):.6f} {_mm(0.5*(ya+yb)):.6f} 0" '
            f'size="{_mm(0.5*(xb-xa)):.6f} {_mm(0.5*(yb-ya)):.6f} {_mm(0.5*t_pap):.6f}" rgba="{col_R}" contype="1" conaffinity="1"/>'
        )
    return f"""    <body name="part_sheet2_outer_cover" pos="0 0 0">
      <joint name="jx_sheet2_outer_cover" type="slide" axis="1 0 0"/>
      <joint name="jy_sheet2_outer_cover" type="slide" axis="0 1 0"/>
      <joint name="jz_sheet2_outer_cover" type="slide" axis="0 0 1"/>
      <body name="s2_L" pos="0 0 0">
        <joint name="jfold_cover_L" type="hinge" axis="0 1 0" range="-95 95"/>
{chr(10).join(gL)}
      </body>
      <body name="s2_R" pos="0 0 0">
        <joint name="jfold_cover_R" type="hinge" axis="0 -1 0" range="-95 95"/>
{chr(10).join(gR)}
      </body>
    </body>"""


def _subtract_rects_grid(
    x0: float, x1: float, y0: float, y1: float,
    holes: List[Tuple[float, float, float, float]],
) -> List[Tuple[float, float, float, float]]:
    """Exact 2D rectangle subtraction via grid partitioning (0.000 mm slot boundary accuracy)."""
    xs = sorted(set([x0, x1] + [max(x0, min(x1, v)) for h in holes for v in (h[0], h[1])]))
    ys = sorted(set([y0, y1] + [max(y0, min(y1, v)) for h in holes for v in (h[2], h[3])]))
    boxes: List[Tuple[float, float, float, float]] = []
    for i in range(len(xs) - 1):
        xa, xb = xs[i], xs[i + 1]
        if xb - xa < 1e-4:
            continue
        xm = 0.5 * (xa + xb)
        for j in range(len(ys) - 1):
            ya, yb = ys[j], ys[j + 1]
            if yb - ya < 1e-4:
                continue
            ym = 0.5 * (ya + yb)
            if any(h[0] <= xm <= h[1] and h[2] <= ym <= h[3] for h in holes):
                continue
            boxes.append((xa, xb, ya, yb))
    return boxes


def _build_disc_half_boxes(
    R_d: float,
    side: str,
    slots: List[dict],
    hinge_gap_half: float = 0.04,
) -> List[Tuple[float, float, float, float]]:
    """Decompose left (x < 0) or right (x > 0) half of a circular disc with EXACT slot subtraction."""
    x_lo = -R_d if side == "L" else +hinge_gap_half
    x_hi = -hinge_gap_half if side == "L" else +R_d
    slot_rects: List[Tuple[float, float, float, float]] = []
    x_cuts = {x_lo, x_hi}
    for sl in slots:
        sx0 = min(float(sl["p0_mm"][0]), float(sl["p1_mm"][0])) - 0.5 * float(sl["width_mm"])
        sx1 = max(float(sl["p0_mm"][0]), float(sl["p1_mm"][0])) + 0.5 * float(sl["width_mm"])
        sy0 = min(float(sl["p0_mm"][1]), float(sl["p1_mm"][1]))
        sy1 = max(float(sl["p0_mm"][1]), float(sl["p1_mm"][1]))
        slot_rects.append((sx0, sx1, sy0, sy1))
        for xv in (sx0, sx1):
            if x_lo < xv < x_hi:
                x_cuts.add(xv)

    # Subdivide smoothly so circular perimeter stays strictly inside r <= R_d (<= 1.6 mm strips)
    xs_coarse = sorted(x_cuts)
    xs: List[float] = [xs_coarse[0]]
    for a, b in zip(xs_coarse[:-1], xs_coarse[1:]):
        n_sub = max(1, int(math.ceil((b - a) / 1.6)))
        for k in range(1, n_sub + 1):
            xs.append(a + (b - a) * k / n_sub)

    out: List[Tuple[float, float, float, float]] = []
    for xa, xb in zip(xs[:-1], xs[1:]):
        if xb - xa < 1e-4:
            continue
        x_max_abs = max(abs(xa), abs(xb))
        if x_max_abs >= R_d - 1e-4:
            continue
        y_lim = math.sqrt(max(0.0, R_d * R_d - x_max_abs * x_max_abs))
        if y_lim < 0.05:
            continue
        xm = 0.5 * (xa + xb)
        y_holes = [(h[2], h[3]) for h in slot_rects if h[0] <= xm <= h[1]]
        if not y_holes:
            out.append((xa, xb, -y_lim, +y_lim))
        else:
            y_pts = sorted(set([-y_lim, +y_lim] + [max(-y_lim, min(+y_lim, v)) for yh in y_holes for v in yh]))
            for ya, yb in zip(y_pts[:-1], y_pts[1:]):
                if yb - ya < 1e-4:
                    continue
                ym = 0.5 * (ya + yb)
                if any(yh[0] <= ym <= yh[1] for yh in y_holes):
                    continue
                out.append((xa, xb, ya, yb))
    return out


def _build_sliceform_full_mjcf(
    manifest: dict,
    xml_path: str,
    pdf_data: Optional[dict] = None,
) -> Tuple[str, Dict[str, str], Dict[str, List[str]], Dict[str, List[Tuple[str, float]]]]:
    """Build real-collision full-card MJCF for `diagonal_sliceform_45` directly from ACTUAL 2-sided PDF cutouts!"""
    env = manifest["envelope"]
    kin = manifest["kinematics"]
    t_pap = float(env["paper_thickness_mm"])
    half_w = 0.5 * float(env["open_w_mm"])
    half_h = 0.5 * float(env["open_h_mm"])
    origin_y = float(kin["origin_y_mm"])
    half_slots = kin.get("half_slot_intersections", [])
    s1_part = next(p for p in manifest["parts"] if p["id"] == "sheet1_base_spread")
    slices = [p for p in manifest["parts"] if not p.get("is_base_sheet")]

    s2 = math.sqrt(0.5)
    u_dir = np.array([-s2, +s2])
    v_dir = np.array([+s2, +s2])

    geom_to_part: Dict[str, str] = {}
    fold_joints: Dict[str, List[str]] = {}

    def reg_geom(gname: str, part_id: str) -> str:
        geom_to_part[gname] = part_id
        return gname

    # 1. Sheet 1 in exact 45-deg (+u, -v) frame centered at (0, origin_y) with euler="0 0 135":
    if pdf_data is not None:
        uv_msk, u0_m, v0_m, rx_u, ry_v = rotate_mask_45_uv(pdf_data["parts"]["sheet1_base_spread"], origin_y)
        s1_boxes = mask_to_merged_boxes_mm(uv_msk, u0_m, v0_m, rx_u, ry_v, y_axis_down=True, slope_tol_px=2)
    else:
        s1_holes: List[Tuple[float, float, float, float]] = []
        for sl in s1_part.get("slots", []):
            p0 = np.array([float(sl["p0_mm"][0]), float(sl["p0_mm"][1]) - origin_y])
            p1 = np.array([float(sl["p1_mm"][0]), float(sl["p1_mm"][1]) - origin_y])
            u0, v0 = float(np.dot(p0, u_dir)), -float(np.dot(p0, v_dir))
            u1, v1 = float(np.dot(p1, u_dir)), -float(np.dot(p1, v_dir))
            hw = 0.5 * float(sl["width_mm"])
            if abs(v1 - v0) < abs(u1 - u0):
                s1_holes.append((min(u0, u1), max(u0, u1), 0.5 * (v0 + v1) - hw, 0.5 * (v0 + v1) + hw))
            else:
                s1_holes.append((0.5 * (u0 + u1) - hw, 0.5 * (u0 + u1) + hw, min(v0, v1), max(v0, v1)))
        s1_boxes = _subtract_rects_grid(-45.0, 135.0, -135.0, 45.0, s1_holes)
    s1_geom_lines = []
    for bi, (ua, ub, va, vb) in enumerate(s1_boxes):
        gn = reg_geom(f"s1_box_{bi}", "sheet1_base_spread")
        s1_geom_lines.append(
            f'      <geom name="{gn}" type="box" pos="{_mm(0.5*(ua+ub)):.6f} {_mm(0.5*(va+vb)):.6f} 0" '
            f'size="{_mm(0.5*(ub-ua)):.6f} {_mm(0.5*(vb-va)):.6f} {_mm(0.5*t_pap):.6f}" '
            f'rgba="0.88 0.82 0.68 1" contype="1" conaffinity="1"/>'
        )

    # 2. All Sliceform Plates (U1..Un, V1..Vm) directly from ACTUAL PDF cut masks!
    slice_bodies = []
    for sl in slices:
        pid = sl["id"]
        gp = float(sl["grid_pos_mm"])
        fam = sl["family"]
        if fam == "U":
            hx, hy, euler = _mm(gp * v_dir[0]), _mm(origin_y + gp * v_dir[1]), "0 0 135"
            col = "0.86 0.70 0.36 1" if sl["index"] == 1 else "0.90 0.78 0.48 1"
        else:
            hx, hy, euler = _mm(gp * u_dir[0]), _mm(origin_y + gp * u_dir[1]), "0 0 45"
            col = "0.26 0.44 0.78 1" if sl["index"] == 1 else "0.34 0.54 0.84 1"

        g_lines = []
        tab_bodies = []
        g_idx = 0

        if pdf_data is not None:
            p_pdf = pdf_data["parts"][pid]
            msk = p_pdf["solid_mask"]
            x0, y0 = p_pdf["x_col0_mm"], p_pdf["y_row0_mm"]
            px_x, px_y = p_pdf["px_per_mm_x"], p_pdf["px_per_mm_y"]
            tabs = sl.get("tabs", [])
            if tabs:
                ngap = float(tabs[0].get("notch_gap_mm", 1.0))
                # Main wall + tab necks (strictly above fold crease z >= -ngap + 0.18, and wall z >= 0.02 above base face)
                body_m = slice_mask_region(msk, x0, y0, px_x, px_y, False, -1000.0, 1000.0, -ngap + 0.18, 1000.0)
                for sa, sb, za, zb in mask_to_merged_boxes_mm(body_m, x0, y0, px_x, px_y, y_axis_down=False, slope_tol_px=3):
                    gn = reg_geom(f"{pid}_pdf_{g_idx}", pid)
                    g_idx += 1
                    g_lines.append(
                        f'      <geom name="{gn}" type="box" pos="{_mm(0.5*(sa+sb)):.6f} 0 {_mm(0.5*(za+zb)):.6f}" '
                        f'size="{_mm(0.5*(sb-sa)):.6f} {_mm(0.5*t_pap):.6f} {_mm(0.5*(zb-za)):.6f}" '
                        f'rgba="{col}" contype="1" conaffinity="1"/>'
                    )
                for tb in tabs:
                    tid = tb["id"]
                    s0_t = float(tb["edge_p0_mm"][0])
                    s1_t = float(tb["edge_p1_mm"][0])
                    s_mid = 0.5 * (s0_t + s1_t)
                    neck = float(tb["neck_width_mm"])
                    foot = float(tb["foot_width_mm"])
                    t_ngap = float(tb.get("notch_gap_mm", 1.0))
                    # Extract ACTUAL PDF tab foot strictly below permitted crease (z <= -t_ngap - 0.18)!
                    foot_m = slice_mask_region(
                        msk, x0, y0, px_x, px_y, False,
                        s0_t - 1.5, s1_t + foot + 1.5, -30.0, -t_ngap - 0.18,
                    )
                    f_boxes = mask_to_merged_boxes_mm(foot_m, x0, y0, px_x, px_y, y_axis_down=False, slope_tol_px=2)
                    tfl = tb.get("fold_line_local_mm")
                    if tfl and tfl.get("id"):
                        fid = tfl["id"]
                        jname = f"jfold_{fid}"
                        fold_joints.setdefault(fid, []).append(jname)
                        sign_f = +1.0 if fam == "U" else -1.0
                        fg_lines = []
                        for fi, (sa, sb, za, zb) in enumerate(f_boxes):
                            gn_f = reg_geom(f"foot_{tid}_{fi}", pid)
                            fg_lines.append(
                                f'        <geom name="{gn_f}" type="box" pos="{_mm(0.5*(sa+sb)-s_mid):.6f} 0 {_mm(0.5*(za+zb)+t_ngap):.6f}" '
                                f'size="{_mm(0.5*(sb-sa)):.6f} {_mm(0.5*t_pap):.6f} {_mm(0.5*(zb-za)):.6f}" rgba="0.86 0.24 0.18 1" contype="1" conaffinity="1"/>'
                            )
                        tab_bodies.append(f"""
      <body name="bf_{tid}" pos="{_mm(s_mid):.6f} 0 {_mm(-t_ngap):.6f}">
        <joint name="{jname}" type="hinge" axis="{sign_f:.0f} 0 0" range="-100 100"/>
{chr(10).join(fg_lines)}
      </body>""")
                    else:
                        for fi, (sa, sb, za, zb) in enumerate(f_boxes):
                            gn_f = reg_geom(f"foot_{tid}_{fi}", pid)
                            g_lines.append(
                                f'      <geom name="{gn_f}" type="box" pos="{_mm(0.5*(sa+sb)):.6f} 0 {_mm(0.5*(za+zb)):.6f}" '
                                f'size="{_mm(0.5*(sb-sa)):.6f} {_mm(0.5*t_pap):.6f} {_mm(0.5*(zb-za)):.6f}" rgba="0.86 0.24 0.18 1" contype="1" conaffinity="1"/>'
                            )
            else:
                # Untabbed upper flat panel: entire actual PDF cut mask (including archways & half-slots!)
                body_m = slice_mask_region(msk, x0, y0, px_x, px_y, False, -1000.0, 1000.0, 0.02, 1000.0)
                for sa, sb, za, zb in mask_to_merged_boxes_mm(body_m, x0, y0, px_x, px_y, y_axis_down=False, slope_tol_px=3):
                    gn = reg_geom(f"{pid}_pdf_{g_idx}", pid)
                    g_idx += 1
                    g_lines.append(
                        f'      <geom name="{gn}" type="box" pos="{_mm(0.5*(sa+sb)):.6f} 0 {_mm(0.5*(za+zb)):.6f}" '
                        f'size="{_mm(0.5*(sb-sa)):.6f} {_mm(0.5*t_pap):.6f} {_mm(0.5*(zb-za)):.6f}" '
                        f'rgba="{col}" contype="1" conaffinity="1"/>'
                    )
        else:
            s_start = float(sl.get("s_start_mm", 0.0))
            s_end = float(sl["s_end_mm"])
            corb_ext = float(sl.get("corbel_ext_mm", 0.0))
            corb_z = float(sl.get("corbel_z_min_mm", 0.0))
            s_min = s_start - corb_ext
            prof = sl["top_profile_sz_mm"]

            my_hs = []
            for hs in half_slots:
                if hs["u_code"] == pid:
                    my_hs.append((float(hs["u_mm"]), float(hs["slot_width_mm"]), float(hs["z_mid_mm"]),
                                  hs["u_cut_dir"], float(hs.get("z_bot_cut_u_mm", hs["z_bot_u_mm"]))))
                elif hs["v_code"] == pid:
                    my_hs.append((float(hs["v_mm"]), float(hs["slot_width_mm"]), float(hs["z_mid_mm"]),
                                  hs["v_cut_dir"], float(hs.get("z_bot_cut_v_mm", hs["z_bot_v_mm"]))))

            s_pts = {s_min, s_start, s_end}
            for ps, _ in prof:
                if s_min <= ps <= s_end:
                    s_pts.add(float(ps))
            for s_hs, sw, _, _, _ in my_hs:
                for sv in (s_hs - 0.5 * sw, s_hs + 0.5 * sw):
                    if s_min <= sv <= s_end:
                        s_pts.add(sv)
            s_sorted = sorted(s_pts)

            for sa, sb in zip(s_sorted[:-1], s_sorted[1:]):
                if sb - sa < 1e-4:
                    continue
                sm = 0.5 * (sa + sb)
                z_lo = corb_z if sm < s_start else 0.0
                if sm < s_start:
                    z_hi = float(prof[0][1])
                else:
                    z_hi = min(slice_height_from_profile(prof, sa), slice_height_from_profile(prof, sb))
                hit_hs = None
                for hs_entry in my_hs:
                    if abs(sm - hs_entry[0]) <= 0.5 * hs_entry[1] + 1e-6:
                        hit_hs = hs_entry
                        break
                if hit_hs is not None:
                    _, _, z_mid, cut_dir, z_bot_cut = hit_hs
                    if cut_dir == "down":
                        z_hi = min(z_hi, z_mid - 0.05)
                    else:
                        z_lo = max(z_lo, z_mid + 0.05)
                        if z_bot_cut > (corb_z if sm < s_start else 0.0) + 0.05:
                            z_stub0 = corb_z if sm < s_start else 0.0
                            gn_st = reg_geom(f"{pid}_stub_{g_idx}", pid)
                            g_idx += 1
                            g_lines.append(
                                f'      <geom name="{gn_st}" type="box" pos="{_mm(sm):.6f} 0 {_mm(0.5*(z_stub0+z_bot_cut)):.6f}" '
                                f'size="{_mm(0.5*(sb-sa)):.6f} {_mm(0.5*t_pap):.6f} {_mm(0.5*(z_bot_cut-z_stub0)):.6f}" '
                                f'rgba="{col}" contype="1" conaffinity="1"/>'
                            )
                if z_hi - z_lo > 0.05:
                    gn = reg_geom(f"{pid}_w_{g_idx}", pid)
                    g_idx += 1
                    g_lines.append(
                        f'      <geom name="{gn}" type="box" pos="{_mm(sm):.6f} 0 {_mm(0.5*(z_lo+z_hi)):.6f}" '
                        f'size="{_mm(0.5*(sb-sa)):.6f} {_mm(0.5*t_pap):.6f} {_mm(0.5*(z_hi-z_lo)):.6f}" '
                        f'rgba="{col}" contype="1" conaffinity="1"/>'
                    )

            for tb in sl.get("tabs", []):
                tid = tb["id"]
                s0 = float(tb["edge_p0_mm"][0])
                s1 = float(tb["edge_p1_mm"][0])
                s_mid = 0.5 * (s0 + s1)
                neck = float(tb["neck_width_mm"])
                foot = float(tb["foot_width_mm"])
                depth = float(tb["depth_mm"])
                ngap = float(tb.get("notch_gap_mm", 1.0))
                foot_h = max(1.2, depth - ngap - 0.15)
                gn_n = reg_geom(f"neck_{tid}", pid)
                g_lines.append(
                    f'      <geom name="{gn_n}" type="box" pos="{_mm(s_mid):.6f} 0 {_mm(-0.5*(ngap - 0.15)):.6f}" '
                    f'size="{_mm(0.5*neck):.6f} {_mm(0.5*t_pap):.6f} {_mm(0.5*(ngap - 0.15)):.6f}" '
                    f'rgba="0.90 0.58 0.22 1" contype="1" conaffinity="1"/>'
                )
                tfl = tb.get("fold_line_local_mm")
                gn_f = reg_geom(f"foot_{tid}", pid)
                if tfl and tfl.get("id"):
                    fid = tfl["id"]
                    jname = f"jfold_{fid}"
                    fold_joints.setdefault(fid, []).append(jname)
                    sign_f = +1.0 if fam == "U" else -1.0
                    tab_bodies.append(f"""
      <body name="bf_{tid}" pos="{_mm(s_mid):.6f} 0 {_mm(-ngap):.6f}">
        <joint name="{jname}" type="hinge" axis="{sign_f:.0f} 0 0" range="-100 100"/>
        <geom name="{gn_f}" type="box" pos="{_mm(0.5*foot):.6f} 0 {_mm(-0.15 - 0.5*foot_h):.6f}" size="{_mm(0.5*(neck+foot)):.6f} {_mm(0.5*t_pap):.6f} {_mm(0.5*foot_h):.6f}" rgba="0.86 0.24 0.18 1" contype="1" conaffinity="1"/>
      </body>""")
                else:
                    g_lines.append(
                        f'      <geom name="{gn_f}" type="box" pos="{_mm(s_mid + 0.5*foot):.6f} 0 {_mm(-ngap - 0.15 - 0.5*foot_h):.6f}" '
                        f'size="{_mm(0.5*(neck+foot)):.6f} {_mm(0.5*t_pap):.6f} {_mm(0.5*foot_h):.6f}" '
                        f'rgba="0.86 0.24 0.18 1" contype="1" conaffinity="1"/>'
                    )

        slice_bodies.append(f"""
    <body name="part_{pid}" pos="{hx:.6f} {hy:.6f} {_mm(0.5*t_pap):.6f}" euler="{euler}">
      <joint name="jx_{pid}" type="slide" axis="1 0 0"/>
      <joint name="jy_{pid}" type="slide" axis="0 1 0"/>
      <joint name="jz_{pid}" type="slide" axis="0 0 1"/>
{chr(10).join(g_lines)}{"".join(tab_bodies)}
    </body>""")

    # 3. Sheet 1's 4 dual-hinged perimeter cover lock tabs + Sheet 2 Outer Cover Sleeve (directly from actual PDF!)
    s2_part = next(p for p in manifest["parts"] if p["id"] == "sheet2_outer_cover")
    s1_pdf = pdf_data["parts"]["sheet1_base_spread"] if pdf_data is not None else None
    s2_pdf = pdf_data["parts"]["sheet2_outer_cover"] if pdf_data is not None else None
    s1_cover_tabs_xml = _build_sheet1_cover_tabs_xml(s1_part, t_pap, reg_geom, fold_joints, s1_pdf=s1_pdf)
    s2_xml = _build_sheet2_slotted_cover_xml(s2_part, half_w, half_h, t_pap, "0.16 0.24 0.44 1", "0.18 0.28 0.50 1", reg_geom, fold_joints, s2_pdf=s2_pdf)

    xml = f"""<mujoco model="{manifest['card_id']}_full_card_assembly_witness">
  <compiler angle="degree" coordinate="local" boundmass="0.001" boundinertia="1e-6"/>
  <visual>
    <global offwidth="960" offheight="720" fovy="38"/>
    <headlight ambient="0.42 0.40 0.38" diffuse="0.40 0.38 0.34" specular="0.10 0.10 0.10"/>
  </visual>
  <asset><texture type="skybox" builtin="gradient" rgb1="0.10 0.14 0.24" rgb2="0.03 0.04 0.08" width="512" height="512"/></asset>
  <worldbody>
    <light pos="0.25 0.25 0.40" dir="-0.5 -0.5 -0.75" directional="true" diffuse="0.72 0.68 0.60" castshadow="true"/>
    <body name="part_sheet1_base_spread" pos="0 0 0">
      <joint name="jx_sheet1_base_spread" type="slide" axis="1 0 0"/>
      <joint name="jy_sheet1_base_spread" type="slide" axis="0 1 0"/>
      <joint name="jz_sheet1_base_spread" type="slide" axis="0 0 1"/>
      <body name="sheet1_diag_plate" pos="0 {_mm(origin_y):.6f} 0" euler="0 0 135">
{chr(10).join(s1_geom_lines)}
      </body>{s1_cover_tabs_xml}
    </body>
{s2_xml}{"".join(slice_bodies)}
  </worldbody>
</mujoco>
"""
    with open(xml_path, "w") as f:
        f.write(xml)
    return xml, geom_to_part, fold_joints, {}


def _build_cylinder_full_mjcf(
    manifest: dict,
    xml_path: str,
    pdf_data: Optional[dict] = None,
) -> Tuple[str, Dict[str, str], Dict[str, List[str]], Dict[str, List[Tuple[str, float]]]]:
    """Build real-collision full-card MJCF for `deformable_cylinders_180` directly from ACTUAL 2-sided PDF cutouts!"""
    env = manifest["envelope"]
    kin = manifest["kinematics"]
    t_pap = float(env["paper_thickness_mm"])
    half_w = 0.5 * float(env["open_w_mm"])
    half_h = 0.5 * float(env["open_h_mm"])
    origin_y = float(kin.get("origin_y_mm", 0.0))
    layers = sorted(kin["cylinder_layers"], key=lambda l: l["index"])
    slit_locks = kin.get("slit_lock_joints", [])
    fl_kin = kin.get("flame_topper")
    part_map = {p["id"]: p for p in manifest["parts"]}
    s1_part = part_map["sheet1_base_spread"]

    geom_to_part: Dict[str, str] = {}
    fold_joints: Dict[str, List[str]] = {}
    curl_joints: Dict[str, List[Tuple[str, float]]] = {}

    def reg_geom(gname: str, part_id: str) -> str:
        geom_to_part[gname] = part_id
        return gname

    # 1. Sheet 1 inner spread (|x| <= 136.85) directly from actual PDF cut mask!
    if pdf_data is not None:
        s1_pdf = pdf_data["parts"]["sheet1_base_spread"]
        m_in = slice_mask_region(
            s1_pdf["solid_mask_world"], s1_pdf["x0_mm"], s1_pdf["y0_mm"],
            s1_pdf["px_per_mm_x"], s1_pdf["px_per_mm_y"], True, -136.85, +136.85, -100.5, +100.5,
        )
        s1_boxes = mask_to_merged_boxes_mm(m_in, s1_pdf["x0_mm"], s1_pdf["y0_mm"], s1_pdf["px_per_mm_x"], s1_pdf["px_per_mm_y"], y_axis_down=True, slope_tol_px=2)
    else:
        s1_poly = s1_part["outer_polygon_mm"]
        s1_x0, s1_x1 = min(p[0] for p in s1_poly), max(p[0] for p in s1_poly)
        s1_y0, s1_y1 = min(p[1] for p in s1_poly), max(p[1] for p in s1_poly)
        s1_holes = []
        for sl in s1_part.get("slots", []):
            sx0 = min(float(sl["p0_mm"][0]), float(sl["p1_mm"][0])) - 0.5 * float(sl["width_mm"])
            sx1 = max(float(sl["p0_mm"][0]), float(sl["p1_mm"][0])) + 0.5 * float(sl["width_mm"])
            sy0 = min(float(sl["p0_mm"][1]), float(sl["p1_mm"][1]))
            sy1 = max(float(sl["p0_mm"][1]), float(sl["p1_mm"][1]))
            s1_holes.append((sx0, sx1, sy0, sy1))
        s1_boxes = _subtract_rects_grid(s1_x0, s1_x1, s1_y0, s1_y1, s1_holes)
    s1_geom_lines = []
    for bi, (xa, xb, ya, yb) in enumerate(s1_boxes):
        gn = reg_geom(f"s1_box_{bi}", "sheet1_base_spread")
        s1_geom_lines.append(
            f'      <geom name="{gn}" type="box" pos="{_mm(0.5*(xa+xb)):.6f} {_mm(0.5*(ya+yb)):.6f} 0" '
            f'size="{_mm(0.5*(xb-xa)):.6f} {_mm(0.5*(yb-ya)):.6f} {_mm(0.5*t_pap):.6f}" '
            f'rgba="0.90 0.92 0.88 1" contype="1" conaffinity="1"/>'
        )

    part_bodies: List[str] = []
    layer_colors = ["0.72 0.90 0.84 1", "0.96 0.90 0.76 1", "0.94 0.34 0.50 1"]

    # 2. Cylinder Bands C1..C3 (L & R) directly from ACTUAL PDF masks (chutes, channels, slit-locks & bottom L-hooks!)
    for li, lay in enumerate(layers):
        code = lay["code"]
        R = float(lay["radius_mm"])
        R_c = R + 0.5 * t_pap
        H = float(lay["height_mm"])
        z0 = float(lay["z_bottom_mm"])
        ov = float(lay["slit_overlap_mm"])
        L_band = float(lay["band_length_mm"])
        s_mid = 0.5 * L_band
        col = layer_colors[li % len(layer_colors)]
        my_slits = [sk for sk in slit_locks if int(sk["layer_index"]) == int(lay["index"])]
        slit_hw = 0.5 * float(my_slits[0]["slot_width_mm"]) if my_slits else 0.575

        for side, sgn in (("L", -1.0), ("R", +1.0)):
            bid = f"{code}_{side}"
            bp = part_map[bid]
            my_curls: List[Tuple[str, float]] = []
            g_counter = [0]

            if pdf_data is not None:
                b_pdf = pdf_data["parts"][bid]
                pos_segs_z, neg_segs_z = extract_band_pdf_segments(
                    b_pdf, L_band, H, R, [ov + slit_hw, L_band - ov - slit_hw], max_arc_deg=4.5
                )
            else:
                chute_slots = [s for s in bp.get("slots", []) if s.get("kind") == "open_top_bayonet_chute"]
                s_breaks = {0.0, s_mid, L_band, ov + slit_hw, L_band - ov - slit_hw}
                slit_ranges = []
                for sk in my_slits:
                    sp = float(sk["s_mm"])
                    sw = float(sk["slot_width_mm"])
                    cdir = sk["l_cut_dir"] if side == "L" else sk["r_cut_dir"]
                    slit_ranges.append((sp - 0.5 * sw, sp + 0.5 * sw, float(sk["z_mid_mm"]), cdir))
                    s_breaks.update([max(0.0, sp - 0.5 * sw), min(L_band, sp + 0.5 * sw)])
                chute_ranges = []
                chan_ranges = []
                for cs in chute_slots:
                    sc = float(cs["s_chute_mm"])
                    cw = float(cs["chute_width_mm"])
                    z_ch = float(cs["p0_mm"][1])
                    ch_h = float(cs["width_mm"])
                    p0s, p1s = float(cs["p0_mm"][0]), float(cs["p1_mm"][0])
                    chute_ranges.append((sc - 0.5 * cw, sc + 0.5 * cw, z_ch, ch_h))
                    chan_ranges.append((p0s, p1s, z_ch, ch_h))
                    s_breaks.update([p0s, p1s, sc - 0.5 * cw, sc + 0.5 * cw])
                max_arc = max(0.8, R * math.radians(4.5))

                def _split_wing(pts_raw: List[float]) -> List[Tuple[float, float]]:
                    pts = sorted(pts_raw)
                    dense = [pts[0]]
                    for a, b in zip(pts[:-1], pts[1:]):
                        n = max(1, int(math.ceil((b - a) / max_arc)))
                        for k in range(1, n + 1):
                            dense.append(a + (b - a) * k / n)
                    return [(a, b) for a, b in zip(dense[:-1], dense[1:]) if b - a > 1e-4]

                def _seg_z_spans(sm: float) -> List[Tuple[float, float]]:
                    z_spans = [(0.0, H)]
                    for s0_k, s1_k, z_mid_k, cdir_k in slit_ranges:
                        if s0_k <= sm <= s1_k:
                            z_spans = [(0.0, z_mid_k - 0.05)] if cdir_k == "down" else [(z_mid_k + 0.05, H)]
                            break
                    in_chute = False
                    for c0, c1, z_ch, ch_h in chute_ranges:
                        if c0 <= sm <= c1:
                            z_spans = [(0.0, z_ch - 0.5 * ch_h)]
                            in_chute = True
                            break
                    if not in_chute:
                        for c0, c1, z_ch, ch_h in chan_ranges:
                            if c0 <= sm <= c1:
                                z_spans = [(0.0, z_ch - 0.5 * ch_h), (z_ch + 0.5 * ch_h, H)]
                                break
                    return [(za, zb) for (za, zb) in z_spans if zb - za >= 0.05]

                pos_segs_z = [(sa, sb, _seg_z_spans(0.5 * (sa + sb))) for (sa, sb) in _split_wing([s for s in s_breaks if s >= s_mid - 1e-6])]
                neg_segs_z = [(sa, sb, _seg_z_spans(0.5 * (sa + sb))) for (sa, sb) in reversed(_split_wing([s for s in s_breaks if s <= s_mid + 1e-6]))]

            def _build_col_wing(segs, direction: int, idx: int, prev_dphi: float, indent: str) -> str:
                if idx >= len(segs):
                    return ""
                sa, sb, z_spans = segs[idx]
                sm = 0.5 * (sa + sb)
                ds = sb - sa
                dphi = ds / R
                chord_mm = 2.0 * R_c * math.sin(0.5 * dphi)
                hinge_rad = direction * sgn * (0.5 * (prev_dphi + dphi))
                jnm = f"jcurl_{bid}_{'p' if direction > 0 else 'm'}_{idx}"
                my_curls.append((jnm, hinge_rad))

                rad_shift = -0.42 if side == "L" else +0.45
                x_loc = (sgn * rad_shift) if (sm <= ov + slit_hw or sm >= L_band - ov - slit_hw) else 0.0
                y_ctr = direction * 0.5 * chord_mm
                glines = []
                for za, zb in z_spans:
                    gn = reg_geom(f"{bid}_s_{g_counter[0]}", bid)
                    g_counter[0] += 1
                    glines.append(
                        f'{indent}  <geom name="{gn}" type="box" pos="{_mm(x_loc):.6f} {_mm(y_ctr):.6f} {_mm(0.5*(za+zb)):.6f}" '
                        f'size="{_mm(0.5*t_pap):.6f} {_mm(0.5*chord_mm):.6f} {_mm(0.5*(zb-za)):.6f}" '
                        f'rgba="{col}" contype="1" conaffinity="1"/>'
                    )
                y_piv = 0.0 if idx == 0 else direction * (2.0 * R_c * math.sin(0.5 * prev_dphi))
                nxt = _build_col_wing(segs, direction, idx + 1, dphi, indent + "  ")
                return f"""
{indent}<body name="bc_{jnm}" pos="0 {_mm(y_piv):.6f} 0">
{indent}  <joint name="{jnm}" type="hinge" axis="0 0 1" range="-180 180"/>
{chr(10).join(glines)}{nxt}
{indent}</body>"""

            wing_p = _build_col_wing(pos_segs_z, +1, 0, 0.0, "      ")
            wing_m = _build_col_wing(neg_segs_z, -1, 0, 0.0, "      ")
            curl_joints[bid] = my_curls

            # Bottom L-hook at x = sgn*R, y = origin_y (extracted directly from band's PDF z < 0 pixels when available!)
            tab_x_loc = -sgn * 0.5 * t_pap
            g_lines = []
            tab_bodies = []
            for tb in bp.get("tabs", []):
                tid = tb["id"]
                neck = float(tb["neck_width_mm"])
                foot = float(tb["foot_width_mm"])
                depth = float(tb["depth_mm"])
                ngap = float(tb.get("notch_gap_mm", 1.0))
                tfl = tb.get("fold_line_local_mm")
                if pdf_data is not None:
                    b_pdf = pdf_data["parts"][bid]
                    msk_b = b_pdf["solid_mask"]
                    x0_b, y0_b = b_pdf["x_col0_mm"], b_pdf["y_row0_mm"]
                    px_b, py_b = b_pdf["px_per_mm_x"], b_pdf["px_per_mm_y"]
                    # Neck strictly in z in [-ngap + 0.18, -0.02]
                    nm = slice_mask_region(msk_b, x0_b, y0_b, px_b, py_b, False, s_mid - 10.0, s_mid + 12.0, -ngap + 0.18, -0.02)
                    for ni, (sa, sb, za, zb) in enumerate(mask_to_merged_boxes_mm(nm, x0_b, y0_b, px_b, py_b, y_axis_down=False, slope_tol_px=2)):
                        gn_n = reg_geom(f"neck_{tid}_{ni}", bid)
                        g_lines.append(
                            f'      <geom name="{gn_n}" type="box" pos="{_mm(tab_x_loc):.6f} {_mm(0.5*(sa+sb)-s_mid):.6f} {_mm(0.5*(za+zb)):.6f}" '
                            f'size="{_mm(0.5*t_pap):.6f} {_mm(0.5*(sb-sa)):.6f} {_mm(0.5*(zb-za)):.6f}" rgba="0.90 0.58 0.22 1" contype="1" conaffinity="1"/>'
                        )
                    # Foot strictly in z <= -ngap - 0.18
                    fm = slice_mask_region(msk_b, x0_b, y0_b, px_b, py_b, False, s_mid - 10.0, s_mid + 12.0, -30.0, -ngap - 0.18)
                    f_boxes = mask_to_merged_boxes_mm(fm, x0_b, y0_b, px_b, py_b, y_axis_down=False, slope_tol_px=2)
                    if tfl and tfl.get("id"):
                        fid = tfl["id"]
                        jname = f"jfold_{fid}"
                        fold_joints.setdefault(fid, []).append(jname)
                        ax_y = +1.0 if side == "L" else -1.0
                        fgl = []
                        for fi, (sa, sb, za, zb) in enumerate(f_boxes):
                            gn_f = reg_geom(f"foot_{tid}_{fi}", bid)
                            fgl.append(
                                f'        <geom name="{gn_f}" type="box" pos="0 {_mm(0.5*(sa+sb)-s_mid):.6f} {_mm(0.5*(za+zb)+ngap):.6f}" '
                                f'size="{_mm(0.5*t_pap):.6f} {_mm(0.5*(sb-sa)):.6f} {_mm(0.5*(zb-za)):.6f}" rgba="0.86 0.24 0.18 1" contype="1" conaffinity="1"/>'
                            )
                        tab_bodies.append(f"""
      <body name="bf_{tid}" pos="{_mm(tab_x_loc):.6f} 0 {_mm(-ngap):.6f}">
        <joint name="{jname}" type="hinge" axis="0 {ax_y:.0f} 0" range="-100 100"/>
{chr(10).join(fgl)}
      </body>""")
                    else:
                        for fi, (sa, sb, za, zb) in enumerate(f_boxes):
                            gn_f = reg_geom(f"foot_{tid}_{fi}", bid)
                            g_lines.append(
                                f'      <geom name="{gn_f}" type="box" pos="{_mm(tab_x_loc):.6f} {_mm(0.5*(sa+sb)-s_mid):.6f} {_mm(0.5*(za+zb)):.6f}" '
                                f'size="{_mm(0.5*t_pap):.6f} {_mm(0.5*(sb-sa)):.6f} {_mm(0.5*(zb-za)):.6f}" rgba="0.86 0.24 0.18 1" contype="1" conaffinity="1"/>'
                            )
                else:
                    foot_h = max(1.2, depth - ngap - 0.15)
                    gn_n = reg_geom(f"neck_{tid}", bid)
                    g_lines.append(
                        f'      <geom name="{gn_n}" type="box" pos="{_mm(tab_x_loc):.6f} 0 {_mm(-0.5*(ngap - 0.15)):.6f}" '
                        f'size="{_mm(0.5*t_pap):.6f} {_mm(0.5*neck):.6f} {_mm(0.5*(ngap - 0.15)):.6f}" '
                        f'rgba="0.90 0.58 0.22 1" contype="1" conaffinity="1"/>'
                    )
                    gn_f = reg_geom(f"foot_{tid}", bid)
                    if tfl and tfl.get("id"):
                        fid = tfl["id"]
                        jname = f"jfold_{fid}"
                        fold_joints.setdefault(fid, []).append(jname)
                        ax_y = +1.0 if side == "L" else -1.0
                        tab_bodies.append(f"""
      <body name="bf_{tid}" pos="{_mm(tab_x_loc):.6f} 0 {_mm(-ngap):.6f}">
        <joint name="{jname}" type="hinge" axis="0 {ax_y:.0f} 0" range="-100 100"/>
        <geom name="{gn_f}" type="box" pos="0 {_mm(0.5*foot):.6f} {_mm(-0.15 - 0.5*foot_h):.6f}" size="{_mm(0.5*t_pap):.6f} {_mm(0.5*(neck+foot)):.6f} {_mm(0.5*foot_h):.6f}" rgba="0.86 0.24 0.18 1" contype="1" conaffinity="1"/>
      </body>""")
                    else:
                        g_lines.append(
                            f'      <geom name="{gn_f}" type="box" pos="{_mm(tab_x_loc):.6f} {_mm(0.5*foot):.6f} {_mm(-ngap - 0.15 - 0.5*foot_h):.6f}" '
                            f'size="{_mm(0.5*t_pap):.6f} {_mm(0.5*(neck+foot)):.6f} {_mm(0.5*foot_h):.6f}" '
                            f'rgba="0.86 0.24 0.18 1" contype="1" conaffinity="1"/>'
                        )

            part_bodies.append(f"""
    <body name="part_{bid}" pos="{_mm(sgn*R_c):.6f} {_mm(origin_y):.6f} {_mm(z0):.6f}">
      <joint name="jx_{bid}" type="slide" axis="1 0 0"/>
      <joint name="jy_{bid}" type="slide" axis="0 1 0"/>
      <joint name="jz_{bid}" type="slide" axis="0 0 1"/>
{chr(10).join(g_lines)}{"".join(tab_bodies)}{wing_p}{wing_m}
    </body>""")

        # 3. Circular Disc D_k directly from ACTUAL PDF cut mask (disc + 3 carved slots + 2 protruding rim ears!)
        if lay.get("disc_code"):
            dc = lay["disc_code"]
            dp = part_map[dc]
            R_d = float(lay["disc_radius_mm"])
            z_disc = z0 + float(lay["disc_seat_h_mm"])
            vf_id = dp["fold_lines"][0]["id"]
            fold_joints[vf_id] = [f"jfold_{vf_id}_L", f"jfold_{vf_id}_R"]

            half_xmls = []
            for side, sgn in (("L", -1.0), ("R", +1.0)):
                dg_lines = []
                if pdf_data is not None:
                    d_pdf = pdf_data["parts"][dc]
                    msk_d = d_pdf["solid_mask"]
                    x0_d, y0_d = d_pdf["x_col0_mm"], d_pdf["y_row0_mm"]
                    px_d, py_d = d_pdf["px_per_mm_x"], d_pdf["px_per_mm_y"]
                    hx_lo, hx_hi = (-100.0, -0.08) if side == "L" else (+0.08, +100.0)
                    dm = slice_mask_region(msk_d, x0_d, y0_d, px_d, py_d, False, hx_lo, hx_hi, -100.0, +100.0)
                    for bi, (xa, xb, ya, yb) in enumerate(mask_to_merged_boxes_mm(dm, x0_d, y0_d, px_d, py_d, y_axis_down=False, slope_tol_px=3)):
                        gn = reg_geom(f"{dc}_{side}_pdf_{bi}", dc)
                        dg_lines.append(
                            f'        <geom name="{gn}" type="box" pos="{_mm(0.5*(xa+xb)):.6f} {_mm(0.5*(ya+yb)):.6f} 0" '
                            f'size="{_mm(0.5*(xb-xa)):.6f} {_mm(0.5*(yb-ya)):.6f} {_mm(0.5*t_pap):.6f}" '
                            f'rgba="0.46 0.24 0.18 1" contype="1" conaffinity="1"/>'
                        )
                else:
                    boxes = _build_disc_half_boxes(R_d, side, dp.get("slots", []))
                    for bi, (xa, xb, ya, yb) in enumerate(boxes):
                        gn = reg_geom(f"{dc}_{side}_b{bi}", dc)
                        dg_lines.append(
                            f'        <geom name="{gn}" type="box" pos="{_mm(0.5*(xa+xb)):.6f} {_mm(0.5*(ya+yb)):.6f} 0" '
                            f'size="{_mm(0.5*(xb-xa)):.6f} {_mm(0.5*(yb-ya)):.6f} {_mm(0.5*t_pap):.6f}" '
                            f'rgba="0.46 0.24 0.18 1" contype="1" conaffinity="1"/>'
                        )
                    ear_tb = next((tb for tb in dp.get("tabs", []) if tb.get("edge") == ("left" if side == "L" else "right")), None)
                    if ear_tb:
                        ear_w = float(ear_tb["neck_width_mm"])
                        ear_len = float(ear_tb["depth_mm"])
                        gn_e = reg_geom(f"{dc}_ear_{side}", dc)
                        dg_lines.append(
                            f'        <geom name="{gn_e}" type="box" pos="{_mm(sgn*(R_d + 0.5*ear_len)):.6f} 0 0" '
                            f'size="{_mm(0.5*ear_len):.6f} {_mm(0.5*ear_w):.6f} {_mm(0.5*t_pap):.6f}" '
                            f'rgba="0.86 0.24 0.18 1" contype="1" conaffinity="1"/>'
                        )
                ax_y = +1.0 if side == "L" else -1.0
                half_xmls.append(f"""
      <body name="{dc}_{side}" pos="0 0 0">
        <joint name="jfold_{vf_id}_{side}" type="hinge" axis="0 {ax_y:.0f} 0" range="-95 95"/>
{chr(10).join(dg_lines)}
      </body>""")

            part_bodies.append(f"""
    <body name="part_{dc}" pos="0 {_mm(origin_y):.6f} {_mm(z_disc):.6f}">
      <joint name="jx_{dc}" type="slide" axis="1 0 0"/>
      <joint name="jy_{dc}" type="slide" axis="0 1 0"/>
      <joint name="jz_{dc}" type="slide" axis="0 0 1"/>
      <joint name="jth_{dc}" type="hinge" axis="0 0 1" range="-180 180"/>{"".join(half_xmls)}
    </body>""")

    # 4. Central Spine Core + Flame F1 directly from ACTUAL PDF cut mask!
    if fl_kin is not None:
        fc = fl_kin["code"]
        fp = part_map[fc]
        s_zero = 0.5 * float(fl_kin["width_mm"])
        sh = float(fl_kin["stem_height_mm"])
        fh = float(fl_kin["height_mm"])
        notches = fp.get("core_notches_mm", [])
        tb = fp["tabs"][0]
        tid = tb["id"]
        y_n0 = float(tb["edge_p0_mm"][0]) - s_zero
        y_n1 = float(tb["edge_p1_mm"][0]) - s_zero
        y_mid = 0.5 * (y_n0 + y_n1)
        neck = float(tb["neck_width_mm"])
        foot = float(tb["foot_width_mm"])
        depth = float(tb["depth_mm"])
        ngap = float(tb.get("notch_gap_mm", 1.0))
        tfl = tb["fold_line_local_mm"]
        fid = tfl["id"]
        jname = f"jfold_{fid}"
        fold_joints.setdefault(fid, []).append(jname)

        f_lines = []
        foot_lines = []
        if pdf_data is not None:
            f_pdf = pdf_data["parts"][fc]
            msk_f = f_pdf["solid_mask"]
            x0_f, y0_f = f_pdf["x_col0_mm"], f_pdf["y_row0_mm"]
            px_f, py_f = f_pdf["px_per_mm_x"], f_pdf["px_per_mm_y"]
            # Body + flame + notches + neck strictly above fold crease z >= -ngap + 0.18
            bm = slice_mask_region(msk_f, x0_f, y0_f, px_f, py_f, False, -50.0, 50.0, -ngap + 0.18, 200.0)
            for bi, (sa, sb, za, zb) in enumerate(mask_to_merged_boxes_mm(bm, x0_f, y0_f, px_f, py_f, y_axis_down=False, slope_tol_px=3)):
                gn = reg_geom(f"{fc}_pdf_{bi}", fc)
                f_lines.append(
                    f'      <geom name="{gn}" type="box" pos="0 {_mm(0.5*(sa+sb)-s_zero):.6f} {_mm(0.5*(za+zb)):.6f}" '
                    f'size="{_mm(0.5*t_pap):.6f} {_mm(0.5*(sb-sa)):.6f} {_mm(0.5*(zb-za)):.6f}" rgba="0.96 0.90 0.72 1" contype="1" conaffinity="1"/>'
                )
            # Hinged bottom foot strictly below fold crease z <= -ngap - 0.18
            fm = slice_mask_region(msk_f, x0_f, y0_f, px_f, py_f, False, -50.0, 50.0, -30.0, -ngap - 0.18)
            for bi, (sa, sb, za, zb) in enumerate(mask_to_merged_boxes_mm(fm, x0_f, y0_f, px_f, py_f, y_axis_down=False, slope_tol_px=2)):
                gn_ff = reg_geom(f"foot_{tid}_{bi}", fc)
                foot_lines.append(
                    f'        <geom name="{gn_ff}" type="box" pos="0 {_mm(0.5*(sa+sb)-s_zero-y_mid):.6f} {_mm(0.5*(za+zb)+ngap):.6f}" '
                    f'size="{_mm(0.5*t_pap):.6f} {_mm(0.5*(sb-sa)):.6f} {_mm(0.5*(zb-za)):.6f}" rgba="0.86 0.24 0.18 1" contype="1" conaffinity="1"/>'
                )
        else:
            z_core0 = 0.5 * t_pap + 0.06
            z_taper0 = 39.8
            fi = 0
            n_holes = [(float(nt["y_inner_mm"]), float(nt["y_outer_mm"]),
                        float(nt["z_mm"]) - 0.5 * float(nt["notch_h_mm"]),
                        float(nt["z_mm"]) + 0.5 * float(nt["notch_h_mm"])) for nt in notches]
            core_boxes = _subtract_rects_grid(-2.2, +6.2, z_core0, z_taper0, n_holes)
            for ya, yb, za, zb in core_boxes:
                gn = reg_geom(f"{fc}_c_{fi}", fc)
                fi += 1
                f_lines.append(
                    f'      <geom name="{gn}" type="box" pos="0 {_mm(0.5*(ya+yb)):.6f} {_mm(0.5*(za+zb)):.6f}" '
                    f'size="{_mm(0.5*t_pap):.6f} {_mm(0.5*(yb-ya)):.6f} {_mm(0.5*(zb-za)):.6f}" '
                    f'rgba="0.96 0.90 0.72 1" contype="1" conaffinity="1"/>'
                )
            gn_st = reg_geom(f"{fc}_stem", fc)
            z_fl_wide = sh + 1.8
            f_lines.append(
                f'      <geom name="{gn_st}" type="box" pos="0 {_mm(0.5*(-2.2+2.4)):.6f} {_mm(0.5*(z_taper0+z_fl_wide)):.6f}" '
                f'size="{_mm(0.5*t_pap):.6f} {_mm(0.5*(2.4+2.2)):.6f} {_mm(0.5*(z_fl_wide-z_taper0)):.6f}" '
                f'rgba="0.96 0.90 0.72 1" contype="1" conaffinity="1"/>'
            )
            gn_fl = reg_geom(f"{fc}_flame", fc)
            f_lines.append(
                f'      <geom name="{gn_fl}" type="box" pos="0 0 {_mm(0.5*(z_fl_wide + sh + fh)):.6f}" '
                f'size="{_mm(0.5*t_pap):.6f} {_mm(4.3):.6f} {_mm(0.5*(sh + fh - z_fl_wide)):.6f}" '
                f'rgba="0.98 0.76 0.20 1" contype="1" conaffinity="1"/>'
            )
            foot_h = max(1.2, depth - ngap - 0.15)
            gn_fn = reg_geom(f"neck_{tid}", fc)
            f_lines.append(
                f'      <geom name="{gn_fn}" type="box" pos="0 {_mm(y_mid):.6f} {_mm(0.5*(z_core0 - ngap + 0.15)):.6f}" '
                f'size="{_mm(0.5*t_pap):.6f} {_mm(0.5*neck):.6f} {_mm(0.5*(z_core0 + ngap - 0.15)):.6f}" '
                f'rgba="0.90 0.58 0.22 1" contype="1" conaffinity="1"/>'
            )
            gn_ff = reg_geom(f"foot_{tid}", fc)
            foot_lines.append(
                f'        <geom name="{gn_ff}" type="box" pos="0 {_mm(0.5*foot):.6f} {_mm(-0.15 - 0.5*foot_h):.6f}" '
                f'size="{_mm(0.5*t_pap):.6f} {_mm(0.5*(neck+foot)):.6f} {_mm(0.5*foot_h):.6f}" rgba="0.86 0.24 0.18 1" contype="1" conaffinity="1"/>'
            )

        part_bodies.append(f"""
    <body name="part_{fc}" pos="0 {_mm(origin_y):.6f} {_mm(0.5*t_pap + 0.06):.6f}">
      <joint name="jx_{fc}" type="slide" axis="1 0 0"/>
      <joint name="jy_{fc}" type="slide" axis="0 1 0"/>
      <joint name="jz_{fc}" type="slide" axis="0 0 1"/>
{chr(10).join(f_lines)}
      <body name="bf_{tid}" pos="0 {_mm(y_mid):.6f} {_mm(-ngap):.6f}">
        <joint name="{jname}" type="hinge" axis="0 1 0" range="-100 100"/>
{chr(10).join(foot_lines)}
      </body>
    </body>""")

    # 5. Sheet 1's 4 dual-hinged perimeter cover tabs + Sheet 2 Outer Cover Sleeve (directly from actual PDF!)
    s2_part = part_map["sheet2_outer_cover"]
    s1_pdf = pdf_data["parts"]["sheet1_base_spread"] if pdf_data is not None else None
    s2_pdf = pdf_data["parts"]["sheet2_outer_cover"] if pdf_data is not None else None
    s1_cover_tabs_xml = _build_sheet1_cover_tabs_xml(s1_part, t_pap, reg_geom, fold_joints, s1_pdf=s1_pdf)
    s2_xml = _build_sheet2_slotted_cover_xml(s2_part, half_w, half_h, t_pap, "0.10 0.34 0.36 1", "0.12 0.38 0.40 1", reg_geom, fold_joints, s2_pdf=s2_pdf)

    xml = f"""<mujoco model="{manifest['card_id']}_full_card_assembly_witness">
  <compiler angle="degree" coordinate="local" boundmass="0.001" boundinertia="1e-6"/>
  <visual>
    <global offwidth="960" offheight="720" fovy="38"/>
    <headlight ambient="0.42 0.40 0.38" diffuse="0.40 0.38 0.34" specular="0.10 0.10 0.10"/>
  </visual>
  <asset><texture type="skybox" builtin="gradient" rgb1="0.10 0.14 0.24" rgb2="0.03 0.04 0.08" width="512" height="512"/></asset>
  <worldbody>
    <light pos="0.20 0.20 0.32" dir="-0.5 -0.5 -0.75" directional="true" diffuse="0.72 0.68 0.60" castshadow="true"/>
    <body name="part_sheet1_base_spread" pos="0 0 0">
      <joint name="jx_sheet1_base_spread" type="slide" axis="1 0 0"/>
      <joint name="jy_sheet1_base_spread" type="slide" axis="0 1 0"/>
      <joint name="jz_sheet1_base_spread" type="slide" axis="0 0 1"/>
{chr(10).join(s1_geom_lines)}{s1_cover_tabs_xml}
    </body>
{s2_xml}{"".join(part_bodies)}
  </worldbody>
</mujoco>
"""
    with open(xml_path, "w") as f:
        f.write(xml)
    return xml, geom_to_part, fold_joints, curl_joints


def verify_full_card_assembly_witness(
    manifest: dict,
    sim_dir: str,
    renders_dir: Optional[str] = None,
    quiet: bool = False,
    paths: Optional[CardPaths] = None,
) -> dict:
    """Replay `manifest['assembly_witness']` in a full-card solid-collision MuJoCo model using ACTUAL PDF cutouts!"""
    cid = manifest["card_id"]
    mech = manifest.get("kinematics", {}).get("mechanism_type", "diagonal_sliceform_45")
    aw = manifest.get("assembly_witness")
    if not aw or not aw.get("steps"):
        return {
            "passed": False,
            "error": "Missing assembly_witness in design_manifest.json",
            "total_solid_contacts": -1,
            "max_solid_penetration_mm": -1.0,
            "all_folds_permitted": False,
            "parts_verified": 0,
            "total_parts": len(manifest.get("parts", [])),
        }

    pdf_data = None
    if paths is not None:
        pdf_path = os.path.join(paths.cutouts_dir, manifest["render_profile"]["pdf_filename"])
        if os.path.isfile(pdf_path):
            pdf_data = extract_all_pdf_cutouts(manifest, paths)

    permitted_folds = _collect_permitted_folds(manifest)
    xml_path = os.path.join(sim_dir, "full_card_assembly_witness.xml")
    if mech == "deformable_cylinders_180":
        _, geom_to_part, fold_joints, curl_joints = _build_cylinder_full_mjcf(manifest, xml_path, pdf_data=pdf_data)
    else:
        _, geom_to_part, fold_joints, curl_joints = _build_sliceform_full_mjcf(manifest, xml_path, pdf_data=pdf_data)

    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    # Pre-resolve geom ID -> part_id map for fast inter-part contact inspection
    gid_to_part = {}
    gid_to_name = {}
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
        gid_to_name[gid] = gname
        gid_to_part[gid] = geom_to_part.get(gname, gname)

    def set_j(jname: str, val: float):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = val

    all_part_ids = [p["id"] for p in manifest["parts"]]
    max_step_mm = min(0.12, float(aw.get("max_substep_translation_mm", 0.12)))
    max_rot_deg = min(0.50, float(aw.get("max_substep_rotation_deg", 0.50)))

    # Track current pose, fold angles & flat-to-arc curl of every part (cylinder bands start 100% FLAT = 0.0!)
    cur_poses: Dict[str, dict] = {}
    for idx, pid in enumerate(all_part_ids):
        park_z = -2.5 - 0.5 * idx if pid == "sheet2_outer_cover" else 2.5 + 0.5 * idx
        cur_poses[pid] = {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": park_z * 1000.0, "dtheta_deg": 0.0}
    cur_folds: Dict[str, float] = {fid: 0.0 for fid in fold_joints}
    cur_curls: Dict[str, float] = {bid: 0.0 for bid in curl_joints}

    renderer = mujoco.Renderer(model, height=600, width=800) if renders_dir else None
    rp = manifest.get("render_profile", {})
    lookat = list(rp.get("hero_lookat_m", [0.0, 0.0, 0.028]))
    cam_dist = float(rp.get("corner_distance_m", 0.28)) * 0.92
    snap_panels: List[Tuple[str, np.ndarray]] = []
    n_steps_total = len(aw["steps"])
    snap_step_indices = set(np.linspace(1, max(1, n_steps_total - 1), min(6, max(1, n_steps_total - 1)), dtype=int).tolist())

    total_substeps = 0
    total_solid_contacts = 0
    max_pen_mm = 0.0
    max_observed_step_mm = 0.0
    unpermitted_folds: List[str] = []
    continuity_errors: List[str] = []
    causal_entry_errors: List[str] = []
    collisions: List[dict] = []
    placed_parts: Set[str] = set()
    entered_parts: Set[str] = set()
    step_summaries: List[dict] = []

    def _apply_state_and_forward(poses: Dict[str, dict], folds: Dict[str, float], curls: Dict[str, float]):
        mujoco.mj_resetData(model, data)
        for pid_s, ps_s in poses.items():
            set_j(f"jx_{pid_s}", _mm(ps_s["dx_mm"]))
            set_j(f"jy_{pid_s}", _mm(ps_s["dy_mm"]))
            set_j(f"jz_{pid_s}", _mm(ps_s["dz_mm"]))
            set_j(f"jth_{pid_s}", math.radians(ps_s["dtheta_deg"]))
        for fid_s, ang_s in folds.items():
            for jn_s in fold_joints.get(fid_s, []):
                set_j(jn_s, math.radians(ang_s))
        for bid_s, hlist_s in curl_joints.items():
            cf_s = curls.get(bid_s, 0.0)
            for jnm_s, rad_full_s in hlist_s:
                set_j(jnm_s, cf_s * rad_full_s)
        mujoco.mj_forward(model, data)

    def _part_z_bounds_mm(target_parts: Set[str]) -> Tuple[float, float]:
        z_lo, z_hi = 1e9, -1e9
        for gid in range(model.ngeom):
            if gid_to_part[gid] not in target_parts:
                continue
            zc = float(data.geom_xpos[gid][2]) * 1000.0
            R_g = data.geom_xmat[gid].reshape(3, 3)
            sz = model.geom_size[gid] * 1000.0
            hz = float(abs(R_g[2, 0]) * sz[0] + abs(R_g[2, 1]) * sz[1] + abs(R_g[2, 2]) * sz[2])
            z_lo = min(z_lo, zc - hz)
            z_hi = max(z_hi, zc + hz)
        return z_lo, z_hi

    for s_idx, step in enumerate(aw["steps"]):
        step_id = step["step_id"]
        step_con = 0
        step_pen = 0.0
        step_sub = 0
        for pid in step.get("active_parts", []):
            placed_parts.add(pid)

        for ph in step.get("phases", []):
            ph_name = ph["phase"]
            f_pose = ph.get("from_pose", {})
            t_pose = ph.get("to_pose", {})
            f_fold = ph.get("folds_from_deg", {})
            t_fold = ph.get("folds_to_deg", {})
            f_curl = ph.get("curl_from", {})
            t_curl = ph.get("curl_to", {})

            newly_entering = [pid for pid in f_pose.keys() if pid not in entered_parts]

            # 1. Audit EVERY fold referenced in this phase against permitted fold allowlist, causal entry & continuity!
            for fid in set(list(f_fold.keys()) + list(t_fold.keys())):
                if fid not in permitted_folds:
                    unpermitted_folds.append(f"{step_id}.{ph_name}: unpermitted fold '{fid}'")
                else:
                    owner = permitted_folds[fid]["owner"]
                    if owner not in entered_parts and owner not in newly_entering:
                        causal_entry_errors.append(
                            f"{step_id}.{ph_name}: folded '{fid}' on part '{owner}' before '{owner}' entered!"
                        )
                if fid in f_fold:
                    f_start = float(f_fold[fid])
                    if abs(f_start - cur_folds.get(fid, 0.0)) > 0.05:
                        continuity_errors.append(
                            f"{step_id}.{ph_name}: fold '{fid}' jumped discontinuously {cur_folds.get(fid, 0.0):.2f} -> {f_start:.2f} deg!"
                        )

            # 1b. Audit strict C^0 flat-to-arc curl continuity (cylinder bands MUST start flat=0.0 and roll continuously!)
            for bid in set(list(f_curl.keys()) + list(t_curl.keys())):
                if bid in f_curl:
                    c_start = float(f_curl[bid])
                    if abs(c_start - cur_curls.get(bid, 0.0)) > 0.01:
                        continuity_errors.append(
                            f"{step_id}.{ph_name}: band '{bid}' curl teleported {cur_curls.get(bid, 0.0):.3f} -> {c_start:.3f}!"
                        )
            for pid in newly_entering:
                if pid in curl_joints:
                    c_entry = float(f_curl.get(pid, cur_curls.get(pid, 0.0)))
                    if abs(c_entry) > 0.01:
                        continuity_errors.append(
                            f"{step_id}.{ph_name}: cylinder band '{pid}' entered pre-curved (curl={c_entry:.2f}) instead of flat (0.0)!"
                        )

            # 2. Enforce strict C^0 pose continuity for already-entered parts & strict free-space causal entry for new parts!
            for pid, p0 in f_pose.items():
                if pid in entered_parts:
                    prev = cur_poses[pid]
                    jump_mm = math.sqrt(
                        (float(p0.get("dx_mm", 0.0)) - prev["dx_mm"]) ** 2
                        + (float(p0.get("dy_mm", 0.0)) - prev["dy_mm"]) ** 2
                        + (float(p0.get("dz_mm", 0.0)) - prev["dz_mm"]) ** 2
                    )
                    jump_deg = abs(float(p0.get("dtheta_deg", 0.0)) - prev["dtheta_deg"])
                    if jump_mm > 0.01 or jump_deg > 0.05:
                        continuity_errors.append(
                            f"{step_id}.{ph_name}: part '{pid}' teleported {jump_mm:.3f}mm / {jump_deg:.2f}deg!"
                        )

            if newly_entering and entered_parts:
                _apply_state_and_forward(cur_poses, cur_folds, cur_curls)
                exist_zlo, exist_zhi = _part_z_bounds_mm(entered_parts)
                probe_poses = dict(cur_poses)
                for pid in newly_entering:
                    p0 = f_pose[pid]
                    probe_poses[pid] = {
                        "dx_mm": float(p0.get("dx_mm", 0.0)),
                        "dy_mm": float(p0.get("dy_mm", 0.0)),
                        "dz_mm": float(p0.get("dz_mm", 0.0)),
                        "dtheta_deg": float(p0.get("dtheta_deg", 0.0)),
                    }
                _apply_state_and_forward(probe_poses, cur_folds, cur_curls)
                for pid in newly_entering:
                    nz_lo, nz_hi = _part_z_bounds_mm({pid})
                    clear_above = nz_lo >= exist_zhi + 8.0
                    clear_below = nz_hi <= exist_zlo - 8.0
                    if not (clear_above or clear_below):
                        causal_entry_errors.append(
                            f"{step_id}.{ph_name}: '{pid}' entered at z=[{nz_lo:.1f}, {nz_hi:.1f}]mm inside/too close to existing assembly z=[{exist_zlo:.1f}, {exist_zhi:.1f}]mm!"
                        )
            for pid in newly_entering:
                entered_parts.add(pid)

            # Compute anti-tunneling substep count strictly <= max_step_mm, <= max_rot_deg & <= 0.01 curl
            max_disp = 0.0
            max_rot = 0.0
            max_curl_delta = 0.0
            for pid in set(list(f_pose.keys()) + list(t_pose.keys())):
                p0 = f_pose.get(pid, cur_poses[pid])
                p1 = t_pose.get(pid, p0)
                disp = math.sqrt(
                    (float(p1.get("dx_mm", 0.0)) - float(p0.get("dx_mm", 0.0))) ** 2
                    + (float(p1.get("dy_mm", 0.0)) - float(p0.get("dy_mm", 0.0))) ** 2
                    + (float(p1.get("dz_mm", 0.0)) - float(p0.get("dz_mm", 0.0))) ** 2
                )
                dth = abs(float(p1.get("dtheta_deg", 0.0)) - float(p0.get("dtheta_deg", 0.0)))
                max_disp = max(max_disp, disp)
                max_rot = max(max_rot, dth)
            for fid in set(list(f_fold.keys()) + list(t_fold.keys())):
                max_rot = max(max_rot, abs(float(t_fold.get(fid, 0.0)) - float(f_fold.get(fid, 0.0))))
            for bid in set(list(f_curl.keys()) + list(t_curl.keys())):
                max_curl_delta = max(max_curl_delta, abs(float(t_curl.get(bid, cur_curls.get(bid, 0.0))) - float(f_curl.get(bid, cur_curls.get(bid, 0.0)))))

            n_sub = max(
                2,
                int(math.ceil(max_disp / max_step_mm)),
                int(math.ceil(max_rot / max_rot_deg)),
                int(math.ceil(max_curl_delta / 0.01)),
            )
            if max_disp > 0.0:
                max_observed_step_mm = max(max_observed_step_mm, max_disp / n_sub)

            for k in range(n_sub + 1):
                a = k / n_sub
                for pid in set(list(f_pose.keys()) + list(t_pose.keys())):
                    p0 = f_pose.get(pid, cur_poses[pid])
                    p1 = t_pose.get(pid, p0)
                    cur_poses[pid] = {
                        "dx_mm": (1.0 - a) * float(p0.get("dx_mm", 0.0)) + a * float(p1.get("dx_mm", 0.0)),
                        "dy_mm": (1.0 - a) * float(p0.get("dy_mm", 0.0)) + a * float(p1.get("dy_mm", 0.0)),
                        "dz_mm": (1.0 - a) * float(p0.get("dz_mm", 0.0)) + a * float(p1.get("dz_mm", 0.0)),
                        "dtheta_deg": (1.0 - a) * float(p0.get("dtheta_deg", 0.0)) + a * float(p1.get("dtheta_deg", 0.0)),
                    }
                for fid in set(list(f_fold.keys()) + list(t_fold.keys())):
                    cur_folds[fid] = (1.0 - a) * float(f_fold.get(fid, 0.0)) + a * float(t_fold.get(fid, 0.0))
                for bid in set(list(f_curl.keys()) + list(t_curl.keys())):
                    c0 = float(f_curl.get(bid, cur_curls.get(bid, 0.0)))
                    c1 = float(t_curl.get(bid, c0))
                    cur_curls[bid] = (1.0 - a) * c0 + a * c1

                _apply_state_and_forward(cur_poses, cur_folds, cur_curls)
                total_substeps += 1
                step_sub += 1

                for ci in range(data.ncon):
                    con = data.contact[ci]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    part1, part2 = gid_to_part[g1], gid_to_part[g2]
                    if part1 == part2:
                        continue  # Same rigid/hinged part
                    pen_mm = max(0.0, -float(con.dist) * 1000.0)
                    total_solid_contacts += 1
                    step_con += 1
                    max_pen_mm = max(max_pen_mm, pen_mm)
                    step_pen = max(step_pen, pen_mm)
                    if len(collisions) < 12:
                        collisions.append({
                            "step_id": step_id, "phase": ph_name, "substep": k, "n_sub": n_sub,
                            "part1": part1, "geom1": gid_to_name[g1],
                            "part2": part2, "geom2": gid_to_name[g2],
                            "penetration_mm": round(pen_mm, 4),
                        })

            if renderer is not None and s_idx in snap_step_indices and ph is step["phases"][-1] and len(snap_panels) < 6:
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.lookat[:] = lookat
                cam.distance = cam_dist
                cam.azimuth = -58.0 - 18.0 * len(snap_panels)
                cam.elevation = -24.0
                renderer.update_scene(data, camera=cam)
                lbl = f"{len(snap_panels)+1}. {step_id} | ncon={step_con}, pen={step_pen:.3f}mm"
                snap_panels.append((lbl, renderer.render().copy()))

        step_summaries.append({
            "step_id": step_id,
            "substeps": step_sub,
            "solid_contacts": step_con,
            "max_penetration_mm": round(step_pen, 4),
            "passed": bool(step_con == 0 and step_pen == 0.0),
        })

    # Verify final seated poses (prevents gaming the checker by leaving parts parked in mid-air!)
    final_pose_errors: List[str] = []
    for p in manifest["parts"]:
        pid = p["id"]
        ps = cur_poses[pid]
        if pid == "sheet1_base_spread":
            if abs(ps["dx_mm"]) > 0.05 or abs(ps["dy_mm"]) > 0.05 or abs(ps["dz_mm"]) > 0.05:
                final_pose_errors.append(f"{pid} not at origin: {ps}")
        elif pid == "sheet2_outer_cover":
            if abs(ps["dx_mm"]) > 0.05 or abs(ps["dy_mm"]) > 0.05 or not (-2.5 <= ps["dz_mm"] <= -1.1):
                final_pose_errors.append(f"{pid} not seated beneath Sheet 1: {ps}")
        else:
            if abs(ps["dx_mm"]) > 0.05 or abs(ps["dy_mm"]) > 0.05 or not (-0.05 <= ps["dz_mm"] <= 0.15) or abs(ps["dtheta_deg"]) > 0.1:
                final_pose_errors.append(f"{pid} not at final seated pose: {ps}")
    for p in manifest["parts"]:
        for fl in p.get("fold_lines", []):
            fid = fl["id"]
            if fid in cur_folds and abs(cur_folds[fid]) > 0.5:
                final_pose_errors.append(f"Part fold '{fid}' not flat (0 deg) at end of open assembly: {cur_folds[fid]:.1f} deg")
        for tb in p.get("tabs", []):
            for key_name in ("fold_line_edge_local_mm", "fold_line_local_mm"):
                tfl = tb.get(key_name)
                if tfl and tfl.get("id"):
                    fid = tfl["id"]
                    req_ang = float(tfl.get("max_angle_deg", 90.0))
                    if abs(cur_folds.get(fid, 0.0) - req_ang) > 0.5:
                        final_pose_errors.append(
                            f"Tab fold '{fid}' not locked at {req_ang:.0f} deg at end of assembly: {cur_folds.get(fid, 0.0):.1f} deg"
                        )
    for bid in curl_joints:
        if abs(cur_curls.get(bid, 0.0) - 1.0) > 0.01:
            final_pose_errors.append(f"Cylinder band '{bid}' not curled to 100% (1.0) at end of assembly: {cur_curls.get(bid, 0.0):.2f}")

    conn_n, conn_tot, disconnected_parts = _check_mechanical_connectivity(manifest)
    mech_connected_ok = (len(disconnected_parts) == 0 and conn_n == conn_tot)
    all_folds_ok = (len(unpermitted_folds) == 0)
    continuous_ok = (len(continuity_errors) == 0)
    causal_entry_ok = (len(causal_entry_errors) == 0)
    all_parts_ok = (len(placed_parts) == len(all_part_ids))
    final_seated_ok = (len(final_pose_errors) == 0)
    pdf_duplex_ok = True if pdf_data is None else bool(pdf_data["duplex_ok"])
    passed = bool(
        (total_solid_contacts == 0)
        and (max_pen_mm == 0.0)
        and all_folds_ok
        and continuous_ok
        and causal_entry_ok
        and all_parts_ok
        and final_seated_ok
        and mech_connected_ok
        and pdf_duplex_ok
        and (aw.get("allow_bending_to_fit", True) is False)
        and (aw.get("allow_solid_penetration", True) is False)
    )

    if renders_dir and snap_panels:
        try:
            f_h = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 24)
            f_s = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
        except Exception:
            f_h = f_s = ImageFont.load_default()
        tw, th = 640, 480
        n_cols = 3
        n_rows = max(1, math.ceil(len(snap_panels) / n_cols))
        fig = Image.new("RGB", (tw * n_cols + 32, th * n_rows + 104), (14, 18, 30))
        dr = ImageDraw.Draw(fig)
        dr.text((20, 16), f"[{cid}] TEST I: Full-Card Real-Collision Assembly Witness (Zero Solid Penetration!)",
                fill=(242, 218, 152), font=f_h)
        status_txt = (
            f"{'PASS' if passed else 'FAIL'}: {total_substeps} anti-tunneling substeps (<= {max_observed_step_mm:.2f}mm)  |  "
            f"Solid Contacts = {total_solid_contacts}  |  Max Pen = {max_pen_mm:.4f}mm  |  "
            f"Parts = {len(placed_parts)}/{len(all_part_ids)}  |  Permitted Folds Only = {all_folds_ok}"
        )
        dr.text((20, 54), status_txt, fill=((146, 232, 174) if passed else (246, 130, 124)), font=f_s)
        for idx, (lbl, arr) in enumerate(snap_panels[:6]):
            rr, cc = divmod(idx, n_cols)
            x0, y0 = 8 + cc * (tw + 8), 96 + rr * (th + 8)
            fig.paste(Image.fromarray(arr).resize((tw, th), Image.Resampling.LANCZOS), (x0, y0))
            dr.rectangle([x0, y0, x0 + tw, y0 + 32], fill=(16, 22, 38))
            dr.text((x0 + 8, y0 + 6), lbl[:68], fill=(154, 228, 176), font=f_s)
        fig.save(os.path.join(renders_dir, "tab_slot_07_full_card_assembly_witness.png"))

    if not quiet:
        print(
            f"  [TEST I: Full-Card Assembly] substeps={total_substeps} (max_ds={max_observed_step_mm:.2f}mm), "
            f"solid_contacts={total_solid_contacts}, max_pen={max_pen_mm:.4f}mm, "
            f"parts={len(placed_parts)}/{len(all_part_ids)}, seated={final_seated_ok}, permitted_folds={all_folds_ok} -> {'PASS' if passed else 'FAIL'}"
        )
        if collisions:
            for c in collisions[:5]:
                print(f"    -> COLLISION {c['step_id']}.{c['phase']} [{c['substep']}/{c['n_sub']}]: "
                      f"{c['part1']}.{c['geom1']} x {c['part2']}.{c['geom2']} pen={c['penetration_mm']}mm")

    return {
        "policy": aw.get("policy", ""),
        "geometry_source": "actual_pdf_300dpi" if pdf_data is not None else "manifest_fallback",
        "pdf_duplex_ok": pdf_duplex_ok,
        "pdf_pages": int(pdf_data["n_pages"]) if pdf_data is not None else 0,
        "pdf_min_back_coverage_pct": float(pdf_data["min_back_coverage_pct"]) if pdf_data is not None else 0.0,
        "pdf_duplex_errors": list(pdf_data["duplex_errors"]) if pdf_data is not None else [],
        "total_substeps": total_substeps,
        "max_substep_mm": round(max_observed_step_mm, 4),
        "total_solid_contacts": total_solid_contacts,
        "max_solid_penetration_mm": round(max_pen_mm, 4),
        "all_folds_permitted": all_folds_ok,
        "unpermitted_folds": unpermitted_folds,
        "continuous_ok": continuous_ok,
        "continuity_errors": continuity_errors,
        "causal_entry_ok": causal_entry_ok,
        "causal_entry_errors": causal_entry_errors,
        "final_seated_ok": final_seated_ok,
        "final_pose_errors": final_pose_errors,
        "mechanically_connected": mech_connected_ok,
        "connected_parts": conn_n,
        "disconnected_parts": disconnected_parts,
        "parts_verified": len(placed_parts),
        "total_parts": len(all_part_ids),
        "steps": step_summaries,
        "sample_collisions": collisions,
        "passed": passed,
    }
