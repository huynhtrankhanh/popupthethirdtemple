"""Common Interchange Format (`popup_card.v2`) & Generic Sliceform Kinematics for Multi-Card Pop-Up Engineering.

Every card plugin in `cards/<card_id>/card.py` defines a declarative `CardDefinition` and compiles it via
`export_interchange_manifest()` into a canonical, self-contained JSON document (`build/design_manifest.json`).

All downstream uniform engine pipelines (`render_pipeline.py`, `contact_physics.py`, `cutout_pipeline.py`,
`validator.py`) consume ONLY this interchange JSON + rendered 2D/3D build assets — zero card-specific
hardcoding exists anywhere in `popup_engine/`.
"""

import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

INTERCHANGE_SCHEMA_VERSION = "2.0"
S2 = math.sqrt(2.0) / 2.0


@dataclass
class CardPaths:
    """Standardized directory layout for every card under `cards/<card_id>/`."""
    card_id: str
    card_dir: str

    @property
    def raw_assets_dir(self) -> str:
        return os.path.join(self.card_dir, "assets", "raw")

    @property
    def build_dir(self) -> str:
        return os.path.join(self.card_dir, "build")

    @property
    def processed_dir(self) -> str:
        return os.path.join(self.build_dir, "processed")

    @property
    def meshes_dir(self) -> str:
        return os.path.join(self.build_dir, "meshes")

    @property
    def sim_dir(self) -> str:
        return os.path.join(self.build_dir, "sim")

    @property
    def renders_dir(self) -> str:
        return os.path.join(self.build_dir, "renders")

    @property
    def cutouts_dir(self) -> str:
        return os.path.join(self.build_dir, "cutouts")

    @property
    def manifest_path(self) -> str:
        return os.path.join(self.build_dir, "design_manifest.json")

    @property
    def mjcf_path(self) -> str:
        return os.path.join(self.sim_dir, f"{self.card_id}_popup.xml")

    @property
    def sim_report_path(self) -> str:
        return os.path.join(self.sim_dir, "mujoco_verification_report.json")

    @property
    def contact_report_path(self) -> str:
        return os.path.join(self.sim_dir, "tab_slot_contact_report.json")

    @property
    def realizability_report_path(self) -> str:
        return os.path.join(self.build_dir, "realizability_report.json")

    def ensure_dirs(self):
        for d in (self.build_dir, self.processed_dir, self.meshes_dir, self.sim_dir, self.renders_dir, self.cutouts_dir):
            os.makedirs(d, exist_ok=True)


@dataclass
class EnvelopeSpec:
    """Physical open & folded card envelope specification (defaults to ISO A4 open / ISO A5 folded)."""
    open_w_mm: float = 297.0
    open_h_mm: float = 210.0
    sheet_portrait_w_mm: float = 210.0
    sheet_portrait_h_mm: float = 297.0
    paper_thickness_mm: float = 0.35
    min_margin_mm: float = 5.0

    @property
    def half_w_mm(self) -> float:
        return 0.5 * self.open_w_mm

    @property
    def half_h_mm(self) -> float:
        return 0.5 * self.open_h_mm


@dataclass
class JoinerySpec:
    """Uniform zero-bend sliceform & deformable-cylinder joinery parameters (mm) — thick-paper (0.35–0.55 mm) compatible."""
    half_slot_w_mm: float = 1.15
    base_slot_w_mm: float = 0.95
    base_slot_clearance_mm: float = 0.80
    hook_foot_w_mm: float = 5.0
    hook_depth_mm: float = 6.5


@dataclass
class ArchHoleSpec:
    """Clean cuttable interior archway in slice coordinates (s, z) mm where main body spans [0, length_mm]."""
    s0: float
    s1: float
    z0: float
    z1: float
    arched_top: bool = True

    def polygon(self, n_arc: int = 12) -> List[Tuple[float, float]]:
        cs = 0.5 * (self.s0 + self.s1)
        rs = 0.5 * (self.s1 - self.s0)
        if not self.arched_top or (self.z1 - self.z0) <= rs + 1.5:
            return [(self.s0, self.z0), (self.s1, self.z0), (self.s1, self.z1), (self.s0, self.z1)]
        z_spring = self.z1 - min(rs, 0.42 * (self.z1 - self.z0))
        rz = self.z1 - z_spring
        pts = [(self.s0, self.z0), (self.s1, self.z0), (self.s1, z_spring)]
        for k in range(1, n_arc):
            ang = math.pi * k / n_arc
            pts.append((cs + rs * math.cos(ang), z_spring + rz * math.sin(ang)))
        pts.append((self.s0, z_spring))
        return pts


@dataclass
class BayonetHookSpec:
    """Zero-curl slide-in L-Hook base anchor on U1 or V1 (neck spans [s0, s1], foot extends +foot_width)."""
    id: str
    s_neck_start: float
    neck_width: float
    foot_width: float = 5.0
    depth: float = 6.5
    slot_clearance: float = 0.80

    @property
    def s_neck_end(self) -> float:
        return self.s_neck_start + self.neck_width

    @property
    def total_span(self) -> float:
        return self.neck_width + self.foot_width

    @property
    def slot_length(self) -> float:
        return self.total_span + self.slot_clearance


@dataclass
class SliceSpec:
    """One flat upright sliceform plate in Family U (along uL) or Family V (along uR).

    Supports BOTH rectangular footprints (`s_start_mm = 0.0`, constant `length_mm`) AND arbitrary
    circular/polygonal chord footprints (`s_start_mm > 0.0`, variable `length_mm`)!
    """
    family: str                    # "U" or "V"
    index: int                     # 1..Nu for U, 1..Nv for V
    code: str
    name: str
    short_label: str
    grid_pos_mm: float             # v_pos for U-slices, u_pos for V-slices
    length_mm: float               # Main body span length (s in [s_start_mm, s_start_mm + length_mm])
    max_height_mm: float
    top_profile_sz: List[Tuple[float, float]]  # monotonic s from s_start_mm -> s_end_mm
    s_start_mm: float = 0.0        # Start coordinate of main body along slice axis (>= 0.0)
    art_file: str = ""
    plinth_add_mm: float = 0.0
    corbel_ext_mm: float = 0.0     # Raised corbel ear extending leftward to s_start_mm - corbel_ext_mm
    corbel_z_min_mm: float = 0.0   # Strictly >= 2 * abs(s_min_mm) when s_min_mm < 0 -> zero page dipping!
    holes: List[ArchHoleSpec] = field(default_factory=list)
    base_hooks: List[BayonetHookSpec] = field(default_factory=list)
    sheet_num: int = 3
    sheet_origin_mm: Tuple[float, float] = (20.0, 30.0)
    mass_kg: float = 0.0020

    @property
    def s_end_mm(self) -> float:
        return self.s_start_mm + self.length_mm

    @property
    def s_min_mm(self) -> float:
        return self.s_start_mm - self.corbel_ext_mm

    @property
    def full_width_mm(self) -> float:
        return self.length_mm + self.corbel_ext_mm

    def height_at(self, s: float) -> float:
        pts = self.top_profile_sz
        if s <= pts[0][0]:
            return pts[0][1]
        if s >= pts[-1][0]:
            return pts[-1][1]
        for i in range(len(pts) - 1):
            s0, z0 = pts[i]
            s1, z1 = pts[i + 1]
            if s0 - 1e-6 <= s <= s1 + 1e-6:
                if abs(s1 - s0) < 1e-6:
                    return max(z0, z1)
                return z0 + ((s - s0) / (s1 - s0)) * (z1 - z0)
        return pts[-1][1]

    def outer_polygon_sz(self) -> List[Tuple[float, float]]:
        """Closed CCW polygon in (s, z) mm including raised corbel ear at [s_min_mm, s_start_mm] if present."""
        s0, s1 = self.s_start_mm, self.s_end_mm
        pts = [(s0, 0.0), (s1, 0.0)]
        for s, z in reversed(self.top_profile_sz):
            if abs(s - s1) < 1e-6 and abs(z) < 1e-6:
                continue
            pts.append((s, z))
        if self.corbel_ext_mm > 0.0:
            z_edge = self.top_profile_sz[0][1]
            pts.append((s0 - self.corbel_ext_mm, z_edge))
            pts.append((s0 - self.corbel_ext_mm, self.corbel_z_min_mm))
            pts.append((s0, self.corbel_z_min_mm))
        clean = []
        for p in pts:
            if not clean or math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 1e-4:
                clean.append(p)
        return clean


@dataclass
class SheetMeta:
    """Header title & filename metadata for one printable portrait cutout sheet (Sheet 3+)."""
    sheet_num: int
    filename: str
    title: str
    short_overview_label: str
    include_assembly_guide: bool = False
    guide_box_y0_mm: float = 124.0


@dataclass
class RenderProfile:
    """Card-specific presentation camera defaults & banner metadata consumed by uniform render/cutout pipelines."""
    banner_title: str
    banner_subtitle: str
    cutout_subtitle: str
    pdf_filename: str
    video_filename: str
    hero_lookat_m: Tuple[float, float, float] = (-0.010, 0.014, 0.028)
    hero_distance_m: float = 0.31
    corner_distance_m: float = 0.34
    aerial_lookat_m: Tuple[float, float, float] = (0.0, 0.005, 0.008)
    aerial_distance_m: float = 0.44
    low_distance_m: float = 0.24
    fold_lookat_m: Tuple[float, float, float] = (0.0, 0.008, 0.040)
    fold_distance_m: float = 0.39
    view_titles: Dict[str, str] = field(default_factory=lambda: {
        "hero": "Square-On Front Hero (180° Open)",
        "se34": "Classic 3/4 Corner Perspective",
        "ne34": "East Side 3/4 Perspective",
        "rear": "Rear 3/4 Perspective (360°)",
        "aerial": "Aerial Plan: 90° Sliceform Grid & Spread",
        "low": "Low Architectural Processional View",
        "side": "Square-On Side Elevation",
    })


@dataclass
class CylinderLayerSpec:
    """One concentric deformable curved cylinder drum (+ optional overhanging circular top disc & hidden parallelogram stabilizer)."""
    index: int
    code: str
    name: str
    short_label: str
    radius_mm: float
    z_bottom_mm: float
    height_mm: float
    band_L_origin_mm: Tuple[float, float]
    band_R_origin_mm: Tuple[float, float]
    band_sheet_num: int = 3
    slit_overlap_mm: float = 5.0
    band_hook_neck_mm: float = 6.0
    band_hook_foot_mm: float = 5.0
    band_hook_depth_mm: float = 6.0
    disc_code: Optional[str] = None
    disc_name: str = ""
    disc_short_label: str = ""
    disc_radius_mm: float = 0.0
    disc_seat_h_mm: float = 0.0
    disc_sheet_num: int = 4
    disc_center_mm: Tuple[float, float] = (62.0, 86.0)
    stabilizer_x_mm: float = 0.0
    stabilizer_width_mm: float = 16.0
    stabilizer_hook_neck_mm: float = 4.5
    stabilizer_hook_foot_mm: float = 4.5
    stabilizer_sheet_num: int = 3
    stab_L_origin_mm: Tuple[float, float] = (12.0, 232.0)
    stab_R_origin_mm: Tuple[float, float] = (40.0, 232.0)
    flex_nu: int = 19
    flex_nv: int = 5
    young_pa: float = 2.0e6
    mass_kg: float = 0.0018

    @property
    def band_length_mm(self) -> float:
        return round(math.pi * self.radius_mm + 2.0 * self.slit_overlap_mm, 2)

    @property
    def effective_disc_seat_h_mm(self) -> float:
        if self.disc_seat_h_mm > 0.0:
            return self.disc_seat_h_mm
        return round(max(10.0, self.height_mm - 5.0), 2)


@dataclass
class FlameTopperSpec:
    """Sculpted vertical teardrop flame & candle core topper mounted along X=0 inside the top round candle."""
    code: str = "F1_candle_flame"
    name: str = "F1: Sculpted Candle Flame & Core"
    short_label: str = "F1: Candle Flame"
    z_bottom_mm: float = 72.0
    height_mm: float = 15.0
    width_mm: float = 10.0
    stem_height_mm: float = 24.0
    sheet_num: int = 3
    sheet_origin_mm: Tuple[float, float] = (146.0, 182.0)


@dataclass
class CardDefinition:
    """Complete declarative specification of ONE pop-up card compiled to the Common Interchange Format."""
    card_id: str
    design_name: str
    citation_ref: str
    citation_lines: List[str]
    origin_y_mm: float
    beta_deg: float
    sheets: List[SheetMeta]
    render_profile: RenderProfile
    u_slices: List[SliceSpec] = field(default_factory=list)
    v_slices: List[SliceSpec] = field(default_factory=list)
    mechanism_type: str = "diagonal_sliceform_45"
    cylinder_layers: List[CylinderLayerSpec] = field(default_factory=list)
    flame_topper: Optional[FlameTopperSpec] = None
    envelope: EnvelopeSpec = field(default_factory=EnvelopeSpec)
    joinery: JoinerySpec = field(default_factory=JoinerySpec)
    assembly_guide_steps: List[Tuple[str, str]] = field(default_factory=list)

    @property
    def all_slices(self) -> List[SliceSpec]:
        return self.u_slices + self.v_slices

    @property
    def citation_full(self) -> str:
        return " ".join(self.citation_lines)


def mirror_right_profile(half_xz: List[Tuple[float, float]], width: float, s_center: Optional[float] = None) -> List[Tuple[float, float]]:
    """Mirror a symmetric right-half profile (x from half-width down to 0) centered at `s_center` (default `width/2`)."""
    center = 0.5 * width if s_center is None else s_center
    left = [(round(center - x, 3), round(z, 3)) for (x, z) in half_xz if z > 1e-6]
    right = [(round(center + x, 3), round(z, 3)) for (x, z) in reversed(half_xz) if z > 1e-6]
    clean = []
    for p in left + right:
        if not clean or math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 1e-3:
            clean.append(p)
    return clean


def circular_tiered_profile(
    center_mm: float,
    grid_pos_mm: float,
    tiers_rh: List[Tuple[float, float]],
    center_topper_half_xz: Optional[List[Tuple[float, float]]] = None,
    s_start_override: Optional[float] = None,
    s_end_override: Optional[float] = None,
) -> Tuple[float, float, List[Tuple[float, float]]]:
    """Compute exact circular-chord (s_start, length, top_profile_sz) for a concentric circular tiered solid!

    `tiers_rh`: list of `(radius_mm, height_mm)` from widest bottom tier to narrowest top tier.
    At slice offset `delta = abs(grid_pos_mm - center_mm)`, each tier with `radius > delta` contributes
    a circular chord of half-width `sqrt(radius^2 - delta^2)`.
    Returns `(s_start_mm, length_mm, top_profile_sz)`.
    """
    delta = abs(grid_pos_mm - center_mm)
    active = []
    for r, h in tiers_rh:
        if r > delta + 1e-3:
            hw = round(math.sqrt(r * r - delta * delta), 2)
            active.append((hw, float(h)))
    if not active:
        raise ValueError(f"Slice at grid_pos={grid_pos_mm} lies outside outermost circular tier (center={center_mm}).")

    base_hw = active[0][0]
    s_start = round(center_mm - base_hw, 2) if s_start_override is None else round(s_start_override, 2)
    s_end = round(center_mm + base_hw, 2) if s_end_override is None else round(s_end_override, 2)
    length = round(s_end - s_start, 2)

    # Build symmetric right-half stepped profile from outer half-width down to 0
    right_hw = round(s_end - center_mm, 2)
    left_hw = round(center_mm - s_start, 2)
    half_pts: List[Tuple[float, float]] = [(max(right_hw, left_hw), active[0][1])]
    for i in range(1, len(active)):
        hw_i, h_i = active[i]
        h_prev = active[i - 1][1]
        if hw_i < half_pts[-1][0] - 1.5:
            half_pts.append((hw_i, h_prev))
            half_pts.append((hw_i, h_i))
        else:
            half_pts[-1] = (half_pts[-1][0], max(half_pts[-1][1], h_i))

    if center_topper_half_xz and delta < 1e-3:
        top_h = active[-1][1]
        tx0 = center_topper_half_xz[0][0]
        half_pts.append((tx0, top_h))
        half_pts.extend(center_topper_half_xz)
    else:
        half_pts.append((0.0, active[-1][1]))

    prof = mirror_right_profile(half_pts, length, s_center=center_mm)
    # Clamp outer endpoints cleanly to [s_start, s_end]
    clamped = []
    for s, z in prof:
        sc = max(s_start, min(s_end, s))
        if not clamped or math.hypot(sc - clamped[-1][0], z - clamped[-1][1]) > 1e-3:
            clamped.append((round(sc, 3), round(z, 3)))
    if abs(clamped[0][0] - s_start) > 1e-3:
        clamped.insert(0, (s_start, active[0][1]))
    if abs(clamped[-1][0] - s_end) > 1e-3:
        clamped.append((s_end, active[0][1]))
    return s_start, length, clamped


def solve_sliceform_kinematics(theta_deg: float):
    """Exact closed-form 45° diagonal-spine orthogonal sliceform kinematics for theta in [0°, 180°]."""
    th = math.radians(max(0.0, min(180.0, theta_deg)))
    uL = (-S2 * math.sin(th / 2.0), S2, S2 * math.cos(th / 2.0))
    uR = (+S2 * math.sin(th / 2.0), S2, S2 * math.cos(th / 2.0))
    if abs(math.cos(th / 2.0)) < 1e-12:
        gamma = math.pi / 2.0
    else:
        gamma = math.atan2(S2, -S2 * math.cos(th / 2.0))
        if gamma < 0:
            gamma += math.pi
    v_up = (0.0, math.cos(gamma), math.sin(gamma))
    dot_uv = max(-1.0, min(1.0, uL[0] * uR[0] + uL[1] * uR[1] + uL[2] * uR[2]))
    return uL, uR, v_up, gamma, math.degrees(math.acos(dot_uv))


def compute_half_slot_intersections(card: CardDefinition) -> List[dict]:
    """Compute ALL intersecting gravity-drop zero-bend slide-together half-slots (dense rectangular OR sparse circular!).

    Only pairs (U_i, V_j) whose actual chord spans overlap (`us.s_min < u < us.s_end` and `vs.s_min < v < vs.s_end`)
    receive half-slots — naturally supporting circular, octagonal, and irregular sliceform footprints!
    """
    joints = []
    eps = 0.5  # Require genuine overlap strictly inside both slices' chord bounds
    for us in card.u_slices:
        for vs in card.v_slices:
            if us.index == 1 and vs.index == 1:
                continue  # Spine origin corner (0, 0) where U1 & V1 miter cleanly (or do not meet on a circle)
            u = vs.grid_pos_mm
            v = us.grid_pos_mm
            if not (us.s_min_mm + eps < u < us.s_end_mm - eps and vs.s_min_mm + eps < v < vs.s_end_mm - eps):
                continue

            h_u = us.height_at(u)
            h_v = vs.height_at(v)
            h_min = min(h_u, h_v)

            is_u_corbel = (us.corbel_ext_mm > 0.0 and abs(u - us.s_start_mm) < 1e-6)
            is_v_corbel = (vs.corbel_ext_mm > 0.0 and abs(v - vs.s_start_mm) < 1e-6)
            z_corb_u = us.corbel_z_min_mm if is_u_corbel else 0.0
            z_corb_v = vs.corbel_z_min_mm if is_v_corbel else 0.0
            z_floor = max(z_corb_u, z_corb_v)
            z_mid = round(0.5 * (z_floor + h_min), 2)

            if vs.index == 1:
                u_cut_dir, v_cut_dir = "up", "down"
                u_bridge = round(h_u - z_mid, 2)
                v_bridge = round(z_mid - z_corb_v, 2)
            else:
                u_cut_dir, v_cut_dir = "down", "up"
                u_bridge = round(z_mid - z_corb_u, 2)
                v_bridge = round(h_v - z_mid, 2)

            joints.append({
                "id": f"hslot_U{us.index}_V{vs.index}",
                "u_code": us.code,
                "v_code": vs.code,
                "u_index": us.index,
                "v_index": vs.index,
                "u_mm": u,
                "v_mm": v,
                "h_u_mm": round(h_u, 2),
                "h_v_mm": round(h_v, 2),
                "z_bot_u_mm": round(z_corb_u, 2),
                "z_bot_v_mm": round(z_corb_v, 2),
                "z_bot_cut_u_mm": 0.0,
                "z_bot_cut_v_mm": 0.0,
                "z_mid_mm": z_mid,
                "u_cut_dir": u_cut_dir,
                "v_cut_dir": v_cut_dir,
                "u_solid_bridge_mm": u_bridge,
                "v_solid_bridge_mm": v_bridge,
                "u_end_margin_mm": round(min(u - us.s_min_mm, us.s_end_mm - u), 2),
                "v_end_margin_mm": round(min(v - vs.s_min_mm, vs.s_end_mm - v), 2),
                "slot_width_mm": card.joinery.half_slot_w_mm,
                "is_corbel_joint": bool(is_u_corbel or is_v_corbel),
                "mounting_witness": build_slit_mounting_witness(
                    card.joinery.half_slot_w_mm, card.envelope.paper_thickness_mm, round(h_min - z_mid, 2)
                ),
            })
    return joints


def analytical_folded_extents_mm(card: CardDefinition) -> Dict[str, float]:
    """Compute analytical folded-flat (theta = 0°) radial & lateral extents inside the card envelope."""
    max_r = 0.0
    min_y, max_y = 1e9, -1e9
    for sl in card.all_slices:
        for s, z in sl.outer_polygon_sz():
            u = s if sl.family == "U" else sl.grid_pos_mm
            v = sl.grid_pos_mm if sl.family == "U" else s
            r = S2 * (u + v + z)
            y = card.origin_y_mm + S2 * (u + v - z)
            max_r = max(max_r, r)
            min_y = min(min_y, y)
            max_y = max(max_y, y)
    env = card.envelope
    y_margin = min(env.half_h_mm + min_y, env.half_h_mm - max_y)
    return {
        "max_r_mm": round(max_r, 3),
        "min_y_mm": round(min_y, 3),
        "max_y_mm": round(max_y, 3),
        "min_lat_mm": round(min_y, 3),
        "max_lat_mm": round(max_y, 3),
        "r_margin_mm": round(env.half_w_mm - max_r, 3),
        "y_margin_mm": round(y_margin, 3),
        "lat_margin_mm": round(y_margin, 3),
    }


def _circle_polygon_mm(radius_mm: float, n_pts: int = 36) -> List[List[float]]:
    return [
        [round(radius_mm * math.cos(2.0 * math.pi * i / n_pts), 3),
         round(radius_mm * math.sin(2.0 * math.pi * i / n_pts), 3)]
        for i in range(n_pts)
    ]


def build_tab_mounting_witness(
    neck_mm: float,
    foot_mm: float,
    slot_clearance_mm: float,
    slot_width_mm: float,
    paper_thick_mm: float,
    kind: str,
    cross_block_key: str,
    notch_gap_mm: float = 1.0,
    fold_line_id: Optional[str] = None,
) -> dict:
    """Emit a formal, MuJoCo-replayable SE(3) zero-bend, zero-solid-penetration mounting witness.

    Folding is explicitly distinguished from bending: bending uncreased cardstock is strictly
    forbidden (`requires_bending_to_fit=False`), whereas rigid hinge folding is permitted ONLY
    along explicitly declared `fold_lines` / `fold_line_local_mm` IDs (`permitted_fold_ids_used`).
    """
    is_flat = (kind == "flat_keyed_l_hook")
    waypoints = [
        {"phase": "approach", "dx_mm": round(-foot_mm, 3), "dy_mm": 0.0, "dz_mm": 8.0, "fold_deg": 0.0,
         "note": "Align rigid, unbent tab directly over receiving slot opening"},
        {"phase": "drop_in", "dx_mm": round(-foot_mm, 3), "dy_mm": 0.0, "dz_mm": 0.06, "fold_deg": 0.0,
         "note": "Straight rigid-body drop through slot (0 contacts, 0 solid penetration, 0 bending)"},
        {"phase": "slide_lock", "dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.06, "fold_deg": 0.0,
         "note": f"Straight +{foot_mm:.1f} mm rigid slide to hook L-foot behind solid cardstock (0 solid penetration)"},
    ]
    permitted_folds: List[str] = []
    if (not is_flat) and fold_line_id:
        permitted_folds.append(fold_line_id)
        waypoints.append({
            "phase": "fold_lock_foot", "dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.06, "fold_deg": 90.0,
            "fold_line_id": fold_line_id,
            "note": f"Fold L-foot 0->90 deg flat beneath receiver strictly along permitted crease '{fold_line_id}' (0 contacts)",
        })
    return {
        "policy": "zero_bend_zero_penetration_flat_drop_slide" if is_flat else "zero_bend_zero_penetration_drop_slide_fold",
        "requires_bending_to_fit": False,
        "allow_solid_penetration": False,
        "requires_tab_fold_during_insert": False,
        "requires_post_insert_fold": not is_flat,
        "permitted_fold_ids_used": permitted_folds,
        "drop_clearance_mm": round(slot_clearance_mm, 3),
        "thickness_clearance_mm": round(slot_width_mm - paper_thick_mm, 3),
        "notch_gap_mm": round(notch_gap_mm, 3),
        "lock_axis_slide_mm": round(foot_mm, 3),
        "cross_block_key": cross_block_key,
        "waypoints_local_mm": waypoints,
    }


def build_twist_lock_mounting_witness(
    ear_width_mm: float,
    chute_width_mm: float,
    disc_radius_mm: float,
    cyl_radius_mm: float,
    twist_deg: float,
    channel_h_mm: float,
    paper_thick_mm: float,
    cross_block_key: str,
) -> dict:
    """Emit a formal, whole-disc SE(3) MuJoCo-replayable zero-bend, zero-penetration drop-and-twist witness."""
    return {
        "policy": "zero_bend_zero_penetration_drop_and_twist",
        "requires_bending_to_fit": False,
        "allow_solid_penetration": False,
        "requires_tab_fold_during_insert": False,
        "requires_post_insert_fold": False,
        "permitted_fold_ids_used": [],
        "radial_clearance_mm": round(cyl_radius_mm - disc_radius_mm, 3),
        "drop_clearance_mm": round(chute_width_mm - ear_width_mm, 3),
        "thickness_clearance_mm": round(channel_h_mm - paper_thick_mm, 3),
        "twist_lock_deg": round(twist_deg, 2),
        "cross_block_key": cross_block_key,
        "waypoints_local_mm": [
            {"phase": "approach", "dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 30.0, "dtheta_deg": round(-twist_deg, 2),
             "note": "Align flat rigid circular disc + both radial ears over cylinder's open-top vertical chutes"},
            {"phase": "drop_in", "dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0, "dtheta_deg": round(-twist_deg, 2),
             "note": "Drop entire rigid circular disc straight down inside closed cylinder (0 contacts, 0 bending!)"},
            {"phase": "twist_lock", "dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0, "dtheta_deg": 0.0,
             "note": f"Twist rigid disc +{twist_deg:.1f} deg CCW into both horizontal rim channels (0 contacts!)"},
        ],
    }


def build_slit_mounting_witness(slot_width_mm: float, paper_thick_mm: float, slide_depth_mm: float) -> dict:
    """Emit a formal zero-bend, zero-penetration vertical slide witness for a half-slot or vertical slit-lock."""
    return {
        "policy": "zero_bend_zero_penetration_vertical_slide",
        "requires_bending_to_fit": False,
        "allow_solid_penetration": False,
        "requires_tab_fold_during_insert": False,
        "requires_post_insert_fold": False,
        "permitted_fold_ids_used": [],
        "thickness_clearance_mm": round(slot_width_mm - paper_thick_mm, 3),
        "slide_depth_mm": round(slide_depth_mm, 3),
    }


def flame_outer_polygon_mm(fl: FlameTopperSpec) -> List[List[float]]:
    """Closed CCW polygon in (s, z) mm for the stepped central spine core + candle stem + sculpted teardrop flame.

    Local coordinate mapping: `y = s - 0.5 * fl.width_mm` (for `fl.width_mm = 13.0 mm`, `s_zero = 6.5 mm`).
    When `fl.stem_height_mm > 45.0`:
      - Lower spine core (z in [0, 39.8] mm): y in [-2.2, +6.2] (width 8.4 mm) — at dy = -4.0 mm drop-in,
        occupies y in [-6.2, +2.2], clearing C3 (R=7.0 mm, inner [-6.825, +6.825]), D2 & D1 center slots
        ([-6.6, +2.6]), and Sheet 1 slot ([-6.6, +2.2]) with ZERO contacts and ZERO solid penetration!
      - Horizontal capture notches on +Y edge at D1 & D2 cut y in [+2.4, +6.2] (depth 3.8 mm, web 4.6 mm).
      - Upper candle stem (z in [41.5, sh]): y in [-2.2, +2.4] (4.6 mm wide, strictly inside C3).
      - Teardrop flame (z in [sh, sh + fh]): centered around y = 0.0 ([-4.3, +4.3], strictly above C3).
    """
    s0 = 0.5 * fl.width_mm
    sh = fl.stem_height_mm
    fh = fl.height_mm
    if sh > 45.0:
        y_left = -2.2
        y_core_r = +6.2
        y_stem_r = +2.4
        z_taper0, z_taper1 = 39.8, 41.5
        pts = [
            (s0 + y_left, 0.0),
            (s0 + y_core_r, 0.0),
            (s0 + y_core_r, z_taper0),
            (s0 + y_stem_r, z_taper1),
            (s0 + y_stem_r, sh),
            (s0 + 3.0, sh + 0.16 * fh),
            (s0 + 4.3, sh + 0.40 * fh),
            (s0 + 3.8, sh + 0.66 * fh),
            (s0 + 2.0, sh + 0.86 * fh),
            (s0 + 0.0, sh + fh),
            (s0 - 2.0, sh + 0.86 * fh),
            (s0 - 3.8, sh + 0.66 * fh),
            (s0 - 4.3, sh + 0.40 * fh),
            (s0 - 3.0, sh + 0.16 * fh),
            (s0 + y_left, sh),
        ]
        return [[round(p[0], 3), round(p[1], 3)] for p in pts]
    sw_top = 2.8
    half_right = [
        (sw_top, 0.0),
        (sw_top, sh),
        (0.32 * fl.width_mm, sh + 0.16 * fh),
        (0.48 * fl.width_mm, sh + 0.40 * fh),
        (0.42 * fl.width_mm, sh + 0.66 * fh),
        (0.22 * fl.width_mm, sh + 0.86 * fh),
        (0.0, sh + fh),
    ]
    pts = [(round(s0 + x, 3), round(z, 3)) for (x, z) in half_right]
    for (x, z) in reversed(half_right[:-1]):
        pts.append((round(s0 - x, 3), round(z, 3)))
    return [[p[0], p[1]] for p in pts]


_flame_outer_polygon_mm = flame_outer_polygon_mm


def _build_sheet1_cover_lock_hardware(env: EnvelopeSpec, jn: JoinerySpec) -> Tuple[List[dict], List[dict], List[List[float]]]:
    """Build 4 glue-free, zero-bend, permitted-fold perimeter L-hooks on Sheet 1 + 4 matching border slots on Sheet 2.

    Sheet 1 inner spread spans [-137, +137] x [-100, +100] mm (leaving a clean 5.0 mm A4 print margin even with
    6.5 mm perimeter tabs reaching +/-143.5 mm). Each tab has TWO explicitly permitted valley fold lines:
      1. `fold_S1_{tag}_down` (along x = +/-137 mm): folds 90 deg DOWN before mating Sheet 2
      2. `fold_S1_{tag}_lock` (2.20 mm out, strictly below Sheet 2's underside): folds 90 deg FLAT beneath Sheet 2
    Sheet 2 (full 297 x 210 mm) has 4 matching 12.8 x 0.95 mm vertical border slots at x = +/-137 mm (11.5 mm from edge).
    """
    sx_edge = 137.0
    sy_half = 100.0
    neck = 8.0
    foot = 4.0
    depth = 6.5
    ngap = 2.20
    clr = jn.base_slot_clearance_mm
    s1_poly = [[-sx_edge, -sy_half], [sx_edge, -sy_half], [sx_edge, sy_half], [-sx_edge, sy_half]]

    s1_tabs: List[dict] = []
    s2_slots: List[dict] = []
    specs = [
        ("BL", -sx_edge, -80.0, "left"),
        ("TL", -sx_edge, +80.0, "left"),
        ("BR", +sx_edge, -80.0, "right"),
        ("TR", +sx_edge, +80.0, "right"),
    ]
    for tag, x_e, y_c, edge in specs:
        tab_id = f"hook_S1_{tag}"
        slot_id = f"slot_cover_{tag}"
        f_down = f"fold_S1_{tag}_down"
        f_lock = f"fold_S1_{tag}_lock"
        sgn = -1.0 if edge == "left" else +1.0
        # Drop-and-slide slot on Sheet 2: when Sheet 2 rises at dy = +foot (+4.0 mm), slot [y_c - 8.4, y_c + 4.4]
        # sits at [y_c - 4.4, y_c + 8.4], clearing hanging tab [y_c - 4.0, y_c + 8.0] with 0.40 mm on both ends!
        y_sl0 = round(y_c - 0.5 * neck - foot - 0.5 * clr, 3)
        y_sl1 = round(y_c + 0.5 * neck + 0.5 * clr, 3)
        s2_slots.append({
            "id": slot_id,
            "kind": "cover_border_lock_slot",
            "owner_part_id": "sheet1_base_spread",
            "label": f"S1-{tag}",
            "p0_mm": [round(x_e, 3), y_sl0],
            "p1_mm": [round(x_e, 3), y_sl1],
            "lock_center_mm": [round(x_e, 3), round(y_c, 3)],
            "width_mm": jn.base_slot_w_mm,
            "length_mm": round(y_sl1 - y_sl0, 3),
            "receives_tab_id": tab_id,
        })
        mw = build_tab_mounting_witness(
            neck, foot, clr, jn.base_slot_w_mm, env.paper_thickness_mm,
            "bayonet_l_hook", "sheet2_outer_cover", notch_gap_mm=ngap, fold_line_id=f_lock,
        )
        mw["requires_tab_fold_during_insert"] = True
        mw["permitted_fold_ids_used"] = [f_down, f_lock]
        s1_tabs.append({
            "id": tab_id,
            "label": f"S1-{tag}\u2192",
            "kind": "bayonet_l_hook",
            "edge": edge,
            "edge_p0_mm": [round(x_e, 3), round(y_c - 0.5 * neck, 3)],
            "edge_p1_mm": [round(x_e, 3), round(y_c + 0.5 * neck, 3)],
            "neck_width_mm": neck,
            "wing_width_mm": round(neck + foot, 3),
            "foot_width_mm": foot,
            "depth_mm": depth,
            "notch_gap_mm": ngap,
            "slot_clearance_mm": clr,
            "target_part_id": "sheet2_outer_cover",
            "target_slot_id": slot_id,
            "fold_line_edge_local_mm": {
                "id": f_down,
                "kind": "valley",
                "p0_mm": [round(x_e, 3), round(y_c - 0.5 * neck, 3)],
                "p1_mm": [round(x_e, 3), round(y_c + 0.5 * neck, 3)],
                "max_angle_deg": 90.0,
            },
            "fold_line_local_mm": {
                "id": f_lock,
                "kind": "valley",
                "p0_mm": [round(x_e + sgn * ngap, 3), round(y_c - 0.5 * neck, 3)],
                "p1_mm": [round(x_e + sgn * ngap, 3), round(y_c + 0.5 * neck, 3)],
                "z_mm": round(-ngap, 3),
                "max_angle_deg": 90.0,
            },
            "mounting_witness": mw,
        })
    return s1_tabs, s2_slots, s1_poly


def _build_sheet2_lock_witness_step(step_id: str) -> dict:
    """Complete zero-bend, zero-penetration Sheet 1 <-> Sheet 2 mechanical lock witness using permitted folds."""
    tags = ("BL", "TL", "BR", "TR")
    down_ids = [f"fold_S1_{t}_down" for t in tags]
    lock_ids = [f"fold_S1_{t}_lock" for t in tags]
    return {
        "step_id": step_id,
        "description": "Fold Sheet 1's 4 perimeter lock tabs 90 deg down at permitted edge creases, bring in Sheet 2 below (dy=+4mm, dz=-24mm) and pre-crease its center mountain fold, raise Sheet 2 onto all 4 tabs, slide -4mm to lock, and fold all 4 tab feet 90 deg flat underneath Sheet 2.",
        "active_parts": ["sheet1_base_spread", "sheet2_outer_cover"],
        "phases": [
            {
                "phase": "fold_cover_tabs_down",
                "from_pose": {},
                "to_pose": {},
                "folds_from_deg": {fid: 0.0 for fid in down_ids},
                "folds_to_deg": {fid: 90.0 for fid in down_ids},
            },
            {
                "phase": "precrease_mountain_fold",
                "from_pose": {"sheet2_outer_cover": {"dx_mm": 0.0, "dy_mm": 4.0, "dz_mm": -24.0}},
                "to_pose": {"sheet2_outer_cover": {"dx_mm": 0.0, "dy_mm": 4.0, "dz_mm": -24.0}},
                "folds_from_deg": {"fold_cover_spine": 0.0},
                "folds_to_deg": {"fold_cover_spine": -26.0},
            },
            {
                "phase": "unfold_cover_flat",
                "from_pose": {"sheet2_outer_cover": {"dx_mm": 0.0, "dy_mm": 4.0, "dz_mm": -24.0}},
                "to_pose": {"sheet2_outer_cover": {"dx_mm": 0.0, "dy_mm": 4.0, "dz_mm": -24.0}},
                "folds_from_deg": {"fold_cover_spine": -26.0},
                "folds_to_deg": {"fold_cover_spine": 0.0},
            },
            {
                "phase": "raise_cover_onto_tabs",
                "from_pose": {"sheet2_outer_cover": {"dx_mm": 0.0, "dy_mm": 4.0, "dz_mm": -24.0}},
                "to_pose": {"sheet2_outer_cover": {"dx_mm": 0.0, "dy_mm": 4.0, "dz_mm": -1.55}},
                "folds_from_deg": {"fold_cover_spine": 0.0},
                "folds_to_deg": {"fold_cover_spine": 0.0},
            },
            {
                "phase": "slide_lock_cover",
                "from_pose": {"sheet2_outer_cover": {"dx_mm": 0.0, "dy_mm": 4.0, "dz_mm": -1.55}},
                "to_pose": {"sheet2_outer_cover": {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": -1.55}},
                "folds_from_deg": {"fold_cover_spine": 0.0},
                "folds_to_deg": {"fold_cover_spine": 0.0},
            },
            {
                "phase": "fold_cover_lock_feet",
                "from_pose": {"sheet2_outer_cover": {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": -1.55}},
                "to_pose": {"sheet2_outer_cover": {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": -1.55}},
                "folds_from_deg": {fid: 0.0 for fid in lock_ids},
                "folds_to_deg": {fid: 90.0 for fid in lock_ids},
            },
        ],
    }


def build_sliceform_assembly_witness(card: CardDefinition, parts: List[dict], half_slots: List[dict]) -> dict:
    """Emit a formal, full-card zero-bend, zero-solid-penetration step-by-step assembly witness."""
    u1 = card.u_slices[0]
    v1 = card.v_slices[0]
    u_upper = card.u_slices[1:]
    v_upper = card.v_slices[1:]
    foot_u1 = u1.base_hooks[0].foot_width if u1.base_hooks else card.joinery.hook_foot_w_mm
    foot_v1 = v1.base_hooks[0].foot_width if v1.base_hooks else card.joinery.hook_foot_w_mm
    u1_part = next(p for p in parts if p["id"] == u1.code)
    v1_part = next(p for p in parts if p["id"] == v1.code)
    u1_folds = [t["fold_line_local_mm"]["id"] for t in u1_part.get("tabs", []) if t.get("fold_line_local_mm")]
    v1_folds = [t["fold_line_local_mm"]["id"] for t in v1_part.get("tabs", []) if t.get("fold_line_local_mm")]
    z_entry_u1 = 36.0
    z_entry_v1 = round(u1.max_height_mm + card.joinery.hook_depth_mm + 14.0, 2)
    z_lift = round(max(u1.max_height_mm, v1.max_height_mm) + 12.0, 2)
    z_v_start = round(z_lift + max([u.max_height_mm for u in u_upper] + [v.max_height_mm for v in v_upper], default=50.0) + 12.0, 2)
    z_seat = 0.06  # +0.06 mm above Sheet 1 top face (zero solid penetration)

    steps = [
        {
            "step_id": "step_01_base_sheet1",
            "description": "Place Sheet 1 (Base Spread) flat on work surface.",
            "active_parts": ["sheet1_base_spread"],
            "phases": [{
                "phase": "place_base",
                "from_pose": {"sheet1_base_spread": {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0}},
                "to_pose": {"sheet1_base_spread": {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0}},
                "folds_from_deg": {}, "folds_to_deg": {},
            }],
        },
        {
            "step_id": f"step_02_mount_{u1.code}",
            "description": f"Drop {u1.code} straight into Sheet 1 base slots (dx=-{foot_u1:.1f}mm), slide +{foot_u1:.1f}mm, fold feet 90 deg at permitted creases.",
            "active_parts": [u1.code],
            "phases": [
                {
                    "phase": "drop_in",
                    "from_pose": {u1.code: {"dx_mm": -foot_u1, "dy_mm": 0.0, "dz_mm": z_entry_u1}},
                    "to_pose": {u1.code: {"dx_mm": -foot_u1, "dy_mm": 0.0, "dz_mm": z_seat}},
                    "folds_from_deg": {fid: 0.0 for fid in u1_folds},
                    "folds_to_deg": {fid: 0.0 for fid in u1_folds},
                },
                {
                    "phase": "slide_lock",
                    "from_pose": {u1.code: {"dx_mm": -foot_u1, "dy_mm": 0.0, "dz_mm": z_seat}},
                    "to_pose": {u1.code: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": z_seat}},
                    "folds_from_deg": {fid: 0.0 for fid in u1_folds},
                    "folds_to_deg": {fid: 0.0 for fid in u1_folds},
                },
                {
                    "phase": "fold_lock_feet",
                    "from_pose": {u1.code: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": z_seat}},
                    "to_pose": {u1.code: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": z_seat}},
                    "folds_from_deg": {fid: 0.0 for fid in u1_folds},
                    "folds_to_deg": {fid: 90.0 for fid in u1_folds},
                },
            ],
        },
        {
            "step_id": f"step_03_mount_{v1.code}",
            "description": f"Drop {v1.code} straight into Sheet 1 base slots (dx=-{foot_v1:.1f}mm, clearing {u1.code} spine miter), slide +{foot_v1:.1f}mm, fold feet 90 deg.",
            "active_parts": [v1.code],
            "phases": [
                {
                    "phase": "drop_in",
                    "from_pose": {v1.code: {"dx_mm": -foot_v1, "dy_mm": 0.0, "dz_mm": z_entry_v1}},
                    "to_pose": {v1.code: {"dx_mm": -foot_v1, "dy_mm": 0.0, "dz_mm": z_seat}},
                    "folds_from_deg": {fid: 0.0 for fid in v1_folds},
                    "folds_to_deg": {fid: 0.0 for fid in v1_folds},
                },
                {
                    "phase": "slide_lock",
                    "from_pose": {v1.code: {"dx_mm": -foot_v1, "dy_mm": 0.0, "dz_mm": z_seat}},
                    "to_pose": {v1.code: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": z_seat}},
                    "folds_from_deg": {fid: 0.0 for fid in v1_folds},
                    "folds_to_deg": {fid: 0.0 for fid in v1_folds},
                },
                {
                    "phase": "fold_lock_feet",
                    "from_pose": {v1.code: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": z_seat}},
                    "to_pose": {v1.code: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": z_seat}},
                    "folds_from_deg": {fid: 0.0 for fid in v1_folds},
                    "folds_to_deg": {fid: 90.0 for fid in v1_folds},
                },
            ],
        },
        {
            "step_id": "step_04_stage_upper_U",
            "description": f"Position upper U-panels ({', '.join(u.code for u in u_upper)}) cleanly above U1+V1 at z={z_lift}mm.",
            "active_parts": [u.code for u in u_upper],
            "phases": [{
                "phase": "stage_elevated",
                "from_pose": {u.code: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": z_lift + 30.0} for u in u_upper},
                "to_pose": {u.code: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": z_lift} for u in u_upper},
                "folds_from_deg": {}, "folds_to_deg": {},
            }],
        },
    ]

    for vs in v_upper:
        steps.append({
            "step_id": f"step_05_interlock_{vs.code}",
            "description": f"Slide {vs.code} straight DOWN into upper U-panels' half-slots (z={z_v_start}->{z_lift}mm, 0 contacts).",
            "active_parts": [vs.code],
            "phases": [{
                "phase": "vertical_halfslot_slide",
                "from_pose": {vs.code: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": z_v_start}},
                "to_pose": {vs.code: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": z_lift}},
                "folds_from_deg": {}, "folds_to_deg": {},
            }],
        })

    upper_ids = [u.code for u in u_upper] + [v.code for v in v_upper]
    steps.append({
        "step_id": "step_06_lower_upper_grid",
        "description": "Lower interlocked upper grid straight DOWN onto U1 + V1 base cradle (0 contacts).",
        "active_parts": upper_ids,
        "phases": [{
            "phase": "gravity_drop_lock",
            "from_pose": {pid: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": z_lift} for pid in upper_ids},
            "to_pose": {pid: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": z_seat} for pid in upper_ids},
            "folds_from_deg": {}, "folds_to_deg": {},
        }],
    })

    steps.append(_build_sheet2_lock_witness_step("step_07_mount_sheet2"))

    return {
        "policy": "zero_bend_zero_solid_penetration_permitted_folds_only",
        "allow_bending_to_fit": False,
        "allow_solid_penetration": False,
        "max_substep_translation_mm": 0.12,
        "max_substep_rotation_deg": 0.5,
        "steps": steps,
    }


def build_cylinder_assembly_witness(
    card: CardDefinition,
    parts: List[dict],
    cyl_kin: List[dict],
    slit_locks: List[dict],
    flame_kin: Optional[dict],
) -> dict:
    """Emit a formal, full-card zero-bend, zero-solid-penetration step-by-step assembly witness for deformable cylinders."""
    part_map = {p["id"]: p for p in parts}
    steps = [
        {
            "step_id": "step_01_base_sheet1",
            "description": "Place Sheet 1 (Base Spread) flat on work surface.",
            "active_parts": ["sheet1_base_spread"],
            "phases": [{
                "phase": "place_base",
                "from_pose": {"sheet1_base_spread": {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0}},
                "to_pose": {"sheet1_base_spread": {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0}},
                "folds_from_deg": {}, "folds_to_deg": {},
            }],
        },
    ]

    step_num = 2
    for li, lay in enumerate(cyl_kin):
        code = lay["code"]
        bL, bR = f"{code}_L", f"{code}_R"
        H = float(lay["height_mm"])
        R = float(lay["radius_mm"])
        z_stage = round(max(24.0, H + 8.0), 2)
        pL = part_map[bL]
        pR = part_map[bR]
        foot_mm = float(pL["tabs"][0]["foot_width_mm"])
        c_folds = [t["fold_line_local_mm"]["id"] for p in (pL, pR) for t in p.get("tabs", []) if t.get("fold_line_local_mm")]

        # 1. Flat-to-arc rolling in unobstructed free space (0.0 flat -> 1.0 curved), then vertical slit-lock mating!
        z_stage = round(max(28.0, H + 8.0), 2)
        phases_drum = [
            {
                "phase": "curl_flat_to_arc",
                "from_pose": {
                    bL: {"dx_mm": 0.0, "dy_mm": -foot_mm, "dz_mm": z_stage},
                    bR: {"dx_mm": 0.0, "dy_mm": -foot_mm, "dz_mm": z_stage + H + 12.0},
                },
                "to_pose": {
                    bL: {"dx_mm": 0.0, "dy_mm": -foot_mm, "dz_mm": z_stage},
                    bR: {"dx_mm": 0.0, "dy_mm": -foot_mm, "dz_mm": z_stage + H + 12.0},
                },
                "curl_from": {bL: 0.0, bR: 0.0},
                "curl_to": {bL: 1.0, bR: 1.0},
                "folds_from_deg": {fid: 0.0 for fid in c_folds},
                "folds_to_deg": {fid: 0.0 for fid in c_folds},
            },
            {
                "phase": "vertical_slitlock_mate",
                "from_pose": {
                    bL: {"dx_mm": 0.0, "dy_mm": -foot_mm, "dz_mm": z_stage},
                    bR: {"dx_mm": 0.0, "dy_mm": -foot_mm, "dz_mm": z_stage + H + 12.0},
                },
                "to_pose": {
                    bL: {"dx_mm": 0.0, "dy_mm": -foot_mm, "dz_mm": z_stage},
                    bR: {"dx_mm": 0.0, "dy_mm": -foot_mm, "dz_mm": z_stage},
                },
                "curl_from": {bL: 1.0, bR: 1.0},
                "curl_to": {bL: 1.0, bR: 1.0},
                "folds_from_deg": {fid: 0.0 for fid in c_folds},
                "folds_to_deg": {fid: 0.0 for fid in c_folds},
            },
            {
                "phase": "drop_in",
                "from_pose": {
                    bL: {"dx_mm": 0.0, "dy_mm": -foot_mm, "dz_mm": z_stage},
                    bR: {"dx_mm": 0.0, "dy_mm": -foot_mm, "dz_mm": z_stage},
                },
                "to_pose": {
                    bL: {"dx_mm": 0.0, "dy_mm": -foot_mm, "dz_mm": 0.0},
                    bR: {"dx_mm": 0.0, "dy_mm": -foot_mm, "dz_mm": 0.0},
                },
                "folds_from_deg": {fid: 0.0 for fid in c_folds},
                "folds_to_deg": {fid: 0.0 for fid in c_folds},
            },
            {
                "phase": "slide_lock",
                "from_pose": {
                    bL: {"dx_mm": 0.0, "dy_mm": -foot_mm, "dz_mm": 0.0},
                    bR: {"dx_mm": 0.0, "dy_mm": -foot_mm, "dz_mm": 0.0},
                },
                "to_pose": {
                    bL: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0},
                    bR: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0},
                },
                "folds_from_deg": {fid: 0.0 for fid in c_folds},
                "folds_to_deg": {fid: 0.0 for fid in c_folds},
            },
        ]
        if c_folds:
            phases_drum.append({
                "phase": "fold_lock_feet",
                "from_pose": {
                    bL: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0},
                    bR: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0},
                },
                "to_pose": {
                    bL: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0},
                    bR: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0},
                },
                "folds_from_deg": {fid: 0.0 for fid in c_folds},
                "folds_to_deg": {fid: 90.0 for fid in c_folds},
            })
        steps.append({
            "step_id": f"step_{step_num:02d}_mount_{code}",
            "description": f"Slit-lock {bR} straight DOWN onto {bL}, drop closed {code} into receiving slots (dy=-{foot_mm:.1f}mm), slide +{foot_mm:.1f}mm" + (" and fold underside feet 90 deg." if c_folds else " (flat keyed hooks, 0 fold)."),
            "active_parts": [bL, bR],
            "phases": phases_drum,
        })
        step_num += 1

        if lay.get("disc_code"):
            dc = lay["disc_code"]
            dp = part_map[dc]
            vf_id = dp["fold_lines"][0]["id"]
            tw_deg = float(dp["tabs"][0]["mounting_witness"]["twist_lock_deg"])
            steps.append({
                "step_id": f"step_{step_num:02d}_mount_{dc}",
                "description": f"Pre-fold {dc} along permitted valley crease '{vf_id}', drop flat rigid disc into {code}'s open-top chutes (-{tw_deg:.1f} deg), twist +{tw_deg:.1f} deg CCW.",
                "active_parts": [dc],
                "phases": [
                    {
                        "phase": "precrease_valley_fold",
                        "from_pose": {dc: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 28.0, "dtheta_deg": -tw_deg}},
                        "to_pose": {dc: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 28.0, "dtheta_deg": -tw_deg}},
                        "folds_from_deg": {vf_id: 0.0},
                        "folds_to_deg": {vf_id: 45.0},
                    },
                    {
                        "phase": "unfold_disc_flat",
                        "from_pose": {dc: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 28.0, "dtheta_deg": -tw_deg}},
                        "to_pose": {dc: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 28.0, "dtheta_deg": -tw_deg}},
                        "folds_from_deg": {vf_id: 45.0},
                        "folds_to_deg": {vf_id: 0.0},
                    },
                    {
                        "phase": "drop_in",
                        "from_pose": {dc: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 28.0, "dtheta_deg": -tw_deg}},
                        "to_pose": {dc: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0, "dtheta_deg": -tw_deg}},
                        "folds_from_deg": {vf_id: 0.0},
                        "folds_to_deg": {vf_id: 0.0},
                    },
                    {
                        "phase": "twist_lock",
                        "from_pose": {dc: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0, "dtheta_deg": -tw_deg}},
                        "to_pose": {dc: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0, "dtheta_deg": 0.0}},
                        "folds_from_deg": {vf_id: 0.0},
                        "folds_to_deg": {vf_id: 0.0},
                    },
                ],
            })
            step_num += 1

    if flame_kin is not None:
        fc = flame_kin["code"]
        fp = part_map[fc]
        f_foot = float(fp["tabs"][0]["foot_width_mm"])
        f_folds = [t["fold_line_local_mm"]["id"] for t in fp.get("tabs", []) if t.get("fold_line_local_mm")]
        steps.append({
            "step_id": f"step_{step_num:02d}_mount_{fc}",
            "description": f"Drop Notched Spine Core + Flame {fc} straight down through C3, D2, D1 & Sheet 1 (dy=-{f_foot:.1f}mm), slide +{f_foot:.1f}mm to engage notches & fold foot 90 deg.",
            "active_parts": [fc],
            "phases": [
                {
                    "phase": "drop_in",
                    "from_pose": {fc: {"dx_mm": 0.0, "dy_mm": -f_foot, "dz_mm": 76.0}},
                    "to_pose": {fc: {"dx_mm": 0.0, "dy_mm": -f_foot, "dz_mm": 0.0}},
                    "folds_from_deg": {fid: 0.0 for fid in f_folds},
                    "folds_to_deg": {fid: 0.0 for fid in f_folds},
                },
                {
                    "phase": "slide_lock",
                    "from_pose": {fc: {"dx_mm": 0.0, "dy_mm": -f_foot, "dz_mm": 0.0}},
                    "to_pose": {fc: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0}},
                    "folds_from_deg": {fid: 0.0 for fid in f_folds},
                    "folds_to_deg": {fid: 0.0 for fid in f_folds},
                },
                {
                    "phase": "fold_lock_feet",
                    "from_pose": {fc: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0}},
                    "to_pose": {fc: {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0}},
                    "folds_from_deg": {fid: 0.0 for fid in f_folds},
                    "folds_to_deg": {fid: 90.0 for fid in f_folds},
                },
            ],
        })
        step_num += 1

    steps.append(_build_sheet2_lock_witness_step(f"step_{step_num:02d}_mount_sheet2"))

    return {
        "policy": "zero_bend_zero_solid_penetration_permitted_folds_only",
        "allow_bending_to_fit": False,
        "allow_solid_penetration": False,
        "max_substep_translation_mm": 0.12,
        "max_substep_rotation_deg": 0.5,
        "steps": steps,
    }


def _export_deformable_cylinders_manifest(card: CardDefinition, paths: CardPaths) -> dict:
    """Compile a `deformable_cylinders_180` CardDefinition into the canonical `popup_card.v2` manifest."""
    env = card.envelope
    jn = card.joinery
    layers = sorted(card.cylinder_layers, key=lambda l: l.index)
    fl = card.flame_topper
    parts = []
    slit_locks = []

    def make_vslot(slot_id: str, owner_part: str, label: str, x_mm: float, y_lock_center_mm: float,
                   neck_mm: float, foot_mm: float, tab_id: str,
                   y_range_override_mm: Optional[Tuple[float, float]] = None) -> dict:
        if y_range_override_mm is not None:
            y0, y1 = float(y_range_override_mm[0]), float(y_range_override_mm[1])
            sl_len = round(y1 - y0, 3)
        else:
            # Drop-and-slide L-hook slot: when tab drops at dy = -foot, [y_lock - 0.5*neck - foot, y_lock + 0.5*neck]
            # clears [y0, y1] with 0.5*clr air gap on BOTH ends; sliding +foot hooks the entire foot behind y1!
            y0 = y_lock_center_mm - 0.5 * neck_mm - foot_mm - 0.5 * jn.base_slot_clearance_mm
            y1 = y_lock_center_mm + 0.5 * neck_mm + 0.5 * jn.base_slot_clearance_mm
            sl_len = round(y1 - y0, 3)
        return {
            "id": slot_id,
            "owner_slice_code": owner_part,
            "owner_part_id": owner_part,
            "label": label,
            "p0_mm": [round(x_mm, 3), round(y0, 3)],
            "p1_mm": [round(x_mm, 3), round(y1, 3)],
            "lock_center_mm": [round(x_mm, 3), round(y_lock_center_mm, 3)],
            "width_mm": jn.base_slot_w_mm,
            "length_mm": sl_len,
            "receives_tab_id": tab_id,
        }

    def make_hslot(slot_id: str, owner_part: str, label: str, s_center_mm: float, z_mm: float,
                   neck_mm: float, foot_mm: float, tab_id: str) -> dict:
        sl_len = round(neck_mm + foot_mm + jn.base_slot_clearance_mm, 3)
        return {
            "id": slot_id,
            "owner_slice_code": owner_part,
            "owner_part_id": owner_part,
            "label": label,
            "p0_mm": [round(s_center_mm - 0.5 * sl_len, 3), round(z_mm, 3)],
            "p1_mm": [round(s_center_mm + 0.5 * sl_len, 3), round(z_mm, 3)],
            "width_mm": jn.base_slot_w_mm,
            "length_mm": sl_len,
            "receives_tab_id": tab_id,
        }

    def make_hook_tab(tab_id: str, label: str, s_mid: float, z_edge: float, edge: str,
                      neck_mm: float, foot_mm: float, depth_mm: float,
                      target_part_id: str, target_slot_id: str,
                      kind: str = "bayonet_l_hook", notch_gap_mm: float = 1.0,
                      cross_block_key: str = "F1_candle_flame") -> dict:
        s0 = round(s_mid - 0.5 * neck_mm, 3)
        s1 = round(s_mid + 0.5 * neck_mm, 3)
        is_flat = (kind == "flat_keyed_l_hook")
        fold_id = None if is_flat else f"fold_{tab_id}"
        fold_line_local = None if is_flat else {
            "id": fold_id,
            "kind": "valley",
            "p0_mm": [s0, round(z_edge - notch_gap_mm, 3)],
            "p1_mm": [s1, round(z_edge - notch_gap_mm, 3)],
            "z_mm": round(-notch_gap_mm, 3),
            "max_angle_deg": 90.0,
        }
        return {
            "id": tab_id,
            "label": label,
            "kind": kind,  # "bayonet_l_hook" (Sheet-1 backed) or "flat_keyed_l_hook" (unbacked, stays 100% flat!)
            "edge": edge,  # "bottom", "top", "left", or "right"
            "edge_p0_mm": [s0, round(z_edge, 3)],
            "edge_p1_mm": [s1, round(z_edge, 3)],
            "neck_width_mm": neck_mm,
            "wing_width_mm": round(neck_mm + foot_mm, 3),
            "foot_width_mm": foot_mm,
            "depth_mm": depth_mm,
            "notch_gap_mm": notch_gap_mm,
            "slot_clearance_mm": jn.base_slot_clearance_mm,
            "target_part_id": target_part_id,
            "target_slot_id": target_slot_id,
            "fold_line_local_mm": fold_line_local,
            "mounting_witness": build_tab_mounting_witness(
                neck_mm, foot_mm, jn.base_slot_clearance_mm, jn.base_slot_w_mm,
                env.paper_thickness_mm, kind, cross_block_key, notch_gap_mm, fold_line_id=fold_id,
            ),
        }

    def make_open_top_chute_slot(slot_id: str, owner_part: str, label: str, s_lock_mm: float, z_mm: float,
                                 side: str, ear_w_mm: float, twist_arc_mm: float, band_h_mm: float, tab_id: str) -> dict:
        """Open-top L-shaped bayonet twist-lock channel on C_k(L/R): vertical entry chute + horizontal lock channel.

        With `+s` running Back (-Y) -> Front (+Y) on BOTH L and R bands, a CCW twist (-twist_deg -> 0 deg):
          - Moves the Right ear (+X, side='R') in +Y (+s), so s_chute = s_lock - twist_arc
          - Moves the Left ear  (-X, side='L') in -Y (-s), so s_chute = s_lock + twist_arc
        """
        chute_w = round(ear_w_mm + 0.8, 3)
        s_chute = round(s_lock_mm + (twist_arc_mm if side == "L" else -twist_arc_mm), 3)
        s_min = min(s_lock_mm - 0.5 * ear_w_mm - 0.4, s_chute - 0.5 * chute_w)
        s_max = max(s_lock_mm + 0.5 * ear_w_mm + 0.4, s_chute + 0.5 * chute_w)
        return {
            "id": slot_id,
            "kind": "open_top_bayonet_chute",
            "owner_slice_code": owner_part,
            "owner_part_id": owner_part,
            "label": label,
            "p0_mm": [round(s_min, 3), round(z_mm, 3)],
            "p1_mm": [round(s_max, 3), round(z_mm, 3)],
            "s_lock_mm": round(s_lock_mm, 3),
            "s_chute_mm": s_chute,
            "chute_width_mm": chute_w,
            "chute_z_top_mm": round(band_h_mm, 3),
            "width_mm": 1.00,
            "length_mm": round(s_max - s_min, 3),
            "roof_bridge_mm": round(band_h_mm - z_mm - 0.50, 3),
            "receives_tab_id": tab_id,
        }

    def make_disc_rim_ear(tab_id: str, label: str, x_edge_mm: float, y_mid_mm: float, edge: str,
                          ear_w_mm: float, ear_len_mm: float, disc_r_mm: float, cyl_r_mm: float,
                          twist_deg: float, target_part_id: str, target_slot_id: str,
                          cross_block_key: str = "F1_candle_flame") -> dict:
        y0 = round(y_mid_mm - 0.5 * ear_w_mm, 3)
        y1 = round(y_mid_mm + 0.5 * ear_w_mm, 3)
        chute_w = round(ear_w_mm + 0.8, 3)
        return {
            "id": tab_id,
            "label": label,
            "kind": "bayonet_twist_ear",  # Whole-disc rigid drop-and-twist: 0 contacts, 0 bending, 0 folding!
            "edge": edge,  # "left" or "right"
            "edge_p0_mm": [round(x_edge_mm, 3), y0],
            "edge_p1_mm": [round(x_edge_mm, 3), y1],
            "neck_width_mm": ear_w_mm,
            "wing_width_mm": ear_w_mm,
            "foot_width_mm": 0.0,
            "depth_mm": ear_len_mm,
            "notch_gap_mm": 1.0,
            "slot_clearance_mm": 0.8,
            "target_part_id": target_part_id,
            "target_slot_id": target_slot_id,
            "mounting_witness": build_twist_lock_mounting_witness(
                ear_w_mm, chute_w, disc_r_mm, cyl_r_mm, twist_deg, 1.00, env.paper_thickness_mm, cross_block_key,
            ),
        }

    # Pre-build slot tables per receiver surface ("sheet1_base_spread", "D1_...", "D2_...", and band rim slots)
    surface_slots: Dict[str, List[dict]] = {"sheet1_base_spread": []}
    band_slots: Dict[str, List[dict]] = {}
    for lay in layers:
        if lay.disc_code:
            surface_slots[lay.disc_code] = []
        for side in ("L", "R"):
            band_slots[f"{lay.code}_{side}"] = []

    cy_base = card.origin_y_mm
    # Hidden Central Spine Core P0 (integrated with Flame F1) drops straight through collinear slots on C3 -> D2 -> D1 -> Sheet 1 (ZERO bending, ZERO solid penetration!)
    if fl is not None:
        core_neck, core_foot = 4.0, 4.0
        # F1 bottom L-hook neck spans y in [-2.2, +1.8] (center -0.2), foot in [+1.8, +5.8];
        # at dy = -4.0 mm drop-in, tab spans [-6.2, +1.8] strictly inside Sheet 1 slot [-6.6, +2.2] (0.40 mm clearance both ends!)
        s1_core_slot = make_vslot(
            "slot_F1_spine_bot", fl.code, "F1", 0.0, cy_base - 0.2, core_neck, core_foot, f"hook_{fl.code}_bot"
        )
        s1_core_slot["kind"] = "collinear_spine_slot"
        surface_slots["sheet1_base_spread"].append(s1_core_slot)
        for lay in layers:
            if lay.disc_code:
                # F1 lower core spans y in [-2.2, +6.2] (8.4 mm); at dy = -4.0 mm drop-in, core spans [-6.2, +2.2],
                # strictly inside 9.2 mm center slot [-6.6, +2.6] (0.40 mm clearance both ends, >= 10.9 mm crease margin on D2!)
                d_core_slot = make_vslot(
                    f"slot_{lay.disc_code}_core", fl.code, "F1", 0.0, 0.0, 4.4, 4.0, f"pass_{fl.code}_{lay.disc_code}",
                    y_range_override_mm=(-6.6, +2.6),
                )
                d_core_slot["kind"] = "collinear_spine_slot"
                surface_slots[lay.disc_code].append(d_core_slot)

    for idx, lay in enumerate(layers):
        parent_id = "sheet1_base_spread" if idx == 0 else layers[idx - 1].disc_code
        parent_y = cy_base if idx == 0 else 0.0
        L_band = lay.band_length_mm
        seat_h = lay.effective_disc_seat_h_mm
        for side, sgn in [("L", -1.0), ("R", +1.0)]:
            band_id = f"{lay.code}_{side}"
            bot_tab_id = f"hook_{band_id}_bot"
            bot_slot_id = f"slot_{band_id}_bot"
            # EVERY cylinder layer anchors to its parent surface (Sheet 1, D1, or D2) at EXACT x = +-R, y = parent_y (vertical Y slot)!
            surface_slots[parent_id].append(make_vslot(
                bot_slot_id, band_id, f"C{lay.index}{side}", sgn * lay.radius_mm, parent_y,
                lay.band_hook_neck_mm, lay.band_hook_foot_mm, bot_tab_id,
            ))
            # Recessed circular disc D_k drops straight down inside closed C_k via open-top bayonet twist-lock chutes!
            if lay.disc_code:
                rim_tab_id = f"hook_{lay.disc_code}_{side}"
                rim_slot_id = f"slot_{lay.disc_code}_{side}"
                twist_deg = round(math.degrees(5.2 / lay.radius_mm), 1)
                twist_arc = round(lay.radius_mm * math.radians(twist_deg), 2)
                band_slots[band_id].append(make_open_top_chute_slot(
                    rim_slot_id, lay.disc_code, f"D{lay.index}{side}", 0.5 * L_band, seat_h,
                    side, lay.band_hook_neck_mm, twist_arc, lay.height_mm, rim_tab_id,
                ))
            if lay.stabilizer_x_mm > 0.0 and lay.disc_code:
                stab_id = f"S{lay.index}_{side}"
                surface_slots[parent_id].append(make_vslot(
                    f"slot_{stab_id}_bot", stab_id, f"S{lay.index}{side}", sgn * lay.stabilizer_x_mm, parent_y,
                    lay.stabilizer_hook_neck_mm, lay.stabilizer_hook_foot_mm, f"hook_{stab_id}_bot",
                ))
                surface_slots[lay.disc_code].append(make_vslot(
                    f"slot_{stab_id}_top", stab_id, f"S{lay.index}{side}T", sgn * lay.stabilizer_x_mm, 0.0,
                    lay.stabilizer_hook_neck_mm, lay.stabilizer_hook_foot_mm, f"hook_{stab_id}_top",
                ))

    # 1. Sheet 1: Landscape Base Spread + 4 Glue-Free Fold-Down Perimeter Lock Tabs into Sheet 2
    s1_cover_tabs, s2_cover_slots, s1_poly = _build_sheet1_cover_lock_hardware(env, jn)
    parts.append({
        "id": "sheet1_base_spread",
        "name": "Sheet 1: Patisserie Circular Doily Spread (Landscape Base)",
        "short_label": "Sheet 1: Base Spread",
        "family": "base",
        "part_kind": "base_sheet",
        "index": 1,
        "sheet_num": 1,
        "sheet_size_mm": [env.open_w_mm, env.open_h_mm],
        "sheet_bbox_mm": [0.0, 0.0, env.open_w_mm, env.open_h_mm],
        "outer_polygon_mm": s1_poly,
        "interior_holes_mm": [],
        "fold_lines": [{
            "id": "fold_spine_center",
            "p0_mm": [0.0, -100.0],
            "p1_mm": [0.0, 100.0],
            "kind": "valley",
            "min_solid_span_mm": 170.0,
        }],
        "tabs": s1_cover_tabs,
        "slots": surface_slots["sheet1_base_spread"],
        "is_base_sheet": True,
        "assets": {
            "spread_full_png": "processed/tex_spread_full.png",
            "mj_spread_L_png": "processed/mj_spread_L.png",
            "mj_spread_R_png": "processed/mj_spread_R.png",
            "mesh_base_L_obj": "meshes/base_page_L.obj",
            "mesh_base_R_obj": "meshes/base_page_R.obj",
        },
    })

    # 2. Sheet 2: Outer Cover Sleeve (4 Glue-Free Border Lock Slots receiving Sheet 1's 4 Perimeter L-Hooks)
    parts.append({
        "id": "sheet2_outer_cover",
        "name": "Sheet 2: Outer Cover Sleeve (4 Border Lock Slots)",
        "short_label": "Sheet 2: Cover Sleeve",
        "family": "cover",
        "part_kind": "cover_sheet",
        "index": 2,
        "sheet_num": 2,
        "sheet_size_mm": [env.open_w_mm, env.open_h_mm],
        "sheet_bbox_mm": [0.0, 0.0, env.open_w_mm, env.open_h_mm],
        "outer_polygon_mm": [
            [-env.half_w_mm, -env.half_h_mm], [env.half_w_mm, -env.half_h_mm],
            [env.half_w_mm, env.half_h_mm], [-env.half_w_mm, env.half_h_mm],
        ],
        "interior_holes_mm": [],
        "fold_lines": [{
            "id": "fold_cover_spine",
            "p0_mm": [0.0, -env.half_h_mm],
            "p1_mm": [0.0, env.half_h_mm],
            "kind": "mountain",
            "min_solid_span_mm": round(env.open_h_mm - 30.0, 2),
        }],
        "tabs": [],
        "slots": s2_cover_slots,
        "is_base_sheet": True,
        "assets": {
            "front_cover_png": "processed/tex_front_cover.png",
            "back_cover_png": "processed/tex_back_cover.png",
            "mj_front_cover_png": "processed/mj_front_cover.png",
            "mj_back_cover_png": "processed/mj_back_cover.png",
            "mesh_cover_L_obj": "meshes/base_cover_L.obj",
            "mesh_cover_R_obj": "meshes/base_cover_R.obj",
        },
    })

    # 3. Cylinder Bands (L & R), Circular Top Discs, and Internal Parallelogram Stabilizers
    cyl_kin = []
    for idx, lay in enumerate(layers):
        parent_id = "sheet1_base_spread" if idx == 0 else layers[idx - 1].disc_code
        L_band = lay.band_length_mm
        H_band = lay.height_mm
        z_mid = round(0.5 * H_band, 2)
        s_back = lay.slit_overlap_mm
        s_front = round(L_band - lay.slit_overlap_mm, 2)

        for seam_tag, s_pos in [("back", s_back), ("front", s_front)]:
            slit_locks.append({
                "id": f"slit_C{lay.index}_{seam_tag}",
                "layer_index": lay.index,
                "l_code": f"{lay.code}_L",
                "r_code": f"{lay.code}_R",
                "seam": seam_tag,
                "s_mm": s_pos,
                "height_mm": H_band,
                "z_mid_mm": z_mid,
                "l_cut_dir": "down",
                "r_cut_dir": "up",
                "solid_bridge_mm": z_mid,
                "end_margin_mm": lay.slit_overlap_mm,
                "slot_width_mm": jn.half_slot_w_mm,
                "mounting_witness": build_slit_mounting_witness(jn.half_slot_w_mm, env.paper_thickness_mm, z_mid),
            })

        for side, origin_mm in [("L", lay.band_L_origin_mm), ("R", lay.band_R_origin_mm)]:
            band_id = f"{lay.code}_{side}"
            # EVERY cylinder band's bottom locking tab sits at exact band midpoint s = 0.5*L (x = +-R, y = parent_y)!
            # Layer 1 anchors into Sheet 1 (backed by Sheet 2 -> bayonet_l_hook); upper layers (C2/C3) anchor into floating
            # discs D1/D2 with ZERO backing -> flat_keyed_l_hook (stays 100% flat, snug 1.0 mm notch gap, ZERO bending!)
            s_bot_hook = 0.5 * L_band
            tab_kind = "bayonet_l_hook" if idx == 0 else "flat_keyed_l_hook"
            tab_ngap = 1.0
            tabs = [make_hook_tab(
                f"hook_{band_id}_bot", f"C{lay.index}{side}\u2192", s_bot_hook, 0.0, "bottom",
                lay.band_hook_neck_mm, lay.band_hook_foot_mm, lay.band_hook_depth_mm,
                parent_id, f"slot_{band_id}_bot", kind=tab_kind, notch_gap_mm=tab_ngap,
            )]
            sx0, sy0 = origin_mm
            bbox = [
                round(sx0, 2),
                round(sy0, 2),
                round(sx0 + L_band, 2),
                round(sy0 + H_band + lay.band_hook_depth_mm, 2),
            ]
            parts.append({
                "id": band_id,
                "name": f"{lay.name} ({'Left' if side == 'L' else 'Right'} Curved Half-Drum)",
                "short_label": f"{lay.short_label} ({side})",
                "family": "cylinder_band",
                "part_kind": "cylinder_band",
                "layer_index": lay.index,
                "side": side,
                "length_mm": L_band,
                "max_height_mm": H_band,
                "s_start_mm": 0.0,
                "s_end_mm": L_band,
                "top_profile_sz_mm": [[0.0, H_band], [L_band, H_band]],
                "sheet_num": lay.band_sheet_num,
                "sheet_size_mm": [env.sheet_portrait_w_mm, env.sheet_portrait_h_mm],
                "sheet_origin_mm": [round(sx0, 2), round(sy0, 2)],
                "sheet_bbox_mm": bbox,
                "outer_polygon_mm": [[0.0, 0.0], [L_band, 0.0], [L_band, H_band], [0.0, H_band]],
                "interior_holes_mm": [],
                "fold_lines": [],
                "tabs": tabs,
                "slots": band_slots[band_id],
                "is_base_sheet": False,
                "assets": {
                    "cutout_png": f"processed/cutout_{band_id}.png",
                    "mj_tex_png": f"processed/mj_{band_id}.png",
                    "mesh_obj": f"meshes/flex_{band_id}.obj",
                },
            })

        if lay.disc_code:
            R_d = lay.disc_radius_mm
            cx, cy = lay.disc_center_mm
            ear_len = 3.5
            twist_deg = round(math.degrees(5.2 / lay.radius_mm), 1)
            disc_tabs = [
                make_disc_rim_ear(
                    f"hook_{lay.disc_code}_L", f"D{lay.index}L", -R_d, 0.0, "left",
                    lay.band_hook_neck_mm, ear_len, R_d, lay.radius_mm, twist_deg,
                    f"{lay.code}_L", f"slot_{lay.disc_code}_L",
                ),
                make_disc_rim_ear(
                    f"hook_{lay.disc_code}_R", f"D{lay.index}R", +R_d, 0.0, "right",
                    lay.band_hook_neck_mm, ear_len, R_d, lay.radius_mm, twist_deg,
                    f"{lay.code}_R", f"slot_{lay.disc_code}_R",
                ),
            ]
            parts.append({
                "id": lay.disc_code,
                "name": lay.disc_name,
                "short_label": lay.disc_short_label,
                "family": "circular_disc",
                "part_kind": "circular_disc",
                "layer_index": lay.index,
                "radius_mm": R_d,
                "sheet_num": lay.disc_sheet_num,
                "sheet_size_mm": [env.sheet_portrait_w_mm, env.sheet_portrait_h_mm],
                "sheet_center_mm": [round(cx, 2), round(cy, 2)],
                "sheet_bbox_mm": [round(cx - R_d - ear_len, 2), round(cy - R_d, 2), round(cx + R_d + ear_len, 2), round(cy + R_d, 2)],
                "outer_polygon_mm": _circle_polygon_mm(R_d, n_pts=36),
                "interior_holes_mm": [],
                "fold_lines": [{
                    "id": f"fold_{lay.disc_code}_valley",
                    "p0_mm": [0.0, -R_d],
                    "p1_mm": [0.0, +R_d],
                    "kind": "valley",
                    "min_solid_span_mm": round(2.0 * R_d - 6.0, 2),
                }],
                "tabs": disc_tabs,
                "slots": surface_slots[lay.disc_code],
                "is_base_sheet": False,
                "assets": {
                    "cutout_png": f"processed/cutout_{lay.disc_code}.png",
                    "mj_tex_png": f"processed/mj_{lay.disc_code}.png",
                    "mesh_L_obj": f"meshes/disc_{lay.disc_code}_L.obj",
                    "mesh_R_obj": f"meshes/disc_{lay.disc_code}_R.obj",
                },
            })

        if lay.stabilizer_x_mm > 0.0 and lay.disc_code:
            sw = lay.stabilizer_width_mm
            for side, orig in [("L", lay.stab_L_origin_mm), ("R", lay.stab_R_origin_mm)]:
                stab_id = f"S{lay.index}_{side}"
                sx0, sy0 = orig
                stabs = [
                    make_hook_tab(
                        f"hook_{stab_id}_bot", f"S{lay.index}{side}", 0.5 * sw, 0.0, "bottom",
                        lay.stabilizer_hook_neck_mm, lay.stabilizer_hook_foot_mm, lay.band_hook_depth_mm,
                        parent_id, f"slot_{stab_id}_bot",
                    ),
                    make_hook_tab(
                        f"hook_{stab_id}_top", f"S{lay.index}{side}T", 0.5 * sw, H_band, "top",
                        lay.stabilizer_hook_neck_mm, lay.stabilizer_hook_foot_mm, lay.band_hook_depth_mm,
                        lay.disc_code, f"slot_{stab_id}_top",
                    ),
                ]
                parts.append({
                    "id": stab_id,
                    "name": f"Layer {lay.index} Internal Parallelogram Stabilizer ({side})",
                    "short_label": f"S{lay.index}{side}",
                    "family": "stabilizer_pillar",
                    "part_kind": "stabilizer_pillar",
                    "layer_index": lay.index,
                    "side": side,
                    "length_mm": sw,
                    "max_height_mm": H_band,
                    "s_start_mm": 0.0,
                    "s_end_mm": sw,
                    "top_profile_sz_mm": [[0.0, H_band], [sw, H_band]],
                    "sheet_num": lay.stabilizer_sheet_num,
                    "sheet_size_mm": [env.sheet_portrait_w_mm, env.sheet_portrait_h_mm],
                    "sheet_origin_mm": [round(sx0, 2), round(sy0, 2)],
                    "sheet_bbox_mm": [
                        round(sx0, 2), round(sy0 - lay.band_hook_depth_mm, 2),
                        round(sx0 + sw, 2), round(sy0 + H_band + lay.band_hook_depth_mm, 2),
                    ],
                    "outer_polygon_mm": [[0.0, 0.0], [sw, 0.0], [sw, H_band], [0.0, H_band]],
                    "interior_holes_mm": [],
                    "fold_lines": [],
                    "tabs": stabs,
                    "slots": [],
                    "is_base_sheet": False,
                    "assets": {"cutout_png": f"processed/cutout_{stab_id}.png"},
                })

        cyl_kin.append({
            "index": lay.index,
            "code": lay.code,
            "radius_mm": lay.radius_mm,
            "z_bottom_mm": lay.z_bottom_mm,
            "height_mm": lay.height_mm,
            "band_length_mm": L_band,
            "slit_overlap_mm": lay.slit_overlap_mm,
            "disc_code": lay.disc_code,
            "disc_radius_mm": lay.disc_radius_mm,
            "disc_seat_h_mm": lay.effective_disc_seat_h_mm if lay.disc_code else 0.0,
            "stabilizer_x_mm": lay.stabilizer_x_mm,
            "stabilizer_width_mm": lay.stabilizer_width_mm,
            "flex_nu": lay.flex_nu,
            "flex_nv": lay.flex_nv,
            "young_pa": lay.young_pa,
            "mass_kg": lay.mass_kg,
        })

    # 4. Hidden Central Spine Core & Sculpted Flame Topper (mounted along X=0 from Sheet 1 -> D1 -> D2 -> C3 -> Flame)
    flame_kin = None
    if fl is not None:
        tot_h = fl.stem_height_mm + fl.height_mm
        fx0, fy0 = fl.sheet_origin_mm
        f_depth = jn.hook_depth_mm
        s_zero = 0.5 * fl.width_mm
        # Neck spans y in [-2.2, +1.8] (s_mid = s_zero - 0.2), foot spans [+1.8, +5.8] (inside core [-2.2, +6.2]!)
        f_tabs = [make_hook_tab(
            f"hook_{fl.code}_bot", "F1\u2192", s_zero - 0.2, 0.0, "bottom",
            4.0, 4.0, f_depth, "sheet1_base_spread", "slot_F1_spine_bot",
            kind="bayonet_l_hook", notch_gap_mm=1.0,
        )]
        # Physical zero-bend horizontal capture notches at each circular disc elevation (D1, D2):
        # F1 lower core spans y in [-2.2, +6.2] (width 8.4 mm); drops at dy = -4.0 mm ([-6.2, +2.2]) straight through
        # C3 (inner [-6.825, +6.825]), D2 & D1 center slots ([-6.6, +2.6]), and Sheet 1 slot ([-6.6, +2.2]) with 0 contacts!
        # Sliding F1 +4.0 mm seats D1 & D2's solid cardstock (y >= +2.6) 3.6 mm deep into these 1.0 mm notches (y in [+2.4, +6.2])!
        core_notches = []
        z_acc = float(layers[0].z_bottom_mm) if layers else 0.4
        s_right = round(s_zero + 6.2, 3)
        notch_depth = 3.8
        for lay in layers:
            if lay.disc_code:
                z_acc += lay.effective_disc_seat_h_mm
                core_notches.append({
                    "id": f"notch_{fl.code}_{lay.disc_code}",
                    "disc_code": lay.disc_code,
                    "label": f"\u2190D{lay.index}",
                    "z_mm": round(z_acc, 3),
                    "s_outer_mm": s_right,
                    "s_inner_mm": round(s_right - notch_depth, 3),
                    "y_outer_mm": 6.2,
                    "y_inner_mm": 2.4,
                    "depth_mm": notch_depth,
                    "notch_h_mm": 1.00,
                    "remaining_web_mm": 4.6,
                })
                z_acc += env.paper_thickness_mm
        parts.append({
            "id": fl.code,
            "name": fl.name,
            "short_label": fl.short_label,
            "family": "flame_topper",
            "part_kind": "flame_topper",
            "length_mm": fl.width_mm,
            "max_height_mm": tot_h,
            "s_start_mm": 0.0,
            "s_end_mm": fl.width_mm,
            "sheet_num": fl.sheet_num,
            "sheet_size_mm": [env.sheet_portrait_w_mm, env.sheet_portrait_h_mm],
            "sheet_origin_mm": [round(fx0, 2), round(fy0, 2)],
            "sheet_bbox_mm": [round(fx0, 2), round(fy0, 2), round(fx0 + fl.width_mm, 2), round(fy0 + tot_h + f_depth, 2)],
            "outer_polygon_mm": _flame_outer_polygon_mm(fl),
            "interior_holes_mm": [],
            "fold_lines": [],
            "tabs": f_tabs,
            "slots": [],
            "core_notches_mm": core_notches,
            "is_base_sheet": False,
            "assets": {
                "cutout_png": f"processed/cutout_{fl.code}.png",
                "mj_tex_png": f"processed/mj_{fl.code}.png",
                "mesh_obj": f"meshes/flame_{fl.code}.obj",
            },
        })
        flame_kin = {
            "code": fl.code,
            "z_bottom_mm": fl.z_bottom_mm,
            "height_mm": fl.height_mm,
            "width_mm": fl.width_mm,
            "stem_height_mm": fl.stem_height_mm,
        }

    # Exact analytical folded extents at q = 90° (closed flat — Nested Parallelogram Valley-Disc stack!)
    # Each layer k drum spans [z_base + R_k, z_base + R_k + H_k]; valley disc D_k sits at [z_base + seat_h, z_base + seat_h + R_k]
    z_base = 0.0
    max_r = 0.0
    min_y, max_y = 1e9, -1e9
    for idx, lay in enumerate(layers):
        z_top_lay = z_base + lay.radius_mm + lay.height_mm
        max_r = max(max_r, z_top_lay)
        half_flat_y = 0.5 * math.pi * lay.radius_mm
        min_y = min(min_y, cy_base - half_flat_y)
        max_y = max(max_y, cy_base + half_flat_y)
        if lay.disc_code:
            z_base += lay.effective_disc_seat_h_mm
    if fl is not None:
        top_lay = layers[-1]
        max_r = max(max_r, z_base + top_lay.radius_mm + top_lay.height_mm + fl.height_mm)
    y_margin = min(env.half_h_mm + min_y, env.half_h_mm - max_y)

    rp = card.render_profile
    manifest = {
        "schema_version": INTERCHANGE_SCHEMA_VERSION,
        "format": "popup_card.v2",
        "card_id": card.card_id,
        "design_name": card.design_name,
        "citation": {
            "reference": card.citation_ref,
            "lines": card.citation_lines,
            "text": card.citation_full,
        },
        "assembly_mode": "tab_and_slot_only",
        "zero_bend_assembly_only": True,
        "glue_joints": [],
        "envelope": {
            "open_w_mm": env.open_w_mm,
            "open_h_mm": env.open_h_mm,
            "sheet_portrait_w_mm": env.sheet_portrait_w_mm,
            "sheet_portrait_h_mm": env.sheet_portrait_h_mm,
            "folded_r_max_mm": env.half_w_mm,
            "folded_y_min_mm": -env.half_h_mm,
            "folded_y_max_mm": env.half_h_mm,
            "folded_lat_min_mm": -env.half_h_mm,
            "folded_lat_max_mm": env.half_h_mm,
            "lateral_axis_name": "Y",
            "paper_thickness_mm": env.paper_thickness_mm,
            "min_margin_mm": env.min_margin_mm,
        },
        "joinery": {
            "half_slot_w_mm": jn.half_slot_w_mm,
            "base_slot_w_mm": jn.base_slot_w_mm,
            "base_slot_clearance_mm": jn.base_slot_clearance_mm,
            "hook_foot_w_mm": jn.hook_foot_w_mm,
            "hook_depth_mm": jn.hook_depth_mm,
        },
        "kinematics": {
            "mechanism_type": "deformable_cylinders_180",
            "origin_y_mm": card.origin_y_mm,
            "cylinder_layers": cyl_kin,
            "flame_topper": flame_kin,
            "slit_lock_joints": slit_locks,
            "half_slot_intersections": [],
            "open_angle_deg": 180.0,
            "closed_angle_deg": 0.0,
        },
        "analytical_folded_extents_mm": {
            "max_r_mm": round(max_r, 3),
            "min_y_mm": round(min_y, 3),
            "max_y_mm": round(max_y, 3),
            "min_lat_mm": round(min_y, 3),
            "max_lat_mm": round(max_y, 3),
            "r_margin_mm": round(env.half_w_mm - max_r, 3),
            "y_margin_mm": round(y_margin, 3),
            "lat_margin_mm": round(y_margin, 3),
        },
        "sheets": [
            {
                "sheet_num": sh.sheet_num,
                "filename": sh.filename,
                "title": sh.title,
                "short_overview_label": sh.short_overview_label,
                "include_assembly_guide": sh.include_assembly_guide,
                "guide_box_y0_mm": sh.guide_box_y0_mm,
            }
            for sh in card.sheets
        ],
        "assembly_guide_steps": [[h, b] for (h, b) in card.assembly_guide_steps],
        "render_profile": {
            "banner_title": rp.banner_title,
            "banner_subtitle": rp.banner_subtitle,
            "cutout_subtitle": rp.cutout_subtitle,
            "pdf_filename": rp.pdf_filename,
            "video_filename": rp.video_filename,
            "hero_lookat_m": list(rp.hero_lookat_m),
            "hero_distance_m": rp.hero_distance_m,
            "corner_distance_m": rp.corner_distance_m,
            "aerial_lookat_m": list(rp.aerial_lookat_m),
            "aerial_distance_m": rp.aerial_distance_m,
            "low_distance_m": rp.low_distance_m,
            "fold_lookat_m": list(rp.fold_lookat_m),
            "fold_distance_m": rp.fold_distance_m,
            "view_titles": rp.view_titles,
        },
        "assembly_witness": build_cylinder_assembly_witness(card, parts, cyl_kin, slit_locks, flame_kin),
        "parts": parts,
    }
    with open(paths.manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def export_interchange_manifest(card: CardDefinition, paths: CardPaths) -> dict:
    """Compile a `CardDefinition` into the canonical `popup_card.v2` Common Interchange JSON manifest."""
    paths.ensure_dirs()
    if card.mechanism_type == "deformable_cylinders_180":
        return _export_deformable_cylinders_manifest(card, paths)
    env = card.envelope
    jn = card.joinery
    uL0, uR0, _, _, _ = solve_sliceform_kinematics(180.0)

    parts = []

    # 1. Sheet 1: Landscape Base Spread with Bayonet Base Slots (for U1 on Left Page, V1 on Right Page)
    u1 = card.u_slices[0]
    v1 = card.v_slices[0]
    base_slots = []
    for sl, u_vec in [(u1, uL0), (v1, uR0)]:
        for idx, hk in enumerate(sl.base_hooks, start=1):
            s_sl0 = max(1.0, hk.s_neck_start - hk.foot_width - 0.5 * hk.slot_clearance)
            s_sl1 = s_sl0 + hk.slot_length
            p0 = [round(s_sl0 * u_vec[0], 3), round(card.origin_y_mm + s_sl0 * u_vec[1], 3)]
            p1 = [round(s_sl1 * u_vec[0], 3), round(card.origin_y_mm + s_sl1 * u_vec[1], 3)]
            base_slots.append({
                "id": f"slot_base_{hk.id}",
                "owner_slice_code": sl.code,
                "label": f"{sl.family}{sl.index}-{idx}",
                "p0_mm": p0,
                "p1_mm": p1,
                "width_mm": jn.base_slot_w_mm,
                "length_mm": round(hk.slot_length, 3),
                "receives_tab_id": hk.id,
                "owner_part_id": sl.code,
            })

    s1_cover_tabs, s2_cover_slots, s1_poly = _build_sheet1_cover_lock_hardware(env, jn)
    parts.append({
        "id": "sheet1_base_spread",
        "name": "Sheet 1: Illuminated Courtyard Spread (Landscape Base)",
        "short_label": "Sheet 1: Base Spread",
        "family": "base",
        "index": 1,
        "sheet_num": 1,
        "sheet_size_mm": [env.open_w_mm, env.open_h_mm],
        "sheet_bbox_mm": [0.0, 0.0, env.open_w_mm, env.open_h_mm],
        "outer_polygon_mm": s1_poly,
        "interior_holes_mm": [],
        "fold_lines": [{
            "id": "fold_spine_center",
            "p0_mm": [0.0, -100.0],
            "p1_mm": [0.0, 100.0],
            "kind": "valley",
            "min_solid_span_mm": 170.0,
        }],
        "tabs": s1_cover_tabs,
        "slots": base_slots,
        "is_base_sheet": True,
        "assets": {
            "spread_full_png": "processed/tex_spread_full.png",
            "mj_spread_L_png": "processed/mj_spread_L.png",
            "mj_spread_R_png": "processed/mj_spread_R.png",
            "mesh_base_L_obj": "meshes/base_page_L.obj",
            "mesh_base_R_obj": "meshes/base_page_R.obj",
        },
    })

    # 2. Sheet 2: Outer Cover Sleeve with 4 Glue-Free Border Lock Slots
    parts.append({
        "id": "sheet2_outer_cover",
        "name": "Sheet 2: Outer Cover Sleeve (4 Border Lock Slots)",
        "short_label": "Sheet 2: Cover Sleeve",
        "family": "cover",
        "index": 2,
        "sheet_num": 2,
        "sheet_size_mm": [env.open_w_mm, env.open_h_mm],
        "sheet_bbox_mm": [0.0, 0.0, env.open_w_mm, env.open_h_mm],
        "outer_polygon_mm": [
            [-env.half_w_mm, -env.half_h_mm], [env.half_w_mm, -env.half_h_mm],
            [env.half_w_mm, env.half_h_mm], [-env.half_w_mm, env.half_h_mm],
        ],
        "interior_holes_mm": [],
        "fold_lines": [{
            "id": "fold_cover_spine",
            "p0_mm": [0.0, -env.half_h_mm],
            "p1_mm": [0.0, env.half_h_mm],
            "kind": "mountain",
            "min_solid_span_mm": round(env.open_h_mm - 30.0, 2),
        }],
        "tabs": [],
        "slots": s2_cover_slots,
        "is_base_sheet": True,
        "assets": {
            "front_cover_png": "processed/tex_front_cover.png",
            "back_cover_png": "processed/tex_back_cover.png",
            "mj_front_cover_png": "processed/mj_front_cover.png",
            "mj_back_cover_png": "processed/mj_back_cover.png",
            "mesh_cover_L_obj": "meshes/base_cover_L.obj",
            "mesh_cover_R_obj": "meshes/base_cover_R.obj",
        },
    })

    # 3. All Architectural Slices
    half_slots = compute_half_slot_intersections(card)
    corbel_checks = []
    for sl in card.all_slices:
        outer = [[round(s, 3), round(z, 3)] for (s, z) in sl.outer_polygon_sz()]
        holes = [[[round(s, 3), round(z, 3)] for (s, z) in h.polygon()] for h in sl.holes]
        tabs = []
        other_root = v1.code if sl.family == "U" else u1.code
        for idx, hk in enumerate(sl.base_hooks, start=1):
            fold_id = f"fold_{hk.id}"
            tabs.append({
                "id": hk.id,
                "label": f"{sl.family}{sl.index}-{idx}\u2192",
                "kind": "bayonet_l_hook",
                "edge_p0_mm": [round(hk.s_neck_start, 3), 0.0],
                "edge_p1_mm": [round(hk.s_neck_end, 3), 0.0],
                "neck_width_mm": hk.neck_width,
                "wing_width_mm": hk.total_span,
                "foot_width_mm": hk.foot_width,
                "depth_mm": hk.depth,
                "notch_gap_mm": 1.0,
                "slot_clearance_mm": hk.slot_clearance,
                "target_part_id": "sheet1_base_spread",
                "target_slot_id": f"slot_base_{hk.id}",
                "fold_line_local_mm": {
                    "id": fold_id,
                    "kind": "valley",
                    "p0_mm": [round(hk.s_neck_start, 3), -1.0],
                    "p1_mm": [round(hk.s_neck_end, 3), -1.0],
                    "z_mm": -1.0,
                    "max_angle_deg": 90.0,
                },
                "mounting_witness": build_tab_mounting_witness(
                    hk.neck_width, hk.foot_width, hk.slot_clearance, jn.base_slot_w_mm,
                    env.paper_thickness_mm, "bayonet_l_hook", other_root, notch_gap_mm=1.0,
                    fold_line_id=fold_id,
                ),
            })

        if sl.s_min_mm < -1e-6:
            corbel_checks.append({
                "slice": sl.code,
                "family": sl.family,
                "corbel_ext_mm": round(-sl.s_min_mm, 3),
                "corbel_z_min_mm": sl.corbel_z_min_mm,
                "grid_pos_mm": sl.grid_pos_mm,
            })

        sx0, sy0 = sl.sheet_origin_mm
        pad_bot = max((hk.depth for hk in sl.base_hooks), default=0.0)
        bbox = [
            round(sx0 + sl.s_min_mm, 2),
            round(sy0, 2),
            round(sx0 + sl.s_end_mm, 2),
            round(sy0 + sl.max_height_mm + pad_bot, 2),
        ]
        parts.append({
            "id": sl.code,
            "name": sl.name,
            "short_label": sl.short_label,
            "family": sl.family,
            "index": sl.index,
            "grid_pos_mm": sl.grid_pos_mm,
            "s_start_mm": sl.s_start_mm,
            "s_end_mm": sl.s_end_mm,
            "length_mm": sl.length_mm,
            "max_height_mm": sl.max_height_mm,
            "corbel_ext_mm": sl.corbel_ext_mm,
            "corbel_z_min_mm": sl.corbel_z_min_mm,
            "mass_kg": sl.mass_kg,
            "top_profile_sz_mm": [[round(s, 3), round(z, 3)] for (s, z) in sl.top_profile_sz],
            "sheet_num": sl.sheet_num,
            "sheet_size_mm": [env.sheet_portrait_w_mm, env.sheet_portrait_h_mm],
            "sheet_origin_mm": [round(sx0, 2), round(sy0, 2)],
            "sheet_bbox_mm": bbox,
            "outer_polygon_mm": outer,
            "interior_holes_mm": holes,
            "fold_lines": [],
            "tabs": tabs,
            "slots": [],
            "is_base_sheet": False,
            "assets": {
                "cutout_png": f"processed/cutout_{sl.code}.png",
                "mj_tex_png": f"processed/mj_{sl.code}.png",
                "mesh_obj": f"meshes/slice_{sl.code}.obj",
            },
        })

    rp = card.render_profile
    manifest = {
        "schema_version": INTERCHANGE_SCHEMA_VERSION,
        "format": "popup_card.v2",
        "card_id": card.card_id,
        "design_name": card.design_name,
        "citation": {
            "reference": card.citation_ref,
            "lines": card.citation_lines,
            "text": card.citation_full,
        },
        "assembly_mode": "tab_and_slot_only",
        "zero_bend_assembly_only": True,
        "glue_joints": [],
        "envelope": {
            "open_w_mm": env.open_w_mm,
            "open_h_mm": env.open_h_mm,
            "sheet_portrait_w_mm": env.sheet_portrait_w_mm,
            "sheet_portrait_h_mm": env.sheet_portrait_h_mm,
            "folded_r_max_mm": env.half_w_mm,
            "folded_y_min_mm": -env.half_h_mm,
            "folded_y_max_mm": env.half_h_mm,
            "folded_lat_min_mm": -env.half_h_mm,
            "folded_lat_max_mm": env.half_h_mm,
            "lateral_axis_name": "Y",
            "paper_thickness_mm": env.paper_thickness_mm,
            "min_margin_mm": env.min_margin_mm,
        },
        "joinery": {
            "half_slot_w_mm": jn.half_slot_w_mm,
            "base_slot_w_mm": jn.base_slot_w_mm,
            "base_slot_clearance_mm": jn.base_slot_clearance_mm,
            "hook_foot_w_mm": jn.hook_foot_w_mm,
            "hook_depth_mm": jn.hook_depth_mm,
        },
        "kinematics": {
            "mechanism_type": "diagonal_sliceform_45",
            "beta_deg": card.beta_deg,
            "origin_y_mm": card.origin_y_mm,
            "u_count": len(card.u_slices),
            "v_count": len(card.v_slices),
            "u_slice_v_mm": [s.grid_pos_mm for s in card.u_slices],
            "v_slice_u_mm": [s.grid_pos_mm for s in card.v_slices],
            "half_slot_intersections": half_slots,
            "corbel_ears": corbel_checks,
            "open_angle_deg": 180.0,
            "closed_angle_deg": 0.0,
        },
        "analytical_folded_extents_mm": analytical_folded_extents_mm(card),
        "sheets": [
            {
                "sheet_num": sh.sheet_num,
                "filename": sh.filename,
                "title": sh.title,
                "short_overview_label": sh.short_overview_label,
                "include_assembly_guide": sh.include_assembly_guide,
                "guide_box_y0_mm": sh.guide_box_y0_mm,
            }
            for sh in card.sheets
        ],
        "assembly_guide_steps": [[h, b] for (h, b) in card.assembly_guide_steps],
        "render_profile": {
            "banner_title": rp.banner_title,
            "banner_subtitle": rp.banner_subtitle,
            "cutout_subtitle": rp.cutout_subtitle,
            "pdf_filename": rp.pdf_filename,
            "video_filename": rp.video_filename,
            "hero_lookat_m": list(rp.hero_lookat_m),
            "hero_distance_m": rp.hero_distance_m,
            "corner_distance_m": rp.corner_distance_m,
            "aerial_lookat_m": list(rp.aerial_lookat_m),
            "aerial_distance_m": rp.aerial_distance_m,
            "low_distance_m": rp.low_distance_m,
            "fold_lookat_m": list(rp.fold_lookat_m),
            "fold_distance_m": rp.fold_distance_m,
            "view_titles": rp.view_titles,
        },
        "assembly_witness": build_sliceform_assembly_witness(card, parts, half_slots),
        "parts": parts,
    }
    with open(paths.manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def load_interchange_manifest(manifest_path: str) -> dict:
    with open(manifest_path, "r") as f:
        return json.load(f)


def slice_height_from_profile(profile_sz: List[List[float]], s: float) -> float:
    """Evaluate slice top-edge height at coordinate s from serialized manifest `top_profile_sz_mm`."""
    if s <= profile_sz[0][0]:
        return float(profile_sz[0][1])
    if s >= profile_sz[-1][0]:
        return float(profile_sz[-1][1])
    for i in range(len(profile_sz) - 1):
        s0, z0 = profile_sz[i]
        s1, z1 = profile_sz[i + 1]
        if s0 - 1e-6 <= s <= s1 + 1e-6:
            if abs(s1 - s0) < 1e-6:
                return float(max(z0, z1))
            return float(z0 + ((s - s0) / (s1 - s0)) * (z1 - z0))
    return float(profile_sz[-1][1])
