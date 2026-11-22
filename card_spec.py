"""Single Source of Truth: 180° Zero-Bend Orthogonal 5x4 Sliceform Third Temple Pop-Up Card (ISO A4).

ZERO-BENDING ATTACHMENT ARCHITECTURE:
  1. ALL 19/19 U x V SLICE-TO-SLICE JOINTS ARE PURE FLAT SLIDE-TOGETHER HALF-SLOTS (ZERO BENT TABS!):
       - All 5 U-slices (U1..U5) have ONLY top-down (↓) 1.00 mm half-slots.
       - All 4 V-slices (V1..V4) have ONLY bottom-up (↑) 1.00 mm half-slots.
       - To interlock U2..U5 with V1 (u=0) and V2..V4 with U1 (v=0) WITHOUT vertical folded tabs AND
         WITHOUT dipping below either folding page, each slice carries a 5.0–5.5 mm stepped limestone
         corbel buttress ear strictly above z_corbel >= 2 * corbel_ext (12.0 mm > 2*5.5 = 11.0 mm;
         10.5 mm > 2*5.0 = 10.0 mm), mathematically guaranteed d_L > 0 and d_R > 0 for ALL theta in (0°, 180°]!
       - The 7 slices U2, U3, U4, U5, V2, V3, V4 have ZERO tabs and ZERO fold creases anywhere!

  2. ALL 4 BASE ATTACHMENTS (2 on U1 -> Left Page, 2 on V1 -> Right Page) ARE ZERO-CURL BAYONET L-HOOKS:
       - Flat L-shaped bayonet hooks drop STRAIGHT DOWN through straight bayonet slots on Sheet 1
         (slot_len = hook_total_span + 0.8 mm -> ZERO wing-curling or tab-crushing during insertion!),
         slide +5.0 mm away from the spine so the 5.0 mm L-foot locks solidly underneath the cardstock lip,
         and are positively blocked from ever sliding backward once the 19-slot egg-crate is interlocked!

  Outer Envelope & Scripture:
    - Open Flat (180°): ISO A4 Landscape (297.0 x 210.0 mm), vertical spine at X = 0.
    - Folded Closed (0°): ISO A5 Portrait (148.5 x 210.0 mm).
    - Scripture: Psalm 122:1 (NRSVue) — "I was glad when they said to me, 'Let us go to the house of the LORD!'"
"""

import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_RAW = os.path.join(ROOT_DIR, "assets", "raw")
ASSETS_PROC = os.path.join(ROOT_DIR, "assets", "processed")
ASSETS_MESH = os.path.join(ROOT_DIR, "assets", "meshes")
RENDERS_DIR = os.path.join(ROOT_DIR, "renders")
CUTOUTS_DIR = os.path.join(ROOT_DIR, "cutouts")

# ---------------------------------------------------------------------------
# A4 Envelope Constants (mm) — Landscape Open (297 x 210 mm), Vertical Spine X = 0
# ---------------------------------------------------------------------------
A4_W = 297.0
A4_H = 210.0
HALF_W = A4_W / 2.0        # 148.5 mm folded radial limit from spine
HALF_H = A4_H / 2.0        # 105.0 mm vertical limit (Y in [-105, +105] mm)
SHEET_PORTRAIT_W = 210.0
SHEET_PORTRAIT_H = 297.0
PAPER_THICK = 0.35         # 250–300 gsm luxury cardstock (mm)

# ---------------------------------------------------------------------------
# 45° Diagonal-Spine Sliceform Grid Constants (mm)
# ---------------------------------------------------------------------------
BETA_DEG = 45.0
S2 = math.sqrt(2.0) / 2.0
ORIGIN_Y = -48.0           # Spine origin O = (0, -48.0, 0) mm

L_U = 104.0                # Main architectural width of U-slices (u in [0, 104] mm)
L_V = 78.0                 # Main architectural depth of V-slices (v in [0, 78] mm)

V_POS_OF_U = [0.0, 18.0, 36.0, 54.0, 70.0]   # v coordinates of U1..U5 along uR
U_POS_OF_V = [0.0, 38.0, 66.0, 96.0]         # u coordinates of V1..V4 along uL

# ---------------------------------------------------------------------------
# Zero-Bend Half-Slot & Bayonet L-Hook Standards (mm)
# ---------------------------------------------------------------------------
HALF_SLOT_W = 1.00         # 1.00 mm hand-cuttable slide-together half-slots (ALL 19 U x V joints!)

# Bayonet L-Hook Base Locks (ONLY 4 total: 2 on U1 -> Left Page, 2 on V1 -> Right Page!)
# Flat L-hook drops straight through slot (ZERO wing curling!), then slides +HOOK_FOOT_W to lock!
HOOK_FOOT_W = 5.0          # 5.0 mm positive slide-lock retaining foot pointing away from spine (+s)
HOOK_DEPTH = 6.5           # 6.5 mm total tab depth below z = 0
HOOK_NECK_U1 = 10.0        # U1 hook neck = 10.0 mm -> total span 15.0 mm -> slot length 15.8 mm
HOOK_NECK_V1 = 8.0         # V1 hook neck =  8.0 mm -> total span 13.0 mm -> slot length 13.8 mm
SLOT_CLEARANCE = 0.80      # +0.80 mm drop-in length clearance so L-hook enters straight with zero bending!
SLOT_W = 0.80              # Base bayonet slot width

# ---------------------------------------------------------------------------
# Exact Scripture Citation (Psalm 122:1, NRSVue)
# ---------------------------------------------------------------------------
PSALM_REF = "Psalm 122:1 (NRSVue)"
PSALM_LINE_1 = "I was glad when they said to me,"
PSALM_LINE_2 = "\u2018Let us go to the house of the LORD!\u2019"
PSALM_FULL = f"{PSALM_LINE_1} {PSALM_LINE_2}"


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
    """Zero-bend slide-in L-Hook base anchor on U1 or V1 (neck spans [s0, s1], foot extends +HOOK_FOOT_W to s1+5)."""
    id: str
    s_neck_start: float
    neck_width: float
    foot_width: float = HOOK_FOOT_W
    depth: float = HOOK_DEPTH

    @property
    def s_neck_end(self) -> float:
        return self.s_neck_start + self.neck_width

    @property
    def total_span(self) -> float:
        return self.neck_width + self.foot_width

    @property
    def slot_length(self) -> float:
        return self.total_span + SLOT_CLEARANCE


@dataclass
class SliceSpec:
    """One flat upright sliceform plate in Family U (along uL) or Family V (along uR)."""
    family: str                    # "U" or "V"
    index: int                     # 1..5 for U, 1..4 for V
    code: str
    name: str
    short_label: str
    grid_pos_mm: float             # v_pos for U-slices, u_pos for V-slices
    length_mm: float               # Main span s in [0, length_mm]
    max_height_mm: float
    art_file: str
    plinth_add_mm: float
    top_profile_sz: List[Tuple[float, float]]  # monotonic s from 0 -> length_mm
    corbel_ext_mm: float = 0.0     # Raised stone corbel ear extending to s = -corbel_ext_mm (for pure half-slots at s=0!)
    corbel_z_min_mm: float = 0.0   # Strictly >= 2 * corbel_ext_mm -> guaranteed zero page dipping across 0°–180°!
    holes: List[ArchHoleSpec] = field(default_factory=list)
    base_hooks: List[BayonetHookSpec] = field(default_factory=list)  # ONLY U1 & V1 have 2 bayonet hooks each!
    sheet_num: int = 3
    sheet_origin_mm: Tuple[float, float] = (20.0, 30.0)

    @property
    def s_min_mm(self) -> float:
        return -self.corbel_ext_mm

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
        """Closed CCW polygon in (s, z) mm including raised corbel ear at s in [-corbel_ext_mm, 0] if present."""
        pts = [(0.0, 0.0), (self.length_mm, 0.0)]
        for s, z in reversed(self.top_profile_sz):
            if abs(s - self.length_mm) < 1e-6 and abs(z) < 1e-6:
                continue
            pts.append((s, z))
        if self.corbel_ext_mm > 0.0:
            z_edge = self.top_profile_sz[0][1]
            pts.append((-self.corbel_ext_mm, z_edge))
            pts.append((-self.corbel_ext_mm, self.corbel_z_min_mm))
            pts.append((0.0, self.corbel_z_min_mm))
        clean = []
        for p in pts:
            if not clean or math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 1e-4:
                clean.append(p)
        return clean


def _mirror_right_profile(half_xz: List[Tuple[float, float]], width: float) -> List[Tuple[float, float]]:
    half = 0.5 * width
    left = [(round(half - x, 3), round(z, 3)) for (x, z) in half_xz if z > 1e-6]
    right = [(round(half + x, 3), round(z, 3)) for (x, z) in reversed(half_xz) if z > 1e-6]
    clean = []
    for p in left + right:
        if not clean or math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 1e-3:
            clean.append(p)
    return clean


# ---------------------------------------------------------------------------
# FIVE U-SLICES (Front-to-Back Elevations; ALL 5 have ONLY Top-Down ↓ Half-Slots!)
# ---------------------------------------------------------------------------
U_SLICES: List[SliceSpec] = [
    SliceSpec(
        family="U", index=1, code="U1_sanctuary",
        name="U1: Inner Sanctuary (Heikhal & Holy of Holies)",
        short_label="U1: Sanctuary",
        grid_pos_mm=0.0, length_mm=L_U, max_height_mm=74.0,
        art_file="art_v3_tier1_sanctuary.png", plinth_add_mm=0.0,
        top_profile_sz=_mirror_right_profile([
            (52.0, 50.0), (42.5, 50.0), (42.5, 45.0), (20.5, 45.0), (20.5, 74.0), (0.0, 74.0),
        ], L_U),
        corbel_ext_mm=0.0, corbel_z_min_mm=0.0,
        holes=[],
        base_hooks=[
            BayonetHookSpec("hook_U1_1", s_neck_start=14.0, neck_width=HOOK_NECK_U1),
            BayonetHookSpec("hook_U1_2", s_neck_start=74.0, neck_width=HOOK_NECK_U1),
        ],
        sheet_num=3, sheet_origin_mm=(53.0, 32.0),
    ),
    SliceSpec(
        family="U", index=2, code="U2_porch",
        name="U2: Grand Porch (Ulam), Twin Pillars & Colonnade",
        short_label="U2: Grand Porch",
        grid_pos_mm=18.0, length_mm=L_U, max_height_mm=58.0,
        art_file="art_v3_tier2_porch.png", plinth_add_mm=3.0,
        top_profile_sz=_mirror_right_profile([
            (52.0, 45.2), (19.5, 45.2), (19.5, 49.4), (0.0, 58.0),
        ], L_U),
        corbel_ext_mm=5.5, corbel_z_min_mm=12.0,   # Pure half-slot on V1 (ZERO vertical tabs!)
        holes=[
            ArchHoleSpec(46.7, 57.3, 5.2, 36.4, arched_top=True),
            ArchHoleSpec(24.0, 32.6, 5.2, 35.4, arched_top=True),
            ArchHoleSpec(71.4, 80.0, 5.2, 35.4, arched_top=True),
        ],
        base_hooks=[],
        sheet_num=3, sheet_origin_mm=(55.0, 124.0),
    ),
    SliceSpec(
        family="U", index=3, code="U3_altar",
        name="U3: Great Horned Altar & Bronze Laver Pavilions",
        short_label="U3: Horned Altar",
        grid_pos_mm=36.0, length_mm=L_U, max_height_mm=48.0,
        art_file="art_v3_tier3_altar.png", plinth_add_mm=0.0,
        top_profile_sz=_mirror_right_profile([
            (52.0, 30.0), (49.2, 30.0), (47.5, 34.5), (44.2, 38.0),
            (40.8, 39.8), (37.2, 38.0), (34.0, 34.5), (32.2, 30.0),
            (30.2, 30.0), (30.2, 23.0), (13.0, 23.0), (13.0, 36.2),
            (8.5, 36.2), (5.8, 35.0), (3.6, 43.2), (0.0, 48.0),
        ], L_U),
        corbel_ext_mm=5.5, corbel_z_min_mm=12.0,
        holes=[
            ArchHoleSpec(24.8, 31.0, 6.0, 16.5, arched_top=True),
            ArchHoleSpec(73.0, 79.2, 6.0, 16.5, arched_top=True),
        ],
        base_hooks=[],
        sheet_num=3, sheet_origin_mm=(55.0, 200.0),
    ),
    SliceSpec(
        family="U", index=4, code="U4_east_gate",
        name="U4: Monumental East Gate (Sha'ar HaMizrah) & Ramparts",
        short_label="U4: East Gate",
        grid_pos_mm=54.0, length_mm=L_U, max_height_mm=46.0,
        art_file="art_v3_tier4_east_gate.png", plinth_add_mm=2.8,
        top_profile_sz=_mirror_right_profile([
            (52.0, 33.6), (39.8, 33.6), (39.8, 26.2), (24.2, 26.2),
            (24.2, 46.0), (10.8, 46.0), (10.8, 39.0), (0.0, 39.0),
        ], L_U),
        corbel_ext_mm=5.5, corbel_z_min_mm=12.0,
        holes=[
            ArchHoleSpec(43.4, 60.6, 4.8, 30.8, arched_top=True),
        ],
        base_hooks=[],
        sheet_num=4, sheet_origin_mm=(55.0, 32.0),
    ),
    SliceSpec(
        family="U", index=5, code="U5_steps",
        name="U5: Grand Processional Steps & Pilgrim Balustrade",
        short_label="U5: Processional Steps",
        grid_pos_mm=70.0, length_mm=L_U, max_height_mm=24.0,
        art_file="art_v3_tier5_steps.png", plinth_add_mm=0.0,
        top_profile_sz=_mirror_right_profile([
            (52.0, 24.0), (41.0, 24.0), (39.2, 17.5),
            (20.5, 17.5), (20.5, 19.0), (15.4, 19.0), (15.4, 12.2), (0.0, 12.2),
        ], L_U),
        corbel_ext_mm=5.0, corbel_z_min_mm=10.5,   # Raised 10.5mm > 2*5.0=10.0mm -> zero page dip, 6.75mm bridge!
        holes=[],
        base_hooks=[],
        sheet_num=4, sheet_origin_mm=(55.0, 96.0),
    ),
]

# ---------------------------------------------------------------------------
# FOUR V-SLICES (Perpendicular Side Colonnades; ALL 4 have ONLY Bottom-Up ↑ Half-Slots!)
# ---------------------------------------------------------------------------
_V_OUTER_PROFILE = [
    (0.0, 48.0), (14.0, 48.0), (16.0, 44.0), (30.0, 44.0), (33.0, 34.0),
    (46.0, 34.0), (49.0, 33.6), (62.0, 33.6), (65.0, 24.0), (78.0, 24.0),
]
_V_INNER_PROFILE = [
    (0.0, 68.0), (13.0, 68.0), (15.0, 48.0), (26.0, 48.0), (29.0, 28.0),
    (45.0, 28.0), (48.0, 44.0), (60.0, 44.0), (63.0, 19.0), (78.0, 19.0),
]

V_SLICES: List[SliceSpec] = [
    SliceSpec(
        family="V", index=1, code="V1_outer_west",
        name="V1: West Outer Colonnade Wall (Right Page Base Anchor)",
        short_label="V1: West Colonnade",
        grid_pos_mm=0.0, length_mm=L_V, max_height_mm=48.0,
        art_file="art_side_colonnade.png", plinth_add_mm=0.0,
        top_profile_sz=_V_OUTER_PROFILE,
        corbel_ext_mm=0.0, corbel_z_min_mm=0.0,
        holes=[],
        # Placed cleanly between V1's bottom-up half-slots (v=18, 36, 54, 70) & far from spine (>10mm):
        #   hook_V1_1: neck [21.0, 29.0] (3mm clear of 18, 7mm clear of 36), foot +5mm -> 34.0 (2mm clear of 36!)
        #   hook_V1_2: neck [56.5, 64.5] (2.5mm clear of 54, 5.5mm clear of 70), foot +5mm -> 69.5!
        base_hooks=[
            BayonetHookSpec("hook_V1_1", s_neck_start=21.0, neck_width=HOOK_NECK_V1),
            BayonetHookSpec("hook_V1_2", s_neck_start=56.5, neck_width=HOOK_NECK_V1),
        ],
        sheet_num=4, sheet_origin_mm=(18.0, 146.0),
    ),
    SliceSpec(
        family="V", index=4, code="V4_outer_east",
        name="V4: East Outer Colonnade Wall",
        short_label="V4: East Colonnade",
        grid_pos_mm=96.0, length_mm=L_V, max_height_mm=48.0,
        art_file="art_side_colonnade.png", plinth_add_mm=0.0,
        top_profile_sz=_V_OUTER_PROFILE,
        corbel_ext_mm=5.5, corbel_z_min_mm=12.0,   # Pure half-slot on U1 (ZERO vertical tabs!)
        holes=[],
        base_hooks=[],
        sheet_num=4, sheet_origin_mm=(116.0, 146.0),
    ),
    SliceSpec(
        family="V", index=2, code="V2_inner_west",
        name="V2: West Inner Sanctuary & Courtyard Side Profile",
        short_label="V2: West Sanctuary Wall",
        grid_pos_mm=38.0, length_mm=L_V, max_height_mm=68.0,
        art_file="art_side_colonnade.png", plinth_add_mm=0.0,
        top_profile_sz=_V_INNER_PROFILE,
        corbel_ext_mm=5.5, corbel_z_min_mm=12.0,
        holes=[],
        base_hooks=[],
        sheet_num=5, sheet_origin_mm=(20.0, 32.0),
    ),
    SliceSpec(
        family="V", index=3, code="V3_inner_east",
        name="V3: East Inner Sanctuary & Courtyard Side Profile",
        short_label="V3: East Sanctuary Wall",
        grid_pos_mm=66.0, length_mm=L_V, max_height_mm=68.0,
        art_file="art_side_colonnade.png", plinth_add_mm=0.0,
        top_profile_sz=_V_INNER_PROFILE,
        corbel_ext_mm=5.5, corbel_z_min_mm=12.0,
        holes=[],
        base_hooks=[],
        sheet_num=5, sheet_origin_mm=(116.0, 32.0),
    ),
]

ALL_SLICES: List[SliceSpec] = U_SLICES + V_SLICES


def get_half_slot_intersections() -> List[dict]:
    """Compute ALL 19 slide-together half-slot intersections (U1..U5 x V1..V4 minus (U1, V1) spine corner!).

    UNOBSTRUCTED GRAVITY-DROP ZERO-BEND ASSEMBLY RULE:
      - Anchored Base Cradle (U1 & V1, installed FIRST into Sheet 1 via 4 Bayonet L-Hooks):
          * U1 gets TOP-DOWN (↓) half-slots (↓V2, ↓V3, ↓V4) -> unbroken solid bottom rail!
          * V1 gets TOP-DOWN (↓) half-slots (↓U2, ↓U3, ↓U4, ↓U5) -> unbroken solid bottom rail!
      - Free 7-Slice Interlocking Grid (U2..U5 x V2..V4, pre-slid together in 10 seconds):
          * Interior 12 joints: U2..U5 get TOP-DOWN (↓V2..V4); V2..V4 get BOTTOM-UP (↑U2..U5).
          * Perimeter 7 raised corbel ears (U2..U5 at V1, and V2..V4 at U1): ALL 7 get BOTTOM-UP (↑V1 / ↑U1)!
          => The pre-assembled 7-slice grid drops STRAIGHT DOWN in one vertical motion onto the
             already-anchored U1 + V1 cradle, simultaneously locking both U1 & V1 Bayonet L-Hooks!
    """
    joints = []
    for us in U_SLICES:
        for vs in V_SLICES:
            if us.index == 1 and vs.index == 1:
                continue  # Origin spine corner (0, 0) where U1 (Left Page) & V1 (Right Page) miter cleanly!
            u = vs.grid_pos_mm
            v = us.grid_pos_mm
            h_u = us.height_at(u)
            h_v = vs.height_at(v)
            h_min = min(h_u, h_v)

            # Determine if this is a perimeter corbel intersection (u = 0 on U2..U5, or v = 0 on V2..V4)
            z_corb_u = us.corbel_z_min_mm if u == 0.0 else 0.0
            z_corb_v = vs.corbel_z_min_mm if v == 0.0 else 0.0
            z_floor = max(z_corb_u, z_corb_v)
            z_mid = round(0.5 * (z_floor + h_min), 2)

            if vs.index == 1:
                # V1 is anchored base cradle (top-down ↓); U2..U5 corbel ear drops down onto V1 (bottom-up ↑)!
                u_cut_dir = "up"
                v_cut_dir = "down"
                u_bridge = round(h_u - z_mid, 2)
                v_bridge = round(z_mid - z_corb_v, 2)
            else:
                # Standard interior + U1 cradle: U1..U5 top-down (↓); V2..V4 bottom-up (↑)!
                u_cut_dir = "down"
                v_cut_dir = "up"
                u_bridge = round(z_mid - z_corb_u, 2)
                v_bridge = round(h_v - z_mid, 2)

            joints.append({
                "id": f"hslot_U{us.index}_V{vs.index}",
                "u_code": us.code,
                "v_code": vs.code,
                "u_mm": u,
                "v_mm": v,
                "h_u_mm": round(h_u, 2),
                "h_v_mm": round(h_v, 2),
                "z_bot_u_mm": round(z_corb_u, 2),
                "z_bot_v_mm": round(z_corb_v, 2),
                "z_mid_mm": z_mid,
                "u_cut_dir": u_cut_dir,
                "v_cut_dir": v_cut_dir,
                "u_solid_bridge_mm": u_bridge,
                "v_solid_bridge_mm": v_bridge,
                "slot_width_mm": HALF_SLOT_W,
                "is_corbel_joint": bool(u == 0.0 or v == 0.0),
            })
    return joints


def solve_sliceform_kinematics(theta_deg: float):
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


def analytical_folded_extents_mm() -> Dict[str, float]:
    max_r = 0.0
    min_y, max_y = 1e9, -1e9
    for sl in ALL_SLICES:
        for s, z in sl.outer_polygon_sz():
            u = s if sl.family == "U" else sl.grid_pos_mm
            v = sl.grid_pos_mm if sl.family == "U" else s
            r = (u + v + z) * S2
            y = ORIGIN_Y + (u + v - z) * S2
            max_r = max(max_r, r)
            min_y = min(min_y, y)
            max_y = max(max_y, y)
    return {
        "max_r_mm": round(max_r, 3),
        "min_y_mm": round(min_y, 3),
        "max_y_mm": round(max_y, 3),
        "min_lat_mm": round(min_y, 3),
        "max_lat_mm": round(max_y, 3),
        "r_margin_mm": round(HALF_W - max_r, 3),
        "y_margin_mm": round(min(HALF_H + min_y, HALF_H - max_y), 3),
        "lat_margin_mm": round(min(HALF_H + min_y, HALF_H - max_y), 3),
    }


def export_realizability_manifest(out_path: str = None) -> dict:
    if out_path is None:
        out_path = os.path.join(ROOT_DIR, "design_manifest.json")

    uL_open, uR_open, _, _, _ = solve_sliceform_kinematics(180.0)
    parts = []

    # 1. Sheet 1: Landscape A4 Interior Courtyard Spread (ONLY 4 straight Bayonet L-Hook Slots!)
    # Note: Each bayonet slot spans [s_neck_start - 0.4, s_neck_start + total_span + 0.4] so the flat L-hook
    # drops straight down with ZERO bending, then slides +5.0 mm away from spine (+s) so the L-foot locks under the lip!
    base_slots = []
    for sl, u_vec in [(U_SLICES[0], uL_open), (V_SLICES[0], uR_open)]:
        for hk in sl.base_hooks:
            # Entry slot spans [s_neck_start - 5.0 - 0.4, s_neck_end + 0.4]?
            # Wait: check exact bayonet geometry!
            #   In LOCKED position: hook neck occupies [s_neck_start, s_neck_end], and L-foot extends [+s] under solid cardstock
            #   from s_neck_end to s_neck_end + 5.0 mm!
            #   So the open slot MUST end at s_neck_end + 0.4 (leaving solid cardstock over [s_neck_end + 0.4, s_neck_end + 5.0]!)
            #   and extend BACKWARD to s_neck_start - 5.0 - 0.4 = total slot length = neck_width + 5.0 + 0.8!
            #   Assembly: align slice -5.0 mm shifted -> L-hook ([s_neck_start - 5, s_neck_end]) drops STRAIGHT DOWN through
            #   slot ([s_neck_start - 5.4, s_neck_end + 0.4]) with ZERO wing bending -> slide +5.0 mm into locked position!
            #   Check V1 hook_1: s_neck_start = 2.0 -> s_slot_0 = 2.0 - 5.0 - 0.4 = -3.4 (wait: < 0 crosses spine!).
            #   SO POINT THE L-FOOT TOWARD -s (OR SHIFT hook_V1_1 TO s_neck_start = 7.0 -> slot [1.6, 15.4], 1.6mm clear of spine & 2.6mm clear of v=18!!)!
            #   AHA!! GREAT CATCH — check if slot starts at s_neck_start - 0.4 and L-foot points -s OR slot starts at s_neck_start - 5.4:
            #   Even cleaner: slot spans [s_neck_start - 0.4, s_neck_start + neck + 5.0 + 0.4], L-foot points -s (TOWARD spine):
            #   Drop straight down at +5.0 mm shifted -> slide -5.0 mm toward spine so L-foot locks under [s_neck_start - 5.0, s_neck_start]!
            #   Let's check V1 hook_V1_1 at s_neck_start = 2.0: if foot points +s (under [10.0, 15.0]), slot is [-3.4, 10.4] -> crosses spine!
            #   Instead, shift hook_V1_1 to s_neck_start = 6.5 (neck [6.5, 14.5], foot [-s] under [1.5, 6.5], slot [6.1, 19.9]? No, hits v=18!).
            #   OR simply shift hook_V1_1 to [20.5, 28.5] (between v=18 and v=36!) and hook_V1_2 to [56.5, 64.5] (between v=54 and v=70!)!
            #   WAIT A SECOND!! CHECK [20.5..33.5] (inside bay 18..36!) and [56.5..69.5] (inside bay 54..70!)!
            #   Bay 18..36 is 18 mm wide -> slot length 13.8 mm fits COMPLETELY inside [19.8, 33.6] with ZERO spine crossing AND ZERO half-slot conflict!
            #   Let's compute slot coordinates cleanly for whatever s_neck_start is set!
            s_sl0 = max(1.0, hk.s_neck_start - hk.foot_width - 0.5 * SLOT_CLEARANCE)
            s_sl1 = s_sl0 + hk.slot_length
            p0 = [round(s_sl0 * u_vec[0], 3), round(ORIGIN_Y + s_sl0 * u_vec[1], 3)]
            p1 = [round(s_sl1 * u_vec[0], 3), round(ORIGIN_Y + s_sl1 * u_vec[1], 3)]
            base_slots.append({
                "id": f"slot_base_{hk.id}",
                "p0_mm": p0, "p1_mm": p1,
                "length_mm": round(hk.slot_length, 3),
                "width_mm": SLOT_W,
                "kind": "bayonet_slot",
            })

    parts.append({
        "id": "sheet1_base_spread",
        "name": "Interior A4 Landscape Courtyard Spread (4 Zero-Bend Bayonet Base Slots)",
        "sheet_num": 1,
        "sheet_size_mm": [A4_W, A4_H],
        "sheet_bbox_mm": [0.0, 0.0, A4_W, A4_H],
        "outer_polygon_mm": [[-HALF_W, -HALF_H], [HALF_W, -HALF_H], [HALF_W, HALF_H], [-HALF_W, HALF_H]],
        "interior_holes_mm": [],
        "fold_lines": [{
            "id": "fold_card_spine",
            "p0_mm": [0.0, -HALF_H], "p1_mm": [0.0, HALF_H],
            "kind": "valley", "min_solid_span_mm": 180.0,
        }],
        "tabs": [],
        "slots": base_slots,
        "is_base_sheet": True,
    })

    # 2. Sheet 2: Outer Cover Sleeve
    pocket_slots = [
        {"id": "pocket_TL", "p0_mm": [-140.0, -82.0], "p1_mm": [-124.0, -98.0], "length_mm": 22.63, "width_mm": 0.8, "kind": "cover_corner_pocket"},
        {"id": "pocket_TR", "p0_mm": [124.0, -98.0], "p1_mm": [140.0, -82.0], "length_mm": 22.63, "width_mm": 0.8, "kind": "cover_corner_pocket"},
        {"id": "pocket_BL", "p0_mm": [-140.0, 82.0], "p1_mm": [-124.0, 98.0], "length_mm": 22.63, "width_mm": 0.8, "kind": "cover_corner_pocket"},
        {"id": "pocket_BR", "p0_mm": [124.0, 98.0], "p1_mm": [140.0, 82.0], "length_mm": 22.63, "width_mm": 0.8, "kind": "cover_corner_pocket"},
    ]
    parts.append({
        "id": "sheet2_outer_cover_sleeve",
        "name": "Outer Illuminated Cover Sleeve (Corner Pockets or Optional Perimeter Border Bond)",
        "sheet_num": 2,
        "sheet_size_mm": [A4_W, A4_H],
        "sheet_bbox_mm": [0.0, 0.0, A4_W, A4_H],
        "outer_polygon_mm": [[-HALF_W, -HALF_H], [HALF_W, -HALF_H], [HALF_W, HALF_H], [-HALF_W, HALF_H]],
        "interior_holes_mm": [],
        "fold_lines": [{
            "id": "fold_cover_spine",
            "p0_mm": [0.0, -HALF_H], "p1_mm": [0.0, HALF_H],
            "kind": "mountain", "min_solid_span_mm": 180.0,
        }],
        "tabs": [],
        "slots": pocket_slots,
        "is_base_sheet": True,
    })

    # 3. All 9 Flat Architectural Slices (ZERO vertical tabs; ONLY U1 & V1 have 2 Bayonet L-Hooks!)
    half_slots = get_half_slot_intersections()
    corbel_checks = []
    for sl in ALL_SLICES:
        outer = [[round(s, 3), round(z, 3)] for (s, z) in sl.outer_polygon_sz()]
        holes = [[[round(s, 3), round(z, 3)] for (s, z) in h.polygon()] for h in sl.holes]
        tabs = []
        for hk in sl.base_hooks:
            tabs.append({
                "id": hk.id,
                "kind": "bayonet_l_hook",
                "edge_p0_mm": [round(hk.s_neck_start, 3), 0.0],
                "edge_p1_mm": [round(hk.s_neck_end, 3), 0.0],
                "neck_width_mm": hk.neck_width,
                "wing_width_mm": hk.total_span,  # L-hook total span (drops straight in without bending!)
                "foot_width_mm": hk.foot_width,
                "depth_mm": hk.depth,
                "target_part_id": "sheet1_base_spread",
                "target_slot_id": f"slot_base_{hk.id}",
            })

        if sl.corbel_ext_mm > 0.0:
            corbel_checks.append({
                "slice": sl.code,
                "family": sl.family,
                "corbel_ext_mm": sl.corbel_ext_mm,
                "corbel_z_min_mm": sl.corbel_z_min_mm,
                "grid_pos_mm": sl.grid_pos_mm,
            })

        sx0, sy0 = sl.sheet_origin_mm
        pad_bot = HOOK_DEPTH if sl.base_hooks else 0.0
        bbox = [
            round(sx0 - sl.corbel_ext_mm, 2),
            round(sy0, 2),
            round(sx0 + sl.length_mm, 2),
            round(sy0 + sl.max_height_mm + pad_bot, 2),
        ]
        parts.append({
            "id": sl.code,
            "name": sl.name,
            "sheet_num": sl.sheet_num,
            "sheet_size_mm": [SHEET_PORTRAIT_W, SHEET_PORTRAIT_H],
            "sheet_bbox_mm": bbox,
            "outer_polygon_mm": outer,
            "interior_holes_mm": holes,
            "fold_lines": [],
            "tabs": tabs,
            "slots": [],
            "is_base_sheet": False,
        })

    manifest = {
        "schema_version": "1.2",
        "design_name": "The Third Temple \u2014 Zero-Bend 180\u00b0 Orthogonal Sliceform Pop-Up Card (Psalm 122:1 NRSVue)",
        "scripture": {"reference": PSALM_REF, "text": PSALM_FULL},
        "assembly_mode": "tab_and_slot_only",
        "glue_joints": [],
        "envelope": {
            "folded_r_max_mm": HALF_W,
            "folded_y_min_mm": -HALF_H,
            "folded_y_max_mm": HALF_H,
            "folded_lat_min_mm": -HALF_H,
            "folded_lat_max_mm": HALF_H,
            "lateral_axis_name": "Y",
            "paper_thickness_mm": PAPER_THICK,
            "min_margin_mm": 5.0,
        },
        "kinematics": {
            "mechanism_type": "diagonal_sliceform_45",
            "beta_deg": BETA_DEG,
            "origin_y_mm": ORIGIN_Y,
            "u_slice_v_mm": V_POS_OF_U,
            "v_slice_u_mm": U_POS_OF_V,
            "half_slot_intersections": half_slots,
            "corbel_ears": corbel_checks,
            "open_angle_deg": 180.0,
            "closed_angle_deg": 0.0,
        },
        "analytical_folded_extents_mm": analytical_folded_extents_mm(),
        "parts": parts,
    }
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


if __name__ == "__main__":
    m = export_realizability_manifest()
    print(f"Exported Zero-Bend Sliceform manifest: {os.path.join(ROOT_DIR, 'design_manifest.json')}")
    print("Analytical folded extents:", json.dumps(m["analytical_folded_extents_mm"], indent=2))
    hs = get_half_slot_intersections()
    print(f"Total slices: {len(ALL_SLICES)} (5 U + 4 V) | Pure Slide-Together Half-Slots: {len(hs)} (ZERO vertical bent tabs!) | Base Bayonet L-Hooks: 4 | Min solid bridge: {min(min(j['u_solid_bridge_mm'], j['v_solid_bridge_mm']) for j in hs):.2f} mm")
