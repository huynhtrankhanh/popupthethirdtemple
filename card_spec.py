"""Single Source of Truth: 180° Orthogonal Diagonal-Spine Sliceform Third Temple Pop-Up Card (ISO A4).

Architecture (True Lovepop / Kirigami 180° Architectural Sliceform — 100% Upright, 90° Square Corners,
ZERO Folds Through Any Building Facade, 100% Glue-Free Slide-Together Half-Slots & Locking T-Tabs):

  Outer Envelope:
    - Open Flat (180°): ISO A4 Landscape (297.0 mm wide x 210.0 mm tall), vertical spine at X = 0.
        * Left Page:  X in [-148.5, 0.0] mm, Y in [-105.0, +105.0] mm
        * Right Page: X in [0.0, +148.5] mm, Y in [-105.0, +105.0] mm
    - Folded Closed (0°): ISO A5 Portrait (148.5 mm wide x 210.0 mm tall).
        * Every slice collapses 100% coplanar inside r <= 148.5 mm, Y in [-105.0, +105.0] mm.

  Exact 45° Diagonal-Spine Sliceform Kinematics:
    - Grid origin O = (0, y0, 0) on the spine (y0 = -48.0 mm).
    - Unit vectors at card opening angle theta in [0°, 180°]:
        uL(theta) = (-s2*sin(theta/2),  s2,  s2*cos(theta/2))   [along Left Page,  beta = 45°]
        uR(theta) = (+s2*sin(theta/2),  s2,  s2*cos(theta/2))   [along Right Page, beta = 45°]
        v(theta)  = (0, cos(gamma), sin(gamma)),  tan(gamma) = -1 / cos(theta/2)
      where s2 = sqrt(2)/2.
    - Grid point: G(u, v, h; theta) = O + u*uL(theta) + v*uR(theta) + h*v(theta)
      * uL(theta) . v(theta) === 0  and  uR(theta) . v(theta) === 0  for ALL theta in [0°, 180°]
        -> Every U-slice and V-slice stays a 100% rigid flat rectangle (ZERO stretch, ZERO bending!).
      * At theta = 180°: uL . uR = 0 (EXACT 90.000° square architectural corners!), v = (0,0,1) (DEAD UPRIGHT!).
      * At theta =   0°: uL = uR = (0, s2, s2), v = (0, -s2, s2) -> ALL 9 slices collapse 100% flat in X = 0!
      * For all u >= 0, v >= 0, h >= 0: G . n_L >= 0 and G . n_R >= 0 -> ZERO page penetration!

  5 x 4 Interlocking Egg-Crate Slices (9 Flat Slices Total):
    - 5 U-Slices (Front-to-Back Architectural Facades, Lu = 104.0 mm, along uL at v = 0, 18, 36, 54, 70 mm):
        U1 (v= 0): Inner Sanctuary (anchored on Left Page via 2 base T-tabs)
        U2 (v=18): Grand Porch (Ulam) & Twin Pillars Jachin & Boaz (3 bold open arches)
        U3 (v=36): Great Horned Altar & Bronze Laver Pavilions (2 open courtyard arches)
        U4 (v=54): Monumental East Gate (Sha'ar HaMizrah) (wide open central gateway)
        U5 (v=70): Grand Processional Steps & Pilgrim Balustrade
    - 4 V-Slices (Perpendicular Side Colonnade & Sanctuary Profiles, Lv = 78.0 mm, along uR at u = 0, 38, 66, 96 mm):
        V1 (u= 0): West Outer Colonnade Wall (anchored on Right Page via 2 base T-tabs)
        V2 (u=38): West Inner Sanctuary & Courtyard Profile Wall
        V3 (u=66): East Inner Sanctuary & Courtyard Profile Wall
        V4 (u=96): East Outer Colonnade Wall
    - Interlocking Joints:
        * 12 pure slide-together half-slots (U2..U5 top-down x V2..V4 bottom-up, slot width 0.60 mm)
        * 7 perimeter vertical locking T-tabs (V2..V4 into U1; U2..U5 into V1)
        * ONLY 4 base locking T-tabs on the entire A4 card (2 on Left Page for U1, 2 on Right Page for V1)!

  Scripture: Psalm 122:1 (NRSVue)
    "I was glad when they said to me, 'Let us go to the house of the LORD!'"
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
A4_W = 297.0         # Full open width along X: [-148.5, +148.5] mm
A4_H = 210.0         # Full open height along Y: [-105.0, +105.0] mm
HALF_W = A4_W / 2.0  # 148.5 mm folded radial limit from spine
HALF_H = A4_H / 2.0  # 105.0 mm vertical limit (Y in [-105, +105] mm)
SHEET_PORTRAIT_W = 210.0
SHEET_PORTRAIT_H = 297.0
PAPER_THICK = 0.35   # 250–300 gsm luxury cardstock (mm)

# ---------------------------------------------------------------------------
# Sliceform Grid Constants (mm) — Exact 45° Diagonal Spine
# ---------------------------------------------------------------------------
BETA_DEG = 45.0
S2 = math.sqrt(2.0) / 2.0
ORIGIN_Y = -48.0     # Spine origin O = (0, -48.0, 0) mm

L_U = 104.0          # Width of every U-slice (front-to-back elevations)
L_V = 78.0           # Depth of every V-slice (side colonnade profiles)

V_POS_OF_U = [0.0, 18.0, 36.0, 54.0, 70.0]   # v coordinates of U1..U5 along uR
U_POS_OF_V = [0.0, 38.0, 66.0, 96.0]         # u coordinates of V1..V4 along uL

# ---------------------------------------------------------------------------
# Glue-Free Half-Slot & Locking T-Tab Standards (mm)
# ---------------------------------------------------------------------------
HALF_SLOT_W = 1.00   # 1.00 mm hand-cuttable slot width (clears 0.35mm cardstock smoothly down through steep shear!)
TAB_NECK_W = 10.0    # Base locking T-tab neck (on U1 & V1)
TAB_WING_W = 16.0    # Base locking T-tab wings
TAB_DEPTH = 6.5      # Locking T-tab depth
SLOT_LEN = 10.8      # Base T-tab slot length
SLOT_W = 0.80        # Base T-tab slot width

# Vertical perimeter locking T-tabs (connecting V2..V4 into U1 and U2..U5 into V1)
VTAB_NECK_W = 8.0    # 8.0 mm vertical neck (fits cleanly even on 24 mm tall U5!)
VTAB_WING_W = 13.0   # 13.0 mm locking wings
VTAB_DEPTH = 5.5     # 5.5 mm depth
VSLOT_LEN = 8.6      # 8.6 x 0.80 mm vertical slot
VSLOT_W = 0.80

# ---------------------------------------------------------------------------
# Exact Scripture Citation (Psalm 122:1, NRSVue)
# ---------------------------------------------------------------------------
PSALM_REF = "Psalm 122:1 (NRSVue)"
PSALM_LINE_1 = "I was glad when they said to me,"
PSALM_LINE_2 = "\u2018Let us go to the house of the LORD!\u2019"
PSALM_FULL = f"{PSALM_LINE_1} {PSALM_LINE_2}"


@dataclass
class ArchHoleSpec:
    """Clean cuttable interior archway in local (s, z) mm where s in [0, length]."""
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
class SliceSpec:
    """One flat upright sliceform plate in Family U (along uL) or Family V (along uR)."""
    family: str                    # "U" or "V"
    index: int                     # 1..5 for U, 1..4 for V
    code: str                      # e.g. "U1_sanctuary", "V1_outer_west"
    name: str
    short_label: str
    grid_pos_mm: float             # v_pos for U-slices, u_pos for V-slices
    length_mm: float               # L_U = 104.0 for U, L_V = 78.0 for V
    max_height_mm: float
    art_file: str                  # source image (or procedural side elevation recipe)
    plinth_add_mm: float
    top_profile_sz: List[Tuple[float, float]]  # monotonic s from 0 -> length_mm giving top contour z(s)
    holes: List[ArchHoleSpec] = field(default_factory=list)
    base_tab_centers_s: List[float] = field(default_factory=list)  # ONLY U1 & V1 have base tabs!
    end_vtab_z_center: float = -1.0  # >0 if slice has vertical locking T-tab at s=0 (into U1 or V1!)
    sheet_num: int = 3
    sheet_origin_mm: Tuple[float, float] = (20.0, 30.0)

    def height_at(self, s: float) -> float:
        """Exact top contour height z(s) at coordinate s in [0, length_mm]."""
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
                t = (s - s0) / (s1 - s0)
                return z0 + t * (z1 - z0)
        return pts[-1][1]

    def outer_polygon_sz(self) -> List[Tuple[float, float]]:
        """Closed CCW polygon in (s, z) mm: bottom edge (0,0)->(L,0), then top profile right-to-left."""
        pts = [(0.0, 0.0), (self.length_mm, 0.0)]
        for s, z in reversed(self.top_profile_sz):
            if abs(s - self.length_mm) < 1e-6 and abs(z) < 1e-6:
                continue
            pts.append((s, z))
        # Deduplicate tiny adjacent duplicates
        clean = []
        for p in pts:
            if not clean or math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 1e-4:
                clean.append(p)
        return clean


def _mirror_right_profile(half_xz: List[Tuple[float, float]], width: float) -> List[Tuple[float, float]]:
    """Convert right-half profile (x >= 0, from outer edge to x=0) into monotonic s in [0, width]."""
    half = 0.5 * width
    # Left side: x goes from -half to 0 (s = half + x from 0 to half)
    left = [(round(half - x, 3), round(z, 3)) for (x, z) in half_xz if z > 1e-6]
    # Right side: x goes from 0 to +half (s = half + x from half to width)
    right = [(round(half + x, 3), round(z, 3)) for (x, z) in reversed(half_xz) if z > 1e-6]
    merged = left + right
    clean = []
    for p in merged:
        if not clean or math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 1e-3:
            clean.append(p)
    return clean


# ---------------------------------------------------------------------------
# FIVE U-SLICES (Front-to-Back Architectural Elevations, Lu = 104.0 mm)
# ---------------------------------------------------------------------------
U_SLICES: List[SliceSpec] = [
    SliceSpec(
        family="U", index=1, code="U1_sanctuary",
        name="U1: Inner Sanctuary (Heikhal & Holy of Holies)",
        short_label="U1: Sanctuary",
        grid_pos_mm=0.0, length_mm=L_U, max_height_mm=74.0,
        art_file="art_v3_tier1_sanctuary.png", plinth_add_mm=0.0,
        # Tightly hugs V3 Sanctuary (scaled cleanly to 104 x 74 mm; tower u in [32, 72], cloister wings 46mm, outer bastions 50mm)
        top_profile_sz=_mirror_right_profile([
            (52.0, 50.0), (42.5, 50.0), (42.5, 45.0), (20.5, 45.0), (20.5, 74.0), (0.0, 74.0),
        ], L_U),
        holes=[],
        base_tab_centers_s=[22.0, 82.0],   # 2 base locking T-tabs on Left Page (v = 0)!
        end_vtab_z_center=-1.0,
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
        holes=[
            # 3 grand bold open arches (Central Portal + Twin Inner Colonnade Arches; >=5.2mm solid masonry to V2/V3 half-slots at u=38,66!)
            ArchHoleSpec(46.7, 57.3, 5.2, 36.4, arched_top=True),
            ArchHoleSpec(24.0, 32.6, 5.2, 35.4, arched_top=True),
            ArchHoleSpec(71.4, 80.0, 5.2, 35.4, arched_top=True),
        ],
        base_tab_centers_s=[],
        end_vtab_z_center=22.0,            # Vertical locking T-tab at u=0 into V1!
        sheet_num=3, sheet_origin_mm=(53.0, 124.0),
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
        holes=[
            ArchHoleSpec(24.8, 31.0, 6.0, 16.5, arched_top=True),
            ArchHoleSpec(73.0, 79.2, 6.0, 16.5, arched_top=True),
        ],
        base_tab_centers_s=[],
        end_vtab_z_center=15.0,            # Vertical locking T-tab at u=0 into V1!
        sheet_num=3, sheet_origin_mm=(53.0, 200.0),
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
        holes=[
            # Wide central see-through gateway (5.2mm solid masonry to V2/V3 half-slots at u=38,66!)
            ArchHoleSpec(43.4, 60.6, 4.8, 30.8, arched_top=True),
        ],
        base_tab_centers_s=[],
        end_vtab_z_center=16.5,            # Vertical locking T-tab at u=0 into V1!
        sheet_num=4, sheet_origin_mm=(53.0, 32.0),
    ),
    SliceSpec(
        family="U", index=5, code="U5_steps",
        name="U5: Grand Processional Steps & Pilgrim Balustrade",
        short_label="U5: Processional Steps",
        grid_pos_mm=70.0, length_mm=L_U, max_height_mm=24.0,
        art_file="art_v3_tier5_steps.png", plinth_add_mm=0.0,
        top_profile_sz=_mirror_right_profile([
            (52.0, 18.0), (50.0, 24.0), (41.0, 24.0), (39.2, 17.5),
            (20.5, 17.5), (20.5, 19.0), (15.4, 19.0), (15.4, 12.2), (0.0, 12.2),
        ], L_U),
        holes=[],
        base_tab_centers_s=[],
        end_vtab_z_center=9.5,             # Vertical locking T-tab at u=0 into V1!
        sheet_num=4, sheet_origin_mm=(53.0, 96.0),
    ),
]

# ---------------------------------------------------------------------------
# FOUR V-SLICES (Perpendicular Side Colonnade & Sanctuary Profiles, Lv = 78.0 mm)
# Stepped architectural silhouettes matching the exact U-slice heights at v = 0, 18, 36, 54, 70!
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
        holes=[],
        base_tab_centers_s=[16.0, 62.0],   # 2 base locking T-tabs on Right Page (u = 0)!
        end_vtab_z_center=-1.0,
        sheet_num=4, sheet_origin_mm=(18.0, 146.0),
    ),
    SliceSpec(
        family="V", index=4, code="V4_outer_east",
        name="V4: East Outer Colonnade Wall",
        short_label="V4: East Colonnade",
        grid_pos_mm=96.0, length_mm=L_V, max_height_mm=48.0,
        art_file="art_side_colonnade.png", plinth_add_mm=0.0,
        top_profile_sz=_V_OUTER_PROFILE,
        holes=[],
        base_tab_centers_s=[],
        end_vtab_z_center=24.0,            # Vertical locking T-tab at v=0 into U1 (u=96)!
        sheet_num=4, sheet_origin_mm=(114.0, 146.0),
    ),
    SliceSpec(
        family="V", index=2, code="V2_inner_west",
        name="V2: West Inner Sanctuary & Courtyard Side Profile",
        short_label="V2: West Sanctuary Wall",
        grid_pos_mm=38.0, length_mm=L_V, max_height_mm=68.0,
        art_file="art_side_colonnade.png", plinth_add_mm=0.0,
        top_profile_sz=_V_INNER_PROFILE,
        holes=[],
        base_tab_centers_s=[],
        end_vtab_z_center=34.0,            # Vertical locking T-tab at v=0 into U1 (u=38)!
        sheet_num=5, sheet_origin_mm=(18.0, 32.0),
    ),
    SliceSpec(
        family="V", index=3, code="V3_inner_east",
        name="V3: East Inner Sanctuary & Courtyard Side Profile",
        short_label="V3: East Sanctuary Wall",
        grid_pos_mm=66.0, length_mm=L_V, max_height_mm=68.0,
        art_file="art_side_colonnade.png", plinth_add_mm=0.0,
        top_profile_sz=_V_INNER_PROFILE,
        holes=[],
        base_tab_centers_s=[],
        end_vtab_z_center=34.0,            # Vertical locking T-tab at v=0 into U1 (u=66)!
        sheet_num=5, sheet_origin_mm=(114.0, 32.0),
    ),
]

ALL_SLICES: List[SliceSpec] = U_SLICES + V_SLICES


def get_half_slot_intersections() -> List[dict]:
    """Compute all 12 interior slide-together half-slot intersections (U2..U5 x V2..V4).

    At each intersection (U_i, V_j):
      - h_u = U_i.height_at(u_j)
      - h_v = V_j.height_at(v_i)
      - z_mid = 0.5 * min(h_u, h_v)
      - U_i has a TOP-DOWN vertical half-slot from z = h_u down to z_mid  (solid bottom bridge = z_mid)
      - V_j has a BOTTOM-UP vertical half-slot from z = 0.0 up to z_mid   (solid top bridge = h_v - z_mid)
    """
    joints = []
    for us in U_SLICES:
        if us.index == 1:
            continue
        for vs in V_SLICES:
            if vs.index == 1:
                continue
            u = vs.grid_pos_mm
            v = us.grid_pos_mm
            h_u = us.height_at(u)
            h_v = vs.height_at(v)
            h_min = min(h_u, h_v)
            z_mid = round(0.5 * h_min, 2)
            joints.append({
                "id": f"hslot_U{us.index}_V{vs.index}",
                "u_code": us.code,
                "v_code": vs.code,
                "u_mm": u,
                "v_mm": v,
                "h_u_mm": round(h_u, 2),
                "h_v_mm": round(h_v, 2),
                "z_mid_mm": z_mid,
                "u_solid_bridge_mm": round(z_mid, 2),
                "v_solid_bridge_mm": round(h_v - z_mid, 2),
                "slot_width_mm": HALF_SLOT_W,
            })
    return joints


def solve_sliceform_kinematics(theta_deg: float):
    """Exact 45° diagonal-spine rigid-origami kinematics for theta_deg in [0, 180].

    Returns (uL, uR, v_up, gamma_rad, shear_angle_deg):
      - uL: unit vector along Left Page 45° axis (U-slices)
      - uR: unit vector along Right Page 45° axis (V-slices)
      - v_up: unit vector along vertical intersection lines (0, cos gamma, sin gamma)
      - shear_angle_deg: angle between uL and uR (90.000° square at 180°, 0.000° flat at 0°)
    """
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
    shear_deg = math.degrees(math.acos(dot_uv))
    return uL, uR, v_up, gamma, shear_deg


def analytical_folded_extents_mm() -> Dict[str, float]:
    """Exact folded (theta = 0°) extents inside the ISO A5 half-envelope (r <= 148.5, Y in [-105, +105])."""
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
    """Export formal design_manifest.json consumed by validate_realizability.py."""
    if out_path is None:
        out_path = os.path.join(ROOT_DIR, "design_manifest.json")

    uL_open, uR_open, _, _, _ = solve_sliceform_kinematics(180.0)
    parts = []

    # 1. Sheet 1: Landscape A4 Interior Courtyard Spread (ONLY 4 base slots: 2 on Left Page for U1, 2 on Right Page for V1!)
    base_slots = []
    u1 = U_SLICES[0]
    for idx, cs in enumerate(u1.base_tab_centers_s, start=1):
        p0 = [round((cs - 0.5 * SLOT_LEN) * uL_open[0], 3), round(ORIGIN_Y + (cs - 0.5 * SLOT_LEN) * uL_open[1], 3)]
        p1 = [round((cs + 0.5 * SLOT_LEN) * uL_open[0], 3), round(ORIGIN_Y + (cs + 0.5 * SLOT_LEN) * uL_open[1], 3)]
        base_slots.append({
            "id": f"slot_base_U1_{idx}", "p0_mm": p0, "p1_mm": p1,
            "length_mm": SLOT_LEN, "width_mm": SLOT_W, "kind": "tab_lock",
        })
    v1 = V_SLICES[0]
    for idx, cs in enumerate(v1.base_tab_centers_s, start=1):
        p0 = [round((cs - 0.5 * SLOT_LEN) * uR_open[0], 3), round(ORIGIN_Y + (cs - 0.5 * SLOT_LEN) * uR_open[1], 3)]
        p1 = [round((cs + 0.5 * SLOT_LEN) * uR_open[0], 3), round(ORIGIN_Y + (cs + 0.5 * SLOT_LEN) * uR_open[1], 3)]
        base_slots.append({
            "id": f"slot_base_V1_{idx}", "p0_mm": p0, "p1_mm": p1,
            "length_mm": SLOT_LEN, "width_mm": SLOT_W, "kind": "tab_lock",
        })

    parts.append({
        "id": "sheet1_base_spread",
        "name": "Interior A4 Landscape Courtyard Spread (4 Base Slots for Sliceform Core)",
        "sheet_num": 1,
        "sheet_size_mm": [A4_W, A4_H],
        "sheet_bbox_mm": [0.0, 0.0, A4_W, A4_H],
        "outer_polygon_mm": [[-HALF_W, -HALF_H], [HALF_W, -HALF_H], [HALF_W, HALF_H], [-HALF_W, HALF_H]],
        "interior_holes_mm": [],
        "fold_lines": [{
            "id": "fold_card_spine",
            "p0_mm": [0.0, -HALF_H],
            "p1_mm": [0.0, HALF_H],
            "kind": "valley",
            "min_solid_span_mm": 180.0,
        }],
        "tabs": [],
        "slots": base_slots,
        "is_base_sheet": True,
    })

    # 2. Sheet 2: Landscape A4 Outer Royal-Sapphire & Gold Cover Sleeve (4 corner pocket slits OR optional border glue/staple)
    pocket_slots = [
        {"id": "pocket_TL", "p0_mm": [-140.0, -82.0], "p1_mm": [-124.0, -98.0], "length_mm": 22.63, "width_mm": 0.8, "kind": "cover_corner_pocket"},
        {"id": "pocket_TR", "p0_mm": [124.0, -98.0], "p1_mm": [140.0, -82.0], "length_mm": 22.63, "width_mm": 0.8, "kind": "cover_corner_pocket"},
        {"id": "pocket_BL", "p0_mm": [-140.0, 82.0], "p1_mm": [-124.0, 98.0], "length_mm": 22.63, "width_mm": 0.8, "kind": "cover_corner_pocket"},
        {"id": "pocket_BR", "p0_mm": [124.0, 98.0], "p1_mm": [140.0, 82.0], "length_mm": 22.63, "width_mm": 0.8, "kind": "cover_corner_pocket"},
    ]
    parts.append({
        "id": "sheet2_outer_cover_sleeve",
        "name": "Outer Illuminated Cover Sleeve (Glue-Free Corner Pockets or Optional Border Bond)",
        "sheet_num": 2,
        "sheet_size_mm": [A4_W, A4_H],
        "sheet_bbox_mm": [0.0, 0.0, A4_W, A4_H],
        "outer_polygon_mm": [[-HALF_W, -HALF_H], [HALF_W, -HALF_H], [HALF_W, HALF_H], [-HALF_W, HALF_H]],
        "interior_holes_mm": [],
        "fold_lines": [{
            "id": "fold_cover_spine",
            "p0_mm": [0.0, -HALF_H],
            "p1_mm": [0.0, HALF_H],
            "kind": "mountain",
            "min_solid_span_mm": 180.0,
        }],
        "tabs": [],
        "slots": pocket_slots,
        "is_base_sheet": True,
    })

    # 3. All 9 Sliceform Plates (U1..U5 on Sheets 3 & 4; V1..V4 on Sheets 4 & 5)
    half_slots = get_half_slot_intersections()
    for sl in ALL_SLICES:
        outer = [[round(s, 3), round(z, 3)] for (s, z) in sl.outer_polygon_sz()]
        holes = [[[round(s, 3), round(z, 3)] for (s, z) in h.polygon()] for h in sl.holes]
        tabs = []
        slots = []

        # Base locking T-tabs (ONLY U1 & V1!)
        for idx, cs in enumerate(sl.base_tab_centers_s, start=1):
            tabs.append({
                "id": f"tab_base_{sl.family}{sl.index}_{idx}",
                "edge_p0_mm": [round(cs - 0.5 * TAB_NECK_W, 3), 0.0],
                "edge_p1_mm": [round(cs + 0.5 * TAB_NECK_W, 3), 0.0],
                "neck_width_mm": TAB_NECK_W,
                "wing_width_mm": TAB_WING_W,
                "depth_mm": TAB_DEPTH,
                "target_part_id": "sheet1_base_spread",
                "target_slot_id": f"slot_base_{sl.family}{sl.index}_{idx}",
            })

        # Perimeter vertical locking T-tabs (U2..U5 into V1; V2..V4 into U1!)
        if sl.end_vtab_z_center > 0:
            zc = sl.end_vtab_z_center
            target_part = "V1_outer_west" if sl.family == "U" else "U1_sanctuary"
            tabs.append({
                "id": f"tab_vlock_{sl.family}{sl.index}",
                "edge_p0_mm": [0.0, round(zc - 0.5 * VTAB_NECK_W, 3)],
                "edge_p1_mm": [0.0, round(zc + 0.5 * VTAB_NECK_W, 3)],
                "neck_width_mm": VTAB_NECK_W,
                "wing_width_mm": VTAB_WING_W,
                "depth_mm": VTAB_DEPTH,
                "target_part_id": target_part,
                "target_slot_id": f"slot_vlock_{sl.family}{sl.index}_on_{target_part[:2]}",
            })

        # Vertical locking slots on U1 (receiving V2..V4) and V1 (receiving U2..U5)
        if sl.code == "U1_sanctuary":
            for vs in V_SLICES:
                if vs.index == 1:
                    continue
                zc = vs.end_vtab_z_center
                slots.append({
                    "id": f"slot_vlock_V{vs.index}_on_U1",
                    "p0_mm": [round(vs.grid_pos_mm, 3), round(zc - 0.5 * VSLOT_LEN, 3)],
                    "p1_mm": [round(vs.grid_pos_mm, 3), round(zc + 0.5 * VSLOT_LEN, 3)],
                    "length_mm": VSLOT_LEN,
                    "width_mm": VSLOT_W,
                    "kind": "tab_lock",
                })
        elif sl.code == "V1_outer_west":
            for us in U_SLICES:
                if us.index == 1:
                    continue
                zc = us.end_vtab_z_center
                slots.append({
                    "id": f"slot_vlock_U{us.index}_on_V1",
                    "p0_mm": [round(us.grid_pos_mm, 3), round(zc - 0.5 * VSLOT_LEN, 3)],
                    "p1_mm": [round(us.grid_pos_mm, 3), round(zc + 0.5 * VSLOT_LEN, 3)],
                    "length_mm": VSLOT_LEN,
                    "width_mm": VSLOT_W,
                    "kind": "tab_lock",
                })

        # Sheet bounding box (including bottom base T-tabs or left-end vertical T-tab)
        sx0, sy0 = sl.sheet_origin_mm
        pad_left = VTAB_DEPTH if sl.end_vtab_z_center > 0 else 0.0
        pad_bot = TAB_DEPTH if sl.base_tab_centers_s else 0.0
        bbox = [
            round(sx0 - pad_left, 2),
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
            "fold_lines": [],  # ZERO vertical folds slicing through ANY architectural facade!
            "tabs": tabs,
            "slots": slots,
            "is_base_sheet": False,
        })

    manifest = {
        "schema_version": "1.1",
        "design_name": "The Third Temple \u2014 180\u00b0 Orthogonal Sliceform Pop-Up Card (Psalm 122:1 NRSVue)",
        "scripture": {"reference": PSALM_REF, "text": PSALM_FULL},
        "assembly_mode": "tab_and_slot_only",
        "glue_joints": [],
        "envelope": {
            "folded_r_max_mm": HALF_W,        # 148.5 mm from vertical spine
            "folded_y_min_mm": -HALF_H,       # -105.0 mm
            "folded_y_max_mm": HALF_H,        # +105.0 mm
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
    print(f"Exported Sliceform manifest: {os.path.join(ROOT_DIR, 'design_manifest.json')}")
    print("Analytical folded extents:", json.dumps(m["analytical_folded_extents_mm"], indent=2))
    hs = get_half_slot_intersections()
    print(f"Total slices: {len(ALL_SLICES)} (5 U + 4 V) | Slide-together half-slots: {len(hs)} | Min solid bridge: {min(min(j['u_solid_bridge_mm'], j['v_solid_bridge_mm']) for j in hs):.2f} mm")
