"""Single Source of Truth: Upright Orthogonal 180° Glue-Free Tab-and-Slot Third Temple Pop-Up Card.

A4 Envelope & Scripture:
  - Unfolded open flat (180°): ISO A4 Portrait (210.0 mm wide x 297.0 mm deep)
    * Horizontal spine along X-axis (Y = 0, X in [-105, +105] mm)
    * Back (North) Page:  Y in [-148.5, 0.0] mm  (148.5 mm deep x 210.0 mm wide)
    * Front (South) Page: Y in [0.0, +148.5] mm  (148.5 mm deep x 210.0 mm wide)
  - Folded closed (0°): ISO A5 Landscape (210.0 mm wide x 148.5 mm tall)
    * Every figure, roof, and ramp folds strictly inside r <= 148.5 mm, X in [-105, +105] mm.
  - Scripture: Psalm 122:1 (NRSVue)
    "I was glad when they said to me, 'Let us go to the house of the LORD!'"

Upright Orthogonal 180° Mechanism (ZERO V-Fold Bend, ZERO Skew, ZERO Glue, ZERO Virtual Gears):
  1. FIVE STRAIGHT, FLAT, DEAD-UPRIGHT (90.000°) ARCHITECTURAL ELEVATIONS:
       Back Half  (on Back Page, folding cleanly toward -Y):
         T1: Inner Sanctuary (Heikhal & Holy of Holies)     at Y = -48.0 mm (168 x 90 mm)
         T2: Grand Porch (Ulam), Jachin & Boaz, Colonnade   at Y = -28.0 mm (152 x 72 mm)
         T3: Great Horned Altar & Bronze Laver Pavilions    at Y = -12.0 mm (148 x 64 mm)
       Front Half (on Front Page, folding cleanly toward +Y):
         T4: Monumental East Gate (Sha'ar HaMizrah)         at Y = +12.0 mm (144 x 62 mm)
         T5: Grand Processional Steps & Pilgrim Balustrade  at Y = +32.0 mm (128 x 36 mm)

  2. EXACT 3-4-5 ORTHOGONAL SPINE DRIVE (H = 2ab / (a - b)):
       a = 12.0 mm, b = 6.0 mm  =>  H_drive = 24.0 mm, L_drive = 30.0 mm (exact 6 x (3,4,5)!)
       - Open at theta = 180°: base = a + b = 18.0 mm => 18^2 + 24^2 = 30^2 => DEAD VERTICAL 90.000°!
       - Closed at theta = 0°: base = a - b =  6.0 mm => 30 - 24 = 6.0 mm   => DEAD FLAT 180.000°!
       - Strictly monotonic 90.00° -> 180.00° with ZERO dead-center toggle and ZERO stretching!
       - 2 Back-Half Carved Stone Drive Ramps (D_back_L/R at X = ±58 mm): lock T3 (Y=-12) to Front Page (Y=+6)
       - 2 Front-Half Carved Stone Drive Ramps (D_front_L/R at X = ±25 mm, tucked invisibly behind T4's massive
         gatehouse towers!): lock T4 (Y=+12) to Back Page (Y=-6). Lateral separation = 33.0 mm -> ZERO collision!

  3. SIX TRUE 90° RECTANGULAR COFFERED HORIZONTAL TERRACE ROOFS (Parallelogram Cascade):
       - R12_L / R12_R: T1 (-48) <-> T2 (-28), dy = 20.0 mm, Z = 49.5 mm, X in [±40, ±66] mm (Cloister Roofs)
       - R23_L / R23_R: T2 (-28) <-> T3 (-12), dy = 16.0 mm, Z = 22.0 mm, X in [±10, ±26] mm (Porch-Altar Decks)
       - R45_L / R45_R: T4 (+12) <-> T5 (+32), dy = 20.0 mm, Z = 15.0 mm, X in [±34, ±56] mm (Gate Terraces)
       Because each roof connects two parallel tiers on the SAME page at identical height Z, the exact
       parallelogram linkage forces ALL 5 tiers (T1..T5) to stand DEAD UPRIGHT (90.000°) at 180° and fold
       DEAD FLAT (180.000°) at 0° with ZERO stretch!

  4. 100% GLUE-FREE LOCKING T-TAB & STRAIGHT HORIZONTAL SLOT ASSEMBLY:
       - Every single slot on the base spread and vertical walls is a straight horizontal line (parallel to X).
       - Every tab is a 10.0 mm neck / 16.0 mm wing / 6.5 mm depth locking T-tab inserting into a 10.8 x 0.8 mm slot.
       - Outer Cover Sleeve (Sheet 2) uses 4 diagonal corner pocket slits to hold Sheet 1 with ZERO adhesive.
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
# A4 Envelope Constants (mm) — Horizontal Spine at Y = 0 (210 x 297 mm Open)
# ---------------------------------------------------------------------------
A4_W = 210.0         # Full width along X: [-105.0, +105.0] mm
A4_H = 297.0         # Full depth along Y: [-148.5, +148.5] mm
HALF_W = A4_W / 2.0  # 105.0 mm lateral bound (|X| <= 105.0 mm)
HALF_H = A4_H / 2.0  # 148.5 mm folded page length (r from spine <= 148.5 mm)
PAPER_THICK = 0.35   # 250–300 gsm luxury cardstock thickness (mm)

# ---------------------------------------------------------------------------
# Exact 3-4-5 Orthogonal Drive Constants (mm)
# ---------------------------------------------------------------------------
DRIVE_A = 12.0       # Wall hinge distance from spine (T3 at -12, T4 at +12)
DRIVE_B = 6.0        # Opposite-page floor slot distance from spine (+6, -6)
DRIVE_H = 2.0 * DRIVE_A * DRIVE_B / (DRIVE_A - DRIVE_B)  # 24.0 mm exact
DRIVE_L = DRIVE_H + (DRIVE_A - DRIVE_B)                  # 30.0 mm exact (hypot(18, 24) = 30.0)

# ---------------------------------------------------------------------------
# Glue-Free Locking T-Tab & Precision Slot Standards (mm)
# ---------------------------------------------------------------------------
TAB_NECK_W = 10.0
TAB_WING_W = 16.0
TAB_DEPTH = 6.5
SLOT_LEN = 10.8
SLOT_W = 0.8

# ---------------------------------------------------------------------------
# Exact Scripture Citation (Psalm 122:1, NRSVue)
# ---------------------------------------------------------------------------
PSALM_REF = "Psalm 122:1 (NRSVue)"
PSALM_LINE_1 = "I was glad when they said to me,"
PSALM_LINE_2 = "\u2018Let us go to the house of the LORD!\u2019"
PSALM_FULL = f"{PSALM_LINE_1} {PSALM_LINE_2}"


@dataclass
class ArchHoleSpec:
    """Clean cuttable interior doorway / courtyard vista opening in (x, z) mm."""
    x0: float
    x1: float
    z0: float
    z1: float
    arched_top: bool = True

    def polygon(self, n_arc: int = 12) -> List[Tuple[float, float]]:
        cx = 0.5 * (self.x0 + self.x1)
        rx = 0.5 * (self.x1 - self.x0)
        if not self.arched_top or (self.z1 - self.z0) <= rx + 1.5:
            return [(self.x0, self.z0), (self.x1, self.z0), (self.x1, self.z1), (self.x0, self.z1)]
        z_spring = self.z1 - min(rx, 0.42 * (self.z1 - self.z0))
        ry = self.z1 - z_spring
        pts = [(self.x0, self.z0), (self.x1, self.z0), (self.x1, z_spring)]
        for k in range(1, n_arc):
            ang = math.pi * k / n_arc
            pts.append((cx + rx * math.cos(ang), z_spring + ry * math.sin(ang)))
        pts.append((self.x0, z_spring))
        return pts


@dataclass
class TierSpec:
    """One upright orthogonal architectural tier (straight flat wall parallel to X-axis)."""
    id: int
    code: str
    name: str
    short_label: str
    page: str                      # "back" (Y < 0, folds toward -Y) or "front" (Y > 0, folds toward +Y)
    y_pos: float                   # Hinge line Y position on open A4 spread (mm)
    width: float                   # Total width along X (mm)
    height: float                  # Total height along Z (mm)
    art_file: str                  # Source V3 artwork in assets/raw/
    plinth_add_mm: float           # Seamless limestone plinth extension added at bottom (mm)
    right_half_xz: List[Tuple[float, float]]  # Tight sculpted architectural contour for x >= 0 (bottom-right to top-center)
    holes: List[ArchHoleSpec] = field(default_factory=list)
    base_tab_centers_x: List[float] = field(default_factory=list)
    sheet_num: int = 3
    sheet_origin_mm: Tuple[float, float] = (20.0, 30.0)

    def outer_polygon_xz(self) -> List[Tuple[float, float]]:
        """Full symmetric closed polygon in (x, z) mm (CCW)."""
        pts = list(self.right_half_xz)
        # Mirror excluding duplicate x=0 endpoint
        left_rev = [(-x, z) for (x, z) in reversed(self.right_half_xz) if abs(x) > 1e-6]
        return pts + left_rev


@dataclass
class RoofSpec:
    """True 90° rectangular horizontal coffered terrace roof connecting two parallel tiers on the same page."""
    code: str
    rear_tier_id: int
    front_tier_id: int
    x_inner: float                 # Inner |X| edge (mm)
    x_outer: float                 # Outer |X| edge (mm)
    z_height: float                # Exact horizontal height Z (mm)
    label: str

    @property
    def width_x(self) -> float:
        return self.x_outer - self.x_inner

    @property
    def tab_center_x_abs(self) -> float:
        return 0.5 * (self.x_inner + self.x_outer)


@dataclass
class RampDriveSpec:
    """Carved limestone 3-4-5 courtyard ramp driving Back half (T3) or Front half (T4) dead upright at 180°."""
    code: str
    driven_tier_id: int
    page: str                      # "back" (drives T3 at Y=-12 from Front floor Y=+6) or "front" (drives T4 at Y=+12 from Back floor Y=-6)
    x_center: float                # Lateral center X (mm)
    width_x: float                 # Width along X (mm), >= 16 mm for T-tab
    label: str


# ---------------------------------------------------------------------------
# FIVE STRAIGHT, UPRIGHT, TIGHTLY SCULPTED ARCHITECTURAL TIERS (ZERO WASTED WHITE!)
# ---------------------------------------------------------------------------
TIERS: List[TierSpec] = [
    TierSpec(
        id=1,
        code="tier1_sanctuary",
        name="Tier 1: Inner Sanctuary (Heikhal & Holy of Holies)",
        short_label="T1: Inner Sanctuary",
        page="back",
        y_pos=-48.0,
        width=168.0,
        height=90.0,               # Folds flat to Y = -48 - 90 = -138.0 mm (10.5 mm inside -148.5!)
        art_file="art_v3_tier1_sanctuary.png",
        plinth_add_mm=0.0,
        right_half_xz=[
            (84.0, 0.0), (84.0, 5.0), (80.8, 5.0), (80.8, 61.5),
            (68.0, 61.5), (68.0, 54.8), (32.8, 54.8), (32.8, 90.0), (0.0, 90.0),
        ],
        holes=[],
        base_tab_centers_x=[-56.0, 0.0, 56.0],
        sheet_num=3,
        sheet_origin_mm=(21.0, 34.0),
    ),
    TierSpec(
        id=2,
        code="tier2_porch",
        name="Tier 2: Grand Porch (Ulam), Twin Pillars & Inner Colonnade",
        short_label="T2: Grand Porch",
        page="back",
        y_pos=-28.0,
        width=152.0,
        height=72.0,               # Folds flat to Y = -28 - 72 = -100.0 mm (48.5 mm margin!)
        art_file="art_v3_tier2_porch.png",
        plinth_add_mm=3.5,
        right_half_xz=[
            (75.5, 0.0), (75.5, 56.3), (28.5, 56.3), (28.5, 61.4), (0.0, 72.0),
        ],
        holes=[
            # All 5 open archways hugging the painted limestone intrados (solid 6.2mm plinth below, >=8mm columns!)
            ArchHoleSpec(-7.8, 7.8, 6.2, 45.2, arched_top=True),
            ArchHoleSpec(-41.1, -28.2, 6.2, 44.0, arched_top=True),
            ArchHoleSpec(28.2, 41.1, 6.2, 44.0, arched_top=True),
            ArchHoleSpec(-62.0, -49.3, 6.2, 44.0, arched_top=True),
            ArchHoleSpec(49.3, 62.0, 6.2, 44.0, arched_top=True),
        ],
        base_tab_centers_x=[-53.0, 0.0, 53.0],
        sheet_num=3,
        sheet_origin_mm=(29.0, 152.0),
    ),
    TierSpec(
        id=3,
        code="tier3_altar",
        name="Tier 3: Great Horned Altar (Mizbeach) & Bronze Laver Pavilions",
        short_label="T3: Horned Altar",
        page="back",
        y_pos=-12.0,
        width=148.0,
        height=64.0,               # Folds flat to Y = -12 - 64 = -76.0 mm (72.5 mm margin!)
        art_file="art_v3_tier3_altar.png",
        plinth_add_mm=0.0,
        right_half_xz=[
            (74.0, 0.0), (74.0, 38.4), (70.0, 38.4), (67.5, 44.5),
            (63.0, 49.0), (58.0, 51.8), (53.0, 49.0), (48.5, 44.5),
            (46.0, 38.4), (43.0, 38.4), (43.0, 30.1), (18.0, 30.1),
            (18.0, 48.2), (12.0, 48.2), (8.0, 46.5), (5.0, 57.5), (0.0, 64.0),
        ],
        holes=[
            # Twin bold open courtyard vista arches between central Altar & Bronze Laver Pavilions
            ArchHoleSpec(-39.0, -29.8, 8.0, 22.0, arched_top=True),
            ArchHoleSpec(29.8, 39.0, 8.0, 22.0, arched_top=True),
        ],
        base_tab_centers_x=[-54.0, 0.0, 54.0],
        sheet_num=4,
        sheet_origin_mm=(31.0, 30.0),
    ),
    TierSpec(
        id=4,
        code="tier4_east_gate",
        name="Tier 4: Monumental East Gate (Sha'ar HaMizrah) & Ramparts",
        short_label="T4: East Gate",
        page="front",
        y_pos=+12.0,
        width=144.0,
        height=62.0,               # Folds flat to Y = +12 + 62 = +74.0 mm (74.5 mm margin!)
        art_file="art_v3_tier4_east_gate.png",
        plinth_add_mm=3.5,
        right_half_xz=[
            (71.5, 0.0), (71.5, 45.2), (55.0, 45.2), (55.0, 35.3),
            (33.5, 35.3), (33.5, 62.0), (15.0, 62.0), (15.0, 52.6), (0.0, 52.6),
        ],
        holes=[
            # Monumental see-through central East Gate archway (5.5mm solid threshold, 11.1mm top bridge!)
            ArchHoleSpec(-12.0, 12.0, 5.5, 41.5, arched_top=True),
        ],
        base_tab_centers_x=[-50.0, 0.0, 50.0],
        sheet_num=4,
        sheet_origin_mm=(33.0, 118.0),
    ),
    TierSpec(
        id=5,
        code="tier5_steps",
        name="Tier 5: Grand Processional Steps & Pilgrim Balustrade",
        short_label="T5: Processional Steps",
        page="front",
        y_pos=+32.0,
        width=128.0,
        height=36.0,               # Folds flat to Y = +32 + 36 = +68.0 mm (80.5 mm margin!)
        art_file="art_v3_tier5_steps.png",
        plinth_add_mm=0.0,
        right_half_xz=[
            (64.0, 0.0), (64.0, 25.0), (61.5, 29.0), (61.5, 36.0),
            (50.5, 36.0), (50.5, 29.0), (48.5, 25.0), (48.5, 22.7),
            (25.5, 22.7), (25.5, 25.3), (19.0, 25.3), (19.0, 15.5), (0.0, 15.5),
        ],
        holes=[],
        base_tab_centers_x=[-44.0, 0.0, 44.0],
        sheet_num=4,
        sheet_origin_mm=(41.0, 206.0),
    ),
]

# ---------------------------------------------------------------------------
# SIX TRUE 90° RECTANGULAR COFFERED TERRACE ROOFS (3 Symmetric Pairs)
# ---------------------------------------------------------------------------
ROOFS: List[RoofSpec] = [
    RoofSpec("R12", 1, 2, 41.0, 65.0, 49.5, "Sanctuary Cloister Roof (T1-T2)"),
    RoofSpec("R23", 2, 3, 10.5, 25.5, 22.0, "Porch-Altar Terrace Deck (T2-T3)"),
    RoofSpec("R45", 4, 5, 35.0, 55.0, 15.0, "East Gate Rampart Terrace (T4-T5)"),
]

# ---------------------------------------------------------------------------
# FOUR CARVED LIMESTONE 3-4-5 DRIVE RAMPS (2 Back-Half + 2 Front-Half)
# ---------------------------------------------------------------------------
RAMPS: List[RampDriveSpec] = [
    RampDriveSpec("D_back_L",  3, "back",  -58.0, 16.0, "Back-Half Stone Ramp L (T3 -> Front Y=+6)"),
    RampDriveSpec("D_back_R",  3, "back",  +58.0, 16.0, "Back-Half Stone Ramp R (T3 -> Front Y=+6)"),
    RampDriveSpec("D_front_L", 4, "front", -25.0, 16.0, "Front-Half Gate Ramp L (T4 -> Back Y=-6)"),
    RampDriveSpec("D_front_R", 4, "front", +25.0, 16.0, "Front-Half Gate Ramp R (T4 -> Back Y=-6)"),
]


def solve_orthogonal_345_kinematics(theta_deg: float):
    """Exact rigid-body kinematics of the 3-4-5 drive for card opening angle theta_deg in [0, 180].

    In the symmetric card frame where the spine lies along X (Y=0):
      - Back page lies at angle +(90 - theta/2) from -Y? No, simpler:
        Work in Back-page-local (Y, Z) frame:
          * Back page runs along -Y: unit vector (-1, 0)
          * Front page runs at angle (pi - theta) from +Y: unit vector (-cos(theta), sin(theta))
            - At theta = 180°: Front page = (+1, 0) (flat open!)
            - At theta =   0°: Front page = (-1, 0) (folded flat onto Back page!)
      - Returns wall_angle_rad (angle of vertical wall from +Y in Back-page frame:
        pi/2 = 90.0° dead upright at theta=180°, pi = 180.0° flat along -Y at theta=0°).
    """
    th = math.radians(max(0.0, min(180.0, theta_deg)))
    ax, az = -DRIVE_A, 0.0
    bx, bz = -DRIVE_B * math.cos(th), DRIVE_B * math.sin(th)
    dx, dz = bx - ax, bz - az
    d = math.hypot(dx, dz)
    cos_a = max(-1.0, min(1.0, (DRIVE_H**2 + d**2 - DRIVE_L**2) / (2.0 * DRIVE_H * d)))
    ang_ac = math.atan2(dz, dx) + math.acos(cos_a)
    return ang_ac  # pi/2 at 180°, pi at 0°


def get_sheet5_layout():
    """Deterministic non-overlapping Sheet 5 (A4 Portrait 210x297mm) layout for all 6 roofs + 4 ramps."""
    tiers_by_id = {t.id: t for t in TIERS}
    roof_items = []
    # 6 rectangular roofs: 3 rows x 2 columns (Left & Right) in y = 26..136 mm
    y_cur = 28.0
    for roof in ROOFS:
        t_r = tiers_by_id[roof.rear_tier_id]
        t_f = tiers_by_id[roof.front_tier_id]
        dy = abs(t_f.y_pos - t_r.y_pos)
        w = roof.width_x
        for s_idx, s_tag in enumerate(["L", "R"]):
            x_org = 32.0 if s_idx == 0 else 124.0
            roof_items.append({
                "kind": "roof",
                "roof": roof,
                "side": s_tag,
                "id": f"{roof.code}_{s_tag}",
                "w_mm": w,
                "h_mm": dy,
                "x0_mm": x_org,
                "y0_mm": y_cur,
                # Total bbox including top & bottom T-tabs (6.5mm each)
                "bbox_mm": (x_org, y_cur - TAB_DEPTH, x_org + w, y_cur + dy + TAB_DEPTH),
            })
        y_cur += dy + 2 * TAB_DEPTH + 9.0

    # 4 carved stone 3-4-5 drive ramps (each 16 x 30 mm + top/bottom T-tabs): 1 row of 4 across y = 152..196 mm
    ramp_items = []
    y_ramp = y_cur + 8.0
    for idx, rmp in enumerate(RAMPS):
        x_org = 22.0 + idx * 44.0
        ramp_items.append({
            "kind": "ramp",
            "ramp": rmp,
            "id": rmp.code,
            "w_mm": rmp.width_x,
            "h_mm": DRIVE_L,
            "x0_mm": x_org,
            "y0_mm": y_ramp,
            "bbox_mm": (x_org, y_ramp - TAB_DEPTH, x_org + rmp.width_x, y_ramp + DRIVE_L + TAB_DEPTH),
        })
    return roof_items, ramp_items


def analytical_folded_extents_mm() -> Dict[str, float]:
    """Exact analytical folded bounds (theta = 0°) inside folded A5 half-envelope (210 x 148.5 mm)."""
    max_r = 0.0
    min_x, max_x = 1e9, -1e9
    for t in TIERS:
        # Folded away from spine along its own page: r_max = |y_pos| + height
        r_tip = abs(t.y_pos) + t.height
        max_r = max(max_r, r_tip)
        min_x = min(min_x, -0.5 * t.width)
        max_x = max(max_x, +0.5 * t.width)
    # Ramps fold to r = DRIVE_A + DRIVE_H = 36.0 mm (well inside!)
    max_r = max(max_r, DRIVE_A + DRIVE_H)
    return {
        "max_r_mm": round(max_r, 3),
        "min_lat_mm": round(min_x, 3),
        "max_lat_mm": round(max_x, 3),
        "r_margin_mm": round(HALF_H - max_r, 3),
        "lat_margin_mm": round(min(HALF_W + min_x, HALF_W - max_x), 3),
    }


def export_realizability_manifest(out_path: str = None) -> dict:
    """Export formal design_manifest.json consumed by validate_realizability.py."""
    if out_path is None:
        out_path = os.path.join(ROOT_DIR, "design_manifest.json")

    tiers_by_id = {t.id: t for t in TIERS}
    parts = []

    # 1. Sheet 1: Base Interior Courtyard Spread (210 x 297 mm Portrait A4, horizontal spine at Y=0)
    base_slots = []
    # Tier base slots (3 horizontal slots per tier = 15 base slots)
    for t in TIERS:
        for idx, cx in enumerate(t.base_tab_centers_x, start=1):
            base_slots.append({
                "id": f"slot_base_T{t.id}_{idx}",
                "p0_mm": [round(cx - 0.5 * SLOT_LEN, 3), round(t.y_pos, 3)],
                "p1_mm": [round(cx + 0.5 * SLOT_LEN, 3), round(t.y_pos, 3)],
                "length_mm": SLOT_LEN,
                "width_mm": SLOT_W,
                "kind": "tab_lock",
            })
    # Ramp drive base slots (4 horizontal slots: Back ramps on Front page Y=+6, Front ramps on Back page Y=-6)
    for rmp in RAMPS:
        y_slot = +DRIVE_B if rmp.page == "back" else -DRIVE_B
        base_slots.append({
            "id": f"slot_base_{rmp.code}",
            "p0_mm": [round(rmp.x_center - 0.5 * SLOT_LEN, 3), round(y_slot, 3)],
            "p1_mm": [round(rmp.x_center + 0.5 * SLOT_LEN, 3), round(y_slot, 3)],
            "length_mm": SLOT_LEN,
            "width_mm": SLOT_W,
            "kind": "tab_lock",
        })

    parts.append({
        "id": "sheet1_base_spread",
        "name": "Interior A4 Temple Courtyard Spread (19 Horizontal Base Slots)",
        "sheet_num": 1,
        "sheet_size_mm": [A4_W, A4_H],
        "sheet_bbox_mm": [0.0, 0.0, A4_W, A4_H],
        "outer_polygon_mm": [[-HALF_W, -HALF_H], [HALF_W, -HALF_H], [HALF_W, HALF_H], [-HALF_W, HALF_H]],
        "interior_holes_mm": [],
        "fold_lines": [{
            "id": "fold_card_spine",
            "p0_mm": [-HALF_W, 0.0],
            "p1_mm": [HALF_W, 0.0],
            "kind": "valley",
            "min_solid_span_mm": 180.0,
        }],
        "tabs": [],
        "slots": base_slots,
        "is_base_sheet": True,
    })

    # 2. Sheet 2: Outer Cover Sleeve (210 x 297 mm Portrait A4, 4 glue-free corner pocket slits)
    pocket_slots = [
        {"id": "pocket_TL", "p0_mm": [-97.0, -124.0], "p1_mm": [-81.0, -140.0], "length_mm": 22.63, "width_mm": 0.8, "kind": "cover_corner_pocket"},
        {"id": "pocket_TR", "p0_mm": [81.0, -140.0], "p1_mm": [97.0, -124.0], "length_mm": 22.63, "width_mm": 0.8, "kind": "cover_corner_pocket"},
        {"id": "pocket_BL", "p0_mm": [-97.0, 124.0], "p1_mm": [-81.0, 140.0], "length_mm": 22.63, "width_mm": 0.8, "kind": "cover_corner_pocket"},
        {"id": "pocket_BR", "p0_mm": [81.0, 140.0], "p1_mm": [97.0, 124.0], "length_mm": 22.63, "width_mm": 0.8, "kind": "cover_corner_pocket"},
    ]
    parts.append({
        "id": "sheet2_outer_cover_sleeve",
        "name": "Outer Illuminated Cover Sleeve (Glue-Free Corner Pocket Slits)",
        "sheet_num": 2,
        "sheet_size_mm": [A4_W, A4_H],
        "sheet_bbox_mm": [0.0, 0.0, A4_W, A4_H],
        "outer_polygon_mm": [[-HALF_W, -HALF_H], [HALF_W, -HALF_H], [HALF_W, HALF_H], [-HALF_W, HALF_H]],
        "interior_holes_mm": [],
        "fold_lines": [{
            "id": "fold_cover_spine",
            "p0_mm": [-HALF_W, 0.0],
            "p1_mm": [HALF_W, 0.0],
            "kind": "mountain",
            "min_solid_span_mm": 180.0,
        }],
        "tabs": [],
        "slots": pocket_slots,
        "is_base_sheet": True,
    })

    # 3. Five Upright Architectural Tiers (Sheets 3 & 4)
    for t in TIERS:
        outer = [[round(x, 3), round(z, 3)] for (x, z) in t.outer_polygon_xz()]
        holes = [[[round(x, 3), round(z, 3)] for (x, z) in h.polygon()] for h in t.holes]
        tabs = []
        for idx, cx in enumerate(t.base_tab_centers_x, start=1):
            tabs.append({
                "id": f"tab_T{t.id}_{idx}",
                "edge_p0_mm": [round(cx - 0.5 * TAB_NECK_W, 3), 0.0],
                "edge_p1_mm": [round(cx + 0.5 * TAB_NECK_W, 3), 0.0],
                "neck_width_mm": TAB_NECK_W,
                "wing_width_mm": TAB_WING_W,
                "depth_mm": TAB_DEPTH,
                "target_part_id": "sheet1_base_spread",
                "target_slot_id": f"slot_base_T{t.id}_{idx}",
            })

        wall_slots = []
        # Horizontal roof slots on this tier
        for roof in ROOFS:
            if t.id in (roof.rear_tier_id, roof.front_tier_id):
                cx_abs = roof.tab_center_x_abs
                for side_tag, sgn in [("L", -1.0), ("R", +1.0)]:
                    cx = sgn * cx_abs
                    wall_slots.append({
                        "id": f"slot_{roof.code}_{side_tag}_on_T{t.id}",
                        "p0_mm": [round(cx - 0.5 * SLOT_LEN, 3), round(roof.z_height, 3)],
                        "p1_mm": [round(cx + 0.5 * SLOT_LEN, 3), round(roof.z_height, 3)],
                        "length_mm": SLOT_LEN,
                        "width_mm": SLOT_W,
                        "kind": "tab_lock",
                    })
        # Horizontal 3-4-5 drive ramp slots on T3 & T4 at Z = DRIVE_H (24.0 mm)
        for rmp in RAMPS:
            if t.id == rmp.driven_tier_id:
                wall_slots.append({
                    "id": f"slot_{rmp.code}_on_T{t.id}",
                    "p0_mm": [round(rmp.x_center - 0.5 * SLOT_LEN, 3), round(DRIVE_H, 3)],
                    "p1_mm": [round(rmp.x_center + 0.5 * SLOT_LEN, 3), round(DRIVE_H, 3)],
                    "length_mm": SLOT_LEN,
                    "width_mm": SLOT_W,
                    "kind": "tab_lock",
                })

        sx0, sy0 = t.sheet_origin_mm
        bbox = [round(sx0, 2), round(sy0, 2), round(sx0 + t.width, 2), round(sy0 + t.height + TAB_DEPTH, 2)]
        parts.append({
            "id": t.code,
            "name": t.name,
            "sheet_num": t.sheet_num,
            "sheet_size_mm": [A4_W, A4_H],
            "sheet_bbox_mm": bbox,
            "outer_polygon_mm": outer,
            "interior_holes_mm": holes,
            "fold_lines": [],  # ZERO vertical fold creases slicing through any Temple facade!
            "tabs": tabs,
            "slots": wall_slots,
            "is_base_sheet": False,
        })

    # 4. Six Rectangular Coffered Terrace Roofs & Four Carved Stone Drive Ramps (Sheet 5)
    roof_items, ramp_items = get_sheet5_layout()
    for item in roof_items:
        roof: RoofSpec = item["roof"]
        side_tag = item["side"]
        w, h = item["w_mm"], item["h_mm"]
        t_r = tiers_by_id[roof.rear_tier_id]
        t_f = tiers_by_id[roof.front_tier_id]
        cx = 0.5 * w
        parts.append({
            "id": f"roof_{item['id']}",
            "name": f"{roof.label} ({side_tag})",
            "sheet_num": 5,
            "sheet_size_mm": [A4_W, A4_H],
            "sheet_bbox_mm": [round(v, 2) for v in item["bbox_mm"]],
            "outer_polygon_mm": [[0.0, 0.0], [round(w, 3), 0.0], [round(w, 3), round(h, 3)], [0.0, round(h, 3)]],
            "interior_holes_mm": [],
            "fold_lines": [],
            "tabs": [
                {
                    "id": f"tab_{item['id']}_rear",
                    "edge_p0_mm": [round(cx - 0.5 * TAB_NECK_W, 3), 0.0],
                    "edge_p1_mm": [round(cx + 0.5 * TAB_NECK_W, 3), 0.0],
                    "neck_width_mm": TAB_NECK_W,
                    "wing_width_mm": TAB_WING_W,
                    "depth_mm": TAB_DEPTH,
                    "target_part_id": t_r.code,
                    "target_slot_id": f"slot_{roof.code}_{side_tag}_on_T{t_r.id}",
                },
                {
                    "id": f"tab_{item['id']}_front",
                    "edge_p0_mm": [round(cx - 0.5 * TAB_NECK_W, 3), round(h, 3)],
                    "edge_p1_mm": [round(cx + 0.5 * TAB_NECK_W, 3), round(h, 3)],
                    "neck_width_mm": TAB_NECK_W,
                    "wing_width_mm": TAB_WING_W,
                    "depth_mm": TAB_DEPTH,
                    "target_part_id": t_f.code,
                    "target_slot_id": f"slot_{roof.code}_{side_tag}_on_T{t_f.id}",
                },
            ],
            "slots": [],
            "is_base_sheet": False,
        })

    for item in ramp_items:
        rmp: RampDriveSpec = item["ramp"]
        w, h = item["w_mm"], item["h_mm"]
        t_drv = tiers_by_id[rmp.driven_tier_id]
        cx = 0.5 * w
        parts.append({
            "id": f"ramp_{item['id']}",
            "name": rmp.label,
            "sheet_num": 5,
            "sheet_size_mm": [A4_W, A4_H],
            "sheet_bbox_mm": [round(v, 2) for v in item["bbox_mm"]],
            "outer_polygon_mm": [[0.0, 0.0], [round(w, 3), 0.0], [round(w, 3), round(h, 3)], [0.0, round(h, 3)]],
            "interior_holes_mm": [],
            "fold_lines": [],
            "tabs": [
                {
                    "id": f"tab_{item['id']}_wall",
                    "edge_p0_mm": [round(cx - 0.5 * TAB_NECK_W, 3), 0.0],
                    "edge_p1_mm": [round(cx + 0.5 * TAB_NECK_W, 3), 0.0],
                    "neck_width_mm": TAB_NECK_W,
                    "wing_width_mm": TAB_WING_W,
                    "depth_mm": TAB_DEPTH,
                    "target_part_id": t_drv.code,
                    "target_slot_id": f"slot_{rmp.code}_on_T{t_drv.id}",
                },
                {
                    "id": f"tab_{item['id']}_base",
                    "edge_p0_mm": [round(cx - 0.5 * TAB_NECK_W, 3), round(h, 3)],
                    "edge_p1_mm": [round(cx + 0.5 * TAB_NECK_W, 3), round(h, 3)],
                    "neck_width_mm": TAB_NECK_W,
                    "wing_width_mm": TAB_WING_W,
                    "depth_mm": TAB_DEPTH,
                    "target_part_id": "sheet1_base_spread",
                    "target_slot_id": f"slot_base_{rmp.code}",
                },
            ],
            "slots": [],
            "is_base_sheet": False,
        })

    manifest = {
        "schema_version": "1.0",
        "design_name": "The Third Temple \u2014 Upright Orthogonal 180\u00b0 Glue-Free Pop-Up Card (Psalm 122:1 NRSVue)",
        "scripture": {"reference": PSALM_REF, "text": PSALM_FULL},
        "assembly_mode": "tab_and_slot_only",
        "glue_joints": [],
        "envelope": {
            "folded_r_max_mm": HALF_H,        # 148.5 mm from spine
            "folded_y_min_mm": -HALF_W,       # backward-compat alias
            "folded_y_max_mm": HALF_W,
            "folded_lat_min_mm": -HALF_W,     # X in [-105.0, +105.0] mm
            "folded_lat_max_mm": HALF_W,
            "lateral_axis_name": "X",
            "paper_thickness_mm": PAPER_THICK,
            "min_margin_mm": 5.0,
        },
        "kinematics": {
            "mechanism_type": "orthogonal_parallelogram_345",
            "drive_a_mm": DRIVE_A,
            "drive_b_mm": DRIVE_B,
            "drive_h_mm": DRIVE_H,
            "drive_l_mm": DRIVE_L,
            "back_tier_y_mm": [t.y_pos for t in TIERS if t.page == "back"],
            "front_tier_y_mm": [t.y_pos for t in TIERS if t.page == "front"],
            "back_drive_x_ranges_mm": [[r.x_center - 0.5 * r.width_x, r.x_center + 0.5 * r.width_x] for r in RAMPS if r.page == "back"],
            "front_drive_x_ranges_mm": [[r.x_center - 0.5 * r.width_x, r.x_center + 0.5 * r.width_x] for r in RAMPS if r.page == "front"],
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
    print(f"Exported realizability manifest: {os.path.join(ROOT_DIR, 'design_manifest.json')}")
    print("Analytical folded extents:", json.dumps(m["analytical_folded_extents_mm"], indent=2))
    for t in TIERS:
        print(f"  {t.code:18s}: page={t.page:5s}, y={t.y_pos:+5.1f}mm, W={t.width:5.1f}mm, H={t.height:4.1f}mm | folded r={abs(t.y_pos)+t.height:5.1f}mm (<=148.5)")
