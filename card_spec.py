"""Single source of truth for the TRUE 180-Degree Freestanding 360°-Viewable
Third Temple A4 Pop-Up Card (Psalm 122:1, NRSVue).

TRUE 180° POP-UP ENGINEERING (Zero Backboard, Zero Kickstand!):
- Outer Base Card: ISO 216 A4 Landscape (297.0 mm wide x 210.0 mm deep)
  opening completely flat like a book to theta = 180 deg around the central
  spine along X = 0 (East-West Processional Axis of Ezekiel's Temple!):
    * Left Page  (North Courtyard): X in [-148.5,    0.0] mm, Y in [-105.0, +105.0] mm
    * Right Page (South Courtyard): X in [   0.0, +148.5] mm, Y in [-105.0, +105.0] mm
- Folded Envelope (theta = 0 deg, closed flat):
    148.5 mm (r from spine) x 210.0 mm (Y in [-105.0, +105.0] mm)

MECHANISM — Symmetric Twin-Parallelogram Volumetric Architecture + W-Fold Facades:
  For each freestanding 3D architectural volume of width W (x in [-W/2, +W/2]),
  roof height H_roof, and crest height H_total:
    * Left Wall  hinges on Left Page  at r = W/2, always stays strictly vertical (+Z).
    * Right Wall hinges on Right Page at r = W/2, always stays strictly vertical (+Z).
    * Center Spine Pillar/Rib hinges on the central spine (x = 0, z = 0..H_roof).
    * Flat Roof Deck (z = H_roof) has a central valley crease at x = 0 connecting
      Left Wall top -> Spine Pillar top -> Right Wall top.
      -> Left half  (O - A - B - M) is an exact 4-bar parallelogram (W/2 x H_roof).
      -> Right half (O - C - D - M) is a mirror exact 4-bar parallelogram (W/2 x H_roof).
      -> Together they lock the entire 3D volume rigidly upright at theta = 180 deg
         and collapse 100% flat onto the closed pages at theta = 0 deg!
    * Front & Back Facades connect the vertical edges of the Left & Right Walls:
      - 2-panel center-V fold (excursion W/2 in Y) for compact boxes (Sanctuary, Altar).
      - 4-panel W-accordion fold (excursion W/4 in Y) for wide monumental facades
        (Grand Porch, Monumental East Gate, Processional Steps), ensuring ZERO
        inter-volume collision at every angle theta in [0 deg, 180 deg]!
"""

import math
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

# ---------------------------------------------------------------------------
# Scripture Citation (Exact NRSVue)
# ---------------------------------------------------------------------------
SCRIPTURE_LINE_1 = "I was glad when they said to me,"
SCRIPTURE_LINE_2_PRE = "“Let us go to the house of the "
SCRIPTURE_LORD = "LORD"
SCRIPTURE_LINE_2_POST = "!”"
SCRIPTURE_FULL = "I was glad when they said to me, “Let us go to the house of the LORD!”"
SCRIPTURE_REF = "— Psalm 122:1 (NRSVue)"
CARD_TITLE = "THE THIRD TEMPLE"
CARD_SUBTITLE = "Ezekiel’s Vision of the House of the LORD"

# ---------------------------------------------------------------------------
# Outer Envelope & Book-Spread Constants (ISO 216 A4 Landscape, mm)
# ---------------------------------------------------------------------------
SPREAD_WIDTH_MM = 297.0           # Open 180 deg: X in [-148.5, +148.5] mm
SPREAD_DEPTH_MM = 210.0           # Open 180 deg: Y in [-105.0, +105.0] mm
FOLDED_R_MAX_MM = 148.5           # Half of 297 mm (distance from spine when closed)
FOLDED_HALF_Y_MM = 105.0          # Half of 210 mm (Y in [-105.0, +105.0])

PAPER_THICKNESS_MM = 0.35         # ~270-300 gsm cardstock
GLUE_TAB_MM = 7.0                 # Precision cardstock glue flap
ENVELOPE_MARGIN_MM = 6.0          # Minimum guaranteed clearance inside folded A4


@dataclass
class FacadeSpec:
    """A vertical cross-wall spanning X in [-W/2, +W/2] at coordinate y_pos."""
    code: str
    name: str
    y_pos: float                  # mm along East-West axis (+Y = East/Front, -Y = West/Back)
    width: float                  # mm (= parent volume width W)
    height: float                 # mm total crest height
    n_panels: int                 # 2 (center V-fold, excursion W/2) or 4 (W-fold, excursion W/4)
    fold_dir_y: int               # -1 folds toward -Y, +1 folds toward +Y
    art_file: str                 # raw artwork file in assets/raw/
    cut_interior_holes: bool = False
    min_hole_area_frac: float = 0.008
    facing_sign: int = +1         # +1 faces East (+Y), -1 faces West (-Y)

    @property
    def panel_width_mm(self) -> float:
        return self.width / self.n_panels

    @property
    def folded_y_range_mm(self) -> Tuple[float, float]:
        exc = self.panel_width_mm * self.fold_dir_y
        return (min(self.y_pos, self.y_pos + exc), max(self.y_pos, self.y_pos + exc))


@dataclass
class RoofStripSpec:
    """A horizontal twin-parallelogram roof deck strip at z = h_roof spanning X in [-W/2, +W/2]."""
    code: str
    y_min: float
    y_max: float
    color_rgba: Tuple[float, float, float, float] = (0.89, 0.82, 0.67, 1.0)


@dataclass
class VolumeSpec:
    """A freestanding 180-degree twin-parallelogram 3D architectural building volume."""
    id: int
    code: str
    name: str
    short_label: str
    width: float                  # W: Left wall at -W/2, Right wall at +W/2 (mm)
    y_min: float                  # West-most Y of Left/Right side walls (mm)
    y_max: float                  # East-most Y of Left/Right side walls (mm)
    h_roof: float                 # Twin-parallelogram roof & spine-pillar height (mm)
    h_side_wall: float            # Height of Left & Right architectural side walls (mm)
    h_crest: float                # Max crest height of any facade in this volume (mm)
    spine_y_min: float            # Spine vertical pillar Y extent (hidden inside solid mass or rear)
    spine_y_max: float
    side_wall_art: str            # Texture for Left & Right side walls
    roof_strips: List[RoofStripSpec] = field(default_factory=list)
    facades: List[FacadeSpec] = field(default_factory=list)

    @property
    def half_w(self) -> float:
        return self.width / 2.0

    @property
    def side_length(self) -> float:
        return self.y_max - self.y_min

    @property
    def folded_r_max_mm(self) -> float:
        """Exact maximum distance from spine when book closes flat at theta = 0 deg."""
        return self.half_w + max(self.h_side_wall, self.h_crest, self.h_roof)

    @property
    def folded_y_bounds_mm(self) -> Tuple[float, float]:
        ymin = min(self.y_min, self.spine_y_min)
        ymax = max(self.y_max, self.spine_y_max)
        for fac in self.facades:
            fy0, fy1 = fac.folded_y_range_mm
            ymin = min(ymin, fy0)
            ymax = max(ymax, fy1)
        return (ymin, ymax)


# ---------------------------------------------------------------------------
# FIVE FREESTANDING 3D VOLUMETRIC STRUCTURES OF EZEKIEL'S THIRD TEMPLE
# Arrayed along the East-West Processional Axis (Y in [-92, +96] mm)
# Right over the central spine (X = 0) of the flat 180° A4 Spread!
# ---------------------------------------------------------------------------
VOLUMES: List[VolumeSpec] = [
    # 1. INNER SANCTUARY TOWER (Heikhal & Holy of Holies) — Tall Monumental 3D House!
    VolumeSpec(
        id=1,
        code="vol1_sanctuary",
        name="Volume 1: Inner Sanctuary Tower (Heikhal & Holy of Holies)",
        short_label="V1: Sanctuary Tower",
        width=64.0,               # X in [-32, +32] mm
        y_min=-84.0,
        y_max=-40.0,              # Depth = 44.0 mm
        h_roof=76.0,
        h_side_wall=78.0,
        h_crest=92.0,             # Folded r_max = 32 + 92 = 124.0 mm (24.5 mm margin!)
        spine_y_min=-76.0,
        spine_y_max=-48.0,        # Hidden 100% inside the enclosed Sanctuary volume!
        side_wall_art="sanctuary_side",
        roof_strips=[
            RoofStripSpec("roof_v1_main", -82.0, -42.0, (0.90, 0.82, 0.65, 1.0)),
        ],
        facades=[
            # East Front Facade (Cedar & gold doors facing the courtyard; folds INWARD to -72 mm)
            FacadeSpec("v1_east_front", "Sanctuary East Front (Cedar Doors)", -40.0, 64.0, 92.0, 2, -1, "art_layer1_sanctuary.png", False, facing_sign=+1),
            # West Rear Facade (Holy of Holies rear stone elevation; folds INWARD to -52 mm)
            FacadeSpec("v1_west_rear", "Sanctuary West Rear (Holy of Holies)", -84.0, 64.0, 84.0, 2, +1, "art_layer1_sanctuary.png", False, facing_sign=-1),
        ],
    ),
    # 2. GRAND PORCH (Ulam), TWIN GOLDEN PILLARS (Jachin & Boaz) & INNER COLONNADE
    VolumeSpec(
        id=2,
        code="vol2_porch",
        name="Volume 2: Grand Porch (Ulam), Twin Pillars & Inner Colonnade",
        short_label="V2: Grand Porch",
        width=104.0,              # X in [-52, +52] mm
        y_min=-34.0,
        y_max=-6.0,               # Depth = 28.0 mm (6 mm clear reveal in front of Sanctuary!)
        h_roof=44.0,
        h_side_wall=44.0,
        h_crest=64.0,             # Folded r_max = 52 + 64 = 116.0 mm (32.5 mm margin!)
        spine_y_min=-34.0,
        spine_y_max=-26.0,        # Slim rear spine rib right by Sanctuary door seam -> Portal stays OPEN!
        side_wall_art="colonnade_tall",
        roof_strips=[
            RoofStripSpec("roof_v2_rear", -34.0, -20.0, (0.88, 0.81, 0.66, 1.0)),
        ],
        facades=[
            # East Front Porch Facade: 4-panel W-fold (excursion = 26 mm -> -6 - 26 = -32 mm, 8 mm clear of V1!)
            FacadeSpec("v2_porch_front", "Grand Porch & Twin Pillars (Open Portal)", -6.0, 104.0, 64.0, 4, -1, "art_layer2_porch.png", True, 0.008, facing_sign=+1),
        ],
    ),
    # 3. GREAT HORNED ALTAR OF BURNT OFFERING (Mizbeach) — 4-Sided 3D Stepped Altar Cube!
    VolumeSpec(
        id=3,
        code="vol3_altar",
        name="Volume 3: Great Horned Altar of Burnt Offering (Mizbeach)",
        short_label="V3: Horned Altar",
        width=36.0,               # X in [-18, +18] mm
        y_min=4.0,
        y_max=32.0,               # Depth = 28.0 mm (10 mm clear inner courtyard from Porch!)
        h_roof=24.0,
        h_side_wall=28.0,
        h_crest=40.0,             # Folded r_max = 18 + 40 = 58.0 mm (90.5 mm margin!)
        spine_y_min=10.0,
        spine_y_max=26.0,         # Hidden 100% inside the enclosed Altar cube!
        side_wall_art="altar_side",
        roof_strips=[
            RoofStripSpec("roof_v3_hearth", 6.0, 30.0, (0.85, 0.76, 0.59, 1.0)),
        ],
        facades=[
            # East Front Altar face (folds INWARD to 32 - 18 = +14 mm)
            FacadeSpec("v3_altar_east", "Horned Altar East Face", 32.0, 36.0, 40.0, 2, -1, "art_layer3_altar.png", False, facing_sign=+1),
            # West Rear Altar face (folds INWARD to 4 + 18 = +22 mm)
            FacadeSpec("v3_altar_west", "Horned Altar West Face", 4.0, 36.0, 34.0, 2, +1, "art_layer3_altar.png", False, facing_sign=-1),
        ],
    ),
    # 4. MONUMENTAL EAST GATE (Sha'ar HaMizrah) & ENCLOSING OUTER COURTYARD COLONNADE PRECINCT
    VolumeSpec(
        id=4,
        code="vol4_precinct_gate",
        name="Volume 4: Monumental East Gate & Enclosing Outer Courtyard Colonnades",
        short_label="V4: East Gate & Walls",
        width=128.0,              # X in [-64, +64] mm (strictly outside V1..V3!)
        y_min=-92.0,
        y_max=72.0,               # 164 mm long Left & Right enclosing colonnade ramparts!
        h_roof=24.0,
        h_side_wall=24.0,
        h_crest=53.0,             # Folded r_max = 64 + 53 = 117.0 mm (31.5 mm margin!)
        spine_y_min=-92.0,
        spine_y_max=-85.0,        # Hidden West Rear parapet brace behind Sanctuary -> Front Gate 100% OPEN!
        side_wall_art="colonnade_long",
        roof_strips=[
            # West Rear Cloister Parapet Deck (drives both 164mm colonnade walls rigidly without touching Y < -92!)
            RoofStripSpec("roof_v4_west_cloister", -92.0, -85.0, (0.87, 0.80, 0.65, 1.0)),
        ],
        facades=[
            # Monumental East Gate: 4-panel W-fold (excursion = 32 mm -> 72 - 32 = +40 mm, 8 mm clear of Altar!)
            FacadeSpec("v4_east_gate", "Monumental East Gate (Open Archway)", 72.0, 128.0, 53.0, 4, -1, "art_layer4_east_gate.png", True, 0.015, facing_sign=+1),
        ],
    ),
    # 5. FOREGROUND CEREMONIAL PROCESSIONAL STEPS & GILDED BRAZIER BALUSTRADE
    VolumeSpec(
        id=5,
        code="vol5_steps",
        name="Volume 5: Ceremonial Processional Steps & Pilgrim Balustrade",
        short_label="V5: Processional Steps",
        width=80.0,               # X in [-40, +40] mm
        y_min=78.0,
        y_max=96.0,               # Depth = 18.0 mm (6 mm clear in front of East Gate!)
        h_roof=11.0,
        h_side_wall=14.0,
        h_crest=21.0,             # Folded r_max = 40 + 21 = 61.0 mm (87.5 mm margin!)
        spine_y_min=80.0,
        spine_y_max=92.0,         # Hidden underneath the raised Ceremonial Entrance Step Terrace!
        side_wall_art="steps_side",
        roof_strips=[
            RoofStripSpec("roof_v5_terrace", 78.0, 94.0, (0.91, 0.85, 0.72, 1.0)),
        ],
        facades=[
            # East Entrance Steps: 4-panel W-fold (excursion = 20 mm -> 96 - 20 = +76 mm, 4 mm clear of East Gate!)
            FacadeSpec("v5_steps_front", "Processional Steps & Balustrade", 96.0, 80.0, 21.0, 4, -1, "art_layer5_steps.png", False, facing_sign=+1),
        ],
    ),
]


def verify_analytical_bounds() -> dict:
    """Analytically verify every volume's folded bounds AND pairwise non-collision."""
    report = {
        "architecture": "True 180-deg Freestanding Twin-Parallelogram + W-Fold 3D Sculpture",
        "open_spread_mm": [SPREAD_WIDTH_MM, SPREAD_DEPTH_MM],
        "folded_envelope_mm": {"r_max": FOLDED_R_MAX_MM, "y_range": [-FOLDED_HALF_Y_MM, FOLDED_HALF_Y_MM]},
        "all_pass": True,
        "max_r_mm": 0.0,
        "max_abs_y_mm": 0.0,
        "volumes": [],
    }
    for v in VOLUMES:
        rmax = v.folded_r_max_mm
        y0, y1 = v.folded_y_bounds_mm
        abs_y = max(abs(y0), abs(y1))
        r_margin = FOLDED_R_MAX_MM - rmax
        y_margin = FOLDED_HALF_Y_MM - abs_y
        ok = (rmax <= FOLDED_R_MAX_MM - ENVELOPE_MARGIN_MM) and (abs_y <= FOLDED_HALF_Y_MM - ENVELOPE_MARGIN_MM)
        report["all_pass"] = report["all_pass"] and ok
        report["max_r_mm"] = max(report["max_r_mm"], rmax)
        report["max_abs_y_mm"] = max(report["max_abs_y_mm"], abs_y)
        report["volumes"].append({
            "code": v.code,
            "width_mm": v.width,
            "y_span_mm": [v.y_min, v.y_max],
            "h_roof_mm": v.h_roof,
            "h_crest_mm": v.h_crest,
            "folded_r_max_mm": round(rmax, 2),
            "r_margin_mm": round(r_margin, 2),
            "folded_y_bounds_mm": [round(y0, 2), round(y1, 2)],
            "y_margin_mm": round(y_margin, 2),
            "pass": ok,
        })

    # Verify non-overlapping Y folded zones between consecutive inner volumes
    # V4 West deck [-92,-85] < V1 [-84,-40] < V2 [-34,-6] < V3 [+4,+32] < V4 East Gate [+40,+72] < V5 [+76,+96]
    v1, v2, v3, v4, v5 = VOLUMES
    gaps = {
        "v4_west_to_v1": v1.folded_y_bounds_mm[0] - v4.roof_strips[0].y_max,       # -84 - (-85) = +1.0 mm
        "v1_to_v2": v2.folded_y_bounds_mm[0] - v1.folded_y_bounds_mm[1],           # -34 - (-40) = +6.0 mm
        "v2_to_v3": v3.folded_y_bounds_mm[0] - v2.folded_y_bounds_mm[1],           # +4  - (-6)  = +10.0 mm
        "v3_to_v4_gate": v4.facades[0].folded_y_range_mm[0] - v3.folded_y_bounds_mm[1],  # +40 - 32 = +8.0 mm
        "v4_gate_to_v5": v5.facades[0].folded_y_range_mm[0] - v4.facades[0].y_pos,       # +76 - 72 = +4.0 mm
    }
    report["inter_volume_folded_gaps_mm"] = gaps
    for k, g in gaps.items():
        if g <= 0:
            report["all_pass"] = False
            raise AssertionError(f"Folded collision detected at {k}: gap={g} mm")
    return report


if __name__ == "__main__":
    import json
    rep = verify_analytical_bounds()
    print(json.dumps(rep, indent=2))
    assert rep["all_pass"], "Analytical bounds check failed!"
    print("ALL TRUE 180-DEGREE FREESTANDING VOLUMETRIC BOUNDS & CLEARANCES PASSED!")
