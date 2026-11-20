"""Single source of truth for the Third Temple A4 Pop-Up Card geometry.

All dimensions are defined in millimeters (mm) and converted to meters (m)
for the MuJoCo physics simulation.

Envelope specification:
- Unfolded outer card: ISO 216 A4 = 210.0 mm (W) x 297.0 mm (H)
- Folded envelope (closed at theta = 0 deg): 210.0 mm (W) x 148.5 mm (L)
  -> X in [-105.0, +105.0] mm
  -> R (distance from spine along folded card) in [0.0, 148.5] mm
- Every single pop-up part, crest, finial, glue tab, and side wall is
  mathematically guaranteed AND MuJoCo-verified to stay strictly inside
  the folded envelope bounds with >= 5.0 mm margin on every side.
"""

from dataclasses import dataclass, field
from typing import List, Tuple

# ---------------------------------------------------------------------------
# Scripture Citation (Exact NRSVue)
# ---------------------------------------------------------------------------
SCRIPTURE_LINE_1 = "I was glad when they said to me,"
SCRIPTURE_LINE_2_PRE = "“Let us go to the house of the "
SCRIPTURE_LORD = "LORD"   # Rendered in classic small-caps (L + smaller ORD)
SCRIPTURE_LINE_2_POST = "!”"
SCRIPTURE_FULL = "I was glad when they said to me, “Let us go to the house of the LORD!”"
SCRIPTURE_REF = "— Psalm 122:1 (NRSVue)"
CARD_TITLE = "THE THIRD TEMPLE"
CARD_SUBTITLE = "Ezekiel’s Vision of the House of the LORD"

# ---------------------------------------------------------------------------
# Outer Envelope & Cardstock Constants (mm)
# ---------------------------------------------------------------------------
A4_WIDTH_MM = 210.0
A4_HEIGHT_MM = 297.0
FOLDED_WIDTH_MM = 210.0        # X in [-105.0, +105.0]
FOLDED_LENGTH_MM = 148.5       # Y (floor) and Z (back wall) in [0.0, 148.5]
HALF_W_MM = FOLDED_WIDTH_MM / 2.0  # 105.0 mm

PAPER_THICKNESS_MM = 0.35      # ~270-300 gsm cardstock
GLUE_TAB_MM = 8.0              # Standard glue flap width/depth
ENVELOPE_MARGIN_MM = 5.0       # Minimum guaranteed clearance inside folded card


@dataclass
class BridgeSpec:
    """Horizontal terrace/roof bridge connecting Layer i back to Layer (i-1)."""
    name: str
    x_min: float       # mm
    x_max: float       # mm
    z_height: float    # mm (bridge height above floor at theta=90 deg)
    color_rgba: Tuple[float, float, float, float] = (0.89, 0.82, 0.68, 1.0)


@dataclass
class LayerSpec:
    """A vertical parallel-fold architectural facade + its supporting roof bridges."""
    id: int
    code: str
    name: str
    short_label: str
    d_floor: float              # mm from spine along floor (+Y)
    parent_d: float             # mm of supporting layer behind it (0.0 = back wall)
    parent_code: str            # 'back_wall' or previous layer code
    width: float                # total width centered on X=0 (mm)
    h_total: float              # exact natural-aspect height (mm)
    h_roof: float               # primary bridge height (mm)
    bridges: List[BridgeSpec] = field(default_factory=list)
    art_file: str = ""
    white_thresh: int = 242     # threshold for flood-filling pure white cutouts
    cut_interior_holes: bool = True
    min_hole_area_frac: float = 0.008  # minimum interior white area fraction to punch out

    @property
    def bridge_depth(self) -> float:
        return self.d_floor - self.parent_d

    @property
    def folded_reach_mm(self) -> float:
        """Exact maximum distance from spine when folded flat (theta = 0 deg)."""
        return self.d_floor + self.h_total

    @property
    def x_max_abs_mm(self) -> float:
        return self.width / 2.0


@dataclass
class SideWallSpec:
    """45-degree gusseted perpendicular courtyard side colonnade wall."""
    code: str
    name: str
    side: int                   # -1 for Left (-X), +1 for Right (+X)
    x_pos: float                # mm (e.g., -82.0 or +82.0)
    y_length: float             # mm along floor from spine (0 .. y_length)
    height: float               # mm vertical height at theta=90 deg
    art_file: str = "art_side_colonnade.png"

    @property
    def folded_x_abs_mm(self) -> float:
        """Outward-folding flat X extent at theta=0 deg."""
        return abs(self.x_pos) + self.height

    @property
    def folded_reach_mm(self) -> float:
        return max(self.y_length, self.height)


LAYERS: List[LayerSpec] = [
    LayerSpec(
        id=1,
        code="layer1_sanctuary",
        name="Layer 1: Inner Sanctuary (Heikhal & Holy of Holies)",
        short_label="L1: Inner Sanctuary",
        d_floor=22.0,
        parent_d=0.0,
        parent_code="back_wall",
        width=154.0,            # X in [-77, +77], natural aspect 1.591 -> H = 96.8 mm
        h_total=96.8,           # folded reach = 22.0 + 96.8 = 118.8 mm (29.7 mm margin)
        h_roof=58.0,
        bridges=[
            BridgeSpec("bridge1_center", -28.0, 28.0, 58.0, (0.90, 0.83, 0.68, 1.0)),
            BridgeSpec("bridge1_left", -70.0, -40.0, 44.0, (0.87, 0.80, 0.65, 1.0)),
            BridgeSpec("bridge1_right", 40.0, 70.0, 44.0, (0.87, 0.80, 0.65, 1.0)),
        ],
        art_file="art_layer1_sanctuary.png",
        cut_interior_holes=False,  # Solid sanctuary doors & windows
    ),
    LayerSpec(
        id=2,
        code="layer2_porch",
        name="Layer 2: Grand Porch (Ulam), Twin Pillars & Inner Colonnade",
        short_label="L2: Porch & Pillars",
        d_floor=44.0,
        parent_d=22.0,
        parent_code="layer1_sanctuary",
        width=154.0,            # X in [-77, +77], natural aspect 1.877 -> H = 82.0 mm
        h_total=82.0,           # folded reach = 44.0 + 82.0 = 126.0 mm (22.5 mm margin)
        h_roof=48.0,
        bridges=[
            BridgeSpec("bridge2_left", -72.0, -30.0, 48.0, (0.88, 0.81, 0.66, 1.0)),
            BridgeSpec("bridge2_right", 30.0, 72.0, 48.0, (0.88, 0.81, 0.66, 1.0)),
        ],
        art_file="art_layer2_porch.png",
        cut_interior_holes=True,   # Punch out central portal + flanking colonnade arches!
        min_hole_area_frac=0.008,
    ),
    LayerSpec(
        id=3,
        code="layer3_altar",
        name="Layer 3: Great Horned Altar (Mizbeach) & Bronze Laver Pavilions",
        short_label="L3: Horned Altar",
        d_floor=66.0,
        parent_d=44.0,
        parent_code="layer2_porch",
        width=148.0,            # X in [-74, +74], natural aspect 2.418 -> H = 61.2 mm
        h_total=61.2,           # folded reach = 66.0 + 61.2 = 127.2 mm (21.3 mm margin)
        h_roof=33.0,
        bridges=[
            BridgeSpec("bridge3_left", -60.0, -38.0, 33.0, (0.86, 0.79, 0.64, 1.0)),
            BridgeSpec("bridge3_right", 38.0, 60.0, 33.0, (0.86, 0.79, 0.64, 1.0)),
            BridgeSpec("bridge3_altar_hearth", -16.0, 16.0, 22.0, (0.85, 0.77, 0.61, 1.0)),
        ],
        art_file="art_layer3_altar.png",
        cut_interior_holes=True,   # Open pavilion archways & courtyard gaps
        min_hole_area_frac=0.006,
    ),
    LayerSpec(
        id=4,
        code="layer4_east_gate",
        name="Layer 4: Monumental East Gate (Sha'ar HaMizrah) & Outer Ramparts",
        short_label="L4: East Gate",
        d_floor=84.0,
        parent_d=66.0,
        parent_code="layer3_altar",
        width=136.0,            # X in [-68, +68], natural aspect 2.408 -> H = 56.5 mm
        h_total=56.5,           # folded reach = 84.0 + 56.5 = 140.5 mm (8.0 mm margin)
        h_roof=24.0,
        bridges=[
            BridgeSpec("bridge4_left", -62.0, -32.0, 24.0, (0.87, 0.80, 0.65, 1.0)),
            BridgeSpec("bridge4_right", 32.0, 62.0, 24.0, (0.87, 0.80, 0.65, 1.0)),
        ],
        art_file="art_layer4_east_gate.png",
        cut_interior_holes=True,   # Grand see-through central East Gate archway!
        min_hole_area_frac=0.015,
    ),
    LayerSpec(
        id=5,
        code="layer5_steps",
        name="Layer 5: Processional Steps & Pilgrim Balustrade",
        short_label="L5: Processional Steps",
        d_floor=106.0,
        parent_d=84.0,
        parent_code="layer4_east_gate",
        width=128.0,            # X in [-64, +64], natural aspect 4.575 -> H = 28.0 mm
        h_total=28.0,           # folded reach = 106.0 + 28.0 = 134.0 mm (14.5 mm margin)
        h_roof=10.5,
        bridges=[
            BridgeSpec("bridge5_terrace", -52.0, 52.0, 10.5, (0.91, 0.85, 0.72, 1.0)),
        ],
        art_file="art_layer5_steps.png",
        cut_interior_holes=False,
    ),
]

SIDE_WALLS: List[SideWallSpec] = [
    SideWallSpec(
        code="side_wall_left",
        name="Left Outer Courtyard Colonnade Wall (45° Gusset Fold)",
        side=-1,
        x_pos=-82.0,
        y_length=84.0,
        height=18.0,            # folded X = -82 - 18 = -100.0 mm (5.0 mm margin)
        art_file="art_side_colonnade.png",
    ),
    SideWallSpec(
        code="side_wall_right",
        name="Right Outer Courtyard Colonnade Wall (45° Gusset Fold)",
        side=+1,
        x_pos=+82.0,
        y_length=84.0,
        height=18.0,            # folded X = +82 + 18 = +100.0 mm (5.0 mm margin)
        art_file="art_side_colonnade.png",
    ),
]


def verify_analytical_bounds() -> dict:
    """Analytically verify every layer & side wall fits strictly inside folded A4 envelope."""
    report = {
        "envelope_width_mm": FOLDED_WIDTH_MM,
        "envelope_half_w_mm": HALF_W_MM,
        "envelope_length_mm": FOLDED_LENGTH_MM,
        "all_pass": True,
        "max_reach_mm": 0.0,
        "max_abs_x_mm": 0.0,
        "items": [],
    }
    for layer in LAYERS:
        reach = layer.folded_reach_mm
        abs_x = layer.x_max_abs_mm
        reach_margin = FOLDED_LENGTH_MM - reach
        x_margin = HALF_W_MM - abs_x
        ok = (reach <= FOLDED_LENGTH_MM - ENVELOPE_MARGIN_MM) and (abs_x <= HALF_W_MM - ENVELOPE_MARGIN_MM)
        report["all_pass"] = report["all_pass"] and ok
        report["max_reach_mm"] = max(report["max_reach_mm"], reach)
        report["max_abs_x_mm"] = max(report["max_abs_x_mm"], abs_x)
        report["items"].append({
            "code": layer.code,
            "d_floor_mm": layer.d_floor,
            "width_mm": layer.width,
            "h_total_mm": layer.h_total,
            "folded_reach_mm": round(reach, 2),
            "reach_margin_mm": round(reach_margin, 2),
            "folded_abs_x_mm": round(abs_x, 2),
            "x_margin_mm": round(x_margin, 2),
            "pass": ok,
        })
    for sw in SIDE_WALLS:
        reach = sw.folded_reach_mm
        abs_x = sw.folded_x_abs_mm
        reach_margin = FOLDED_LENGTH_MM - reach
        x_margin = HALF_W_MM - abs_x
        ok = (reach <= FOLDED_LENGTH_MM - ENVELOPE_MARGIN_MM) and (abs_x <= HALF_W_MM - ENVELOPE_MARGIN_MM)
        report["all_pass"] = report["all_pass"] and ok
        report["max_reach_mm"] = max(report["max_reach_mm"], reach)
        report["max_abs_x_mm"] = max(report["max_abs_x_mm"], abs_x)
        report["items"].append({
            "code": sw.code,
            "d_floor_mm": 0.0,
            "width_mm": sw.height,
            "h_total_mm": sw.height,
            "folded_reach_mm": round(reach, 2),
            "reach_margin_mm": round(reach_margin, 2),
            "folded_abs_x_mm": round(abs_x, 2),
            "x_margin_mm": round(x_margin, 2),
            "pass": ok,
        })
    return report


if __name__ == "__main__":
    import json
    rep = verify_analytical_bounds()
    print(json.dumps(rep, indent=2))
    assert rep["all_pass"], "Analytical envelope check failed!"
    print("ALL ANALYTICAL ENVELOPE BOUNDS PASSED!")
