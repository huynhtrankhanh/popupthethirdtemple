"""Single source of truth for the Third Temple 180-Degree A4 Pop-Up Card geometry.

All dimensions are defined in millimeters (mm) and converted to meters (m)
for the MuJoCo physics simulation.

Envelope & Opening Specification:
- Unfolded outer card (display open at theta = 180 deg):
    ISO 216 A4 = 210.0 mm (W) x 297.0 mm (L) lying completely flat on the table!
    - Page A (Back Half):  Y in [-148.5,   0.0] mm, Z = 0
    - Page B (Front Half): Y in [   0.0, +148.5] mm, Z = 0
- Folded envelope (closed flat at theta = 0 deg):
    210.0 mm (W) x 148.5 mm (L)
    - X in [-105.0, +105.0] mm
    - R (distance from spine along folded card) in [0.0, 148.5] mm

180-Degree Kinematic Drive Mechanism (Exact 3-4-5 Pythagorean Right Triangle):
- Standing Sky Backdrop (L0) hinges on Page B at a0 = 16.0 mm.
- Twin Rear Drive Buttresses connect back of L0 (at h_drive = 32.0 mm) to
  Page A at distance b0 = 8.0 mm behind the spine (y = -8.0 mm at 180 deg),
  with exact strut length L_drive = 40.0 mm.
  * At theta = 180 deg (flat open): base = a0 + b0 = 24.0 mm, height = 32.0 mm,
    hypot = sqrt(24^2 + 32^2) = 40.0 mm -> L0 stands at EXACTLY 90.000 deg vertical!
    Transmission angle = 36.87 deg (rigid, high mechanical advantage).
  * At theta = 0 deg (folded flat): |a0 - b0| = 8.0 mm, L_drive - h_drive = 8.0 mm
    -> L0 and struts fold 100% flat inside Page B with zero buckling or overhang!
- Five cascading 4-bar parallelogram Temple layers (L1..L5, uniform 18.0 mm spacing)
  and two 45-deg gusseted side colonnade walls (6L & 6R, coupled between Floor and L0)
  rise in perfect 1-DOF unison from 0 deg (flat) to 90 deg vertical as the card opens
  from 0 deg to 180 deg flat!
"""

import math
from dataclasses import dataclass, field
from typing import List, Tuple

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
# Outer Envelope & Cardstock Constants (mm)
# ---------------------------------------------------------------------------
A4_WIDTH_MM = 210.0
A4_HEIGHT_MM = 297.0
FOLDED_WIDTH_MM = 210.0         # X in [-105.0, +105.0]
FOLDED_LENGTH_MM = 148.5        # Page A and Page B each 148.5 mm from spine
HALF_W_MM = FOLDED_WIDTH_MM / 2.0  # 105.0 mm

PAPER_THICKNESS_MM = 0.35       # ~270-300 gsm cardstock
GLUE_TAB_MM = 8.0               # Standard glue flap width/depth
ENVELOPE_MARGIN_MM = 5.0        # Minimum guaranteed clearance inside folded card

# ---------------------------------------------------------------------------
# Exact 3-4-5 Pythagorean 180-Degree Drive Buttress Parameters (mm)
# ---------------------------------------------------------------------------
DRIVE_A0_MM = 16.0              # L0 hinge on Page B (front half)
DRIVE_B0_MM = 8.0               # Rear drive strut hinge on Page A (back half)
DRIVE_H_MM = 32.0               # Attachment height on back of L0
DRIVE_L_MM = 40.0               # Exact strut length: sqrt((16+8)^2 + 32^2) = 40.0 mm
assert abs(math.hypot(DRIVE_A0_MM + DRIVE_B0_MM, DRIVE_H_MM) - DRIVE_L_MM) < 1e-9
assert abs((DRIVE_L_MM - DRIVE_H_MM) - (DRIVE_A0_MM - DRIVE_B0_MM)) < 1e-9


@dataclass
class DriveStrutSpec:
    """180-degree rear triangle drive buttress connecting Page A (-b0) to back of L0 (+a0, h_drive)."""
    code: str
    name: str
    x_min: float
    x_max: float
    a0: float = DRIVE_A0_MM
    b0: float = DRIVE_B0_MM
    h_attach: float = DRIVE_H_MM
    length: float = DRIVE_L_MM
    color_rgba: Tuple[float, float, float, float] = (0.86, 0.78, 0.62, 1.0)


DRIVE_STRUTS: List[DriveStrutSpec] = [
    DriveStrutSpec("drive_left", "Left 180° Drive Buttress (3-4-5)", -72.0, -34.0),
    DriveStrutSpec("drive_right", "Right 180° Drive Buttress (3-4-5)", 34.0, 72.0),
]


@dataclass
class BridgeSpec:
    """Horizontal terrace/roof bridge connecting Layer i back to Layer (i-1)."""
    name: str
    x_min: float       # mm
    x_max: float       # mm
    z_height: float    # mm (bridge height above floor at theta=180 deg)
    color_rgba: Tuple[float, float, float, float] = (0.89, 0.82, 0.68, 1.0)


@dataclass
class LayerSpec:
    """A vertical parallel-fold architectural facade + its supporting roof bridges."""
    id: int
    code: str
    name: str
    short_label: str
    d_floor: float              # mm from spine along Page B (+Y)
    parent_d: float             # mm of supporting layer behind it (None/0 for L0)
    parent_code: str            # 'drive_180' for L0, or previous layer code
    width: float                # total width centered on X=0 (mm)
    h_total: float              # exact natural-aspect height (mm)
    h_roof: float               # primary bridge height (mm)
    bridges: List[BridgeSpec] = field(default_factory=list)
    art_file: str = ""
    white_thresh: int = 242
    cut_interior_holes: bool = True
    min_hole_area_frac: float = 0.008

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
    """45-degree gusseted perpendicular courtyard side wall coupled between Floor and L0."""
    code: str
    name: str
    side: int                   # -1 for Left (-X), +1 for Right (+X)
    x_pos: float                # mm (-82.0 or +82.0)
    y_start: float              # mm (hinges at L0 = 16.0 mm)
    y_length: float             # mm length forward from L0 (72.0 mm -> reaches y = 88.0 mm = L4)
    height: float               # mm vertical height at theta=180 deg (18.0 mm)
    art_file: str = "art_side_colonnade.png"

    @property
    def folded_x_abs_mm(self) -> float:
        """Outward-folding flat X extent at theta=0 deg."""
        return abs(self.x_pos) + self.height

    @property
    def folded_reach_mm(self) -> float:
        return self.y_start + max(self.y_length, self.height)


# Standing Layer 0 (Golden Dawn Jerusalem Sky Backdrop) + 5 Cascading Temple Layers (uniform 18 mm spacing!)
LAYERS: List[LayerSpec] = [
    LayerSpec(
        id=0,
        code="layer0_backdrop",
        name="Layer 0: Golden Dawn Jerusalem Sky Backdrop (Psalm 122:1)",
        short_label="L0: Sky Backdrop",
        d_floor=16.0,
        parent_d=0.0,
        parent_code="drive_180",
        width=194.0,            # X in [-97, +97] (8.0 mm margin on left/right)
        h_total=124.0,          # folded reach = 16.0 + 124.0 = 140.0 mm (8.5 mm margin)
        h_roof=32.0,            # 180-deg rear drive strut attach height
        bridges=[],             # Driven by DRIVE_STRUTS from Page A (-8.0 mm)
        art_file="tex_backdrop_panel.png",
        cut_interior_holes=False,
    ),
    LayerSpec(
        id=1,
        code="layer1_sanctuary",
        name="Layer 1: Inner Sanctuary (Heikhal & Holy of Holies)",
        short_label="L1: Inner Sanctuary",
        d_floor=34.0,           # 18.0 mm in front of L0
        parent_d=16.0,
        parent_code="layer0_backdrop",
        width=150.0,            # X in [-75, +75], exact aspect 1.591 -> H = 94.3 mm
        h_total=94.3,           # folded reach = 34.0 + 94.3 = 128.3 mm (20.2 mm margin)
        h_roof=56.0,
        bridges=[
            BridgeSpec("bridge1_center", -28.0, 28.0, 56.0, (0.90, 0.83, 0.68, 1.0)),
            BridgeSpec("bridge1_left", -68.0, -40.0, 44.0, (0.87, 0.80, 0.65, 1.0)),
            BridgeSpec("bridge1_right", 40.0, 68.0, 44.0, (0.87, 0.80, 0.65, 1.0)),
        ],
        art_file="art_layer1_sanctuary.png",
        cut_interior_holes=False,
    ),
    LayerSpec(
        id=2,
        code="layer2_porch",
        name="Layer 2: Grand Porch (Ulam), Twin Pillars & Inner Colonnade",
        short_label="L2: Porch & Pillars",
        d_floor=52.0,           # 18.0 mm in front of L1
        parent_d=34.0,
        parent_code="layer1_sanctuary",
        width=150.0,            # X in [-75, +75], exact aspect 1.877 -> H = 79.9 mm
        h_total=79.9,           # folded reach = 52.0 + 79.9 = 131.9 mm (16.6 mm margin)
        h_roof=46.0,
        bridges=[
            BridgeSpec("bridge2_left", -70.0, -30.0, 46.0, (0.88, 0.81, 0.66, 1.0)),
            BridgeSpec("bridge2_right", 30.0, 70.0, 46.0, (0.88, 0.81, 0.66, 1.0)),
        ],
        art_file="art_layer2_porch.png",
        cut_interior_holes=True,
        min_hole_area_frac=0.008,
    ),
    LayerSpec(
        id=3,
        code="layer3_altar",
        name="Layer 3: Great Horned Altar (Mizbeach) & Bronze Laver Pavilions",
        short_label="L3: Horned Altar",
        d_floor=70.0,           # 18.0 mm in front of L2
        parent_d=52.0,
        parent_code="layer2_porch",
        width=144.0,            # X in [-72, +72], exact aspect 2.418 -> H = 59.6 mm
        h_total=59.6,           # folded reach = 70.0 + 59.6 = 129.6 mm (18.9 mm margin)
        h_roof=32.0,
        bridges=[
            BridgeSpec("bridge3_left", -58.0, -36.0, 32.0, (0.86, 0.79, 0.64, 1.0)),
            BridgeSpec("bridge3_right", 36.0, 58.0, 32.0, (0.86, 0.79, 0.64, 1.0)),
            BridgeSpec("bridge3_altar_hearth", -16.0, 16.0, 21.0, (0.85, 0.77, 0.61, 1.0)),
        ],
        art_file="art_layer3_altar.png",
        cut_interior_holes=True,
        min_hole_area_frac=0.006,
    ),
    LayerSpec(
        id=4,
        code="layer4_east_gate",
        name="Layer 4: Monumental East Gate (Sha'ar HaMizrah) & Outer Ramparts",
        short_label="L4: East Gate",
        d_floor=88.0,           # 18.0 mm in front of L3
        parent_d=70.0,
        parent_code="layer3_altar",
        width=128.0,            # X in [-64, +64], exact aspect 2.408 -> H = 53.2 mm
        h_total=53.2,           # folded reach = 88.0 + 53.2 = 141.2 mm (7.3 mm margin)
        h_roof=22.0,
        bridges=[
            BridgeSpec("bridge4_left", -58.0, -30.0, 22.0, (0.87, 0.80, 0.65, 1.0)),
            BridgeSpec("bridge4_right", 30.0, 58.0, 22.0, (0.87, 0.80, 0.65, 1.0)),
        ],
        art_file="art_layer4_east_gate.png",
        cut_interior_holes=True,
        min_hole_area_frac=0.015,
    ),
    LayerSpec(
        id=5,
        code="layer5_steps",
        name="Layer 5: Processional Steps & Pilgrim Balustrade",
        short_label="L5: Processional Steps",
        d_floor=106.0,          # 18.0 mm in front of L4
        parent_d=88.0,
        parent_code="layer4_east_gate",
        width=124.0,            # X in [-62, +62], exact aspect 4.575 -> H = 27.1 mm
        h_total=27.1,           # folded reach = 106.0 + 27.1 = 133.1 mm (15.4 mm margin)
        h_roof=10.5,
        bridges=[
            BridgeSpec("bridge5_terrace", -50.0, 50.0, 10.5, (0.91, 0.85, 0.72, 1.0)),
        ],
        art_file="art_layer5_steps.png",
        cut_interior_holes=False,
    ),
]

SIDE_WALLS: List[SideWallSpec] = [
    SideWallSpec(
        code="side_wall_left",
        name="Left Outer Courtyard Colonnade Wall (45° Gusset to L0)",
        side=-1,
        x_pos=-82.0,
        y_start=16.0,           # Starts at L0 (d0 = 16.0 mm)
        y_length=72.0,          # Reaches y = 88.0 mm (L4 East Gate)
        height=18.0,            # folded X = -82 - 18 = -100.0 mm (5.0 mm margin)
        art_file="art_side_colonnade.png",
    ),
    SideWallSpec(
        code="side_wall_right",
        name="Right Outer Courtyard Colonnade Wall (45° Gusset to L0)",
        side=+1,
        x_pos=+82.0,
        y_start=16.0,
        y_length=72.0,
        height=18.0,            # folded X = +82 + 18 = +100.0 mm (5.0 mm margin)
        art_file="art_side_colonnade.png",
    ),
]


def solve_180_kinematics(theta_deg: float) -> Tuple[float, float, float]:
    """Solve exact 180-degree linkage angles for card opening angle theta_deg in [0, 180].

    Returns:
        alpha_rad: elevation angle of L0..L5 above Page B floor (0 at theta=0, pi/2 at theta=180)
        strut_world_rad: elevation angle of rear drive strut from C toward B in world YZ frame
        gusset_phi_rad: outward fold angle of 45-deg side colonnade walls (pi/2 at flat, 0 at vertical)
    """
    tr = math.radians(max(0.0, min(180.0, theta_deg)))
    a = DRIVE_A0_MM
    b = DRIVE_B0_MM
    h = DRIVE_H_MM
    L = DRIVE_L_MM

    # Page A hinge C(theta) = (b*cos(theta), b*sin(theta))
    cy = b * math.cos(tr)
    cz = b * math.sin(tr)
    dy = cy - a
    dz = cz
    d = math.hypot(dy, dz)

    if d < 1e-9:
        alpha = 0.0
    else:
        cos_g = max(-1.0, min(1.0, (d * d + h * h - L * L) / (2.0 * d * h)))
        gamma = math.acos(cos_g)
        ang_ac = math.atan2(dz, dy)
        alpha = max(0.0, min(math.pi / 2.0, ang_ac - gamma))

    # Position of B on L0: (a + h*cos(alpha), h*sin(alpha))
    by = a + h * math.cos(alpha)
    bz = h * math.sin(alpha)
    strut_world = math.atan2(bz - cz, by - cy)

    # 45-deg gusset side wall coupled between Floor (0) and L0 (angle alpha):
    # Exact origami identity: cos(phi) = tan(alpha / 2)
    cos_phi = max(0.0, min(1.0, math.tan(alpha / 2.0)))
    phi = math.acos(cos_phi)
    return alpha, strut_world, phi


def verify_analytical_bounds() -> dict:
    """Analytically verify every layer, drive strut & side wall fits strictly inside folded A4 envelope."""
    report = {
        "open_angle_deg": 180.0,
        "envelope_width_mm": FOLDED_WIDTH_MM,
        "envelope_half_w_mm": HALF_W_MM,
        "envelope_length_mm": FOLDED_LENGTH_MM,
        "drive_triangle_mm": {"a0": DRIVE_A0_MM, "b0": DRIVE_B0_MM, "h": DRIVE_H_MM, "L": DRIVE_L_MM},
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
    for ds in DRIVE_STRUTS:
        reach = ds.b0 + ds.length  # = a0 + h_attach = 48.0 mm
        abs_x = max(abs(ds.x_min), abs(ds.x_max))
        ok = (ds.b0 >= 0.0) and (reach <= FOLDED_LENGTH_MM - ENVELOPE_MARGIN_MM) and (abs_x <= HALF_W_MM - ENVELOPE_MARGIN_MM)
        report["all_pass"] = report["all_pass"] and ok
        report["items"].append({
            "code": ds.code,
            "d_floor_mm": -ds.b0,
            "width_mm": ds.x_max - ds.x_min,
            "h_total_mm": ds.length,
            "folded_reach_mm": round(reach, 2),
            "reach_margin_mm": round(FOLDED_LENGTH_MM - reach, 2),
            "folded_abs_x_mm": round(abs_x, 2),
            "x_margin_mm": round(HALF_W_MM - abs_x, 2),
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
            "d_floor_mm": sw.y_start,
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
    a180, _, p180 = solve_180_kinematics(180.0)
    a0, _, p0 = solve_180_kinematics(0.0)
    print(f"Kinematics check: theta=0° -> alpha={math.degrees(a0):.2f}°, phi={math.degrees(p0):.2f}° | theta=180° -> alpha={math.degrees(a180):.2f}°, phi={math.degrees(p180):.2f}°")
    assert abs(math.degrees(a180) - 90.0) < 1e-6 and abs(math.degrees(p180)) < 1e-6
    assert abs(math.degrees(a0)) < 1e-6 and abs(math.degrees(p0) - 90.0) < 1e-6
    print("ALL 180-DEGREE ANALYTICAL BOUNDS & KINEMATICS PASSED!")
