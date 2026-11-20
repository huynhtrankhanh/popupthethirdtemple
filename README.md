# The Third Temple — 100% Glue-Free Tab & Slot 180° A4 Pop-Up Card (Psalm 122:1, NRSVue)

> *“I was glad when they said to me, ‘Let us go to the house of the Lᴏʀᴅ!’”* — **Psalm 122:1 (NRSVue)**

A **100% physically realizable, 100% glue-free (Tab-and-Slot), true 180° flat-open** architectural pop-up card of Ezekiel’s Third Temple (Ezekiel 40–43), engineered for **ISO 216 A4 cardstock** (`297 × 210 mm` flat open at `180°`; `148.5 × 210 mm` folded closed at `0°`) and validated end-to-end by both **MuJoCo 4.0 rigid-body physics (zero virtual gears)** and a formal **10-check Physical Realizability Validator** (`validate_realizability.py`).

## Physical Realizability Validator (`validate_realizability.py`)

Formal input interface: [`design_manifest.json`](design_manifest.json) (exported directly from [`card_spec.py`](card_spec.py)), audited alongside [`third_temple_popup.xml`](third_temple_popup.xml) and [`mujoco_verification_report.json`](mujoco_verification_report.json):

```bash
.venv/bin/python validate_realizability.py design_manifest.json \
    --mjcf third_temple_popup.xml \
    --sim-report mujoco_verification_report.json \
    --out realizability_report.json
```

Enforces **10 automated checks**:
1. **`CHECK_01_ZERO_GLUE`**: Verifies `assembly_mode == "tab_and_slot_only"` and `0` glue joints (`36` locking T-tabs, `40` precision slots).
2. **`CHECK_02_TAB_SLOT_COMPATIBILITY`**: Verifies every T-tab matches an existing slot, neck/slot clearance (`10.0 mm` neck in `10.8 mm` slot), locking wing retention (`16.0 mm >= slot + 3 mm`), slot thickness (`0.8 mm >= 1.5t`), and zero crease-straddling slots.
3. **`CHECK_03_CUT_MANUFACTURABILITY`**: Verifies single connected cut polygons, no self-intersections, min corner `>= 30°`, and min solid cardstock web `>= 4.5 mm` around all holes and `>= 3.5 mm` around all slots.
4. **`CHECK_04_FOLD_REALIZABILITY`**: Verifies every fold line terminates cleanly on a boundary (no blind creases) and spans `>= 12 mm` of solid cardstock.
5. **`CHECK_05_RIGID_ISOMETRY`**: Proves zero paper stretching (`|uL · v| < 1e-6`, constant `60.0°` parallelogram roof skew) across `0°–180°`.
6. **`CHECK_06_ZERO_VIRTUAL_GEARS`**: Audits the MuJoCo XML `<equality>` block to confirm **zero** non-physical `polycoef` virtual gears on any pop-up wall or roof.
7. **`CHECK_07_MONOTONIC_FOLDING`**: Verifies strictly monotonic folding (`90° → 180°` wall-roof dihedral) with zero dead-center toggles.
8. **`CHECK_08_COLLISION_FREE`**: Verifies strictly positive perpendicular clearance between all 5 parallel `60°` tiers across `0°–180°`.
9. **`CHECK_09_FOLDED_A4_ENVELOPE`**: Verifies analytical and MuJoCo-simulated folded containment inside `148.5 × 210.0 mm` (`r_max = 92.05 mm`, `Y ∈ [-91.67, +98.00] mm`).
10. **`CHECK_10_CUTOUT_SHEET_FIT`**: Verifies every part + T-tabs fits inside printable A4 bounds with `>= 5 mm` margin and `>= 2 mm` spacing.

## Architecture: 180° Parallel 60° Spherical V-Folds + Interlocking 3D Terrace Roofs

- **5 Parallel `60°` V-Fold Architectural Tiers (`T1`–`T5`)**: Each tier is a single cut-friendly bold architectural silhouette with **one clean vertical center valley fold** and **4 base locking T-tabs** (`20` base T-tabs ↔ `20` precision slots on Sheet 1).
- **8 Interlocking 3D Horizontal Terrace Roof Decks (`R12`, `R23`, `R34`, `R45` Left & Right)**: Exact `60°` rigid parallelograms whose wall-roof dihedral sweeps smoothly from `90.0°` (open flat at `180°`) to `180.0°` (flat coplanar at `0°`), locking between adjacent tiers via **`16` locking T-tabs ↔ `16` horizontal wall slots**.
- **Glue-Free Outer Cover Sleeve (`Sheet 2`)**: Features **4 diagonal corner pocket slits** that hold Sheet 1 and conceal all underside base T-tabs without glue.

## Key Deliverables

- **Printable 1:1 A4 Cutout Kit (`cutouts/`)**:
  - [`Third_Temple_Popup_Card_A4_Print_Kit.pdf`](cutouts/Third_Temple_Popup_Card_A4_Print_Kit.pdf) (5 A4 pages, 100% / Actual Size on `250–300 gsm` cardstock)
  - [`cutout_kit_overview.png`](cutouts/cutout_kit_overview.png) + individual 300 DPI PNGs (`sheet_01`–`sheet_05`)
- **MuJoCo 360° 3D Renders (`renders/`)**:
  - [`3d_multi_perspective_gallery.png`](renders/3d_multi_perspective_gallery.png), [`3d_folding_sequence_storyboard.png`](renders/3d_folding_sequence_storyboard.png), [`third_temple_popup_animation.gif`](renders/third_temple_popup_animation.gif), [`3d_09_folded_envelope_xray_proof.png`](renders/3d_09_folded_envelope_xray_proof.png), and individual 1440×1080 renders (`3d_01`–`3d_08`)
- **Validation Reports**:
  - [`design_manifest.json`](design_manifest.json), [`realizability_report.json`](realizability_report.json), [`mujoco_verification_report.json`](mujoco_verification_report.json)
