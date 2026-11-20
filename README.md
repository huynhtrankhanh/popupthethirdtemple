# The Third Temple — 180° Flat-Open A4 Pop-Up Card (Psalm 122:1, NRSVue)

> *“I was glad when they said to me, ‘Let us go to the house of the Lᴏʀᴅ!’”* — **Psalm 122:1 (NRSVue)**

A mathematically exact, **180° flat-open** MuJoCo-verified 3D architectural pop-up card of the Third Temple (inspired by Ezekiel 40–43), engineered for **ISO 216 A4 cardstock** (`210 × 297 mm` flat-open spread at `180°`; `210 × 148.5 mm` folded envelope at `0°`).

## How the 180° Mechanism Works

Opening the A4 card completely flat to **`180°`** (`0° → 180°`) raises all six vertical Temple tiers and both courtyard side colonnade walls smoothly from `0°` (flat) to **`90.0°` vertical** via an exact **3-4-5 Pythagorean rear drive triangle**:

- **Standing Sky Backdrop (`L0`)** hinges on Page B (front half) at **`a₀ = +16.0 mm`**.
- **Twin Rear Drive Buttresses (`DRIVE_LEFT`, `DRIVE_RIGHT`)** hinge on Page A (back half) at **`b₀ = -8.0 mm`** and attach to the back of `L0` at height **`h = 32.0 mm`** with exact strut length **`L = 40.0 mm`**.
  - At **`θ = 180°` (flat open)**: base `= 16 + 8 = 24 mm`, height `= 32 mm`, hypotenuse `= √(24² + 32²) = 40.0 mm` → `L0` stands at **exact `90.0°` vertical** (rigid `36.87°` transmission angle).
  - At **`θ = 0°` (folded flat)**: `L - h = 8.0 mm = a₀ - b₀` → `L0` and both buttresses fold **100% flat** inside the `210 × 148.5 mm` folded A4 envelope.
- **Cascading 4-Bar Parallelograms (`L1 → L5`)**: Five sculpted architectural layers spaced uniformly every **`18.0 mm`** (`+34, +52, +70, +88, +106 mm`) cascade off `L0` via 10 horizontal roof bridges (`18 mm` span), rising in exact lockstep with `L0`.
- **45° Gusset Side Walls (`6L` & `6R`)**: Left and right outer courtyard colonnade walls (`72 × 18 mm` at `x = ±82 mm`) couple between the Floor and `L0`, standing vertical at `180°` and folding outward flat (`|X| = 100.0 mm ≤ 105.0 mm`) at `0°`.

## Key Deliverables

### 1. Print-Ready 1:1 Cutout Cards (`cutouts/`)
- **[`Third_Temple_Popup_Card_A4_Print_Kit.pdf`](cutouts/Third_Temple_Popup_Card_A4_Print_Kit.pdf)** — Complete **6-page** exact 1:1 A4 printable PDF (print at **100% / Actual Size**, do NOT "Fit to Page", on `220–300 gsm` cardstock).
- Individual 300 DPI PNG sheets:
  1. [`sheet_01_base_card_inside.png`](cutouts/sheet_01_base_card_inside.png) — 180° Inside Base Spread (Page A Illuminated Dedication + Page B Courtyard Floor + Psalm 122:1 NRSVue + all labeled glue guides)
  2. [`sheet_02_base_card_outside.png`](cutouts/sheet_02_base_card_outside.png) — Outside Base Card (Illuminated Front Cover + 180° Edition Colophon, oriented for long-edge duplex printing)
  3. [`sheet_03_cutout_backdrop_and_drives.png`](cutouts/sheet_03_cutout_backdrop_and_drives.png) — Standing Sky Backdrop (`L0`, `194 × 124 mm`), Twin 3-4-5 Rear Drive Buttresses (`40 mm`), 3-4-5 Schematic Diagram & `10 cm` Calibration Ruler
  4. [`sheet_04_cutouts_layers_1_2.png`](cutouts/sheet_04_cutouts_layers_1_2.png) — Layer 1 (Inner Sanctuary / Heikhal) & Layer 2 (Grand Porch / Ulam & Twin Pillars Jachin & Boaz with hollow portal/arch cut lines)
  5. [`sheet_05_cutouts_layers_3_4_5_sides.png`](cutouts/sheet_05_cutouts_layers_3_4_5_sides.png) — Layer 3 (Great Horned Altar & Bronze Laver Pavilions), Layer 4 (Monumental East Gate), Layer 5 (Processional Steps), and Mirror-Symmetric Left & Right Side Walls
  6. [`sheet_06_roof_bridges_and_instructions.png`](cutouts/sheet_06_roof_bridges_and_instructions.png) — All 10 Horizontal Roof Bridges (`18 mm` span) + Step-by-Step 180° Assembly Guide + MuJoCo Verification Table
  - [`cutout_kit_overview.png`](cutouts/cutout_kit_overview.png) — 6-Sheet Visual Overview

### 2. MuJoCo 4.0 Physics Simulation & 3D Renders (`renders/`)
- [`3d_multi_perspective_gallery.png`](renders/3d_multi_perspective_gallery.png) — 6-angle multi-perspective 3D showcase at `180°` flat open
- [`3d_folding_sequence_storyboard.png`](renders/3d_folding_sequence_storyboard.png) — 6-stage physics opening trajectory (`θ = 0° → 36° → 72° → 108° → 144° → 180°`)
- [`third_temple_popup_animation.gif`](renders/third_temple_popup_animation.gif) — Animated `0° → 180°` opening, 3D orbit (including rear 3-4-5 drive view), and `180° → 0°` closing
- [`3d_09_folded_envelope_xray_proof.png`](renders/3d_09_folded_envelope_xray_proof.png) — Folded-flat (`θ = 0.2°`) top-down X-ray containment proof
- Individual 1440×1080 renders (`3d_01_front_hero.png` through `3d_08_folded_flat_closed.png`)
- [`mujoco_verification_report.json`](mujoco_verification_report.json) — Numerical `0°–180°` trajectory log and folded-flat bounding-box proof

## MuJoCo Folded-Envelope Verification (`θ = 0.2°`)

| Component | Floor Pos `d` | Height `H` | Folded Reach `d + H` (`≤ 148.5 mm`) | Folded `|X|` (`≤ 105.0 mm`) | Min Clearance |
|---|---:|---:|---:|---:|---:|
| **L0: Standing Sky Backdrop** | +16.0 mm | 124.0 mm | **140.0 mm** | **97.0 mm** | 8.0 mm |
| **L1: Inner Sanctuary (Heikhal)** | +34.0 mm | 94.3 mm | **128.3 mm** | **75.0 mm** | 20.2 mm |
| **L2: Grand Porch (Ulam) & Pillars** | +52.0 mm | 79.9 mm | **131.9 mm** | **75.0 mm** | 16.6 mm |
| **L3: Great Horned Altar & Pavilions** | +70.0 mm | 59.6 mm | **129.6 mm** | **72.0 mm** | 18.9 mm |
| **L4: Monumental East Gate** | +88.0 mm | 53.2 mm | **141.2 mm** | **64.0 mm** | **7.3 mm** |
| **L5: Processional Steps** | +106.0 mm | 27.1 mm | **133.1 mm** | **62.0 mm** | 15.4 mm |
| **Parts 6L & 6R: Side Colonnades** | 16–88 mm | 18.0 mm | **88.0 mm** | **100.0 mm** | **5.0 mm** |
| **Drive Buttresses D-L & D-R (3-4-5)** | -8.0 mm | L=40.0 mm | **48.0 mm** | **72.0 mm** | 33.0 mm |

## Reproducing the Pipeline

```bash
.venv/bin/python card_spec.py
.venv/bin/python prepare_assets.py
MUJOCO_GL=osmesa .venv/bin/python simulate_mujoco.py
.venv/bin/python generate_cutouts.py
```
