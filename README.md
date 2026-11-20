# The Third Temple — A4 Pop-Up Card (Psalm 122:1, NRSVue)

> *“I was glad when they said to me, ‘Let us go to the house of the Lᴏʀᴅ!’”* — **Psalm 122:1 (NRSVue)**

A mathematically exact, MuJoCo-verified 3D architectural pop-up card of the Third Temple (inspired by Ezekiel 40–43), engineered for **ISO 216 A4 cardstock** (`210 × 297 mm` unfolded; `210 × 148.5 mm` folded envelope).

## Key Deliverables

### 1. Print-Ready 1:1 Cutout Cards (`cutouts/`)
- **[`Third_Temple_Popup_Card_A4_Print_Kit.pdf`](cutouts/Third_Temple_Popup_Card_A4_Print_Kit.pdf)** — Complete 5-page exact 1:1 A4 printable PDF (print at **100% / Actual Size**, do NOT "Fit to Page", on `220–300 gsm` cardstock).
- Individual 300 DPI PNG sheets:
  - [`sheet_01_base_card_inside.png`](cutouts/sheet_01_base_card_inside.png) — Inside Base Card (Golden Dawn Sky Backdrop + Courtyard Floor + Glue Tab Guides + Psalm 122:1 NRSVue)
  - [`sheet_02_base_card_outside.png`](cutouts/sheet_02_base_card_outside.png) — Outside Base Card (Illuminated Front Cover + Back Cover Colophon, oriented for long-edge duplex printing)
  - [`sheet_03_cutouts_layers_1_2.png`](cutouts/sheet_03_cutouts_layers_1_2.png) — Layer 1 (Inner Sanctuary / Heikhal) & Layer 2 (Grand Porch / Ulam & Twin Pillars Jachin & Boaz) + `10 cm` Print Scale Bar
  - [`sheet_04_cutouts_layers_3_4_5_sides.png`](cutouts/sheet_04_cutouts_layers_3_4_5_sides.png) — Layer 3 (Great Horned Altar & Bronze Laver Pavilions), Layer 4 (Monumental East Gate & Ramparts), Layer 5 (Processional Steps), and Mirror-Symmetric Left & Right 45° Gusseted Side Colonnade Walls
  - [`sheet_05_roof_bridges_and_instructions.png`](cutouts/sheet_05_roof_bridges_and_instructions.png) — All 10 Horizontal Terrace/Roof Bridges + Step-by-Step Assembly Guide + MuJoCo Verification Table
  - [`cutout_kit_overview.png`](cutouts/cutout_kit_overview.png) — 5-Sheet Visual Overview

### 2. MuJoCo 4.0 Physics Simulation & 3D Renders (`renders/`)
- [`3d_multi_perspective_gallery.png`](renders/3d_multi_perspective_gallery.png) — 6-angle multi-perspective 3D showcase
- [`3d_folding_sequence_storyboard.png`](renders/3d_folding_sequence_storyboard.png) — 6-stage physics folding trajectory (`θ = 0° → 90°`)
- [`third_temple_popup_animation.gif`](renders/third_temple_popup_animation.gif) — Animated opening, 3D turntable orbit, and closing
- [`3d_09_folded_envelope_xray_proof.png`](renders/3d_09_folded_envelope_xray_proof.png) — Folded-flat (`θ = 0.2°`) top-down X-ray containment verification showing every layer strictly inside the `210 × 148.5 mm` folded A4 envelope
- Individual high-resolution 1440×1080 renders (`3d_01_front_hero.png` through `3d_08_folded_flat_closed.png`)
- [`mujoco_verification_report.json`](mujoco_verification_report.json) — Numerical trajectory log and folded-flat bounding-box proof

## Architecture & Folded-Envelope Verification

Every pop-up layer is a rigid 4-bar parallelogram linkage (or 45° single-DOF gusset origami wall) driven passively by opening/closing the central A4 spine hinge in MuJoCo (`third_temple_popup.xml`):

| Component | Floor Position `d` | Height `H` | Folded Reach `d + H` (`≤ 148.5 mm`) | Folded `|X|` (`≤ 105.0 mm`) | Minimum Clearance |
|---|---:|---:|---:|---:|---:|
| **L1: Inner Sanctuary (Heikhal)** | 22.0 mm | 96.8 mm | **118.8 mm** | **77.0 mm** | 28.0 mm |
| **L2: Grand Porch (Ulam) & Pillars** | 44.0 mm | 82.0 mm | **126.0 mm** | **77.0 mm** | 22.5 mm |
| **L3: Great Horned Altar & Pavilions** | 66.0 mm | 61.2 mm | **127.2 mm** | **74.0 mm** | 21.3 mm |
| **L4: Monumental East Gate** | 84.0 mm | 56.5 mm | **140.5 mm** | **68.0 mm** | **8.0 mm** |
| **L5: Processional Steps** | 106.0 mm | 28.0 mm | **134.0 mm** | **64.0 mm** | 14.5 mm |
| **Parts 6L & 6R: Side Colonnades** | 0–84 mm | 18.0 mm | **84.0 mm** | **100.0 mm** | **5.0 mm** |

## Reproducing the Pipeline

```bash
.venv/bin/python card_spec.py
.venv/bin/python prepare_assets.py
MUJOCO_GL=osmesa .venv/bin/python simulate_mujoco.py
.venv/bin/python generate_cutouts.py
```
