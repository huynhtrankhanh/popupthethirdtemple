# The Third Temple — True 180° Freestanding A4 Pop-Up Card (Psalm 122:1, NRSVue)

> *“I was glad when they said to me, ‘Let us go to the house of the Lᴏʀᴅ!’”* — **Psalm 122:1 (NRSVue)**

A **true 180° flat-open, 360°-viewable freestanding architectural pop-up card** of Ezekiel’s Third Temple (Ezekiel 40–43), engineered for **ISO 216 A4 cardstock** (`297 × 210 mm` flat-open landscape spread at `180°`; `148.5 × 210 mm` closed portrait envelope at `0°`).

**Zero backboard · Zero kickstand · Full 360° freestanding 3D volumetric architecture.**

## How the True 180° Mechanism Works

Opening the A4 book completely flat to **`180°`** around its central spine (`X = 0`, East–West processional axis) expands **five independent freestanding 3D volumetric structures** right out of the center of the spread:

1. **Symmetric Twin-Parallelogram Boxes**: Each 3D building volume (width `W`, roof height `H_roof`) consists of a Left Side Wall hinged on the Left Page (`x = -W/2`), a Right Side Wall hinged on the Right Page (`x = +W/2`), a Center Spine Pillar anchored on the spine (`x = 0`), and a Split Roof Deck with a center valley fold at `x = 0`. Both halves form exact mirror 4-bar parallelograms (`W/2 × H_roof`) that lock the building rigidly vertical at `180°` and collapse 100% flat onto the closed pages at `0°` (`r_max = W/2 + H_total`).
2. **2-Panel V-Fold & 4-Panel W-Fold Facades**: Front and rear sculpted architectural facades span between each volume’s Left and Right Side Walls using either a 2-panel center V-fold (excursion `W/2`, for compact Sanctuary & Altar cubes) or a 4-panel W-accordion fold (excursion `W/4`, for wide Grand Porch, East Gate, and Processional Steps), ensuring **zero inter-volume collision** across `0°–180°`.

## MuJoCo 4.0 Folded-Envelope Verification (`θ = 0.2°`)

Verified dynamically in MuJoCo ([third_temple_popup.xml](third_temple_popup.xml), [mujoco_verification_report.json](mujoco_verification_report.json)) with max constraint residual **`0.0082 mm`** at `θ = 0.2°`:

| 3D Building Volume | Width `W` | Height `H_crest` | Folded `r_max` (`≤ 148.5 mm`) | Folded `Y` (`∈ [-105, +105] mm`) | Min Margin |
|---|---:|---:|---:|---:|---:|
| **V1: Inner Sanctuary Tower (Heikhal)** | 64 mm | 92 mm | **124.0 mm** | `[-84.0, -40.0] mm` | 21.0 mm |
| **V2: Grand Porch (Ulam) & Jachin/Boaz** | 104 mm | 64 mm | **116.0 mm** | `[-34.0, -6.0] mm` | 32.5 mm |
| **V3: Great Horned Altar Cube (Mizbeach)** | 36 mm | 40 mm | **58.0 mm** | `[+4.0, +32.0] mm` | 73.0 mm |
| **V4: Monumental East Gate & Colonnades** | 128 mm | 53 mm | **117.0 mm** | `[-92.0, +72.0] mm` | 13.0 mm |
| **V5: Ceremonial Processional Steps** | 80 mm | 21 mm | **61.0 mm** | `[+76.0, +96.0] mm` | **9.0 mm** |

## Key Deliverables

### 1. Print-Ready 1:1 A4 Cutout Cards (`cutouts/`)
- **[`Third_Temple_Popup_Card_A4_Print_Kit.pdf`](cutouts/Third_Temple_Popup_Card_A4_Print_Kit.pdf)** — Complete **6-page** exact 1:1 A4 printable PDF (Sheets 1–2 Landscape, Sheets 3–6 Portrait; print at **100% / Actual Size** on `220–300 gsm` cardstock).
- [`cutout_kit_overview.png`](cutouts/cutout_kit_overview.png) — 6-sheet visual overview.
- Individual 300 DPI PNG sheets (`sheet_01` through `sheet_06`).

### 2. MuJoCo 360° 3D Renders (`renders/`)
- [`3d_multi_perspective_gallery.png`](renders/3d_multi_perspective_gallery.png) — 6-angle 360° showcase (East Front, Southeast 3/4, Northeast 3/4, West Rear 3/4, Aerial Isometric, Low Processional Vista)
- [`3d_folding_sequence_storyboard.png`](renders/3d_folding_sequence_storyboard.png) — 6-stage opening sequence (`0° → 36° → 72° → 108° → 144° → 180°`)
- [`third_temple_popup_animation.gif`](renders/third_temple_popup_animation.gif) — Full `0° → 180°` opening, complete **360° turntable orbit**, and `180° → 0°` closing
- [`3d_09_folded_envelope_xray_proof.png`](renders/3d_09_folded_envelope_xray_proof.png) — Folded-flat (`θ = 0.2°`) X-ray containment proof
- Individual 1440×1080 views (`3d_01_east_front_hero.png` through `3d_08_folded_flat_closed.png`)

## Reproducing the Pipeline

```bash
.venv/bin/python card_spec.py
.venv/bin/python prepare_assets.py
MUJOCO_GL=osmesa .venv/bin/python simulate_mujoco.py
.venv/bin/python generate_cutouts.py
```
