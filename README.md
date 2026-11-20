# The Third Temple — Upright Orthogonal 180° Glue-Free Pop-Up Card (ISO A4)

> *“I was glad when they said to me, ‘Let us go to the house of the LORD!’”* — **Psalm 122:1 (NRSVue)**

A **100% physically realizable, 100% glue-free (tab-and-slot), true upright orthogonal 180°** architectural pop-up card of **The Third Temple**, engineered with zero-gear MuJoCo rigid-body physics, formal 10-check realizability verification, jewel-toned Jerusalem limestone & royal lapis-lazuli artwork, and a 1:1 printable 5-sheet ISO A4 cutout kit.

## Engineering Architecture

* **Outer Envelope:** ISO A4 (`210.0 × 297.0 mm` unfolded flat at `180°` across a horizontal spine; `210.0 × 148.5 mm` ISO A5 folded flat at `0°`).
* **Upright Orthogonal 5-Tier Temple (Zero V-Fold Bend, Zero Center Crease):**
  * **Back Half (`Y < 0`):** `T1` Inner Sanctuary (`Y = -48 mm`, `168 × 90 mm`), `T2` Grand Porch & Twin Pillars (`Y = -28 mm`, `152 × 72 mm`, 5 see-through archways), `T3` Great Horned Altar & Bronze Laver Pavilions (`Y = -12 mm`, `148 × 64 mm`).
  * **Front Half (`Y > 0`):** `T4` Monumental East Gate (`Y = +12 mm`, `144 × 62 mm`, wide see-through gateway), `T5` Grand Processional Steps & Pilgrim Balustrade (`Y = +32 mm`, `128 × 36 mm`).
* **Exact `3-4-5` Orthogonal Spine Drive (`H = 2ab / (a - b)`):**
  * `a = 12 mm`, `b = 6 mm` → `H = 24 mm`, `L = 30 mm` (`6 × (3, 4, 5)`).
  * Opens strictly monotonically to **dead-upright `90.000°`** at `180°` and folds **dead-flat `180.000°`** at `0°` with zero paper stretch and zero toggle.
  * 4 carved stone drive ramps (`D_back_L/R` at `X = ±58 mm`, `D_front_L/R` hidden behind the East Gate towers at `X = ±25 mm`) drive the entire structure via **6 true `90°` rectangular coffered terrace roofs** (`R12`, `R23`, `R45` L/R).
* **100% Glue-Free Tab-and-Slot Assembly:** `35` locking T-tabs (`10.0 mm` neck, `16.0 mm` wings, `6.5 mm` depth) into `35` straight horizontal precision slots (`10.8 × 0.8 mm`) + `4` corner pocket slits on the Royal-Sapphire Outer Cover Sleeve.

## Reproduce & Validate

```bash
.venv/bin/python card_spec.py
.venv/bin/python prepare_assets.py
MUJOCO_GL=osmesa .venv/bin/python simulate_mujoco.py
MUJOCO_GL=osmesa .venv/bin/python simulate_tab_slot_contacts.py
.venv/bin/python generate_cutouts.py
.venv/bin/python validate_realizability.py design_manifest.json \
    --mjcf third_temple_popup.xml \
    --sim-report mujoco_verification_report.json \
    --contact-report tab_slot_contact_report.json \
    --out realizability_report.json
```

## Key Outputs

* **Physical Realizability Validator (11/11 Checks):** `validate_realizability.py`, `design_manifest.json`, `realizability_report.json` (`11/11 CHECKS PASSED -> REALIZABLE`)
* **MuJoCo 6-DOF Real Contact-Physics Tab-and-Slot Verification (ZERO `<connect>` Pins):** `simulate_tab_slot_contacts.py`, `tab_slot_joint_test.xml`, `tab_slot_345_contact_lift.xml`, `tab_slot_contact_report.json`, `renders/tab_slot_01_joint_anatomy_closeup.png`, `renders/tab_slot_02_pullout_and_fold_proof.png`, `renders/tab_slot_03_contact_driven_345_lift.png`, `renders/tab_slot_contact_physics.gif`
* **1:1 Printable A4 Print Kit:** `cutouts/Third_Temple_Popup_Card_A4_Print_Kit.pdf` (+ 5 PNG sheets & `cutouts/cutout_kit_overview.png`)
* **MuJoCo 3D Simulation & 360° Renders:** `third_temple_popup.xml`, `mujoco_verification_report.json`, `renders/3d_01_east_front_hero.png`..`3d_09_folded_envelope_xray_proof.png`, `renders/3d_multi_perspective_gallery.png`, `renders/3d_folding_sequence_storyboard.png`, `renders/third_temple_popup_animation.gif`
