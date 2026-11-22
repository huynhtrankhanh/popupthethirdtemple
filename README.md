# The Third Temple — 180° Orthogonal Sliceform Pop-Up Card (ISO A4)

> *“I was glad when they said to me, ‘Let us go to the house of the LORD!’”* — **Psalm 122:1 (NRSVue)**

A **100% physically realizable, 100% glue-free (zero-bend slide-together corbel half-slots + drop-in bayonet L-hooks), true 360° volumetric 180° upright orthogonal Sliceform** architectural pop-up card of **The Third Temple**, verified by MuJoCo zero-gear full-card kinematics, real 6-DOF MuJoCo contact physics (`ZERO <connect>` pins), and an **11-check physical realizability validator**.

## Why the Zero-Bend Diagonal-Spine Sliceform Method?

* **Zero-Bend Gravity-Drop Hand Assembly:** Only **9 flat, uncreased architectural slices** (`5` front-to-back `U`-slices + `4` perpendicular side colonnade `V`-slices). **ALL 19/19 `U × V` intersections** are pure slide-together `1.00 mm` half-slots using raised limestone corbel buttresses (`z ≥ 10.5–12.0 mm > 2×ext`) so **zero vertical tabs need bending or folding** (7 of the 9 slices have zero tabs and zero folds!). Anchor base cradle `U1` & `V1` first into Sheet 1 via just **4 zero-curl drop-in Bayonet L-Hooks** (all 7 cradle slots face upward `↓` with 100% unbroken bottom rails!), slide the 7 free zero-tab slices together in your hands (`12` interior half-slots), and **drop the 7-slice Temple grid straight down** onto `U1 + V1` (`7` downward `↑` corbel slots) to positively lock the entire structure!
* **True 90.000° Square 3D Temple at 180°:** Mounted at `β = 45°` to the vertical book spine (`X = 0`), every `U`-slice and `V`-slice stays strictly rectangular (`u_L · v ≡ 0`, `u_R · v ≡ 0`), opens to **exact `90.000°` square architectural corners** standing **dead vertical (`90.000°`)** at `180°`, and shears smoothly to **100% coplanar flat** inside the `148.5 × 210.0 mm` ISO A5 folded envelope at `0°` (`r_max = 140.0 mm ≤ 148.5 mm`, `Y ∈ [-83.4, +75.0] mm`).
* **Outer Cover Options:** Sheet 2 includes 4 glue-free corner pocket slits — or you may optionally glue/tape/staple the outer perimeter border of Sheet 1 to Sheet 2 while keeping the entire 3D pop-up Temple 100% glue-free.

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

## Key Deliverables

* **Physical Realizability Validator (11/11 PASS):** `validate_realizability.py`, `design_manifest.json`, `realizability_report.json`
* **MuJoCo 6-DOF Real Contact-Physics Verification (ZERO `<connect>` Pins):** `simulate_tab_slot_contacts.py`, `tab_slot_joint_test.xml`, `sliceform_halfslot_contact_test.xml`, `sliceform_2x2_contact_lift.xml`, `tab_slot_contact_report.json`, `renders/tab_slot_01..03.png`, `renders/tab_slot_contact_physics.gif`
* **MuJoCo 360° 9-Slice Full-Card Simulation & Renders:** `third_temple_popup.xml`, `mujoco_verification_report.json`, `renders/3d_01..09.png`, `renders/3d_multi_perspective_gallery.png`, `renders/3d_folding_sequence_storyboard.png`, `renders/third_temple_popup_animation.gif`
* **1:1 Printable A4 Sliceform Cutout Kit:** `cutouts/Third_Temple_Popup_Card_A4_Print_Kit.pdf` (+ 5 PNG sheets & `cutouts/cutout_kit_overview.png`)
