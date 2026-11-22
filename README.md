# Pop-Up Card Engineering Platform (`popup_engine`)

A schema-driven, multi-card **180° Pop-Up Card Engineering Platform** supporting multiple physical pop-up mechanisms — **`diagonal_sliceform_45`** (zero-bend orthogonal sliceforms) and **`deformable_cylinders_180`** (smooth 360° curved elastic cardstock cylinders simulated with **MuJoCo 4.0 `<flexcomp>` deformable shells**) — unified under a single **common interchange format (`popup_card.v2`)**, **uniform 12-check physical realizability verification** (including live full-card MuJoCo solid-non-penetration assembly witness checking with permitted folds only), **uniform zero-gear MuJoCo 360° simulation & 6-DOF contact physics**, **AV1 MP4 rendering**, and **uniform 1:1 printable A4 cutout PDF generation**.

## Architecture

```text
.
├── popup_cli.py                 # Unified multi-card CLI (list / build / render / contacts / cutouts / validate)
├── popup_engine/                # 100% card-agnostic uniform engineering & rendering engine
│   ├── schema.py                # Common Interchange Format (popup_card.v2) for sliceforms & deformable cylinders
│   ├── mesh_pipeline.py         # Color bleed, corbel ears, double-sided slice OBJs, <flexcomp> cylinder/disc/flame OBJs
│   ├── render_pipeline.py       # Zero-gear MuJoCo 4.0 MJCF compiler (rigid + <flexcomp> elastic shells), 360° stills & AV1 MP4
│   ├── contact_physics.py       # Real 6-DOF MuJoCo contact tests (Bayonet L-Hook, Half-Slots, Mounting Witnesses, ZERO <connect>)
│   ├── assembly_verifier.py     # Full-card real-collision MuJoCo solid-non-penetration assembly witness verifier (TEST I)
│   ├── assembly_video.py        # 3D step-by-step zero-bend assembly animations & storyboards
│   ├── stress_test.py           # 5-cycle thick-paper (0.55 mm / 400 gsm) fold/expand weakpoint analyzer
│   ├── cutout_pipeline.py       # 1:1 A4 printable cutout sheets & PDF (zero text on visible structures)
│   ├── video.py                 # Uniform AV1 MP4 encoder (libsvtav1, yuv420p, faststart)
│   └── validator.py             # Uniform 12-check physical realizability validator (executes live CHECK_12 solid-collision replay)
└── cards/                       # Declarative card plugins sharing the identical engine
    ├── third_temple/            # Flagship 5×4 Sliceform: The Third Temple (Psalm 122:1 NRSVue)
    │   ├── card.py              # Declarative CardDefinition (9 slices, 19 half-slots, 4 bayonet hooks)
    │   ├── artwork.py           # Jerusalem limestone, lapis-lazuli & gold elevation composer
    │   ├── assets/raw/          # Raw elevation artworks
    │   └── build/               # design_manifest.json, meshes/, sim/, renders/, cutouts/, realizability_report.json
    ├── birthday_cake/           # Card #2: 3×3 Square-Base Birthday Cake + 3D Pop-Up Candle
    │   ├── card.py              # Declarative CardDefinition (6 slices, 8 half-slots, 3D crossed candle)
    │   ├── artwork.py           # Procedural 305-DPI bakery, candy-striped candle & glowing flame artwork
    │   └── build/               # design_manifest.json, meshes/, sim/, renders/, cutouts/, realizability_report.json
    └── birthday_cake_circular/  # Card #3: Smooth 360° Round 2-Layer Birthday Cake + Round Pop-Up Candle
        ├── card.py              # Deformable Cylinder CardDefinition (3 elastic shells, 2 circular overhanging tops, flame)
        ├── artwork.py           # Procedural 305-DPI patisserie mint-ganache/vanilla-berry curved bands & circular tops
        └── build/               # design_manifest.json, meshes/, sim/, renders/, cutouts/, realizability_report.json
```

## Quick Start (Unified CLI)

```bash
# Discover all card plugins
.venv/bin/python popup_cli.py list

# Build, simulate, contact-verify, generate 1:1 A4 print kits, and validate EVERY card (12/12 checks)
MUJOCO_GL=osmesa .venv/bin/python popup_cli.py build --all

# Or target a single card / stage
MUJOCO_GL=osmesa .venv/bin/python popup_cli.py build third_temple
MUJOCO_GL=osmesa .venv/bin/python popup_cli.py build birthday_cake
.venv/bin/python popup_cli.py validate --all
```

## Common Interchange Format (`popup_card.v2`)

Every card compiles via `export_interchange_manifest()` into `cards/<card_id>/build/design_manifest.json` containing:
* **`envelope` & `joinery`**: ISO A4/A5 open & folded dimensions, cardstock thickness (`0.35 mm`), `1.00 mm` half-slot widths, and `5.0 mm` zero-curl Bayonet L-Hook lock tolerances.
* **`kinematics`**: Diagonal-spine angle (`β = 45°`), slice coordinates, gravity-drop half-slot graph (`u_cut_dir`, `v_cut_dir`, solid bridge heights), and raised corbel ear page-clearance coordinates (`z_corbel > 2 × ext`).
* **`parts`**: Exact 2D cut polygons, interior archway holes, fold lines, bayonet hooks, base slots, printable sheet layouts, and relative paths to processed textures and double-sided 3D OBJ meshes.
* **`render_profile` & `sheets`**: Uniform camera presets, banners, sheet grouping, and assembly guide steps.

All downstream pipelines (`render_pipeline.py`, `contact_physics.py`, `cutout_pipeline.py`, `validator.py`) consume **only** this interchange manifest + build assets — zero card-specific hardcoding exists inside `popup_engine/`.

## Validated Cards (All 3 Cards 12/12 PASS)

| Card Plugin | Mechanism & Geometry | Interlocking Joinery | Folded Margins (`r ≤ 148.5`, `Y ∈ ±105 mm`) | Print Kit | Realizability |
|---|---|---|---|---|---|
| **`third_temple`** | `diagonal_sliceform_45` (`5 × 4`, 9 slices) | 19 half-slots + 4 Bayonet L-Hooks | `r_max = 140.01 mm` (`8.49 mm`), `Y = [-83.1, +75.0]` (`21.88 mm`) | 5 A4 sheets (`Third_Temple_Popup_Card_A4_Print_Kit.pdf`) | **12/12 PASS** |
| **`birthday_cake`** | `diagonal_sliceform_45` (`3 × 3`, 6 slices + 3D Candle) | 8 half-slots + 4 Bayonet L-Hooks | `r_max = 122.66 mm` (`25.84 mm`), `Y = [-49.3, +73.8]` (`31.18 mm`) | 4 A4 sheets (`Birthday_Cake_Popup_Card_A4_Print_Kit.pdf`) | **12/12 PASS** |
| **`birthday_cake_circular`** | **`deformable_cylinders_180`** (MuJoCo 4.0 `<flexcomp>`, nested valley discs, 2 smooth round cake layers Ø 54/36 mm + round Ø 14 mm candle & notched spine core) | 6 vertical drum slit-locks + 11 zero-bend tabs/ears | `r_max = 74.50 mm` (`74.00 mm`), `Y = [-42.1, +42.1]` (`62.85 mm`), `min_cover_clr > 0`, `ovl = 0.00 mm` | 4 A4 sheets (`Circular_Birthday_Cake_A4_Print_Kit.pdf`) | **12/12 PASS** |
