"""Declarative CardDefinition: Circular-Base 2-Layer Birthday Cake + 3D Pop-Up Candle (5x5 Circular Sliceform).

Exercises the upgraded multi-card `popup_engine/` common infrastructure:
  - Non-rectangular circular chord bounds (`s_start_mm > 0` on outer slices U1, U5, V1, V5)
  - 2 concentric circular cake layers via `circular_tiered_profile()` (R1=47.5, R2=33.0 mm)
  - Sparse 5x5 circular intersection graph (21 half-slots — 4 exterior corners omitted!)
  - Multi-depth BFS kinematic spanning tree in MuJoCo (`U5` mounted on `V2`, `V5` mounted on `U2`)
  - Mandatory 3D volumetric crossed-slice striped Birthday Candle & glowing flame at exact circle center (42, 42) mm!
"""

from popup_engine.schema import (
    BayonetHookSpec,
    CardDefinition,
    EnvelopeSpec,
    JoinerySpec,
    RenderProfile,
    SheetMeta,
    SliceSpec,
    circular_tiered_profile,
)

CENTER = 42.0
TIERS_RH = [
    (47.5, 26.0),  # Layer 1: 95.0 mm diameter circular pistachio-mint & dark-ganache base layer
    (33.0, 48.0),  # Layer 2: 66.0 mm diameter circular champagne-vanilla & raspberry-rose upper layer
]

# Mandatory 3D Pop-Up Striped Candle (z=48..72) + Sculpted Teardrop Flame (z=72..86) at exact circle center!
_CANDLE_TOPPER_HALF = [
    (5.5, 48.0), (5.5, 72.0),
    (4.0, 75.0), (4.5, 79.0), (2.2, 83.5), (0.0, 86.0),
]


def _make_circular_slice(
    family: str,
    index: int,
    code: str,
    name: str,
    short_label: str,
    grid_pos_mm: float,
    sheet_num: int,
    sheet_origin_mm,
    base_hooks=None,
    corbel_ext_mm: float = 0.0,
    corbel_z_min_mm: float = 0.0,
    s_start_override=None,
    s_end_override=None,
    mass_kg: float = 0.0020,
) -> SliceSpec:
    s0, length, prof = circular_tiered_profile(
        center_mm=CENTER,
        grid_pos_mm=grid_pos_mm,
        tiers_rh=TIERS_RH,
        center_topper_half_xz=_CANDLE_TOPPER_HALF,
        s_start_override=s_start_override,
        s_end_override=s_end_override,
    )
    max_h = max(z for _, z in prof)
    return SliceSpec(
        family=family,
        index=index,
        code=code,
        name=name,
        short_label=short_label,
        grid_pos_mm=grid_pos_mm,
        s_start_mm=s0,
        length_mm=length,
        max_height_mm=max_h,
        top_profile_sz=prof,
        corbel_ext_mm=corbel_ext_mm,
        corbel_z_min_mm=corbel_z_min_mm,
        base_hooks=base_hooks or [],
        sheet_num=sheet_num,
        sheet_origin_mm=sheet_origin_mm,
        mass_kg=mass_kg,
    )


def get_card_definition() -> CardDefinition:
    joinery = JoinerySpec(
        half_slot_w_mm=1.00,
        base_slot_w_mm=0.80,
        base_slot_clearance_mm=0.80,
        hook_foot_w_mm=5.0,
        hook_depth_mm=6.5,
    )

    u_slices = [
        _make_circular_slice(
            "U", 1, "U1_rim_back", "U1: Rear Circular Cake Rim (Left Page Base Anchor)", "U1: Rear Rim",
            grid_pos_mm=0.0, sheet_num=3, sheet_origin_mm=(4.2, 32.0),
            base_hooks=[
                BayonetHookSpec("hook_U1_1", s_neck_start=28.0, neck_width=7.0),
                BayonetHookSpec("hook_U1_2", s_neck_start=49.0, neck_width=7.0),
            ],
            mass_kg=0.0016,
        ),
        _make_circular_slice(
            "U", 2, "U2_chord_back", "U2: Inner Rear Circular 2-Layer Chord", "U2: Inner Rear Chord",
            grid_pos_mm=26.0, sheet_num=3, sheet_origin_mm=(63.0, 82.0),
            corbel_ext_mm=5.0, corbel_z_min_mm=10.5, s_start_override=0.0, s_end_override=89.0,
            mass_kg=0.0022,
        ),
        _make_circular_slice(
            "U", 3, "U3_diam_candle", "U3: Center Circular Diameter & Pop-Up Candle (Blade A)", "U3: Diameter + Candle (A)",
            grid_pos_mm=42.0, sheet_num=3, sheet_origin_mm=(63.0, 158.0),
            corbel_ext_mm=5.5, corbel_z_min_mm=12.0, s_start_override=0.0, s_end_override=89.5,
            mass_kg=0.0025,
        ),
        _make_circular_slice(
            "U", 4, "U4_chord_front", "U4: Inner Front Circular 2-Layer Chord", "U4: Inner Front Chord",
            grid_pos_mm=58.0, sheet_num=4, sheet_origin_mm=(63.0, 82.0),
            corbel_ext_mm=5.0, corbel_z_min_mm=10.5, s_start_override=0.0, s_end_override=89.0,
            mass_kg=0.0022,
        ),
        _make_circular_slice(
            "U", 5, "U5_rim_front", "U5: Front Circular Cake Rim", "U5: Front Rim",
            grid_pos_mm=84.0, sheet_num=3, sheet_origin_mm=(120.2, 32.0),
            mass_kg=0.0014,
        ),
    ]

    v_slices = [
        _make_circular_slice(
            "V", 1, "V1_rim_left", "V1: Left Circular Cake Rim (Right Page Base Anchor)", "V1: Left Rim",
            grid_pos_mm=0.0, sheet_num=4, sheet_origin_mm=(4.2, 32.0),
            base_hooks=[
                BayonetHookSpec("hook_V1_1", s_neck_start=28.0, neck_width=7.0),
                BayonetHookSpec("hook_V1_2", s_neck_start=49.0, neck_width=7.0),
            ],
            mass_kg=0.0016,
        ),
        _make_circular_slice(
            "V", 2, "V2_chord_left", "V2: Inner Left Circular 2-Layer Chord", "V2: Inner Left Chord",
            grid_pos_mm=26.0, sheet_num=4, sheet_origin_mm=(63.0, 158.0),
            corbel_ext_mm=5.0, corbel_z_min_mm=10.5, s_start_override=0.0, s_end_override=89.0,
            mass_kg=0.0022,
        ),
        _make_circular_slice(
            "V", 3, "V3_diam_candle", "V3: Center Circular Diameter & Pop-Up Candle (Blade B)", "V3: Diameter + Candle (B)",
            grid_pos_mm=42.0, sheet_num=5, sheet_origin_mm=(14.5, 32.0),
            corbel_ext_mm=5.5, corbel_z_min_mm=12.0, s_start_override=0.0, s_end_override=89.5,
            mass_kg=0.0025,
        ),
        _make_circular_slice(
            "V", 4, "V4_chord_right", "V4: Inner Right Circular 2-Layer Chord", "V4: Inner Right Chord",
            grid_pos_mm=58.0, sheet_num=5, sheet_origin_mm=(115.0, 56.0),
            corbel_ext_mm=5.0, corbel_z_min_mm=10.5, s_start_override=0.0, s_end_override=89.0,
            mass_kg=0.0022,
        ),
        _make_circular_slice(
            "V", 5, "V5_rim_right", "V5: Right Circular Cake Rim", "V5: Right Rim",
            grid_pos_mm=84.0, sheet_num=4, sheet_origin_mm=(120.2, 32.0),
            mass_kg=0.0014,
        ),
    ]

    sheets = [
        SheetMeta(3, "sheet_03_circular_U1_U2_U3_U5.png",
                  "CIRCULAR CAKE U1, U2, U3 & U5 \u2014 Rims & Candle Blade A",
                  "Sheet 3: U1, U2, U3, U5"),
        SheetMeta(4, "sheet_04_circular_U4_V1_V2_V5.png",
                  "CIRCULAR CAKE U4, V1, V2 & V5 \u2014 Chords & Outer Rims",
                  "Sheet 4: U4, V1, V2, V5"),
        SheetMeta(5, "sheet_05_circular_V3_V4_and_guide.png",
                  "CIRCULAR CAKE V3 & V4 \u2014 Candle Blade B & Guide",
                  "Sheet 5: V3, V4 & Guide", include_assembly_guide=True, guide_box_y0_mm=138.0),
    ]

    guide_steps = [
        ("STEP 1 — ANCHOR CIRCULAR BASE RIMS U1 & V1 ONTO SHEET 1 (ZERO WING CURLING!)",
         "Cut all 10 flat circular-chord slices, 21 magenta 1.0 mm half-slots (all callouts sit outside cut lines!), and 4 base slots."),
        ("", "Score ONLY the 4 bottom fold lines on U1 & V1's Bayonet L-Hooks. On Sheet 1 (clean celebration doily spread):"),
        ("", "  \u2022 Right-of-spine pair (12.8 mm) = U1-1 & U1-2  |  Left-of-spine pair (12.8 mm) = V1-1 & V1-2."),
        ("", "Drop U1 & V1 flat into their slots, slide +5 mm away from the spine to lock, and fold hook feet flat underneath."),
        ("STEP 2 — SLIDE THE 8 UPPER CIRCULAR CHORDS & CANDLE TOGETHER (15 SECONDS!)",
         "Stand U2, U3 (Candle Blade A), U4 & U5 upright; lower V2, V3 (Candle Blade B), V4 & V5 straight DOWN into the 15 interior slots."),
        ("", "Concentric chords form a true 95 mm round 2-layer cake crowned by the 3D crossed-slice Candle & Flame at U3 \u00d7 V3!"),
        ("STEP 3 — GRAVITY-DROP THE 8-SLICE CIRCULAR CAKE ONTO U1 + V1",
         "Lower the pre-slid circular cake STRAIGHT DOWN onto U1 + V1 until all 6 corbel half-slots (\u2191V1 / \u2191U1) seat flush."),
        ("", "Once seated, the 21-slot circular sliceform positively prevents U1 and V1 from ever sliding out of their bayonet slots!"),
        ("OUTER COVER SLEEVE (SHEET 2)",
         "Mountain-fold Sheet 2. Tuck Sheet 1's corners into the 4 corner pocket slits (100% glue-free), or staple/bond outer border."),
    ]

    render_profile = RenderProfile(
        banner_title="CIRCULAR 2-LAYER BIRTHDAY CAKE & CANDLE  \u00b7  Zero-Bend 180\u00b0 5\u00d75 Circular Sliceform",
        banner_subtitle="\u201cMake a Wish! 2 Concentric Circular Cake Layers + 3D Pop-Up Candle\u201d  \u2014  ISO A4 Edition",
        cutout_subtitle="CIRCULAR 2-LAYER CAKE & CANDLE  \u00b7  Zero-Bend 180\u00b0 5\u00d75 Circular Sliceform  \u00b7  ISO A4",
        pdf_filename="Circular_Birthday_Cake_A4_Print_Kit.pdf",
        video_filename="birthday_cake_circular_animation.mp4",
        hero_lookat_m=(0.0, 0.022, 0.034),
        hero_distance_m=0.31,
        corner_distance_m=0.34,
        aerial_lookat_m=(0.0, 0.016, 0.012),
        aerial_distance_m=0.43,
        low_distance_m=0.25,
        fold_lookat_m=(0.0, 0.012, 0.040),
        fold_distance_m=0.39,
        view_titles={
            "hero": "Square-On Circular Cake & Candle Hero (180\u00b0)",
            "se34": "Classic 3/4 Round Cake Perspective",
            "ne34": "Side 3/4 Circular Layers & Candle",
            "rear": "Rear 3/4 Circular Elevation (360\u00b0)",
            "aerial": "Aerial Plan: 5\u00d75 Circular Footprint & Candle",
            "low": "Low Patisserie Platter-to-Flame View",
            "side": "Square-On Side Circular Profile",
        },
    )

    return CardDefinition(
        card_id="birthday_cake_circular",
        design_name="Circular-Base 2-Layer Birthday Cake & Pop-Up Candle \u2014 Zero-Bend 180\u00b0 5x5 Circular Sliceform",
        citation_ref="Patisserie Circular Cake Edition",
        citation_lines=["Make a wish and blow out the candle!", "Celebrate every bright circle around the sun!"],
        origin_y_mm=-36.0,
        beta_deg=45.0,
        u_slices=u_slices,
        v_slices=v_slices,
        sheets=sheets,
        render_profile=render_profile,
        envelope=EnvelopeSpec(),
        joinery=joinery,
        assembly_guide_steps=guide_steps,
    )
