"""Declarative CardDefinition: 3-Tier Birthday Cake + 3D Pop-Up Candle (Zero-Bend 180° 3x3 Sliceform).

Tests the uniform `popup_engine/` abstraction on a completely different architecture:
  - Grid: 3x3 (6 flat slices, 8 zero-bend half-slots, 4 bayonet L-hooks) vs Third Temple's 5x4 (9 slices, 19 half-slots)
  - Sheets: 4 total A4 sheets vs Third Temple's 5 A4 sheets
  - Central Pop-Up 3D Candle: U2 & V2 interlock orthogonally at the exact cake center (38, 38) mm,
    raising a 34 mm tall striped birthday candle & sculpted glowing flame above the 3rd tier (z = 56 -> 90 mm)!
"""

from popup_engine.schema import (
    BayonetHookSpec,
    CardDefinition,
    EnvelopeSpec,
    JoinerySpec,
    RenderProfile,
    SheetMeta,
    SliceSpec,
    mirror_right_profile,
)

L_CAKE = 76.0  # Symmetric square 76 x 76 mm 3-tier birthday cake (center at s = 38.0 mm)

# Outer slices (U1, U3, V1, V3): 2-tier scalloped frosting elevation (bottom 24mm + middle 42mm)
_OUTER_CAKE_PROFILE = mirror_right_profile([
    (38.0, 24.0), (26.0, 24.0), (26.0, 42.0), (0.0, 42.0),
], L_CAKE)

# Center slices (U2, V2): 3-tier birthday cake (24 -> 42 -> 56mm) + 3D Pop-Up Striped Candle (56 -> 76mm) + Flame (76 -> 90mm)!
# Every flame corner angle >= 80° and every edge >= 3.3 mm -> passes CHECK_03 cleanly!
_CENTER_CANDLE_PROFILE = mirror_right_profile([
    (38.0, 24.0),
    (27.0, 24.0), (27.0, 42.0),
    (16.0, 42.0), (16.0, 56.0),
    (5.5, 56.0), (5.5, 76.0),       # 11.0 mm wide striped candle shaft!
    (4.0, 79.0), (4.5, 83.0), (2.2, 87.5), (0.0, 90.0),  # Sculpted teardrop glowing flame!
], L_CAKE)


def get_card_definition() -> CardDefinition:
    joinery = JoinerySpec(
        half_slot_w_mm=1.15,
        base_slot_w_mm=0.95,
        base_slot_clearance_mm=0.80,
        hook_foot_w_mm=5.0,
        hook_depth_mm=6.5,
    )

    u_slices = [
        SliceSpec(
            family="U", index=1, code="U1_cake_back",
            name="U1: Rear Frosted Cake Facade (Left Page Base Anchor)",
            short_label="U1: Cake Rear Tier",
            grid_pos_mm=0.0, s_start_mm=0.5, length_mm=L_CAKE - 0.5, max_height_mm=42.0,
            top_profile_sz=[(max(0.5, s), z) for (s, z) in _OUTER_CAKE_PROFILE],
            base_hooks=[
                BayonetHookSpec("hook_U1_1", s_neck_start=15.0, neck_width=8.0),
                BayonetHookSpec("hook_U1_2", s_neck_start=48.0, neck_width=8.0),
            ],
            sheet_num=3, sheet_origin_mm=(20.0, 32.0), mass_kg=0.0020,
        ),
        SliceSpec(
            family="U", index=2, code="U2_cake_candle_main",
            name="U2: 3-Tier Center Cake & Pop-Up Birthday Candle (Blade A)",
            short_label="U2: Cake + Candle (A)",
            grid_pos_mm=38.0, length_mm=L_CAKE, max_height_mm=90.0,
            top_profile_sz=_CENTER_CANDLE_PROFILE,
            corbel_ext_mm=5.5, corbel_z_min_mm=12.0,
            sheet_num=3, sheet_origin_mm=(68.0, 102.0), mass_kg=0.0024,
        ),
        SliceSpec(
            family="U", index=3, code="U3_cake_front",
            name="U3: Front Frosted Cake Facade",
            short_label="U3: Cake Front Tier",
            grid_pos_mm=68.0, length_mm=L_CAKE, max_height_mm=42.0,
            top_profile_sz=_OUTER_CAKE_PROFILE,
            corbel_ext_mm=5.5, corbel_z_min_mm=12.0,
            sheet_num=3, sheet_origin_mm=(114.0, 32.0), mass_kg=0.0018,
        ),
    ]

    v_slices = [
        SliceSpec(
            family="V", index=1, code="V1_cake_left",
            name="V1: Left Frosted Cake Side (Right Page Base Anchor)",
            short_label="V1: Cake Left Tier",
            grid_pos_mm=0.0, s_start_mm=0.5, length_mm=L_CAKE - 0.5, max_height_mm=42.0,
            top_profile_sz=[(max(0.5, s), z) for (s, z) in _OUTER_CAKE_PROFILE],
            base_hooks=[
                BayonetHookSpec("hook_V1_1", s_neck_start=15.0, neck_width=8.0),
                BayonetHookSpec("hook_V1_2", s_neck_start=48.0, neck_width=8.0),
            ],
            sheet_num=3, sheet_origin_mm=(20.0, 212.0), mass_kg=0.0020,
        ),
        SliceSpec(
            family="V", index=2, code="V2_cake_candle_cross",
            name="V2: 3-Tier Center Cake & Pop-Up Birthday Candle (Blade B)",
            short_label="V2: Cake + Candle (B)",
            grid_pos_mm=38.0, length_mm=L_CAKE, max_height_mm=90.0,
            top_profile_sz=_CENTER_CANDLE_PROFILE,
            corbel_ext_mm=5.5, corbel_z_min_mm=12.0,
            sheet_num=4, sheet_origin_mm=(68.0, 32.0), mass_kg=0.0024,
        ),
        SliceSpec(
            family="V", index=3, code="V3_cake_right",
            name="V3: Right Frosted Cake Side",
            short_label="V3: Cake Right Tier",
            grid_pos_mm=68.0, length_mm=L_CAKE, max_height_mm=42.0,
            top_profile_sz=_OUTER_CAKE_PROFILE,
            corbel_ext_mm=5.5, corbel_z_min_mm=12.0,
            sheet_num=3, sheet_origin_mm=(114.0, 212.0), mass_kg=0.0018,
        ),
    ]

    sheets = [
        SheetMeta(3, "sheet_03_slices_U1_U2_U3_V1_V3.png",
                  "PANELS U1\u2013U3, V1 & V3 \u2014 Cake Tiers & Candle Piece A",
                  "Sheet 3: U1-U3, V1, V3"),
        SheetMeta(4, "sheet_04_slice_V2_candle_and_guide.png",
                  "PANEL V2 \u2014 Pop-Up Candle Piece B & Assembly Guide",
                  "Sheet 4: V2 Candle & Guide", include_assembly_guide=True, guide_box_y0_mm=138.0),
    ]

    guide_steps = [
        ("STEP 1 — ANCHOR BASE PANELS U1 & V1 ONTO SHEET 1",
         "Cut all 6 flat panels, 8 magenta half-slots (all callouts sit outside cut lines), Sheet 1's 4 base slots & 4 outer tabs."),
        ("", "Score ONLY the dashed valley lines on U1, V1 & Sheet 1's 4 border tabs. On Sheet 1 (clean celebration spread):"),
        ("", "  \u2022 Right-of-spine slots (13.8 mm) = U1-1 & U1-2  |  Left-of-spine slots (13.8 mm) = V1-1 & V1-2."),
        ("", "Mount U1 first (align 5 mm toward spine, drop straight in, slide +5 mm away & fold feet 90° flat), then repeat for V1."),
        ("STEP 2 — SLIDE THE 4 UPPER CAKE & CANDLE PANELS TOGETHER",
         "Hold U2 (Candle Piece A) & U3 upright and slide V2 (Candle Piece B) & V3 straight DOWN one-by-one into the 4 half-slots."),
        ("", "The central U2 \u00d7 V2 interlock forms the full 3D Birthday Candle & Flame rising above the 3rd tier!"),
        ("STEP 3 — LOWER THE 4-PANEL CAKE & CANDLE ONTO U1 + V1",
         "Lower the pre-assembled 4-panel cake STRAIGHT DOWN onto U1 + V1 until all 4 outer half-slots (\u2191V1 / \u2191U1) seat flush."),
        ("", "Once seated, the interlocking frame keeps U1 and V1 securely locked in their base slots!"),
        ("STEP 4 — LOCK OUTER COVER SLEEVE (SHEET 2)",
         "Fold Sheet 1's 4 outer border tabs 90° down along their edge creases; mountain-crease Sheet 2 along its spine & unfold flat."),
        ("", "Align Sheet 2 shifted 4 mm DOWN beneath Sheet 1, raise straight onto all 4 tabs, slide 4 mm UP & fold all 4 feet 90° flat!"),
    ]

    render_profile = RenderProfile(
        banner_title="BIRTHDAY CAKE & POP-UP CANDLE  \u00b7  180\u00b0 3D Pop-Up Card",
        banner_subtitle="\u201cMake a Wish! Wishing you joy, light, and sweet celebrations!\u201d  \u2014  ISO A4 Pop-Up Edition",
        cutout_subtitle="BIRTHDAY CAKE & POP-UP CANDLE  \u00b7  180\u00b0 3D Pop-Up Card  \u00b7  ISO A4",
        pdf_filename="Birthday_Cake_Popup_Card_A4_Print_Kit.pdf",
        video_filename="birthday_cake_popup_animation.mp4",
        hero_lookat_m=(0.0, 0.022, 0.036),
        hero_distance_m=0.30,
        corner_distance_m=0.33,
        aerial_lookat_m=(0.0, 0.014, 0.012),
        aerial_distance_m=0.42,
        low_distance_m=0.24,
        fold_lookat_m=(0.0, 0.012, 0.042),
        fold_distance_m=0.38,
        view_titles={
            "hero": "Square-On Cake & Pop-Up Candle Hero (180\u00b0)",
            "se34": "Classic 3/4 Celebration Perspective",
            "ne34": "Side 3/4 Candle & Frosting View",
            "rear": "Rear 3/4 Cake Elevation (360\u00b0)",
            "aerial": "Aerial Plan: 3D Cake & Crossed Candle",
            "low": "Low Cake-Stand to Candle Flame View",
            "side": "Square-On Side Cake Elevation",
        },
    )

    return CardDefinition(
        card_id="birthday_cake",
        design_name="3-Tier Birthday Cake & Pop-Up Candle \u2014 Zero-Bend 180\u00b0 Orthogonal Sliceform Card",
        citation_ref="Happy Birthday Celebration Edition",
        citation_lines=["Make a wish and blow out the candle!", "Wishing you a joyful year ahead!"],
        origin_y_mm=-28.0,
        beta_deg=45.0,
        u_slices=u_slices,
        v_slices=v_slices,
        sheets=sheets,
        render_profile=render_profile,
        envelope=EnvelopeSpec(),
        joinery=joinery,
        assembly_guide_steps=guide_steps,
    )
