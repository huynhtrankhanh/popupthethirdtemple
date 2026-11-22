"""Declarative CardDefinition: Smooth 360° Round 2-Layer Birthday Cake & Round Pop-Up Candle (`deformable_cylinders_180`).

Exercises the upgraded multi-card `popup_engine/` deformable elastic-shell infrastructure:
  - True MuJoCo 4.0 `<flexcomp type="mesh" dim="2">` + `<elasticity elastic2d="both"/>` curved cardstock cylinders
  - 2 smooth concentric round cake layers (Ø 84 mm drum / Ø 93 mm overhanging top disc + Ø 58 mm drum / Ø 67 mm overhanging top disc)
  - Mandatory smooth round Ø 13 mm deformable striped Birthday Candle + sculpted glowing teardrop flame
  - 100% glue-free assembly via vertical 1.00 mm drum slit-locks + zero-curl Bayonet L-Hooks + internal parallelogram stabilizers
  - Folds completely flat inside ISO A5 with ZERO virtual gears and ZERO engineering text on visible cut-out structures!
"""

from popup_engine.schema import (
    CardDefinition,
    CylinderLayerSpec,
    EnvelopeSpec,
    FlameTopperSpec,
    JoinerySpec,
    RenderProfile,
    SheetMeta,
)


def get_card_definition() -> CardDefinition:
    joinery = JoinerySpec(
        half_slot_w_mm=1.00,
        base_slot_w_mm=0.80,
        base_slot_clearance_mm=0.80,
        hook_foot_w_mm=5.0,
        hook_depth_mm=6.0,
    )

    layers = [
        CylinderLayerSpec(
            index=1,
            code="C1_base_drum",
            name="Layer 1: Pistachio-Mint & Ganache Round Cake Drum",
            short_label="C1: Base Drum",
            radius_mm=42.0,
            z_bottom_mm=0.0,
            height_mm=26.0,
            band_sheet_num=3,
            band_L_origin_mm=(12.0, 42.0),
            band_R_origin_mm=(12.0, 92.0),
            slit_overlap_mm=5.0,
            band_hook_neck_mm=6.0,
            band_hook_foot_mm=5.0,
            band_hook_depth_mm=6.0,
            disc_code="D1_base_top",
            disc_name="D1: Layer 1 Circular Ganache Top Disc (Overhang)",
            disc_short_label="D1: Layer 1 Top",
            disc_radius_mm=46.5,
            disc_sheet_num=4,
            disc_center_mm=(62.0, 88.0),
            stabilizer_x_mm=11.5,
            stabilizer_width_mm=16.0,
            stabilizer_hook_neck_mm=4.5,
            stabilizer_hook_foot_mm=4.5,
            stabilizer_sheet_num=3,
            stab_L_origin_mm=(12.0, 232.0),
            stab_R_origin_mm=(40.0, 232.0),
            flex_nu=21,
            flex_nv=5,
            young_pa=2.0e6,
            mass_kg=0.0020,
        ),
        CylinderLayerSpec(
            index=2,
            code="C2_upper_drum",
            name="Layer 2: Champagne-Vanilla & Berry Round Cake Drum",
            short_label="C2: Upper Drum",
            radius_mm=29.0,
            z_bottom_mm=26.0,
            height_mm=22.0,
            band_sheet_num=3,
            band_L_origin_mm=(12.0, 142.0),
            band_R_origin_mm=(12.0, 188.0),
            slit_overlap_mm=5.0,
            band_hook_neck_mm=6.0,
            band_hook_foot_mm=5.0,
            band_hook_depth_mm=6.0,
            disc_code="D2_upper_top",
            disc_name="D2: Layer 2 Circular Berry-Glaze Top Disc (Overhang)",
            disc_short_label="D2: Layer 2 Top",
            disc_radius_mm=33.5,
            disc_sheet_num=4,
            disc_center_mm=(158.0, 88.0),
            stabilizer_x_mm=18.5,
            stabilizer_width_mm=14.0,
            stabilizer_hook_neck_mm=4.5,
            stabilizer_hook_foot_mm=4.5,
            stabilizer_sheet_num=3,
            stab_L_origin_mm=(68.0, 234.0),
            stab_R_origin_mm=(96.0, 234.0),
            flex_nu=17,
            flex_nv=5,
            young_pa=2.0e6,
            mass_kg=0.0014,
        ),
        CylinderLayerSpec(
            index=3,
            code="C3_candle_drum",
            name="Layer 3: Round Candy-Striped Pop-Up Candle",
            short_label="C3",
            radius_mm=6.5,
            z_bottom_mm=48.0,
            height_mm=24.0,
            band_sheet_num=3,
            band_L_origin_mm=(126.0, 142.0),
            band_R_origin_mm=(166.0, 142.0),
            slit_overlap_mm=5.0,
            band_hook_neck_mm=4.5,
            band_hook_foot_mm=4.5,
            band_hook_depth_mm=6.0,
            disc_code=None,
            disc_radius_mm=0.0,
            stabilizer_x_mm=0.0,
            flex_nu=13,
            flex_nv=5,
            young_pa=1.5e6,
            mass_kg=0.0005,
        ),
    ]

    flame = FlameTopperSpec(
        code="F1_candle_flame",
        name="F1: Sculpted Glowing Candle Flame & Center Stem",
        short_label="F1: Candle Flame",
        z_bottom_mm=72.0,
        height_mm=15.0,
        width_mm=10.0,
        stem_height_mm=24.0,
        sheet_num=3,
        sheet_origin_mm=(146.0, 186.0),
    )

    sheets = [
        SheetMeta(
            3,
            "sheet_03_curved_cake_drums_candle_flame.png",
            "ROUND CAKE DRUMS C1–C3, FLAME & STRUTS",
            "Sheet 3: Curved Bands & Flame",
        ),
        SheetMeta(
            4,
            "sheet_04_circular_cake_tops_and_guide.png",
            "CIRCULAR CAKE TOPS D1 & D2 + GUIDE",
            "Sheet 4: Round Tops & Guide",
            include_assembly_guide=True,
            guide_box_y0_mm=144.0,
        ),
    ]

    guide_steps = [
        ("STEP 1 — CURL & LOCK THE 3 ROUND DRUMS (100% GLUE-FREE VERTICAL SLIT-LOCKS!)",
         "Cut out bands C1(L/R), C2(L/R), C3(L/R), stabilizers S1/S2, circular tops D1 & D2, and Flame F1."),
        ("", "Gently curve each band pair around a pen/bottle, then slide the magenta 1.0 mm vertical end slits together (↓L into ↑R)"),
        ("", "to form 3 smooth 360° cylinders: Ø 84 mm Base (C1), Ø 58 mm Upper Tier (C2), and Ø 13 mm Round Candle (C3)!"),
        ("STEP 2 — SNAP LAYERS TOGETHER WITH ZERO-CURL BAYONET L-HOOKS",
         "Score the blue valley crease across the center of D1 & D2, and score ONLY the Bayonet L-Hook hinge lines."),
        ("", "Anchor C1 + hidden inner struts S1 into Sheet 1's 4 base slots, then snap D1 onto their top hooks (fold feet flat)."),
        ("", "Repeat for Layer 2 (C2 + S2 between D1 & D2), snap the round Candle C3 into D2, and slip Flame F1 into C3's center!"),
        ("STEP 3 — SLIDE INTO OUTER COVER SLEEVE (SHEET 2) & TEST FOLD!",
         "Mountain-fold Sheet 2 and tuck Sheet 1's corners into the 4 corner pocket slits. Close the card: all 3 elastic"),
        ("", "round drums flatten smoothly inside ISO A5, then spring back into a lush 360° round 2-layer cake at 180°!"),
    ]

    render_profile = RenderProfile(
        banner_title="SMOOTH ROUND 2-LAYER BIRTHDAY CAKE & CANDLE  \u00b7  MuJoCo 4.0 Deformable Cylinders",
        banner_subtitle="\u201cMake a Wish! 360\u00b0 Elastic-Shell Round 2-Layer Cake + Round Pop-Up Candle\u201d  \u2014  ISO A4 Edition",
        cutout_subtitle="SMOOTH ROUND 2-LAYER CAKE & CANDLE  \u00b7  180\u00b0 Deformable Cylinders (Glue-Free)  \u2014  ISO A4",
        pdf_filename="Circular_Birthday_Cake_A4_Print_Kit.pdf",
        video_filename="birthday_cake_circular_animation.mp4",
        hero_lookat_m=(0.0, 0.0, 0.036),
        hero_distance_m=0.29,
        corner_distance_m=0.31,
        aerial_lookat_m=(0.0, 0.0, 0.014),
        aerial_distance_m=0.41,
        low_distance_m=0.24,
        fold_lookat_m=(0.0, 0.0, 0.044),
        fold_distance_m=0.36,
        view_titles={
            "hero": "Square-On Round Cake & Candle Hero (180\u00b0)",
            "se34": "Classic 3/4 Smooth Round Perspective",
            "ne34": "Opposite 3/4 Frosted Tiers & Candle",
            "rear": "Rear 3/4 360\u00b0 Round Elevation",
            "aerial": "Aerial Plan: True Circular Cake Tops & Flame",
            "low": "Low Patisserie Platter-to-Flame View",
            "side": "Square-On Side Round Profile",
        },
    )

    return CardDefinition(
        card_id="birthday_cake_circular",
        design_name="Smooth 360° Round 2-Layer Birthday Cake & Round Pop-Up Candle \u2014 Deformable Cylinders 180°",
        citation_ref="Patisserie Smooth Round Cake Edition",
        citation_lines=["Make a wish and blow out the candle!", "Celebrate every bright circle around the sun!"],
        origin_y_mm=0.0,
        beta_deg=0.0,
        mechanism_type="deformable_cylinders_180",
        cylinder_layers=layers,
        flame_topper=flame,
        sheets=sheets,
        render_profile=render_profile,
        envelope=EnvelopeSpec(),
        joinery=joinery,
        assembly_guide_steps=guide_steps,
    )
