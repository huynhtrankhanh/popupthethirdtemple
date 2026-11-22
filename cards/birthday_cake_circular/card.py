"""Declarative CardDefinition: Smooth 360° Round 2-Layer Birthday Cake & Round Pop-Up Candle (`deformable_cylinders_180`).

Zero-penetration Nested Parallelogram Valley-Disc Deformable Cylinder architecture:
  - True MuJoCo 4.0 `<flexcomp type="mesh" dim="2">` + `<elasticity elastic2d="both"/>` curved cardstock cylinders
  - 2 smooth concentric round cake layers (Ø 54 mm Layer 1 + Ø 36 mm Layer 2) with recessed circular valley-folded tops
  - Mandatory smooth round Ø 11 mm deformable striped Birthday Candle + physically slit-locked glowing teardrop flame
  - 100% EXACT 0.000 mm / 0.00° tab-to-slot registration across every cylinder-to-disc and disc-to-cylinder joint
  - Nested Russian-doll X-stacking (page | C1 | D1 | C2 | D2 | C3 | F1) -> ZERO disc-cylinder slicing & ZERO cover penetration!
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
        half_slot_w_mm=1.15,
        base_slot_w_mm=0.95,
        base_slot_clearance_mm=0.80,
        hook_foot_w_mm=4.0,
        hook_depth_mm=5.5,
    )

    layers = [
        CylinderLayerSpec(
            index=1,
            code="C1_base_drum",
            name="Layer 1: Pistachio-Mint & Ganache Round Cake Drum",
            short_label="C1: Base Drum",
            radius_mm=27.0,
            z_bottom_mm=0.40,
            height_mm=24.5,
            band_sheet_num=3,
            band_L_origin_mm=(16.0, 40.0),
            band_R_origin_mm=(16.0, 86.0),
            slit_overlap_mm=5.0,
            band_hook_neck_mm=4.0,
            band_hook_foot_mm=4.0,
            band_hook_depth_mm=5.5,
            disc_code="D1_base_top",
            disc_name="D1: Layer 1 Circular Ganache Top Disc (Valley Fold)",
            disc_short_label="D1: Layer 1 Top",
            disc_radius_mm=26.5,
            disc_seat_h_mm=19.5,
            disc_sheet_num=4,
            disc_center_mm=(60.0, 86.0),
            stabilizer_x_mm=0.0,
            flex_nu=19,
            flex_nv=5,
            young_pa=0.90e6,
            mass_kg=0.0018,
        ),
        CylinderLayerSpec(
            index=2,
            code="C2_upper_drum",
            name="Layer 2: Champagne-Vanilla & Berry Round Cake Drum",
            short_label="C2: Upper Drum",
            radius_mm=18.0,
            z_bottom_mm=20.25,
            height_mm=21.0,
            band_sheet_num=3,
            band_L_origin_mm=(16.0, 134.0),
            band_R_origin_mm=(16.0, 178.0),
            slit_overlap_mm=5.0,
            band_hook_neck_mm=4.0,
            band_hook_foot_mm=4.0,
            band_hook_depth_mm=5.5,
            disc_code="D2_upper_top",
            disc_name="D2: Layer 2 Circular Berry-Glaze Top Disc (Valley Fold)",
            disc_short_label="D2: Layer 2 Top",
            disc_radius_mm=17.5,
            disc_seat_h_mm=16.0,
            disc_sheet_num=4,
            disc_center_mm=(148.0, 86.0),
            stabilizer_x_mm=0.0,
            flex_nu=15,
            flex_nv=5,
            young_pa=0.35e6,
            mass_kg=0.0011,
        ),
        CylinderLayerSpec(
            index=3,
            code="C3_candle_drum",
            name="Layer 3: Round Candy-Striped Pop-Up Candle",
            short_label="C3",
            radius_mm=7.0,
            z_bottom_mm=36.60,
            height_mm=20.0,
            band_sheet_num=3,
            band_L_origin_mm=(120.0, 40.0),
            band_R_origin_mm=(160.0, 40.0),
            slit_overlap_mm=5.0,
            band_hook_neck_mm=3.5,
            band_hook_foot_mm=4.0,
            band_hook_depth_mm=5.5,
            disc_code=None,
            disc_radius_mm=0.0,
            stabilizer_x_mm=0.0,
            flex_nu=11,
            flex_nv=5,
            young_pa=0.55e6,
            mass_kg=0.00032,
        ),
    ]

    flame = FlameTopperSpec(
        code="F1_candle_flame",
        name="F1: Hidden Central Spine Core & Glowing Candle Flame",
        short_label="F1: Core & Flame",
        z_bottom_mm=56.60,
        height_mm=12.0,
        width_mm=13.0,
        stem_height_mm=56.6,
        sheet_num=3,
        sheet_origin_mm=(142.0, 96.0),
    )

    sheets = [
        SheetMeta(
            3,
            "sheet_03_curved_cake_drums_candle_flame.png",
            "ROUND CAKE DRUMS C1–C3 & CENTRAL FLAME CORE",
            "Sheet 3: Curved Bands & Core",
        ),
        SheetMeta(
            4,
            "sheet_04_circular_cake_tops_and_guide.png",
            "CIRCULAR CAKE TOPS D1 & D2 + GUIDE",
            "Sheet 4: Round Tops & Guide",
            include_assembly_guide=True,
            guide_box_y0_mm=138.0,
        ),
    ]

    guide_steps = [
        ("STEP 1 — ROLL & MOUNT BASE DRUM C1 + CIRCULAR TOP D1",
         "Cut bands C1–C3 (L/R), circular tops D1 & D2, Core + Flame F1, Sheet 1's slots/tabs & Sheet 2's 4 border slots."),
        ("", "Roll C1(L) & C1(R) gently into curves and slide C1(R) straight DOWN into C1(L)'s end slits (\u2193R into \u2191L) -> \u00d8 54 mm drum."),
        ("", "Align C1 shifted 4 mm toward bottom of Sheet 1, drop straight in, slide +4 mm forward & fold C1's 2 feet 90° flat under Sheet 1."),
        ("", "Score D1's BLUE valley crease, unfold flat, align -11° CW over C1's open top chutes, drop straight in & twist +11° CCW to lock!"),
        ("STEP 2 — STACK TIER C2, TOP D2, CANDLE C3 & LOCK CORE F1",
         "Roll & slit-lock C2 (\u00d8 36 mm); drop into D1 shifted -4 mm & slide +4 mm (flat keyed hooks, no fold). Pre-crease D2, drop -16° & twist +16°."),
        ("", "Roll & slit-lock C3 (\u00d8 14 mm); drop into D2 shifted -4 mm & slide +4 mm (flat hooks)."),
        ("", "Align Core F1 shifted -4 mm, drop straight DOWN through C3 -> D2 -> D1 -> Sheet 1, slide +4 mm to catch D1 & D2 & fold F1's foot 90° flat!"),
        ("STEP 3 — LOCK OUTER COVER SLEEVE (SHEET 2) & TEST FOLD!",
         "Fold Sheet 1's 4 border tabs 90° down; mountain-crease Sheet 2 & unfold flat. Align Sheet 2 shifted 4 mm UP beneath Sheet 1,"),
        ("", "raise straight onto all 4 tabs, slide 4 mm DOWN & fold all 4 feet 90° flat! Your card now folds flat and springs into a 360° cake!"),
    ]

    render_profile = RenderProfile(
        banner_title="SMOOTH ROUND 2-LAYER BIRTHDAY CAKE & CANDLE  \u00b7  180\u00b0 3D Pop-Up Card",
        banner_subtitle="\u201cMake a Wish! Smooth 360\u00b0 Round 2-Layer Cake + Round Pop-Up Candle\u201d  \u2014  ISO A4 Edition",
        cutout_subtitle="SMOOTH ROUND 2-LAYER CAKE & CANDLE  \u00b7  180\u00b0 3D Pop-Up Card (Glue-Free)  \u2014  ISO A4",
        pdf_filename="Circular_Birthday_Cake_A4_Print_Kit.pdf",
        video_filename="birthday_cake_circular_animation.mp4",
        hero_lookat_m=(0.0, 0.0, 0.028),
        hero_distance_m=0.23,
        corner_distance_m=0.25,
        aerial_lookat_m=(0.0, 0.0, 0.010),
        aerial_distance_m=0.38,
        low_distance_m=0.19,
        fold_lookat_m=(0.0, 0.0, 0.056),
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
