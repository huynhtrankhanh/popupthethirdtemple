"""Declarative CardDefinition: Smooth 360° Round 2-Layer Birthday Cake & Round Pop-Up Candle (`deformable_cylinders_180`).

Zero-penetration Disjoint-Z Mountain-Disc Deformable Cylinder architecture:
  - True MuJoCo 4.0 `<flexcomp type="mesh" dim="2">` + `<elasticity elastic2d="both"/>` curved cardstock cylinders
  - 2 smooth concentric round cake layers (Ø 54 mm Layer 1 + Ø 36 mm Layer 2) with flush circular mountain-folded tops
  - Mandatory smooth round Ø 11 mm deformable striped Birthday Candle + physically slit-locked glowing teardrop flame
  - 100% DISJOINT vertical stacking during folding (C1: 27–47, D1: 47–74, C2: 74–90, D2: 90–107, C3: 107–124, F1: 124–136 mm)
  - ZERO cylinder-through-disc slicing and ZERO cover/envelope penetration (min_cover_clearance > +0.5 mm at every angle!)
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
            height_mm=20.0,
            band_sheet_num=3,
            band_L_origin_mm=(16.0, 44.0),
            band_R_origin_mm=(16.0, 92.0),
            slit_overlap_mm=5.0,
            band_hook_neck_mm=4.0,
            band_hook_foot_mm=4.0,
            band_hook_depth_mm=5.5,
            disc_code="D1_base_top",
            disc_name="D1: Layer 1 Circular Ganache Top Disc (Mountain Fold)",
            disc_short_label="D1: Layer 1 Top",
            disc_radius_mm=27.0,
            disc_sheet_num=4,
            disc_center_mm=(62.0, 86.0),
            stabilizer_x_mm=0.0,
            flex_nu=19,
            flex_nv=5,
            young_pa=1.5e6,
            mass_kg=0.0016,
        ),
        CylinderLayerSpec(
            index=2,
            code="C2_upper_drum",
            name="Layer 2: Champagne-Vanilla & Berry Round Cake Drum",
            short_label="C2: Upper Drum",
            radius_mm=18.0,
            z_bottom_mm=20.40,
            height_mm=16.0,
            band_sheet_num=3,
            band_L_origin_mm=(16.0, 144.0),
            band_R_origin_mm=(16.0, 188.0),
            slit_overlap_mm=5.0,
            band_hook_neck_mm=4.0,
            band_hook_foot_mm=4.0,
            band_hook_depth_mm=5.5,
            disc_code="D2_upper_top",
            disc_name="D2: Layer 2 Circular Berry-Glaze Top Disc (Mountain Fold)",
            disc_short_label="D2: Layer 2 Top",
            disc_radius_mm=18.0,
            disc_sheet_num=4,
            disc_center_mm=(148.0, 86.0),
            stabilizer_x_mm=0.0,
            flex_nu=15,
            flex_nv=5,
            young_pa=0.45e6,
            mass_kg=0.0010,
        ),
        CylinderLayerSpec(
            index=3,
            code="C3_candle_drum",
            name="Layer 3: Round Candy-Striped Pop-Up Candle",
            short_label="C3",
            radius_mm=5.5,
            z_bottom_mm=36.40,
            height_mm=17.0,
            band_sheet_num=3,
            band_L_origin_mm=(124.0, 44.0),
            band_R_origin_mm=(162.0, 44.0),
            slit_overlap_mm=5.0,
            band_hook_neck_mm=4.0,
            band_hook_foot_mm=4.0,
            band_hook_depth_mm=5.5,
            disc_code=None,
            disc_radius_mm=0.0,
            stabilizer_x_mm=0.0,
            flex_nu=11,
            flex_nv=5,
            young_pa=0.40e6,
            mass_kg=0.00025,
        ),
    ]

    flame = FlameTopperSpec(
        code="F1_candle_flame",
        name="F1: Sculpted Glowing Candle Flame & Slit-Locked Stem",
        short_label="F1: Candle Flame",
        z_bottom_mm=53.40,
        height_mm=11.5,
        width_mm=9.0,
        stem_height_mm=17.0,
        sheet_num=3,
        sheet_origin_mm=(142.0, 108.0),
    )

    sheets = [
        SheetMeta(
            3,
            "sheet_03_curved_cake_drums_candle_flame.png",
            "ROUND CAKE DRUMS C1–C3 & SLIT-LOCKED FLAME",
            "Sheet 3: Curved Bands & Flame",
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
        ("STEP 1 — CURL & LOCK THE 3 SMOOTH ROUND DRUMS (100% GLUE-FREE!)",
         "Cut out bands C1(L/R), C2(L/R), C3(L/R), circular tops D1 & D2, and Flame F1."),
        ("", "Gently roll each band pair into a curve and slide the magenta 1.0 mm vertical end slits together (↓L into ↑R)"),
        ("", "to form 3 smooth 360° cylinders: Ø 54 mm Base (C1), Ø 36 mm Upper Tier (C2), and Ø 11 mm Round Candle (C3)!"),
        ("STEP 2 — MOUNTAIN-SCORE TOPS D1 & D2 AND SNAP BAYONET L-HOOKS",
         "Score the GREEN dash-dot MOUNTAIN crease across the center of D1 & D2 (upward peak prevents any disc slicing!)."),
        ("", "Snap C1's bottom hooks into Sheet 1 and fold its top hooks inward into D1's outer slots."),
        ("", "Anchor C2's back seam hooks into D1 beside the mountain peak, cap with D2, anchor C3 on D2, and slide Flame F1 into C3's back slit!"),
        ("STEP 3 — SLIDE INTO OUTER COVER SLEEVE (SHEET 2) & TEST FOLD!",
         "Mountain-fold Sheet 2 and tuck Sheet 1's corners into the 4 corner pocket slits. Close the card: every tier stacks"),
        ("", "disjointly in height (C1 → D1 → C2 → D2 → C3 → F1) completely inside the A5 covers with ZERO penetration!"),
    ]

    render_profile = RenderProfile(
        banner_title="SMOOTH ROUND 2-LAYER BIRTHDAY CAKE & CANDLE  \u00b7  MuJoCo 4.0 Deformable Cylinders",
        banner_subtitle="\u201cMake a Wish! Disjoint-Z Elastic-Shell Round 2-Layer Cake + Round Candle\u201d  \u2014  ISO A4 Edition",
        cutout_subtitle="SMOOTH ROUND 2-LAYER CAKE & CANDLE  \u00b7  180\u00b0 Deformable Cylinders (Glue-Free)  \u2014  ISO A4",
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
