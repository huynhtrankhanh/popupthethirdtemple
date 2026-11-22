"""Declarative CardDefinition: The Third Temple — Zero-Bend 180° 5x4 Orthogonal Sliceform (Psalm 122:1 NRSVue)."""

from popup_engine.schema import (
    ArchHoleSpec,
    BayonetHookSpec,
    CardDefinition,
    EnvelopeSpec,
    JoinerySpec,
    RenderProfile,
    SheetMeta,
    SliceSpec,
    mirror_right_profile,
)

L_U = 104.0
L_V = 78.0

_V_OUTER_PROFILE = [
    (0.0, 48.0), (14.0, 48.0), (16.0, 44.0), (30.0, 44.0), (33.0, 34.0),
    (46.0, 34.0), (49.0, 33.6), (62.0, 33.6), (65.0, 24.0), (78.0, 24.0),
]
_V_INNER_PROFILE = [
    (0.0, 68.0), (13.0, 68.0), (15.0, 48.0), (26.0, 48.0), (29.0, 28.0),
    (45.0, 28.0), (48.0, 44.0), (60.0, 44.0), (63.0, 19.0), (78.0, 19.0),
]


def get_card_definition() -> CardDefinition:
    joinery = JoinerySpec(
        half_slot_w_mm=1.00,
        base_slot_w_mm=0.80,
        base_slot_clearance_mm=0.80,
        hook_foot_w_mm=5.0,
        hook_depth_mm=6.5,
    )

    u_slices = [
        SliceSpec(
            family="U", index=1, code="U1_sanctuary",
            name="U1: Inner Sanctuary (Heikhal & Holy of Holies)",
            short_label="U1: Sanctuary",
            grid_pos_mm=0.0, length_mm=L_U, max_height_mm=74.0,
            art_file="art_v3_tier1_sanctuary.png", plinth_add_mm=0.0,
            top_profile_sz=mirror_right_profile([
                (52.0, 50.0), (42.5, 50.0), (42.5, 45.0), (20.5, 45.0), (20.5, 74.0), (0.0, 74.0),
            ], L_U),
            base_hooks=[
                BayonetHookSpec("hook_U1_1", s_neck_start=14.0, neck_width=10.0),
                BayonetHookSpec("hook_U1_2", s_neck_start=74.0, neck_width=10.0),
            ],
            sheet_num=3, sheet_origin_mm=(53.0, 32.0), mass_kg=0.0028,
        ),
        SliceSpec(
            family="U", index=2, code="U2_porch",
            name="U2: Grand Porch (Ulam), Twin Pillars & Colonnade",
            short_label="U2: Grand Porch",
            grid_pos_mm=18.0, length_mm=L_U, max_height_mm=58.0,
            art_file="art_v3_tier2_porch.png", plinth_add_mm=3.0,
            top_profile_sz=mirror_right_profile([
                (52.0, 45.2), (19.5, 45.2), (19.5, 49.4), (0.0, 58.0),
            ], L_U),
            corbel_ext_mm=5.5, corbel_z_min_mm=12.0,
            holes=[
                ArchHoleSpec(46.7, 57.3, 5.2, 36.4, arched_top=True),
                ArchHoleSpec(24.0, 32.6, 5.2, 35.4, arched_top=True),
                ArchHoleSpec(71.4, 80.0, 5.2, 35.4, arched_top=True),
            ],
            sheet_num=3, sheet_origin_mm=(55.0, 124.0), mass_kg=0.0022,
        ),
        SliceSpec(
            family="U", index=3, code="U3_altar",
            name="U3: Great Horned Altar & Bronze Laver Pavilions",
            short_label="U3: Horned Altar",
            grid_pos_mm=36.0, length_mm=L_U, max_height_mm=48.0,
            art_file="art_v3_tier3_altar.png", plinth_add_mm=0.0,
            top_profile_sz=mirror_right_profile([
                (52.0, 30.0), (49.2, 30.0), (47.5, 34.5), (44.2, 38.0),
                (40.8, 39.8), (37.2, 38.0), (34.0, 34.5), (32.2, 30.0),
                (30.2, 30.0), (30.2, 23.0), (13.0, 23.0), (13.0, 36.2),
                (8.5, 36.2), (5.8, 35.0), (3.6, 43.2), (0.0, 48.0),
            ], L_U),
            corbel_ext_mm=5.5, corbel_z_min_mm=12.0,
            holes=[
                ArchHoleSpec(24.8, 31.0, 6.0, 16.5, arched_top=True),
                ArchHoleSpec(73.0, 79.2, 6.0, 16.5, arched_top=True),
            ],
            sheet_num=3, sheet_origin_mm=(55.0, 200.0), mass_kg=0.0022,
        ),
        SliceSpec(
            family="U", index=4, code="U4_east_gate",
            name="U4: Monumental East Gate (Sha'ar HaMizrah) & Ramparts",
            short_label="U4: East Gate",
            grid_pos_mm=54.0, length_mm=L_U, max_height_mm=46.0,
            art_file="art_v3_tier4_east_gate.png", plinth_add_mm=2.8,
            top_profile_sz=mirror_right_profile([
                (52.0, 33.6), (39.8, 33.6), (39.8, 26.2), (24.2, 26.2),
                (24.2, 46.0), (10.8, 46.0), (10.8, 39.0), (0.0, 39.0),
            ], L_U),
            corbel_ext_mm=5.5, corbel_z_min_mm=12.0,
            holes=[ArchHoleSpec(43.4, 60.6, 4.8, 30.8, arched_top=True)],
            sheet_num=4, sheet_origin_mm=(55.0, 32.0), mass_kg=0.0022,
        ),
        SliceSpec(
            family="U", index=5, code="U5_steps",
            name="U5: Grand Processional Steps & Pilgrim Balustrade",
            short_label="U5: Processional Steps",
            grid_pos_mm=70.0, length_mm=L_U, max_height_mm=24.0,
            art_file="art_v3_tier5_steps.png", plinth_add_mm=0.0,
            top_profile_sz=mirror_right_profile([
                (52.0, 24.0), (41.0, 24.0), (39.2, 17.5),
                (20.5, 17.5), (20.5, 19.0), (15.4, 19.0), (15.4, 12.2), (0.0, 12.2),
            ], L_U),
            corbel_ext_mm=5.0, corbel_z_min_mm=10.5,
            sheet_num=4, sheet_origin_mm=(55.0, 96.0), mass_kg=0.0018,
        ),
    ]

    v_slices = [
        SliceSpec(
            family="V", index=1, code="V1_outer_west",
            name="V1: West Outer Colonnade Wall (Right Page Base Anchor)",
            short_label="V1: West Colonnade",
            grid_pos_mm=0.0, length_mm=L_V, max_height_mm=48.0,
            art_file="art_side_colonnade.png",
            top_profile_sz=_V_OUTER_PROFILE,
            base_hooks=[
                BayonetHookSpec("hook_V1_1", s_neck_start=21.0, neck_width=8.0),
                BayonetHookSpec("hook_V1_2", s_neck_start=56.5, neck_width=8.0),
            ],
            sheet_num=4, sheet_origin_mm=(18.0, 146.0), mass_kg=0.0022,
        ),
        SliceSpec(
            family="V", index=4, code="V4_outer_east",
            name="V4: East Outer Colonnade Wall",
            short_label="V4: East Colonnade",
            grid_pos_mm=96.0, length_mm=L_V, max_height_mm=48.0,
            art_file="art_side_colonnade.png",
            top_profile_sz=_V_OUTER_PROFILE,
            corbel_ext_mm=5.5, corbel_z_min_mm=12.0,
            sheet_num=4, sheet_origin_mm=(116.0, 146.0), mass_kg=0.0018,
        ),
        SliceSpec(
            family="V", index=2, code="V2_inner_west",
            name="V2: West Inner Sanctuary & Courtyard Side Profile",
            short_label="V2: West Sanctuary Wall",
            grid_pos_mm=38.0, length_mm=L_V, max_height_mm=68.0,
            art_file="art_side_colonnade.png",
            top_profile_sz=_V_INNER_PROFILE,
            corbel_ext_mm=5.5, corbel_z_min_mm=12.0,
            sheet_num=5, sheet_origin_mm=(20.0, 32.0), mass_kg=0.0018,
        ),
        SliceSpec(
            family="V", index=3, code="V3_inner_east",
            name="V3: East Inner Sanctuary & Courtyard Side Profile",
            short_label="V3: East Sanctuary Wall",
            grid_pos_mm=66.0, length_mm=L_V, max_height_mm=68.0,
            art_file="art_side_colonnade.png",
            top_profile_sz=_V_INNER_PROFILE,
            corbel_ext_mm=5.5, corbel_z_min_mm=12.0,
            sheet_num=5, sheet_origin_mm=(116.0, 32.0), mass_kg=0.0018,
        ),
    ]

    sheets = [
        SheetMeta(3, "sheet_03_slices_U1_U2_U3.png",
                  "SLICES U1, U2 & U3 \u2014 Sanctuary, Porch & Altar",
                  "Sheet 3: U1, U2, U3"),
        SheetMeta(4, "sheet_04_slices_U4_U5_V1_V4.png",
                  "SLICES U4, U5, V1 & V4 \u2014 Gate, Steps & Outer Colonnades",
                  "Sheet 4: U4, U5, V1, V4"),
        SheetMeta(5, "sheet_05_slices_V2_V3_and_guide.png",
                  "SLICES V2 & V3 \u2014 Inner Sanctuary Walls & Zero-Bend Guide",
                  "Sheet 5: V2, V3 & Guide", include_assembly_guide=True, guide_box_y0_mm=124.0),
    ]

    guide_steps = [
        ("STEP 1 — ANCHOR BASE CRADLE U1 & V1 ONTO SHEET 1 (ZERO WING CURLING!)",
         "Cut all 9 flat slices, 19 magenta 1.0 mm half-slots (all labels sit outside the cut lines!), and Sheet 1's 4 base slots."),
        ("", "Score ONLY the 4 bottom fold lines on U1 & V1's Bayonet L-Hooks. On Sheet 1 (clean courtyard, no text printed on tiles):"),
        ("", "  \u2022 Right-of-spine pair (15.8 mm) = U1-1 & U1-2  |  Left-of-spine pair (13.8 mm) = V1-1 & V1-2."),
        ("", "Drop U1 & V1 flat into their slots, slide +5 mm away from the spine to lock, and fold hook feet flat underneath."),
        ("STEP 2 — PRE-SLIDE THE 7 ZERO-TAB SLICES TOGETHER IN YOUR HANDS (10 SECONDS!)",
         "Stand flat slices U2, U3, U4, U5 upright and lower V2, V3, V4 straight DOWN into the 12 interior half-slots (\u2193V/\u2191U)."),
        ("", "All 7 perimeter stone corbel ears (U2\u2013U5 \u2191V1 and V2\u2013V4 \u2191U1) face DOWNWARD with zero tabs and zero folds!"),
        ("STEP 3 — GRAVITY-DROP THE 7-SLICE GRID ONTO U1 + V1 (LOCKS EVERYTHING!)",
         "Lower the pre-slid 7-slice Temple grid STRAIGHT DOWN onto the U1 + V1 cradle until all 7 corbel half-slots seat flush."),
        ("", "Once seated, the 19-slot egg-crate positively prevents both U1 and V1 from ever sliding back out of their bayonet slots!"),
        ("OUTER COVER SLEEVE (SHEET 2)",
         "Mountain-fold Sheet 2. Tuck Sheet 1's corners into the 4 corner pocket slits (100% glue-free), OR lightly"),
        ("", "bond / staple Sheet 1 to Sheet 2 around the outer perimeter border to seal the 4 tucked hooks completely flat."),
    ]

    render_profile = RenderProfile(
        banner_title="THE THIRD TEMPLE  \u00b7  Zero-Bend 180\u00b0 5\u00d74 Sliceform Pop-Up Card",
        banner_subtitle="\u201cI was glad when they said to me, \u2018Let us go to the house of the LORD!\u2019\u201d  \u2014  Psalm 122:1 (NRSVue)",
        cutout_subtitle="THE THIRD TEMPLE  \u00b7  Psalm 122:1 (NRSVue)  \u00b7  Zero-Bend 180\u00b0 5\u00d74 Sliceform",
        pdf_filename="Third_Temple_Popup_Card_A4_Print_Kit.pdf",
        video_filename="third_temple_popup_animation.mp4",
        hero_lookat_m=(-0.010, 0.014, 0.028),
        hero_distance_m=0.31,
        corner_distance_m=0.34,
        aerial_lookat_m=(0.0, 0.005, 0.008),
        aerial_distance_m=0.44,
        low_distance_m=0.24,
        fold_lookat_m=(0.0, 0.008, 0.040),
        fold_distance_m=0.39,
        view_titles={
            "hero": "Square-On East Gate Hero (180\u00b0 Open)",
            "se34": "Classic 3/4 Corner Perspective",
            "ne34": "East Colonnade 3/4 Perspective",
            "rear": "Rear Sanctuary & West Colonnade (360\u00b0)",
            "aerial": "Aerial Plan: 90\u00b0 Sliceform Grid & Spread",
            "low": "Low Processional Gate-to-Sanctuary",
            "side": "Square-On Side Colonnade Elevation",
        },
    )

    return CardDefinition(
        card_id="third_temple",
        design_name="The Third Temple \u2014 Zero-Bend 180\u00b0 Orthogonal Sliceform Pop-Up Card (Psalm 122:1 NRSVue)",
        citation_ref="Psalm 122:1 (NRSVue)",
        citation_lines=["I was glad when they said to me,", "\u2018Let us go to the house of the LORD!\u2019"],
        origin_y_mm=-48.0,
        beta_deg=45.0,
        u_slices=u_slices,
        v_slices=v_slices,
        sheets=sheets,
        render_profile=render_profile,
        envelope=EnvelopeSpec(),
        joinery=joinery,
        assembly_guide_steps=guide_steps,
    )
