"""Uniform Multi-Card Pop-Up Card Engineering Platform (`popup_engine`).

NON-NEGOTIABLE PHYSICAL REALIZABILITY INVARIANTS:
  1. ZERO GLUE: 100% mechanical tab-and-slot / half-slot / slit-lock assembly.
  2. ZERO BENDING-TO-FIT (NEVER ALLOWED): Every locking tab MUST drop straight
     through its receiving slot (`slot_length >= tab_wing_span + clearance`) with
     zero transient curling, bending, or flexing of wings/tabs during assembly.
     Symmetric T-tabs (`wing > slot_length`) are strictly forbidden and rejected
     by `CHECK_02_TAB_SLOT_COMPATIBILITY` in `validator.py`.
  3. ZERO COVER PENETRATION & ZERO INTER-LAYER SLICING across full 0°–180° fold.
  4. REAL 6-DOF MUJOCO CONTACT VERIFICATION (ZERO `<connect>` pins) for every
     joinery archetype (backed base L-hooks, unbacked flat keyed L-hooks,
     notched spine core locks, and interlocking half-slots).

Architecture:
  - `schema.py`          : Common Interchange Format (`popup_card.v2`) & kinematics
  - `mesh_pipeline.py`   : Uniform color-bleed, corbel ear, & double-sided 3D OBJ mesh builder
  - `render_pipeline.py` : Uniform zero-gear MuJoCo MJCF compiler, kinematics verifier & 360° studio renderer (AV1)
  - `contact_physics.py` : Uniform 6-DOF real contact-physics & zero-bend mounting witness verifier (AV1)
  - `assembly_video.py`  : Uniform 3D step-by-step zero-bend assembly guide video & storyboard generator (AV1)
  - `cutout_pipeline.py` : Uniform 1:1 A4 printable cutout sheets & PDF generator (outside-margin labels)
  - `stress_test.py`     : Uniform 5-cycle thick-paper (0.55 mm / 400 gsm) stress & weakpoint analyzer
  - `video.py`           : Uniform AV1 MP4 encoder (`libsvtav1`)
  - `assembly_verifier.py`: Full-card real-collision MuJoCo solid-non-penetration assembly witness verifier (TEST I)
  - `validator.py`       : Uniform 12-check physical realizability validator consuming the interchange manifest
"""

from popup_engine.schema import (
    INTERCHANGE_SCHEMA_VERSION,
    ArchHoleSpec,
    BayonetHookSpec,
    CardDefinition,
    CardPaths,
    EnvelopeSpec,
    JoinerySpec,
    RenderProfile,
    SheetMeta,
    SliceSpec,
    analytical_folded_extents_mm,
    circular_tiered_profile,
    compute_half_slot_intersections,
    export_interchange_manifest,
    load_interchange_manifest,
    mirror_right_profile,
    solve_sliceform_kinematics,
)

__all__ = [
    "INTERCHANGE_SCHEMA_VERSION",
    "ArchHoleSpec",
    "BayonetHookSpec",
    "CardDefinition",
    "CardPaths",
    "EnvelopeSpec",
    "JoinerySpec",
    "RenderProfile",
    "SheetMeta",
    "SliceSpec",
    "analytical_folded_extents_mm",
    "compute_half_slot_intersections",
    "export_interchange_manifest",
    "load_interchange_manifest",
    "mirror_right_profile",
    "solve_sliceform_kinematics",
]
