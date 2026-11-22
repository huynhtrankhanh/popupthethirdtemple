"""Uniform Multi-Card Pop-Up Card Engineering Platform (`popup_engine`).

Architecture:
  - `schema.py`          : Common Interchange Format (`popup_card.v2`) & sliceform math
  - `mesh_pipeline.py`   : Uniform color-bleed, corbel ear, & double-sided 3D OBJ mesh builder
  - `render_pipeline.py` : Uniform zero-gear MuJoCo MJCF compiler, kinematics verifier & 360° studio renderer (AV1)
  - `contact_physics.py` : Uniform 6-DOF real contact-physics verifier (ZERO <connect> pins, AV1)
  - `cutout_pipeline.py` : Uniform 1:1 A4 printable cutout sheets & PDF generator (outside-margin labels)
  - `video.py`           : Uniform AV1 MP4 encoder (`libsvtav1`)
  - `validator.py`       : Uniform 11-check physical realizability validator consuming the interchange manifest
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
