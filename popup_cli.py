#!/usr/bin/env python3
"""Unified Multi-Card CLI for the Pop-Up Card Engineering Platform (`popup_engine`).

Commands:
  list                       List all discovered card plugins under `cards/`
  build    <card_id|--all>   Run full uniform pipeline: manifest -> artwork/meshes -> MuJoCo 360° -> 6-DOF contacts -> cutouts -> 12-check validator
  manifest <card_id|--all>   Compile declarative `CardDefinition` -> `build/design_manifest.json` (`popup_card.v2`)
  assets   <card_id|--all>   Generate 2D textures & double-sided 3D OBJ meshes
  render   <card_id|--all>   Run zero-gear MuJoCo simulation & 360° museum-studio render pipeline
  contacts <card_id|--all>   Run real 6-DOF MuJoCo contact-physics & full-card non-penetration assembly witness verification
  assembly <card_id|--all>   Render explicit 3D step-by-step zero-bend assembly video & storyboard
  stress   <card_id|--all>   Run 5-cycle thick-paper (0.55 mm / 400 gsm) fold/expand weakpoint stress test
  cutouts  <card_id|--all>   Generate 1:1 printable A4 sheets & multi-page PDF (outside-margin labels)
  validate <card_id|--all>   Run uniform 12-check physical realizability validator
"""

import argparse
import importlib
import os
import sys
from typing import List

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
CARDS_DIR = os.path.join(ROOT_DIR, "cards")
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from popup_engine.schema import CardPaths, export_interchange_manifest
from popup_engine.render_pipeline import run_render_pipeline
from popup_engine.contact_physics import run_contact_physics_pipeline
from popup_engine.assembly_video import run_assembly_video_pipeline
from popup_engine.stress_test import run_thick_paper_stress_test
from popup_engine.cutout_pipeline import run_cutout_pipeline
from popup_engine.validator import validate_card


def discover_cards() -> List[str]:
    if not os.path.isdir(CARDS_DIR):
        return []
    found = []
    for name in sorted(os.listdir(CARDS_DIR)):
        cdir = os.path.join(CARDS_DIR, name)
        if os.path.isdir(cdir) and os.path.isfile(os.path.join(cdir, "card.py")):
            found.append(name)
    return found


def load_card_plugin(card_id: str):
    card_dir = os.path.join(CARDS_DIR, card_id)
    if not os.path.isfile(os.path.join(card_dir, "card.py")):
        raise ValueError(f"Unknown card '{card_id}'. Available cards: {discover_cards()}")
    card_mod = importlib.import_module(f"cards.{card_id}.card")
    art_mod = importlib.import_module(f"cards.{card_id}.artwork")
    card_def = card_mod.get_card_definition()
    paths = CardPaths(card_id=card_id, card_dir=card_dir)
    return card_def, art_mod, paths


def resolve_targets(card_arg: str, all_flag: bool) -> List[str]:
    if all_flag or card_arg == "all":
        return discover_cards()
    if not card_arg:
        raise SystemExit("Specify a <card_id> or pass --all. Run `popup_cli.py list` to see available cards.")
    return [card_arg]


def main():
    ap = argparse.ArgumentParser(description="Uniform Multi-Card Pop-Up Engineering CLI")
    ap.add_argument("command", choices=["list", "build", "manifest", "assets", "render", "contacts", "assembly", "stress", "cutouts", "validate"])
    ap.add_argument("card_id", nargs="?", default=None, help="Card identifier under cards/ (or omit with --all)")
    ap.add_argument("--all", action="store_true", help="Run command across every card in cards/")
    ap.add_argument("--no-video", action="store_true", help="Skip AV1 video rendering for faster iteration")
    args = ap.parse_args()

    if args.command == "list":
        cards = discover_cards()
        print(f"Discovered {len(cards)} card plugin(s) in {CARDS_DIR}:")
        for cid in cards:
            cdef, _, _ = load_card_plugin(cid)
            if cdef.mechanism_type == "deformable_cylinders_180":
                mech_lbl = f"{len(cdef.cylinder_layers)}-Layer Deformable"
            else:
                mech_lbl = f"{len(cdef.u_slices)}x{len(cdef.v_slices)} Sliceform"
            print(f"  - {cid:24s} | {mech_lbl:20s} | {cdef.design_name}")
        return

    targets = resolve_targets(args.card_id, args.all)
    any_failed = False

    for cid in targets:
        cdef, art_mod, paths = load_card_plugin(cid)
        if args.command in ("manifest", "build"):
            m = export_interchange_manifest(cdef, paths)
            ext = m["analytical_folded_extents_mm"]
            n_hs = len(m["kinematics"]["half_slot_intersections"])
            print(f"[{cid}] Exported interchange manifest ({m['format']}): {paths.manifest_path} "
                  f"| {len(cdef.all_slices)} slices, {n_hs} half-slots | folded r_max={ext['max_r_mm']}mm")

        if args.command in ("assets", "build"):
            art_mod.build_card_assets(cdef, paths)

        if args.command in ("cutouts", "build"):
            run_cutout_pipeline(paths)

        if args.command in ("render", "build"):
            run_render_pipeline(paths, render_video=not args.no_video)

        if args.command in ("contacts", "build"):
            crep = run_contact_physics_pipeline(paths, render_video=not args.no_video)
            if not crep["all_passed"]:
                any_failed = True

        if args.command == "assembly" or (args.command == "build" and not args.no_video):
            run_assembly_video_pipeline(paths)

        if args.command in ("stress", "build"):
            srep = run_thick_paper_stress_test(paths)
            if not srep["numerically_stable"]:
                any_failed = True

        if args.command in ("validate", "build"):
            vrep = validate_card(paths, verbose=True)
            if not vrep["all_passed"]:
                any_failed = True

    sys.exit(1 if any_failed else 0)


if __name__ == "__main__":
    main()
