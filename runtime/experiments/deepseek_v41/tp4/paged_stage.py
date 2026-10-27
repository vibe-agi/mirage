#!/usr/bin/env python3
"""Derive a paged-Expert copy of one TP4 rank stage (A4, docs/plans/2026-10-27-a4-paged-experts.md).

    paged_stage.py STAGE OUT --expert-slots N [--prewarm-blocks P]

STAGE is a deployed rank stage (activation.json, tp4-profile.json,
memory-budget.json, control.json, mounts.json, binding.json, model/, overlay.json
when patched). OUT (new, same filesystem) receives the same stage with every file
HARD-LINKED (no payload byte is copied, read or hashed; the Expert pack is still
mounted from mounts.json's source) except three documents written new from the
profile re-derived with ``expert_residency="paged"``: the cache holds N of the
15,360 colsplit4 blocks (one layer, 384 .. 15,359; Rule H may give fewer) and
prewarms P of them (default N). Then render the group target from the four stages
with tp4_target.py (this OUT in place of the rank's stage) and run the group with
``MIRAGE_V41_SPAN_WINDOWS=0`` on every rank (serve/paged_experts.hpp).

Nothing under STAGE is modified: the three documents are unlinked in OUT before
they are written. Prints one JSON document (paths, slots, prewarm, digests).
Run with PYTHONPATH=src from the repository (or inside the build container).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from mirage.adapters.deepseek_v41_tp_profile import derive_tp4_rank_profile, validate_tp4_rank_profile  # noqa: E402
from mirage.errors import MirageError  # noqa: E402

DOCUMENTS = ("activation.json", "tp4-profile.json", "memory-budget.json")


def encoded(value) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def link_tree(source: Path, destination: Path) -> int:
    """Hard-link every file of `source` under `destination` (symlinks copied as links)."""
    count = 0
    for directory, subdirectories, files in os.walk(source):
        relative = Path(directory).relative_to(source)
        (destination / relative).mkdir(parents=True, exist_ok=True)
        for name in subdirectories:
            path = Path(directory) / name
            if path.is_symlink():
                os.symlink(os.readlink(path), destination / relative / name)
        subdirectories[:] = [name for name in subdirectories if not (Path(directory) / name).is_symlink()]
        for name in files:
            path = Path(directory) / name
            if path.is_symlink():
                os.symlink(os.readlink(path), destination / relative / name)
            else:
                os.link(path, destination / relative / name)
                count += 1
    return count


def paged_profile(stage: Path, expert_slots: int, prewarm_blocks: int | None) -> dict:
    current = json.loads((stage / "tp4-profile.json").read_bytes())
    if current.get("kind") != "deepseek-v41-tp4-rank-profile" or "pipeline" in current:
        raise MirageError("paged_stage: STAGE is not a P = 1 TP4 rank stage")
    inputs = dict(current["derivation_inputs"])
    for key in ("expert_residency", "expert_slots", "prewarm_blocks"):
        inputs.pop(key, None)
    profile = derive_tp4_rank_profile(tp_rank=current["tp_rank"], **inputs, expert_residency="paged",
                                      expert_slots=expert_slots, prewarm_blocks=prewarm_blocks)
    return validate_tp4_rank_profile(profile)


def make_paged_stage(stage: Path, out: Path, expert_slots: int, prewarm_blocks: int | None = None) -> dict:
    stage, out = Path(stage), Path(out)
    if out.exists():
        raise MirageError(f"paged_stage: {out} exists")
    for name in DOCUMENTS:
        if not (stage / name).is_file():
            raise MirageError(f"paged_stage: {stage} has no {name}")
    profile = paged_profile(stage, expert_slots, prewarm_blocks)  # before anything is written
    linked = link_tree(stage, out)
    written = {}
    for name, value in (("tp4-profile.json", profile), ("memory-budget.json", profile["memory_budget"]),
                        ("activation.json", profile["activation"])):
        path = out / name
        path.unlink()  # the hard link: never write through it into STAGE
        payload = encoded(value)
        path.write_bytes(payload)
        written[name] = hashlib.sha256(payload).hexdigest()
    pool = profile["activation"]["expert_pools"][0]
    return {"stage": str(stage), "out": str(out), "tp_rank": profile["tp_rank"], "linked_files": linked,
            "slots": pool["slots"], "prewarm_blocks": pool["prewarm_blocks"],
            "expert_arena_bytes": profile["totals"]["expert_arena_bytes"],
            "headroom_bytes": profile["totals"]["headroom_bytes"],
            "profile_sha256": profile["profile_sha256"], "activation_sha256": written["activation.json"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--expert-slots", type=int, required=True)
    parser.add_argument("--prewarm-blocks", type=int)
    args = parser.parse_args()
    print(json.dumps(make_paged_stage(args.stage, args.out, args.expert_slots, args.prewarm_blocks), indent=2))


if __name__ == "__main__":
    main()
