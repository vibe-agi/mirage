#!/usr/bin/env python3
"""Switch one TP4 rank stage to a paged Expert pool and back (A4, docs/plans/2026-10-27-a4-paged-experts.md).

    paged_stage.py apply STAGE SNAPSHOT --expert-slots N [--prewarm-blocks P]
    paged_stage.py restore STAGE SNAPSHOT

A paged profile changes exactly three stage documents: tp4-profile.json,
memory-budget.json and activation.json (re-derived with
``expert_residency="paged"``: the cache holds N of the 15,360 colsplit4 blocks,
one layer = 384 .. 15,359, Rule H may give fewer, and prewarms P, default N).
Nothing under model/, no binding receipt and no payload is touched, read or
hashed: binding.json pins the model files' identities (device, inode, size,
mtime, ctime) and stays valid. A copied or hard-linked stage would not (a new
inode, or a link that moves every linked file's ctime, including the original's),
so the switch is in place:

  apply    copies the three current documents into SNAPSHOT (new directory, or one
           holding exactly these bytes), then replaces each document atomically
           (write + rename) with the paged one;
  restore  puts the snapshot's bytes back (atomically) and checks them.

After apply, render the group target from the four stages with tp4_target.py and
run the group with ``MIRAGE_V41_SPAN_WINDOWS=0`` on every rank
(serve/paged_experts.hpp). Rollback: restore, then the previous target.json.
Prints one JSON document. Run with PYTHONPATH=src (or inside the build container).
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

DOCUMENTS = ("tp4-profile.json", "memory-budget.json", "activation.json")


def fail(reason: str) -> None:
    raise MirageError("paged_stage: " + reason)


def encoded(value) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def replace(path: Path, payload: bytes) -> None:
    """Write + fsync + rename: the old document's inode is never written."""
    temporary = path.with_name(path.name + ".paged-stage.tmp")
    with open(temporary, "xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def paged_profile(current: dict, expert_slots: int, prewarm_blocks: int | None) -> dict:
    if current.get("kind") != "deepseek-v41-tp4-rank-profile" or "pipeline" in current:
        fail("STAGE is not a P = 1 TP4 rank stage")
    inputs = dict(current["derivation_inputs"])
    for key in ("expert_residency", "expert_slots", "prewarm_blocks"):
        inputs.pop(key, None)
    profile = derive_tp4_rank_profile(tp_rank=current["tp_rank"], **inputs, expert_residency="paged",
                                      expert_slots=expert_slots, prewarm_blocks=prewarm_blocks)
    return validate_tp4_rank_profile(profile)


def apply(stage: Path, snapshot: Path, expert_slots: int, prewarm_blocks: int | None = None) -> dict:
    stage, snapshot = Path(stage), Path(snapshot)
    current = {name: (stage / name).read_bytes() for name in DOCUMENTS}
    profile = paged_profile(json.loads(current["tp4-profile.json"]), expert_slots, prewarm_blocks)
    if json.loads(current["tp4-profile.json"]).get("full_expert_residency") is not True:
        fail("STAGE is already paged: restore it first")
    if snapshot.exists():
        held = {name: (snapshot / name).read_bytes() if (snapshot / name).is_file() else None for name in DOCUMENTS}
        if held != current:
            fail(f"{snapshot} holds other documents than {stage}")
    else:
        snapshot.mkdir(parents=True)
        for name, payload in current.items():
            (snapshot / name).write_bytes(payload)
        (snapshot / "SHA256SUMS").write_text("".join(f"{sha(p)}  {n}\n" for n, p in current.items()))
    written = {}
    for name, value in (("tp4-profile.json", profile), ("memory-budget.json", profile["memory_budget"]),
                        ("activation.json", profile["activation"])):
        payload = encoded(value)
        replace(stage / name, payload)
        written[name] = sha(payload)
    pool = profile["activation"]["expert_pools"][0]
    return {"stage": str(stage), "snapshot": str(snapshot), "tp_rank": profile["tp_rank"], "slots": pool["slots"],
            "prewarm_blocks": pool["prewarm_blocks"], "expert_arena_bytes": profile["totals"]["expert_arena_bytes"],
            "headroom_bytes": profile["totals"]["headroom_bytes"], "profile_sha256": profile["profile_sha256"],
            "activation_sha256": written["activation.json"],
            "previous_sha256": {name: sha(payload) for name, payload in current.items()}}


def restore(stage: Path, snapshot: Path) -> dict:
    stage, snapshot = Path(stage), Path(snapshot)
    held = {name: (snapshot / name).read_bytes() for name in DOCUMENTS}
    sums = dict(reversed(line.split("  ", 1)) for line in (snapshot / "SHA256SUMS").read_text().splitlines())
    if any(sums.get(name) != sha(payload) for name, payload in held.items()):
        fail(f"{snapshot} does not match its SHA256SUMS")
    if json.loads(held["tp4-profile.json"]).get("full_expert_residency") is not True:
        fail(f"{snapshot} is not a full-residency stage")
    for name, payload in held.items():
        replace(stage / name, payload)
    if any((stage / name).read_bytes() != payload for name, payload in held.items()):
        fail("restored documents differ from the snapshot")
    return {"stage": str(stage), "restored_sha256": {name: sha(payload) for name, payload in held.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    paged = commands.add_parser("apply")
    paged.add_argument("stage", type=Path)
    paged.add_argument("snapshot", type=Path)
    paged.add_argument("--expert-slots", type=int, required=True)
    paged.add_argument("--prewarm-blocks", type=int)
    back = commands.add_parser("restore")
    back.add_argument("stage", type=Path)
    back.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    if args.command == "apply":
        result = apply(args.stage, args.snapshot, args.expert_slots, args.prewarm_blocks)
    else:
        result = restore(args.stage, args.snapshot)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
