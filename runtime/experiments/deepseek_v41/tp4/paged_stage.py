#!/usr/bin/env python3
"""Switch one TP4 rank stage to a paged Expert pool and back (A4, docs/plans/2026-10-27-a4-paged-experts.md).

    paged_stage.py apply STAGE SNAPSHOT --expert-slots N [--prewarm-blocks P]
                         [--co-tenant-bytes F] [--resident-states B] [--no-dspark-reserve] [--stream-layers 1|2]
    paged_stage.py restore STAGE SNAPSHOT
    paged_stage.py host-plan STAGE... --resident-states B [--headroom-bytes H] [--prewarm-blocks P]
                                      [--stream-layers 1|2]
    paged_stage.py apply-host SNAPSHOT_ROOT STAGE... --resident-states B [--headroom-bytes H] [--prewarm-blocks P]
                                      [--stream-layers 1|2]

``--stream-layers 2`` (S1) gives the paged pool a two-layer (768-slot) stream ring, so a
prefetched prefill pass of layer L+1 streams in while layer L computes; Rule H takes the
extra 384 ring slots out of the cache. Default 1: the A4/A3 profile byte for byte.

Virtual ranks (module A3, docs/plans/2026-10-27-tp-world-n.md): on 1 or 2 Sparks a
host runs k = 4 / m rank processes. ``host-plan`` takes the k full stages of one
host and derives, from Rule H, the pool size every rank gets when each charges the
others' footprint as co-tenant (``derive_tp4_co_located_paged_profiles``; DSpark
is refused on paged ranks, so the drafter reserve goes to the pool);
``apply-host`` applies exactly that plan to each stage (snapshot under
SNAPSHOT_ROOT/rank<r>), ``restore`` undoes it stage by stage.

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

from mirage.adapters.deepseek_v41_tp_profile import (  # noqa: E402
    CO_LOCATED_HEADROOM_BYTES, derive_tp4_co_located_paged_profiles, derive_tp4_rank_profile,
    tp4_rank_footprint_bytes, validate_tp4_rank_profile)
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


def full_inputs(current: dict, dspark_reserve_bytes: int | None = None) -> dict:
    """The derivation inputs of a full P = 1 rank stage (no residency or A3 keys)."""
    if current.get("kind") != "deepseek-v41-tp4-rank-profile" or "pipeline" in current:
        fail("STAGE is not a P = 1 TP4 rank stage")
    inputs = dict(current["derivation_inputs"], tp_rank=current["tp_rank"])
    for key in ("expert_residency", "expert_slots", "prewarm_blocks", "co_tenant_bytes", "resident_states",
                "stream_layers"):
        inputs.pop(key, None)
    if dspark_reserve_bytes is not None:
        inputs["dspark_reserve_bytes"] = dspark_reserve_bytes
    return inputs


def paged_profile(current: dict, expert_slots: int, prewarm_blocks: int | None, co_tenant_bytes: int = 0,
                  resident_states: int | None = None, dspark_reserve_bytes: int | None = None,
                  stream_layers: int = 1) -> dict:
    profile = derive_tp4_rank_profile(**full_inputs(current, dspark_reserve_bytes), expert_residency="paged",
                                      expert_slots=expert_slots, prewarm_blocks=prewarm_blocks,
                                      co_tenant_bytes=co_tenant_bytes, resident_states=resident_states,
                                      stream_layers=stream_layers)
    return validate_tp4_rank_profile(profile)


def apply(stage: Path, snapshot: Path, expert_slots: int, prewarm_blocks: int | None = None,
          co_tenant_bytes: int = 0, resident_states: int | None = None,
          dspark_reserve_bytes: int | None = None, stream_layers: int = 1) -> dict:
    stage, snapshot = Path(stage), Path(snapshot)
    current = {name: (stage / name).read_bytes() for name in DOCUMENTS}
    profile = paged_profile(json.loads(current["tp4-profile.json"]), expert_slots, prewarm_blocks,
                            co_tenant_bytes, resident_states, dspark_reserve_bytes, stream_layers)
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
            "prewarm_blocks": pool["prewarm_blocks"], "stream_slots": pool["stream_slots"],
            "expert_arena_bytes": profile["totals"]["expert_arena_bytes"],
            "resident_states": profile["resident_states"],
            "co_tenant_bytes": profile["totals"].get("co_tenant_bytes", 0),
            "footprint_bytes": tp4_rank_footprint_bytes(profile),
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


def host_plan(stages: list[Path], resident_states: int, headroom_bytes: int = CO_LOCATED_HEADROOM_BYTES,
              prewarm_blocks: int | None = None, stream_layers: int = 1) -> dict:
    """A3: the paged profiles of the k full stages of one host (nothing written)."""
    stages = [Path(stage) for stage in stages]
    currents = [json.loads((stage / "tp4-profile.json").read_bytes()) for stage in stages]
    if any(current.get("full_expert_residency") is not True for current in currents):
        fail("host-plan needs the full stages (restore paged stages first)")
    profiles = derive_tp4_co_located_paged_profiles([full_inputs(c, 0) for c in currents],
                                                    resident_states=resident_states, headroom_bytes=headroom_bytes,
                                                    prewarm_blocks=prewarm_blocks, stream_layers=stream_layers)
    ranks = []
    for stage, profile in zip(stages, profiles):
        ranks.append({"stage": str(stage), "tp_rank": profile["tp_rank"], "expert_slots": profile["slot_count"],
                      "prewarm_blocks": profile["activation"]["expert_pools"][0]["prewarm_blocks"],
                      "stream_slots": profile["stream_slots"],
                      "resident_states": profile["resident_states"],
                      "co_tenant_bytes": profile["totals"]["co_tenant_bytes"],
                      "footprint_bytes": tp4_rank_footprint_bytes(profile),
                      "headroom_bytes": profile["totals"]["headroom_bytes"],
                      "profile_sha256": profile["profile_sha256"]})
    return {"host_ranks": len(stages), "resident_states": resident_states, "headroom_bytes": headroom_bytes,
            "stream_layers": stream_layers, "dspark_reserve_bytes": 0, "ranks": ranks,
            "host_footprint_bytes": sum(rank["footprint_bytes"] for rank in ranks)}


def apply_host(snapshot_root: Path, stages: list[Path], resident_states: int,
               headroom_bytes: int = CO_LOCATED_HEADROOM_BYTES, prewarm_blocks: int | None = None,
               stream_layers: int = 1) -> dict:
    """A3: host_plan, then apply each stage's profile of that plan (snapshot per rank)."""
    plan = host_plan(stages, resident_states, headroom_bytes, prewarm_blocks, stream_layers)
    applied = []
    for rank in plan["ranks"]:
        report = apply(Path(rank["stage"]), Path(snapshot_root) / f"rank{rank['tp_rank']}", rank["expert_slots"],
                       prewarm_blocks, rank["co_tenant_bytes"], resident_states, 0, stream_layers)
        if report["profile_sha256"] != rank["profile_sha256"]:
            fail(f"rank {rank['tp_rank']} applied another profile than its host plan")
        applied.append(report)
    return dict(plan, applied=applied)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    paged = commands.add_parser("apply")
    paged.add_argument("stage", type=Path)
    paged.add_argument("snapshot", type=Path)
    paged.add_argument("--expert-slots", type=int, required=True)
    paged.add_argument("--prewarm-blocks", type=int)
    paged.add_argument("--co-tenant-bytes", type=int, default=0)
    paged.add_argument("--resident-states", type=int)
    paged.add_argument("--no-dspark-reserve", action="store_true")
    paged.add_argument("--stream-layers", type=int, default=1, choices=(1, 2))
    back = commands.add_parser("restore")
    back.add_argument("stage", type=Path)
    back.add_argument("snapshot", type=Path)
    plan = commands.add_parser("host-plan")
    plan.add_argument("stages", type=Path, nargs="+")
    host = commands.add_parser("apply-host")
    host.add_argument("snapshot_root", type=Path)
    host.add_argument("stages", type=Path, nargs="+")
    for sub in (plan, host):
        sub.add_argument("--resident-states", type=int, required=True)
        sub.add_argument("--headroom-bytes", type=int, default=CO_LOCATED_HEADROOM_BYTES)
        sub.add_argument("--prewarm-blocks", type=int)
        sub.add_argument("--stream-layers", type=int, default=1, choices=(1, 2))
    args = parser.parse_args()
    if args.command == "apply":
        result = apply(args.stage, args.snapshot, args.expert_slots, args.prewarm_blocks, args.co_tenant_bytes,
                       args.resident_states, 0 if args.no_dspark_reserve else None, args.stream_layers)
    elif args.command == "host-plan":
        result = host_plan(args.stages, args.resident_states, args.headroom_bytes, args.prewarm_blocks,
                           args.stream_layers)
    elif args.command == "apply-host":
        result = apply_host(args.snapshot_root, args.stages, args.resident_states, args.headroom_bytes,
                            args.prewarm_blocks, args.stream_layers)
    else:
        result = restore(args.stage, args.snapshot)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
