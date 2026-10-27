#!/usr/bin/env python3
"""Write the TP4 group target (mirage.v41.tp-group-target) from the four rank stages.

    tp4_target.py --stage STAGE0 --stage STAGE1 --stage STAGE2 --stage STAGE3 \
        --serve SERVE --output target.json

Each STAGE is a rank directory of module M2's TP4 build (tp4-bind output:
activation.json, tp4-profile.json, control.json, model/). The target pins,
per rank, the bytes of model/model.index.json and activation.json and the
profile's self digest; release_build_id is the SHA-256 of the serve
executable, which the serve checks against itself at start. Only small
metadata files are read; no payload is hashed. The native reader
(serve/tp_group_target.cpp) re-validates everything at admission.

Pipeline stages (build_package.py --phase tp4-layer-range): the four stages of one
pipeline stage carry the same control.json ``pipeline`` object
{stages, stage, layer_begin, layer_end}; the target then gains that object as
``pipeline`` (one target per pipeline stage). Without it (P = 1) the target is
today's, byte for byte.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

KIND = "mirage.v41.tp-group-target"
# serve/tp4_expert_format.hpp (the admitted colsplit4 format).
EXPERT_FORMAT = {"kernel_id": "deepseek_v41.fp4_routed_expert.colsplit4.v1",
                 "layout_id": "mirage.mxfp4.sm121.colsplit4.v1",
                 "quantization_id": "fp4-e2m1-ue8m0-group32-v1", "block_bytes": 5_050_368}


def sha_bytes(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def build(stages: list[Path], serve: Path) -> dict:
    if len(stages) != 4:
        raise SystemExit("four stages (ranks 0..3, in order) are required")
    rows = []
    for rank, stage in enumerate(stages):
        control, profile = read(stage / "control.json"), read(stage / "tp4-profile.json")
        plan = read(stage / "model" / "plan.json")
        index = read(stage / "model" / "experts" / f"rank{rank}" / "index.json")
        if control["tp_rank"] != rank or profile["tp_rank"] != rank:
            raise SystemExit(f"{stage} is not rank {rank}")
        rows.append({"control": control, "profile": profile, "plan": plan, "index": index,
                     "package": sha_bytes(stage / "model" / "model.index.json"),
                     "activation": sha_bytes(stage / "activation.json")})
    first = rows[0]
    identity = first["plan"]["identity"]
    for row in rows:
        same = (row["control"]["build_plan_sha256"], row["plan"]["identity"]["source_layout_sha256"],
                row["index"]["quantization"]["layout_sha256"], row["index"]["kernel_id"])
        if same != (first["control"]["build_plan_sha256"], identity["source_layout_sha256"],
                    first["index"]["quantization"]["layout_sha256"], EXPERT_FORMAT["kernel_id"]):
            raise SystemExit("the four stages are not one TP4 build of the admitted Expert format")
    pipelines = [row["control"].get("pipeline") for row in rows]
    if any(item != pipelines[0] for item in pipelines):
        raise SystemExit("the four stages belong to different pipeline stages")
    pipeline = pipelines[0]
    if pipeline is not None:
        if (not isinstance(pipeline, dict) or set(pipeline) != {"stages", "stage", "layer_begin", "layer_end"} or
                any(row["profile"].get("pipeline") != pipeline for row in rows)):
            raise SystemExit("pipeline stage object differs between control.json and tp4-profile.json")
    target = {
        "schema_version": 1, "kind": KIND, "tp_world": 4,
        "architecture_profile": "deepseek-v41-flash-1017-mxfp4-sm121a-v1",
        "model_id": identity["model_id"], "source_revision": identity["revision"],
        "source_layout_sha256": identity["source_layout_sha256"], "served_model": "deepseek-v4.1-flash",
        "build_plan_sha256": first["control"]["build_plan_sha256"],
        **EXPERT_FORMAT,
        "layout_sha256": first["index"]["quantization"]["layout_sha256"],
        "target_sm": "sm_121", "code_arch": "sm_121a",
        "package_sha256": [row["package"] for row in rows],
        "activation_sha256": [row["activation"] for row in rows],
        "profile_sha256": [row["profile"]["profile_sha256"] for row in rows],
        "release_build_id": sha_bytes(serve),
    }
    if pipeline is not None:
        target["pipeline"] = dict(pipeline)
    overlays = [stage / "overlay.json" for stage in stages]
    if any(path.exists() for path in overlays):
        if not all(path.exists() for path in overlays):
            raise SystemExit("overlay must be present on all four ranks")
        receipts = [read(path) for path in overlays]
        patch = receipts[0]["patch"]
        for rank, receipt in enumerate(receipts):
            resident = read(stages[rank] / "model/resident/index.json")
            if receipt["tp_rank"] != rank or receipt["patch"] != patch or receipt["resident_pack_sha256"] != resident["pack_sha256"]:
                raise SystemExit("overlay receipt differs from the rank resident package")
        target["overlay"] = {**patch, "resident_pack_sha256": [r["resident_pack_sha256"] for r in receipts]}
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", type=Path, action="append", required=True)
    parser.add_argument("--serve", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target = build(args.stage, args.serve)
    payload = json.dumps(target, indent=2, sort_keys=True) + "\n"
    if args.output.exists():
        raise SystemExit(f"{args.output} exists; targets are immutable")
    args.output.write_text(payload)
    print(json.dumps({"output": str(args.output), "sha256": hashlib.sha256(payload.encode()).hexdigest()}))


if __name__ == "__main__":
    main()
