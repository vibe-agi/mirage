#!/usr/bin/env python3
"""Freeze one V4 layer/rank into the B12X packed TP2 layout."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[3] / "backends/deepgemm_aot/tools"),
)
import aot_freeze_support as aot

import torch
import b12x.moe.fused.w4a16.prepare as prepare

from owner_split_probe import TP_EXPERTS, make_packed_tp_rank


ARTIFACTS = (
    "w13.i32",
    "w13_scale.u8",
    "w13_global_scale.f32",
    "w2.i32",
    "w2_scale.u8",
    "w2_global_scale.f32",
)


def write_tensor(path: Path, tensor: torch.Tensor) -> None:
    tensor.contiguous().view(torch.uint8).cpu().numpy().tofile(path)
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    if not 0 <= args.layer < 43:
        raise ValueError("layer must be in [0,43)")
    output = args.output.resolve()
    if output.exists() or output.is_symlink():
        raise ValueError("output must not exist")

    root = args.package.resolve() / "model" / "experts"
    index_path = root / "index.json"
    index = json.loads(index_path.read_text())
    if (
        index.get("kernel_id") != "deepseek_v4.fp4_routed_expert.v1"
        or index.get("quantization_id") != "fp4-e2m1-ue8m0-a128-w32-v1"
        or index.get("target_sm") != "sm_121"
        or index.get("arena_slot_bytes") != 13_369_344
    ):
        raise ValueError("source Expert Package contract differs")

    torch.cuda.set_device(0)
    ids = torch.arange(TP_EXPERTS, dtype=torch.int32, device="cuda")
    packed = make_packed_tp_rank(args.package.resolve(), args.layer, ids, args.rank)
    tensors = {
        "w13.i32": packed.w13,
        "w13_scale.u8": packed.w13_scale,
        "w13_global_scale.f32": packed.w13_global_scale,
        "w2.i32": packed.w2,
        "w2_scale.u8": packed.w2_scale,
        "w2_global_scale.f32": packed.w2_global_scale,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        for name in ARTIFACTS:
            write_tensor(temporary / name, tensors[name])
        artifacts = {
            name: {
                "bytes": (temporary / name).stat().st_size,
                "sha256": aot.file_sha256(temporary / name),
            }
            for name in ARTIFACTS
        }
        receipt = {
            "schema_version": 1,
            "source_package_sha256": index["pack_sha256"],
            "source_index_sha256": aot.file_sha256(index_path),
            "layer": args.layer,
            "rank": args.rank,
            "target_sm": "sm_121",
            "provider_layout": "b12x-w4a16-packed-tp2-e256-i1024-e8m0-k32",
            "geometry": {
                "hidden": 4096,
                "intermediate": 1024,
                "experts": 256,
                "top_k": 6,
            },
            "sources": {
                "prepare.py": aot.file_sha256(Path(prepare.__file__)),
                "owner_split_probe.py": aot.file_sha256(
                    Path(importlib.import_module("owner_split_probe").__file__)
                ),
            },
            "artifacts": artifacts,
        }
        (temporary / "receipt.json").write_bytes(
            aot.canonical_json(receipt) + b"\n"
        )
        for path in temporary.iterdir():
            path.chmod(0o444)
        temporary.chmod(0o555)
        aot.publish_staging_directory(temporary, output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
