"""Prepare eight official Blocks and capture the original grouped MoE oracle.

Offline only. The Driver replay consumes these finalized bytes, never this
script or the source checkpoint. Outputs are immutable and root records last.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "src"))
from mirage.adapters.qwen3_moe_compiler import Qwen3MoeFp8BlockCompiler
from mirage.adapters.qwen3_moe_fp8_contract import inspect_qwen3_moe_fp8
from mirage.errors import MirageError
from mirage.inspection import inspect_model
from mirage.io_reader import BufferedPreadReader
from mirage.model import ExpertKey
from mirage.physical import ExpertBlock
from mirage.source_reader import SourceTensorReader

REVISION = "d206ba732169f29bb77fbf80fc2c4b81d4d30782"
CONFIG_SHA = "d33c579e6a0f520344712e22dfb9d6fa49ed23e43ce3f32f12daea43597eddae"
INDEX_SHA = "a717fb908d242fd5cca4b1323ceb33e3f4cabf66bca8997df802bee728f22519"
E0_SHA = "906787bf5ba40e0410d06e330f50b78cadc2f61775b157402f5655b4f6f9d4a9"
BLOCK_BYTES = 4759552
ROUTES = (7, 0, 5, 2, 6, 1, 4, 3)
WEIGHTS = (0.23, 0.19, 0.17, 0.13, 0.11, 0.07, 0.06, 0.04)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def regular(path, maximum, *, allow_symlink=False):
    if not allow_symlink and any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("control artifact must not traverse symlinks")
    reader = BufferedPreadReader(path)
    try:
        if reader.identity.size > maximum:
            raise ValueError("opened file exceeds its bound")
        raw = reader.read_exact(0, reader.identity.size, str(path)) if reader.identity.size else b""
        reader.verify_unchanged()
        return raw
    finally:
        reader.close()


def write(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return {"file": path.name, "bytes": len(raw), "sha256": sha(raw)}


def prepare(args):
    if args.output.exists() or args.output.is_symlink():
        raise ValueError("output already exists; previous evidence is immutable")
    config_raw = regular(args.model_source / "config.json", 65536, allow_symlink=True)
    index_raw = regular(args.model_source / "model.safetensors.index.json", 8 * 1024 * 1024,
                        allow_symlink=True)
    if sha(config_raw) != CONFIG_SHA or sha(index_raw) != INDEX_SHA:
        raise ValueError("official Qwen config/index differs")
    inspection = inspect_model(args.model_source, hash_router=False)
    contract = inspect_qwen3_moe_fp8(json.loads(config_raw), inspection)
    if (contract.hidden_size, contract.moe_intermediate_size, contract.num_experts,
            contract.num_experts_per_tok, contract.num_hidden_layers) != (2048, 768, 128, 8, 48):
        raise ValueError("bounded grouped oracle requires the official Qwen shape")
    compiler = Qwen3MoeFp8BlockCompiler(contract)
    records = tuple(s.tensor for s in contract.source_tensors
                    if s.layer_id == 0 and s.expert_id is not None and 0 <= s.expert_id < 8)
    if len(records) != 48:
        raise ValueError("eight Experts must close exactly 48 original source tensors")
    output = args.output.absolute()
    if any(p.is_symlink() for p in (output, *output.parents)):
        raise ValueError("output must not traverse symlinks")
    output.mkdir()
    block_rows = []
    with SourceTensorReader(args.model_source, inspection.shard_file_bytes, records) as reader:
        for expert in range(8):
            key = ExpertKey(0, expert)
            source = tuple(r for r in records if r.expert == key)
            block = ExpertBlock(key, "bounded-reference", sum(r.storage_bytes for r in source), source)
            compiled = compiler(block, reader)
            if len(compiled.payload) != BLOCK_BYTES or (expert == 0 and sha(compiled.payload) != E0_SHA):
                raise ValueError("compiled Block differs from the admitted physical contract")
            artifact = write(output / f"expert-{expert:03d}.block", compiled.payload)
            block_rows.append({"expert_id": expert, **artifact,
                               "views": [v.to_dict() for v in compiled.tensors]})
    hidden = b"".join(struct.pack("<f", ((i * 17) % 257 - 128) / 128.0)[2:] for i in range(2048))
    inputs = [write(output / "hidden.bf16.raw", hidden),
              write(output / "routes.i32.raw", struct.pack("<8i", *ROUTES)),
              write(output / "weights.f32.raw", struct.pack("<8f", *WEIGHTS))]
    report = {"schema_version": 1, "kind": "qwen3-routed-bounded-reference-inputs",
              "model_revision": REVISION, "config_sha256": CONFIG_SHA, "index_sha256": INDEX_SHA,
              "source_layout_sha256": inspection.layout_sha256, "blocks": block_rows,
              "inputs": inputs, "route_order": list(ROUTES), "package_published": False,
              "cuda_executed": False, "native_numeric_gate_passed": False,
              "scope": "eight official offline-compiled Blocks, not an execution Package"}
    write(output / "inputs.pending.json", json.dumps(report, sort_keys=True).encode() + b"\n")
    (output / "inputs.pending.json").rename(output / "inputs.json")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true", required=True)
    args = parser.parse_args()
    try:
        report = prepare(args)
        print(json.dumps({"blocks": len(report["blocks"]), "cuda_executed": False,
                          "inputs_sha256": sha(regular(args.output / "inputs.json", 1024 * 1024))},
                         sort_keys=True))
    except (OSError, ValueError, MirageError, KeyError, TypeError) as error:
        parser.exit(1, f"Qwen routed measurement failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
