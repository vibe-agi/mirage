#!/usr/bin/env python3
"""Freeze one DeepSeek-V4 layer/owner in B12X's native W4A16 layout."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import tempfile
from pathlib import Path

import torch
from b12x.moe.fused.w4a16.prepare import _pack_e8m0_k32_scales


EXPERTS = 128
HIDDEN = 4096
INTERMEDIATE = 2048
ROLE_BYTES = {
    "w1_weight_fp4": 4_194_304,
    "w1_scale_e8m0": 262_144,
    "w2_weight_fp4": 4_194_304,
    "w2_scale_e8m0": 262_144,
    "w3_weight_fp4": 4_194_304,
    "w3_scale_e8m0": 262_144,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--owner", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    if not 0 <= args.layer < 43:
        raise ValueError("layer must be in [0,43)")
    output = args.output.resolve()
    if output.exists() or output.is_symlink():
        raise ValueError("output must not exist")

    root = args.package.resolve() / "model" / "experts"
    index_path, pack_path = root / "index.json", root / "experts.pack"
    index = json.loads(index_path.read_text())
    if (index.get("kernel_id") != "deepseek_v4.fp4_routed_expert.v1" or
            index.get("quantization_id") != "fp4-e2m1-ue8m0-a128-w32-v1" or
            index.get("target_sm") != "sm_121" or
            index.get("arena_slot_bytes") != 13_369_344):
        raise ValueError("source Expert Package contract differs")
    blocks = {(item["layer_id"], item["expert_id"]): item
              for item in index["blocks"]}
    start = args.owner * EXPERTS
    selected = [blocks[(args.layer, expert)]
                for expert in range(start, start + EXPERTS)]

    descriptor = os.open(pack_path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_size != index["pack_bytes"]:
            raise ValueError("source Expert pack FD differs")

        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
        try:
            w13_scale = torch.empty((EXPERTS, 2 * INTERMEDIATE, HIDDEN // 32),
                                    dtype=torch.uint8)
            w2_scale = torch.empty((EXPERTS, HIDDEN, INTERMEDIATE // 32),
                                   dtype=torch.uint8)
            with (temporary / "w13.u8").open("wb") as w13, \
                    (temporary / "w2.u8").open("wb") as w2:
                for local, block in enumerate(selected):
                    views = {view["role"]: view for view in block["tensors"]}
                    if set(views) != set(ROLE_BYTES):
                        raise ValueError("source Expert roles differ")

                    def read(role: str) -> bytes:
                        view = views[role]
                        length = ROLE_BYTES[role]
                        if view["length"] != length:
                            raise ValueError(f"source {role} extent differs")
                        payload = os.pread(
                            descriptor, length,
                            block["pack_offset"] + view["block_offset"])
                        if (len(payload) != length or
                                hashlib.sha256(payload).hexdigest() != view["sha256"]):
                            raise ValueError(f"source {role} digest differs")
                        return payload

                    w13.write(read("w1_weight_fp4"))
                    w13.write(read("w3_weight_fp4"))
                    w2.write(read("w2_weight_fp4"))
                    w13_scale[local, :INTERMEDIATE].copy_(
                        torch.frombuffer(bytearray(read("w1_scale_e8m0")),
                                         dtype=torch.uint8).reshape(INTERMEDIATE, HIDDEN // 32))
                    w13_scale[local, INTERMEDIATE:].copy_(
                        torch.frombuffer(bytearray(read("w3_scale_e8m0")),
                                         dtype=torch.uint8).reshape(INTERMEDIATE, HIDDEN // 32))
                    w2_scale[local].copy_(
                        torch.frombuffer(bytearray(read("w2_scale_e8m0")),
                                         dtype=torch.uint8).reshape(HIDDEN, INTERMEDIATE // 32))
                w13.flush()
                w2.flush()
                os.fsync(w13.fileno())
                os.fsync(w2.fileno())

            packed_w13_scale = _pack_e8m0_k32_scales(
                w13_scale.cuda(), size_k=HIDDEN, size_n=2 * INTERMEDIATE).cpu()
            packed_w2_scale = _pack_e8m0_k32_scales(
                w2_scale.cuda(), size_k=INTERMEDIATE, size_n=HIDDEN).cpu()
            (temporary / "w13_scale.u8").write_bytes(
                packed_w13_scale.numpy().tobytes())
            (temporary / "w2_scale.u8").write_bytes(
                packed_w2_scale.numpy().tobytes())

            artifacts = {}
            for name in ("w13.u8", "w13_scale.u8", "w2.u8", "w2_scale.u8"):
                path = temporary / name
                artifacts[name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
            receipt = {
                "schema_version": 1,
                "source_package_sha256": index["pack_sha256"],
                "source_index_sha256": sha256(index_path),
                "layer": args.layer,
                "owner": args.owner,
                "global_expert_start": start,
                "experts": EXPERTS,
                "target_sm": "sm_121",
                "provider_layout": "b12x-w4a16-modelopt-w31-e8m0-k32",
                "artifacts": artifacts,
            }
            (temporary / "receipt.json").write_text(
                json.dumps(receipt, indent=2, sort_keys=True) + "\n")
            for path in temporary.iterdir():
                with path.open("rb") as stream:
                    os.fsync(stream.fileno())
                path.chmod(0o444)
            temporary.chmod(0o555)
            os.rename(temporary, output)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
    finally:
        os.close(descriptor)
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
