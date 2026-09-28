#!/usr/bin/env python3
"""Freeze the pinned B12X DeepSeek-V4 M=1/Top-6/128-Expert kernel."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import tempfile
from pathlib import Path

import torch
import cuda.bindings.driver as cuda
import b12x.moe.fused.micro as micro
from b12x.moe.fused.w4a16.kernel import _compile_w4a16_small_m_direct


NAME = "deepseek_v4_w4a16_m1_e128"
PREFIX = "mirage_deepseek_v4_w4a16_m1_e128"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output.is_symlink():
        raise ValueError("output must not exist")

    torch.cuda.set_device(0)
    torch.empty(1, device="cuda")
    # b12x 0.15.3 omits the export-only stream annotation. Runtime/JIT calls
    # already pass the same CUstream; this only makes its generated C ABI typed.
    micro.cuda = cuda
    call = micro.MoEMicroKernelBackend.__call__
    call.__annotations__["stream"] = "cuda.CUstream"
    call.__wrapped__.__annotations__["stream"] = "cuda.CUstream"
    properties = torch.cuda.get_device_properties(0)
    if (properties.major, properties.minor, properties.multi_processor_count) != (12, 1, 48):
        raise RuntimeError("owner kernel freeze requires NVIDIA GB10 sm_121/48-SM")
    launch = _compile_w4a16_small_m_direct(
        m=1,
        hidden_size=4096,
        intermediate_size=2048,
        num_experts=128,
        topk=6,
        activation="silu",
        fast_math=True,
        topk_ids_dtype=torch.int32,
        device=torch.device("cuda", 0),
        scale_format="e8m0_k32",
        swiglu_limit=10.0,
        w13_layout="w31",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        launch.compiled.export_to_c(str(temporary), NAME, PREFIX)
        artifacts = {}
        for suffix in ("h", "o"):
            path = temporary / f"{NAME}.{suffix}"
            artifacts[path.name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
        receipt = {
            "schema_version": 1,
            "provider": "b12x",
            "provider_version": importlib.metadata.version("b12x"),
            "target_sm": "sm_121",
            "geometry": {
                "tokens": 1,
                "hidden": 4096,
                "intermediate": 2048,
                "experts": 128,
                "top_k": 6,
                "activation": "silu",
                "swiglu_limit": 10.0,
                "weight_layout": "modelopt-w31",
                "scale_format": "e8m0_k32",
                "grid_x": launch.grid_x,
            },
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
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
