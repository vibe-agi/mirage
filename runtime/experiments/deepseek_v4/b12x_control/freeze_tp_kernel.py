#!/usr/bin/env python3
"""Freeze the pinned B12X V4 C1/Top-6 packed TP2 kernels."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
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
import b12x.moe.fused.w4a16.kernel as w4a16


FUSED_NAME = "deepseek_v4_w4a16_m1_e256_i1024_fused"
FUSED_PREFIX = "mirage_deepseek_v4_w4a16_m1_e256_i1024_fused"
SUM_NAME = "deepseek_v4_w4a16_m1_e256_i1024_sum"
SUM_PREFIX = "mirage_deepseek_v4_w4a16_m1_e256_i1024_sum"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output.is_symlink():
        raise ValueError("output must not exist")

    torch.cuda.set_device(0)
    torch.empty(1, device="cuda")
    properties = torch.cuda.get_device_properties(0)
    if (properties.major, properties.minor, properties.multi_processor_count) != (
        12,
        1,
        48,
    ):
        raise RuntimeError("TP kernel freeze requires NVIDIA GB10 sm_121/48-SM")

    fused = w4a16.compile_w4a16_fused_moe(
        size_m=1,
        hidden_size=4096,
        intermediate_size=1024,
        num_experts=256,
        top_k=6,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        moe_block_size=8,
        max_m_blocks=6,
        element_dtype="bf16",
        fast_math=True,
        sms=48,
        max_shared_mem=properties.shared_memory_per_block_optin,
        scale_format="e8m0_k32",
        swiglu_limit=10.0,
        weight_layout="packed",
        direct_topk_routes=True,
        tc_decode_fused_sum=False,
    )
    topk_sum = w4a16.compile_w4a16_topk_sum(
        m=1, topk=6, hidden_size=4096, element_dtype="bf16"
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        fused.compiled.export_to_c(str(temporary), FUSED_NAME, FUSED_PREFIX)
        topk_sum.compiled.export_to_c(str(temporary), SUM_NAME, SUM_PREFIX)
        artifacts = {}
        for name in (FUSED_NAME, SUM_NAME):
            for suffix in ("h", "o"):
                path = temporary / f"{name}.{suffix}"
                artifacts[path.name] = {
                    "bytes": path.stat().st_size,
                    "sha256": aot.file_sha256(path),
                }
        receipt = {
            "schema_version": 1,
            "provider": "b12x",
            "provider_version": importlib.metadata.version("b12x"),
            "target_sm": "sm_121",
            "geometry": {
                "tokens": 1,
                "hidden": 4096,
                "intermediate": 1024,
                "experts": 256,
                "top_k": 6,
                "activation": "silu",
                "swiglu_limit": 10.0,
                "weight_layout": "packed",
                "scale_format": "e8m0_k32",
                "moe_block_size": fused.moe_block_size,
                "max_m_blocks": fused.max_m_blocks,
                "blocks_per_sm": fused.blocks_per_sm,
                "grid_x": 48 * fused.blocks_per_sm,
                "direct_topk_routes": fused.direct_topk_routes,
                "tc_decode_fused_sum": fused.tc_decode_fused_sum,
            },
            "sources": {
                "w4a16_kernel.py": aot.file_sha256(Path(w4a16.__file__)),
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
