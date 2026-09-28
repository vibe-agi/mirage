#!/usr/bin/env python3
"""Compare bounded B12X V4.1 FC1 layout variants with the frozen Oracle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from b12x.moe.fused.w4a16.kernel import run_w4a16_moe
from b12x.moe.fused.w4a16.prepare import (
    W4A16ModelOptWeights,
    W4A16PackedWeights,
)


HIDDEN = 5120
INTERMEDIATE = 2304
TOP_K = 6


def load(path: Path, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
    elements = 1
    for extent in shape:
        elements *= extent
    return torch.from_file(str(path), dtype=dtype, size=elements).reshape(shape).cuda()


def metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float | int]:
    left, right = actual.float().flatten(), expected.float().flatten()
    delta = left - right
    return {
        "different_bf16": int(torch.count_nonzero(actual != expected)),
        "cosine": float(F.cosine_similarity(left, right, dim=0)),
        "relative_l2": float(torch.linalg.vector_norm(delta) /
                             torch.linalg.vector_norm(right)),
        "max_abs": float(delta.abs().max()),
        "actual_norm": float(torch.linalg.vector_norm(left)),
        "expected_norm": float(torch.linalg.vector_norm(right)),
    }


def run(prepared: object, input_: torch.Tensor, ids: torch.Tensor,
        weights: torch.Tensor, fc1_fc2: torch.Tensor,
        scratch: torch.Tensor) -> torch.Tensor:
    output = torch.empty((1, HIDDEN), dtype=torch.bfloat16, device="cuda")
    run_w4a16_moe(
        input_, prepared, weights, ids, activation="silu",
        intermediate_cache13=fc1_fc2, intermediate_cache2=scratch,
        output=output, swiglu_limit=10.0,
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    receipt = json.loads((args.artifact / "receipt.json").read_text())
    expert_ids = tuple(receipt["expert_ids"])
    owner = receipt["owner"]
    if owner not in (0, 1):
        raise ValueError("B12X subset owner differs")
    if len(expert_ids) != TOP_K or len(set(expert_ids)) != TOP_K:
        raise ValueError("B12X subset Expert identity differs")

    input_ = load(args.oracle / "input_bf16.bin", torch.bfloat16, (1, HIDDEN))
    route_ids = torch.from_file(str(args.oracle / "route_ids_i64.bin"),
                                dtype=torch.int64, size=TOP_K).tolist()
    route_weights = torch.from_file(str(args.oracle / "route_weights_fp32.bin"),
                                    dtype=torch.float32, size=TOP_K).tolist()
    weight_by_expert = dict(zip(route_ids, route_weights, strict=True))

    packed = receipt["provider_layout"] == "b12x-w4a16-packed-w31-e8m0-k32"
    if args.output is not None and (not packed or args.output.exists()):
        raise ValueError("fresh --output requires one packed provider result")
    base_w13 = load(
        args.artifact / "w13.u8", torch.int32 if packed else torch.uint8,
        ((TOP_K, HIDDEN // 16, (2 * INTERMEDIATE // 64) * 128) if packed else
         (TOP_K, 2 * INTERMEDIATE, HIDDEN // 2)),
    )
    base_s13 = load(args.artifact / "w13_scale.u8", torch.uint8,
                    (TOP_K, HIDDEN // 32, 2 * INTERMEDIATE))
    w2 = load(
        args.artifact / "w2.u8", torch.int32 if packed else torch.uint8,
        ((TOP_K, INTERMEDIATE // 16, (HIDDEN // 64) * 128) if packed else
         (TOP_K, HIDDEN, INTERMEDIATE // 2)),
    )
    s2 = load(args.artifact / "w2_scale.u8", torch.uint8,
              (TOP_K, INTERMEDIATE // 32, HIDDEN))
    if packed:
        variants = {"packed": (base_w13, base_s13, "packed")}
    else:
        swapped_w13 = torch.cat(
            (base_w13[:, INTERMEDIATE:], base_w13[:, :INTERMEDIATE]), dim=1
        ).contiguous()
        swapped_s13 = torch.cat(
            (base_s13[:, :, INTERMEDIATE:], base_s13[:, :, :INTERMEDIATE]), dim=2
        ).contiguous()
        variants = {
            "gate_up_w31": (base_w13, base_s13, "w31"),
            "up_gate_w13": (swapped_w13, base_s13, "w13"),
            "swapped_control_w31": (swapped_w13, swapped_s13, "w31"),
        }

    unit = torch.ones(TOP_K, dtype=torch.float32, device="cuda")
    workspace = torch.zeros(4 * torch.cuda.get_device_properties(0).multi_processor_count + 2,
                            dtype=torch.int32, device="cuda")
    scratch_u32 = ((INTERMEDIATE // 2 + 127) // 128) * 128 * TOP_K
    scratch = torch.empty(scratch_u32 * 2, dtype=torch.bfloat16, device="cuda")
    fc1_fc2 = torch.empty(TOP_K * max(2 * INTERMEDIATE, HIDDEN),
                          dtype=torch.bfloat16, device="cuda")
    ids = torch.arange(TOP_K, dtype=torch.int32, device="cuda").reshape(1, TOP_K)
    results: dict[str, object] = {}
    for name, (w13, s13, layout) in variants.items():
        common = dict(
            w13=w13, w13_scale=s13, w13_global_scale=unit,
            w2=w2, w2_scale=s2, w2_global_scale=unit,
            workspace=workspace, hidden_size=HIDDEN,
            intermediate_size=INTERMEDIATE, num_experts=TOP_K,
            is_gated=True, params_dtype=torch.bfloat16,
            source_format="fp4_e8m0_k32", w13_layout=layout,
        )
        prepared = (W4A16PackedWeights(**common, scale_format="e8m0_k32")
                    if packed else W4A16ModelOptWeights(
                        **common, weight_layout="modelopt",
                        micro_w13_scale=s13, micro_w13_global_scale=unit,
                        micro_w2_scale=s2, micro_w2_global_scale=unit,
                    ))
        rows = {}
        for slot, expert in enumerate(expert_ids):
            if expert not in weight_by_expert:
                continue
            weights = torch.zeros((1, TOP_K), dtype=torch.float32, device="cuda")
            weights[0, slot] = weight_by_expert[expert]
            output = run(prepared, input_, ids, weights, fc1_fc2, scratch)
            expected = load(args.oracle / f"expert_{expert}_output_bf16.bin",
                            torch.bfloat16, (1, HIDDEN))
            rows[str(expert)] = metrics(output, expected)
        full_weights = torch.tensor(
            [[weight_by_expert.get(expert, 0.0) for expert in expert_ids]],
            dtype=torch.float32, device="cuda",
        )
        callback = lambda: run(prepared, input_, ids, full_weights,
                               fc1_fc2, scratch)
        for _ in range(10):
            output = callback()
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        begin.record()
        for _ in range(200):
            output = callback()
        end.record()
        end.synchronize()
        if args.output is not None:
            args.output.write_bytes(output.view(torch.uint8).cpu().numpy().tobytes())
        rows["full"] = metrics(
            output,
            load(args.oracle / f"routed_rank{owner}_fp32.bin", torch.float32,
                 (1, HIDDEN)),
        )
        rows["full"]["mean_ms"] = begin.elapsed_time(end) / 200
        results[name] = rows
    torch.cuda.synchronize()
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
