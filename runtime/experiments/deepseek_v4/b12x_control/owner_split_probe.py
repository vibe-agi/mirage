#!/usr/bin/env python3
"""Compare one full Top-6 B12X result with owner and tensor-parallel splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from b12x.moe.fused.w4a16.kernel import run_w4a16_moe
from b12x.moe.fused.w4a16.prepare import (
    W4A16ModelOptWeights,
    make_w4a16_packed_buffers,
    prepare_w4a16_packed_weights,
)


HIDDEN = 4096
INTERMEDIATE = 2048
TOP_K = 6
OWNER_EXPERTS = 128
TP_EXPERTS = 256
TP_INTERMEDIATE = INTERMEDIATE // 2


def load(path: Path, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
    size = 1
    for extent in shape:
        size *= extent
    return torch.from_file(str(path), dtype=dtype, size=size).reshape(shape).cuda()


def make_owner(
    source: W4A16ModelOptWeights,
    global_ids: torch.Tensor,
    owner: int,
) -> tuple[W4A16ModelOptWeights, torch.Tensor, torch.Tensor]:
    device = source.w13.device
    w13 = torch.zeros((OWNER_EXPERTS, 2 * INTERMEDIATE, HIDDEN // 2),
                      dtype=torch.uint8, device=device)
    w13_scale = torch.zeros((OWNER_EXPERTS, HIDDEN // 32, 2 * INTERMEDIATE),
                            dtype=torch.uint8, device=device)
    w2 = torch.zeros((OWNER_EXPERTS, HIDDEN, INTERMEDIATE // 2),
                     dtype=torch.uint8, device=device)
    w2_scale = torch.zeros((OWNER_EXPERTS, INTERMEDIATE // 32, HIDDEN),
                           dtype=torch.uint8, device=device)
    global_scale = torch.ones(OWNER_EXPERTS, dtype=torch.float32, device=device)

    selected: list[int] = []
    for ordinal, global_id in enumerate(global_ids.tolist()):
        if global_id // OWNER_EXPERTS != owner:
            continue
        local_id = global_id % OWNER_EXPERTS
        selected.append(local_id)
        w13[local_id].copy_(source.w13[ordinal])
        w13_scale[local_id].copy_(source.w13_scale[ordinal])
        w2[local_id].copy_(source.w2[ordinal])
        w2_scale[local_id].copy_(source.w2_scale[ordinal])
        global_scale[local_id] = source.w13_global_scale[ordinal]

    if not selected:
        raise RuntimeError(f"probe routes do not select owner {owner}")
    dummy = (candidate for candidate in range(OWNER_EXPERTS)
             if candidate not in selected)
    local_ids = []
    local_weights = []
    for global_id in global_ids.tolist():
        if global_id // OWNER_EXPERTS == owner:
            local_ids.append(global_id % OWNER_EXPERTS)
            local_weights.append(1.0)
        else:
            local_ids.append(next(dummy))
            local_weights.append(0.0)

    prepared = W4A16ModelOptWeights(
        w13=w13,
        w13_scale=w13_scale,
        w13_global_scale=global_scale,
        w2=w2,
        w2_scale=w2_scale,
        w2_global_scale=global_scale,
        workspace=torch.zeros(4 * torch.cuda.get_device_properties(0).multi_processor_count + 2,
                              dtype=torch.int32, device=device),
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_experts=OWNER_EXPERTS,
        is_gated=True,
        params_dtype=torch.bfloat16,
        source_format="fp4_e8m0_k32",
        weight_layout="modelopt",
        micro_w13_scale=w13_scale,
        micro_w13_global_scale=global_scale,
        micro_w2_scale=w2_scale,
        micro_w2_global_scale=global_scale,
        w13_layout="w31",
    )
    return (
        prepared,
        torch.tensor([local_ids], dtype=torch.int32, device=device),
        torch.tensor([local_weights], dtype=torch.float32, device=device),
    )


def make_tp_rank(
    source: W4A16ModelOptWeights,
    global_ids: torch.Tensor,
    rank: int,
) -> W4A16ModelOptWeights:
    device = source.w13.device
    w13 = torch.zeros((TP_EXPERTS, 2 * TP_INTERMEDIATE, HIDDEN // 2),
                      dtype=torch.uint8, device=device)
    w13_scale = torch.zeros((TP_EXPERTS, HIDDEN // 32, 2 * TP_INTERMEDIATE),
                            dtype=torch.uint8, device=device)
    w2 = torch.zeros((TP_EXPERTS, HIDDEN, TP_INTERMEDIATE // 2),
                     dtype=torch.uint8, device=device)
    w2_scale = torch.zeros((TP_EXPERTS, TP_INTERMEDIATE // 32, HIDDEN),
                           dtype=torch.uint8, device=device)
    row = rank * TP_INTERMEDIATE
    packed_column = rank * (TP_INTERMEDIATE // 2)
    scale_row = rank * (TP_INTERMEDIATE // 32)
    for ordinal, expert_id in enumerate(global_ids.tolist()):
        w13[expert_id, :TP_INTERMEDIATE].copy_(
            source.w13[ordinal, row:row + TP_INTERMEDIATE])
        w13[expert_id, TP_INTERMEDIATE:].copy_(
            source.w13[ordinal, INTERMEDIATE + row:
                       INTERMEDIATE + row + TP_INTERMEDIATE])
        w13_scale[expert_id, :, :TP_INTERMEDIATE].copy_(
            source.w13_scale[ordinal, :, row:row + TP_INTERMEDIATE])
        w13_scale[expert_id, :, TP_INTERMEDIATE:].copy_(
            source.w13_scale[ordinal, :, INTERMEDIATE + row:
                             INTERMEDIATE + row + TP_INTERMEDIATE])
        w2[expert_id].copy_(
            source.w2[ordinal, :, packed_column:
                      packed_column + TP_INTERMEDIATE // 2])
        w2_scale[expert_id].copy_(
            source.w2_scale[ordinal, scale_row:
                            scale_row + TP_INTERMEDIATE // 32])
    unit = torch.ones(TP_EXPERTS, dtype=torch.float32, device=device)
    return W4A16ModelOptWeights(
        w13=w13,
        w13_scale=w13_scale,
        w13_global_scale=unit,
        w2=w2,
        w2_scale=w2_scale,
        w2_global_scale=unit,
        workspace=torch.zeros(4 * torch.cuda.get_device_properties(0).multi_processor_count + 2,
                              dtype=torch.int32, device=device),
        hidden_size=HIDDEN,
        intermediate_size=TP_INTERMEDIATE,
        num_experts=TP_EXPERTS,
        is_gated=True,
        params_dtype=torch.bfloat16,
        source_format="fp4_e8m0_k32",
        weight_layout="modelopt",
        micro_w13_scale=w13_scale,
        micro_w13_global_scale=unit,
        micro_w2_scale=w2_scale,
        micro_w2_global_scale=unit,
        w13_layout="w31",
    )


def launch(
    input_: torch.Tensor,
    prepared: W4A16ModelOptWeights,
    ids: torch.Tensor,
    weights: torch.Tensor,
    output: torch.Tensor,
) -> None:
    scratch = torch.empty(TOP_K * 8 * 128 * 2, dtype=torch.bfloat16,
                          device=input_.device)
    run_w4a16_moe(
        input_, prepared, weights, ids,
        activation="silu",
        intermediate_cache13=torch.empty(1, dtype=torch.bfloat16,
                                         device=input_.device),
        intermediate_cache2=scratch,
        output=output,
        swiglu_limit=10.0,
    )


def timed_launch(callback, iterations: int) -> float:
    for _ in range(10):
        callback()
    torch.cuda.synchronize()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    for _ in range(iterations):
        callback()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) / iterations


def make_packed_tp_rank(
    package: Path,
    layer: int,
    global_ids: torch.Tensor,
    rank: int,
):
    root = package / "model" / "experts"
    index = json.loads((root / "index.json").read_text())
    blocks = {(item["layer_id"], item["expert_id"]): item
              for item in index["blocks"]}
    w13 = torch.zeros((TP_EXPERTS, 2 * TP_INTERMEDIATE, HIDDEN // 2),
                      dtype=torch.uint8, device="cuda")
    w13_scale = torch.zeros((TP_EXPERTS, 2 * TP_INTERMEDIATE, HIDDEN // 32),
                            dtype=torch.uint8, device="cuda")
    w2 = torch.zeros((TP_EXPERTS, HIDDEN, TP_INTERMEDIATE // 2),
                     dtype=torch.uint8, device="cuda")
    w2_scale = torch.zeros((TP_EXPERTS, HIDDEN, TP_INTERMEDIATE // 32),
                           dtype=torch.uint8, device="cuda")
    row = rank * TP_INTERMEDIATE
    packed_column = rank * (TP_INTERMEDIATE // 2)
    scale_column = rank * (TP_INTERMEDIATE // 32)
    descriptor = os.open(root / "experts.pack", os.O_RDONLY | os.O_CLOEXEC)
    try:
        for expert_id in global_ids.tolist():
            block = blocks[(layer, expert_id)]
            views = {view["role"]: view for view in block["tensors"]}

            def read(role: str, shape: tuple[int, ...]) -> torch.Tensor:
                view = views[role]
                payload = os.pread(
                    descriptor, view["length"],
                    block["pack_offset"] + view["block_offset"])
                if (len(payload) != view["length"] or
                        hashlib.sha256(payload).hexdigest() != view["sha256"]):
                    raise RuntimeError(f"source {role} differs")
                return torch.frombuffer(bytearray(payload), dtype=torch.uint8).reshape(shape)

            w1 = read("w1_weight_fp4", (INTERMEDIATE, HIDDEN // 2))
            w3 = read("w3_weight_fp4", (INTERMEDIATE, HIDDEN // 2))
            s1 = read("w1_scale_e8m0", (INTERMEDIATE, HIDDEN // 32))
            s3 = read("w3_scale_e8m0", (INTERMEDIATE, HIDDEN // 32))
            down = read("w2_weight_fp4", (HIDDEN, INTERMEDIATE // 2))
            down_scale = read("w2_scale_e8m0", (HIDDEN, INTERMEDIATE // 32))
            w13[expert_id, :TP_INTERMEDIATE].copy_(
                w1[row:row + TP_INTERMEDIATE].cuda())
            w13[expert_id, TP_INTERMEDIATE:].copy_(
                w3[row:row + TP_INTERMEDIATE].cuda())
            w13_scale[expert_id, :TP_INTERMEDIATE].copy_(
                s1[row:row + TP_INTERMEDIATE].cuda())
            w13_scale[expert_id, TP_INTERMEDIATE:].copy_(
                s3[row:row + TP_INTERMEDIATE].cuda())
            w2[expert_id].copy_(
                down[:, packed_column:packed_column + TP_INTERMEDIATE // 2].cuda())
            w2_scale[expert_id].copy_(
                down_scale[:, scale_column:
                           scale_column + TP_INTERMEDIATE // 32].cuda())
    finally:
        os.close(descriptor)
    unit = torch.ones(TP_EXPERTS, dtype=torch.float32, device="cuda")
    return prepare_w4a16_packed_weights(
        w13, w13_scale, unit, w2, w2_scale, unit,
        activation="silu", params_dtype=torch.bfloat16,
        source_format="fp4_e8m0_k32", w13_layout="w31",
        reuse_input_storage=True)


def packed_launch(
    input_: torch.Tensor,
    prepared,
    ids: torch.Tensor,
    weights: torch.Tensor,
    buffers,
) -> None:
    run_w4a16_moe(
        input_, prepared, weights, ids,
        activation="silu",
        intermediate_cache13=buffers.intermediate_cache13,
        intermediate_cache2=buffers.intermediate_cache2,
        output=buffers.output,
        fc1_c_tmp=buffers.fc1_c_tmp,
        fc2_c_tmp=buffers.fc2_c_tmp,
        packed_route_indices=buffers.packed_route_indices,
        block_expert_ids=buffers.block_expert_ids,
        packed_route_count=buffers.packed_route_count,
        expert_offsets=buffers.expert_offsets,
        swiglu_limit=10.0,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact_dir", type=Path)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--package", type=Path)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--packed-output", type=Path)
    args = parser.parse_args()
    if args.packed_output is not None and (
        args.package is None or args.packed_output.exists()
    ):
        raise ValueError("fresh --packed-output requires --package")
    root = args.artifact_dir

    input_ = load(root / "input.bf16", torch.bfloat16, (1, HIDDEN))
    receipt = json.loads((root / "receipt.json").read_text())
    global_ids = torch.tensor(receipt["global_expert_ids"], dtype=torch.int32,
                              device="cuda")
    route_weights = load(root / "weights.f32", torch.float32, (TOP_K,))
    unit = load(root / "unit.f32", torch.float32, (TOP_K,))
    source = W4A16ModelOptWeights(
        w13=load(root / "w13.u8", torch.uint8,
                 (TOP_K, 2 * INTERMEDIATE, HIDDEN // 2)),
        w13_scale=load(root / "w13_scale.u8", torch.uint8,
                       (TOP_K, HIDDEN // 32, 2 * INTERMEDIATE)),
        w13_global_scale=unit,
        w2=load(root / "w2.u8", torch.uint8,
                (TOP_K, HIDDEN, INTERMEDIATE // 2)),
        w2_scale=load(root / "w2_scale.u8", torch.uint8,
                      (TOP_K, INTERMEDIATE // 32, HIDDEN)),
        w2_global_scale=unit,
        workspace=torch.empty(0, dtype=torch.int32, device="cuda"),
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_experts=TOP_K,
        is_gated=True,
        params_dtype=torch.bfloat16,
        source_format="fp4_e8m0_k32",
        weight_layout="modelopt",
        micro_w13_scale=None,
        micro_w13_global_scale=None,
        micro_w2_scale=None,
        micro_w2_global_scale=None,
        w13_layout="w31",
    )

    outputs = []
    timings = []
    for owner in range(2):
        prepared, ids, mask = make_owner(source, global_ids, owner)
        weights = route_weights.reshape(1, TOP_K) * mask
        output = torch.empty((1, HIDDEN), dtype=torch.bfloat16, device="cuda")
        callback = lambda p=prepared, i=ids, w=weights, o=output: launch(
            input_, p, i, w, o)
        timings.append(timed_launch(callback, args.iterations))
        outputs.append(output.clone())

    tp_outputs = []
    tp_timings = []
    ids = global_ids.reshape(1, TOP_K)
    weights = route_weights.reshape(1, TOP_K)
    for rank in range(2):
        prepared = make_tp_rank(source, global_ids, rank)
        output = torch.empty((1, HIDDEN), dtype=torch.bfloat16, device="cuda")
        callback = lambda p=prepared, o=output: launch(
            input_, p, ids, weights, o)
        tp_timings.append(timed_launch(callback, args.iterations))
        tp_outputs.append(output.clone())
        del prepared
        torch.cuda.empty_cache()

    packed_outputs = []
    packed_timings = []
    if args.package is not None:
        for rank in range(2):
            prepared = make_packed_tp_rank(
                args.package, args.layer, global_ids, rank)
            buffers = make_w4a16_packed_buffers(
                prepared, m=1, topk=TOP_K, dtype=torch.bfloat16,
                device=input_.device)
            callback = lambda p=prepared, b=buffers: packed_launch(
                input_, p, ids, weights, b)
            packed_timings.append(timed_launch(callback, args.iterations))
            packed_outputs.append(buffers.output.clone())
            del callback, buffers, prepared
            torch.cuda.empty_cache()

    expected = load(root / "reference_output.bf16", torch.bfloat16, (1, HIDDEN))
    combined_fp32 = outputs[0].float() + outputs[1].float()
    combined = combined_fp32.to(torch.bfloat16)
    expected_fp32 = expected.float()
    cosine = torch.nn.functional.cosine_similarity(
        combined_fp32.flatten(), expected_fp32.flatten(), dim=0)
    max_abs = (combined_fp32 - expected_fp32).abs().max()
    tp_combined_fp32 = tp_outputs[0].float() + tp_outputs[1].float()
    tp_combined = tp_combined_fp32.to(torch.bfloat16)
    tp_cosine = torch.nn.functional.cosine_similarity(
        tp_combined_fp32.flatten(), expected_fp32.flatten(), dim=0)
    tp_max_abs = (tp_combined_fp32 - expected_fp32).abs().max()
    result = {
        "bit_exact_after_bf16_sum": bool(torch.equal(combined, expected)),
        "cosine": float(cosine),
        "max_abs": float(max_abs),
        "owner_kernel_ms": timings,
        "parallel_compute_ceiling_ms": max(timings),
        "serial_control_ms": sum(timings),
        "tp_bit_exact_after_bf16_sum": bool(torch.equal(tp_combined, expected)),
        "tp_cosine": float(tp_cosine),
        "tp_max_abs": float(tp_max_abs),
        "tp_kernel_ms": tp_timings,
        "tp_parallel_compute_ceiling_ms": max(tp_timings),
        "tp_speedup_vs_owner": max(timings) / max(tp_timings),
    }
    if packed_outputs:
        packed_combined_fp32 = packed_outputs[0].float() + packed_outputs[1].float()
        if args.packed_output is not None:
            packed_combined_fp32.cpu().numpy().tofile(args.packed_output)
        result.update({
            "packed_tp_bit_exact_after_bf16_sum": bool(torch.equal(
                packed_combined_fp32.to(torch.bfloat16), expected)),
            "packed_tp_cosine": float(torch.nn.functional.cosine_similarity(
                packed_combined_fp32.flatten(), expected_fp32.flatten(), dim=0)),
            "packed_tp_max_abs": float(
                (packed_combined_fp32 - expected_fp32).abs().max()),
            "packed_tp_kernel_ms": packed_timings,
            "packed_tp_parallel_compute_ceiling_ms": max(packed_timings),
            "packed_tp_speedup_vs_owner": max(timings) / max(packed_timings),
        })
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
