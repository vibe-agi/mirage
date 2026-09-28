"""Numerical-first K-shard probe for the frozen GLM attention O projection.

This is an offline experiment, not an online Runtime path.  It answers one
bounded question before a distributed attention implementation is attempted:
can two independent K-half projections be reduced to the exact BF16 output of
the existing full-K DeepGEMM kernel?
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import time
from pathlib import Path


ROWS = 6_144
COLUMNS = 16_384
HALF_COLUMNS = COLUMNS // 2
SCALE_COLUMNS = 32
HALF_SCALE_COLUMNS = SCALE_COLUMNS // 2

_ARTIFACTS = {
    "input_fp8.bin": (
        16_384,
        "cadb707e88c999ead35aaf7e8a2cf21d7a5198fd5082b06dab5c7b5e72105887",
    ),
    "candidate_input_scale.bin": (
        512,
        "a977d30a30ea5db0b193c1e398169c5dff3df5b5e39d0b690e88128083056473",
    ),
    "weight.bin": (
        100_663_296,
        "b04bfbfda0fe93fa4896e757b966cd622f188dbfb38b47a1211e9b43a0757d42",
    ),
    "weight_scale.bin": (
        786_432,
        "46b9f88cfe6ca70032e909fcd48ec71ea6fbc784017bebc1dbe22ffc80050a2f",
    ),
    "o_output.bin": (
        12_288,
        "fcf9b0387eba0be43eb1738712bf58a66ec53d3629057611df43b1b85b8a7d06",
    ),
}


class ProbeError(RuntimeError):
    pass


def _read_regular(path: Path, expected_bytes: int, expected_sha256: str) -> bytes:
    flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size != expected_bytes:
            raise ProbeError(f"artifact shape differs: {path.name}")
        chunks: list[bytes] = []
        remaining = expected_bytes
        while remaining:
            chunk = os.read(fd, remaining)
            if not chunk:
                raise ProbeError(f"short artifact: {path.name}")
            chunks.append(chunk)
            remaining -= len(chunk)
        after = os.fstat(fd)
        stable = lambda value: (
            value.st_dev,
            value.st_ino,
            value.st_mode,
            value.st_nlink,
            value.st_uid,
            value.st_gid,
            value.st_size,
            value.st_mtime_ns,
            value.st_ctime_ns,
        )
        if stable(after) != stable(before):
            raise ProbeError(f"artifact changed while reading: {path.name}")
    finally:
        os.close(fd)
    payload = b"".join(chunks)
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ProbeError(f"artifact digest differs: {path.name}")
    return payload


def _metrics(actual, expected) -> dict[str, object]:
    import torch

    actual_float = actual.float()
    expected_float = expected.float()
    delta = (actual_float - expected_float).abs()
    return {
        "bit_exact": bool(
            torch.equal(actual.contiguous().view(torch.uint8),
                        expected.contiguous().view(torch.uint8))
        ),
        "different_elements": int((actual != expected).sum().item()),
        "max_abs": float(delta.max().item()),
        "mean_abs": float(delta.mean().item()),
        "cosine": float(
            torch.nn.functional.cosine_similarity(
                actual_float.reshape(1, -1), expected_float.reshape(1, -1)
            ).item()
        ),
    }


def _benchmark(operation, *, warmup: int, iterations: int) -> float:
    import torch

    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        operation()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end)) / iterations


def run(root: Path, *, warmup: int, iterations: int) -> dict[str, object]:
    if warmup < 1 or iterations < 1:
        raise ProbeError("warmup and iterations must be positive")
    artifacts = {
        name: _read_regular(root / name, size, digest)
        for name, (size, digest) in _ARTIFACTS.items()
    }

    import torch
    from vllm.utils.deep_gemm import fp8_gemm_nt

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
        raise ProbeError("probe requires one sm_121 GPU")
    torch.cuda.set_device(0)

    input_full = torch.frombuffer(
        bytearray(artifacts["input_fp8.bin"]), dtype=torch.float8_e4m3fn
    ).reshape(1, COLUMNS).to("cuda")
    input_scale_storage = torch.frombuffer(
        bytearray(artifacts["candidate_input_scale.bin"]), dtype=torch.int32
    ).to("cuda")
    input_scale_full = torch.as_strided(
        input_scale_storage, (1, SCALE_COLUMNS), (1, 4)
    )
    weight_full = torch.frombuffer(
        bytearray(artifacts["weight.bin"]), dtype=torch.float8_e4m3fn
    ).reshape(ROWS, COLUMNS).to("cuda")
    weight_scale_storage = torch.frombuffer(
        bytearray(artifacts["weight_scale.bin"]), dtype=torch.int32
    ).to("cuda")
    weight_scale_full = torch.as_strided(
        weight_scale_storage, (ROWS, SCALE_COLUMNS), (1, ROWS)
    )
    expected = torch.frombuffer(
        bytearray(artifacts["o_output.bin"]), dtype=torch.bfloat16
    ).reshape(1, ROWS).to("cuda")

    input_halves = []
    input_scale_halves = []
    weight_halves = []
    weight_scale_halves = []
    for rank in range(2):
        first_column = rank * HALF_COLUMNS
        first_scale = rank * HALF_SCALE_COLUMNS
        input_halves.append(
            input_full[:, first_column : first_column + HALF_COLUMNS].contiguous()
        )
        # The input scale has a four-row TMA footprint.  Slicing its backing
        # storage preserves all padded rows rather than only its logical span.
        scale_begin = first_scale * 4
        scale_storage = input_scale_storage[
            scale_begin : scale_begin + HALF_SCALE_COLUMNS * 4
        ].contiguous()
        input_scale_halves.append(
            torch.as_strided(scale_storage, (1, HALF_SCALE_COLUMNS), (1, 4))
        )
        weight_halves.append(
            weight_full[
                :, first_column : first_column + HALF_COLUMNS
            ].contiguous()
        )
        scale_begin = first_scale * ROWS
        scale_storage = weight_scale_storage[
            scale_begin : scale_begin + HALF_SCALE_COLUMNS * ROWS
        ].contiguous()
        weight_scale_halves.append(
            torch.as_strided(
                scale_storage, (ROWS, HALF_SCALE_COLUMNS), (1, ROWS)
            )
        )

    full = torch.empty((1, ROWS), dtype=torch.bfloat16, device="cuda")
    full_fp32 = torch.empty((1, ROWS), dtype=torch.float32, device="cuda")
    partial_bf16 = [
        torch.empty((1, ROWS), dtype=torch.bfloat16, device="cuda")
        for _ in range(2)
    ]

    def project(rank: int, output, *, c=None) -> None:
        fp8_gemm_nt(
            (input_halves[rank], input_scale_halves[rank]),
            (weight_halves[rank], weight_scale_halves[rank]),
            output,
            c=c,
            is_deep_gemm_e8m0_used=True,
        )

    fp8_gemm_nt(
        (input_full, input_scale_full),
        (weight_full, weight_scale_full),
        full,
        is_deep_gemm_e8m0_used=True,
    )
    fp8_gemm_nt(
        (input_full, input_scale_full),
        (weight_full, weight_scale_full),
        full_fp32,
        is_deep_gemm_e8m0_used=True,
    )
    project(0, partial_bf16[0])
    project(1, partial_bf16[1])
    torch.cuda.synchronize()

    reduced_bf16 = partial_bf16[0] + partial_bf16[1]
    reduced_fp32 = (
        partial_bf16[0].float() + partial_bf16[1].float()
    ).to(torch.bfloat16)

    accumulated = torch.empty_like(expected)
    project(1, accumulated, c=partial_bf16[0])
    accumulated_reverse = torch.empty_like(expected)
    project(0, accumulated_reverse, c=partial_bf16[1])
    torch.cuda.synchronize()

    fp32_probe: dict[str, object]
    try:
        partial_fp32 = [
            torch.empty((1, ROWS), dtype=torch.float32, device="cuda")
            for _ in range(2)
        ]
        project(0, partial_fp32[0])
        project(1, partial_fp32[1])
        accumulated_fp32 = torch.empty_like(partial_fp32[0])
        accumulated_fp32_reverse = torch.empty_like(partial_fp32[0])
        project(1, accumulated_fp32, c=partial_fp32[0])
        project(0, accumulated_fp32_reverse, c=partial_fp32[1])
        torch.cuda.synchronize()
        reduced_fp32_partials = (
            partial_fp32[0] + partial_fp32[1]
        ).to(torch.bfloat16)
        fp32_probe = {
            "supported": True,
            "full_fp32_cast_numeric": _metrics(
                full_fp32.to(torch.bfloat16), expected
            ),
            "reduced_vs_full_fp32_numeric": _metrics(
                partial_fp32[0] + partial_fp32[1], full_fp32
            ),
            "reduced_numeric": _metrics(reduced_fp32_partials, expected),
            "deepgemm_c_accumulation_numeric": _metrics(
                accumulated_fp32.to(torch.bfloat16), expected
            ),
            "deepgemm_c_accumulation_reverse_numeric": _metrics(
                accumulated_fp32_reverse.to(torch.bfloat16), expected
            ),
        }
    except (RuntimeError, TypeError, ValueError) as error:
        torch.cuda.synchronize()
        fp32_probe = {"supported": False, "reason": str(error)}

    timings = {
        "full_ms": _benchmark(
            lambda: fp8_gemm_nt(
                (input_full, input_scale_full),
                (weight_full, weight_scale_full),
                full,
                is_deep_gemm_e8m0_used=True,
            ),
            warmup=warmup,
            iterations=iterations,
        ),
        "half_ms": [
            _benchmark(
                lambda rank=rank: project(rank, partial_bf16[rank]),
                warmup=warmup,
                iterations=iterations,
            )
            for rank in range(2)
        ],
    }
    timings["ideal_parallel_halves_ms"] = max(timings["half_ms"])
    timings["ideal_compute_speedup"] = (
        timings["full_ms"] / timings["ideal_parallel_halves_ms"]
    )

    return {
        "schema_version": 1,
        "kind": "mirage.glm_moe_dsa.attention_output_k_shard_probe",
        "scope": (
            "single-GPU numerical-first bounded probe; no distributed Runtime "
            "or performance claim"
        ),
        "device": torch.cuda.get_device_name(0),
        "shape": {"m": ROWS, "n": 1, "k": COLUMNS, "k_per_rank": HALF_COLUMNS},
        "full_numeric": _metrics(full, expected),
        "reductions": {
            "bf16_add": _metrics(reduced_bf16, expected),
            "fp32_add_of_bf16_partials": _metrics(reduced_fp32, expected),
            "deepgemm_bf16_c_accumulation": _metrics(accumulated, expected),
            "deepgemm_bf16_c_accumulation_reverse": _metrics(
                accumulated_reverse, expected
            ),
            "fp32_partials": fp32_probe,
        },
        "partial_sha256": [
            hashlib.sha256(value.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
            for value in partial_bf16
        ],
        "timing": timings,
        "warmup": warmup,
        "iterations": iterations,
        "decision": (
            "go only if at least one reduction is byte-exact; otherwise reject "
            "K-shard O and do not implement the distributed attention chain"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=200)
    args = parser.parse_args()
    started = time.time_ns()
    result = run(args.artifacts, warmup=args.warmup, iterations=args.iterations)
    result["elapsed_ns"] = time.time_ns() - started
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ProbeError) as error:
        print(f"attention-output K-shard probe failed: {error}", file=__import__("sys").stderr)
        raise SystemExit(1)
