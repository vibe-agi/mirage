"""Bounded O-projection output-row sharding probe for the frozen GLM fixture.

This is an offline/GPU experiment.  It does not alter a Model Package or the
online Runtime.  The full-width and two half-width GEMMs consume identical
pre-quantized input bytes; the half results are concatenated and compared with
the already frozen full-width output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
from pathlib import Path


ROWS = 6_144
HALF_ROWS = ROWS // 2
COLUMNS = 16_384
SCALE_COLUMNS = 32

_ARTIFACTS = {
    "input_fp8.bin": (16_384, "cadb707e88c999ead35aaf7e8a2cf21d7a5198fd5082b06dab5c7b5e72105887"),
    "candidate_input_scale.bin": (512, "a977d30a30ea5db0b193c1e398169c5dff3df5b5e39d0b690e88128083056473"),
    "weight.bin": (100_663_296, "b04bfbfda0fe93fa4896e757b966cd622f188dbfb38b47a1211e9b43a0757d42"),
    "weight_scale.bin": (786_432, "46b9f88cfe6ca70032e909fcd48ec71ea6fbc784017bebc1dbe22ffc80050a2f"),
    "o_output.bin": (12_288, "fcf9b0387eba0be43eb1738712bf58a66ec53d3629057611df43b1b85b8a7d06"),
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
        # Reading may update atime.  Compare only identity/content metadata so
        # the same opened regular file is accepted while replacement/mutation
        # during the read still fails closed.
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


def slice_column_major_rows(
    payload: bytes,
    *,
    rows: int,
    columns: int,
    first_row: int,
    row_count: int,
    element_bytes: int,
) -> bytes:
    """Copy a row interval from physical strides ``[1, rows]``."""
    if (
        rows <= 0
        or columns <= 0
        or element_bytes <= 0
        or first_row < 0
        or row_count <= 0
        or first_row + row_count > rows
        or len(payload) != rows * columns * element_bytes
    ):
        raise ProbeError("column-major row slice is outside its storage")
    result = bytearray(row_count * columns * element_bytes)
    source_pitch = rows * element_bytes
    target_pitch = row_count * element_bytes
    source_row = first_row * element_bytes
    for column in range(columns):
        begin = column * source_pitch + source_row
        out = column * target_pitch
        result[out : out + target_pitch] = payload[begin : begin + target_pitch]
    return bytes(result)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write_durable(path: Path, payload: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def export_tp2_shards(
    output: Path,
    *,
    weight: bytes,
    weight_scale: bytes,
    rows: int,
    columns: int,
    scale_columns: int,
) -> dict[str, object]:
    """Publish immutable TP=2 output-row shards from validated source bytes."""
    if rows <= 0 or rows % 2 or columns <= 0 or scale_columns <= 0:
        raise ProbeError("TP2 shard dimensions are invalid")
    if (
        len(weight) != rows * columns
        or len(weight_scale) != rows * scale_columns * 4
    ):
        raise ProbeError("TP2 source storage differs from its declared shape")

    half = rows // 2
    ranks: list[dict[str, object]] = []
    payloads: dict[str, bytes] = {}
    for rank in range(2):
        first = rank * half
        rank_weight = weight[first * columns : (first + half) * columns]
        rank_scale = slice_column_major_rows(
            weight_scale,
            rows=rows,
            columns=scale_columns,
            first_row=first,
            row_count=half,
            element_bytes=4,
        )
        names = {
            "weight": f"rank{rank}.weight.bin",
            "weight_scale": f"rank{rank}.weight_scale.bin",
        }
        payloads[names["weight"]] = rank_weight
        payloads[names["weight_scale"]] = rank_scale
        ranks.append(
            {
                "rank": rank,
                "first_row": first,
                "row_count": half,
                "artifacts": {
                    role: {
                        "file": name,
                        "bytes": len(payloads[name]),
                        "sha256": _sha256(payloads[name]),
                    }
                    for role, name in names.items()
                },
            }
        )

    cursor = 0
    for rank in ranks:
        if rank["first_row"] != cursor:
            raise ProbeError("TP2 row ranges overlap or contain a gap")
        cursor += rank["row_count"]
    if cursor != rows:
        raise ProbeError("TP2 row ranges do not close the source")
    if payloads["rank0.weight.bin"] + payloads["rank1.weight.bin"] != weight:
        raise ProbeError("TP2 weight shards do not reconstruct the source")
    rebuilt_scale = b"".join(
        payloads[f"rank{rank}.weight_scale.bin"][
            column * half * 4 : (column + 1) * half * 4
        ]
        for column in range(scale_columns)
        for rank in range(2)
    )
    if rebuilt_scale != weight_scale:
        raise ProbeError("TP2 scale shards do not reconstruct the source")

    receipt: dict[str, object] = {
        "schema_version": 1,
        "kind": "mirage.glm_moe_dsa.attention_output_tp2_shards",
        "source": {
            "weight": {
                "file": "weight.bin",
                "bytes": len(weight),
                "sha256": _sha256(weight),
            },
            "weight_scale": {
                "file": "weight_scale.bin",
                "bytes": len(weight_scale),
                "sha256": _sha256(weight_scale),
            },
        },
        "layout": {
            "ranks": 2,
            "rows": rows,
            "columns": columns,
            "scale_columns": scale_columns,
            "weight": "row_major_contiguous_fp8_e4m3fn",
            "weight_scale": "column_major_contiguous_i32",
        },
        "rank_shards": ranks,
    }
    receipt_bytes = (
        json.dumps(receipt, indent=2, sort_keys=True, separators=(",", ": ")) + "\n"
    ).encode("utf-8")

    output = output.absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.is_symlink():
        raise ProbeError("TP2 shard output already exists")
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        for name, payload in sorted(payloads.items()):
            _write_durable(staging / name, payload)
        # receipt.json is the final commit marker inside the staging tree.
        _write_durable(staging / "receipt.json", receipt_bytes)
        expected_names = set(payloads) | {"receipt.json"}
        if {entry.name for entry in staging.iterdir()} != expected_names:
            raise ProbeError("TP2 shard file closure differs from receipt")
        for name, payload in payloads.items():
            observed = (staging / name).read_bytes()
            if len(observed) != len(payload) or _sha256(observed) != _sha256(
                payload
            ):
                raise ProbeError(f"TP2 shard differs after durable write: {name}")
        directory = os.open(staging, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        if output.exists() or output.is_symlink():
            raise ProbeError("TP2 shard output already exists")
        staging.replace(output)
        try:
            parent = os.open(
                output.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
            )
            try:
                os.fsync(parent)
            finally:
                os.close(parent)
        except BaseException:
            try:
                output.replace(staging)
            except OSError as error:
                raise ProbeError(
                    f"TP2 publish durability failed; untrusted root: {output}"
                ) from error
            raise
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return receipt


def export_frozen_tp2_shards(root: Path, output: Path) -> dict[str, object]:
    weight_bytes, weight_sha = _ARTIFACTS["weight.bin"]
    scale_bytes, scale_sha = _ARTIFACTS["weight_scale.bin"]
    return export_tp2_shards(
        output,
        weight=_read_regular(root / "weight.bin", weight_bytes, weight_sha),
        weight_scale=_read_regular(
            root / "weight_scale.bin", scale_bytes, scale_sha
        ),
        rows=ROWS,
        columns=COLUMNS,
        scale_columns=SCALE_COLUMNS,
    )


def _metrics(actual, expected) -> dict[str, object]:
    import torch

    equal = bool(torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)))
    delta = (actual.float() - expected.float()).abs()
    cosine = float(
        torch.nn.functional.cosine_similarity(
            actual.float().reshape(1, -1), expected.float().reshape(1, -1)
        ).item()
    )
    return {
        "bit_exact": equal,
        "different_elements": int((actual != expected).sum().item()),
        "max_abs": float(delta.max().item()),
        "cosine": cosine,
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

    q_input = torch.frombuffer(
        bytearray(artifacts["input_fp8.bin"]), dtype=torch.float8_e4m3fn
    ).reshape(1, COLUMNS).to("cuda")
    input_scale_storage = torch.frombuffer(
        bytearray(artifacts["candidate_input_scale.bin"]), dtype=torch.int32
    ).to("cuda")
    input_scale = torch.as_strided(input_scale_storage, (1, SCALE_COLUMNS), (1, 4))
    weight = torch.frombuffer(
        bytearray(artifacts["weight.bin"]), dtype=torch.float8_e4m3fn
    ).reshape(ROWS, COLUMNS).to("cuda")
    scale_storage = torch.frombuffer(
        bytearray(artifacts["weight_scale.bin"]), dtype=torch.int32
    ).to("cuda")
    scale = torch.as_strided(scale_storage, (ROWS, SCALE_COLUMNS), (1, ROWS))
    expected = torch.frombuffer(
        bytearray(artifacts["o_output.bin"]), dtype=torch.bfloat16
    ).reshape(1, ROWS).to("cuda")

    full = torch.empty((1, ROWS), dtype=torch.bfloat16, device="cuda")
    halves = [
        torch.empty((1, HALF_ROWS), dtype=torch.bfloat16, device="cuda")
        for _ in range(2)
    ]
    half_scales = []
    for rank in range(2):
        first = rank * HALF_ROWS
        packed = slice_column_major_rows(
            artifacts["weight_scale.bin"],
            rows=ROWS,
            columns=SCALE_COLUMNS,
            first_row=first,
            row_count=HALF_ROWS,
            element_bytes=4,
        )
        storage = torch.frombuffer(bytearray(packed), dtype=torch.int32).to("cuda")
        half_scales.append(
            torch.as_strided(storage, (HALF_ROWS, SCALE_COLUMNS), (1, HALF_ROWS))
        )

    def project(selected_weight, selected_scale, output) -> None:
        fp8_gemm_nt(
            (q_input, input_scale),
            (selected_weight, selected_scale),
            output,
            is_deep_gemm_e8m0_used=True,
        )

    project(weight, scale, full)
    for rank in range(2):
        first = rank * HALF_ROWS
        project(weight[first : first + HALF_ROWS], half_scales[rank], halves[rank])
    torch.cuda.synchronize()
    combined = torch.cat(halves, dim=1)

    full_ms = _benchmark(
        lambda: project(weight, scale, full), warmup=warmup, iterations=iterations
    )
    half_ms = [
        _benchmark(
            lambda rank=rank: project(
                weight[rank * HALF_ROWS : (rank + 1) * HALF_ROWS],
                half_scales[rank],
                halves[rank],
            ),
            warmup=warmup,
            iterations=iterations,
        )
        for rank in range(2)
    ]
    return {
        "schema_version": 1,
        "scope": "single-GPU bounded compute probe; ideal_parallel_ms excludes network and join",
        "device": torch.cuda.get_device_name(0),
        "full": {"milliseconds": full_ms, "numeric": _metrics(full, expected)},
        "halves": [
            {
                "rank": rank,
                "milliseconds": half_ms[rank],
                "scale_sha256": hashlib.sha256(
                    bytes(half_scales[rank].cpu().untyped_storage())
                ).hexdigest(),
            }
            for rank in range(2)
        ],
        "combined_numeric": _metrics(combined, expected),
        "ideal_parallel_ms": max(half_ms),
        "sequential_halves_ms": sum(half_ms),
        "ideal_compute_speedup": full_ms / max(half_ms),
        "warmup": warmup,
        "iterations": iterations,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument(
        "--export-tp2",
        type=Path,
        help="offline-export immutable rank0/rank1 O-projection shards",
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=200)
    args = parser.parse_args()
    started = time.time_ns()
    if args.export_tp2 is not None:
        result = export_frozen_tp2_shards(args.artifacts, args.export_tp2)
    else:
        result = run(args.artifacts, warmup=args.warmup, iterations=args.iterations)
    if args.export_tp2 is None:
        result["elapsed_ns"] = time.time_ns() - started
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ProbeError) as error:
        print(f"attention-output TP probe failed: {error}", file=__import__("sys").stderr)
        raise SystemExit(1)
