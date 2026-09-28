"""Machine-readable benchmarks for persistent owner-pack readers."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

from .block_store import PackedBlockStore
from .errors import MirageError
from .io_reader import ReadStats
from .model import ExpertKey


@dataclass(frozen=True)
class LatencySummary:
    samples: int
    min_ns: int
    p50_ns: int
    p95_ns: int
    max_ns: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkRound:
    index: int
    phase: str
    duration_ns: int
    cpu_ns: int
    operations: int
    open_calls: int
    read_calls: int
    useful_bytes: int
    submitted_bytes: int
    returned_bytes: int
    read_amplification: float
    useful_bytes_per_second: float
    operation_latency_ns: tuple[int, ...]

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["operation_latency_ns"] = list(self.operation_latency_ns)
        return value


@dataclass(frozen=True)
class PackIoBenchmarkReport:
    schema_version: int
    reader_mode: str
    cache_control: str
    model_id: str
    revision: str
    layout_sha256: str
    owner: str
    index_sha256: str
    pack_sha256: str
    file_identity: dict[str, int]
    activation_open_calls: int
    experts: tuple[ExpertKey, ...]
    rounds: tuple[BenchmarkRound, ...]
    first_pass_latency: LatencySummary
    repeat_latency: LatencySummary | None

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "reader_mode": self.reader_mode,
            "cache_control": self.cache_control,
            "model_id": self.model_id,
            "revision": self.revision,
            "layout_sha256": self.layout_sha256,
            "owner": self.owner,
            "index_sha256": self.index_sha256,
            "pack_sha256": self.pack_sha256,
            "file_identity": self.file_identity,
            "activation_open_calls": self.activation_open_calls,
            "experts": [
                {"layer_id": key.layer_id, "expert_id": key.expert_id}
                for key in self.experts
            ],
            "rounds": [item.to_dict() for item in self.rounds],
            "first_pass_latency": self.first_pass_latency.to_dict(),
            "repeat_latency": (
                None if self.repeat_latency is None else self.repeat_latency.to_dict()
            ),
        }


def _percentile(sorted_values: list[int], fraction: float) -> int:
    index = max(0, math.ceil(len(sorted_values) * fraction) - 1)
    return sorted_values[index]


def _latency_summary(values: list[int]) -> LatencySummary:
    if not values:
        raise MirageError("I/O benchmark requires at least one latency sample")
    ordered = sorted(values)
    return LatencySummary(
        samples=len(ordered),
        min_ns=ordered[0],
        p50_ns=_percentile(ordered, 0.50),
        p95_ns=_percentile(ordered, 0.95),
        max_ns=ordered[-1],
    )


def _stats_delta(before: ReadStats, after: ReadStats) -> ReadStats:
    if before.mode != after.mode:
        raise MirageError("file reader mode changed during benchmark")
    return ReadStats(
        mode=after.mode,
        open_calls=after.open_calls - before.open_calls,
        read_calls=after.read_calls - before.read_calls,
        useful_bytes=after.useful_bytes - before.useful_bytes,
        submitted_bytes=after.submitted_bytes - before.submitted_bytes,
        returned_bytes=after.returned_bytes - before.returned_bytes,
    )


def benchmark_pack_io(
    store: PackedBlockStore,
    experts: tuple[ExpertKey, ...],
    *,
    rounds: int,
    cache_control: str = "uncontrolled",
) -> PackIoBenchmarkReport:
    if not store.content_verified:
        raise MirageError("I/O benchmark requires a verified Local Binding")
    if rounds <= 0:
        raise MirageError("I/O benchmark rounds must be positive")
    allowed_cache_controls = {
        "uncontrolled",
        "fadvise-dontneed",
        "externally-dropped",
        "warm",
    }
    if cache_control not in allowed_cache_controls:
        raise MirageError(f"unknown I/O cache control: {cache_control}")
    requested = tuple(dict.fromkeys(experts))
    if not requested:
        raise MirageError("I/O benchmark requires at least one Expert")
    available = set(store.available_experts)
    missing = tuple(key for key in requested if key not in available)
    if missing:
        raise MirageError(f"I/O benchmark Expert is unavailable: {missing[0]}")

    if cache_control == "warm":
        for expert in requested:
            store.load(expert)

    measured: list[BenchmarkRound] = []
    first_latencies: list[int] = []
    repeat_latencies: list[int] = []
    for round_index in range(rounds):
        if cache_control == "fadvise-dontneed":
            store.drop_file_cache()
        before = store.io_snapshot()
        wall_start = time.perf_counter_ns()
        cpu_start = time.process_time_ns()
        latencies: list[int] = []
        for expert in requested:
            operation_start = time.perf_counter_ns()
            store.load(expert)
            latencies.append(time.perf_counter_ns() - operation_start)
        cpu_ns = time.process_time_ns() - cpu_start
        duration_ns = time.perf_counter_ns() - wall_start
        delta = _stats_delta(before, store.io_snapshot())
        phase = "first-pass" if round_index == 0 else "repeat"
        if round_index == 0:
            first_latencies.extend(latencies)
        else:
            repeat_latencies.extend(latencies)
        measured.append(
            BenchmarkRound(
                index=round_index,
                phase=phase,
                duration_ns=duration_ns,
                cpu_ns=cpu_ns,
                operations=len(requested),
                open_calls=delta.open_calls,
                read_calls=delta.read_calls,
                useful_bytes=delta.useful_bytes,
                submitted_bytes=delta.submitted_bytes,
                returned_bytes=delta.returned_bytes,
                read_amplification=delta.read_amplification,
                useful_bytes_per_second=(
                    delta.useful_bytes * 1_000_000_000 / duration_ns
                    if duration_ns
                    else 0.0
                ),
                operation_latency_ns=tuple(latencies),
            )
        )

    identity = store.file_identity
    return PackIoBenchmarkReport(
        schema_version=1,
        reader_mode=store.io_snapshot().mode,
        cache_control=cache_control,
        model_id=store.model_id,
        revision=store.revision,
        layout_sha256=store.layout_sha256,
        owner=store.owner,
        index_sha256=store.index_sha256,
        pack_sha256=store.pack_sha256,
        file_identity=asdict(identity),
        activation_open_calls=store.io_snapshot().open_calls,
        experts=requested,
        rounds=tuple(measured),
        first_pass_latency=_latency_summary(first_latencies),
        repeat_latency=(
            _latency_summary(repeat_latencies) if repeat_latencies else None
        ),
    )
