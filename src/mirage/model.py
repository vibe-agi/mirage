"""Immutable domain values for the V0 experiment."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Literal

from .errors import MirageError

EvidenceMode = Literal["rank", "softmax"]


@dataclass(frozen=True, order=True)
class EventKey:
    request_id: str
    token_index: int
    layer_id: int


@dataclass(frozen=True, order=True)
class ExpertKey:
    layer_id: int
    expert_id: int


@dataclass(frozen=True)
class Candidate:
    expert_id: int
    score: float


@dataclass(frozen=True)
class RouteEvent:
    key: EventKey
    candidates: tuple[Candidate, ...]
    selected_expert_ids: frozenset[int]


@dataclass(frozen=True)
class ExpertLayout:
    resident_bytes: Mapping[ExpertKey, int]
    target_id: str = ""
    target_sha256: str = ""
    proxy_id: str = ""
    proxy_sha256: str = ""

    def bytes_for(self, expert: ExpertKey) -> int:
        try:
            size = self.resident_bytes[expert]
        except KeyError as exc:
            raise MirageError(
                f"layout has no resident size for layer={expert.layer_id} "
                f"expert={expert.expert_id}"
            ) from exc
        if size <= 0:
            raise MirageError(f"layout contains non-positive size for {expert}: {size}")
        return size


@dataclass(frozen=True)
class MappedTarget:
    expert: ExpertKey
    probability: float
    coactivations: int

    def __post_init__(self) -> None:
        if not 0.0 < self.probability <= 1.0:
            raise MirageError(
                "mapped probability must be greater than zero and at most one: "
                f"{self.probability}"
            )
        if self.coactivations <= 0:
            raise MirageError("mapped coactivations must be positive")


@dataclass(frozen=True)
class ExecutionMap:
    """Offline correspondence from Proxy Experts to Target Experts."""

    entries: Mapping[ExpertKey, tuple[MappedTarget, ...]]
    source_support: Mapping[ExpertKey, int]
    joined_events: int
    fit_config: MapFitConfig
    calibration_request_hashes: tuple[str, ...]
    target_id: str = ""
    target_sha256: str = ""
    proxy_id: str = ""
    proxy_sha256: str = ""

    def __post_init__(self) -> None:
        if self.joined_events <= 0:
            raise MirageError("execution map joined_events must be positive")
        normalized_hashes = tuple(sorted(set(self.calibration_request_hashes)))
        if (
            not normalized_hashes
            or normalized_hashes != self.calibration_request_hashes
        ):
            raise MirageError(
                "calibration request hashes must be non-empty, unique, and sorted"
            )
        if any(
            len(value) != 64
            or value.lower() != value
            or any(character not in "0123456789abcdef" for character in value)
            for value in normalized_hashes
        ):
            raise MirageError("calibration request hashes must be lowercase sha256")
        if set(self.entries) != set(self.source_support):
            raise MirageError("execution map entries and source support differ")
        for source, targets in self.entries.items():
            support = self.source_support[source]
            if support <= 0:
                raise MirageError(f"source support must be positive for {source}")
            if not targets:
                raise MirageError(f"execution map has no targets for {source}")
            seen: set[ExpertKey] = set()
            for target in targets:
                if target.expert.layer_id != source.layer_id:
                    raise MirageError(
                        "cross-layer execution-map entries are not supported: "
                        f"{source} -> {target.expert}"
                    )
                if target.expert in seen:
                    raise MirageError(
                        f"execution map contains duplicate target for {source}: "
                        f"{target.expert}"
                    )
                if target.coactivations > support:
                    raise MirageError(
                        f"coactivations exceed support for {source}: "
                        f"{target.coactivations} > {support}"
                    )
                expected = target.coactivations / support
                if not math.isclose(target.probability, expected, abs_tol=1e-12):
                    raise MirageError(
                        f"probability does not match coactivations/support for "
                        f"{source} -> {target.expert}: "
                        f"{target.probability} != {expected}"
                    )
                seen.add(target.expert)

    def targets_for(self, source: ExpertKey) -> tuple[MappedTarget, ...]:
        return self.entries.get(source, ())

    def validate_layout(self, layout: ExpertLayout) -> None:
        pairs = (
            ("target id", self.target_id, layout.target_id),
            ("target sha256", self.target_sha256, layout.target_sha256),
            ("proxy id", self.proxy_id, layout.proxy_id),
            ("proxy sha256", self.proxy_sha256, layout.proxy_sha256),
        )
        for label, mapped, declared in pairs:
            if mapped and not declared:
                raise MirageError(f"execution map declares {label} but layout does not")
            if mapped and mapped != declared:
                raise MirageError(
                    f"execution map {label} does not match layout: "
                    f"{mapped!r} != {declared!r}"
                )


@dataclass(frozen=True)
class MapFitConfig:
    min_support: int = 1
    min_probability: float = 0.0
    max_targets_per_source: int = 32

    def __post_init__(self) -> None:
        if self.min_support <= 0:
            raise MirageError("min_support must be positive")
        if not 0.0 <= self.min_probability <= 1.0:
            raise MirageError("min_probability must be between zero and one")
        if self.max_targets_per_source <= 0:
            raise MirageError("max_targets_per_source must be positive")


@dataclass(frozen=True)
class SimulationConfig:
    budgets: tuple[int, ...]
    window_sizes: tuple[int, ...] = (1, 8, 32, 128)
    evidence_mode: EvidenceMode = "rank"

    def __post_init__(self) -> None:
        if not self.budgets or any(value <= 0 for value in self.budgets):
            raise MirageError("budgets must contain positive byte counts")
        if any(value <= 0 for value in self.window_sizes):
            raise MirageError("window sizes must be positive")
        if self.evidence_mode not in ("rank", "softmax"):
            raise MirageError(f"unsupported evidence mode: {self.evidence_mode}")


@dataclass(frozen=True)
class CurvePoint:
    scope: str
    budget_bytes: int
    groups: int
    actual_units: int
    predicted_units: int
    selected_units: int
    covered_units: int
    false_positive_units: int
    false_negative_units: int
    path_recall: float
    path_miss_rate: float
    selected_precision: float
    full_path_coverage: float
    candidate_ceiling_recall: float
    candidate_ceiling_full_path_coverage: float
    mean_predicted_bytes: float
    mean_selected_bytes: float
    max_selected_bytes: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ExperimentReport:
    schema_version: int
    requests: int
    joined_events: int
    predictor: str
    evidence_mode: EvidenceMode
    budgets: tuple[int, ...]
    window_sizes: tuple[int, ...]
    curves: tuple[CurvePoint, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "requests": self.requests,
            "joined_events": self.joined_events,
            "predictor": self.predictor,
            "evidence_mode": self.evidence_mode,
            "budgets": list(self.budgets),
            "window_sizes": list(self.window_sizes),
            "curves": [point.to_dict() for point in self.curves],
        }
