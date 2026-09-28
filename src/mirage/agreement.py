"""Held-out route agreement analysis for a prospective model pair."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass

from .errors import MirageError
from .model import RouteEvent
from .pairing import join_events


@dataclass
class _Accumulator:
    events: int = 0
    target_units: int = 0
    top_k_covered_units: int = 0
    candidate_covered_units: int = 0
    exact_top_k_events: int = 0
    jaccard_sum: float = 0.0


@dataclass(frozen=True)
class AgreementSlice:
    scope: str
    key: str
    events: int
    target_units: int
    top_k_recall: float
    candidate_ceiling_recall: float
    exact_top_k_rate: float
    mean_top_k_jaccard: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RouteAgreementReport:
    schema_version: int
    requests: int
    joined_events: int
    position_bucket_tokens: int
    slices: tuple[AgreementSlice, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "requests": self.requests,
            "joined_events": self.joined_events,
            "position_bucket_tokens": self.position_bucket_tokens,
            "slices": [item.to_dict() for item in self.slices],
        }


def _observe(
    accumulator: _Accumulator,
    proxy: RouteEvent,
    target: RouteEvent,
) -> None:
    target_ids = set(target.selected_expert_ids)
    target_k = len(target_ids)
    top_k_ids = {item.expert_id for item in proxy.candidates[:target_k]}
    candidate_ids = {item.expert_id for item in proxy.candidates}
    top_k_covered = len(target_ids & top_k_ids)
    accumulator.events += 1
    accumulator.target_units += target_k
    accumulator.top_k_covered_units += top_k_covered
    accumulator.candidate_covered_units += len(target_ids & candidate_ids)
    accumulator.exact_top_k_events += int(top_k_ids == target_ids)
    union = target_ids | top_k_ids
    accumulator.jaccard_sum += len(target_ids & top_k_ids) / len(union)


def _finish(scope: str, key: str, value: _Accumulator) -> AgreementSlice:
    return AgreementSlice(
        scope=scope,
        key=key,
        events=value.events,
        target_units=value.target_units,
        top_k_recall=value.top_k_covered_units / value.target_units,
        candidate_ceiling_recall=value.candidate_covered_units / value.target_units,
        exact_top_k_rate=value.exact_top_k_events / value.events,
        mean_top_k_jaccard=value.jaccard_sum / value.events,
    )


def compare_routes(
    proxy_events: Iterable[RouteEvent],
    target_events: Iterable[RouteEvent],
    *,
    position_bucket_tokens: int = 1024,
) -> RouteAgreementReport:
    """Measure token-level path drift by layer and absolute prompt position."""
    if position_bucket_tokens <= 0:
        raise MirageError("position_bucket_tokens must be positive")
    joined = join_events(proxy_events, target_events)
    groups: dict[tuple[str, str], _Accumulator] = defaultdict(_Accumulator)
    for proxy, target in joined:
        if not proxy.candidates:
            raise MirageError(f"proxy event has no candidates: {proxy.key}")
        if not target.selected_expert_ids:
            raise MirageError(f"target event has no selected Experts: {target.key}")
        start = (
            proxy.key.token_index // position_bucket_tokens
        ) * position_bucket_tokens
        keys = (
            ("overall", "all"),
            ("request", proxy.key.request_id),
            ("layer", str(proxy.key.layer_id)),
            ("position", f"{start}:{start + position_bucket_tokens}"),
        )
        for key in keys:
            _observe(groups[key], proxy, target)
    slices = tuple(
        _finish(scope, key, value) for (scope, key), value in sorted(groups.items())
    )
    return RouteAgreementReport(
        schema_version=1,
        requests=len({proxy.key.request_id for proxy, _ in joined}),
        joined_events=len(joined),
        position_bucket_tokens=position_bucket_tokens,
        slices=slices,
    )
