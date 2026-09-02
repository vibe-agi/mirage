"""Budgeted working-set simulation behind one small interface."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from statistics import fmean
from typing import Callable

from .errors import MirageError
from .model import (
    CurvePoint,
    ExecutionMap,
    ExperimentReport,
    ExpertKey,
    ExpertLayout,
    RouteEvent,
    SimulationConfig,
)
from .pairing import join_events, request_fingerprint


@dataclass
class _Evidence:
    score: float = 0.0
    observations: int = 0


@dataclass
class _Group:
    predicted: dict[ExpertKey, _Evidence] = field(default_factory=dict)
    actual: set[ExpertKey] = field(default_factory=set)


def _event_evidence(event: RouteEvent, mode: str) -> tuple[float, ...]:
    if mode == "rank":
        return tuple(1.0 / (rank + 1) for rank in range(len(event.candidates)))
    if mode == "softmax":
        peak = max(candidate.score for candidate in event.candidates)
        weights = tuple(
            math.exp(candidate.score - peak) for candidate in event.candidates
        )
        total = sum(weights)
        return tuple(value / total for value in weights)
    raise MirageError(f"unsupported evidence mode: {mode}")


def _build_groups(
    joined: tuple[tuple[RouteEvent, RouteEvent], ...],
    group_key: Callable[[RouteEvent], tuple[object, ...]],
    evidence_mode: str,
    execution_map: ExecutionMap | None,
) -> tuple[_Group, ...]:
    groups: dict[tuple[object, ...], _Group] = defaultdict(_Group)
    for proxy, target in joined:
        group = groups[group_key(proxy)]
        values = _event_evidence(proxy, evidence_mode)
        for candidate, value in zip(proxy.candidates, values):
            source = ExpertKey(proxy.key.layer_id, candidate.expert_id)
            mapped = (
                execution_map.targets_for(source) if execution_map is not None else ()
            )
            predictions = (
                tuple((item.expert, item.probability) for item in mapped)
                if execution_map is not None
                else ((source, 1.0),)
            )
            for key, probability in predictions:
                evidence = group.predicted.setdefault(key, _Evidence())
                evidence.score += value * probability
                evidence.observations += 1
        group.actual.update(
            ExpertKey(target.key.layer_id, expert_id)
            for expert_id in target.selected_expert_ids
        )
    return tuple(groups[key] for key in sorted(groups, key=str))


def _select(
    group: _Group, layout: ExpertLayout, budget: int
) -> tuple[set[ExpertKey], int, int]:
    scored: list[tuple[float, float, int, ExpertKey]] = []
    predicted_bytes = 0
    for key, evidence in group.predicted.items():
        size = layout.bytes_for(key)
        predicted_bytes += size
        scored.append(
            (evidence.score / size, evidence.score, evidence.observations, key)
        )
    scored.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
    selected: set[ExpertKey] = set()
    selected_bytes = 0
    for _, _, _, key in scored:
        size = layout.bytes_for(key)
        if selected_bytes + size > budget:
            break
        selected.add(key)
        selected_bytes += size
    return selected, selected_bytes, predicted_bytes


def _curve_point(
    scope: str, groups: tuple[_Group, ...], layout: ExpertLayout, budget: int
) -> CurvePoint:
    actual_units = predicted_units = selected_units = covered_units = 0
    false_positive_units = false_negative_units = fully_covered = 0
    ceiling_covered = ceiling_fully_covered = 0
    selected_sizes: list[int] = []
    predicted_sizes: list[int] = []
    for group in groups:
        selected, selected_bytes, predicted_bytes = _select(group, layout, budget)
        predicted = set(group.predicted)
        actual = group.actual
        covered = selected & actual
        actual_units += len(actual)
        predicted_units += len(predicted)
        selected_units += len(selected)
        covered_units += len(covered)
        false_positive_units += len(selected - actual)
        false_negative_units += len(actual - selected)
        ceiling_covered += len(actual & predicted)
        ceiling_fully_covered += int(actual <= predicted)
        fully_covered += int(actual <= selected)
        selected_sizes.append(selected_bytes)
        predicted_sizes.append(predicted_bytes)
    count = len(groups)
    path_recall = covered_units / actual_units if actual_units else 1.0
    return CurvePoint(
        scope=scope,
        budget_bytes=budget,
        groups=count,
        actual_units=actual_units,
        predicted_units=predicted_units,
        selected_units=selected_units,
        covered_units=covered_units,
        false_positive_units=false_positive_units,
        false_negative_units=false_negative_units,
        path_recall=path_recall,
        path_miss_rate=1.0 - path_recall,
        selected_precision=(
            covered_units / selected_units
            if selected_units
            else (1.0 if not actual_units else 0.0)
        ),
        full_path_coverage=fully_covered / count if count else 1.0,
        candidate_ceiling_recall=(
            ceiling_covered / actual_units if actual_units else 1.0
        ),
        candidate_ceiling_full_path_coverage=(
            ceiling_fully_covered / count if count else 1.0
        ),
        mean_predicted_bytes=fmean(predicted_sizes) if predicted_sizes else 0.0,
        mean_selected_bytes=fmean(selected_sizes) if selected_sizes else 0.0,
        max_selected_bytes=max(selected_sizes, default=0),
    )


def simulate(
    proxy_events: Iterable[RouteEvent],
    target_events: Iterable[RouteEvent],
    layout: ExpertLayout,
    config: SimulationConfig,
    execution_map: ExecutionMap | None = None,
) -> ExperimentReport:
    """Run a strict capacity/coverage experiment and return immutable results."""
    proxy_events = tuple(proxy_events)
    target_events = tuple(target_events)
    joined = join_events(proxy_events, target_events)
    if execution_map is not None:
        execution_map.validate_layout(layout)
        evaluation_hashes = {
            request_fingerprint(proxy.key.request_id) for proxy, _ in joined
        }
        overlap = evaluation_hashes & set(execution_map.calibration_request_hashes)
        if overlap:
            raise MirageError(
                "evaluation requests overlap execution-map calibration requests"
            )
    scopes: list[tuple[str, tuple[_Group, ...]]] = [
        (
            "request",
            _build_groups(
                joined,
                lambda event: (event.key.request_id,),
                config.evidence_mode,
                execution_map,
            ),
        ),
        (
            "layer",
            _build_groups(
                joined,
                lambda event: (event.key.request_id, event.key.layer_id),
                config.evidence_mode,
                execution_map,
            ),
        ),
    ]
    for window in sorted(set(config.window_sizes)):
        scopes.append(
            (
                f"window:{window}",
                _build_groups(
                    joined,
                    lambda event, width=window: (
                        event.key.request_id,
                        event.key.token_index // width,
                    ),
                    config.evidence_mode,
                    execution_map,
                ),
            )
        )
    budgets = tuple(sorted(set(config.budgets)))
    curves = tuple(
        _curve_point(scope, groups, layout, budget)
        for scope, groups in scopes
        for budget in budgets
    )
    return ExperimentReport(
        schema_version=1,
        requests=len({proxy.key.request_id for proxy, _ in joined}),
        joined_events=len(joined),
        predictor=(
            "conditional_coactivation" if execution_map is not None else "identity"
        ),
        evidence_mode=config.evidence_mode,
        budgets=budgets,
        window_sizes=tuple(sorted(set(config.window_sizes))),
        curves=curves,
    )
