"""JSONL and manifest adapters for the V0 simulator."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from pathlib import Path

from .errors import MirageError
from .model import (
    Candidate,
    EventKey,
    ExecutionMap,
    ExpertKey,
    ExpertLayout,
    MapFitConfig,
    MappedTarget,
    RouteEvent,
)


def _non_negative_int(value: object, field: str, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise MirageError(f"{location}: {field} must be a non-negative integer")
    return value


def _int_list(value: object, field: str, location: str) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise MirageError(f"{location}: {field} must be an array")
    result = tuple(_non_negative_int(item, field, location) for item in value)
    if len(result) != len(set(result)):
        raise MirageError(f"{location}: {field} contains duplicates")
    return result


def _model_metadata(
    obj: dict[str, object], field: str, location: str
) -> tuple[str, str]:
    raw = obj.get(field)
    if raw is None:
        return "", ""
    if not isinstance(raw, dict):
        raise MirageError(f"{location}: {field} must be an object")
    values: list[str] = []
    for name in ("id", "sha256"):
        value = raw.get(name, "")
        if not isinstance(value, str):
            raise MirageError(f"{location}: {field}.{name} must be a string")
        values.append(value)
    return values[0], values[1]


def load_trace(path: Path, *, role: str) -> tuple[RouteEvent, ...]:
    if role not in ("proxy", "target"):
        raise MirageError(f"unknown trace role: {role}")
    events: list[RouteEvent] = []
    seen: set[EventKey] = set()
    for line_number, raw in enumerate(path.read_text().splitlines(), 1):
        if not raw.strip():
            continue
        location = f"{path}:{line_number}"
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise MirageError(f"{location}: invalid JSON: {exc.msg}") from exc
        if not isinstance(obj, dict):
            raise MirageError(f"{location}: event must be an object")
        request_id = obj.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise MirageError(f"{location}: request_id must be a non-empty string")
        key = EventKey(
            request_id=request_id,
            token_index=_non_negative_int(
                obj.get("token_index"), "token_index", location
            ),
            layer_id=_non_negative_int(obj.get("layer_id"), "layer_id", location),
        )
        if key in seen:
            raise MirageError(f"{location}: duplicate event key {key}")
        seen.add(key)

        top_ids = _int_list(obj.get("top_expert_ids", []), "top_expert_ids", location)
        raw_scores = obj.get("router_scores", [])
        if not isinstance(raw_scores, list):
            raise MirageError(f"{location}: router_scores must be an array")
        if len(top_ids) != len(raw_scores):
            raise MirageError(
                f"{location}: top_expert_ids and router_scores lengths differ"
            )
        scores: list[float] = []
        for score in raw_scores:
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise MirageError(f"{location}: router_scores must be numeric")
            numeric = float(score)
            if not math.isfinite(numeric):
                raise MirageError(f"{location}: router_scores must be finite")
            scores.append(numeric)
        if role == "proxy" and not top_ids:
            raise MirageError(f"{location}: proxy event has no candidates")

        selected = _int_list(
            obj.get("selected_expert_ids", []), "selected_expert_ids", location
        )
        if role == "target" and not selected:
            raise MirageError(f"{location}: target event has no selected experts")
        events.append(
            RouteEvent(
                key=key,
                candidates=tuple(
                    Candidate(expert_id=expert_id, score=score)
                    for expert_id, score in zip(top_ids, scores)
                ),
                selected_expert_ids=frozenset(selected),
            )
        )
    if not events:
        raise MirageError(f"{path}: trace contains no events")
    return tuple(sorted(events, key=lambda event: event.key))


def load_manifest(path: Path) -> ExpertLayout:
    try:
        obj = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise MirageError(f"{path}: invalid manifest JSON: {exc.msg}") from exc
    if not isinstance(obj, dict) or obj.get("schema_version") != 1:
        raise MirageError(f"{path}: schema_version must be 1")
    raw_experts = obj.get("experts")
    if not isinstance(raw_experts, list) or not raw_experts:
        raise MirageError(f"{path}: experts must be a non-empty array")
    sizes: dict[ExpertKey, int] = {}
    for index, raw in enumerate(raw_experts):
        location = f"{path}:experts[{index}]"
        if not isinstance(raw, dict):
            raise MirageError(f"{location}: entry must be an object")
        key = ExpertKey(
            layer_id=_non_negative_int(raw.get("layer_id"), "layer_id", location),
            expert_id=_non_negative_int(raw.get("expert_id"), "expert_id", location),
        )
        size = _non_negative_int(raw.get("resident_bytes"), "resident_bytes", location)
        if size == 0:
            raise MirageError(f"{location}: resident_bytes must be positive")
        if key in sizes:
            raise MirageError(f"{location}: duplicate Expert entry {key}")
        sizes[key] = size

    target_id, target_sha256 = _model_metadata(obj, "target", str(path))
    proxy_id, proxy_sha256 = _model_metadata(obj, "proxy", str(path))
    return ExpertLayout(
        resident_bytes=sizes,
        target_id=target_id,
        target_sha256=target_sha256,
        proxy_id=proxy_id,
        proxy_sha256=proxy_sha256,
    )


def uniform_layout(
    events: Iterable[RouteEvent],
    resident_bytes: int,
    *,
    extra_experts: Iterable[ExpertKey] = (),
) -> ExpertLayout:
    if resident_bytes <= 0:
        raise MirageError("uniform Expert size must be positive")
    keys: set[ExpertKey] = set(extra_experts)
    for event in events:
        keys.update(
            ExpertKey(event.key.layer_id, item.expert_id) for item in event.candidates
        )
        keys.update(
            ExpertKey(event.key.layer_id, expert_id)
            for expert_id in event.selected_expert_ids
        )
    return ExpertLayout(resident_bytes={key: resident_bytes for key in keys})


def write_trace(path: Path, events: Iterable[RouteEvent]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[str] = []
    for event in events:
        rows.append(
            json.dumps(
                {
                    "request_id": event.key.request_id,
                    "token_index": event.key.token_index,
                    "layer_id": event.key.layer_id,
                    "top_expert_ids": [item.expert_id for item in event.candidates],
                    "router_scores": [item.score for item in event.candidates],
                    "selected_expert_ids": sorted(event.selected_expert_ids),
                },
                separators=(",", ":"),
                sort_keys=True,
            )
        )
    if not rows:
        raise MirageError("cannot write an empty trace")
    path.write_text("\n".join(rows) + "\n")


def write_execution_map(path: Path, execution_map: ExecutionMap) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, object]] = []
    for source in sorted(execution_map.entries):
        entries.append(
            {
                "source_layer_id": source.layer_id,
                "source_expert_id": source.expert_id,
                "support": execution_map.source_support[source],
                "targets": [
                    {
                        "layer_id": item.expert.layer_id,
                        "expert_id": item.expert.expert_id,
                        "probability": item.probability,
                        "coactivations": item.coactivations,
                    }
                    for item in execution_map.entries[source]
                ],
            }
        )
    payload = {
        "schema_version": 1,
        "kind": "conditional_coactivation",
        "joined_events": execution_map.joined_events,
        "fit": {
            "min_support": execution_map.fit_config.min_support,
            "min_probability": execution_map.fit_config.min_probability,
            "max_targets_per_source": (execution_map.fit_config.max_targets_per_source),
        },
        "calibration_request_hashes": list(execution_map.calibration_request_hashes),
        "target": {
            "id": execution_map.target_id,
            "sha256": execution_map.target_sha256,
        },
        "proxy": {
            "id": execution_map.proxy_id,
            "sha256": execution_map.proxy_sha256,
        },
        "entries": entries,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_execution_map(path: Path) -> ExecutionMap:
    try:
        obj = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise MirageError(f"{path}: invalid execution-map JSON: {exc.msg}") from exc
    if not isinstance(obj, dict) or obj.get("schema_version") != 1:
        raise MirageError(f"{path}: execution-map schema_version must be 1")
    if obj.get("kind") != "conditional_coactivation":
        raise MirageError(f"{path}: unsupported execution-map kind")
    joined_events = _non_negative_int(
        obj.get("joined_events"), "joined_events", str(path)
    )
    if joined_events == 0:
        raise MirageError(f"{path}: joined_events must be positive")
    raw_fit = obj.get("fit")
    if not isinstance(raw_fit, dict):
        raise MirageError(f"{path}: fit must be an object")
    min_probability = raw_fit.get("min_probability")
    if isinstance(min_probability, bool) or not isinstance(
        min_probability, (int, float)
    ):
        raise MirageError(f"{path}: fit.min_probability must be numeric")
    fit_config = MapFitConfig(
        min_support=_non_negative_int(
            raw_fit.get("min_support"), "fit.min_support", str(path)
        ),
        min_probability=float(min_probability),
        max_targets_per_source=_non_negative_int(
            raw_fit.get("max_targets_per_source"),
            "fit.max_targets_per_source",
            str(path),
        ),
    )
    raw_request_hashes = obj.get("calibration_request_hashes")
    if not isinstance(raw_request_hashes, list) or not all(
        isinstance(item, str) for item in raw_request_hashes
    ):
        raise MirageError(f"{path}: calibration_request_hashes must be a string array")
    raw_entries = obj.get("entries")
    if not isinstance(raw_entries, list):
        raise MirageError(f"{path}: entries must be an array")

    entries: dict[ExpertKey, tuple[MappedTarget, ...]] = {}
    support: dict[ExpertKey, int] = {}
    for index, raw in enumerate(raw_entries):
        location = f"{path}:entries[{index}]"
        if not isinstance(raw, dict):
            raise MirageError(f"{location}: entry must be an object")
        source = ExpertKey(
            _non_negative_int(raw.get("source_layer_id"), "source_layer_id", location),
            _non_negative_int(
                raw.get("source_expert_id"), "source_expert_id", location
            ),
        )
        if source in entries:
            raise MirageError(f"{location}: duplicate source Expert {source}")
        observations = _non_negative_int(raw.get("support"), "support", location)
        if observations == 0:
            raise MirageError(f"{location}: support must be positive")
        raw_targets = raw.get("targets")
        if not isinstance(raw_targets, list) or not raw_targets:
            raise MirageError(f"{location}: targets must be a non-empty array")
        targets: list[MappedTarget] = []
        for target_index, target in enumerate(raw_targets):
            target_location = f"{location}:targets[{target_index}]"
            if not isinstance(target, dict):
                raise MirageError(f"{target_location}: target must be an object")
            probability = target.get("probability")
            if isinstance(probability, bool) or not isinstance(
                probability, (int, float)
            ):
                raise MirageError(f"{target_location}: probability must be numeric")
            numeric_probability = float(probability)
            if not math.isfinite(numeric_probability):
                raise MirageError(f"{target_location}: probability must be finite")
            targets.append(
                MappedTarget(
                    expert=ExpertKey(
                        _non_negative_int(
                            target.get("layer_id"), "layer_id", target_location
                        ),
                        _non_negative_int(
                            target.get("expert_id"), "expert_id", target_location
                        ),
                    ),
                    probability=numeric_probability,
                    coactivations=_non_negative_int(
                        target.get("coactivations"),
                        "coactivations",
                        target_location,
                    ),
                )
            )
        entries[source] = tuple(targets)
        support[source] = observations

    target_id, target_sha256 = _model_metadata(obj, "target", str(path))
    proxy_id, proxy_sha256 = _model_metadata(obj, "proxy", str(path))
    return ExecutionMap(
        entries=entries,
        source_support=support,
        joined_events=joined_events,
        fit_config=fit_config,
        calibration_request_hashes=tuple(raw_request_hashes),
        target_id=target_id,
        target_sha256=target_sha256,
        proxy_id=proxy_id,
        proxy_sha256=proxy_sha256,
    )
