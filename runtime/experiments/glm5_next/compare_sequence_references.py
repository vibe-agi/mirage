"""Compare two complete multi-sequence official-FP8 reference receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import NoReturn


class SequenceComparisonError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(path: Path, label: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SequenceComparisonError(f"cannot read {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise SequenceComparisonError(f"{label} must be a JSON object")
    return value


def _dict(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise SequenceComparisonError(f"{label} must be a JSON object")
    return value


def _list(value: object, label: str) -> list[object]:
    if not isinstance(value, list):
        raise SequenceComparisonError(f"{label} must be a JSON array")
    return value


def _fail(path: str, first: object, repeat: object) -> NoReturn:
    raise SequenceComparisonError(
        f"first divergence at {path}: {first!r} != {repeat!r}"
    )


def _equal(path: str, first: object, repeat: object) -> None:
    if first != repeat:
        _fail(path, first, repeat)


_LOAD_KEYS = (
    "kind",
    "is_moe",
    "source_selection",
    "source_tensors_yielded",
    "source_bytes_yielded",
    "loaded_parameter_records",
    "parameter_bytes_before_finalize",
    "parameter_bytes_after_finalize",
)

_SEQUENCE_KEYS = ("request_id", "tokens", "carry", "route", "cache")

_FINAL_SEQUENCE_KEYS = (
    "request_id",
    "tokens",
    "candidate_continuation_token_ids",
    "normalized_hidden",
    "logits",
    "greedy_token_ids_by_position",
    "top10_token_ids_by_position",
    "top10_logits_by_position",
    "teacher_forced",
)


def _semantic_layer(layer: object, index: int) -> dict[str, object]:
    row = _dict(layer, f"layer[{index}]")
    load = _dict(row.get("load"), f"layer[{index}].load")
    execution = _dict(row.get("execution"), f"layer[{index}].execution")
    sequences = _list(execution.get("sequences"), f"layer[{index}].execution.sequences")
    return {
        "layer_id": row.get("layer_id"),
        "load": {key: load.get(key) for key in _LOAD_KEYS},
        "sequences": [
            {key: _dict(sequence, "sequence").get(key) for key in _SEQUENCE_KEYS}
            for sequence in sequences
        ],
    }


def _semantic_final(final: object) -> dict[str, object]:
    row = _dict(final, "final")
    sequences = _list(row.get("sequences"), "final.sequences")
    return {
        "sequences": [
            {
                key: _dict(sequence, "final sequence").get(key)
                for key in _FINAL_SEQUENCE_KEYS
            }
            for sequence in sequences
        ],
        "all_candidates_match": row.get("all_candidates_match"),
        "all_generations_complete": row.get("all_generations_complete"),
    }


def _memory_summary(layers: list[object], final: dict[str, object]) -> dict[str, int]:
    loads = [_dict(_dict(layer, "layer").get("load"), "layer.load") for layer in layers]
    executions = [
        _dict(_dict(layer, "layer").get("execution"), "layer.execution")
        for layer in layers
    ]
    post_unloads = [
        _dict(
            _dict(layer, "layer").get("post_unload_memory"),
            "layer.post_unload_memory",
        )
        for layer in layers
    ]
    return {
        "max_load_cuda_reserved_bytes": max(
            int(row["load_peak_reserved_bytes"]) for row in loads
        ),
        "max_execution_cuda_reserved_bytes": max(
            int(row["peak_reserved_bytes"]) for row in executions
        ),
        "max_observed_rss_bytes": max(
            max(int(load["load_rss_bytes"]), int(execution["rss_bytes"]))
            for load, execution in zip(loads, executions)
        ),
        "max_post_unload_cuda_reserved_bytes": max(
            int(row["reserved_bytes"]) for row in post_unloads
        ),
        "max_post_unload_rss_bytes": max(int(row["rss_bytes"]) for row in post_unloads),
        "final_head_cuda_reserved_bytes": int(final["peak_reserved_bytes"]),
        "final_head_rss_bytes": int(final["rss_bytes"]),
    }


def _route_counts(layers: list[dict[str, object]]) -> tuple[int, int]:
    routed_layers = 0
    route_rows = 0
    for layer in layers:
        sequences = _list(layer.get("sequences"), "semantic layer sequences")
        routes = [_dict(item, "semantic sequence").get("route") for item in sequences]
        if any(route is not None for route in routes):
            if any(route is None for route in routes):
                raise SequenceComparisonError("routed layer has a partial route set")
            routed_layers += 1
            for route in routes:
                shape = _list(_dict(route, "route").get("shape"), "route.shape")
                if len(shape) != 2 or not isinstance(shape[0], int):
                    raise SequenceComparisonError("route shape is malformed")
                route_rows += shape[0]
    return routed_layers, route_rows


def compare(first_path: Path, repeat_path: Path) -> dict[str, object]:
    first = _load(first_path, "first reference")
    repeat = _load(repeat_path, "repeat reference")
    for label, receipt in (("first", first), ("repeat", repeat)):
        if receipt.get("schema_version") != 1:
            raise SequenceComparisonError(f"{label} uses an unsupported schema")
        if receipt.get("probe") != "glm5next-layer-streamed-sequence-reference":
            raise SequenceComparisonError(f"{label} has an unexpected probe")
        if receipt.get("status") != "pass":
            raise SequenceComparisonError(f"{label} reference is incomplete")
    _equal("identity", first.get("identity"), repeat.get("identity"))
    _equal("environment", first.get("environment"), repeat.get("environment"))

    first_layers = _list(first.get("layers"), "first.layers")
    repeat_layers = _list(repeat.get("layers"), "repeat.layers")
    _equal("layer count", len(first_layers), len(repeat_layers))
    if not first_layers:
        raise SequenceComparisonError("complete reference has no layers")
    identity = _dict(first.get("identity"), "identity")
    _equal(
        "identity.num_hidden_layers",
        identity.get("num_hidden_layers"),
        len(first_layers),
    )
    _equal("first.next_layer", first.get("next_layer"), len(first_layers))
    _equal("repeat.next_layer", repeat.get("next_layer"), len(repeat_layers))

    semantic_layers: list[dict[str, object]] = []
    for index, (first_layer, repeat_layer) in enumerate(
        zip(first_layers, repeat_layers)
    ):
        first_semantic = _semantic_layer(first_layer, index)
        repeat_semantic = _semantic_layer(repeat_layer, index)
        _equal(f"layer[{index}]", first_semantic, repeat_semantic)
        _equal(f"layer[{index}].layer_id", first_semantic["layer_id"], index)
        semantic_layers.append(first_semantic)

    first_final_raw = _dict(first.get("final"), "first.final")
    repeat_final_raw = _dict(repeat.get("final"), "repeat.final")
    semantic_final = _semantic_final(first_final_raw)
    _equal("final", semantic_final, _semantic_final(repeat_final_raw))
    routed_layers, route_rows = _route_counts(semantic_layers)
    sequence_count = len(_list(semantic_final.get("sequences"), "final sequences"))
    return {
        "schema_version": 1,
        "status": "pass",
        "probe": "independent-layer-streamed-sequence-reference-agreement",
        "identity": identity,
        "environment": first.get("environment"),
        "evidence": {
            "first_reference_sha256": _sha256(first_path),
            "repeat_reference_sha256": _sha256(repeat_path),
        },
        "agreement": {
            "layers": len(semantic_layers),
            "sequences": sequence_count,
            "routed_layers": routed_layers,
            "route_rows": route_rows,
            "load_contracts_equal": True,
            "hidden_and_mhc_equal": True,
            "routes_equal": True,
            "attention_cache_receipts_equal": True,
            "final_logits_equal": True,
            "greedy_tokens_equal": True,
        },
        "memory": {
            "first": _memory_summary(first_layers, first_final_raw),
            "repeat": _memory_summary(repeat_layers, repeat_final_raw),
        },
        "layers": semantic_layers,
        "final": semantic_final,
    }


def _atomic_json(path: Path, value: dict[str, object]) -> None:
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--repeat", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        _atomic_json(args.output, compare(args.first, args.repeat))
    except SequenceComparisonError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
