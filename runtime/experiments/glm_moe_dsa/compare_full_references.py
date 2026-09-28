"""Compare two complete GLM-5.3 reference runs by semantic receipts.

Timing and allocator telemetry are deliberately excluded. Layer outputs,
routes, cache mutations, finalized parameter inventories, logits, and greedy
selection must remain byte-identical across independent processes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

IDENTITY_FIELDS = (
    "model_id",
    "revision",
    "config_sha256",
    "index_sha256",
    "token_id",
    "max_positions",
    "block_size",
    "cuda_capability",
    "num_hidden_layers",
    "container_image",
    "container_image_id",
    "memory_ceiling_bytes",
    "forward_support_sha256",
    "load_support_sha256",
)


class ComparisonError(RuntimeError):
    """Raised when a report is incomplete or the references diverge."""


def _load_object(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise ComparisonError(f"cannot load reference report: {exc}") from exc
    if not isinstance(value, dict):
        raise ComparisonError("reference report must be an object")
    return value


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def _dict(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ComparisonError(f"{label} is not an object")
    return value


def _semantic_layer(raw: object, expected_id: int) -> dict[str, object]:
    row = _dict(raw, f"layer {expected_id}")
    if row.get("layer_id") != expected_id or not isinstance(row.get("is_moe"), bool):
        raise ComparisonError(f"layer {expected_id} identity is invalid")
    load = _dict(row.get("load"), f"layer {expected_id} load")
    execution = _dict(row.get("execution"), f"layer {expected_id} execution")
    attention = _dict(execution.get("attention"), f"layer {expected_id} attention")
    return {
        "layer_id": expected_id,
        "is_moe": row["is_moe"],
        "load": {
            key: load.get(key)
            for key in (
                "source_selection",
                "loaded_parameter_records",
                "before_finalize",
                "after_finalize",
            )
        },
        "execution": {
            "hidden": execution.get("hidden"),
            "residual": execution.get("residual"),
            "route": execution.get("route"),
            "attention": {
                key: attention.get(key)
                for key in (
                    "has_indexer",
                    "cache_layouts",
                    "main_kv_cache",
                    "indexer_kv_cache",
                    "topk_token_indices",
                    "topk_valid_buffer_positions",
                    "topk_valid_token_indices",
                )
            },
        },
    }


def _semantic_final(raw: object) -> dict[str, object]:
    final = _dict(raw, "final logits receipt")
    return {
        key: final.get(key)
        for key in (
            "normalized_hidden",
            "logits",
            "greedy_token_id",
            "top10_token_ids",
            "top10_logits",
        )
    }


def _semantic_projection(report: dict[str, object]) -> dict[str, object]:
    if (
        report.get("schema_version") != 1
        or report.get("kind") != "glm-moe-dsa-layer-streamed-full-model-reference"
        or report.get("status") != "pass"
    ):
        raise ComparisonError("reference report is not a complete passing run")
    identity = _dict(report.get("identity"), "reference identity")
    layer_count = identity.get("num_hidden_layers")
    layers = report.get("layers")
    if (
        isinstance(layer_count, bool)
        or not isinstance(layer_count, int)
        or layer_count <= 0
        or report.get("next_layer") != layer_count
        or not isinstance(layers, list)
        or len(layers) != layer_count
    ):
        raise ComparisonError("reference does not close the declared layer graph")
    runner = identity.get("runner_sha256")
    if not isinstance(runner, str) or len(runner) != 64:
        raise ComparisonError("reference runner hash is invalid")
    return {
        "identity": {key: identity.get(key) for key in IDENTITY_FIELDS},
        "environment": report.get("environment"),
        "layers": [
            _semantic_layer(row, layer_id) for layer_id, row in enumerate(layers)
        ],
        "final": _semantic_final(report.get("final")),
    }


def _first_divergence(first: dict[str, object], second: dict[str, object]) -> str:
    if first["identity"] != second["identity"]:
        return "immutable execution identity"
    if first["environment"] != second["environment"]:
        return "execution environment"
    first_layers = first["layers"]
    second_layers = second["layers"]
    assert isinstance(first_layers, list) and isinstance(second_layers, list)
    for layer_id, (left, right) in enumerate(zip(first_layers, second_layers)):
        if left != right:
            return f"layer {layer_id} semantic receipt"
    if first["final"] != second["final"]:
        return "final norm/logits/selection"
    return ""


def compare(
    first_report: dict[str, object], second_report: dict[str, object]
) -> dict[str, object]:
    first = _semantic_projection(first_report)
    second = _semantic_projection(second_report)
    divergence = _first_divergence(first, second)
    if divergence:
        raise ComparisonError(f"reference runs diverge at {divergence}")
    first_identity = _dict(first_report.get("identity"), "first identity")
    second_identity = _dict(second_report.get("identity"), "second identity")
    layers = first["layers"]
    assert isinstance(layers, list)
    final = _dict(first["final"], "semantic final")
    return {
        "schema_version": 1,
        "kind": "glm-moe-dsa-full-reference-repeatability",
        "status": "pass",
        "independent_processes_established": (
            first_identity["runner_sha256"] != second_identity["runner_sha256"]
        ),
        "comparison_scope": "semantic-receipts; timing-and-allocator-telemetry-excluded",
        "semantic_sha256": _canonical_sha256(first),
        "reference_runner_sha256": [
            first_identity["runner_sha256"],
            second_identity["runner_sha256"],
        ],
        "layer_count": len(layers),
        "moe_route_count": sum(
            1 for row in layers if isinstance(row, dict) and row.get("is_moe") is True
        ),
        "logits_sha256": _dict(final.get("logits"), "logits").get("sha256"),
        "greedy_token_id": final.get("greedy_token_id"),
    }


def _atomic_json(path: Path, value: dict[str, object]) -> None:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = compare(_load_object(args.first), _load_object(args.second))
    except ComparisonError as exc:
        parser.error(str(exc))
    _atomic_json(args.output, result)
    print(
        f"layers={result['layer_count']} routes={result['moe_route_count']} "
        f"semantic_sha256={result['semantic_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
