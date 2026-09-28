"""Compare two complete layer-streamed references and publish a public receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import NoReturn


class ComparisonError(RuntimeError):
    """Raised when reference evidence is incomplete or disagrees."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(path: Path, name: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ComparisonError(f"cannot read {name}: {exc}") from exc
    if not isinstance(value, dict):
        raise ComparisonError(f"{name} must be a JSON object")
    return value


def _dict(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ComparisonError(f"{name} must be a JSON object")
    return value


def _list(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise ComparisonError(f"{name} must be a JSON array")
    return value


def _fail(path: str, first: object, repeat: object) -> NoReturn:
    raise ComparisonError(f"first divergence at {path}: {first!r} != {repeat!r}")


def _equal(path: str, first: object, repeat: object) -> None:
    if first != repeat:
        _fail(path, first, repeat)


def _manifest_receipt(path: Path) -> dict[str, object]:
    try:
        line_count = sum(1 for line in path.read_text().splitlines() if line)
    except OSError as exc:
        raise ComparisonError(f"cannot read native manifest: {exc}") from exc
    return {"sha256": _sha256(path), "nonempty_lines": line_count}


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


def _semantic_identity(identity: dict[str, object]) -> dict[str, object]:
    ignored = {"runner_sha256"}
    return {key: value for key, value in identity.items() if key not in ignored}


def _memory_summary(layers: list[object], final: dict[str, object]) -> dict[str, int]:
    loads = [_dict(_dict(row, "layer").get("load"), "layer load") for row in layers]
    executions = [
        _dict(_dict(row, "layer").get("execution"), "layer execution")
        for row in layers
    ]
    post_unloads = [
        _dict(_dict(row, "layer").get("post_unload_memory"), "post unload")
        for row in layers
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
        "max_post_unload_rss_bytes": max(
            int(row["rss_bytes"]) for row in post_unloads
        ),
        "final_head_cuda_reserved_bytes": int(final["peak_reserved_bytes"]),
        "final_head_rss_bytes": int(final["rss_bytes"]),
    }


def _layer_summary(layer: dict[str, object]) -> dict[str, object]:
    load = _dict(layer.get("load"), "layer load")
    execution = _dict(layer.get("execution"), "layer execution")
    route = execution.get("route")
    cache = _dict(execution.get("cache"), "layer cache")
    cache_hashes: dict[str, object]
    if cache.get("kind") == "kda":
        cache_hashes = {
            name: _dict(cache.get(name), f"KDA {name}").get("sha256")
            for name in (
                "conv_active",
                "recurrent_active",
                "conv_null",
                "recurrent_null",
            )
        }
    elif cache.get("kind") == "dsa":
        cache_hashes = {
            name: _dict(cache.get(name), f"DSA {name}").get("sha256")
            for name in ("main", "indexer", "tail", "topk")
        }
    else:
        raise ComparisonError(f"unknown cache kind: {cache.get('kind')!r}")
    result: dict[str, object] = {
        "layer_id": layer.get("layer_id"),
        "kind": load.get("kind"),
        "is_moe": load.get("is_moe"),
        "source_selection": load.get("source_selection"),
        "hidden_sha256": _dict(execution.get("hidden"), "hidden").get("sha256"),
        "carry_sha256": {
            name: (
                _dict(execution[name], name).get("sha256")
                if execution.get(name) is not None
                else None
            )
            for name in ("residual", "post", "comb")
        },
        "cache_kind": cache.get("kind"),
        "cache_sha256": cache_hashes,
    }
    if route is None:
        result["route"] = None
    else:
        route_receipt = _dict(route, "route")
        result["route"] = {
            "expert_ids": [int(value) for value in _list(route_receipt.get("sample"), "route sample")],
            "sha256": route_receipt.get("sha256"),
        }
    return result


def compare(
    first_progress_path: Path,
    first_final_path: Path,
    repeat_full_path: Path,
    mapped_manifest_path: Path,
    jit_manifest_path: Path,
) -> dict[str, object]:
    first = _load(first_progress_path, "first progress")
    recovered = _load(first_final_path, "first recovered final")
    repeat = _load(repeat_full_path, "integrated repeat")
    if first.get("schema_version") != 1 or repeat.get("schema_version") != 1:
        raise ComparisonError("unsupported layer receipt schema")
    if recovered.get("schema_version") != 1:
        raise ComparisonError("unsupported recovered-final schema")
    if recovered.get("status") != "pass" or repeat.get("status") != "pass":
        raise ComparisonError("both complete numerical paths must pass")

    source = _dict(recovered.get("source_progress"), "recovered source progress")
    _equal("recovered.source_progress.sha256", source.get("sha256"), _sha256(first_progress_path))
    first_identity = _dict(first.get("identity"), "first identity")
    repeat_identity = _dict(repeat.get("identity"), "repeat identity")
    recovered_identity = _dict(recovered.get("identity"), "recovered identity")
    for key, value in recovered_identity.items():
        _equal(f"recovered.identity.{key}", value, first_identity.get(key))
    _equal(
        "recovered source layer runner",
        source.get("layer_runner_sha256"),
        first_identity.get("runner_sha256"),
    )
    _equal(
        "identity excluding runner source",
        _semantic_identity(first_identity),
        _semantic_identity(repeat_identity),
    )

    first_layers = _list(first.get("layers"), "first layers")
    repeat_layers = _list(repeat.get("layers"), "repeat layers")
    _equal("layer count", len(first_layers), len(repeat_layers))
    if not first_layers:
        raise ComparisonError("complete reference must contain decoder layers")
    _equal(
        "identity layer count",
        repeat_identity.get("num_hidden_layers"),
        len(repeat_layers),
    )
    _equal("first next_layer", first.get("next_layer"), len(first_layers))
    _equal("repeat next_layer", repeat.get("next_layer"), len(repeat_layers))

    load_keys = (
        "kind",
        "is_moe",
        "source_selection",
        "source_tensors_yielded",
        "source_bytes_yielded",
        "loaded_parameter_records",
        "parameter_bytes_before_finalize",
        "parameter_bytes_after_finalize",
    )
    execution_keys = ("hidden", "residual", "post", "comb", "route", "cache")
    layer_summaries: list[dict[str, object]] = []
    for index, (first_raw, repeat_raw) in enumerate(
        zip(first_layers, repeat_layers)
    ):
        first_layer = _dict(first_raw, f"first layer {index}")
        repeat_layer = _dict(repeat_raw, f"repeat layer {index}")
        _equal(f"layer[{index}].layer_id", first_layer.get("layer_id"), index)
        _equal(f"repeat.layer[{index}].layer_id", repeat_layer.get("layer_id"), index)
        first_load = _dict(first_layer.get("load"), f"first layer {index} load")
        repeat_load = _dict(repeat_layer.get("load"), f"repeat layer {index} load")
        for key in load_keys:
            _equal(f"layer[{index}].load.{key}", first_load.get(key), repeat_load.get(key))
        first_execution = _dict(
            first_layer.get("execution"), f"first layer {index} execution"
        )
        repeat_execution = _dict(
            repeat_layer.get("execution"), f"repeat layer {index} execution"
        )
        for key in execution_keys:
            _equal(
                f"layer[{index}].execution.{key}",
                first_execution.get(key),
                repeat_execution.get(key),
            )
        layer_summaries.append(_layer_summary(repeat_layer))

    recovered_final = _dict(recovered.get("final"), "recovered final")
    repeat_final = _dict(repeat.get("final"), "repeat final")
    for key in (
        "normalized_hidden",
        "logits",
        "greedy_token_id",
        "top10_token_ids",
        "top10_logits",
    ):
        _equal(f"final.{key}", recovered_final.get(key), repeat_final.get(key))
    recovered_hidden = recovered.get("final_hidden")
    repeat_last_execution = _dict(
        _dict(repeat_layers[-1], "repeat final layer").get("execution"),
        "repeat final execution",
    )
    _equal("final hidden", recovered_hidden, repeat_last_execution.get("hidden"))

    route_count = sum(summary["route"] is not None for summary in layer_summaries)
    _equal("recovered source layer count", source.get("layers"), len(first_layers))
    _equal("recovered source route count", source.get("route_receipts"), route_count)
    result = {
        "schema_version": 1,
        "status": "pass",
        "probe": "independent-layer-streamed-full-model-reference-agreement",
        "identity": {
            **_semantic_identity(repeat_identity),
            "first_layer_runner_sha256": first_identity.get("runner_sha256"),
            "repeat_layer_runner_sha256": repeat_identity.get("runner_sha256"),
        },
        "environment": repeat.get("environment"),
        "evidence": {
            "first_progress_sha256": _sha256(first_progress_path),
            "first_recovered_final_sha256": _sha256(first_final_path),
            "integrated_repeat_sha256": _sha256(repeat_full_path),
            "native_mapped_manifest": _manifest_receipt(mapped_manifest_path),
            "native_jit_manifest": _manifest_receipt(jit_manifest_path),
            "first_recovery": source,
        },
        "agreement": {
            "layers": len(layer_summaries),
            "route_receipts": route_count,
            "load_contracts_equal": True,
            "hidden_and_mhc_equal": True,
            "routes_equal": True,
            "attention_cache_receipts_equal": True,
            "final_logits_equal": True,
            "greedy_token_equal": True,
        },
        "memory": {
            "first": _memory_summary(first_layers, recovered_final),
            "repeat": _memory_summary(repeat_layers, repeat_final),
        },
        "layers": layer_summaries,
        "final": {
            "hidden": recovered_hidden,
            "normalized_hidden": recovered_final.get("normalized_hidden"),
            "logits": recovered_final.get("logits"),
            "greedy_token_id": recovered_final.get("greedy_token_id"),
            "top10_token_ids": recovered_final.get("top10_token_ids"),
            "top10_logits": recovered_final.get("top10_logits"),
        },
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-progress", type=Path, required=True)
    parser.add_argument("--first-final", type=Path, required=True)
    parser.add_argument("--repeat-full", type=Path, required=True)
    parser.add_argument("--native-mapped-manifest", type=Path, required=True)
    parser.add_argument("--native-jit-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        receipt = compare(
            args.first_progress,
            args.first_final,
            args.repeat_full,
            args.native_mapped_manifest,
            args.native_jit_manifest,
        )
        _atomic_json(args.output, receipt)
    except ComparisonError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
