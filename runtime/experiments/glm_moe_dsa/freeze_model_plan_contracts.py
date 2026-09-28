#!/usr/bin/env python3
"""Freeze path-free v1 Model Plan summaries for the two official 753B variants."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from mirage.adapters.glm_moe_dsa import GlmMoeDsaCompilerAdapter
from mirage.compiler import ModelPlanCompileRequest
from mirage.errors import MirageError
from mirage.model_package import validate_model_plan


def _load_object(path: Path, label: str) -> tuple[bytes, dict[str, Any]]:
    try:
        payload = path.read_bytes()
        value = json.loads(payload)
    except FileNotFoundError as exc:
        raise MirageError(f"missing {label}: {path}") from exc
    except json.JSONDecodeError as exc:
        raise MirageError(f"invalid {label}: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise MirageError(f"{label} must be an object")
    return payload, value


def _string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise MirageError(f"{label} must be a non-empty string")
    return value


def _digest(value: object, label: str) -> str:
    result = _string(value, label)
    if len(result) != 64 or any(item not in "0123456789abcdef" for item in result):
        raise MirageError(f"{label} must be a lowercase SHA-256")
    return result


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _main_resident_source_bytes(inspection: dict[str, Any]) -> int:
    raw_categories = inspection.get("categories")
    if not isinstance(raw_categories, list):
        raise MirageError("inspection categories must be an array")
    categories: dict[str, int] = {}
    for index, raw in enumerate(raw_categories):
        if not isinstance(raw, dict):
            raise MirageError(f"inspection category {index} must be an object")
        name = _string(raw.get("category"), f"inspection category {index} name")
        if name in categories:
            raise MirageError(f"inspection category is duplicated: {name}")
        storage_bytes = raw.get("storage_bytes")
        if (
            isinstance(storage_bytes, bool)
            or not isinstance(storage_bytes, int)
            or storage_bytes < 0
        ):
            raise MirageError(f"inspection category {name} bytes are invalid")
        categories[name] = storage_bytes
    required = {"router", "shared_expert", "other"}
    if not required.issubset(categories):
        raise MirageError("inspection main Resident categories are incomplete")
    return sum(categories[name] for name in required)


def _variant(
    *,
    adapter: GlmMoeDsaCompilerAdapter,
    graph: dict[str, object],
    graph_sha256: str,
    inspection: dict[str, Any],
    tokenizer_sha256: str,
    storage_dtype: str,
    max_sessions: int,
    max_positions: int,
    target_sm: str,
) -> dict[str, object]:
    topology = inspection.get("topology")
    if not isinstance(topology, dict):
        raise MirageError("inspection topology must be an object")
    plan = adapter.compile_model_plan(
        ModelPlanCompileRequest(
            graph=graph,
            graph_sha256=graph_sha256,
            model_id=_string(inspection.get("model_id"), "inspection model_id"),
            revision=_string(inspection.get("revision"), "inspection revision"),
            source_layout_sha256=_digest(
                inspection.get("layout_sha256"), "inspection layout_sha256"
            ),
            tokenizer_sha256=tokenizer_sha256,
            checkpoint_storage_dtype=storage_dtype,
            target_sm=target_sm,
            max_sessions=max_sessions,
            max_positions=max_positions,
        )
    )
    validation = validate_model_plan(plan)
    routed_blocks = sum(
        int(domain["expert_count"]) for domain in plan["routed_domains"]
    )
    resident_kernel_ids = sorted(
        {
            str(node["kernel_id"])
            for node in plan["nodes"]
            if node["node_kind"] != "routed-expert"
        }
    )
    expert_kernel_ids = sorted(
        {str(domain["expert_kernel_id"]) for domain in plan["routed_domains"]}
    )
    canonical = _canonical(plan)
    source_resident_bytes = _main_resident_source_bytes(inspection)
    return {
        "identity": validation.identity.to_dict(),
        "plan_sha256": hashlib.sha256(canonical).hexdigest(),
        "canonical_plan_bytes": len(canonical),
        "validation": validation.to_dict(),
        "source_checkpoint_resident_bytes": source_resident_bytes,
        "resident_build_transform_delta_bytes": (
            validation.resident_operand_bytes - source_resident_bytes
        ),
        "routed_expert_blocks": routed_blocks,
        "resident_kernel_ids": resident_kernel_ids,
        "expert_kernel_ids": expert_kernel_ids,
    }


def build_report(
    *,
    graph_path: Path,
    fp8_inspection_path: Path,
    bf16_inspection_path: Path,
    prompt_fixture_path: Path,
    max_sessions: int,
    max_positions: int,
    target_sm: str,
) -> dict[str, object]:
    graph_payload, graph = _load_object(graph_path, "graph")
    _fp8_payload, fp8 = _load_object(fp8_inspection_path, "FP8 inspection")
    _bf16_payload, bf16 = _load_object(bf16_inspection_path, "BF16 inspection")
    _prompt_payload, prompt = _load_object(prompt_fixture_path, "prompt fixture")
    tokenizer = prompt.get("tokenizer")
    if not isinstance(tokenizer, dict) or not isinstance(tokenizer.get("files"), dict):
        raise MirageError("prompt fixture tokenizer files are missing")
    tokenizer_json = tokenizer["files"].get("tokenizer.json")
    if not isinstance(tokenizer_json, dict):
        raise MirageError("prompt fixture tokenizer.json identity is missing")
    tokenizer_sha256 = _digest(
        tokenizer_json.get("sha256"), "prompt fixture tokenizer.json SHA-256"
    )
    graph_sha256 = hashlib.sha256(graph_payload).hexdigest()
    adapter = GlmMoeDsaCompilerAdapter()
    variants = [
        _variant(
            adapter=adapter,
            graph=graph,
            graph_sha256=graph_sha256,
            inspection=fp8,
            tokenizer_sha256=tokenizer_sha256,
            storage_dtype="fp8",
            max_sessions=max_sessions,
            max_positions=max_positions,
            target_sm=target_sm,
        ),
        _variant(
            adapter=adapter,
            graph=graph,
            graph_sha256=graph_sha256,
            inspection=bf16,
            tokenizer_sha256=tokenizer_sha256,
            storage_dtype="bf16",
            max_sessions=max_sessions,
            max_positions=max_positions,
            target_sm=target_sm,
        ),
    ]
    first, second = variants
    if first["routed_expert_blocks"] != second["routed_expert_blocks"]:
        raise MirageError("official precision variants produced different topology")
    if first["expert_kernel_ids"] == second["expert_kernel_ids"]:
        raise MirageError("official precision variants selected the same Expert Plugin")
    return {
        "schema_version": 1,
        "kind": "glm-moe-dsa-model-plan-contracts",
        "status": "contract-validated-not-executable",
        "graph_sha256": graph_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "compile_limits": {
            "max_sessions": max_sessions,
            "max_positions": max_positions,
            "target_sm": target_sm,
        },
        "variants": variants,
        "invariants": {
            "same_graph": True,
            "same_routed_expert_blocks": True,
            "distinct_expert_plugins": True,
            "runtime_model_or_dtype_branch": False,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", required=True, type=Path)
    parser.add_argument("--fp8-inspection", required=True, type=Path)
    parser.add_argument("--bf16-inspection", required=True, type=Path)
    parser.add_argument("--prompt-fixture", required=True, type=Path)
    parser.add_argument("--max-sessions", type=int, default=1)
    parser.add_argument("--max-positions", type=int, default=128)
    parser.add_argument("--target-sm", default="sm_121")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = build_report(
        graph_path=args.graph,
        fp8_inspection_path=args.fp8_inspection,
        bf16_inspection_path=args.bf16_inspection,
        prompt_fixture_path=args.prompt_fixture,
        max_sessions=args.max_sessions,
        max_positions=args.max_positions,
        target_sm=args.target_sm,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
