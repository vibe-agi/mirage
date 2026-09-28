"""Freeze source-to-CUDA load transformations for official GLM MoE-DSA.

This is a model-Adapter acceptance tool, not Mirage Runtime code.  It joins
three representative, independently repeated layer-load probes against the
frozen graph and operation inventory.  The output separates immutable
checkpoint storage from the operands a CUDA Plugin is allowed to consume.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

_DTYPE_BYTES = {
    "torch.bfloat16": 2,
    "torch.float8_e4m3fn": 1,
    "torch.float32": 4,
    "torch.int32": 4,
}
_FP8_SOURCE_BLOCK = 128
_E8M0_SCALES_PER_INT32 = 4
_E8M0_PACKED_INPUT_SPAN = _FP8_SOURCE_BLOCK * _E8M0_SCALES_PER_INT32
_EXPERT_SOURCE = re.compile(
    r"^(model\.layers\.\d+\.mlp\.experts\.)"
    r"(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$"
)


class LoadTransformError(RuntimeError):
    """Raised when load evidence does not close the observed transformation."""


def _load_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise LoadTransformError(f"cannot load {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise LoadTransformError(f"{label} must be an object")
    return value


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise LoadTransformError(f"{label} must be a positive integer")
    return value


def _record_map(rows: object, label: str) -> dict[str, dict[str, object]]:
    if not isinstance(rows, list):
        raise LoadTransformError(f"{label} must be a list")
    result: dict[str, dict[str, object]] = {}
    for index, raw in enumerate(rows):
        if not isinstance(raw, dict) or set(raw) != {
            "name",
            "shape",
            "dtype",
            "bytes",
        }:
            raise LoadTransformError(f"{label}[{index}] has invalid fields")
        name = raw["name"]
        shape = raw["shape"]
        dtype = raw["dtype"]
        size = raw["bytes"]
        if not isinstance(name, str) or not name.startswith("model.layers."):
            raise LoadTransformError(f"{label}[{index}] has invalid name")
        if not isinstance(shape, list) or not shape:
            raise LoadTransformError(f"{label}[{index}] has invalid shape")
        dimensions = [
            _positive_int(item, f"{label}[{index}].shape") for item in shape
        ]
        if dtype not in _DTYPE_BYTES:
            raise LoadTransformError(f"{label}[{index}] has unsupported dtype")
        expected = math.prod(dimensions) * _DTYPE_BYTES[dtype]
        if size != expected:
            raise LoadTransformError(
                f"{label}[{index}] byte count differs: {size} != {expected}"
            )
        if name in result:
            raise LoadTransformError(f"{label} contains duplicate {name}")
        result[name] = {
            "name": name,
            "shape": dimensions,
            "dtype": dtype,
            "bytes": size,
        }
    return result


def _source_target(name: str) -> str:
    expert = _EXPERT_SOURCE.fullmatch(name)
    if expert is not None:
        prefix, _expert_id, projection, suffix = expert.groups()
        packed = "w2" if projection == "down_proj" else "w13"
        return f"{prefix}routed_experts.{packed}_{suffix}"
    if ".self_attn.indexer.wk." in name:
        prefix = name.split(".self_attn.indexer.wk.", 1)[0]
        return f"{prefix}.self_attn.indexer.wk_weights_proj.weight"
    if ".self_attn.indexer.weights_proj.weight" in name:
        return name.replace("indexer.weights_proj", "indexer.wk_weights_proj")
    for source in ("q_a_proj", "kv_a_proj_with_mqa"):
        marker = f".self_attn.{source}."
        if marker in name:
            return name.replace(marker, ".self_attn.fused_qkv_a_proj.")
    for source in ("gate_proj", "up_proj"):
        marker = f".{source}."
        if marker in name:
            return name.replace(marker, ".gate_up_proj.", 1)
    return name


def _source_group_summary(
    target: dict[str, object], sources: list[dict[str, object]], family: str
) -> dict[str, object]:
    names = sorted(str(item["name"]) for item in sources)
    shapes = sorted({tuple(item["shape"]) for item in sources})
    dtypes = sorted({str(item["dtype"]) for item in sources})
    return {
        "target": target,
        "transform": family,
        "source_count": len(sources),
        "source_bytes": sum(int(item["bytes"]) for item in sources),
        "source_names_sha256": _canonical_sha256(names),
        "source_dtypes": dtypes,
        "source_shapes": [list(shape) for shape in shapes],
    }


def _validate_axis0_stack(
    target: dict[str, object], sources: list[dict[str, object]], label: str
) -> None:
    target_shape = target["shape"]
    assert isinstance(target_shape, list)
    if not sources or any(item["dtype"] != target["dtype"] for item in sources):
        raise LoadTransformError(f"{label} stack dtype differs")
    source_shapes = [item["shape"] for item in sources]
    if any(not isinstance(shape, list) or shape[1:] != target_shape[1:] for shape in source_shapes):
        raise LoadTransformError(f"{label} stack tails differ")
    if sum(int(shape[0]) for shape in source_shapes) != target_shape[0]:
        raise LoadTransformError(f"{label} stack leading dimension differs")
    if sum(int(item["bytes"]) for item in sources) != target["bytes"]:
        raise LoadTransformError(f"{label} stack bytes differ")


def _validate_expert_pack(
    target: dict[str, object],
    sources: list[dict[str, object]],
    experts: int,
) -> None:
    shape = target["shape"]
    if not isinstance(shape, list) or len(shape) != 3 or shape[0] != experts:
        raise LoadTransformError(f"invalid packed Expert target {target['name']}")
    if len(sources) not in {experts, experts * 2}:
        raise LoadTransformError(f"Expert source multiplicity differs for {target['name']}")
    if any(item["dtype"] != target["dtype"] for item in sources):
        raise LoadTransformError(f"Expert pack dtype differs for {target['name']}")
    if sum(int(item["bytes"]) for item in sources) != target["bytes"]:
        raise LoadTransformError(f"Expert pack bytes differ for {target['name']}")
    source_shapes = {tuple(item["shape"]) for item in sources}
    if len(source_shapes) != 1:
        raise LoadTransformError(f"Expert source shapes differ for {target['name']}")
    source_shape = list(source_shapes.pop())
    expected_inner = source_shape
    if len(sources) == experts * 2:
        expected_inner = [source_shape[0] * 2, *source_shape[1:]]
    if shape[1:] != expected_inner:
        raise LoadTransformError(f"packed Expert shape differs for {target['name']}")


def analyze_source_to_loaded(
    source_rows: object,
    loaded_rows: object,
    *,
    experts: int,
) -> dict[str, object]:
    """Close every source tensor onto exactly one loaded parameter."""
    source = _record_map(source_rows, "source parameters")
    loaded = _record_map(loaded_rows, "loaded parameters")
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in source.values():
        grouped[_source_target(str(row["name"]))].append(row)
    if set(grouped) != set(loaded):
        missing = sorted(set(loaded) - set(grouped))
        unexpected = sorted(set(grouped) - set(loaded))
        raise LoadTransformError(
            f"source-to-loaded closure differs: missing={missing[:3]} "
            f"unexpected={unexpected[:3]}"
        )

    results: list[dict[str, object]] = []
    families: Counter[str] = Counter()
    for name in sorted(loaded):
        target = loaded[name]
        inputs = grouped[name]
        if ".routed_experts." in name:
            family = "expert-axis-pack"
            _validate_expert_pack(target, inputs, experts)
        elif ".indexer.wk_weights_proj.weight" in name:
            family = "fp8-wk-dequantize-and-stack"
            weights = [item for item in inputs if str(item["name"]).endswith(".weight")]
            scales = [
                item
                for item in inputs
                if str(item["name"]).endswith(".weight_scale_inv")
            ]
            target_shape = target["shape"]
            if (
                len(weights) != 2
                or len(scales) != 1
                or target["dtype"] != "torch.bfloat16"
                or not isinstance(target_shape, list)
                or any(item["shape"][1:] != target_shape[1:] for item in weights)
                or sum(int(item["shape"][0]) for item in weights) != target_shape[0]
            ):
                raise LoadTransformError("invalid FP8 indexer wk load transformation")
        elif ".gate_up_proj." in name or ".fused_qkv_a_proj." in name:
            family = "axis0-stack"
            _validate_axis0_stack(target, inputs, name)
        else:
            if len(inputs) != 1 or inputs[0]["shape"] != target["shape"]:
                raise LoadTransformError(f"identity/cast mapping differs for {name}")
            family = (
                "identity"
                if inputs[0]["dtype"] == target["dtype"]
                else "parameter-dtype-cast"
            )
            if family == "identity" and inputs[0]["bytes"] != target["bytes"]:
                raise LoadTransformError(f"identity bytes differ for {name}")
        families[family] += 1
        results.append(_source_group_summary(target, inputs, family))
    return {
        "source_parameter_count": len(source),
        "loaded_parameter_count": len(loaded),
        "source_bytes": sum(int(item["bytes"]) for item in source.values()),
        "loaded_bytes": sum(int(item["bytes"]) for item in loaded.values()),
        "transform_counts": dict(sorted(families.items())),
        "groups": results,
        "all_source_tensors_closed": True,
        "all_loaded_parameters_sourced": True,
    }


def _expected_scale_shape(weight_shape: list[int]) -> list[int]:
    if len(weight_shape) == 2:
        output, input_size = weight_shape
        return [output, math.ceil(input_size / _E8M0_PACKED_INPUT_SPAN)]
    if len(weight_shape) == 3:
        experts, output, input_size = weight_shape
        return [
            experts,
            output,
            math.ceil(input_size / _E8M0_PACKED_INPUT_SPAN),
        ]
    raise LoadTransformError("DeepGEMM weight must have rank two or three")


def _expected_source_scale_shape(weight_shape: list[int]) -> list[int]:
    if len(weight_shape) == 2:
        output, input_size = weight_shape
        return [
            math.ceil(output / _FP8_SOURCE_BLOCK),
            math.ceil(input_size / _FP8_SOURCE_BLOCK),
        ]
    if len(weight_shape) == 3:
        experts, output, input_size = weight_shape
        return [
            experts,
            math.ceil(output / _FP8_SOURCE_BLOCK),
            math.ceil(input_size / _FP8_SOURCE_BLOCK),
        ]
    raise LoadTransformError("DeepGEMM weight must have rank two or three")


def analyze_loaded_to_cuda(
    loaded_rows: object,
    cuda_rows: object,
    *,
    dimensions: dict[str, Any],
) -> dict[str, object]:
    """Close every loaded parameter onto final CUDA Plugin operands."""
    loaded = _record_map(loaded_rows, "loaded parameters")
    cuda = _record_map(cuda_rows, "CUDA parameters")
    removed = sorted(set(loaded) - set(cuda))
    if removed:
        raise LoadTransformError(f"finalizer unexpectedly removed {removed[:3]}")
    added = sorted(set(cuda) - set(loaded))
    expected_added_suffixes = (".self_attn.W_UK_T", ".self_attn.W_UV")
    if len(added) != 2 or tuple(name[name.index(".self_attn.") :] for name in added) != expected_added_suffixes:
        raise LoadTransformError(f"unexpected derived CUDA operands: {added}")

    unchanged: list[str] = []
    repacked: list[dict[str, object]] = []
    for name in sorted(loaded):
        before = loaded[name]
        after = cuda[name]
        if before == after:
            unchanged.append(name)
            continue
        if not name.endswith("weight_scale_inv"):
            raise LoadTransformError(f"unexpected finalizer mutation for {name}")
        weight_name = name[: -len("_scale_inv")]
        weight = cuda.get(weight_name)
        if (
            weight is None
            or before["dtype"] != "torch.float32"
            or after["dtype"] != "torch.int32"
            or before["shape"] != _expected_source_scale_shape(weight["shape"])
            or after["shape"] != _expected_scale_shape(weight["shape"])
        ):
            raise LoadTransformError(f"invalid DeepGEMM scale repack for {name}")
        repacked.append(
            {
                "name": name,
                "transform": "deepgemm-e8m0-scale-repack",
                "before": before,
                "after": after,
                "byte_expansion": int(after["bytes"]) - int(before["bytes"]),
            }
        )

    heads = _positive_int(dimensions.get("attention_heads"), "attention_heads")
    qk_nope = _positive_int(dimensions.get("qk_nope_head_dim"), "qk_nope")
    kv_rank = _positive_int(dimensions.get("kv_lora_rank"), "kv_lora_rank")
    value = _positive_int(dimensions.get("value_head_dim"), "value_head_dim")
    expected_derived = {
        ".self_attn.W_UK_T": [heads, qk_nope, kv_rank],
        ".self_attn.W_UV": [heads, kv_rank, value],
    }
    derived: list[dict[str, object]] = []
    for name in added:
        suffix = name[name.index(".self_attn.") :]
        row = cuda[name]
        if row["dtype"] != "torch.bfloat16" or row["shape"] != expected_derived[suffix]:
            raise LoadTransformError(f"invalid derived MLA operand {name}")
        source_name = name[: name.index(".self_attn.")] + ".self_attn.kv_b_proj.weight"
        if source_name not in loaded:
            raise LoadTransformError(f"derived MLA operand lacks source {source_name}")
        derived.append(
            {
                "name": name,
                "transform": "mla-kv-factor-derivation",
                "source": source_name,
                "operand": row,
            }
        )
    return {
        "loaded_parameter_count": len(loaded),
        "cuda_parameter_count": len(cuda),
        "loaded_bytes": sum(int(item["bytes"]) for item in loaded.values()),
        "cuda_bytes": sum(int(item["bytes"]) for item in cuda.values()),
        "unchanged_parameter_count": len(unchanged),
        "unchanged_names_sha256": _canonical_sha256(unchanged),
        "scale_repacks": repacked,
        "derived_operands": derived,
        "all_loaded_parameters_closed": True,
        "all_cuda_parameters_closed": True,
    }


def _report_projection(report: dict[str, Any]) -> dict[str, object]:
    return {
        "target": report.get("target"),
        "implementation": report.get("implementation"),
        "layer": report.get("layer"),
    }


def _validate_report(
    report: dict[str, Any],
    *,
    target: dict[str, Any],
    topology: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, object], dict[str, object]]:
    if report.get("schema_version") != 1 or report.get("kind") != "glm-moe-dsa-layer-load-reference":
        raise LoadTransformError("invalid layer-load report identity")
    observed_target = report.get("target")
    implementation = report.get("implementation")
    layer = report.get("layer")
    if not all(isinstance(item, dict) for item in (observed_target, implementation, layer)):
        raise LoadTransformError("layer-load report is incomplete")
    assert isinstance(observed_target, dict)
    assert isinstance(implementation, dict)
    assert isinstance(layer, dict)
    for field in ("model_id", "revision"):
        if observed_target.get(field) != target.get(field):
            raise LoadTransformError(f"layer-load target {field} differs")
    layer_id = layer.get("layer_id")
    layers = _positive_int(topology.get("hidden_layers"), "hidden_layers")
    if isinstance(layer_id, bool) or not isinstance(layer_id, int) or not 0 <= layer_id < layers:
        raise LoadTransformError("layer-load report has invalid layer")
    routed = set(topology.get("routed_layers", []))
    full_indexers = set(topology.get("full_indexer_layers", []))
    expected_moe = layer_id in routed
    expected_indexer = layer_id in full_indexers
    if layer.get("is_moe") is not expected_moe or layer.get("has_indexer") is not expected_indexer:
        raise LoadTransformError("layer profile differs from graph")
    profile = (
        ("moe" if expected_moe else "dense")
        + "-"
        + ("full-indexer" if expected_indexer else "shared-indexer")
    )
    selection = layer.get("source_selection")
    before = layer.get("before_finalize")
    after = layer.get("after_finalize")
    if not all(isinstance(item, dict) for item in (selection, before, after)):
        raise LoadTransformError("layer inventories are missing")
    assert isinstance(selection, dict)
    assert isinstance(before, dict)
    assert isinstance(after, dict)
    source_rows = selection.get("source_parameters")
    before_rows = before.get("parameters")
    after_rows = after.get("parameters")
    source_map = _record_map(source_rows, "source parameters")
    before_map = _record_map(before_rows, "loaded parameters")
    after_map = _record_map(after_rows, "CUDA parameters")
    if selection.get("source_inventory_sha256") != _canonical_sha256(source_rows):
        raise LoadTransformError("source inventory hash differs")
    if before.get("inventory_sha256") != _canonical_sha256(before_rows):
        raise LoadTransformError("loaded inventory hash differs")
    if after.get("inventory_sha256") != _canonical_sha256(after_rows):
        raise LoadTransformError("CUDA inventory hash differs")
    if (
        selection.get("tensor_count") != len(source_map)
        or selection.get("source_tensors_yielded") != len(source_map)
        or selection.get("source_bytes_yielded")
        != sum(int(item["bytes"]) for item in source_map.values())
        or before.get("parameter_count") != len(before_map)
        or before.get("parameter_bytes")
        != sum(int(item["bytes"]) for item in before_map.values())
        or after.get("parameter_count") != len(after_map)
        or after.get("parameter_bytes")
        != sum(int(item["bytes"]) for item in after_map.values())
    ):
        raise LoadTransformError("layer inventory accounting differs")
    return layer, {"profile": profile, "layer_id": layer_id}, implementation


def _expert_block_receipt(
    layer: dict[str, Any], *, experts: int, graph_source_bytes: int
) -> dict[str, object]:
    selection = layer["source_selection"]
    source_rows = selection["source_parameters"]
    source_by_expert: dict[int, list[dict[str, object]]] = defaultdict(list)
    for row in source_rows:
        match = _EXPERT_SOURCE.fullmatch(row["name"])
        if match is not None:
            source_by_expert[int(match.group(2))].append(row)
    if set(source_by_expert) != set(range(experts)):
        raise LoadTransformError("source Expert ID closure differs")
    expected_roles = {
        (projection, suffix)
        for projection in ("gate_proj", "up_proj", "down_proj")
        for suffix in ("weight", "weight_scale_inv")
    }
    signatures: set[str] = set()
    for expert_id, rows in source_by_expert.items():
        normalized = []
        observed_roles = set()
        for row in rows:
            match = _EXPERT_SOURCE.fullmatch(str(row["name"]))
            assert match is not None
            projection, suffix = match.group(3), match.group(4)
            observed_roles.add((projection, suffix))
            normalized.append(
                {
                    "projection": projection,
                    "operand": suffix,
                    "shape": row["shape"],
                    "dtype": row["dtype"],
                    "bytes": row["bytes"],
                }
            )
        if observed_roles != expected_roles:
            raise LoadTransformError(
                f"source Expert {expert_id} operand roles differ"
            )
        signatures.add(_canonical_sha256(sorted(normalized, key=lambda item: (item["projection"], item["operand"]))))
    if len(signatures) != 1:
        raise LoadTransformError("source Expert descriptor signatures differ")
    source_bytes = {sum(int(row["bytes"]) for row in rows) for rows in source_by_expert.values()}
    if source_bytes != {graph_source_bytes}:
        raise LoadTransformError("source Expert block bytes differ from graph")

    cuda_rows = layer["after_finalize"]["parameters"]
    operands = [row for row in cuda_rows if ".routed_experts." in row["name"]]
    if len(operands) != 4:
        raise LoadTransformError("CUDA Expert operand set must contain four arrays")
    total = sum(int(row["bytes"]) for row in operands)
    if total % experts:
        raise LoadTransformError("CUDA Expert bytes are not divisible by Expert count")
    templates = []
    for row in sorted(operands, key=lambda item: item["name"]):
        shape = row["shape"]
        if not isinstance(shape, list) or shape[0] != experts:
            raise LoadTransformError("CUDA Expert operand has invalid Expert axis")
        templates.append(
            {
                "role": row["name"].split(".routed_experts.", 1)[1],
                "shape_per_expert": shape[1:],
                "dtype": row["dtype"],
                "bytes_per_expert": int(row["bytes"]) // experts,
            }
        )
    cuda_per_expert = total // experts
    return {
        "source_bytes_per_expert": graph_source_bytes,
        "source_descriptor_sha256": next(iter(signatures)),
        "cuda_bytes_per_expert": cuda_per_expert,
        "byte_expansion_per_expert": cuda_per_expert - graph_source_bytes,
        "cuda_operand_templates": templates,
    }


def build_inventory(
    graph: dict[str, Any],
    operation_inventory: dict[str, Any],
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    graph_sha256: str,
    operation_inventory_sha256: str,
) -> dict[str, object]:
    target = graph.get("target")
    topology = graph.get("topology")
    dimensions = graph.get("dimensions")
    checkpoint_bytes = graph.get("checkpoint_bytes")
    if not all(
        isinstance(item, dict)
        for item in (target, topology, dimensions, checkpoint_bytes)
    ):
        raise LoadTransformError("graph target/topology/dimensions/bytes are missing")
    assert isinstance(target, dict)
    assert isinstance(topology, dict)
    assert isinstance(dimensions, dict)
    assert isinstance(checkpoint_bytes, dict)
    op_identity = operation_inventory.get("identity")
    if (
        operation_inventory.get("status") != "pass"
        or not isinstance(op_identity, dict)
        or op_identity.get("graph_sha256") != graph_sha256
        or op_identity.get("model_id") != target.get("model_id")
        or op_identity.get("revision") != target.get("revision")
    ):
        raise LoadTransformError("operation inventory is not bound to this graph")
    experts = _positive_int(
        topology.get("routed_experts_per_layer"), "routed_experts_per_layer"
    )
    blocks = _positive_int(topology.get("main_expert_blocks"), "main_expert_blocks")
    source_block_bytes = _positive_int(
        checkpoint_bytes.get("routed_bytes_per_expert"), "routed_bytes_per_expert"
    )
    if checkpoint_bytes.get("routed_expert_main") != source_block_bytes * blocks:
        raise LoadTransformError("graph routed Expert byte accounting differs")

    profiles: list[dict[str, object]] = []
    implementations: list[dict[str, Any]] = []
    expert_receipts: list[dict[str, object]] = []
    seen_profiles: set[str] = set()
    for first, repeat in pairs:
        first_layer, first_key, implementation = _validate_report(
            first, target=target, topology=topology
        )
        _repeat_layer, repeat_key, repeat_implementation = _validate_report(
            repeat, target=target, topology=topology
        )
        if first_key != repeat_key:
            raise LoadTransformError("repeat layer profile differs")
        if _report_projection(first) != _report_projection(repeat):
            raise LoadTransformError(
                f"repeat projection differs for layer {first_key['layer_id']}"
            )
        if first.get("resources") == repeat.get("resources"):
            raise LoadTransformError("repeat resource telemetry is byte-identical")
        profile_name = str(first_key["profile"])
        if profile_name in seen_profiles:
            raise LoadTransformError(f"duplicate layer profile {profile_name}")
        seen_profiles.add(profile_name)
        implementations.append(implementation)
        implementations.append(repeat_implementation)
        source_to_loaded = analyze_source_to_loaded(
            first_layer["source_selection"]["source_parameters"],
            first_layer["before_finalize"]["parameters"],
            experts=experts,
        )
        loaded_to_cuda = analyze_loaded_to_cuda(
            first_layer["before_finalize"]["parameters"],
            first_layer["after_finalize"]["parameters"],
            dimensions=dimensions,
        )
        profile: dict[str, object] = {
            **first_key,
            "repeatability_sha256": _canonical_sha256(_report_projection(first)),
            "source_inventory_sha256": first_layer["source_selection"][
                "source_inventory_sha256"
            ],
            "loaded_inventory_sha256": first_layer["before_finalize"][
                "inventory_sha256"
            ],
            "cuda_inventory_sha256": first_layer["after_finalize"][
                "inventory_sha256"
            ],
            "source_to_loaded": source_to_loaded,
            "loaded_to_cuda": loaded_to_cuda,
            "fresh_repeat_telemetry_differs": True,
        }
        if first_layer["is_moe"]:
            expert = _expert_block_receipt(
                first_layer,
                experts=experts,
                graph_source_bytes=source_block_bytes,
            )
            profile["expert_block"] = expert
            expert_receipts.append(expert)
        profiles.append(profile)

    required_profiles = {
        "dense-full-indexer",
        "moe-shared-indexer",
        "moe-full-indexer",
    }
    if seen_profiles != required_profiles:
        raise LoadTransformError(
            f"representative profile closure differs: {sorted(seen_profiles)}"
        )
    first_implementation = implementations[0]
    for implementation in implementations[1:]:
        if implementation != first_implementation:
            raise LoadTransformError("reference implementation identity differs")
    if len({_canonical_sha256(item) for item in expert_receipts}) != 1:
        raise LoadTransformError("routed Expert layout differs by layer profile")
    expert = expert_receipts[0]
    compiled_expert_bytes = int(expert["cuda_bytes_per_expert"]) * blocks
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "glm-moe-dsa-load-transform-inventory",
        "status": "pass",
        "identity": {
            "model_id": target["model_id"],
            "revision": target["revision"],
            "graph_sha256": graph_sha256,
            "operation_inventory_sha256": operation_inventory_sha256,
            "container_image_id": first_implementation["container_image_id"],
            "layer_probe_runner_sha256": first_implementation["runner_sha256"],
        },
        "scope": {
            "reference_only": True,
            "descriptor_evidence_not_numerical_operand_hashes": True,
            "mirage_cuda_plugin_implemented": False,
        },
        "coverage": {
            "representative_profiles": sorted(seen_profiles),
            "clean_repeat_pairs": len(pairs),
            "source_to_loaded_closed": True,
            "loaded_to_cuda_closed": True,
            "routed_expert_layout_equal_across_profiles": True,
        },
        "profiles": sorted(profiles, key=lambda item: int(item["layer_id"])),
        "expert_fault_contract": {
            **expert,
            "main_expert_blocks": blocks,
            "source_expert_store_bytes": source_block_bytes * blocks,
            "cuda_expert_store_bytes": compiled_expert_bytes,
            "cuda_store_byte_expansion": compiled_expert_bytes
            - source_block_bytes * blocks,
            "online_source_checkpoint_reads_allowed": False,
            "online_stack_or_repack_allowed": False,
            "build_must_materialize_final_cuda_operands": True,
        },
    }


def _atomic_json(path: Path, value: dict[str, object]) -> None:
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        Path(temporary).replace(path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--operation-inventory", type=Path, required=True)
    parser.add_argument(
        "--pair",
        type=Path,
        nargs=2,
        action="append",
        metavar=("FIRST", "REPEAT"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    graph = _load_object(args.graph, "graph")
    operations = _load_object(args.operation_inventory, "operation inventory")
    pairs = [
        (_load_object(first, "first layer report"), _load_object(repeat, "repeat layer report"))
        for first, repeat in args.pair
    ]
    result = build_inventory(
        graph,
        operations,
        pairs,
        graph_sha256=_file_sha256(args.graph),
        operation_inventory_sha256=_file_sha256(args.operation_inventory),
    )
    _atomic_json(args.output, result)
    contract = result["expert_fault_contract"]
    assert isinstance(contract, dict)
    print(
        f"profiles={len(result['profiles'])} "
        f"source_block_bytes={contract['source_bytes_per_expert']} "
        f"cuda_block_bytes={contract['cuda_bytes_per_expert']} "
        f"output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
