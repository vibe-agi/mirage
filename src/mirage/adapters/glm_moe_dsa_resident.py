"""Resident Offline Build Adapter for official FP8 ``glm_moe_dsa``.

The Adapter derives source recipes from the complete checkpoint inventory and
the validated Model Plan. It implements only transform families whose final
bytes are understood: identity, BF16-to-FP32 parameter casts, DeepGEMM
FP8/E8M0 operands, the DSA indexer FP8-WK dequantize/BF16-stack transform, and
the MLA KV-B FP8-to-BF16 factor materialization.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..errors import MirageError
from ..inspection import ModelInspection, TensorRecord
from ..resident_build import (
    CompiledResidentView,
    ResidentBuildContract,
    ResidentBuildRecipe,
    _canonical_bytes,
    _digest,
    compile_resident_package,
)
from ..source_reader import SourceTensorPayload
from .glm_moe_dsa_fp8 import (
    DeepGemmFp8Operand,
    _decode_table,
    _numpy,
    combine_deepgemm_scales,
    requantize_fp8_block_weight,
)
from .glm_moe_dsa_semantics import (
    derive_execution_semantics,
    require_native_execution_semantics,
)

_COMPILER_ID = "mirage-glm-moe-dsa-fp8-resident-compiler-v1"
_IDENTITY = "glm-moe-dsa.identity.v1"
_BF16_TO_FP32 = "glm-moe-dsa.bf16-to-fp32-bits.v1"
_DEEPGEMM = "glm-moe-dsa.deepgemm-fp8-e8m0.v1"
_INDEXER_WK = "glm-moe-dsa.indexer-wk-dequantize-bf16-stack.v1"
_MLA_FACTORS = "glm-moe-dsa.mla-kv-b-deepgemm-bf16-factor.v1"
_ROPE = "glm-moe-dsa.native-rope-table.v1"
_ROPE_VIEW = "resident.rope.cos_sin_cache"
_DEEPGEMM_OUTPUT_ALIGNMENT = 64
_LAYER_VIEW = re.compile(r"^resident\.layer\.(?P<layer>[0-9]+)\.(?P<role>.+)$")
_AUXILIARY_CATEGORIES = frozenset(
    ("routed_expert", "auxiliary", "auxiliary_router", "auxiliary_expert")
)
_SOURCE_DTYPE_TO_PLAN = {
    "BF16": "bf16",
    "F32": "fp32",
    "F8_E4M3": "fp8_e4m3",
}
_SOURCE_DTYPE_BYTES = {"BF16": 2, "F32": 4, "F8_E4M3": 1}


@dataclass(frozen=True)
class _ConfigSpec:
    hidden_layers: int
    hidden_size: int
    vocab_size: int
    routed_experts: int
    experts_per_token: int
    attention_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_head_dim: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    value_head_dim: int
    indexer_heads: int
    indexer_head_dim: int
    dense_intermediate_size: int
    expert_intermediate_size: int
    shared_experts: int
    indexer_types: tuple[str, ...]
    mlp_layer_types: tuple[str, ...]
    block_n: int
    block_k: int
    config_sha256: str
    text_config: dict[str, object]


def _positive(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise MirageError(f"GLM MoE-DSA Resident {label} must be positive")
    return value


def _modes(
    value: object,
    label: str,
    *,
    length: int,
    allowed: frozenset[str],
) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or len(value) != length
        or any(not isinstance(item, str) or item not in allowed for item in value)
    ):
        raise MirageError(f"GLM MoE-DSA Resident {label} is invalid")
    return tuple(value)


def _reject_duplicate_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise MirageError(f"GLM MoE-DSA Resident JSON has duplicate field: {key}")
        result[key] = value
    return result


def _load_config(source_root: Path) -> _ConfigSpec:
    path = source_root.expanduser().resolve() / "config.json"
    try:
        payload = path.read_bytes()
        config = json.loads(payload, object_pairs_hook=_reject_duplicate_fields)
    except FileNotFoundError as exc:
        raise MirageError(f"GLM MoE-DSA Resident config is missing: {path}") from exc
    except json.JSONDecodeError as exc:
        raise MirageError(f"invalid GLM MoE-DSA Resident config: {exc.msg}") from exc
    if not isinstance(config, dict):
        raise MirageError("GLM MoE-DSA Resident config must be an object")
    text = config.get("text_config", config)
    if not isinstance(text, dict):
        raise MirageError("GLM MoE-DSA Resident text_config must be an object")
    architectures = config.get("architectures", text.get("architectures"))
    model_type = text.get("model_type", config.get("model_type"))
    if (
        not isinstance(architectures, list)
        or "GlmMoeDsaForCausalLM" not in architectures
        or model_type != "glm_moe_dsa"
    ):
        raise MirageError("checkpoint is not a GLM MoE-DSA serialization family")
    quantization = config.get("quantization_config")
    if not isinstance(quantization, dict):
        quantization = text.get("quantization_config")
    if (
        not isinstance(quantization, dict)
        or quantization.get("quant_method") != "fp8"
        or quantization.get("fmt") not in (None, "e4m3")
        or quantization.get("activation_scheme") != "dynamic"
        or quantization.get("weight_block_size") != [128, 128]
    ):
        raise MirageError(
            "GLM MoE-DSA Resident compiler requires E4M3 FP8 128x128 weights"
        )
    hidden_layers = _positive(text.get("num_hidden_layers"), "num_hidden_layers")
    routed_experts = _positive(text.get("n_routed_experts"), "n_routed_experts")
    experts_per_token = _positive(
        text.get("num_experts_per_tok"), "num_experts_per_tok"
    )
    qk_head_dim = _positive(text.get("qk_head_dim"), "qk_head_dim")
    qk_nope_head_dim = _positive(text.get("qk_nope_head_dim"), "qk_nope_head_dim")
    qk_rope_head_dim = _positive(text.get("qk_rope_head_dim"), "qk_rope_head_dim")
    if experts_per_token > routed_experts:
        raise MirageError("GLM MoE-DSA Resident top-k exceeds Expert domain")
    if qk_nope_head_dim + qk_rope_head_dim != qk_head_dim:
        raise MirageError("GLM MoE-DSA Resident QK dimensions do not close")
    indexer_types = _modes(
        text.get("indexer_types"),
        "indexer_types",
        length=hidden_layers,
        allowed=frozenset(("full", "shared")),
    )
    if indexer_types[0] != "full":
        raise MirageError("GLM MoE-DSA Resident first indexer must be full")
    return _ConfigSpec(
        hidden_layers=hidden_layers,
        hidden_size=_positive(text.get("hidden_size"), "hidden_size"),
        vocab_size=_positive(text.get("vocab_size"), "vocab_size"),
        routed_experts=routed_experts,
        experts_per_token=experts_per_token,
        attention_heads=_positive(
            text.get("num_attention_heads"), "num_attention_heads"
        ),
        q_lora_rank=_positive(text.get("q_lora_rank"), "q_lora_rank"),
        kv_lora_rank=_positive(text.get("kv_lora_rank"), "kv_lora_rank"),
        qk_head_dim=qk_head_dim,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        value_head_dim=_positive(text.get("v_head_dim"), "v_head_dim"),
        indexer_heads=_positive(text.get("index_n_heads"), "index_n_heads"),
        indexer_head_dim=_positive(text.get("index_head_dim"), "index_head_dim"),
        dense_intermediate_size=_positive(
            text.get("intermediate_size"), "intermediate_size"
        ),
        expert_intermediate_size=_positive(
            text.get("moe_intermediate_size"), "moe_intermediate_size"
        ),
        shared_experts=_positive(text.get("n_shared_experts"), "n_shared_experts"),
        indexer_types=indexer_types,
        mlp_layer_types=_modes(
            text.get("mlp_layer_types"),
            "mlp_layer_types",
            length=hidden_layers,
            allowed=frozenset(("dense", "sparse")),
        ),
        block_n=128,
        block_k=128,
        config_sha256=hashlib.sha256(payload).hexdigest(),
        text_config=text,
    )


def _plan_operands(plan: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    raw = plan.get("resident_operands")
    if not isinstance(raw, list) or not raw:
        raise MirageError("GLM MoE-DSA Resident Plan has no operands")
    result = []
    for item in raw:
        if not isinstance(item, dict):
            raise MirageError("GLM MoE-DSA Resident Plan operand is invalid")
        result.append(item)
    return tuple(result)


def _records_by_name(inspection: ModelInspection) -> dict[str, TensorRecord]:
    if (
        inspection.schema_version != 1
        or inspection.warnings
        or len(inspection.tensor_records) != inspection.indexed_tensors
        or sum(record.storage_bytes for record in inspection.tensor_records)
        != inspection.indexed_storage_bytes
    ):
        raise MirageError(
            "GLM MoE-DSA Resident requires a complete warning-free tensor inventory"
        )
    result: dict[str, TensorRecord] = {}
    for record in inspection.tensor_records:
        if record.name in result:
            raise MirageError(
                f"GLM MoE-DSA Resident duplicate tensor name: {record.name}"
            )
        result[record.name] = record
    return result


def _source(records: dict[str, TensorRecord], name: str) -> TensorRecord:
    try:
        return records[name]
    except KeyError as exc:
        raise MirageError(
            f"GLM MoE-DSA Resident source tensor is missing: {name}"
        ) from exc


def _require_layer(layer: int, spec: _ConfigSpec) -> None:
    if layer >= spec.hidden_layers:
        raise MirageError(
            f"GLM MoE-DSA Resident layer exceeds config topology: {layer}"
        )


def _validate_source(
    record: TensorRecord,
    *,
    dtype: str,
    shape: tuple[int, ...],
) -> None:
    element_bytes = _SOURCE_DTYPE_BYTES.get(dtype)
    if (
        element_bytes is None
        or record.dtype != dtype
        or record.shape != shape
        or record.storage_bytes != math.prod(shape) * element_bytes
    ):
        raise MirageError(f"GLM MoE-DSA source descriptor differs: {record.name}")


def _validate_operand(
    operand: dict[str, Any],
    *,
    dtype: str,
    element_bytes: int,
    shape: list[int],
    element_strides: list[int] | None = None,
) -> None:
    strides = _contiguous_strides(shape) if element_strides is None else element_strides
    if (
        operand.get("dtype") != dtype
        or operand.get("element_bytes") != element_bytes
        or operand.get("shape") != shape
        or operand.get("element_strides") != strides
        or operand.get("bytes") != math.prod(shape) * element_bytes
    ):
        raise MirageError(f"GLM MoE-DSA Plan operand differs: {operand.get('view_id')}")


def _validate_identity(
    record: TensorRecord,
    operand: dict[str, Any],
    *,
    expected_shape: tuple[int, ...],
) -> None:
    _validate_source(record, dtype=record.dtype, shape=expected_shape)
    if (
        _SOURCE_DTYPE_TO_PLAN.get(record.dtype) != operand.get("dtype")
        or operand.get("element_bytes") != _SOURCE_DTYPE_BYTES.get(record.dtype)
        or operand.get("shape") != list(expected_shape)
        or operand.get("element_strides") != _contiguous_strides(list(expected_shape))
        or operand.get("bytes") != record.storage_bytes
    ):
        raise MirageError(f"GLM MoE-DSA identity descriptor differs: {record.name}")


def _validate_cast(
    record: TensorRecord,
    operand: dict[str, Any],
    *,
    expected_shape: tuple[int, ...],
) -> None:
    _validate_source(record, dtype="BF16", shape=expected_shape)
    try:
        _validate_operand(
            operand,
            dtype="fp32",
            element_bytes=4,
            shape=list(expected_shape),
        )
    except MirageError as exc:
        raise MirageError(
            f"GLM MoE-DSA cast descriptor differs: {record.name}"
        ) from exc


def _contiguous_strides(shape: list[int]) -> list[int]:
    result = [1] * len(shape)
    for index in range(len(shape) - 2, -1, -1):
        result[index] = result[index + 1] * shape[index + 1]
    return result


def _deepgemm_recipe(
    recipe_id: str,
    weight_view: dict[str, Any],
    scale_view: dict[str, Any],
    source_bases: tuple[str, ...],
    source_shapes: tuple[tuple[int, int], ...],
    records: dict[str, TensorRecord],
    spec: _ConfigSpec,
) -> ResidentBuildRecipe:
    if len(source_bases) != len(source_shapes):  # internal Adapter invariant
        raise MirageError(f"GLM MoE-DSA source shape closure differs: {recipe_id}")
    sources: list[TensorRecord] = []
    output_rows = 0
    input_features: int | None = None
    final_source_index = len(source_bases) - 1
    for source_index, (base, expected_weight_shape) in enumerate(
        zip(source_bases, source_shapes)
    ):
        weight = _source(records, f"{base}.weight")
        scale = _source(records, f"{base}.weight_scale_inv")
        _validate_source(weight, dtype="F8_E4M3", shape=expected_weight_shape)
        rows, columns = weight.shape
        if columns % spec.block_k or (
            rows % spec.block_n
            and (
                source_index != final_source_index or rows % _DEEPGEMM_OUTPUT_ALIGNMENT
            )
        ):
            raise MirageError(
                f"GLM MoE-DSA DeepGEMM partition shape differs: {weight.name}"
            )
        expected_scale = (
            math.ceil(rows / spec.block_n),
            math.ceil(columns / spec.block_k),
        )
        if (
            scale.dtype != "F32"
            or scale.shape != expected_scale
            or scale.storage_bytes != math.prod(expected_scale) * 4
        ):
            raise MirageError(f"GLM MoE-DSA FP8 scale differs: {scale.name}")
        if input_features is not None and input_features != columns:
            raise MirageError("GLM MoE-DSA stacked FP8 input axes differ")
        input_features = columns
        output_rows += rows
        sources.extend((weight, scale))
    assert input_features is not None
    if output_rows % _DEEPGEMM_OUTPUT_ALIGNMENT:
        raise MirageError(f"GLM MoE-DSA DeepGEMM output shape differs: {recipe_id}")
    expected_weight_shape = [output_rows, input_features]
    expected_scale_shape = [output_rows, math.ceil(input_features / 512)]
    if (
        weight_view.get("dtype") != "fp8_e4m3"
        or weight_view.get("element_bytes") != 1
        or weight_view.get("shape") != expected_weight_shape
        or weight_view.get("element_strides")
        != _contiguous_strides(expected_weight_shape)
        or weight_view.get("bytes") != output_rows * input_features
        or scale_view.get("dtype") != "int32"
        or scale_view.get("element_bytes") != 4
        or scale_view.get("shape") != expected_scale_shape
        or scale_view.get("element_strides") != [1, output_rows]
        or scale_view.get("bytes") != math.prod(expected_scale_shape) * 4
    ):
        raise MirageError(f"GLM MoE-DSA DeepGEMM Plan differs: {recipe_id}")
    return ResidentBuildRecipe(
        recipe_id=recipe_id,
        transform_id=_DEEPGEMM,
        view_ids=(str(weight_view["view_id"]), str(scale_view["view_id"])),
        sources=tuple(sources),
    )


def _source_bases(layer: int, role: str) -> tuple[str, ...] | None:
    prefix = f"model.layers.{layer}"
    mappings = {
        "qkv_a": (
            f"{prefix}.self_attn.q_a_proj",
            f"{prefix}.self_attn.kv_a_proj_with_mqa",
        ),
        "q_b": (f"{prefix}.self_attn.q_b_proj",),
        "indexer.q_b": (f"{prefix}.self_attn.indexer.wq_b",),
        "attention_output": (f"{prefix}.self_attn.o_proj",),
        "dense.gate_up": (
            f"{prefix}.mlp.gate_proj",
            f"{prefix}.mlp.up_proj",
        ),
        "dense.down": (f"{prefix}.mlp.down_proj",),
        "shared.gate_up": (
            f"{prefix}.mlp.shared_experts.gate_proj",
            f"{prefix}.mlp.shared_experts.up_proj",
        ),
        "shared.down": (f"{prefix}.mlp.shared_experts.down_proj",),
    }
    return mappings.get(role)


def _deepgemm_source_shapes(
    role: str, spec: _ConfigSpec
) -> tuple[tuple[int, int], ...] | None:
    hidden = spec.hidden_size
    if role == "qkv_a":
        return (
            (spec.q_lora_rank, hidden),
            (spec.kv_lora_rank + spec.qk_rope_head_dim, hidden),
        )
    if role == "q_b":
        return ((spec.attention_heads * spec.qk_head_dim, spec.q_lora_rank),)
    if role == "indexer.q_b":
        return ((spec.indexer_heads * spec.indexer_head_dim, spec.q_lora_rank),)
    if role == "attention_output":
        return ((hidden, spec.attention_heads * spec.value_head_dim),)
    if role == "dense.gate_up":
        return (
            (spec.dense_intermediate_size, hidden),
            (spec.dense_intermediate_size, hidden),
        )
    if role == "dense.down":
        return ((hidden, spec.dense_intermediate_size),)
    shared_intermediate = spec.shared_experts * spec.expert_intermediate_size
    if role == "shared.gate_up":
        return (
            (shared_intermediate, hidden),
            (shared_intermediate, hidden),
        )
    if role == "shared.down":
        return ((hidden, shared_intermediate),)
    return None


def _validate_layer_role(layer: int, role: str, spec: _ConfigSpec) -> None:
    if role.startswith("indexer.") and spec.indexer_types[layer] != "full":
        raise MirageError(
            f"GLM MoE-DSA layer {layer} has indexer operands in shared mode"
        )
    if role.startswith("dense.") and spec.mlp_layer_types[layer] != "dense":
        raise MirageError(
            f"GLM MoE-DSA layer {layer} has dense operands in sparse mode"
        )
    if role.startswith(("router.", "shared.")) and (
        spec.mlp_layer_types[layer] != "sparse"
    ):
        raise MirageError(
            f"GLM MoE-DSA layer {layer} has sparse operands in dense mode"
        )


def _identity_shape(layer: int, role: str, spec: _ConfigSpec) -> tuple[int, ...]:
    del layer
    shapes = {
        "input_norm.gamma": (spec.hidden_size,),
        "q_a_norm.gamma": (spec.q_lora_rank,),
        "kv_a_norm.gamma": (spec.kv_lora_rank,),
        "post_attention_norm.gamma": (spec.hidden_size,),
        "router.weight": (spec.routed_experts, spec.hidden_size),
        "router.correction_bias": (spec.routed_experts,),
    }
    try:
        return shapes[role]
    except KeyError as exc:  # pragma: no cover - caller obtains names from same table
        raise MirageError(f"GLM MoE-DSA identity role is unsupported: {role}") from exc


def _identity_source_name(layer: int, role: str) -> str | None:
    prefix = f"model.layers.{layer}"
    mappings = {
        "input_norm.gamma": f"{prefix}.input_layernorm.weight",
        "q_a_norm.gamma": f"{prefix}.self_attn.q_a_layernorm.weight",
        "kv_a_norm.gamma": f"{prefix}.self_attn.kv_a_layernorm.weight",
        "post_attention_norm.gamma": f"{prefix}.post_attention_layernorm.weight",
        "router.weight": f"{prefix}.mlp.gate.weight",
        "router.correction_bias": f"{prefix}.mlp.gate.e_score_correction_bias",
    }
    return mappings.get(role)


def _expected_resident_sources(
    plan: dict[str, Any],
    operands: tuple[dict[str, Any], ...],
    inspection: ModelInspection,
    spec: _ConfigSpec,
) -> set[TensorRecord]:
    """Close a diagnostic prefix against the unmodified full inventory."""
    layer_count = spec.hidden_layers
    variant = plan.get("identity", {}).get("graph_variant", "")
    if isinstance(variant, str) and variant.startswith(
        "base-text-greedy-no-mtp-prefix-"
    ):
        match = re.fullmatch(
            r"base-text-greedy-no-mtp-prefix-([1-9][0-9]*)-v1", variant
        )
        if match is None or len(match[1]) > len(str(spec.hidden_layers)):
            raise MirageError("GLM MoE-DSA Resident prefix scope is invalid")
        layer_count = int(match[1])
        if layer_count >= spec.hidden_layers:
            raise MirageError("GLM MoE-DSA Resident prefix must exclude later layers")
        view_ids = {str(operand.get("view_id")) for operand in operands}
        layers = {
            match["layer"]
            for view_id in view_ids
            if (match := _LAYER_VIEW.fullmatch(view_id)) is not None
        }
        if (
            layers != {str(layer) for layer in range(layer_count)}
            or not {
                "resident.embedding.weight",
                "resident.final_norm.gamma",
                "resident.lm_head.weight",
            }
            <= view_ids
        ):
            raise MirageError("GLM MoE-DSA Resident prefix operand scope differs")

    expected = set()
    for record in inspection.tensor_records:
        if record.category in _AUXILIARY_CATEGORIES:
            continue
        match = re.fullmatch(r"model\.layers\.(0|[1-9][0-9]*)\..+", record.name)
        if (
            match is not None
            and len(match[1]) <= len(str(spec.hidden_layers))
            and layer_count <= int(match[1]) < spec.hidden_layers
        ):
            continue
        expected.add(record)
    return expected


def _derive_recipes(
    plan: dict[str, Any],
    inspection: ModelInspection,
    spec: _ConfigSpec,
) -> tuple[ResidentBuildRecipe, ...]:
    records = _records_by_name(inspection)
    operands = _plan_operands(plan)
    expected_sources = _expected_resident_sources(plan, operands, inspection, spec)
    recipes: list[ResidentBuildRecipe] = []
    used_sources: set[TensorRecord] = set()
    index = 0
    while index < len(operands):
        operand = operands[index]
        view_id = str(operand.get("view_id"))
        if view_id == "resident.embedding.weight":
            record = _source(records, "model.embed_tokens.weight")
            _validate_identity(
                record,
                operand,
                expected_shape=(spec.vocab_size, spec.hidden_size),
            )
            recipe = ResidentBuildRecipe(view_id, _IDENTITY, (view_id,), (record,))
        elif view_id == _ROPE_VIEW:
            semantics = derive_execution_semantics(spec.text_config)
            require_native_execution_semantics(semantics)
            shape = operand.get("shape")
            if not isinstance(shape, list) or len(shape) != 2:
                raise MirageError("GLM MoE-DSA RoPE operand shape differs")
            positions = _positive(shape[0], "RoPE positions")
            if positions > _positive(
                spec.text_config.get("max_position_embeddings"), "RoPE maximum"
            ):
                raise MirageError("GLM MoE-DSA RoPE positions exceed config")
            _validate_operand(
                operand,
                dtype="bf16",
                element_bytes=2,
                shape=[positions, int(semantics["rotary_dim"])],
            )
            recipe = ResidentBuildRecipe(view_id, _ROPE, (view_id,), ())
        elif view_id == "resident.final_norm.gamma":
            record = _source(records, "model.norm.weight")
            _validate_identity(record, operand, expected_shape=(spec.hidden_size,))
            recipe = ResidentBuildRecipe(view_id, _IDENTITY, (view_id,), (record,))
        elif view_id == "resident.lm_head.weight":
            record = _source(records, "lm_head.weight")
            _validate_identity(
                record,
                operand,
                expected_shape=(spec.vocab_size, spec.hidden_size),
            )
            recipe = ResidentBuildRecipe(view_id, _IDENTITY, (view_id,), (record,))
        else:
            match = _LAYER_VIEW.fullmatch(view_id)
            if match is None:
                raise MirageError(
                    f"GLM MoE-DSA Resident Plan view is unsupported: {view_id}"
                )
            layer = int(match.group("layer"))
            role = match.group("role")
            _require_layer(layer, spec)
            _validate_layer_role(layer, role, spec)
            source_name = _identity_source_name(layer, role)
            if source_name is not None:
                record = _source(records, source_name)
                _validate_identity(
                    record,
                    operand,
                    expected_shape=_identity_shape(layer, role, spec),
                )
                recipe = ResidentBuildRecipe(view_id, _IDENTITY, (view_id,), (record,))
            elif role in {"indexer.k_norm.weight", "indexer.k_norm.bias"}:
                record = _source(records, f"model.layers.{layer}.self_attn.{role}")
                _validate_cast(
                    record,
                    operand,
                    expected_shape=(spec.indexer_head_dim,),
                )
                recipe = ResidentBuildRecipe(
                    view_id, _BF16_TO_FP32, (view_id,), (record,)
                )
            elif role == "indexer.wk_weights":
                base = f"model.layers.{layer}.self_attn.indexer"
                wk = _source(records, f"{base}.wk.weight")
                wk_scale = _source(records, f"{base}.wk.weight_scale_inv")
                projection = _source(records, f"{base}.weights_proj.weight")
                wk_shape = (spec.indexer_head_dim, spec.hidden_size)
                if wk_shape[0] % spec.block_n or wk_shape[1] % spec.block_k:
                    raise MirageError(
                        f"GLM MoE-DSA indexer wk block shape differs: {view_id}"
                    )
                scale_shape = (
                    spec.indexer_head_dim // spec.block_n,
                    spec.hidden_size // spec.block_k,
                )
                projection_shape = (spec.indexer_heads, spec.hidden_size)
                _validate_source(wk, dtype="F8_E4M3", shape=wk_shape)
                _validate_source(wk_scale, dtype="F32", shape=scale_shape)
                _validate_source(projection, dtype="BF16", shape=projection_shape)
                if (
                    operand.get("dtype") != "bf16"
                    or operand.get("element_bytes") != 2
                    or operand.get("shape")
                    != [
                        spec.indexer_head_dim + spec.indexer_heads,
                        spec.hidden_size,
                    ]
                    or operand.get("element_strides") != [spec.hidden_size, 1]
                    or operand.get("bytes")
                    != (
                        (spec.indexer_head_dim + spec.indexer_heads)
                        * spec.hidden_size
                        * 2
                    )
                ):
                    raise MirageError(
                        f"GLM MoE-DSA indexer descriptor differs: {view_id}"
                    )
                recipe = ResidentBuildRecipe(
                    view_id,
                    _INDEXER_WK,
                    (view_id,),
                    (wk, wk_scale, projection),
                )
            elif role in {"w_uk_t", "w_uv"}:
                base = f"model.layers.{layer}.self_attn.kv_b_proj"
                weight = _source(records, f"{base}.weight")
                scale = _source(records, f"{base}.weight_scale_inv")
                weight_shape = (
                    spec.attention_heads
                    * (spec.qk_nope_head_dim + spec.value_head_dim),
                    spec.kv_lora_rank,
                )
                if weight_shape[0] % spec.block_n or weight_shape[1] % spec.block_k:
                    raise MirageError(f"GLM MoE-DSA MLA block shape differs: {view_id}")
                scale_shape = (
                    weight_shape[0] // spec.block_n,
                    weight_shape[1] // spec.block_k,
                )
                output_shape = (
                    [
                        spec.attention_heads,
                        spec.qk_nope_head_dim,
                        spec.kv_lora_rank,
                    ]
                    if role == "w_uk_t"
                    else [
                        spec.attention_heads,
                        spec.kv_lora_rank,
                        spec.value_head_dim,
                    ]
                )
                _validate_source(weight, dtype="F8_E4M3", shape=weight_shape)
                _validate_source(scale, dtype="F32", shape=scale_shape)
                if (
                    operand.get("dtype") != "bf16"
                    or operand.get("element_bytes") != 2
                    or operand.get("shape") != output_shape
                    or operand.get("element_strides")
                    != _contiguous_strides(output_shape)
                    or operand.get("bytes") != math.prod(output_shape) * 2
                ):
                    raise MirageError(f"GLM MoE-DSA MLA descriptor differs: {view_id}")
                recipe = ResidentBuildRecipe(
                    view_id, _MLA_FACTORS, (view_id,), (weight, scale)
                )
            elif role.endswith(".weight"):
                transform_role = role[: -len(".weight")]
                source_bases = _source_bases(layer, transform_role)
                source_shapes = _deepgemm_source_shapes(transform_role, spec)
                if (
                    source_bases is None
                    or source_shapes is None
                    or index + 1 >= len(operands)
                ):
                    raise MirageError(
                        f"GLM MoE-DSA Resident weight is unsupported: {view_id}"
                    )
                scale_view = operands[index + 1]
                expected_scale_id = view_id[: -len(".weight")] + ".inverse_scale"
                if scale_view.get("view_id") != expected_scale_id:
                    raise MirageError(
                        f"GLM MoE-DSA Resident weight/scale Plan order differs: "
                        f"{view_id}"
                    )
                recipe = _deepgemm_recipe(
                    view_id[: -len(".weight")],
                    operand,
                    scale_view,
                    source_bases,
                    source_shapes,
                    records,
                    spec,
                )
                index += 1
            else:
                raise MirageError(
                    f"GLM MoE-DSA Resident Plan view is unsupported: {view_id}"
                )
        recipes.append(recipe)
        used_sources.update(recipe.sources)
        index += 1

    if used_sources != expected_sources:
        missing = sorted(record.name for record in expected_sources - used_sources)
        unexpected = sorted(record.name for record in used_sources - expected_sources)
        raise MirageError(
            "GLM MoE-DSA Resident source inventory closure differs: "
            f"missing={missing[:3]} unexpected={unexpected[:3]}"
        )
    return tuple(recipes)


def _bf16_to_fp32_bits(payload: bytes) -> bytes:
    if len(payload) % 2:
        raise MirageError("GLM MoE-DSA BF16 payload has an odd byte count")
    result = bytearray(len(payload) * 2)
    result[2::4] = payload[0::2]
    result[3::4] = payload[1::2]
    return bytes(result)


def _float32_to_bf16_words(values: object):
    """Convert a finite NumPy float32 array with BF16 round-to-nearest-even."""

    np = _numpy()
    array = np.asarray(values, dtype=np.float32)
    if not bool(np.isfinite(array).all()):
        raise MirageError("GLM MoE-DSA Resident dequantization is non-finite")
    bits = array.view(np.uint32)
    bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    rounded = bits + bias
    return (rounded >> np.uint32(16)).astype("<u2", copy=False)


def _float32_to_bf16_bytes(values: object) -> bytes:
    return _float32_to_bf16_words(values).tobytes(order="C")


def _dequantize_indexer_wk_to_bf16(
    weight: bytes,
    weight_shape: tuple[int, int],
    scale: bytes,
    scale_shape: tuple[int, int],
) -> bytes:
    """Match vLLM ``scaled_dequantize(..., out_dtype=bfloat16)``."""

    np = _numpy()
    rows, columns = weight_shape
    scale_rows, scale_columns = scale_shape
    if (
        rows <= 0
        or columns <= 0
        or rows % 128
        or columns % 128
        or scale_shape != (rows // 128, columns // 128)
        or len(weight) != rows * columns
        or len(scale) != scale_rows * scale_columns * 4
    ):
        raise MirageError("GLM MoE-DSA indexer wk source layout differs")
    raw = np.frombuffer(weight, dtype=np.uint8).reshape(rows, columns)
    magnitude_codes = raw & 0x7F
    if bool((magnitude_codes == 0x7F).any()):
        raise MirageError("GLM MoE-DSA indexer wk contains an E4M3FN NaN code")
    scale_grid = np.frombuffer(scale, dtype="<f4").reshape(scale_rows, scale_columns)
    if not bool(np.isfinite(scale_grid).all()) or bool((scale_grid <= 0).any()):
        raise MirageError("GLM MoE-DSA indexer wk scales must be finite and positive")
    table = _decode_table(np)
    decoded = table[magnitude_codes]
    decoded = np.where((raw & 0x80) != 0, -decoded, decoded).astype(np.float32)
    blocks = decoded.reshape(scale_rows, 128, scale_columns, 128)
    dequantized = (blocks * scale_grid[:, None, :, None]).astype(np.float32)
    return _float32_to_bf16_bytes(dequantized.reshape(rows, columns))


def _materialize_mla_factor(
    weight: bytes,
    weight_shape: tuple[int, int],
    scale: bytes,
    scale_shape: tuple[int, int],
    *,
    attention_heads: int,
    qk_nope_head_dim: int,
    value_head_dim: int,
    kv_lora_rank: int,
    role: str,
) -> bytes:
    """Materialize the pinned vLLM MLA logical factor into contiguous storage.

    The pinned GB10 path finalizes ``kv_b_proj`` into DeepGEMM E4M3/UE8M0
    first. Its identity-GEMM dequantization therefore observes those finalized
    values, not the original checkpoint scales. The resulting BF16 matrix is
    split per head as ``[QK-noPE | V]`` and each requested factor is then copied
    into the contiguous layout frozen by the Mirage Plan.
    """

    np = _numpy()
    dimensions = (
        attention_heads,
        qk_nope_head_dim,
        value_head_dim,
        kv_lora_rank,
    )
    if any(
        isinstance(item, bool) or not isinstance(item, int) or item <= 0
        for item in dimensions
    ):
        raise MirageError("GLM MoE-DSA MLA dimensions must be positive integers")
    head_width = qk_nope_head_dim + value_head_dim
    expected_weight_shape = (attention_heads * head_width, kv_lora_rank)
    if weight_shape != expected_weight_shape:
        raise MirageError("GLM MoE-DSA MLA reshape does not close its source")
    finalized = requantize_fp8_block_weight(
        weight,
        weight_shape,
        scale,
        scale_shape,
    )
    raw = np.frombuffer(finalized.weight, dtype=np.uint8).reshape(weight_shape)
    magnitude_codes = raw & 0x7F
    if bool((magnitude_codes == 0x7F).any()):  # defensive after requantization
        raise MirageError("GLM MoE-DSA MLA finalized weight contains E4M3FN NaN")
    decoded = _decode_table(np)[magnitude_codes]
    decoded = np.where((raw & 0x80) != 0, -decoded, decoded).astype(np.float32)
    # The pinned fallback obtains these values through an identity GEMM. Under
    # round-to-nearest, the +0 accumulator canonicalizes a selected -0 weight
    # to +0 (`+0 + -0`). Preserve signs for nonzero/subnormal values only.
    decoded[magnitude_codes == 0] = np.float32(0.0)
    scale_rows, scale_columns = finalized.scale_grid_shape
    exponents = np.frombuffer(finalized.scale_grid_exponents, dtype=np.uint8).reshape(
        scale_rows, scale_columns
    )
    if bool((exponents == 0).any()) or bool((exponents == 255).any()):
        raise MirageError("GLM MoE-DSA MLA finalized UE8M0 scale is invalid")
    scale_grid = (exponents.astype(np.uint32) << np.uint32(23)).view(np.float32)
    blocks = decoded.reshape(scale_rows, 128, scale_columns, 128)
    dequantized = (blocks * scale_grid[:, None, :, None]).astype(np.float32)
    bf16 = _float32_to_bf16_words(dequantized.reshape(weight_shape))
    by_head = bf16.reshape(attention_heads, head_width, kv_lora_rank)
    if role == "w_uk_t":
        output = by_head[:, :qk_nope_head_dim, :]
    elif role == "w_uv":
        output = by_head[:, qk_nope_head_dim:, :].transpose(0, 2, 1)
    else:  # internal recipe invariant
        raise MirageError(f"GLM MoE-DSA MLA factor role is unsupported: {role}")
    return output.copy(order="C").tobytes(order="C")


def _requantize_resident_fp8_weight(
    weight: bytes,
    weight_shape: tuple[int, int],
    scale: bytes,
    scale_shape: tuple[int, int],
) -> DeepGemmFp8Operand:
    """Match vLLM's zero-padded final output block, then crop to logical N."""

    rows, columns = weight_shape
    aligned_rows = math.ceil(rows / 128) * 128
    if aligned_rows == rows:
        return requantize_fp8_block_weight(weight, weight_shape, scale, scale_shape)
    padded = requantize_fp8_block_weight(
        weight + bytes((aligned_rows - rows) * columns),
        (aligned_rows, columns),
        scale,
        scale_shape,
    )
    packed_columns = padded.scale_shape[1]
    padded_column_bytes = aligned_rows * 4
    logical_column_bytes = rows * 4
    logical_scale = b"".join(
        padded.scale[
            column * padded_column_bytes : column * padded_column_bytes
            + logical_column_bytes
        ]
        for column in range(packed_columns)
    )
    return DeepGemmFp8Operand(
        weight=padded.weight[: rows * columns],
        weight_shape=weight_shape,
        scale=logical_scale,
        scale_shape=(rows, packed_columns),
        scale_strides=(1, rows),
        scale_grid_exponents=padded.scale_grid_exponents,
        scale_grid_shape=padded.scale_grid_shape,
    )


class _GlmMoeDsaResidentRecipeCompiler:
    def __init__(
        self, operands: tuple[dict[str, Any], ...], rope_payload: bytes | None = None
    ) -> None:
        self._operands = {str(item["view_id"]): item for item in operands}
        self._rope_payload = rope_payload

    def __call__(
        self,
        recipe: ResidentBuildRecipe,
        sources: tuple[SourceTensorPayload, ...],
    ) -> tuple[CompiledResidentView, ...]:
        if recipe.transform_id == _ROPE:
            if (
                recipe.view_ids != (_ROPE_VIEW,)
                or sources
                or recipe.sources
                or self._rope_payload is None
            ):
                raise MirageError("GLM MoE-DSA RoPE recipe lacks authenticated bytes")
            return (CompiledResidentView(_ROPE_VIEW, self._rope_payload),)
        if recipe.transform_id == _IDENTITY:
            if len(recipe.view_ids) != 1 or len(sources) != 1:
                raise MirageError("GLM MoE-DSA identity recipe differs")
            return (CompiledResidentView(recipe.view_ids[0], sources[0].payload),)
        if recipe.transform_id == _BF16_TO_FP32:
            if len(recipe.view_ids) != 1 or len(sources) != 1:
                raise MirageError("GLM MoE-DSA cast recipe differs")
            return (
                CompiledResidentView(
                    recipe.view_ids[0], _bf16_to_fp32_bits(sources[0].payload)
                ),
            )
        if recipe.transform_id == _INDEXER_WK:
            if len(recipe.view_ids) != 1 or len(sources) != 3:
                raise MirageError("GLM MoE-DSA indexer wk recipe differs")
            wk_record, scale_record, projection_record = recipe.sources
            payload = (
                _dequantize_indexer_wk_to_bf16(
                    sources[0].payload,
                    (wk_record.shape[0], wk_record.shape[1]),
                    sources[1].payload,
                    (scale_record.shape[0], scale_record.shape[1]),
                )
                + sources[2].payload
            )
            operand = self._operands[recipe.view_ids[0]]
            if (
                len(projection_record.shape) != 2
                or wk_record.shape[1] != projection_record.shape[1]
                or len(payload) != operand["bytes"]
            ):
                raise MirageError("GLM MoE-DSA indexer wk output differs")
            return (CompiledResidentView(recipe.view_ids[0], payload),)
        if recipe.transform_id == _MLA_FACTORS:
            if len(recipe.view_ids) != 1 or len(sources) != 2:
                raise MirageError("GLM MoE-DSA MLA factor recipe differs")
            view_id = recipe.view_ids[0]
            match = _LAYER_VIEW.fullmatch(view_id)
            operand = self._operands.get(view_id)
            weight_record, scale_record = recipe.sources
            if match is None or operand is None or len(weight_record.shape) != 2:
                raise MirageError("GLM MoE-DSA MLA factor recipe is incomplete")
            role = match.group("role")
            shape = tuple(operand["shape"])
            if role == "w_uk_t" and len(shape) == 3:
                heads, qk_nope, kv_rank = shape
                if weight_record.shape[0] % heads:
                    raise MirageError("GLM MoE-DSA MLA head reshape differs")
                value = weight_record.shape[0] // heads - qk_nope
            elif role == "w_uv" and len(shape) == 3:
                heads, kv_rank, value = shape
                if weight_record.shape[0] % heads:
                    raise MirageError("GLM MoE-DSA MLA head reshape differs")
                qk_nope = weight_record.shape[0] // heads - value
            else:
                raise MirageError("GLM MoE-DSA MLA factor role/shape differs")
            payload = _materialize_mla_factor(
                sources[0].payload,
                (weight_record.shape[0], weight_record.shape[1]),
                sources[1].payload,
                (scale_record.shape[0], scale_record.shape[1]),
                attention_heads=heads,
                qk_nope_head_dim=qk_nope,
                value_head_dim=value,
                kv_lora_rank=kv_rank,
                role=role,
            )
            if len(payload) != operand["bytes"]:
                raise MirageError("GLM MoE-DSA MLA factor output differs")
            return (CompiledResidentView(view_id, payload),)
        if recipe.transform_id != _DEEPGEMM:
            raise MirageError(
                f"GLM MoE-DSA Resident transform is unsupported: {recipe.transform_id}"
            )
        if len(recipe.view_ids) != 2 or len(sources) % 2:
            raise MirageError("GLM MoE-DSA DeepGEMM recipe differs")
        compiled = []
        for index in range(0, len(sources), 2):
            weight_record = recipe.sources[index]
            scale_record = recipe.sources[index + 1]
            rows, columns = weight_record.shape
            final_partition = index + 2 == len(sources)
            if columns % 128 or (
                rows % 128
                and (not final_partition or rows % _DEEPGEMM_OUTPUT_ALIGNMENT)
            ):
                raise MirageError(
                    "GLM MoE-DSA DeepGEMM source shape is not a supported "
                    f"128x128/final-64 block layout: {weight_record.name}"
                )
            compiled.append(
                _requantize_resident_fp8_weight(
                    sources[index].payload,
                    (rows, columns),
                    sources[index + 1].payload,
                    scale_record.shape,
                )
            )
        weight_payload = b"".join(item.weight for item in compiled)
        scale_payload, scale_shape, scale_strides = combine_deepgemm_scales(
            tuple(compiled)
        )
        weight_view = self._operands[recipe.view_ids[0]]
        scale_view = self._operands[recipe.view_ids[1]]
        if (
            list(compiled[0].weight_shape[1:]) != list(weight_view["shape"])[1:]
            or len(weight_payload) != weight_view["bytes"]
            or list(scale_shape) != scale_view["shape"]
            or list(scale_strides) != scale_view["element_strides"]
            or len(scale_payload) != scale_view["bytes"]
        ):
            raise MirageError(
                f"GLM MoE-DSA DeepGEMM output differs: {recipe.recipe_id}"
            )
        return (
            CompiledResidentView(recipe.view_ids[0], weight_payload),
            CompiledResidentView(recipe.view_ids[1], scale_payload),
        )


def _read_rope_artifact(path: Path, maximum: int) -> bytes:
    """Bounded immutable artifact read; the parent is operator-controlled."""
    try:
        with os.fdopen(
            os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
        ) as stream:
            info = os.fstat(stream.fileno())
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or not 0 < info.st_size <= maximum
            ):
                raise MirageError(
                    "GLM MoE-DSA RoPE artifact is not a bounded regular file"
                )
            payload = stream.read(maximum + 1)
            after = os.fstat(stream.fileno())
            if len(payload) != info.st_size or any(
                getattr(after, field) != getattr(info, field)
                for field in (
                    "st_dev",
                    "st_ino",
                    "st_size",
                    "st_mtime_ns",
                    "st_ctime_ns",
                )
            ):
                raise MirageError("GLM MoE-DSA RoPE artifact changed during read")
            return payload
    except OSError as exc:
        raise MirageError(f"GLM MoE-DSA RoPE artifact cannot be read: {exc}") from exc


def _load_rope_operand(
    root: Path,
    digest: str,
    inspection: ModelInspection,
    spec: _ConfigSpec,
    operand: dict[str, Any],
) -> tuple[bytes, dict[str, object]]:
    """Ingest externally approved final bytes, not run or trust an online generator.

    The external raw-receipt digest authenticates the producer's full provenance;
    this consumer checks its target/config/physical contract. Native capture and
    independent numeric verification remain offline experiment gates.
    """
    root = root.expanduser().absolute()
    if ".." in root.parts or any(path.is_symlink() for path in (root, *root.parents)):
        raise MirageError("GLM MoE-DSA RoPE path is unsafe")
    if not root.is_dir() or {path.name for path in root.iterdir()} != {
        "receipt.json",
        "cos_sin_cache.bf16.bin",
    }:
        raise MirageError("GLM MoE-DSA RoPE directory is incomplete or has extra files")
    raw = _read_rope_artifact(root / "receipt.json", 128 * 1024)
    if hashlib.sha256(raw).hexdigest() != _digest(digest, "RoPE receipt hash"):
        raise MirageError("GLM MoE-DSA RoPE receipt hash differs")
    try:
        receipt = json.loads(raw, object_pairs_hook=_reject_duplicate_fields)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MirageError("GLM MoE-DSA RoPE receipt is invalid JSON") from exc
    _canonical_bytes(receipt)  # Also reject nonfinite JSON anywhere in provenance.
    if not isinstance(receipt, dict) or set(receipt) != {
        "schema_version",
        "kind",
        "profile",
        "target",
        "generation",
        "reference",
        "environment",
        "tensor",
    }:
        raise MirageError("GLM MoE-DSA RoPE receipt fields differ")

    def same(value: object, expected: object) -> None:
        if _canonical_bytes(value) != _canonical_bytes(expected):
            raise MirageError("GLM MoE-DSA RoPE target/config/operand contract differs")

    same(receipt["schema_version"], 1)
    same(receipt["kind"], "glm-moe-dsa-rope-table")
    same(receipt["profile"], "glm53-sm121-bf16-default-rope-v1")
    same(
        receipt["target"],
        {
            "model_id": inspection.model_id,
            "revision": inspection.revision,
            "config_sha256": spec.config_sha256,
        },
    )
    generation = receipt["generation"]
    semantics = derive_execution_semantics(spec.text_config)
    require_native_execution_semantics(semantics)
    maximum = _positive(spec.text_config.get("max_position_embeddings"), "RoPE maximum")
    positions, width = operand["shape"]
    expected_generation = {
        "native_callable": "vllm.model_executor.layers.rotary_embedding.get_rope",
        "head_size": spec.qk_rope_head_dim,
        "rotary_dim": semantics["rotary_dim"],
        "max_position": maximum,
        "rope_parameters": spec.text_config["rope_parameters"],
        "main_is_neox_style": not semantics["attention_rope_interleaved"],
        "indexer_is_neox_style": not semantics["indexer_rope_interleaved"],
        "default_dtype": "bfloat16",
        "default_device": "cuda:0",
        "compute_dtype": "float32",
        "prefix_start": 0,
        "prefix_positions": positions,
        "source_table_shape": [maximum, width],
        "source_table_element_strides": [width, 1],
    }
    if not isinstance(generation, dict):
        raise MirageError("GLM MoE-DSA RoPE generation is missing")
    same({key: generation.get(key) for key in expected_generation}, expected_generation)
    _digest(generation.get("source_table_sha256"), "RoPE source table")
    reference = receipt["reference"]
    if (
        not isinstance(reference, dict)
        or not isinstance(reference.get("source_sha256"), dict)
        or not reference["source_sha256"]
    ):
        raise MirageError("GLM MoE-DSA RoPE source provenance is missing")
    if (
        not isinstance(reference.get("vllm_revision"), str)
        or re.fullmatch(r"[0-9a-f]{40}", reference["vllm_revision"]) is None
    ):
        raise MirageError("GLM MoE-DSA RoPE source revision is invalid")
    for value in (
        *reference["source_sha256"].values(),
        reference.get("capture_tool_sha256"),
        reference.get("file_io_source_sha256"),
    ):
        _digest(value, "RoPE producer source")
    payload = _read_rope_artifact(root / "cos_sin_cache.bf16.bin", operand["bytes"])
    tensor = {key: value for key, value in operand.items() if key != "element_bytes"}
    tensor.update(
        file="cos_sin_cache.bf16.bin", sha256=hashlib.sha256(payload).hexdigest()
    )
    same(receipt["tensor"], tensor)
    if len(payload) != operand["bytes"]:
        raise MirageError("GLM MoE-DSA RoPE payload extent differs")
    return payload, {"receipt_sha256": digest, "receipt": receipt}


def compile_glm_moe_dsa_fp8_resident_package(
    inspection: ModelInspection,
    plan_path: Path,
    source_root: Path,
    output_dir: Path,
    *,
    alignment: int = 4096,
    checkpoint_recipes: int = 8,
    rope_table_dir: Path | None = None,
    rope_table_sha256: str | None = None,
) -> dict[str, object]:
    """Compile a detected official-family FP8 Resident Package.

    Fused QKV, DSA indexer WK merge, and MLA factor recipes follow pinned native
    transformations. Each bounded transform still requires its official byte
    Oracle before the complete Resident Build claim can advance.
    """

    spec = _load_config(source_root)
    _payload, plan = _read_plan_for_adapter(plan_path)
    identity = plan.get("identity")
    if (
        not isinstance(identity, dict)
        or identity.get("model_id") != inspection.model_id
        or identity.get("revision") != inspection.revision
        or identity.get("source_layout_sha256") != inspection.layout_sha256
        or identity.get("checkpoint_storage_dtype") != "fp8"
        or identity.get("target_sm") != "sm_121"
        or inspection.architectures != ("GlmMoeDsaForCausalLM",)
        or inspection.model_type != "glm_moe_dsa"
        or inspection.quant_method != "fp8"
        or inspection.hidden_layers != spec.hidden_layers
        or inspection.routed_experts != spec.routed_experts
        or inspection.experts_per_token != spec.experts_per_token
    ):
        raise MirageError("GLM MoE-DSA Resident target/config/inspection differs")
    recipes = _derive_recipes(plan, inspection, spec)
    rope_operand = next(
        (item for item in _plan_operands(plan) if item["view_id"] == _ROPE_VIEW), None
    )
    rope_payload = None
    rope_provenance = None
    if rope_operand is not None:
        if rope_table_dir is None or rope_table_sha256 is None:
            raise MirageError(
                "GLM MoE-DSA RoPE requires a table and external receipt hash"
            )
        rope_payload, rope_provenance = _load_rope_operand(
            rope_table_dir, rope_table_sha256, inspection, spec, rope_operand
        )
    elif rope_table_dir is not None or rope_table_sha256 is not None:
        raise MirageError("GLM MoE-DSA RoPE artifact is not consumed by this Plan")
    contract = ResidentBuildContract(
        compiler_id=_COMPILER_ID,
        config_sha256=spec.config_sha256,
        transform_contract={
            "source_weight_format": "e4m3fn",
            "source_scale_dtype": "fp32",
            "source_weight_block_size": [spec.block_n, spec.block_k],
            "final_weight_format": "e4m3fn",
            "final_scale_format": "ue8m0",
            "final_scale_storage_dtype": "int32",
            "final_scale_layout": "deepgemm-mn-major-packed-ue8m0-v1",
            "partial_output_policy": ("final-partition-zero-pad-to-block-n-then-crop"),
            "final_output_alignment": _DEEPGEMM_OUTPUT_ALIGNMENT,
            "indexer_wk_dequant_dtype": "fp32",
            "indexer_wk_output_dtype": "bf16-rne",
            "indexer_wk_stack_order": ["wk", "weights_proj"],
            "mla_source_finalize": "deepgemm-e4m3-ue8m0-v1",
            "mla_dequant_dtype": "fp32",
            "mla_output_dtype": "bf16-rne",
            "mla_head_partition_order": ["qk_nope", "value"],
            "mla_output_layouts": {
                "w_uk_t": "contiguous-[head,qk_nope,kv_lora]",
                "w_uv": "contiguous-[head,kv_lora,value]",
            },
            "supported_transforms": [
                _IDENTITY,
                _BF16_TO_FP32,
                _DEEPGEMM,
                _INDEXER_WK,
                _MLA_FACTORS,
                *([_ROPE] if rope_operand is not None else []),
            ],
            "fail_closed_transforms": [],
            **(
                {"derived_rope": rope_provenance} if rope_provenance is not None else {}
            ),
        },
        alignment=alignment,
    )
    return compile_resident_package(
        plan_path,
        inspection,
        source_root,
        output_dir,
        contract=contract,
        recipes=recipes,
        compile_recipe=_GlmMoeDsaResidentRecipeCompiler(
            _plan_operands(plan), rope_payload
        ),
        checkpoint_recipes=checkpoint_recipes,
    )


def _read_plan_for_adapter(path: Path) -> tuple[bytes, dict[str, Any]]:
    try:
        payload = path.expanduser().resolve().read_bytes()
        plan = json.loads(payload, object_pairs_hook=_reject_duplicate_fields)
    except FileNotFoundError as exc:
        raise MirageError(f"GLM MoE-DSA Resident Plan is missing: {path}") from exc
    except json.JSONDecodeError as exc:
        raise MirageError(f"invalid GLM MoE-DSA Resident Plan: {exc.msg}") from exc
    if not isinstance(plan, dict):
        raise MirageError("GLM MoE-DSA Resident Plan must be an object")
    return payload, plan
