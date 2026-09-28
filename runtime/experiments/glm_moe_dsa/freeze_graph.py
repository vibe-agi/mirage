"""Freeze the official GLM MoE-DSA base-text execution graph.

This is model-Adapter research code, not part of the generic Mirage Runtime.
It turns an immutable config, a Mirage inspection report, and pinned upstream
source trees into a compact, path-free graph receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from mirage.adapters.glm_moe_dsa_semantics import derive_execution_semantics
from mirage.errors import MirageError

SCHEMA_VERSION = 1
ARCHITECTURE = "GlmMoeDsaForCausalLM"
MODEL_TYPE = "glm_moe_dsa"

TRANSFORMERS_FILES = (
    "src/transformers/models/glm_moe_dsa/__init__.py",
    "src/transformers/models/glm_moe_dsa/configuration_glm_moe_dsa.py",
    "src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py",
)
VLLM_FILES = (
    "csrc/libtorch_stable/layernorm_kernels.cu",
    "vllm/envs.py",
    "vllm/model_executor/kernels/linear/scaled_mm/BlockScaledMMLinearKernel.py",
    "vllm/model_executor/kernels/linear/scaled_mm/deep_gemm.py",
    "vllm/model_executor/layers/activation.py",
    "vllm/model_executor/layers/attention/mla_attention.py",
    "vllm/model_executor/layers/attention/sparse_mla_attention.py",
    "vllm/model_executor/layers/fused_moe/deep_gemm_utils.py",
    "vllm/model_executor/layers/fused_moe/fused_moe.py",
    "vllm/model_executor/layers/fused_moe/layer.py",
    "vllm/model_executor/layers/fused_moe/modular_kernel.py",
    "vllm/model_executor/layers/fused_moe/oracle/fp8.py",
    "vllm/model_executor/layers/fused_moe/routed_experts.py",
    "vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py",
    "vllm/model_executor/layers/fused_moe/router/gate_linear.py",
    "vllm/model_executor/layers/fused_moe/router/grouped_topk_router.py",
    "vllm/model_executor/layers/layernorm.py",
    "vllm/model_executor/layers/linear.py",
    "vllm/model_executor/layers/logits_processor.py",
    "vllm/model_executor/layers/quantization/fp8.py",
    "vllm/model_executor/layers/quantization/input_quant_fp8.py",
    "vllm/model_executor/layers/quantization/utils/fp8_utils.py",
    "vllm/model_executor/layers/rotary_embedding/__init__.py",
    "vllm/model_executor/layers/rotary_embedding/base.py",
    "vllm/model_executor/layers/sparse_attn_indexer.py",
    "vllm/model_executor/layers/vocab_parallel_embedding.py",
    "vllm/model_executor/models/deepseek_v2.py",
    "vllm/model_executor/models/registry.py",
    "vllm/models/common/ops/fused_allreduce_rms_norm.py",
    "vllm/models/deepseek_v32/__init__.py",
    "vllm/models/deepseek_v32/attention.py",
    "vllm/models/deepseek_v32/common/kernels.py",
    "vllm/models/deepseek_v32/nvidia/model.py",
    "vllm/v1/attention/backends/mla/flashinfer_mla_sparse.py",
    "vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py",
    "vllm/v1/worker/workspace.py",
    "vllm/utils/deep_gemm.py",
    "vllm/utils/flashinfer.py",
)


class GraphFreezeError(RuntimeError):
    """Raised when source/config evidence cannot establish one exact graph."""


def _load_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise GraphFreezeError(f"cannot load {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise GraphFreezeError(f"{label} must be a JSON object")
    return value


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise GraphFreezeError(f"{label} must be a positive integer")
    return value


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GraphFreezeError(f"{label} must be numeric")
    return float(value)


def _string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise GraphFreezeError(f"{label} must be a non-empty string")
    return value


def _string_array(
    value: object, label: str, *, length: int | None = None
) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item for item in value
    ):
        raise GraphFreezeError(f"{label} must be a string array")
    if length is not None and len(value) != length:
        raise GraphFreezeError(f"{label} length differs from num_hidden_layers")
    return tuple(value)


def _category_bytes(inspection: dict[str, Any], category: str) -> int:
    raw = inspection.get("categories")
    if not isinstance(raw, list):
        raise GraphFreezeError("inspection categories must be an array")
    matches = [
        item
        for item in raw
        if isinstance(item, dict) and item.get("category") == category
    ]
    if len(matches) != 1:
        raise GraphFreezeError(f"inspection must contain one {category} category")
    return _positive_int(matches[0].get("storage_bytes"), f"{category} bytes")


def _source_receipt(
    root: Path,
    *,
    repository: str,
    revision: str,
    files: tuple[str, ...],
) -> dict[str, object]:
    root = root.expanduser().resolve()
    records: list[dict[str, object]] = []
    for relative in files:
        logical = PurePosixPath(relative)
        if logical.is_absolute() or ".." in logical.parts:
            raise GraphFreezeError(f"unsafe source path: {relative}")
        path = root.joinpath(*logical.parts)
        try:
            payload = path.read_bytes()
        except OSError as exc:
            raise GraphFreezeError(
                f"cannot read source file {relative}: {exc}"
            ) from exc
        records.append(
            {
                "path": relative,
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    return {
        "repository": repository,
        "revision": revision,
        "files": records,
    }


def _validate_target(
    config: dict[str, Any], inspection: dict[str, Any]
) -> dict[str, object]:
    architectures = _string_array(config.get("architectures"), "architectures")
    if ARCHITECTURE not in architectures or config.get("model_type") != MODEL_TYPE:
        raise GraphFreezeError("config is not an official GLM MoE-DSA architecture")
    model_id = _string(inspection.get("model_id"), "inspection model_id")
    revision = _string(inspection.get("revision"), "inspection revision")
    if inspection.get("architectures") != list(architectures):
        raise GraphFreezeError("config and inspection architectures differ")
    if inspection.get("model_type") != MODEL_TYPE:
        raise GraphFreezeError("config and inspection model_type differ")
    return {
        "model_id": model_id,
        "revision": revision,
        "source": f"hf://{model_id}@{revision}",
        "canonical_config_sha256": hashlib.sha256(
            json.dumps(config, separators=(",", ":"), sort_keys=True).encode()
        ).hexdigest(),
        "layout_sha256": _string(
            inspection.get("layout_sha256"), "inspection layout_sha256"
        ),
        "router_content_sha256": _string(
            inspection.get("router_content_sha256"),
            "inspection router_content_sha256",
        ),
    }


def build_graph_inventory(
    config: dict[str, Any],
    inspection: dict[str, Any],
    *,
    transformers_source: dict[str, object],
    vllm_source: dict[str, object],
) -> dict[str, object]:
    """Build a strict, path-free graph inventory from frozen evidence."""
    target = _validate_target(config, inspection)
    hidden_layers = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
    hidden_size = _positive_int(config.get("hidden_size"), "hidden_size")
    dense_intermediate = _positive_int(
        config.get("intermediate_size"), "intermediate_size"
    )
    expert_intermediate = _positive_int(
        config.get("moe_intermediate_size"), "moe_intermediate_size"
    )
    routed_experts = _positive_int(config.get("n_routed_experts"), "n_routed_experts")
    top_k = _positive_int(config.get("num_experts_per_tok"), "num_experts_per_tok")
    if top_k > routed_experts:
        raise GraphFreezeError("num_experts_per_tok exceeds routed Expert domain")
    shared_experts = _positive_int(config.get("n_shared_experts"), "n_shared_experts")
    indexer_types = _string_array(
        config.get("indexer_types"), "indexer_types", length=hidden_layers
    )
    mlp_types = _string_array(
        config.get("mlp_layer_types"), "mlp_layer_types", length=hidden_layers
    )
    if set(indexer_types) - {"full", "shared"}:
        raise GraphFreezeError("indexer_types contains an unsupported mode")
    if set(mlp_types) - {"dense", "sparse"}:
        raise GraphFreezeError("mlp_layer_types contains an unsupported mode")
    if indexer_types[0] != "full":
        raise GraphFreezeError("the first layer cannot share absent DSA indices")

    full_indexers = tuple(
        index for index, mode in enumerate(indexer_types) if mode == "full"
    )
    sparse_layers = tuple(
        index for index, mode in enumerate(mlp_types) if mode == "sparse"
    )
    dense_layers = tuple(
        index for index, mode in enumerate(mlp_types) if mode == "dense"
    )
    expected_blocks = len(sparse_layers) * routed_experts
    topology = inspection.get("topology")
    expert_layout = inspection.get("expert_layout")
    if not isinstance(topology, dict) or not isinstance(expert_layout, dict):
        raise GraphFreezeError("inspection topology/expert_layout must be objects")
    expected_topology = {
        "hidden_layers": hidden_layers,
        "routed_experts": routed_experts,
        "experts_per_token": top_k,
    }
    if any(topology.get(key) != value for key, value in expected_topology.items()):
        raise GraphFreezeError("config and inspection topology differ")
    if expert_layout.get("experts") != expected_blocks:
        raise GraphFreezeError("inspection Expert count differs from sparse graph")
    if expert_layout.get("layers") != len(sparse_layers):
        raise GraphFreezeError("inspection routed-layer count differs from graph")

    qk_nope = _positive_int(config.get("qk_nope_head_dim"), "qk_nope_head_dim")
    qk_rope = _positive_int(config.get("qk_rope_head_dim"), "qk_rope_head_dim")
    qk_head = _positive_int(config.get("qk_head_dim"), "qk_head_dim")
    if qk_nope + qk_rope != qk_head:
        raise GraphFreezeError("QK head dimensions do not reconcile")
    index_head = _positive_int(config.get("index_head_dim"), "index_head_dim")
    index_topk = _positive_int(config.get("index_topk"), "index_topk")
    attention_heads = _positive_int(
        config.get("num_attention_heads"), "num_attention_heads"
    )
    index_heads = _positive_int(config.get("index_n_heads"), "index_n_heads")
    kv_lora_rank = _positive_int(config.get("kv_lora_rank"), "kv_lora_rank")
    q_lora_rank = _positive_int(config.get("q_lora_rank"), "q_lora_rank")
    max_positions = _positive_int(
        config.get("max_position_embeddings"), "max_position_embeddings"
    )
    vocab_size = _positive_int(config.get("vocab_size"), "vocab_size")
    if config.get("hidden_act") != "silu":
        raise GraphFreezeError("only the observed SiLU execution graph is frozen")
    if (
        config.get("scoring_func") != "sigmoid"
        or config.get("topk_method") != "noaux_tc"
    ):
        raise GraphFreezeError("Router semantics differ from sigmoid/noaux_tc")
    if not isinstance(config.get("norm_topk_prob"), bool):
        raise GraphFreezeError("norm_topk_prob must be boolean")
    if config.get("rope_interleave") is not True:
        raise GraphFreezeError("base attention requires interleaved RoPE")
    if config.get("indexer_rope_interleave") is not True:
        raise GraphFreezeError("DSA indexer requires interleaved RoPE")

    layer_records = [
        {
            "layer_id": layer_id,
            "attention": "dsa-mla",
            "indexer": indexer_types[layer_id],
            "ffn": mlp_types[layer_id],
            "router": mlp_types[layer_id] == "sparse",
            "expert_domain": (
                {"first": 0, "last": routed_experts - 1, "top_k": top_k}
                if mlp_types[layer_id] == "sparse"
                else None
            ),
        }
        for layer_id in range(hidden_layers)
    ]
    routed_bytes = _category_bytes(inspection, "routed_expert")
    router_bytes = _category_bytes(inspection, "router")
    shared_bytes = _category_bytes(inspection, "shared_expert")
    other_bytes = _category_bytes(inspection, "other")
    auxiliary_bytes = sum(
        _category_bytes(inspection, category)
        for category in ("auxiliary_router", "auxiliary_expert", "auxiliary")
    )

    # Correctness-first session layout: compressed MLA latent + RoPE in BF16,
    # plus an unquantized BF16 key history only on layers owning an indexer.
    mla_cache_bytes_per_position = hidden_layers * (kv_lora_rank + qk_rope) * 2
    indexer_cache_bytes_per_position = len(full_indexers) * index_head * 2
    session_bytes_per_position = (
        mla_cache_bytes_per_position + indexer_cache_bytes_per_position
    )
    try:
        execution_semantics = derive_execution_semantics(config)
    except MirageError as exc:
        raise GraphFreezeError(str(exc)) from exc
    return {
        "schema_version": SCHEMA_VERSION,
        "graph_variant": "base-text-greedy-no-mtp-v1",
        "acceptance_authority": "official-target",
        "target": target,
        "execution_semantics": execution_semantics,
        "topology": {
            "hidden_layers": hidden_layers,
            "hidden_size": hidden_size,
            "dense_layers": list(dense_layers),
            "routed_layers": list(sparse_layers),
            "routed_experts_per_layer": routed_experts,
            "selected_experts_per_token": top_k,
            "shared_experts_per_routed_layer": shared_experts,
            "main_expert_blocks": expected_blocks,
            "full_indexer_layers": list(full_indexers),
            "shared_indexer_layers": [
                index for index, mode in enumerate(indexer_types) if mode == "shared"
            ],
        },
        "dimensions": {
            "vocab_size": vocab_size,
            "dense_intermediate_size": dense_intermediate,
            "expert_intermediate_size": expert_intermediate,
            "attention_heads": attention_heads,
            "q_lora_rank": q_lora_rank,
            "kv_lora_rank": kv_lora_rank,
            "qk_nope_head_dim": qk_nope,
            "qk_rope_head_dim": qk_rope,
            "qk_head_dim": qk_head,
            "value_head_dim": _positive_int(config.get("v_head_dim"), "v_head_dim"),
            "indexer_heads": index_heads,
            "indexer_head_dim": index_head,
            "indexer_top_k": index_topk,
            "maximum_positions": max_positions,
        },
        "router": {
            "scoring_dtype": _string(
                config.get("moe_router_dtype"), "moe_router_dtype"
            ),
            "scoring_function": "sigmoid",
            "selection_method": "noaux_tc",
            "correction_bias_affects_selection_only": True,
            "normalize_selected_weights": config["norm_topk_prob"],
            "routed_scaling_factor": _number(
                config.get("routed_scaling_factor"), "routed_scaling_factor"
            ),
            "groups": _positive_int(config.get("n_group"), "n_group"),
            "selected_groups": _positive_int(config.get("topk_group"), "topk_group"),
        },
        "layers": layer_records,
        "forward_order": [
            "token-embedding",
            "decoder-layers-0-through-N-minus-1",
            "final-rmsnorm",
            "untied-lm-head",
            "greedy-argmax",
        ],
        "decoder_order": [
            "input-rmsnorm",
            "dsa-mla-attention-and-cache-update",
            "attention-residual-add",
            "post-attention-rmsnorm",
            "dense-swiglu-or-exact-router-routed-plus-shared-swiglu",
            "ffn-residual-add",
        ],
        "checkpoint_bytes": {
            "resident_main": router_bytes + shared_bytes + other_bytes,
            "router_main": router_bytes,
            "shared_expert_main": shared_bytes,
            "other_resident_main": other_bytes,
            "routed_expert_main": routed_bytes,
            "excluded_auxiliary_mtp": auxiliary_bytes,
            "routed_bytes_per_expert": routed_bytes // expected_blocks,
        },
        "session_state_formula": {
            "correctness_first_dtype": "BF16",
            "mla_cache_bytes_per_position": mla_cache_bytes_per_position,
            "indexer_cache_bytes_per_position": indexer_cache_bytes_per_position,
            "total_bytes_per_position": session_bytes_per_position,
            "bytes_at_128_positions": session_bytes_per_position * 128,
            "bytes_at_maximum_positions": session_bytes_per_position * max_positions,
            "allocation_policy": "formula-only-at-maximum; initial acceptance-is-128",
        },
        "excluded_branches": [
            {
                "name": "mtp",
                "checkpoint_layer": hidden_layers,
                "reason": "num_nextn_predict_layers is excluded from base greedy generation",
                "checkpoint_bytes": auxiliary_bytes,
            }
        ],
        "reference_sources": {
            "transformers": transformers_source,
            "vllm": vllm_source,
        },
    }


def derive_prefix_graph(
    full_graph_payload: bytes, expected_sha256: str, *, layer_count: int
) -> dict[str, object]:
    """Derive a diagnostic contiguous prefix; never alter source config or Plan."""
    if (
        type(full_graph_payload) is not bytes
        or type(expected_sha256) is not str
        or hashlib.sha256(full_graph_payload).hexdigest() != expected_sha256
    ):
        raise GraphFreezeError("source graph payload SHA256 differs")

    def unique_fields(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise GraphFreezeError("source graph contains duplicate JSON keys")
        return result

    try:
        graph = json.loads(full_graph_payload, object_pairs_hook=unique_fields)
        # Also reject overflowed JSON floats (1e999), not just NaN/Infinity.
        json.dumps(graph, allow_nan=False)
    except (ValueError, UnicodeDecodeError) as exc:
        raise GraphFreezeError(f"invalid source graph JSON: {exc}") from exc
    if (
        not isinstance(graph, dict)
        or type(graph.get("schema_version")) is not int
        or graph.get("schema_version") != SCHEMA_VERSION
        or graph.get("graph_variant") != "base-text-greedy-no-mtp-v1"
        or graph.get("acceptance_authority") != "official-target"
        or "scope" in graph
    ):
        raise GraphFreezeError(
            "prefix source must be an authoritative complete base graph"
        )
    for field in (
        "target",
        "dimensions",
        "execution_semantics",
        "router",
        "reference_sources",
    ):
        if not isinstance(graph.get(field), dict) or not graph[field]:
            raise GraphFreezeError(f"source graph {field} is missing or malformed")
    if graph.get("forward_order") != [
        "token-embedding",
        "decoder-layers-0-through-N-minus-1",
        "final-rmsnorm",
        "untied-lm-head",
        "greedy-argmax",
    ] or graph.get("decoder_order") != [
        "input-rmsnorm",
        "dsa-mla-attention-and-cache-update",
        "attention-residual-add",
        "post-attention-rmsnorm",
        "dense-swiglu-or-exact-router-routed-plus-shared-swiglu",
        "ffn-residual-add",
    ]:
        raise GraphFreezeError("source graph forward/decoder order is unsupported")
    topology, layers = graph.get("topology"), graph.get("layers")
    if not isinstance(topology, dict) or not isinstance(layers, list):
        raise GraphFreezeError("source graph topology/layers are malformed")
    source_count = _positive_int(topology.get("hidden_layers"), "source hidden_layers")
    _positive_int(layer_count, "prefix layer_count")
    if layer_count >= source_count or len(layers) != source_count:
        raise GraphFreezeError("prefix must be shorter than the complete source layers")
    scalars = {
        field: _positive_int(topology.get(field), field)
        for field in (
            "hidden_size",
            "routed_experts_per_layer",
            "selected_experts_per_token",
            "shared_experts_per_routed_layer",
        )
    }
    if scalars["selected_experts_per_token"] > scalars["routed_experts_per_layer"]:
        raise GraphFreezeError("source graph top-k exceeds the Expert domain")
    has_full_indexer = False
    for layer_id, row in enumerate(layers):
        if (
            not isinstance(row, dict)
            or type(row.get("layer_id")) is not int
            or row["layer_id"] != layer_id
            or row.get("attention") != "dsa-mla"
            or row.get("indexer") not in ("full", "shared")
            or row.get("ffn") not in ("dense", "sparse")
        ):
            raise GraphFreezeError(
                f"source graph layer {layer_id} is discontinuous or unsupported"
            )
        if row["indexer"] == "full":
            has_full_indexer = True
        elif not has_full_indexer:
            raise GraphFreezeError("shared indexer has no preceding full producer")
        sparse = row["ffn"] == "sparse"
        expected_domain = (
            {
                "first": 0,
                "last": scalars["routed_experts_per_layer"] - 1,
                "top_k": scalars["selected_experts_per_token"],
            }
            if sparse
            else None
        )
        if (
            row.get("router") is not sparse
            or "expert_domain" not in row
            or json.dumps(row["expert_domain"], sort_keys=True)
            != json.dumps(expected_domain, sort_keys=True)
        ):
            raise GraphFreezeError(
                f"source graph layer {layer_id} has an inconsistent Expert domain"
            )

    def topology_for(rows):
        return {
            **scalars,
            "hidden_layers": len(rows),
            "dense_layers": [row["layer_id"] for row in rows if row["ffn"] == "dense"],
            "routed_layers": [
                row["layer_id"] for row in rows if row["ffn"] == "sparse"
            ],
            "main_expert_blocks": sum(row["ffn"] == "sparse" for row in rows)
            * scalars["routed_experts_per_layer"],
            "full_indexer_layers": [
                row["layer_id"] for row in rows if row["indexer"] == "full"
            ],
            "shared_indexer_layers": [
                row["layer_id"] for row in rows if row["indexer"] == "shared"
            ],
        }

    # JSON equality keeps integer IDs/counts distinct from booleans and floats.
    # Unknown topology fields cannot silently retain full-model statistics.
    if json.dumps(topology, sort_keys=True) != json.dumps(
        topology_for(layers), sort_keys=True
    ):
        raise GraphFreezeError(
            "source graph topology differs from complete layer records"
        )

    return {
        **{
            key: value
            for key, value in graph.items()
            if key not in {"checkpoint_bytes", "session_state_formula"}
        },
        "graph_variant": f"base-text-greedy-no-mtp-prefix-{layer_count}-v1",
        "acceptance_authority": "official-target-prefix-diagnostic",
        "scope": {
            "kind": "contiguous-prefix-diagnostic",
            "source_graph_sha256": expected_sha256,
            "source_graph_variant": graph["graph_variant"],
            "source_hidden_layers": source_count,
            "executed_layer_count": layer_count,
            "full_model": False,
            "official_full_model_logits": False,
        },
        "layers": layers[:layer_count],
        "topology": topology_for(layers[:layer_count]),
    }


def _write_json_atomic(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--inspection", type=Path, required=True)
    parser.add_argument("--transformers-root", type=Path, required=True)
    parser.add_argument("--transformers-revision", required=True)
    parser.add_argument("--vllm-root", type=Path, required=True)
    parser.add_argument("--vllm-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inventory = build_graph_inventory(
        _load_object(args.config, "config"),
        _load_object(args.inspection, "inspection"),
        transformers_source=_source_receipt(
            args.transformers_root,
            repository="huggingface/transformers",
            revision=args.transformers_revision,
            files=TRANSFORMERS_FILES,
        ),
        vllm_source=_source_receipt(
            args.vllm_root,
            repository="vllm-project/vllm",
            revision=args.vllm_revision,
            files=VLLM_FILES,
        ),
    )
    _write_json_atomic(args.output, inventory)
    print(
        f"layers={inventory['topology']['hidden_layers']} "
        f"experts={inventory['topology']['main_expert_blocks']} "
        f"output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
