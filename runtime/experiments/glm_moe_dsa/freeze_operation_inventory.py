"""Freeze the official GLM MoE-DSA operation-family inventory.

This model-Adapter tool joins the frozen graph, the installed-image binding,
the native source/workspace probe, and one completed layer-streamed reference.
It describes reference semantics; it does not claim that Mirage CUDA Plugins
already implement the declared Kernel IDs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

REQUIRED_SOURCE_OPERATIONS = (
    "attention",
    "attention_load_transform",
    "decoder_layer",
    "dense_and_shared_swiglu",
    "embedding",
    "fp8_linear",
    "fp8_linear_deep_gemm",
    "fp8_moe",
    "fused_norm_rope_cache_write",
    "fused_query_rope_quant",
    "fused_residual_allreduce_rms_norm",
    "indexer_wk_load_transform",
    "logits_head",
    "moe",
    "moe_workspace_allocation",
    "moe_workspace_shape",
    "rms_norm",
    "routed_experts",
    "routed_experts_deep_gemm",
    "router_gate",
    "router_grouped_topk",
    "shared_workspace_allocator",
    "sparse_indexer",
    "sparse_mla",
)


class OperationInventoryError(RuntimeError):
    """Raised when evidence cannot close one exact operation inventory."""


def _load_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise OperationInventoryError(f"cannot load {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise OperationInventoryError(f"{label} must be an object")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise OperationInventoryError(f"{label} must be a positive integer")
    return value


def _operand(
    role: str,
    dtype: str,
    shape: list[int | str],
    layout: str,
) -> dict[str, object]:
    return {"role": role, "dtype": dtype, "shape": shape, "layout": layout}


def _workspace(
    owner: str,
    explicit_bytes: int,
    lifetime: str,
    note: str = "",
) -> dict[str, object]:
    return {
        "owner": owner,
        "explicit_bytes": explicit_bytes,
        "lifetime": lifetime,
        "note": note,
    }


def _operation(
    kernel_id: str,
    logical_nodes: int,
    invocations_per_token: int,
    ordered_steps: list[str],
    storage_operands: list[dict[str, object]],
    input_contract: str,
    output_contract: str,
    accumulation: str,
    state_mutation: str,
    workspace: dict[str, object],
    source_operations: list[str],
) -> dict[str, object]:
    return {
        "kernel_id": kernel_id,
        "logical_nodes": logical_nodes,
        "invocations_per_single_token": invocations_per_token,
        "ordered_steps": ordered_steps,
        "storage_operands": storage_operands,
        "input": input_contract,
        "output": output_contract,
        "accumulation": accumulation,
        "state_mutation": state_mutation,
        "reference_workspace": workspace,
        "source_operations": source_operations,
        "mirage_plugin_status": "declared-not-implemented",
    }


def _validate_evidence(
    graph: dict[str, Any],
    binding: dict[str, Any],
    probe: dict[str, Any],
    reference: dict[str, Any],
    graph_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any], set[str]]:
    target = graph.get("target")
    topology = graph.get("topology")
    dimensions = graph.get("dimensions")
    if not all(isinstance(item, dict) for item in (target, topology, dimensions)):
        raise OperationInventoryError("graph target/topology/dimensions are missing")
    assert isinstance(target, dict)
    assert isinstance(topology, dict)
    assert isinstance(dimensions, dict)
    if binding.get("status") != "pass" or binding.get("graph_sha256") != graph_sha256:
        raise OperationInventoryError("reference-image binding does not match graph")
    bound = binding.get("python_source")
    if not isinstance(bound, dict) or bound.get("all_closed") is not True:
        raise OperationInventoryError("reference-image sources are not closed")
    if probe.get("status") != "pass":
        raise OperationInventoryError("native reference probe is not passing")
    probe_identity = probe.get("identity")
    if not isinstance(probe_identity, dict):
        raise OperationInventoryError("native probe identity is missing")
    for field in ("model_id", "revision"):
        if probe_identity.get(field) != target.get(field):
            raise OperationInventoryError(f"native probe {field} differs from graph")
    if probe_identity.get("graph_sha256") != graph_sha256:
        raise OperationInventoryError("native probe graph hash differs")

    if reference.get("status") != "pass":
        raise OperationInventoryError("complete reference is not passing")
    identity = reference.get("identity")
    layers = reference.get("layers")
    final = reference.get("final")
    if not isinstance(identity, dict) or not isinstance(layers, list):
        raise OperationInventoryError("complete reference identity/layers are missing")
    if not isinstance(final, dict):
        raise OperationInventoryError("complete reference final output is missing")
    hidden_layers = _positive_int(topology.get("hidden_layers"), "hidden_layers")
    if reference.get("next_layer") != hidden_layers or len(layers) != hidden_layers:
        raise OperationInventoryError("complete reference did not execute every layer")
    observed_ids = [row.get("layer_id") for row in layers if isinstance(row, dict)]
    if observed_ids != list(range(hidden_layers)):
        raise OperationInventoryError("complete reference layer sequence is not contiguous")
    for field in ("model_id", "revision"):
        if identity.get(field) != target.get(field):
            raise OperationInventoryError(f"complete reference {field} differs")
    routes = [
        row["execution"]["route"]
        for row in layers
        if isinstance(row, dict)
        and isinstance(row.get("execution"), dict)
        and row["execution"].get("route") is not None
    ]
    routed_layers = topology.get("routed_layers")
    if not isinstance(routed_layers, list) or len(routes) != len(routed_layers):
        raise OperationInventoryError("complete reference Router coverage differs")
    top_k = _positive_int(topology.get("selected_experts_per_token"), "top_k")
    for route in routes:
        if route.get("shape") != [1, top_k] or route.get("finite") is not True:
            raise OperationInventoryError("complete reference contains an invalid route")
    logits = final.get("logits")
    hidden = final.get("normalized_hidden")
    if not isinstance(logits, dict) or not isinstance(hidden, dict):
        raise OperationInventoryError("complete reference final tensors are missing")
    if logits.get("finite") is not True or hidden.get("finite") is not True:
        raise OperationInventoryError("complete reference final tensors are non-finite")

    sources = probe.get("sources")
    if not isinstance(sources, list):
        raise OperationInventoryError("native probe sources are missing")
    source_operations = {
        row.get("operation") for row in sources if isinstance(row, dict)
    }
    if None in source_operations or len(source_operations) != len(sources):
        raise OperationInventoryError("native source operations are invalid or duplicate")
    return topology, dimensions, source_operations  # type: ignore[return-value]


def _cache_record_widths(reference: dict[str, Any]) -> tuple[int, int, int]:
    layers = reference.get("layers")
    if not isinstance(layers, list) or not layers or not isinstance(layers[0], dict):
        raise OperationInventoryError("reference has no first-layer cache evidence")
    execution = layers[0].get("execution")
    attention = execution.get("attention") if isinstance(execution, dict) else None
    layouts = attention.get("cache_layouts") if isinstance(attention, dict) else None
    if not isinstance(layouts, dict):
        raise OperationInventoryError("reference first layer has no cache layouts")
    records = [row for row in layouts.values() if isinstance(row, dict)]
    main = [row for row in records if row.get("cache_dtype_str") == "fp8_ds_mla"]
    index = [row for row in records if row.get("backend") == "DEEPSEEK_V32_INDEXER"]
    if len(main) != 1 or len(index) != 1:
        raise OperationInventoryError("reference cache layout classes are ambiguous")
    main_shape = main[0].get("shape")
    index_shape = index[0].get("shape")
    block_size = main[0].get("storage_block_size")
    if (
        not isinstance(main_shape, list)
        or not isinstance(index_shape, list)
        or len(main_shape) != 3
        or len(index_shape) != 3
        or main_shape[:2] != index_shape[:2]
    ):
        raise OperationInventoryError("reference cache shapes are invalid")
    return (
        _positive_int(main_shape[-1], "MLA cache record width"),
        _positive_int(index_shape[-1], "index cache record width"),
        _positive_int(block_size, "cache storage block size"),
    )


def build_inventory(
    graph: dict[str, Any],
    binding: dict[str, Any],
    probe: dict[str, Any],
    reference: dict[str, Any],
    *,
    graph_sha256: str,
    binding_sha256: str,
    probe_sha256: str,
    reference_sha256: str,
) -> dict[str, object]:
    topology, dimensions, available_sources = _validate_evidence(
        graph, binding, probe, reference, graph_sha256
    )
    hidden = _positive_int(topology["hidden_size"], "hidden_size")
    layers = _positive_int(topology["hidden_layers"], "hidden_layers")
    routed_layers = len(topology["routed_layers"])
    full_indexers = len(topology["full_indexer_layers"])
    experts = _positive_int(
        topology["routed_experts_per_layer"], "routed_experts"
    )
    top_k = _positive_int(topology["selected_experts_per_token"], "top_k")
    blocks = _positive_int(topology["main_expert_blocks"], "expert_blocks")
    vocab = _positive_int(dimensions["vocab_size"], "vocab_size")
    dense_intermediate = _positive_int(
        dimensions["dense_intermediate_size"], "dense_intermediate"
    )
    expert_intermediate = _positive_int(
        dimensions["expert_intermediate_size"], "expert_intermediate"
    )
    heads = _positive_int(dimensions["attention_heads"], "attention_heads")
    q_rank = _positive_int(dimensions["q_lora_rank"], "q_lora_rank")
    kv_rank = _positive_int(dimensions["kv_lora_rank"], "kv_lora_rank")
    qk_nope = _positive_int(dimensions["qk_nope_head_dim"], "qk_nope")
    qk_rope = _positive_int(dimensions["qk_rope_head_dim"], "qk_rope")
    qk_head = _positive_int(dimensions["qk_head_dim"], "qk_head")
    value_head = _positive_int(dimensions["value_head_dim"], "value_head")
    index_heads = _positive_int(dimensions["indexer_heads"], "indexer_heads")
    index_dim = _positive_int(dimensions["indexer_head_dim"], "indexer_dim")
    index_top_k = _positive_int(dimensions["indexer_top_k"], "index_top_k")
    main_cache_width, index_cache_width, cache_block_size = _cache_record_widths(
        reference
    )
    workspace = probe["explicit_workspace_facts"]
    if not isinstance(workspace, dict):
        raise OperationInventoryError("native probe workspace facts are missing")
    flashinfer_bytes = _positive_int(
        workspace["flashinfer_sparse_mla"]["bytes"], "FlashInfer workspace"
    )
    indexer_bytes = _positive_int(
        workspace["sparse_indexer_radix_topk"]["bytes"], "indexer workspace"
    )
    moe_bytes = _positive_int(
        workspace["deep_gemm_moe_one_token_top8"][
            "simultaneous_shared_request_bytes"
        ],
        "MoE workspace",
    )
    bf16_gemm = (
        "F32 Tensor Core accumulation under the bound Torch/CUDA math policy; "
        "BF16 reduced-precision intermediate reductions are enabled"
    )
    fp8_gemm = (
        "dynamic per-token group-128 FP8 activation; DeepGEMM block-FP8 with "
        "F32 accumulation and BF16 output"
    )
    none = _workspace("none", 0, "none")
    activation_only = _workspace(
        "activation-output", 0, "per invocation", "no explicit opaque workspace"
    )

    operations = [
        _operation(
            "glm_moe_dsa.embedding.v1",
            1,
            1,
            ["gather token rows"],
            [_operand("weight", "BF16", [vocab, hidden], "row-major")],
            "I64 token_ids[T]",
            f"BF16 hidden[T,{hidden}]",
            "none",
            "none",
            none,
            ["embedding"],
        ),
        _operation(
            "glm_moe_dsa.initialize_residual_rmsnorm.v1",
            1,
            1,
            ["overwrite residual with current embedding", "RMSNorm without residual add"],
            [_operand("gamma", "BF16", [hidden], "contiguous")],
            f"BF16 embedding[T,{hidden}]",
            f"BF16 normalized/residual[T,{hidden}]",
            "F32 norm reduction",
            "overwrites residual on every token, independent of position",
            activation_only,
            ["rms_norm", "decoder_layer"],
        ),
        _operation(
            "glm_moe_dsa.input_residual_rmsnorm.v1",
            layers - 1,
            layers - 1,
            ["optional TP all-reduce", "residual add", "RMSNorm"],
            [_operand("gamma", "BF16", [hidden], "contiguous")],
            f"BF16 hidden/residual[T,{hidden}]",
            f"BF16 normalized/residual[T,{hidden}]",
            "F32 norm reduction",
            "updates residual carry",
            activation_only,
            ["rms_norm", "fused_residual_allreduce_rms_norm", "decoder_layer"],
        ),
        _operation(
            "glm_moe_dsa.fp8_qkv_a.v1",
            layers,
            layers,
            ["quantize activation", "fused q_a + kv_a projection", "split outputs"],
            [
                _operand(
                    "weight",
                    "FP8_E4M3",
                    [q_rank + kv_rank + qk_rope, hidden],
                    "DeepGEMM NT row-major",
                ),
                _operand(
                    "inverse_scale",
                    "E8M0_PACKED_I32",
                    [q_rank + kv_rank + qk_rope, hidden // 512],
                    "four group-128 scale bytes per int32",
                ),
            ],
            f"BF16 hidden[T,{hidden}]",
            f"BF16 q_c[T,{q_rank}], kv_c[T,{kv_rank}], k_pe[T,{qk_rope}]",
            fp8_gemm,
            "none",
            activation_only,
            ["attention", "fp8_linear", "fp8_linear_deep_gemm"],
        ),
        _operation(
            "glm_moe_dsa.full_indexer_kw.v1",
            full_indexers,
            full_indexers,
            ["BF16 merged wk + weights projection", "split k and weights"],
            [
                _operand(
                    "wk_weights",
                    "BF16",
                    [index_dim + index_heads, hidden],
                    "merged row-major",
                )
            ],
            f"BF16 hidden[T,{hidden}]",
            f"BF16 index_k[T,{index_dim}], weights[T,{index_heads}]",
            bf16_gemm,
            "none",
            activation_only,
            ["attention", "indexer_wk_load_transform"],
        ),
        _operation(
            "glm_moe_dsa.fused_norm_rope_cache.v1",
            layers,
            layers,
            ["RMSNorm q_c/kv_c", "optional full-indexer K LayerNorm in F32",
             "interleaved RoPE without intermediate K BF16 rounding",
             "pack and append KV/index key"],
            [
                _operand("q_gamma", "BF16", [q_rank], "contiguous"),
                _operand("kv_gamma", "BF16", [kv_rank], "contiguous"),
                _operand("k_norm_weight", "F32", [index_dim], "full-indexer only"),
                _operand("k_norm_bias", "F32", [index_dim], "full-indexer only"),
            ],
            "BF16 q_c/kv_c/k_pe plus positions and optional full-indexer k",
            "BF16 q_c plus packed cache records",
            "F32 RMSNorm/RoPE; MLA FP8 uses ordinary F32 per-128 amax scales; "
            "indexer FP8 uses F32-stored power-of-two scales",
            f"appends U8 MLA[{main_cache_width}] per layer/position and "
            f"U8 index-key[{index_cache_width}] on {full_indexers} owner layers; "
            f"reference storage tile is {cache_block_size} positions",
            activation_only,
            ["fused_norm_rope_cache_write"],
        ),
        _operation(
            "glm_moe_dsa.fp8_q_b.v1",
            layers,
            layers,
            ["quantize activation", "Q B projection", "reshape heads"],
            [
                _operand("weight", "FP8_E4M3", [heads * qk_head, q_rank], "DeepGEMM NT"),
                _operand(
                    "inverse_scale",
                    "E8M0_PACKED_I32",
                    [heads * qk_head, q_rank // 512],
                    "four group-128 scale bytes per int32",
                ),
            ],
            f"BF16 q_c[T,{q_rank}]",
            f"BF16 q[T,{heads},{qk_head}]",
            fp8_gemm,
            "none",
            activation_only,
            ["attention", "fp8_linear", "fp8_linear_deep_gemm"],
        ),
        _operation(
            "glm_moe_dsa.q_latent_bmm.v1",
            layers,
            layers,
            ["batched Q-noPE by W_UK_T"],
            [_operand("W_UK_T", "BF16", [heads, qk_nope, kv_rank], "head-major")],
            f"BF16 q_nope[{heads},T,{qk_nope}]",
            f"BF16 q_latent[T,{heads},{kv_rank}]",
            bf16_gemm,
            "none",
            activation_only,
            ["attention", "attention_load_transform"],
        ),
        _operation(
            "glm_moe_dsa.fp8_indexer_q_b.v1",
            full_indexers,
            full_indexers,
            ["quantize activation", "indexer Q B projection", "reshape heads"],
            [
                _operand("weight", "FP8_E4M3", [index_heads * index_dim, q_rank], "DeepGEMM NT"),
                _operand(
                    "inverse_scale",
                    "E8M0_PACKED_I32",
                    [index_heads * index_dim, q_rank // 512],
                    "four group-128 scale bytes per int32",
                ),
            ],
            f"BF16 q_c[T,{q_rank}]",
            f"BF16 index_q[T,{index_heads},{index_dim}]",
            fp8_gemm,
            "none",
            activation_only,
            ["attention", "fp8_linear", "fp8_linear_deep_gemm"],
        ),
        _operation(
            "glm_moe_dsa.fused_query_rope_quant.v1",
            layers,
            layers,
            ["interleaved query RoPE", "index query FP8 quant", "assemble MLA query"],
            [],
            "BF16 q_pe/q_latent plus optional index_q/weights",
            f"BF16 MLA query[T,{heads},{kv_rank + qk_rope}] and optional "
            f"FP8 index_q[T,{index_heads},{index_dim}]",
            "F32 RoPE and quantization scale computation",
            "none",
            activation_only,
            ["fused_query_rope_quant"],
        ),
        _operation(
            "glm_moe_dsa.sparse_indexer_topk.v1",
            full_indexers,
            full_indexers,
            ["paged MQA logits", "persistent exact Top-K", "write shared indices"],
            [],
            "FP8 index query, U8 key cache, BF16/F32 score weights",
            f"I32 selected_positions[T,{index_top_k}]",
            "F32 score accumulation and deterministic Top-K under bound implementation",
            "updates the shared index buffer consumed by this and shared-indexer layers",
            _workspace(
                "vLLM WorkspaceManager",
                indexer_bytes,
                "per active ubatch",
                "radix/persistent Top-K workspace; logits are a regular output transient",
            ),
            ["sparse_indexer", "shared_workspace_allocator"],
        ),
        _operation(
            "glm_moe_dsa.sparse_mla_attention.v1",
            layers,
            layers,
            ["map logical positions", "sparse MLA decode", "online softmax"],
            [],
            f"BF16 query[T,{heads},{kv_rank + qk_rope}], U8 packed MLA cache, I32 Top-K",
            f"BF16 latent_attention[T,{heads},{kv_rank}]",
            "F32 QK, online-softmax, and value accumulation",
            "reads but does not mutate cache",
            _workspace(
                "FlashInfer process-global buffer",
                flashinfer_bytes,
                "process-global lazy singleton",
            ),
            ["sparse_mla"],
        ),
        _operation(
            "glm_moe_dsa.value_latent_bmm.v1",
            layers,
            layers,
            ["batched latent attention by W_UV"],
            [_operand("W_UV", "BF16", [heads, kv_rank, value_head], "head-major")],
            f"BF16 latent_attention[{heads},T,{kv_rank}]",
            f"BF16 attention_value[T,{heads},{value_head}]",
            bf16_gemm,
            "none",
            activation_only,
            ["attention", "attention_load_transform"],
        ),
        _operation(
            "glm_moe_dsa.fp8_attention_output.v1",
            layers,
            layers,
            ["quantize activation", "attention output projection"],
            [
                _operand("weight", "FP8_E4M3", [hidden, heads * value_head], "DeepGEMM NT"),
                _operand(
                    "inverse_scale",
                    "E8M0_PACKED_I32",
                    [hidden, heads * value_head // 512],
                    "four group-128 scale bytes per int32",
                ),
            ],
            f"BF16 attention_value[T,{heads * value_head}]",
            f"BF16 attention_output[T,{hidden}]",
            fp8_gemm,
            "none",
            activation_only,
            ["attention", "fp8_linear", "fp8_linear_deep_gemm"],
        ),
        _operation(
            "glm_moe_dsa.post_attention_residual_rmsnorm.v1",
            layers,
            layers,
            ["optional TP all-reduce", "residual add", "RMSNorm"],
            [_operand("gamma", "BF16", [hidden], "contiguous")],
            f"BF16 attention_output/residual[T,{hidden}]",
            f"BF16 normalized/residual[T,{hidden}]",
            "F32 norm reduction",
            "updates residual carry",
            activation_only,
            ["rms_norm", "fused_residual_allreduce_rms_norm", "decoder_layer"],
        ),
        _operation(
            "glm_moe_dsa.fp8_dense_swiglu.v1",
            layers - routed_layers,
            layers - routed_layers,
            ["gate/up GEMM", "SiLU(gate)*up", "down GEMM"],
            [
                _operand("gate_up", "FP8_E4M3", [2 * dense_intermediate, hidden], "DeepGEMM NT"),
                _operand("gate_up_scale", "E8M0_PACKED_I32", [2 * dense_intermediate, hidden // 512], "packed"),
                _operand("down", "FP8_E4M3", [hidden, dense_intermediate], "DeepGEMM NT"),
                _operand("down_scale", "E8M0_PACKED_I32", [hidden, dense_intermediate // 512], "packed"),
            ],
            f"BF16 normalized[T,{hidden}]",
            f"BF16 MLP output[T,{hidden}]",
            fp8_gemm,
            "none",
            activation_only,
            ["dense_and_shared_swiglu", "fp8_linear", "fp8_linear_deep_gemm"],
        ),
        _operation(
            "glm_moe_dsa.router_gate_fp32.v1",
            routed_layers,
            routed_layers,
            ["BF16 hidden by BF16 Router weight", "emit FP32 logits"],
            [_operand("gate_weight", "BF16", [experts, hidden], "row-major")],
            f"BF16 normalized[T,{hidden}]",
            f"F32 router_logits[T,{experts}]",
            "F32 output/accumulation under bound GateLinear dispatch",
            "none",
            activation_only,
            ["moe", "router_gate"],
        ),
        _operation(
            "glm_moe_dsa.router_sigmoid_noaux_topk.v1",
            routed_layers,
            routed_layers,
            ["sigmoid", "correction bias for selection", "Top-K", "unbiased gather", "normalize", "scale"],
            [_operand("correction_bias", "F32", [experts], "contiguous")],
            f"F32 router_logits[T,{experts}]",
            f"I32 expert_ids[T,{top_k}] plus F32 route_weights[T,{top_k}]",
            "F32",
            "authoritative Expert demand keys",
            activation_only,
            ["router_grouped_topk"],
        ),
        _operation(
            "glm_moe_dsa.fp8_routed_expert.v1",
            blocks,
            routed_layers * top_k,
            ["permute by Expert", "w13 GEMM", "fused SiLU/mul/quant", "w2 GEMM", "weighted reduce"],
            [
                _operand("w13", "FP8_E4M3", [2 * expert_intermediate, hidden], "per-Expert DeepGEMM contiguous"),
                _operand("w13_scale", "E8M0_PACKED_I32", [2 * expert_intermediate, hidden // 512], "packed"),
                _operand("w2", "FP8_E4M3", [hidden, expert_intermediate], "per-Expert DeepGEMM contiguous"),
                _operand("w2_scale", "E8M0_PACKED_I32", [hidden, expert_intermediate // 512], "packed"),
            ],
            f"BF16 normalized[T,{hidden}], I32 IDs and F32 weights",
            f"BF16 routed output[T,{hidden}]",
            fp8_gemm,
            "reads demanded Expert Blocks; no online repack is allowed in Mirage",
            _workspace(
                "vLLM WorkspaceManager",
                moe_bytes,
                "per active ubatch for one-token Top-8",
                "common and workspace2 share the manager allocation",
            ),
            [
                "routed_experts",
                "fp8_moe",
                "routed_experts_deep_gemm",
                "moe_workspace_shape",
                "moe_workspace_allocation",
                "shared_workspace_allocator",
            ],
        ),
        _operation(
            "glm_moe_dsa.fp8_shared_expert.v1",
            routed_layers,
            routed_layers,
            ["gate/up GEMM", "SiLU(gate)*up", "down GEMM", "add routed result"],
            [
                _operand("gate_up", "FP8_E4M3", [2 * expert_intermediate, hidden], "DeepGEMM NT"),
                _operand("gate_up_scale", "E8M0_PACKED_I32", [2 * expert_intermediate, hidden // 512], "packed"),
                _operand("down", "FP8_E4M3", [hidden, expert_intermediate], "DeepGEMM NT"),
                _operand("down_scale", "E8M0_PACKED_I32", [hidden, expert_intermediate // 512], "packed"),
            ],
            f"BF16 normalized[T,{hidden}]",
            f"BF16 shared output[T,{hidden}]",
            fp8_gemm,
            "none",
            activation_only,
            ["dense_and_shared_swiglu", "fp8_linear", "fp8_linear_deep_gemm", "moe"],
        ),
        _operation(
            "glm_moe_dsa.final_rmsnorm.v1",
            1,
            1,
            ["residual add", "RMSNorm"],
            [_operand("gamma", "BF16", [hidden], "contiguous")],
            f"BF16 hidden/residual[T,{hidden}]",
            f"BF16 normalized_hidden[T,{hidden}]",
            "F32 norm reduction",
            "consumes final residual carry",
            activation_only,
            ["rms_norm"],
        ),
        _operation(
            "glm_moe_dsa.lm_head_logits.v1",
            1,
            1,
            ["untied LM-head GEMM", "truncate vocabulary padding"],
            [_operand("lm_head", "BF16", [vocab, hidden], "row-major")],
            f"BF16 normalized_hidden[T,{hidden}]",
            f"BF16 logits[T,{vocab}]",
            bf16_gemm,
            "none",
            activation_only,
            ["logits_head"],
        ),
        _operation(
            "glm_moe_dsa.greedy_argmax.v1",
            1,
            1,
            ["argmax over vocabulary with first-index tie behavior"],
            [],
            f"BF16 logits[T,{vocab}]",
            "I64 next_token[T]",
            "comparison only",
            "none",
            activation_only,
            [],
        ),
    ]

    kernel_ids = [row["kernel_id"] for row in operations]
    if len(kernel_ids) != len(set(kernel_ids)):
        raise OperationInventoryError("operation inventory has duplicate Kernel IDs")
    required_sources = {
        source for row in operations for source in row["source_operations"]
    }
    if required_sources != set(REQUIRED_SOURCE_OPERATIONS):
        raise OperationInventoryError("declared operation/source map drifted")
    missing_sources = required_sources - available_sources
    if missing_sources:
        raise OperationInventoryError(
            f"operation inventory lacks source evidence: {sorted(missing_sources)}"
        )
    unused_sources = available_sources - required_sources
    final = reference["final"]
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "glm-moe-dsa-operation-family-inventory",
        "status": "pass",
        "scope": {
            "reference_semantics_complete": True,
            "mirage_plugin_implementation_complete": False,
            "online_runtime_dependency_on_vllm": False,
            "acceptance_shape": "single-token decode with 128-position cache capacity",
        },
        "identity": {
            "model_id": graph["target"]["model_id"],
            "revision": graph["target"]["revision"],
            "graph_sha256": graph_sha256,
            "reference_image_binding_sha256": binding_sha256,
            "native_probe_sha256": probe_sha256,
            "complete_reference_sha256": reference_sha256,
        },
        "coverage": {
            "operation_families": len(operations),
            "all_families_have_unique_v1_kernel_ids": True,
            "all_required_source_operations_bound": True,
            "unused_probe_operations": sorted(unused_sources),
            "main_layers": layers,
            "routed_layers": routed_layers,
            "routed_expert_blocks": blocks,
        },
        "math_policy": probe["environment"]["math_policy"],
        "reference_completion": {
            "layers": len(reference["layers"]),
            "router_receipts": routed_layers,
            "normalized_hidden_sha256": final["normalized_hidden"]["sha256"],
            "logits_sha256": final["logits"]["sha256"],
            "greedy_token_id": final["greedy_token_id"],
        },
        "operations": operations,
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
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--image-binding", type=Path, required=True)
    parser.add_argument("--native-probe", type=Path, required=True)
    parser.add_argument("--complete-reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = {
        "graph": args.graph,
        "binding": args.image_binding,
        "probe": args.native_probe,
        "reference": args.complete_reference,
    }
    try:
        values = {key: _load_object(path, key) for key, path in inputs.items()}
        report = build_inventory(
            values["graph"],
            values["binding"],
            values["probe"],
            values["reference"],
            graph_sha256=_sha256(args.graph),
            binding_sha256=_sha256(args.image_binding),
            probe_sha256=_sha256(args.native_probe),
            reference_sha256=_sha256(args.complete_reference),
        )
    except OperationInventoryError as exc:
        parser.error(str(exc))
    _atomic_json(args.output, report)
    print(
        f"operations={report['coverage']['operation_families']} "
        f"layers={report['coverage']['main_layers']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
