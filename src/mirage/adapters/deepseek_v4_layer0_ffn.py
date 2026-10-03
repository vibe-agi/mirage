"""Bounded official V4 layer-0 FFN Plan and Resident transforms."""

from __future__ import annotations

import hashlib
import re
import json
import math
from copy import deepcopy
from dataclasses import dataclass

from ..errors import MirageError
from ..model_package import MODEL_PLAN_KIND_V1, validate_model_plan
from ..resident_build import CompiledResidentView, ResidentBuildRecipe
from .deepseek_v4 import DeepseekV4TextContract

_DTYPE = {"BF16": ("bf16", 2), "F32": ("fp32", 4),
          "F8_E4M3": ("fp8_e4m3", 1), "F8_E8M0": ("uint8", 1),
          "I64": ("int64", 8)}


def _require(value: bool, reason: str) -> None:
    if not value:
        raise MirageError(reason)


# Long-context capacities (docs/plans/deepseek-v4-0731-long-context.md):
# powers of two from 512 through the model's 1,048,576 positions. Their Plans
# keep one shared YaRN table per layout for both compressed families, size
# every compressed state from the capacity and give every prepare node the
# long-context workspace (the ratio-4 layout plus the device cursor, index
# list, Indexer scores and long sparse-Attention scratch).
LONG_CONTEXT_CAPACITIES = tuple(1 << bits for bits in range(9, 21))
LONG_CONTEXT_WORKSPACE_BYTES = 8_100_096


def _long_capacity(positions: int | None) -> bool:
    return positions in LONG_CONTEXT_CAPACITIES


def _compile_deepseek_v4_ffn_plan(
    contract: DeepseekV4TextContract,
    *,
    layer_id: int = 0,
    learned_router: bool,
    model_id: str = "deepseek-ai/DeepSeek-V4-Flash-0731",
    revision: str = "official-0731",
    tokenizer_sha256: str = "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf",
) -> tuple[dict[str, object], tuple[ResidentBuildRecipe, ...]]:
    """Compile one C1 FFN slice behind the selected model-private Router."""
    _require(isinstance(contract, DeepseekV4TextContract),
             "V4 FFN Plan requires its detected source-family contract")
    _require((contract.hidden_size, contract.intermediate_size,
              contract.num_hidden_layers, contract.num_experts, contract.top_k,
              contract.vocab_size, contract.hash_layers) ==
             (4096, 2048, 43, 256, 6, 129280, 3) and
             type(layer_id) is int and
             (contract.hash_layers <= layer_id < contract.num_hidden_layers
              if learned_router else 0 <= layer_id < contract.hash_layers) and
             contract.expert.swiglu_limit == 10.0,
             "V4 FFN dimensions/semantics have no selected native Plugin")
    _require(all(isinstance(value, str) and value and "\x00" not in value
                 for value in (model_id, revision, tokenizer_sha256)) and
             len(tokenizer_sha256) == 64,
             "V4 FFN Plan identity differs")
    router_aux = "router.bias" if learned_router else "router.tid2eid"
    roles = ("router.weight", router_aux,
             "shared.w1.weight", "shared.w1.scale",
             "shared.w2.weight", "shared.w2.scale",
             "shared.w3.weight", "shared.w3.scale")
    selected = {item.role: item.tensor for item in contract.source_tensors
                if item.layer_id == layer_id and item.role in roles}
    _require(set(selected) == set(roles), "V4 FFN Resident source closure differs")
    views: list[dict[str, object]] = []
    recipes: list[ResidentBuildRecipe] = []

    def descriptor(identifier: str, dtype: str, shape: tuple[int, ...], *,
                   operand: bool = False) -> dict[str, object]:
        width = {"bf16": 2, "fp32": 4, "fp8_e4m3": 1,
                 "uint8": 1, "int32": 4, "int64": 8}[dtype]
        return {"view_id" if operand else "buffer_id": identifier,
                "dtype": dtype, "element_bytes": width,
                "shape": list(shape),
                "element_strides": [math.prod(shape[index + 1:])
                                    for index in range(len(shape))],
                "bytes": math.prod(shape) * width}

    def view(role: str, *, target_dtype: str | None = None,
             target_name: str | None = None,
             transform: str = "identity") -> str:
        source = selected[role]
        source_dtype, _width = _DTYPE[source.dtype]
        dtype = target_dtype or source_dtype
        identifier = target_name or "resident." + source.name
        views.append(descriptor(identifier, dtype, source.shape, operand=True))
        recipes.append(ResidentBuildRecipe(identifier, transform, (identifier,),
                                            (source,)))
        return identifier

    router_views = [
        view("router.weight", target_dtype="fp32",
             target_name=f"resident.layers.{layer_id}.ffn.gate.weight_fp32",
             transform="bf16-to-fp32"),
        view(router_aux),
    ]
    shared_views = [view(role) for role in roles[2:]]

    def buffer(identifier: str, dtype: str, shape: tuple[int, ...], storage: str,
               start: int, through: int) -> dict[str, object]:
        result = descriptor(identifier, dtype, shape)
        result.update(storage=storage, alignment=256, live_from=start,
                      live_through=through,
                      initialization={"input": "caller", "scratch": "undefined",
                                      "output": "undefined"}[storage])
        return result

    buffers = [
        buffer("input.hidden", "bf16", (1, 4096), "input", 0, 2),
        buffer("input.token_id", "int64", (1,), "input", 0, 0),
        buffer("output.route_ids", "int32", (1, 6), "output", 0, 4),
        buffer("activation.route_weights", "fp32", (1, 6), "scratch", 0, 1),
        buffer("output.routed", "fp32", (1, 4096), "output", 1, 4),
        buffer("activation.shared", "bf16", (1, 4096), "scratch", 2, 3),
        buffer("output.ffn", "bf16", (1, 4096), "output", 3, 4),
    ]
    prefix = f"layer.{layer_id}"
    router_kernel = ("deepseek_v4.learned_router.v1" if learned_router else
                     "deepseek_v4.hash_router.v1")
    nodes = [
        {"node_id": f"{prefix}.router", "node_kind": "router",
         "operation_id": f"{prefix}.router", "kernel_id": router_kernel,
         "kernel_plugin_abi": 1, "dependencies": [],
         "inputs": ["input.hidden", "input.token_id"],
         "outputs": ["output.route_ids", "activation.route_weights"],
         "mutable_state": [], "resident_views": router_views,
         "workspace_bytes": (4_213_760 if learned_router else 4_212_736),
         "workspace_alignment": 256},
        {"node_id": f"{prefix}.experts", "node_kind": "routed-expert",
         "operation_id": f"{prefix}.experts",
         "kernel_id": "deepseek_v4.fp4_routed_expert.v1",
         "kernel_plugin_abi": 1, "dependencies": [f"{prefix}.router"],
         "inputs": ["input.hidden", "output.route_ids", "activation.route_weights"],
         "outputs": ["output.routed"], "mutable_state": [], "resident_views": [],
         "workspace_bytes": 65_536, "workspace_alignment": 256},
        {"node_id": f"{prefix}.shared", "node_kind": "resident",
         "operation_id": f"{prefix}.shared",
         "kernel_id": "deepseek_v4.fp8_shared_expert.v1",
         "kernel_plugin_abi": 1, "dependencies": [f"{prefix}.router"],
         "inputs": ["input.hidden"], "outputs": ["activation.shared"],
         "mutable_state": [], "resident_views": shared_views,
         "workspace_bytes": 18_944, "workspace_alignment": 256},
        {"node_id": f"{prefix}.ffn_combine", "node_kind": "resident",
         "operation_id": f"{prefix}.ffn_combine",
         "kernel_id": "deepseek_v4.ffn_combine.v1", "kernel_plugin_abi": 1,
         "dependencies": [f"{prefix}.experts", f"{prefix}.shared"],
         "inputs": ["output.routed", "activation.shared"],
         "outputs": ["output.ffn"], "mutable_state": [], "resident_views": [],
         "workspace_bytes": 0, "workspace_alignment": 256},
    ]
    domains = [{"domain_id": f"{prefix}.routed", "layer_id": layer_id,
                "router_node_id": f"{prefix}.router",
                "expert_node_id": f"{prefix}.experts",
                "route_ids_buffer": "output.route_ids",
                "route_weights_buffer": "activation.route_weights",
                "expert_id_start": 0, "expert_count": 256, "top_k": 6,
                "expert_kernel_id": "deepseek_v4.fp4_routed_expert.v1",
                "expert_kernel_plugin_abi": 1,
                "quantization_id": "fp4-e2m1-ue8m0-a128-w32-v1"}]
    graph = {"config_canonical_sha256": contract.config_canonical_sha256,
             "provider_contract": {"execution_topology": "bounded-single-owner-v1",
                                   "future_remote_adapter": "ExpertStorePort"},
             "buffers": buffers, "resident_operands": views,
             "nodes": nodes, "routed_domains": domains}
    graph_sha = hashlib.sha256(json.dumps(
        graph, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    plan = {"schema_version": 1, "plan_kind": MODEL_PLAN_KIND_V1,
            "identity": {"model_id": model_id, "revision": revision,
                         "source_layout_sha256": contract.source_layout_sha256,
                         "graph_sha256": graph_sha,
                         "graph_variant": (f"deepseek-v4-layer{layer_id}-"
                                           f"{'learned' if learned_router else 'hash'}-ffn-c1-exact"),
                         "target_sm": "sm_121", "kernel_plugin_abi": 1,
                         "checkpoint_storage_dtype": "fp8-fp4-mixed",
                         "compute_dtype": "bf16", "accumulation_dtype": "fp32",
                         "router_scoring_dtype": "fp32",
                         "tokenizer_sha256": tokenizer_sha256},
            "limits": {"max_sessions": 1, "max_positions": 1,
                       "vocab_size": contract.vocab_size},
            "buffers": buffers, "resident_operands": views, "nodes": nodes,
            "routed_domains": domains,
            "outputs": {"final_hidden_buffer": "output.ffn",
                        "logits_buffer": "output.routed",
                        "greedy_token_buffer": "output.route_ids"}}
    validation = validate_model_plan(plan)
    _require((validation.node_count, validation.routed_domain_count,
              validation.resident_operand_count) == (4, 1, 8),
             "V4 FFN Plan closure differs")
    return plan, tuple(recipes)


def compile_deepseek_v4_hash_ffn_plan(
    contract: DeepseekV4TextContract, *, layer_id: int = 0,
    model_id: str = "deepseek-ai/DeepSeek-V4-Flash-0731",
    revision: str = "official-0731",
    tokenizer_sha256: str = "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf",
) -> tuple[dict[str, object], tuple[ResidentBuildRecipe, ...]]:
    return _compile_deepseek_v4_ffn_plan(
        contract, layer_id=layer_id, learned_router=False, model_id=model_id,
        revision=revision, tokenizer_sha256=tokenizer_sha256)


def compile_deepseek_v4_learned_ffn_plan(
    contract: DeepseekV4TextContract, *, layer_id: int = 3,
    model_id: str = "deepseek-ai/DeepSeek-V4-Flash-0731",
    revision: str = "official-0731",
    tokenizer_sha256: str = "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf",
) -> tuple[dict[str, object], tuple[ResidentBuildRecipe, ...]]:
    return _compile_deepseek_v4_ffn_plan(
        contract, layer_id=layer_id, learned_router=True, model_id=model_id,
        revision=revision, tokenizer_sha256=tokenizer_sha256)


def _compile_deepseek_v4_layer_plan(
    contract: DeepseekV4TextContract,
    *,
    layer_id: int = 0,
    ratio: int,
    model_id: str = "deepseek-ai/DeepSeek-V4-Flash-0731",
    revision: str = "official-0731",
    tokenizer_sha256: str = "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf",
    positions: int | None = None,
) -> tuple[dict[str, object], tuple[ResidentBuildRecipe, ...]]:
    """Compile one bounded layer for its selected compression family.

    ``positions`` selects the admitted position capacity. ``None`` keeps the
    legacy bounded graphs (p16 for window/ratio-4, p128 for ratio-128) exactly;
    256 widens the RoPE tables and compressed-row states for a p256 Package;
    a long-context capacity (512 .. 1,048,576) sizes them for that many
    positions with the shared YaRN table and the long-context workspace.
    """
    _require(type(layer_id) is int and 0 <= layer_id < contract.num_hidden_layers and
             ratio in (0, 4, 128) and contract.compress_ratios[layer_id] == ratio,
             "V4 layer compression family differs")
    _require(positions is None or positions == 256 or
             (_long_capacity(positions) and positions <= contract.max_positions),
             "V4 position capacity must be the legacy default or 256, or a "
             "long-context power of two from 512 to max_position_embeddings")
    long_context = _long_capacity(positions)
    capacity = ((16 if ratio == 4 else 128 if ratio == 128 else 16)
                if positions is None else positions)
    _require((contract.num_attention_heads, contract.head_dim,
              contract.rope_head_dim, contract.q_lora_rank, contract.o_lora_rank,
              contract.o_groups, contract.sliding_window, contract.index_heads,
              contract.index_dim, contract.index_topk, contract.hc_mult,
              contract.hc_iters, contract.hc_eps, contract.rms_eps) ==
             (64, 512, 64, 1024, 1024, 8, 128, 64, 128, 512, 4,
              20, 1e-6, 1e-6),
             "V4 layer semantics/dimensions have no selected native Plugin")
    compile_ffn = (compile_deepseek_v4_hash_ffn_plan
                   if layer_id < contract.hash_layers else
                   compile_deepseek_v4_learned_ffn_plan)
    base, ffn_recipes = compile_ffn(
        contract, layer_id=layer_id, model_id=model_id,
        revision=revision, tokenizer_sha256=tokenizer_sha256)
    plan = deepcopy(base)
    roles = (
        "hc.attn.fn", "hc.attn.scale", "hc.attn.base", "attn_norm",
        "attention.wq_a.weight", "attention.wq_a.scale", "attention.q_norm",
        "attention.wq_b.weight", "attention.wq_b.scale",
        "attention.wkv.weight", "attention.wkv.scale", "attention.kv_norm",
        "attention.sink", "attention.wo_a.weight", "attention.wo_a.scale",
        "attention.wo_b.weight", "attention.wo_b.scale",
        "hc.ffn.fn", "hc.ffn.scale", "hc.ffn.base", "ffn_norm",
    )
    if ratio:
        roles += (
            "compressor.ape", "compressor.norm", "compressor.wkv",
            "compressor.wgate",
        )
    if ratio == 4:
        roles += (
            "indexer.compressor.ape",
            "indexer.compressor.norm", "indexer.compressor.wkv",
            "indexer.compressor.wgate",
            "indexer.wq_b.weight", "indexer.wq_b.scale",
            "indexer.weights_proj",
        )
    selected = {item.role: item.tensor for item in contract.source_tensors
                if item.layer_id == layer_id and item.role in roles}
    _require(set(selected) == set(roles),
             "V4 layer-0 prepare Resident source closure differs")
    prepare_views: list[dict[str, object]] = []
    prepare_recipes: list[ResidentBuildRecipe] = []

    def descriptor(identifier: str, dtype: str, shape: tuple[int, ...]) -> dict[str, object]:
        width = {"bf16": 2, "fp32": 4, "fp8_e4m3": 1, "uint8": 1}[dtype]
        return {"view_id": identifier, "dtype": dtype, "element_bytes": width,
                "shape": list(shape),
                "element_strides": [math.prod(shape[index + 1:])
                                    for index in range(len(shape))],
                "bytes": math.prod(shape) * width}

    def identity(role: str) -> str:
        source = selected[role]
        dtype = _DTYPE[source.dtype][0]
        identifier = "resident." + source.name
        prepare_views.append(descriptor(identifier, dtype, source.shape))
        prepare_recipes.append(ResidentBuildRecipe(
            identifier, "identity", (identifier,), (source,)))
        return identifier

    def fp32(role: str) -> str:
        source = selected[role]
        _require(source.dtype == "BF16",
                 "V4 compressor projection source dtype differs")
        identifier = "resident." + source.name + "_fp32"
        prepare_views.append(descriptor(identifier, "fp32", source.shape))
        prepare_recipes.append(ResidentBuildRecipe(
            identifier, "bf16-to-fp32", (identifier,), (source,)))
        return identifier

    def wo_a() -> str:
        weight, scale = selected["attention.wo_a.weight"], selected["attention.wo_a.scale"]
        _require(weight.shape == (8192, 4096) and scale.shape == (64, 32) and
                 weight.dtype == "F8_E4M3" and scale.dtype == "F8_E8M0",
                 "V4 layer-0 WO-A source layout differs")
        identifier = "resident." + weight.name + "_bf16"
        prepare_views.append(descriptor(identifier, "bf16", (8192, 4096)))
        prepare_recipes.append(ResidentBuildRecipe(
            identifier, "wo-a-dequant-bf16", (identifier,), (weight, scale)))
        return identifier

    prepare_operands = [
        identity("hc.attn.fn"), identity("hc.attn.scale"),
        identity("hc.attn.base"), identity("attn_norm"),
        identity("attention.wq_a.weight"), identity("attention.wq_a.scale"),
        identity("attention.q_norm"), identity("attention.wq_b.weight"),
        identity("attention.wq_b.scale"), identity("attention.wkv.weight"),
        identity("attention.wkv.scale"), identity("attention.kv_norm"),
        identity("attention.sink"), wo_a(), identity("attention.wo_b.weight"),
        identity("attention.wo_b.scale"), identity("hc.ffn.fn"),
        identity("hc.ffn.scale"), identity("hc.ffn.base"), identity("ffn_norm"),
    ]
    if ratio:
        prepare_operands.extend([
            identity("compressor.ape"), identity("compressor.norm"),
            fp32("compressor.wkv"), fp32("compressor.wgate"),
        ])
    if ratio == 4:
        prepare_operands.extend([
            identity("indexer.compressor.ape"),
            identity("indexer.compressor.norm"),
            fp32("indexer.compressor.wkv"),
            fp32("indexer.compressor.wgate"),
        ])
    if ratio:
        rope_positions = ((16 if ratio == 4 else 128)
                          if positions is None else capacity)
        # Both compressed families use the same compress_rope_theta YaRN
        # table; a long-context Plan shares one copy between them.
        family = "yarn" if long_context else f"ratio{ratio}"
        identifier = (f"resident.deepseek_v4.{family}_rope_frequencies_"
                      f"p{rope_positions}")
        prepare_views.append(descriptor(
            identifier, "fp32", (rope_positions, 32, 2)))
        prepare_recipes.append(ResidentBuildRecipe(
            identifier, f"{family}-rope-frequencies-p{rope_positions}",
            (identifier,), ()))
        prepare_operands.append(identifier)
    if ratio == 4:
        prepare_operands.extend([
            identity("indexer.wq_b.weight"), identity("indexer.wq_b.scale"),
            identity("indexer.weights_proj"),
        ])
    expected_prepare = 32 if ratio == 4 else 25 if ratio == 128 else 20
    _require(len(prepare_views) == len(prepare_operands) == expected_prepare,
             "V4 layer-0 prepare operand closure differs")

    buffers = plan["buffers"]
    old_hidden = next(item for item in buffers if item["buffer_id"] == "input.hidden")
    old_hidden.update(buffer_id="activation.ffn_input", storage="scratch",
                      initialization="undefined")
    old_ffn = next(item for item in buffers if item["buffer_id"] == "output.ffn")
    old_ffn.update(buffer_id="activation.ffn_branch", storage="scratch",
                   initialization="undefined")
    for node in plan["nodes"]:
        node["inputs"] = ["activation.ffn_input" if item == "input.hidden" else item
                          for item in node["inputs"]]
        node["inputs"] = ["activation.ffn_branch" if item == "output.ffn" else item
                          for item in node["inputs"]]
        node["outputs"] = ["activation.ffn_branch" if item == "output.ffn" else item
                           for item in node["outputs"]]
    buffers.insert(0, {"buffer_id": "input.hidden", "dtype": "bf16",
                       "element_bytes": 2, "shape": [1, 4, 4096],
                       "element_strides": [16384, 4096, 1], "bytes": 32768,
                       "storage": "input", "alignment": 256,
                       "live_from": 0, "live_through": 0,
                       "initialization": "caller"})
    buffers.extend([
        {"buffer_id": "state.window_kv", "dtype": "bf16", "element_bytes": 2,
         "shape": [128, 512], "element_strides": [512, 1], "bytes": 131072,
         "storage": "session-state", "alignment": 256,
         "live_from": 0, "live_through": 0, "initialization": "zero"},
        {"buffer_id": "activation.ffn_residual", "dtype": "bf16", "element_bytes": 2,
         "shape": [1, 4, 4096], "element_strides": [16384, 4096, 1], "bytes": 32768,
         "storage": "scratch", "alignment": 256,
         "live_from": 0, "live_through": 0, "initialization": "undefined"},
        {"buffer_id": "activation.ffn_post", "dtype": "fp32", "element_bytes": 4,
         "shape": [1, 4], "element_strides": [4, 1], "bytes": 16,
         "storage": "scratch", "alignment": 256,
         "live_from": 0, "live_through": 0, "initialization": "undefined"},
        {"buffer_id": "activation.ffn_comb", "dtype": "fp32", "element_bytes": 4,
         "shape": [1, 4, 4], "element_strides": [16, 4, 1], "bytes": 64,
         "storage": "scratch", "alignment": 256,
         "live_from": 0, "live_through": 0, "initialization": "undefined"},
        {"buffer_id": "output.layer", "dtype": "bf16", "element_bytes": 2,
         "shape": [1, 4, 4096], "element_strides": [16384, 4096, 1], "bytes": 32768,
         "storage": "output", "alignment": 256,
         "live_from": 0, "live_through": 0, "initialization": "undefined"},
    ])
    if ratio == 4:
        buffers.extend([
            {"buffer_id": "state.compressor_kv_tail", "dtype": "fp32",
             "element_bytes": 4, "shape": [8, 1024],
             "element_strides": [1024, 1], "bytes": 32768,
             "storage": "session-state", "alignment": 256,
             "live_from": 0, "live_through": 0, "initialization": "zero"},
            {"buffer_id": "state.compressor_score_tail", "dtype": "fp32",
             "element_bytes": 4, "shape": [8, 1024],
             "element_strides": [1024, 1], "bytes": 32768,
             "storage": "session-state", "alignment": 256,
             "live_from": 0, "live_through": 0, "initialization": "zero"},
            {"buffer_id": "state.indexer_kv_tail", "dtype": "fp32",
             "element_bytes": 4, "shape": [8, 256],
             "element_strides": [256, 1], "bytes": 8192,
             "storage": "session-state", "alignment": 256,
             "live_from": 0, "live_through": 0, "initialization": "zero"},
            {"buffer_id": "state.indexer_score_tail", "dtype": "fp32",
             "element_bytes": 4, "shape": [8, 256],
             "element_strides": [256, 1], "bytes": 8192,
             "storage": "session-state", "alignment": 256,
             "live_from": 0, "live_through": 0, "initialization": "zero"},
            {"buffer_id": "state.compressed_kv", "dtype": "bf16",
             "element_bytes": 2, "shape": [capacity // 4, 512],
             "element_strides": [512, 1], "bytes": capacity // 4 * 1024,
             "storage": "session-state", "alignment": 256,
             "live_from": 0, "live_through": 0, "initialization": "zero"},
            {"buffer_id": "state.indexer_kv", "dtype": "bf16",
             "element_bytes": 2, "shape": [capacity // 4, 128],
             "element_strides": [128, 1], "bytes": capacity // 4 * 256,
             "storage": "session-state", "alignment": 256,
            "live_from": 0, "live_through": 0, "initialization": "zero"},
        ])
    elif ratio == 128:
        buffers.extend([
            {"buffer_id": "state.compressor_kv_tail", "dtype": "fp32",
             "element_bytes": 4, "shape": [128, 512],
             "element_strides": [512, 1], "bytes": 262144,
             "storage": "session-state", "alignment": 256,
             "live_from": 0, "live_through": 0, "initialization": "zero"},
            {"buffer_id": "state.compressor_score_tail", "dtype": "fp32",
             "element_bytes": 4, "shape": [128, 512],
             "element_strides": [512, 1], "bytes": 262144,
             "storage": "session-state", "alignment": 256,
             "live_from": 0, "live_through": 0, "initialization": "zero"},
            {"buffer_id": "state.compressed_kv", "dtype": "bf16",
             "element_bytes": 2, "shape": [capacity // 128, 512],
             "element_strides": [512, 1], "bytes": capacity // 128 * 1024,
             "storage": "session-state", "alignment": 256,
             "live_from": 0, "live_through": 0, "initialization": "zero"},
        ])
    old_nodes = plan["nodes"]
    prefix = f"layer.{layer_id}"
    old_nodes[0]["dependencies"] = [f"{prefix}.prepare"]
    old_nodes[2]["dependencies"] = [f"{prefix}.prepare"]
    prepare_node = {
        "node_id": f"{prefix}.prepare", "node_kind": "resident",
        "operation_id": f"{prefix}.prepare",
        "kernel_id": ("deepseek_v4.ratio4_prepare_c1.v1" if ratio == 4 else
                      "deepseek_v4.ratio128_prepare_c1.v1" if ratio == 128 else
                      "deepseek_v4.window_prepare_c1.v1"),
        "kernel_plugin_abi": 1,
        "dependencies": [], "inputs": ["input.hidden"],
        "outputs": ["activation.ffn_input", "activation.ffn_residual",
                    "activation.ffn_post", "activation.ffn_comb"],
        "mutable_state": (["state.window_kv", "state.compressor_kv_tail",
                           "state.compressor_score_tail", "state.indexer_kv_tail",
                           "state.indexer_score_tail", "state.compressed_kv",
                           "state.indexer_kv"] if ratio == 4 else
                          ["state.window_kv", "state.compressor_kv_tail",
                           "state.compressor_score_tail", "state.compressed_kv"]
                          if ratio == 128 else
                          ["state.window_kv"]),
        "resident_views": prepare_operands,
        "workspace_bytes": (LONG_CONTEXT_WORKSPACE_BYTES if long_context else
                            5_743_360 if ratio == 4 else
                            5_660_928 if ratio else 4_451_840),
        "workspace_alignment": 256}
    finish_node = {
        "node_id": f"{prefix}.finish", "node_kind": "resident",
        "operation_id": f"{prefix}.finish",
        "kernel_id": "deepseek_v4.window_finish_c1.v1", "kernel_plugin_abi": 1,
        "dependencies": [f"{prefix}.ffn_combine"],
        "inputs": ["activation.ffn_branch", "activation.ffn_residual",
                   "activation.ffn_post", "activation.ffn_comb"],
        "outputs": ["output.layer"], "mutable_state": [], "resident_views": [],
        "workspace_bytes": 0, "workspace_alignment": 256}
    nodes = [prepare_node, *old_nodes, finish_node]
    plan["nodes"] = nodes
    plan["resident_operands"] = [*prepare_views, *plan["resident_operands"]]
    plan["outputs"]["final_hidden_buffer"] = "output.layer"
    plan["limits"]["max_positions"] = capacity
    plan["identity"]["graph_variant"] = (
        f"deepseek-v4-layer{layer_id}-ratio{ratio}-c1-p"
        f"{plan['limits']['max_positions']}-exact")
    producers: dict[str, int] = {}
    consumers = {item["buffer_id"]: [] for item in buffers}
    for index, node in enumerate(nodes):
        for value in node["outputs"]:
            producers[value] = index
        for value in [*node["inputs"], *node["mutable_state"]]:
            consumers[value].append(index)
    for value in plan["outputs"].values():
        consumers[value].append(len(nodes))
    for item in buffers:
        identifier = item["buffer_id"]
        start = 0 if item["storage"] in {"input", "session-state"} else producers[identifier]
        item["live_from"] = start
        item["live_through"] = max([start, *consumers[identifier]])
    graph = {"config_canonical_sha256": contract.config_canonical_sha256,
             "provider_contract": {"execution_topology": "bounded-single-owner-v1",
                                   "future_remote_adapter": "ExpertStorePort"},
             "buffers": buffers, "resident_operands": plan["resident_operands"],
             "nodes": nodes, "routed_domains": plan["routed_domains"]}
    plan["identity"]["graph_sha256"] = hashlib.sha256(json.dumps(
        graph, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    validation = validate_model_plan(plan)
    expected_resident = 40 if ratio == 4 else 33 if ratio == 128 else 28
    _require((validation.node_count, validation.routed_domain_count,
              validation.resident_operand_count) == (6, 1, expected_resident),
             "V4 complete layer-0 Plan closure differs")
    return plan, tuple([*prepare_recipes, *ffn_recipes])


def compile_deepseek_v4_window_layer_plan(
    contract: DeepseekV4TextContract, *, layer_id: int = 0,
    model_id: str = "deepseek-ai/DeepSeek-V4-Flash-0731",
    revision: str = "official-0731",
    tokenizer_sha256: str = "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf",
    positions: int | None = None,
) -> tuple[dict[str, object], tuple[ResidentBuildRecipe, ...]]:
    return _compile_deepseek_v4_layer_plan(
        contract, layer_id=layer_id, ratio=0, model_id=model_id,
        revision=revision, tokenizer_sha256=tokenizer_sha256,
        positions=positions)


def compile_deepseek_v4_ratio4_layer_plan(
    contract: DeepseekV4TextContract, *, layer_id: int = 2,
    model_id: str = "deepseek-ai/DeepSeek-V4-Flash-0731",
    revision: str = "official-0731",
    tokenizer_sha256: str = "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf",
    positions: int | None = None,
) -> tuple[dict[str, object], tuple[ResidentBuildRecipe, ...]]:
    return _compile_deepseek_v4_layer_plan(
        contract, layer_id=layer_id, ratio=4, model_id=model_id,
        revision=revision, tokenizer_sha256=tokenizer_sha256,
        positions=positions)


def compile_deepseek_v4_ratio128_layer_plan(
    contract: DeepseekV4TextContract, *, layer_id: int = 3,
    model_id: str = "deepseek-ai/DeepSeek-V4-Flash-0731",
    revision: str = "official-0731",
    tokenizer_sha256: str = "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf",
    positions: int | None = None,
) -> tuple[dict[str, object], tuple[ResidentBuildRecipe, ...]]:
    return _compile_deepseek_v4_layer_plan(
        contract, layer_id=layer_id, ratio=128, model_id=model_id,
        revision=revision, tokenizer_sha256=tokenizer_sha256,
        positions=positions)


def _compose_deepseek_v4_prefix(
    contract: DeepseekV4TextContract,
    parts: list[tuple[dict[str, object], tuple[ResidentBuildRecipe, ...]]],
    variant: str,
) -> tuple[dict[str, object], tuple[ResidentBuildRecipe, ...]]:
    """Compose already-validated consecutive layer Plans."""
    _require(2 <= len(parts) <= contract.num_hidden_layers,
             "V4 prefix length differs")
    last = len(parts) - 1
    plan = deepcopy(parts[0][0])
    buffers: list[dict[str, object]] = []
    nodes: list[dict[str, object]] = []
    operands: list[dict[str, object]] = []
    operand_by_id: dict[str, dict[str, object]] = {}
    domains: list[dict[str, object]] = []
    mappings: list[dict[str, str]] = []

    for layer, (part, _recipes) in enumerate(parts):
        mapping: dict[str, str] = {}
        for source in part["buffers"]:
            old = source["buffer_id"]
            if old == "input.token_id":
                new = old
            elif old == "input.hidden":
                new = old if layer == 0 else f"activation.layers.{layer - 1}.output"
            elif old == "output.layer":
                new = "output.layer" if layer == last else f"activation.layers.{layer}.output"
            elif old == "output.routed":
                new = "output.routed" if layer == last else f"activation.layers.{layer}.routed"
            elif old == "output.route_ids":
                new = "output.route_ids" if layer == last else f"activation.layers.{layer}.route_ids"
            else:
                new = f"layers.{layer}.{old}"
            mapping[old] = new
            if (layer > 0 and old in {"input.hidden", "input.token_id"}):
                continue
            value = deepcopy(source)
            value["buffer_id"] = new
            if layer < last and old in {"output.layer", "output.routed",
                                        "output.route_ids"}:
                value.update(storage="scratch", initialization="undefined")
            buffers.append(value)
        mappings.append(mapping)

        for source in part["nodes"]:
            value = deepcopy(source)
            value["inputs"] = [mapping[item] for item in source["inputs"]]
            value["outputs"] = [mapping[item] for item in source["outputs"]]
            value["mutable_state"] = [mapping[item]
                                      for item in source["mutable_state"]]
            if layer > 0 and source["node_id"] == f"layer.{layer}.prepare":
                value["dependencies"] = [f"layer.{layer - 1}.finish"]
            nodes.append(value)
        for source in part["resident_operands"]:
            value = deepcopy(source)
            identifier = value["view_id"]
            if identifier in operand_by_id:
                _require(operand_by_id[identifier] == value,
                         "V4 shared Resident operand differs")
            else:
                operand_by_id[identifier] = value
                operands.append(value)
        for source in part["routed_domains"]:
            value = deepcopy(source)
            value["route_ids_buffer"] = mapping[source["route_ids_buffer"]]
            value["route_weights_buffer"] = mapping[source["route_weights_buffer"]]
            domains.append(value)

    producers: dict[str, int] = {}
    consumers = {item["buffer_id"]: [] for item in buffers}
    for index, node in enumerate(nodes):
        for value in node["outputs"]:
            producers[value] = index
        for value in [*node["inputs"], *node["mutable_state"]]:
            consumers[value].append(index)
    outputs = {"final_hidden_buffer": mappings[last]["output.layer"],
               "logits_buffer": mappings[last]["output.routed"],
               "greedy_token_buffer": mappings[last]["output.route_ids"]}
    for value in outputs.values():
        consumers[value].append(len(nodes))
    for item in buffers:
        identifier = item["buffer_id"]
        start = (0 if item["storage"] in {"input", "session-state"}
                 else producers[identifier])
        item["live_from"] = start
        item["live_through"] = max([start, *consumers[identifier]])

    graph = {"config_canonical_sha256": contract.config_canonical_sha256,
             "provider_contract": {"execution_topology": "bounded-single-owner-v1",
                                   "future_remote_adapter": "ExpertStorePort"},
             "buffers": buffers, "resident_operands": operands,
             "nodes": nodes, "routed_domains": domains}
    plan.update(buffers=buffers, resident_operands=operands, nodes=nodes,
                routed_domains=domains, outputs=outputs)
    plan["limits"]["max_positions"] = min(
        int(part[0]["limits"]["max_positions"]) for part in parts)
    plan["identity"]["graph_variant"] = variant
    plan["identity"]["graph_sha256"] = hashlib.sha256(json.dumps(
        graph, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode()).hexdigest()
    validation = validate_model_plan(plan)
    expected_resident = len(operands)
    _require((validation.node_count, validation.routed_domain_count,
              validation.resident_operand_count) ==
             (6 * len(parts), len(parts), expected_resident),
             "V4 prefix Plan closure differs")
    recipes_by_id: dict[str, ResidentBuildRecipe] = {}
    for _part, values in parts:
        for recipe in values:
            if recipe.recipe_id in recipes_by_id:
                _require(recipes_by_id[recipe.recipe_id] == recipe,
                         "V4 shared Resident recipe differs")
            else:
                recipes_by_id[recipe.recipe_id] = recipe
    return plan, tuple(recipes_by_id.values())


def compile_deepseek_v4_window_prefix2_plan(
    contract: DeepseekV4TextContract,
    *,
    model_id: str = "deepseek-ai/DeepSeek-V4-Flash-0731",
    revision: str = "official-0731",
    tokenizer_sha256: str = "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf",
) -> tuple[dict[str, object], tuple[ResidentBuildRecipe, ...]]:
    parts = [compile_deepseek_v4_window_layer_plan(
        contract, layer_id=layer, model_id=model_id, revision=revision,
        tokenizer_sha256=tokenizer_sha256) for layer in (0, 1)]
    return _compose_deepseek_v4_prefix(
        contract, parts, "deepseek-v4-window-prefix2-c1-p16-exact")


def compile_deepseek_v4_hash_prefix3_plan(
    contract: DeepseekV4TextContract,
    *,
    model_id: str = "deepseek-ai/DeepSeek-V4-Flash-0731",
    revision: str = "official-0731",
    tokenizer_sha256: str = "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf",
) -> tuple[dict[str, object], tuple[ResidentBuildRecipe, ...]]:
    parts = [compile_deepseek_v4_window_layer_plan(
        contract, layer_id=layer, model_id=model_id, revision=revision,
        tokenizer_sha256=tokenizer_sha256) for layer in (0, 1)]
    parts.append(compile_deepseek_v4_ratio4_layer_plan(
        contract, layer_id=2, model_id=model_id, revision=revision,
        tokenizer_sha256=tokenizer_sha256))
    return _compose_deepseek_v4_prefix(
        contract, parts, "deepseek-v4-hash-prefix3-c1-p16-exact")


def compile_deepseek_v4_prefix4_plan(
    contract: DeepseekV4TextContract,
    *,
    model_id: str = "deepseek-ai/DeepSeek-V4-Flash-0731",
    revision: str = "official-0731",
    tokenizer_sha256: str = "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf",
) -> tuple[dict[str, object], tuple[ResidentBuildRecipe, ...]]:
    parts = [compile_deepseek_v4_window_layer_plan(
        contract, layer_id=layer, model_id=model_id, revision=revision,
        tokenizer_sha256=tokenizer_sha256) for layer in (0, 1)]
    parts.append(compile_deepseek_v4_ratio4_layer_plan(
        contract, layer_id=2, model_id=model_id, revision=revision,
        tokenizer_sha256=tokenizer_sha256))
    parts.append(compile_deepseek_v4_ratio128_layer_plan(
        contract, layer_id=3, model_id=model_id, revision=revision,
        tokenizer_sha256=tokenizer_sha256))
    return _compose_deepseek_v4_prefix(
        contract, parts, "deepseek-v4-prefix4-c1-p16-exact")


def compile_deepseek_v4_text_plan(
    contract: DeepseekV4TextContract,
    *,
    model_id: str = "deepseek-ai/DeepSeek-V4-Flash-0731",
    revision: str = "official-0731",
    tokenizer_sha256: str = "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf",
    positions: int | None = None,
) -> tuple[dict[str, object], tuple[ResidentBuildRecipe, ...]]:
    """Compile the complete detected text schedule, including token endcaps."""
    compilers = {
        0: compile_deepseek_v4_window_layer_plan,
        4: compile_deepseek_v4_ratio4_layer_plan,
        128: compile_deepseek_v4_ratio128_layer_plan,
    }
    parts = [compilers[ratio](
        contract, layer_id=layer, model_id=model_id, revision=revision,
        tokenizer_sha256=tokenizer_sha256, positions=positions)
             for layer, ratio in enumerate(contract.compress_ratios)]
    plan, recipes = _compose_deepseek_v4_prefix(
        contract, parts,
        f"deepseek-v4-text-c1-p{16 if positions is None else positions}-exact")

    global_roles = {
        item.role: item.tensor for item in contract.source_tensors
        if item.layer_id is None
    }
    _require(set(global_roles) == {
        "embedding.weight", "hc_head.fn", "hc_head.scale", "hc_head.base",
        "final_norm.weight", "lm_head.weight",
    }, "V4 text endcap source closure differs")
    endcap_views: list[dict[str, object]] = []
    endcap_recipes: list[ResidentBuildRecipe] = []

    def endcap_view(role: str, *, fp32: bool = False) -> str:
        source = global_roles[role]
        source_dtype = _DTYPE[source.dtype][0]
        _require(not fp32 or source_dtype == "bf16",
                 "V4 text endcap promotion source differs")
        identifier = "resident." + source.name + ("_fp32" if fp32 else "")
        dtype = "fp32" if fp32 else source_dtype
        width = {"bf16": 2, "fp32": 4}[dtype]
        endcap_views.append({
            "view_id": identifier, "dtype": dtype, "element_bytes": width,
            "shape": list(source.shape),
            "element_strides": [math.prod(source.shape[index + 1:])
                                for index in range(len(source.shape))],
            "bytes": math.prod(source.shape) * width,
        })
        endcap_recipes.append(ResidentBuildRecipe(
            identifier, "bf16-to-fp32" if fp32 else "identity",
            (identifier,), (source,)))
        return identifier

    embedding = endcap_view("embedding.weight")
    head_fn = endcap_view("hc_head.fn")
    head_scale = endcap_view("hc_head.scale")
    head_base = endcap_view("hc_head.base")
    final_gamma = endcap_view("final_norm.weight")
    lm_head = endcap_view("lm_head.weight", fp32=True)

    last = contract.num_hidden_layers - 1
    renamed = {
        "input.hidden": "activation.embedding",
        "output.layer": f"activation.layers.{last}.output",
        "output.routed": f"activation.layers.{last}.routed",
        "output.route_ids": f"activation.layers.{last}.route_ids",
    }
    for item in plan["buffers"]:
        old = item["buffer_id"]
        if old in renamed:
            item["buffer_id"] = renamed[old]
            item.update(storage="scratch", initialization="undefined")
    for node in plan["nodes"]:
        for field in ("inputs", "outputs", "mutable_state"):
            node[field] = [renamed.get(value, value) for value in node[field]]
    for domain in plan["routed_domains"]:
        domain["route_ids_buffer"] = renamed.get(
            domain["route_ids_buffer"], domain["route_ids_buffer"])
        domain["route_weights_buffer"] = renamed.get(
            domain["route_weights_buffer"], domain["route_weights_buffer"])

    def output_buffer(identifier: str, dtype: str, shape: tuple[int, ...]):
        width = {"bf16": 2, "fp32": 4, "int64": 8}[dtype]
        return {
            "buffer_id": identifier, "dtype": dtype, "element_bytes": width,
            "shape": list(shape),
            "element_strides": [math.prod(shape[index + 1:])
                                for index in range(len(shape))],
            "bytes": math.prod(shape) * width, "storage": "output",
            "alignment": 256, "live_from": 0, "live_through": 0,
            "initialization": "undefined",
        }

    final_hidden = "output.final_hidden"
    logits = "output.logits"
    greedy = "output.greedy_token"
    plan["buffers"].extend([
        output_buffer(final_hidden, "bf16", (1, contract.hidden_size)),
        output_buffer(logits, "fp32", (1, contract.vocab_size)),
        output_buffer(greedy, "int64", (1,)),
    ])
    embedding_node = {
        "node_id": "embedding", "node_kind": "resident",
        "operation_id": "embedding",
        "kernel_id": "deepseek_v4.embedding_expand.v1",
        "kernel_plugin_abi": 1, "dependencies": [],
        "inputs": ["input.token_id"], "outputs": [renamed["input.hidden"]],
        "mutable_state": [], "resident_views": [embedding],
        "workspace_bytes": 0, "workspace_alignment": 256,
    }
    plan["nodes"][0]["dependencies"] = ["embedding"]
    plan["nodes"] = [embedding_node, *plan["nodes"], {
        "node_id": "final_norm", "node_kind": "resident",
        "operation_id": "final_norm", "kernel_id": "deepseek_v4.final_norm.v1",
        "kernel_plugin_abi": 1, "dependencies": [f"layer.{last}.finish"],
        "inputs": [renamed["output.layer"]], "outputs": [final_hidden],
        "mutable_state": [],
        "resident_views": [head_fn, head_scale, head_base, final_gamma],
        "workspace_bytes": 4_451_840, "workspace_alignment": 256,
    }, {
        "node_id": "lm_head", "node_kind": "resident",
        "operation_id": "lm_head", "kernel_id": "deepseek_v4.lm_head.v1",
        "kernel_plugin_abi": 1, "dependencies": ["final_norm"],
        "inputs": [final_hidden], "outputs": [logits], "mutable_state": [],
        "resident_views": [lm_head], "workspace_bytes": 4_451_840,
        "workspace_alignment": 256,
    }, {
        "node_id": "greedy", "node_kind": "resident",
        "operation_id": "greedy", "kernel_id": "deepseek_v4.greedy_argmax.v1",
        "kernel_plugin_abi": 1, "dependencies": ["lm_head"],
        "inputs": [logits], "outputs": [greedy], "mutable_state": [],
        "resident_views": [], "workspace_bytes": 0,
        "workspace_alignment": 256,
    }]
    plan["resident_operands"].extend(endcap_views)
    plan["outputs"] = {
        "final_hidden_buffer": final_hidden,
        "logits_buffer": logits,
        "greedy_token_buffer": greedy,
    }

    producers: dict[str, int] = {}
    consumers = {item["buffer_id"]: [] for item in plan["buffers"]}
    for index, node in enumerate(plan["nodes"]):
        for value in node["outputs"]:
            producers[value] = index
        for value in [*node["inputs"], *node["mutable_state"]]:
            consumers[value].append(index)
    for value in plan["outputs"].values():
        consumers[value].append(len(plan["nodes"]))
    for item in plan["buffers"]:
        identifier = item["buffer_id"]
        start = (0 if item["storage"] in {"input", "session-state"}
                 else producers[identifier])
        item["live_from"] = start
        item["live_through"] = max([start, *consumers[identifier]])

    graph = {
        "config_canonical_sha256": contract.config_canonical_sha256,
        "provider_contract": {"execution_topology": "bounded-single-owner-v1",
                              "future_remote_adapter": "ExpertStorePort"},
        "buffers": plan["buffers"],
        "resident_operands": plan["resident_operands"],
        "nodes": plan["nodes"], "routed_domains": plan["routed_domains"],
    }
    plan["identity"]["graph_sha256"] = hashlib.sha256(json.dumps(
        graph, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode()).hexdigest()
    validation = validate_model_plan(plan)
    _require((validation.node_count, validation.routed_domain_count,
              validation.resident_operand_count) ==
             (6 * contract.num_hidden_layers + 4,
              contract.num_hidden_layers, len(plan["resident_operands"])),
             "V4 complete text Plan closure differs")
    return plan, tuple([*recipes, *endcap_recipes])


def specialize_deepseek_v4_tp2_shared(
    contract: DeepseekV4TextContract,
    plan: dict[str, object],
    recipes: tuple[ResidentBuildRecipe, ...],
) -> tuple[dict[str, object], tuple[ResidentBuildRecipe, ...]]:
    """Freeze shared-Expert operands in rank-major TP2 execution layout."""
    _require(isinstance(contract, DeepseekV4TextContract),
             "V4 TP2 specialization requires its detected source contract")
    result = deepcopy(plan)
    shared_nodes = [node for node in result["nodes"]
                    if str(node["operation_id"]).endswith(".shared")]
    combine_nodes = [node for node in result["nodes"]
                     if str(node["operation_id"]).endswith(".ffn_combine")]
    _require(shared_nodes and all(
        node["kernel_id"] == "deepseek_v4.fp8_shared_expert.v1"
        for node in shared_nodes), "V4 TP2 shared node closure differs")
    _require(len(combine_nodes) == len(shared_nodes) and all(
        node["kernel_id"] == "deepseek_v4.ffn_combine.v1"
        for node in combine_nodes), "V4 TP2 combine node closure differs")
    for node in shared_nodes:
        node["kernel_id"] = "deepseek_v4.fp8_shared_expert_tp2.v1"
    for node in combine_nodes:
        node["kernel_id"] = "deepseek_v4.ffn_combine_tp2.v1"

    layouts = {
        ".ffn.shared_experts.w1.weight": (2, 1024, 4096),
        ".ffn.shared_experts.w1.scale": (2, 8, 32),
        ".ffn.shared_experts.w2.weight": (2, 4096, 1024),
        ".ffn.shared_experts.w2.scale": (2, 32, 8),
        ".ffn.shared_experts.w3.weight": (2, 1024, 4096),
        ".ffn.shared_experts.w3.scale": (2, 8, 32),
    }
    specialized: set[str] = set()
    for operand in result["resident_operands"]:
        identifier = str(operand["view_id"])
        shape = next((value for suffix, value in layouts.items()
                      if identifier.endswith(suffix)), None)
        if shape is None:
            continue
        operand["shape"] = list(shape)
        operand["element_strides"] = [math.prod(shape[index + 1:])
                                      for index in range(len(shape))]
        specialized.add(identifier)
    _require(len(specialized) == 6 * len(shared_nodes),
             "V4 TP2 shared operand closure differs")

    compiled: list[ResidentBuildRecipe] = []
    for recipe in recipes:
        if recipe.recipe_id not in specialized:
            compiled.append(recipe)
            continue
        _require(recipe.view_ids == (recipe.recipe_id,) and
                 len(recipe.sources) == 1,
                 "V4 TP2 shared recipe closure differs")
        transform = ("tp2-column-shards"
                     if recipe.recipe_id.endswith(("w2.weight", "w2.scale"))
                     else "identity")
        compiled.append(ResidentBuildRecipe(
            recipe.recipe_id, transform, recipe.view_ids, recipe.sources))

    identity = result["identity"]
    variant = str(identity["graph_variant"])
    _require(not variant.endswith("-tp2"),
             "V4 Plan is already TP2-specialized")
    identity["graph_variant"] = variant + "-tp2-local-ffn-reduce"
    graph = {
        "config_canonical_sha256": contract.config_canonical_sha256,
        "provider_contract": {"execution_topology": "tensor-parallel-2-v1",
                              "future_remote_adapter": "ExpertStorePort"},
        "buffers": result["buffers"],
        "resident_operands": result["resident_operands"],
        "nodes": result["nodes"], "routed_domains": result["routed_domains"],
    }
    identity["graph_sha256"] = hashlib.sha256(json.dumps(
        graph, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode()).hexdigest()
    validate_model_plan(result)
    return result, tuple(compiled)


def specialize_deepseek_v4_bf16_projections(
    plan: dict[str, object], recipes: tuple[ResidentBuildRecipe, ...],
) -> tuple[dict[str, object], tuple[ResidentBuildRecipe, ...]]:
    """Keep checkpoint BF16 projection weights narrow; accumulate/output FP32.

    Router and HC operands are deliberately unchanged. This is a new physical
    Package identity, not an in-place edit of an already bound Package.
    """
    validate_model_plan(plan)
    result = deepcopy(plan)
    by_id = {recipe.recipe_id: recipe for recipe in recipes}
    renamed = {}
    for view in result["resident_operands"]:
        old = view["view_id"]
        if not (old == "resident.head.weight_fp32" or old.endswith((
                ".compressor.wkv.weight_fp32", ".compressor.wgate.weight_fp32"))):
            continue
        recipe = by_id.get(old)
        _require(recipe is not None and recipe.transform_id == "bf16-to-fp32" and
                 recipe.view_ids == (old,) and len(recipe.sources) == 1 and
                 recipe.sources[0].dtype == "BF16" and
                 "resident." + recipe.sources[0].name + "_fp32" == old and
                 list(recipe.sources[0].shape) == view["shape"] and
                 view["dtype"] == "fp32" and view["element_bytes"] == 4 and
                 view["bytes"] == 4 * math.prod(view["shape"]),
                 "V4 BF16 projection source/operand closure differs")
        new = old.removesuffix("_fp32")
        renamed[old] = new
        view.update(view_id=new, dtype="bf16", element_bytes=2, bytes=view["bytes"] // 2)
    _require(renamed, "V4 Plan has no promoted projection weights")
    for node in result["nodes"]:
        node["resident_views"] = [renamed.get(name, name) for name in node["resident_views"]]
    compiled = tuple(
        ResidentBuildRecipe(renamed[recipe.recipe_id], "identity",
                            (renamed[recipe.recipe_id],), recipe.sources)
        if recipe.recipe_id in renamed else recipe for recipe in recipes)
    identity = result["identity"]
    identity["graph_variant"] += "-bf16-projections"
    graph = {"parent_graph_sha256": plan["identity"]["graph_sha256"],
             "projection_contract": "checkpoint-bf16-fp32-output-v1",
             "buffers": result["buffers"], "resident_operands": result["resident_operands"],
             "nodes": result["nodes"], "routed_domains": result["routed_domains"]}
    identity["graph_sha256"] = hashlib.sha256(json.dumps(
        graph, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    validate_model_plan(result)
    return result, compiled


def specialize_deepseek_v4_fp8_woa_tp2(
    plan: dict[str, object], recipes: tuple[ResidentBuildRecipe, ...],
    *, row_parallel_wob: bool = False,
) -> tuple[dict[str, object], tuple[ResidentBuildRecipe, ...]]:
    """Select the admitted serving WO-A precision/layout, not the BF16 Oracle.

    Default isolates WO-A. The optional admitted row-parallel WO-B branch
    removes its intermediate collective, without changing Generic Runtime.
    """
    validate_model_plan(plan)
    result = deepcopy(plan)
    by_id = {r.recipe_id: r for r in recipes}
    views = {v["view_id"]: v for v in result["resident_operands"]}
    compiled = dict(by_id)
    nodes = [n for n in result["nodes"] if n["operation_id"].endswith(".prepare")]
    _require(nodes and any(n["kernel_id"] == "deepseek_v4.fp8_shared_expert_tp2.v1"
                          for n in result["nodes"]), "WO-A requires a TP2 layer Plan")
    for node in nodes:
        family = {"deepseek_v4.window_prepare_c1.v1": "window",
                  "deepseek_v4.ratio4_prepare_c1.v1": "ratio4",
                  "deepseek_v4.ratio128_prepare_c1.v1": "ratio128"}.get(node["kernel_id"])
        _require(family is not None, "WO-A prepare provider is unsupported or already selected")
        old = node["resident_views"][13]
        recipe = compiled.pop(old)
        _require(recipe.transform_id == "wo-a-dequant-bf16" and
                 len(recipe.sources) == 2 and recipe.view_ids == (old,) and
                 [s.dtype for s in recipe.sources] == ["F8_E4M3", "F8_E8M0"] and
                 [s.shape for s in recipe.sources] == [(8192, 4096), (64, 32)],
                 "WO-A source family differs")
        weight, scale = recipe.sources
        new = "resident." + weight.name
        view = views[old]
        view.update(view_id=new, dtype="fp8_e4m3", element_bytes=1,
                    shape=[8, 1024, 4096], element_strides=[4194304, 4096, 1], bytes=33554432)
        node["resident_views"][13] = new
        compiled[new] = ResidentBuildRecipe(new, "identity", (new,), (weight,))
        scales = "resident." + scale.name + "_deepgemm"
        result["resident_operands"].append({
            "view_id": scales, "dtype": "int32", "element_bytes": 4,
            "shape": [8, 1024, 8], "element_strides": [8192, 1, 1024], "bytes": 262144})
        compiled[scales] = ResidentBuildRecipe(scales, "wo-a-scale-deepgemm", (scales,), (scale,))
        # 128 rows cover the legacy p16/p128 graphs; a p256 Plan needs 256; a
        # long-context Plan one row per position, with a single YaRN table for
        # both compressed families.
        capacity = int(plan["limits"]["max_positions"])
        long_context = _long_capacity(capacity)
        rows = capacity if long_context else 256 if capacity > 128 else 128
        table_family = ("yarn" if long_context and family != "window" else family)
        rotary = f"resident.deepseek_v4.{table_family}_cos_sin_p{rows}"
        if rotary not in compiled:
            result["resident_operands"].append({
                "view_id": rotary, "dtype": "fp32", "element_bytes": 4,
                "shape": [rows, 64], "element_strides": [64, 1], "bytes": rows * 256})
            compiled[rotary] = ResidentBuildRecipe(
                rotary, f"{table_family}-cos-sin-p{rows}", (rotary,), ())
        node["resident_views"].extend([scales, rotary])
        if row_parallel_wob:
            for index, suffix, dtype, shape, strides, size, transform in (
                (14, "weight_tp2", "fp8_e4m3", [2,4096,4096], [16777216,4096,1],
                 33554432, "tp2-column-shards"),
                (15, "scale_deepgemm_tp2", "int32", [2,4096,8], [32768,1,4096],
                 262144, "wo-b-scale-deepgemm-tp2"),
            ):
                old_wob = node["resident_views"][index]
                recipe_wob = compiled.pop(old_wob)
                _require(recipe_wob.transform_id == "identity" and
                         len(recipe_wob.sources) == 1 and recipe_wob.view_ids == (old_wob,) and
                         recipe_wob.sources[0].shape == ((4096,8192) if index == 14 else (32,64)) and
                         recipe_wob.sources[0].dtype == ("F8_E4M3" if index == 14 else "F8_E8M0"),
                         "WO-B source family differs")
                name = old_wob.rsplit(".", 1)[0] + "." + suffix
                views[old_wob].update(view_id=name, dtype=dtype,
                    element_bytes=1 if index == 14 else 4, shape=shape,
                    element_strides=strides, bytes=size)
                compiled[name] = ResidentBuildRecipe(name, transform, (name,), recipe_wob.sources)
                node["resident_views"][index] = name
        provider = "wo" if row_parallel_wob else "woa"
        node["kernel_id"] = f"deepseek_v4.{family}_prepare_c1_fp8_{provider}_tp2.v1"
    result["identity"]["graph_variant"] += f"-fp8-{provider}-tp2"
    graph = {"parent_graph_sha256": plan["identity"]["graph_sha256"],
             "provider": f"serving-fp8-{provider}-tp2-v1",
             "resident_operands": result["resident_operands"], "nodes": result["nodes"]}
    result["identity"]["graph_sha256"] = hashlib.sha256(json.dumps(
        graph, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    validate_model_plan(result)
    return result, tuple(compiled[v["view_id"]] for v in result["resident_operands"])


_FUSED_QKV_A_KERNELS = {
    f"deepseek_v4.{family}_prepare_c1_fp8_wo_tp2.v1":
        f"deepseek_v4.{family}_prepare_c1_fp8_wo_qkva_tp2.v1"
    for family in ("window", "ratio4", "ratio128")
}


_BF16_ROUTED_COMBINE = "deepseek_v4.ffn_combine_tp2_bf16.v1"
_LOCAL_ARGMAX_KERNELS = {
    "deepseek_v4.lm_head.v1": "deepseek_v4.lm_head_local_argmax.v1",
    "deepseek_v4.greedy_argmax.v1": "deepseek_v4.greedy_from_local.v1",
}


def _rehash_deepseek_v4_plan(plan: dict[str, object], parent: dict[str, object],
                             suffix: str, provider: str) -> None:
    identity = plan["identity"]
    identity["graph_variant"] += suffix
    graph = {"parent_graph_sha256": parent["identity"]["graph_sha256"],
             "provider": provider, "buffers": plan["buffers"],
             "resident_operands": plan["resident_operands"],
             "nodes": plan["nodes"], "routed_domains": plan["routed_domains"]}
    identity["graph_sha256"] = hashlib.sha256(json.dumps(
        graph, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def specialize_deepseek_v4_bf16_routed_output(
    plan: dict[str, object], recipes: tuple[ResidentBuildRecipe, ...],
) -> tuple[dict[str, object], tuple[ResidentBuildRecipe, ...]]:
    """Keep the B12X routed partial in BF16 instead of widening it to FP32.

    The packed TP kernel already produces BF16; the local FFN combine widens
    each element losslessly before the FP32 add, so every output bit is the
    same as with the FP32 buffer. Requires the fused-projection serving Plan.
    """
    validate_model_plan(plan)
    result = deepcopy(plan)
    buffers = {item["buffer_id"]: item for item in result["buffers"]}
    combines = [node for node in result["nodes"]
                if str(node["operation_id"]).endswith(".ffn_combine")]
    prepares = [node for node in result["nodes"]
                if str(node["operation_id"]).endswith(".prepare")]
    _require(combines and len(combines) == len(prepares) and
             all(node["kernel_id"] == "deepseek_v4.ffn_combine_tp2.v1"
                 for node in combines) and
             all(node["kernel_id"] in _FUSED_QKV_A_KERNELS.values()
                 for node in prepares),
             "V4 BF16 routed output requires the fused-projection TP2 Plan")
    routed_ids: list[str] = []
    for node in combines:
        node["kernel_id"] = _BF16_ROUTED_COMBINE
        routed_ids.append(node["inputs"][0])
    experts = [node for node in result["nodes"] if node["node_kind"] == "routed-expert"]
    _require(len(experts) == len(combines) and
             [node["outputs"][0] for node in experts] == routed_ids,
             "V4 routed output/combine closure differs")
    for identifier in routed_ids:
        item = buffers[identifier]
        _require(item["dtype"] == "fp32" and item["shape"] == [1, 4096] and
                 item["bytes"] == 4 * 4096, "V4 routed buffer differs")
        item.update(dtype="bf16", element_bytes=2, bytes=2 * 4096)
    _rehash_deepseek_v4_plan(result, plan, "-bf16-routed",
                             "bf16-routed-partial-tp2-v1")
    validate_model_plan(result)
    return result, recipes


def specialize_deepseek_v4_local_argmax(
    plan: dict[str, object], recipes: tuple[ResidentBuildRecipe, ...],
) -> tuple[dict[str, object], tuple[ResidentBuildRecipe, ...]]:
    """Reduce (max, index) per vocab shard instead of all-reducing FP32 logits.

    Text Plan and TP2 only. The logits buffer keeps its declared shape, but
    under this variant only its first four floats are defined after lm_head.
    """
    validate_model_plan(plan)
    result = deepcopy(plan)
    by_op = {node["operation_id"]: node for node in result["nodes"]}
    _require("lm_head" in by_op and "greedy" in by_op and
             "-tp2-local-ffn-reduce" in str(result["identity"]["graph_variant"]) and
             by_op["lm_head"]["kernel_id"] in _LOCAL_ARGMAX_KERNELS and
             by_op["greedy"]["kernel_id"] in _LOCAL_ARGMAX_KERNELS,
             "V4 local argmax requires the TP2 text Plan")
    for name in ("lm_head", "greedy"):
        by_op[name]["kernel_id"] = _LOCAL_ARGMAX_KERNELS[by_op[name]["kernel_id"]]
    _rehash_deepseek_v4_plan(result, plan, "-local-argmax",
                             "local-vocab-argmax-tp2-v1")
    validate_model_plan(result)
    return result, recipes


def specialize_deepseek_v4_fused_input_projections(
    plan: dict[str, object], recipes: tuple[ResidentBuildRecipe, ...],
) -> tuple[dict[str, object], tuple[ResidentBuildRecipe, ...]]:
    """Launch each same-input FP8 projection pair once without changing a bit.

    Shared gate/up become one rank-major ``[w1_r; w3_r]`` view for a single
    N=2048 launch. WQ-A/WKV keep their operand slots; WKV rows and scales are
    placed directly after WQ-A so the Plugin can verify adjacency and issue a
    single N=1536 launch. Every output row keeps its original K reduction.
    """
    validate_model_plan(plan)
    result = deepcopy(plan)
    by_id = {recipe.recipe_id: recipe for recipe in recipes}
    views = {view["view_id"]: view for view in result["resident_operands"]}
    _require(len(by_id) == len(recipes) and
             all(recipe.view_ids == (recipe.recipe_id,) for recipe in recipes) and
             list(by_id) == list(views),
             "V4 fused projection recipe closure differs")
    shared_nodes = [node for node in result["nodes"]
                    if node["kernel_id"] == "deepseek_v4.fp8_shared_expert_tp2.v1"]
    prepare_nodes = [node for node in result["nodes"]
                     if str(node["operation_id"]).endswith(".prepare")]
    _require(shared_nodes and len(shared_nodes) == len(prepare_nodes) and
             all(node["kernel_id"] in _FUSED_QKV_A_KERNELS for node in prepare_nodes),
             "V4 fused projections require the serving TP2 WO Plan")
    replaced: dict[str, tuple[dict[str, object], ResidentBuildRecipe]] = {}
    removed: set[str] = set()
    for node in shared_nodes:
        w1, s1, w2, s2, w3, s3 = node["resident_views"]
        fused = []
        for gate, up, suffix, shape, dtype, source_dtype in (
                (w1, w3, "weight", (2, 2048, 4096), "fp8_e4m3", "F8_E4M3"),
                (s1, s3, "scale", (2, 16, 32), "uint8", "F8_E8M0")):
            gate_recipe, up_recipe = by_id[gate], by_id[up]
            half = [shape[0], shape[1] // 2, shape[2]]
            _require(gate.endswith(f"shared_experts.w1.{suffix}") and
                     up.endswith(f"shared_experts.w3.{suffix}") and
                     gate_recipe.transform_id == up_recipe.transform_id == "identity" and
                     len(gate_recipe.sources) == len(up_recipe.sources) == 1 and
                     gate_recipe.sources[0].shape == up_recipe.sources[0].shape ==
                     (shape[1], shape[2]) and
                     gate_recipe.sources[0].dtype == up_recipe.sources[0].dtype ==
                     source_dtype and views[gate]["shape"] == views[up]["shape"] == half,
                     "V4 shared gate/up source family differs")
            identifier = gate.removesuffix(f"w1.{suffix}") + f"w13.{suffix}_tp2"
            replaced[gate] = (
                {"view_id": identifier, "dtype": dtype, "element_bytes": 1,
                 "shape": list(shape),
                 "element_strides": [shape[1] * shape[2], shape[2], 1],
                 "bytes": math.prod(shape)},
                ResidentBuildRecipe(identifier, "tp2-gate-up-rows", (identifier,),
                                    (gate_recipe.sources[0], up_recipe.sources[0])))
            removed.add(up)
            fused.append(identifier)
        node["resident_views"] = [fused[0], fused[1], w2, s2]
        node["kernel_id"] = "deepseek_v4.fp8_shared_expert_tp2_w13.v1"
    follows: dict[str, str] = {}
    for node in prepare_nodes:
        resident = node["resident_views"]
        _require(resident[4].endswith("attn.wq_a.weight") and
                 resident[5].endswith("attn.wq_a.scale") and
                 resident[9].endswith("attn.wkv.weight") and
                 resident[10].endswith("attn.wkv.scale") and
                 [views[resident[index]]["shape"] for index in (4, 5, 9, 10)] ==
                 [[1024, 4096], [8, 32], [512, 4096], [4, 32]] and
                 all(by_id[resident[index]].transform_id == "identity"
                     for index in (4, 5, 9, 10)),
                 "V4 WQ-A/WKV operand family differs")
        follows[resident[4]] = resident[9]
        follows[resident[5]] = resident[10]
        node["kernel_id"] = _FUSED_QKV_A_KERNELS[node["kernel_id"]]
    moved = set(follows.values())
    operands: list[dict[str, object]] = []
    compiled: list[ResidentBuildRecipe] = []
    for view in result["resident_operands"]:
        identifier = view["view_id"]
        if identifier in removed or identifier in moved:
            continue
        if identifier in replaced:
            fused_view, recipe = replaced[identifier]
            operands.append(fused_view)
            compiled.append(recipe)
            continue
        operands.append(view)
        compiled.append(by_id[identifier])
        if identifier in follows:
            operands.append(views[follows[identifier]])
            compiled.append(by_id[follows[identifier]])
    result["resident_operands"] = operands
    identity = result["identity"]
    identity["graph_variant"] += "-fused-input-projections"
    graph = {"parent_graph_sha256": plan["identity"]["graph_sha256"],
             "provider": "fused-same-input-fp8-projections-tp2-v1",
             "resident_operands": operands, "nodes": result["nodes"]}
    identity["graph_sha256"] = hashlib.sha256(json.dumps(
        graph, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    validate_model_plan(result)
    return result, tuple(compiled)


def _relive_buffers(result: dict[str, object]) -> None:
    """Recompute buffer liveness after a schedule-only reorder."""
    reordered = result["nodes"]
    producers: dict[str, int] = {}
    consumers = {item["buffer_id"]: [] for item in result["buffers"]}
    for index, node in enumerate(reordered):
        for value in node["outputs"]:
            producers[value] = index
        for value in [*node["inputs"], *node["mutable_state"]]:
            consumers[value].append(index)
    for value in result["outputs"].values():
        consumers[value].append(len(reordered))
    for item in result["buffers"]:
        identifier = item["buffer_id"]
        start = (0 if item["storage"] in {"input", "session-state"}
                 else producers[identifier])
        item["live_from"] = start
        item["live_through"] = max([start, *consumers[identifier]])


def _reschedule_shared(
    plan: dict[str, object], *, before: str, suffix: str, schedule: str,
) -> dict[str, object]:
    validate_model_plan(plan)
    _require(not any(str(plan["identity"]["graph_variant"]).endswith(item)
                     for item in ("-shared-before-experts", "-shared-before-router")),
             "V4 Plan already schedules the shared FFN early")
    result = deepcopy(plan)
    nodes = result["nodes"]
    by_id = {node["node_id"]: node for node in nodes}
    prefixes = [node["node_id"].removesuffix(".experts")
                for node in nodes if str(node["node_id"]).endswith(".experts")]
    _require(prefixes, "V4 Plan has no routed Expert nodes")
    for prefix in prefixes:
        order = [nodes.index(by_id[f"{prefix}.{name}"])
                 for name in ("router", "experts", "shared", "ffn_combine")]
        _require(order == sorted(order) and order[2] == order[1] + 1 and
                 order[3] == order[2] + 1,
                 "V4 layer FFN node order differs")
    reordered: list[dict[str, object]] = []
    shared_ids = {f"{prefix}.shared" for prefix in prefixes}
    for node in nodes:
        node_id = str(node["node_id"])
        if node_id in shared_ids:
            continue
        if node_id.endswith(f".{before}"):
            prefix = node_id.removesuffix(f".{before}")
            shared = by_id[f"{prefix}.shared"]
            # The shared FFN only reads the layer input; the Router dependency was
            # an ordering artifact. Its producer (prepare) stays a dependency.
            shared["dependencies"] = [item for item in shared["dependencies"]
                                      if item != f"{prefix}.router"]
            reordered.append(shared)
        reordered.append(node)
    _require(len(reordered) == len(nodes), "V4 FFN reorder lost a node")
    result["nodes"] = reordered
    _relive_buffers(result)
    identity = result["identity"]
    identity["graph_variant"] += suffix
    graph = {"parent_graph_sha256": plan["identity"]["graph_sha256"],
             "schedule": schedule,
             "buffers": result["buffers"], "nodes": result["nodes"]}
    identity["graph_sha256"] = hashlib.sha256(json.dumps(
        graph, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    validate_model_plan(result)
    return result


def specialize_deepseek_v4_shared_before_experts(
    plan: dict[str, object], recipes: tuple[ResidentBuildRecipe, ...],
) -> tuple[dict[str, object], tuple[ResidentBuildRecipe, ...]]:
    """Issue each layer's shared FFN before its routed Experts.

    Kernels, operands and buffers are untouched; only the execution order and
    the derived liveness bookkeeping change. A Plugin may then fork the shared
    FFN onto a side stream while the Router runs and join it before the routed
    Expert launch, without ever overlapping the B12X kernel.
    """
    return _reschedule_shared(
        plan, before="experts", suffix="-shared-before-experts",
        schedule="shared-ffn-before-routed-experts-v1"), recipes


def specialize_deepseek_v4_shared_before_router(
    plan: dict[str, object], recipes: tuple[ResidentBuildRecipe, ...],
) -> tuple[dict[str, object], tuple[ResidentBuildRecipe, ...]]:
    """Issue each layer's shared FFN before its Router.

    Same schedule-only change as shared-before-experts, one node earlier: a
    Plugin that forks the shared FFN onto a side stream now overlaps it with
    the whole Router chain (and, if the fork is joined at the FFN combine, the
    routed Experts too).
    """
    return _reschedule_shared(
        plan, before="router", suffix="-shared-before-router",
        schedule="shared-ffn-before-router-v1"), recipes


_CONTIGUOUS_KV_ROWS = {"ratio4": 1152, "ratio128": 160}


def specialize_deepseek_v4_contiguous_kv(
    plan: dict[str, object], recipes: tuple[ResidentBuildRecipe, ...],
) -> tuple[dict[str, object], tuple[ResidentBuildRecipe, ...]]:
    """Keep window and compressed KV rows of one compressed layer in one state.

    Sparse attention reads rows only through its index list, so the Plugin can
    hand the session state straight to the kernel instead of copying window
    and compressed rows into workspace every token. Row contents, commit
    positions and the row limit passed to the kernel (1152 / 160) are unchanged;
    window layers keep their [128, 512] state. Resident operands are untouched.
    """
    validate_model_plan(plan)
    _require(not str(plan["identity"]["graph_variant"]).endswith("-contiguous-kv"),
             "V4 Plan already keeps contiguous KV state")
    result = deepcopy(plan)
    buffers = {view["buffer_id"]: view for view in result["buffers"]}
    removed: set[str] = set()
    families = 0
    for node in result["nodes"]:
        kernel = str(node["kernel_id"])
        family = ("ratio4" if ".ratio4_prepare_" in kernel else
                  "ratio128" if ".ratio128_prepare_" in kernel else None)
        if family is None:
            continue
        state = list(node["mutable_state"])
        compressed_index = 5 if family == "ratio4" else 3
        _require(len(state) == (7 if family == "ratio4" else 4) and
                 str(state[0]).endswith("state.window_kv") and
                 str(state[compressed_index]).endswith("state.compressed_kv"),
                 "V4 compressed layer state closure differs")
        window, compressed = buffers[state[0]], buffers[state[compressed_index]]
        capacity = int(plan["limits"]["max_positions"])
        long_rows = capacity // (4 if family == "ratio4" else 128)
        long_context = _long_capacity(capacity)
        _require(window["dtype"] == "bf16" and window["shape"] == [128, 512] and
                 window["storage"] == "session-state" and
                 window["initialization"] == "zero" and
                 compressed["dtype"] == "bf16" and
                 compressed["shape"] in (
                     [[long_rows, 512]] if long_context else
                     [[4, 512], [64, 512]] if family == "ratio4" else
                     [[1, 512], [2, 512]]) and
                 compressed["storage"] == "session-state",
                 "V4 KV state buffers differ")
        # Legacy rows keep 1152 / 160; long-context state holds the window
        # ring and every compressed row of the capacity.
        rows = 128 + long_rows if long_context else _CONTIGUOUS_KV_ROWS[family]
        window.update(shape=[rows, 512], element_strides=[512, 1], bytes=rows * 512 * 2)
        removed.add(str(state[compressed_index]))
        del state[compressed_index]
        node["mutable_state"] = state
        families += 1
    _require(families, "V4 Plan has no compressed-attention layer")
    for node in result["nodes"]:
        _require(not (removed & set(map(str, [*node["inputs"], *node["outputs"],
                                              *node["mutable_state"]]))),
                 "V4 compressed KV buffer has another consumer")
    result["buffers"] = [view for view in result["buffers"]
                         if view["buffer_id"] not in removed]
    identity = result["identity"]
    identity["graph_variant"] += "-contiguous-kv"
    graph = {"parent_graph_sha256": plan["identity"]["graph_sha256"],
             "provider": "contiguous-window-compressed-kv-state-v1",
             "buffers": result["buffers"], "nodes": result["nodes"]}
    identity["graph_sha256"] = hashlib.sha256(json.dumps(
        graph, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    validate_model_plan(result)
    return result, tuple(recipes)


@dataclass(frozen=True)
class DeepseekV4ResidentCompiler:
    recipes: dict[str, ResidentBuildRecipe]

    def __call__(self, recipe, sources):
        _require(self.recipes.get(recipe.recipe_id) == recipe,
                 "undeclared V4 FFN Resident recipe")
        rotary = re.fullmatch(r"(window|ratio4|ratio128|yarn)-cos-sin-p(\d+)",
                              recipe.transform_id)
        if rotary:
            rows = int(rotary.group(2))
            _require(len(recipe.view_ids) == 1 and not recipe.sources and not sources and
                     ((rotary.group(1) != "yarn" and rows in (128, 256)) or
                      (rotary.group(1) in ("yarn", "window") and _long_capacity(rows))),
                     "WO-A rotary recipe differs")
            import torch
            _require(torch.cuda.is_available(), "WO-A rotary Build requires CUDA")
            if rotary.group(1) == "window":
                f = 1.0 / (10000.0 ** (torch.arange(32, device="cuda").float() / 32))
                phase = torch.outer(torch.arange(rows, device="cuda").float(), f)
                table = torch.cat((phase.cos(), phase.sin()), -1).contiguous().cpu()
                payload = table.view(torch.uint8).numpy().tobytes()
            else:
                # Reuse the admitted YaRN Build and only change its physical
                # layout; row i is independent of the table length.
                legacy = ResidentBuildRecipe(recipe.recipe_id,
                    f"ratio128-rope-frequencies-p{rows}", recipe.view_ids, ())
                compiler = DeepseekV4ResidentCompiler({legacy.recipe_id: legacy})
                raw = compiler(legacy, ())[0].payload
                table = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(rows, 32, 2)
                payload = table.transpose(1, 2).contiguous().view(torch.uint8).numpy().tobytes()
            return (CompiledResidentView(recipe.view_ids[0], payload),)
        rope_positions = {"ratio4-rope-frequencies-p16": 16,
                          "ratio4-rope-frequencies-p256": 256,
                          "ratio128-rope-frequencies-p128": 128,
                          "ratio128-rope-frequencies-p256": 256}.get(
                              recipe.transform_id)
        long_table = re.fullmatch(r"(?:yarn|ratio128)-rope-frequencies-p(\d+)",
                                  recipe.transform_id)
        if rope_positions is None and long_table and _long_capacity(int(long_table.group(1))):
            # Same YaRN formula; row i does not depend on the table length.
            rope_positions = int(long_table.group(1))
        if rope_positions is not None:
            _require(len(recipe.view_ids) == 1 and not recipe.sources and
                     not sources, "V4 ratio-4 RoPE recipe differs")
            import torch
            _require(torch.cuda.is_available(),
                     "V4 ratio-4 RoPE Build requires CUDA")
            device = torch.device("cuda")
            dimension, original = 64, 65536
            low = math.floor(dimension * math.log(
                original / (32 * 2 * math.pi)) /
                (2 * math.log(160000)))
            high = math.ceil(dimension * math.log(
                original / (1 * 2 * math.pi)) /
                (2 * math.log(160000)))
            low, high = max(low, 0), min(high, dimension - 1)
            ramp = ((torch.arange(dimension // 2, dtype=torch.float32,
                                  device=device) - low) / (high - low))
            smooth = 1 - ramp.clamp(0, 1)
            frequencies = 1.0 / (160000 ** (
                torch.arange(0, dimension, 2, dtype=torch.float32,
                             device=device) / dimension))
            frequencies = frequencies / 16 * (1 - smooth) + frequencies * smooth
            phase = torch.outer(torch.arange(rope_positions, device=device),
                                frequencies)
            value = torch.view_as_real(torch.polar(
                torch.ones_like(phase), phase)).float().contiguous().cpu()
            payload = value.view(torch.uint8).numpy().tobytes()
            return (CompiledResidentView(recipe.view_ids[0], payload),)
        _require(len(recipe.view_ids) == 1 and len(sources) in (1, 2) and
                 all(item.identity.sha256 ==
                     hashlib.sha256(item.payload).hexdigest() for item in sources),
                 "V4 FFN Resident source identity differs")
        if recipe.transform_id == "identity":
            _require(len(sources) == 1, "V4 identity Resident source differs")
            payload = sources[0].payload
        elif recipe.transform_id == "wo-a-scale-deepgemm":
            _require(len(sources) == 1 and recipe.sources[0].dtype == "F8_E8M0" and
                     recipe.sources[0].shape == (64, 32), "WO-A scale source differs")
            # Offline UE8M0 packing: each group has eight K/512 words per output
            # row, physically column-major. No floating-point conversion/requant.
            source = memoryview(sources[0].payload)
            result = bytearray(262144)
            for group in range(8):
                for word in range(8):
                    for block in range(8):
                        begin = (group * 8 + block) * 32 + word * 4
                        out = (group * 8192 + word * 1024 + block * 128) * 4
                        result[out:out + 512] = bytes(source[begin:begin + 4]) * 128
            payload = bytes(result)
        elif recipe.transform_id == "wo-b-scale-deepgemm-tp2":
            _require(len(sources) == 1 and recipe.sources[0].dtype == "F8_E8M0" and
                     recipe.sources[0].shape == (32,64), "WO-B scale source differs")
            source = memoryview(sources[0].payload)
            result = bytearray(262144)
            for rank in range(2):
                for word in range(8):
                    for block in range(32):
                        begin = block * 64 + rank * 32 + word * 4
                        out = (rank * 32768 + word * 4096 + block * 128) * 4
                        result[out:out + 512] = bytes(source[begin:begin + 4]) * 128
            payload = bytes(result)
        elif recipe.transform_id == "bf16-to-fp32":
            _require(len(sources) == 1 and recipe.sources[0].dtype == "BF16",
                     "V4 FFN Resident transform is unsupported")
            import torch
            value = torch.frombuffer(bytearray(sources[0].payload),
                                     dtype=torch.bfloat16)
            payload = value.float().contiguous().view(torch.uint8).numpy().tobytes()
        elif recipe.transform_id == "tp2-column-shards":
            _require(len(sources) == 1 and recipe.sources[0].dtype in
                     {"F8_E4M3", "F8_E8M0"} and
                     recipe.sources[0].shape in {(4096, 2048), (32, 16), (4096, 8192)},
                     "V4 TP2 column-shard source differs")
            rows, columns = recipe.sources[0].shape
            half = columns // 2
            source = memoryview(sources[0].payload)
            result = bytearray(len(source))
            rank_bytes = rows * half
            for row in range(rows):
                begin = row * columns
                target = row * half
                result[target:target + half] = source[begin:begin + half]
                target += rank_bytes
                result[target:target + half] = source[begin + half:begin + columns]
            payload = bytes(result)
        elif recipe.transform_id == "tp2-gate-up-rows":
            # Rank-major [w1_r; w3_r]: byte-identical rows, one launch per rank.
            _require(len(sources) == 2 and
                     recipe.sources[0].dtype == recipe.sources[1].dtype and
                     recipe.sources[0].dtype in {"F8_E4M3", "F8_E8M0"} and
                     recipe.sources[0].shape == recipe.sources[1].shape and
                     recipe.sources[0].shape in {(2048, 4096), (16, 32)},
                     "V4 TP2 gate/up source differs")
            rows, columns = recipe.sources[0].shape
            gate, up = sources[0].payload, sources[1].payload
            _require(len(gate) == len(up) == rows * columns,
                     "V4 TP2 gate/up payload differs")
            half = rows // 2 * columns
            payload = gate[:half] + up[:half] + gate[half:] + up[half:]
        else:
            _require(recipe.transform_id == "wo-a-dequant-bf16" and
                     len(recipe.sources) == len(sources) == 2,
                     "V4 layer-0 Resident transform is unsupported")
            import torch
            weight = torch.frombuffer(bytearray(sources[0].payload), dtype=torch.uint8)
            weight = weight.view(torch.float8_e4m3fn).reshape(8192, 4096)
            scale = torch.frombuffer(bytearray(sources[1].payload), dtype=torch.uint8)
            scale = scale.view(torch.float8_e8m0fnu).reshape(64, 32)
            payload = ((weight.unflatten(0, (-1, 128))
                        .unflatten(-1, (-1, 128)).float() *
                        scale[:, None, :, None].float())
                       .flatten(2, 3).flatten(0, 1).bfloat16().contiguous()
                       .view(torch.uint8).numpy().tobytes())
        return (CompiledResidentView(recipe.view_ids[0], payload),)
