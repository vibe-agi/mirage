"""Complete Qwen3 MoE FP8 C1/C1024 graph at the Model Plan v1 seam.

Only the Adapter knows the family. The returned plan is consumed unchanged by
Generic ModelRuntime. This is not kernel qualification or a Package publisher;
the caller must supply the selected routed Plugin's actual scratch requirement.
"""
from __future__ import annotations

import hashlib
import json
import math

from ..errors import MirageError
from ..model_package import MODEL_PLAN_KIND_V1, validate_model_plan
from .qwen3_moe_fp8_contract import Qwen3MoeFp8Contract

_DTYPE_BYTES = {"bf16": 2, "fp8_e4m3": 1, "fp32": 4, "int32": 4, "int64": 8}


def compile_qwen3_moe_model_plan(
    contract: Qwen3MoeFp8Contract, *, model_id: str, revision: str,
    tokenizer_sha256: str, routed_workspace_bytes: int,
    max_positions: int = 8192, max_sessions: int = 1, target_sm: str = "sm_121",
    token_capacity: int = 1,
) -> dict[str, object]:
    """Compile every layer of an already-validated source-family contract.

    The current native Plugins implement this dimension instance, not arbitrary
    Qwen sizes. Layer count comes from the source contract; there is no layer
    clipping option. Workspace is never filled with a guessed zero. An accepted
    structural plan still needs the real Plugin descriptor/create validation.
    Position is ModelSession state, not an unused/dummy input tensor.
    """
    if not isinstance(contract, Qwen3MoeFp8Contract):
        raise MirageError("Qwen Plan requires its validated source-family contract")
    if type(token_capacity) is not int or token_capacity not in (1, 1024):
        raise MirageError("Qwen selected native token capacity must be 1 or 1024")
    for value, label in ((max_positions, "max_positions"), (max_sessions, "max_sessions"),
                         (routed_workspace_bytes, "routed workspace")):
        if type(value) is not int or value <= 0 or value > (1 << 63) - 1:
            raise MirageError(f"Qwen Plan {label} must be an explicit positive integer")
    expected = {
        "hidden_size": 2048, "moe_intermediate_size": 768,
        "num_experts": 128, "num_experts_per_tok": 8,
        "num_attention_heads": 32, "num_key_value_heads": 4,
        "head_dim": 128, "vocab_size": 151936,
    }
    if (any(type(getattr(contract, key)) is not int or getattr(contract, key) != value
            for key, value in expected.items()) or contract.rms_norm_eps != 1e-6):
        raise MirageError("Qwen dimensions/epsilon have no selected native Plugin instance")
    if (target_sm != "sm_121" or max_sessions != 1 or
            max_positions > min(8192, contract.max_position_embeddings)):
        raise MirageError("Qwen selected native target/session/position capability differs")
    if type(contract.num_hidden_layers) is not int or contract.num_hidden_layers <= 0:
        raise MirageError("Qwen layer count must be positive")
    if contract.qkv_segments != (("q", 0, 4096), ("k", 4096, 512), ("v", 4608, 512)):
        raise MirageError("Qwen source QKV segments differ from the selected native instance")

    buffers, views, nodes, domains = [], [], [], []

    def descriptor(identifier, dtype, shape, *, strides=None, operand=False):
        if strides is None:
            strides = [math.prod(shape[i + 1:]) for i in range(len(shape))]
        return {"view_id" if operand else "buffer_id": identifier,
                "dtype": dtype, "element_bytes": _DTYPE_BYTES[dtype],
                "shape": list(shape), "element_strides": list(strides),
                "bytes": math.prod(shape) * _DTYPE_BYTES[dtype]}

    def buffer(identifier, dtype, shape, *, storage="scratch", strides=None):
        if token_capacity > 1 and storage != "output" and shape[0] == 1:
            shape = [token_capacity, *shape[1:]]
        value = descriptor(identifier, dtype, shape, strides=strides)
        value.update(storage=storage, alignment=256, live_from=0, live_through=0,
                     initialization={"input": "caller", "session-state": "zero",
                                     "scratch": "undefined", "output": "undefined"}[storage])
        buffers.append(value)
        return identifier

    def view(identifier, dtype, shape, *, strides=None):
        views.append(descriptor(identifier, dtype, shape, strides=strides, operand=True))
        return identifier

    def node(identifier, kernel, inputs, outputs, *, operands=(), state=(),
             workspace=0, kind="resident"):
        nodes.append({"node_id": identifier, "node_kind": kind,
                      "operation_id": identifier, "kernel_id": f"qwen3_moe.{kernel}.v1",
                      "kernel_plugin_abi": 1,
                      "dependencies": [nodes[-1]["node_id"]] if nodes else [],
                      "inputs": list(inputs), "outputs": list(outputs),
                      "mutable_state": list(state), "resident_views": list(operands),
                      "workspace_bytes": workspace, "workspace_alignment": 256})
        return identifier

    h, vocab = contract.hidden_size, contract.vocab_size
    token = buffer("token_id", "int64", [1], storage="input")
    residual = buffer("residual", "bf16", [1, h], storage="session-state")
    hidden = buffer("embedding", "bf16", [1, h])
    node("embedding", "embedding", [token], [hidden], workspace=256 if token_capacity > 1 else 0, operands=[
        view("resident.embedding.weight", "bf16", [vocab, h])])
    rope = view("resident.rope.cos_sin_cache", "bf16", [max_positions, 128])

    for layer in range(contract.num_hidden_layers):
        p, rp = f"layer.{layer}", f"resident.layer.{layer}"
        normalized = buffer(f"{p}.normalized", "bf16", [1, h])
        node(f"{p}.input_norm", "initialize_residual_rmsnorm" if layer == 0
             else "input_residual_rmsnorm", [hidden], [normalized], state=[residual],
             operands=[view(f"{rp}.input_norm.weight", "bf16", [h])])
        qkv = buffer(f"{p}.qkv", "bf16", [1, 5120])
        # Actual C1024 capture: dynamic-M, F1, full SF storage16384/32768B.
        # Both paths retain their separately captured M1 swap specialization.
        node(f"{p}.qkv", "fp8_qkv", [normalized], [qkv], workspace=2112 if token_capacity == 1 else 2113536, operands=[
            view(f"{rp}.attention.qkv.weight", "fp8_e4m3", [5120, 2048]),
            view(f"{rp}.attention.qkv.inverse_scale", "int32", [5120, 4], strides=[1, 5120])])
        q = buffer(f"{p}.q", "bf16", [1, 32, 128])
        k = buffer(f"{p}.k", "bf16", [1, 4, 128])
        v = buffer(f"{p}.v", "bf16", [1, 4, 128])
        node(f"{p}.qk_rope", "qk_norm_rope", [qkv], [q, k, v], workspace=256 if token_capacity == 1 else 8192, operands=[
            view(f"{rp}.q_norm.weight", "bf16", [128]),
            view(f"{rp}.k_norm.weight", "bf16", [128]), rope])
        # This is the actual selected GQA Plugin's fixed physical capacity.
        # A smaller logical position limit does not shrink its native KV ABI.
        kv = buffer(f"{p}.kv", "bf16", [512, 4, 16, 256],
                    storage="session-state", strides=[16384, 256, 1024, 1])
        attention = buffer(f"{p}.attention", "bf16", [1, 4096])
        node(f"{p}.attention", "gqa_decode" if token_capacity == 1 else "gqa_causal", [q, k, v], [attention],
             state=[kv], workspace=374016)
        projected = buffer(f"{p}.projected", "bf16", [1, h])
        node(f"{p}.attention_output", "fp8_attention_output", [attention], [projected],
             workspace=4224 if token_capacity == 1 else 4227072, operands=[
                 view(f"{rp}.attention.o.weight", "fp8_e4m3", [2048, 4096]),
                 view(f"{rp}.attention.o.inverse_scale", "int32", [2048, 8], strides=[1, 2048])])
        mlp_input = buffer(f"{p}.mlp_input", "bf16", [1, h])
        node(f"{p}.post_attention_norm", "post_attention_residual_rmsnorm",
             [projected], [mlp_input], state=[residual], operands=[
                 view(f"{rp}.post_attention_norm.weight", "bf16", [h])])
        logits = buffer(f"{p}.router_logits", "bf16", [1, 128])
        node(f"{p}.router_gate", "router_gate", [mlp_input], [logits], workspace=33554432,
             operands=[view(f"{rp}.router.weight", "bf16", [128, h])])
        ids = buffer(f"{p}.route_ids", "int32", [1, 8])
        weights = buffer(f"{p}.route_weights", "fp32", [1, 8])
        router = node(f"{p}.router", "router_softmax_top8", [logits], [ids, weights], kind="router")
        hidden = buffer(f"{p}.expert_output", "bf16", [1, h])
        expert = node(f"{p}.experts", "fp8_routed_expert", [mlp_input, ids, weights], [hidden],
                      kind="routed-expert", workspace=routed_workspace_bytes)
        domains.append({"domain_id": f"{p}.routed", "layer_id": layer,
                        "router_node_id": router, "expert_node_id": expert,
                        "route_ids_buffer": ids, "route_weights_buffer": weights,
                        "expert_id_start": 0, "expert_count": contract.num_experts,
                        "top_k": contract.num_experts_per_tok,
                        "expert_kernel_id": "qwen3_moe.fp8_routed_expert.v1",
                        "expert_kernel_plugin_abi": 1,
                        "quantization_id": "qwen3_moe.fp8_e4m3.ue8m0.v1"})

    final = buffer("final_hidden", "bf16", [1, h], storage="output")
    node("final_norm", "final_rmsnorm", [hidden, residual], [final], operands=[
        view("resident.final_norm.weight", "bf16", [h])])
    logits = buffer("logits", "bf16", [1, vocab], storage="output")
    node("lm_head", "lm_head", [final], [logits], workspace=33554432, operands=[
        view("resident.lm_head.weight", "bf16", [vocab, h])])
    greedy = buffer("greedy_token", "int64", [1], storage="output")
    node("greedy", "greedy_argmax", [logits], [greedy])

    producers, uses = {}, {b["buffer_id"]: [] for b in buffers}
    for index, n in enumerate(nodes):
        for output in n["outputs"]:
            producers[output] = index
        for value in n["inputs"] + n["mutable_state"]:
            uses[value].append(index)
    for output in (final, logits, greedy):
        uses[output].append(len(nodes))
    for b in buffers:
        identifier = b["buffer_id"]
        b["live_from"] = 0 if b["storage"] in ("input", "session-state") else producers[identifier]
        b["live_through"] = max(uses[identifier] + [b["live_from"]])

    graph = {"config_canonical_sha256": contract.config_canonical_sha256,
             "buffers": buffers, "resident_operands": views, "nodes": nodes,
             "routed_domains": domains}
    graph_sha = hashlib.sha256(json.dumps(graph, sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode()).hexdigest()
    plan = {"schema_version": 1, "plan_kind": MODEL_PLAN_KIND_V1,
            "identity": {"model_id": model_id, "revision": revision,
                         "source_layout_sha256": contract.source_layout_sha256,
                         "graph_sha256": graph_sha,
                         "graph_variant": "qwen3-moe-fp8-m1" if token_capacity == 1 else "qwen3-moe-fp8-batched",
                         "target_sm": target_sm, "kernel_plugin_abi": 1,
                         "checkpoint_storage_dtype": "fp8", "compute_dtype": "bf16",
                         "accumulation_dtype": "fp32", "router_scoring_dtype": "fp32",
                         "tokenizer_sha256": tokenizer_sha256},
            "limits": {"max_sessions": max_sessions, "max_positions": max_positions,
                       "vocab_size": vocab},
            "buffers": buffers, "resident_operands": views, "nodes": nodes,
            "routed_domains": domains,
            "outputs": {"final_hidden_buffer": final, "logits_buffer": logits,
                        "greedy_token_buffer": greedy}}
    validate_model_plan(plan)
    return plan
