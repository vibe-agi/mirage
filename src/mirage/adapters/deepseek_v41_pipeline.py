"""Pure TP2 x PP2 metadata extraction from an admitted native 1017 rank plan.

This module does not admit model payloads or publish deployable packages. The
selected composition and its source evidence belong to the already admitted
parent; extraction preserves its complete identity and all retained arithmetic.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass

from ..errors import MirageError
from ..model_package import validate_model_plan
from .deepseek_v41_composition_profile import NATIVE_CONFIG_SHA256
from .deepseek_v41_plan import (
    DEEPSEEK_V41_POSITION_CAPACITIES,
    deepseek_v41_buffer_liveness,
    deepseek_v41_graph_sha256,
    deepseek_v41_provider_contract,
    deepseek_v41_rank_graph_variant,
)

PIPELINE_EXECUTION_PROFILE = "deepseek-v41-flash-1017-tp2pp2-v1"
PIPELINE_BOUNDARY_FORMAT = "hc4x5120-bf16-pre4-fp32-v1"
_BOUNDARY = ("activation.layer.19.output", "activation.layer.19.ffn_pre")
_TERMINAL = ("output.final_hidden", "output.logits", "output.greedy_token")
_INITIAL_NODES = ("engram.hash", "embedding")
_FINAL_NODES = ("final_norm", "lm_head", "greedy")
_LAYER_OPERATIONS = ("attention", "ffn_prepare", "router", "experts", "shared", "ffn_finish")
_EXPERT_KERNEL = "deepseek_v41.fp4_routed_expert.v1"
_EXPERT_QUANTIZATION = "fp4-e2m1-ue8m0-group32-v1"


@dataclass(frozen=True)
class StageSpec:
    stage: int
    tp_rank: int
    layer_begin: int
    layer_end: int

    def __post_init__(self) -> None:
        _validate_stage_spec(self)


def _validate_stage_spec(spec: StageSpec) -> None:
    if (type(spec) is not StageSpec or
            any(type(value) is not int for value in
                (spec.stage, spec.tp_rank, spec.layer_begin, spec.layer_end)) or
            spec.stage not in (0, 1) or spec.tp_rank not in (0, 1) or
            (spec.layer_begin, spec.layer_end) != (20 * spec.stage, 20 * (spec.stage + 1))):
        raise MirageError("pipeline StageSpec requires stage 0 [0,20) or stage 1 [20,40), TP rank 0/1")


def stage_spec(stage: int, tp_rank: int) -> StageSpec:
    if type(stage) is not int or stage not in (0, 1):
        raise MirageError("pipeline stage must be integer 0 or 1")
    return StageSpec(stage, tp_rank, 20 * stage, 20 * (stage + 1))


def stage_provider_contract(spec: StageSpec) -> dict:
    """Keep the native TP2 geometry; bind only the admitted pipeline execution."""
    _validate_stage_spec(spec)
    return dict(
        deepseek_v41_provider_contract(spec.tp_rank, attention_profile="flash_1017_v1"),
        execution_topology="spmd-tp2-ep2-pp2-v1",
        execution_profile=PIPELINE_EXECUTION_PROFILE,
        pipeline={"schema_version": 1, "stage": spec.stage, "stages": 2,
                  "layer_begin": spec.layer_begin, "layer_end": spec.layer_end,
                  "boundary_format": PIPELINE_BOUNDARY_FORMAT},
    )


def _layer_node_ids(begin: int, end: int) -> set[str]:
    return ({f"layer.{layer}.{op}" for layer in range(begin, end) for op in _LAYER_OPERATIONS}
            | {f"layer.{layer}.engram" for layer in (1, 14) if begin <= layer < end})


def _require_port(buffer: dict, *, dtype: str, shape: list[int], storage: str) -> None:
    width = {"bf16": 2, "fp32": 4, "int64": 8}[dtype]
    strides = [math.prod(shape[index + 1:]) for index in range(len(shape))]
    if (buffer["dtype"] != dtype or buffer["shape"] != shape or buffer["storage"] != storage or
            buffer["element_bytes"] != width or buffer["element_strides"] != strides or
            buffer["bytes"] != math.prod(shape) * width):
        raise MirageError(f"native pipeline port descriptor differs: {buffer['buffer_id']}")


def _validate_parent(plan: dict, spec: StageSpec) -> None:
    """Check native graph/rank facts, without replacing composition authority."""
    validate_model_plan(plan)
    identity = plan["identity"]
    if (plan["schema_version"] != 1 or
            identity["graph_variant"] != deepseek_v41_rank_graph_variant(
                spec.tp_rank, attention_profile="flash_1017_v1") or
            identity["target_sm"] != "sm_121" or identity["kernel_plugin_abi"] != 1 or
            identity["checkpoint_storage_dtype"] != "fp8-fp4-mixed" or
            identity["compute_dtype"] != "bf16" or identity["accumulation_dtype"] != "fp32" or
            identity["router_scoring_dtype"] != "fp32"):
        raise MirageError("pipeline parent must be the admitted full native TP2 plan of this rank")
    if identity["graph_sha256"] != deepseek_v41_graph_sha256(
            plan, config_canonical_sha256=NATIVE_CONFIG_SHA256,
            provider_contract=deepseek_v41_provider_contract(
                spec.tp_rank, attention_profile="flash_1017_v1")):
        raise MirageError("pipeline parent native graph digest differs")
    if (plan["limits"]["max_sessions"] != 1 or plan["limits"]["vocab_size"] != 129280 or
            plan["limits"]["max_positions"] not in DEEPSEEK_V41_POSITION_CAPACITIES):
        raise MirageError("pipeline parent native limits differ")
    expected_nodes = _layer_node_ids(0, 40) | set(_INITIAL_NODES) | set(_FINAL_NODES)
    if {node["node_id"] for node in plan["nodes"]} != expected_nodes:
        raise MirageError("pipeline parent full native node inventory differs")
    domains = plan["routed_domains"]
    if ([domain["layer_id"] for domain in domains] != list(range(40)) or
            any(domain["expert_id_start"] != 0 or domain["expert_count"] != 384 or
                domain.get("owned_expert_start") != 192 * spec.tp_rank or
                domain.get("owned_expert_count") != 192 or domain["top_k"] != 6 or
                domain["expert_kernel_id"] != _EXPERT_KERNEL or
                domain["expert_kernel_plugin_abi"] != 1 or
                domain["quantization_id"] != _EXPERT_QUANTIZATION for domain in domains)):
        raise MirageError("pipeline parent native expert ownership/ABI differs")
    routed = [node for node in plan["nodes"] if node["node_kind"] == "routed-expert"]
    if len(routed) != 40 or any(node["kernel_id"] != _EXPERT_KERNEL or
                              node["workspace_bytes"] != 52480 for node in routed):
        raise MirageError("pipeline parent native expert kernel/workspace differs")
    buffers = {buffer["buffer_id"]: buffer for buffer in plan["buffers"]}
    if (plan["outputs"] != dict(zip(
            ("final_hidden_buffer", "logits_buffer", "greedy_token_buffer"), _TERMINAL)) or
            {b["buffer_id"] for b in plan["buffers"] if b["storage"] == "input"} != {"input.token_id"} or
            not set(_BOUNDARY) <= buffers.keys()):
        raise MirageError("pipeline parent native ports differ")
    for identifier, dtype, shape, storage in (
        ("input.token_id", "int64", [1], "input"),
        (_BOUNDARY[0], "bf16", [1, 4, 5120], "scratch"),
        (_BOUNDARY[1], "fp32", [1, 4], "scratch"),
        (_TERMINAL[0], "bf16", [1, 5120], "output"),
        (_TERMINAL[1], "fp32", [1, 129280], "output"),
        (_TERMINAL[2], "int64", [1], "output"),
    ):
        _require_port(buffers[identifier], dtype=dtype, shape=shape, storage=storage)


def _validate_state(identifier: str, spec: StageSpec) -> None:
    layer = re.fullmatch(r"state\.layer\.(\d+)\..+", identifier)
    if layer and spec.layer_begin <= int(layer[1]) < spec.layer_end:
        return
    if spec.stage == 0 and identifier == "state.engram.token_cache":
        return
    raise MirageError(f"pipeline cross-stage or unknown mutable state: {identifier}")


def _validate_resident(identifier: str, spec: StageSpec) -> None:
    layer = re.fullmatch(r"resident\.layers\.(\d+)\..+", identifier)
    allowed = {"resident.rope.compressed"}
    if spec.stage == 0:
        allowed |= {f"resident.embed.weight.rank{spec.tp_rank}",
                    "resident.engram.token_map", "resident.engram.primes",
                    "resident.engram.offsets", "resident.engram.multipliers"}
    else:
        allowed |= {"resident.norm.weight", f"resident.head.weight.rank{spec.tp_rank}"}
    rank = re.search(r"\.rank(\d+)$", identifier)
    if ((rank is not None and int(rank[1]) != spec.tp_rank) or
            not (identifier in allowed or
                 (layer and spec.layer_begin <= int(layer[1]) < spec.layer_end))):
        raise MirageError(f"pipeline cross-stage or unknown resident operand: {identifier}")


def derive_stage_plan(full_plan: dict, *, spec: StageSpec) -> dict:
    """Select the exact native node/operand/state closure and bind a new digest."""
    _validate_stage_spec(spec)
    _validate_parent(full_plan, spec)
    result = copy.deepcopy(full_plan)
    keep = _layer_node_ids(spec.layer_begin, spec.layer_end) | set(
        _INITIAL_NODES if spec.stage == 0 else _FINAL_NODES)
    result["nodes"] = [node for node in result["nodes"] if node["node_id"] in keep]
    for node in result["nodes"]:
        missing = [dependency for dependency in node["dependencies"] if dependency not in keep]
        if missing:
            if (spec.stage != 1 or node["node_id"] != "layer.20.attention" or
                    missing != ["layer.19.ffn_finish"] or node is not result["nodes"][0]):
                raise MirageError(f"pipeline unexpected cross-stage node dependency: {node['node_id']}")
            node["dependencies"].remove("layer.19.ffn_finish")
    if spec.stage == 1 and result["nodes"][0]["inputs"] != list(_BOUNDARY):
        raise MirageError("pipeline first node must consume the exact layer-19 boundary")
    buffers = {buffer["buffer_id"]: buffer for buffer in result["buffers"]}
    referenced = {value for node in result["nodes"]
                  for field in ("inputs", "outputs", "mutable_state") for value in node[field]}
    produced = {value for node in result["nodes"] for value in node["outputs"]}
    views = {value for node in result["nodes"] for value in node["resident_views"]}
    for identifier in referenced:
        buffer = buffers[identifier]
        if buffer["storage"] == "session-state":
            _validate_state(identifier, spec)
        elif buffer["storage"] == "input":
            if spec.stage != 0 or identifier != "input.token_id":
                raise MirageError(f"pipeline unexpected parent input: {identifier}")
        elif identifier not in produced and not (spec.stage == 1 and identifier in _BOUNDARY):
            raise MirageError(f"pipeline missing buffer producer: {identifier}")
    for identifier in views:
        _validate_resident(identifier, spec)
    result["buffers"] = [b for b in result["buffers"] if b["buffer_id"] in referenced]
    result["resident_operands"] = [v for v in result["resident_operands"] if v["view_id"] in views]
    for identifier in _BOUNDARY:
        buffers[identifier].update(
            storage="output" if spec.stage == 0 else "input",
            initialization="undefined" if spec.stage == 0 else "caller")
    output_ids = _BOUNDARY if spec.stage == 0 else _TERMINAL
    names = ("hidden", "pre_mix") if spec.stage == 0 else ("final_hidden", "logits", "greedy_token")
    result["schema_version"] = 2
    result["outputs"] = [{"name": name, "buffer_id": identifier}
                         for name, identifier in zip(names, output_ids)]
    result["buffers"] = deepseek_v41_buffer_liveness(
        result["buffers"], result["nodes"], list(output_ids))
    result["routed_domains"] = [domain for domain in result["routed_domains"]
                               if spec.layer_begin <= domain["layer_id"] < spec.layer_end]
    result["identity"]["graph_variant"] = (
        f"deepseek-v41-flash-1017-text-decode-tp2-pp2-stage{spec.stage}-rank{spec.tp_rank}")
    result["identity"]["graph_sha256"] = deepseek_v41_graph_sha256(
        result, config_canonical_sha256=NATIVE_CONFIG_SHA256,
        provider_contract=stage_provider_contract(spec))
    validate_model_plan(result)
    return result


def validate_stage_plan(plan: dict, *, spec: StageSpec, parent_plan: dict) -> None:
    """Require the exact subset of this admitted parent, including named ports."""
    expected = derive_stage_plan(parent_plan, spec=spec)
    validate_model_plan(plan)
    if plan != expected:
        raise MirageError("pipeline stage plan differs from its exact native parent subset")
