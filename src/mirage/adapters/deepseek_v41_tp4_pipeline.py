"""TP4 pipeline stages: layer-range subsets of the full TP4 rank Plans (plan A1).

docs/plans/2026-10-27-tp-world-n.md, module A1. A cluster of P pipeline stages x
4 TP ranks runs exactly today's TP4 arithmetic: stage s of P covers the decoder
layers [layer_begin, layer_end) and rank r of that stage runs the full TP4 rank
Plan's nodes of those layers, unchanged (same kernels, operands, reductions).

* Stage 0 keeps ``engram.hash`` + ``embedding`` (the vocab quarter) and both
  Engram layers (rank 0 holds the row stores); the last stage keeps
  ``final_norm``, ``lm_head`` (the head quarter), ``greedy`` and, when it holds
  layers 37-39, the DSpark ``main_hidden`` export.
* Between stages flows the TP2 pipeline's boundary: the hc stream
  ``activation.layer.{b-1}.output`` (BF16 [1, 4, 5120]) and its
  ``activation.layer.{b-1}.ffn_pre`` (FP32 [1, 4]); the first node of a later
  stage reads them as caller-initialized inputs.
* A boundary is legal only when no session state crosses it. The legality is
  computed from the Plan, never hard-coded: on the 1017 graph layer 20's
  compressed KV / index keys / candidates are read by every layer 21-39, so the
  legal boundaries are {1, 2, 8, 14, 20}, and with both Engram layers (1, 14) on
  stage 0 only boundary 20 remains: P = 1, or P = 2 as [0, 20) + [20, 40).
  Further stages need cross-stage state replication (a runtime change).

P = 1 is not a pipeline: the full rank Plan, profile and target are today's,
byte for byte (``derive_tp4_stage_plan`` returns the parent unchanged).
Metadata only; no payload is read here.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import asdict, dataclass

from ..errors import MirageError
from ..model_package import validate_model_plan
from ..rule_h import derive_rule_h, validate_memory_budget
from . import deepseek_v41_nvfp4_colsplit as colsplit
from .deepseek_v41_budget import SIDE_POSITIONS, TP4_LAYER_BLOCKS, deepseek_v41_memory_budget
from .deepseek_v41_composition_profile import NATIVE_CONFIG_SHA256
from .deepseek_v41_plan import (
    deepseek_v41_buffer_liveness,
    deepseek_v41_graph_sha256,
    deepseek_v41_provider_contract,
    deepseek_v41_rank_graph_variant,
)
from .deepseek_v41_tp_profile import (
    ADDITIONAL_HOST_RESERVE_BYTES,
    POSITIONS,
    RESIDENT_STATES,
    STREAM_SLOTS,
    TP4_DSPARK_RESERVE_BYTES,
    TP4_HOSTS,
    TP4_MEM_TOTAL_BYTES,
    VERIFY_SPAN_SETS,
    _digest,
)

LAYERS = 40
BOUNDARY_FORMAT = "hc4x5120-bf16-pre4-fp32-v1"  # as the TP2 pipeline (deepseek_v41_pipeline)
EXECUTION_TOPOLOGY = "spmd-tp4-colsplit4-pp-v1"
PROFILE_KIND = "deepseek-v41-tp4-stage-profile"
# The DSpark drafter reads main_hidden at the attention input of these layers.
DSPARK_LAYERS = (37, 38, 39)
_INITIAL_NODES = ("engram.hash", "embedding")
_FINAL_NODES = ("final_norm", "lm_head", "greedy")
_MAIN_HIDDEN = "main_hidden"
_LAYER_NODE = re.compile(r"layer\.(\d+)\.")
_STATE_LAYER = re.compile(r"state\.layer\.(\d+)\.")
_RESIDENT_LAYER = re.compile(r"resident\.layers\.(\d+)\.")
_INITIAL_STATE = "state.engram.token_cache"
_INITIAL_RESIDENT = ("resident.engram.token_map", "resident.engram.primes",
                     "resident.engram.offsets", "resident.engram.multipliers")
_SHARED_RESIDENT = ("resident.rope.compressed",)


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise MirageError("TP4 pipeline: " + reason)


@dataclass(frozen=True)
class Tp4StageSpec:
    """Stage ``stage`` of ``stages`` covers decoder layers [layer_begin, layer_end)."""
    stages: int
    stage: int
    layer_begin: int
    layer_end: int

    def __post_init__(self) -> None:
        _require(all(type(v) is int for v in (self.stages, self.stage, self.layer_begin, self.layer_end)) and
                 1 <= self.stages <= LAYERS and 0 <= self.stage < self.stages and
                 0 <= self.layer_begin < self.layer_end <= LAYERS and
                 (self.stage == 0) == (self.layer_begin == 0) and
                 (self.stage == self.stages - 1) == (self.layer_end == LAYERS) and
                 (self.stages > 1 or (self.layer_begin, self.layer_end) == (0, LAYERS)),
                 f"invalid stage spec {self}")

    @property
    def first(self) -> bool:
        return self.stage == 0

    @property
    def last(self) -> bool:
        return self.stage == self.stages - 1

    @property
    def layers(self) -> int:
        return self.layer_end - self.layer_begin

    def to_dict(self) -> dict[str, int]:
        """The ``pipeline`` object of control.json and the group target."""
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "Tp4StageSpec":
        _require(type(value) is dict and set(value) == {"stages", "stage", "layer_begin", "layer_end"},
                 "pipeline object fields differ")
        return cls(**value)


def _layer_of(node_id: str) -> int | None:
    match = _LAYER_NODE.match(node_id)
    return int(match[1]) if match else None


def _validate_parent(plan: dict, tp_rank: int) -> None:
    """The parent is the complete, unmodified TP4 rank Plan of ``tp_rank``."""
    validate_model_plan(plan)
    identity = plan["identity"]
    _require(type(tp_rank) is int and 0 <= tp_rank < 4 and identity["graph_variant"] ==
             deepseek_v41_rank_graph_variant(tp_rank, attention_profile="flash_1017_v1", tp_world=4),
             f"parent is not the full TP4 rank Plan of rank {tp_rank}")
    _require(identity["graph_sha256"] == deepseek_v41_graph_sha256(
        plan, config_canonical_sha256=NATIVE_CONFIG_SHA256,
        provider_contract=deepseek_v41_provider_contract(
            tp_rank, attention_profile="flash_1017_v1", tp_world=4)),
             "parent TP4 graph digest differs (not the compiled 1017 rank Plan)")
    _require([d["layer_id"] for d in plan["routed_domains"]] == list(range(LAYERS)) and
             plan["limits"]["max_positions"] == POSITIONS and plan["limits"]["max_sessions"] == 1,
             "parent must hold all 40 routed domains at 1,048,576 positions, one lane")
    _require([item["name"] for item in plan["outputs"]] ==
             ["final_hidden", "logits", "greedy_token", "main_hidden"], "parent named outputs differ")


def _state_layers(plan: dict) -> dict[str, set[int]]:
    """Per session-state buffer, the decoder layers whose nodes read or write it."""
    uses: dict[str, set[int]] = {}
    for node in plan["nodes"]:
        layer = _layer_of(node["node_id"])
        if layer is not None:
            for state in node["mutable_state"]:
                uses.setdefault(state, set()).add(layer)
    return uses


def tp4_legal_boundaries(plan: dict) -> list[int]:
    """Boundaries b in 1..39 that no session state crosses (state of layers < b and >= b)."""
    uses = _state_layers(plan)
    return [b for b in range(1, LAYERS) if not any(min(v) < b <= max(v) for v in uses.values())]


def _engram_layers(plan: dict) -> list[int]:
    return sorted(_layer_of(n["node_id"]) for n in plan["nodes"] if n["node_id"].endswith(".engram"))


def validate_tp4_stage_ranges(ranges, *, plan: dict, dspark: bool = False) -> list[Tp4StageSpec]:
    """The stage specs of contiguous ``ranges`` [(begin, end), ...] covering 0..40.

    ``plan`` is any full TP4 rank Plan (the state closure is the same on every
    rank). Rejects: non-contiguous or non-covering ranges, P outside 1..40, a
    boundary that session state crosses, an Engram layer outside stage 0 and,
    with ``dspark``, layers 37-39 outside the last stage.
    """
    ranges = [tuple(item) for item in ranges]
    _require(1 <= len(ranges) <= LAYERS, f"P must be 1..{LAYERS}, got {len(ranges)}")
    _require(all(len(r) == 2 and all(type(v) is int for v in r) for r in ranges),
             "ranges must be (layer_begin, layer_end) integer pairs")
    _require(ranges[0][0] == 0 and ranges[-1][1] == LAYERS and
             all(begin < end for begin, end in ranges) and
             all(left[1] == right[0] for left, right in zip(ranges, ranges[1:])),
             f"ranges must be contiguous, non-empty and cover 0..{LAYERS}: {ranges}")
    uses = _state_layers(plan)
    legal = tp4_legal_boundaries(plan)
    for begin, _end in ranges[1:]:
        crossing = sorted(name for name, layers in uses.items() if min(layers) < begin <= max(layers))
        _require(not crossing, f"boundary {begin} splits session state {crossing[:3]} "
                               f"(legal boundaries: {legal})")
    engram = _engram_layers(plan)
    _require(all(layer < ranges[0][1] for layer in engram),
             f"Engram layers {engram} must lie in stage 0 (stage 0 ends at {ranges[0][1]})")
    if dspark:
        _require(ranges[-1][0] <= DSPARK_LAYERS[0],
                 f"DSpark needs layers {list(DSPARK_LAYERS)} on the last stage (it begins at {ranges[-1][0]})")
    return [Tp4StageSpec(len(ranges), stage, begin, end) for stage, (begin, end) in enumerate(ranges)]


def tp4_stage_graph_variant(spec: Tp4StageSpec, tp_rank: int) -> str:
    return f"deepseek-v41-flash-1017-text-decode-tp4-pp{spec.stages}-stage{spec.stage}-rank{tp_rank}"


def tp4_stage_provider_contract(spec: Tp4StageSpec, tp_rank: int) -> dict:
    """Today's TP4 provider contract of the rank plus the pipeline binding."""
    _require(spec.stages > 1, "P = 1 is the full TP4 rank Plan")
    return dict(deepseek_v41_provider_contract(tp_rank, attention_profile="flash_1017_v1", tp_world=4),
                execution_topology=EXECUTION_TOPOLOGY,
                pipeline={"schema_version": 1, **spec.to_dict(), "boundary_format": BOUNDARY_FORMAT})


def _boundary(layer_end: int) -> tuple[str, str]:
    return (f"activation.layer.{layer_end - 1}.output", f"activation.layer.{layer_end - 1}.ffn_pre")


def derive_tp4_stage_plan(full_plan: dict, *, spec: Tp4StageSpec, tp_rank: int) -> dict:
    """Rank ``tp_rank``'s Plan of stage ``spec``: the exact node/operand/state subset.

    Nodes, buffers and operand descriptors are the parent's, in the parent's
    order; only the boundary storage, liveness, outputs, routed domains and the
    identity (graph variant + digest) are rebound. P = 1 returns the parent.
    """
    _require(type(spec) is Tp4StageSpec, "spec must be a Tp4StageSpec")
    _validate_parent(full_plan, tp_rank)
    if spec.stages == 1:
        return copy.deepcopy(full_plan)
    validate_tp4_stage_ranges(_ranges_with(spec), plan=full_plan)
    result = copy.deepcopy(full_plan)
    begin, end = spec.layer_begin, spec.layer_end
    keep_main_hidden = spec.last and begin <= DSPARK_LAYERS[0]

    def kept(node_id: str) -> bool:
        layer = _layer_of(node_id)
        if layer is not None:
            return begin <= layer < end
        if node_id in _INITIAL_NODES:
            return spec.first
        if node_id in _FINAL_NODES:
            return spec.last
        if node_id == _MAIN_HIDDEN:
            return keep_main_hidden
        raise MirageError(f"TP4 pipeline: unclassified parent node {node_id}")

    result["nodes"] = [node for node in result["nodes"] if kept(node["node_id"])]
    names = {node["node_id"] for node in result["nodes"]}
    for position, node in enumerate(result["nodes"]):
        missing = [d for d in node["dependencies"] if d not in names]
        if missing:
            _require(not spec.first and position == 0 and missing == [f"layer.{begin - 1}.ffn_finish"],
                     f"unexpected cross-stage dependency of {node['node_id']}: {missing}")
            node["dependencies"] = [d for d in node["dependencies"] if d in names]
    inputs = () if spec.first else _boundary(begin)
    outputs = ([item["buffer_id"] for item in full_plan["outputs"]
                if keep_main_hidden or item["name"] != "main_hidden"] if spec.last else list(_boundary(end)))
    output_names = ([item["name"] for item in full_plan["outputs"]
                     if keep_main_hidden or item["name"] != "main_hidden"] if spec.last else ["hidden", "pre_mix"])
    buffers = {item["buffer_id"]: item for item in result["buffers"]}
    referenced = {value for node in result["nodes"]
                  for field in ("inputs", "outputs", "mutable_state") for value in node[field]}
    produced = {value for node in result["nodes"] for value in node["outputs"]}
    _require(set(inputs) <= referenced and set(outputs) <= produced, "stage boundary ports are not closed")
    for identifier in sorted(referenced):
        item = buffers[identifier]
        if item["storage"] == "session-state":
            state = _STATE_LAYER.match(identifier)
            _require((state is not None and begin <= int(state[1]) < end) or
                     (identifier == _INITIAL_STATE and spec.first),
                     f"cross-stage or unknown session state: {identifier}")
        elif item["storage"] == "input":
            _require(spec.first and identifier == "input.token_id", f"unexpected parent input: {identifier}")
        elif identifier not in produced:
            _require(identifier in inputs, f"buffer without a producer in the stage: {identifier}")
    views = {value for node in result["nodes"] for value in node["resident_views"]}
    for identifier in sorted(views):
        layer = _RESIDENT_LAYER.match(identifier)
        if layer is not None:
            _require(begin <= int(layer[1]) < end, f"cross-stage resident operand: {identifier}")
        else:
            allowed = set(_SHARED_RESIDENT)
            if spec.first:
                allowed |= {*_INITIAL_RESIDENT, f"resident.embed.weight.rank{tp_rank}"}
            if spec.last:
                allowed |= {"resident.norm.weight", f"resident.head.weight.rank{tp_rank}"}
            _require(identifier in allowed, f"cross-stage or unknown resident operand: {identifier}")
    kept_buffers = []
    for item in result["buffers"]:
        if item["buffer_id"] not in referenced:
            continue
        if item["buffer_id"] in inputs:
            item.update(storage="input", initialization="caller")
        elif item["buffer_id"] in outputs and not spec.last:
            item.update(storage="output", initialization="undefined")
        kept_buffers.append(item)
    result["buffers"] = deepseek_v41_buffer_liveness(kept_buffers, result["nodes"], outputs)
    result["resident_operands"] = [v for v in result["resident_operands"] if v["view_id"] in views]
    result["routed_domains"] = [d for d in result["routed_domains"] if begin <= d["layer_id"] < end]
    result["outputs"] = [{"name": name, "buffer_id": identifier} for name, identifier in zip(output_names, outputs)]
    result["identity"]["graph_variant"] = tp4_stage_graph_variant(spec, tp_rank)
    result["identity"]["graph_sha256"] = deepseek_v41_graph_sha256(
        result, config_canonical_sha256=NATIVE_CONFIG_SHA256,
        provider_contract=tp4_stage_provider_contract(spec, tp_rank))
    validate_model_plan(result)
    return result


def _ranges_with(spec: Tp4StageSpec) -> list[tuple[int, int]]:
    """A covering range list that contains ``spec`` (its neighbours' splits do not matter
    for the closure checks of this one stage: only its own two boundaries are tested)."""
    ranges = []
    if spec.layer_begin:
        ranges.append((0, spec.layer_begin))
    ranges.append((spec.layer_begin, spec.layer_end))
    if spec.layer_end < LAYERS:
        ranges.append((spec.layer_end, LAYERS))
    return ranges


def validate_tp4_stage_plan(plan: dict, *, spec: Tp4StageSpec, parent_plan: dict, tp_rank: int) -> None:
    """The stage Plan is exactly the subset of this parent."""
    _require(plan == derive_tp4_stage_plan(parent_plan, spec=spec, tp_rank=tp_rank),
             "stage Plan differs from its exact parent subset")


def stage_plan_facts(plan: dict) -> tuple[Tp4StageSpec, int]:
    """(spec, tp_rank) from a stage Plan's graph variant (validated by the caller)."""
    match = re.fullmatch(r"deepseek-v41-flash-1017-text-decode-tp4-pp(\d+)-stage(\d+)-rank(\d)",
                         plan["identity"]["graph_variant"])
    _require(match is not None, "not a TP4 stage Plan")
    stages, stage, rank = (int(match[i]) for i in (1, 2, 3))
    layers = [d["layer_id"] for d in plan["routed_domains"]]
    _require(layers and layers == list(range(layers[0], layers[-1] + 1)), "stage routed domains differ")
    return Tp4StageSpec(stages, stage, layers[0], layers[-1] + 1), rank


# ---- Rule H per stage ---------------------------------------------------------------------

def tp4_stage_footprint_bytes(profile: dict) -> int:
    """What one stage process holds on its host beyond the OS floor: its Rule H fixed
    steady state, its Expert Arena and its external baseline (without the host reserve
    and without any co-tenant term). A co-located process charges this as co-tenant."""
    rule = profile["rule_h"]
    totals = profile["totals"]
    return rule["fixed_steady_state_bytes"] + rule["expert_arena_bytes"] + totals["external_baseline_bytes"]


def derive_tp4_stage_profile(*, plan: dict, tp_rank: int, model_index_sha256: str, plan_sha256: str,
                             resident_pack_bytes: int, mem_total_bytes: int | None = None,
                             dspark: bool = False, co_tenant_bytes: int = 0,
                             resident_states: int = RESIDENT_STATES, stream_slots: int = STREAM_SLOTS,
                             resident_device_copy: bool = True) -> dict:
    """One stage rank's ledger and activation (the stage analogue of
    ``deepseek_v41_tp_profile.derive_tp4_rank_profile``, which stays the P = 1 profile).

    Blocks = the stage's layers x 384 colsplit4 blocks, all resident and prewarmed,
    plus the one-layer stream ring. Engram rows only on stage 0 rank 0; the DSpark
    reserve only on the last stage and only with ``dspark``; the 3 GB frontend
    baseline on stage 0 rank 0. ``co_tenant_bytes`` is what other processes on the
    same host hold (``tp4_stage_footprint_bytes`` of each), charged as external
    baseline so that two stage processes on one Spark share its MemTotal once.
    ``resident_states`` (1..3, today 3) and ``stream_slots`` (384 = today's ring that
    keeps the write-combined Arena, or 0) are the two levers that let two stage
    processes share one Spark; both change what the native admission must accept.
    """
    if mem_total_bytes is None:
        mem_total_bytes = TP4_MEM_TOTAL_BYTES
    spec, rank = stage_plan_facts(plan)
    admitted = validate_model_plan(plan)
    _require(rank == tp_rank and spec.stages > 1, "plan is not a stage Plan of this rank")
    _require(admitted.max_positions == POSITIONS and admitted.max_sessions == 1,
             "TP4 requires the one-lane 1,048,576-position Plan")
    _require(type(dspark) is bool and (not dspark or spec.last),
             "the DSpark drafter reserve belongs to the last stage")
    _require(type(co_tenant_bytes) is int and 0 <= co_tenant_bytes < 1 << 50, "co-tenant bytes differ")
    _require(type(resident_states) is int and 1 <= resident_states <= RESIDENT_STATES,
             f"resident states must be 1..{RESIDENT_STATES}")
    _require(type(stream_slots) is int and stream_slots in (0, STREAM_SLOTS), "stream slots must be 0 or 384")
    domains = plan["routed_domains"]
    _require(all((d["owned_expert_start"], d["owned_expert_count"], d["expert_kernel_id"]) ==
                 (0, colsplit.EXPERTS, colsplit.TP4_EXPERTS.kernel_id) for d in domains),
             "TP4 routed domains must own all 384 colsplit4 experts")
    blocks = spec.layers * colsplit.EXPERTS
    reserve = TP4_DSPARK_RESERVE_BYTES if dspark else 0
    budget = deepseek_v41_memory_budget(
        plan, tp_rank=tp_rank, model_index_sha256=model_index_sha256, plan_sha256=plan_sha256,
        resident_pack_bytes=resident_pack_bytes, expert_block_count=blocks,
        slot_bytes=colsplit.TP4_EXPERTS.slot_bytes, resident_device_copy=resident_device_copy,
        side_slots=0, side_positions=SIDE_POSITIONS, resident_states=resident_states,
        layer_blocks=TP4_LAYER_BLOCKS, stream_slots=stream_slots, dspark_reserve_bytes=reserve)
    if not spec.first:
        for term in budget["terms"]:
            if term["name"] == "engram_row_cache":
                term.update(bytes=0, note=f"no Engram row service on pipeline stage {spec.stage}")
        budget["external_baseline_bytes"] = min(budget["external_baseline_bytes"], 2 * 10**9)
    budget["maximum_slots"] = blocks + stream_slots
    budget["external_baseline_bytes"] += ADDITIONAL_HOST_RESERVE_BYTES + co_tenant_bytes
    validate_memory_budget(budget)
    rule = derive_rule_h(budget, mem_total_bytes=mem_total_bytes)
    _require(rule["expert_slots"] == blocks,
             f"stage {spec.stage} rank {tp_rank} holds only {rule['expert_slots']} of {blocks} expert "
             "blocks (TP4 keeps every block resident)")
    activation = {
        "schema_version": 1, "runtime_abi": "mirage-model-runtime-v1",
        "target": plan["identity"], "model_package_dir": "model", "binding_receipt": "binding.json",
        "model_index_sha256": model_index_sha256,
        "limits": {"sessions": 1, "positions": POSITIONS,
                   "cuda_uma_ceiling_bytes": rule["cuda_uma_ceiling_bytes"]},
        "expert_pools": [{"pool_id": "text-routed", "kernel_id": colsplit.TP4_EXPERTS.kernel_id,
                          "quantization_id": colsplit.TP4_EXPERTS.quantization_id,
                          "slots": blocks, "stream_slots": stream_slots,
                          "demand_slots": 1 + spec.layers + VERIFY_SPAN_SETS, "prewarm_blocks": blocks}],
        "io": {"mode": "io-uring-direct", "queue_depth": blocks + stream_slots,
               "register_files": True, "register_buffers": "disabled"},
        "integrity": {"activation": "verified-model-binding", "fault": "retained-fd"},
    }
    terms = {term["name"]: term["bytes"] for term in rule["terms"]}
    totals = {
        "mem_total_bytes": mem_total_bytes,
        "mem_available_floor_bytes": rule["os_floor_bytes"] + ADDITIONAL_HOST_RESERVE_BYTES,
        "external_baseline_bytes": rule["external_baseline_bytes"] - ADDITIONAL_HOST_RESERVE_BYTES - co_tenant_bytes,
        "co_tenant_bytes": co_tenant_bytes,
        "additional_host_reserve_bytes": ADDITIONAL_HOST_RESERVE_BYTES,
        "resident_bytes": terms.get("resident_device_image", terms.get("resident_mapped", 0)),
        "session_state_bytes": (terms["runtime_state_bank"] + terms["runtime_state_bank_alignment"] +
                                terms["aux_slot_state"] + terms["checkpoints"] + terms["swap_scratch"]),
        "expert_bytes": blocks * colsplit.TP4_EXPERTS.slot_bytes,
        "expert_arena_bytes": (blocks + stream_slots) * colsplit.TP4_EXPERTS.slot_bytes,
        "dspark_reserve_bytes": reserve,
        "fixed_steady_state_bytes": rule["fixed_steady_state_bytes"],
        "headroom_bytes": rule["headroom_bytes"],
    }
    result = {
        "schema_version": 1, "kind": PROFILE_KIND, "tp_world": 4, "tp_rank": tp_rank,
        "host": TP4_HOSTS[tp_rank], "attention_profile": "flash_1017_v1", "pipeline": spec.to_dict(),
        "kernel_layout_sha256": colsplit.colsplit4_mxfp4_kernel_layout()["layout_sha256"],
        "positions": POSITIONS, "resident_states": resident_states, "side_slots": 0,
        "expert_block_count": blocks, "slot_bytes": colsplit.TP4_EXPERTS.slot_bytes,
        "slot_count": blocks, "stream_slots": stream_slots, "full_expert_residency": True,
        "memory_budget": budget, "memory_budget_sha256": _digest(budget), "rule_h": rule,
        "activation": activation, "activation_sha256": _digest(activation), "totals": totals,
        "derivation_inputs": {
            "plan": copy.deepcopy(plan), "model_index_sha256": model_index_sha256,
            "plan_sha256": plan_sha256, "resident_pack_bytes": resident_pack_bytes,
            "mem_total_bytes": mem_total_bytes, "dspark": dspark, "co_tenant_bytes": co_tenant_bytes,
            "resident_states": resident_states, "stream_slots": stream_slots,
            "resident_device_copy": resident_device_copy},
    }
    result["profile_sha256"] = _digest(result)
    return result


def validate_tp4_stage_profile(profile: dict) -> dict:
    """Rebuild every term from the recorded inputs; any difference rejects."""
    try:
        _require(profile["kind"] == PROFILE_KIND, "not a TP4 stage profile")
        expected = derive_tp4_stage_profile(tp_rank=profile["tp_rank"], **profile["derivation_inputs"])
    except MirageError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise MirageError("TP4 stage profile is malformed") from exc
    _require(_digest(profile) == _digest(expected), "stage profile differs from its complete derivation")
    return profile


def tp4_plan_digest(plan: dict) -> str:
    """sha256 of plan.json as the stage builders write it."""
    return hashlib.sha256((json.dumps(plan, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
