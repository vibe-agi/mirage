"""Pure metadata-only TP4 group profiles (one tensor-parallel group of 4 hosts).

docs/plans/deepseek-v41-tp4-dspark.md §2 and §4. Not a pipeline: every rank runs
all 40 layers on its world-4 shard, so this is separate from
``deepseek_v41_pipeline_profile`` (which stays the TP2xPP2 ledger).

Per rank, exactly what the native TP group admission reads
(runtime/experiments/deepseek_v41/serve/tp_group_target.cpp): the Rule H
budget of the TP4 rank Plan (three resident 1,048,576-position banks, no side
slots, the DSpark drafter reserve, colsplit4 slots), the H1 derivation on that host's
MemTotal, and the activation with every one of the 15,360 colsplit4 blocks
resident and prewarmed, plus the one-layer stream ring (384 slots): the native
store write-combines the Arena only for a streaming pool (package_runtime.cpp
write_combined_arena), and the WC Arena is what reads at device speed on GB10,
so the ring stays even though prewarm makes every block resident. A rank whose budget cannot hold all blocks fails
closed unless its profile is explicitly paged.

Paged Expert pool (docs/plans/2026-10-27-tp-world-n.md module A4,
``expert_residency="paged"``): the cache holds ``slots`` < 15,360 blocks (Rule H's
count, optionally capped by ``expert_slots`` through the budget's ``maximum_slots``),
``prewarm_blocks`` of them are read at start (default: all ``slots``), and misses are
read from the rank's expert pack on demand. The serve then runs the host-routed
decode path (the same colsplit4 arithmetic over an LRU/LFU cache) instead of the
device-routed Windows (docs/plans/2026-10-27-a4-paged-experts.md). The default
(``"full"``) derives exactly the profile it derived before A4.
No file is read and no payload identity is admitted.
"""
from __future__ import annotations

import copy
import hashlib
import json

from ..errors import MirageError
from ..model_package import validate_model_plan
from ..rule_h import derive_rule_h
from . import deepseek_v41_nvfp4_colsplit as colsplit
from .deepseek_v41_budget import SIDE_POSITIONS, TP4_LAYER_BLOCKS, deepseek_v41_memory_budget
from .deepseek_v41_plan import deepseek_v41_rank_graph_variant

PROFILE_KIND = "deepseek-v41-tp4-rank-profile"
GROUP_KIND = "deepseek-v41-tp4-group-profile"
TP4_HOSTS = ("spark-2a59", "spark-33bb", "spark-bc70", "spark-c4e4")  # ring order, rank 0..3
POSITIONS = 1_048_576
EXPERT_BLOCKS = 40 * colsplit.EXPERTS
STREAM_SLOTS = TP4_LAYER_BLOCKS  # one-layer ring: keeps the write-combined Arena
# Demand slots (serve/tp4_expert_format.hpp demand_slots): the decode's own, one
# per layer held by the serve's prepared device-routed Expert Windows, and the
# verify-span Lease sets. serve/prefill_bindings.cpp span_sets(): free = demand -
# windows, sets = free - 1 (the decode's own slot), so 3 pipelined span sets need
# 44 (M5; 41 gave one set).
VERIFY_SPAN_SETS = 3
DEMAND_SLOTS = 1 + 40 + VERIFY_SPAN_SETS
MINIMUM_SLOTS = TP4_LAYER_BLOCKS  # Rule H floor: one layer
# Resident 1M banks (the cursor frontend's histories): 4 until M5; 3 frees ~3.4 GB
# per rank for the DSpark drafter (docs/plans/deepseek-v41-dspark-integration.md
# decision 2: main session + one subagent + one spare).
RESIDENT_STATES = 3
# M5: the budget's dspark_drafter_reserve term, one value for every rank, pinned
# here and in the admissions; deepseek_v41_dspark_plan.deepseek_v41_dspark_reserve_bytes
# derives it (the drafter Plan at RESIDENT_STATES slots over the 1017 inventory) and
# tests tie the pin to that derivation. M12 breakdown (B): resident device image
# 594,542,592 (the M2 pack 260,677,632 + the drafter's own BF16 head quarter
# 330,956,800, + 2 MiB slack, MiB-rounded) + Expert arena 384 x 5,050,368 =
# 1,939,341,312 + page table 9,216 + runtime state bank 44,686,450 (2 x the largest
# workspace: attention 8 MiB; the M12 head needs none) + bank alignment 2,550 +
# main_hidden export 3,932,160 + scratch margin 67,108,864.
TP4_DSPARK_RESERVE_BYTES = 2_649_623_144
# The previous pin (M5: the drafter head borrowed the target's FP32 quarter): the only
# value a re-derivation may move from (rederive_profile.py).
TP4_DSPARK_RESERVE_BYTES_M5 = 2_368_809_576
# Pinned MemTotal for every rank: below any value the four hosts have reported
# (127,598,768-127,598,772 kB; a host's MemTotal moves by a few KB between boots,
# and admission requires host MemTotal >= the profile's). Costs ~96 MB of Rule H
# headroom per rank and never fails a boot over the wobble.
TP4_MEM_TOTAL_BYTES = 130_560_000_000
# Rule H: MemAvailable >= 16 GiB = the 8 GiB OS floor + this reserve, added to
# the external baseline exactly as the native and pipeline profiles do.
ADDITIONAL_HOST_RESERVE_BYTES = 8 * 1024**3
# A4: the Expert residency modes. "full": every block resident and prewarmed (the
# production profile, the only one before A4). "paged": a bounded cache, misses read
# from the rank's expert pack (serve/v41_serve.cpp; tp_group_target.cpp admits it).
EXPERT_RESIDENCY_MODES = ("full", "paged")


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise MirageError("TP4 profile: " + reason)


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def derive_tp4_rank_profile(*, plan: dict, tp_rank: int, model_index_sha256: str, plan_sha256: str,
                            resident_pack_bytes: int, mem_total_bytes: int | None = None,
                            dspark_reserve_bytes: int = TP4_DSPARK_RESERVE_BYTES,
                            resident_device_copy: bool = True, expert_residency: str = "full",
                            expert_slots: int | None = None, prewarm_blocks: int | None = None) -> dict:
    """One rank's ledger and activation; deterministic in its inputs.

    ``mem_total_bytes`` defaults to TP4_MEM_TOTAL_BYTES, a pin below every host's
    MemTotal; the serve requires its host to have at least it. ``dspark_reserve_bytes``
    defaults to the M5 pin; the admissions accept only that value.

    ``expert_residency="paged"`` (A4) derives a bounded pool: ``expert_slots`` (optional,
    MINIMUM_SLOTS..15,359) caps the cache through the budget's ``maximum_slots``; Rule H
    may give fewer; the result must be below 15,360 (a pool that holds every block is
    the full profile). ``prewarm_blocks`` (default: every slot) are read at start.
    """
    if mem_total_bytes is None:
        mem_total_bytes = TP4_MEM_TOTAL_BYTES
    _require(expert_residency in EXPERT_RESIDENCY_MODES, f"expert_residency must be one of {EXPERT_RESIDENCY_MODES}")
    paged = expert_residency == "paged"
    _require(paged or (expert_slots is None and prewarm_blocks is None),
             "expert_slots and prewarm_blocks belong to the paged Expert pool")
    _require(expert_slots is None or (type(expert_slots) is int and MINIMUM_SLOTS <= expert_slots < EXPERT_BLOCKS),
             f"expert_slots must be an integer in [{MINIMUM_SLOTS}, {EXPERT_BLOCKS})")
    admitted = validate_model_plan(plan)
    _require(type(tp_rank) is int and 0 <= tp_rank < 4 and plan["identity"]["graph_variant"] ==
             deepseek_v41_rank_graph_variant(tp_rank, attention_profile="flash_1017_v1", tp_world=4),
             "plan is not the TP4 rank Plan of this rank")
    _require(admitted.max_positions == POSITIONS and admitted.max_sessions == 1,
             "TP4 requires the one-lane 1,048,576-position Plan")
    domains = plan["routed_domains"]
    _require(len(domains) == 40 and all(
        (d["owned_expert_start"], d["owned_expert_count"], d["expert_kernel_id"]) ==
        (0, colsplit.EXPERTS, colsplit.TP4_EXPERTS.kernel_id) for d in domains),
        "TP4 routed domains must own all 384 colsplit4 experts")
    budget = deepseek_v41_memory_budget(
        plan, tp_rank=tp_rank, model_index_sha256=model_index_sha256, plan_sha256=plan_sha256,
        resident_pack_bytes=resident_pack_bytes, expert_block_count=EXPERT_BLOCKS,
        slot_bytes=colsplit.TP4_EXPERTS.slot_bytes, resident_device_copy=resident_device_copy,
        side_slots=0, side_positions=SIDE_POSITIONS, resident_states=RESIDENT_STATES,
        layer_blocks=TP4_LAYER_BLOCKS, stream_slots=STREAM_SLOTS,
        dspark_reserve_bytes=dspark_reserve_bytes)
    _require(budget["minimum_slots"] == MINIMUM_SLOTS, "Rule H floor differs from one layer")
    # Physical Arena slots: the whole cache (or the paged cap) plus the one-layer stream ring.
    budget["maximum_slots"] = (expert_slots if expert_slots is not None else EXPERT_BLOCKS) + STREAM_SLOTS
    budget["external_baseline_bytes"] += ADDITIONAL_HOST_RESERVE_BYTES
    rule = derive_rule_h(budget, mem_total_bytes=mem_total_bytes)
    slots = rule["expert_slots"]
    if paged:
        _require(slots < EXPERT_BLOCKS, f"rank {tp_rank} holds all {EXPERT_BLOCKS} expert blocks: "
                 "derive the full-residency profile")
        prewarm = slots if prewarm_blocks is None else prewarm_blocks
        _require(type(prewarm) is int and 0 <= prewarm <= slots, f"prewarm_blocks must be in [0, {slots}]")
    else:
        _require(slots == EXPERT_BLOCKS,
                 f"rank {tp_rank} holds only {slots} of {EXPERT_BLOCKS} expert blocks "
                 "(full residency; a bounded pool needs expert_residency='paged')")
        prewarm = EXPERT_BLOCKS
    activation = {
        "schema_version": 1, "runtime_abi": "mirage-model-runtime-v1",
        "target": plan["identity"], "model_package_dir": "model", "binding_receipt": "binding.json",
        "model_index_sha256": model_index_sha256,
        "limits": {"sessions": 1, "positions": POSITIONS,
                   "cuda_uma_ceiling_bytes": rule["cuda_uma_ceiling_bytes"]},
        "expert_pools": [{"pool_id": "text-routed", "kernel_id": colsplit.TP4_EXPERTS.kernel_id,
                          "quantization_id": colsplit.TP4_EXPERTS.quantization_id,
                          "slots": slots, "stream_slots": STREAM_SLOTS, "demand_slots": DEMAND_SLOTS,
                          "prewarm_blocks": prewarm}],
        "io": {"mode": "io-uring-direct", "queue_depth": slots + STREAM_SLOTS,
               "register_files": True, "register_buffers": "disabled"},
        "integrity": {"activation": "verified-model-binding", "fault": "retained-fd"},
    }
    terms = {term["name"]: term["bytes"] for term in rule["terms"]}
    totals = {
        "mem_total_bytes": mem_total_bytes, "mem_available_floor_bytes": rule["os_floor_bytes"] + ADDITIONAL_HOST_RESERVE_BYTES,
        "external_baseline_bytes": rule["external_baseline_bytes"] - ADDITIONAL_HOST_RESERVE_BYTES,
        "additional_host_reserve_bytes": ADDITIONAL_HOST_RESERVE_BYTES,
        "resident_bytes": terms.get("resident_device_image", terms.get("resident_mapped", 0)),
        "session_state_bytes": (terms["runtime_state_bank"] + terms["runtime_state_bank_alignment"] +
                                terms["aux_slot_state"] + terms["checkpoints"] + terms["swap_scratch"]),
        "expert_arena_bytes": (slots + STREAM_SLOTS) * colsplit.TP4_EXPERTS.slot_bytes,
        "dspark_reserve_bytes": dspark_reserve_bytes,
        "fixed_steady_state_bytes": rule["fixed_steady_state_bytes"],
        "headroom_bytes": rule["headroom_bytes"],
    }
    result = {
        "schema_version": 1, "kind": PROFILE_KIND, "tp_world": 4, "tp_rank": tp_rank,
        "host": TP4_HOSTS[tp_rank], "attention_profile": "flash_1017_v1",
        "kernel_layout_sha256": colsplit.colsplit4_mxfp4_kernel_layout()["layout_sha256"],
        "positions": POSITIONS, "resident_states": RESIDENT_STATES, "side_slots": 0,
        "expert_block_count": EXPERT_BLOCKS, "slot_bytes": colsplit.TP4_EXPERTS.slot_bytes,
        "slot_count": slots, "stream_slots": STREAM_SLOTS, "full_expert_residency": not paged,
        "memory_budget": budget, "memory_budget_sha256": _digest(budget), "rule_h": rule,
        "activation": activation, "activation_sha256": _digest(activation), "totals": totals,
        "derivation_inputs": {
            "plan": copy.deepcopy(plan), "model_index_sha256": model_index_sha256,
            "plan_sha256": plan_sha256, "resident_pack_bytes": resident_pack_bytes,
            "mem_total_bytes": mem_total_bytes, "dspark_reserve_bytes": dspark_reserve_bytes,
            "resident_device_copy": resident_device_copy},
    }
    if paged:  # recorded only for the paged pool: the full profile keeps its pre-A4 bytes
        result["derivation_inputs"].update(expert_residency=expert_residency, expert_slots=expert_slots,
                                           prewarm_blocks=prewarm_blocks)
    result["profile_sha256"] = _digest(result)
    return result


def validate_tp4_rank_profile(profile: dict) -> dict:
    """Rebuild every term from the recorded inputs; any difference rejects."""
    try:
        facts = profile["derivation_inputs"]
        expected = derive_tp4_rank_profile(tp_rank=profile["tp_rank"], **facts)
    except MirageError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise MirageError("TP4 profile is malformed") from exc
    _require(_digest(profile) == _digest(expected), "profile differs from its complete derivation")
    return profile


def derive_tp4_group_profiles(ranks: list[dict]) -> dict:
    """All four ranks (inputs ordered by rank); their Plans must be one graph."""
    _require(type(ranks) is list and len(ranks) == 4 and
             [item.get("tp_rank") for item in ranks] == [0, 1, 2, 3], "requires ranks 0..3 in order")
    profiles = [derive_tp4_rank_profile(**item) for item in ranks]
    shape = {(json.dumps({k: p["derivation_inputs"]["plan"][k] for k in ("buffers", "limits")},
                         sort_keys=True)) for p in profiles}
    _require(len(shape) == 1, "rank Plans differ outside their rank fields")
    summary = [{"tp_rank": p["tp_rank"], "host": p["host"], **p["totals"]} for p in profiles]
    group = {"schema_version": 1, "kind": GROUP_KIND, "tp_world": 4, "hosts": list(TP4_HOSTS),
             "ranks": profiles, "summary": summary}
    group["group_sha256"] = _digest({"ranks": [p["profile_sha256"] for p in profiles]})
    return group
