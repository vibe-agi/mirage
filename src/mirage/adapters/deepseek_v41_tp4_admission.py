"""Python mirror of the native TP group admission of one TP4 rank stage.

Line by line the checks of ``admit()`` in
runtime/experiments/deepseek_v41/serve/tp_group_target.cpp (module M7), with the
constants of serve/tp4_expert_format.hpp, so the stage documents M2 writes can
be proven admissible without a native build.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..errors import MirageError

WORLD, LAYERS, EXPERTS = 4, 40, 384
EXPERT_BLOCKS = LAYERS * EXPERTS
STREAM_SLOTS = EXPERTS  # tp4::stream_slots: one layer (keeps the write-combined Arena)
PAGED_STREAM_SLOTS = (STREAM_SLOTS, 2 * STREAM_SLOTS)  # S1: a paged pool's ring, one or two layers
VERIFY_SPAN_SETS = 3  # tp4::verify_span_sets: pipelined verify-span Lease sets (span_sets = free - 1)
DEMAND_SLOTS = 1 + LAYERS + VERIFY_SPAN_SETS  # tp4::demand_slots: decode's own + Windows + span sets
MINIMUM_SLOTS = EXPERTS  # one layer (the C++ check compares minimum_slots with stream_slots)
RESIDENT_STATES = 3  # tp4::resident_states: three resident 1M banks (M5)
DSPARK_RESERVE_BYTES = 2_649_623_144  # tp4::dspark_reserve_bytes (M12; M5: 2,368,809,576) (deepseek_v41_tp_profile.TP4_DSPARK_RESERVE_BYTES)
DSPARK_RESERVE_TERM = "dspark_drafter_reserve"
POSITIONS = 1_048_576
HOSTS = ("spark-2a59", "spark-33bb", "spark-bc70", "spark-c4e4")
KERNEL_ID = "deepseek_v41.fp4_routed_expert.colsplit4.v1"
LAYOUT_ID = "mirage.mxfp4.sm121.colsplit4.v1"
QUANTIZATION_ID = "fp4-e2m1-ue8m0-group32-v1"
SLOT_BYTES = 5_050_368
USEFUL_BYTES = (5_048_320, 5_048_320, 4_352_000, 4_352_000)
ARCHITECTURE_PROFILE = "deepseek-v41-flash-1017-mxfp4-sm121a-v1"
MODEL_ID = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
SOURCE_REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"
GRAPH_VARIANT_PREFIX = "deepseek-v41-flash-1017-text-decode-tp4-rank"
ATTENTION_KERNELS = ("deepseek_v41.attention.window.tp4_local_h16x1.v2",
                     "deepseek_v41.attention.full.tp4_local_h16x1_index32.v2",
                     "deepseek_v41.attention.reindex.tp4_local_h16x1_index32.v2",
                     "deepseek_v41.attention.reuse.tp4_local_h16x1.v2")
EMBEDDING_KERNEL = "deepseek_v41.embedding.tp4_local.v1"
LM_HEAD_KERNEL = "deepseek_v41.lm_head.tp4_local.v2"
ENGRAM_KERNEL = "deepseek_v41.engram_streamed.tp4_local.v1"
GIB = 1 << 30
OS_FLOOR_BYTES = 8 * GIB
ADDITIONAL_HOST_RESERVE_BYTES = 8 * GIB
MEM_AVAILABLE_FLOOR_BYTES = OS_FLOOR_BYTES + ADDITIONAL_HOST_RESERVE_BYTES
EXTERNAL_BASELINE_BYTES = (3_000_000_000, 2_000_000_000, 2_000_000_000, 2_000_000_000)
ENGRAM_ROW_CACHE_BYTES = 1_071_378_432
R4_STAGING_BYTES = WORLD * (8 << 20)
ENGRAM_ARTIFACTS = {"engram.layer1.rows.descriptor", "engram.layer1.rows.shard",
                    "engram.layer14.rows.descriptor", "engram.layer14.rows.shard"}


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise MirageError("TP group target: " + reason)


def canonical_sha(value) -> str:
    """nlohmann ``dump(-1, ' ', true)``: sorted keys, compact, ASCII escaped."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode()).hexdigest()


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _doc(path: Path):
    return json.loads(Path(path).read_bytes())


def _term(budget: dict, name: str):
    return next((row for row in budget["terms"] if row["name"] == name), None)


def derive_rule_h_mirror(budget: dict, mem_total: int) -> dict:
    """``derive_rule_h`` of tp_group_target.cpp (the document it compares)."""
    _require(set(budget) == {"schema_version", "kind", "model_index_sha256", "plan_sha256", "tp_rank",
                             "slot_bytes", "minimum_slots", "maximum_slots", "stream_slots",
                             "external_baseline_bytes", "os_floor_bytes", "terms"},
             "memory budget field set differs")
    _require(budget["schema_version"] == 1 and budget["kind"] == "mirage-memory-budget-rule-h-v1",
             "memory budget kind differs")
    slot, minimum = budget["slot_bytes"], budget["minimum_slots"]
    maximum, stream = budget["maximum_slots"], budget["stream_slots"]
    floor, external = budget["os_floor_bytes"], budget["external_baseline_bytes"]
    _require(slot > 0 and minimum > 0 and floor > 0 and minimum + stream <= maximum, "Rule H slot bounds differ")
    names, terms = set(), []
    for term in budget["terms"]:
        _require(set(term) == {"name", "bytes", "source", "loader_ledger", "steady_state", "note"},
                 "Rule H term field set differs")
        _require(term["name"] not in names and term["name"] != "expert_streaming_ring",
                 "Rule H term repeated or reserved: " + term["name"])
        _require(term["source"] in ("package", "plan", "declared", "measured") and
                 type(term["loader_ledger"]) is bool and type(term["steady_state"]) is bool and
                 type(term["note"]) is str, "Rule H term malformed: " + term["name"])
        names.add(term["name"])
        terms.append(term)
    terms.append({"name": "expert_streaming_ring", "bytes": stream * slot, "source": "declared",
                  "loader_ledger": True, "steady_state": True, "note": f"{stream} ring slots in the Expert Arena"})
    steady = sum(t["bytes"] for t in terms if t["steady_state"])
    outside = sum(t["bytes"] for t in terms if t["steady_state"] and not t["loader_ledger"])
    _require(mem_total > floor + external and mem_total - floor - external > steady,
             "Rule H: MemTotal - floor - X_ext cannot hold the fixed terms")
    available = mem_total - floor - external
    slots = min(maximum - stream, (available - steady) // slot)
    _require(slots >= minimum, f"Rule H: only {slots} Expert slots fit")
    return {"mem_total_bytes": mem_total, "os_floor_bytes": floor, "external_baseline_bytes": external,
            "available_bytes": available, "fixed_steady_state_bytes": steady, "expert_slots": slots,
            "stream_slots": stream, "expert_arena_bytes": slots * slot, "slot_bytes": slot,
            "headroom_bytes": available - steady - slots * slot,
            "cuda_uma_ceiling_bytes": available - outside, "terms": terms}


def validate_target(target: dict) -> None:
    _require(set(target) - {"overlay"} == {"schema_version", "kind", "tp_world", "architecture_profile", "model_id",
                             "source_revision", "source_layout_sha256", "served_model", "build_plan_sha256",
                             "kernel_id", "layout_id", "layout_sha256", "quantization_id", "target_sm",
                             "code_arch", "block_bytes", "package_sha256", "activation_sha256",
                             "profile_sha256", "release_build_id"}, "document field set differs")
    _require(target["schema_version"] == 1 and target["kind"] == "mirage.v41.tp-group-target" and
             target["tp_world"] == WORLD, "schema/kind/world differs")
    _require((target["architecture_profile"], target["model_id"], target["source_revision"]) ==
             (ARCHITECTURE_PROFILE, MODEL_ID, SOURCE_REVISION), "TP4 serves the official 1017 checkpoint only")
    _require((target["kernel_id"], target["layout_id"], target["quantization_id"], target["block_bytes"]) ==
             (KERNEL_ID, LAYOUT_ID, QUANTIZATION_ID, SLOT_BYTES), "routed Expert format is not colsplit4")
    _require((target["target_sm"], target["code_arch"]) == ("sm_121", "sm_121a"), "target architecture differs")
    for name in ("package_sha256", "activation_sha256", "profile_sha256"):
        _require(len(target[name]) == WORLD, name + " needs one digest per rank")
    if "overlay" in target:
        from mirage.adapters.deepseek_v41_tp4_overlay import validate_overlay
        validate_overlay(target["overlay"])


def _validate_plan(plan: dict, target: dict, rank: int) -> None:
    identity = plan["identity"]
    _require(identity["model_id"] == target["model_id"] and identity["revision"] == target["source_revision"] and
             identity["source_layout_sha256"] == target["source_layout_sha256"] and
             identity["graph_variant"] == GRAPH_VARIANT_PREFIX + str(rank) and
             identity["target_sm"] == target["target_sm"], f"rank Plan identity is not the TP4 graph of rank {rank}")
    _require(plan["limits"]["max_positions"] == POSITIONS and plan["limits"]["max_sessions"] == 1,
             "rank Plan lane/positions differ")
    domains = plan["routed_domains"]
    _require(len(domains) == LAYERS and len({d["layer_id"] for d in domains}) == LAYERS and all(
        d["layer_id"] < LAYERS and d["expert_count"] == EXPERTS and d["owned_expert_start"] == 0 and
        d["owned_expert_count"] == EXPERTS and d["expert_kernel_id"] == target["kernel_id"] and
        d["quantization_id"] == target["quantization_id"] for d in domains), "routed domain is not colsplit4")
    counts = dict(attention=0, embedding=0, lm_head=0, engram=0, routed=0)
    for node in plan["nodes"]:
        kernel = node["kernel_id"]
        _require("tp2_local" not in kernel and kernel != "deepseek_v41.fp8_shared_expert.v1",
                 "rank Plan contains a TP2 node kernel: " + kernel)
        if kernel.startswith("deepseek_v41.attention."):
            _require(kernel in ATTENTION_KERNELS, "attention kernel is not TP4: " + kernel)
            counts["attention"] += 1
        if kernel.startswith("deepseek_v41.embedding."):
            _require(kernel == EMBEDDING_KERNEL, "embedding kernel differs")
            counts["embedding"] += 1
        if kernel.startswith("deepseek_v41.lm_head."):
            _require(kernel == LM_HEAD_KERNEL, "LM head kernel differs")
            counts["lm_head"] += 1
        if kernel.startswith("deepseek_v41.engram_streamed."):
            _require(kernel == ENGRAM_KERNEL, "Engram kernel differs")
            counts["engram"] += 1
        if node.get("node_kind") == "routed-expert":
            _require(kernel == target["kernel_id"], "routed node kernel differs")
            counts["routed"] += 1
    _require(counts == dict(attention=LAYERS, embedding=1, lm_head=1, engram=2, routed=LAYERS),
             "rank Plan node inventory differs")


def _validate_expert_index(index: dict, target: dict, rank: int) -> None:
    slot, useful = target["block_bytes"], USEFUL_BYTES[rank]
    _require(index["owner"] == f"rank{rank}" and index["kernel_id"] == target["kernel_id"] and
             index["quantization_id"] == target["quantization_id"] and index["arena_slot_bytes"] == slot and
             index["pack_bytes"] == EXPERT_BLOCKS * slot and
             index["quantization"]["layout_sha256"] == target["layout_sha256"],
             "colsplit4 Expert index identity/geometry differs")
    blocks = index["blocks"]
    _require(len(blocks) == EXPERT_BLOCKS, "colsplit4 Expert index needs 15,360 blocks")
    for i, block in enumerate(blocks):
        _require(block["layer_id"] == i // EXPERTS and block["expert_id"] == i % EXPERTS and
                 block["stored_bytes"] == slot and block["useful_bytes"] == useful and
                 block["padding_bytes"] == slot - useful, f"colsplit4 block {i} differs from rank {rank}'s cut")


def expert_residency(profile: dict) -> tuple[bool, int]:
    """``expert_residency()`` of tp_group_target.cpp (A4): (full, cache slots). Full:
    every one of the 15,360 blocks resident. Paged: the profile's ``slot_count`` S with
    one layer <= S < 15,360; every geometry check below then uses S."""
    full, slots = profile["full_expert_residency"], profile["slot_count"]
    _require(type(full) is bool and type(slots) is int, "TP4 profile residency fields differ")
    _require(slots == EXPERT_BLOCKS if full else MINIMUM_SLOTS <= slots < EXPERT_BLOCKS,
             "TP4 profile residency differs (full: 15,360 slots; paged: one layer .. 15,359)")
    return full, slots


def admit_tp4_rank_stage(stage: Path, target: dict, rank: int, host_mem_total: int) -> dict:
    """Mirror of ``admit()``; returns the Rule H numbers (as the native side)."""
    validate_target(target)
    _require(0 <= rank < WORLD, f"rank {rank} is outside the group")
    stage = Path(stage)
    activation_path, model_index_path = stage / "activation.json", stage / "model" / "model.index.json"
    _require(_sha_file(activation_path) == target["activation_sha256"][rank], "activation bytes differ")
    _require(_sha_file(model_index_path) == target["package_sha256"][rank], "model index bytes differ")
    activation, model = _doc(activation_path), _doc(model_index_path)
    if "overlay" in target:
        resident_path = stage / "model/resident/index.json"
        resident = _doc(resident_path)
        _require(model["resident"]["relative_path"] == "resident/index.json" and
                 model["resident"]["index_sha256"] == _sha_file(resident_path) and
                 resident["pack_sha256"] == target["overlay"]["resident_pack_sha256"][rank],
                 "overlay resident pack differs from target")
    plan_sha, plan = _sha_file(stage / "model" / "plan.json"), _doc(stage / "model" / "plan.json")
    _validate_plan(plan, target, rank)
    control = _doc(stage / "control.json")
    _require(control["kind"] == "deepseek-v41-tp4-rank-build-control" and control["tp_world"] == 4 and
             control["tp_rank"] == rank and control["build_plan_sha256"] == target["build_plan_sha256"] and
             control["model_plan_sha256"] == plan_sha and control["model_id"] == target["model_id"] and
             control["revision"] == target["source_revision"] and
             control["source_layout_sha256"] == target["source_layout_sha256"] and
             control["host"] == HOSTS[rank] and control["max_positions"] == POSITIONS,
             "build control differs from the target")
    owner = f"rank{rank}"
    expert_path = f"experts/{owner}/index.json"
    _require(model["identity"] == plan["identity"] and model["plan"]["relative_path"] == "plan.json" and
             model["plan"]["index_sha256"] == plan_sha and len(model["experts"]) == 1 and
             model["experts"][0]["owner"] == owner and model["experts"][0]["relative_path"] == expert_path and
             model["experts"][0]["index_sha256"] == _sha_file(stage / "model" / expert_path) and
             model["totals"]["expert_blocks"] == EXPERT_BLOCKS, "model index Plan/Expert pins differ")
    artifacts = {a["artifact_id"] for a in model.get("artifacts", [])}
    _require(artifacts == (ENGRAM_ARTIFACTS if rank == 0 else set()), "Engram row stores belong to rank 0 only")
    _validate_expert_index(_doc(stage / "model" / expert_path), target, rank)
    profile = _doc(stage / "tp4-profile.json")
    profile_sha = profile.pop("profile_sha256")
    _require(profile_sha == canonical_sha(profile) and profile_sha == target["profile_sha256"][rank],
             "TP4 profile digest differs from the target")
    # S1: a paged pool may stream through a two-layer ring; a full pool keeps one layer.
    paged_profile = profile.get("full_expert_residency") is False
    stream = profile["stream_slots"] if paged_profile else STREAM_SLOTS
    _require(stream in (PAGED_STREAM_SLOTS if paged_profile else (STREAM_SLOTS,)),
             "TP4 stream slots must be one layer (a paged pool: one or two layers)")
    _require(profile["schema_version"] == 1 and profile["kind"] == "deepseek-v41-tp4-rank-profile" and
             profile["tp_world"] == 4 and profile["tp_rank"] == rank and profile["host"] == HOSTS[rank] and
             profile["attention_profile"] == "flash_1017_v1" and
             profile["kernel_layout_sha256"] == target["layout_sha256"] and profile["positions"] == POSITIONS and
             profile["expert_block_count"] == EXPERT_BLOCKS and profile["slot_bytes"] == target["block_bytes"] and
             profile["stream_slots"] == stream, "TP4 profile identity/geometry differs")
    full, slots = expert_residency(profile)
    _require(canonical_sha(profile["activation"]) == canonical_sha(activation) and
             profile["activation_sha256"] == canonical_sha(activation), "profile activation differs")
    budget = _doc(stage / "memory-budget.json")
    _require(canonical_sha(profile["memory_budget"]) == canonical_sha(budget) and
             profile["memory_budget_sha256"] == canonical_sha(budget), "profile memory budget differs")
    _require(budget["model_index_sha256"] == target["package_sha256"][rank] and budget["plan_sha256"] == plan_sha and
             budget["tp_rank"] == rank and budget["slot_bytes"] == target["block_bytes"] and
             budget["minimum_slots"] == MINIMUM_SLOTS and budget["stream_slots"] == stream and
             (budget["maximum_slots"] == EXPERT_BLOCKS + stream if full else
              slots + stream <= budget["maximum_slots"] <= EXPERT_BLOCKS + stream) and
             budget["os_floor_bytes"] == OS_FLOOR_BYTES and
             # A3: a paged rank charges the other rank processes of its host (co-tenants).
             (budget["external_baseline_bytes"] == EXTERNAL_BASELINE_BYTES[rank] + ADDITIONAL_HOST_RESERVE_BYTES
              if full else
              budget["external_baseline_bytes"] >= EXTERNAL_BASELINE_BYTES[rank] + ADDITIONAL_HOST_RESERVE_BYTES),
             "memory budget geometry/reserves differ")
    collectives = _term(budget, "cuda_context_collectives")
    _require(collectives is not None and collectives["steady_state"] is True and
             collectives["bytes"] >= R4_STAGING_BYTES, "budget must declare cuda_context_collectives")
    bank = _term(budget, "runtime_state_bank")
    banks = profile["resident_states"] if not full else RESIDENT_STATES  # A3: a paged rank holds 1..3
    _require(type(banks) is int and 1 <= banks <= RESIDENT_STATES, "stage resident banks must be 1..3")
    _require(bank is not None and bank["steady_state"] is True and bank["bytes"] > 0 and
             profile["side_slots"] == 0 and profile["resident_states"] == banks,
             f"TP4 serves {banks} resident banks (runtime_state_bank, resident_states, side_slots=0)")
    reserve = _term(budget, DSPARK_RESERVE_TERM)
    if full:
        _require(reserve is not None and reserve["steady_state"] is True and
                 reserve["bytes"] == DSPARK_RESERVE_BYTES ==
                 profile["derivation_inputs"]["dspark_reserve_bytes"] == profile["totals"]["dspark_reserve_bytes"],
                 f"TP4 budget must reserve {DSPARK_RESERVE_BYTES} B for the DSpark drafter ({DSPARK_RESERVE_TERM})")
    else:  # a paged rank refuses DSpark (A4): the pin or 0 (A3), recorded consistently
        _require(reserve is not None and reserve["steady_state"] is True and
                 reserve["bytes"] in (0, DSPARK_RESERVE_BYTES) and
                 reserve["bytes"] == profile["derivation_inputs"]["dspark_reserve_bytes"] ==
                 profile["totals"]["dspark_reserve_bytes"],
                 f"paged TP4 rank DSpark reserve differs (the pin {DSPARK_RESERVE_BYTES} or 0)")
    engram = _term(budget, "engram_row_cache")
    _require(engram is not None and engram["bytes"] == (ENGRAM_ROW_CACHE_BYTES if rank == 0 else 0),
             "Engram row cache term differs (rank 0 only)")
    mem_total = profile["derivation_inputs"]["mem_total_bytes"]
    _require(host_mem_total >= mem_total, f"host MemTotal {host_mem_total} is below the profile's {mem_total}")
    rule = derive_rule_h_mirror(budget, mem_total)
    _require(canonical_sha(profile["rule_h"]) == canonical_sha(rule), "profile Rule H differs")
    _require(rule["expert_slots"] == slots, f"rank {rank} holds {rule['expert_slots']} blocks, its profile {slots}"
             + (" (full residency keeps every block resident)" if full else ""))
    totals = profile["totals"]
    _require(totals["mem_available_floor_bytes"] == MEM_AVAILABLE_FLOOR_BYTES and
             totals["headroom_bytes"] == rule["headroom_bytes"] and
             totals["expert_arena_bytes"] == (slots + stream) * target["block_bytes"],
             "profile totals differ from the Rule H derivation")
    _require(canonical_sha(activation["target"]) == canonical_sha(plan["identity"]) and
             activation["model_index_sha256"] == target["package_sha256"][rank] and
             activation["model_package_dir"] == "model" and activation["binding_receipt"] == "binding.json",
             "activation package binding differs")
    _require(activation["limits"] == {"sessions": 1, "positions": POSITIONS,
                                      "cuda_uma_ceiling_bytes": rule["cuda_uma_ceiling_bytes"]},
             "activation limits differ from the rank's Rule H")
    pools = activation["expert_pools"]
    prewarm = pools[0].get("prewarm_blocks") if type(pools) is list and len(pools) == 1 else None
    _require(type(prewarm) is int and (prewarm == EXPERT_BLOCKS if full else 0 <= prewarm <= slots) and
             pools == [{"pool_id": "text-routed", "kernel_id": target["kernel_id"],
                        "quantization_id": target["quantization_id"],
                        "slots": slots, "stream_slots": stream,
                        "demand_slots": DEMAND_SLOTS, "prewarm_blocks": prewarm}],
             "activation Expert pool must hold and prewarm all 15,360 blocks" if full else
             "activation paged Expert pool differs (its profile's slots, prewarm <= slots)")
    _require(activation["io"] == {"mode": "io-uring-direct", "queue_depth": slots + stream,
                                  "register_files": True, "register_buffers": "disabled"}, "activation I/O differs")
    _require(activation["integrity"] == {"activation": "verified-model-binding", "fault": "retained-fd"},
             "activation integrity differs")
    for name in ("binding.json", "mounts.json"):
        _require((stage / name).is_file(), "stage is missing " + name)
    return dict(rule, rank=rank, collectives_bytes=collectives["bytes"],
                mem_available_floor_bytes=MEM_AVAILABLE_FLOOR_BYTES, full_expert_residency=full,
                prewarm_blocks=prewarm, resident_states=banks)
