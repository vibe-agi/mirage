"""TP4 group profiles: Rule H, full Expert residency and activations per rank."""

from __future__ import annotations

import copy

import pytest

from test_deepseek_v41_tp4_plan import native, plans  # noqa: F401  (fixtures)

from mirage.adapters import deepseek_v41_nvfp4_colsplit as colsplit
from mirage.adapters.deepseek_v41_tp_profile import (
    DEMAND_SLOTS,
    RESIDENT_STATES,
    TP4_DSPARK_RESERVE_BYTES,
    TP4_HOSTS,
    VERIFY_SPAN_SETS,
    derive_tp4_group_profiles,
    derive_tp4_rank_profile,
    validate_tp4_rank_profile,
)
from mirage.errors import MirageError

MEM_TOTAL = 127_600_752 * 1024  # GB10 /proc/meminfo
RESIDENT_PACK = 3_573_000_000


def _inputs(plans, **extra):
    return [dict(plan=plan, tp_rank=rank, model_index_sha256=f"{rank}" * 64,
                 plan_sha256="b" * 64, resident_pack_bytes=RESIDENT_PACK,
                 mem_total_bytes=MEM_TOTAL, **extra) for rank, plan in enumerate(plans)]


def test_group_profiles_hold_every_expert_block_on_every_rank(plans):  # noqa: F811
    group = derive_tp4_group_profiles(_inputs(plans, dspark_reserve_bytes=0))
    assert [p["host"] for p in group["ranks"]] == list(TP4_HOSTS) == [
        "spark-2a59", "spark-33bb", "spark-bc70", "spark-c4e4"]
    for rank, profile in enumerate(group["ranks"]):
        assert profile["tp_rank"] == rank and profile["tp_world"] == 4
        assert profile["full_expert_residency"] is True
        pool = profile["activation"]["expert_pools"][0]
        assert (pool["kernel_id"], pool["quantization_id"], pool["slots"], pool["stream_slots"],
                pool["prewarm_blocks"]) == (colsplit.TP4_EXPERTS.kernel_id,
                                            colsplit.TP4_EXPERTS.quantization_id, 15360, 384, 15360)
        assert profile["activation"]["io"]["queue_depth"] == 15360 + 384
        assert profile["activation"]["limits"]["positions"] == 1_048_576
        assert profile["side_slots"] == 0 and profile["resident_states"] == 3
        assert pool["demand_slots"] == 44 == 1 + 40 + 3  # decode's own + Windows + 3 span sets
        assert {t["name"]: t["bytes"] for t in profile["memory_budget"]["terms"]}["runtime_state_bank"] > 0
        totals = profile["totals"]
        assert totals["expert_arena_bytes"] == (15360 + 384) * colsplit.TP4_EXPERTS.slot_bytes
        assert totals["headroom_bytes"] > 0
        assert totals["mem_available_floor_bytes"] == 16 * 1024**3
        assert validate_tp4_rank_profile(profile) == profile
    summary = group["summary"]
    assert [row["tp_rank"] for row in summary] == [0, 1, 2, 3]
    assert summary[0]["headroom_bytes"] < summary[1]["headroom_bytes"]  # frontend + Engram


def test_profile_fails_closed_when_experts_do_not_all_fit(plans):  # noqa: F811
    with pytest.raises(MirageError):
        derive_tp4_rank_profile(**_inputs(plans, dspark_reserve_bytes=40 * 10**9)[0])
    with pytest.raises(MirageError):
        derive_tp4_rank_profile(**dict(_inputs(plans)[1], tp_rank=2))
    profile = derive_tp4_rank_profile(**_inputs(plans)[3])
    forged = copy.deepcopy(profile)
    forged["activation"]["expert_pools"][0]["slots"] = 15000
    with pytest.raises(MirageError):
        validate_tp4_rank_profile(forged)
    with pytest.raises(MirageError):
        derive_tp4_group_profiles(_inputs(plans)[:3])


def test_m5_pins_three_banks_three_span_sets_and_the_drafter_reserve(plans):  # noqa: F811
    """M5 (docs/plans/deepseek-v41-dspark-m5-rebind.md): 3 resident banks, 44 demand
    slots (serve/prefill_bindings.cpp span_sets: free = 44 - 40 Windows = 4, sets =
    free - 1 = 3) and the drafter reserve as the default of every TP4 profile."""
    assert (RESIDENT_STATES, VERIFY_SPAN_SETS, DEMAND_SLOTS) == (3, 3, 44)
    free = DEMAND_SLOTS - 40
    assert (free - 1 if free > 2 else 1) == 3
    for rank, plan in enumerate(plans):
        profile = derive_tp4_rank_profile(**{k: v for k, v in _inputs(plans)[rank].items()})
        terms = {t["name"]: t["bytes"] for t in profile["memory_budget"]["terms"]}
        assert terms["dspark_drafter_reserve"] == TP4_DSPARK_RESERVE_BYTES == 2_649_623_144  # M12
        assert profile["derivation_inputs"]["dspark_reserve_bytes"] == TP4_DSPARK_RESERVE_BYTES
        assert profile["totals"]["dspark_reserve_bytes"] == TP4_DSPARK_RESERVE_BYTES
        assert profile["resident_states"] == 3
        # 3 banks: the bank term is 3/4 of the four-bank term up to alignment slack;
        # checkpoints: 10 per bank (KV2), 3 x 10 x 5,267,456 B.
        checkpoint = {t["name"]: t["bytes"] for t in profile["memory_budget"]["terms"]}["checkpoints"]
        assert checkpoint == 30 * 5_267_456 and terms["runtime_state_bank"] > 10 * 10**9
        assert validate_tp4_rank_profile(profile) == profile
    group = derive_tp4_group_profiles(_inputs(plans))
    assert all(p["totals"]["headroom_bytes"] > 0 for p in group["ranks"])


def test_paged_profile_bounds_the_pool_and_keeps_the_full_profile_bytes(plans):  # noqa: F811
    """A4 (docs/plans/2026-10-27-a4-paged-experts.md): expert_residency="paged" with a
    cap derives slots < 15,360 through the budget's maximum_slots; the full profile's
    derivation inputs (and so its digest) carry no A4 field."""
    slot = colsplit.TP4_EXPERTS.slot_bytes
    full = derive_tp4_rank_profile(**_inputs(plans)[2])
    assert "expert_residency" not in full["derivation_inputs"]
    for cap, prewarm in ((7680, None), (3840, 0), (384, 100)):
        kwargs = dict(_inputs(plans)[2], expert_residency="paged", expert_slots=cap, prewarm_blocks=prewarm)
        profile = derive_tp4_rank_profile(**kwargs)
        pool = profile["activation"]["expert_pools"][0]
        assert profile["full_expert_residency"] is False and profile["slot_count"] == cap
        assert profile["rule_h"]["expert_slots"] == cap and profile["memory_budget"]["maximum_slots"] == cap + 384
        assert (pool["slots"], pool["stream_slots"], pool["prewarm_blocks"], pool["demand_slots"]) == (
            cap, 384, cap if prewarm is None else prewarm, 44)
        assert profile["activation"]["io"]["queue_depth"] == cap + 384
        assert profile["totals"]["expert_arena_bytes"] == (cap + 384) * slot
        assert profile["totals"]["headroom_bytes"] > full["totals"]["headroom_bytes"]
        assert profile["derivation_inputs"]["expert_residency"] == "paged"
        assert validate_tp4_rank_profile(profile) == profile
        assert profile["profile_sha256"] != full["profile_sha256"]


def test_paged_profile_takes_rule_h_slots_on_a_small_host(plans):  # noqa: F811
    """Without a cap the paged pool holds what Rule H gives (here a host 40 GB short)."""
    small = dict(_inputs(plans)[1], mem_total_bytes=MEM_TOTAL - 40 * 10**9)
    with pytest.raises(MirageError, match="paged"):
        derive_tp4_rank_profile(**small)
    profile = derive_tp4_rank_profile(**small, expert_residency="paged")
    slots = profile["slot_count"]
    assert 384 <= slots < 15360 and slots == profile["rule_h"]["expert_slots"]
    assert profile["memory_budget"]["maximum_slots"] == 15360 + 384
    assert profile["activation"]["expert_pools"][0]["prewarm_blocks"] == slots
    assert validate_tp4_rank_profile(profile) == profile


def test_paged_profile_rejects_malformed_requests(plans):  # noqa: F811
    base = _inputs(plans)[3]
    with pytest.raises(MirageError, match="holds all"):  # everything fits: that is the full profile
        derive_tp4_rank_profile(**base, expert_residency="paged")
    for bad in (dict(expert_residency="streamed"), dict(expert_slots=7680), dict(prewarm_blocks=0),
                dict(expert_residency="paged", expert_slots=383),
                dict(expert_residency="paged", expert_slots=15360),
                dict(expert_residency="paged", expert_slots=7680, prewarm_blocks=7681),
                dict(expert_residency="paged", expert_slots=7680, prewarm_blocks=-1)):
        with pytest.raises(MirageError):
            derive_tp4_rank_profile(**base, **bad)
    profile = derive_tp4_rank_profile(**base, expert_residency="paged", expert_slots=7680)
    forged = copy.deepcopy(profile)
    forged["activation"]["expert_pools"][0]["slots"] = 15360
    with pytest.raises(MirageError):
        validate_tp4_rank_profile(forged)
