"""TP4 group profiles: Rule H, full Expert residency and activations per rank."""

from __future__ import annotations

import copy

import pytest

from test_deepseek_v41_tp4_plan import native, plans  # noqa: F401  (fixtures)

from mirage.adapters import deepseek_v41_nvfp4_colsplit as colsplit
from mirage.adapters.deepseek_v41_tp_profile import (
    TP4_HOSTS,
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
        assert profile["side_slots"] == 0 and profile["resident_states"] == 4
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
