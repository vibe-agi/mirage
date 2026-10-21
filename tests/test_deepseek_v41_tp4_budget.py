"""TP4 Rule H budget per rank (docs/plans/deepseek-v41-tp4-dspark.md §4)."""

from __future__ import annotations

import pytest

from test_deepseek_v41_tp4_plan import native, plans  # noqa: F401  (fixtures)

from mirage.adapters import deepseek_v41_nvfp4_colsplit as colsplit
from mirage.adapters.deepseek_v41_budget import (
    TP4_ENGRAM_ROW_CACHE_BYTES,
    TP4_EXTERNAL_BASELINE_BYTES,
    deepseek_v41_memory_budget,
)
from mirage.errors import MirageError
from mirage.model_activation import MODEL_PAGE_TABLE_ENTRY_BYTES_V1
from mirage.rule_h import derive_rule_h

C4 = colsplit.TP4_EXPERTS


def _budget(plan, rank, **extra):
    return deepseek_v41_memory_budget(
        plan, tp_rank=rank, model_index_sha256="a" * 64, plan_sha256="b" * 64,
        resident_pack_bytes=3_572_000_000, expert_block_count=40 * 384,
        slot_bytes=C4.slot_bytes, layer_blocks=384, **extra)


@pytest.mark.parametrize("rank", range(4))
def test_tp4_budget_terms(plans, rank):  # noqa: F811
    budget = _budget(plans[rank], rank, dspark_reserve_bytes=2_300_000_000)
    terms = {term["name"]: term for term in budget["terms"]}
    assert budget["tp_rank"] == rank and budget["slot_bytes"] == C4.slot_bytes
    assert (budget["minimum_slots"], budget["maximum_slots"], budget["stream_slots"]) == (384, 15360, 384)
    assert terms["engram_row_cache"]["bytes"] == TP4_ENGRAM_ROW_CACHE_BYTES[rank]
    assert (terms["engram_row_cache"]["bytes"] > 0) == (rank == 0)
    assert budget["external_baseline_bytes"] == TP4_EXTERNAL_BASELINE_BYTES[rank]
    assert terms["dspark_drafter_reserve"]["bytes"] == 2_300_000_000
    assert terms["expert_page_table"]["bytes"] == 15360 * MODEL_PAGE_TABLE_ENTRY_BYTES_V1
    zero = _budget(plans[rank], rank)
    assert {t["name"]: t["bytes"] for t in zero["terms"]}["dspark_drafter_reserve"] == 0


def test_tp4_budget_rejects_mismatched_rank_and_world_two_geometry(plans):  # noqa: F811
    with pytest.raises(MirageError):
        _budget(plans[1], 2)
    with pytest.raises(MirageError):
        _budget(plans[3], 3, dspark_reserve_bytes=-1)
    with pytest.raises(MirageError):
        deepseek_v41_memory_budget(plans[0], tp_rank=0, model_index_sha256="a" * 64,
                                   plan_sha256="b" * 64, resident_pack_bytes=1,
                                   expert_block_count=15360, slot_bytes=C4.slot_bytes,
                                   layer_blocks=192)


@pytest.mark.parametrize("rank", range(4))
def test_tp4_all_expert_blocks_fit_with_rule_h(plans, rank):  # noqa: F811
    budget = _budget(plans[rank], rank, dspark_reserve_bytes=2_300_000_000)
    budget["maximum_slots"] = 15360 + 384  # cache 15,360 + stream ring 384 (physical)
    rule = derive_rule_h(budget, mem_total_bytes=127_600_752 * 1024)
    assert rule["expert_slots"] == 15360
    assert rule["headroom_bytes"] > 0
