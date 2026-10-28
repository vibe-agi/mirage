"""S1 (docs/plans/2026-10-27-a4-paged-experts.md "S1"): a paged TP4 pool may stream
through a two-layer ring (768 slots, ``stream_layers=2``) so a prefetched prefill pass
of layer L+1 streams in while layer L computes. Profile: the ring flows into the
budget, Rule H, the pool, the I/O queue and the totals, and comes out of the cache;
the default (one layer) keeps the A4/A3 bytes; full profiles cannot take it.
Admission (Python mirror of tp_group_target.cpp): a paged stage admits 384 or 768, a
full stage only 384. Tool: paged_stage.py --stream-layers."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from test_deepseek_v41_tp4_admission import HOST_MEM_TOTAL, RESIDENT_PACK, make_stage, make_target
from test_deepseek_v41_tp4_plan import native, plans  # noqa: F401  (fixtures)

from mirage.adapters import deepseek_v41_nvfp4_colsplit as colsplit
from mirage.adapters import deepseek_v41_tp4_admission as adm
from mirage.adapters import deepseek_v41_tp_profile as tpp
from mirage.errors import MirageError

TOOL = Path(__file__).resolve().parents[1] / "runtime/experiments/deepseek_v41/tp4/paged_stage.py"
DOCUMENTS = ("tp4-profile.json", "memory-budget.json", "activation.json")
SLOT = colsplit.TP4_EXPERTS.slot_bytes


def _inputs(plans, ranks, **extra):  # noqa: F811
    return [dict(plan=plans[r], tp_rank=r, model_index_sha256=f"{r}" * 64, plan_sha256="b" * 64,
                 resident_pack_bytes=RESIDENT_PACK, **extra) for r in ranks]


def _tool():
    spec = importlib.util.spec_from_file_location("paged_stage", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ring(profile: dict) -> int:
    return {t["name"]: t["bytes"] for t in profile["rule_h"]["terms"]}["expert_streaming_ring"]


def test_one_layer_default_keeps_a4_bytes_and_full_refuses_two(plans):  # noqa: F811
    base = _inputs(plans, (2,))[0]
    a4 = tpp.derive_tp4_rank_profile(**base, expert_residency="paged", expert_slots=7680)
    assert a4 == tpp.derive_tp4_rank_profile(**base, expert_residency="paged", expert_slots=7680, stream_layers=1)
    assert "stream_layers" not in a4["derivation_inputs"] and a4["stream_slots"] == 384
    full = tpp.derive_tp4_rank_profile(**base)
    assert full == tpp.derive_tp4_rank_profile(**base, stream_layers=1)
    with pytest.raises(MirageError, match="belongs to the paged"):
        tpp.derive_tp4_rank_profile(**base, stream_layers=2)
    for bad in (0, 3, True, "2", 2.0):
        with pytest.raises(MirageError, match="stream_layers"):
            tpp.derive_tp4_rank_profile(**base, expert_residency="paged", expert_slots=7680, stream_layers=bad)


def test_two_layer_ring_flows_through_every_document(plans):  # noqa: F811
    base = _inputs(plans, (2,))[0]
    one = tpp.derive_tp4_rank_profile(**base, expert_residency="paged", expert_slots=7680)
    two = tpp.derive_tp4_rank_profile(**base, expert_residency="paged", expert_slots=7680, stream_layers=2)
    assert tpp.validate_tp4_rank_profile(two) == two  # re-derivable from its recorded inputs
    assert two["derivation_inputs"]["stream_layers"] == 2
    pool = two["activation"]["expert_pools"][0]
    slots = two["slot_count"]
    assert two["stream_slots"] == pool["stream_slots"] == two["memory_budget"]["stream_slots"] == 768
    assert two["rule_h"]["stream_slots"] == 768 and _ring(two) == 768 * SLOT and _ring(one) == 384 * SLOT
    assert two["activation"]["io"]["queue_depth"] == slots + 768
    assert two["memory_budget"]["maximum_slots"] == 7680 + 768
    assert two["totals"]["expert_arena_bytes"] == (slots + 768) * SLOT
    assert two["memory_budget"]["minimum_slots"] == 384  # the cache floor stays one layer
    # The extra ring is charged to Rule H's fixed terms: same cap, less headroom.
    assert two["rule_h"]["fixed_steady_state_bytes"] == one["rule_h"]["fixed_steady_state_bytes"] + 384 * SLOT
    assert slots == 7680 and two["rule_h"]["headroom_bytes"] == one["rule_h"]["headroom_bytes"] - 384 * SLOT


@pytest.mark.parametrize("ranks,banks", [((0, 1, 2, 3), 1), ((0, 1), 2)])
def test_co_located_two_layer_ring_costs_one_layer_of_cache(plans, ranks, banks):  # noqa: F811
    one = tpp.derive_tp4_co_located_paged_profiles(_inputs(plans, ranks, dspark_reserve_bytes=0),
                                                   resident_states=banks)
    two = tpp.derive_tp4_co_located_paged_profiles(_inputs(plans, ranks, dspark_reserve_bytes=0),
                                                   resident_states=banks, stream_layers=2)
    assert {p["slot_count"] for p in two} == {one[0]["slot_count"] - 384}
    for profile in two:
        assert tpp.validate_tp4_rank_profile(profile) == profile
        assert profile["stream_slots"] == 768 and profile["rule_h"]["expert_slots"] == profile["slot_count"]
    # Same host memory: k x (cache + ring) is unchanged.
    assert sum(tpp.tp4_rank_footprint_bytes(p) for p in two) == sum(tpp.tp4_rank_footprint_bytes(p) for p in one)


def test_paged_stage_two_layer_ring_admits_and_restores(plans, tmp_path):  # noqa: F811
    tool = _tool()
    stage = tmp_path / "rank2"
    make_stage(stage, plans[2], 2)
    original = {name: (stage / name).read_bytes() for name in DOCUMENTS}
    report = tool.apply(stage, tmp_path / "snap", 7680, 1000, stream_layers=2)
    assert (report["slots"], report["prewarm_blocks"], report["stream_slots"]) == (7680, 1000, 768)
    rule = adm.admit_tp4_rank_stage(stage, make_target([stage] * 4), 2, HOST_MEM_TOTAL)
    assert rule["full_expert_residency"] is False and rule["stream_slots"] == 768 and rule["expert_slots"] == 7680
    tool.restore(stage, tmp_path / "snap")
    assert {name: (stage / name).read_bytes() for name in DOCUMENTS} == original
    # One Spark, four co-located ranks with two-layer rings.
    stages = []
    for rank in range(4):
        path = tmp_path / "host" / f"rank{rank}"
        make_stage(path, plans[rank], rank)
        stages.append(path)
    plan_one, plan_two = tool.host_plan(stages, 1), tool.host_plan(stages, 1, stream_layers=2)
    assert plan_two["stream_layers"] == 2
    assert [r["expert_slots"] for r in plan_two["ranks"]] == [r["expert_slots"] - 384 for r in plan_one["ranks"]]
    tool.apply_host(tmp_path / "snaps", stages, 1, stream_layers=2)
    target = make_target(stages)
    for rank, path in enumerate(stages):
        assert adm.admit_tp4_rank_stage(path, target, rank, HOST_MEM_TOTAL)["stream_slots"] == 768


def _forge(stage: Path, edit) -> None:
    """Edit the stage's three documents consistently (digests re-pinned)."""
    profile = json.loads((stage / "tp4-profile.json").read_bytes())
    edit(profile)
    profile["memory_budget_sha256"] = adm.canonical_sha(profile["memory_budget"])
    profile["activation_sha256"] = adm.canonical_sha(profile["activation"])
    profile.pop("profile_sha256")
    profile["profile_sha256"] = adm.canonical_sha(profile)
    (stage / "tp4-profile.json").write_text(json.dumps(profile))
    (stage / "memory-budget.json").write_text(json.dumps(profile["memory_budget"]))
    (stage / "activation.json").write_text(json.dumps(profile["activation"]))


def _ring_of(slots: int):
    def edit(profile):
        cache = profile["slot_count"]
        profile["stream_slots"] = slots
        profile["memory_budget"]["stream_slots"] = slots
        profile["memory_budget"]["maximum_slots"] = cache + slots
        profile["activation"]["expert_pools"][0]["stream_slots"] = slots
        profile["activation"]["io"]["queue_depth"] = cache + slots
        profile["totals"]["expert_arena_bytes"] = (cache + slots) * SLOT
    return edit


@pytest.mark.parametrize("paged,ring", [(False, 768), (True, 1152), (True, 0)])
def test_mirror_refuses_rings_outside_the_policy(plans, tmp_path, paged, ring):  # noqa: F811
    stage = tmp_path / "rank1"
    make_stage(stage, plans[1], 1)
    if paged:
        _tool().apply(stage, tmp_path / "snap", 7680)
    _forge(stage, _ring_of(ring))
    with pytest.raises(MirageError):
        adm.admit_tp4_rank_stage(stage, make_target([stage] * 4), 1, HOST_MEM_TOTAL)


def test_mirror_refuses_a_ring_that_differs_between_documents(plans, tmp_path):  # noqa: F811
    stage = tmp_path / "rank1"
    make_stage(stage, plans[1], 1)
    _tool().apply(stage, tmp_path / "snap", 7680, stream_layers=2)

    def pool_one_layer(profile):
        profile["activation"]["expert_pools"][0]["stream_slots"] = 384
    _forge(stage, pool_one_layer)
    with pytest.raises(MirageError):
        adm.admit_tp4_rank_stage(stage, make_target([stage] * 4), 1, HOST_MEM_TOTAL)
