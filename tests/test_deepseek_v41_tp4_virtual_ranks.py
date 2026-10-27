"""A3 (docs/plans/2026-10-27-tp-world-n.md): TP4 virtual ranks, k = 4 / m rank processes
on one host (1 or 2 Sparks). Profiles: each paged rank charges its co-tenants'
footprint (A1's co-tenant mechanism), may hold 1..3 resident banks and gives the
drafter reserve to its pool (DSpark is refused on paged ranks); the pool size comes
from Rule H; the levers stay refused on full ranks and leave the A4 paged profile's
bytes unchanged at their defaults. Admission: the Python mirror admits exactly these
documents. Tool: paged_stage.py host-plan / apply-host / restore over the k stages
of one host."""

from __future__ import annotations

import copy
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
TARGET_TOOL = Path(__file__).resolve().parents[1] / "runtime/experiments/deepseek_v41/tp4/tp4_target.py"
DOCUMENTS = ("tp4-profile.json", "memory-budget.json", "activation.json")
SLOT = colsplit.TP4_EXPERTS.slot_bytes


def _inputs(plans, ranks, **extra):  # noqa: F811
    return [dict(plan=plans[r], tp_rank=r, model_index_sha256=f"{r}" * 64, plan_sha256="b" * 64,
                 resident_pack_bytes=RESIDENT_PACK, dspark_reserve_bytes=0, **extra) for r in ranks]


def _tool(path: Path = TOOL, name: str = "paged_stage"):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("hosts,banks", [(((0, 1, 2, 3),), 1), (((0, 1, 2, 3),), 2),
                                         (((0, 1), (2, 3)), 1), (((0, 1), (2, 3)), 3)])
def test_co_located_profiles_share_one_host_by_rule_h(plans, hosts, banks):  # noqa: F811
    for host in hosts:
        profiles = tpp.derive_tp4_co_located_paged_profiles(_inputs(plans, host), resident_states=banks)
        slots = {p["slot_count"] for p in profiles}
        assert len(slots) == 1
        s = slots.pop()
        footprints = [tpp.tp4_rank_footprint_bytes(p) for p in profiles]
        for index, profile in enumerate(profiles):
            assert tpp.validate_tp4_rank_profile(profile) == profile
            assert profile["full_expert_residency"] is False and profile["resident_states"] == banks
            assert profile["totals"]["co_tenant_bytes"] == sum(footprints) - footprints[index]
            assert profile["derivation_inputs"]["dspark_reserve_bytes"] == 0
            assert {t["name"]: t["bytes"] for t in profile["memory_budget"]["terms"]}["dspark_drafter_reserve"] == 0
            pool = profile["activation"]["expert_pools"][0]
            assert (pool["slots"], pool["prewarm_blocks"], pool["stream_slots"]) == (s, s, 384)
            # Each rank's own Rule H, beside its co-tenants, yields exactly the shared pool size.
            assert profile["rule_h"]["expert_slots"] == s
            assert 0 <= profile["rule_h"]["headroom_bytes"]
        # The whole host: the floor and the host reserve once, every rank's footprint, the headroom.
        mem_total = profiles[0]["totals"]["mem_total_bytes"]
        used = sum(footprints) + profiles[0]["totals"]["mem_available_floor_bytes"]
        assert used + profiles[0]["rule_h"]["headroom_bytes"] == mem_total
        assert profiles[0]["rule_h"]["headroom_bytes"] >= tpp.CO_LOCATED_HEADROOM_BYTES
        # One more block per rank no longer fits the headroom target.
        assert used + len(host) * SLOT > mem_total - tpp.CO_LOCATED_HEADROOM_BYTES


def test_four_ranks_with_three_banks_do_not_fit_one_spark(plans):  # noqa: F811
    with pytest.raises(MirageError, match="do not fit one host"):
        tpp.derive_tp4_co_located_paged_profiles(_inputs(plans, (0, 1, 2, 3)), resident_states=3)


def test_levers_belong_to_the_paged_pool_and_keep_a4_bytes(plans):  # noqa: F811
    base = _inputs(plans, (2,))[0]
    with pytest.raises(MirageError, match="belong to the paged"):
        tpp.derive_tp4_rank_profile(**base, co_tenant_bytes=10**9)
    with pytest.raises(MirageError, match="belong to the paged"):
        tpp.derive_tp4_rank_profile(**base, resident_states=1)
    for bad in (0, 4, True, "1"):
        with pytest.raises(MirageError):
            tpp.derive_tp4_rank_profile(**base, expert_residency="paged", expert_slots=7680, resident_states=bad)
    for bad in (-1, 1.5, 1 << 50):
        with pytest.raises(MirageError):
            tpp.derive_tp4_rank_profile(**base, expert_residency="paged", expert_slots=7680, co_tenant_bytes=bad)
    # Defaults: the A4 paged profile, byte for byte (no new keys anywhere).
    a4 = tpp.derive_tp4_rank_profile(**base, expert_residency="paged", expert_slots=7680)
    same = tpp.derive_tp4_rank_profile(**base, expert_residency="paged", expert_slots=7680, co_tenant_bytes=0,
                                       resident_states=tpp.RESIDENT_STATES)
    assert a4 == same and "co_tenant_bytes" not in a4["totals"] and "resident_states" not in a4["derivation_inputs"]
    # A co-tenant charge moves only the external baseline and what Rule H derives from it.
    charged = tpp.derive_tp4_rank_profile(**base, expert_residency="paged", expert_slots=7680,
                                          co_tenant_bytes=10 * 10**9)
    assert charged["memory_budget"]["external_baseline_bytes"] == a4["memory_budget"]["external_baseline_bytes"] + 10**10
    assert charged["totals"]["external_baseline_bytes"] == a4["totals"]["external_baseline_bytes"]
    assert tpp.tp4_rank_footprint_bytes(charged) == tpp.tp4_rank_footprint_bytes(a4)


def _stages(plans, root: Path, ranks):  # noqa: F811
    stages = []
    for rank in ranks:
        stage = root / f"rank{rank}"
        make_stage(stage, plans[rank], rank)
        stages.append(stage)
    return stages


def test_host_plan_apply_host_admit_and_restore(plans, tmp_path):  # noqa: F811
    tool = _tool()
    stages = _stages(plans, tmp_path, (0, 1, 2, 3))  # one Spark: all four ranks
    original = {stage: {n: (stage / n).read_bytes() for n in DOCUMENTS} for stage in stages}
    plan = tool.host_plan(stages, 1)
    assert plan["host_ranks"] == 4 and len({r["expert_slots"] for r in plan["ranks"]}) == 1
    assert {s: {n: (s / n).read_bytes() for n in DOCUMENTS} for s in stages} == original  # nothing written
    report = tool.apply_host(tmp_path / "snap", stages, 1)
    target = make_target(stages)
    for rank, stage in enumerate(stages):
        admitted = adm.admit_tp4_rank_stage(stage, target, rank, HOST_MEM_TOTAL)
        assert admitted["full_expert_residency"] is False and admitted["resident_states"] == 1
        assert admitted["expert_slots"] == plan["ranks"][rank]["expert_slots"]
        assert report["applied"][rank]["co_tenant_bytes"] == plan["ranks"][rank]["co_tenant_bytes"] > 0
    # tp4_target.py digests the documents (no residency pins): its target admits every co-located rank.
    serve = tmp_path / "serve"
    serve.write_bytes(b"serve")
    rendered = _tool(TARGET_TOOL, "tp4_target").build(stages, serve)
    for rank, stage in enumerate(stages):
        assert adm.admit_tp4_rank_stage(stage, rendered, rank, HOST_MEM_TOTAL)["resident_states"] == 1
    with pytest.raises(MirageError, match="full stages"):
        tool.host_plan(stages, 1)
    for rank, stage in enumerate(stages):
        tool.restore(stage, tmp_path / "snap" / f"rank{rank}")
    assert {s: {n: (s / n).read_bytes() for n in DOCUMENTS} for s in stages} == original
    # Two Sparks: ranks {0, 1} on host A plan and admit the same way.
    plan_a = tool.host_plan(stages[:2], 2)
    assert plan_a["host_ranks"] == 2 and plan_a["ranks"][0]["expert_slots"] > plan["ranks"][0]["expert_slots"]


def _forge(stage: Path, edit) -> dict:
    profile = json.loads((stage / "tp4-profile.json").read_bytes())
    budget = copy.deepcopy(profile["memory_budget"])
    edit(profile, budget)
    profile["memory_budget"] = budget
    profile["memory_budget_sha256"] = adm.canonical_sha(budget)
    profile.pop("profile_sha256")
    profile["profile_sha256"] = adm.canonical_sha(profile)
    (stage / "tp4-profile.json").write_text(json.dumps(profile))
    (stage / "memory-budget.json").write_text(json.dumps(budget))
    return profile


def _reserve(value):
    def edit(profile, budget):
        for term in budget["terms"]:
            if term["name"] == "dspark_drafter_reserve":
                term["bytes"] = value
    return edit


@pytest.mark.parametrize("name,edit", [
    ("full rank charged a co-tenant", lambda p, b: b.update(external_baseline_bytes=b["external_baseline_bytes"] + 1)),
    ("full rank with one bank", lambda p, b: p.update(resident_states=1)),
    ("full rank without the drafter reserve", _reserve(0)),
])
def test_mirror_refuses_the_levers_on_full_ranks(plans, tmp_path, name, edit):  # noqa: F811
    stage = _stages(plans, tmp_path, (1,))[0]
    _forge(stage, edit)
    with pytest.raises(MirageError):
        adm.admit_tp4_rank_stage(stage, make_target([stage] * 4), 1, HOST_MEM_TOTAL)


@pytest.mark.parametrize("name,edit", [
    ("paged rank with four banks", lambda p, b: p.update(resident_states=4)),
    ("paged rank with no bank", lambda p, b: p.update(resident_states=0)),
    ("paged rank with another reserve", _reserve(12345)),
])
def test_mirror_refuses_forged_co_located_ranks(plans, tmp_path, name, edit):  # noqa: F811
    tool = _tool()
    stages = _stages(plans, tmp_path, (2, 3))
    tool.apply_host(tmp_path / "snap", stages, 1)
    _forge(stages[0], edit)
    with pytest.raises(MirageError):
        adm.admit_tp4_rank_stage(stages[0], make_target([stages[0]] * 4), 2, HOST_MEM_TOTAL)
