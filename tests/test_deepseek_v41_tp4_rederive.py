"""runtime/experiments/deepseek_v41/tp4/rederive_profile.py on synthetic rank stages.

The pre-M5 stage is derived with the pre-M5 constants (four banks, 41 demand slots,
no drafter reserve) and, for the M6 case, the Plan without the main_hidden export;
the tool must accept exactly the M5 (+ M6) delta and refuse anything else. An M5 stage
(the deployed one since 2026-10-22) re-derives to the M12 drafter reserve and nothing else.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from test_deepseek_v41_tp4_admission import make_stage, make_target
from test_deepseek_v41_tp4_plan import native, plans  # noqa: F401  (fixtures)

from mirage.adapters import deepseek_v41_tp_profile as tp
from mirage.errors import MirageError
from mirage.model_package import validate_model_plan
from runtime.experiments.deepseek_v41.tp4 import rederive_profile as rp

HOST_MEM_TOTAL = 127_600_752 * 1024


def pre_m6(plan: dict) -> dict:
    """The rank Plan as deployed before M6: no main_hidden node, buffer or output."""
    old = copy.deepcopy(plan)
    export = old["nodes"].pop()
    assert export["node_id"] == "main_hidden"
    old["buffers"] = [b for b in old["buffers"] if b["buffer_id"] != "output.main_hidden"]
    # The deployed Plans are schema 1: the three head outputs as a closed object.
    old["schema_version"] = 1
    old["outputs"] = {"final_hidden_buffer": old["outputs"][0]["buffer_id"],
                      "logits_buffer": old["outputs"][1]["buffer_id"],
                      "greedy_token_buffer": old["outputs"][2]["buffer_id"]}
    for buffer in old["buffers"]:
        if buffer["buffer_id"] in export["inputs"]:
            uses = [i for i, node in enumerate(old["nodes"])
                    if buffer["buffer_id"] in node["inputs"] or buffer["buffer_id"] in node["mutable_state"]]
            buffer["live_through"] = max([buffer["live_from"], *uses])
        elif buffer["storage"] == "output":
            buffer["live_through"] = len(old["nodes"])  # outputs are consumed at the Plan's end
    old["identity"]["graph_sha256"] = "9" * 64
    validate_model_plan(old)
    return old


def old_constants(monkeypatch) -> None:
    monkeypatch.setattr(tp, "RESIDENT_STATES", 4)
    monkeypatch.setattr(tp, "DEMAND_SLOTS", 41)


def test_derive_mode_rebudgets_a_stage_whose_plan_is_unchanged(plans, tmp_path, monkeypatch):  # noqa: F811
    stage, snap = tmp_path / "rank1", tmp_path / "pre-m5" / "rank1"
    with monkeypatch.context() as m:
        old_constants(m)
        make_stage(stage, plans[1], 1, profile_kwargs={"dspark_reserve_bytes": 0})
    taken = rp.snapshot(stage, snap)
    assert set(taken["documents"]) >= {"activation.json", "tp4-profile.json", "memory-budget.json", "control.json",
                                       "binding.json", "mounts.json", "model/plan.json", "model/model.index.json",
                                       "model/resident/index.json", "model/experts/rank1/index.json"}
    assert rp.snapshot(stage, snap) == taken  # idempotent
    with pytest.raises(MirageError, match="remove activation.json"):
        rp.derive(stage, snap, target_path=None, mem_total=HOST_MEM_TOTAL)
    (stage / "activation.json").unlink()
    report = rp.derive(stage, snap, target_path=None, mem_total=HOST_MEM_TOTAL)
    assert report["resident_states"] == [4, 3] and report["demand_slots"] == [41, 44]
    assert report["dspark_reserve_bytes"] == [0, tp.TP4_DSPARK_RESERVE_BYTES]
    assert report["plan"] == {"changed": False}
    assert report["terms"]["dspark_drafter_reserve"] == [0, 2_649_623_144]
    assert report["terms"]["runtime_state_bank"][0] > report["terms"]["runtime_state_bank"][1] > 0
    assert 0.6e9 < report["headroom_delta_bytes"] < 0.9e9  # ~3.39 GB freed - 2.65 GB reserved
    assert report["written"] == ["memory-budget.json", "tp4-profile.json"]
    assert report["admission"].startswith("skipped")
    new = json.loads((stage / "tp4-profile.json").read_bytes())
    assert new["resident_states"] == 3 and json.loads((stage / "memory-budget.json").read_bytes()) == new["memory_budget"]
    assert json.loads((snap / "tp4-profile.json").read_bytes())["resident_states"] == 4
    # tp4-bind writes activation.json from the profile; then the stage admits.
    (stage / "activation.json").write_bytes((json.dumps(new["activation"], sort_keys=True, indent=2) + "\n").encode())
    checked = rp.check(stage, snap, target_path=None, mem_total=HOST_MEM_TOTAL)
    assert checked["admission"]["expert_slots"] == 15360 and checked["admission"]["headroom_bytes"] > 0
    target = tmp_path / "target.json"
    target.write_text(json.dumps(make_target([stage] * 4)))
    assert rp.check(stage, snap, target_path=target, mem_total=HOST_MEM_TOTAL)["admission"]["target"] == str(target)
    # A second derive has nothing to re-derive against (the snapshot no longer equals the stage).
    with pytest.raises(MirageError, match="snapshot must hold"):
        rp.derive(stage, snap, target_path=None, mem_total=HOST_MEM_TOTAL)


def test_derive_mode_repins_an_m5_stage_to_the_m12_reserve(plans, tmp_path, monkeypatch):  # noqa: F811
    """M12: the deployed M5 stage (3 banks, 44 demand slots, the M5 reserve, M6 Plan)
    re-derives with only the drafter reserve moved: no Plan change, -280,813,568 B of
    headroom, the activation's ceiling and the digests."""
    stage, snap = tmp_path / "rank2", tmp_path / "pre-m12" / "rank2"
    make_stage(stage, plans[2], 2, profile_kwargs={"dspark_reserve_bytes": tp.TP4_DSPARK_RESERVE_BYTES_M5})
    rp.snapshot(stage, snap)
    (stage / "activation.json").unlink()
    report = rp.derive(stage, snap, target_path=None, mem_total=HOST_MEM_TOTAL)
    assert tp.TP4_DSPARK_RESERVE_BYTES_M5 == 2_368_809_576
    assert report["dspark_reserve_bytes"] == [2_368_809_576, 2_649_623_144]
    assert report["resident_states"] == [3, 3] and report["demand_slots"] == [44, 44]
    assert report["plan"] == {"changed": False}
    assert report["terms"]["dspark_drafter_reserve"] == [2_368_809_576, 2_649_623_144]
    assert report["terms"]["runtime_state_bank"][0] == report["terms"]["runtime_state_bank"][1]
    assert report["headroom_delta_bytes"] == -(2_649_623_144 - 2_368_809_576) == -280_813_568
    assert set(report["changed_paths"]) <= {
        *(p for p in report["changed_paths"] if p.startswith(("rule_h.", "totals."))),
        "profile_sha256", "activation_sha256", "memory_budget_sha256", "activation.limits.cuda_uma_ceiling_bytes",
        "memory_budget.terms[dspark_drafter_reserve].bytes", "derivation_inputs.dspark_reserve_bytes"}
    assert "activation.limits.cuda_uma_ceiling_bytes" in report["changed_paths"]
    new = json.loads((stage / "tp4-profile.json").read_bytes())
    (stage / "activation.json").write_bytes((json.dumps(new["activation"], sort_keys=True, indent=2) + "\n").encode())
    checked = rp.check(stage, snap, target_path=None, mem_total=HOST_MEM_TOTAL)
    assert checked["admission"]["expert_slots"] == 15360 and checked["admission"]["headroom_bytes"] > 0
    # Any other previous reserve is not a cascade this tool knows.
    other, other_snap = tmp_path / "rank1", tmp_path / "pre-m12" / "rank1"
    make_stage(other, plans[1], 1, profile_kwargs={"dspark_reserve_bytes": tp.TP4_DSPARK_RESERVE_BYTES_M5 + 4096})
    rp.snapshot(other, other_snap)
    (other / "activation.json").unlink()
    with pytest.raises(MirageError, match="dspark_reserve_bytes must go"):
        rp.derive(other, other_snap, target_path=None, mem_total=HOST_MEM_TOTAL)


def test_check_mode_accepts_the_m6_plan_delta_with_the_m5_rebudget(plans, tmp_path, monkeypatch):  # noqa: F811
    stage, snap = tmp_path / "rank0", tmp_path / "pre-m5" / "rank0"
    with monkeypatch.context() as m:
        old_constants(m)
        make_stage(stage, pre_m6(plans[0]), 0, profile_kwargs={"dspark_reserve_bytes": 0})
    rp.snapshot(stage, snap)
    with pytest.raises(MirageError, match="Plan change"):
        # Not a derive: the Plan moved, the build phases must re-prepare the stage.
        (stage / "model" / "plan.json").write_bytes(b"{}\n")
        rp.derive(stage, snap, target_path=None, mem_total=HOST_MEM_TOTAL)
    # The re-prepared, resealed, assembled and bound stage (build_package.py phases).
    make_stage(stage, plans[0], 0)
    report = rp.check(stage, snap, target_path=None, mem_total=HOST_MEM_TOTAL)
    assert report["plan"]["changed"] is True
    assert report["plan"]["appended_node"] == {"node_id": "main_hidden", "ordinal": 207,
                                               "kernel_id": "deepseek_v41.main_hidden.tp4_local.v1"}
    assert report["plan"]["new_buffer"]["bytes"] == 30720
    assert sorted(report["plan"]["liveness_extended"]) == [f"activation.layer.{layer}.output" for layer in (36, 37, 38)]
    assert report["resident_states"] == [4, 3] and report["demand_slots"] == [41, 44]
    assert report["admission"]["expert_slots"] == 15360
    assert "derivation_inputs.plan_sha256" in report["changed_paths"]
    assert "derivation_inputs.model_index_sha256" in report["changed_paths"]
    assert "memory_budget.terms[runtime_warmup].bytes" not in report["changed_paths"]


def test_check_accepts_the_first_builds_pre_exp7_documents_as_reference(plans, tmp_path, monkeypatch):  # noqa: F811
    """bc70's /home/mirage/tp4-pkg stages carry demand_slots 1 (pre-exp7) and the pre-M6 Plan."""
    stage, snap = tmp_path / "rank2", tmp_path / "pre-m5" / "rank2"
    with monkeypatch.context() as m:
        m.setattr(tp, "RESIDENT_STATES", 4)
        m.setattr(tp, "DEMAND_SLOTS", 1)
        make_stage(stage, pre_m6(plans[2]), 2, profile_kwargs={"dspark_reserve_bytes": 0})
    rp.snapshot(stage, snap)
    make_stage(stage, plans[2], 2)
    (stage / "activation.json").unlink()  # bc70 has no binding yet: admission is skipped there
    report = rp.check(stage, snap, target_path=None, mem_total=HOST_MEM_TOTAL)
    assert report["demand_slots"] == [1, 44] and report["plan"]["changed"] is True
    assert report["admission"].startswith("skipped")


def test_check_refuses_changes_outside_the_m5_allow_list(plans, tmp_path, monkeypatch):  # noqa: F811
    stage, snap = tmp_path / "rank3", tmp_path / "pre-m5" / "rank3"
    with monkeypatch.context() as m:
        old_constants(m)
        make_stage(stage, plans[3], 3, profile_kwargs={"dspark_reserve_bytes": 0})
    rp.snapshot(stage, snap)
    # A different MemTotal pin is not part of M5.
    make_stage(stage, plans[3], 3, profile_kwargs={"mem_total_bytes": tp.TP4_MEM_TOTAL_BYTES + 1024})
    with pytest.raises(MirageError, match="derivation input moved|unexpected"):
        rp.check(stage, snap, target_path=None, mem_total=HOST_MEM_TOTAL)
    # Two banks is the documented fallback but not this cascade's value.
    with monkeypatch.context() as m:
        m.setattr(tp, "RESIDENT_STATES", 2)
        make_stage(stage, plans[3], 3)
    with pytest.raises(MirageError, match="resident_states|complete derivation"):
        rp.check(stage, snap, target_path=None, mem_total=HOST_MEM_TOTAL)
    # A stage whose budget file was edited after the profile.
    make_stage(stage, plans[3], 3)
    budget = json.loads((stage / "memory-budget.json").read_bytes())
    budget["terms"][0]["bytes"] += 1
    (stage / "memory-budget.json").write_text(json.dumps(budget, sort_keys=True, indent=2) + "\n")
    with pytest.raises(MirageError, match="memory-budget.json differs"):
        rp.check(stage, snap, target_path=None, mem_total=HOST_MEM_TOTAL)
    # Snapshots are never overwritten with different bytes.
    with pytest.raises(MirageError, match="snapshot differs"):
        rp.snapshot(stage, snap)
    # A Plan change that is not the M6 export is refused.
    with monkeypatch.context() as m:
        old_constants(m)
        make_stage(tmp_path / "other", pre_m6(plans[3]), 3, profile_kwargs={"dspark_reserve_bytes": 0})
    rp.snapshot(tmp_path / "other", tmp_path / "pre-m5" / "other")
    mutated = copy.deepcopy(plans[3])
    mutated["nodes"][5]["workspace_bytes"] += 256
    mutated["identity"]["graph_sha256"] = "8" * 64
    make_stage(tmp_path / "other", mutated, 3)
    with pytest.raises(MirageError, match="Plan nodes differ"):
        rp.check(tmp_path / "other", tmp_path / "pre-m5" / "other", target_path=None, mem_total=HOST_MEM_TOTAL)


def test_cli_reports_json_and_exit_codes(plans, tmp_path, monkeypatch, capsys):  # noqa: F811
    stage, snap = tmp_path / "rank2", tmp_path / "pre-m5" / "rank2"
    with monkeypatch.context() as m:
        old_constants(m)
        make_stage(stage, plans[2], 2, profile_kwargs={"dspark_reserve_bytes": 0})
    assert rp.main(["snapshot", str(stage), str(snap)]) == 0
    assert json.loads(capsys.readouterr().out)["command"] == "snapshot"
    assert rp.main(["derive", str(stage), str(snap), "--mem-total", str(HOST_MEM_TOTAL)]) == 1
    assert "remove activation.json" in json.loads(capsys.readouterr().out)["error"]
    (stage / "activation.json").unlink()
    assert rp.main(["derive", str(stage), str(snap), "--mem-total", str(HOST_MEM_TOTAL)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["command"] == "derive" and out["resident_states"] == [4, 3]
