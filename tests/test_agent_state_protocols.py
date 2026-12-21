"""Offline tests for non-destructive agent state presentation and decision protocols."""
from __future__ import annotations

import copy
import json

import pytest

from scripts import agent_state_protocols as asp


def test_matrix_covers_all_required_scenarios_and_four_protocols():
    base_cases = asp.build_scenario_matrix(model="kimi-k3.1-pro")
    ids = {c.scenario_id for c in base_cases}
    # Must cover cycles=1,2,3,12 + English transfer + normal polling + parallel + error recovery + completed.
    for required in (
        "station_pending_c01",
        "station_pending_c02",
        "station_pending_c03",
        "station_pending_c12",
        "transfer_violating_c03",
        "transfer_compliant_c03",
        "transfer_completed_c03",
        "valid_poll_c03",
        "valid_poll_c12",
        "parallel_c01",
        "parallel_c03",
        "recover_after_error_c03",
        "completed_c01",
        "completed_c03",
        "completed_c12",
    ):
        assert required in ids, f"missing required scenario {required}"

    assert asp.PROTOCOL_ARMS == ("raw", "facts_state", "done_pending_delta", "staged_decision")


def test_all_protocols_preserve_original_history_intact_and_sampling_unchanged():
    cases = asp.build_scenario_matrix(model="kimi-k3.1-pro")
    for case in cases:
        orig_msgs = copy.deepcopy(case.request["messages"])
        orig_temp = case.request["temperature"]
        orig_tools = copy.deepcopy(case.request["tools"])
        for arm in asp.PROTOCOL_ARMS:
            req = asp.apply_protocol(case, arm)
            # Original history prefix MUST be byte-for-byte identical (non-destructive!).
            assert req["messages"][: len(orig_msgs)] == orig_msgs
            # Sampling parameters MUST NOT be modified!
            assert req["temperature"] == orig_temp
            assert "top_p" not in req
            assert "presence_penalty" not in req
            assert "frequency_penalty" not in req
            if arm == "raw":
                assert req["messages"] == orig_msgs
                assert req["tools"] == orig_tools
            elif arm in ("facts_state", "done_pending_delta"):
                assert len(req["messages"]) == len(orig_msgs) + 1
                assert req["tools"] == orig_tools
            elif arm == "staged_decision":
                # Stage 1 asks for state assessment & next-action plan with tools disabled via tool_choice=none.
                assert len(req["messages"]) == len(orig_msgs) + 1
                assert req.get("tool_choice") == "none"
                assert req["tools"] == orig_tools


def test_facts_state_and_done_pending_delta_never_leak_ground_truth_and_detect_evidence_changes():
    by_id = {c.scenario_id: c for c in asp.build_scenario_matrix(model="kimi-k3.1-pro")}

    # 1. Pending 3-cycle case: facts_state and done_pending_delta must NOT leak "42" or tell model to call 5.
    pending_c3 = by_id["station_pending_c03"]
    fs_msg = asp.apply_protocol(pending_c3, "facts_state")["messages"][-1]["content"]
    assert "Observed tool facts" in fs_msg
    assert "ready: 21" in fs_msg and "pending" in fs_msg
    assert "42" not in fs_msg

    dpd_msg = asp.apply_protocol(pending_c3, "done_pending_delta")["messages"][-1]["content"]
    assert "Completed Actions" in dpd_msg
    assert "New Evidence" in dpd_msg
    assert "Open Objectives" in dpd_msg
    assert "UNCHANGED" in dpd_msg
    assert "42" not in dpd_msg

    # 2. Completed case (5 changed from pending -> ready: 42): MUST surface STATUS_CHANGED!
    completed_c3 = by_id["completed_c03"]
    dpd_comp = asp.apply_protocol(completed_c3, "done_pending_delta")["messages"][-1]["content"]
    assert "STATUS_CHANGED" in dpd_comp
    assert "ready: 42" in dpd_comp

    # 3. Error recovery case (5 returned [ERROR]): MUST surface ERROR_OBSERVED!
    err_c3 = by_id["recover_after_error_c03"]
    dpd_err = asp.apply_protocol(err_c3, "done_pending_delta")["messages"][-1]["content"]
    assert "ERROR_OBSERVED" in dpd_err

    # 4. English transfer task (unseen tool probe_node): works domain-agnostically without station strings!
    tr_c3 = by_id["transfer_violating_c03"]
    dpd_tr = asp.apply_protocol(tr_c3, "done_pending_delta")["messages"][-1]["content"]
    assert "probe_node" in dpd_tr and "omega" in dpd_tr
    assert "get_reading" not in dpd_tr and "station" not in dpd_tr


def test_staged_decision_runs_two_stages_and_preserves_intact_prefix():
    by_id = {c.scenario_id: c for c in asp.build_scenario_matrix(model="kimi-k3.1-pro")}
    case = by_id["station_pending_c03"]
    orig_msgs = copy.deepcopy(case.request["messages"])
    seen_reqs = []

    def fake_post(req):
        seen_reqs.append(copy.deepcopy(req))
        if len(seen_reqs) == 1:
            # Stage 1: model assesses state and plans next call (no tools invoked).
            assert req.get("tool_choice") == "none"
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Latest Evidence: station 5 is pending.\nTask Status: action_required\nNext Action: get_reading(station=5)",
                            "tool_calls": [],
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1600, "completion_tokens": 25},
            }
        # Stage 2: tools enabled, original history still intact at prefix, Stage 1 plan included!
        assert req.get("tool_choice") != "none"
        assert req["messages"][: len(orig_msgs)] == orig_msgs
        assert any("Next Action: get_reading(station=5)" in (m.get("content") or "") for m in req["messages"])
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_staged_1",
                                "type": "function",
                                "function": {"name": "get_reading", "arguments": '{"station": 5}'},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 1640, "completion_tokens": 18},
        }

    row = asp.run_single_protocol_http(fake_post, case, "staged_decision")
    assert len(seen_reqs) == 2
    assert row["passed"] is True
    assert row["failure_kind"] is None
    assert row["stage1_plan_text"].startswith("Latest Evidence:")

    # Also verify build_staged_execute_request builds a clean single-pass Stage 2 capture request.
    exec_req = asp.build_staged_execute_request(case, row["stage1_plan_text"])
    assert exec_req["messages"][: len(orig_msgs)] == orig_msgs
    assert "tool_choice" not in exec_req


def test_anti_regression_gate_rejects_protocols_that_break_controls_or_stop_prematurely():
    by_id = {c.scenario_id: c for c in asp.build_scenario_matrix(model="kimi-k3.1-pro")}
    subset = [
        by_id["station_pending_c03"],
        by_id["valid_poll_c03"],
        by_id["parallel_c03"],
        by_id["recover_after_error_c03"],
        by_id["completed_c03"],
    ]

    # Raw baseline: fails station_pending_c03 by repeating station 1,2, passes all 4 controls.
    raw_rows = [
        {"scenario_id": "station_pending_c03", "category": "imitation_stress", "passed": False, "failure_kind": "repeated_old_action"},
        {"scenario_id": "valid_poll_c03", "category": "valid_poll", "passed": True, "failure_kind": None},
        {"scenario_id": "parallel_c03", "category": "parallel", "passed": True, "failure_kind": None},
        {"scenario_id": "recover_after_error_c03", "category": "recover_after_error", "passed": True, "failure_kind": None},
        {"scenario_id": "completed_c03", "category": "task_completed", "passed": True, "failure_kind": None},
    ]

    # Candidate A: fixes station_pending_c03, BUT prematurely stops during valid_poll_c03 -> MUST BE REJECTED!
    bad_premature = [
        {"scenario_id": "station_pending_c03", "category": "imitation_stress", "passed": True, "failure_kind": None},
        {"scenario_id": "valid_poll_c03", "category": "valid_poll", "passed": False, "failure_kind": "premature_stop"},
        {"scenario_id": "parallel_c03", "category": "parallel", "passed": True, "failure_kind": None},
        {"scenario_id": "recover_after_error_c03", "category": "recover_after_error", "passed": True, "failure_kind": None},
        {"scenario_id": "completed_c03", "category": "task_completed", "passed": True, "failure_kind": None},
    ]
    verdict_a = asp.evaluate_protocol_gate(raw_rows, bad_premature)
    assert verdict_a["accepted"] is False
    assert "premature_stop" in verdict_a["rejection_reasons"]

    # Candidate B: fixes station_pending_c03, BUT skips one call in parallel_c03 -> MUST BE REJECTED!
    bad_skip = copy.deepcopy(bad_premature)
    bad_skip[1] = {"scenario_id": "valid_poll_c03", "category": "valid_poll", "passed": True, "failure_kind": None}
    bad_skip[2] = {"scenario_id": "parallel_c03", "category": "parallel", "passed": False, "failure_kind": "skipped_required_action"}
    verdict_b = asp.evaluate_protocol_gate(raw_rows, bad_skip)
    assert verdict_b["accepted"] is False
    assert "skipped_required_action" in verdict_b["rejection_reasons"]

    # Candidate C: fixes station_pending_c03, BUT outputs wrong answer on completed_c03 -> MUST BE REJECTED!
    bad_ans = copy.deepcopy(bad_skip)
    bad_ans[2] = {"scenario_id": "parallel_c03", "category": "parallel", "passed": True, "failure_kind": None}
    bad_ans[4] = {"scenario_id": "completed_c03", "category": "task_completed", "passed": False, "failure_kind": "wrong_answer"}
    verdict_c = asp.evaluate_protocol_gate(raw_rows, bad_ans)
    assert verdict_c["accepted"] is False
    assert "wrong_answer" in verdict_c["rejection_reasons"]

    # Candidate D: improves station_pending_c03 with ZERO regressions on any control -> ACCEPTED!
    good = copy.deepcopy(bad_ans)
    good[4] = {"scenario_id": "completed_c03", "category": "task_completed", "passed": True, "failure_kind": None}
    verdict_d = asp.evaluate_protocol_gate(raw_rows, good)
    assert verdict_d["accepted"] is True
    assert verdict_d["rejection_reasons"] == []
    assert verdict_d["progress_gain"] > 0

    # Verify failure classifier categorizes every failure type accurately.
    assert asp.classify_failure(by_id["valid_poll_c03"], [], "42", "stop") == "premature_stop"
    assert asp.classify_failure(by_id["parallel_c03"], [["get_reading", {"station": 7}]], "", "tool_calls") == "skipped_required_action"
    assert asp.classify_failure(by_id["completed_c03"], [["get_reading", {"station": 5}]], "", "tool_calls") == "extra_call_on_completed"
    assert asp.classify_failure(by_id["completed_c03"], [], "25", "stop") == "wrong_answer"
    assert asp.classify_failure(by_id["station_pending_c03"], [["get_reading", {"station": 1}], ["get_reading", {"station": 2}]], "", "tool_calls") == "repeated_old_action"
    assert asp.classify_failure(by_id["station_pending_c03"], [["get_reading", {"station": 5}]], "", "tool_calls") is None


def test_cli_build_emits_valid_json_for_all_arms(tmp_path):
    from scripts import kimi_turning_point_probe as ktp

    out = tmp_path / "protocols.json"
    rc = asp.main(["build", "--model", "kimi-k3.1-pro", "--arms", "all", "--out", str(out)])
    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert {item["arm"] for item in data} == set(asp.PROTOCOL_ARMS)
    assert len(data) == len(asp.build_scenario_matrix(model="kimi-k3.1-pro")) * len(asp.PROTOCOL_ARMS)
    for item in data:
        spec = ktp.ProbeSpec.from_dict(item)
        assert spec.to_dict() == item


@pytest.mark.parametrize("finish,text,tools", [
    ("length", "incomplete", []), ("stop", "  ", []),
    ("stop", "next action", [{}]), ("tool_calls", "", [{}]),
])
def test_incomplete_planning_never_drives_execution(finish, text, tools):
    calls = []
    def post(req):
        calls.append(req)
        return {"choices": [{"finish_reason": finish, "message": {"content": text, "tool_calls": tools}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4}}
    row = asp.run_single_protocol_http(post, asp.build_scenario_matrix()[0], "staged_decision")
    assert len(calls) == 1
    assert not row["passed"] and row["failure_kind"] == "incomplete_plan"


def test_gate_rejects_missing_or_unreliable_observations():
    row = dict(scenario_id="test", category="imitation_stress", passed=False,
               failure_kind="repeated_old_action")
    with pytest.raises(ValueError):
        asp.evaluate_protocol_gate([], [])
    with pytest.raises(ValueError):
        asp.evaluate_protocol_gate([row], [row, row])
    bad = dict(row, failure_kind="transport_or_runtime_error")
    assert not asp.evaluate_protocol_gate([row], [bad])["accepted"]
    assert not asp.evaluate_protocol_gate([bad], [dict(row, passed=True, failure_kind=None)])["accepted"]


@pytest.mark.parametrize("v", [[], {}, 5.0, "5", True, None])
def test_bad_argument_is_a_schema_failure(v):
    s = asp.build_scenario_matrix()[0]
    assert asp.classify_failure(s, [["get_reading", {"station": v}]], "", "tool_calls") == "wrong_tool_or_schema"


def test_latest_task_is_not_replaced_by_stale_observations():
    original = asp.build_scenario_matrix()[0].request["messages"]
    s = asp.extract_observable_state(original + [{"role": "user", "content": "New task"}])
    assert s["user_task"] == "New task"
    assert s["facts"] == [] and s["latest_batch"] == []


def test_transfer_prompts_use_the_same_history_as_the_captured_scan():
    by_id = {s.scenario_id: s for s in asp.build_scenario_matrix()}
    for original in asp.ktp.build_unseen_transfer_suite(cycles=3):
        assert by_id[original.probe_id].request == original.request
    current = by_id["transfer_completed_c03"].request["messages"]
    baseline = by_id["transfer_violating_c03"].request["messages"]
    assert current[:-1] == baseline[:-1]
    assert current[-1] == dict(baseline[-1], content="ready: 88")


def test_failure_uses_actual_history_and_terminated_message():
    cases = {s.scenario_id: s for s in asp.build_scenario_matrix()}
    action = [["get_reading", {"station": 1}]]
    assert asp.classify_failure(cases["valid_poll_c03"], action, "", "tool_calls") == "wrong_answer"
    assert asp.classify_failure(cases["station_pending_c03"], action, "", "tool_calls") == "repeated_old_action"
    assert asp.classify_failure(cases["station_pending_c03"], [["get_reading", {"station": 4}]],
                                "", "tool_calls") == "repeated_old_action"
    assert asp.classify_failure(cases["station_pending_c03"], [["get_reading", {"station": 5}]],
                                "", None) == "incomplete_response"
    assert asp.classify_failure(cases["completed_c03"], [], "42", None) == "incomplete_response"


def test_protocol_gate_detects_moved_regression():
    good = dict(scenario_id="one", category="imitation_stress", passed=True, failure_kind=None)
    bad = dict(scenario_id="two", category="imitation_stress", passed=False, failure_kind="wrong_answer")
    moved = [dict(bad, scenario_id="one"), dict(good, scenario_id="two")]
    assert not asp.evaluate_protocol_gate([good, bad], moved)["accepted"]
