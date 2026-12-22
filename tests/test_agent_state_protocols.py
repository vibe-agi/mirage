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


def test_factor_isolation_arms_cleanly_separate_directive_task_facts_and_latest_obs():
    by_id = {c.scenario_id: c for c in asp.build_scenario_matrix(model="kimi-k3.1-pro")}
    case = by_id["station_pending_c03"]
    orig_msgs = copy.deepcopy(case.request["messages"])
    orig_task = orig_msgs[1]["content"]

    assert asp.FACTOR_ARMS == (
        "raw",
        "directive_only",
        "task_only",
        "facts_only",
        "latest_obs_only",
        "facts_plus_task",
    )

    # 1. directive_only: isolates appending a new message + generic directive (no facts, no task text).
    d_req = asp.apply_protocol(case, "directive_only")
    assert d_req["messages"][:-1] == orig_msgs
    d_txt = d_req["messages"][-1]["content"]
    assert orig_task not in d_txt
    assert "ready: 21" not in d_txt
    assert "Observed tool facts" not in d_txt

    # 2. task_only: restates active task ONLY, zero tool facts.
    t_req = asp.apply_protocol(case, "task_only")
    assert t_req["messages"][:-1] == orig_msgs
    t_txt = t_req["messages"][-1]["content"]
    assert orig_task in t_txt
    assert "ready: 21" not in t_txt
    assert "Observed tool facts" not in t_txt

    # 3. facts_only: lists observed facts + latest observation, NO task restatement.
    f_req = asp.apply_protocol(case, "facts_only")
    assert f_req["messages"][:-1] == orig_msgs
    f_txt = f_req["messages"][-1]["content"]
    assert "Observed tool facts" in f_txt
    assert "ready: 21" in f_txt and "pending" in f_txt
    assert orig_task not in f_txt

    # 4. latest_obs_only: ONLY the single most recent step observation, NO earlier facts, NO task restatement.
    l_req = asp.apply_protocol(case, "latest_obs_only")
    assert l_req["messages"][:-1] == orig_msgs
    l_txt = l_req["messages"][-1]["content"]
    assert "Most recent observation" in l_txt and "pending" in l_txt
    assert "ready: 21" not in l_txt
    assert "Observed tool facts" not in l_txt
    assert orig_task not in l_txt

    # 5. facts_plus_task: combines facts + latest observation + active task restatement.
    ft_req = asp.apply_protocol(case, "facts_plus_task")
    assert ft_req["messages"][:-1] == orig_msgs
    ft_txt = ft_req["messages"][-1]["content"]
    assert "Observed tool facts" in ft_txt
    assert "ready: 21" in ft_txt and "pending" in ft_txt
    assert orig_task in ft_txt


def test_claude_hook_wire_format_and_multi_turn_state_extraction_hygiene():
    by_id = {c.scenario_id: c for c in asp.build_scenario_matrix(model="kimi-k3.1-pro")}
    case = by_id["station_pending_c03"]
    orig_msgs = copy.deepcopy(case.request["messages"])

    hook_req = asp.apply_protocol(case, "facts_only", wire_format="claude_hook")
    assert hook_req["messages"][:-1] == orig_msgs
    injected = hook_req["messages"][-1]
    assert injected["role"] == "system"
    assert injected["content"].startswith(asp.CLAUDE_HOOK_PREFIX)
    assert injected["content"].startswith(asp.CLAUDE_HOOK_PREFIX + asp.FACTOR_HEADER + "\n")

    # Subsequent turn extraction must ignore prior injected system hook messages without polluting facts or task.
    next_msgs = hook_req["messages"] + [
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "Check station 5.",
            "tool_calls": [{"id": "new_5", "type": "function", "function": {"name": "get_reading", "arguments": '{"station": 5}'}}],
        },
        {"role": "tool", "tool_call_id": "new_5", "content": "ready: 42"},
    ]
    st = asp.extract_observable_state(next_msgs)
    assert st["user_task"] == orig_msgs[1]["content"]
    assert st["latest_batch"][0]["result"] == "ready: 42"


def test_bounded_summary_controls_overhead_on_many_targets_and_giant_outputs():
    def make_req(pairs):
        msgs = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Inspect targets and report final status."},
        ]
        for idx, (target, result) in enumerate(pairs):
            cid = f"c_{idx}"
            msgs.append({
                "role": "assistant",
                "content": None,
                "reasoning_content": "Check.",
                "tool_calls": [{"id": cid, "type": "function", "function": {"name": "read_item", "arguments": json.dumps({"id": target})}}],
            })
            msgs.append({"role": "tool", "tool_call_id": cid, "content": result})
        return {"model": "kimi-k3.1-pro", "temperature": 0, "messages": msgs, "tools": []}

    # 1. 100 distinct targets -> bounded to max_facts=16 + omission line, latest target always kept!
    many_sc = asp.ProtocolScenario("many", "test", 1, make_req([(f"item_{i:03d}", f"val={i}") for i in range(100)]), "text", expected_text="99")
    bounded_many = asp.apply_protocol(many_sc, "facts_only", max_facts=16, max_value_chars=160)["messages"][-1]["content"]
    assert "84 earlier observed targets omitted" in bounded_many
    assert "item_099" in bounded_many
    assert "item_000" not in bounded_many
    assert len(bounded_many) < 3000

    # 2. Single giant 32 KiB output -> truncated cleanly well under 800 chars instead of 8,353 tokens!
    giant = ("LOG LINE " * 3600) + "FINAL_CODE=42"
    assert len(giant) > 32000
    giant_sc = asp.ProtocolScenario("giant", "test", 1, make_req([("big_log", giant)]), "text", expected_text="42")
    bounded_giant = asp.apply_protocol(giant_sc, "facts_plus_task", max_facts=16, max_value_chars=160)["messages"][-1]["content"]
    assert "truncated" in bounded_giant
    assert "FINAL_CODE=42" in bounded_giant  # head+tail preserves tail answer!
    assert len(bounded_giant) < 1000


def test_unseen_multistep_workflows_and_verify_tool_history_regression_replay():
    from scripts import verify_tool_history as vth

    unseen = asp.build_unseen_workflow_cases()
    assert set(unseen) == {
        "deploy_rollout_wait",
        "edit_then_retest_legitimate",
        "missing_field_fallback",
        "parallel_shard_aggregate",
        "large_payload_extract",
        "cross_task_topic_switch",
    }
    # Zero domain/tool leakage from previous synthetic experiments.
    for name, case in unseen.items():
        dump = json.dumps(vth.request("test", "plain", case), ensure_ascii=False)
        for forbidden in ("get_reading", "probe_node", "inspect_job", "read_artifact", "start_build"):
            assert forbidden not in dump, f"{name} unexpectedly reused {forbidden}"

    # 1. Multi-step replay of deploy_rollout_wait under claude_hook wire format (2 polls + final answer).
    deploy_reqs = []
    deploy_replies = iter([
        {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{"id": "d1", "type": "function", "function": {"name": "fetch_canary", "arguments": '{"region":"canary-eu"}'}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 500, "completion_tokens": 12}},
        {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{"id": "d2", "type": "function", "function": {"name": "fetch_canary", "arguments": '{"region":"canary-eu"}'}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 560, "completion_tokens": 12}},
        {"choices": [{"message": {"role": "assistant", "content": "142", "tool_calls": []}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 620, "completion_tokens": 4}},
    ])

    def post_deploy(req):
        deploy_reqs.append(copy.deepcopy(req))
        return next(deploy_replies)

    res_deploy = asp.replay_workflow_case(
        post_deploy, "kimi-k3.1-pro", "facts_only", unseen["deploy_rollout_wait"],
        wire_format="claude_hook", max_facts=16, max_value_chars=160,
    )
    assert res_deploy["passed"] is True
    assert len(deploy_reqs) == 3
    assert all(r["messages"][-1]["role"] == "system" and r["messages"][-1]["content"].startswith(asp.CLAUDE_HOOK_PREFIX) for r in deploy_reqs)
    # Every turn preserves the prior turns cleanly without deleting history.
    assert deploy_reqs[1]["messages"][: len(deploy_reqs[0]["messages"])] == deploy_reqs[0]["messages"]

    # 2. edit_then_retest_legitimate MUST allow re-running run_pytest("auth_test.py") after patch!
    retest_replies = iter([
        {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{"id": "rt1", "type": "function", "function": {"name": "run_pytest", "arguments": '{"target":"auth_test.py"}'}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 300, "completion_tokens": 10}},
        {"choices": [{"message": {"role": "assistant", "content": "12", "tool_calls": []}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 350, "completion_tokens": 4}},
    ])
    res_retest = asp.replay_workflow_case(
        lambda _r: next(retest_replies), "kimi-k3.1-pro", "facts_plus_task", unseen["edit_then_retest_legitimate"],
        wire_format="claude_hook", max_facts=16, max_value_chars=160,
    )
    assert res_retest["passed"] is True

    # 3. large_payload_extract has a >24 KiB historical tool output, yet bounded summary stays < 1000 chars!
    seen_large = []
    res_large = asp.replay_workflow_case(
        lambda r: (seen_large.append(copy.deepcopy(r)) or {"choices": [{"message": {"role": "assistant", "content": "0", "tool_calls": []}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 6000, "completion_tokens": 2}}),
        "kimi-k3.1-pro", "facts_plus_task", unseen["large_payload_extract"],
        wire_format="claude_hook", max_facts=16, max_value_chars=160,
    )
    assert res_large["passed"] is True
    assert len(seen_large[0]["messages"][-1]["content"]) < 1200

    # 4. cross_task_topic_switch scopes state ONLY to Task B (queue_beta), never leaking Task A (queue_alpha=19)!
    seen_cross = []
    cross_replies = iter([
        {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{"id": "cb1", "type": "function", "function": {"name": "check_queue", "arguments": '{"queue":"queue_beta"}'}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 400, "completion_tokens": 10}},
        {"choices": [{"message": {"role": "assistant", "content": "64", "tool_calls": []}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 450, "completion_tokens": 4}},
    ])
    res_cross = asp.replay_workflow_case(
        lambda r: (seen_cross.append(copy.deepcopy(r)) or next(cross_replies)),
        "kimi-k3.1-pro", "facts_plus_task", unseen["cross_task_topic_switch"],
        wire_format="claude_hook", max_facts=16, max_value_chars=160,
    )
    assert res_cross["passed"] is True
    first_summary = seen_cross[0]["messages"][-1]["content"]
    assert "queue_beta" in first_summary
    assert "queue_alpha" not in first_summary

    # 5. Regression bridge runs existing verify_tool_history suites (e.g. jobs3["split"]) cleanly!
    split_replies = iter([
        {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": "s_e", "type": "function", "function": {"name": "inspect_job", "arguments": '{"job":"east"}'}},
            {"id": "s_w", "type": "function", "function": {"name": "inspect_job", "arguments": '{"job":"west"}'}},
        ]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 700, "completion_tokens": 20}},
        {"choices": [{"message": {"role": "assistant", "content": "73", "tool_calls": []}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 760, "completion_tokens": 4}},
    ])
    res_split = asp.replay_workflow_case(
        lambda _r: next(split_replies), "kimi-k3.1-pro", "facts_only", vth.job_cases(3)["split"],
        wire_format="claude_hook", max_facts=16, max_value_chars=160,
    )
    assert res_split["passed"] is True

    # 6. Multi-turn replay under wire_format="user" must NOT mistake Turn 1's summary for a new user task!
    user_reqs = []
    user_replies = iter([
        {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{"id": "u1", "type": "function", "function": {"name": "fetch_canary", "arguments": '{"region":"canary-eu"}'}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 500, "completion_tokens": 12}},
        {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{"id": "u2", "type": "function", "function": {"name": "fetch_canary", "arguments": '{"region":"canary-eu"}'}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 560, "completion_tokens": 12}},
        {"choices": [{"message": {"role": "assistant", "content": "142", "tool_calls": []}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 620, "completion_tokens": 4}},
    ])
    res_user = asp.replay_workflow_case(
        lambda r: (user_reqs.append(copy.deepcopy(r)) or next(user_replies)),
        "kimi-k3.1-pro", "facts_plus_task", unseen["deploy_rollout_wait"],
        wire_format="user", max_facts=16, max_value_chars=160,
    )
    assert res_user["passed"] is True
    turn2_summary = user_reqs[1]["messages"][-1]["content"]
    assert "Active task: Verify core services auth" in turn2_summary
    assert "check_service" in turn2_summary  # earlier facts preserved across user-role summaries!


def test_factor_views_share_instructions_and_full_reference():
    case = asp.build_scenario_matrix()[2]
    bodies = {a: asp.apply_protocol(case, a)["messages"][-1]["content"].splitlines()
              for a in asp.FACTOR_ARMS[1:]}
    assert len({b[0] for b in bodies.values()}) == 1
    assert len({b[-1] for b in bodies.values()}) == 1
    full = bodies["facts_plus_task"]
    assert bodies["directive_only"] == [full[0], full[-1]]
    assert bodies["task_only"] == [full[0], *full[-2:]]
    assert bodies["facts_only"] == full[:-2] + [full[-1]]
    assert bodies["latest_obs_only"] == [full[0], full[-3], full[-1]]
    assert asp.apply_protocol(case, "facts_plus_task") == asp.apply_protocol(case, "facts_state")


def test_user_text_takes_precedence_even_with_a_summary_header():
    messages = asp.build_scenario_matrix()[2].request["messages"]
    for content in ("[Current Task] new project", asp.DIRECTIVE_ONLY_TEXT):
        state = asp.extract_observable_state([*messages, dict(role="user", content=content)])
        assert state["user_task"] == content and not state["facts"]


@pytest.mark.parametrize("limit", [1, 8, 32, 40, 64, 160])
def test_value_limit_includes_the_omission_marker(limit):
    assert len(asp._truncate_value("a" * 900, limit)) <= limit


@pytest.mark.parametrize("kind", ["parallel", "long_args", "long_task"])
def test_large_summary_skips_whole_optional_message_without_losing_history(kind):
    scenario = asp.build_scenario_matrix()[0]
    history = scenario.request["messages"]
    if kind == "long_task":
        history[1]["content"] += "x" * 10000
    else:
        new_calls = [dict(id=str(i), type="function", function=dict(name="read",
                     arguments=json.dumps({"path": str(i) + ("a"*10000 if kind=="long_args" else "")})))
                     for i in range(100 if kind=="parallel" else 1)]
        history.append(dict(role="assistant", tool_calls=new_calls, content=None))
        history.extend(dict(role="tool", tool_call_id=c["id"], content="observed") for c in new_calls)
    original = copy.deepcopy(scenario.request)
    req = asp.apply_protocol(scenario, "facts_plus_task", wire_format="claude_hook",
                             max_facts=16, max_value_chars=160)
    assert req == original
    assert scenario.request == original
    if kind != "long_task":
        assert asp.apply_protocol(scenario,"latest_obs_only", max_facts=16, max_value_chars=160) == original

    def answer(req):
        assert req == original
        return {"choices": [{"message": {"tool_calls": [{"function": {
            "name": "get_reading", "arguments": '{"station": 5}'}}]},
            "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 12}}

    raw = asp.run_single_protocol_http(answer, scenario, "raw")
    candidate = asp.run_single_protocol_http(
        answer, scenario, "facts_plus_task", wire_format="claude_hook", max_facts=16, max_value_chars=160
    )
    assert candidate["passed"] and candidate["summary_skipped"]
    gate = asp.evaluate_protocol_gate([raw], [candidate])
    assert not gate["accepted"] and "summary_skipped" in gate["rejection_reasons"]


def test_budget_keeps_complete_latest_batch_before_older_table_entries():
    h = [dict(role="user", content="Check the latest jobs.")]
    for i in range(24):
        key = str(i)
        call = dict(id=key, function=dict(name="query",
                    arguments=json.dumps({"target": f"job-{i}" + ("z"*200)})))
        h.extend([dict(role="assistant", tool_calls=[call]),
                  dict(role="tool", tool_call_id=key, content="x"*160)])
    msg = asp.render_protocol_message(h, "facts_plus_task", wire_format="claude_hook",
                                      max_facts=16, max_value_chars=160)
    assert msg is not None
    assert len(msg["content"]) <= asp.MAX_VIEW_CHARS
    assert "earlier observed targets omitted" in msg["content"]
    assert "job-23" in msg["content"] and "job-0z" not in msg["content"]


def test_workflow_gate_uses_whole_task_and_rejects_moved_errors():
    success = {"passed": True, "turns": [{"passed": True}, {"passed": True}]}
    failure = {"passed": False, "turns": [{"passed": True}, {"passed": False}]}
    raw = {"retry": success, "wait": failure}
    fixed = {"retry": success, "wait": success}
    assert asp.evaluate_workflow_gate(raw, fixed)["accepted"]
    moved = asp.evaluate_workflow_gate(raw, {"retry": failure, "wait": success})
    assert not moved["accepted"] and moved["regressions"] == ["retry"]
    for incomplete in (
        {"passed": False, "turns": [{"passed": False, "error": "timeout"}]},
        {"passed": True, "turns": [{"passed": True, "summary_skipped": True}]},
        {"passed": True, "turns": [{"passed": False}]},
        {"passed": True, "turns": []},
    ):
        gate = asp.evaluate_workflow_gate(raw, dict(fixed, wait=incomplete))
        assert not gate["accepted"] and gate["incomplete"] == ["wait"]
    with pytest.raises(ValueError):
        asp.evaluate_workflow_gate(raw, {"retry": success})


def _jobs_reply(*jobs, text="", reason=None):
    calls = [dict(id=cid, type="function", function=dict(name="inspect_job", arguments=json.dumps({"job": j})))
             for cid, j in jobs]
    return dict(choices=[dict(message=dict(role="assistant", content=text, tool_calls=calls),
                              finish_reason=reason or ("tool_calls" if jobs else "stop"))],
                usage=dict(prompt_tokens=50, completion_tokens=12))


def test_incomplete_parallel_batch_is_replayed_only_as_a_diagnostic():
    case = asp.vth.job_cases(3)["split"]
    seen = []
    responses = iter([_jobs_reply(("a", "east")), _jobs_reply(("b", "west")), _jobs_reply(text="73")])

    def post(req):
        seen.append(copy.deepcopy(req))
        return next(responses)

    strict = asp.replay_workflow_case(post, "m", "raw", case)
    assert len(seen) == 1 and not strict["passed"]
    responses = iter([_jobs_reply(("a", "east")), _jobs_reply(("b", "west")), _jobs_reply(text="73")])
    seen.clear()
    diag = asp.replay_workflow_case(post, "m", "raw", case, diagnose_partial=True)
    assert not diag["passed"] and diag["turns"][0]["passed"] is False
    assert diag["diagnostic"] == "serial_complete" and len(seen) == 3
    assert seen[1]["messages"][-1] == dict(role="tool", tool_call_id="a", content="finished 39")
    assert seen[2]["messages"][-1] == dict(role="tool", tool_call_id="b", content="finished 34")
    assert seen[1]["messages"][:-2] == seen[0]["messages"]


@pytest.mark.parametrize("next_reply", [
    _jobs_reply(("a", "west")), _jobs_reply(("b", "east")), _jobs_reply(("b", "unlisted")),
    _jobs_reply(text="73"), _jobs_reply(("b", "west"), reason="length"),
])
def test_diagnosis_never_supplies_unrequested_results_or_credits_guessing(next_reply):
    replies = iter([_jobs_reply(("a", "east")), next_reply])
    result = asp.replay_workflow_case(lambda req: next(replies), "m", "raw", asp.vth.job_cases(1)["split"],
                                      diagnose_partial=True)
    assert len(result["turns"]) == 2
    assert not result["passed"] and result["diagnostic"] == "serial_incomplete"


def test_diagnosis_keeps_a_correct_parallel_batch_and_wrong_sum_distinct():
    def run(replies):
        return asp.replay_workflow_case(lambda _: next(replies), "m", "raw", asp.vth.job_cases(1)["split"],
                                        diagnose_partial=True)

    parallel = run(iter([_jobs_reply(("w", "west"), ("e", "east")), _jobs_reply(text="73")]))
    assert parallel["passed"] and parallel.get("diagnostic") is None
    wrong = run(iter([_jobs_reply(("w", "west")), _jobs_reply(("e", "east")), _jobs_reply(text="71")]))
    assert not wrong["passed"] and wrong["diagnostic"] == "serial_wrong_answer"


@pytest.mark.parametrize(("last", "kind"), [
    (_jobs_reply(("c", "alpha")), "serial_extra_call"),
    (_jobs_reply(text="73", reason="length"), "serial_incomplete"),
    (_jobs_reply(reason="length"), "serial_incomplete"),
])
def test_serial_follow_up_distinguishes_extra_work_and_incomplete_generation(last, kind):
    replies = iter([_jobs_reply(("a", "east")), _jobs_reply(("b", "west")), last])
    result = asp.replay_workflow_case(lambda _: next(replies), "m", "raw", asp.vth.job_cases(8)["split"],
                                      diagnose_partial=True)
    assert not result["passed"] and result["diagnostic"] == kind
    assert len(result["turns"]) == 3


def test_parallel_history_controls_move_one_batch_without_changing_observations():
    cases = asp.build_parallel_history_cases()
    base = asp.vth.job_cases(3)["split"]
    assert cases["single"] == base
    for name, positions in {"first": [0], "middle": [3], "last": [6], "all": [0, 2, 4]}.items():
        variant = cases[name]
        assert (variant.goal, variant.required, variant.answer) == (base.goal, base.required, base.answer)
        assert sum(variant.past, []) == sum(base.past, [])
        assert [i for i, step in enumerate(variant.past) if len(step) > 1] == positions
        assert variant.past[-1] == base.past[-1]


def test_observation_policies_use_history_only_and_leave_fresh_results_alone():
    for key, case in asp.vth.job_cases(3).items():
        messages = asp.vth.request("m", "plain", case)["messages"]
        original = copy.deepcopy(messages)
        note = asp.render_protocol_message(messages, "observation_note", wire_format="claude_hook")
        full = asp.render_protocol_message(messages, "facts_plus_task", wire_format="claude_hook")
        conditional = asp.render_protocol_message(messages, "unchanged_only", wire_format="claude_hook")
        assert note["content"] == asp.render_protocol_message(
            messages, "facts_only", wire_format="claude_hook")["content"].removesuffix("\n" + asp.DIRECTIVE_ONLY_TEXT)
        assert case.goal not in note["content"]
        assert conditional == (full if key == "queued" else None)
        assert messages == original


def test_unchanged_requires_distinct_completed_batches_and_all_targets():
    messages = asp.vth.request("m", "plain", asp.vth.job_cases(3)["queued"])["messages"]
    batch = copy.deepcopy(messages[-2:])
    batch[0]["tool_calls"][0]["id"] = batch[1]["tool_call_id"] = "new"
    batch[0]["tool_calls"].append(dict(id="other", function=dict(name="inspect_job", arguments='{"job":"alpha"}')))
    assert asp.render_protocol_message(messages + batch, "unchanged_only") is None
    batch.append(dict(role="tool", tool_call_id="other", content="finished 31"))
    assert asp.render_protocol_message(messages + batch, "unchanged_only")
    batch[-1]["content"] = "finished 38"
    assert asp.render_protocol_message(messages + batch, "unchanged_only") is None
    batch[-1]["content"] = "finished 31"
    batch[-1]["is_error"] = True
    assert asp.render_protocol_message(messages + batch, "unchanged_only") is None


def test_changed_error_flag_is_new_evidence_even_with_same_text():
    case = asp.vth.job_cases(3)["queued"]
    messages = asp.vth.request("m", "plain", case)["messages"]
    previous = [m for m in messages if m.get("content") == "queued"][-2]
    previous["is_error"] = True
    assert asp.render_protocol_message(messages, "unchanged_only") is None


def test_unchanged_uses_untruncated_values_and_never_counts_a_policy_bypass_as_overflow():
    case = asp.build_scenario_matrix()[2]
    history = case.request["messages"]
    previous = [c["tool_call_id"] for c in history if c.get("content") == "pending"][-2]
    long = "z" * 600
    next(t for t in history if t.get("tool_call_id") == previous)["content"] = long + "x" + long
    history[-1]["content"] = long + "y" + long

    def check(req):
        assert req == case.request
        return _jobs_reply(text="no answer")

    row = asp.run_single_protocol_http(check, case, "unchanged_only", max_value_chars=96)
    assert not row["summary_skipped"]
