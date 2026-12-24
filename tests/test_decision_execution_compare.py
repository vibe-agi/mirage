"""Offline tests for A/B/C shared-decision execution comparison."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import pytest

from scripts import agent_state_protocols as asp
from scripts import decision_execution_compare as dec
from scripts import verify_tool_history as vth


def _reading_tools():
    return asp.build_scenario_matrix()[0].request["tools"]


def test_structured_decision_validator_enforces_strict_schema_and_tool_types():
    tools = _reading_tools()

    # Valid completed decision.
    ok_done = dec.validate_structured_decision(
        json.dumps({"status": "completed", "answer": "42", "calls": []}),
        finish_reason="stop",
        tools=tools,
    )
    assert ok_done.ok is True
    assert ok_done.status == "completed"
    assert ok_done.answer == "42"
    assert ok_done.calls == []

    # Valid parallel tool-call decision.
    ok_par = dec.validate_structured_decision(
        json.dumps({
            "status": "action_required",
            "answer": None,
            "calls": [
                {"name": "get_reading", "arguments": {"station": 7}},
                {"name": "get_reading", "arguments": {"station": 8}},
            ],
        }),
        finish_reason="stop",
        tools=tools,
    )
    assert ok_par.ok is True
    assert ok_par.calls == [["get_reading", {"station": 7}], ["get_reading", {"station": 8}]]

    # Rejects truncated finish, malformed JSON, NaN, unknown tool, bad arg types, and mixed status.
    bad_cases = [
        ("length", json.dumps({"status": "completed", "answer": "42", "calls": []}), "incomplete_plan"),
        ("stop", "{not json", "invalid_decision_json"),
        ("stop", '{"status":"action_required","answer":null,"calls":[{"name":"get_reading","arguments":{"station":NaN}}]}', "invalid_decision_json"),
        ("stop", json.dumps({"status": "completed", "answer": "", "calls": []}), "invalid_decision_schema"),
        ("stop", json.dumps({"status": "completed", "answer": "42", "calls": [{"name": "get_reading", "arguments": {"station": 5}}]}), "invalid_decision_schema"),
        ("stop", json.dumps({"status": "action_required", "answer": "42", "calls": [{"name": "get_reading", "arguments": {"station": 5}}]}), "invalid_decision_schema"),
        ("stop", json.dumps({"status": "action_required", "answer": None, "calls": []}), "invalid_decision_schema"),
        ("stop", json.dumps({"status": "action_required", "answer": None, "calls": [{"name": "unknown_tool", "arguments": {"station": 5}}]}), "invalid_tool_call"),
        ("stop", json.dumps({"status": "action_required", "answer": None, "calls": [{"name": "get_reading", "arguments": {"station": True}}]}), "invalid_tool_call"),
        ("stop", json.dumps({"status": "action_required", "answer": None, "calls": [{"name": "get_reading", "arguments": {"station": 5.0}}]}), "invalid_tool_call"),
        ("stop", json.dumps({"status": "action_required", "answer": None, "calls": [{"name": "get_reading", "arguments": {"station": "5"}}]}), "invalid_tool_call"),
        ("stop", json.dumps({"status": "action_required", "answer": None, "calls": [{"name": "get_reading", "arguments": {"station": 5, "extra": 1}}]}), "invalid_tool_call"),
        ("stop", json.dumps({"status": "action_required", "answer": None, "calls": [{"name": "get_reading", "arguments": {}}]}), "invalid_tool_call"),
    ]
    for finish, raw_text, expected_err in bad_cases:
        res = dec.validate_structured_decision(raw_text, finish_reason=finish, tools=tools)
        assert res.ok is False, f"expected failure for {raw_text}"
        assert res.error_kind == expected_err


def test_group_c_deterministic_serializer_avoids_id_collisions_and_skips_stage2():
    tools = _reading_tools()
    decision = dec.validate_structured_decision(
        json.dumps({
            "status": "action_required",
            "answer": None,
            "calls": [
                {"name": "get_reading", "arguments": {"station": 7}},
                {"name": "get_reading", "arguments": {"station": 8}},
            ],
        }),
        finish_reason="stop",
        tools=tools,
    )
    seen = {"det_call_0", "hist_0"}
    msg, finish = dec.serialize_decision_to_message(decision, seen_ids=seen)
    assert finish == "tool_calls"
    assert msg["role"] == "assistant"
    assert len(msg["tool_calls"]) == 2
    ids = [tc["id"] for tc in msg["tool_calls"]]
    assert len(set(ids)) == 2
    assert set(ids).isdisjoint({"det_call_0", "hist_0"})
    assert [json.loads(tc["function"]["arguments"]) for tc in msg["tool_calls"]] == [{"station": 7}, {"station": 8}]

    done_dec = dec.validate_structured_decision(
        json.dumps({"status": "completed", "answer": "42", "calls": []}),
        finish_reason="stop",
        tools=tools,
    )
    msg_done, finish_done = dec.serialize_decision_to_message(done_dec, seen_ids=seen)
    assert finish_done == "stop"
    assert msg_done["content"] == "42"
    assert msg_done.get("tool_calls") in (None, [])


def test_shared_stage1_decision_runs_once_and_compares_a_b_c_faithfully():
    by_id = {s.scenario_id: s for s in asp.build_scenario_matrix(model="kimi-k3.1-pro")}
    pending_c12 = by_id["station_pending_c12"]
    completed_c3 = by_id["completed_c03"]
    orig_msgs_c12 = copy.deepcopy(pending_c12.request["messages"])

    calls_log = []

    def fake_post(req):
        calls_log.append(copy.deepcopy(req))
        # Stage 1 structured decision (tool_choice == "none")
        if req.get("tool_choice") == "none":
            last_tool = next(m["content"] for m in reversed(req["messages"]) if m["role"] == "tool")
            if "ready: 42" in last_tool:
                content = json.dumps({"status": "completed", "answer": "42", "calls": []})
                return {"choices": [{"message": {"role": "assistant", "content": content, "tool_calls": []}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1600, "completion_tokens": 30}}
            content = json.dumps({"status": "action_required", "answer": None, "calls": [{"name": "get_reading", "arguments": {"station": 5}}]})
            return {"choices": [{"message": {"role": "assistant", "content": content, "tool_calls": []}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5500, "completion_tokens": 45}}

        # Group A Stage 2: carries FULL intact history -> simulate history imitation pulling A back to station 1!
        if len(req["messages"]) > 4:
            assert req["messages"][: len(orig_msgs_c12)] == orig_msgs_c12
            return {
                "choices": [{
                    "message": {
                        "role": "assistant", "content": None,
                        "tool_calls": [{"id": "a_call_1", "type": "function", "function": {"name": "get_reading", "arguments": '{"station": 1}'}}],
                    },
                    "finish_reason": "tool_calls",
                }],
                "usage": {"prompt_tokens": 5600, "completion_tokens": 20},
            }

        # Group B Stage 2: isolated context (ONLY system serializer + plan user message, ZERO historical tool calls!)
        assert len(req["messages"]) == 2
        assert all(m["role"] != "tool" for m in req["messages"])
        return {
            "choices": [{
                "message": {
                    "role": "assistant", "content": None,
                    "tool_calls": [{"id": "b_call_1", "type": "function", "function": {"name": "get_reading", "arguments": '{"station": 5}'}}],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 180, "completion_tokens": 18},
        }

    # 1. On station_pending_c12: Stage 1 runs ONCE, A runs Stage 2 (drifts to 1), B runs Stage 2 (faithful 5), C runs 0 Stage-2 calls (faithful 5)!
    res_p = dec.run_scenario_abc(fake_post, pending_c12)
    assert len(calls_log) == 3  # 1 shared Stage 1 + 1 Stage 2 (A) + 1 Stage 2 (B) + 0 Stage 2 (C)
    assert res_p["decision"]["passed"] is True
    assert res_p["arms"]["A_full_history_plan"]["passed"] is False
    assert res_p["arms"]["A_full_history_plan"]["execution_matches_decision"] is False
    assert res_p["arms"]["A_full_history_plan"]["failure_kind"] == "repeated_old_action"
    assert res_p["arms"]["B_isolated_context"]["passed"] is True
    assert res_p["arms"]["B_isolated_context"]["execution_matches_decision"] is True
    assert res_p["arms"]["C_deterministic_serialize"]["passed"] is True
    assert res_p["arms"]["C_deterministic_serialize"]["execution_matches_decision"] is True
    assert res_p["arms"]["C_deterministic_serialize"]["stage2_calls"] == 0
    assert res_p["arms"]["C_deterministic_serialize"]["stage2_completion_tokens"] == 0

    # 2. On completed_c03: Stage 1 runs ONCE and says completed -> ZERO Stage-2 calls for A, B, AND C!
    calls_log.clear()
    res_c = dec.run_scenario_abc(fake_post, completed_c3)
    assert len(calls_log) == 1
    for arm in dec.EXECUTION_ARMS:
        assert res_c["arms"][arm]["passed"] is True
        assert res_c["arms"][arm]["stage2_calls"] == 0
        assert res_c["arms"][arm]["total_completion_tokens"] == 30


def test_multistep_workflow_abc_handles_parallel_split_and_computes_metrics():
    split_case = vth.job_cases(3)["split"]
    done_case = vth.job_cases(3)["finished 73"]
    stage1_count = 0

    def fake_post(req):
        nonlocal stage1_count
        if req.get("tool_choice") == "none":
            stage1_count += 1
            tool_obs = [m["content"] for m in req["messages"] if m["role"] == "tool"]
            if "finished 39" in tool_obs and "finished 34" in tool_obs:
                body = {"status": "completed", "answer": "73", "calls": []}
            elif tool_obs and tool_obs[-1] == "finished 73":
                body = {"status": "completed", "answer": "73", "calls": []}
            else:
                body = {
                    "status": "action_required",
                    "answer": None,
                    "calls": [
                        {"name": "inspect_job", "arguments": {"job": "east"}},
                        {"name": "inspect_job", "arguments": {"job": "west"}},
                    ],
                }
            return {
                "choices": [{"message": {"role": "assistant", "content": json.dumps(body), "tool_calls": []}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 25},
            }

        # Group A Stage 2 (full history) splits parallel into ONLY east; Group B Stage 2 (isolated) emits BOTH east & west!
        if len(req["messages"]) > 4:
            return {
                "choices": [{
                    "message": {
                        "role": "assistant", "content": None,
                        "tool_calls": [{"id": "a_e", "type": "function", "function": {"name": "inspect_job", "arguments": '{"job": "east"}'}}],
                    },
                    "finish_reason": "tool_calls",
                }],
                "usage": {"prompt_tokens": 950, "completion_tokens": 15},
            }
        return {
            "choices": [{
                "message": {
                    "role": "assistant", "content": None,
                    "tool_calls": [
                        {"id": "b_e", "type": "function", "function": {"name": "inspect_job", "arguments": '{"job": "east"}'}},
                        {"id": "b_w", "type": "function", "function": {"name": "inspect_job", "arguments": '{"job": "west"}'}},
                    ],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 200, "completion_tokens": 20},
        }

    wf_split = dec.replay_workflow_abc(fake_post, "kimi-k3.1-pro", split_case)
    # Turn 1 Stage 1 shared across A/B/C (1 call); Turn 2 Stage 1 shared across B/C (1 call) -> only 2 Stage-1 calls total!
    assert stage1_count == 2
    assert wf_split["arms"]["A_full_history_plan"]["passed"] is False
    assert wf_split["arms"]["B_isolated_context"]["passed"] is True
    assert wf_split["arms"]["C_deterministic_serialize"]["passed"] is True
    assert wf_split["arms"]["C_deterministic_serialize"]["stage2_calls"] == 0

    wf_done = dec.replay_workflow_abc(fake_post, "kimi-k3.1-pro", done_case)
    assert all(wf_done["arms"][arm]["passed"] is True for arm in dec.EXECUTION_ARMS)
    assert all(wf_done["arms"][arm]["stage2_calls"] == 0 for arm in dec.EXECUTION_ARMS)

    # Verify summary metrics include decision_accuracy, execution_consistency, parallel_complete_rate, closing_cost & e2e cost.
    raw_baseline_rows = [
        {"scenario_id": "parallel_c03", "category": "parallel", "passed": False, "failure_kind": "repeated_old_action", "completion_tokens": 45, "wall_s": 5.0},
        {"scenario_id": "completed_c03", "category": "task_completed", "passed": True, "failure_kind": None, "completion_tokens": 23, "wall_s": 2.0},
    ]
    abc_results = [
        {
            "scenario_id": "parallel_c03",
            "category": "parallel",
            "decision": {"passed": True, "ok": True, "status": "action_required", "completion_tokens": 40, "wall_s": 4.0},
            "arms": {
                "A_full_history_plan": {"scenario_id": "parallel_c03", "category": "parallel", "passed": False, "failure_kind": "skipped_required_action", "execution_matches_decision": False, "stage1_completion_tokens": 40, "stage2_completion_tokens": 15, "total_completion_tokens": 55, "stage1_wall_s": 4.0, "stage2_wall_s": 1.5, "total_wall_s": 5.5, "stage2_calls": 1},
                "B_isolated_context": {"scenario_id": "parallel_c03", "category": "parallel", "passed": True, "failure_kind": None, "execution_matches_decision": True, "stage1_completion_tokens": 40, "stage2_completion_tokens": 20, "total_completion_tokens": 60, "stage1_wall_s": 4.0, "stage2_wall_s": 1.0, "total_wall_s": 5.0, "stage2_calls": 1},
                "C_deterministic_serialize": {"scenario_id": "parallel_c03", "category": "parallel", "passed": True, "failure_kind": None, "execution_matches_decision": True, "stage1_completion_tokens": 40, "stage2_completion_tokens": 0, "total_completion_tokens": 40, "stage1_wall_s": 4.0, "stage2_wall_s": 0.0, "total_wall_s": 4.0, "stage2_calls": 0},
            },
        },
        {
            "scenario_id": "completed_c03",
            "category": "task_completed",
            "decision": {"passed": True, "ok": True, "status": "completed", "completion_tokens": 30, "wall_s": 2.5},
            "arms": {
                arm: {"scenario_id": "completed_c03", "category": "task_completed", "passed": True, "failure_kind": None, "execution_matches_decision": True, "stage1_completion_tokens": 30, "stage2_completion_tokens": 0, "total_completion_tokens": 30, "stage1_wall_s": 2.5, "stage2_wall_s": 0.0, "total_wall_s": 2.5, "stage2_calls": 0}
                for arm in dec.EXECUTION_ARMS
            },
        },
    ]
    summary = dec.summarize_abc_comparison(abc_results, raw_rows=raw_baseline_rows)
    assert summary["decision_accuracy"] == 1.0
    assert summary["arms"]["A_full_history_plan"]["execution_consistency"] == 0.0
    assert summary["arms"]["B_isolated_context"]["execution_consistency"] == 1.0
    assert summary["arms"]["C_deterministic_serialize"]["execution_consistency"] == 1.0
    assert summary["arms"]["A_full_history_plan"]["parallel_complete_rate"] == 0.0
    assert summary["arms"]["B_isolated_context"]["parallel_complete_rate"] == 1.0
    assert summary["arms"]["C_deterministic_serialize"]["parallel_complete_rate"] == 1.0
    assert summary["arms"]["C_deterministic_serialize"]["closing_output_tokens"] == 30
    assert summary["arms"]["C_deterministic_serialize"]["closing_token_ratio_vs_raw"] == round(30 / 23, 4)
    assert summary["arms"]["C_deterministic_serialize"]["stage2_calls"] == 0
    assert summary["arms"]["A_full_history_plan"]["gate"]["accepted"] is False
    assert summary["arms"]["C_deterministic_serialize"]["gate"]["accepted"] is True


def test_cli_build_stage1_emits_valid_json(tmp_path):
    import sys
    from pathlib import Path

    out = tmp_path / "stage1.json"
    rc = dec.main(["build-stage1", "--model", "kimi-k3.1-pro", "--out", str(out)])
    assert rc == 0
    items = json.loads(out.read_text(encoding="utf-8"))
    assert len(items) == len(asp.build_scenario_matrix(model="kimi-k3.1-pro"))
    assert all(item["request"]["tool_choice"] == "none" for item in items)
    assert all(item["request"]["response_format"]["type"] == "json_schema" for item in items)

    # Verify Stage-1, Group A Stage-2, and Group B Stage-2 requests all render cleanly in Kimi chat.Prompt!
    kimi_dir = str(Path(__file__).resolve().parents[1] / "runtime" / "experiments" / "kimi_k31")
    if kimi_dir not in sys.path:
        sys.path.insert(0, kimi_dir)
    import chat as kimi_chat

    class ByteTok:
        pieces = [bytes([i]) for i in range(256)]
        def encode(self, s: str) -> list[int]:
            return list(s.encode("utf-8"))

    sc = asp.build_scenario_matrix(model="kimi-k3.1-pro")[2]
    s1_req = dec.build_stage1_decision_request(sc.request)
    p1 = kimi_chat.Prompt(ByteTok(), s1_req)
    assert p1.ids and p1.thinking is True

    valid_dec = dec.validate_structured_decision(
        json.dumps({"status": "action_required", "answer": None, "calls": [{"name": "get_reading", "arguments": {"station": 5}}]}),
        finish_reason="stop",
        tools=sc.request["tools"],
    )
    pa = kimi_chat.Prompt(ByteTok(), dec.build_group_a_execute_request(sc.request, valid_dec))
    pb = kimi_chat.Prompt(ByteTok(), dec.build_group_b_execute_request(sc.request, valid_dec))
    assert len(pb.ids) < len(pa.ids) // 2  # Group B isolated context is drastically smaller than Group A!


def _result(content, *, finish="stop", calls=(), reasoning="", count=19):
    msg = dict(role="assistant", content=content, tool_calls=list(calls), reasoning_content=reasoning)
    return dict(choices=[dict(message=msg, finish_reason=finish)],
                usage=dict(prompt_tokens=80, completion_tokens=count))


def test_shared_plan_does_not_hide_different_visible_histories():
    case = vth.job_cases(3)["queued"]
    seen = []

    def post(req):
        if req.get("tool_choice") == "none":
            seen.append(req["messages"][-3]["reasoning_content"])
            if req["messages"][-2]["content"] == "queued":
                return _result('{"status":"action_required","answer":null,"calls":'
                               '[{"name":"inspect_job","arguments":{"job":"delta"}}]}', reasoning="decision")
            return _result('{"status":"completed","answer":"73","calls":[]}')
        label = "full" if len(req["messages"]) > 2 else "isolated"
        return _result(None, finish="tool_calls", reasoning=label,
                       calls=[dict(id=label, type="function", function=dict(
                           name="inspect_job", arguments='{"job":"delta"}'))])

    group = dec.replay_workflow_abc(post, "m", case)
    assert seen == [case.decision, "full", "isolated", "decision"]
    assert group["unique_stage1_calls"] == 4
    for arm in group["arms"].values():
        assert arm["passed"] and all(x["decision_passed"] for x in arm["turns"])


def test_history_key_preserves_the_order_of_tool_arguments():
    def key(args):
        return dec._history_cache_key([dict(role="assistant", tool_calls=[
            dict(id="x", function=dict(name="pair", arguments=args))])])
    assert key('{"x":1,"y":2}') != key('{"y":2,"x":1}')
    assert key({"x": 1, "y": 2}) != key({"y": 2, "x": 1})


def test_history_key_shares_kimi_http_and_local_serializer_envelopes():
    fn = dict(name="inspect_job", arguments='{"job":"west"}')
    http = [dict(role="assistant", content="", tool_calls=[dict(type="function", id="a", function=fn)]),
            dict(role="tool", tool_call_id="a", content="done")]
    local = [dict(role="assistant", content=None, tool_calls=[dict(id="b", type="function", function=fn)]),
             dict(role="tool", tool_call_id="b", content="done")]
    assert dec._history_cache_key(http) == dec._history_cache_key(local)


def test_plan_fidelity_preserves_order_even_if_parallel_task_accepts_a_permutation():
    sc = next(s for s in asp.build_scenario_matrix() if s.scenario_id == "parallel_c03")
    calls = [["get_reading", {"station": i}] for i in (7, 8)]
    d = dec.ValidatedDecision(ok=True, status="action_required", calls=calls)
    assert asp.classify_failure(sc, calls[::-1], "", "tool_calls") is None
    assert not dec.execution_matches_decision(d, calls[::-1], "", "tool_calls")
    assert not dec.execution_matches_decision(d, calls, "also query", "tool_calls")


@pytest.mark.parametrize("text", [
    '{"status":"completed","answer":"1","answer":"2","calls":[]}',
    '{"status":"action_required","answer":null,"calls":[{"name":"f","arguments":{"n":1e999}}]}',
])
def test_stage1_rejects_ambiguous_and_nonfinite_json(text):
    tools = [dict(function=dict(name="f", parameters=dict(type="object")))]
    assert not dec.validate_structured_decision(text, finish_reason="stop", tools=tools).ok


def test_bad_stage2_is_a_failed_turn_and_other_arms_still_run():
    def post(req):
        if req.get("tool_choice") == "none":
            if req["messages"][-2]["content"] == "queued":
                return _result('{"status":"action_required","answer":null,"calls":'
                               '[{"name":"inspect_job","arguments":{"job":"delta"}}]}')
            return _result('{"status":"completed","answer":"73","calls":[]}')
        return _result(None, finish="tool_calls", calls=[
            dict(id="x", function=dict(name="inspect_job", arguments="{"))])

    result = dec.replay_workflow_abc(post, "m", vth.job_cases(3)["queued"])
    a, b, c = [result["arms"][arm] for arm in dec.EXECUTION_ARMS]
    assert not a["passed"] and not b["passed"] and c["passed"]
    assert "error" in a["turns"][0] and a["stage2_completion_tokens"] == 19


def test_multi_step_report_compares_closing_and_parallel_against_raw_independently():
    cases = vth.job_cases(3)
    selected = {k: cases[k] for k in ("finished 73", "split")}

    def post(req):
        if req["messages"][-2]["content"] == "split" and req.get("tool_choice") == "none":
            return _result('{"status":"action_required","answer":null,"calls":'
                           '[{"name":"inspect_job","arguments":{"job":"east"}},'
                           '{"name":"inspect_job","arguments":{"job":"west"}}]}', count=20)
        if req.get("tool_choice") == "none":
            return _result('{"status":"completed","answer":"73","calls":[]}', count=46)
        return _result(None, finish="tool_calls", calls=[dict(id="a", type="function",
                       function=dict(name="inspect_job", arguments='{"job":"east"}'))])

    raw = {
        "finished 73": dict(passed=True, turns=[dict(passed=True, generated=23, wall=2)]),
        "split": dict(passed=False, turns=[dict(passed=False, generated=58, wall=5)]),
    }
    results = {name: dec.replay_workflow_abc(post, "m", case) for name, case in selected.items()}
    report = dec.summarize_workflows(selected, results, raw)
    a, b, c = [report[k] for k in dec.EXECUTION_ARMS]
    assert c["passed"] == 2 and c["stage2_calls"] == 0 and c["decision_accuracy"] == 1
    assert c["closing_token_ratio_vs_raw"] == 2 and c["parallel_complete_rate"] == 1
    assert a["parallel_complete_rate"] == b["parallel_complete_rate"] == 0
    assert c["gate"]["accepted"] and c["closing_ratios"] == {"finished 73": 2.0}
    assert c["wall_ratio_vs_raw"] == round(c["total_wall_s"] / 7, 4)


def test_paired_thinking_backfill_cases_and_double_crossover_causality():
    paired = dec.build_paired_thinking_backfill_cases()
    assert list(paired) == [
        "edit_then_retest_legitimate",
        "missing_field_fallback",
        "parallel_shard_aggregate",
        "jobs3/queued",
    ]
    sep_split = dec.build_split_separate_case()
    assert list(sep_split) == ["jobs3/split"]

    # Simulate the exact causal hypothesis on jobs3/queued:
    # - Turn 1 Stage 1 emits delta call with reasoning="STAGE1_JSON_PLAN_THOUGHT"
    # - Group A Stage 2 emits delta call with reasoning="STAGE2_EXEC_THOUGHT"
    # - On Turn 2 (after delta returns "finished 73"), whenever Turn 1 carries
    #   "STAGE1_JSON_PLAN_THOUGHT", the model re-queries delta; whenever Turn 1
    #   carries "" or "STAGE2_EXEC_THOUGHT", the model closes cleanly with "73"!
    turn2_seen_reasonings = {}

    def post(req):
        if req.get("tool_choice") == "none":
            last_tool = next(m["content"] for m in reversed(req["messages"]) if m["role"] == "tool")
            if last_tool == "queued":
                return _result(
                    '{"status":"action_required","answer":null,"calls":[{"name":"inspect_job","arguments":{"job":"delta"}}]}',
                    reasoning="STAGE1_JSON_PLAN_THOUGHT",
                )
            # Turn 2 after "finished 73": inspect Turn 1 assistant's reasoning_content!
            t1_assistant = [m for m in req["messages"] if m["role"] == "assistant"][-1]
            rc = t1_assistant.get("reasoning_content") or ""
            turn2_seen_reasonings[rc] = turn2_seen_reasonings.get(rc, 0) + 1
            if "STAGE1_JSON_PLAN_THOUGHT" in rc:
                return _result(
                    '{"status":"action_required","answer":null,"calls":[{"name":"inspect_job","arguments":{"job":"delta"}}]}',
                    reasoning="repeat plan",
                )
            return _result('{"status":"completed","answer":"73","calls":[]}', reasoning="done")
        # Group A Turn-1 Stage 2 emits matching delta call with execution thinking.
        return _result(
            None,
            finish="tool_calls",
            reasoning="STAGE2_EXEC_THOUGHT",
            calls=[dict(id="a_exec_1", type="function", function=dict(name="inspect_job", arguments='{"job":"delta"}'))],
        )

    res_q = dec.run_thinking_backfill_crossover(post, "kimi-k3.1-pro", paired["jobs3/queued"])
    assert res_q["turn1_strictly_paired"] is True
    arms = res_q["arms"]
    assert arms["C_stage1_thinking"]["passed"] is False
    assert arms["C_stage1_thinking"]["turn2_repeated_turn1_action"] is True
    assert arms["C_empty_thinking"]["passed"] is True
    assert arms["C_neutral_matched_len"]["passed"] is True
    assert arms["C_neutral_matched_len"]["turn1_reasoning_chars"] == len("STAGE1_JSON_PLAN_THOUGHT")
    assert arms["C_neutral_matched_len"]["prompt_token_delta_vs_c_stage1"] == 0
    assert arms["C_with_A_stage2_thinking"]["passed"] is True
    assert arms["A_reference"]["passed"] is True
    assert arms["A_with_C_stage1_thinking"]["passed"] is False
    assert arms["A_with_C_stage1_thinking"]["turn2_repeated_turn1_action"] is True

    # Verify unpaired Turn-1 case (jobs3/split where A calls only east while C calls east+west)
    # is flagged turn1_strictly_paired=False and kept OUT of paired summary metrics!
    def post_split(req):
        if req.get("tool_choice") == "none":
            tool_obs = [m["content"] for m in req["messages"] if m["role"] == "tool"]
            if "finished 39" in tool_obs and "finished 34" in tool_obs:
                t1_rc = [m for m in req["messages"] if m["role"] == "assistant"][-1].get("reasoning_content") or ""
                if "STAGE1_SPLIT" in t1_rc:
                    return _result('{"status":"action_required","answer":null,"calls":[{"name":"inspect_job","arguments":{"job":"east"}},{"name":"inspect_job","arguments":{"job":"west"}}]}')
                return _result('{"status":"completed","answer":"73","calls":[]}')
            return _result(
                '{"status":"action_required","answer":null,"calls":[{"name":"inspect_job","arguments":{"job":"east"}},{"name":"inspect_job","arguments":{"job":"west"}}]}',
                reasoning="STAGE1_SPLIT",
            )
        return _result(
            None,
            finish="tool_calls",
            reasoning="STAGE2_PARTIAL",
            calls=[dict(id="a_e", type="function", function=dict(name="inspect_job", arguments='{"job":"east"}'))],
        )

    res_sp = dec.run_thinking_backfill_crossover(post_split, "kimi-k3.1-pro", sep_split["jobs3/split"])
    assert res_sp["turn1_strictly_paired"] is False
    assert res_sp["arms"]["C_stage1_thinking"]["passed"] is False
    assert res_sp["arms"]["C_empty_thinking"]["passed"] is True
    assert res_sp["arms"]["C_with_A_stage2_thinking"]["skipped_reason"] == "turn1_not_paired"

    summary = dec.summarize_thinking_backfill({"jobs3/queued": res_q, "jobs3/split": res_sp})
    assert summary["paired_cases"] == ["jobs3/queued"]
    assert summary["unpaired_cases"] == ["jobs3/split"]
    assert summary["paired_summary"]["C_stage1_thinking"]["passed"] == 0
    assert summary["paired_summary"]["C_empty_thinking"]["passed"] == 1
    assert summary["paired_summary"]["C_with_A_stage2_thinking"]["passed"] == 1
    assert summary["paired_summary"]["A_reference"]["passed"] == 1
    assert summary["paired_summary"]["A_with_C_stage1_thinking"]["passed"] == 0


@pytest.mark.parametrize(("first", "second", "expected"), [
    ("", "execute", False), ("plan", "plan", False), ("plan", "execute", True),
])
def test_backfill_requires_two_distinct_actual_thoughts_and_supports_alias(first, second, expected):
    def post(req):
        if req.get("tool_choice") != "none":
            return _result(None, finish="tool_calls", calls=[dict(id="d", type="function", function=dict(
                name="inspect_job", arguments='{"job":"delta"}'))], reasoning=second)
        if req["messages"][-2]["content"] == "queued":
            doc = _result('{"status":"action_required","answer":null,"calls":'
                          '[{"name":"inspect_job","arguments":{"job":"delta"}}]}')
            doc["choices"][0]["message"]["reasoning"] = first
            return doc
        return _result('{"status":"completed","answer":"73","calls":[]}')

    result = dec.run_thinking_backfill_crossover(post, "m", vth.job_cases(3)["queued"])
    assert result["turn1_stage1_reasoning_chars"] == len(first)
    assert result["turn1_strictly_paired"] is expected


def test_neutral_matched_len_control_and_ephemeral_plan_workflow_suite():
    # 1. Neutral equal-length control matches exact char length and exact token_len callback, with zero planning leakage.
    plan_thought = (
        '{"status":"action_required","calls":[{"name":"inspect_job","arguments":{"job":"delta"}}]} '
        "Let us check delta again because the JSON schema requires action_required."
    )
    neutral_char = dec.build_neutral_matched_reasoning(plan_thought)
    assert len(neutral_char) == len(plan_thought)
    for forbidden in ("action_required", "inspect_job", "delta", "JSON", "{"):
        assert forbidden not in neutral_char

    word_tok = lambda s: len(s.split())
    neutral_tok = dec.build_neutral_matched_reasoning(plan_thought, token_len=word_tok)
    assert word_tok(neutral_tok) == word_tok(plan_thought)

    # 2. C_ephemeral_plan keeps planning out of main history while retaining 100% of real tool actions & results.
    case = vth.job_cases(3)["queued"]

    def post_ephemeral(req):
        if req.get("tool_choice") == "none":
            last_tool = next(m["content"] for m in reversed(req["messages"]) if m["role"] == "tool")
            if last_tool == "queued":
                return _result(
                    '{"status":"action_required","answer":null,"calls":[{"name":"inspect_job","arguments":{"job":"delta"}}]}',
                    reasoning="STAGE1_PLAN_LEAK",
                )
            t1_rc = [m for m in req["messages"] if m["role"] == "assistant"][-1].get("reasoning_content") or ""
            if "STAGE1_PLAN_LEAK" in t1_rc:
                return _result(
                    '{"status":"action_required","answer":null,"calls":[{"name":"inspect_job","arguments":{"job":"delta"}}]}',
                    reasoning="repeat",
                )
            return _result('{"status":"completed","answer":"73","calls":[]}', reasoning="clean close")
        return _result(
            None,
            finish="tool_calls",
            reasoning="EXEC_OK",
            calls=[dict(id="a1", type="function", function=dict(name="inspect_job", arguments='{"job":"delta"}'))],
        )

    wf = dec.replay_workflow_abc(post_ephemeral, "kimi-k3.1-pro", case, arms=dec.WORKFLOW_ARMS_WITH_EPHEMERAL)
    assert wf["arms"]["C_deterministic_serialize"]["passed"] is False
    assert wf["arms"]["C_ephemeral_plan"]["passed"] is True
    assert wf["arms"]["C_ephemeral_plan"]["stage2_calls"] == 0
    assert wf["arms"]["A_full_history_plan"]["passed"] is True

    raw = {"queued": {"passed": False, "turns": [{"wall": 1.0, "generated": 20}]}}
    summary = dec.summarize_workflows({"queued": case}, {"queued": wf}, raw, arms=dec.WORKFLOW_ARMS_WITH_EPHEMERAL)
    assert summary["C_ephemeral_plan"]["passed"] == 1
    assert summary["C_deterministic_serialize"]["passed"] == 0
    assert summary["C_ephemeral_plan"]["stage2_calls"] == 0

    # 3. Reasoning-continuity suite has 4 genuinely unseen 2-3 step multi-hop workflows that render cleanly in Kimi chat.
    cont = dec.build_reasoning_continuity_cases()
    assert set(cont) == {
        "multihop_config_drift",
        "multihop_sequential_sum",
        "multihop_failover_with_distractor_history",
        "multihop_patch_poll_verify",
    }
    assert all(len(c.required) >= 2 for c in cont.values())
    assert len(cont["multihop_patch_poll_verify"].required) == 3

    kimi_dir = str(Path(__file__).resolve().parents[1] / "runtime" / "experiments" / "kimi_k31")
    if kimi_dir not in sys.path:
        sys.path.insert(0, kimi_dir)
    import chat as kimi_chat

    class ByteTok:
        pieces = [bytes([i]) for i in range(256)]
        def encode(self, s: str) -> list[int]:
            return list(s.encode("utf-8"))

    for c in cont.values():
        req = vth.request("kimi-k3.1-pro", "plain", c)
        p = kimi_chat.Prompt(ByteTok(), dec.build_stage1_decision_request(req))
        assert p.ids and p.thinking is True


def test_neutral_control_cannot_hint_that_a_tool_has_completed():
    prose = dec.build_neutral_matched_reasoning("x" * 1200)
    assert not any(w in prose.lower().split() for w in ("tool", "completed", "invocation", "action_required"))
    assert prose[:100] not in prose[100:]


def test_neutral_summary_distinguishes_character_match_from_token_match():
    arm = "C_neutral_matched_len"
    rows = {f"q{i}": {"turn1_strictly_paired": True, "arms": {arm: {
        "passed": True, "turn2_decision_ok": True, "turn2_completion_tokens": 4,
        "prompt_token_delta_vs_c_stage1": delta, "turn2_prompt_tokens": 80,
    }}} for i, delta in enumerate([0, -8, None])}
    summary = dec.summarize_thinking_backfill(rows)["paired_summary"][arm]
    assert summary["total"] == summary["passed"] == 1
    assert summary["unmatched_or_unverified"] == 2


def test_neutral_text_does_not_substitute_a_near_match():
    # Only the source has the odd target count under this test tokenizer.
    def count(x):
        return 3 if x == "source" else 2 * len(x.split())
    with pytest.raises(ValueError, match="exact"):
        dec.build_neutral_matched_reasoning("source", token_len=count)


def test_stage1_effort_override_empty_decision_diagnostics_and_unseen_hard_suite():
    kimi_dir = str(Path(__file__).resolve().parents[1] / "runtime" / "experiments" / "kimi_k31")
    if kimi_dir not in sys.path:
        sys.path.insert(0, kimi_dir)
    import chat as kimi_chat

    class ByteTok:
        pieces = [bytes([i]) for i in range(256)]
        def encode(self, s: str) -> list[int]:
            return list(s.encode("utf-8"))

    # 1. Stage-1 effort sweep preserves high baseline by default and renders high/low/off/max cleanly in Kimi chat.
    base_req = vth.request("kimi-k3.1-pro", "plain", vth.job_cases(3)["queued"])
    assert base_req["reasoning_effort"] == "high"
    default_s1 = dec.build_stage1_decision_request(base_req)
    assert default_s1["reasoning_effort"] == "high"
    assert kimi_chat.Prompt(ByteTok(), default_s1).thinking is True

    for eff in ("high", "low", "max"):
        req_e = dec.build_stage1_decision_request(base_req, stage1_effort=eff)
        assert req_e["reasoning_effort"] == eff
        assert req_e["chat_template_kwargs"] == {"enable_thinking": True, "thinking_effort": eff}
        p = kimi_chat.Prompt(ByteTok(), req_e)
        assert p.ids and p.thinking is True

    req_off = dec.build_stage1_decision_request(base_req, stage1_effort="off")
    assert "reasoning_effort" not in req_off
    assert req_off["chat_template_kwargs"] == {"enable_thinking": False}
    p_off = kimi_chat.Prompt(ByteTok(), req_off)
    assert p_off.ids and p_off.thinking is False

    with pytest.raises(ValueError, match="stage1_effort"):
        dec.build_stage1_decision_request(base_req, stage1_effort="medium")

    # 2. Empty-decision failure (HTTP 200, finish_reason=stop, 159 tokens, empty content) preserves full diagnostics.
    deploy_case = asp.build_unseen_workflow_cases()["deploy_rollout_wait"]
    seen_efforts = []

    def post_empty(req):
        seen_efforts.append((req.get("reasoning_effort"), req.get("chat_template_kwargs")))
        return _result("", finish="stop", reasoning="Model reasoned for 159 tokens and stopped before emitting JSON.", count=159)

    wf_empty = dec.replay_workflow_abc(
        post_empty,
        "kimi-k3.1-pro",
        deploy_case,
        arms=(dec.EPHEMERAL_PLAN_ARM,),
        stage1_effort="low",
    )
    assert seen_efforts == [("low", {"enable_thinking": True, "thinking_effort": "low"})]
    arm_row = wf_empty["arms"][dec.EPHEMERAL_PLAN_ARM]
    assert arm_row["passed"] is False
    t0 = arm_row["turns"][0]
    assert t0["decision_ok"] is False
    assert t0["stage1_tokens"] == 159
    diag_info = t0["stage1_diagnostics"]
    assert diag_info["finish_reason"] == "stop"
    assert diag_info["raw_text"] == ""
    assert diag_info["reasoning_chars"] > 0
    assert "159 tokens" in diag_info["reasoning_tail"]
    assert diag_info["emitted_tool_calls"] == []

    # 3. Extended unseen_hard suite has 6 diverse multi-hop/deduction tasks rendering cleanly across efforts.
    hard = dec.build_extended_unseen_cases()
    assert set(hard) == {
        "unseen_conditional_parallel_sum",
        "unseen_error_recovery_fallback",
        "unseen_stale_cache_invalidation",
        "unseen_four_step_pipeline",
        "unseen_deduction_weighted_threshold",
        "unseen_deduction_state_transform",
    }
    assert all(len(c.required) >= 2 for c in hard.values())
    assert len(hard["unseen_four_step_pipeline"].required) == 4
    assert len(hard["unseen_conditional_parallel_sum"].required[1]) == 2
    assert len(hard["unseen_deduction_weighted_threshold"].required[0]) == 2
    for c in hard.values():
        req = vth.request("kimi-k3.1-pro", "plain", c)
        for eff in ("high", "low", "off"):
            p = kimi_chat.Prompt(ByteTok(), dec.build_stage1_decision_request(req, stage1_effort=eff))
            assert p.ids and p.thinking is (eff != "off")


def test_stage1_evidence_schemas_validation_and_prompt_hygiene():
    tools = _reading_tools()

    # Keep short-evidence instructions domain-neutral (no fixture-keyword leakage).
    low_prompt = dec.STAGE1_SHORT_EVIDENCE_PROMPT.lower()
    for leaked in ("delta", "backup", "prod", "alpha", "beta", "station"):
        assert leaked not in low_prompt

    # short_evidence requires exact key "e" and omits it from canonical_json.
    short_ok = dec.validate_structured_decision(
        json.dumps({"e": "s5 pending", "status": "action_required", "answer": None, "calls": [{"name": "get_reading", "arguments": {"station": 5}}]}),
        finish_reason="stop",
        tools=tools,
        stage1_schema="short_evidence",
    )
    assert short_ok.ok is True
    assert short_ok.evidence == "s5 pending"
    assert '"e"' not in short_ok.canonical_json
    assert short_ok.calls == [["get_reading", {"station": 5}]]

    # evidence requires exact key "evidence" and omits it from canonical_json.
    long_ok = dec.validate_structured_decision(
        json.dumps({"evidence": "latest reading confirms ready value 42", "status": "completed", "answer": "42", "calls": []}),
        finish_reason="stop",
        tools=tools,
        stage1_schema="evidence",
    )
    assert long_ok.ok is True
    assert long_ok.evidence == "latest reading confirms ready value 42"
    assert '"evidence"' not in long_ok.canonical_json
    assert long_ok.answer == "42"

    # Rejects missing/empty/wrong evidence key and unsupported schema names.
    for schema_name, raw_obj in (
        ("short_evidence", {"status": "completed", "answer": "42", "calls": []}),
        ("short_evidence", {"e": "   ", "status": "completed", "answer": "42", "calls": []}),
        ("short_evidence", {"evidence": "wrong key", "status": "completed", "answer": "42", "calls": []}),
        ("evidence", {"e": "wrong key", "status": "completed", "answer": "42", "calls": []}),
        ("evidence", {"evidence": "", "status": "completed", "answer": "42", "calls": []}),
        ("standard", {"e": "extra", "status": "completed", "answer": "42", "calls": []}),
    ):
        bad = dec.validate_structured_decision(
            json.dumps(raw_obj), finish_reason="stop", tools=tools, stage1_schema=schema_name
        )
        assert bad.ok is False and bad.error_kind == "invalid_decision_schema"

    with pytest.raises(ValueError, match="stage1_schema"):
        dec.build_stage1_decision_request(asp.build_scenario_matrix()[0].request, stage1_schema="bogus")


@pytest.mark.parametrize("variant,key,limit", [("short_evidence", "e", 64), ("evidence", "evidence", 256)])
def test_evidence_has_declared_character_bound_and_keeps_decision_rules(variant, key, limit):
    def validate(s):
        obj = {key: s, "status": "completed", "answer": "42", "calls": []}
        return dec.validate_structured_decision(
            json.dumps(obj), finish_reason="stop", tools=_reading_tools(), stage1_schema=variant
        )

    assert validate("字" * limit).ok
    assert not validate("字" * limit + " ").ok
    base = asp.build_scenario_matrix()[0].request
    standard = dec.build_stage1_decision_request(base)["messages"][-1]["content"]
    trial = dec.build_stage1_decision_request(base, stage1_schema=variant)["messages"][-1]["content"]
    assert trial.endswith(standard.split("Rules:\n")[1])


def test_history_isolation_rejects_symmetric_missing_usage():
    case = dec.build_off_missed_cases()["order/next"]
    counts = iter([10, 0, 0, 10])

    def reported(_req):
        resp = _result('{"status":"completed","answer":"42","calls":[]}')
        resp["usage"]["prompt_tokens"] = next(counts)
        return resp

    assert not dec.run_history_mode_isolation(reported, "kimi-k3.1-pro", case)["history_visibility_verified"]


def test_history_mode_isolation_2x2_and_server_support_verification():
    kimi_dir = str(Path(__file__).resolve().parents[1] / "runtime" / "experiments" / "kimi_k31")
    if kimi_dir not in sys.path:
        sys.path.insert(0, kimi_dir)
    import chat as kimi_chat

    class ByteTok:
        pieces = [bytes([i]) for i in range(256)]
        def encode(self, s: str) -> list[int]:
            return list(s.encode("utf-8"))

    tok = ByteTok()
    off_missed = dec.build_off_missed_cases()
    assert list(off_missed) == ["multihop_config_drift", "jobs3/missing", "order/next"]
    all_discordant = dec.build_off_missed_cases(include_high_missed=True)
    assert list(all_discordant) == [
        "multihop_config_drift",
        "jobs3/missing",
        "order/next",
        "deploy_rollout_wait",
        "unseen_stale_cache_invalidation",
    ]

    # Simulate a server honoring chat.Prompt (with preserve_history_thinking) where:
    # - multihop_config_drift passes iff current turn thinks (high_*), regardless of history visibility;
    # - jobs3/missing passes iff historical <think> is visible (*_history_visible), regardless of mode;
    # - order/next passes iff both high AND visible history.
    def make_post(*, honor_preserve_flag: bool):
        def fake_post(req):
            req_eff = copy.deepcopy(req)
            if not honor_preserve_flag:
                kwargs = dict(req_eff.get("chat_template_kwargs") or {})
                kwargs.pop("preserve_history_thinking", None)
                if kwargs:
                    req_eff["chat_template_kwargs"] = kwargs
            prompt = kimi_chat.Prompt(tok, req_eff)
            goal = req_eff["messages"][1]["content"]
            if "Verify production socket alignment" in goal:
                ok = prompt.thinking
                body = (
                    {"status": "action_required", "answer": None, "calls": [{"name": "read_manifest", "arguments": {"env": "prod"}}]}
                    if ok else {"status": "completed", "answer": "MATCH", "calls": []}
                )
            elif "If it is missing, check backup instead" in goal:
                ok = prompt.history_thinking
                body = (
                    {"status": "action_required", "answer": None, "calls": [{"name": "inspect_job", "arguments": {"job": "backup"}}]}
                    if ok else None
                )
            else:
                ok = prompt.thinking and prompt.history_thinking
                body = {"status": "completed", "answer": "91" if ok else "37", "calls": []}
            content = json.dumps(body) if body is not None else "not json"
            return {
                "choices": [{"message": {"role": "assistant", "content": content, "tool_calls": [], "reasoning_content": ""}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": len(prompt.ids), "completion_tokens": 18 if not prompt.thinking else 90},
            }
        return fake_post

    # 1. Server honoring preserve_history_thinking -> exact symmetric token deltas & verified=True.
    res_ok = {
        cname: dec.run_history_mode_isolation(make_post(honor_preserve_flag=True), "kimi-k3.1-pro", case)
        for cname, case in off_missed.items()
    }
    for cname, row in res_ok.items():
        assert row["history_visibility_verified"] is True, cname
        assert row["history_tokens_removed_in_high"] == row["history_tokens_added_in_off"]
        assert row["history_tokens_removed_in_high"] > 0

    summary_ok = dec.summarize_history_mode_isolation(res_ok)
    assert summary_ok["all_cases_visibility_verified"] is True
    assert summary_ok["unverified_cases"] == []
    assert summary_ok["arms"]["high_history_visible"]["passed"] == 3
    assert summary_ok["arms"]["high_history_hidden"]["passed"] == 1
    assert summary_ok["arms"]["off_history_visible"]["passed"] == 1
    assert summary_ok["arms"]["off_history_hidden"]["passed"] == 0
    assert summary_ok["factorial_deltas"] == {
        "mode_effect_with_visible_history": 2,
        "mode_effect_with_hidden_history": 1,
        "history_effect_in_high": 2,
        "history_effect_in_off": 1,
    }
    # Non-JSON failure on jobs3/missing preserves stage1_diagnostics.
    assert res_ok["jobs3/missing"]["arms"]["off_history_hidden"]["stage1_diagnostics"]["raw_text"] == "not json"

    # 2. Legacy server ignoring preserve_history_thinking -> cleanly flagged as unverified!
    res_legacy = {
        cname: dec.run_history_mode_isolation(make_post(honor_preserve_flag=False), "kimi-k3.1-pro", case)
        for cname, case in off_missed.items()
    }
    summary_legacy = dec.summarize_history_mode_isolation(res_legacy)
    assert summary_legacy["all_cases_visibility_verified"] is False
    assert summary_legacy["unverified_cases"] == list(off_missed)


def test_workflow_common_pass_cost_and_cli_schema_flags(tmp_path):
    cases = vth.job_cases(3)
    selected = {k: cases[k] for k in ("finished 73", "missing")}

    def post(req):
        schema_props = req["response_format"]["json_schema"]["schema"]["properties"]
        assert "e" in schema_props
        last_tool = next(m["content"] for m in reversed(req["messages"]) if m["role"] == "tool")
        if last_tool == "missing":
            body = {"e": "delta missing->backup", "status": "action_required", "answer": None,
                    "calls": [{"name": "inspect_job", "arguments": {"job": "backup"}}]}
            return _result(json.dumps(body), count=22)
        body = {"e": "final=73", "status": "completed", "answer": "73", "calls": []}
        return _result(json.dumps(body), count=16)

    raw = {
        "finished 73": {"passed": True, "turns": [{"passed": True, "generated": 20, "wall": 2.0}]},
        "missing": {"passed": False, "turns": [{"passed": False, "generated": 50, "wall": 5.0}]},
    }
    results = {
        name: dec.replay_workflow_abc(
            post,
            "kimi-k3.1-pro",
            case,
            arms=(dec.EPHEMERAL_PLAN_ARM,),
            stage1_effort="off",
            stage1_schema="short_evidence",
        )
        for name, case in selected.items()
    }
    summary = dec.summarize_workflows(selected, results, raw, arms=(dec.EPHEMERAL_PLAN_ARM,))
    ep = summary[dec.EPHEMERAL_PLAN_ARM]
    assert ep["passed"] == 2
    assert ep["raw_total_completion_tokens"] == 70
    assert ep["total_completion_tokens"] == 16 + 22 + 16
    assert ep["total_token_ratio_vs_raw"] == round(54 / 70, 4)
    # Only "finished 73" passed in BOTH raw and arm -> common_passed_vs_raw isolates that 1 task!
    assert ep["common_passed_vs_raw"]["count"] == 1
    assert ep["common_passed_vs_raw"]["cases"] == ["finished 73"]
    assert ep["common_passed_vs_raw"]["arm_completion_tokens"] == 16
    assert ep["common_passed_vs_raw"]["raw_completion_tokens"] == 20
    assert ep["common_passed_vs_raw"]["token_ratio_vs_raw"] == 0.8
    assert results["missing"]["arms"][dec.EPHEMERAL_PLAN_ARM]["turns"][0]["decision_evidence"] == "delta missing->backup"

    # Cross-run common-pass aggregation across raw + two candidate runs.
    cross = dec.summarize_common_passed_runs({
        "raw": raw,
        "high": {
            "finished 73": {"passed": True, "total_completion_tokens": 160, "total_wall_s": 12.0},
            "missing": {"passed": True, "total_completion_tokens": 240, "total_wall_s": 18.0},
        },
        "off_short_evidence": {name: r["arms"][dec.EPHEMERAL_PLAN_ARM] for name, r in results.items()},
    })
    assert cross["common_count"] == 1
    assert cross["common_cases"] == ["finished 73"]
    assert cross["runs"]["raw"]["common_completion_tokens"] == 20
    assert cross["runs"]["high"]["common_completion_tokens"] == 160
    assert cross["runs"]["off_short_evidence"]["common_completion_tokens"] == 16

    # CLI build-stage1 passes --stage1-schema, --history-thinking, and --constrained-json cleanly.
    out = tmp_path / "stage1_short.json"
    rc = dec.main([
        "build-stage1",
        "--model", "kimi-k3.1-pro",
        "--stage1-effort", "off",
        "--stage1-schema", "short_evidence",
        "--history-thinking", "preserve",
        "--constrained-json",
        "--out", str(out),
    ])
    assert rc == 0
    items = json.loads(out.read_text(encoding="utf-8"))
    req0 = items[0]["request"]
    assert req0["chat_template_kwargs"] == {
        "enable_thinking": False,
        "preserve_history_thinking": True,
        "constrained_json": True,
    }
    assert "e" in req0["response_format"]["json_schema"]["schema"]["properties"]
    with pytest.raises(ValueError, match="constrained_json"):
        dec.build_stage1_decision_request(
            asp.build_scenario_matrix()[0].request,
            use_response_format=False,
            constrained_json=True,
        )
