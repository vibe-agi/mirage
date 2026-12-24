"""Offline tests for the 12 realistic holdout workflows, typed-tool grading, and warm-cache metrics."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

KIMI_DIR = str(Path(__file__).resolve().parents[1] / "runtime" / "experiments" / "kimi_k31")
if KIMI_DIR not in sys.path:
    sys.path.insert(0, KIMI_DIR)

import chat as kimi_chat  # noqa: E402
import structured_json as sj  # noqa: E402

from scripts import agent_state_protocols as asp  # noqa: E402
from scripts import decision_execution_compare as dec  # noqa: E402
from scripts import holdout_workflows as hw  # noqa: E402
from scripts import verify_tool_history as vth  # noqa: E402


class _ByteTok:
    pieces = tuple(bytes([i]) for i in range(256))

    def encode(self, s: str) -> list[int]:
        return list(s.encode("utf-8"))


def test_holdout_suite_is_disjoint_schema_valid_and_renders_cleanly_in_kimi_chat():
    holdout = hw.build_holdout_realistic_cases()
    assert len(holdout) == 12
    assert set(hw.build_holdout_longctx_cases()) == {
        "holdout_longctx_8k_stale_override",
        "holdout_longctx_10k_parallel_audit",
        "holdout_longctx_8k_already_satisfied",
    }

    # Strictly disjoint from ALL 37 development workflow case names!
    dev_names: set[str] = set()
    for getter in (
        asp.build_unseen_workflow_cases,
        lambda: vth.job_cases(1),
        lambda: vth.job_cases(3),
        lambda: vth.job_cases(8),
        vth.order_cases,
        vth.transfer_cases,
        vth.freshness_cases,
        asp.build_parallel_history_cases,
        dec.build_reasoning_continuity_cases,
        dec.build_extended_unseen_cases,
    ):
        dev_names.update(getter())
    assert set(holdout).isdisjoint(dev_names)

    # Covers all 5 target holdout categories.
    cats = {c.category for c in holdout.values()}
    assert cats == {"multiarg_typed", "long_cycle", "multi_bug_loop", "long_context", "boundary_stop"}

    tok = _ByteTok()
    for name, case in holdout.items():
        tool_schemas = {t["function"]["name"]: t["function"]["parameters"] for t in case.tools}
        # Every fixture call in past and required must strictly satisfy its declared JSON Schema.
        for batch in [*case.past, *case.required]:
            for tool_name, args_dict, result_text in batch:
                assert tool_name in tool_schemas, f"{name}: unknown tool {tool_name}"
                err = dec._validate_tool_arguments(args_dict, tool_schemas[tool_name])
                assert err is None, f"{name}: invalid fixture args for {tool_name}: {err}"
                assert isinstance(result_text, str) and result_text

        # Renders cleanly in Kimi chat.Prompt across raw, off+short_evidence+constrained, and high.
        raw_req = hw.build_typed_request("kimi-k3.1-pro-v2", case)
        p_raw = kimi_chat.Prompt(tok, raw_req)
        assert p_raw.ids and p_raw.thinking is True

        s1_req = dec.build_stage1_decision_request(
            raw_req,
            stage1_effort="off",
            stage1_schema="short_evidence",
            constrained_json=True,
        )
        p_s1 = kimi_chat.Prompt(tok, s1_req)
        assert p_s1.ids and p_s1.thinking is False
        assert sj.build_json_constraint(tok, s1_req, p_s1) is not None

        # Long-context cases must genuinely span > 20 KiB of conversation text (~6K-10K BPE tokens).
        if case.category == "long_context":
            raw_bytes = len(json.dumps(raw_req["messages"], ensure_ascii=False).encode("utf-8"))
            assert raw_bytes >= 20000, f"{name} too short: {raw_bytes} bytes"


def test_typed_tool_grading_enforces_strict_types_and_multiarg_equality():
    cases = hw.build_holdout_realistic_cases()
    fb = cases["holdout_multiarg_typed_fallback"]
    step1 = fb.required[1]  # probe_endpoint(host="billing-prod", port=9443, tls=True)

    # Exact integer + bool types pass.
    ok_dec = dec.validate_structured_decision(
        json.dumps({
            "e": "blocked->probe 9443",
            "status": "action_required",
            "answer": None,
            "calls": [{"name": "probe_endpoint", "arguments": {"host": "billing-prod", "port": 9443, "tls": True}}],
        }),
        finish_reason="stop",
        tools=fb.tools,
        stage1_schema="short_evidence",
    )
    assert ok_dec.ok is True
    assert dec._decision_passes_step(ok_dec, fb, step1) is True

    # String "9443" or string "true" or int 1 for bool MUST fail strict schema validation!
    for bad_args in (
        {"host": "billing-prod", "port": "9443", "tls": True},
        {"host": "billing-prod", "port": 9443, "tls": "true"},
        {"host": "billing-prod", "port": 9443, "tls": 1},
        {"host": "billing-prod", "port": True, "tls": True},
    ):
        bad = dec.validate_structured_decision(
            json.dumps({
                "e": "probe",
                "status": "action_required",
                "answer": None,
                "calls": [{"name": "probe_endpoint", "arguments": bad_args}],
            }),
            finish_reason="stop",
            tools=fb.tools,
            stage1_schema="short_evidence",
        )
        assert bad.ok is False and bad.error_kind == "invalid_tool_call"

    # Strict typed key distinguishes int 1 vs bool True vs str "1".
    assert hw.canonical_typed_call_key("f", {"x": 1}) != hw.canonical_typed_call_key("f", {"x": True})
    assert hw.canonical_typed_call_key("f", {"x": 1}) != hw.canonical_typed_call_key("f", {"x": "1"})


def test_warm_cache_replay_and_summary_metrics_on_typed_holdout_cases(tmp_path):
    cases = hw.build_holdout_realistic_cases()
    selected = {
        "holdout_multiarg_typed_fallback": cases["holdout_multiarg_typed_fallback"],
        "holdout_multiarg_parallel_query": cases["holdout_multiarg_parallel_query"],
        "holdout_conflicting_latest_invalidates_old": cases["holdout_conflicting_latest_invalidates_old"],
    }

    # Simulate warm prefix caching where Turn 1 is cold (cached=100) and Turn 2+ hits ~85% of prompt_tokens.
    seen_prefix_by_goal: dict[str, int] = {}

    def fake_post(req):
        goal = req["messages"][1]["content"]
        pt = len(json.dumps(req["messages"], ensure_ascii=False)) // 4
        prev_pt = seen_prefix_by_goal.get(goal, 0)
        cached = min(prev_pt, int(pt * 0.85)) if prev_pt else 100
        seen_prefix_by_goal[goal] = pt

        is_stage1 = req.get("tool_choice") == "none"
        tool_obs = [m["content"] for m in req["messages"] if m["role"] == "tool"]

        if "Verify the production billing deployment" in goal:
            if any("checksum=7814" in o for o in tool_obs):
                body = {"e": "checksum=7814", "status": "completed", "answer": "7814", "calls": []}
                raw_msg = {"role": "assistant", "content": "7814", "tool_calls": []}
                raw_fin = "stop"
            elif any("fallback_port=9443" in o for o in tool_obs):
                body = {"e": "blocked->probe 9443", "status": "action_required", "answer": None,
                        "calls": [{"name": "probe_endpoint", "arguments": {"host": "billing-prod", "port": 9443, "tls": True}}]}
                raw_msg = {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "raw_p1", "type": "function", "function": {"name": "probe_endpoint", "arguments": '{"host":"billing-prod","port":9443,"tls":true}'}}
                ]}
                raw_fin = "tool_calls"
            else:
                body = {"e": "check prod billing", "status": "action_required", "answer": None,
                        "calls": [{"name": "deploy_check", "arguments": {"service": "billing", "env": "prod", "strict": True}}]}
                raw_msg = {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "raw_d1", "type": "function", "function": {"name": "deploy_check", "arguments": '{"service":"billing","env":"prod","strict":true}'}}
                ]}
                raw_fin = "tool_calls"
        elif "Measure combined p99 latency" in goal:
            if any("p99_ms=64" in o for o in tool_obs) and any("p99_ms=83" in o for o in tool_obs):
                body = {"e": "64+83=147", "status": "completed", "answer": "147", "calls": []}
                raw_msg = {"role": "assistant", "content": "147", "tool_calls": []}
                raw_fin = "stop"
            else:
                body = {"e": "query eu+ap parallel", "status": "action_required", "answer": None, "calls": [
                    {"name": "query_metrics", "arguments": {"region": "eu-west", "window_min": 15, "include_p99": True}},
                    {"name": "query_metrics", "arguments": {"region": "ap-south", "window_min": 15, "include_p99": True}},
                ]}
                # Raw fails by repeating stale us-east instead of parallel eu+ap!
                raw_msg = {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "raw_m1", "type": "function", "function": {"name": "query_metrics", "arguments": '{"region":"us-east","window_min":5,"include_p99":false}'}}
                ]}
                raw_fin = "tool_calls"
        else:
            body = {"e": "synced limit=150", "status": "completed", "answer": "150", "calls": []}
            raw_msg = {"role": "assistant", "content": "150", "tool_calls": []}
            raw_fin = "stop"

        if is_stage1:
            return {
                "choices": [{"message": {"role": "assistant", "content": json.dumps(body), "tool_calls": []}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": pt, "prompt_tokens_details": {"cached_tokens": cached}, "completion_tokens": 24},
            }
        return {
            "choices": [{"message": raw_msg, "finish_reason": raw_fin}],
            "usage": {"prompt_tokens": pt, "prompt_tokens_details": {"cached_tokens": cached}, "completion_tokens": 30},
        }

    raw = {name: dec.replay_raw_workflow_case(fake_post, "kimi-k3.1-pro-v2", case) for name, case in selected.items()}
    seen_prefix_by_goal.clear()
    res = {
        name: dec.replay_workflow_abc(
            fake_post,
            "kimi-k3.1-pro-v2",
            case,
            arms=(dec.EPHEMERAL_PLAN_ARM,),
            stage1_effort="off",
            stage1_schema="short_evidence",
            constrained_json=True,
        )
        for name, case in selected.items()
    }

    assert raw["holdout_multiarg_typed_fallback"]["passed"] is True
    assert raw["holdout_multiarg_parallel_query"]["passed"] is False
    assert raw["holdout_conflicting_latest_invalidates_old"]["passed"] is True
    assert all(res[n]["arms"][dec.EPHEMERAL_PLAN_ARM]["passed"] is True for n in selected)

    summary = dec.summarize_workflows(selected, res, raw, arms=(dec.EPHEMERAL_PLAN_ARM,))
    ep = summary[dec.EPHEMERAL_PLAN_ARM]
    assert ep["passed"] == 3 and ep["total"] == 3
    assert ep["parallel_complete_rate"] == 1.0
    assert ep["gate"]["accepted"] is True
    assert ep["common_passed_vs_raw"]["count"] == 2
    assert ep["cache"]["total_prompt_tokens"] > 0
    assert ep["cache"]["total_cached_tokens"] > 0
    assert ep["cache"]["turn2plus_turns"] == 3  # 2 extra turns in fallback + 1 in parallel
    assert 0.5 < ep["cache"]["turn2plus_cache_hit_rate"] <= 1.0
    assert ep["raw_cache"]["turn2plus_turns"] == 2
    assert 0.5 < ep["raw_cache"]["turn2plus_cache_hit_rate"] <= 1.0

    # CLI inspect-holdout emits clean JSON summary of all 12 holdout cases.
    out = tmp_path / "holdout_summary.json"
    rc = dec.main(["inspect-holdout", "--suite", "holdout_realistic", "--out", str(out)])
    assert rc == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["count"] == 12
    assert sum(1 for row in doc["cases"] if row["has_parallel_step"]) == 2
    assert max(row["max_tool_params"] for row in doc["cases"]) == 5


@pytest.mark.parametrize("invalid", [None, -1, 101, True])
def test_impossible_cached_token_counts_are_unknown(invalid):
    totals = dec._aggregate_cache_metrics([[
        {"input": 100, "cached": 0}, {"prompt_tokens": 100, "cached_tokens": invalid},
    ]])
    assert totals["total_prompt_tokens"] == 200
    assert totals["total_cached_tokens"] is None
    assert totals["total_uncached_prompt_tokens"] is None
    assert totals["prefix_cache_hit_rate"] is None
    assert totals["turn2plus_cache_hit_rate"] is None


def test_incomplete_turns_do_not_disappear_from_cache_denominators():
    good = {"input": 100, "cached": 80}
    lost = {"error": "timed out"}
    totals = dec._aggregate_cache_metrics([[good, good, lost]])
    assert totals["turn2plus_turns"] == 2
    assert totals["total_prompt_tokens"] is None
    assert totals["turn2plus_prompt_tokens"] is None
    assert totals["prefix_cache_hit_rate"] is None
    assert totals["turn2plus_cache_hit_rate"] is None
    # A separate failed first request should not erase the other workflow's valid follow-up.
    partial = dec._aggregate_cache_metrics([[lost], [good, good]])
    assert partial["prefix_cache_hit_rate"] is None
    assert partial["turn2plus_cache_hit_rate"] == 0.8
