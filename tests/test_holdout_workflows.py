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


def _collect_all_prior_case_names() -> set[str]:
    names: set[str] = set()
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
        hw.build_holdout_realistic_cases,
    ):
        names.update(getter())
    return names


def _feed_constraint_bytes(constraint, payload: bytes) -> bool:
    """Walk an XTMLJsonConstraint byte-by-byte on a _ByteTok vocabulary and check closing acceptance."""
    vocab_len = max(sj.CLOSE, sj.OPEN, sj.SEP, sj.END, sj.EOS) + 1
    for b in payload:
        if not constraint.accepts(b, vocab_len):
            return False
        kind, spec = constraint.allowed_spec(vocab_len)
        if kind == "allow":
            assert b in spec
        else:
            assert b not in spec
        constraint.advance(b, vocab_len)
    return constraint.machine.is_accepting(constraint.json_states) and constraint.accepts(sj.CLOSE, vocab_len)


def test_dep_discrimination_suite_is_disjoint_schema_valid_and_renders_cleanly():
    dep = hw.build_dep_discrimination_cases()
    assert len(dep) == 6
    assert set(dep).isdisjoint(_collect_all_prior_case_names())

    cat_counts: dict[str, int] = {}
    for c in dep.values():
        cat_counts[c.category] = cat_counts.get(c.category, 0) + 1
    assert cat_counts == {"dep_sequential": 2, "dep_mixed": 2, "dep_control": 2}

    tok = _ByteTok()
    for name, case in dep.items():
        tool_schemas = {t["function"]["name"]: t["function"]["parameters"] for t in case.tools}
        for batch in [*case.past, *case.required]:
            for tool_name, args_dict, result_text in batch:
                assert tool_name in tool_schemas, f"{name}: unknown tool {tool_name}"
                err = dec._validate_tool_arguments(args_dict, tool_schemas[tool_name])
                assert err is None, f"{name}: invalid fixture args for {tool_name}: {err}"
                assert isinstance(result_text, str) and result_text

        raw_req = hw.build_typed_request("kimi-k3.1-pro-v2", case)
        for sem in dec.BATCH_SEMANTICS:
            s1_req = dec.build_stage1_decision_request(
                raw_req,
                stage1_effort="off",
                stage1_schema="short_evidence",
                batch_semantics=sem,
                constrained_json=True,
                ephemeral_tail=True,
            )
            p_s1 = kimi_chat.Prompt(tok, s1_req)
            assert p_s1.ids and p_s1.thinking is False
            assert p_s1.ephemeral_mark is not None
            assert 0 < p_s1.ephemeral_mark < len(p_s1.ids) - 1
            assert sj.build_json_constraint(tok, s1_req, p_s1) is not None


def test_batch_semantics_prompts_schemas_and_constrained_decoding():
    # Default mode must keep existing prompts and schemas byte-for-byte identical.
    s_def, p_def, ev_def, defer_def = dec._stage1_schema_spec("short_evidence", batch_semantics="default")
    assert p_def == dec.STAGE1_SHORT_EVIDENCE_PROMPT
    assert s_def == dec.SHORT_EVIDENCE_DECISION_SCHEMA
    assert ev_def == "e" and defer_def is None
    assert dec._stage1_schema_spec("standard", batch_semantics="default")[1] == dec.STAGE1_DECISION_PROMPT

    # Immediate mode adds zero schema fields and contains zero fixture-specific names.
    s_imm, p_imm, ev_imm, defer_imm = dec._stage1_schema_spec("short_evidence", batch_semantics="immediate")
    assert s_imm == dec.SHORT_EVIDENCE_DECISION_SCHEMA
    assert ev_imm == "e" and defer_imm is None
    assert p_imm != p_def
    assert "immediate next executable batch" in p_imm
    for forbidden in ("patch_code", "sync_fixture", "revoke_session", "promote_release", "run_tests"):
        assert forbidden not in p_imm

    # Staged-plan mode adds required 'then' (anyOf: [1..48 char string, null]).
    s_stg, p_stg, ev_stg, defer_stg = dec._stage1_schema_spec("short_evidence", batch_semantics="staged_plan")
    assert ev_stg == "e" and defer_stg == "then"
    assert "then" in s_stg["required"] and "then" in s_stg["properties"]
    assert "then" not in dec.SHORT_EVIDENCE_DECISION_SCHEMA["required"]
    for forbidden in ("patch_code", "sync_fixture", "revoke_session", "promote_release", "run_tests"):
        assert forbidden not in p_stg

    with pytest.raises(ValueError, match="unsupported batch_semantics"):
        dec._stage1_schema_spec("short_evidence", batch_semantics="bogus")

    # Verify structured_json token-level constraint accepts valid 'then' values and blocks violations.
    tok = _ByteTok()
    dep = hw.build_dep_discrimination_cases()
    case = dep["dep_seq_revoke_then_verify"]
    req = dec.build_stage1_decision_request(
        hw.build_typed_request("kimi-k3.1-pro-v2", case),
        stage1_effort="off",
        stage1_schema="short_evidence",
        batch_semantics="staged_plan",
        constrained_json=True,
    )
    prompt = kimi_chat.Prompt(tok, req)

    valid_deferred = json.dumps({
        "e": "revoke sess-9 first",
        "status": "action_required",
        "answer": None,
        "calls": [{"name": "revoke_session", "arguments": {"session_id": "sess-9", "reason": "rotation"}}],
        "then": "session_status sess-9",
    }).encode("utf-8")
    valid_null = json.dumps({
        "e": "active_count=0",
        "status": "completed",
        "answer": "0",
        "calls": [],
        "then": None,
    }).encode("utf-8")
    invalid_empty_then = json.dumps({
        "e": "revoke sess-9 first",
        "status": "action_required",
        "answer": None,
        "calls": [{"name": "revoke_session", "arguments": {"session_id": "sess-9", "reason": "rotation"}}],
        "then": "",
    }).encode("utf-8")
    invalid_long_then = json.dumps({
        "e": "revoke sess-9 first",
        "status": "action_required",
        "answer": None,
        "calls": [{"name": "revoke_session", "arguments": {"session_id": "sess-9", "reason": "rotation"}}],
        "then": "x" * (dec._DEFERRED_PLAN_MAX_CHARS + 1),
    }).encode("utf-8")

    assert _feed_constraint_bytes(sj.build_json_constraint(tok, req, prompt), valid_deferred) is True
    assert _feed_constraint_bytes(sj.build_json_constraint(tok, req, prompt), valid_null) is True
    assert _feed_constraint_bytes(sj.build_json_constraint(tok, req, prompt), invalid_empty_then) is False
    assert _feed_constraint_bytes(sj.build_json_constraint(tok, req, prompt), invalid_long_then) is False

    # Validate strict validator behavior on staged_plan decisions.
    ok_d = dec.validate_structured_decision(
        valid_deferred.decode("utf-8"),
        finish_reason="stop",
        tools=case.tools,
        stage1_schema="short_evidence",
        batch_semantics="staged_plan",
    )
    assert ok_d.ok is True
    assert ok_d.deferred_plan == "session_status sess-9"
    assert "then" not in json.loads(ok_d.canonical_json)

    ok_done = dec.validate_structured_decision(
        valid_null.decode("utf-8"),
        finish_reason="stop",
        tools=case.tools,
        stage1_schema="short_evidence",
        batch_semantics="staged_plan",
    )
    assert ok_done.ok is True and ok_done.deferred_plan is None

    for bad_obj in (
        {"e": "x", "status": "action_required", "answer": None, "calls": [{"name": "revoke_session", "arguments": {"session_id": "sess-9", "reason": "rotation"}}]},  # missing then
        {"e": "x", "status": "action_required", "answer": None, "calls": [{"name": "revoke_session", "arguments": {"session_id": "sess-9", "reason": "rotation"}}], "then": "   "},
        {"e": "x", "status": "action_required", "answer": None, "calls": [{"name": "revoke_session", "arguments": {"session_id": "sess-9", "reason": "rotation"}}], "then": "z" * 49},
        {"e": "x", "status": "completed", "answer": "0", "calls": [], "then": "extra step"},
    ):
        bad = dec.validate_structured_decision(
            json.dumps(bad_obj),
            finish_reason="stop",
            tools=case.tools,
            stage1_schema="short_evidence",
            batch_semantics="staged_plan",
        )
        assert bad.ok is False and bad.error_kind == "invalid_decision_schema"


def test_dep_discrimination_mixed_replay_and_cli_smoke(tmp_path):
    dep = hw.build_dep_discrimination_cases()
    case = dep["dep_mixed_parallel_checks_then_deploy"]

    # Over-batching Turn 1 with the dependent promote_release call MUST fail step 0 grading!
    overbatched = dec.validate_structured_decision(
        json.dumps({
            "e": "checks + promote",
            "status": "action_required",
            "answer": None,
            "calls": [
                {"name": "check_cert", "arguments": {"domain": "api.local"}},
                {"name": "check_dns", "arguments": {"domain": "api.local"}},
                {"name": "promote_release", "arguments": {"service": "edge", "tag": "v4.2", "dry_run": False}},
            ],
        }),
        finish_reason="stop",
        tools=case.tools,
        stage1_schema="short_evidence",
        batch_semantics="default",
    )
    assert overbatched.ok is True
    assert dec._decision_passes_step(overbatched, case, case.required[0]) is False

    seen_reqs: list[dict] = []

    def fake_post(req):
        seen_reqs.append(req)
        tool_obs = [m["content"] for m in req["messages"] if m["role"] == "tool"]
        if any("promoted release_id=914" in o for o in tool_obs):
            body = {"e": "release_id=914", "status": "completed", "answer": "914", "calls": [], "then": None}
        elif any("valid_days=64" in o for o in tool_obs) and any("ttl=30" in o for o in tool_obs):
            body = {
                "e": "cert+dns ok -> promote",
                "status": "action_required",
                "answer": None,
                "calls": [{"name": "promote_release", "arguments": {"service": "edge", "tag": "v4.2", "dry_run": False}}],
                "then": None,
            }
        else:
            body = {
                "e": "run cert+dns first",
                "status": "action_required",
                "answer": None,
                "calls": [
                    {"name": "check_cert", "arguments": {"domain": "api.local"}},
                    {"name": "check_dns", "arguments": {"domain": "api.local"}},
                ],
                "then": "promote_release edge v4.2",
            }
        return {
            "choices": [{"message": {"role": "assistant", "content": json.dumps(body), "tool_calls": []}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 400, "prompt_tokens_details": {"cached_tokens": 300 if len(seen_reqs) > 1 else 0}, "completion_tokens": 28},
        }

    out = dec.replay_workflow_abc(
        fake_post,
        "kimi-k3.1-pro-v2",
        case,
        arms=(dec.EPHEMERAL_PLAN_ARM,),
        stage1_effort="off",
        stage1_schema="short_evidence",
        batch_semantics="staged_plan",
        constrained_json=True,
        ephemeral_tail=True,
    )
    ep = out["arms"][dec.EPHEMERAL_PLAN_ARM]
    assert ep["passed"] is True
    assert len(ep["turns"]) == 3
    assert ep["turns"][0]["decision_deferred_plan"] == "promote_release edge v4.2"
    assert ep["turns"][1]["decision_deferred_plan"] is None
    assert ep["turns"][2]["decision_answer"] == "914"
    assert all(r["chat_template_kwargs"].get("ephemeral_tail") is True for r in seen_reqs)
    assert all(r["chat_template_kwargs"].get("constrained_json") is True for r in seen_reqs)
    assert all("then" in r["response_format"]["json_schema"]["schema"]["required"] for r in seen_reqs)

    # CLI smoke: inspect-holdout and build-stage1 with new flags.
    inspect_out = tmp_path / "dep_summary.json"
    assert dec.main(["inspect-holdout", "--suite", "dep_discrimination", "--out", str(inspect_out)]) == 0
    doc = json.loads(inspect_out.read_text(encoding="utf-8"))
    assert doc["count"] == 6
    assert sum(1 for row in doc["cases"] if row["has_parallel_step"]) == 3

    stage1_out = tmp_path / "stage1_staged.json"
    assert dec.main([
        "build-stage1",
        "--stage1-schema", "short_evidence",
        "--batch-semantics", "staged_plan",
        "--ephemeral-tail",
        "--constrained-json",
        "--out", str(stage1_out),
    ]) == 0
    items = json.loads(stage1_out.read_text(encoding="utf-8"))
    assert len(items) == 15
    assert all(it["request"]["chat_template_kwargs"].get("ephemeral_tail") is True for it in items)
    assert all("then" in it["request"]["response_format"]["json_schema"]["schema"]["required"] for it in items)
