"""Offline tests for the real-session first-repetition precursor analyzer."""
from __future__ import annotations

import json
from pathlib import Path

from scripts import session_loop_precursor as slp


def _write_claude_code_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def test_detects_first_tool_repetition_and_precursor_error_signals(tmp_path: Path):
    # Claude Code JSONL with streamed assistant chunks merged by message.id:
    # Turn 1: read_file(a.py) -> ok
    # Turn 2: run_test(suite=1) -> ERROR
    # Turn 3: read_file(b.py) -> ok
    # Turn 4: run_test(suite=1) -> FIRST REPEATED TOOL CALL (after prior error!)
    log_path = tmp_path / "tool_repeat.jsonl"
    rows = [
        {"type": "user", "message": {"role": "user", "content": "Fix the failing unit test."}},
        {"type": "assistant", "message": {"id": "m1", "role": "assistant", "content": [{"type": "thinking", "thinking": "Inspect a.py first."}]}},
        {"type": "assistant", "message": {"id": "m1", "role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "a.py"}}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "def f(): return 1", "is_error": False}]}},
        {"type": "assistant", "message": {"id": "m2", "role": "assistant", "content": [{"type": "thinking", "thinking": "Run tests now."}, {"type": "tool_use", "id": "t2", "name": "run_test", "input": {"suite": 1}}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t2", "content": "AssertionError: 1 != 2", "is_error": True}]}},
        {"type": "assistant", "message": {"id": "m3", "role": "assistant", "content": [{"type": "thinking", "thinking": "Check b.py."}, {"type": "tool_use", "id": "t3", "name": "read_file", "input": {"path": "b.py"}}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t3", "content": "def g(): return 2", "is_error": False}]}},
        {"type": "assistant", "message": {"id": "m4", "role": "assistant", "content": [{"type": "thinking", "thinking": "Re-run suite 1."}, {"type": "tool_use", "id": "t4", "name": "run_test", "input": {"suite": 1}}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t4", "content": "AssertionError: 1 != 2", "is_error": True}]}},
    ]
    _write_claude_code_jsonl(log_path, rows)

    report = slp.analyze_session_file(log_path, window=5, include_excerpts=False)
    tr = report["first_tool_repetition"]
    assert tr["found"] is True
    assert tr["tool_name"] == "run_test"
    assert tr["previous_result_was_error"] is True
    assert tr["precursor"]["prior_error_count"] == 1
    assert tr["turns_since_previous_same_call"] > 0
    assert report["first_stream_cycle"]["found"] is False
    # Redacted by default: raw user/code text must not leak into report JSON!
    dumped = json.dumps(report, ensure_ascii=False, allow_nan=False)
    assert "def f(): return 1" not in dumped
    assert "Fix the failing unit test." not in dumped


def test_detects_thinking_cycle_without_prior_tool_repetition_like_254k_381k(tmp_path: Path):
    # Simulates the 254K / 381K Kimi thinking-loop failure mode:
    # Distinct non-repeating tool calls, followed by a thinking stream that degrades
    # with hesitation fillers and locks into a 16-char repeated cycle!
    precursor_text = (
        "Let me review the architecture carefully. Hmm, wait, let me check the interface again. "
        "Actually wait, hmm, let me verify the return type. Wait, hmm, actually let me check again. "
    )
    cycle_unit = "Check the state."  # 16 chars
    thinking_stream = precursor_text + (cycle_unit * 40)

    chat_doc = {
        "messages": [
            {"role": "user", "content": "Audit the module."},
            {"role": "assistant", "reasoning_content": "Read file 1.", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"mod1.py"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "x = 1"},
            {"role": "assistant", "reasoning_content": "Read file 2.", "content": None, "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"mod2.py"}'}}]},
            {"role": "tool", "tool_call_id": "c2", "content": "y = 2"},
            {"role": "assistant", "reasoning_content": thinking_stream, "content": ""},
        ]
    }
    p = tmp_path / "thinking_loop.json"
    p.write_text(json.dumps(chat_doc), encoding="utf-8")

    report = slp.analyze_session_file(p, window=5, include_excerpts=False)
    assert report["first_tool_repetition"]["found"] is False
    sc = report["first_stream_cycle"]
    assert sc["found"] is True
    assert sc["channel"] == "thinking"
    assert sc["prior_tool_calls_repeated"] is False
    assert sc["unit_len"] == len(cycle_unit)
    assert sc["repeat_count"] >= 35
    # Cycle start should match len(precursor_text) within small boundary tolerance.
    assert abs(sc["cycle_start_char"] - len(precursor_text)) <= len(cycle_unit)
    assert sc["precursor"]["filler_count"] >= 6
    assert sc["precursor"]["filler_density"] > 0.0
    assert 0.0 < sc["precursor"]["unique_token_ratio"] < 1.0
    assert "unit_excerpt" not in sc

    # When include_excerpts=True, excerpt is explicitly attached.
    verbose = slp.analyze_session_file(p, window=5, include_excerpts=True)
    assert verbose["first_stream_cycle"]["unit_excerpt"] == cycle_unit


def test_detects_long_200_char_cycle_and_ignores_healthy_session(tmp_path: Path):
    long_unit = (
        "We need to verify that the configuration parser preserves backward compatibility "
        "across all deployment environments while ensuring strict schema validation on reload. "
    )
    assert len(long_unit) > 150
    bad_doc = {
        "messages": [
            {"role": "user", "content": "Review config."},
            {"role": "assistant", "reasoning_content": "Initial analysis done. " + long_unit * 8, "content": ""},
        ]
    }
    good_doc = {
        "messages": [
            {"role": "user", "content": "Review config."},
            {"role": "assistant", "reasoning_content": "Checked config schema, defaults, and migration rules; all invariants hold.", "content": "Looks good."},
        ]
    }
    bad_p = tmp_path / "long_cycle.json"
    good_p = tmp_path / "healthy.json"
    bad_p.write_text(json.dumps(bad_doc), encoding="utf-8")
    good_p.write_text(json.dumps(good_doc), encoding="utf-8")

    bad_rep = slp.analyze_session_file(bad_p)
    good_rep = slp.analyze_session_file(good_p)
    assert bad_rep["first_stream_cycle"]["found"] is True
    assert bad_rep["first_stream_cycle"]["unit_len"] == len(long_unit)
    assert bad_rep["first_stream_cycle"]["repeat_count"] >= 8
    assert good_rep["first_stream_cycle"]["found"] is False
    assert good_rep["first_tool_repetition"]["found"] is False

    # Cohort comparison separates failed vs healthy cleanly.
    cmp = slp.compare_cohorts([bad_rep], [good_rep])
    assert cmp["failed_count"] == 1 and cmp["healthy_count"] == 1
    assert cmp["failed"]["stream_cycle_rate"] == 1.0
    assert cmp["healthy"]["stream_cycle_rate"] == 0.0
    assert cmp["failed"]["stream_cycle_without_prior_tool_repeat_rate"] == 1.0

    # CLI smoke check on both `analyze` and `compare`.
    out_cmp = tmp_path / "cohort.json"
    assert slp.main(["compare", "--failed", str(bad_p), "--healthy", str(good_p), "--out", str(out_cmp)]) == 0
    parsed = json.loads(out_cmp.read_text(encoding="utf-8"))
    assert parsed["failed"]["stream_cycle_rate"] == 1.0


def test_edge_cases_markdown_dividers_parallel_distinct_calls_and_claude_usage(tmp_path: Path):
    # Markdown dividers (---- / ====) and distinct parallel calls must NOT false-trigger,
    # while Claude Code cache_read + input_tokens usage sums cleanly.
    p = tmp_path / "edge.jsonl"
    rows = [
        {"type": "user", "message": {"role": "user", "content": "Check two files."}},
        {
            "type": "assistant",
            "message": {
                "id": "a1",
                "role": "assistant",
                "usage": {"input_tokens": 50, "cache_read_input_tokens": 254000, "cache_creation_input_tokens": 0},
                "content": [
                    {"type": "thinking", "thinking": "Section\n" + ("=" * 200) + "\n" + ("-" * 200) + "\nRead both."},
                    {"type": "tool_use", "id": "u1", "name": "read_file", "input": {"path": "x.py"}},
                    {"type": "tool_use", "id": "u2", "name": "read_file", "input": {"path": "y.py"}},
                ],
            },
        },
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "u1", "content": [{"type": "text", "text": "ok x"}]},
                    {"type": "tool_result", "tool_use_id": "u2", "content": [{"type": "text", "text": "ok y"}]},
                ],
            },
        },
        {
            "type": "assistant",
            "message": {
                "id": "a2",
                "role": "assistant",
                "usage": {"input_tokens": 100, "cache_read_input_tokens": 254500, "cache_creation_input_tokens": 0},
                "content": [
                    {"type": "thinking", "thinking": "Hmm, wait, " + ("Hmm — " * 30)},
                ],
            },
        },
    ]
    _write_claude_code_jsonl(p, rows)
    rep = slp.analyze_session_file(p)
    assert rep["first_tool_repetition"]["found"] is False
    sc = rep["first_stream_cycle"]
    assert sc["found"] is True
    assert sc["turn_index"] == 3  # skipped turn 1's markdown dividers cleanly!
    assert sc["prior_tool_calls_repeated"] is False
    assert sc["precursor"]["prompt_tokens_at_onset"] == 254600
    assert sc["precursor"]["recent_turns"][1]["prompt_tokens"] == 254050


def test_long_cycle_with_common_four_grams_and_nested_cycle():
    import random
    gen = random.Random(99)
    for unit in ("".join(gen.choice("ab") for _ in range(512)), "Z" + "abcd"*20 + "tail"):
        hit = slp.find_earliest_stream_cycle("intro:" + unit*6)
        assert hit and (hit["cycle_start_char"], hit["unit_len"], hit["repeat_count"]) == (6, len(unit), 6)
    assert slp.find_earliest_stream_cycle("=" * 65536) is None


def test_task_boundaries_prevent_cross_request_attribution():
    def call(cid):
        return {"role":"assistant", "tool_calls":[{"id":cid, "function":{"name":"read", "arguments":"{}"}}]}
    def result(cid, value):
        return {"role":"tool", "tool_call_id":cid, "content":value}
    first = [{"role":"user","content":"a"}, call("x"), result("x","first")]
    next_job = [{"role":"user","content":"b"}, call("y"), result("y","second"),
                {"role":"assistant","reasoning_content":"repeated thought. " * 15}]
    rep = slp.analyze_turns(slp._parse_chat_messages(first + next_job))
    assert not rep["first_tool_repetition"]["found"]
    assert not rep["first_stream_cycle"]["prior_tool_calls_repeated"]
    rep = slp.analyze_turns(slp._parse_chat_messages(first + [call("z"),result("z","first")] +
                                                     next_job + [call("x"),result("x","error: later")]))
    assert rep["first_tool_repetition"]["same_result_as_previous"]
    assert not rep["first_tool_repetition"]["previous_result_was_error"]
    assert not rep["first_stream_cycle"]["prior_tool_calls_repeated"]


def test_later_stream_part_updates_usage_without_losing_cache_counts():
    turns = slp._parse_claude_code_rows([
        {"type":"assistant","message":{"id":"a", "usage":{"cache_read_input_tokens":90}, "content":[]}},
        {"type":"assistant","message":{"id":"a", "usage":{"input_tokens":10},
                                      "content":[{"type":"thinking","thinking":"check again "*20}]}},
    ])
    report = slp.analyze_turns(turns)
    assert report["first_stream_cycle"]["precursor"]["prompt_tokens_at_onset"] == 100
