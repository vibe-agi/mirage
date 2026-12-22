"""Claude Code success feedback at the completed tool-batch boundary."""
from __future__ import annotations

import json
import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/mirage_tool_feedback.py"
hook = runpy.run_path(str(SCRIPT))


def step(rows, tools, *, decision="inspect", result="ready", prompt="p"):
    mid = "msg-" + str(len(rows))
    calls = []
    if decision:
        rows.append(dict(type="assistant", message=dict(role="assistant", id=mid, content=[
            dict(type="thinking", thinking=decision, signature=mid)])))
    for i, name in enumerate(tools):
        call = dict(type="tool_use", id=f"{mid}-{i}", name="Read", input={"file_path": name})
        rows.append(dict(type="assistant", message=dict(role="assistant", id=mid, content=[call])))
        calls.append(dict(tool_use_id=call["id"], tool_name="Read", tool_input=call["input"],
                          tool_response=f"{name} {result}"))
    for call in reversed(calls):
        item = dict(type="tool_result", tool_use_id=call["tool_use_id"], content=call["tool_response"])
        rows.append(dict(type="user", promptId=prompt, message=dict(role="user", content=[item])))
    return calls


def feedback(path, rows, calls, **event):
    path.write_text("".join(json.dumps(x) + "\n" for x in rows))
    return hook["failure_context"](dict(hook_event_name="PostToolBatch", tool_calls=calls, prompt_id="p",
                                        transcript_path=str(path), **event))


def delivered(rows, note):
    rows.append(dict(type="attachment", attachment=dict(type="hook_additional_context",
                      hookEvent="PostToolBatch", content=[note], toolUseID="hook-generated-id")))


@pytest.mark.parametrize("plan", [[("a", "b"), ("c",)], [("a",), ("b",), ("c",), ("d",), ("e",), ("f",), ("g",)]])
def test_feedback_on_revisiting_the_same_work_without_new_evidence(tmp_path, plan):
    rows = []
    for tools in (plan * 3)[:-1]:
        calls = step(rows, tools)
        assert not feedback(tmp_path / "log", rows, calls)
    calls = step(rows, plan[-1])
    notice = feedback(tmp_path / "log", rows, calls)
    out = notice["hookSpecificOutput"]
    assert out["hookEventName"] == "PostToolBatch" and out["additionalContext"]
    assert "inspect" not in out["additionalContext"] and "ready" not in out["additionalContext"]
    delivered(rows, out["additionalContext"])
    for tools in (plan * 2)[:-1]:
        calls = step(rows, tools)
        assert not feedback(tmp_path / "log", rows, calls)
    calls = step(rows, plan[-1])
    response = feedback(tmp_path / "log", rows, calls)
    assert response["continue"] is False


def test_batch_callback_can_precede_transcript_flush(tmp_path, monkeypatch):
    rows = []
    for tools in [("c",), ("a", "b")] * 2 + [("c",)]:
        step(rows, tools)
    pending = rows.copy()
    calls = step(rows, ("a", "b"))
    path = tmp_path / "log"

    def flush(_):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr("time.sleep", flush)
    notice = feedback(path, pending, calls)
    assert notice and "additionalContext" in notice["hookSpecificOutput"]


def test_no_stop_after_changed_work_or_incomplete_transcript(tmp_path):
    for change in ("action", "decision", "result", "prompt", "no decision", "missing", "duplicate", "error", "text"):
        rows = []
        plan = [("c",), ("a", "b")]
        for tools in plan * 3:
            calls = step(rows, tools)
        delivered(rows, hook["REVISIT"])
        for tools in [plan[0], plan[1], plan[0]]:
            step(rows, tools)
        calls = step(rows, ("a", "b") if change != "action" else ("a", "d"),
                     decision={"decision": "new", "no decision": ""}.get(change, "inspect"),
                     result="different" if change == "result" else "ready",
                     prompt="new" if change == "prompt" else "p")
        if change == "missing":
            rows.pop()
        if change == "duplicate":
            rows[-1] = rows[-2]
        if change == "error":
            rows[-1]["message"]["content"][0]["is_error"] = True
        if change == "text":
            rows[-1]["message"]["content"].append(dict(type="text", text="new request"))
        assert not feedback(tmp_path / "log", rows, calls), change


def test_only_one_reminder_after_a_closed_return_without_delivery_confirmation(tmp_path):
    path = tmp_path / "log"
    rows, notes = [], []
    for tools in [("a",), ("b",)] * 8:
        calls = step(rows, tools)
        decision = feedback(path, rows, calls)
        if decision:
            notes.append(decision)
    assert len(notes) == 1
    assert "additionalContext" in notes[0]["hookSpecificOutput"]


def test_single_operation_is_left_to_the_existing_pre_execution_hook(tmp_path):
    rows = []
    for _ in range(7):
        calls = step(rows, ("meter",))
        assert not feedback(tmp_path / "log", rows, calls)


def test_reordering_the_same_stale_steps_needs_no_specific_period(tmp_path):
    rows = []
    for tools in "abcdcbdabdc":
        calls = step(rows, [tools])
        assert not feedback(tmp_path / "log", rows, calls)
    calls = step(rows, ["a"])
    assert feedback(tmp_path / "log", rows, calls)["hookSpecificOutput"]["hookEventName"] == "PostToolBatch"


def test_explicit_instructions_interrupt_evidence_even_with_the_same_prompt_id(tmp_path):
    rows = []
    for tools in [("a",), ("b",)] * 2:
        step(rows, tools)
    rows.append(dict(type="user", promptId="p", message=dict(role="user", content="Poll again.")))
    calls = step(rows, ("a",))
    assert not feedback(tmp_path / "log", rows, calls)


def test_recording_the_same_call_twice_does_not_prove_two_decisions(tmp_path):
    rows = []
    for tool in ("a", "b"):
        step(rows, [tool])
    rows += rows[:]
    step(rows, ["a"])
    calls = step(rows, ["b"])
    assert not feedback(tmp_path / "log", rows, calls)


def test_new_observation_between_stale_steps_cancels_the_warning(tmp_path):
    rows = []
    for tool in "ababab":
        step(rows, [tool])
    delivered(rows, hook["REVISIT"])
    for tool in "ab":
        step(rows, [tool])
    step(rows, ["a"], result="updated")
    for tool in "abab":
        calls = step(rows, [tool])
        assert not feedback(tmp_path / "log", rows, calls)


def test_changing_polls_and_silent_batches_are_not_stalls(tmp_path):
    for why in ("poll", "decision", "silent"):
        rows = []
        for i in range(10):
            calls = step(rows, ("a", "b"), decision="" if why == "silent" else str(i) if why == "decision" else "read",
                         result=f"running {i}" if why == "poll" else "ok")
            assert not feedback(tmp_path / "log", rows, calls)


@pytest.mark.parametrize("header", [
    "[Current Task State]",
    "[Observed Tool Facts]",
    "[Latest Observation]",
    "[Current Task]",
    "[Structured Progress Ledger]",
])
def test_passive_state_summary_on_every_batch_preserves_revisit_and_pause(tmp_path, header):
    # Reproduces Codex's compatibility hazard: a passive PostToolBatch state summary
    # delivered after every batch must NOT wipe `_steps()` history or blind REVISIT/STALLED.
    rows = []
    plan = [("a", "b"), ("c",)]
    for tools in (plan * 3)[:-1]:
        calls = step(rows, tools)
        assert not feedback(tmp_path / "log", rows, calls)
        delivered(rows, f"{header}\nMost recent observation: ok")
    calls = step(rows, plan[-1])
    notice = feedback(tmp_path / "log", rows, calls)
    assert notice and notice["hookSpecificOutput"]["additionalContext"] == hook["REVISIT"]
    delivered(rows, notice["hookSpecificOutput"]["additionalContext"])
    for tools in (plan * 2)[:-1]:
        calls = step(rows, tools)
        assert not feedback(tmp_path / "log", rows, calls)
        delivered(rows, f"{header}\nMost recent observation: ok")
    calls = step(rows, plan[-1])
    paused = feedback(tmp_path / "log", rows, calls)
    assert paused and paused["continue"] is False


def test_unknown_hook_context_and_non_batch_events_still_clear_groups(tmp_path):
    # Preserve existing conservative clearing for arbitrary/untagged hook attachments.
    rows = []
    plan = [("a", "b"), ("c",)]
    for tools in plan * 2:
        step(rows, tools)
    delivered(rows, "Custom third-party intervention notice")
    calls = step(rows, plan[0])
    assert not feedback(tmp_path / "log", rows, calls)

    # A PreToolUse attachment carrying a state-summary header must still clear groups.
    rows2 = []
    for tools in plan * 2:
        step(rows2, tools)
    rows2.append(dict(type="attachment", attachment=dict(
        type="hook_additional_context", hookEvent="PreToolUse",
        content=["[Observed Tool Facts]\nnot a batch summary"], toolUseID="pre-1",
    )))
    step(rows2, plan[0])
    calls2 = step(rows2, plan[1])
    assert not feedback(tmp_path / "log", rows2, calls2)


def test_only_an_exact_header_line_can_mark_a_passive_summary():
    for content in (["[Current Task] replace the task"], ["[Current Task State]"],
                    ["[Latest Observation]\nok", "do something else"]):
        assert not hook["_is_passive_state_summary"](content)
