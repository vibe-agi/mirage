"""Check execution progress in opted-in Mirage Claude Code sessions."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime/experiments/deepseek_v41/tp4"))
from miraged.anthropic_compat import (  # noqa: E402
    matches_failed_batch, repeated_failure_observation, tool_history, unchanged_successes,
)

RECOVERY = (
    "The same action returned the same failure repeatedly. No new information was obtained. "
    "Reassess the original task using this evidence. Change course or report the blocker."
)
REPEATED_OBSERVATION = (
    "Tool errors are recurring without sustained progress. "
    "Reassess the original task using this evidence. Change course or report the blocker."
)
STOP = "Mirage 已暂停本轮。工具反复返回相同错误，请检查失败原因或更换方案。"
PROGRESS = (
    "The same tool call produced the same result on the last three attempts. "
    "Check whether the result already answers the task. If it does, use it and finish. "
    "If you are waiting for a change, follow the requested polling instructions. "
    "Otherwise take a different step or report what is missing."
)
STALLED = "Mirage 已暂停本轮。提醒后模型仍在重复相同的判断、工具操作和结果。如需继续轮询，请发出新指令。"


def _progress_feedback(messages, call, decisions, notified):
    count = unchanged_successes(messages, call)
    if count < 3:
        return None
    # Calls and results can be identical on a healthy polling loop. Do not
    # modify the prompt without independent evidence from the assistant.
    ids = []
    for result in messages[-1:-2 * count:-2]:
        cid = result["content"][0]["tool_use_id"]
        if not decisions[cid] or (ids and decisions[cid] != decisions[ids[0]]):
            break
        ids.append(cid)
    if len(ids) < 3:
        return None
    if notified.isdisjoint(ids):
        return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": PROGRESS}}
    # Newest first. Require two more complete decisions after the notice.
    if len(ids) >= 6 and not notified.isdisjoint(ids[2:]):
        return _stop(STALLED)
    return None


def _stop(reason):
    # Ending the turn alone still lets Claude Code run the pending command.
    return {"continue": False, "stopReason": reason,
            "hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                   "permissionDecisionReason": reason}}


def failure_context(event):
    """Report stalled progress and stop further matching attempts before execution."""
    phase = event.get("hook_event_name")
    if phase not in ("PreToolUse", "PostToolUseFailure") or event.get("is_interrupt"):
        return None
    cid, error = event.get("tool_use_id"), event.get("error")
    if not cid or not event.get("tool_name") or not isinstance(event.get("tool_input"), dict):
        return None
    if phase == "PostToolUseFailure" and not error:
        return None
    messages, decisions, pending, notified = [], {}, [], set()
    # The client may still be writing the current turn. Use only complete prior
    # turns in the current prompt, then include the failure from this event.
    with Path(event["transcript_path"]).open("rb") as f:
        start = max(0, f.seek(0, 2) - (1 << 20))
        f.seek(start)
        if start:
            f.readline()
        for line in f:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            attachment = row.get("attachment") or {}
            if (attachment.get("type") == "hook_additional_context" and
                    attachment.get("hookEvent") == "PreToolUse" and PROGRESS in (attachment.get("content") or [])):
                notified.add(attachment.get("toolUseID"))
            msg = row.get("message")
            if row.get("type") not in ("assistant", "user") or not isinstance(msg, dict):
                continue
            if row.get("promptId") and row.get("promptId") != event.get("prompt_id"):
                messages.clear()
                decisions.clear()
                pending.clear()
                notified.clear()
                continue
            blocks = msg.get("content")
            if msg.get("role") == "assistant" and isinstance(blocks, list):
                # Claude Code writes thinking, text and tool use as separate
                # rows. Only compare the content in memory, never echo it.
                for b in blocks:
                    kind = b.get("type")
                    if kind in ("thinking", "text") and b.get(kind):
                        pending.append((kind, b[kind]))
                calls = [b for b in blocks if b.get("type") == "tool_use"]
                if not calls:
                    continue
                if any(c.get("id") == cid for c in calls):
                    if len(calls) != 1:
                        return None
                    break
                if len(calls) == 1:
                    decisions[calls[0]["id"]] = tuple(pending)
            pending.clear()
            messages.append(msg)
    if not messages or messages[-1].get("role") != "user":
        return None
    call = {"type": "tool_use", "id": cid, "name": event["tool_name"], "input": event["tool_input"]}
    prior = matches_failed_batch(tool_history({"messages": messages})[0], [call])
    if phase == "PreToolUse":
        if prior:
            return _stop(STOP)
        return _progress_feedback(messages, call, decisions, notified)
    messages.extend([
        {"role": "assistant", "content": [call]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": cid,
                                      "is_error": True, "content": error}]},
    ])
    repeated = matches_failed_batch(tool_history({"messages": messages})[0], [call])
    if prior and repeated:  # Older sessions may only have the failure hook.
        return {"continue": False, "stopReason": STOP}
    if not prior and (repeated or repeated_failure_observation(messages)):
        context = RECOVERY if repeated else REPEATED_OBSERVATION
        return {"hookSpecificOutput": {"hookEventName": phase, "additionalContext": context}}
    return None


if __name__ == "__main__":
    if sys.argv[1:] == ["--settings"]:
        command = shlex.join([sys.executable, str(Path(__file__).resolve())])
        hooks = [{"hooks": [{"type": "command", "command": command, "timeout": 3}]}]
        print(json.dumps({"hooks": {"PreToolUse": hooks, "PostToolUseFailure": hooks}}))
        sys.exit()
    try:
        result = failure_context(json.load(sys.stdin))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        result = None
    if result:
        print(json.dumps(result))
