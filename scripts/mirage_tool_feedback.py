"""Check execution progress in opted-in Mirage Claude Code sessions."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime/experiments/deepseek_v41/tp4"))
from miraged.anthropic_compat import matches_failed_batch, repeated_failure_observation, tool_history  # noqa: E402

RECOVERY = (
    "The same action returned the same failure repeatedly. No new information was obtained. "
    "Reassess the original task using this evidence. Change course or report the blocker."
)
REPEATED_OBSERVATION = (
    "Tool errors are recurring without sustained progress. "
    "Reassess the original task using this evidence. Change course or report the blocker."
)
STOP = "Mirage 已暂停本轮。工具反复返回相同错误，请检查失败原因或更换方案。"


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
    messages = []
    # The client may still be writing the current turn. Use only complete prior
    # turns in the current prompt, then include the failure from this event.
    with Path(event["transcript_path"]).open("rb") as f:
        start = max(0, f.seek(0, 2) - (1 << 20))
        f.seek(start)
        if start:
            f.readline()
        for line in f:
            row = json.loads(line)
            msg = row.get("message")
            if row.get("type") not in ("assistant", "user") or not isinstance(msg, dict):
                continue
            if row.get("promptId") and row.get("promptId") != event.get("prompt_id"):
                messages.clear()
                continue
            blocks = msg.get("content")
            if msg.get("role") == "assistant" and isinstance(blocks, list):
                calls = [b for b in blocks if b.get("type") == "tool_use"]
                if not calls:
                    continue
                if any(c.get("id") == cid for c in calls):
                    if len(calls) != 1:
                        return None
                    break
            messages.append(msg)
    if not messages or messages[-1].get("role") != "user":
        return None
    call = {"type": "tool_use", "id": cid, "name": event["tool_name"], "input": event["tool_input"]}
    prior = matches_failed_batch(tool_history({"messages": messages})[0], [call])
    if phase == "PreToolUse":
        if not prior:
            return None
        # Ending the turn alone still lets Claude Code run the pending command.
        return {"continue": False, "stopReason": STOP,
                "hookSpecificOutput": {"hookEventName": phase, "permissionDecision": "deny",
                                       "permissionDecisionReason": STOP}}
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
