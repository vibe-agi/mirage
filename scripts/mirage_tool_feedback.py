"""Claude Code PostToolUseFailure hook for Mirage. Run only in opted-in sessions."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime/experiments/deepseek_v41/tp4"))
from miraged.anthropic_compat import tool_history  # noqa: E402

RECOVERY = (
    "The same action returned the same failure repeatedly. No new information was obtained. "
    "Reassess the original task using this evidence. Change course or report the blocker."
)


def failure_context(event):
    """Advise once on entering a failed cycle. Never override permissions or repeat the tool input."""
    if event.get("hook_event_name") != "PostToolUseFailure" or event.get("is_interrupt"):
        return None
    cid, error = event.get("tool_use_id"), event.get("error")
    if not cid or not error or not event.get("tool_name") or not isinstance(event.get("tool_input"), dict):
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
    if not messages or messages[-1].get("role") != "user" or tool_history({"messages": messages})[0]:
        return None
    messages.extend([
        {"role": "assistant", "content": [{"type": "tool_use", "id": cid,
                                           "name": event["tool_name"], "input": event["tool_input"]}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": cid,
                                      "is_error": True, "content": error}]},
    ])
    if tool_history({"messages": messages})[0]:
        return {"hookSpecificOutput": {"hookEventName": "PostToolUseFailure", "additionalContext": RECOVERY}}
    return None


if __name__ == "__main__":
    if sys.argv[1:] == ["--settings"]:
        command = shlex.join([sys.executable, str(Path(__file__).resolve())])
        print(json.dumps({"hooks": {"PostToolUseFailure": [
            {"hooks": [{"type": "command", "command": command, "timeout": 3}]}
        ]}}))
        sys.exit()
    try:
        result = failure_context(json.load(sys.stdin))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        result = None
    if result:
        print(json.dumps(result))
