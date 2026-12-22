"""Check execution progress in opted-in Mirage Claude Code sessions."""

from __future__ import annotations

import json
import shlex
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime/experiments/deepseek_v41/tp4"))
from miraged.anthropic_compat import (  # noqa: E402
    _tool_action, matches_failed_batch, repeated_failure_observation, tool_history, unchanged_successes,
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
REVISIT = (
    "The last tool steps repeated earlier decisions and returned unchanged evidence. "
    "Use the latest results to continue the current task. If complete, answer now. "
    "Otherwise address the missing part or report the blocker. Keep polling if the task requires it."
)
STATE_SUMMARY_HEADERS = (
    "[Current Task State]",
    "[Observed Tool Facts]",
    "[Latest Observation]",
    "[Current Task]",
    "[Structured Progress Ledger]",
)


def _is_passive_state_summary(content):
    if not isinstance(content, list) or not content:
        return False
    return all(
        isinstance(item, str) and item.partition("\n")[0] in STATE_SUMMARY_HEADERS
        and bool(item.partition("\n")[2].strip())
        for item in content
    )


def _tail(path):
    with Path(path).open("rb") as f:
        start = max(0, f.seek(0, 2) - (1 << 20))
        f.seek(start)
        if start:
            f.readline()
        for line in f:
            if not line.endswith(b"\n"):
                break
            yield json.loads(line)


def _steps(rows, prompt):
    """Rejoin streamed assistant blocks and parallel results by their original IDs."""
    groups = []
    for row in rows:
        if row.get("type") == "attachment":
            a = row.get("attachment") or {}
            if a.get("type") == "hook_additional_context":
                content = a.get("content") or []
                if groups and a.get("hookEvent") == "PostToolBatch" and REVISIT in content:
                    groups[-1]["notified"] = True
                elif a.get("hookEvent") == "PostToolBatch" and _is_passive_state_summary(content):
                    pass
                else:
                    groups.clear()
            continue
        if row.get("type") not in ("assistant", "user"):
            continue
        msg = row.get("message") or {}
        blocks = msg.get("content")
        if not isinstance(blocks, list) or row.get("promptId", prompt) != prompt:
            groups.clear()
            continue
        if msg.get("role") == "assistant" and msg.get("id"):
            if not groups or groups[-1]["id"] != msg["id"]:
                groups.append(dict(id=msg["id"], decision=[], calls={}, results={}, notified=False))
            g = groups[-1]
            for block in blocks:
                kind = block.get("type")
                if kind in ("thinking", "text") and block.get(kind):
                    g["decision"].append((kind, block[kind]))
                if kind == "tool_use":
                    cid = block["id"]
                    if not cid or cid in g["calls"]:
                        return []
                    g["calls"][cid] = _tool_action(block["name"], block["input"])
        elif msg.get("role") == "user" and groups and row.get("promptId") == prompt:
            g = groups[-1]
            for block in blocks:
                cid = block.get("tool_use_id")
                if (block.get("type") != "tool_result" or cid not in g["calls"] or cid in g["results"]
                        or block.get("is_error") or not block.get("content")):
                    groups.clear()
                    break
                g["results"][cid] = block["content"]
        else:
            groups.clear()
    return groups


def _batch_feedback(event):
    prompt = event.get("prompt_id")
    calls = event.get("tool_calls")
    if not prompt or not isinstance(calls, list) or not calls:
        return None
    ids = {c["tool_use_id"] for c in calls}
    if len(ids) != len(calls):
        return None
    actions = {c["tool_use_id"]: _tool_action(c["tool_name"], c["tool_input"]) for c in calls}
    signature = sorted(actions.values())
    # The hook can arrive before the CLI flushes the current assistant and
    # results. Only wait for a batch which has enough prior matches to matter.
    for delay in (0, 0.08, 0.16, 0.24):
        if delay:
            time.sleep(delay)
        groups = _steps(_tail(event["transcript_path"]), prompt)
        if groups and groups[-1]["calls"] == actions and groups[-1]["results"].keys() == ids:
            break
        if sum(sorted(g["calls"].values()) == signature for g in groups) < 2:
            return None
    else:
        return None
    current = groups[-1]
    for c in calls:
        cid = c["tool_use_id"]
        if current["results"][cid] != c.get("tool_response"):
            return None

    return progress_of_batches(groups)


def progress_of_batches(groups):
    """Forget a warning on progress. Count returns without assuming a fixed sequence."""
    seen = set()
    known, revisits, warned = {}, {}, None
    announced = False
    for group in groups:
        if not seen.isdisjoint(group["calls"]):
            return None  # A duplicated transcript entry is not a new execution.
        seen.update(group["calls"])
        action = tuple(group["calls"].values())
        if not action or not group["decision"] or group["results"].keys() != group["calls"].keys():
            known, revisits, warned = {}, {}, None
            announced = False
            continue
        state = group["decision"], [group["results"][cid] for cid in group["calls"]]
        if known.get(action) != state or (warned is not None and action not in warned):
            known[action] = state
            revisits, warned = {}, None
            announced = False
            continue
        revisits[action] = revisits.get(action, 0) + 1
        # The existing PreToolUse check already covers a single repeated operation.
        # A repeated lookup can still have dependent work outstanding. Wait
        # until the entire observed set has returned twice with no new evidence.
        if not announced and (len(action) > 1 or len(revisits) > 1) and min(revisits.values()) >= 2:
            announced = True
            if group["notified"]:
                warned = set(revisits)
                revisits.clear()
            elif group is groups[-1]:
                return {"hookSpecificOutput": {"hookEventName": "PostToolBatch", "additionalContext": REVISIT}}
    # Only pause a complete batch, after the client recorded delivery and
    # every operation in the stalled set came back unchanged twice more.
    if warned and all(revisits.get(action, 0) >= 2 for action in warned):
        return {"continue": False, "stopReason": STALLED}
    return None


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
    """Handle completed batches and the existing pre-execution and failure hooks."""
    phase = event.get("hook_event_name")
    if phase == "PostToolBatch" and not event.get("is_interrupt"):
        return _batch_feedback(event)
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
    for row in _tail(event["transcript_path"]):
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
        print(json.dumps({"hooks": {"PreToolUse": hooks, "PostToolUseFailure": hooks, "PostToolBatch": hooks}}))
        sys.exit()
    try:
        result = failure_context(json.load(sys.stdin))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        result = None
    if result:
        print(json.dumps(result))
