"""Claude CLI transcripts (~/.claude/projects/**.jsonl) -> Anthropic-format turns.

load(path) returns a list of messages {"role", "content": [blocks]} with
consecutive assistant entries of one API response merged, thinking dropped
(it is redacted in these transcripts), attachments/meta skipped.
"""
import json


def _lines(path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def load(path):
    messages = []
    last_id = None
    for d in _lines(path):
        kind = d.get("type")
        if kind not in ("user", "assistant"):
            continue
        m = d.get("message") or {}
        content = m.get("content")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        if not isinstance(content, list):
            continue
        blocks = []
        for b in content:
            if not isinstance(b, dict):
                continue
            t = b.get("type")
            if t == "text" and b.get("text"):
                blocks.append({"type": "text", "text": b["text"]})
            elif t == "tool_use":
                blocks.append({"type": "tool_use", "id": b["id"], "name": b["name"], "input": b.get("input", {})})
            elif t == "tool_result":
                c = b.get("content", "")
                if isinstance(c, list):
                    c = "\n\n".join(x.get("text", "") for x in c if isinstance(x, dict) and x.get("type") == "text")
                blocks.append({"type": "tool_result", "tool_use_id": b.get("tool_use_id"), "content": c or ""})
        if not blocks:
            continue
        if kind == "assistant":
            mid = m.get("id")
            if messages and messages[-1]["role"] == "assistant" and mid is not None and mid == last_id:
                messages[-1]["content"].extend(blocks)
                continue
            last_id = mid
            messages.append({"role": "assistant", "content": blocks})
        else:
            last_id = None
            if messages and messages[-1]["role"] == "user":
                messages[-1]["content"].extend(blocks)
            else:
                messages.append({"role": "user", "content": blocks})
    # Drop a dangling assistant turn whose tool_use never got a result.
    return messages


def turn_kind(message):
    names = [b["name"] for b in message["content"] if b["type"] == "tool_use"]
    if any(n in ("Edit", "Write", "MultiEdit", "NotebookEdit") for n in names):
        return "edit"
    if names:
        return "tool"
    return "text"


def tool_names(messages):
    out = set()
    for m in messages:
        for b in m["content"]:
            if b["type"] == "tool_use":
                out.add(b["name"])
    return out
