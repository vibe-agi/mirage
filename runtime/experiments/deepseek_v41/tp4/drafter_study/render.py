"""Anthropic-format conversation -> DeepSeek-V4.1 token segments (official encoding.py).

segments(system, tools, messages) -> [(role, token_ids)] whose concatenation is the
prompt+completions stream the target sees (thinking mode, tools present => thinking
kept; reasoning of the transcript's assistant turns is empty: Claude's is redacted).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOK = os.environ.get("D1_TOKENIZER_DIR", os.path.join(HERE, "..", "tok"))  # tokenizer.json + encoding/ of the checkpoint
sys.path.insert(0, os.path.join(TOK, "encoding"))
import encoding as E  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

_tok = None


def tokenizer():
    global _tok
    if _tok is None:
        _tok = Tokenizer.from_file(os.path.join(TOK, "tokenizer.json"))
    return _tok


def encode(text):
    return tokenizer().encode(text, add_special_tokens=False).ids


SYSTEM = (
    "You are Claude Code, an interactive CLI tool that helps users with software engineering tasks. "
    "Use the tools available to you to read, search and edit files and to run commands. Prefer editing "
    "existing files; keep changes minimal; report results concisely."
)

_SCHEMAS = {
    "Bash": ("Executes a bash command and returns its output.",
             {"type": "object", "properties": {"command": {"type": "string"}, "description": {"type": "string"},
                                               "timeout": {"type": "number"}, "run_in_background": {"type": "boolean"}},
              "required": ["command"]}),
    "Read": ("Reads a file from the local filesystem (cat -n format).",
             {"type": "object", "properties": {"file_path": {"type": "string"}, "offset": {"type": "integer"},
                                               "limit": {"type": "integer"}}, "required": ["file_path"]}),
    "Edit": ("Performs exact string replacement in a file.",
             {"type": "object", "properties": {"file_path": {"type": "string"}, "old_string": {"type": "string"},
                                               "new_string": {"type": "string"}, "replace_all": {"type": "boolean"}},
              "required": ["file_path", "old_string", "new_string"]}),
    "Write": ("Writes a file to the local filesystem.",
              {"type": "object", "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}},
               "required": ["file_path", "content"]}),
    "Grep": ("Searches file contents with ripgrep.",
             {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"},
                                               "glob": {"type": "string"}, "output_mode": {"type": "string"}},
              "required": ["pattern"]}),
    "Glob": ("Finds files by glob pattern.",
             {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
              "required": ["pattern"]}),
}


def anthropic_tools(names):
    out = []
    for n in sorted(set(names) | set(_SCHEMAS)):
        desc, schema = _SCHEMAS.get(n, (f"The {n} tool.", {"type": "object", "properties": {}}))
        out.append({"name": n, "description": desc, "input_schema": schema})
    return out


def _to_encoding(system, tools, messages):
    msgs = [{"role": "system", "content": system,
             "tools": [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                          "parameters": t["input_schema"]}} for t in tools]}]
    for m in messages:
        if m["role"] == "user":
            blocks = []
            for b in m["content"]:
                if b["type"] == "text":
                    blocks.append({"type": "text", "text": b["text"]})
                elif b["type"] == "tool_result":
                    c = b["content"]
                    if isinstance(c, list):
                        c = "\n\n".join(x.get("text", "") for x in c if x.get("type") == "text")
                    blocks.append({"type": "tool_result", "content": c})
            msgs.append({"role": "user", "content_blocks": blocks})
        else:
            text = "\n\n".join(b["text"] for b in m["content"] if b["type"] == "text")
            calls = [{"type": "function", "function": {"name": b["name"], "arguments": b["input"]}}
                     for b in m["content"] if b["type"] == "tool_use"]
            msg = {"role": "assistant", "content": text, "reasoning_content": m.get("reasoning", "")}
            if calls:
                msg["tool_calls"] = calls
            msgs.append(msg)
    return msgs


def segments(system, tools, messages):
    msgs = _to_encoding(system, tools, messages)
    out = [("bos", encode(E.bos_token))]
    for i, m in enumerate(msgs):
        text = E.render_message(i, msgs, thinking_mode="thinking", drop_thinking=False)
        out.append((m["role"], encode(text)))
    return out


def completion_text(reasoning, text, tool_calls):
    """The target's generated text of one assistant turn (DSML tool calls), with EOS."""
    msgs = [{"role": "user", "content": "x"},
            {"role": "assistant", "content": text, "reasoning_content": reasoning,
             "tool_calls": [{"type": "function", "function": {"name": n, "arguments": a}} for n, a in tool_calls]}]
    if not tool_calls:
        msgs[1].pop("tool_calls")
    return E.render_message(1, msgs, thinking_mode="thinking", drop_thinking=False)
