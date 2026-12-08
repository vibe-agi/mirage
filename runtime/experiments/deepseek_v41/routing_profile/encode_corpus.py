#!/usr/bin/env python3
"""Claude-Code-like routing corpus for DeepSeek-V4.1 (V10 routing profile).

Two stages, so raw transcripts never leave the machine that holds them:

  bodies  sources -> one Anthropic-style request per session (the whole session), scrubbed.
          * --dump FILE: a MIRAGE_DUMP_REQUESTS wire body ({"path","headers","body"}); pass the
            last request of a session, it contains every earlier turn.
          * --transcript FILE: a Claude Code session JSONL. System prompt and tools come from its
            last `prompt_snapshot` (or from --template-dump, always with --force-template); the
            attachments become the system-reminder blocks and mid-conversation system turns that
            Claude Code 2.1.283 puts on the wire.
          --scrub replaces IP addresses, e-mail addresses, credential-like material (PEM keys,
          known token prefixes, JWTs, key=value secrets, long hex/base64 runs) and host user
          names/paths before anything is written.

  encode  bodies -> OFFICIAL V4.1 prompt (encoding.py, thinking mode; tools are present, so no
          thinking is dropped) -> official tokenizer. Every token gets the role code of the message
          whose rendered span contains it:
            S system prompt + tools, M mid-conversation system turn, U user text,
            T user message carrying tool results, A assistant turn (what decode generates:
            reasoning, </think>, text, DSML tool calls, EOS).
          The prompt is re-rendered message by message and must equal encode_messages() exactly.
          Output: OUT_DIR/<session>.npz (tokens int32, roles uint8 ASCII codes, turns int32 [n, 2]
          assistant spans [start, end)) and one manifest.jsonl line per session.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import importlib.util
import json
import random
import re
import sys
from pathlib import Path

ROLE_CODES = "SMUTA"

# ------------------------------------------------------------------------------- scrubbing

_IPV4 = re.compile(
    r"(?<!\d)(?<!\d\.)(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?!\.?\d)"
)
_EMAIL = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
)
_PEM = re.compile(
    r"-----BEGIN [A-Z0-9 ]*(?:PRIVATE KEY|CERTIFICATE|KEY)-----.*?-----END [A-Z0-9 ]*-----",
    re.S,
)
_TOKEN_PREFIX = re.compile(
    r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{16,}|\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|\bgithub_pat_[A-Za-z0-9_]{20,}"
    r"|\bxox[abprs]-[A-Za-z0-9-]{10,}|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|\bAIza[0-9A-Za-z_-]{30,}|\bglpat-[A-Za-z0-9_-]{16,}"
    r"|\bhf_[A-Za-z0-9]{20,}|\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
)
_STRONG_SECRET = re.compile(
    r"(?i)\b((?:api[_-]?key|access[_-]?key|secret[_-]?key|client[_-]?secret|secret|password|passwd|passphrase|"
    r"hmac[_-]?key|private[_-]?key|x-api-key)[\"']?\s*[:=]\s*[\"']?)([^\s\"',;}]{6,})"
)
_WEAK_SECRET = re.compile(
    r"(?i)\b((?:auth[_-]?token|access[_-]?token|refresh[_-]?token|token|authorization)[\"']?\s*[:=]\s*[\"']?"
    r"(?:bearer\s+)?|bearer\s+)(?=[A-Za-z0-9._~+/=-]*\d)(?=[A-Za-z0-9._~+/=-]*[A-Za-z])([A-Za-z0-9._~+/=-]{20,})"
)
_HEX = re.compile(r"(?<![0-9A-Za-z])[0-9a-fA-F]{32,}(?![0-9A-Za-z])")
_B64_RUN = re.compile(r"[A-Za-z0-9+/_-]{40,}={0,2}")
_USER_PATHS = [
    (re.compile(r"/home/(?:null|developer|ubuntu)\b"), "/home/user"),
    (re.compile(r"/Users/[A-Za-z0-9._-]+"), "/Users/user"),
    (re.compile(r"\b(?:null|developer)@"), "user@"),
    (re.compile(r"mirage-maintainer", re.I), "dev"),
    (re.compile(r"[A-Za-z0-9._-]*(?:jerrod|klraththh)[A-Za-z0-9._-]*", re.I), "user"),
    (re.compile(r"@gmail\b", re.I), "@example"),
    (re.compile(r"spark-[0-9a-f]{4}(?![0-9a-f])"), "spark-host"),
]


def _random_like(text: str, rng: random.Random) -> str:
    out = []
    for char in text:
        if char.isdigit():
            out.append(rng.choice("0123456789"))
        elif char in "abcdef" and all(c in "0123456789abcdefABCDEF" for c in text):
            out.append(rng.choice("0123456789abcdef"))
        elif char in "ABCDEF" and all(c in "0123456789abcdefABCDEF" for c in text):
            out.append(rng.choice("0123456789ABCDEF"))
        elif char.islower():
            out.append(rng.choice("abcdefghijklmnopqrstuvwxyz"))
        elif char.isupper():
            out.append(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
        else:
            out.append(char)
    return "".join(out)


def scrub(text: str, rng: random.Random) -> str:
    """Remove machine addresses, e-mails, credential-like material and host user names.

    Long hex/base64 runs (digests, keys, tokens) become random strings of the same shape, so the
    token statistics of such runs survive without carrying their value."""
    text = _PEM.sub("[redacted key material]", text)
    text = _TOKEN_PREFIX.sub("[redacted token]", text)
    text = _STRONG_SECRET.sub(lambda m: m.group(1) + "[redacted]", text)
    text = _WEAK_SECRET.sub(lambda m: m.group(1) + "[redacted]", text)
    text = _EMAIL.sub("user@example.com", text)
    text = _IPV4.sub(
        lambda m: m.group(0) if m.group(0) in ("127.0.0.1", "0.0.0.0") else "192.0.2.1",
        text,
    )
    text = _HEX.sub(lambda m: _random_like(m.group(0), rng), text)

    def base64_like(match):
        run = match.group(0)
        mixed = (
            any(c.isdigit() for c in run)
            and any(c.islower() for c in run)
            and any(c.isupper() for c in run)
        )
        return _random_like(run, rng) if mixed else run

    text = _B64_RUN.sub(base64_like, text)
    for pattern, replacement in _USER_PATHS:
        text = pattern.sub(replacement, text)
    return text


def scrub_value(value, rng: random.Random):
    if isinstance(value, str):
        return scrub(value, rng)
    if isinstance(value, list):
        return [scrub_value(v, rng) for v in value]
    if isinstance(value, dict):
        return {k: scrub_value(v, rng) for k, v in value.items()}
    return value


# ------------------------------------------------------------- Anthropic body -> V4.1 messages


def _text(blocks) -> str:
    if isinstance(blocks, str):
        return blocks
    return "\n\n".join(
        b.get("text", "")
        for b in blocks or []
        if isinstance(b, dict) and b.get("type") == "text"
    )


def _tool_result_text(content) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, dict):
            parts.append(
                block.get("text", "")
                if block.get("type") == "text"
                else f"[Unsupported {block.get('type')}]"
            )
    return "\n\n".join(parts)


def v41_messages(body: dict) -> list[dict]:
    """Anthropic Messages body -> official V4.1 message list (OpenAI tool format).

    system blocks -> one leading system message carrying the tools; role "system" turns ->
    mid-conversation system messages (<｜System｜>); thinking -> reasoning_content; tool_use ->
    tool_calls; tool_result -> content_blocks of the user message, in wire order.
    """
    system = body.get("system") or []
    head = (
        system
        if isinstance(system, str)
        else "\n\n".join(b.get("text", "") for b in system if b.get("type") == "text")
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("input_schema", t.get("schema", {})),
            },
        }
        for t in body.get("tools") or []
    ]
    messages = [{"role": "system", "content": head, "tools": tools}]
    for message in body.get("messages") or []:
        role, content = message["role"], message.get("content")
        blocks = (
            [{"type": "text", "text": content}]
            if isinstance(content, str)
            else list(content or [])
        )
        if role == "system":
            messages.append({"role": "system", "content": _text(blocks)})
        elif role == "user":
            converted = []
            for block in blocks:
                kind = block.get("type")
                if kind == "text":
                    converted.append({"type": "text", "text": block.get("text", "")})
                elif kind == "tool_result":
                    converted.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.get("tool_use_id", ""),
                            "content": _tool_result_text(block.get("content")),
                        }
                    )
                elif kind in ("image", "document"):
                    converted.append({"type": "text", "text": f"[{kind}]"})
            if converted:
                messages.append({"role": "user", "content_blocks": converted})
        elif role == "assistant":
            reasoning = "".join(
                b.get("thinking", "") for b in blocks if b.get("type") == "thinking"
            )
            calls = [
                {
                    "id": b.get("id", ""),
                    "type": "function",
                    "function": {
                        "name": b["name"],
                        "arguments": json.dumps(b.get("input", {}), ensure_ascii=False),
                    },
                }
                for b in blocks
                if b.get("type") == "tool_use"
            ]
            item = {
                "role": "assistant",
                "content": _text(blocks),
                "reasoning_content": reasoning,
            }
            if calls:
                item["tool_calls"] = calls
            messages.append(item)
    return messages


# ----------------------------------------------------------------------- Claude Code transcripts


def _attachment_system_text(attachment: dict, state: dict) -> str | None:
    kind = attachment.get("type")
    if kind == "environment":
        snap = attachment.get("snapshot") or {}
        return (
            "# Environment\nYou have been invoked in the following environment: \n"
            f" - Primary working directory: {snap.get('workingDirectory', '')}\n"
            f" - Is a git repository: {str(bool(snap.get('isGitRepo'))).lower()}\n"
            f" - Platform: {snap.get('platform', 'linux')}\n"
            f" - Shell: {snap.get('shell', 'unknown')}\n"
            f" - OS Version: {snap.get('osVersion', '')}"
        )
    if kind == "model":
        return attachment.get("text")
    if kind == "agent_listing_delta" and attachment.get("addedLines"):
        return (
            "Available agent types for the Agent tool:\n"
            + "\n".join(attachment["addedLines"])
            + "\n\nWhen you launch multiple agents for independent work, send them in a single message "
            "with multiple tool uses so they run concurrently."
        )
    if kind == "skill_listing" and attachment.get("content"):
        return (
            "The following skills are available for use with the Skill tool:\n\n"
            + attachment["content"]
        )
    if kind == "total_tokens_reminder":
        return attachment.get("text")
    if kind == "date":
        return f"Today's date is {attachment.get('date')}."
    if kind == "session_context":
        git = (attachment.get("context") or {}).get("gitStatus")
        if git:
            state["reminders"].append(
                "<system-reminder>\nAs you answer the user's questions, you can use the following context:\n"
                f"# gitStatus\n{git}\n\nIMPORTANT: this context may or may not be relevant to your tasks. You "
                "should not respond to this context unless it is highly relevant to your task.\n</system-reminder>"
            )
        return None
    if kind == "remote_session_change" and attachment.get("commit"):
        state["reminders"].append(
            "<system-reminder>\nAttribution for git commits and pull requests you create from here on:\n"
            f"- End git commit messages with:\n{attachment['commit']}\n"
            f"- End pull request descriptions with:\n{attachment.get('pr') or ''}\n</system-reminder>\n"
        )
        return None
    return None


def transcript_body(path: Path, template: dict | None, force_template: bool) -> dict:
    """Anthropic-style body for the whole session recorded in a Claude Code transcript."""
    system, tools = None, None
    messages: list[dict] = []
    state = {"reminders": []}
    pending: list[str] = []

    def flush_system():
        if pending:
            messages.append({"role": "system", "content": "\n\n".join(pending)})
            pending.clear()

    for line in path.read_text().splitlines():
        record = json.loads(line)
        kind = record.get("type")
        if kind == "attachment":
            attachment = record.get("attachment") or {}
            if attachment.get("type") == "prompt_snapshot":
                if attachment.get("tools"):
                    tools = attachment["tools"]
                if attachment.get("systemPrompt"):
                    prefix = (
                        [attachment["cliPrefix"]] if attachment.get("cliPrefix") else []
                    )
                    system = [
                        {"type": "text", "text": t}
                        for t in prefix + list(attachment["systemPrompt"])
                    ]
                continue
            text = _attachment_system_text(attachment, state)
            if text:
                pending.append(text)
            continue
        if kind not in ("user", "assistant"):
            continue
        message = record.get("message") or {}
        content = message.get("content")
        blocks = (
            [{"type": "text", "text": content}]
            if isinstance(content, str)
            else list(content or [])
        )
        if kind == "assistant":
            flush_system()
            blocks = [
                b for b in blocks if b.get("type") in ("thinking", "text", "tool_use")
            ]
            if (
                messages
                and messages[-1]["role"] == "assistant"
                and messages[-1].get("_id") == message.get("id")
            ):
                messages[-1]["content"].extend(blocks)
            else:
                messages.append(
                    {"role": "assistant", "_id": message.get("id"), "content": blocks}
                )
            continue
        if (
            not any(b.get("type") == "tool_result" for b in blocks)
            and state["reminders"]
        ):
            blocks = [{"type": "text", "text": r} for r in state["reminders"]] + blocks
            state["reminders"] = []
        flush_system()
        if messages and messages[-1]["role"] == "user":
            messages[-1]["content"].extend(blocks)
        else:
            messages.append({"role": "user", "content": blocks})
    flush_system()
    for message in messages:
        message.pop("_id", None)
    if template is not None and (force_template or system is None or tools is None):
        system, tools = template.get("system"), template.get("tools")
    if system is None or tools is None:
        raise ValueError(f"{path}: no prompt_snapshot and no --template-dump")
    tools = [
        {
            "name": t["name"],
            "description": t.get("description", ""),
            "input_schema": t.get("input_schema", t.get("schema", {})),
        }
        for t in tools
    ]
    return {"system": system, "tools": tools, "messages": messages}


# ------------------------------------------------------------------------ official encoding


def load_encoding(path: Path):
    spec = importlib.util.spec_from_file_location("dsv41_encoding", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def render_with_spans(enc, messages: list[dict], effort):
    """Official prompt plus (start, end, role code) per rendered message."""
    processed, images = enc.process_image_messages(messages)
    if images:
        raise ValueError("image content is not part of the routing corpus")
    full = enc.sort_tool_results_by_call_order(enc.merge_tool_messages(processed))
    drop = not any(m.get("tools") for m in full)
    if drop:
        full = enc._drop_thinking_messages(full)
    prompt = enc.bos_token
    spans = [(0, len(prompt), "S")]
    for index, message in enumerate(full):
        part = enc.render_message(
            index,
            full,
            thinking_mode="thinking",
            drop_thinking=drop,
            reasoning_effort=effort,
        )
        role = message.get("role")
        if role == "system":
            code = "S" if index == 0 else "M"
        elif role == "user":
            code = (
                "T"
                if any(
                    b.get("type") == "tool_result"
                    for b in message.get("content_blocks") or []
                )
                else "U"
            )
        elif role == "assistant":
            code = "A"
        else:
            code = "M"
        spans.append((len(prompt), len(prompt) + len(part), code))
        prompt += part
    official = enc.encode_messages(
        messages, thinking_mode="thinking", reasoning_effort=effort
    )
    if prompt != official:
        raise AssertionError(
            "span rendering differs from the official encode_messages()"
        )
    return prompt, spans


def tokenize(tokenizer, prompt: str, spans):
    encoded = tokenizer.encode(prompt, add_special_tokens=False)
    starts = [s for s, _, _ in spans]
    roles = [
        spans[max(0, bisect.bisect_right(starts, begin) - 1)][2]
        for begin, _ in encoded.offsets
    ]
    turns, start = [], None
    for index, role in enumerate(roles + ["."]):
        if role == "A" and start is None:
            start = index
        elif role != "A" and start is not None:
            turns.append([start, index])
            start = None
    return encoded.ids, "".join(roles), turns


# ----------------------------------------------------------------------------------- main


def cmd_bodies(args) -> int:
    template = (
        json.loads(args.template_dump.read_text())["body"]
        if args.template_dump
        else None
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sources = [("dump", p) for p in args.dump] + [
        ("transcript", p) for p in args.transcript
    ]
    for index, (kind, path) in enumerate(sources):
        body = (
            json.loads(path.read_text())["body"]
            if kind == "dump"
            else transcript_body(path, template, args.force_template)
        )
        body = {k: body[k] for k in ("system", "tools", "messages")}
        if (
            args.scrub
        ):  # system/tools are the shared Claude Code prefix; messages carry the session
            body["messages"] = scrub_value(body["messages"], random.Random(index))
        name = f"{args.prefix}{path.stem}"
        (args.out_dir / f"{name}.json").write_text(
            json.dumps(
                {
                    "session": name,
                    "source": kind,
                    "scrubbed": bool(args.scrub),
                    "body": body,
                },
                ensure_ascii=False,
            )
        )
        print(f"{name}: {len(body['messages'])} messages", file=sys.stderr)
    return 0


def cmd_encode(args) -> int:
    import numpy as np
    from tokenizers import Tokenizer  # official tokenizer.json via HF tokenizers

    enc = load_encoding(args.encoding)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    effort = int(args.effort) if args.effort.isdigit() else args.effort
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "manifest.jsonl").open("a") as manifest:
        for path in args.body:
            record = json.loads(path.read_text())
            session = record.get("session", path.stem)
            prompt, spans = render_with_spans(enc, v41_messages(record["body"]), effort)
            ids, roles, turns = tokenize(tokenizer, prompt, spans)
            np.savez(
                args.out_dir / f"{session}.npz",
                tokens=np.asarray(ids, dtype=np.int32),
                roles=np.frombuffer(roles.encode("ascii"), dtype=np.uint8),
                turns=np.asarray(turns, dtype=np.int32).reshape(-1, 2),
            )
            manifest.write(
                json.dumps(
                    {
                        "session": session,
                        "source": record.get("source", "dump"),
                        "n_tokens": len(ids),
                        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                        "role_counts": {c: roles.count(c) for c in ROLE_CODES},
                        "turns": len(turns),
                    }
                )
                + "\n"
            )
            manifest.flush()
            print(
                f"{session}: {len(ids)} tokens, "
                + " ".join(f"{c}={roles.count(c)}" for c in ROLE_CODES)
                + f", {len(turns)} assistant turns",
                file=sys.stderr,
            )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    bodies = sub.add_parser(
        "bodies", help="sources -> scrubbed Anthropic-style session bodies"
    )
    bodies.add_argument("--dump", type=Path, action="append", default=[])
    bodies.add_argument("--transcript", type=Path, action="append", default=[])
    bodies.add_argument(
        "--template-dump",
        type=Path,
        help="wire body whose system/tools fill transcripts",
    )
    bodies.add_argument(
        "--force-template",
        action="store_true",
        help="always use the template system/tools",
    )
    bodies.add_argument("--scrub", action="store_true")
    bodies.add_argument("--prefix", default="", help="session name prefix")
    bodies.add_argument("--out-dir", type=Path, required=True)
    encode = sub.add_parser(
        "encode", help="bodies -> official V4.1 tokens with role codes"
    )
    encode.add_argument(
        "--encoding",
        type=Path,
        required=True,
        help="official V4.1 encoding/encoding.py",
    )
    encode.add_argument(
        "--tokenizer", type=Path, required=True, help="official V4.1 tokenizer.json"
    )
    encode.add_argument(
        "--effort",
        default="50",
        help="reasoning effort (int 1-100 or low/high/max); design caps at 50",
    )
    encode.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="<session>.npz (tokens, roles, turns) + manifest.jsonl",
    )
    encode.add_argument("body", type=Path, nargs="+")
    args = parser.parse_args()
    return cmd_bodies(args) if args.command == "bodies" else cmd_encode(args)


if __name__ == "__main__":
    sys.exit(main())
