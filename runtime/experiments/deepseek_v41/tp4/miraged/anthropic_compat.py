"""Anthropic `/v1/messages` <-> OpenAI `/v1/chat/completions` compatibility translator.

Used transparently by `miraged.gateway` when the active serving engine exposes
OpenAI endpoints only (such as `dgpp-serve` serving Ergo 1.1T EXL3 or
DeepSeek-V4.1 EXL3) so Anthropic/Claude Code clients continue working with full
streaming, thinking blocks, tool calling, and exact per-tenant usage accounting.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any, Iterator


_CC_ATTRIBUTION = re.compile(
    r"^x-anthropic-billing-header:[ \t]*cc_version=[^;\r\n]+"
    r"(?:;[ \t]*[a-z0-9_-]+=[^;\r\n]*)*;?[ \t]*(?:\r?\n|$)", re.IGNORECASE,
)


def _system_without_attribution(system: Any) -> Any:
    """Keep Claude Code's request-specific attribution out of the model's prefix."""
    if isinstance(system, str):
        return _CC_ATTRIBUTION.sub("", system, count=1)
    if not isinstance(system, list) or not system:
        return system
    first = system[0]
    if not isinstance(first, dict) or first.get("type") != "text" or not isinstance(first.get("text"), str):
        return system
    text = _CC_ATTRIBUTION.sub("", first["text"], count=1)
    if text == first["text"]:
        return system
    return ([{**first, "text": text}] if text else []) + system[1:]


def _flatten_text_blocks(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for blk in content:
            if isinstance(blk, str):
                if blk:
                    parts.append(blk)
            elif isinstance(blk, dict):
                btype = blk.get("type")
                if btype == "text" and isinstance(blk.get("text"), str):
                    if blk["text"]:
                        parts.append(blk["text"])
                elif btype == "document":
                    src = blk.get("source")
                    title = str(blk.get("title") or "").strip()
                    if isinstance(src, dict) and src.get("type") == "text" and isinstance(src.get("data"), str):
                        parts.append(f"[document: {title}]\n{src['data']}" if title else src["data"])
                    elif title:
                        parts.append(f"[document: {title}]")
                elif btype == "tool_reference" and blk.get("tool_name"):
                    parts.append(f"[tool_reference: {blk['tool_name']}]")
                elif btype == "image":
                    src = blk.get("source") if isinstance(blk.get("source"), dict) else {}
                    mt = str(src.get("media_type") or "image")
                    parts.append(f"[image omitted: {mt} — active backend is text-only]")
                elif btype == "thinking" and isinstance(blk.get("thinking"), str):
                    continue
        return "\n".join(parts)
    return ""


def _map_finish_reason(finish_reason: str | None, *, saw_tool_use: bool = False) -> str:
    if finish_reason == "tool_calls" or (saw_tool_use and finish_reason in (None, "stop")):
        return "tool_use"
    if finish_reason == "length":
        return "max_tokens"
    if finish_reason == "stop":
        return "end_turn"
    if finish_reason == "content_filter":
        return "refusal"
    return "end_turn"


def openai_error_to_anthropic(status_code: int, raw_body: bytes | str) -> dict[str, Any]:
    """Translate an OpenAI/upstream HTTP error body into Anthropic's error envelope."""
    text = raw_body.decode("utf-8", errors="replace") if isinstance(raw_body, bytes) else str(raw_body or "")
    msg = text.strip()[:500] or f"Upstream HTTP {status_code}"
    raw_type = ""
    raw_code = ""
    try:
        doc = json.loads(text) if text else None
        if isinstance(doc, dict):
            if doc.get("type") == "error" and isinstance(doc.get("error"), dict):
                return doc
            err = doc.get("error")
            if isinstance(err, dict):
                msg = str(err.get("message") or msg)
                raw_type = str(err.get("type") or "").lower()
                raw_code = str(err.get("code") or "").lower()
            elif isinstance(doc.get("message"), str):
                msg = doc["message"]
    except ValueError:
        pass

    combined = f"{raw_type} {raw_code} {msg.lower()}"
    if status_code == 401 or "auth" in raw_type:
        atype = "authentication_error"
    elif status_code == 403 or "permission" in raw_type:
        atype = "permission_error"
    elif status_code == 404 or "not_found" in combined:
        atype = "not_found_error"
    elif status_code == 413:
        atype = "request_too_large"
    elif status_code == 429 or "rate_limit" in combined:
        atype = "rate_limit_error"
    elif status_code in (503, 529) or "overloaded" in combined:
        atype = "overloaded_error"
    elif status_code == 400 or "invalid_request" in raw_type or "context_length" in combined:
        atype = "invalid_request_error"
    else:
        atype = "api_error"
    return {"type": "error", "error": {"type": atype, "message": msg}}


def _image_content(parts: list[Any], *, error: bool = False) -> list[dict[str, Any]]:
    """Preserve image positions and use the same text joins as a plain tool result."""
    blocks: list[dict[str, Any]] = []
    for item in parts:
        if isinstance(item, dict) and item.get("type") == "image":
            blocks.append(item)
            continue
        text = _flatten_text_blocks([item])
        if not text:
            continue
        if blocks and blocks[-1]["type"] == "text":
            blocks[-1]["text"] += "\n" + text
        else:
            blocks.append({"type": "text", "text": text})
    if error:
        if not blocks or blocks[0]["type"] != "text":
            blocks.insert(0, {"type": "text", "text": "[ERROR]"})
        elif not blocks[0]["text"].startswith("[ERROR]"):
            blocks[0]["text"] = "[ERROR] " + blocks[0]["text"]
    return blocks


def anthropic_to_openai_request(
    req: dict[str, Any],
    *,
    default_model: str = "",
    override_model: str = "",
    preserve_images: bool = False,
) -> dict[str, Any]:
    """Translate an Anthropic `/v1/messages` JSON body into OpenAI `/v1/chat/completions`."""
    messages: list[dict[str, Any]] = []

    sys_prompt = _system_without_attribution(req.get("system"))
    if sys_prompt:
        sys_text = _flatten_text_blocks(sys_prompt)
        if sys_text:
            messages.append({"role": "system", "content": sys_text})

    for msg in req.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            messages.append({"role": role, "content": ""})
            continue

        if role == "assistant":
            text_parts: list[str] = []
            thinking_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "text":
                    text_parts.append(str(blk.get("text") or ""))
                elif btype == "thinking":
                    t = blk.get("thinking")
                    if isinstance(t, str) and t:
                        thinking_parts.append(t)
                elif btype == "tool_use":
                    arg_obj = blk.get("input")
                    args_str = json.dumps(arg_obj if arg_obj is not None else {}, ensure_ascii=False)
                    tool_calls.append({
                        "id": str(blk.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                        "type": "function",
                        "function": {
                            "name": str(blk.get("name") or ""),
                            "arguments": args_str,
                        },
                    })
            oai_msg: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts) if text_parts else None}
            if thinking_parts:
                oai_msg["reasoning_content"] = "".join(thinking_parts)
            if tool_calls:
                oai_msg["tool_calls"] = tool_calls
            elif oai_msg["content"] is None:
                oai_msg["content"] = ""
            messages.append(oai_msg)
        else:
            # User messages may interleave tool_result blocks and normal text/image blocks.
            tool_msgs: list[dict[str, Any]] = []
            user_text_parts: list[Any] = []
            for blk in content:
                if isinstance(blk, str):
                    user_text_parts.append(blk)
                    continue
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "tool_result":
                    t_content = blk.get("content")
                    if preserve_images and isinstance(t_content, list) and any(
                        isinstance(item, dict) and item.get("type") == "image" for item in t_content
                    ):
                        blocks = _image_content(t_content, error=bool(blk.get("is_error")))
                        tool_msgs.append({"role": "tool", "tool_call_id": str(blk.get("tool_use_id") or ""),
                                          "content": blocks})
                        continue
                    if isinstance(t_content, list):
                        t_str = _flatten_text_blocks(t_content)
                    elif t_content is None:
                        t_str = ""
                    else:
                        t_str = str(t_content)
                    if blk.get("is_error") and not t_str.startswith("[ERROR]"):
                        t_str = f"[ERROR] {t_str}" if t_str else "[ERROR]"
                    tool_msgs.append({
                        "role": "tool",
                        "tool_call_id": str(blk.get("tool_use_id") or ""),
                        "content": t_str,
                    })
                elif btype == "text":
                    txt = str(blk.get("text") or "")
                    if txt:
                        user_text_parts.append(txt)
                elif btype == "document":
                    src = blk.get("source")
                    title = str(blk.get("title") or "").strip()
                    if isinstance(src, dict) and src.get("type") == "text" and isinstance(src.get("data"), str):
                        user_text_parts.append(f"[document: {title}]\n{src['data']}" if title else src["data"])
                    elif title:
                        user_text_parts.append(f"[document: {title}]")
                elif btype == "tool_reference" and blk.get("tool_name"):
                    user_text_parts.append(f"[tool_reference: {blk['tool_name']}]")
                elif btype == "image":
                    if preserve_images:
                        user_text_parts.append(blk)
                        continue
                    src = blk.get("source") if isinstance(blk.get("source"), dict) else {}
                    mt = str(src.get("media_type") or "image")
                    user_text_parts.append(f"[image omitted: {mt} — active backend is text-only]")
            messages.extend(tool_msgs)
            if user_text_parts or not tool_msgs:
                if preserve_images and any(isinstance(part, dict) for part in user_text_parts):
                    messages.append({"role": role, "content": _image_content(user_text_parts)})
                else:
                    messages.append({"role": role, "content": "\n".join(user_text_parts)})

    out: dict[str, Any] = {
        "model": str(override_model or req.get("model") or default_model),
        "messages": messages,
    }
    if req.get("max_tokens") is not None:
        out["max_tokens"] = int(req["max_tokens"])
    if req.get("temperature") is not None:
        out["temperature"] = float(req["temperature"])
    if req.get("top_p") is not None:
        out["top_p"] = float(req["top_p"])
    if req.get("top_k") is not None:
        out["top_k"] = int(req["top_k"])
    stops = req.get("stop_sequences")
    if isinstance(stops, list):
        clean_stops = [str(s) for s in stops if isinstance(s, str) and s]
        if clean_stops:
            out["stop"] = clean_stops[:4]

    thinking_cfg = req.get("thinking")
    if isinstance(thinking_cfg, dict):
        ttype = thinking_cfg.get("type")
        if ttype == "disabled":
            out["chat_template_kwargs"] = {"enable_thinking": False}
        elif ttype in ("enabled", "adaptive"):
            out["chat_template_kwargs"] = {"enable_thinking": True}

    tools = req.get("tools")
    seen_tool_names: set[str] = set()
    if isinstance(tools, list) and tools:
        oai_tools = []
        for t in tools:
            if not isinstance(t, dict) or not t.get("name"):
                continue
            # Skip Anthropic server-side built-in tools (e.g. tool_search_tool_bm25_*, web_search_*)
            # that carry a non-"custom" type and no input_schema.
            t_type = t.get("type")
            if t_type and t_type != "custom" and "input_schema" not in t:
                continue
            t_name = str(t["name"])
            if t_name in seen_tool_names:
                continue
            seen_tool_names.add(t_name)
            oai_tools.append({
                "type": "function",
                "function": {
                    "name": t_name,
                    "description": str(t.get("description") or ""),
                    "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                },
            })
        if oai_tools:
            out["tools"] = oai_tools

    tc = req.get("tool_choice")
    if isinstance(tc, dict):
        tct = tc.get("type")
        has_tools = bool(out.get("tools"))
        if has_tools:
            if tct == "none":
                out["tool_choice"] = "none"
            elif tct == "auto":
                out["tool_choice"] = "auto"
            elif tct == "any":
                out["tool_choice"] = "required"
            elif tct == "tool" and tc.get("name") and str(tc["name"]) in seen_tool_names:
                out["tool_choice"] = {"type": "function", "function": {"name": str(tc["name"])}}
            if tc.get("disable_parallel_tool_use") is True:
                out["parallel_tool_calls"] = False

    if req.get("stream") is True:
        out["stream"] = True
        out["stream_options"] = {"include_usage": True}

    return out


def _openai_usage_to_anthropic(usage: Any) -> dict[str, int]:
    if not isinstance(usage, dict):
        return {
            "input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": 0,
        }
    pt = max(0, int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0))
    ct = max(0, int(usage.get("completion_tokens") or usage.get("output_tokens") or 0))
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    cached = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
    if not cached and usage.get("cached_tokens"):
        cached = int(usage["cached_tokens"])
    cached = max(0, min(pt, cached))
    return {
        "input_tokens": max(0, pt - cached),
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": cached,
        "output_tokens": ct,
    }


def openai_to_anthropic_response(
    oai: dict[str, Any],
    *,
    req_model: str = "",
    echo_model: str = "",
) -> dict[str, Any]:
    """Translate a non-streaming OpenAI chat completion JSON into an Anthropic Message."""
    choices = oai.get("choices") or []
    c0 = choices[0] if choices and isinstance(choices[0], dict) else {}
    msg = c0.get("message") if isinstance(c0.get("message"), dict) else {}

    content: list[dict[str, Any]] = []
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        content.append({"type": "thinking", "thinking": reasoning, "signature": ""})

    text = msg.get("content")
    if isinstance(text, str) and text:
        content.append({"type": "text", "text": text})

    tool_calls = msg.get("tool_calls") or []
    saw_tool_use = False
    if isinstance(tool_calls, list):
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments")
            parsed_args: Any = {}
            if isinstance(raw_args, str) and raw_args.strip():
                try:
                    parsed_args = json.loads(raw_args)
                except ValueError:
                    parsed_args = {"raw": raw_args}
            elif isinstance(raw_args, dict):
                parsed_args = raw_args
            content.append({
                "type": "tool_use",
                "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                "name": str(fn.get("name") or ""),
                "input": parsed_args if isinstance(parsed_args, dict) else {"value": parsed_args},
            })
            saw_tool_use = True

    if not content:
        content.append({"type": "text", "text": ""})

    raw_id = str(oai.get("id") or uuid.uuid4().hex[:16])
    msg_id = raw_id if raw_id.startswith("msg_") else f"msg_{raw_id.replace('chatcmpl-', '')}"
    return {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": str(echo_model or oai.get("model") or req_model),
        "content": content,
        "stop_reason": _map_finish_reason(c0.get("finish_reason"), saw_tool_use=saw_tool_use),
        "stop_sequence": None,
        "usage": _openai_usage_to_anthropic(oai.get("usage")),
    }


def _approx_text_tokens(text: str) -> int:
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii = len(text) - ascii_chars
    # ASCII ~4 chars/token; CJK/non-ASCII ~1.5 chars/token
    return (ascii_chars + 3) // 4 + (non_ascii * 2 + 2) // 3


def _approx_content_tokens(content: Any) -> int:
    if isinstance(content, str):
        return _approx_text_tokens(content)
    if isinstance(content, list):
        toks = 0
        for blk in content:
            if isinstance(blk, str):
                toks += _approx_text_tokens(blk)
            elif isinstance(blk, dict):
                btype = blk.get("type")
                if btype == "image":
                    # Avoid counting raw base64 bytes (~333k bogus tokens per MB); use standard image budget.
                    toks += 1600
                elif btype == "document":
                    src = blk.get("source") if isinstance(blk.get("source"), dict) else {}
                    if src.get("type") == "text" and isinstance(src.get("data"), str):
                        toks += _approx_text_tokens(src["data"])
                    else:
                        toks += 1600
                elif btype == "text" and isinstance(blk.get("text"), str):
                    toks += _approx_text_tokens(blk["text"])
                elif btype == "thinking" and isinstance(blk.get("thinking"), str):
                    toks += _approx_text_tokens(blk["thinking"])
                elif btype == "tool_result":
                    toks += 8 + _approx_content_tokens(blk.get("content"))
                else:
                    toks += _approx_text_tokens(json.dumps(blk, ensure_ascii=False))
        return toks
    if content is None:
        return 0
    return _approx_text_tokens(str(content))


def estimate_anthropic_input_tokens(req: dict[str, Any]) -> int:
    """Fast local approximation for `/v1/messages/count_tokens` when upstream has no count endpoint."""
    toks = 0
    if req.get("system"):
        toks += _approx_content_tokens(_system_without_attribution(req["system"]))
    for m in req.get("messages") or []:
        if isinstance(m, dict):
            toks += 4 + _approx_content_tokens(m.get("content", ""))
    if req.get("tools"):
        toks += _approx_text_tokens(json.dumps(req["tools"], ensure_ascii=False))
    return max(1, toks)


def _sse_event(ev_type: str, payload: dict[str, Any]) -> bytes:
    return f"event: {ev_type}\ndata: {json.dumps(payload, separators=(',', ':'), ensure_ascii=False)}\n\n".encode("utf-8")


ToolBatch = tuple[tuple[str, str], ...]
FailedBatches = tuple[ToolBatch, ...]


def _tool_action(name: str, args: dict[str, Any]) -> tuple[str, str]:
    # Claude Code's Bash description labels the UI. Preserve the command and
    # every execution option verbatim. Other tools may consume a description.
    if name == "Bash" and isinstance(args.get("command"), str) and args["command"].strip():
        args = {k: v for k, v in args.items() if k != "description"}
    return name, json.dumps(args, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _recent_tool_rounds(messages: list[dict[str, Any]]) -> Iterator[tuple[ToolBatch, list, bool]]:
    """Complete, ID-matched batches since the last user instruction, newest first."""
    seen_ids = set()
    # Claude Code appends system context after a tool result (including our
    # failure feedback). Context alone is neither success nor a new user turn.
    turns = (m for m in reversed(messages) if not isinstance(m, dict) or m.get("role") != "system")
    for _ in range(12):
        user, assistant = next(turns, None), next(turns, None)
        if not (isinstance(user, dict) and user.get("role") == "user" and
                isinstance(assistant, dict) and assistant.get("role") == "assistant"):
            return
        results, content = user.get("content"), assistant.get("content")
        if not results or not isinstance(results, list) or not isinstance(content, list):
            return
        by_id = {}
        for result in results:
            if not isinstance(result, dict) or result.get("type") != "tool_result":
                return
            cid = result.get("tool_use_id")
            if not isinstance(cid, str) or not cid or cid in seen_ids or not result.get("content"):
                return
            seen_ids.add(cid)
            by_id[cid] = (result.get("is_error") is True, result["content"])
        actions, observations = [], []
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            cid, name, args = block.get("id"), block.get("name"), block.get("input")
            if not (isinstance(cid, str) and cid in by_id and isinstance(name, str) and name and isinstance(args, dict)):
                return
            actions.append(_tool_action(name, args))
            observations.append(by_id.pop(cid))
        if by_id or not actions:
            return
        yield tuple(actions), observations, all(failed for failed, _ in observations)


def unchanged_successes(messages: list[dict[str, Any]], call: dict[str, Any]) -> int:
    """Count consecutive, identical single-call successes immediately before this action."""
    expected = (_tool_action(call["name"], call["input"]),)
    previous = None
    count = 0
    for batch, results, failed in _recent_tool_rounds(messages):
        if failed or batch != expected or (previous is not None and results != previous):
            break
        previous = results
        count += 1
    return count


def tool_history(req: dict[str, Any]) -> tuple[FailedBatches, int]:
    """Return failed operations still lacking progress and an advisory repetition count."""
    messages = req.get("messages")
    if not isinstance(messages, list):
        return (), 0
    history = list(_recent_tool_rounds(messages))
    if len(history) < 3:
        return (), 0
    actions, observations, _ = history[0]
    # A repeated batch with some unchanged results can be legitimate polling.
    # This signal is advisory only and never changes the model request.
    repeats = sum(prev == actions and any(a == b for a, b in zip(results, observations))
                  for prev, results, _ in history)
    choice = req.get("tool_choice")
    if choice and not (isinstance(choice, dict) and choice.get("type") == "auto"):
        return (), repeats
    # An agent can alternate several failing actions in any order. A successful
    # step may have changed prerequisites for all of them. A different error
    # restarts the evidence for that operation alone.
    attempts: dict[ToolBatch, tuple[list, int]] = {}
    for batch, results, failed in reversed(history):
        if not failed:
            attempts.clear()
            continue
        prior, n = attempts.get(batch, ([], 0))
        attempts[batch] = (results, n + 1 if results == prior else 1)
    return tuple(batch for batch, (_, n) in attempts.items() if n >= 3), repeats


def repeated_failure_observation(messages: list[dict[str, Any]]) -> bool:
    """Notify on the first recurrence across alternative attempts, never veto a novel action."""
    rounds = _recent_tool_rounds(messages)
    current = next(rounds, None)
    if not current or not current[2]:
        return False
    actions, results, _ = current
    names = [name for name, _ in actions]
    alternatives = {actions}
    for batch, observed, failed in rounds:
        if not failed:
            break
        if observed == results and [name for name, _ in batch] == names:
            if batch == actions:
                return False
            alternatives.add(batch)
    return len(alternatives) == 3


def matches_failed_batch(batches: FailedBatches, calls: list[dict[str, Any]]) -> bool:
    if not batches or not calls or not all(isinstance(c.get("input"), dict) for c in calls):
        return False
    return tuple(_tool_action(c.get("name", ""), c["input"]) for c in calls) in batches


def tool_loop_error() -> dict[str, Any]:
    return {"type": "error", "error": {"type": "invalid_request_error", "message": (
        "tool_loop: The same operation returned identical errors three times without progress. "
        "Mirage withheld the repeated call. Provide new instructions or fix the tool before retrying."
    )}}


class OpenAIToAnthropicStreamAdapter:
    """Incrementally converts OpenAI `/v1/chat/completions` SSE chunks to Anthropic SSE events."""

    def __init__(self, *, req_model: str = "", echo_model: str = "", failed_batch: FailedBatches = ()) -> None:
        self._buf = bytearray()
        self._failed_batch = failed_batch
        self.tool_loop = False
        self._model = echo_model or req_model
        self._lock_model = bool(echo_model)
        self._msg_id = f"msg_{uuid.uuid4().hex[:16]}"
        self._started = False
        self._finished = False
        self._active_block_type: str | None = None
        self._active_block_idx: int = -1
        self._next_block_idx: int = 0
        # Ordered tool-call slots support sequential streaming AND interleaved parallel tool calls
        # as well as split function.name chunks without emitting empty/duplicate tool_use blocks.
        self._tool_slots: list[dict[str, Any]] = []
        self._tool_index_map: dict[int, int] = {}
        self._saw_tool_use = False
        self._saw_done = False
        self._finish_reason: str | None = None
        self._usage: dict[str, int] = _openai_usage_to_anthropic(None)
        self.timings: dict[str, Any] | None = None
        self.reasoning_tokens: int | None = None
        self.mirage_spec: dict[str, Any] | None = None
        self.stream_error: str | None = None

    def _ensure_started(self, out: list[bytes]) -> None:
        if self._started:
            return
        self._started = True
        out.append(_sse_event("message_start", {
            "type": "message_start",
            "message": {
                "id": self._msg_id,
                "type": "message",
                "role": "assistant",
                "model": self._model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": dict(self._usage),
            },
        }))

    def prefill_progress(self) -> list[bytes]:
        """Keep a prefill or a withheld tool batch alive without exposing partial arguments."""
        if self._finished or self._finish_reason:
            return []
        holding = self._failed_batch and self._tool_slots
        if not holding and (self._next_block_idx or self._tool_slots):
            return []
        if self._active_block_type in ("text", "thinking"):
            kind = self._active_block_type
            return [_sse_event("content_block_delta", {
                "type": "content_block_delta", "index": self._active_block_idx,
                "delta": {"type": f"{kind}_delta", kind: ""},
            })]
        out: list[bytes] = []
        if not self._started:
            self._ensure_started(out)
        else:
            # Same empty progress update as the native frontend. No text,
            # reasoning, tool block, stop reason or generated token.
            out.append(_sse_event("message_delta", {
                "type": "message_delta",
                "delta": {"stop_reason": None, "stop_sequence": None},
                "usage": {"output_tokens": 0},
            }))
        return out

    def _close_active_block(self, out: list[bytes]) -> None:
        if self._active_block_type is not None:
            if self._active_block_type == "thinking":
                out.append(_sse_event("content_block_delta", {
                    "type": "content_block_delta",
                    "index": self._active_block_idx,
                    "delta": {"type": "signature_delta", "signature": ""},
                }))
            elif self._active_block_type.startswith("tool:"):
                try:
                    s_id = int(self._active_block_type.split(":", 1)[1])
                    if 0 <= s_id < len(self._tool_slots):
                        self._tool_slots[s_id]["closed"] = True
                except ValueError:
                    pass
            out.append(_sse_event("content_block_stop", {
                "type": "content_block_stop",
                "index": self._active_block_idx,
            }))
            self._active_block_type = None
            self._active_block_idx = -1

    def _flush_pending_tool_slots(self, out: list[bytes]) -> None:
        self._close_active_block(out)
        for slot in self._tool_slots:
            if slot["closed"]:
                continue
            if not slot["started"]:
                b_idx = self._next_block_idx
                self._next_block_idx += 1
                slot["block_idx"] = b_idx
                slot["started"] = True
                out.append(_sse_event("content_block_start", {
                    "type": "content_block_start",
                    "index": b_idx,
                    "content_block": {
                        "type": "tool_use",
                        "id": slot["id"],
                        "name": slot["name"],
                        "input": {},
                    },
                }))
            for frag in slot["pending_args"]:
                out.append(_sse_event("content_block_delta", {
                    "type": "content_block_delta",
                    "index": slot["block_idx"],
                    "delta": {"type": "input_json_delta", "partial_json": frag},
                }))
            slot["pending_args"].clear()
            slot["closed"] = True
            out.append(_sse_event("content_block_stop", {
                "type": "content_block_stop",
                "index": slot["block_idx"],
            }))

    def _ensure_block(self, btype: str, out: list[bytes]) -> int:
        if self._active_block_type == btype:
            return self._active_block_idx
        self._close_active_block(out)
        idx = self._next_block_idx
        self._next_block_idx += 1
        self._active_block_type = btype
        self._active_block_idx = idx
        if btype == "thinking":
            block = {"type": "thinking", "thinking": "", "signature": ""}
        else:
            block = {"type": "text", "text": ""}
        out.append(_sse_event("content_block_start", {
            "type": "content_block_start",
            "index": idx,
            "content_block": block,
        }))
        return idx

    def feed(self, chunk: bytes) -> list[bytes]:
        return list(self.iter_feed(chunk))

    def iter_feed(self, chunk: bytes) -> Iterator[bytes]:
        # The caller can stop at any delta. Don't consume a later [DONE] or tool
        # call in the same read before it decides whether to close this block.
        if not chunk:
            return
        self._buf.extend(chunk)
        while True:
            idx = self._buf.find(b"\n")
            if idx < 0:
                break
            raw_line = bytes(self._buf[:idx])
            del self._buf[: idx + 1]
            out: list[bytes] = []
            self._handle_line(raw_line, out)
            yield from out

    def force_finish(self, finish_reason: str = "length") -> list[bytes]:
        """Force-close the stream with an explicit stop reason (e.g. loop guard)."""
        out: list[bytes] = []
        if self._finished:
            return out
        self._buf.clear()
        self._finish_reason = finish_reason
        self._saw_done = True
        self._emit_finish(out)
        return out

    def finalize(self) -> list[bytes]:
        out: list[bytes] = []
        if self._buf:
            self._handle_line(bytes(self._buf), out)
            self._buf.clear()
        if not self._finished:
            if self._saw_done or self._finish_reason is not None:
                self._emit_finish(out)
            else:
                # Upstream closed TCP mid-stream without [DONE] or finish_reason — surface an error
                # instead of fabricating a false `end_turn` completion.
                self._finished = True
                self.stream_error = "upstream stream terminated unexpectedly"
                self._close_active_block(out)
                err_env = openai_error_to_anthropic(502, json.dumps({"error": {"message": self.stream_error}}))
                out.append(_sse_event("error", err_env))
        return out

    def _emit_finish(self, out: list[bytes]) -> None:
        if self._finished:
            return
        self._finished = True
        self._ensure_started(out)
        if self._failed_batch and self._tool_slots:
            try:
                calls = [{"name": slot["name"], "input": json.loads("".join(slot["pending_args"]) or "{}")}
                         for slot in self._tool_slots]
            except ValueError:
                calls = []  # Partial JSON cannot establish a repeated action.
            if matches_failed_batch(self._failed_batch, calls):
                self.tool_loop = True
                self._close_active_block(out)
                out.append(_sse_event("error", tool_loop_error()))
                return
        self._flush_pending_tool_slots(out)
        out.append(_sse_event("message_delta", {
            "type": "message_delta",
            "delta": {
                "stop_reason": _map_finish_reason(self._finish_reason, saw_tool_use=self._saw_tool_use),
                "stop_sequence": None,
            },
            "usage": dict(self._usage),
        }))
        out.append(_sse_event("message_stop", {"type": "message_stop"}))

    def _resolve_tool_slot(self, tc: dict[str, Any]) -> int:
        raw_idx = tc.get("index")
        tc_id = str(tc.get("id") or "")
        if raw_idx is not None:
            t_idx = int(raw_idx)
            existing = self._tool_index_map.get(t_idx)
            if existing is not None:
                slot = self._tool_slots[existing]
                # If upstream reused index=0 for a distinct non-empty tool id, open a fresh slot.
                if tc_id and slot["explicit_id"] and tc_id != slot["id"]:
                    existing = None
            if existing is not None:
                slot = self._tool_slots[existing]
                if tc_id and not slot["explicit_id"]:
                    slot["id"] = tc_id
                    slot["explicit_id"] = True
                return existing
            s_id = len(self._tool_slots)
            self._tool_slots.append({
                "id": tc_id or f"toolu_{uuid.uuid4().hex[:12]}",
                "explicit_id": bool(tc_id),
                "name": "",
                "started": False,
                "closed": False,
                "block_idx": -1,
                "pending_args": [],
            })
            self._tool_index_map[t_idx] = s_id
            return s_id

        # Upstream omitted `index`: distinct non-empty id opens a new slot; else continue last slot.
        if self._tool_slots:
            last_id = len(self._tool_slots) - 1
            last = self._tool_slots[last_id]
            if not tc_id or tc_id == last["id"]:
                return last_id
        s_id = len(self._tool_slots)
        self._tool_slots.append({
            "id": tc_id or f"toolu_{uuid.uuid4().hex[:12]}",
            "explicit_id": bool(tc_id),
            "name": "",
            "started": False,
            "closed": False,
            "block_idx": -1,
            "pending_args": [],
        })
        return s_id

    def _handle_line(self, raw_line: bytes, out: list[bytes]) -> None:
        if self._finished:
            return
        line = raw_line.strip()
        if not line:
            return
        if line.startswith(b":"):
            # Forward keep-alive pings during long prefills so Anthropic clients do not time out.
            if self._started:
                out.append(_sse_event("ping", {"type": "ping"}))
            else:
                out.append(b": keep-alive\n\n")
            return
        if not line.startswith(b"data:"):
            return
        payload = line[5:].strip()
        if not payload:
            return
        if payload == b"[DONE]":
            self._saw_done = True
            self._emit_finish(out)
            return
        try:
            obj = json.loads(payload.decode("utf-8", errors="replace"))
        except ValueError:
            return
        if not isinstance(obj, dict):
            return

        if obj.get("error"):
            err_env = openai_error_to_anthropic(502, json.dumps(obj))
            self.stream_error = str((err_env.get("error") or {}).get("message") or "upstream stream error")
            self._finished = True
            self._close_active_block(out)
            out.append(_sse_event("error", err_env))
            return

        if obj.get("model") and not self._lock_model:
            self._model = str(obj["model"])
        if obj.get("id") and not self._started:
            raw_id = str(obj["id"])
            self._msg_id = raw_id if raw_id.startswith("msg_") else f"msg_{raw_id.replace('chatcmpl-', '')}"
        if isinstance(obj.get("timings"), dict):
            self.timings = obj["timings"]
        if obj.get("usage"):
            raw_usage = obj["usage"]
            self._usage = _openai_usage_to_anthropic(raw_usage)
            details = raw_usage.get("completion_tokens_details") if isinstance(raw_usage, dict) else None
            if isinstance(details, dict) and type(details.get("reasoning_tokens")) is int:
                self.reasoning_tokens = details["reasoning_tokens"]
            if isinstance(raw_usage, dict) and isinstance(raw_usage.get("mirage_spec"), dict):
                self.mirage_spec = dict(raw_usage["mirage_spec"])

        self._ensure_started(out)

        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices:
            return
        c0 = choices[0] if isinstance(choices[0], dict) else {}
        if c0.get("finish_reason"):
            self._finish_reason = str(c0["finish_reason"])
        delta = c0.get("delta") if isinstance(c0.get("delta"), dict) else {}

        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if isinstance(reasoning, str) and reasoning:
            idx = self._ensure_block("thinking", out)
            out.append(_sse_event("content_block_delta", {
                "type": "content_block_delta",
                "index": idx,
                "delta": {"type": "thinking_delta", "thinking": reasoning},
            }))

        text = delta.get("content")
        if isinstance(text, str) and text:
            idx = self._ensure_block("text", out)
            out.append(_sse_event("content_block_delta", {
                "type": "content_block_delta",
                "index": idx,
                "delta": {"type": "text_delta", "text": text},
            }))

        tool_calls = delta.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            self._saw_tool_use = True
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                s_id = self._resolve_tool_slot(tc)
                slot = self._tool_slots[s_id]
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                fn_name = fn.get("name")
                if isinstance(fn_name, str) and fn_name and not slot["started"]:
                    if not slot["name"]:
                        slot["name"] = fn_name
                    elif fn_name != slot["name"]:
                        slot["name"] += fn_name
                partial_args = fn.get("arguments")
                has_args = isinstance(partial_args, str) and bool(partial_args)

                if slot["closed"]:
                    # Should not occur because non-active tool calls buffer until finish,
                    # but guard defensively against reopening a closed block.
                    continue

                # A client may act as soon as a tool block closes. Hold only
                # suspect batches until every call and argument has arrived.
                can_stream_now = not self._failed_batch and (
                    (slot["started"] or (bool(slot["name"]) and has_args))
                    and (
                        self._active_block_type is None
                        or not self._active_block_type.startswith("tool:")
                        or self._active_block_type == f"tool:{s_id}"
                    )
                )
                if can_stream_now:
                    if not slot["started"]:
                        self._close_active_block(out)
                        b_idx = self._next_block_idx
                        self._next_block_idx += 1
                        slot["block_idx"] = b_idx
                        slot["started"] = True
                        self._active_block_type = f"tool:{s_id}"
                        self._active_block_idx = b_idx
                        out.append(_sse_event("content_block_start", {
                            "type": "content_block_start",
                            "index": b_idx,
                            "content_block": {
                                "type": "tool_use",
                                "id": slot["id"],
                                "name": slot["name"],
                                "input": {},
                            },
                        }))
                        for frag in slot["pending_args"]:
                            out.append(_sse_event("content_block_delta", {
                                "type": "content_block_delta",
                                "index": b_idx,
                                "delta": {"type": "input_json_delta", "partial_json": frag},
                            }))
                        slot["pending_args"].clear()
                    if has_args:
                        out.append(_sse_event("content_block_delta", {
                            "type": "content_block_delta",
                            "index": slot["block_idx"],
                            "delta": {"type": "input_json_delta", "partial_json": partial_args},
                        }))
                elif has_args:
                    slot["pending_args"].append(partial_args)
