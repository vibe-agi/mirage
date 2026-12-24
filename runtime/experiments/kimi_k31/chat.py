"""Kimi XTML chat format and incremental response parser."""

from __future__ import annotations

import codecs
import itertools
import json
import re
import uuid

from tokenizer import BOS, CLOSE, END, OPEN, SEP
from vision import Images


class OutputError(RuntimeError):
    """Malformed output from the model, distinct from invalid client data."""


def reject_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def tool_results(group, previous):
    by_id = {}
    for i, call in enumerate(previous):
        if call.get("id") is not None:
            by_id.setdefault(str(call["id"]), i)
    rows = list(group)
    ids = (msg.get("tool_call_id", msg.get("id")) for msg in rows)
    indices = [by_id.get(str(cid)) if cid is not None else None for cid in ids]
    used = {i for i in indices if i is not None}
    if len(used) != sum(i is not None for i in indices):
        raise ValueError("duplicate tool result")
    if None in indices:
        return rows
    # Call IDs determine the name and order. XTML numbers the results that
    # actually exist, even when only a subset of parallel calls has returned.
    return [dict(msg, tool=previous[i]["function"]["name"]) for i, msg in sorted(zip(indices, rows))]


def compact(obj):
    return json.dumps(
        obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )


def arg_type(x):
    return {
        str: "string",
        int: "number",
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object",
        type(None): "null",
    }[type(x)]


def arguments(obj):
    """Preserve the literal spelling of non-string values in OpenAI history."""
    if obj is None or obj == "":
        return
    if isinstance(obj, dict):
        for name, value in obj.items():
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)
            yield name, arg_type(value), text
        return
    if not isinstance(obj, str):
        raise TypeError("expected object for tool arguments")
    decoder = json.JSONDecoder(parse_constant=reject_constant)
    whitespace = re.compile(r"[ \t\r\n]*")
    pos = whitespace.match(obj).end()
    if not obj.startswith("{", pos):
        raise ValueError("expected JSON object for tool arguments")
    pos = whitespace.match(obj, pos + 1).end()
    if not obj.startswith("}", pos):
        while True:
            name, end = decoder.raw_decode(obj, pos)
            pos = whitespace.match(obj, end).end()
            if not isinstance(name, str) or not obj.startswith(":", pos):
                raise ValueError("invalid tool argument key")
            start = whitespace.match(obj, pos + 1).end()
            value, end = decoder.raw_decode(obj, start)
            yield name, arg_type(value), value if isinstance(value, str) else obj[start:end]
            pos = whitespace.match(obj, end).end()
            if not obj.startswith(",", pos):
                break
            pos = whitespace.match(obj, pos + 1).end()
    if not obj.startswith("}", pos) or whitespace.match(obj, pos + 1).end() != len(obj):
        raise ValueError("invalid tool argument object")


def escape(value):
    return str(value).replace("&", "&amp;").replace('"', "&quot;")


class Prompt:
    def __init__(self, tokenizer, request, vision=None, *, prepare_images=True):
        self.tokenizer = tokenizer
        self.ids = []
        self.images = Images(vision, prepare=prepare_images)
        self.marks = []
        kwargs = request.get("chat_template_kwargs") or {}
        effort = kwargs.get("thinking_effort", request.get("reasoning_effort"))
        self.thinking = bool(kwargs.get("enable_thinking", effort is not None))
        preserve_history = kwargs.get("preserve_history_thinking")
        if preserve_history is not None and not isinstance(preserve_history, bool):
            raise ValueError("preserve_history_thinking must be a boolean")
        constrained_json = kwargs.get("constrained_json")
        if constrained_json is not None and not isinstance(constrained_json, bool):
            raise ValueError("constrained_json must be a boolean")
        ephemeral_tail = kwargs.get("ephemeral_tail")
        if ephemeral_tail is not None and not isinstance(ephemeral_tail, bool):
            raise ValueError("ephemeral_tail must be a boolean")
        self.ephemeral_tail = bool(ephemeral_tail)
        self.ephemeral_mark = None
        self.history_thinking = self.thinking if preserve_history is None else preserve_history
        if not isinstance(request.get("parallel_tool_calls", True), bool):
            raise ValueError("parallel_tool_calls must be a boolean")
        tools = request.get("tools") or []
        choice = request.get("tool_choice")
        target = None
        if isinstance(choice, dict):
            target = choice["function"]["name"]
            if not any(t["function"]["name"] == target for t in tools):
                raise ValueError("tool_choice names an unavailable function")
            choice = "required"
        if tools:
            self.system(
                "tool-declare",
                "# Tools\nHere are the available tools, described in JSONSchema.\n\n"
                + "```json\n"
                + compact(tools)
                + "\n```",
            )
        if self.thinking:
            if effort is None:
                effort = "max"
            if effort not in ("low", "high", "max"):
                raise ValueError("Kimi reasoning_effort must be low, high or max")
            self.system(
                "thinking-effort",
                "`thinking_effort` guides on how much to think in your thinking channel (not including the response channel), "
                "supported values include `low`, `medium`, `high`, and `max`.\n"
                f"Now the system is invoked with `thinking_effort={effort}`.",
            )
        messages = request["messages"]
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a nonempty list")
        prev = []
        result_index = 0
        leading = True
        total_messages = len(messages)
        msg_idx = 0
        for role, group in itertools.groupby(messages, key=lambda msg: msg["role"]):
            if role == "developer":
                role = "system"
            if role == "tool":
                group = tool_results(group, prev)
            for msg in group:
                if self.ephemeral_tail and msg_idx == total_messages - 1 and msg_idx > 0:
                    self.ephemeral_mark = len(self.ids)
                msg_idx += 1
                if role == "system" and msg.get("tools"):
                    self.system(
                        "tool-declare",
                        "## New Tools Available\n"
                        "The system dynamically extends the toolset via lazy-loading.\n"
                        "You have access to all existing and extended tools.\n"
                        "Here are the specs for the extended tools.\n\n"
                        "```json\n" + compact(msg["tools"]) + "\n```",
                        mark=False,
                    )
                    continue
                attrs = {"role": role}
                if role == "tool":
                    name = msg.get("tool") or msg.get("name")
                    if not name and result_index < len(prev):
                        name = prev[result_index]["function"]["name"]
                    if not name:
                        raise ValueError("tool result without a matching function")
                    result_index += 1
                    attrs.update(tool=name, index=result_index)
                elif role not in ("assistant", "system", "user"):
                    raise ValueError("invalid message role")
                elif msg.get("name"):
                    attrs["name"] = msg["name"]
                self.open("message", **attrs)
                if role == "assistant":
                    prev = msg.get("tool_calls") or []
                    result_index = 0
                    if self.history_thinking:
                        self.open("think")
                        self.text(
                            msg.get("reasoning_content") or msg.get("reasoning") or ""
                        )
                        self.close("think")
                    self.open("response")
                    self.content(msg.get("content"))
                    self.close("response")
                    if prev:
                        self.calls(prev)
                else:
                    self.content(msg.get("content"))
                self.end()
                # Claude Code also appends an environment message *after*
                # the user turn. Its boundary cannot serve a different user input.
                leading = leading and role == "system"
                if leading:
                    self.marks = self.marks[: int(bool(tools))] + [len(self.ids)]
        if choice in ("none", "required"):
            task = "call tools" if choice == "required" else "NOT call any tools"
            self.system(
                "tool-choice",
                f"The system is invoked with `tool_choice={choice}`.\nYou MUST {task} in the next message.",
            )
        fmt = request.get("response_format") or {}
        if fmt.get("type") in ("json_object", "json_schema"):
            kind = fmt["type"]
            body = f"The system is invoked with `response_format={kind}`.\nYour response must be raw JSON data without markdown code blocks ("
            body += "```json) or any additional formatting."
            if kind == "json_schema":
                schema = fmt["json_schema"]
                body += (
                    "\nThe JSON data must match the following schema:\n```json\n"
                    + compact(schema.get("schema", schema.get("json_schema", schema)))
                    + "\n```"
                )
            self.system("response-format", body)
        self.open("message", role="assistant")
        self.open("think" if self.thinking else "response")
        self.tool_start = len(self.ids)
        if choice == "required":
            if not tools:
                raise ValueError("tool_choice requires a function")
            if not self.thinking:
                # Match an assistant turn with an empty response and a tool
                # call. Only preselect the name if the client left one choice.
                self.close("response")
                self.open("tools")
                if target or len(tools) == 1:
                    fn = next(t["function"] for t in tools if not target or t["function"]["name"] == target)
                    self.open("call", tool=fn["name"], index=1)
                    # A forced call can close immediately, producing {}. With
                    # exactly one mandatory scalar, its tag is already known.
                    # Leave the entire value and optional arguments to the model.
                    schema = fn.get("parameters")
                    if isinstance(schema, dict):
                        required = schema.get("required")
                        props = schema.get("properties")
                        if isinstance(required, list) and len(required) == 1 and isinstance(props, dict):
                            key = required[0]
                            spec = props.get(key) if isinstance(key, str) else None
                            kind = spec.get("type") if isinstance(spec, dict) else None
                            if kind in ("integer", "number", "string", "boolean"):
                                self.open("argument", key=key, type="number" if kind == "integer" else kind)

    def reply(self, stops):
        parser = Reply(self.tokenizer, self.thinking, stops)
        for tok in self.ids[self.tool_start :]:
            parser.push(tok)
        return parser

    def text(self, value):
        self.ids.extend(self.tokenizer.encode(value))

    def open(self, tag, **attrs):
        self.ids.append(OPEN)
        self.text(tag)
        for k, v in attrs.items():
            for piece in (" " + k, '="', escape(v), '"'):
                self.text(piece)
        self.ids.append(SEP)

    def close(self, tag):
        self.ids.append(CLOSE)
        self.text(tag)
        self.ids.append(SEP)

    def end(self):
        self.close("message")
        self.ids.append(END)

    def system(self, kind, body, *, mark=True):
        self.open("message", role="system", type=kind)
        self.text(body)
        self.end()
        if mark and kind in ("tool-declare", "thinking-effort"):
            self.marks.append(len(self.ids))

    def content(self, value):
        if isinstance(value, str):
            self.text(value)
        elif value is not None:
            run = []
            for part in value:
                if part["type"] in ("image", "image_url"):
                    if run:
                        self.text("".join(run))
                        run.clear()
                    self.ids.extend(self.images.add(part, self.tokenizer))
                elif part["type"] in ("text", "input_text"):
                    run.append(part["text"])
                else:
                    raise ValueError("unsupported content block")
            if run:
                self.text("".join(run))

    def calls(self, calls):
        self.open("tools")
        for j, call in enumerate(calls, 1):
            fn = call["function"]
            self.open("call", tool=fn["name"], index=j)
            for name, kind, value in arguments(fn.get("arguments")):
                self.open("argument", key=name, type=kind)
                self.text(value)
                self.close("argument")
            self.close("call")
        self.close("tools")


class Reply:
    """Only token IDs delimit tags. Quoted text cannot create a tool call."""

    def __init__(self, tokenizer, thinking=False, stops=()):
        self.tok = tokenizer
        self.channel = "think" if thinking else "response"
        self.pending = ""
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.tag = None
        self.control = None
        self.call = None
        self.argument = None
        self.raw = []
        self.stops = [s for s in stops if s]
        self.stopped = False
        self.calls = 0

    def _text(self, s, final=False):
        if self.channel == "think":
            return {"reasoning_content": s} if s else {}
        if self.channel == "response":
            buf = self.pending + s
            self.pending = ""
            hit = min(
                (buf.index(stop) for stop in self.stops if stop in buf), default=None
            )
            if hit is not None:
                self.stopped = True
                buf = buf[:hit]
            elif not final and self.stops:
                keep = max(
                    (
                        i
                        for stop in self.stops
                        for i in range(1, min(len(stop), len(buf) + 1))
                        if buf.endswith(stop[:i])
                    ),
                    default=0,
                )
                if keep:
                    buf, self.pending = buf[:-keep], buf[-keep:]
            return {"content": buf} if buf else {}
        if self.argument is not None:
            self.raw.append(s)
        return {}

    def finish(self):
        return self._text(self.decoder.decode(b"", final=True), True)

    def push(self, tok):
        if tok in (OPEN, CLOSE):
            self.control = tok
            self.tag = bytearray()
            delta = self.finish()
            self.decoder.reset()
            return delta
        if self.tag is not None:
            if tok == SEP:
                body = self.tag.decode("utf-8", errors="replace")
                self.tag = None
                name = body.split(" ", 1)[0]
                attrs = {
                    k: v.replace("&quot;", '"').replace("&amp;", "&")
                    for k, v in re.findall(r'(\w+)="([^"]*)"', body)
                }
                try:
                    if "\ufffd" in body and name in ("call", "argument", "json"):
                        raise ValueError("invalid tool tag")
                    return self._handle(name, attrs)
                except (
                    KeyError,
                    ValueError,
                    TypeError,
                    RecursionError,
                    OverflowError,
                ) as e:
                    raise OutputError("malformed Kimi tool output") from e
            if 0 <= tok < BOS:
                self.tag.extend(self.tok.pieces[tok])
            return {}
        if 0 <= tok < BOS:
            return self._text(self.decoder.decode(self.tok.pieces[tok]))
        return {}

    def _handle(self, name, attrs):
        if self.control == OPEN:
            if name in ("response", "think"):
                self.channel = name
            elif name == "tools":
                self.channel = None
            elif name == "call":
                if self.call or not attrs.get("tool"):
                    raise OutputError("missing or nested tool call")
                self.channel = None
                self.call = (attrs["tool"], {})
            elif name in ("argument", "json"):
                if (
                    not self.call
                    or self.argument is not None
                    or (name == "argument" and "key" not in attrs)
                ):
                    raise OutputError("invalid tool argument")
                self.argument = attrs
                self.raw = []
        elif name in ("response", "think"):
            self.channel = None
        elif name in ("argument", "json") and self.argument is not None and self.call:
            raw = "".join(self.raw)
            if name == "json":
                value = json.loads(raw, parse_constant=reject_constant)
                if not isinstance(value, dict):
                    raise ValueError("expected tool argument object")
                self.call[1].update(value)
            else:
                value = (
                    raw
                    if self.argument.get("type") == "string"
                    else json.loads(raw, parse_constant=reject_constant)
                )
                self.call[1][self.argument["key"]] = value
            self.argument = None
        elif name == "call" and self.call:
            if self.argument is not None:
                raise OutputError("unterminated tool argument")
            fn, args = self.call
            encoded = json.dumps(args, ensure_ascii=False, allow_nan=False)
            self.call = None
            self.calls += 1
            return {
                "tool_calls": [
                    {
                        "index": self.calls - 1,
                        "type": "function",
                        "id": "call_" + uuid.uuid4().hex[:16],
                        "function": {
                            "name": fn,
                            "arguments": encoded,
                        },
                    }
                ]
            }
        return {}
