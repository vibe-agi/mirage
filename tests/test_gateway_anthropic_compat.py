"""Tests for Anthropic /v1/messages <-> OpenAI /v1/chat/completions gateway translation
and dgpp-serve EXL3 recipe registration / Rule-H admission.
"""
from __future__ import annotations

import http.client
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

TP4_DIR = Path(__file__).resolve().parents[1] / "runtime" / "experiments" / "deepseek_v41" / "tp4"
if str(TP4_DIR) not in sys.path:
    sys.path.insert(0, str(TP4_DIR))

from miraged.anthropic_compat import (  # noqa: E402
    OpenAIToAnthropicStreamAdapter,
    anthropic_to_openai_request,
    estimate_anthropic_input_tokens,
    openai_error_to_anthropic,
    openai_to_anthropic_response,
)
from miraged.config import load_cluster  # noqa: E402
from miraged.daemon import MirageDaemon  # noqa: E402
from miraged.gateway import make_gateway_server  # noqa: E402
from miraged.telemetry import HealthPoller, evaluate_alerts, extract_prometheus_serving, parse_prometheus  # noqa: E402

CLUSTER_JSON = TP4_DIR / "ops" / "cluster.example.json"
UPSTREAM_KEY = "sk-dgpp-internal-test"


def _start_openai_only_upstream() -> tuple[ThreadingHTTPServer, list[tuple[str, dict[str, Any]]], str]:
    seen: list[tuple[str, dict[str, Any]]] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length) if length else b"{}"
            body = json.loads(raw.decode("utf-8"))
            seen.append((self.path, body))

            if self.path == "/v1/chat/completions/count_tokens":
                out = b'{"input_tokens":101}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
                return

            if self.path != "/v1/chat/completions":
                out = json.dumps({"error": {"message": "not found"}}).encode("utf-8")
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(out)
                return

            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()

                def emit(obj: dict[str, Any] | str) -> None:
                    line = f"data: {obj}\n\n" if isinstance(obj, str) else f"data: {json.dumps(obj)}\n\n"
                    b = line.encode("utf-8")
                    self.wfile.write(f"{len(b):x}\r\n".encode("ascii") + b + b"\r\n")
                    self.wfile.flush()

                if body.get("messages", [{}])[-1].get("role") == "tool":
                    emit({"choices": [{"delta": {"tool_calls": [
                        {"index": 0, "id": "new-call", "function": {"name": "get_weather", "arguments": '{"city":'}}]}}]})
                    emit({"choices": [{"delta": {"tool_calls": [
                        {"index": 0, "function": {"arguments": '"Tokyo"}'}}]}, "finish_reason": "tool_calls"}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 12}})
                    emit("[DONE]")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                    return
                time.sleep(0.02)
                emit({
                    "id": "chatcmpl-ergo-1",
                    "model": "ergo-uncensored-exl3-3.08bpw",
                    "choices": [{"index": 0, "delta": {"reasoning_content": "Let me think."}, "finish_reason": None}],
                })
                time.sleep(0.01)
                for piece in ("Answer: ", "42"):
                    emit({
                        "id": "chatcmpl-ergo-1",
                        "model": "ergo-uncensored-exl3-3.08bpw",
                        "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                    })
                    time.sleep(0.01)
                emit({
                    "id": "chatcmpl-ergo-1",
                    "model": "ergo-uncensored-exl3-3.08bpw",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 1000,
                        "completion_tokens": 24,
                        "prompt_tokens_details": {"cached_tokens": 400},
                    },
                })
                emit("[DONE]")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                return

            out = json.dumps({
                "id": "chatcmpl-ergo-2",
                "model": "ergo-uncensored-exl3-3.08bpw",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "Step 1",
                        "content": "Done",
                        "tool_calls": [{
                            "id": "call_abc",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'},
                        }],
                    },
                    "finish_reason": "tool_calls",
                }],
                "usage": {
                    "prompt_tokens": 250,
                    "completion_tokens": 18,
                    "prompt_tokens_details": {"cached_tokens": 50},
                },
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen, f"127.0.0.1:{srv.server_address[1]}"


def _post(port: int, path: str, body: dict[str, Any], token: str, *,
          session: str = "") -> tuple[int, dict[str, str], bytes]:
    raw = json.dumps(body).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request(
        "POST",
        path,
        body=raw,
        headers={
            "Content-Type": "application/json",
            "Content-Length": str(len(raw)),
            "x-api-key": token,
            **({"X-Claude-Code-Session-Id": session} if session else {}),
        },
    )
    resp = conn.getresponse()
    data = resp.read()
    hdrs = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, hdrs, data


def test_attribution_only_removed_at_system_start():
    line = "x-anthropic-billing-header: cc_version=2.1; cc_entrypoint=cli; cch=aaaa;"
    user = {"role": "user", "content": line}
    req = {"system": line + "\r\n  Instructions.\n" + line, "messages": [user]}
    plain = {**req, "system": "  Instructions.\n" + line}
    assert anthropic_to_openai_request(req) == anthropic_to_openai_request(plain)
    assert anthropic_to_openai_request(req)["messages"][-1] == user
    assert estimate_anthropic_input_tokens(req) == estimate_anthropic_input_tokens(plain)
    assert req["system"].startswith(line)


def test_anthropic_translation_helpers():
    oai = anthropic_to_openai_request({
        "model": "ergo-uncensored-exl3-3.08bpw",
        "system": [{"type": "text", "text": "Be concise."}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Weather?"}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "tu_1", "name": "weather", "input": {"city": "NYC"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": "Sunny"},
                ],
            },
        ],
        "max_tokens": 128,
        "stop_sequences": ["END"],
        "tools": [{"name": "weather", "description": "Get weather", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "any"},
        "stream": True,
    })
    assert oai["messages"][0] == {"role": "system", "content": "Be concise."}
    assert oai["messages"][2]["tool_calls"][0]["function"]["name"] == "weather"
    assert oai["messages"][3] == {"role": "tool", "tool_call_id": "tu_1", "content": "Sunny"}
    assert oai["stop"] == ["END"]
    assert oai["tool_choice"] == "required"
    assert oai["stream_options"] == {"include_usage": True}

    anth = openai_to_anthropic_response({
        "id": "chatcmpl-9",
        "model": "ergo-uncensored-exl3-3.08bpw",
        "choices": [{
            "message": {"role": "assistant", "reasoning_content": "Hmm", "content": "Hi"},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 25}},
    })
    assert anth["type"] == "message"
    assert anth["stop_reason"] == "end_turn"
    assert anth["content"] == [{"type": "thinking", "thinking": "Hmm", "signature": ""}, {"type": "text", "text": "Hi"}]
    assert anth["usage"]["input_tokens"] == 75
    assert anth["usage"]["cache_read_input_tokens"] == 25
    assert anth["usage"]["output_tokens"] == 10

    # Attribution header with optional trailing semicolon and hyphen/digit keys is stripped cleanly.
    stripped = anthropic_to_openai_request({
        "model": "ergo",
        "system": [
            {
                "type": "text",
                "text": "x-anthropic-billing-header: cc_version=2.1.104; cch=abc123; cc-entrypoint=cli2\nBe concise.",
            }
        ],
        "messages": [{"role": "user", "content": "hi"}],
    })
    assert stripped["messages"][0] == {"role": "system", "content": "Be concise."}


def _failed_history(names=("get_weather",)):
    history = [{"role": "user", "content": "check the station"}]
    for i, name in enumerate(names * 3):
        history += [
            {"role": "assistant", "content": [
                {"type": "text", "text": f"Attempt {i}"},
                {"type": "tool_use", "name": name, "id": str(i), "input": {"city": "Tokyo"}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": str(i), "is_error": True, "content": "station unavailable"},
            ]},
        ]
    return history


def test_client_describes_only_entry_into_a_failed_cycle(tmp_path):
    import runpy
    hook = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/mirage_tool_feedback.py"))
    history = _failed_history()
    path = tmp_path / "synthetic.jsonl"
    event = dict(hook_event_name="PostToolUseFailure", transcript_path=str(path), prompt_id="p",
                 tool_use_id="2", tool_name="get_weather", tool_input={"city": "Tokyo"}, error="station unavailable")

    def run(rows, **changes):
        with path.open("w") as f:
            for m in rows:
                print(json.dumps(dict(type=m["role"], message=m, promptId="p")), file=f)
        return hook["failure_context"]({**event, **changes})

    for tail in (history[:-2], history[:-1], history):
        result = run(tail)
        assert result["hookSpecificOutput"]["additionalContext"] == hook["RECOVERY"]
        assert "Tokyo" not in json.dumps(result)
    assert not run(history[:-2], error="different observation")
    assert not run(history[:-2], tool_input={"city": "Osaka"})
    assert not run(history[:-2], is_interrupt=True)
    assert run(history, tool_use_id="3")["continue"] is False
    assert not run(history, tool_use_id="3", error="new observation")
    variants = _bash_failures(["false", "exit 2", "exit 3"])
    notice = run(variants[:-2], tool_name="Bash", tool_input=variants[-2]["content"][0]["input"],
                 tool_use_id="call_2", error="Exit code 1")
    assert notice and notice["hookSpecificOutput"]["additionalContext"] == hook["REPEATED_OBSERVATION"]
    assert hook["REPEATED_OBSERVATION"] != hook["RECOVERY"]
    assert not run(variants, hook_event_name="PreToolUse", tool_name="Bash", tool_use_id="call_3",
                   tool_input={"command": "another action"})
    assert not run(history[:-2] + [{"role": "user", "content": "Try again"}])
    history[2]["content"][0]["is_error"] = False
    assert not run(history)


def _bash_failures(commands):
    history = []
    for i, command in enumerate(commands):
        cid = f"call_{i}"
        history.extend([
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": cid, "name": "Bash",
                 "input": {"command": command, "description": f"attempt {i}", "timeout": 1000}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": cid, "content": "Exit code 1", "is_error": True}]},
        ])
    return history


def test_execution_identity_and_progress_boundaries():
    from miraged.anthropic_compat import matches_failed_batch, tool_history

    messages = _bash_failures(["false", "exit 2", "false", "exit 3", "false"])
    req = {"messages": messages}
    original = json.dumps(req)
    failed, repeats = tool_history(req)
    call = {"name": "Bash", "input": {"command": "false", "description": "new wording", "timeout": 1000}}
    assert repeats == 3 and matches_failed_batch(failed, [call])
    assert json.dumps(req) == original
    messages.append({"role": "system", "content": "Feedback from the client"})
    assert matches_failed_batch(tool_history(req)[0], [call])
    assert not matches_failed_batch(failed, [call, call])
    for change in ({"command": "true"}, {"timeout": 1100}, {"run_in_background": True}):
        assert not matches_failed_batch(failed, [dict(call, input={**call["input"], **change})])
    messages[3]["content"][0]["is_error"] = False
    assert not tool_history(req)[0]
    for name in ("Bash", "mcp__example__Bash"):
        history = _bash_failures(["false"] * 3)
        for msg in history[::2]:
            msg["content"][0]["name"] = name
        failed, _ = tool_history({"messages": history})
        assert bool(failed) == (name == "Bash")


def test_client_stops_before_reexecuting_a_failed_command(tmp_path):
    import runpy
    hook = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/mirage_tool_feedback.py"))
    history = _bash_failures(["false"] * 4)
    path = tmp_path / "synthetic.jsonl"
    path.write_text("".join(json.dumps(dict(type=m["role"], message=m, promptId="p")) + "\n"
                            for m in history[:-1]))
    event = dict(hook_event_name="PreToolUse", transcript_path=str(path), prompt_id="p",
                 tool_use_id="call_3", tool_name="Bash", tool_input=history[-2]["content"][0]["input"])
    stop = hook["failure_context"](event)
    assert stop["continue"] is False and "stopReason" in stop
    assert stop["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert "attempt" not in stop["stopReason"]
    assert not hook["failure_context"](dict(event, prompt_id="another"))
    assert not hook["failure_context"](dict(event, tool_input={"command": "true"}))


def test_client_feedback_for_successes_requires_a_stalled_action_and_observation(tmp_path):
    import runpy
    hook = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/mirage_tool_feedback.py"))
    path = tmp_path / "progress.jsonl"
    event = dict(hook_event_name="PreToolUse", transcript_path=str(path), prompt_id="p",
                 tool_use_id="next", tool_name="Bash", tool_input={"command": "read", "timeout": 1000})

    def run(count, *, reported=False, decision="recheck", change=None, **changes):
        rows = []
        for i, msg in enumerate(_bash_failures(["read"] * count)):
            if msg["role"] == "assistant" and decision:
                rows.append(dict(type="assistant", message=dict(role="assistant", content=[
                    {"type": "thinking", "thinking": decision, "signature": str(i)}])))
            if msg["role"] == "user":
                msg["content"][0].update(is_error=False, content="stable")
                if i == 7 and reported:
                    rows.append(dict(type="attachment", attachment=dict(type="hook_additional_context",
                        content=[hook["PROGRESS"]], hookEvent="PreToolUse", toolUseID="call_3")))
            rows.append(dict(type=msg["role"], message=msg, promptId="p"))
        if change:
            change(rows)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return hook["failure_context"]({**event, **changes})

    assert not run(2)
    assert not run(3, decision="")
    assert not run(3, change=lambda rows: rows[-3]["message"]["content"][0].update(thinking="new"))
    assert not run(8, decision="")
    notice = run(3)
    assert notice == {"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": hook["PROGRESS"]}}
    assert not run(3, prompt_id="new")
    assert not run(3, tool_input=dict(event["tool_input"], timeout=2000))
    assert not run(3, change=lambda rows: rows[-1]["message"]["content"][0].update(content="changed"))
    assert not run(3, change=lambda rows: rows[-1]["message"]["content"][0].update(tool_use_id="missing"))
    assert not run(3, change=lambda rows: rows[-1]["message"]["content"][0].update(is_error=True))
    assert not run(3, change=lambda rows: rows.append(dict(type="user", message=dict(role="user", content="again"))))
    assert not run(5, reported=True)
    assert not run(6, reported=True, decision="")  # plain successful polling
    assert not run(6, reported=True, change=lambda rows: rows[-3]["message"]["content"][0].update(thinking="new"))
    assert not run(6, reported=True, change=lambda rows: rows[-1]["message"]["content"][0].update(content="changed"))
    # A session started before feedback was installed gets a chance to recover.
    assert run(8)["hookSpecificOutput"]["additionalContext"] == hook["PROGRESS"]
    stop = run(6, reported=True)
    assert stop["continue"] is False and stop["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert "错误" not in stop["stopReason"] and "recheck" not in json.dumps(stop)


def test_recurring_failures_inform_recovery_without_blocking_alternative_actions():
    from miraged.anthropic_compat import matches_failed_batch, repeated_failure_observation, tool_history

    history = _bash_failures([f"check {i}" for i in range(12)])
    # Changing the action and a couple of successful probes used to reset
    # the loop even though we kept getting the same error back.
    for n, outcome in enumerate(("a", "a", "b", "c", "d", None, "c", None, "c", "c", "c", "a")):
        history[2 * n + 1]["content"][0].update(is_error=outcome is not None, content=outcome or "ok")
    req = dict(messages=history)
    candidate = [{"name": "Bash", "input": {"command": "check 12", "timeout": 1000}}]
    failed, _ = tool_history(req)
    assert not matches_failed_batch(failed, candidate)
    assert not repeated_failure_observation(history[:-4])
    assert repeated_failure_observation(history[:-2])
    assert not repeated_failure_observation(history)
    assert not matches_failed_batch(failed, [{"name": "Read", "input": {"file_path": "help"}}])
    assert not tool_history(dict(req, tool_choice={"type": "any"}))[0]
    assert not tool_history(dict(messages=history + [{"role": "user", "content": "Try again"}]))[0]
    for i, result in enumerate(history[1::2]):
        result["content"][0]["content"] = f"new information {i}"
    assert not tool_history(req)[0]
    assert not repeated_failure_observation(history[:-2])


def test_tool_cycles_require_matching_calls_and_explicit_failures():
    from miraged.anthropic_compat import tool_history

    def check(history):
        return tool_history({"messages": history})[0]

    assert not check(_failed_history()[:-2])
    assert check(_failed_history())
    assert {b[0][0] for b in check(_failed_history(("get_weather", "read_sensor")))} == {"get_weather", "read_sensor"}
    for key, value in (("is_error", False), ("is_error", "true"), ("content", "a new error"),
                       ("tool_use_id", "unknown")):
        history = _failed_history()
        history[-1]["content"][0][key] = value
        assert not check(history)
    history = _failed_history()
    history[-1]["content"].append({"type": "text", "text": "I fixed the service, retry."})
    assert not check(history)
    history = _failed_history()
    history[-2]["content"][-1]["input"] = {"city": "Osaka"}
    assert not check(history)
    assert not tool_history({"messages": _failed_history(), "tool_choice": {"type": "tool", "name": "get_weather"}})[0]


def test_tool_polling_only_warns_for_unchanged_observations():
    from miraged.anthropic_compat import tool_history

    messages = _failed_history()
    for i in range(3):
        messages[1 + 2*i]["content"].append({
            "type": "tool_use", "id": f"other{i}", "name": "check_progress", "input": {"job": 1},
        })
        results = messages[2 + 2*i]["content"]
        results[0].update(content="ready", is_error=False)
        results.insert(0, {"type": "tool_result", "tool_use_id": f"other{i}", "content": f"progress {i}"})
    assert tool_history({"messages": messages}) == ((), 3)
    for i in range(3):
        messages[2 + 2*i]["content"][1]["content"] = f"station {i}"
    assert tool_history({"messages": messages}) == ((), 1)


def test_failed_tool_candidate_waits_for_complete_arguments_and_all_calls():
    from miraged.anthropic_compat import tool_history
    batch, _ = tool_history({"messages": _failed_history()})

    def event(delta, finish=None):
        return b"data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": finish}]}).encode() + b"\n\n"

    def tool(i, fragment, name=""):
        return event({"tool_calls": [{"index": i, "function": {"name": name, "arguments": fragment}}]})

    for suffix, extra, block in (("Tokyo", False, True), ("Paris", False, False), ("Tokyo", True, False)):
        adapter = OpenAIToAnthropicStreamAdapter(failed_batch=batch)
        start = adapter.feed(event({"content": "progress"}) + tool(0, '{"city":', "get_weather"))
        assert b"progress" in b"".join(start) and b"tool_use" not in b"".join(start)
        raw = tool(0, '"' + suffix + '"}')
        if extra:
            raw += tool(1, "{}", "other")
        raw += event({}, "tool_calls") + b"data: [DONE]\n\n"
        end = b"".join(ev for b in raw for ev in adapter.iter_feed(bytes([b])))
        assert adapter.tool_loop == block
        if block:
            assert b"tool_loop" in end and b"tool_use" not in end and b"message_stop" not in end
            assert b"input_json_delta" not in end
        else:
            assert b"message_stop" in end and suffix.encode() in end and b"tool_loop" not in end
            assert end.count(b'"type":"tool_use"') == 1 + int(extra)


def test_gateway_anthropic_fallback_streaming_and_non_streaming(tmp_path: Path):
    up_srv, seen, up_addr = _start_openai_only_upstream()
    cluster = load_cluster(str(CLUSTER_JSON))
    daemon = MirageDaemon(
        cluster=cluster,
        db_path=str(tmp_path / "miraged.db"),
        log_dir=str(tmp_path / "logs"),
        collect=False,
        control_enabled=True,
        start_background=False,
    )
    gw_srv, gw = make_gateway_server(
        daemon,
        "127.0.0.1",
        0,
        upstream=up_addr,
        upstream_key=UPSTREAM_KEY,
    )
    threading.Thread(target=gw_srv.serve_forever, daemon=True).start()
    try:
        tok = "sk-mirage-claude-compat-test"
        daemon.tenants.register_tenant(tenant_id="claude-user", label="Claude User", raw_token=tok)

        # 1. count_tokens fallback on 404
        code, hdrs, raw = _post(
            gw.listen_port,
            "/v1/messages/count_tokens",
            {"model": "ergo-uncensored-exl3-3.08bpw", "messages": [{"role": "user", "content": "hello world"}]},
            tok,
        )
        assert code == 200
        assert json.loads(raw)["input_tokens"] >= 1
        assert hdrs.get("x-mirage-compat") == "anthropic-estimate"

        # 2. Non-streaming /v1/messages fallback -> /v1/chat/completions
        code, hdrs, raw = _post(
            gw.listen_port,
            "/v1/messages",
            {
                "model": "ergo-uncensored-exl3-3.08bpw",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "Check Tokyo weather"}],
            },
            tok,
        )
        assert code == 200
        assert hdrs.get("x-mirage-compat") == "anthropic-to-openai"
        doc = json.loads(raw)
        assert doc["type"] == "message"
        assert doc["stop_reason"] == "tool_use"
        assert doc["content"][0] == {"type": "thinking", "thinking": "Step 1", "signature": ""}
        assert doc["content"][1] == {"type": "text", "text": "Done"}
        assert doc["content"][2]["type"] == "tool_use"
        assert doc["content"][2]["input"] == {"city": "Tokyo"}
        assert doc["usage"]["input_tokens"] == 200
        assert doc["usage"]["cache_read_input_tokens"] == 50
        assert doc["usage"]["output_tokens"] == 18

        # 3. Streaming /v1/messages fallback -> Anthropic SSE + exact tenant analytics
        code, hdrs, raw = _post(
            gw.listen_port,
            "/v1/messages",
            {
                "model": "ergo-uncensored-exl3-3.08bpw",
                "max_tokens": 64,
                "stream": True,
                "messages": [{"role": "user", "content": "What is 6*7?"}],
            },
            tok,
        )
        assert code == 200
        assert hdrs.get("x-mirage-compat") == "anthropic-to-openai"
        text = raw.decode("utf-8")
        assert "event: message_start" in text
        assert '"type":"thinking_delta","thinking":"Let me think."' in text
        assert '"type":"text_delta","text":"Answer: "' in text
        assert '"type":"text_delta","text":"42"' in text
        assert "event: message_delta" in text
        assert "event: message_stop" in text

        # The last SSE chunk can reach the client before the handler's
        # finally block records usage. Wait for the write itself.
        since = time.time() - 60
        deadline = time.monotonic() + 2
        analytics = daemon.store.usage_analytics(since_ts=since)
        while analytics["summary"]["requests"] < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
            analytics = daemon.store.usage_analytics(since_ts=since)
        assert analytics["summary"]["requests"] == 2
        assert analytics["summary"]["prompt_tokens"] == 1250
        assert analytics["summary"]["cached_tokens"] == 450
        assert analytics["summary"]["generated_tokens"] == 42
        by_t = analytics["by_tenant"][0]
        assert by_t["tenant_id"] == "claude-user"
        assert by_t["avg_ttft_ms"] is not None and by_t["avg_ttft_ms"] > 0
        assert by_t["avg_decode_tok_s"] is not None and by_t["avg_decode_tok_s"] > 0

        rid = gw.track_start(tenant_id="claude-user", tenant_label="", recipe_id="ergo", model="ergo",
                             endpoint="/v1/messages", stream=True, client_ip="127.0.0.1", repeated_batches=4)
        assert any("4 轮工具调用" in a["what"] for a in daemon.overview()["alerts"])
        gw.track_end(rid)
        assert not any("轮工具调用" in a["what"] for a in daemon.overview()["alerts"])

        # Withhold the entire repeated action in both transports, including a
        # retry that falls back to JSON. The model still receives all results.
        for stream in (True, False):
            code, _, raw = _post(gw.listen_port, "/v1/messages", {
                "model": "ergo", "messages": _failed_history(), "stream": stream,
                "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
            }, tok)
            assert code == (200 if stream else 400)
            assert b"tool_loop" in raw and b"invalid_request_error" in raw
            assert b"tool_use" not in raw and b"input_json_delta" not in raw and b"message_stop" not in raw
            assert seen[-1][1]["messages"][-1]["content"] == "[ERROR] station unavailable"
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                rows = daemon.store.recent_requests(limit=1)
                if rows and rows[0]["status"] == "loop_guard" and rows[0]["stream"] == int(stream):
                    break
                time.sleep(0.01)
            assert rows[0]["status"] == "loop_guard" and rows[0]["decode_tok_s"] is None
            assert rows[0]["generated_tokens"] == (12 if stream else 18)
    finally:
        gw_srv.shutdown()
        gw_srv.server_close()
        up_srv.shutdown()
        up_srv.server_close()
        daemon.close()


def test_dgpp_exl3_recipes_rule_h_admission(tmp_path: Path):
    catalog_path = (
        Path(__file__).resolve().parents[1]
        / "runtime"
        / "experiments"
        / "ergo"
        / "deploy"
        / "recipes_dgpp_exl3.json"
    )
    assert catalog_path.is_file(), f"missing catalog: {catalog_path}"
    cat = json.loads(catalog_path.read_text(encoding="utf-8"))
    cluster = load_cluster(str(CLUSTER_JSON))
    daemon = MirageDaemon(
        cluster=cluster,
        db_path=str(tmp_path / "miraged.db"),
        log_dir=str(tmp_path / "logs"),
        collect=False,
        control_enabled=True,
        start_background=False,
    )
    try:
        for art in cat["artifacts"]:
            daemon.models.register_artifact(**art)
        seen_ids = set()
        for rcp in cat["recipes"]:
            saved = daemon.models.save_recipe(**rcp)
            adm = saved["admission"]
            assert adm["admitted"] is True, f"{rcp['recipe_id']} refused: {adm['reason']}"
            assert adm["min_headroom_gib"] >= adm["floor_gib"]
            seen_ids.add(rcp["recipe_id"])
        assert {"ergo-uncensored-308", "ergo-exl3-308", "dsv41-1214-uncensored"} <= seen_ids
        assert {"dsv41-exl3-35", "dsv41-mxfp4-uncensored", "dsv41-exl3-35-uncensored"}.isdisjoint(seen_ids)

        # Verify natively uncensored DeepSeek-V4.1-Flash-1214 cluster template omits 1017 weight_overlay
        deploy_dir = catalog_path.parent
        original = daemon.models.get_recipe("ergo-exl3-308")
        stock_engine = json.loads((deploy_dir / "cluster_ergo_exl3_308_nccl_w4.json").read_text())["engine"]
        assert original["drafter_artifact_id"] is None and not original["runtime_profile"].get("drafter")
        assert not stock_engine.get("dflash_model") and not stock_engine.get("lookup_draft")
        assert daemon.models.get_recipe("ergo-uncensored-308")["drafter_artifact_id"] == "art-ergo-dspark-4bit"
        for retired in (
            "cluster_dsv41_mxfp4_uncensored_nccl_w4.json",
            "cluster_dsv41_exl3_35_nccl_w4.json",
            "cluster_dsv41_exl3_35_uncensored_nccl_w4.json",
        ):
            assert not (deploy_dir / retired).exists(), f"retired 1017 config still present: {retired}"

        cfg_doc = json.loads((deploy_dir / "cluster_dsv41_1214_uncensored_nccl_w4.json").read_text(encoding="utf-8"))
        assert cfg_doc["model"] == "OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored"
        eng = cfg_doc["engine"]
        assert eng["max_concurrency"] == 6
        assert eng["kv_capacity"] == 1048576
        assert eng["bf16_weights"] == "bf12"
        assert eng["prefill"] == "exact"
        assert eng["lookup_tail"] == 2 and eng["mtp_schedule_options"] == 4
        assert eng["collective_transport"] == "ring_roce"
        assert eng["mtp"] is True and eng["mtp_depth"] == 5
        assert "weight_overlay" not in eng and "weight_overlay_sha256" not in eng
        assert eng["lookup_draft"] is True
        assert eng["mtp_schedule_calibrate"] is True
        assert eng["mtp_schedule_lambda_buckets"] is True
        assert cfg_doc["nvme_cache"]["enabled"] is True
        assert cfg_doc["nvme_cache"]["path"] == "/data/dgpp-nvme-cache/dsv41-1214-unc-exact"
        assert "reuse_binding" not in cfg_doc["nvme_cache"]
        profile = daemon.models.get_recipe("dsv41-1214-uncensored")["runtime_profile"]
        assert (profile["prefill"], profile["nvme_cache"]) == (eng["prefill"], cfg_doc["nvme_cache"]["path"])
    finally:
        daemon.close()


def test_anthropic_hardening_thinking_stops_tools_keepalive_and_errors():
    # 1. Assistant thinking history preserved as reasoning_content; thinking disabled mapped;
    #    stop_sequences filtered & capped to 4; tool_choice suppressed when tools absent;
    #    disable_parallel_tool_use -> parallel_tool_calls=False; tool_result is_error & falsy 0 preserved.
    oai = anthropic_to_openai_request({
        "model": "claude-sonnet-4-5",
        "thinking": {"type": "disabled"},
        "stop_sequences": ["", "A", "B", "C", "D", "E"],
        "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Internal step"},
                    {"type": "text", "text": "Reply"},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": 0, "is_error": True},
                ],
            },
        ],
    }, override_model="ergo-uncensored-exl3-3.08bpw")
    assert oai["model"] == "ergo-uncensored-exl3-3.08bpw"
    assert oai["stop"] == ["A", "B", "C", "D"]
    assert oai["chat_template_kwargs"] == {"enable_thinking": False}
    assert "tool_choice" not in oai
    assert oai["messages"][1]["reasoning_content"] == "Internal step"
    assert oai["messages"][2]["content"] == "[ERROR] 0"

    oai_tools = anthropic_to_openai_request({
        "model": "claude-sonnet-4-5",
        "tools": [{"name": "bash", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "any", "disable_parallel_tool_use": True},
        "messages": [{"role": "user", "content": "run"}],
    })
    assert oai_tools["tool_choice"] == "required"
    assert oai_tools["parallel_tool_calls"] is False

    # 2. Keep-alive comments and in-stream error propagation
    adp = OpenAIToAnthropicStreamAdapter(req_model="ergo-uncensored-exl3-3.08bpw")
    pre_ping = adp.feed(b": keep-alive\n\n")
    assert pre_ping == [b": keep-alive\n\n"]
    evs = adp.feed(b'data: {"id":"chatcmpl-1","choices":[{"delta":{"content":"hi"}}]}\n\n')
    assert any(b"event: message_start" in e for e in evs)
    mid_ping = adp.feed(b": keep-alive\n\n")
    assert any(b"event: ping" in e for e in mid_ping)
    err_evs = adp.feed(b'data: {"error":{"type":"overloaded","message":"engine busy"}}\n\ndata: [DONE]\n\n')
    assert any(b"event: error" in e and b'"type":"overloaded_error"' in e for e in err_evs)
    assert not any(b"event: message_stop" in e for e in err_evs)
    assert adp.stream_error == "engine busy"

    # 3. Non-stream HTTP error envelope translation
    env = openai_error_to_anthropic(400, json.dumps({"error": {"message": "context_length_exceeded"}}))
    assert env == {"type": "error", "error": {"type": "invalid_request_error", "message": "context_length_exceeded"}}


def test_dgpp_prometheus_scraping_and_model_alias_and_install_manifest(tmp_path: Path):
    # 1. Verify dgpp_* Prometheus metrics extraction & spec_tau delta calculation
    prom1 = """
dgpp_num_requests_running 2
dgpp_num_requests_waiting 1
dgpp_kv_cache_usage_perc 0.42
dgpp_requests_total 10
dgpp_prompt_tokens_total 5000
dgpp_prompt_tokens_cached_total 2000
dgpp_generation_tokens_total 400
dgpp_spec_decode_num_drafts_total 100
dgpp_spec_decode_num_accepted_tokens_total 250
"""
    prom2 = """
dgpp_num_requests_running 1
dgpp_num_requests_waiting 0
dgpp_kv_cache_usage_perc 0.50
dgpp_requests_total 12
dgpp_prompt_tokens_total 6000
dgpp_prompt_tokens_cached_total 2500
dgpp_generation_tokens_total 900
dgpp_spec_decode_num_drafts_total 200
dgpp_spec_decode_num_accepted_tokens_total 650
"""
    snap1 = extract_prometheus_serving(parse_prometheus(prom1))
    assert snap1["running"] == 2.0
    assert snap1["queued"] == 1.0
    assert snap1["token_usage"] == 0.42

    cluster = load_cluster(str(CLUSTER_JSON))
    daemon = MirageDaemon(
        cluster=cluster,
        db_path=str(tmp_path / "miraged.db"),
        log_dir=str(tmp_path / "logs"),
        collect=False,
        control_enabled=True,
        start_background=False,
    )
    try:
        daemon.models.register_artifact(
            artifact_id="art-ergo-unc-test",
            kind="exl3_weights",
            name="Ergo Uncensored Test",
            source_uri="local:///data/models/ergo-uncensored-exl3-3.08bpw",
            revision="test",
            sha256="a" * 64,
            size_bytes=436000000000,
        )
        rcp = daemon.models.save_recipe(
            recipe_id="ergo-uncensored-308",
            label="Ergo Uncensored",
            model_family="ergo",
            served_model="ergo-uncensored-exl3-3.08bpw",
            base_artifact_id="art-ergo-unc-test",
            status="staging",
            deploy={"kind": "containers", "hosts": cluster["host_names"], "containers": [f"ergo-unc-dgpp-r{i}" for i in range(4)],
                    "health_mode": "prometheus", "health_path": "/health", "metrics_path": "/metrics/prometheus"},
            runtime_profile={"weights_per_rank_gib": 102.55, "kv_gib_override": 7.5, "mem_floor_gib": 6.0, "openai_only": True, "anthropic_compat": "translate"},
        )
        t = [1000.0]
        bodies = [prom1.encode(), prom2.encode()]
        idx = [0]

        def fake_http(url: str, timeout: float = 5.0):
            if url.endswith("/health"):
                return 200, b'{"status":"ok"}'
            b = bodies[idx[0]]
            idx[0] += 1
            return 200, b

        poller = HealthPoller(cluster=cluster, store=daemon.store, get_active_recipe=lambda: rcp, http=fake_http, clock=lambda: t[0])
        h1 = poller.poll_once()
        assert h1["active"] == 2 and h1["queued"] == 1 and h1["busy"] is True
        assert h1["model"] == "ergo-uncensored-exl3-3.08bpw"
        assert round(h1["kv_usage_pct"], 1) == 42.0
        assert round(h1["spec_tau"], 2) == 3.5

        t[0] = 1010.0
        h2 = poller.poll_once()
        assert h2["active"] == 1 and h2["queued"] == 0
        # delta accepted = 400 over delta drafts = 100 -> tau = 1 + 4.0 = 5.0
        assert round(h2["spec_tau"], 2) == 5.0
        # 500 gen tokens over 10s = 50 tok/s
        assert round(h2["last_decode_tok_s"], 1) == 50.0

        # 2. Verify alerts respect mem_crit_gib for dense Ergo recipe
        alerts_default = evaluate_alerts([{"host": "node-0", "online": True, "mem": {"available_gib": 6.5}}], h2, None)
        assert len(alerts_default) == 1
        alerts_ergo = evaluate_alerts([{"host": "node-0", "online": True, "mem": {"available_gib": 6.5}}], h2, None, mem_crit_gib=4.0)
        assert alerts_ergo == []

        # 3. Verify install.sh includes anthropic_compat.py and probe.py includes ergo-/dsv41-
        miraged_dir = TP4_DIR / "miraged"
        assert "anthropic_compat.py" in (miraged_dir / "install.sh").read_text(encoding="utf-8")
        probe_src = (miraged_dir / "probe.py").read_text(encoding="utf-8")
        assert "ergo-" in probe_src and "dsv41-" in probe_src and "dgpp-serve" in probe_src

        # 4. Verify gateway model alias rewrite for strict OpenAI-only engine
        up_srv, seen, up_addr = _start_openai_only_upstream()
        daemon._active_recipe_override = "ergo-uncensored-308"
        gw_srv, gw = make_gateway_server(daemon, "127.0.0.1", 0, upstream=up_addr, upstream_key=UPSTREAM_KEY)
        threading.Thread(target=gw_srv.serve_forever, daemon=True).start()
        try:
            tok = "sk-mirage-alias-test"
            daemon.tenants.register_tenant(tenant_id="alias-user", label="Alias", raw_token=tok)
            code, _, _ = _post(
                gw.listen_port,
                "/v1/messages",
                {"model": "claude-sonnet-4-5", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]},
                tok,
            )
            assert code == 200
            assert seen[-1][0] == "/v1/chat/completions"
            assert seen[-1][1]["model"] == "ergo-uncensored-exl3-3.08bpw"
            history = {"model": "ergo-uncensored-308", "messages": _failed_history()[:3],
                       "thinking": {"type": "adaptive"},
                       "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}]}
            code, hdrs, raw = _post(gw.listen_port, "/v1/messages/count_tokens", history, tok)
            assert code == 200 and json.loads(raw) == {"input_tokens": 101}
            assert hdrs.get("x-mirage-compat") != "anthropic-estimate"
            path, counted = seen[-1]
            assert path == "/v1/chat/completions/count_tokens"
            assert _post(gw.listen_port, "/v1/messages", history, tok)[0] == 200
            for field in ("messages", "model", "tools", "chat_template_kwargs"):
                assert counted[field] == seen[-1][1][field]

            daemon.expert_memory.add_memory(tenant_id="alias-user", category="preference",
                                            title="Short replies", content="Use one line.")
            request = {"model": "ergo", "messages": [{"role": "user", "content": "new chat count test"}]}
            assert _post(gw.listen_port, "/v1/chat/completions/count_tokens", request, tok)[0] == 200
            counted = seen[-1][1]
            assert _post(gw.listen_port, "/v1/chat/completions", request, tok)[0] == 200
            sent = seen[-1][1]
            assert counted["model"] == sent["model"] == "ergo-uncensored-exl3-3.08bpw"
            assert counted["messages"] == sent["messages"]
            assert "Use one line." in counted["messages"][0]["content"]

            # OpenAI client passing recipe_id also rewritten to served_model
            code2, _, _ = _post(
                gw.listen_port,
                "/v1/chat/completions",
                {"model": "ergo-uncensored-308", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]},
                tok,
            )
            assert code2 == 200
            assert seen[-1][1]["model"] == "ergo-uncensored-exl3-3.08bpw"
        finally:
            gw_srv.shutdown()
            gw_srv.server_close()
            up_srv.shutdown()
            up_srv.server_close()

        # 5. Verify overview() uses 0.35 GiB mem_crit threshold for ultra-dense (>=95 GiB/rank) Ergo recipe
        now_ts = time.time()
        for h_name, drv in daemon.derivers.items():
            drv.ingest({
                "ts": now_ts,
                "host": h_name,
                "mem": {"MemTotal": int(123.1 * (1024 ** 3)), "MemAvailable": int(0.9 * (1024 ** 3))},
            })
        ov = daemon.overview()
        assert all(h["online"] and h["mem"]["available_gib"] is not None for h in ov["hosts"])
        mem_alerts = [a for a in ov["alerts"] if "MemAvailable" in a.get("what", "")]
        assert mem_alerts == [], f"unexpected false MemAvailable alerts for dense Ergo recipe: {mem_alerts}"
        # Non-vacuous check: dropping below 0.35 GiB MUST fire MemAvailable critical alerts
        for h_name, drv in daemon.derivers.items():
            drv.ingest({
                "ts": now_ts + 1.0,
                "host": h_name,
                "mem": {"MemTotal": int(123.1 * (1024 ** 3)), "MemAvailable": int(0.20 * (1024 ** 3))},
            })
        ov_low = daemon.overview()
        mem_alerts_low = [a for a in ov_low["alerts"] if "MemAvailable" in a.get("what", "")]
        assert len(mem_alerts_low) == len(daemon.derivers)

        # 6. Verify crash recovery releases stale GPU lease owned by an interrupted job
        stale_job_id = "job-crash-orphan"
        with daemon.store.tx() as conn:
            conn.execute(
                "INSERT INTO jobs(job_id, kind, title, state, requires_gpu, priority, payload_json, result_json, "
                "created_by, created_ts, started_ts) VALUES (?, 'recipe_switch', 'crash test', 'running', 1, 80, '{}', '{}', 'test', ?, ?)",
                (stale_job_id, time.time(), time.time()),
            )
        lease = daemon.leases.acquire(
            kind="OPERATOR_SWITCH",
            owner=stale_job_id,
            reason="simulate crash",
            ttl_s=600.0,
            metadata={"job_id": stale_job_id},
        )
        assert daemon.leases.current() is not None
        assert daemon.leases.current()["lease_id"] == lease["lease_id"]
        daemon.jobs._recover_interrupted()
        assert daemon.leases.current() is None, "orphaned lease from interrupted job should be released on recovery"
        jrow = daemon.store.query_one("SELECT state FROM jobs WHERE job_id = ?", (stale_job_id,))
        assert jrow is not None and jrow["state"] == "interrupted"
    finally:
        daemon.close()


def test_model_aliases_and_official_api_pricing_savings(tmp_path: Path):
    cluster = load_cluster(str(CLUSTER_JSON))
    daemon = MirageDaemon(
        cluster=cluster,
        db_path=str(tmp_path / "miraged.db"),
        log_dir=str(tmp_path / "logs"),
        collect=False,
        control_enabled=True,
        start_background=False,
    )
    try:
        for aid, name in [
            ("art-ergo-unc", "Ergo Uncensored 3.08bpw"),
            ("art-glm53", "GLM 5.3 FP8"),
            ("art-dsv41", "DeepSeek V4.1 Flash"),
        ]:
            daemon.models.register_artifact(
                artifact_id=aid,
                kind="exl3_weights",
                name=name,
                source_uri=f"local:///data/models/{aid}",
                revision="test",
                sha256="b" * 64,
                size_bytes=100_000_000_000,
            )
        daemon.models.save_recipe(
            recipe_id="ergo-uncensored-308",
            label="Ergo 1.1T Uncensored 3.08bpw",
            model_family="ergo",
            served_model="ergo-uncensored-exl3-3.08bpw",
            base_artifact_id="art-ergo-unc",
            status="staging",
            deploy={"kind": "containers", "hosts": cluster["host_names"], "containers": [f"ergo-unc-dgpp-r{i}" for i in range(4)]},
            runtime_profile={"weights_per_rank_gib": 102.55, "max_context": 1048576, "openai_only": True, "anthropic_compat": "translate"},
        )
        daemon.models.save_recipe(
            recipe_id="glm53-fp8",
            label="GLM 5.3 Flash FP8",
            model_family="glm53_flash",
            served_model="red-snow-5.3-flash-fp8",
            base_artifact_id="art-glm53",
            status="active",
            deploy={"kind": "containers", "hosts": cluster["host_names"], "containers": [f"glm-srv-r{i}" for i in range(4)]},
            runtime_profile={"weights_per_rank_gib": 75.0, "max_context": 262144},
        )
        daemon.models.save_recipe(
            recipe_id="dsv41-exl3-35",
            label="DeepSeek V4.1 Flash 3.5bpw",
            model_family="deepseek_v41",
            served_model="deepseek-v41-flash-exl3-3.5bpw",
            base_artifact_id="art-dsv41",
            status="staging",
            deploy={"kind": "containers", "hosts": cluster["host_names"], "containers": [f"dsv41-exl3-r{i}" for i in range(4)]},
            runtime_profile={"weights_per_rank_gib": 69.5, "max_context": 1048576, "openai_only": True, "anthropic_compat": "translate"},
        )

        # 1. Verify default canonical official base aliases are auto-seeded
        aliases = {a["alias"]: a for a in daemon.list_model_aliases()}
        assert set(aliases.keys()) == {"ergo", "glm-5.3-flash", "deepseek-v4.1-flash"}
        assert aliases["ergo"]["recipe_id"] == "ergo-uncensored-308"
        assert aliases["glm-5.3-flash"]["recipe_id"] == "glm53-fp8"
        assert aliases["deepseek-v4.1-flash"]["recipe_id"] == "dsv41-1214-uncensored"

        # Switching a canonical alias target to another backend variant (e.g., EXL3 3.5bpw) works in-place
        daemon.set_model_alias("deepseek-v4.1-flash", "dsv41-exl3-35")
        _, rcp_sw = daemon.resolve_model_alias("deepseek-v4.1-flash")
        assert rcp_sw is not None and rcp_sw["recipe_id"] == "dsv41-exl3-35"

        # 2. Custom alias CRUD
        daemon.set_model_alias("my-coder", "ergo-uncensored-308", description="Daily coding alias")
        name, rcp = daemon.resolve_model_alias("my-coder")
        assert name == "my-coder" and rcp is not None and rcp["recipe_id"] == "ergo-uncensored-308"
        daemon.delete_model_alias("my-coder")
        assert daemon.resolve_model_alias("my-coder") == (None, None)

        # 3. Verify gateway routes canonical base alias "ergo" to active served_model
        up_srv, seen, up_addr = _start_openai_only_upstream()
        daemon._active_recipe_override = "ergo-uncensored-308"
        gw_srv, gw = make_gateway_server(daemon, "127.0.0.1", 0, upstream=up_addr, upstream_key=UPSTREAM_KEY)
        threading.Thread(target=gw_srv.serve_forever, daemon=True).start()
        try:
            tok = "sk-mirage-base-alias-test"
            daemon.tenants.register_tenant(tenant_id="dev-user", label="Dev User", raw_token=tok)
            code, hdrs, _ = _post(
                gw.listen_port,
                "/v1/messages",
                {"model": "ergo", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]},
                tok,
            )
            assert code == 200
            assert seen[-1][1]["model"] == "ergo-uncensored-exl3-3.08bpw"
            assert hdrs.get("x-mirage-model-alias") == "ergo->ergo-uncensored-308"

            # OpenAI /v1/chat/completions with canonical base alias "ergo"
            code2, hdrs2, _ = _post(
                gw.listen_port,
                "/v1/chat/completions",
                {"model": "ergo", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]},
                tok,
            )
            assert code2 == 200
            assert seen[-1][1]["model"] == "ergo-uncensored-exl3-3.08bpw"
            assert hdrs2.get("x-mirage-model-alias") == "ergo->ergo-uncensored-308"
        finally:
            gw_srv.shutdown()
            gw_srv.server_close()
            up_srv.shutdown()
            up_srv.server_close()

        # 4. Verify exact official API pricing & dollar savings math across models
        now = time.time()
        # 1M uncached + 1M cached + 1M output on Ergo ($1.00 + $0.03 + $3.00 = $4.03)
        daemon.store.add_request(
            ts=now, tenant_id="dev-user", recipe_id="ergo-uncensored-308", model="ergo-uncensored-exl3-3.08bpw",
            endpoint="/v1/messages", stream=True, status="ok",
            prompt_tokens=2_000_000, cached_tokens=1_000_000, generated_tokens=1_000_000,
        )
        # 1M uncached + 0 cached + 1M output on GLM-5.3-Flash ($0.15 + $0.50 = $0.65)
        daemon.store.add_request(
            ts=now, tenant_id="dev-user", recipe_id="glm53-fp8", model="red-snow-5.3-flash-fp8",
            endpoint="/v1/chat/completions", stream=True, status="ok",
            prompt_tokens=1_000_000, cached_tokens=0, generated_tokens=1_000_000,
        )
        u = daemon.usage_analytics(hours=0, tenant_id="dev-user")
        by_m = {m["recipe_id"]: m for m in u["by_model"]}
        # Allow tiny extra tokens from the 2 live gateway test calls above
        assert abs(by_m["ergo-uncensored-308"]["saved_usd"] - 4.03) < 0.01
        assert abs(by_m["glm53-fp8"]["saved_usd"] - 0.65) < 0.01
        assert abs(u["summary"]["saved_usd"] - 4.68) < 0.01
        # Equiv Claude Opus 5.5 on 2M uncached + 1M cached + 2M output = 2*4 + 1*0.2 + 2*20 = $48.20
        assert abs(u["summary"]["equiv_claude_opus_usd"] - 48.20) < 0.05

        # Custom pricing override & reset
        daemon.set_model_pricing(pricing={"ergo": {"input_usd_per_m": 2.0, "cached_input_usd_per_m": 0.1, "output_usd_per_m": 6.0}}, cny_rate=7.30)
        u2 = daemon.usage_analytics(hours=0, tenant_id="dev-user")
        by_m2 = {m["recipe_id"]: m for m in u2["by_model"]}
        assert abs(by_m2["ergo-uncensored-308"]["saved_usd"] - 8.10) < 0.01
        assert u2["cny_rate"] == 7.30
        daemon.reset_model_pricing()
        assert daemon.list_model_pricing()["ergo"]["input_usd_per_m"] == 1.00
    finally:
        daemon.close()


def test_anthropic_tool_filtering_and_dedup():
    from miraged.anthropic_compat import anthropic_to_openai_request

    tools = [
        {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"},
        {"type": "web_search_20250305", "name": "web_search"},
        {"name": "read_file", "description": "Read a file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}},
        {"name": "read_file", "description": "Duplicate", "input_schema": {"type": "object", "properties": {}}},
    ] + [
        {"name": f"mcp__srv__tool_{i:03d}", "description": f"Tool {i}", "input_schema": {"type": "object", "properties": {}}}
        for i in range(180)
    ]
    out = anthropic_to_openai_request(
        {"model": "ergo", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}], "tools": tools},
        override_model="ergo-uncensored-exl3-3.08bpw",
    )
    names = [t["function"]["name"] for t in out["tools"]]
    assert "tool_search_tool_bm25" not in names
    assert "web_search" not in names
    assert names.count("read_file") == 1
    assert len(names) == 181


def test_anthropic_parallel_interleaved_tool_calls_eof_and_multimodal():

    # 1. Interleaved parallel tool_use + split function.name + omitted index with distinct id
    adp = OpenAIToAnthropicStreamAdapter(req_model="ergo")
    chunks = [
        {"id": "chatcmpl-p1", "choices": [{"delta": {"reasoning_content": "Thinking..."}}]},
        {"id": "chatcmpl-p1", "choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_a", "function": {"name": "get_"}}]}}]},
        {"id": "chatcmpl-p1", "choices": [{"delta": {"tool_calls": [{"index": 1, "id": "call_b", "function": {"name": "read_file", "arguments": '{"path":'}}]}}]},
        {"id": "chatcmpl-p1", "choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "weather", "arguments": '{"city":"LA"}'}}]}}]},
        {"id": "chatcmpl-p1", "choices": [{"delta": {"tool_calls": [{"index": 1, "function": {"arguments": '"/tmp/a"}'}}]}}]},
        # Third call with omitted index and new id
        {"id": "chatcmpl-p1", "choices": [{"delta": {"tool_calls": [{"id": "call_c", "function": {"name": "ls", "arguments": "{}"}}]}}]},
        {"id": "chatcmpl-p1", "choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 50, "completion_tokens": 30, "prompt_tokens_details": {"cached_tokens": 999}}},
    ]
    out_bytes = b""
    for c in chunks:
        for ev in adp.feed(f"data: {json.dumps(c)}\n\n".encode("utf-8")):
            out_bytes += ev
    for ev in adp.feed(b"data: [DONE]\n\n"):
        out_bytes += ev
    text = out_bytes.decode("utf-8")
    assert '"type":"signature_delta","signature":""' in text
    assert '"id":"call_a","name":"get_weather"' in text
    assert '"id":"call_b","name":"read_file"' in text
    assert '"id":"call_c","name":"ls"' in text
    assert '"stop_reason":"tool_use"' in text
    assert "event: message_stop" in text
    # Verify each block index was opened once and never reopened
    starts = [
        json.loads(line[6:])["index"]
        for line in text.splitlines()
        if line.startswith("data: ") and '"type":"content_block_start"' in line
    ]
    assert starts == sorted(set(starts)) and len(starts) == 4  # thinking + 3 tool_use blocks

    # 2. Unexpected EOF without [DONE] or finish_reason -> emits event: error, not message_stop
    adp_eof = OpenAIToAnthropicStreamAdapter(req_model="ergo")
    adp_eof.feed(b'data: {"id":"chatcmpl-eof","choices":[{"delta":{"content":"partial"}}]}\n\n')
    eof_evs = b"".join(adp_eof.finalize()).decode("utf-8")
    assert "event: error" in eof_evs
    assert '"type":"api_error"' in eof_evs
    assert "event: message_stop" not in eof_evs
    assert adp_eof.stream_error is not None

    # 3. Multimodal blocks (image/document/tool_reference), adaptive thinking, tool_choice validation,
    #    content_filter refusal, and base64-safe count_tokens estimation
    big_b64 = "A" * 120_000
    anth_req = {
        "model": "ergo",
        "thinking": {"type": "adaptive"},
        "tools": [{"name": "bash", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "tool", "name": "missing_tool"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": big_b64}},
                    {"type": "document", "title": "Spec", "source": {"type": "text", "data": "Hello world"}},
                    {"type": "tool_reference", "tool_name": "bash"},
                ],
            }
        ],
    }
    oai = anthropic_to_openai_request(anth_req)
    assert oai["chat_template_kwargs"] == {"enable_thinking": True}
    assert "tool_choice" not in oai  # invalid missing tool stripped safely
    user_txt = oai["messages"][0]["content"]
    assert "image/png" in user_txt and "Spec" in user_txt and "bash" in user_txt
    est = estimate_anthropic_input_tokens(anth_req)
    assert 1500 <= est <= 2500, f"base64 payload should not inflate count_tokens: got {est}"

    refused = openai_to_anthropic_response({
        "id": "chatcmpl-ref",
        "model": "ergo-uncensored-exl3-3.08bpw",
        "choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "content_filter"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 0, "prompt_tokens_details": {"cached_tokens": 250}},
    }, echo_model="ergo")
    assert refused["model"] == "ergo"
    assert refused["stop_reason"] == "refusal"
    assert refused["usage"]["input_tokens"] == 0
    assert refused["usage"]["cache_read_input_tokens"] == 100


def test_gateway_inactive_model_404_echo_alias_and_sse_keepalive(tmp_path: Path, monkeypatch):
    import miraged.gateway as gw_mod
    from contextlib import closing
    import socket
    import struct

    seen: list[tuple[str, dict[str, Any]]] = []
    block_release = threading.Event()
    waiting = threading.Event()
    upstream_closed = threading.Event()

    cancel_headers: list[str | None] = []

    class SlowUpstreamHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length) if length else b"{}"
            body = json.loads(raw.decode("utf-8"))
            seen.append((self.path, body))
            if self.path != "/v1/chat/completions":
                out = json.dumps({"error": {"message": "not found"}}).encode("utf-8")
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(out)
                return

            mode = str((body.get("messages") or [{}])[-1].get("content") or "")
            if mode == "SLOW_JSON":
                time.sleep(0.4)
            if mode in ("WAIT_HEADERS", "WAIT_BODY", "WAIT_SSE"):
                cancel_headers.append(self.headers.get("X-Mirage-Cancel-On-Fin"))
                if mode == "WAIT_SSE":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.flush()
                if mode == "WAIT_BODY":
                    self.send_response(200)
                    self.send_header("Content-Length", "100")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(b"{")
                waiting.set()
                self.connection.settimeout(4)
                try:
                    if self.connection.recv(1) == b"":
                        upstream_closed.set()
                except ConnectionResetError:
                    upstream_closed.set()
                except TimeoutError:
                    pass
                return
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Connection", "close")
                self.end_headers()
                if mode.startswith("[ERROR] LONG_ARGS"):
                    def fragment(text, *, first=False, last=False):
                        fn = {"arguments": text}
                        if first:
                            fn["name"] = "recovery"
                        call = {"index": 0, "function": fn}
                        choice = {"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls" if last else None}
                        self.wfile.write(("data: " + json.dumps({"choices": [choice]}) + "\n\n").encode())
                        self.wfile.flush()
                    try:
                        fragment('{"q":"', first=True)
                        for _ in range(400 if "DROP" in mode else 32):
                            time.sleep(0.01)
                            fragment("x")
                        fragment('"}', last=True)
                        self.wfile.write(b"data: [DONE]\n\n")
                    except OSError:
                        upstream_closed.set()
                    return
                if mode == "ACTIVE_LONGER_THAN_TIMEOUT":
                    for _ in range(8):
                        self.wfile.write(b'data: {"choices":[{"delta":{"content":"part"}}]}\n\n')
                        self.wfile.flush()
                        time.sleep(0.09)
                elif "SLOW_KEEPALIVE" in mode:
                    time.sleep(0.22)
                elif mode == "PING_ONLY":
                    for _ in range(12):
                        self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                        time.sleep(0.02)
                elif "HANG_UNTIL_CLOSE" in mode:
                    block_release.wait(timeout=5.0)
                    return
                ev = {
                    "id": "chatcmpl-ka",
                    "model": "ergo-uncensored-exl3-3.08bpw",
                    "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 5}},
                }
                self.wfile.write(f"data: {json.dumps(ev)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()
                return

            out = json.dumps({
                "id": "chatcmpl-fast",
                "model": "ergo-uncensored-exl3-3.08bpw",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(out)

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), SlowUpstreamHandler)
    threading.Thread(target=up_srv.serve_forever, daemon=True).start()
    up_addr = f"127.0.0.1:{up_srv.server_address[1]}"

    cluster = load_cluster(str(CLUSTER_JSON))
    daemon = MirageDaemon(
        cluster=cluster,
        db_path=str(tmp_path / "miraged.db"),
        log_dir=str(tmp_path / "logs"),
        collect=False,
        control_enabled=True,
        start_background=False,
    )
    monkeypatch.setattr(gw_mod, "SSE_KEEPALIVE_S", 0.06)
    gw_srv, gw = make_gateway_server(daemon, "127.0.0.1", 0, upstream=up_addr, upstream_key=UPSTREAM_KEY)
    threading.Thread(target=gw_srv.serve_forever, daemon=True).start()
    try:
        daemon.models.register_artifact(
            artifact_id="art-ergo-ka",
            kind="exl3_weights",
            name="Ergo Uncensored",
            source_uri="local:///data/models/ergo",
            revision="test",
            sha256="c" * 64,
            size_bytes=100_000_000_000,
        )
        daemon.models.save_recipe(
            recipe_id="ergo-uncensored-308",
            label="Ergo Uncensored",
            model_family="ergo",
            served_model="ergo-uncensored-exl3-3.08bpw",
            base_artifact_id="art-ergo-ka",
            status="active",
            deploy={"kind": "containers", "hosts": cluster["host_names"], "containers": [f"ergo-unc-dgpp-r{i}" for i in range(4)]},
            runtime_profile={"weights_per_rank_gib": 102.55, "max_context": 1048576, "openai_only": True, "anthropic_compat": "translate"},
        )
        daemon._active_recipe_override = "ergo-uncensored-308"
        tok = "sk-mirage-ka-test"
        daemon.tenants.register_tenant(tenant_id="ka-user", label="KA", raw_token=tok)

        # 1. Fail-fast HTTP 404 for inactive alias and explicit inactive recipe (does NOT hit upstream)
        before_seen = len(seen)
        c1, _, b1 = _post(gw.listen_port, "/v1/messages", {"model": "glm-5.3-flash", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}, tok)
        assert c1 == 404
        assert json.loads(b1)["type"] == "error"
        assert json.loads(b1)["error"]["type"] == "not_found_error"

        c2, _, b2 = _post(gw.listen_port, "/v1/chat/completions", {"model": "glm53-fp8", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}, tok)
        assert c2 == 404
        assert "inactive recipe" in json.loads(b2)["error"]["message"]

        c3, _, _ = _post(gw.listen_port, "/v1/messages/count_tokens", {"model": "glm-5.3-flash", "messages": [{"role": "user", "content": "hi"}]}, tok)
        assert c3 == 404
        assert len(seen) == before_seen, "inactive model requests must fail fast without hitting upstream"

        # 2. Active alias "ergo" echoes "ergo" in Anthropic response but records canonical served_model in store
        c4, _, b4 = _post(gw.listen_port, "/v1/messages", {"model": "ergo", "max_tokens": 16, "messages": [{"role": "user", "content": "fast"}]}, tok)
        assert c4 == 200
        assert json.loads(b4)["model"] == "ergo"
        recs = daemon.store.recent_requests(limit=5, tenant_id="ka-user")
        assert recs[0]["model"] == "ergo-uncensored-exl3-3.08bpw"

        # 3. Active SSE keepalive emitted during slow prefill before first byte
        c5, _, b5 = _post(
            gw.listen_port,
            "/v1/messages",
            {"model": "ergo", "max_tokens": 16, "stream": True, "messages": [{"role": "user", "content": "SLOW_KEEPALIVE"}]},
            tok,
        )
        assert c5 == 200
        txt5 = b5.decode("utf-8")
        assert ": keep-alive\n\n" in txt5
        assert "event: message_start" in txt5 and "event: message_stop" in txt5

        # TCP FIN after a complete request leaves the response direction open.
        for mode, headers in (
            ("FAST_JSON", {}),
            ("SLOW_JSON", {}),
            ("SLOW_JSON", {"X-Mirage-Cancel-On-Fin": "0"}),
            ("SLOW_JSON", {"X-Mirage-Cancel-On-Fin": "1", "x-mirage-cancel-on-fin": "1"}),
            ("SLOW_JSON", {"X-Mirage-Cancel-On-Fin": "1\xa0"}),  # NBSP is not HTTP whitespace.
        ):
            conn = http.client.HTTPConnection("127.0.0.1", gw.listen_port, timeout=3)
            body = {"model": "ergo", "messages": [{"role": "user", "content": mode}]}
            conn.request("POST", "/v1/messages", json.dumps(body),
                         {"Content-Type": "application/json", "x-api-key": tok, **headers})
            conn.sock.shutdown(socket.SHUT_WR)
            reply = conn.getresponse()
            assert reply.status == 200 and json.load(reply)["content"][0]["text"] == "hi"
            conn.close()

        # 4. Early client disconnect cancels upstream and clears in_flight promptly
        conn = http.client.HTTPConnection("127.0.0.1", gw.listen_port, timeout=5)
        payload = json.dumps({"model": "ergo", "max_tokens": 16, "stream": True, "messages": [{"role": "user", "content": "HANG_UNTIL_CLOSE"}]}).encode("utf-8")
        conn.request("POST", "/v1/messages", body=payload, headers={"Content-Type": "application/json", "Content-Length": str(len(payload)), "x-api-key": tok})
        resp = conn.getresponse()
        assert resp.status == 200
        time.sleep(0.08)
        resp.close()
        conn.close()
        deadline = time.time() + 1.5
        while gw.list_in_flight() and time.time() < deadline:
            time.sleep(0.03)
        assert gw.list_in_flight() == [], "disconnected streaming client must release gateway in_flight promptly"

        # Native JSON fallbacks can spend the full prefill waiting for HTTP headers.
        for mode, stream in (("WAIT_HEADERS", False), ("WAIT_BODY", False), ("WAIT_HEADERS", True)):
            waiting.clear()
            upstream_closed.clear()
            conn = http.client.HTTPConnection("127.0.0.1", gw.listen_port, timeout=5)
            body = {"model": "ergo", "stream": stream, "messages": [{"role": "user", "content": mode}]}
            conn.request("POST", "/v1/messages", json.dumps(body),
                         {"Content-Type": "application/json", "x-api-key": tok})
            assert waiting.wait(2) and gw.list_in_flight()
            # A reset signals abandonment unambiguously, unlike a write FIN.
            conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            conn.close()
            assert upstream_closed.wait(2), (mode, stream)
            deadline = time.monotonic() + 1
            while time.monotonic() < deadline:
                row = daemon.store.recent_requests(limit=1, tenant_id="ka-user")[0]
                if not gw.list_in_flight() and row["status"] == "client_abort":
                    break
                time.sleep(0.01)
            assert not gw.list_in_flight()
            assert row["status"] == "client_abort" and row["decode_tok_s"] is None

        # A client can explicitly relinquish half-close response delivery.
        # Keep the read end open so no reset or failed keepalive masks a lost FIN.
        for mode, stream, value in (
            ("WAIT_HEADERS", False, " 1 "),
            ("WAIT_BODY", False, "\t1\t"),
            ("WAIT_HEADERS", True, "1"),
            ("WAIT_SSE", True, "1"),
        ):
            waiting.clear()
            upstream_closed.clear()
            body = {"model": "ergo", "stream": stream, "messages": [{"role": "user", "content": mode}]}
            with closing(http.client.HTTPConnection("127.0.0.1", gw.listen_port, timeout=5)) as conn:
                conn.request("POST", "/v1/messages", json.dumps(body),
                             {"Content-Type": "application/json", "x-api-key": tok, "X-Mirage-Cancel-On-Fin": value})
                assert waiting.wait(2) and gw.list_in_flight()
                conn.sock.shutdown(socket.SHUT_WR)
                assert upstream_closed.wait(2), mode
                assert cancel_headers[-1] is None
                deadline = time.monotonic() + 1
                while gw.list_in_flight() and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert not gw.list_in_flight()

        # Upstream comments must not postpone protocol-level progress indefinitely.
        monkeypatch.setattr(gw_mod, "STREAM_PROGRESS_S", 0.06)
        for mode in ("SLOW_KEEPALIVE", "PING_ONLY"):
            status, _, data = _post(gw.listen_port, "/v1/messages", {
                "model": "ergo", "stream": True, "messages": [{"role": "user", "content": mode}],
            }, tok)
            events = [json.loads(s[6:]) for s in data.splitlines() if s.startswith(b"data: ")]
            assert status == 200 and events[0]["type"] == "message_start"
            assert sum(e["type"] == "message_start" for e in events) == 1
            assert events[-1]["type"] == "message_stop"
            deltas = [e for e in events if e["type"] == "message_delta"]
            assert len(deltas) >= 3 and deltas[-1]["delta"]["stop_reason"] == "end_turn"
            assert all(e["delta"]["stop_reason"] is None and e["usage"]["output_tokens"] == 0
                       for e in deltas[:-1])
            assert deltas[-1]["usage"]["output_tokens"] == 2
            assert [e["delta"]["text"] for e in events if e["type"] == "content_block_delta"] == ["ok"]

        def long_args(mode):
            history = _failed_history()
            for result in history[2::2]:
                result["content"][0]["content"] = mode
            return dict(model="ergo", stream=True, messages=history)

        monkeypatch.setattr(gw_mod, "STREAM_PROGRESS_S", 0.13)
        code, _, raw = _post(gw.listen_port, "/v1/messages", long_args("LONG_ARGS"), tok)
        assert code == 200
        before, marker, _ = raw.partition(b"event: content_block_start")
        assert marker and b"event: ping" in before and b"event: message_delta" in before
        assert b"recovery" not in before and b"partial_json" not in before
        fragments = [json.loads(s[6:]).get("delta", {}).get("partial_json", "")
                     for s in raw.splitlines() if s.startswith(b"data: ")]
        assert json.loads("".join(fragments)) == {"q": "x" * 32}

        upstream_closed.clear()
        conn = http.client.HTTPConnection("127.0.0.1", gw.listen_port, timeout=4)
        conn.request("POST", "/v1/messages", json.dumps(long_args("LONG_ARGS_DROP")),
                     {"Content-Type": "application/json", "x-api-key": tok})
        with conn.getresponse() as response:
            assert response.status == 200
            response.read(1)
        conn.close()
        assert upstream_closed.wait(1.5), "cancel even while upstream continuously sends held arguments"

        # An active stream can outlive the transport timeout. Local downstream
        # keepalives must never hide an actual upstream stall.
        monkeypatch.setattr(gw_mod, "UPSTREAM_TIMEOUT_S", 0.4)
        for mode in ("ACTIVE_LONGER_THAN_TIMEOUT", "HANG_UNTIL_CLOSE"):
            status, _, data = _post(gw.listen_port, "/v1/messages", {
                "model": "ergo", "stream": True, "messages": [{"role": "user", "content": mode}],
            }, tok)
            assert status == 200
            if mode == "HANG_UNTIL_CLOSE":
                assert data.count(b"event: error") == 1 and b"message_stop" not in data
                assert b"timed out" in data
            else:
                assert b"event: message_stop" in data and data.count(b'"text":"part"') == 8
                assert b"event: error" not in data
    finally:
        block_release.set()
        gw_srv.shutdown()
        gw_srv.server_close()
        up_srv.shutdown()
        up_srv.server_close()
        daemon.close()


def test_control_plane_security_sql_pricing_and_alerts(tmp_path: Path):
    import pytest
    from miraged.http_api import make_server
    from miraged.pricing import resolve_price_entry, seed_default_aliases

    cluster = load_cluster(str(CLUSTER_JSON))
    daemon = MirageDaemon(
        cluster=cluster,
        db_path=str(tmp_path / "miraged.db"),
        log_dir=str(tmp_path / "logs"),
        collect=False,
        control_enabled=False,  # read-only daemon
        start_background=False,
    )
    srv = make_server(daemon, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        # 1. Pricing: reject NaN/inf, deep-merge per key, legacy glm53-fp8 fallback, publish event
        with pytest.raises(ValueError):
            daemon.set_model_pricing(pricing={"ergo": {"input_usd_per_m": float("nan")}})
        with pytest.raises(ValueError):
            daemon.set_model_pricing(pricing={"ergo": {"input_usd_per_m": 2.0}}, cny_rate=float("inf"))
        assert daemon.list_model_pricing()["ergo"]["input_usd_per_m"] == 1.0  # no partial write

        daemon.set_model_pricing(pricing={"ergo": {"output_usd_per_m": 5.5}})
        daemon.set_model_pricing(pricing={"ergo": {"input_usd_per_m": 1.25}})
        pm = daemon.list_model_pricing()
        assert pm["ergo"]["input_usd_per_m"] == 1.25
        assert pm["ergo"]["output_usd_per_m"] == 5.5  # preserved by deep merge!
        k_leg, _ = resolve_price_entry(recipe_id="glm53-fp8", model="unknown", model_family="")
        assert k_leg == "glm-5.3-flash"

        # 2. seed_default_aliases skips archived preferred recipes
        seeded = seed_default_aliases([
            {"recipe_id": "ergo-uncensored-308", "model_family": "ergo", "status": "archived"},
            {"recipe_id": "ergo-alt-400", "model_family": "ergo", "status": "staging"},
        ])
        assert seeded["ergo"]["recipe_id"] == "ergo-alt-400"

        # 3. set_model_alias(activate=True) pre-validates before mutating SQLite
        before_target = {a["alias"]: a["recipe_id"] for a in daemon.list_model_aliases()}["glm-5.3-flash"]
        with pytest.raises(PermissionError):
            daemon.set_model_alias("glm-5.3-flash", "dsv41-1214-uncensored", activate=True)
        after_target = {a["alias"]: a["recipe_id"] for a in daemon.list_model_aliases()}["glm-5.3-flash"]
        assert after_target == before_target

        # 4. SQL usage_totals_by_model & cached_tokens clamping & hours=0 All-Time requests
        daemon.store.add_request(
            ts=1000.0, tenant_id="u1", recipe_id="glm53-fp8", model="red-snow-5.3-flash-fp8",
            status="ok", prompt_tokens=100, cached_tokens=999, generated_tokens=50,
        )
        totals = daemon.store.usage_totals_by_model(since_ts=0.0)
        assert totals["summary"]["prompt_tokens"] == 100
        assert totals["summary"]["cached_tokens"] == 100  # clamped!
        assert totals["summary"]["uncached_prompt_tokens"] == 0

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/api/usage/requests?hours=0")
        resp = conn.getresponse()
        assert resp.status == 200
        reqs_all = json.loads(resp.read())["requests"]
        assert len(reqs_all) == 1 and reqs_all[0]["ts"] == 1000.0

        # 5. HTTP API security & malformed input guards
        raw_job = json.dumps({"kind": "custom_ops", "title": "blocked in read-only"}).encode("utf-8")
        conn.request("POST", "/api/jobs", body=raw_job, headers={"Content-Type": "application/json", "Content-Length": str(len(raw_job)), "X-Mirage-Control": "1"})
        assert conn.getresponse().status == 403
        conn.close()

        # Enable control and verify privileged kind + live_cmd are still blocked on POST /api/jobs
        daemon.control_enabled = True
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        for bad_body in (
            {"kind": "recipe_switch", "title": "bypass", "payload": {"recipe_id": "glm53-fp8"}},
            {"kind": "evo_cycle", "title": "bypass", "payload": {"run_id": "r1"}},
            {"kind": "custom_ops", "title": "rce", "payload": {"live_cmd": ["id"]}},
        ):
            raw = json.dumps(bad_body).encode("utf-8")
            conn.request("POST", "/api/jobs", body=raw, headers={"Content-Type": "application/json", "Content-Length": str(len(raw)), "X-Mirage-Control": "1"})
            r = conn.getresponse()
            r.read()
            assert r.status == 403

        # Malformed SSE since -> 400
        conn.request("GET", "/api/events?since=notanint")
        r_sse = conn.getresponse()
        r_sse.read()
        assert r_sse.status == 400
        conn.close()

        # 6. Alerts: unrestored terminated lease T_CEIL + stale governor fallback to live board temp
        now = time.time()
        with daemon.store.tx() as sconn:
            sconn.execute(
                """INSERT INTO leases(lease_id, scope, kind, priority, owner, reason, state,
                       t_ceil_mhz, t_ceil_restored, created_ts, heartbeat_ts, ttl_s, metadata_json)
                   VALUES ('lease-unrestored', 'cluster_gpu', 'GATE_WINDOW', 60, 'tester', 'test', 'released',
                       2200, 0, ?, ?, 60.0, '{}')""",
                (now - 30, now - 10),
            )
        for h_name, drv in daemon.derivers.items():
            drv.ingest({
                "ts": now,
                "host": h_name,
                "governor": {"board_c": 50.0, "cap_mhz": 2418, "age_s": 240.0},
                "temps": {"zone0": 86.0},
                "mem": {"MemTotal": int(128 * (1024 ** 3)), "MemAvailable": int(40 * (1024 ** 3))},
            })
        ov = daemon.overview()
        whats = [a["what"] for a in ov["alerts"]]
        assert any("T_CEIL not restored" in w for w in whats)
        assert any("thermal governor stale" in w for w in whats)
        assert any("86.0C >= 85C" in w for w in whats)
    finally:
        srv.shutdown()
        srv.server_close()
        daemon.close()


def test_kv_cache_inspect_safe_cleanup_and_maintenance_restart(tmp_path: Path):
    from miraged.http_api import make_server
    from miraged.runtime import FakeCluster

    cluster = load_cluster(str(CLUSTER_JSON))
    # Build an active Ergo dgpp recipe inside FakeCluster
    seed = MirageDaemon(
        cluster=cluster,
        db_path=str(tmp_path / "seed.db"),
        log_dir=str(tmp_path / "seed_logs"),
        collect=False,
        control_enabled=False,
        start_background=False,
    )
    seed.models.register_artifact(
        artifact_id="art-ergo-kv",
        kind="exl3_weights",
        name="Ergo KV Test",
        source_uri="local:///data/models/ergo",
        revision="test",
        sha256="d" * 64,
        size_bytes=100_000_000_000,
    )
    seed.models.save_recipe(
        recipe_id="ergo-uncensored-308",
        label="Ergo Uncensored 1M",
        model_family="ergo",
        served_model="ergo-uncensored-exl3-3.08bpw",
        base_artifact_id="art-ergo-kv",
        status="active",
        deploy={
            "kind": "containers",
            "hosts": cluster["host_names"],
            "containers": [f"ergo-unc-dgpp-r{i}" for i in range(4)],
            "health_mode": "prometheus",
            "health_path": "/health",
            "metrics_path": "/metrics/prometheus",
        },
        runtime_profile={"weights_per_rank_gib": 102.55, "max_context": 1048576},
    )
    recipes = seed.models.list_recipes()
    seed.close()

    fake = FakeCluster(cluster, recipes, active_recipe_id="ergo-uncensored-308")
    gib = 1024 ** 3
    fake.nvme_active_binding = "6278cc3389808715"
    for h in cluster["host_names"]:
        fake.nvme_dirs[h] = {
            "6278cc3389808715": {"bytes": 64 * gib, "has_index": True, "mtime": 2000.0},
            "4aee1c4a67746298": {"bytes": 64 * gib, "has_index": True, "mtime": 1500.0},
            "0385c465d984c512": {"bytes": 64 * gib, "has_index": False, "mtime": 1000.0},
        }
    fake.nvme_metrics = {
        "nvme_cache": {
            "enabled": True, "entries": 10, "spilled": 10, "restored": 0, "adopted": 4,
            "pending": 0, "worker_pending": 0, "bytes_used": int(1.9 * gib), "bytes_total": 64 * gib,
        },
        "prefix_cache": {"slots": 9, "entries": 9, "hits": 4, "tokens_saved": 211544},
    }

    daemon = MirageDaemon(
        cluster=cluster,
        db_path=str(tmp_path / "miraged.db"),
        log_dir=str(tmp_path / "logs"),
        interval_s=0.05,
        collect=True,
        control_enabled=True,
        remote_fn=fake.remote,
        http_fn=fake.http,
        sleep_fn=lambda _s: None,
        start_background=False,
    )
    # Register same recipe in daemon DB and seed live container states
    daemon.models.register_artifact(
        artifact_id="art-ergo-kv",
        kind="exl3_weights",
        name="Ergo KV Test",
        source_uri="local:///data/models/ergo",
        revision="test",
        sha256="d" * 64,
        size_bytes=100_000_000_000,
    )
    daemon.models.save_recipe(
        recipe_id="ergo-uncensored-308",
        label="Ergo Uncensored 1M",
        model_family="ergo",
        served_model="ergo-uncensored-exl3-3.08bpw",
        base_artifact_id="art-ergo-kv",
        status="active",
        deploy={
            "kind": "containers",
            "hosts": cluster["host_names"],
            "containers": [f"ergo-unc-dgpp-r{i}" for i in range(4)],
            "health_mode": "prometheus",
            "health_path": "/health",
            "metrics_path": "/metrics/prometheus",
        },
        runtime_profile={"weights_per_rank_gib": 102.55, "max_context": 1048576},
    )
    for i, h in enumerate(cluster["host_names"]):
        daemon.derivers[h].containers[f"ergo-unc-dgpp-r{i}"] = {"state": "running", "status": "Up"}

    daemon.jobs.start()
    srv = make_server(daemon, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]

    def call(method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        hdrs: dict[str, str] = {}
        raw = None
        if method in ("POST", "PUT", "DELETE"):
            raw = json.dumps(body or {}).encode("utf-8")
            hdrs = {"Content-Type": "application/json", "Content-Length": str(len(raw)), "X-Mirage-Control": "1"}
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf-8"))
        st = resp.status
        resp.close()
        conn.close()
        return st, data

    try:
        # 1. Inspect live KV cache status
        st, d = call("GET", "/api/kv-cache?refresh=1")
        assert st == 200
        kv = d["kv_cache"]
        assert kv["enabled"] is True and kv["entries"] == 10 and kv["adopted"] == 4
        assert kv["active_binding"] == "6278cc3389808715"
        assert kv["stale_count"] == 1
        assert kv["stale_disk_gib_cluster"] == 256.0
        assert kv["can_cleanup_stale"] is True

        # 2. Fail-closed: if active binding cannot be verified while running, cleanup MUST refuse
        fake.nvme_active_binding = None
        st_ref, d_ref = call("POST", "/api/kv-cache/cleanup", {"actor": "test"})
        assert st_ref == 409 and "refusing" in d_ref["error"]
        assert all(len(fake.nvme_dirs[h]) == 3 for h in cluster["host_names"])

        # 3. A different binding with an index is still usable after a switch back.
        fake.nvme_active_binding = "6278cc3389808715"
        st_cl, d_cl = call("POST", "/api/kv-cache/cleanup", {"actor": "test"})
        assert st_cl == 200
        assert d_cl["removed_bindings"] == ["0385c465d984c512"]
        assert d_cl["freed_gib"] == 256.0
        for h in cluster["host_names"]:
            assert set(fake.nvme_dirs[h]) == {"6278cc3389808715", "4aee1c4a67746298"}

        # 4. Fail-closed: include_active=True refused while engine is running
        st_wipe, _ = call("POST", "/api/kv-cache/cleanup", {"include_active": True, "actor": "test"})
        assert st_wipe == 409

        # 5. Privileged blocklist on POST /api/jobs blocks kv_maintenance_restart bypass
        st_blk, _ = call("POST", "/api/jobs", {"kind": "kv_maintenance_restart", "title": "bypass"})
        assert st_blk == 403

        # 6. One-click maintenance restart: respects in-flight guard, flushes KV, restarts, auto-cleans stale!
        for h in cluster["host_names"]:
            fake.nvme_dirs[h]["deadbeef01234567"] = {"bytes": 64 * gib, "has_index": False, "mtime": 900.0}
        daemon.health.latest["active"] = 1
        st_busy, d_busy = call("POST", "/api/kv-cache/maintenance-restart", {"actor": "studio"})
        assert st_busy == 409 and "in flight" in d_busy["error"]

        daemon.health.latest["active"] = 0
        fake.nvme_metrics["nvme_cache"]["adopted"] = 10
        st_go, d_go = call("POST", "/api/kv-cache/maintenance-restart", {"actor": "studio", "auto_cleanup": True})
        assert st_go == 202
        jid = d_go["job"]["job_id"]
        deadline = time.time() + 10.0
        final_job = None
        while time.time() < deadline:
            _, jresp = call("GET", f"/api/jobs/{jid}")
            final_job = jresp["job"]
            if final_job["state"] in ("succeeded", "failed", "cancelled"):
                break
            time.sleep(0.05)
        assert final_job is not None and final_job["state"] == "succeeded", final_job
        assert final_job["result"]["pre_entries"] == 10
        assert final_job["result"]["adopted"] == 10
        assert final_job["result"]["removed_bindings"] == ["deadbeef01234567"]
        assert final_job["result"]["freed_gib"] == 256.0
        for h in cluster["host_names"]:
            assert set(fake.nvme_dirs[h]) == {"6278cc3389808715", "4aee1c4a67746298"}

        # 7. Health can succeed even though the restarted engine adopted nothing.
        original_activate = daemon.runtime.activate
        def changed_binding(**kwargs):
            result = original_activate(**kwargs)
            fake.nvme_active_binding = "4aee1c4a67746298"
            fake.nvme_metrics["nvme_cache"].update(entries=0, adopted=0)
            return result

        daemon.runtime.activate = changed_binding
        for h in cluster["host_names"]:
            fake.nvme_dirs[h]["deadbeef01234567"] = {"bytes": 64 * gib, "has_index": False}
        job = daemon.maintenance_restart_kv(auto_cleanup=True)
        deadline = time.time() + 5
        while time.time() < deadline:
            final_job = daemon.jobs.get(job["job_id"])
            if final_job["state"] in ("failed", "succeeded"):
                break
            time.sleep(0.02)
        assert final_job["state"] == "failed" and "adopted=0" in final_job["error"]
        assert all(len(fake.nvme_dirs[h]) == 3 for h in cluster["host_names"])
    finally:
        srv.shutdown()
        srv.server_close()
        daemon.close()


def test_nvme_kv_scanner_detects_direct_and_nested_dsv41_bindings(tmp_path: Path):
    import subprocess

    from miraged.runtime import (
        ClusterRuntime,
        FakeCluster,
        NVME_BINDING_RE,
        NVME_OPEN_LOG_RE,
        _NVME_SCAN_PY,
    )

    # 1. Regex validation: direct Ergo and nested DeepSeek-V4.1 bindings accepted; traversal rejected
    m_direct = NVME_OPEN_LOG_RE.search("opened /data/dgpp-nvme-cache/6278cc3389808715/rank0.slab ok")
    assert m_direct and m_direct.group(1) == "6278cc3389808715"
    m_nested = NVME_OPEN_LOG_RE.search("opened /data/dgpp-nvme-cache/dsv41/a1b2c3d4e5f60718/rank0.slab ok")
    assert m_nested and m_nested.group(1) == "dsv41/a1b2c3d4e5f60718"
    assert NVME_BINDING_RE.match("6278cc3389808715")
    assert NVME_BINDING_RE.match("dsv41/a1b2c3d4e5f60718")
    assert not NVME_BINDING_RE.match("../a1b2c3d4e5f60718")
    assert not NVME_BINDING_RE.match("dsv41/not-a-hex-binding")

    # 2. Execute actual _NVME_SCAN_PY against a real directory tree containing both layouts
    cache_root = tmp_path / "dgpp-nvme-cache"
    direct_dir = cache_root / "6278cc3389808715"
    nested_active = cache_root / "dsv41" / "a1b2c3d4e5f60718"
    nested_stale = cache_root / "dsv41" / "deadbeef01234567"
    ignored_dir = cache_root / "dsv41" / "not_hex"
    for d in (direct_dir, nested_active, nested_stale, ignored_dir):
        d.mkdir(parents=True)
    (direct_dir / "rank0.slab").write_bytes(b"\x00" * 4096)
    (direct_dir / "rank0.index").write_bytes(b"idx")
    (nested_active / "rank0.slab").write_bytes(b"\x00" * 8192)
    (nested_active / "rank0.index").write_bytes(b"idx")
    (nested_stale / "rank0.slab").write_bytes(b"\x00" * 2048)

    scan_code = _NVME_SCAN_PY.replace("root='/data/dgpp-nvme-cache'", f"root={str(cache_root)!r}")
    res = subprocess.run([sys.executable, "-c", scan_code], capture_output=True, text=True, check=True)
    scanned = json.loads(res.stdout)
    assert scanned["exists"] is True
    by_binding = {d["binding"]: d for d in scanned["dirs"]}
    assert set(by_binding.keys()) == {
        "6278cc3389808715",
        "dsv41/a1b2c3d4e5f60718",
        "dsv41/deadbeef01234567",
    }
    assert by_binding["dsv41/a1b2c3d4e5f60718"]["has_index"] is True
    assert by_binding["dsv41/a1b2c3d4e5f60718"]["bytes"] >= 8192
    assert by_binding["dsv41/deadbeef01234567"]["has_index"] is False

    # 3. End-to-end ClusterRuntime inspect & stale cleanup preserves active nested dsv41 binding
    cluster = load_cluster(str(CLUSTER_JSON))
    recipe = {
        "recipe_id": "dsv41-exl3-35",
        "served_model": "deepseek-v41-flash-exl3-3.5bpw",
        "deploy": {
            "kind": "containers",
            "hosts": cluster["host_names"],
            "containers": [f"dsv41-exl3-r{i}" for i in range(4)],
            "health_mode": "prometheus",
            "health_path": "/health",
        },
    }
    fake = FakeCluster(cluster, [recipe], active_recipe_id="dsv41-exl3-35")
    gib = 1024 ** 3
    fake.nvme_active_binding = "dsv41/a1b2c3d4e5f60718"
    for h in cluster["host_names"]:
        fake.nvme_dirs[h] = {
            "dsv41/a1b2c3d4e5f60718": {"bytes": 32 * gib, "has_index": True, "mtime": 2000.0},
            "dsv41/deadbeef01234567": {"bytes": 32 * gib, "has_index": False, "mtime": 1000.0},
            "6278cc3389808715": {"bytes": 64 * gib, "has_index": True, "mtime": 1500.0},
        }
    fake.nvme_metrics = {
        "nvme_cache": {"enabled": True, "entries": 5, "pending": 0, "worker_pending": 0, "bytes_used": gib, "bytes_total": 64 * gib},
        "prefix_cache": {"slots": 4, "entries": 4, "hits": 2, "tokens_saved": 1024},
    }
    rt = ClusterRuntime(cluster=cluster, local_host=cluster["host_names"][0], remote_fn=fake.remote, http_fn=fake.http, sleep_fn=lambda _s: None)
    insp = rt.inspect_nvme_kv_cache(recipe)
    assert insp["active_binding"] == "dsv41/a1b2c3d4e5f60718"
    assert insp["stale_bindings"] == ["dsv41/deadbeef01234567"]
    assert insp["can_cleanup_stale"] is True

    cleaned = rt.cleanup_stale_nvme_kv_cache(recipe)
    assert cleaned["removed_bindings"] == ["dsv41/deadbeef01234567"]
    for h in cluster["host_names"]:
        assert set(fake.nvme_dirs[h]) == {"dsv41/a1b2c3d4e5f60718", "6278cc3389808715"}

    # 4. Generalized dsv41-* fallback container detection works for dsv41-1214-unc-r0 even without /metrics JSON
    recipe_1214 = {
        "recipe_id": "dsv41-1214-uncensored",
        "served_model": "deepseek-v41-flash-1214-uncensored",
        "deploy": {
            "kind": "containers",
            "hosts": cluster["host_names"],
            "containers": [f"dsv41-1214-unc-r{i}" for i in range(4)],
            "health_mode": "prometheus",
            "health_path": "/health",
        },
    }
    fake_1214 = FakeCluster(cluster, [recipe_1214], active_recipe_id="dsv41-1214-uncensored")
    fake_1214.nvme_active_binding = "dsv41-1214-unc/a1b2c3d4e5f60718"
    rt_1214 = ClusterRuntime(
        cluster=cluster,
        local_host=cluster["host_names"][0],
        remote_fn=fake_1214.remote,
        http_fn=fake_1214.http,
        sleep_fn=lambda _s: None,
    )
    insp_1214 = rt_1214.inspect_nvme_kv_cache(recipe_1214)
    assert insp_1214["dgpp_running"] is True
    assert insp_1214["active_binding"] == "dsv41-1214-unc/a1b2c3d4e5f60718"


def test_dsv41_generation_config_and_repetition_guard(tmp_path: Path):
    from miraged.gateway import _RepetitionGuard

    deploy_dir = Path(__file__).resolve().parents[1] / "runtime" / "experiments" / "ergo" / "deploy"
    gen_cfg = json.loads((deploy_dir / "dsv41_1214_uncensored_generation_config.json").read_text(encoding="utf-8"))
    assert gen_cfg["bos_token_id"] == 0
    assert gen_cfg["eos_token_id"] == 1
    assert gen_cfg["pad_token_id"] == 2
    assert gen_cfg["do_sample"] is True
    assert gen_cfg["temperature"] == 1.0
    assert gen_cfg["top_p"] == 1.0 and gen_cfg["top_k"] == 0
    assert gen_cfg["repetition_penalty"] == 1.0

    cfg_doc = json.loads((deploy_dir / "cluster_dsv41_1214_uncensored_nccl_w4.json").read_text(encoding="utf-8"))
    assert cfg_doc["engine"]["prefix_cache_gib"] == 3.25
    assert cfg_doc["engine"]["prefill"] == "exact"
    assert cfg_doc["engine"]["prefill_bf16_partials"] is False

    # Short quotes, variable lists, and visible repetitions are not sustained loops.
    for ch, sample in (
        ("thinking", "Quoted text: " + "Hmm " * 12),
        ("thinking", "HUMM, humm... Hmm! hum humMm，Humm？" * 2),
        ("thinking", " ".join(f"Hmm {i}" for i in range(500))),
        ("content", "Hmm — " * 600),
        ("thinking", "-" * 4000),
        ("thinking", "| --- " * 600),
        ("thinking", "\n" * 4000),
        ("thinking", "Wait, let me check. " * 10),
        ("thinking", "human hummingbird hummus hmm, a good question. " * 8),
        ("content", "hello " * 100),
        ("content", " ".join(f"item_{i}" for i in range(600))),
    ):
        g_ok = _RepetitionGuard()
        assert g_ok.observe(ch, sample) is None, f"unexpected false positive for {ch}"

    # Adapter force_finish closes an open thinking block once and is idempotent.
    ad = OpenAIToAnthropicStreamAdapter(req_model="deepseek-v4.1-flash")
    _ = ad.feed(
        b'data: {"id":"c1","model":"deepseek-v41-flash-1214-uncensored","choices":[{"index":0,"delta":{"reasoning_content":"Hmm"},"finish_reason":null}]}\n\n'
    )
    closed = b"".join(ad.force_finish("length")).decode("utf-8")
    assert '"signature_delta"' in closed
    assert '"content_block_stop"' in closed
    assert '"stop_reason":"max_tokens"' in closed
    assert "event: message_stop" in closed
    assert ad.force_finish("length") == []

    # End-to-end gateway test: sampling preservation + streaming loop guard + trace metadata.
    seen_bodies: list[tuple[str, dict[str, Any]]] = []
    sent_chunks: dict[str, int] = {"anth": 0, "oai": 0}
    upstream_aborted = {"anth": False, "oai": False}

    class LoopUpstreamHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            seen_bodies.append((self.path, body))
            prompt_txt = str((body.get("messages") or [{}])[-1].get("content") or "")
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()

                def emit(line: bytes) -> None:
                    self.wfile.write(f"{len(line):x}\r\n".encode("ascii") + line + b"\r\n")
                    self.wfile.flush()

                path = self.path.split("?", 1)[0]
                if path in ("/v1/messages", "/v1/responses"):
                    repeat = "0123456789abcdef" * 96
                    if path == "/v1/messages":
                        delta = {"type": "thinking_delta", "thinking": repeat}
                        if prompt_txt == "VISIBLE":
                            delta = {"type": "text_delta", "text": repeat}
                        obj = {"type": "content_block_delta", "index": 0, "delta": delta}
                        end = b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
                    else:
                        obj = {"type": "response.reasoning_text.delta", "sequence_number": 8, "delta": repeat}
                        end = b'event: response.completed\ndata: {"type":"response.completed","sequence_number":9}\n\n'
                    event = b"event: " + obj["type"].encode() + b"\ndata: " + json.dumps(obj).encode() + b"\n"
                    if prompt_txt == "SPLIT":
                        emit(event)  # Blank line arrives in the next transport chunk.
                        time.sleep(0.03)
                        try:
                            emit(b"\n" + end)
                        except OSError:
                            return
                    else:
                        emit(event + b"\n" + end)
                elif prompt_txt == "BATCHED":
                    payload = {"choices": [{"delta": {"reasoning_content": "一二三" * 600}}]}
                    emit(b"data: " + json.dumps(payload, ensure_ascii=False).encode() + b"\n\ndata: [DONE]\n\n")
                elif prompt_txt == "ONLY_REASONING":
                    emit(b'data: {"choices":[{"delta":{"reasoning_content":"processing"},"finish_reason":"length"}],"usage":{"prompt_tokens":10,"completion_tokens":5}}\n\ndata: [DONE]\n\n')
                elif "LOOP_THINK" in prompt_txt:
                    tag = "oai" if "OAI" in prompt_txt else "anth"
                    try:
                        for i in range(1200):
                            sent_chunks[tag] = i + 1
                            payload = json.dumps({
                                "id": "c-loop",
                                "model": body.get("model", "m"),
                                "choices": [{"index": 0, "delta": {"reasoning_content": "Hmm — "}, "finish_reason": None}],
                            }, ensure_ascii=False).encode("utf-8")
                            emit(b"data: " + payload + b"\n\n")
                            if i % 50 == 49:
                                time.sleep(0.01)
                    except OSError:
                        upstream_aborted[tag] = True
                        return
                    emit(b'data: {"id":"c-loop","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n')
                    emit(b"data: [DONE]\n\n")
                else:
                    p1 = b'data: {"id":"c-ok","model":"m","choices":[{"index":0,"delta":{"reasoning_content":"Let me inspect."},"finish_reason":null}]}\n\n'
                    p2 = b'data: {"id":"c-ok","model":"m","choices":[{"index":0,"delta":{"content":"Done."},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"completion_tokens_details":{"reasoning_tokens":3}},"timings":{"predicted_n":5,"predicted_per_second":62.5}}\n\n'
                    emit(p1)
                    emit(p2)
                    emit(b"data: [DONE]\n\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                return
            if prompt_txt == "LEGACY_BUFFERED_LOOP":
                out = json.dumps({
                    "content": [{"type": "thinking", "thinking": "0123456789abcdef" * 96}],
                    "usage": {"input_tokens": 33, "output_tokens": 404},
                    "stop_reason": "max_tokens",
                }).encode()
            else:
                out = json.dumps({
                    "id": "c-ns",
                    "model": body.get("model", "m"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1},
                }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(out)

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), LoopUpstreamHandler)
    up_srv.daemon_threads = True
    threading.Thread(target=up_srv.serve_forever, daemon=True).start()
    up_addr = f"127.0.0.1:{up_srv.server_address[1]}"

    cluster = load_cluster(str(CLUSTER_JSON))
    daemon = MirageDaemon(
        cluster=cluster,
        db_path=str(tmp_path / "miraged.db"),
        log_dir=str(tmp_path / "logs"),
        collect=False,
        control_enabled=True,
        start_background=False,
    )
    active_state = {
        "recipe": {
            "recipe_id": "dsv41-1214-uncensored",
            "model_family": "deepseek_v41",
            "served_model": "deepseek-v41-flash-1214-uncensored",
            "runtime_profile": {"openai_only": True, "anthropic_compat": "translate"},
            "deploy": {"metrics_path": "/metrics/prometheus"},
        }
    }
    daemon.detect_active_recipe = lambda: active_state["recipe"]  # type: ignore[method-assign]
    daemon.resolve_model_alias = lambda _m: (None, None)  # type: ignore[method-assign]
    completed_calls: list[dict[str, Any]] = []
    orig_complete = daemon.on_gateway_request_complete

    def spy_complete(**kwargs: Any) -> Any:
        completed_calls.append(dict(kwargs))
        return orig_complete(**kwargs)

    daemon.on_gateway_request_complete = spy_complete  # type: ignore[method-assign]

    gw_srv, _gw = make_gateway_server(
        daemon,
        "127.0.0.1",
        0,
        upstream=up_addr,
        upstream_key=UPSTREAM_KEY,
    )
    threading.Thread(target=gw_srv.serve_forever, daemon=True).start()
    try:
        tok = "sk-mirage-loopguard-test"
        daemon.tenants.register_tenant(tenant_id="t-loop", label="Loop User", raw_token=tok, learning_mode="shared")

        # 1. Both wire protocols must preserve the model's sampling defaults.
        c, _, _ = _post(gw_srv.server_address[1], "/v1/messages", {"model": "deepseek-v41-flash-1214-uncensored", "messages": [{"role": "user", "content": "hi"}]}, tok)
        assert c == 200
        assert "presence_penalty" not in seen_bodies[-1][1]
        c, _, _ = _post(gw_srv.server_address[1], "/v1/chat/completions", {
            "model": "deepseek-v41-flash-1214-uncensored", "temperature": 0.9,
            "messages": [{"role": "user", "content": "hi"}],
        }, tok)
        assert c == 200 and "presence_penalty" not in seen_bodies[-1][1]

        # 2. Explicit temperature=0 -> presence_penalty NOT injected (greedy preserved).
        c, _, _ = _post(gw_srv.server_address[1], "/v1/messages", {"model": "deepseek-v41-flash-1214-uncensored", "temperature": 0, "messages": [{"role": "user", "content": "hi"}]}, tok)
        assert c == 200
        assert "presence_penalty" not in seen_bodies[-1][1]

        # 3. Explicit presence_penalty=0 -> caller value preserved.
        c, _, _ = _post(gw_srv.server_address[1], "/v1/chat/completions", {"model": "deepseek-v41-flash-1214-uncensored", "presence_penalty": 0, "messages": [{"role": "user", "content": "hi"}]}, tok)
        assert c == 200
        assert seen_bodies[-1][1].get("presence_penalty") == 0
        c, _, _ = _post(gw_srv.server_address[1], "/v1/messages", {
            "model": "deepseek-v41-flash-1214-uncensored", "messages": [{"role": "user", "content": "hi"}],
            "presence_penalty": 0.25, "thinking": {"type": "enabled", "budget_tokens": 4096},
            "output_config": {"effort": "medium"}, "max_tokens": 8192,
        }, tok)
        sent = seen_bodies[-1][1]
        assert c == 200 and sent["presence_penalty"] == 0.25
        assert sent["reasoning_effort"] == "medium" and sent["max_tokens"] == 8192
        c, _, _ = _post(gw_srv.server_address[1], "/v1/messages", {
            "model": "deepseek-v41-flash-1214-uncensored", "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "adaptive"}, "output_config": {"effort": "minimal"},
        }, tok)
        assert c == 200 and seen_bodies[-1][1].get("reasoning_effort") == "minimal"

        # 4. Normal streaming records sampling & reasoning_chars.
        c, _, raw_ok = _post(gw_srv.server_address[1], "/v1/messages", {"model": "deepseek-v41-flash-1214-uncensored", "temperature": 0.8, "stream": True, "messages": [{"role": "user", "content": "ok-trace-check"}]}, tok)
        assert c == 200
        assert b"Done." in raw_ok
        deadline = time.monotonic() + 2.0
        matched: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            for call in list(completed_calls):
                if call.get("sampling") == {"temperature": 0.8}:
                    matched = call
                    break
            if matched is not None:
                break
            time.sleep(0.02)
        assert matched is not None, f"expected sampling=0.8 call, got {completed_calls!r} reqs={daemon.store.recent_requests(limit=5)!r}"
        assert matched["reasoning_chars"] == len("Let me inspect.")
        assert matched["reasoning_tokens"] == 3 and matched["decode_tok_s"] == 62.5
        # Wait briefly for orig_complete to finish writing the trace file.
        deadline = time.monotonic() + 2.0
        found_trace = False
        while time.monotonic() < deadline and not found_trace:
            for fp in (tmp_path / "traces").rglob("*.jsonl") if (tmp_path / "traces").exists() else ():
                for ln in fp.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    obj = json.loads(ln)
                    tr = obj.get("trace") or obj
                    if tr.get("sampling") == {"temperature": 0.8} and tr.get("reasoning_chars") == len("Let me inspect."):
                        found_trace = True
                        break
            if not found_trace:
                time.sleep(0.02)
        assert found_trace

        # 5. A loop is a failed stream. Reporting a length limit invites resuming it.
        c, _, raw_anth = _post(gw_srv.server_address[1], "/v1/messages", {"model": "deepseek-v41-flash-1214-uncensored", "stream": True, "messages": [{"role": "user", "content": "LOOP_THINK"}]}, tok)
        assert c == 200
        txt_anth = raw_anth.decode("utf-8")
        assert txt_anth.count("event: error") == 1
        assert "reasoning_loop" in txt_anth and '"type":"api_error"' in txt_anth
        assert '"stop_reason":"max_tokens"' not in txt_anth
        assert "event: message_stop" not in txt_anth
        assert sent_chunks["anth"] < 600
        deadline = time.monotonic() + 2.0
        recent: list[dict[str, Any]] = []
        while time.monotonic() < deadline:
            recent = daemon.store.recent_requests(limit=1)
            if recent and (recent[0].get("error_msg") or "").startswith("loop_guard:thinking:"):
                break
            time.sleep(0.02)
        assert recent and (recent[0].get("error_msg") or "").startswith("loop_guard:thinking:")
        assert recent[0]["status"] == "loop_guard" and recent[0]["decode_tok_s"] is None
        assert recent[0]["generated_tokens"] > 0 and "estimated_tokens" in recent[0]["error_msg"]
        assert all("LOOP_THINK" not in str(call.get("req_json") or "") for call in list(completed_calls))

        for prompt, status in (("BATCHED", "loop_guard"), ("ONLY_REASONING", "reasoning_limit")):
            before = recent[0]["id"]
            c, _, raw = _post(gw_srv.server_address[1], "/v1/messages", {"model": "deepseek-v41-flash-1214-uncensored", "stream": True, "messages": [{"role": "user", "content": prompt}]}, tok)
            assert c == 200
            if status == "loop_guard":
                assert raw.count(b"event: error") == 1 and b"reasoning_loop" in raw
                assert b"message_stop" not in raw and b"max_tokens" not in raw
            else:
                assert b"event: error" not in raw and b'"stop_reason":"max_tokens"' in raw
                assert raw.count(b"event: message_stop") == raw.count(b"event: content_block_stop") == 1
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                recent = daemon.store.recent_requests(limit=1)
                if recent[0]["id"] != before:
                    break
                time.sleep(0.01)
            assert recent[0]["id"] != before and recent[0]["status"] == status
            assert all(prompt not in str(call.get("req_json") or "") for call in list(completed_calls))

        # 6. OpenAI also receives a terminal error, with no successful completion.
        c, _, raw_oai = _post(gw_srv.server_address[1], "/v1/chat/completions", {"model": "deepseek-v41-flash-1214-uncensored", "stream": True, "messages": [{"role": "user", "content": "LOOP_THINK OAI"}]}, tok)
        assert c == 200
        txt_oai = raw_oai.decode("utf-8")
        err = json.loads(txt_oai.strip().splitlines()[-1].removeprefix("data: "))["error"]
        assert err["code"] == "reasoning_loop" and err["type"] == "server_error"
        assert '"finish_reason":"length"' not in txt_oai and "[DONE]" not in txt_oai
        assert sent_chunks["oai"] < 600

        # 7. Other recipes do not receive dsv41 presence_penalty injection.
        active_state["recipe"] = {
            "recipe_id": "ergo-uncensored-308",
            "model_family": "ergo",
            "served_model": "ergo-uncensored-exl3-3.08bpw",
            "runtime_profile": {"openai_only": True, "anthropic_compat": "translate"},
            "deploy": {"metrics_path": "/metrics/prometheus"},
        }
        c, _, _ = _post(gw_srv.server_address[1], "/v1/chat/completions", {"model": "ergo-uncensored-exl3-3.08bpw", "messages": [{"role": "user", "content": "hi"}]}, tok)
        assert c == 200
        assert "presence_penalty" not in seen_bodies[-1][1]

        active_state["recipe"] = {"recipe_id": "kimi-k31-v2", "model_family": "kimi_k31",
                                  "served_model": "kimi", "runtime_profile": {"anthropic_compat": "native"}}
        for endpoint, prompt in (("/v1/messages", "VISIBLE"), ("/v1/messages", "SPLIT"),
                                 ("/v1/messages", "LOOP"), ("/v1/responses", "LOOP")):
            c, headers, raw = _post(gw_srv.server_address[1], endpoint, {
                "model": "kimi", "stream": True, "messages": [{"role": "user", "content": prompt}],
            }, tok)
            assert c == 200 and "x-mirage-compat" not in headers
            assert seen_bodies[-1][0] == endpoint
            if prompt == "VISIBLE":
                assert b"message_stop" in raw and b"reasoning_loop" not in raw
                continue
            assert raw.count(b"\n\nevent: error\ndata: ") == 1
            assert b"message_stop" not in raw and b"response.completed" not in raw
            last = json.loads(raw.strip().splitlines()[-1].removeprefix(b"data: "))
            assert last["type"] == "error" and b"reasoning_loop" in raw
            if endpoint == "/v1/messages":
                assert last["error"]["type"] == "api_error"
            else:
                assert last["sequence_number"] == 9 and last["code"] == "reasoning_loop"

        # Claude Code can repeat the same stream=false fallback more than once.
        def messages(session, **params):
            return _post(gw_srv.server_address[1], "/v1/messages?beta=true", {
                "model": "kimi", "messages": [{"role": "user", "content": "LOOP"}], **params,
            }, tok, session=session)

        _, _, raw = messages("one", stream=True)
        assert b"reasoning_loop" in raw
        assert messages("other", stream=False)[0] == 200
        assert messages("one", stream=False, temperature=0.8)[0] == 200
        before = len(seen_bodies)
        for _ in range(2):
            status, _, body = messages("one", stream=False)
            assert status == 400 and b"reasoning_loop" in body and len(seen_bodies) == before
        # Blocked non-stream fallbacks must be recorded in the request ledger.
        recent_fb = daemon.store.recent_requests(limit=2)
        assert len(recent_fb) == 2
        assert all(
            r["status"] == "loop_fallback"
            and r["error_msg"] == "loop_fallback:blocked_non_stream_retry"
            and r["decode_tok_s"] is None
            for r in recent_fb
        )
        assert _gw.loop_fallback_blocked == 2

        # Switching transport does not turn a rejected generation into new work.
        before_stream = len(seen_bodies)
        c_retry, _, raw_retry = messages("one", stream=True)
        assert c_retry == 400 and b"reasoning_loop" in raw_retry
        assert len(seen_bodies) == before_stream
        assert _gw.loop_stream_retries == 1
        retry_row = daemon.store.recent_requests(limit=1)[0]
        assert retry_row["status"] == "loop_fallback" and retry_row["stream"] == 1
        assert retry_row["generated_tokens"] == 0 and "stream_retry" in retry_row["error_msg"]

        # Unrelated session / sampling stream must not be flagged as a loop stream retry.
        c_other, _, _ = messages("other", stream=True)
        assert c_other == 200 and _gw.loop_stream_retries == 1

        previous = _gw._perf
        _gw._perf = lambda: previous() + 16
        assert messages("one", stream=False)[0] == 200
        c, _, raw = _post(gw_srv.server_address[1], "/v1/messages", {
            "model": "kimi", "messages": [{"role": "user", "content": "LEGACY_BUFFERED_LOOP"}],
        }, tok)
        assert c == 400 and b"reasoning_loop" in raw and b"0123456789" not in raw
    finally:
        gw_srv.shutdown()
        gw_srv.server_close()
        up_srv.shutdown()
        up_srv.server_close()
        daemon.close()


def test_kimi_reasoning_stops_before_buffered_reply_and_releases_slot(tmp_path: Path, monkeypatch):
    """Real Kimi parser, front and gateway. Only the token source is synthetic."""
    import secrets
    import miraged.gateway as gateway

    monkeypatch.syspath_prepend(str(TP4_DIR.parents[1] / "kimi_k31"))
    import serve as kimi

    class Tokens:
        pieces = tuple(bytes([i]) for i in range(256))

        def encode(self, text):
            return list(text.encode())

    class Worker:
        healthy = True
        draft = False
        stages = ()
        history = ()
        capacity = 1 << 20
        starts = 0

        def prefill(self, ids, marks, images, report):
            self.starts += 1
            report(3, len(ids), len(ids))
            return 3, [0.] * 65 + [1.]

        def greedy_step(self, tok):
            return tok

    worker = Worker()
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), kimi.Handler)
    upstream.engine = kimi.Engine(Tokens(), worker, None)
    upstream.key = UPSTREAM_KEY.encode()
    daemon = MirageDaemon(cluster=load_cluster(str(CLUSTER_JSON)), db_path=str(tmp_path / "db"),
                          log_dir=str(tmp_path / "logs"), collect=False, control_enabled=False,
                          start_background=False)
    daemon.detect_active_recipe = lambda: dict(recipe_id="kimi-k31-v2", model_family="kimi_k31",
                                               served_model="kimi", runtime_profile={"anthropic_compat": "native"})
    daemon.resolve_model_alias = lambda name: (None, None)
    learned = []
    daemon.on_gateway_request_complete = lambda **kw: learned.append(kw)
    token = secrets.token_hex(20)
    daemon.tenants.register_tenant(tenant_id="local", label="local", raw_token=token, learning_mode="shared")
    server, state = make_gateway_server(daemon, "127.0.0.1", 0,
                                        upstream=f"127.0.0.1:{upstream.server_port}", upstream_key=UPSTREAM_KEY)
    for srv in (upstream, server):
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": .02}, daemon=True).start()

    def call(path="/v1/messages", session="original", **options):
        body = dict(model="kimi", max_tokens=2048, messages=[dict(role="user", content="question")],
                    thinking={"type": "adaptive"})
        body.update(options)
        if path == "/v1/chat/completions":
            body["chat_template_kwargs"] = {"enable_thinking": True}
        return _post(server.server_port, path, body, token, session=session)

    def row(count):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            rows = daemon.store.recent_requests(limit=count)
            if len(rows) == count and not state.list_in_flight():
                return rows[0]
            time.sleep(.01)
        raise AssertionError("missing request ledger row")

    try:
        code, _, raw = call()
        assert code == 400 and b"reasoning_loop" in raw and b"A" * 32 not in raw
        assert not upstream.engine.running and upstream.engine.healthy
        assert upstream.engine.generated == 1024
        first = row(1)
        assert first["status"] == "loop_guard" and "thinking:p=1:r=1024" in first["error_msg"]
        assert first["generated_tokens"] == 1024 and first["cached_tokens"] == 3
        assert first["decode_tok_s"] is None and first["prompt_tokens"] > 3
        assert call(stream=True)[0] == 400
        assert row(2)["status"] == "loop_fallback" and worker.starts == 1
        assert call("/v1/chat/completions")[0] == 400
        assert row(3)["status"] == "loop_guard" and worker.starts == 2
        # An exhausted budget with only reasoning must not become a positive example.
        assert call(max_tokens=19)[0] == 200
        assert row(4)["status"] == "reasoning_limit"
        assert not learned
        code, _, raw = call(thinking={"type": "disabled"})
        assert code == 200 and b"A" * 2048 in raw and row(5)["status"] == "ok"
        assert worker.starts == 4
        # A stream may contain XTML delimiters which consume tokens but never
        # become visible deltas. Only the producer knows the actual count.
        from tokenizer import CLOSE, OPEN, SEP
        generated = upstream.engine.generated
        script = iter([CLOSE, *b"think", SEP, OPEN, *b"think", SEP] + [65] * 2048)
        worker.greedy_step = lambda tok: next(script)
        c, headers, raw = call(stream=True, session="fresh")
        assert c == 200 and raw.count(b"event: error") == 1 and b"reasoning_loop" in raw
        assert b"message_stop" not in raw and b"mirage_loop" not in raw
        assert "x-mirage-loop-guard" not in headers
        stopped = row(6)
        assert stopped["status"] == "loop_guard" and "estimated" not in stopped["error_msg"]
        assert stopped["generated_tokens"] == upstream.engine.generated - generated == 1039
        assert stopped["cached_tokens"] == 3 and stopped["decode_tok_s"] is None
        assert call(session="fresh")[0] == 400 and worker.starts == 5
        worker.greedy_step = lambda tok: tok
        monkeypatch.setattr(gateway, "_LOOP_GUARD_ENABLED", False)
        assert call()[0] == 200 and row(8)["status"] == "reasoning_limit"
        assert worker.starts == 6
    finally:
        for srv in (server, upstream):
            srv.shutdown()
            srv.server_close()
        daemon.close()


def test_gateway_incomplete_sse_surfaces_error_and_records_upstream_error(tmp_path: Path):
    """Incomplete HTTP 200 SSE streams reaching EOF without protocol terminators must NOT be recorded as ok."""
    completed_callbacks: list[dict[str, Any]] = []

    class IncompleteSSEUpstream(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads((self.rfile.read(length) if length else b"{}").decode("utf-8"))
            mode = str((body.get("messages") or [{}])[-1].get("content") or "")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()

            def emit(raw: bytes) -> None:
                if not raw:
                    return
                self.wfile.write(f"{len(raw):x}\r\n".encode("ascii") + raw + b"\r\n")
                self.wfile.flush()

            msg_start = (
                b'event: message_start\n'
                b'data: {"type":"message_start","message":{"id":"msg_inc","type":"message","role":"assistant",'
                b'"model":"kimi-k3.1-pro-v2","content":[],"stop_reason":null,"stop_sequence":null,'
                b'"usage":{"input_tokens":55,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":0}}}\n\n'
            )
            block_start = (
                b'event: content_block_start\n'
                b'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}\n\n'
            )
            block_delta = (
                b'event: content_block_delta\n'
                b'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Synthetic start. "}}\n\n'
            )

            if mode == "ANTH_CLOSED_MID_THINKING":
                # Reproduces exact Claude 2.1.348 console_closed-01.body: clean chunked EOF with no message_stop.
                emit(msg_start + block_start + block_delta)
            elif mode == "ANTH_DELTA_NO_STOP":
                # Even message_delta(stop_reason=max_tokens) without message_stop is incomplete!
                emit(
                    msg_start + block_start + block_delta
                    + b'event: message_delta\n'
                    b'data: {"type":"message_delta","delta":{"stop_reason":"max_tokens","stop_sequence":null},"usage":{"output_tokens":12}}\n\n'
                )
            elif mode == "ANTH_PING_ONLY":
                emit(b'event: ping\ndata: {"type":"ping"}\n\n')
            elif mode == "ANTH_EMPTY":
                pass
            elif mode == "ANTH_MID_LINE_TRUNC":
                emit(msg_start + b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0')
            elif mode == "ANTH_STOP_NO_TRAIL_NL":
                emit(
                    msg_start + block_start + block_delta
                    + b'event: message_delta\n'
                    b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":7}}\n\n'
                    + b'event: message_stop\ndata: {"type":"message_stop"}'
                )
            elif mode == "ANTH_UPSTREAM_ERROR":
                # Explicit upstream SSE error must stay single error event (no duplicate error emitted by gateway).
                emit(
                    msg_start + block_start + block_delta
                    + b'event: error\ndata: {"type":"error","error":{"type":"api_error","message":"Local fixture interruption."}}\n\n'
                )
            elif mode == "OAI_MISSING_DONE":
                emit(
                    b'data: {"id":"c-1","model":"kimi-k3.1-pro-v2","choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]}\n\n'
                )
            elif mode == "OAI_FINISH_MISSING_DONE":
                emit(
                    b'data: {"id":"c-2","model":"kimi-k3.1-pro-v2","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\n'
                )
            elif mode == "OAI_ERROR_TAIL":
                emit(b'data: {"error":{"message":"explicit tail"}}')
            elif mode == "ANTH_ERROR_BROKEN_HTTP":
                emit(b'event: error\ndata: {"type":"error","error":{"message":"explicit before disconnect"}}\n\n')
                self.close_connection = True  # No terminating HTTP chunk.
                return
            elif mode == "ANTH_NAMED_ERROR":
                emit(msg_start + b'event: error\ndata: {"message":"local interruption"}\n\n')
            elif mode in ("RESP_CANCELLED", "RESP_INCOMPLETE"):
                status = mode[5:].lower()
                emit(b'data: {"type":"response.output_text.delta","delta":"partial"}\n\n')
                emit(b"data: " + json.dumps({
                    "type": "response." + status,
                    "response": {"status": status, "usage": {"input_tokens": 5, "output_tokens": 3}},
                }).encode() + b"\n\n")
            elif mode == "RESP_MISSING_TERMINAL":
                emit(
                    b'event: response.output_text.delta\n'
                    b'data: {"type":"response.output_text.delta","sequence_number":3,"delta":"partial"}\n\n'
                )
            elif mode == "RESP_FAILED":
                emit(
                    b'event: response.failed\n'
                    b'data: {"type":"response.failed","sequence_number":4,"response":{"id":"r1","error":{"code":"server_error","message":"upstream failed"}}}\n\n'
                )
            elif mode == "RESP_FLAT_ERROR":
                emit(
                    b'event: error\n'
                    b'data: {"type":"error","code":"server_error","message":"flat responses error","param":null,"sequence_number":5}\n\n'
                )

            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), IncompleteSSEUpstream)
    threading.Thread(target=up_srv.serve_forever, daemon=True).start()
    up_addr = f"127.0.0.1:{up_srv.server_address[1]}"

    cluster = load_cluster(str(CLUSTER_JSON))
    daemon = MirageDaemon(
        cluster=cluster,
        db_path=str(tmp_path / "miraged.db"),
        log_dir=str(tmp_path / "logs"),
        collect=False,
        control_enabled=True,
        start_background=False,
    )
    orig_complete = daemon.on_gateway_request_complete

    def _spy_complete(**kwargs: Any) -> None:
        completed_callbacks.append(kwargs)
        orig_complete(**kwargs)

    daemon.on_gateway_request_complete = _spy_complete  # type: ignore[method-assign]
    gw_srv, gw = make_gateway_server(daemon, "127.0.0.1", 0, upstream=up_addr, upstream_key=UPSTREAM_KEY)
    threading.Thread(target=gw_srv.serve_forever, daemon=True).start()
    try:
        daemon.models.register_artifact(
            artifact_id="art-kimi-sse",
            kind="base_weights",
            name="Kimi V2",
            source_uri="local:///data/models/kimi",
            revision="test",
            sha256="d" * 64,
            size_bytes=100_000_000_000,
        )
        daemon.models.save_recipe(
            recipe_id="kimi-k31-v2",
            label="Kimi V2",
            model_family="kimi_k31",
            served_model="kimi-k3.1-pro-v2",
            base_artifact_id="art-kimi-sse",
            status="active",
            deploy={"kind": "containers", "hosts": cluster["host_names"], "containers": [f"mirage-k31-v2-r{i}" for i in range(4)]},
            runtime_profile={"anthropic_compat": "native"},
        )
        daemon._active_recipe_override = "kimi-k31-v2"
        tok = "sk-mirage-sse-integrity"
        daemon.tenants.register_tenant(tenant_id="sse-user", label="SSE", raw_token=tok, learning_mode="isolated")

        def wait_latest(prev_id: int) -> dict[str, Any]:
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                rows = daemon.store.recent_requests(limit=1, tenant_id="sse-user")
                if rows and rows[0]["id"] != prev_id:
                    return rows[0]
                time.sleep(0.01)
            raise AssertionError("timed out waiting for ledger record")

        def _parse_sse_frames(raw: bytes) -> list[tuple[str | None, dict[str, Any]]]:
            frames: list[tuple[str | None, dict[str, Any]]] = []
            for block in raw.decode("utf-8", errors="replace").split("\n\n"):
                if not block.strip():
                    continue
                ev_name: str | None = None
                data_lines: list[str] = []
                for ln in block.splitlines():
                    if ln.startswith("event:"):
                        ev_name = ln[6:].strip()
                    elif ln.startswith("data:"):
                        data_lines.append(ln[5:].strip())
                if data_lines:
                    try:
                        frames.append((ev_name, json.loads("\n".join(data_lines))))
                    except ValueError:
                        pass
            return frames

        last_id = 0
        # 1. Native Anthropic incomplete EOF cases (including exact console_closed, delta-without-stop, ping-only, empty, mid-line).
        for mode in (
            "ANTH_CLOSED_MID_THINKING",
            "ANTH_DELTA_NO_STOP",
            "ANTH_PING_ONLY",
            "ANTH_EMPTY",
            "ANTH_MID_LINE_TRUNC",
        ):
            code, _, raw = _post(
                gw.listen_port,
                "/v1/messages",
                {"model": "kimi-k3.1-pro-v2", "stream": True, "max_tokens": 32000, "messages": [{"role": "user", "content": mode}]},
                tok,
            )
            assert code == 200
            frames = _parse_sse_frames(raw)
            err_frames = [(ev, obj) for ev, obj in frames if obj.get("type") == "error"]
            assert len(err_frames) == 1, f"{mode}: expected 1 SSE error frame, got {frames!r}"
            assert err_frames[0][0] == "error"
            assert err_frames[0][1]["error"]["type"] == "api_error"
            assert "missing message_stop" in err_frames[0][1]["error"]["message"]
            assert not any(obj.get("type") == "message_stop" for _, obj in frames)
            row = wait_latest(last_id)
            last_id = row["id"]
            assert row["status"] == "upstream_error", f"{mode}: got {row!r}"
            assert "missing message_stop" in (row["error_msg"] or "")
            assert row["decode_tok_s"] is None and row["tpot_ms"] is None and row["prefill_tok_s"] is None

        assert gw.incomplete_streams == 5
        assert completed_callbacks == []

        # 2. Explicit upstream SSE error must remain single error event (no duplicate error synthesized).
        code, _, raw = _post(
            gw.listen_port,
            "/v1/messages",
            {"model": "kimi-k3.1-pro-v2", "stream": True, "max_tokens": 32000, "messages": [{"role": "user", "content": "ANTH_UPSTREAM_ERROR"}]},
            tok,
        )
        assert code == 200
        err_frames = [obj for _, obj in _parse_sse_frames(raw) if obj.get("type") == "error"]
        assert len(err_frames) == 1
        assert err_frames[0]["error"]["message"] == "Local fixture interruption."
        row = wait_latest(last_id)
        last_id = row["id"]
        assert row["status"] == "upstream_error"
        assert row["error_msg"] == "Local fixture interruption."
        assert gw.incomplete_streams == 5  # explicit upstream error, not silent EOF truncation

        # 3. Trailing message_stop without final newline still counts as complete ok!
        code, _, raw = _post(
            gw.listen_port,
            "/v1/messages",
            {"model": "kimi-k3.1-pro-v2", "stream": True, "max_tokens": 32000, "messages": [{"role": "user", "content": "ANTH_STOP_NO_TRAIL_NL"}]},
            tok,
        )
        assert code == 200
        frames = _parse_sse_frames(raw)
        assert any(obj.get("type") == "message_stop" for _, obj in frames)
        assert raw.endswith(b"\n\n")  # End the SSE frame even when the last data line lacks LF.
        assert not any(obj.get("type") == "error" for _, obj in frames)
        row = wait_latest(last_id)
        last_id = row["id"]
        assert row["status"] == "ok" and row["error_msg"] is None
        deadline = time.monotonic() + 2.0
        while not completed_callbacks and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(completed_callbacks) == 1

        # 4. Native OpenAI /v1/chat/completions missing [DONE] (both mid-stream and post-finish_reason).
        for mode in ("OAI_MISSING_DONE", "OAI_FINISH_MISSING_DONE"):
            code, _, raw = _post(
                gw.listen_port,
                "/v1/chat/completions",
                {"model": "kimi-k3.1-pro-v2", "stream": True, "messages": [{"role": "user", "content": mode}]},
                tok,
            )
            assert code == 200
            err_frames = [obj for _, obj in _parse_sse_frames(raw) if isinstance(obj.get("error"), dict)]
            assert len(err_frames) == 1
            assert "missing [DONE]" in err_frames[0]["error"]["message"]
            row = wait_latest(last_id)
            last_id = row["id"]
            assert row["status"] == "upstream_error"
            assert "missing [DONE]" in (row["error_msg"] or "")
            assert row["decode_tok_s"] is None

        # 5. Native /v1/responses missing terminal event vs explicit response.failed.
        code, _, raw = _post(
            gw.listen_port,
            "/v1/responses",
            {"model": "kimi-k3.1-pro-v2", "stream": True, "messages": [{"role": "user", "content": "RESP_MISSING_TERMINAL"}]},
            tok,
        )
        assert code == 200
        err_frames = [(ev, obj) for ev, obj in _parse_sse_frames(raw) if obj.get("type") == "error"]
        assert len(err_frames) == 1 and err_frames[0][0] == "error"
        assert err_frames[0][1]["code"] == "upstream_incomplete"
        assert err_frames[0][1]["sequence_number"] == 4
        row = wait_latest(last_id)
        last_id = row["id"]
        assert row["status"] == "upstream_error"
        assert "missing response terminal event" in (row["error_msg"] or "")
        assert gw.incomplete_streams == 8

        code, _, raw = _post(
            gw.listen_port,
            "/v1/responses",
            {"model": "kimi-k3.1-pro-v2", "stream": True, "messages": [{"role": "user", "content": "RESP_FAILED"}]},
            tok,
        )
        assert code == 200
        frames = _parse_sse_frames(raw)
        assert not any(obj.get("type") == "error" for _, obj in frames)
        row = wait_latest(last_id)
        last_id = row["id"]
        assert row["status"] == "upstream_error"
        assert row["error_msg"] == "upstream failed"
        assert gw.incomplete_streams == 8

        code, _, raw = _post(
            gw.listen_port,
            "/v1/responses",
            {"model": "kimi-k3.1-pro-v2", "stream": True, "messages": [{"role": "user", "content": "RESP_FLAT_ERROR"}]},
            tok,
        )
        assert code == 200
        err_frames = [obj for _, obj in _parse_sse_frames(raw) if obj.get("type") == "error"]
        assert len(err_frames) == 1
        assert err_frames[0]["message"] == "flat responses error"
        row = wait_latest(last_id)
        last_id = row["id"]
        assert row["status"] == "upstream_error"
        assert row["error_msg"] == "flat responses error"
        assert gw.incomplete_streams == 8

        # Terminal cancellation/truncation is valid SSE, but not a learning example.
        for mode, status in (("RESP_CANCELLED", "response_cancelled"), ("RESP_INCOMPLETE", "response_incomplete")):
            _, _, raw = _post(
                gw.listen_port, "/v1/responses",
                {"model": "kimi-k3.1-pro-v2", "stream": True, "messages": [{"role": "user", "content": mode}]}, tok,
            )
            assert b"event: error" not in raw
            row = wait_latest(last_id)
            last_id = row["id"]
            assert row["status"] == status and row["generated_tokens"] == 3
            assert row["decode_tok_s"] is None and gw.incomplete_streams == 8

        for mode, reason in (
            ("ANTH_NAMED_ERROR", "local interruption"),
            ("ANTH_ERROR_BROKEN_HTTP", "explicit before disconnect"),
        ):
            _, _, raw = _post(
                gw.listen_port, "/v1/messages",
                {"model": "kimi-k3.1-pro-v2", "stream": True, "max_tokens": 128,
                 "messages": [{"role": "user", "content": mode}]}, tok,
            )
            assert raw.count(b"event: error") == 1
            row = wait_latest(last_id)
            last_id = row["id"]
            assert row["error_msg"] == reason and row["status"] == "upstream_error"
            assert gw.incomplete_streams == 8

        # 6. Translated /v1/messages (OpenAI upstream -> Anthropic SSE) premature EOF must also emit a single
        # error frame, record upstream_error, and increment incomplete_streams without duplicating error frames.
        daemon.models.save_recipe(
            recipe_id="kimi-k31-v2",
            label="Kimi V2",
            model_family="kimi_k31",
            served_model="kimi-k3.1-pro-v2",
            base_artifact_id="art-kimi-sse",
            status="active",
            deploy={"kind": "containers", "hosts": cluster["host_names"], "containers": [f"mirage-k31-v2-r{i}" for i in range(4)]},
            runtime_profile={"anthropic_compat": "translate"},
        )
        code, _, raw = _post(
            gw.listen_port,
            "/v1/messages",
            {"model": "kimi-k3.1-pro-v2", "stream": True, "max_tokens": 128, "messages": [{"role": "user", "content": "OAI_MISSING_DONE"}]},
            tok,
        )
        assert code == 200
        err_frames = [(ev, obj) for ev, obj in _parse_sse_frames(raw) if obj.get("type") == "error"]
        assert len(err_frames) == 1 and err_frames[0][0] == "error"
        assert "terminated unexpectedly" in err_frames[0][1]["error"]["message"]
        row = wait_latest(last_id)
        last_id = row["id"]
        assert row["status"] == "upstream_error"
        assert "terminated unexpectedly" in (row["error_msg"] or "")
        assert row["decode_tok_s"] is None
        assert gw.incomplete_streams == 9
        last_id = row["id"]
        for mode, reason, count in (("OAI_FINISH_MISSING_DONE", "missing [DONE]", 10),
                                    ("OAI_ERROR_TAIL", "explicit tail", 10)):
            _, _, raw = _post(
                gw.listen_port, "/v1/messages",
                {"model": "kimi-k3.1-pro-v2", "stream": True, "max_tokens": 128,
                 "messages": [{"role": "user", "content": mode}]}, tok,
            )
            assert raw.count(b"event: error") == 1 and b"event: message_stop" not in raw
            row = wait_latest(last_id)
            last_id = row["id"]
            assert row["status"] == "upstream_error" and reason in row["error_msg"]
            assert gw.incomplete_streams == count
        assert len(completed_callbacks) == 1
    finally:
        gw_srv.shutdown()
        gw_srv.server_close()
        up_srv.shutdown()
        up_srv.server_close()
        daemon.close()


def test_translated_error_does_not_commit_an_open_tool():
    # A parseable argument fragment is not an instruction to execute yet.
    call = {"index": 0, "id": "call_1", "function": {"name": "read_file", "arguments": '{"path":"one.txt"}'}}
    delta = b"data: " + json.dumps({"choices": [{"delta": {"tool_calls": [call]}}]}).encode() + b"\n\n"
    finish = b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
    for ending in (b"", finish, b'data: {"error":{"message":"aborted"}}\n\n', finish + b"data: [DONE]\n\n"):
        adapter = OpenAIToAnthropicStreamAdapter(req_model="ergo")
        events = b"".join(adapter.feed(delta + ending) + adapter.finalize())
        assert events.count(b"event: content_block_start") == 1
        if b"[DONE]" in ending:
            assert events.count(b"event: content_block_stop") == events.count(b"event: message_stop") == 1
            assert b"event: error" not in events
        else:
            assert b"event: content_block_stop" not in events
            assert b"event: message_stop" not in events
            assert events.count(b"event: error") == 1
