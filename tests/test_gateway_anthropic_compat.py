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
    openai_to_anthropic_response,
)
from miraged.config import load_cluster  # noqa: E402
from miraged.daemon import MirageDaemon  # noqa: E402
from miraged.gateway import make_gateway_server  # noqa: E402

CLUSTER_JSON = TP4_DIR / "ops" / "cluster.ours.json"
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


def _post(port: int, path: str, body: dict[str, Any], token: str) -> tuple[int, dict[str, str], bytes]:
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
        },
    )
    resp = conn.getresponse()
    data = resp.read()
    hdrs = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, hdrs, data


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
    assert anth["content"] == [{"type": "thinking", "thinking": "Hmm"}, {"type": "text", "text": "Hi"}]
    assert anth["usage"]["input_tokens"] == 75
    assert anth["usage"]["cache_read_input_tokens"] == 25
    assert anth["usage"]["output_tokens"] == 10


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
        assert doc["content"][0] == {"type": "thinking", "thinking": "Step 1"}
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

        # Verify SQLite recorded both requests with accurate token counts & TTFT/tok/s
        analytics = daemon.store.usage_analytics(since_ts=time.time() - 60)
        assert analytics["summary"]["requests"] == 2
        assert analytics["summary"]["prompt_tokens"] == 1250
        assert analytics["summary"]["cached_tokens"] == 450
        assert analytics["summary"]["generated_tokens"] == 42
        by_t = analytics["by_tenant"][0]
        assert by_t["tenant_id"] == "claude-user"
        assert by_t["avg_ttft_ms"] is not None and by_t["avg_ttft_ms"] > 0
        assert by_t["avg_decode_tok_s"] is not None and by_t["avg_decode_tok_s"] > 0
    finally:
        gw_srv.shutdown()
        gw_srv.server_close()
        up_srv.shutdown()
        up_srv.server_close()
        daemon.close()


def test_dgpp_exl3_recipes_rule_h_admission(tmp_path: Path):
    catalog_path = (
        Path(__file__).resolve().parents[1].parent
        / "ergo-phase0"
        / "runtime"
        / "experiments"
        / "ergo"
        / "deploy"
        / "recipes_dgpp_exl3.json"
    )
    if not catalog_path.exists():
        return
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
        for rcp in cat["recipes"]:
            saved = daemon.models.save_recipe(**rcp)
            adm = saved["admission"]
            assert adm["admitted"] is True, f"{rcp['recipe_id']} refused: {adm['reason']}"
            assert adm["min_headroom_gib"] >= adm["floor_gib"]
    finally:
        daemon.close()
