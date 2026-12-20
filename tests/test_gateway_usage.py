"""Tests for Multi-Tenant Streaming API Gateway & Per-User Usage/Speed Analytics (`miraged.gateway`)."""
from __future__ import annotations

import http.client
import json
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

TP4_DIR = Path(__file__).resolve().parents[1] / "runtime" / "experiments" / "deepseek_v41" / "tp4"
if str(TP4_DIR) not in sys.path:
    sys.path.insert(0, str(TP4_DIR))

from miraged.cli import run_cli  # noqa: E402
from miraged.config import load_cluster  # noqa: E402
from miraged.daemon import MirageDaemon  # noqa: E402
from miraged.gateway import _RepetitionGuard, _StreamMetricsTracker, compute_speed_metrics, make_gateway_server  # noqa: E402
from miraged.http_api import make_server  # noqa: E402
from miraged.store import MirageStore  # noqa: E402

CLUSTER_JSON = TP4_DIR / "ops" / "cluster.example.json"
UPSTREAM_MASTER_KEY = "sk-internal-cluster-master-secret"


class _MockUpstreamState:
    def __init__(self) -> None:
        self.received_headers: list[dict[str, str]] = []
        self.received_bodies: list[dict[str, Any]] = []


def _start_mock_upstream() -> tuple[ThreadingHTTPServer, _MockUpstreamState, str]:
    st = _MockUpstreamState()

    class MockUpstream(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length) if length else b"{}"
            body = json.loads(raw.decode("utf-8"))
            st.received_headers.append({k.lower(): v for k, v in self.headers.items()})
            st.received_bodies.append(body)

            # Verify gateway swapped credentials to upstream master key
            auth = self.headers.get("Authorization") or ""
            xkey = self.headers.get("x-api-key") or ""
            if auth != f"Bearer {UPSTREAM_MASTER_KEY}" and xkey != UPSTREAM_MASTER_KEY:
                out = json.dumps({"error": "bad upstream auth"}).encode("utf-8")
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
                return

            if body.get("trigger_error"):
                out = json.dumps({"error": {"message": "simulated backend 500"}}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
                return

            if self.path == "/v1/chat/completions" and body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()

                def send_chunk(ev: str) -> None:
                    b = ev.encode("utf-8")
                    self.wfile.write(f"{len(b):x}\r\n".encode("ascii") + b + b"\r\n")
                    self.wfile.flush()

                # Simulate prefill latency then token streaming
                time.sleep(0.03)
                for tok in ("Hello", " world", "!", " Done"):
                    send_chunk(
                        "data: "
                        + json.dumps({
                            "id": "chatcmpl-1",
                            "model": body.get("model", "red-snow-5.3-flash-fp8"),
                            "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
                        })
                        + "\n\n"
                    )
                    time.sleep(0.015)
                if (body.get("stream_options") or {}).get("include_usage"):
                    send_chunk(
                        "data: "
                        + json.dumps({
                            "id": "chatcmpl-1",
                            "model": body.get("model", "red-snow-5.3-flash-fp8"),
                            "choices": [],
                            "usage": {
                                "prompt_tokens": 2000,
                                "completion_tokens": 21,
                                "total_tokens": 2021,
                                "mirage_spec": {"verify_steps": 6},
                                "prompt_tokens_details": {"cached_tokens": 1200},
                            },
                        })
                        + "\n\n"
                    )
                send_chunk("data: [DONE]\n\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                return

            if self.path == "/v1/messages" and body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()

                def send_ev(ev_type: str, obj: dict[str, Any]) -> None:
                    b = f"event: {ev_type}\ndata: {json.dumps(obj)}\n\n".encode("utf-8")
                    self.wfile.write(f"{len(b):x}\r\n".encode("ascii") + b + b"\r\n")
                    self.wfile.flush()

                send_ev("message_start", {
                    "type": "message_start",
                    "message": {
                        "id": "msg_1",
                        "model": body.get("model", "red-snow-5.3-flash-fp8"),
                        "usage": {"input_tokens": 500, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 1500, "output_tokens": 0},
                    },
                })
                time.sleep(0.03)
                for txt in ("Anthropic", " streamed", " reply"):
                    send_ev("content_block_delta", {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": txt},
                    })
                    time.sleep(0.015)
                send_ev("message_delta", {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"input_tokens": 500, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 1500, "output_tokens": 16},
                })
                send_ev("message_stop", {"type": "message_stop"})
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                return

            # Non-streaming OpenAI chat completion
            out = json.dumps({
                "id": "chatcmpl-nonstream",
                "model": body.get("model", "red-snow-5.3-flash-fp8"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 300, "completion_tokens": 10, "total_tokens": 310, "mirage_spec": {"verify_steps": 4}},
            }).encode("utf-8")
            time.sleep(0.02)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, st, f"127.0.0.1:{srv.server_address[1]}"


def _http_post(host: str, port: int, path: str, body: dict[str, Any], headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
    raw = json.dumps(body).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=10)
    hdrs = {"Content-Type": "application/json", "Content-Length": str(len(raw)), **headers}
    conn.request("POST", path, body=raw, headers=hdrs)
    resp = conn.getresponse()
    data = resp.read()
    r_hdrs = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, r_hdrs, data


@pytest.mark.parametrize("unit", ["A", "Hmm — ", "Wait. ", "再计算一下。", "نراجع ", "x" * 159 + "y"])
def test_reasoning_loop_verdict_independent_of_delta_boundaries(unit):
    text = "先看上下文。" + unit * (3600 // len(unit)) + "后续内容" * 1200
    verdicts = []
    for step in (1, 7, 256, 401, len(text)):
        guard = _RepetitionGuard()
        for i in range(0, len(text), step):
            hit = guard.observe("thinking", text[i:i + step])
            if hit:
                break
        assert hit and hit.startswith(f"thinking:p={len(unit)}:")
        assert guard.observe("thinking", "end") == hit
        verdicts.append(hit)
    assert len(set(verdicts)) == 1


def test_short_numbered_quotes_survive_any_stream_framing():
    for word in ("Hmm", "Aha", "嗯"):
        quote = "".join(f"{word} {i:02d} " for i in range(12)) + "继续检查原始输入和表格。" * 16
        for step in (1, 8, len(quote)):
            tracker = _StreamMetricsTracker("/v1/chat/completions", enable_loop_guard=True)
            parts = [{"choices": [{"delta": {"reasoning_content": quote[i:i + step]}}]}
                     for i in range(0, len(quote), step)]
            wire = b"".join(b"data: " + json.dumps(p, ensure_ascii=False).encode() + b"\n\n" for p in parts)
            wire += b"data: [DONE]\n\n"
            assert b"".join(tracker.feed(wire[i:i + 19]) for i in range(0, len(wire), 19)) == wire
            assert tracker.saw_done and not tracker.loop_guard_reason


@pytest.mark.parametrize("period", [161, 200, 256, 257, 509, 1025, 4097])
def test_reasoning_repeats_across_different_scales(period):
    # A frequent short suffix is a distraction. Only the complete unit repeats.
    unit = "行" + "-" * (period - 1)
    text = "preface" + unit * 22 + "end"
    for stride in (17, 271, len(text)):
        guard = _RepetitionGuard()
        for i in range(0, len(text), stride):
            hit = guard.observe("thinking", text[i:i+stride])
            if hit:
                break
        assert hit == f"thinking:p={period}:r=20"


def test_long_repeated_thinking_still_needs_exact_evidence_within_one_block():
    unit = "a" + "内容" * 99 + "b"
    for part in (unit * 19, "----" * 2000, "".join(unit + str(i) for i in range(120))):
        assert _RepetitionGuard().observe("thinking", part) is None
    g = _RepetitionGuard()
    assert g.observe("thinking", unit * 12) is None
    assert g.observe("content", unit * 30) is None
    assert g.observe("thinking", unit * 12) is None


def test_native_messages_long_cycle_after_the_window_rolls_over():
    tracker = _StreamMetricsTracker("/v1/messages", enable_loop_guard=True)

    def send(part):
        delta = {"type": "thinking_delta", "thinking": part}
        event = {"type": "content_block_delta", "index": 0, "delta": delta}
        tracker.feed(b"data: " + json.dumps(event).encode() + b"\n\n")

    preface = "".join(f"step {i} " for i in range(30000))
    assert len(preface) > _RepetitionGuard.WINDOW_CHARS
    send(preface)
    assert tracker.loop_guard_reason is None
    send(("A" + "b" * 199) * 22)
    assert tracker.loop_guard_reason == "thinking:p=200:r=20"


def test_distinct_thinking_blocks_do_not_form_a_loop():
    reasoning = {"reasoning_content": "abc " * 180}
    for separator in ({"content": "answer"}, {"tool_calls": [{"index": 0}]}):
        tracker = _StreamMetricsTracker("/v1/chat/completions", enable_loop_guard=True)
        for delta in (reasoning, separator, reasoning):
            tracker.feed(b"data: " + json.dumps({"choices": [{"delta": delta}]}).encode() + b"\n\n")
        assert tracker.loop_guard_reason is None
    for key in ("item_id", "output_index", "content_index", "summary_index"):
        tracker = _StreamMetricsTracker("/v1/responses", enable_loop_guard=True)
        for index in (1, 2):
            tracker._observe_event({"type": "response.reasoning_text.delta", key: index, "delta": "abc " * 180})
        assert tracker.loop_guard_reason is None
    tracker = _StreamMetricsTracker("/v1/messages", enable_loop_guard=True)
    for index in range(2):
        tracker._observe_event({"type": "content_block_start", "index": index, "content_block": {"type": "thinking"}})
        tracker._observe_event({"type": "content_block_delta", "index": index, "delta": {"thinking": "abc " * 180}})
    assert tracker.loop_guard_reason is None


def test_repetition_guard_never_truncates_answer_or_tool_bytes():
    tracker = _StreamMetricsTracker("/v1/chat/completions", enable_loop_guard=True)
    deltas = [
        {"content": "hello " * 600},
        {"content": "humm " * 80},
        {"tool_calls": [{"index": 0, "function": {"arguments": json.dumps({"lines": "hmm " * 100})}}]},
        {"content": "last line"},
    ]
    wire = b"".join(b"data: " + json.dumps({"choices": [{"delta": d}]}).encode() + b"\n\n" for d in deltas)
    wire += b"data: [DONE]\n\n"
    assert tracker.feed(wire[:400]) + tracker.feed(wire[400:]) == wire
    assert tracker.saw_done and tracker.loop_guard_reason is None


def test_split_sse_usage_and_single_burst_decode():
    tracker = _StreamMetricsTracker("/v1/chat/completions", clock=lambda: 9.757)
    delta = b'data: {"choices":[{"delta":{"content":"mirage_spec"}}]}\r\n\r\n'
    assert tracker.feed(delta) == delta
    assert not tracker.feed(b'data: {"usage":{"completion_tokens":332,"mirage_')
    wire = tracker.feed(b'spec":{"verify_steps":7}}}\r\n\r\ndata: [DONE]\n\n')
    assert wire == b'data: {"usage":{"completion_tokens":332}}\r\n\r\ndata: [DONE]\n\n'
    assert tracker.mirage_spec == {"verify_steps": 7}
    metrics = compute_speed_metrics(
        is_stream=True, prompt_tokens=432135, cached_tokens=432135, generated_tokens=tracker.generated_tokens,
        t_start=0, t_first_token=tracker.t_first_token, t_last_token=tracker.t_last_token, t_end=9.7623,
    )
    assert metrics == (9.757, None, None, None, 9.7623)

    # Two buffered tool events can pass the old 5 ms threshold with 332 tokens.
    args = dict(is_stream=True, prompt_tokens=432135, cached_tokens=431628, generated_tokens=332,
                t_start=0, t_first_token=9.757, t_last_token=9.762277, t_end=9.7623, delta_count=2)
    assert compute_speed_metrics(**args)[1:3] == (None, None)
    timing = {"predicted_n": 332, "predicted_per_second": 62.5}
    assert compute_speed_metrics(**args, engine_timings=timing)[1:3] == (16.0, 62.5)
    assert compute_speed_metrics(**args, engine_timings={**timing, "predicted_n": 10})[1:3] == (None, None)


def test_store_v2_to_v3_migration(tmp_path: Path):
    """Existing v2 miraged.db files migrate cleanly to v3 preserving all prior requests."""
    db_path = tmp_path / "legacy_v2.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript("""
        CREATE TABLE requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL,
            recipe_id TEXT NOT NULL,
            model TEXT NOT NULL,
            status TEXT NOT NULL,
            prompt_tokens INTEGER NOT NULL DEFAULT 0,
            cached_tokens INTEGER NOT NULL DEFAULT 0,
            generated_tokens INTEGER NOT NULL DEFAULT 0,
            prefill_tok_s REAL,
            decode_tok_s REAL,
            ttft_s REAL,
            total_s REAL,
            spec_tau REAL
        );
        INSERT INTO requests(ts, recipe_id, model, status, prompt_tokens, generated_tokens)
        VALUES (1700000000.0, 'glm53-fp8', 'red-snow-5.3-flash-fp8', 'ok', 100, 20);
    """)
    conn.commit()
    conn.close()

    store = MirageStore(str(db_path))
    try:
        rows = store.recent_requests(limit=10)
        assert len(rows) == 1
        assert rows[0]["tenant_id"] == "cluster"
        assert rows[0]["endpoint"] == ""
        store.add_request(
            ts=1700000100.0,
            tenant_id="alice",
            recipe_id="glm53-fp8",
            model="red-snow-5.3-flash-fp8",
            endpoint="/v1/chat/completions",
            stream=True,
            status="ok",
            prompt_tokens=1000,
            cached_tokens=600,
            generated_tokens=50,
            prefill_tok_s=2000.0,
            decode_tok_s=62.5,
            ttft_s=0.2,
            tpot_ms=16.0,
            total_s=1.0,
        )
        analytics = store.usage_analytics(since_ts=1700000050.0)
        assert analytics["summary"]["requests"] == 1
        assert analytics["by_tenant"][0]["tenant_id"] == "alice"
        assert analytics["by_tenant"][0]["cache_hit_pct"] == 60.0
        assert analytics["by_tenant"][0]["avg_decode_tok_s"] == 62.5
        assert analytics["by_tenant"][0]["p50_end_to_end_tok_s"] == 50.0
    finally:
        store.close()


def test_gateway_auth_streaming_usage_speed_and_cli(tmp_path: Path, capsys):
    cluster = load_cluster(str(CLUSTER_JSON))
    up_srv, up_state, up_addr = _start_mock_upstream()
    daemon = MirageDaemon(
        cluster=cluster,
        db_path=str(tmp_path / "miraged.db"),
        log_dir=str(tmp_path / "logs"),
        collect=False,
        control_enabled=True,
        start_background=False,
    )
    daemon._active_recipe_override = "glm53-fp8"

    # Register 3 tenants: alice (active), bob (active), charlie (active 0-traffic), revoked (disabled)
    daemon.tenants.register_tenant(tenant_id="alice", label="Alice Wang", raw_token="sk-mirage-alice-001", learning_mode="isolated")
    daemon.tenants.register_tenant(tenant_id="bob", label="Bob Chen", raw_token="sk-mirage-bob-002", learning_mode="shared")
    daemon.tenants.register_tenant(tenant_id="charlie", label="Charlie Idle", raw_token="sk-mirage-charlie-003", learning_mode="off")
    daemon.tenants.register_tenant(tenant_id="revoked", label="Revoked User", raw_token="sk-mirage-revoked-004", learning_mode="off")
    daemon.tenants.update_tenant("revoked", status="disabled")

    api_srv = make_server(daemon, "127.0.0.1", 0)
    api_port = api_srv.server_address[1]
    api_thread = threading.Thread(target=api_srv.serve_forever, daemon=True)
    api_thread.start()

    gw_srv, _gw = make_gateway_server(
        daemon,
        "127.0.0.1",
        0,
        upstream=up_addr,
        upstream_key=UPSTREAM_MASTER_KEY,
    )
    gw_port = gw_srv.server_address[1]
    gw_thread = threading.Thread(target=gw_srv.serve_forever, daemon=True)
    gw_thread.start()

    try:
        # 1. Auth fail-closed checks (missing, unknown, disabled)
        code, _, raw = _http_post("127.0.0.1", gw_port, "/v1/chat/completions", {"model": "m"}, {})
        assert code == 401
        code, _, raw = _http_post("127.0.0.1", gw_port, "/v1/messages", {"model": "m"}, {"x-api-key": "sk-wrong"})
        assert code == 401
        assert json.loads(raw.decode())["type"] == "error"
        code, _, _ = _http_post("127.0.0.1", gw_port, "/v1/chat/completions", {"model": "m"}, {"Authorization": "Bearer sk-mirage-revoked-004"})
        assert code == 403

        # 2. Alice: OpenAI streaming SSE (omitting stream_options -> gateway injects include_usage=True!)
        daemon.switching.set()
        code, _, _ = _http_post("127.0.0.1", gw_port, "/v1/chat/completions",
                                {"model": "m"}, {"Authorization": "Bearer sk-mirage-alice-001"})
        assert code == 503 and not _gw.list_in_flight()
        daemon.switching.clear()
        code, hdrs, sse_bytes = _http_post(
            "127.0.0.1", gw_port, "/v1/chat/completions",
            {"model": "red-snow-5.3-flash-fp8", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            {"Authorization": "Bearer sk-mirage-alice-001"},
        )
        assert code == 200
        assert hdrs.get("x-mirage-tenant") == "alice"
        assert b"Hello" in sse_bytes and b"[DONE]" in sse_bytes
        assert b"mirage_spec" not in sse_bytes
        # Verify gateway swapped key & injected stream_options.include_usage=True
        assert up_state.received_headers[-1]["authorization"] == f"Bearer {UPSTREAM_MASTER_KEY}"
        assert up_state.received_bodies[-1]["stream_options"]["include_usage"] is True

        # 3. Bob: Anthropic /v1/messages streaming SSE via x-api-key
        code, hdrs, ant_bytes = _http_post(
            "127.0.0.1", gw_port, "/v1/messages",
            {"model": "red-snow-5.3-flash-fp8", "stream": True, "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]},
            {"x-api-key": "sk-mirage-bob-002"},
        )
        assert code == 200
        assert hdrs.get("x-mirage-tenant") == "bob"
        assert b"Anthropic" in ant_bytes and b"message_stop" in ant_bytes

        # 4. Master key non-streaming + 1 simulated upstream 500 error for Alice
        code, hdrs, non_bytes = _http_post(
            "127.0.0.1", gw_port, "/v1/chat/completions",
            {"model": "red-snow-5.3-flash-fp8", "stream": False, "messages": [{"role": "user", "content": "ok"}]},
            {"Authorization": f"Bearer {UPSTREAM_MASTER_KEY}"},
        )
        assert code == 200
        assert hdrs.get("x-mirage-tenant") == "master"
        assert json.loads(non_bytes.decode())["usage"]["completion_tokens"] == 10
        assert b"mirage_spec" not in non_bytes

        code, _, _ = _http_post(
            "127.0.0.1", gw_port, "/v1/chat/completions",
            {"model": "red-snow-5.3-flash-fp8", "trigger_error": True},
            {"Authorization": "Bearer sk-mirage-alice-001"},
        )
        assert code == 500

        # 5. Query /api/usage and verify exact per-user accounting & speed metrics
        with urllib.request.urlopen(f"http://127.0.0.1:{api_port}/api/usage?hours=24", timeout=5) as resp:
            usage = json.loads(resp.read().decode())

        assert usage["gateway"]["enabled"] is True
        s = usage["summary"]
        assert s["requests"] == 4
        assert s["error_requests"] == 1
        assert s["error_rate_pct"] == 25.0
        assert s["prompt_tokens"] == 2000 + 2000 + 300
        assert s["cached_tokens"] == 1200 + 1500
        assert s["generated_tokens"] == 21 + 16 + 10
        assert s["avg_decode_tok_s"] is not None and s["avg_decode_tok_s"] > 0
        assert s["p50_ttft_ms"] is not None and s["p50_ttft_ms"] >= 20.0
        assert s["avg_tpot_ms"] is not None and s["avg_tpot_ms"] > 0
        assert s["avg_prefill_tok_s"] is not None and s["avg_prefill_tok_s"] > 0

        by_t = {r["tenant_id"]: r for r in usage["by_tenant"]}
        assert set(by_t.keys()) >= {"alice", "bob", "master", "charlie"}
        # Alice: 2 reqs (1 ok, 1 err), 2000 prompt, 1200 cached (60%), 21 output
        assert by_t["alice"]["label"] == "Alice Wang"
        assert by_t["alice"]["requests"] == 2
        assert by_t["alice"]["error_requests"] == 1
        assert by_t["alice"]["cache_hit_pct"] == 60.0
        assert by_t["alice"]["generated_tokens"] == 21
        assert by_t["alice"]["avg_decode_tok_s"] is not None
        assert by_t["alice"]["p50_ttft_ms"] is not None
        assert len(by_t["alice"]["models"]) == 1

        # Bob: 1 req, Anthropic 500 uncached + 1500 cached = 2000 prompt (75% hit!), 16 output
        assert by_t["bob"]["label"] == "Bob Chen"
        assert by_t["bob"]["prompt_tokens"] == 2000
        assert by_t["bob"]["cached_tokens"] == 1500
        assert by_t["bob"]["cache_hit_pct"] == 75.0
        assert by_t["bob"]["generated_tokens"] == 16
        assert by_t["bob"]["avg_decode_tok_s"] is not None

        # Master: 1 non-stream req, 300 prompt, 10 output
        assert by_t["master"]["generated_tokens"] == 10
        # Charlie: registered 0-traffic tenant still visible
        assert by_t["charlie"]["requests"] == 0

        # Filter by single tenant via API
        with urllib.request.urlopen(f"http://127.0.0.1:{api_port}/api/usage?hours=24&tenant_id=bob", timeout=5) as resp:
            bob_only = json.loads(resp.read().decode())
        assert bob_only["summary"]["requests"] == 1
        assert len(bob_only["by_tenant"]) == 1
        assert bob_only["by_tenant"][0]["tenant_id"] == "bob"

        # 6. CLI `mirage-ctl usage`
        rc = run_cli(["--hub", f"http://127.0.0.1:{api_port}", "usage", "--hours", "24"])
        assert rc == 0
        cli_out = capsys.readouterr().out
        assert "alice" in cli_out and "bob" in cli_out and "CACHE%" in cli_out and "TTFT" in cli_out
    finally:
        gw_srv.shutdown()
        gw_srv.server_close()
        api_srv.shutdown()
        api_srv.server_close()
        up_srv.shutdown()
        up_srv.server_close()
        daemon.close()


def test_disk_endurance_levels_ram_buffering_and_incremental_flush(tmp_path: Path):
    """Telemetry writes are RAM-buffered and flushed incrementally per disk_write_level."""
    db_path = tmp_path / "endurance.db"
    store = MirageStore(str(db_path), disk_write_level="ram_only")
    try:
        base_ts = time.time() - 1800.0
        for i in range(6):
            store.put_metrics(base_ts + i * 10.0, {"node-0/gpu/temp_c": 50.0 + i})

        # RAM ring serves live 10s charts with ZERO disk rows written
        series = store.query_series(["node-0/gpu/temp_c"], base_ts - 60, base_ts + 120)
        assert len(series["node-0/gpu/temp_c"]) == 6
        assert store.query_one("SELECT COUNT(*) AS c FROM t0")["c"] == 0
        assert store.query_one("SELECT COUNT(*) AS c FROM t1")["c"] == 0
        assert store.query_one("SELECT COUNT(*) AS c FROM t2")["c"] == 0

        # ram_only never flushes telemetry even when forced
        flushed = store.flush_telemetry(now=base_ts + 1200, force=True)
        assert flushed == {"t0": 0, "t1": 0, "t2": 0}
        assert store.query_one("SELECT COUNT(*) AS c FROM t1")["c"] == 0

        # Switching to 'minimal' flushes only t2 (5-min rollups), 0 rows to t0/t1
        st = store.set_disk_write_level("minimal")
        assert st["level"] == "minimal"
        assert store.query_one("SELECT COUNT(*) AS c FROM t0")["c"] == 0
        assert store.query_one("SELECT COUNT(*) AS c FROM t1")["c"] == 0
        assert store.query_one("SELECT COUNT(*) AS c FROM telemetry_blocks WHERE tier='t2'")["c"] >= 1
        assert store.query_one("SELECT COUNT(*) AS c FROM telemetry_blocks WHERE tier='t1'")["c"] == 0

        # Switching to 'low' flushes completed t1 + t2 incrementally, still 0 rows to t0
        store.set_disk_write_level("low")
        t_low = time.time()
        store.put_metrics(t_low + 10.0, {"node-0/gpu/temp_c": 58.0})
        # Too early (30s later, < 600s interval) -> skips disk flush completely
        assert store.flush_telemetry(now=t_low + 30.0, force=False) == {"t0": 0, "t1": 0, "t2": 0}
        # After 10m interval -> flushes completed t1 & t2 in 1 batched tx, still 0 t0
        res = store.flush_telemetry(now=t_low + 700.0, force=False)
        assert res["t0"] == 0 and res["t1"] >= 1 and res["t2"] >= 1
        assert store.query_one("SELECT COUNT(*) AS c FROM t0")["c"] == 0

        # Status telemetry exposes process write MB & DB/WAL size
        endurance = store.disk_endurance_status()
        assert endurance["level"] == "low"
        assert endurance["ram_points_buffered"] == 7
        assert endurance["stats"]["flushes"] >= 2
    finally:
        store.close()


def test_rollups_survive_restarts_late_samples_and_legacy_history(tmp_path):
    path = str(tmp_path / "mix.db")
    t = int(time.time() // 300) * 300 - 3600
    s = MirageStore(path)
    with s.tx() as conn:
        sid = s._sid(conn, "board")
        conn.execute("INSERT INTO t1 VALUES (?,?,?,?,?,?)", (sid, t, 52.5, 52, 53, 2))
    s.put_metrics(t + 15, {"board": 57.0, "power": 12.25})
    s.close()
    s = MirageStore(path)
    try:
        s.put_metrics(t + 20, {"board": 58.0})
        names = ["board", "power", "unknown"]
        expect = {"board": [[t, 55.0]], "power": [[t, 12.25]], "unknown": []}
        assert s.query_series(names, t - 86400, t + 60) == expect
        s.flush_telemetry(now=t + 600, force=True)
        assert s.query_series(names, t - 86400, t + 60) == expect
        assert s.query_series(["board"], t - 8 * 86400, t + 60)["board"] == [[t, 57.5]]
        s.flush_telemetry(now=t + 15 * 86400, force=True)
        assert s.query_one("SELECT COUNT(*) AS n FROM telemetry_blocks WHERE tier='t1'")["n"] == 0
        assert s.query_series(["board"], t - 8 * 86400, t + 60)["board"] == [[t, 57.5]]
    finally:
        s.close()


def test_rollup_failed_write_keeps_buffer_for_retry(tmp_path):
    store = MirageStore(str(tmp_path / "retry.db"))
    try:
        t = int(time.time() // 300) * 300
        store.put_metrics(t, {"new": 3.25})
        with store.tx() as conn:
            conn.execute("CREATE TRIGGER block_write BEFORE INSERT ON telemetry_blocks "
                         "BEGIN SELECT RAISE(ABORT, 'try again'); END")
        with pytest.raises(sqlite3.IntegrityError, match="try again"):
            store.flush_telemetry(now=t + 600, force=True)
        with store.tx() as conn:
            conn.execute("DROP TRIGGER block_write")
        assert store.flush_telemetry(now=t + 600, force=True) == {"t0": 0, "t1": 1, "t2": 1}
        assert store.query_series(["new"], t - 86400, t + 60)["new"] == [[t, 3.25]]
    finally:
        store.close()


def test_minimal_multiday_t1_t2_stitch_and_ram_only_12h_fallback(tmp_path: Path):
    """Minimal mode stitches older persisted t2 under recent RAM t1, and ram_only serves 6-12h from _t1_acc."""
    store = MirageStore(str(tmp_path / "stitch.db"), disk_write_level="minimal")
    try:
        # Verify leading-tier index exists and legacy (last_ts, tier) index is absent.
        idx_names = {
            row["name"]
            for row in store.query_all("SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='telemetry_blocks'")
        }
        assert "idx_telemetry_blocks_tier_time" in idx_names
        assert "idx_telemetry_blocks_time" not in idx_names

        now = int(time.time() // 300) * 300
        old_ts = now - 3 * 86400  # 3 days ago -> persisted in t2 only (minimal mode)
        store.put_metrics(old_ts + 10, {"board": 70.0})
        res = store.flush_telemetry(now=old_ts + 600, force=True)
        assert res["t0"] == 0 and res["t1"] == 0 and res["t2"] == 1

        # Add a recent sample (last hour) so RAM _t1_acc is non-empty for "board".
        recent_ts = now - 600
        store.put_metrics(recent_ts + 10, {"board": 80.0})

        # 7-day query (tier='t1') must return BOTH the 3-day-old t2 point AND the recent RAM t1 point!
        pts_7d = store.query_series(["board"], now - 5 * 86400, now + 60)["board"]
        ts_set = {int(p[0]) for p in pts_7d}
        assert old_ts in ts_set, f"missing persisted t2 history in minimal 7d query: {pts_7d}"
        assert recent_ts in ts_set, f"missing recent RAM t1 point: {pts_7d}"

        # In ram_only mode, a 12h query (raw=True) must fall back to RAM _t1_acc when _ram_t0 doesn't cover t_from.
        store2 = MirageStore(str(tmp_path / "ramonly.db"), disk_write_level="ram_only")
        try:
            t_old = now - 8 * 3600
            store2.put_metrics(t_old + 5, {"temp": 66.0})
            store2._ram_t0["temp"].clear()  # simulate 6h ring eviction while 24h _t1_acc still holds bucket
            store2.put_metrics(now - 30, {"temp": 72.0})
            pts_12h = store2.query_series(["temp"], now - 10 * 3600, now + 60)["temp"]
            assert any(abs(p[0] - (t_old // 60) * 60) < 1.0 and p[1] == 66.0 for p in pts_12h), pts_12h
            assert any(p[1] == 72.0 for p in pts_12h), pts_12h
        finally:
            store2.close()
    finally:
        store.close()
