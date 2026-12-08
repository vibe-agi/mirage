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
    openai_error_to_anthropic,
    openai_to_anthropic_response,
)
from miraged.config import load_cluster  # noqa: E402
from miraged.daemon import MirageDaemon  # noqa: E402
from miraged.gateway import make_gateway_server  # noqa: E402
from miraged.telemetry import HealthPoller, evaluate_alerts, extract_prometheus_serving, parse_prometheus  # noqa: E402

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
        alerts_default = evaluate_alerts([{"host": "spark-2a59", "online": True, "mem": {"available_gib": 6.5}}], h2, None)
        assert len(alerts_default) == 1
        alerts_ergo = evaluate_alerts([{"host": "spark-2a59", "online": True, "mem": {"available_gib": 6.5}}], h2, None, mem_crit_gib=4.0)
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
        for drv in daemon.derivers.values():
            drv.mem = {"available_gib": 0.9, "total_gib": 123.1}
            drv.last_seen_ts = time.time()
            drv.online = True
        ov = daemon.overview()
        mem_alerts = [a for a in ov["alerts"] if "MemAvailable" in a.get("what", "")]
        assert mem_alerts == [], f"unexpected false MemAvailable alerts for dense Ergo recipe: {mem_alerts}"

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
        assert aliases["deepseek-v4.1-flash"]["recipe_id"] == "deepseek-v41-1017"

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
