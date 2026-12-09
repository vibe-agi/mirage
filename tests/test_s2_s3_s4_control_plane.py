"""Tests for S2.1 Gateway Head-Prefix prompt_cache_key, S3.1 MoE Router Telemetry & Log Import,
and S4.1 Trajectory-Level Regularized RSI (Dream-RSI Holdout Replay Gate).
"""
from __future__ import annotations

import http.client
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

TP4_DIR = Path(__file__).resolve().parents[1] / "runtime" / "experiments" / "deepseek_v41" / "tp4"
if str(TP4_DIR) not in sys.path:
    sys.path.insert(0, str(TP4_DIR))

from miraged.config import load_cluster  # noqa: E402
from miraged.daemon import MirageDaemon  # noqa: E402
from miraged.evo_pipeline import DsparkRuntimeClient  # noqa: E402
from miraged.gateway import GatewayState, derive_head_prefix_cache_key, make_gateway_server  # noqa: E402
from miraged.http_api import make_server  # noqa: E402
from miraged.router_telemetry import RouterTelemetryManager  # noqa: E402
from miraged.store import MirageStore  # noqa: E402
from miraged.expert_memory import ExpertMemoryStore  # noqa: E402
from miraged.trajectory_rsi import TrajectoryRSIEngine  # noqa: E402

CLUSTER_JSON = TP4_DIR / "ops" / "cluster.ours.json"


def _req(port: int, method: str, path: str, body: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    hdrs = dict(headers or {})
    raw = None
    if body is not None:
        raw = json.dumps(body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
        hdrs["Content-Length"] = str(len(raw))
    conn.request(method, path, body=raw, headers=hdrs)
    resp = conn.getresponse()
    data = resp.read().decode("utf-8", errors="replace")
    conn.close()
    return resp.status, json.loads(data) if data else {}


def test_s2_1_head_prefix_cache_key_shared_across_subagents_and_vllm_safe(tmp_path: Path) -> None:
    # Two different sessions/subagents sharing identical system+tools (with dynamic Claude billing header)
    # MUST derive the exact same head prefix cache key so dgpp-serve CoW-shares their prefix!
    req_main = {
        "system": [
            {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=aaaa;"},
            {"type": "text", "text": "You are Mirage engineering agent."},
        ],
        "tools": [{"name": "bash", "input_schema": {"type": "object"}}],
        "messages": [{"role": "user", "content": "Refactor module A"}],
    }
    req_subagent = {
        "system": [
            {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=bbbb;"},
            {"type": "text", "text": "You are Mirage engineering agent."},
        ],
        "tools": [{"name": "bash", "input_schema": {"type": "object"}}],
        "messages": [{"role": "user", "content": "Inspect test failure in module B"}],
    }
    k1 = derive_head_prefix_cache_key("matrix", "ergo", req_main)
    k2 = derive_head_prefix_cache_key("matrix", "ergo", req_subagent)
    assert k1.startswith("mirage:matrix:ergo:")
    assert k1 == k2

    # End-to-end Gateway test: verify dgpp-serve recipe injects JSON prompt_cache_key + header,
    # while vLLM recipe (`glm53_flash`) sends header ONLY and never pollutes vLLM JSON body!
    captured: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    class _MockUpstream(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            captured.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
            out = json.dumps(
                {
                    "id": "chatcmpl-1",
                    "model": body.get("model", "m"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 4},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstream)
    up_port = up_srv.server_address[1]
    threading.Thread(target=up_srv.serve_forever, daemon=True).start()

    cluster = load_cluster(str(CLUSTER_JSON))
    d = MirageDaemon(cluster=cluster, db_path=str(tmp_path / "m.db"), log_dir=str(tmp_path / "logs"), collect=False)
    d.tenants.register_tenant(tenant_id="alice", label="Alice", raw_token="sk-mirage-alice-s21-test", learning_mode="isolated")
    art_base = d.models.register_artifact(
        kind="exl3_weights",
        name="ergo-test-weights",
        source_uri="local://ergo-test",
        revision="main",
        sha256="a" * 64,
        size_bytes=1024,
        acceptance_status="verified",
    )
    d.models.save_recipe(
        recipe_id="ergo-test",
        label="Ergo Test",
        model_family="ergo",
        served_model="Mirage/Ergo-Test",
        base_artifact_id=art_base["artifact_id"],
        deploy={"kind": "containers", "metrics_path": "/metrics/prometheus"},
        runtime_profile={"openai_only": True, "anthropic_compat": "translate"},
        status="active",
    )
    d.models.save_recipe(
        recipe_id="glm-test",
        label="GLM vLLM Test",
        model_family="glm53_flash",
        served_model="red-snow-5.3-flash-fp8",
        base_artifact_id=art_base["artifact_id"],
        deploy={"kind": "containers", "metrics_path": "/metrics"},
        runtime_profile={"openai_only": False},
        status="active",
    )
    gw_srv, gw_state = make_gateway_server(d, "127.0.0.1", 0, upstream=f"127.0.0.1:{up_port}")
    gw_port = gw_state.listen_port
    threading.Thread(target=gw_srv.serve_forever, daemon=True).start()
    try:
        # 1. Ergo (dgpp-serve) on Anthropic /v1/messages -> translated OpenAI gets BOTH JSON prompt_cache_key AND header
        d._active_recipe_override = "ergo-test"
        code, _ = _req(
            gw_port,
            "POST",
            "/v1/messages",
            {"model": "Mirage/Ergo-Test", "max_tokens": 16, **req_main},
            headers={"x-api-key": "sk-mirage-alice-s21-test"},
        )
        assert code == 200
        path1, hdrs1, body1 = captured[-1]
        assert path1 == "/v1/chat/completions"
        assert body1.get("prompt_cache_key", "").startswith("mirage:alice:ergo:")
        assert hdrs1.get("x-prompt-cache-key") == body1["prompt_cache_key"]

        # 2. GLM (vLLM) -> sends X-Prompt-Cache-Key header ONLY, does NOT inject prompt_cache_key into JSON body
        d._active_recipe_override = "glm-test"
        code, _ = _req(
            gw_port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "red-snow-5.3-flash-fp8",
                "messages": [
                    {"role": "system", "content": "You are GLM agent."},
                    {"role": "user", "content": "Hi"},
                ],
            },
            headers={"Authorization": "Bearer sk-mirage-alice-s21-test"},
        )
        assert code == 200
        _, hdrs2, body2 = captured[-1]
        assert "prompt_cache_key" not in body2
        assert hdrs2.get("x-prompt-cache-key", "").startswith("mirage:alice:glm53_flash:")
    finally:
        gw_srv.shutdown()
        gw_srv.server_close()
        up_srv.shutdown()
        up_srv.server_close()
        d.close()


def test_s3_1_router_telemetry_convergence_drift_and_historical_log_import(tmp_path: Path) -> None:
    # Mock dgpp-serve `/v1/internal/router-stats` with restart-safe delta verification
    layers, experts = 4, 20
    live_state = {
        "pc": [[100 if e < 4 else (20 if e < 10 else 1) for e in range(experts)] for _ in range(layers)],
        "pw": [[200.0 if e < 4 else (30.0 if e < 10 else 0.5) for e in range(experts)] for _ in range(layers)],
        "dc": [[50 if e < 4 else (10 if e < 10 else 0) for e in range(experts)] for _ in range(layers)],
        "dw": [[100.0 if e < 4 else (15.0 if e < 10 else 0.0) for e in range(experts)] for _ in range(layers)],
    }

    class _MockRouter(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            body = json.dumps(
                {
                    "supported": True,
                    "model_family": "ergo",
                    "num_moe_layers": layers,
                    "num_experts": experts,
                    "prefill": {"counts": live_state["pc"], "weight_sums": live_state["pw"]},
                    "decode": {"counts": live_state["dc"], "weight_sums": live_state["dw"]},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockRouter)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    store = MirageStore(str(tmp_path / "m.db"))
    mgr = RouterTelemetryManager(
        store,
        data_dir=str(tmp_path),
        runtime_base_url=f"http://127.0.0.1:{port}",
        min_tokens_threshold=100,
        jaccard_threshold=0.90,
    )
    try:
        # Poll 1: initial window
        r1 = mgr.poll_runtime()
        assert r1["supported"] is True and r1["delta_hits"] > 0
        # Poll 2: counters increment smoothly (delta only, no double count)
        for l in range(layers):
            for e in range(experts):
                live_state["pc"][l][e] *= 2
                live_state["pw"][l][e] *= 2.0
                live_state["dc"][l][e] *= 2
                live_state["dw"][l][e] *= 2.0
        r2 = mgr.poll_runtime()
        assert r2["delta_hits"] == r1["delta_hits"]
        # Poll 3: simulate engine restart (counters reset smaller than prev -> treated as fresh delta!)
        for l in range(layers):
            for e in range(experts):
                live_state["pc"][l][e] = 100 if e < 4 else (20 if e < 10 else 1)
                live_state["pw"][l][e] = 200.0 if e < 4 else (30.0 if e < 10 else 0.5)
                live_state["dc"][l][e] = 50 if e < 4 else (10 if e < 10 else 0)
                live_state["dw"][l][e] = 100.0 if e < 4 else (15.0 if e < 10 else 0.0)
        r3 = mgr.poll_runtime()
        assert r3["delta_hits"] == r1["delta_hits"]

        rep = mgr.build_readiness_report(model_family="ergo", include_bitwidth_plan=True)
        assert rep["windows"] == 3
        assert rep["top20_jaccard"] == 1.0
        assert rep["ready_for_repack"] is True
        assert rep["drift_alert"] is False
        assert rep["tiers"]["tier_a_hot"]["bpw"] == 4.0
        assert rep["tiers"]["tier_c_cold"]["bpw"] == 2.0
        assert rep["tiers"]["tier_a_hot"]["traffic_share_pct"] > 70.0
        assert rep["memory_ledger"]["proposed_routed_bpw"] == pytest.approx(2.7, abs=0.05)
        assert rep["memory_ledger"]["est_saved_gib_per_rank"] > 9.0
        assert len(rep["per_expert_bits"]) == layers
        assert all(rep["per_expert_bits"][0][e] == 4 for e in range(4))

        # Inject a drifted workload hitting cold experts heavily -> drift_alert flips True
        mgr.ingest_snapshot(
            model_family="ergo",
            num_moe_layers=layers,
            num_experts=experts,
            prefill_counts=[[200 if e >= 10 else 1 for e in range(experts)] for _ in range(layers)],
            prefill_weight_sums=[[400.0 if e >= 10 else 1.0 for e in range(experts)] for _ in range(layers)],
            source="drift_test",
        )
        rep_drift = mgr.build_readiness_report(model_family="ergo")
        assert rep_drift["drift_alert"] is True
        assert rep_drift["status"] == "drift_repack_recommended"

        # Historical Claude Code JSONL log importer: must redact secrets!
        imp = mgr.import_historical_agent_logs(
            records=[
                {
                    "type": "user",
                    "message": {
                        "role": "user",
                        "content": [{"type": "text", "text": "Fix auth using sk-mirage-secret1234567890abcdef in pytest suite"}],
                    },
                }
            ],
            label="claude_hist",
        )
        assert imp["records_written"] == 1
        written = Path(imp["corpus_path"]).read_text(encoding="utf-8")
        assert "sk-mirage-secret1234567890abcdef" not in written
        assert "[REDACTED_API_KEY]" in written

        # Path traversal outside allowed_roots must raise PermissionError
        with pytest.raises(PermissionError):
            mgr.import_historical_agent_logs(source_path="/etc/passwd", allowed_roots=[str(tmp_path)])
    finally:
        srv.shutdown()
        srv.server_close()
        store.close()


def test_s4_1_trajectory_rsi_error_recovery_and_dream_rsi_holdout_gate(tmp_path: Path) -> None:
    store = MirageStore(str(tmp_path / "m.db"))
    mem = ExpertMemoryStore(store)
    rsi = TrajectoryRSIEngine(store, mem)
    try:
        # 4 chronological sessions (sessions 1-3 = train, session 4 = heldout!)
        traces = [
            # Session 1: Error -> Recovery (ModuleNotFoundError) + secret redaction check
            {
                "tenant_id": "matrix",
                "session_id": "s1",
                "ts": 100.0,
                "trace": {"prompt_preview": "Run unit tests with key sk-mirage-abc1234567890xyz", "response_text": "ModuleNotFoundError: No module named 'mirage'"},
            },
            {
                "tenant_id": "matrix",
                "session_id": "s1",
                "ts": 105.0,
                "trace": {"prompt_preview": "Try again", "response_text": "Fixed by running pytest with PYTHONPATH=src tests/test_miraged.py"},
            },
            # Session 2: User explicit correction
            {
                "tenant_id": "matrix",
                "session_id": "s2",
                "ts": 200.0,
                "trace": {"prompt_preview": "不要用 pip install 全局安装，改用 venv 里的 python", "response_text": "明白，后续使用 venv python"},
            },
            # Session 3: Second session hitting the same ModuleNotFoundError -> Recovery
            {
                "tenant_id": "matrix",
                "session_id": "s3",
                "ts": 300.0,
                "trace": {"prompt_preview": "Execute test", "response_text": "ModuleNotFoundError: No module named 'mirage'"},
            },
            {
                "tenant_id": "matrix",
                "session_id": "s3",
                "ts": 305.0,
                "trace": {"prompt_preview": "Retry", "response_text": "Fixed by running pytest with PYTHONPATH=src tests/test_miraged.py"},
            },
            # Session 4 (Heldout!): also hits ModuleNotFoundError & mentions venv python
            {
                "tenant_id": "matrix",
                "session_id": "s4",
                "ts": 400.0,
                "trace": {"prompt_preview": "在 venv 里跑一下测试", "response_text": "ModuleNotFoundError: No module named 'mirage'"},
            },
            # Different tenant trace MUST NEVER leak into matrix
            {
                "tenant_id": "other_tenant",
                "session_id": "s99",
                "ts": 150.0,
                "trace": {"prompt_preview": "不要用 docker compose，改用 podman", "response_text": "ok"},
            },
        ]

        res = rsi.run_cycle(tenant_id="matrix", traces=traces, dry_run=False)
        assert res["trajectories_total"] == 4
        assert res["train_trajectories"] == 3
        assert res["heldout_trajectories"] == 1
        assert res["candidates_mined"] >= 2
        assert res["proposals_created"] >= 1

        # Verify created proposals are cleanly stored as `proposed` (manual approval default), redacted, and isolated!
        mems = mem.list_memories(tenant_id="matrix")
        assert len(mems) >= 1
        joined = json.dumps(mems, ensure_ascii=False)
        assert "sk-mirage-abc1234567890xyz" not in joined
        assert "podman" not in joined
        assert any(ev["gate"]["verdict"] == "PROMOTE_READY" for ev in res["evaluated"])

        # Running a second identical cycle must reject duplicates (RRSI anti-bloat!) and keep overfit blocked
        res2 = rsi.run_cycle(tenant_id="matrix", traces=traces, dry_run=False)
        assert res2["proposals_created"] == 0
        assert any(ev["gate"]["verdict"] == "REJECT_DUPLICATE" for ev in res2["evaluated"])
        assert all(ev["gate"]["verdict"] in ("REJECT_DUPLICATE", "REJECT_OVERFIT") for ev in res2["evaluated"])

        # Verify prohibition polarity is preserved & conflict detection rejects contradictory rule
        mem.add_memory(tenant_id="matrix", category="workflow", title="Use pytest", content="Always use pytest runner for miraged tests", status="active")
        res_conflict = rsi.run_cycle(
            tenant_id="matrix",
            traces=[
                {
                    "tenant_id": "matrix",
                    "session_id": "sc1",
                    "ts": 500.0,
                    "trace": {"prompt_preview": "Never use pytest runner for miraged tests", "response_text": "ok"},
                }
            ],
            dry_run=True,
        )
        assert any("never use" in ev["content"].lower() for ev in res_conflict["evaluated"])
        assert any(ev["gate"]["verdict"] == "REJECT_CONFLICT" for ev in res_conflict["evaluated"])
    finally:
        store.close()


def test_http_api_router_stats_and_rsi_endpoints(tmp_path: Path) -> None:
    cluster = load_cluster(str(CLUSTER_JSON))
    d = MirageDaemon(cluster=cluster, db_path=str(tmp_path / "m.db"), log_dir=str(tmp_path / "logs"), collect=False)
    srv = make_server(d, "127.0.0.1", 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        code, st = _req(port, "GET", "/api/router-stats?model_family=ergo")
        assert code == 200
        assert st["router_stats"]["status"] == "collecting_cold_start"

        code, ing = _req(
            port,
            "POST",
            "/api/router-stats/ingest",
            {
                "model_family": "ergo",
                "num_moe_layers": 2,
                "num_experts": 10,
                "prefill": {"counts": [[50] * 2 + [1] * 8] * 2, "weight_sums": [[100.0] * 2 + [1.0] * 8] * 2},
            },
            headers={"X-Mirage-Control": "1"},
        )
        assert code == 201 and ing["window"]["window_id"].startswith("rwin-")

        code, imp = _req(
            port,
            "POST",
            "/api/router-stats/import-logs",
            {"records": [{"role": "user", "text": "Analyze Ergo MoE router hot experts for coding workloads"}]},
            headers={"X-Mirage-Control": "1"},
        )
        assert code == 201 and imp["import"]["records_written"] == 1

        code, rsi_res = _req(port, "POST", "/api/evolution/rsi/run", {"tenant_id": "shared", "dry_run": False}, headers={"X-Mirage-Control": "1"})
        assert code == 200 and rsi_res["rsi"]["tenant_id"] == "shared"

        code, evo = _req(port, "GET", "/api/evolution?model_family=ergo")
        assert code == 200
        assert "router_stats" in evo and "rsi_runs" in evo
        assert len(evo["rsi_runs"]) == 1
    finally:
        srv.shutdown()
        srv.server_close()
        d.close()
