"""Tests for Mirage Self-Evolution v2 (M1 Real Spec Telemetry, Anti-Leakage Guard,
Tenant Isolation & Header Forwarding, and KV-Cache-Safe Per-Tenant Expert Playbook).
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

import pytest

TP4_DIR = Path(__file__).resolve().parents[1] / "runtime" / "experiments" / "deepseek_v41" / "tp4"
if str(TP4_DIR) not in sys.path:
    sys.path.insert(0, str(TP4_DIR))

from miraged.config import load_cluster  # noqa: E402
from miraged.daemon import MirageDaemon  # noqa: E402
from miraged.evo_pipeline import ErgoDSparkAdapter, extract_shingle_hashes, get_adapter  # noqa: E402
from miraged.expert_memory import ExpertMemoryStore, redact_obj, redact_secrets  # noqa: E402
from miraged.gateway import make_gateway_server  # noqa: E402
from miraged.http_api import make_server  # noqa: E402

CLUSTER_JSON = TP4_DIR / "ops" / "cluster.example.json"
UPSTREAM_KEY = "sk-dgpp-internal-evo-test"


def _wait_until(pred: Any, timeout: float = 2.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return
        time.sleep(0.01)
    assert pred()


def _make_daemon(tmp_path: Path) -> MirageDaemon:
    cluster = load_cluster(str(CLUSTER_JSON))
    d = MirageDaemon(
        cluster=cluster,
        db_path=str(tmp_path / "miraged.db"),
        log_dir=str(tmp_path / "logs"),
        collect=False,
        control_enabled=True,
        start_background=False,
    )
    if d.models.get_recipe("ergo-uncensored-308") is None:
        d.models.register_artifact(
            artifact_id="art-ergo-evo-test",
            kind="exl3_weights",
            name="Ergo Uncensored 1.1T",
            source_uri="local:///data/models/ergo",
            revision="test",
            sha256="e" * 64,
            size_bytes=100_000_000_000,
        )
        d.models.save_recipe(
            recipe_id="ergo-uncensored-308",
            label="Ergo Uncensored 1.1T",
            model_family="ergo",
            served_model="ergo-uncensored-exl3-3.08bpw",
            base_artifact_id="art-ergo-evo-test",
            deploy={"hosts": [], "containers": []},
            runtime_profile={"openai_only": True, "anthropic_compat": "translate", "max_context": 1048576},
            status="active",
        )
    d.set_model_alias("ergo", "ergo-uncensored-308", actor="test")
    d._active_recipe_override = "ergo-uncensored-308"
    return d


def _start_spec_upstream() -> tuple[ThreadingHTTPServer, list[dict[str, Any]], str]:
    seen: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length) if length else b"{}"
            body = json.loads(raw.decode("utf-8"))
            seen.append({
                "path": self.path,
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "body": body,
            })
            if self.path != "/v1/chat/completions":
                out = json.dumps({"error": {"message": "not found"}}).encode("utf-8")
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(out)
                return
            mirage_spec = {
                "verify_steps": 12,
                "accepted_tokens": 60,
                "drafted_tokens": 84,
                "rejected_positions": 12,
                "lookup_hits": 4,
                "avg_tau": 5.0,
            }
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

                emit({
                    "id": "chatcmpl-evo-1",
                    "model": "ergo-uncensored-exl3-3.08bpw",
                    "choices": [{"index": 0, "delta": {"content": "Verified reply using pytest."}, "finish_reason": None}],
                })
                emit({
                    "id": "chatcmpl-evo-1",
                    "model": "ergo-uncensored-exl3-3.08bpw",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 500,
                        "completion_tokens": 60,
                        "prompt_tokens_details": {"cached_tokens": 300},
                        "mirage_spec": mirage_spec,
                    },
                })
                emit("[DONE]")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                return

            resp = {
                "id": "chatcmpl-evo-2",
                "object": "chat.completion",
                "model": "ergo-uncensored-exl3-3.08bpw",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "Non-stream reply."},
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": 400,
                    "completion_tokens": 60,
                    "prompt_tokens_details": {"cached_tokens": 200},
                    "mirage_spec": mirage_spec,
                },
            }
            out = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, seen, f"127.0.0.1:{srv.server_address[1]}"


def test_secret_redaction_and_ergo_adapter() -> None:
    gh_tok = "ghp_" + "x" * 30
    hf_tok = "hf_" + "x" * 30
    priv_hdr = "-----BEGIN " + "RSA PRIVATE KEY-----"
    raw = (
        f"Use key sk-mirage-abcdef1234567890abcdef and {gh_tok} "
        f"and {hf_tok} and github_pat_abcdefghijklmnopqrstuvwxyz123456 "
        "with Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdefgh1234 "
        "and Basic dXNlcjpwYXNzMTIzNDU2 and https://alice:topsecret@git.example.com/repo "
        "and DB_PASSWORD=supersecretvalue123 and OPENAI_API_KEY=\"rawkey9876543210\" "
        f"and {priv_hdr}\nabcdef123456"
    )
    cleaned = redact_secrets(raw)
    for leaked in (
        "sk-mirage-abcdef",
        gh_tok[:12],
        hf_tok[:11],
        "github_pat_abcdefgh",
        "eyJhbGci",
        "dXNlcjpwYXNz",
        "topsecret",
        "supersecretvalue123",
        "rawkey9876543210",
        "BEGIN RSA PRIVATE KEY",
    ):
        assert leaked not in cleaned, f"leaked secret: {leaked}"
    assert "[REDACTED_API_KEY]" in cleaned
    assert "[REDACTED_GH_TOKEN]" in cleaned
    assert "[REDACTED_HF_TOKEN]" in cleaned
    assert "[REDACTED_PRIVATE_KEY]" in cleaned

    # Valid JSON strings with embedded secrets must remain valid JSON after redaction!
    json_in = json.dumps({"password": "supersecretpassword", "msg": "DB_PASSWORD=othersecret999"})
    json_redacted = redact_secrets(json_in)
    parsed = json.loads(json_redacted)
    assert parsed["password"] == "[REDACTED]"
    assert "othersecret999" not in parsed["msg"]

    nested = redact_obj({"prompt": "token=sk-mirage-1122334455667788", "items": ["AKIAIOSFODNN7EXAMPLE"]})
    assert "sk-mirage-" not in nested["prompt"]
    assert "AKIAIOSFODNN7EXAMPLE" not in nested["items"][0]

    ad = get_adapter("ergo")
    assert isinstance(ad, ErgoDSparkAdapter)
    assert ad.pinned_lora_reserve_bytes == 33_554_432
    assert ad.default_lora_rank == 16
    assert ad.export_format == "ergo-dspark-bf16-lora"


def test_heldout_ngram_contamination_guard(tmp_path: Path) -> None:
    d = _make_daemon(tmp_path)
    try:
        d.tenants.register_tenant(tenant_id="alice", label="Alice", raw_token="sk-alice-guard", learning_mode="isolated")
        heldout_text = (
            "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi "
            "rho sigma tau upsilon phi chi psi omega one two three four five six seven eight nine ten "
            "eleven twelve thirteen fourteen unique_heldout_signature_999"
        )
        # Force a heldout shingle recording and verify overlap filtering
        added = d.traces._record_heldout_ngrams("alice", "ergo", heldout_text)
        assert added > 0
        ngrams = d.traces.load_heldout_ngrams("alice", "ergo")
        assert len(ngrams) == added
        assert extract_shingle_hashes(heldout_text) & ngrams

        adapter = get_adapter("ergo")
        logs: list[str] = []

        class _DummyCtx:
            def log(self, msg: str) -> None:
                logs.append(msg)

        run = {"run_id": "evo-test-1", "tenant_id": "alice", "adapter_scope": "tenant_adapter"}
        # Case 1: 1 of 3 leaked (33% <= 50%) -> cleanly dropped, 2 clean examples kept
        traces = [
            {"sample_id": 1, "tenant_id": "alice", "split": "train_pool", "generated_tokens": 50, "rejected_positions": 10, "trace": {"prompt_preview": "clean prompt one", "response_text": "clean answer one"}},
            {"sample_id": 2, "tenant_id": "alice", "split": "train_pool", "generated_tokens": 50, "rejected_positions": 10, "trace": {"prompt_preview": "clean prompt two", "response_text": "clean answer two"}},
            {"sample_id": 3, "tenant_id": "alice", "split": "train_pool", "generated_tokens": 50, "rejected_positions": 10, "trace": {"prompt_preview": heldout_text, "response_text": "copied"}},
        ]
        res = adapter.extract_signals(
            work_dir=str(tmp_path / "work1"),
            run=run,
            train_mix={"selected_ids": [1, 2, 3], "total_tokens": 150, "domain_counts": {"code": 3}},
            traces=traces,
            ctx=_DummyCtx(),  # type: ignore[arg-type]
            heldout_ngrams=ngrams,
        )
        assert res["manifest"]["dropped_leakage"] == 1
        assert res["manifest"]["examples_count"] == 2
        with pytest.raises(RuntimeError, match="no eligible"):
            adapter.extract_signals(work_dir=str(tmp_path / "empty"), run=run,
                                    train_mix={"selected_ids": []}, traces=traces, ctx=_DummyCtx())

        # Case 2: 2 of 3 leaked (66% > 50%) -> fail-closed RuntimeError
        traces_bad = [
            {"sample_id": 1, "tenant_id": "alice", "split": "train_pool", "generated_tokens": 50, "rejected_positions": 10, "trace": {"prompt_preview": heldout_text, "response_text": "x"}},
            {"sample_id": 2, "tenant_id": "alice", "split": "train_pool", "generated_tokens": 50, "rejected_positions": 10, "trace": {"prompt_preview": "y", "response_text": heldout_text}},
            {"sample_id": 3, "tenant_id": "alice", "split": "train_pool", "generated_tokens": 50, "rejected_positions": 10, "trace": {"prompt_preview": "clean", "response_text": "clean"}},
        ]
        with pytest.raises(RuntimeError, match="LEAKAGE GUARD"):
            adapter.extract_signals(
                work_dir=str(tmp_path / "work2"),
                run=run,
                train_mix={"selected_ids": [1, 2, 3], "total_tokens": 150, "domain_counts": {"code": 3}},
                traces=traces_bad,
                ctx=_DummyCtx(),  # type: ignore[arg-type]
                heldout_ngrams=ngrams,
            )
    finally:
        d.close()


def test_gateway_m1_spec_capture_isolation_and_kv_safe_playbook(tmp_path: Path) -> None:
    d = _make_daemon(tmp_path)
    up_srv, seen, up_addr = _start_spec_upstream()
    gw_srv, gw_state = make_gateway_server(d, "127.0.0.1", 0, upstream=up_addr, upstream_key=UPSTREAM_KEY)
    gw_thread = threading.Thread(target=gw_srv.serve_forever, daemon=True)
    gw_thread.start()

    try:
        alice_tok = "sk-mirage-alice-secret-token-123456"
        bob_tok = "sk-mirage-bob-off-token-999999"
        d.tenants.register_tenant(tenant_id="alice", label="Alice", raw_token=alice_tok, learning_mode="isolated")
        d.tenants.register_tenant(tenant_id="bob", label="Bob", raw_token=bob_tok, learning_mode="off")

        # Seed 1 active memory for alice before Conversation A starts
        m1 = d.expert_memory.add_memory(
            tenant_id="alice",
            category="codebase",
            title="Rule One",
            content="Always verify changes with pytest before deploying.",
            status="active",
        )
        assert m1["status"] == "active"

        def _post_messages(token: str, body: dict[str, Any], extra_hdrs: dict[str, str] | None = None) -> tuple[int, str]:
            conn = http.client.HTTPConnection("127.0.0.1", gw_state.listen_port, timeout=10)
            hdrs = {"Content-Type": "application/json", "x-api-key": token}
            if extra_hdrs:
                hdrs.update(extra_hdrs)
            conn.request("POST", "/v1/messages", body=json.dumps(body).encode("utf-8"), headers=hdrs)
            resp = conn.getresponse()
            data = resp.read().decode("utf-8")
            conn.close()
            return resp.status, data

        # --- Turn 1 of Conversation A (streaming Anthropic /v1/messages, with spoofed X-Mirage-Tenant) ---
        conv_a_turn1 = {
            "model": "ergo",
            "max_tokens": 128,
            "stream": True,
            "system": "You are an engineer.",
            "messages": [
                {
                    "role": "user",
                    "content": "记住：以后所有代码修改必须附带单元测试，并且不要暴露密钥 sk-mirage-leak999988887777",
                }
            ],
        }
        st1, sse1 = _post_messages(alice_tok, conv_a_turn1, extra_hdrs={"X-Mirage-Tenant": "bob", "X-Mirage-Learning-Mode": "off"})
        assert st1 == 200
        # Strict Anthropic client must NOT see non-standard `mirage_spec` key in SSE output
        assert "mirage_spec" not in sse1

        # Upstream MUST receive sanitized tenant headers and Playbook v1 containing Rule One
        req1 = seen[-1]
        assert req1["headers"].get("x-mirage-tenant") == "alice"
        assert req1["headers"].get("x-mirage-learning-mode") == "isolated"
        sys1 = req1["body"]["messages"][0]["content"]
        assert ExpertMemoryStore.PLAYBOOK_MARKER in sys1
        assert "Always verify changes with pytest before deploying." in sys1

        # Exact M1 speculative telemetry captured into `evo_samples` for alice / ergo
        _wait_until(lambda: d.evolution.telemetry_summary("ergo", tenant_id="alice")["total_samples"] == 1)
        tel = d.evolution.telemetry_summary("ergo", tenant_id="alice")
        assert tel["total_samples"] == 1
        assert tel["rolling_tau"] == 5.0

        # Trace file written under traces/alice/ergo/*.jsonl with secret scrubbed!
        alice_trace_dir = tmp_path / "traces" / "alice" / "ergo"
        trace_files = list(alice_trace_dir.glob("*.jsonl"))
        assert len(trace_files) == 1
        trace_raw = trace_files[0].read_text(encoding="utf-8")
        assert "sk-mirage-leak999988887777" not in trace_raw
        assert "[REDACTED_API_KEY]" in trace_raw
        assert '"spec_source": "exact_mirage_spec"' in trace_raw
        assert '"lookup_hits": 4' in trace_raw

        # Auto-distilled explicit preference created as `proposed` (NOT active) with secret scrubbed!
        _wait_until(lambda: len(d.expert_memory.list_memories(tenant_id="alice", status="proposed")) >= 1)
        proposed = d.expert_memory.list_memories(tenant_id="alice", status="proposed")
        assert len(proposed) >= 1
        assert "sk-mirage-leak" not in proposed[0]["content"]
        assert "所有代码修改必须附带单元测试" in proposed[0]["content"]

        # --- Mid-session mutation: add a SECOND active memory M2 for alice! ---
        d.expert_memory.add_memory(
            tenant_id="alice",
            category="workflow",
            title="Rule Two",
            content="Never restart production cluster without explicit operator approval.",
            status="active",
        )

        # --- Turn 2 of Conversation A AFTER simulated daemon restart (empty RAM pins -> reloaded from SQLite!) ---
        d.expert_memory._session_pins.clear()
        conv_a_turn2 = {
            "model": "ergo",
            "max_tokens": 128,
            "stream": False,
            "system": "You are an engineer.",
            "messages": [
                conv_a_turn1["messages"][0],
                {"role": "assistant", "content": "Understood."},
                {"role": "user", "content": "Now explain step 2."},
            ],
        }
        st2, body2 = _post_messages(alice_tok, conv_a_turn2)
        assert st2 == 200
        assert "mirage_spec" not in body2
        sys2 = seen[-1]["body"]["messages"][0]["content"]
        assert sys2 == sys1  # Exact byte-identical system prefix even across daemon restarts!
        assert "Never restart production cluster" not in sys2

        # --- Claude Code metadata.user_id + volatile billing header derives identical session across turns ---
        cc_turn1 = {
            "model": "ergo",
            "max_tokens": 64,
            "stream": False,
            "metadata": {"user_id": "user_abc123_account__session_550e8400-e29b-41d4-a716-446655440000"},
            "system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=aaaa1111;\nCore prompt."}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "<system-reminder>ignore me</system-reminder>"}, {"type": "text", "text": "Hello CC"}]}],
        }
        st_cc1, _ = _post_messages(alice_tok, cc_turn1)
        assert st_cc1 == 200
        cc_sys1 = seen[-1]["body"]["messages"][0]["content"]
        assert ExpertMemoryStore.PLAYBOOK_MARKER in cc_sys1
        # Add M3 mid-session and change billing header hash on Turn 2 -> still pinned to cc_sys1's Playbook!
        d.expert_memory.add_memory(tenant_id="alice", category="pitfall", title="Rule Three", content="Never force-push main.", status="active")
        cc_turn2 = {
            "model": "ergo",
            "max_tokens": 64,
            "stream": False,
            "metadata": {"user_id": "user_abc123_account__session_550e8400-e29b-41d4-a716-446655440000"},
            "system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=bbbb2222;\nCore prompt."}],
            "messages": [
                cc_turn1["messages"][0],
                {"role": "assistant", "content": "Hi"},
                {"role": "user", "content": "Next turn"},
            ],
        }
        st_cc2, _ = _post_messages(alice_tok, cc_turn2)
        assert st_cc2 == 200
        cc_sys2 = seen[-1]["body"]["messages"][0]["content"]
        assert cc_sys1 == cc_sys2
        assert cc_sys1.startswith("Core prompt.") and "billing-header" not in cc_sys1
        assert ExpertMemoryStore.PLAYBOOK_MARKER in cc_sys2
        assert "Never force-push main." not in cc_sys2

        # --- Master key defaults to learning_mode="off" (no mutation, no capture) ---
        master_req = {
            "model": "ergo",
            "max_tokens": 64,
            "stream": False,
            "system": "Master probe.",
            "messages": [{"role": "user", "content": "ping"}],
        }
        st_m, _ = _post_messages(UPSTREAM_KEY, master_req)
        assert st_m == 200
        assert seen[-1]["body"]["messages"][0]["content"] == "Master probe."
        assert seen[-1]["headers"].get("x-mirage-learning-mode") == "off"
        assert "x-mirage-tenant" not in seen[-1]["headers"]

        # --- Turn 1 of NEW Conversation B: immediately receives Playbook v2 (M1 + M2) ---
        conv_b_turn1 = {
            "model": "ergo",
            "max_tokens": 128,
            "stream": False,
            "system": "You are an engineer.",
            "messages": [{"role": "user", "content": "Brand new session task about CUDA graphs."}],
        }
        st3, _ = _post_messages(alice_tok, conv_b_turn1)
        assert st3 == 200
        sys3 = seen[-1]["body"]["messages"][0]["content"]
        assert "Always verify changes with pytest before deploying." in sys3
        assert "Never restart production cluster without explicit operator approval." in sys3
        assert sys3 != sys1

        # --- Simulate daemon restart mid-conversation: empty session pins + len(messages)>=3 ---
        d.expert_memory._session_pins.clear()
        pre_restart_conv = {
            "model": "ergo",
            "max_tokens": 128,
            "stream": False,
            "system": "Pre-restart system prompt.",
            "messages": [
                {"role": "user", "content": "Old turn 1 before restart"},
                {"role": "assistant", "content": "Old reply 1"},
                {"role": "user", "content": "Turn 2 right after restart"},
            ],
        }
        st4, _ = _post_messages(alice_tok, pre_restart_conv)
        assert st4 == 200
        sys4 = seen[-1]["body"]["messages"][0]["content"]
        assert sys4 == "Pre-restart system prompt."  # Zero retroactive Playbook injection!

        # --- Tenant `bob` (`learning_mode="off"`): zero capture, zero headers, zero injection ---
        bob_req = {
            "model": "ergo",
            "max_tokens": 128,
            "stream": False,
            "system": "Bob private system.",
            "messages": [{"role": "user", "content": "记住：以后 Bob 永远不要记录任何内容"}],
        }
        st_bob, _ = _post_messages(bob_tok, bob_req, extra_hdrs={"X-Mirage-Tenant": "alice"})
        assert st_bob == 200
        req_bob = seen[-1]
        assert req_bob["headers"].get("x-mirage-learning-mode") == "off"
        assert "x-mirage-tenant" not in req_bob["headers"]
        assert req_bob["body"]["messages"][0]["content"] == "Bob private system."
        assert d.evolution.telemetry_summary("ergo", tenant_id="bob")["total_samples"] == 0
        assert not (tmp_path / "traces" / "bob").exists()
        assert d.expert_memory.list_memories(tenant_id="bob") == []
    finally:
        gw_srv.shutdown()
        gw_srv.server_close()
        up_srv.shutdown()
        up_srv.server_close()
        d.close()


def test_http_api_memories_crud_and_evolution_default_family(tmp_path: Path) -> None:
    d = _make_daemon(tmp_path)
    srv = make_server(d, "127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    def _req(method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        hdrs: dict[str, str] = {}
        raw = None
        if method in ("POST", "PUT", "DELETE"):
            hdrs["X-Mirage-Control"] = "1"
            hdrs["Content-Type"] = "application/json"
            raw = json.dumps(body or {}).encode("utf-8")
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf-8"))
        conn.close()
        return resp.status, data

    try:
        # GET /api/evolution defaults model_family to active recipe (`ergo`) and includes memories
        code, evo = _req("GET", "/api/evolution")
        assert code == 200
        assert evo["model_family"] == "ergo"
        assert evo["active_model_family"] == "ergo"
        assert "memories" in evo
        assert "ergo" in evo["model_families"]

        # POST /api/memories creates a proposed memory
        code, created = _req("POST", "/api/memories", {
            "tenant_id": "matrix",
            "category": "pitfall",
            "title": "CUDA Graph Cap",
            "content": "Keep Ergo mtp_schedule_options <= 3 on GB10 to avoid OOM.",
            "status": "proposed",
        })
        assert code == 201
        mid = created["memory"]["memory_id"]
        assert created["summary"]["proposed_count"] == 1
        assert created["summary"]["active_count"] == 0

        # PUT /api/memories/<id> approves it -> active
        code, updated = _req("PUT", f"/api/memories/{mid}", {"status": "active"})
        assert code == 200
        assert updated["memory"]["status"] == "active"
        assert updated["summary"]["active_count"] == 1
        assert "CUDA Graph Cap" in updated["summary"]["playbook_preview"]

        # PUT /api/memories/config disables injection (including strict string bool parsing)
        code, cfg = _req("PUT", "/api/memories/config", {"tenant_id": "matrix", "enabled": "false"})
        assert code == 200
        assert cfg["config"]["enabled"] is False
        assert cfg["summary"]["playbook_preview"] == ""

        # Invalid field types return clean HTTP 400 (never 500)
        code_bad, _ = _req("PUT", f"/api/memories/{mid}", {"status": 123})
        assert code_bad == 400
        code_bad2, _ = _req("POST", "/api/memories", {"tenant_id": "matrix", "title": "x", "content": "y", "source_session_id": ["bad"]})
        assert code_bad2 == 400

        # DELETE /api/memories/<id> removes it
        code, deleted = _req("DELETE", f"/api/memories/{mid}")
        assert code == 200
        assert deleted["deleted"] == mid
        assert deleted["summary"]["memories"] == []
    finally:
        srv.shutdown()
        srv.server_close()
        d.close()
