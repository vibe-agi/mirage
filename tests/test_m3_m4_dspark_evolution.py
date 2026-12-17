"""Comprehensive tests for Mirage M3 (M3DA v1 binary codec, real Draft-OPD Ergo DSpark trainer,
zero-VRAM runtime hot-swap client) and M4 (Real Paired Replay Double-Exam Gate & Canary Rollback).
"""
from __future__ import annotations

import base64
import http.client
import json
import struct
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
from miraged.ergo_dspark_trainer import (  # noqa: E402
    M3DAError,
    bf16_to_f32,
    decode_m3da,
    encode_m3da,
    f32_to_bf16,
    floats_to_bf16_bytes,
    inspect_m3da_file,
    read_safetensors_bf16_rows,
    train_ergo_dspark_m3da,
)
from miraged.evo_pipeline import DsparkRuntimeClient  # noqa: E402
from miraged.http_api import make_server  # noqa: E402

CLUSTER_JSON = TP4_DIR / "ops" / "cluster.example.json"
UPSTREAM_KEY = "sk-dgpp-m3-m4-test"


def _write_synthetic_safetensors(path: Path, *, vocab: int = 64, rank: int = 8, hidden: int = 16) -> None:
    w1_bytes = floats_to_bf16_bytes([0.02 * (((r + c) % 5) - 2) for r in range(vocab) for c in range(rank)])
    w2_bytes = floats_to_bf16_bytes([0.02 * (((r * 3 + c) % 5) - 2) for r in range(vocab) for c in range(rank)])
    cw_bytes = floats_to_bf16_bytes([0.01] * (hidden + rank))
    cb_bytes = floats_to_bf16_bytes([0.25])

    off = 0
    hdr: dict[str, Any] = {}
    blobs: list[bytes] = []
    for name, shape, data in (
        ("markov_head.markov_w1.weight", [vocab, rank], w1_bytes),
        ("markov_head.markov_w2.weight", [vocab, rank], w2_bytes),
        ("confidence_head.proj.weight", [1, hidden + rank], cw_bytes),
        ("confidence_head.proj.bias", [1], cb_bytes),
    ):
        hdr[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
        blobs.append(data)
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for b in blobs:
            fh.write(b)


def test_m3da_v1_binary_codec_and_strict_validation() -> None:
    # BF16 round-to-nearest-even + float64 overflow/Inf safety + reject_non_finite
    for val in (0.0, 1.0, -2.5, 0.125, 3.140625):
        assert abs(bf16_to_f32(f32_to_bf16(val)) - val) < 0.02
    assert f32_to_bf16(1e39) == 0x7F80
    assert f32_to_bf16(-1e39) == 0xFF80
    with pytest.raises(M3DAError, match="non-finite"):
        floats_to_bf16_bytes([1.0, float("nan")], reject_non_finite=True)

    cw = floats_to_bf16_bytes([0.5] * 24)
    cb = floats_to_bf16_bytes([0.25])
    nw = floats_to_bf16_bytes([1.0] * 16)
    w1 = [(10, floats_to_bf16_bytes([0.1] * 8)), (3, floats_to_bf16_bytes([-0.2] * 8))]
    w2 = [(7, floats_to_bf16_bytes([0.3] * 8))]

    blob = encode_m3da(
        vocab_hash=0x80DA3B42DCB9C6B6,
        vocab_size=64,
        markov_rank=8,
        hidden_size=16,
        conf_weight_bf16=cw,
        conf_bias_bf16=cb,
        norm_weight_bf16=nw,
        w1_rows=w1,
        w2_rows=w2,
    )
    doc = decode_m3da(blob)
    assert doc["version"] == 1
    assert doc["vocab_hash"] == 0x80DA3B42DCB9C6B6
    assert doc["has_confidence"] is True
    assert doc["has_norm"] is True
    assert doc["w1_row_count"] == 2
    assert doc["w2_row_count"] == 1
    assert [t for t, _ in doc["w1_rows"]] == [3, 10]  # auto-sorted ascending

    # Corrupt single payload byte -> FNV-1a checksum failure
    bad_crc = bytearray(blob)
    bad_crc[-1] ^= 0xFF
    with pytest.raises(M3DAError, match="checksum"):
        decode_m3da(bytes(bad_crc))

    # Bad magic -> rejected
    with pytest.raises(M3DAError, match="magic"):
        decode_m3da(b"XXXX" + blob[4:])

    # Trailing bytes -> rejected
    with pytest.raises(M3DAError, match="checksum"):
        decode_m3da(blob + b"\x00")

    # Out-of-range token -> rejected on encode
    with pytest.raises(M3DAError, match="out of range"):
        encode_m3da(vocab_hash=0, vocab_size=64, markov_rank=8, hidden_size=16, w1_rows=[(99, floats_to_bf16_bytes([0.0] * 8))])


def test_streaming_safetensors_and_draft_opd_trainer_with_preempt_resume(tmp_path: Path) -> None:
    sf_path = tmp_path / "model.safetensors"
    _write_synthetic_safetensors(sf_path, vocab=64, rank=8, hidden=16)

    shape, rows = read_safetensors_bf16_rows(str(sf_path), "markov_head.markov_w1.weight", [0, 5, 63])
    assert shape == [64, 8]
    assert set(rows.keys()) == {0, 5, 63}
    assert len(rows[5]) == 8

    traces = [
        {
            "sample_id": i,
            "tenant_id": "alice",
            "split": "train_pool",
            "generated_tokens": 40,
            "verify_steps": 10,
            "accepted_tokens": 35,
            "rejected_positions": 12,
            "trace": {"response_text": "def verify_m3da_adapter(path): return inspect_m3da_file(path)\n" * 3},
        }
        for i in range(6)
    ]

    # Step 1: Simulate preemption after 2 training steps (6 trace extraction checks + 2 step checks = 8)
    calls = {"n": 0}

    def _preempt_after_2() -> bool:
        calls["n"] += 1
        return calls["n"] > 8

    out_m3da = str(tmp_path / "out" / "alice.m3da")
    r_pre = train_ergo_dspark_m3da(
        work_dir=str(tmp_path / "work"),
        traces=traces,
        out_path=out_m3da,
        vocab_hash=0x12345678,
        vocab_size=64,
        markov_rank=8,
        hidden_size=16,
        max_rows=32,
        total_steps=16,
        resume_step=0,
        lr=0.25,
        l2_anchor=0.01,
        base_safetensors=str(sf_path),
        should_stop_fn=_preempt_after_2,
    )
    assert r_pre["completed"] is False
    assert r_pre["stopped"] is True
    assert r_pre["resume_step"] == 2
    assert Path(r_pre["ckpt_path"]).is_file()

    # Security: non-allowlisted executable rejected
    with pytest.raises(PermissionError, match="allowlist"):
        train_ergo_dspark_m3da(
            work_dir=str(tmp_path / "work_sec"),
            traces=traces,
            out_path=out_m3da,
            dgpp_serve_bin="/bin/sh",
            allowed_bins={"/opt/mirage-dgpp/bin/dgpp-serve"},
        )

    # Corrupted 1 GiB safetensors header rejected without OOM
    bad_sf = tmp_path / "bad.safetensors"
    bad_sf.write_bytes(struct.pack("<Q", 1 << 30) + b"{}")
    with pytest.raises(ValueError, match="header length"):
        read_safetensors_bf16_rows(str(bad_sf), "markov_head.markov_w1.weight", [0])

    # Step 2: Resume from checkpoint -> completes with strictly lower loss and valid M3DA v1 binary!
    r_done = train_ergo_dspark_m3da(
        work_dir=str(tmp_path / "work"),
        traces=traces,
        out_path=out_m3da,
        vocab_hash=0x12345678,
        vocab_size=64,
        markov_rank=8,
        hidden_size=16,
        max_rows=32,
        total_steps=16,
        resume_step=r_pre["resume_step"],
        lr=0.25,
        l2_anchor=0.01,
        base_safetensors=str(sf_path),
    )
    assert r_done["completed"] is True
    assert r_done["loss_after"] < r_done["loss_before"]
    info = inspect_m3da_file(out_m3da)
    assert info["vocab_hash"] == 0x12345678
    assert info["has_confidence"] is True
    assert info["w1_row_count"] > 0 and info["w2_row_count"] > 0


def test_paired_stats_n1_fail_closed() -> None:
    from miraged.evo_pipeline import PairedReplayEvaluator
    mean_p, se_p = PairedReplayEvaluator.compute_paired_stats([4.0], [5.0])
    assert mean_p == 0.0 and se_p == 999.0


def _start_mock_dgpp_m3_server(*, break_bit_identity: bool = False) -> tuple[ThreadingHTTPServer, dict[str, Any], str]:
    state: dict[str, Any] = {
        "loaded": {},
        "active_gpu_tenant": "",
        "swap_count": 0,
        "load_calls": [],
        "unload_calls": [],
        "replay_calls": [],
        "break_bit_identity": break_bit_identity,
    }

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/v1/internal/dspark/adapter":
                self._send(200, {
                    "supported": True,
                    "vocab_hash": "0x80da3b42dcb9c6b6",
                    "vocab_size": 64,
                    "markov_rank": 8,
                    "hidden_size": 16,
                    "active_gpu_tenant": state["active_gpu_tenant"],
                    "active_gpu_adapter_id": (state["loaded"].get(state["active_gpu_tenant"]) or {}).get("adapter_id", ""),
                    "swap_count": state["swap_count"],
                    "swap_avg_us": 145.0,
                    "loaded": state["loaded"],
                })
                return
            self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if self.path == "/v1/internal/dspark/adapter/load":
                if state.get("fail_load"):
                    self._send(500, {"error": "simulated runtime load error"})
                    return
                tid = str(body["tenant_id"])
                raw = base64.b64decode(body["data_b64"])
                doc = decode_m3da(raw)
                assert doc["sha256"] == body["sha256"]
                state["loaded"][tid] = {
                    "adapter_id": body["adapter_id"],
                    "sha256": doc["sha256"],
                    "bytes": doc["bytes"],
                    "w1_rows": doc["w1_row_count"],
                    "w2_rows": doc["w2_row_count"],
                    "has_confidence": doc["has_confidence"],
                }
                state["load_calls"].append((tid, body["adapter_id"]))
                self._send(200, {"ok": True, "tenant_id": tid, "loaded": state["loaded"], "rank_identical": True})
                return
            if self.path == "/v1/internal/dspark/adapter/unload":
                tid = str(body["tenant_id"])
                state["loaded"].pop(tid, None)
                if state["active_gpu_tenant"] == tid:
                    state["active_gpu_tenant"] = ""
                state["unload_calls"].append(tid)
                self._send(200, {"ok": True, "tenant_id": tid, "loaded": state["loaded"]})
                return
            if self.path == "/v1/internal/tokenize":
                txt = str(body.get("text") or "")
                toks = [(sum(w.encode("utf-8")) % 60) + 1 for w in txt.split()] or [1, 2]
                self._send(200, {"tokens": toks, "count": len(toks), "vocab_hash": "0x80da3b42dcb9c6b6"})
                return
            if self.path == "/v1/chat/completions":
                tid = str(self.headers.get("X-Mirage-Tenant") or "")
                has_adapter = tid in state["loaded"]
                if has_adapter and state["active_gpu_tenant"] != tid:
                    state["active_gpu_tenant"] = tid
                    state["swap_count"] += 1
                prompt = str((body.get("messages") or [{}])[-1].get("content") or "")
                state["replay_calls"].append((tid, has_adapter, prompt[:40]))
                # Frozen 1.1T target produces bit-identical output unless break_bit_identity is triggered!
                reply = f"Deterministic answer for: {prompt[:24]}"
                if has_adapter and state["break_bit_identity"]:
                    reply += " [DIVERGED]"
                # Candidate adapter yields +8% higher avg_tau on heldout & +1% on guardrail
                idx_jitter = (len(prompt) % 3) * 0.04
                base_tau = 4.0 + idx_jitter
                cand_tau = base_tau * (1.085 if "heldout" in prompt.lower() else 1.01)
                tau = cand_tau if has_adapter else base_tau
                self._send(200, {
                    "id": "chatcmpl-m4",
                    "timings": {"predicted_n": 40, "predicted_per_second": 43.0 if has_adapter else 40.0},
                    "model": body.get("model", "ergo"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 50,
                        "completion_tokens": 40,
                        "mirage_spec": {
                            "verify_steps": 10,
                            "accepted_tokens": int(round((tau - 1.0) * 10)),
                            "drafted_tokens": 70,
                            "rejected_positions": 10,
                            "lookup_hits": 0,
                            "avg_tau": round(tau, 4),
                        },
                    },
                })
                return
            self._send(404, {"error": "not found"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, state, f"127.0.0.1:{srv.server_address[1]}"


def _wait_job(d: MirageDaemon, jid: str, timeout: float = 15.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        j = d.jobs.get(jid)
        if j and j["state"] in ("succeeded", "failed", "cancelled"):
            return j
        time.sleep(0.02)
    raise TimeoutError(f"job {jid} did not finish")


def test_m3_m4_end_to_end_real_replay_promote_and_rollback(tmp_path: Path) -> None:
    sf_path = tmp_path / "model.safetensors"
    _write_synthetic_safetensors(sf_path, vocab=64, rank=8, hidden=16)
    mock_srv, mock_state, mock_addr = _start_mock_dgpp_m3_server(break_bit_identity=False)

    cluster = load_cluster(str(CLUSTER_JSON))
    d = MirageDaemon(
        cluster=cluster,
        db_path=str(tmp_path / "miraged.db"),
        log_dir=str(tmp_path / "logs"),
        collect=False,
        control_enabled=True,
        start_background=True,
    )
    d.control_enabled = True
    d.set_dspark_runtime(DsparkRuntimeClient(mock_addr, api_key_fn=lambda: UPSTREAM_KEY))
    api_srv = make_server(d, "127.0.0.1", 0)
    api_port = api_srv.server_address[1]
    threading.Thread(target=api_srv.serve_forever, daemon=True).start()

    def _api(method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        conn = http.client.HTTPConnection("127.0.0.1", api_port, timeout=10)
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
        # Register Ergo recipe + isolated tenant `alice`
        d.models.register_artifact(
            artifact_id="art-ergo-base-m3",
            kind="exl3_weights",
            name="Ergo 1.1T",
            source_uri="local:///data/models/ergo",
            revision="r1",
            sha256="a" * 64,
            size_bytes=100_000_000_000,
        )
        d.models.save_recipe(
            recipe_id="ergo-uncensored-308",
            label="Ergo 1.1T",
            model_family="ergo",
            served_model="ergo-uncensored-exl3-3.08bpw",
            base_artifact_id="art-ergo-base-m3",
            deploy={"hosts": [], "containers": []},
            runtime_profile={"openai_only": True, "max_context": 1048576},
            status="active",
        )
        d._active_recipe_override = "ergo-uncensored-308"
        d.tenants.register_tenant(tenant_id="alice", label="Alice", raw_token="sk-alice-m3", learning_mode="isolated")

        # Seed both train_pool and recent_heldout traces for alice/ergo
        for i in range(24):
            d.traces.tap_request(
                session_id=f"sess-m3-{i}",
                model_family="ergo",
                domain_tag="code" if i % 2 == 0 else "tool",
                prompt_tokens=200,
                generated_tokens=60,
                verify_steps=12,
                accepted_tokens=42,
                rejected_positions=18,
                decode_tok_s=38.0,
                tenant_id="alice",
                trace_payload={
                    "prompt_preview": f"Heldout prompt anchor number {i} about python pytest adapter",
                    "response_text": f"def run_check_{i}(): return verify_adapter_m3da({i}) and pass_gate()",
                },
            )

        # 1. Run full M3 + M4 evolution cycle -> real M3DA training + real A/B paired replay on mock dgpp-serve!
        run = d.evolution.create_run(
            model_family="ergo",
            recipe_id="ergo-uncensored-308",
            tenant_id="alice",
            baseline_drafter_id="base-dspark",
            trigger_reason="test m3+m4 real cycle",
            train_tokens=1000,
        )
        job = d.jobs.submit(
            kind="evo_cycle",
            title="M3+M4 real Ergo cycle",
            requires_gpu=True,
            recipe_id="ergo-uncensored-308",
            steps=["extract", "train", "export", "paired_gate"],
            payload={
                "run_id": run["run_id"],
                "tenant_id": "alice",
                "model_family": "ergo",
                "total_steps": 8,
                "require_live_replay": True,
                "trainer_cfg": {"base_safetensors": str(sf_path)},
            },
        )
        done_job = _wait_job(d, job["job_id"])
        assert done_job["state"] == "succeeded", f"job failed: {done_job.get('error')}"

        gated_run = d.evolution.get_run(run["run_id"])
        assert gated_run is not None
        assert gated_run["state"] == "awaiting_approval"
        assert gated_run["paired_eval"]["eval_mode"] == "real_paired_replay"
        assert gated_run["paired_eval"]["target_bit_identity"]["status"] == "PASS"
        # 7.5% measured throughput gain, independently of the 8.5% tau gain.
        assert gated_run["paired_eval"]["recent_heldout_gain"]["gain_pct"] == 7.5
        # Eval tenant MUST be cleaned up after Arm B!
        assert DsparkRuntimeClient.EVAL_TENANT_ID not in mock_state["loaded"]
        assert DsparkRuntimeClient.EVAL_TENANT_ID in mock_state["unload_calls"]

        cand_art = d.models.get_artifact(gated_run["candidate_drafter_id"])
        assert cand_art is not None
        assert cand_art["provenance"]["export_format"] == "m3da-v1"
        assert cand_art["provenance"]["zero_vram_overlay"] is True

        # 2. Promote run via HTTP API -> automatically pushes M3DA hot-swap to live dgpp-serve for `alice`!
        st_p, prom = _api("POST", f"/api/evolution/runs/{run['run_id']}/promote", {"baseline_tau": 4.0, "baseline_tok_s": 38.0})
        assert st_p == 200
        assert "alice" in mock_state["loaded"]
        assert mock_state["loaded"]["alice"]["adapter_id"] == cand_art["artifact_id"]

        st_rt, rt = _api("GET", "/api/evolution/runtime-adapters")
        assert st_rt == 200
        assert rt["runtime_adapters"]["supported"] is True
        assert "alice" in rt["runtime_adapters"]["loaded"]

        # Simulate dgpp-serve restart wiping volatile host RAM -> reconcile_dspark_adapters() reloads alice!
        mock_state["loaded"].clear()
        mock_state["loaded"][DsparkRuntimeClient.EVAL_TENANT_ID] = {"adapter_id": "stale"}
        rec = d.reconcile_dspark_adapters()
        assert rec["checked"] is True
        assert "alice" in rec["reloaded"]
        assert rec["cleaned_eval"] is True
        assert "alice" in mock_state["loaded"]
        assert DsparkRuntimeClient.EVAL_TENANT_ID not in mock_state["loaded"]

        # API input guards: empty unload rejected (400), __evo_eval__ rejected (403)
        st_empty, _ = _api("POST", "/api/evolution/runtime-adapters/unload", {})
        assert st_empty == 400
        st_eval, _ = _api("POST", "/api/evolution/runtime-adapters/unload", {"tenant_id": DsparkRuntimeClient.EVAL_TENANT_ID})
        assert st_eval == 403

        # 3. Watchdog rollback -> automatically unloads `alice` from live dgpp-serve in <0.2ms!
        wid = prom["watchdog"]["watchdog_id"]
        st_rb, rb = _api("POST", f"/api/evolution/watchdogs/{wid}/rollback", {"reason": "canary soak check"})
        assert st_rb == 200
        assert rb["watchdog"]["state"] == "rolled_back"
        assert "alice" not in mock_state["loaded"]

        # 3b. Split-brain protection: if dgpp-serve rejects load during promote, HTTP 502 and DB pointer stays clean!
        run_sb = d.evolution.create_run(
            model_family="ergo",
            recipe_id="ergo-uncensored-308",
            tenant_id="alice",
            baseline_drafter_id="base-dspark",
            trigger_reason="test split-brain guard",
            train_tokens=1000,
        )
        job_sb = d.jobs.submit(
            kind="evo_cycle",
            title="M3 split-brain test",
            requires_gpu=True,
            recipe_id="ergo-uncensored-308",
            steps=["extract", "train", "export", "paired_gate"],
            payload={
                "run_id": run_sb["run_id"],
                "tenant_id": "alice",
                "model_family": "ergo",
                "total_steps": 6,
                "require_live_replay": True,
                "trainer_cfg": {"base_safetensors": str(sf_path)},
            },
        )
        assert _wait_job(d, job_sb["job_id"])["state"] == "succeeded"
        mock_state["fail_load"] = True
        st_fail, _ = _api("POST", f"/api/evolution/runs/{run_sb['run_id']}/promote", {"baseline_tau": 4.0, "baseline_tok_s": 38.0})
        assert st_fail == 502
        assert (d.tenants.get("alice") or {}).get("active_adapters", {}).get("ergo") is None
        mock_state["fail_load"] = False

        # 4. Negative M4 test: 1-char target divergence MUST fail closed and reject!
        mock_state["break_bit_identity"] = True
        run2 = d.evolution.create_run(
            model_family="ergo",
            recipe_id="ergo-uncensored-308",
            tenant_id="alice",
            baseline_drafter_id="base-dspark",
            trigger_reason="test bit identity fail-closed",
            train_tokens=1000,
        )
        job2 = d.jobs.submit(
            kind="evo_cycle",
            title="M4 divergence reject test",
            requires_gpu=True,
            recipe_id="ergo-uncensored-308",
            steps=["extract", "train", "export", "paired_gate"],
            payload={
                "run_id": run2["run_id"],
                "tenant_id": "alice",
                "model_family": "ergo",
                "total_steps": 6,
                "require_live_replay": True,
                "trainer_cfg": {"base_safetensors": str(sf_path)},
            },
        )
        done_job2 = _wait_job(d, job2["job_id"])
        assert done_job2["state"] == "succeeded"
        rej_run = d.evolution.get_run(run2["run_id"])
        assert rej_run is not None
        assert rej_run["state"] == "rejected"
        assert rej_run["paired_eval"]["target_bit_identity"]["status"] == "FAIL"
        assert DsparkRuntimeClient.EVAL_TENANT_ID not in mock_state["loaded"]
    finally:
        api_srv.shutdown()
        api_srv.server_close()
        mock_srv.shutdown()
        mock_srv.server_close()
        d.close()


def test_m3da_rejects_nan_and_inf_bf16_on_encode_and_decode() -> None:
    nan_row = struct.pack("<8H", 0x3F80, 0x7FC0, 0, 0, 0, 0, 0, 0)
    inf_row = struct.pack("<8H", 0x3F80, 0x7F80, 0, 0, 0, 0, 0, 0)
    ninf_row = struct.pack("<8H", 0x3F80, 0xFF80, 0, 0, 0, 0, 0, 0)
    for bad in (nan_row, inf_row, ninf_row):
        with pytest.raises(M3DAError, match="non-finite"):
            encode_m3da(vocab_hash=1, vocab_size=64, markov_rank=8, hidden_size=16, w1_rows=[(1, bad)])

    # Manually craft a checksum-valid M3DA blob containing a NaN BF16 entry to test decode_m3da rejection
    from miraged.ergo_dspark_trainer import FLAG_W1_ROWS, M3DA_HEADER_FMT, M3DA_MAGIC, M3DA_VERSION, fnv1a64

    payload = struct.pack("<I", 1) + nan_row
    hdr = struct.pack(M3DA_HEADER_FMT, M3DA_MAGIC, M3DA_VERSION, 1, 64, 8, 16, FLAG_W1_ROWS, 1, 0, fnv1a64(payload))
    with pytest.raises(M3DAError, match="non-finite"):
        decode_m3da(hdr + payload)


def test_sharded_safetensors_index_and_missing_explicit_path_fail_closed(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "sharded_dspark"
    ckpt_dir.mkdir()
    shard1 = ckpt_dir / "model-00001-of-00002.safetensors"
    _write_synthetic_safetensors(shard1, vocab=64, rank=8, hidden=16)
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "markov_head.markov_w1.weight": "model-00001-of-00002.safetensors",
                    "markov_head.markov_w2.weight": "model-00001-of-00002.safetensors",
                    "confidence_head.proj.weight": "model-00001-of-00002.safetensors",
                    "confidence_head.proj.bias": "model-00001-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    shape, rows = read_safetensors_bf16_rows(str(ckpt_dir), "markov_head.markov_w1.weight", [0, 5])
    assert shape == [64, 8]
    assert set(rows.keys()) == {0, 5}

    # Explicit non-existent base_safetensors MUST fail closed rather than silently using synthetic weights
    with pytest.raises(FileNotFoundError, match="base_safetensors"):
        train_ergo_dspark_m3da(
            work_dir=str(tmp_path / "work"),
            traces=[{"trace": {"response_text": "hello world"}, "generated_tokens": 10}],
            out_path=str(tmp_path / "out.m3da"),
            vocab_size=64,
            markov_rank=8,
            hidden_size=16,
            base_safetensors=str(tmp_path / "does_not_exist.safetensors"),
        )


def test_dspark_runtime_client_normalizes_loaded_schema_and_disables_prefix_cache() -> None:
    captured_chat_bodies: list[dict[str, Any]] = []

    class _CompatHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            body = json.dumps(
                {
                    "supported": True,
                    "vocab_hash": "0x1234",
                    "loaded": [
                        {"tenant_id": "t1", "adapter_id": "a1", "flags": 13, "w1_rows": 10, "w2_rows": 10, "bytes": 4096}
                    ],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or "0")
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            captured_chat_bodies.append(req)
            body = json.dumps(
                {
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "timings": {"predicted_n": 8, "predicted_per_second": 35.0},
                    "usage": {
                        "completion_tokens": 8,
                        "mirage_spec": {"verify_steps": 2, "accepted_tokens": 6, "avg_tau": 4.0},
                    },
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _CompatHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        client = DsparkRuntimeClient(f"http://127.0.0.1:{port}")
        st = client.get_status()
        assert isinstance(st["loaded"], dict)
        assert "t1" in st["loaded"]
        assert st["loaded"]["t1"]["has_confidence"] is True
        res = client.greedy_replay_prompt(model="ergo", prompt="test prompt", max_tokens=16)
        assert res["avg_tau"] == 4.0
        assert captured_chat_bodies[-1].get("prefix_cache") is False
    finally:
        srv.shutdown()
        srv.server_close()
