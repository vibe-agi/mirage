"""Tests for S3.2 Usage-Aware Mixed-Precision EXL3 Repacker/Verifier, S4.2 Auto-Idle Trajectory RSI
& Stale Rule Pruning, and S4.4 Top No.1 War-Room Overview/Plan APIs.
"""
from __future__ import annotations

import http.client
import json
import struct
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

TP4_DIR = Path(__file__).resolve().parents[1] / "runtime" / "experiments" / "deepseek_v41" / "tp4"
if str(TP4_DIR) not in sys.path:
    sys.path.insert(0, str(TP4_DIR))

from miraged.config import load_cluster  # noqa: E402
from miraged.daemon import MirageDaemon  # noqa: E402
from miraged.exl3_repack import (  # noqa: E402
    EXL3_MUL1_MARKER,
    Exl3RepackError,
    repack_ergo_mixed_exl3,
    verify_mixed_exl3_pack,
)
from miraged.http_api import make_server  # noqa: E402

CLUSTER_JSON = TP4_DIR / "ops" / "cluster.example.json"


def _write_synth_ergo_exl3_pack(
    out_dir: Path,
    *,
    expert_bits: int,
    num_layers: int = 3,
    num_dense: int = 1,
    num_experts: int = 4,
) -> None:
    """Create a minimal valid Ergo EXL3 checkpoint directory matching `src/models/ergo/binding.cpp`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "ergo",
        "num_hidden_layers": num_layers,
        "num_dense_blocks": num_dense,
        "num_experts": num_experts,
        "hidden_size": 32,
        "moe_intermediate_size": 32,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0"}), encoding="utf-8")

    tensors: list[tuple[str, str, list[int], bytes]] = [
        ("tok_embeddings.weight", "F32", [16, 32], b"\x00" * (16 * 32 * 4)),
        ("norm.weight", "F32", [32], b"\x00" * (32 * 4)),
        ("layers.0.feed_forward.up.trellis", "I16", [2, 2, 16 * 5], b"\x01" * (2 * 2 * 16 * 5 * 2)),
    ]
    for layer_idx in range(num_dense, num_layers):
        p = f"layers.{layer_idx}.feed_forward."
        tensors.append((p + "gate_kernel", "BF16", [32, num_experts], b"\x02" * (32 * num_experts * 2)))
        tensors.append((p + "shared_up_proj.trellis", "I16", [2, 2, 16 * 5], b"\x03" * (2 * 2 * 16 * 5 * 2)))
        for e in range(num_experts):
            for proj in ("up_proj", "down_proj"):
                base = f"{p}{proj}.{e}"
                trellis_bytes = bytes([expert_bits]) * (2 * 2 * 16 * expert_bits * 2)
                tensors.append((base + ".trellis", "I16", [2, 2, 16 * expert_bits], trellis_bytes))
                tensors.append((base + ".suh", "F16", [32], b"\x04" * (32 * 2)))
                tensors.append((base + ".svh", "F16", [32], b"\x05" * (32 * 2)))
                tensors.append((base + ".mul1", "I32", [], struct.pack("<i", EXL3_MUL1_MARKER)))

    hdr: dict[str, Any] = {}
    off = 0
    blobs: list[bytes] = []
    for name, dtype, shape, data in tensors:
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
        blobs.append(data)
    hdr_raw = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with open(out_dir / "model.safetensors", "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_raw)))
        fh.write(hdr_raw)
        for b in blobs:
            fh.write(b)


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


def test_s3_2_mixed_exl3_streaming_repack_multishard_and_verify(tmp_path: Path) -> None:
    src2 = tmp_path / "ergo_2b"
    src3 = tmp_path / "ergo_3b"
    src4 = tmp_path / "ergo_4b"
    _write_synth_ergo_exl3_pack(src2, expert_bits=2)
    _write_synth_ergo_exl3_pack(src3, expert_bits=3)
    _write_synth_ergo_exl3_pack(src4, expert_bits=4)

    # 2 MoE layers x 4 experts: 25% hot (4b), 25% warm (3b), 50% cold (2b) -> avg 2.75 bpw < 3.00 bpw!
    plan = [
        [4, 3, 2, 2],
        [2, 4, 3, 2],
    ]
    out_dir = tmp_path / "ergo_mixed_275"
    manifest = repack_ergo_mixed_exl3(
        reference_dir=str(src3),
        source_dirs_by_bits={2: str(src2), 3: str(src3), 4: str(src4)},
        per_expert_bits=plan,
        out_dir=str(out_dir),
        shard_max_bytes=4096,  # Force multi-shard output + model.safetensors.index.json!
    )
    assert len(manifest["shards"]) >= 2
    assert manifest["repacked_tensor_bytes"] < manifest["reference_tensor_bytes"]
    assert manifest["bitwidth_histogram"] == {"2": 4, "3": 2, "4": 2}
    assert (out_dir / "model.safetensors.index.json").is_file()
    assert (out_dir / "expert_bits.json").is_file()
    assert (out_dir / "SHA256SUMS").is_file()
    assert (out_dir / "tokenizer.json").is_file()

    # Independent verification must pass & expert_bits.json MUST follow dgpp-serve mutual-exclusion schema!
    eb_written = json.loads((out_dir / "expert_bits.json").read_text(encoding="utf-8"))
    assert "per_expert_bits" in eb_written and "up_bits" not in eb_written and "down_bits" not in eb_written
    ver = verify_mixed_exl3_pack(str(out_dir), verify_sha256=True)
    assert ver["valid"] is True
    assert ver["checked_expert_trellises"] == 2 * 4 * 2  # 2 MoE layers * 4 experts * (up+down)
    assert ver["verified_sha256_files"] >= len(manifest["shards"]) + 3

    # Mutual-exclusion violation (both per_expert_bits and up_bits, even explicit null!) MUST be rejected!
    for extra in (
        {"up_bits": eb_written["per_expert_bits"], "down_bits": eb_written["per_expert_bits"]},
        {"up_bits": None},
    ):
        bad_eb = dict(eb_written, **extra)
        (out_dir / "expert_bits.json").write_text(json.dumps(bad_eb), encoding="utf-8")
        with pytest.raises(Exl3RepackError, match="cannot specify both"):
            verify_mixed_exl3_pack(str(out_dir), verify_sha256=False)
    (out_dir / "expert_bits.json").write_text(json.dumps(eb_written), encoding="utf-8")

    # Empty SHA256SUMS MUST be rejected (incomplete coverage check)
    orig_sums = (out_dir / "SHA256SUMS").read_text(encoding="utf-8")
    (out_dir / "SHA256SUMS").write_text("", encoding="utf-8")
    with pytest.raises(Exl3RepackError, match="incomplete"):
        verify_mixed_exl3_pack(str(out_dir), verify_sha256=True)
    (out_dir / "SHA256SUMS").write_text(orig_sums, encoding="utf-8")

    # Corrupting a shard byte MUST be caught by verify_mixed_exl3_pack
    first_shard = out_dir / manifest["shards"][0]["file"]
    orig = bytearray(first_shard.read_bytes())
    orig[-1] ^= 0xFF
    first_shard.write_bytes(bytes(orig))
    with pytest.raises(Exl3RepackError, match="SHA256 mismatch"):
        verify_mixed_exl3_pack(str(out_dir), verify_sha256=True)

    # Missing required bitwidth source MUST fail closed
    with pytest.raises(Exl3RepackError, match="missing from source_dirs_by_bits"):
        repack_ergo_mixed_exl3(
            reference_dir=str(src3),
            source_dirs_by_bits={2: str(src2), 3: str(src3)},
            per_expert_bits=plan,
            out_dir=str(tmp_path / "fail_out"),
        )


def test_s3_2_repack_audit_hardening_metadata_hf_blobs_asymmetric_and_stale_shards(tmp_path: Path) -> None:
    import os

    src2 = tmp_path / "src2"
    src3 = tmp_path / "src3"
    src4 = tmp_path / "src4"
    _write_synth_ergo_exl3_pack(src2, expert_bits=2)
    _write_synth_ergo_exl3_pack(src3, expert_bits=3)
    _write_synth_ergo_exl3_pack(src4, expert_bits=4)

    # P1-5: Standard HF Hub cache layout (snapshots/<rev>/* -> ../../blobs/<sha>) must work, while external escape fails
    hf_root = tmp_path / "models--ergo--3b"
    blobs = hf_root / "blobs"
    snap = hf_root / "snapshots" / "rev123"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    for fn in ("config.json", "tokenizer.json", "model.safetensors"):
        blob = blobs / f"blob_{fn}"
        blob.write_bytes((src3 / fn).read_bytes())
        os.symlink(os.path.join("..", "..", "blobs", blob.name), snap / fn)

    # P2-5 (asymmetric up != down on only 1 of 2 layers -> histogram counts BOTH matrices across ALL layers)
    # P2-6 (stale non-model-*.safetensors file in reused out_dir MUST be cleaned)
    out_dir = tmp_path / "out_asym"
    out_dir.mkdir()
    stale = out_dir / "top.safetensors"
    stale.write_bytes(b"stale-garbage")
    up_plan = [[4, 3, 2, 2], [3, 3, 2, 2]]
    down_plan = [[3, 3, 2, 2], [3, 3, 2, 2]]  # layer 1 symmetric, layer 0 asymmetric
    manifest = repack_ergo_mixed_exl3(
        reference_dir=str(snap),
        source_dirs_by_bits={2: str(src2), 3: str(snap), 4: str(src4)},
        per_expert_bits=up_plan,
        down_per_expert_bits=down_plan,
        out_dir=str(out_dir),
    )
    assert not stale.exists()
    # 2 layers * 4 experts * 2 matrices = 16 matrices total: 1x4b, 7x3b, 8x2b
    assert manifest["bitwidth_histogram"] == {"2": 8, "3": 7, "4": 1}
    eb = json.loads((out_dir / "expert_bits.json").read_text(encoding="utf-8"))
    assert eb["histogram_unit"] == "matrix"
    assert "up_bits" in eb and "down_bits" in eb and "per_expert_bits" not in eb
    assert verify_mixed_exl3_pack(str(out_dir), verify_sha256=True)["valid"] is True

    # P1-4: Strict expert_bits.json metadata validation matching dgpp-serve ErgoConfig::apply_expert_bits
    for bad_patch, msg in (
        ({"version": 2}, "version"),
        ({"version": None}, "version"),
        ({"model_family": "deepseek"}, "model_family"),
        ({"model_family": None}, "model_family"),
        ({"num_moe_layers": 64}, "num_moe_layers"),
        ({"num_experts": True}, "num_experts"),
        ({"num_hidden_layers": 3.0}, "num_hidden_layers"),
    ):
        bad = dict(eb, **bad_patch)
        (out_dir / "expert_bits.json").write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(Exl3RepackError, match=msg):
            verify_mixed_exl3_pack(str(out_dir), verify_sha256=False)
    (out_dir / "expert_bits.json").write_text(json.dumps(eb), encoding="utf-8")

    # P1-5 negative: symlink inside snapshots/<rev> escaping outside sibling blobs/ MUST be refused
    secret = tmp_path / "outside.json"
    secret.write_text("{}", encoding="utf-8")
    (snap / "tokenizer.json").unlink()
    os.symlink(str(secret), snap / "tokenizer.json")
    with pytest.raises(Exl3RepackError, match="symlink refused"):
        repack_ergo_mixed_exl3(
            reference_dir=str(snap),
            source_dirs_by_bits={2: str(src2), 3: str(src3), 4: str(src4)},
            per_expert_bits=up_plan,
            out_dir=str(tmp_path / "out_escape"),
        )


def test_s4_2_auto_idle_rsi_stale_prune_and_s4_4_warroom_apis(tmp_path: Path) -> None:
    now_t = [1_800_000_000.0]
    cluster = load_cluster(str(CLUSTER_JSON))
    d = MirageDaemon(
        cluster=cluster,
        db_path=str(tmp_path / "m.db"),
        log_dir=str(tmp_path / "logs"),
        collect=False,
        clock=lambda: now_t[0],
    )
    d.tenants.register_tenant(tenant_id="matrix", label="Matrix", raw_token="sk-mirage-matrix-s42-test", learning_mode="isolated")
    # Seed 2 multi-turn sessions in TraceVault train_pool so auto-idle RSI mines a rule
    d.traces.tap_request(
        session_id="s1",
        model_family="ergo",
        domain_tag="code",
        prompt_tokens=100,
        generated_tokens=40,
        verify_steps=8,
        accepted_tokens=32,
        rejected_positions=2,
        decode_tok_s=40.0,
        tenant_id="matrix",
        trace_payload={"prompt_preview": "不要用 rm -rf 清理工作树，改用 git clean", "response_text": "明白"},
    )
    # Seed one 45-day-old zero-hit active rule + one fresh active rule
    old_t = now_t[0] - 45.0 * 86400.0
    m_old = d.expert_memory.add_memory(tenant_id="matrix", category="workflow", title="Old unused rule", content="Old rule never triggered", status="active")
    with d.store.tx() as cur:
        cur.execute("UPDATE tenant_memories SET created_ts = ?, updated_ts = ? WHERE memory_id = ?", (old_t, old_t, m_old["memory_id"]))
    m_new = d.expert_memory.add_memory(tenant_id="matrix", category="workflow", title="Fresh rule", content="Always run pytest", status="active")

    # 1. Idle tick does NOT run auto-RSI while read-only (`control_enabled=False`); runs once when enabled
    tick_ro = d.evolution_tick(idle_minutes_override=15.0)
    assert "auto_rsi" not in tick_ro
    d.control_enabled = True
    assert "auto_rsi" not in d.evolution_tick(idle_minutes_override=15.0)
    d.evolution.update_policy({"enabled": True})
    tick1 = d.evolution_tick(idle_minutes_override=15.0)
    assert "auto_rsi" in tick1 and tick1["auto_rsi"]["tenant_id"] == "matrix"
    assert tick1["auto_rsi"]["proposals_created"] >= 1
    # Verify "shared" (0 traces) did NOT spam an empty rsi_runs row into SQLite!
    assert d.trajectory_rsi.list_runs(tenant_id="shared") == []
    tick2 = d.evolution_tick(idle_minutes_override=16.0)
    assert "auto_rsi" not in tick2

    # 2. HTTP API: /api/evolution/rsi/prune-stale, /api/router-stats/plan, /api/overview War-Room
    srv = make_server(d, "127.0.0.1", 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        # Plan returns 400 when no router telemetry exists yet
        code_empty, _ = _req(port, "GET", "/api/router-stats/plan?model_family=ergo")
        assert code_empty == 400

        # Ingest small telemetry -> plan returns canonical expert_bits sidecar!
        code_ing, _ = _req(
            port,
            "POST",
            "/api/router-stats/ingest",
            {
                "model_family": "ergo",
                "num_moe_layers": 2,
                "num_experts": 10,
                "prefill": {"counts": [[100, 100, 20, 20, 20, 1, 1, 1, 1, 1]] * 2, "weight_sums": [[200.0, 200.0, 30.0, 30.0, 30.0, 1.0, 1.0, 1.0, 1.0, 1.0]] * 2},
            },
            headers={"X-Mirage-Control": "1"},
        )
        assert code_ing == 201
        code_pl, pl = _req(port, "GET", "/api/router-stats/plan?model_family=ergo")
        assert code_pl == 200
        eb = pl["plan"]["expert_bits"]
        assert eb["version"] == 1 and eb["num_moe_layers"] == 2 and eb["num_experts"] == 10
        assert eb["bitwidth_histogram"] == {"4": 4, "3": 6, "2": 10}

        # NaN/negative min_age_days MUST fail with 400 (never silently prune 1-day rules!)
        for bad_days in ("NaN", -5, 0):
            code_bad, _ = _req(
                port,
                "POST",
                "/api/evolution/rsi/prune-stale",
                {"tenant_id": "matrix", "min_age_days": bad_days},
                headers={"X-Mirage-Control": "1"},
            )
            assert code_bad == 400

        # Prune stale disables ONLY the 45-day zero-hit rule, keeping fresh rule active
        code_pr, pr = _req(
            port,
            "POST",
            "/api/evolution/rsi/prune-stale",
            {"tenant_id": "matrix", "min_age_days": 30},
            headers={"X-Mirage-Control": "1"},
        )
        assert code_pr == 200 and pr["pruned"]["disabled_count"] == 1
        assert pr["pruned"]["disabled_ids"] == [m_old["memory_id"]]
        assert d.expert_memory.get_memory(m_old["memory_id"])["status"] == "disabled"
        assert d.expert_memory.get_memory(m_new["memory_id"])["status"] == "active"

        # Live stale_memories_count in /api/evolution immediately drops to 0 after pruning!
        code_evo, evo_after = _req(port, "GET", "/api/evolution?model_family=ergo&tenant_id=matrix")
        assert code_evo == 200 and evo_after["stale_memories_count"] == 0

        # Overview includes S4.4 War-Room fields
        code_ov, ov = _req(port, "GET", "/api/overview")
        assert code_ov == 200
        assert "router_stats" in ov["evolution"] and "runtime_adapters" in ov["evolution"]
        assert ov["evolution"]["router_stats"]["windows"] == 1
    finally:
        srv.shutdown()
        srv.server_close()
        d.close()
