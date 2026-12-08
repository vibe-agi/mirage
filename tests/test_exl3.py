"""Comprehensive tests for Mirage Native EXL3 Engine + Effort-Bound Precision Tiering.

Verifies:
1. Bit-exact parity between C++20/CUDA `exl3_core.cuh` binary (`--json-golden`) and Python `miraged.exl3`
2. Zero-copy safetensors header inspection & Hadamard-128 alignment validation
3. 4× DGX Spark 512 GB UMA Rule-H giant-model admission (1.1T Ergo raw refused vs EXL3 3.08/3.50 bpw admitted)
4. Effort-bound precision tiering (`max=full`, `xhigh=EXL3 4bpw`, `high=NVFP4`, `low=EXL3 3bpw`) + giant model tiers
5. Multi-tenant Bearer-token effort overrides + unified private LoRA drafter route headers
6. End-to-end HTTP API, CLI, and async `exl3_pack` job registering verified `exl3_weights` + `rank_package` artifacts
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TP4_DIR = REPO_ROOT / "runtime" / "experiments" / "deepseek_v41" / "tp4"
EXL3_DIR = REPO_ROOT / "runtime" / "experiments" / "exl3"
if str(TP4_DIR) not in sys.path:
    sys.path.insert(0, str(TP4_DIR))

from miraged.cli import run_cli
from miraged.config import load_cluster
from miraged.daemon import MirageDaemon
from miraged.effort_tiers import EffortTierError
from miraged.exl3 import (
    Exl3Error,
    create_synthetic_exl3_checkpoint,
    decode_codebook,
    estimate_giant_model_fit,
    f32_to_fp16_bits,
    fwht128,
    inspect_exl3_dir,
    pack_exl3_tp4_manifest,
    unpack_trellis_tile,
)
from miraged.http_api import make_server
from miraged.runtime import FakeCluster

CLUSTER_JSON = str(TP4_DIR / "ops" / "cluster.ours.json")


class FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> float:
        self.t += seconds
        return self.t


def _make_env(tmp_path: Path, active_recipe_id: str = "glm53-fp8"):
    cluster = load_cluster(CLUSTER_JSON)
    clock = FakeClock()
    seed = MirageDaemon(
        cluster=cluster,
        db_path=str(tmp_path / "seed.db"),
        log_dir=str(tmp_path / "seed_logs"),
        collect=False,
        control_enabled=False,
        clock=clock,
        start_background=False,
    )
    recipes = seed.models.list_recipes()
    seed.close()

    fake = FakeCluster(cluster, recipes, active_recipe_id=active_recipe_id)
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
        clock=clock,
        start_background=False,
    )
    for h in cluster["hosts"]:
        host = h["host"]
        cs = {c: {"state": st, "status": st} for (ch, c), st in fake.containers.items() if ch == host}
        units = {u: {"active": st, "sub": st} for u, st in fake.units.items()} if host == cluster["frontend_host"] else {}
        daemon.ingest_host_sample(
            host,
            {
                "ts": clock(),
                "host": host,
                "uptime_s": 7200.0,
                "gpu": {"temperature.gpu": 52.0, "power.draw": 40.0, "clocks.sm": 2418.0, "utilization.gpu": 10.0},
                "governor": {"cap_mhz": 2418, "ceil_mhz": 2418, "board_c": 54.0, "reason": "nominal"},
                "temps": {"zone0": 54.0},
                "cpu": {"jiffies_total": 1000, "jiffies_idle": 800, "load1": 1.0},
                "mem": {"MemTotal": 128 * 1024**3, "MemAvailable": 32 * 1024**3},
                "containers": cs,
                "units": units,
                "gpu_lock": {"present": True, "locked": False},
            },
        )
    return daemon, fake, clock, cluster


def _http_call(base: str, method: str, path: str, body: dict | None = None):
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
        headers["X-Mirage-Control"] = "1"
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# 1. Bit-Exact C++20 <-> Python Parity
# ---------------------------------------------------------------------------

def test_cpp_python_exl3_bit_exact_parity(tmp_path):
    bin_path = tmp_path / "exl3_test_bin"
    compile_res = subprocess.run(
        ["g++", "-O3", "-std=c++20", "-Wall", "-Wextra", str(EXL3_DIR / "exl3_test.cpp"), "-o", str(bin_path), "-lm"],
        capture_output=True,
        text=True,
    )
    assert compile_res.returncode == 0, f"g++ failed: {compile_res.stderr}"

    # Run full C++ test suite
    run_res = subprocess.run([str(bin_path)], capture_output=True, text=True)
    assert run_res.returncode == 0, f"C++ test failed:\n{run_res.stdout}\n{run_res.stderr}"
    assert "ALL PASS (0 failures)" in run_res.stdout

    # Pull golden vectors from C++ binary and cross-verify against Python bit-for-bit
    golden_res = subprocess.run([str(bin_path), "--json-golden"], capture_output=True, text=True, check=True)
    golden = json.loads(golden_res.stdout)

    for cb_name, entries in golden["codebooks"].items():
        for entry in entries:
            s = int(entry["s"])
            py_f = decode_codebook(s, cb_name)
            py_h = f32_to_fp16_bits(py_f)
            assert py_h == int(entry["h"]), f"codebook {cb_name} state {s}: py fp16={py_h} != cpp fp16={entry['h']}"
            assert math.isclose(py_f, float(entry["f"]), rel_tol=1e-6, abs_tol=1e-7)

    # Golden FWHT-128 parity
    py_vec = [math.sin(i * 0.13) for i in range(128)]
    py_fwht = fwht128(py_vec)
    for idx, cpp_val in enumerate(golden["fwht128_head"]):
        assert math.isclose(py_fwht[idx], float(cpp_val), rel_tol=1e-5, abs_tol=1e-5), (
            f"FWHT-128[{idx}]: py={py_fwht[idx]} != cpp={cpp_val}"
        )

    # Golden circular 16x16 trellis unpack at K=3.0 (bpw_x2=6, 48 words) with MUL1
    words = [(i * 4099 + 17) & 0xFFFF for i in range(48)]
    py_tile = unpack_trellis_tile(words, 6, "mul1")
    for idx, cpp_val in enumerate(golden["tile_mul1_k3_head"]):
        assert f32_to_fp16_bits(py_tile[idx]) == f32_to_fp16_bits(float(cpp_val)), (
            f"tile[{idx}]: py={py_tile[idx]} != cpp={cpp_val}"
        )


# ---------------------------------------------------------------------------
# 2. Streaming Safetensors Inspector, Alignment Checks & TP4 Manifest Packer
# ---------------------------------------------------------------------------

def test_exl3_inspect_and_tp4_manifest(tmp_path):
    for cb in ("mul1", "mcg", "3inst"):
        ckpt = tmp_path / f"ckpt_{cb}"
        info = create_synthetic_exl3_checkpoint(ckpt, model_type="ergo_moe", codebook=cb)
        assert info["quant_format"] == "exl3"
        assert info["primary_codebook"] == cb
        assert info["exl3_layer_count"] == 6
        assert info["unquantized_tensor_count"] == 1
        assert info["alignment_ok"] is True
        assert info["avg_dense_bpw"] > info["avg_expert_bpw"] > 2.5

        manifest = pack_exl3_tp4_manifest(
            ckpt,
            tmp_path / f"pack_{cb}",
            world_size=4,
            hosts=["spark-2a59", "spark-33bb", "spark-bc70", "spark-c4e4"],
        )
        assert manifest["world_size"] == 4
        assert manifest["primary_codebook"] == cb
        assert len(manifest["ranks"]) == 4
        assert all(rk["layer_count"] == 6 and rk["bytes"] > 0 for rk in manifest["ranks"])
        assert Path(manifest["manifest_path"]).is_file()
        assert len(manifest["manifest_sha256"]) == 64

    # Reject dimensions not divisible by Hadamard-128 block size
    with pytest.raises(Exl3Error, match="multiples of 128"):
        create_synthetic_exl3_checkpoint(
            tmp_path / "bad_align",
            layers_spec=[("model.layers.0.bad", 192, 128, 3.0)],
        )


# ---------------------------------------------------------------------------
# 3. 4× DGX Spark 512 GB Giant-Model Rule-H Admission & Decode Speed
# ---------------------------------------------------------------------------

def test_giant_model_4spark_rule_h_fit():
    # Raw 1.1T Ergo at MXFP4 (~4.5 bpw experts, 8 bpw dense) does NOT fit in 4× 128 GB UMA
    raw_fit = estimate_giant_model_fit(
        total_params_b=1100.0,
        active_params_b=55.0,
        expert_bpw=4.5,
        dense_bpw=8.0,
        embed_offload_nvme=False,
        kv_per_rank_gib=12.0,
    )
    assert raw_fit["admitted"] is False
    assert "REFUSED" in raw_fit["reason"]

    # EXL3 3.08 bpw experts (Max Tier) + NVMe embed offload DOES fit cleanly on 4× 128 GB Sparks!
    exl3_max = estimate_giant_model_fit(
        total_params_b=1100.0,
        active_params_b=55.0,
        expert_bpw=3.08,
        dense_bpw=4.0,
        embed_offload_nvme=True,
        kv_per_rank_gib=6.0,
        drafter_gib=0.0,
    )
    assert exl3_max["admitted"] is True
    assert exl3_max["min_headroom_gib"] >= 8.0
    assert exl3_max["est_decode_tok_s"] >= 25.0

    # EXL3 2.50 bpw experts (XHigh 1M-Context Tier + Drafter) fits with extra KV headroom & faster decode!
    exl3_xhigh = estimate_giant_model_fit(
        total_params_b=1100.0,
        active_params_b=55.0,
        expert_bpw=2.50,
        dense_bpw=4.0,
        embed_offload_nvme=True,
        kv_per_rank_gib=16.0,
        drafter_gib=2.0,
    )
    assert exl3_xhigh["admitted"] is True
    assert exl3_xhigh["min_headroom_gib"] >= 8.0
    assert exl3_max["weights_per_rank_gib"] > exl3_xhigh["weights_per_rank_gib"]
    assert exl3_max["est_decode_tok_s"] < exl3_xhigh["est_decode_tok_s"]


# ---------------------------------------------------------------------------
# 4. Effort-Bound Precision Tiering + Multi-Tenant Overrides + Co-Residency
# ---------------------------------------------------------------------------

def test_effort_tier_routing_and_tenant_overrides(tmp_path):
    daemon, fake, clock, cluster = _make_env(tmp_path, active_recipe_id="glm53-fp8")
    try:
        # Verify NO undownloaded/phantom models (ergo_1t / glm53-exl3-*) are seeded by default!
        seeded_ids = {r["recipe_id"] for r in daemon.models.list_recipes()}
        assert seeded_ids == {"deepseek-v41-1017", "glm53-fp8", "glm53-nvfp4-2x1m", "glm53-fp8-lc1m"}

        # Default GLM-5.3 tiers bind cleanly to real installed FP8 & NVFP4 recipes
        glm_tiers = daemon.effort.list_tiers(model_family="glm53_flash")
        assert [t["effort_level"] for t in glm_tiers] == ["low", "medium", "high", "xhigh", "max"]
        assert glm_tiers[-1]["recipe_id"] == "glm53-fp8"
        assert glm_tiers[-1]["precision_mode"] == "full"
        assert glm_tiers[-2]["recipe_id"] == "glm53-nvfp4-2x1m"
        assert glm_tiers[-2]["precision_mode"] == "nvfp4"

        # Dynamically register a real EXL3 artifact + recipe (as operator would after local quant/download)
        exl3_art = daemon.models.register_artifact(
            kind="exl3_weights",
            name="GLM-5.3 EXL3-4.0bpw (MUL1)",
            source_uri="local:///home/null/glm-native/exl3-4bpw",
            revision="v1",
            sha256="e" * 64,
            size_bytes=168 * (1024 ** 3),
            hosts=cluster["host_names"],
            acceptance_status="verified",
        )
        daemon.models.save_recipe(
            recipe_id="glm53-exl3-xhigh",
            label="GLM-5.3 EXL3 4.0bpw",
            model_family="glm53_flash",
            served_model="red-snow-5.3-flash-exl3",
            base_artifact_id=exl3_art["artifact_id"],
            deploy={
                "kind": "containers",
                "unit": None,
                "hosts": cluster["host_names"],
                "containers": [f"glm-exl3-r{r}" for r in range(4)],
                "health_mode": "prometheus",
                "health_path": "/health",
                "metrics_path": "/metrics",
            },
            runtime_profile={
                "world_size": 4,
                "format": "exl3",
                "bpw": 4.0,
                "max_context": 1048576,
                "slots": 2,
                "weights_per_rank_gib": 42.0,
                "kv_per_slot_1m_gib": 12.55,
                "drafter_gib": 1.8,
                "adapter_bank_gib": 0.5,
                "workspace_gib": 4.5,
                "rank0_extra_gib": 3.0,
                "os_baseline_gib": 8.0,
                "mem_floor_gib": 8.0,
            },
            status="active",
        )
        daemon.effort.upsert_tier(
            model_family="glm53_flash",
            effort_level="xhigh",
            recipe_id="glm53-exl3-xhigh",
            precision_mode="exl3",
            bpw_target=4.0,
            thinking_budget=85,
            switch_policy="prefer_active_fallback",
        )

        # Active recipe is glm53-fp8: `max` routes direct, `xhigh` falls back zero-downtime
        r_max = daemon.resolve_effort_request(model_family="glm53_flash", effort="max")
        assert r_max["action"] == "route_direct"
        assert r_max["degraded"] is False
        assert r_max["precision_mode"] == "full"
        assert r_max["headers"]["X-Mirage-Precision-Tier"] == "full"
        assert r_max["headers"]["X-Mirage-Thinking-Budget"] == "100"

        r_xhigh_fb = daemon.resolve_effort_request(model_family="glm53_flash", effort="xhigh")
        assert r_xhigh_fb["action"] == "fallback_active"
        assert r_xhigh_fb["degraded"] is True
        assert r_xhigh_fb["target_recipe_id"] == "glm53-exl3-xhigh"
        assert r_xhigh_fb["served_recipe_id"] == "glm53-fp8"

        # When both FP8 and EXL3-4bpw are co-resident, BOTH `max` and `xhigh` route directly!
        r_xhigh_co = daemon.resolve_effort_request(
            model_family="glm53_flash",
            effort="xhigh",
            co_resident_recipe_ids=["glm53-fp8", "glm53-exl3-xhigh"],
        )
        assert r_xhigh_co["action"] == "route_direct"
        assert r_xhigh_co["served_recipe_id"] == "glm53-exl3-xhigh"
        assert r_xhigh_co["headers"]["X-Mirage-Precision-Tier"] == "exl3"
        assert r_xhigh_co["headers"]["X-Mirage-Bpw"] == "4.00"

        # Register tenants `zhangsan` (custom effort override: xhigh -> full FP8) and `lisi` (default EXL3 xhigh)
        daemon.tenants.register_tenant(
            tenant_id="zhangsan",
            label="Zhang San",
            raw_token="sk-zhangsan-effort-001",
            learning_mode="isolated",
            policy_overrides={"effort_tiers": {"glm53_flash": {"xhigh": "glm53-fp8"}}},
        )
        daemon.tenants.register_tenant(
            tenant_id="lisi",
            label="Li Si",
            raw_token="sk-lisi-effort-002",
            learning_mode="isolated",
        )
        # Attach a private LoRA drafter adapter to zhangsan to verify unified routing headers
        zs_lora = daemon.models.register_artifact(
            kind="drafter_adapter",
            name="zhangsan glm53 LoRA",
            source_uri="local:///tmp/zs-lora.bin",
            revision="v1",
            sha256="a" * 64,
            size_bytes=12_000_000,
            owner_tenant_id="zhangsan",
            acceptance_status="verified",
        )
        daemon.tenants.set_active_adapter("zhangsan", "glm53_flash", zs_lora["artifact_id"])

        rz = daemon.resolve_effort_request(
            model_family="glm53_flash",
            effort="xhigh",
            raw_token="sk-zhangsan-effort-001",
        )
        assert rz["source"] == "tenant_override:zhangsan"
        assert rz["target_recipe_id"] == "glm53-fp8"
        assert rz["action"] == "route_direct"
        assert rz["headers"]["X-Mirage-Tenant"] == "zhangsan"
        assert rz["headers"]["X-Mirage-Drafter-Adapter"] == zs_lora["artifact_id"]

        rl = daemon.resolve_effort_request(
            model_family="glm53_flash",
            effort="xhigh",
            raw_token="sk-lisi-effort-002",
        )
        assert rl["source"] == "global_tier"
        assert rl["target_recipe_id"] == "glm53-exl3-xhigh"
        assert rl["headers"]["X-Mirage-Tenant"] == "lisi"
        assert rl["headers"]["X-Mirage-Drafter-Adapter"] == "base"

        # Strict policy rejects non-resident recipe
        daemon.effort.upsert_tier(
            model_family="glm53_flash",
            effort_level="low",
            recipe_id="glm53-nvfp4-2x1m",
            precision_mode="nvfp4",
            bpw_target=4.0,
            thinking_budget=20,
            switch_policy="strict",
        )
        r_strict = daemon.resolve_effort_request(model_family="glm53_flash", effort="low")
        assert r_strict["action"] == "rejected_strict"

        # auto_switch queues an atomic recipe_switch job when allow_switch=True (switching to real glm53-nvfp4-2x1m)
        daemon.effort.upsert_tier(
            model_family="glm53_flash",
            effort_level="high",
            recipe_id="glm53-nvfp4-2x1m",
            precision_mode="nvfp4",
            bpw_target=4.0,
            thinking_budget=75,
            switch_policy="auto_switch",
        )
        daemon.jobs.start()
        r_sw = daemon.resolve_effort_request(
            model_family="glm53_flash",
            effort="high",
            allow_switch=True,
        )
        assert r_sw["action"] == "trigger_switch"
        assert r_sw["target_recipe_id"] == "glm53-nvfp4-2x1m"
        assert r_sw["switch_job"]["kind"] == "recipe_switch"

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            j = daemon.jobs.get(r_sw["switch_job"]["job_id"])
            if j["state"] in ("succeeded", "failed"):
                break
            time.sleep(0.02)
        assert daemon.jobs.get(r_sw["switch_job"]["job_id"])["state"] == "succeeded"
        assert daemon.detect_active_recipe()["recipe_id"] == "glm53-nvfp4-2x1m"

        # Invalid effort raises EffortTierError
        with pytest.raises(EffortTierError):
            daemon.resolve_effort_request(model_family="glm53_flash", effort="cosmic")
    finally:
        daemon.close()


# ---------------------------------------------------------------------------
# 5. HTTP API + CLI + Async `exl3_pack` Job End-to-End
# ---------------------------------------------------------------------------

def test_exl3_and_effort_http_api_and_cli(tmp_path):
    daemon, _fake, clock, cluster = _make_env(tmp_path, active_recipe_id="glm53-fp8")
    # Ingest a second sample with disk + CPU jiffies delta to verify HostDeriver snapshot fields
    clock.advance(10.0)
    daemon.ingest_host_sample(
        cluster["hosts"][0]["host"],
        {
            "ts": clock(),
            "host": cluster["hosts"][0]["host"],
            "uptime_s": 7210.0,
            "gpu": {"temperature.gpu": 53.0, "power.draw": 42.0, "clocks.sm": 2405.0, "utilization.gpu": 12.0},
            "governor": {"cap_mhz": 2418, "ceil_mhz": 2418, "board_c": 55.0, "reason": "nominal"},
            "temps": {"zone0": 55.0},
            "cpu": {"jiffies_total": 1200, "jiffies_idle": 950, "load1": 1.4, "freq_avg_mhz": 2650.0, "freq_max_mhz": 3900.0, "cores": 20},
            "mem": {"MemTotal": 128 * 1024**3, "MemAvailable": 33 * 1024**3},
            "disk": {"/": {"total": 3700 * 1024**3, "free": 2400 * 1024**3}},
        },
    )
    daemon.jobs.start()
    srv = make_server(daemon, "127.0.0.1", 0)
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    try:
        # 1. Overview includes effort_tiers + real CPU util/freq & Disk free/total per Spark
        code, ov = _http_call(base, "GET", "/api/overview")
        assert code == 200
        assert len(ov["effort_tiers"]) == 10  # 5 glm53_flash + 5 deepseek_v41 (zero phantom models)
        h0 = ov["hosts"][0]
        assert h0["cpu"]["util_pct"] == 25.0
        assert h0["cpu"]["freq_avg_mhz"] == 2650.0
        assert h0["disk"]["root_free_gib"] == 2400.0
        assert h0["disk"]["root_total_gib"] == 3700.0

        # 2. Effort tiers GET / resolve
        code, tiers = _http_call(base, "GET", "/api/effort/tiers?model_family=glm53_flash")
        assert code == 200
        assert len(tiers["tiers"]) == 5

        code, res = _http_call(
            base,
            "POST",
            "/api/effort/resolve",
            {"model_family": "glm53_flash", "effort": "max"},
        )
        assert code == 200
        assert res["route"]["action"] == "route_direct"
        assert res["route"]["precision_mode"] == "full"

        # 3. EXL3 giant-model estimator API
        code, est = _http_call(
            base,
            "POST",
            "/api/exl3/estimate",
            {"total_params_b": 1100.0, "active_params_b": 55.0, "expert_bpw": 3.08, "dense_bpw": 4.0},
        )
        assert code == 200
        assert est["estimate"]["admitted"] is True

        # 4. Create synthetic EXL3 checkpoint -> inspect API -> pack async job -> verify registered artifacts
        ckpt_dir = tmp_path / "synthetic_ergo_exl3"
        create_synthetic_exl3_checkpoint(ckpt_dir, model_type="ergo_moe", codebook="mul1")

        code, insp = _http_call(base, "POST", "/api/exl3/inspect", {"checkpoint_dir": str(ckpt_dir)})
        assert code == 200
        assert insp["inspection"]["alignment_ok"] is True
        assert insp["inspection"]["primary_codebook"] == "mul1"

        code, pack_resp = _http_call(
            base,
            "POST",
            "/api/exl3/pack",
            {"checkpoint_dir": str(ckpt_dir), "out_dir": str(tmp_path / "packed_out")},
        )
        assert code == 202
        jid = pack_resp["job"]["job_id"]
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            _, jdata = _http_call(base, "GET", f"/api/jobs/{jid}")
            if jdata["job"]["state"] in ("succeeded", "failed"):
                break
            time.sleep(0.02)
        assert jdata["job"]["state"] == "succeeded", jdata["job"]
        w_art = jdata["job"]["result"]["weights_artifact"]
        p_art = jdata["job"]["result"]["rank_package_artifact"]
        assert w_art["kind"] == "exl3_weights"
        assert w_art["acceptance_status"] == "verified"
        assert p_art["kind"] == "rank_package"
        assert p_art["acceptance_status"] == "verified"

        # 5. CLI smoke tests for effort & exl3 subcommands
        assert run_cli(["--hub", base, "effort", "list", "--family", "glm53_flash"]) == 0
        assert run_cli(["--hub", base, "effort", "resolve", "--family", "glm53_flash", "--effort", "xhigh"]) == 0
        assert run_cli(["--hub", base, "exl3", "inspect", str(ckpt_dir)]) == 0
        assert run_cli(["--hub", base, "exl3", "estimate", "--params-b", "1100", "--expert-bpw", "3.08"]) == 0
    finally:
        srv.shutdown()
        srv.server_close()
        daemon.close()
