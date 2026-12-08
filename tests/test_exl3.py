"""Comprehensive tests for Mirage Native EXL3 Engine, Watchdog Recipe Isolation, and `mirage-ctl`.

Verifies:
1. Bit-exact parity between C++20/CUDA `exl3_core.cuh` binary (`--json-golden`) and Python `miraged.exl3`
2. Zero-copy safetensors header inspection & Hadamard-128 alignment validation + TP4 manifest packing
3. 4× DGX Spark 512 GB UMA Rule-H giant-model planner (1.1T raw refused vs EXL3 3.08/2.50 bpw admitted)
4. Watchdog strict `recipe_id` isolation across model switches (FP8 <-> NVFP4 never mixes baselines)
   and clean skip of drafter evolution when a standalone EXL3 model has no drafter
5. End-to-end HTTP API, `mirage-ctl` (`ps`, `ls`, `exl3 plan/inspect/pack`), real CPU/freq/disk snapshot,
   and zero undownloaded phantom models seeded by default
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
from miraged.exl3 import (
    Exl3Error,
    create_synthetic_exl3_checkpoint,
    decode_codebook,
    estimate_giant_model_fit,
    f32_to_fp16_bits,
    fwht128,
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
                "cpu": {"jiffies_total": 1000, "jiffies_idle": 800, "load1": 1.0, "freq_avg_mhz": 2500.0, "freq_max_mhz": 3900.0, "cores": 20},
                "mem": {"MemTotal": 128 * 1024**3, "MemAvailable": 32 * 1024**3},
                "disk": {"/": {"total": 3700 * 1024**3, "free": 2400 * 1024**3}},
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

    run_res = subprocess.run([str(bin_path)], capture_output=True, text=True)
    assert run_res.returncode == 0, f"C++ test failed:\n{run_res.stdout}\n{run_res.stderr}"
    assert "ALL PASS (0 failures)" in run_res.stdout

    golden_res = subprocess.run([str(bin_path), "--json-golden"], capture_output=True, text=True, check=True)
    golden = json.loads(golden_res.stdout)

    for cb_name, entries in golden["codebooks"].items():
        for entry in entries:
            s = int(entry["s"])
            py_f = decode_codebook(s, cb_name)
            py_h = f32_to_fp16_bits(py_f)
            assert py_h == int(entry["h"]), f"codebook {cb_name} state {s}: py fp16={py_h} != cpp fp16={entry['h']}"
            assert math.isclose(py_f, float(entry["f"]), rel_tol=1e-6, abs_tol=1e-7)

    py_vec = [math.sin(i * 0.13) for i in range(128)]
    py_fwht = fwht128(py_vec)
    for idx, cpp_val in enumerate(golden["fwht128_head"]):
        assert math.isclose(py_fwht[idx], float(cpp_val), rel_tol=1e-5, abs_tol=1e-5)

    words = [(i * 4099 + 17) & 0xFFFF for i in range(48)]
    py_tile = unpack_trellis_tile(words, 6, "mul1")
    for idx, cpp_val in enumerate(golden["tile_mul1_k3_head"]):
        assert f32_to_fp16_bits(py_tile[idx]) == f32_to_fp16_bits(float(cpp_val))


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

    with pytest.raises(Exl3Error, match="multiples of 128"):
        create_synthetic_exl3_checkpoint(
            tmp_path / "bad_align",
            layers_spec=[("model.layers.0.bad", 192, 128, 3.0)],
        )


# ---------------------------------------------------------------------------
# 3. 4× DGX Spark 512 GB Giant-Model Rule-H Admission & Decode Speed
# ---------------------------------------------------------------------------

def test_giant_model_4spark_rule_h_fit():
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
# 4. Watchdog Recipe Isolation Across Model Switches & Standalone EXL3 Skip
# ---------------------------------------------------------------------------

def test_watchdog_recipe_isolation_on_model_switch(tmp_path):
    daemon, _fake, clock, cluster = _make_env(tmp_path, active_recipe_id="glm53-fp8")
    try:
        # Promote a new drafter on glm53-fp8 so a 24h soaking watchdog starts for recipe_id='glm53-fp8'
        cand = daemon.models.register_artifact(
            kind="drafter",
            name="glm53-dflash2-v2",
            source_uri="local:///tmp/dflash2-v2",
            revision="v2",
            sha256="b" * 64,
            size_bytes=2 * (1024 ** 3),
            hosts=cluster["host_names"],
            acceptance_status="verified",
        )
        run = daemon.evolution.create_run(
            model_family="glm53_flash",
            recipe_id="glm53-fp8",
            tenant_id="shared",
            baseline_drafter_id="art-glm53-dflash2",
            trigger_reason="test",
            train_tokens=200_000,
        )
        daemon.evolution.evaluate_paired_replay(
            run["run_id"],
            candidate_drafter_id=cand["artifact_id"],
            candidate_sha=cand["sha256"],
            baseline_sha="glm53-dflash2-w4a16",
            target_bit_identical=True,
            rank_identical=True,
            drafter_reserve_bytes=2_000_000_000,
            pinned_reserve_bytes=2_649_623_144,
            heldout_net_gain_pct=4.0,
            heldout_se_pct=0.5,
            heldout_anchors=64,
            general_slice_deltas_pct={"code": 2.0},
        )
        promo = daemon.evolution.promote_run(run["run_id"], baseline_tau=4.5, baseline_tok_s=60.0)
        wid = promo["watchdog"]["watchdog_id"]

        # Switch active recipe to glm53-nvfp4-2x1m (same family, different precision baseline!)
        nvfp4_rcp = daemon.models.get_recipe("glm53-nvfp4-2x1m")
        res_other = daemon.evo_scheduler.tick(
            active_recipe=nvfp4_rcp,
            idle_minutes=0.0,
            in_flight=0,
            intake_connections=0,
            max_board_c=55.0,
            live_spec_tau=2.0,  # would trigger rollback if fed into FP8 watchdog!
            live_decode_tok_s=82.0,
        )
        assert not any(a["action"] == "watchdog_fed" for a in res_other["actions"])
        assert daemon.evolution.get_watchdog(wid)["state"] == "soaking"
        assert len(daemon.evolution.get_watchdog(wid)["samples"]) == 0

        # Switching back to glm53-fp8 resumes feeding the exact matching FP8 watchdog
        fp8_rcp = daemon.models.get_recipe("glm53-fp8")
        res_same = daemon.evo_scheduler.tick(
            active_recipe=fp8_rcp,
            idle_minutes=0.0,
            in_flight=0,
            intake_connections=0,
            max_board_c=55.0,
            live_spec_tau=4.6,
            live_decode_tok_s=61.0,
        )
        assert any(a["action"] == "watchdog_fed" for a in res_same["actions"])
        assert len(daemon.evolution.get_watchdog(wid)["samples"]) == 1

        # A standalone EXL3 model without a drafter safely skips drafter evolution scheduling
        exl_art = daemon.models.register_artifact(
            kind="exl3_weights",
            name="Standalone EXL3 Model",
            source_uri="local:///tmp/standalone-exl3",
            revision="v1",
            sha256="c" * 64,
            size_bytes=300 * (1024 ** 3),
            hosts=cluster["host_names"],
            acceptance_status="verified",
        )
        standalone = daemon.models.save_recipe(
            recipe_id="standalone-exl3",
            label="Standalone EXL3",
            model_family="standalone",
            served_model="standalone-exl3",
            base_artifact_id=exl_art["artifact_id"],
            deploy={"kind": "containers", "hosts": cluster["host_names"], "containers": [f"exl-r{r}" for r in range(4)]},
            runtime_profile={"world_size": 4, "format": "exl3", "weights_per_rank_gib": 75.0, "max_context": 131072, "slots": 1},
            status="active",
        )
        res_exl = daemon.evo_scheduler.tick(
            active_recipe=standalone,
            idle_minutes=120.0,
            in_flight=0,
            intake_connections=0,
            max_board_c=52.0,
        )
        assert res_exl["actions"] == []
    finally:
        daemon.close()


# ---------------------------------------------------------------------------
# 5. HTTP API + `mirage-ctl` (`ps`, `ls`, `exl3`) + Zero Phantom Models
# ---------------------------------------------------------------------------

def test_exl3_http_api_cli_and_telemetry_snapshot(tmp_path):
    daemon, _fake, clock, cluster = _make_env(tmp_path, active_recipe_id="glm53-fp8")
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
        # 1. Overview exposes ONLY the 4 real installed models + real CPU/freq/disk snapshot (zero effort_tiers)
        code, ov = _http_call(base, "GET", "/api/overview")
        assert code == 200
        assert "effort_tiers" not in ov
        assert {r["recipe_id"] for r in ov["recipes"]} == {
            "deepseek-v41-1017", "glm53-fp8", "glm53-nvfp4-2x1m", "glm53-fp8-lc1m"
        }
        h0 = ov["hosts"][0]
        assert h0["cpu"]["util_pct"] == 25.0
        assert h0["cpu"]["freq_avg_mhz"] == 2650.0
        assert h0["disk"]["root_free_gib"] == 2400.0
        assert h0["disk"]["root_total_gib"] == 3700.0

        # 2. EXL3 giant-model planner API
        code, est = _http_call(
            base,
            "POST",
            "/api/exl3/estimate",
            {"total_params_b": 1100.0, "active_params_b": 55.0, "expert_bpw": 3.08, "dense_bpw": 4.0},
        )
        assert code == 200
        assert est["estimate"]["admitted"] is True

        # 3. Synthetic EXL3 checkpoint -> inspect API -> pack async job -> verified artifacts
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

        # 4. `mirage-ctl` concise commands (`ps`, `ls`, `exl3 plan/inspect`)
        assert run_cli(["--hub", base, "ps"]) == 0
        assert run_cli(["--hub", base, "ls"]) == 0
        assert run_cli(["--hub", base, "exl3", "inspect", str(ckpt_dir)]) == 0
        assert run_cli(["--hub", base, "exl3", "plan", "--params-b", "1100", "--expert-bpw", "3.08"]) == 0
    finally:
        srv.shutdown()
        srv.server_close()
        daemon.close()
