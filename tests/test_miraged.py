"""Comprehensive offline unit & integration test suite for `miraged`.

Zero network/GPU dependency; runs in < 2 seconds on deterministic `FakeCluster` + loopback HTTPServer.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

TP4_DIR = Path(__file__).resolve().parents[1] / "runtime" / "experiments" / "deepseek_v41" / "tp4"
if str(TP4_DIR) not in sys.path:
    sys.path.insert(0, str(TP4_DIR))

from miraged.autorestore import decide_target
from miraged.cli import run_cli
from miraged.config import load_cluster
from miraged.daemon import MirageDaemon
from miraged.evolution import EvolutionError, deterministic_split
from miraged.gates import GateError
from miraged.http_api import make_server
from miraged.leases import KIND_PRIORITY, LeaseError
from miraged.models import ModelRegistryError
from miraged.runtime import FakeCluster, RuntimeSwitchError
from miraged.telemetry import HostDeriver, evaluate_alerts, extract_prometheus_serving, parse_prometheus

CLUSTER_JSON = str(TP4_DIR / "ops" / "cluster.ours.json")


class FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> float:
        self.t += seconds
        return self.t


@pytest.fixture()
def env(tmp_path):
    cluster = load_cluster(CLUSTER_JSON)
    clock = FakeClock()
    # Build initial recipe list for FakeCluster
    seed_daemon = MirageDaemon(
        cluster=cluster,
        db_path=str(tmp_path / "seed.db"),
        log_dir=str(tmp_path / "seed_logs"),
        collect=False,
        control_enabled=False,
        clock=clock,
        start_background=False,
    )
    recipes = seed_daemon.models.list_recipes()
    seed_daemon.close()

    fake = FakeCluster(cluster, recipes, active_recipe_id="deepseek-v41-1017")
    daemon = MirageDaemon(
        cluster=cluster,
        db_path=str(tmp_path / "miraged.db"),
        log_dir=str(tmp_path / "logs"),
        interval_s=0.1,
        collect=True,
        control_enabled=True,
        remote_fn=fake.remote,
        http_fn=fake.http,
        sleep_fn=lambda _s: None,
        clock=clock,
        start_background=False,
    )
    # Seed initial host container probe snapshot matching FakeCluster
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
                "gpu": {"temperature.gpu": 52.0, "power.draw": 40.0, "clocks.sm": 2418.0, "utilization.gpu": 15.0},
                "governor": {"cap_mhz": 2418, "ceil_mhz": 2418, "board_c": 54.0, "reason": "nominal"},
                "temps": {"zone0": 54.0, "nic.enp1s0f0np0": 48.0},
                "cpu": {"jiffies_total": 1000, "jiffies_idle": 800, "load1": 1.2},
                "mem": {"MemTotal": 128 * 1024**3, "MemAvailable": 30 * 1024**3},
                "containers": cs,
                "units": units,
                "gpu_lock": {"present": True, "locked": False},
            },
        )
    daemon.health.poll_once()
    yield daemon, fake, clock, cluster
    daemon.close()


# ---- 1. Leases, Priority Preemption, T_CEIL Give-Back & Desired Serving ----

def test_lease_priority_preemption_and_t_ceil_giveback(env):
    daemon, _fake, clock, _cluster = env
    givebacks: list[str] = []
    preempted_ids: list[str] = []
    daemon.leases._on_governor_giveback = lambda l: (givebacks.append(l["lease_id"]) or True)
    daemon.leases._on_preempt = lambda l, _r: preempted_ids.append(l["lease_id"])

    # Invalid T_CEIL rejected fail-closed
    with pytest.raises(LeaseError):
        daemon.leases.acquire(kind="GATE_WINDOW", owner="bad", reason="bad ceil", t_ceil_mhz=1800)

    # Low-priority IDLE_EVOLUTION acquires lease
    evo = daemon.leases.acquire(kind="IDLE_EVOLUTION", owner="evo-1", reason="drafter train", ttl_s=120, t_ceil_mhz=2000)
    assert evo["state"] == "active"
    assert not evo["t_ceil_restored"]

    # Equal/lower priority blocked
    with pytest.raises(LeaseError) as ei:
        daemon.leases.acquire(kind="IDLE_EVOLUTION", owner="evo-2", reason="dup")
    assert ei.value.status_code == 409

    # Higher priority OPERATOR_SWITCH requests graceful preemption
    with pytest.raises(LeaseError) as ei:
        daemon.leases.acquire(kind="OPERATOR_SWITCH", owner="op-1", reason="switch", preempt_grace_s=20.0)
    assert ei.value.status_code == 409
    assert evo["lease_id"] in preempted_ids
    assert daemon.leases.get(evo["lease_id"])["state"] == "preempting"

    # Once grace expires, stale expiry completes preemption AND triggers T_CEIL give-back
    clock.advance(25.0)
    op = daemon.leases.acquire(kind="OPERATOR_SWITCH", owner="op-1", reason="switch", ttl_s=60.0)
    assert op["state"] == "active"
    assert daemon.leases.get(evo["lease_id"])["state"] == "preempted"
    assert daemon.leases.get(evo["lease_id"])["t_ceil_restored"] is True
    assert evo["lease_id"] in givebacks

    # Failed T_CEIL give-back fails closed for next acquirer
    daemon.leases.release(op["lease_id"], actor="op-1")
    daemon.leases._on_governor_giveback = lambda _l: False
    g = daemon.leases.acquire(kind="GATE_WINDOW", owner="coolidle", reason="win", t_ceil_mhz=2000)
    daemon.leases.release(g["lease_id"], actor="coolidle")
    with pytest.raises(LeaseError, match="governor give-back"):
        daemon.leases.acquire(kind="PACK_BUILD", owner="pack", reason="blocked")

    # Once governor restore succeeds again, acquisition unblocks
    daemon.leases._on_governor_giveback = lambda _l: True
    p = daemon.leases.acquire(kind="PACK_BUILD", owner="pack", reason="unblocked")
    assert p["state"] == "active"


# ---- 2. Model Registry: Incremental SHA256 Acceptance & Rule-H Admission ----

def test_incremental_acceptance_and_rule_h_admission(env):
    daemon, _fake, _clock, cluster = env

    # Register and verify a base checkpoint
    a1 = daemon.models.register_artifact(
        kind="base_weights",
        name="TestModel FP8",
        source_uri="hf://org/test-fp8",
        revision="rev1",
        sha256="a" * 64,
        size_bytes=300 * 1024**3,
        hosts=cluster["host_names"],
    )
    assert a1["acceptance_status"] == "unverified"

    # Digest mismatch -> fail-closed invalidated
    bad = daemon.models.verify_artifact(a1["artifact_id"], observed_sha256="b" * 64, hosts=cluster["host_names"])
    assert bad["acceptance_status"] == "invalidated"

    # Matching digest -> verified
    ok = daemon.models.verify_artifact(a1["artifact_id"], observed_sha256="a" * 64, hosts=cluster["host_names"])
    assert ok["acceptance_status"] == "verified"

    # New artifact with identical (kind, sha256) automatically reuses verified acceptance (AGENTS.md)
    a2 = daemon.models.register_artifact(
        kind="base_weights",
        name="TestModel FP8 (new runtime config)",
        source_uri="hf://org/test-fp8",
        revision="rev1",
        sha256="a" * 64,
        size_bytes=300 * 1024**3,
    )
    assert a2["acceptance_status"] == "verified"
    assert a2["provenance"]["reused_acceptance_from"] == a1["artifact_id"]

    # Seeded real recipes all pass Rule-H
    for rid in ("deepseek-v41-1017", "glm53-fp8", "glm53-nvfp4-2x1m", "glm53-fp8-lc1m"):
        rcp = daemon.models.get_recipe(rid)
        assert rcp is not None
        assert rcp["admission"]["admitted"] is True, rid

    # Impossible 2x1M FP8 recipe (2 slots * 18.48 GiB KV + 72 GiB weights > 128 - 8) blocked by Rule-H
    impossible = daemon.models.save_recipe(
        label="Impossible FP8 2x1M",
        model_family="glm53_flash",
        served_model="red-snow-5.3-flash-fp8",
        base_artifact_id="art-glm53-fp8-base",
        deploy={"kind": "containers", "hosts": cluster["host_names"], "containers": [f"bad-r{i}" for i in range(4)]},
        runtime_profile={
            "world_size": 4,
            "max_context": 1048576,
            "slots": 2,
            "weights_per_rank_gib": 72.0,
            "kv_per_slot_1m_gib": 18.48,
            "drafter_gib": 1.8,
            "workspace_gib": 4.5,
            "rank0_extra_gib": 4.0,
            "os_baseline_gib": 8.0,
            "mem_floor_gib": 8.0,
        },
    )
    assert impossible["admission"]["admitted"] is False
    with pytest.raises(ValueError, match="Rule-H REFUSED"):
        daemon.activate_recipe(impossible["recipe_id"])


# ---- 3. Atomic Multi-Spark Recipe Switching & Automatic Rollback ----

def test_recipe_activation_and_automatic_rollback(env):
    daemon, fake, _clock, _cluster = env
    daemon.jobs.start()

    # 3a. Successful switch deepseek-v41-1017 -> glm53-fp8
    job = daemon.activate_recipe("glm53-fp8", actor="tester")
    deadline = time.time() + 5.0
    while time.time() < deadline:
        cur = daemon.jobs.get(job["job_id"])
        if cur["state"] in ("succeeded", "failed"):
            break
        time.sleep(0.05)
    cur = daemon.jobs.get(job["job_id"])
    assert cur["state"] == "succeeded", cur
    assert fake.active_recipe()["recipe_id"] == "glm53-fp8"
    assert daemon.leases.get_desired_serving()["recipe_id"] == "glm53-fp8"
    assert daemon.leases.current() is None  # lease released cleanly on job finish

    # 3b. Failing target health triggers automatic rollback to glm53-fp8
    fake.fail_health_for.add("glm53-nvfp4-2x1m")
    # Make target timeout short for fast rollback test
    daemon.models.update_recipe_component("glm53-nvfp4-2x1m", deploy_patch={"start_timeout_s": 0.05})
    daemon.runtime.clock = time.time  # use wall clock so short timeout expires immediately
    job2 = daemon.activate_recipe("glm53-nvfp4-2x1m", actor="tester")
    deadline = time.time() + 5.0
    while time.time() < deadline:
        cur2 = daemon.jobs.get(job2["job_id"])
        if cur2["state"] in ("succeeded", "failed"):
            break
        time.sleep(0.05)
    cur2 = daemon.jobs.get(job2["job_id"])
    assert cur2["state"] == "failed"
    assert "rolled back to glm53-fp8" in (cur2["error"] or "")
    assert fake.active_recipe()["recipe_id"] == "glm53-fp8"
    # Desired serving stays on last healthy recipe
    assert daemon.leases.get_desired_serving()["recipe_id"] == "glm53-fp8"


# ---- 4. Active Priority Preemption Inside JobEngine ----

def test_higher_priority_gpu_job_preempts_idle_evolution_job(env):
    daemon, _fake, _clock, _cluster = env
    evo_started = threading.Event()
    evo_preempted = threading.Event()
    op_ran = threading.Event()

    def slow_evo(_job, ctx):
        evo_started.set()
        for _ in range(100):
            if ctx.preempted:
                evo_preempted.set()
                return {"checkpoint_flushed": True}
            time.sleep(0.02)
        return {"finished": True}

    def fast_gate(_job, _ctx):
        op_ran.set()
        return {"gate_ok": True}

    daemon.jobs.register_handler("evo_train", slow_evo)
    daemon.jobs.register_handler("gate_window", fast_gate)
    daemon.jobs.start()

    j_evo = daemon.jobs.submit(kind="evo_train", title="Idle DSpark train", requires_gpu=True)
    assert evo_started.wait(timeout=3.0)

    # Submit higher-priority GATE_WINDOW job -> must actively preempt running IDLE_EVOLUTION job!
    j_gate = daemon.jobs.submit(kind="gate_window", title="Urgent Gate", requires_gpu=True)
    assert evo_preempted.wait(timeout=3.0)
    assert op_ran.wait(timeout=3.0)

    deadline = time.time() + 3.0
    while time.time() < deadline:
        if daemon.jobs.get(j_evo["job_id"])["state"] == "preempted" and daemon.jobs.get(j_gate["job_id"])["state"] == "succeeded":
            break
        time.sleep(0.02)
    assert daemon.jobs.get(j_evo["job_id"])["state"] == "preempted"
    assert daemon.jobs.get(j_gate["job_id"])["state"] == "succeeded"


# ---- 5. Fail-Closed Gate Engine ----

def test_gate_engine_fail_closed_guards(env):
    daemon, _fake, _clock, _cluster = env

    # Clock invalid downgrades KEEP -> INCONCLUSIVE automatically
    g_bad = daemon.gates.record_verdict(
        recipe_id="glm53-fp8",
        gate_suite="glm_coolidle",
        candidate_sha="abc",
        baseline_sha="def",
        verdict="KEEP",
        sub_gates={"L": {"status": "PASS"}},
        clock_valid=False,
        twin_verified=True,
    )
    assert g_bad["verdict"] == "INCONCLUSIVE"
    ok, _why = daemon.gates.check_promotable(g_bad["gate_id"], require_approval=False)
    assert ok is False

    # Valid KEEP without approval cannot promote until approved
    g_ok = daemon.gates.record_verdict(
        recipe_id="glm53-fp8",
        gate_suite="glm_coolidle",
        candidate_sha="abc",
        baseline_sha="def",
        verdict="KEEP",
        sub_gates={"E": {"status": "PASS"}, "L": {"status": "PASS"}},
        t_ceil_mhz=2000,
        clock_valid=True,
        twin_verified=True,
    )
    ok, why = daemon.gates.check_promotable(g_ok["gate_id"], require_approval=True)
    assert ok is False and "approval" in why
    daemon.gates.approve(g_ok["gate_id"], actor="operator")
    ok, _ = daemon.gates.check_promotable(g_ok["gate_id"], require_approval=True)
    assert ok is True


# ---- 6. Self-Evolving Drafter OS: 85/15 Split, Replay Buffer, Double-Exam, Watchdog & Lockout ----

def test_evolution_full_lifecycle_and_watchdog_rollback_lockout(env):
    daemon, _fake, clock, cluster = env

    # Ingest 40 sessions across 2 domains (deterministic 85/15 split, zero leakage)
    for i in range(40):
        dom = "code" if i < 30 else "docs"
        res = daemon.evolution.ingest_sample(
            session_id=f"sess-{i}",
            model_family="deepseek_v41",
            domain_tag=dom,
            prompt_tokens=1000,
            generated_tokens=10_000,
            verify_steps=2000,
            accepted_tokens=8400,
            rejected_positions=500 if i % 2 == 0 else 0,
            decode_tok_s=85.0,
        )
        assert res["split"] == deterministic_split(f"sess-{i}", 15)

    mix = daemon.evolution.select_training_mix("deepseek_v41", max_samples=10)
    assert mix["heldout_excluded"] is True
    assert mix["domain_counts"]["code"] <= 5  # 50% max_domain_share cap enforced

    # Trigger stays off while policy disabled, fires once enabled inside quiet window
    dec0 = daemon.evolution.evaluate_trigger(
        model_family="deepseek_v41", idle_minutes=45, in_flight=0, max_board_c=60, baseline_tau=4.5
    )
    assert dec0["should_trigger"] is False

    daemon.evolution.update_policy({"enabled": True, "any_hour_when_idle": True, "min_new_train_tokens": 50_000})
    dec1 = daemon.evolution.evaluate_trigger(
        model_family="deepseek_v41", idle_minutes=45, in_flight=0, max_board_c=60, baseline_tau=4.5
    )
    assert dec1["should_trigger"] is True

    # Register candidate drafter artifact
    cand = daemon.models.register_artifact(
        kind="drafter",
        name="DSpark H8 Evo-v1",
        source_uri="local:///home/null/tp4-dspark-evo1",
        revision="evo1",
        sha256="e" * 64,
        size_bytes=2_600_000_000,
        hosts=cluster["host_names"],
        acceptance_status="verified",
    )

    # Create run & fail double-exam if general guardrail regresses > 1%
    run_bad = daemon.evolution.create_run(
        model_family="deepseek_v41",
        recipe_id="deepseek-v41-1017",
        baseline_drafter_id="art-deepseek-dspark-h8",
        trigger_reason="test",
    )
    ev_bad = daemon.evolution.evaluate_paired_replay(
        run_bad["run_id"],
        candidate_drafter_id=cand["artifact_id"],
        candidate_sha="e" * 64,
        baseline_sha="base",
        target_bit_identical=True,
        rank_identical=True,
        drafter_reserve_bytes=2_600_000_000,
        pinned_reserve_bytes=2_649_623_144,
        heldout_net_gain_pct=5.2,
        heldout_se_pct=0.6,
        heldout_anchors=64,
        general_slice_deltas_pct={"code": 3.0, "chat": -1.8},  # breaches -1.0% guardrail!
    )
    assert ev_bad["state"] == "rejected"

    # Passing double-exam moves to awaiting_approval -> promote arms 24h watchdog
    run_ok = daemon.evolution.create_run(
        model_family="deepseek_v41",
        recipe_id="deepseek-v41-1017",
        baseline_drafter_id="art-deepseek-dspark-h8",
        trigger_reason="test",
    )
    ev_ok = daemon.evolution.evaluate_paired_replay(
        run_ok["run_id"],
        candidate_drafter_id=cand["artifact_id"],
        candidate_sha="e" * 64,
        baseline_sha="base",
        target_bit_identical=True,
        rank_identical=True,
        drafter_reserve_bytes=2_600_000_000,
        pinned_reserve_bytes=2_649_623_144,
        heldout_net_gain_pct=4.8,
        heldout_se_pct=0.5,
        heldout_anchors=64,
        general_slice_deltas_pct={"code": 2.1, "chat": -0.2},
    )
    assert ev_ok["state"] == "awaiting_approval"

    # Auto-promote blocked while require_manual_approval=True
    with pytest.raises(EvolutionError):
        daemon.evolution.promote_run(run_ok["run_id"], baseline_tau=4.5, baseline_tok_s=85.0, auto_policy=True)

    # Operator promotes -> recipe drafter updated + 24h watchdog armed
    promoted = daemon.evolution.promote_run(run_ok["run_id"], baseline_tau=4.5, baseline_tok_s=85.0, actor="operator")
    wd = promoted["watchdog"]
    assert wd["state"] == "soaking"
    assert daemon.models.get_recipe("deepseek-v41-1017")["drafter_artifact_id"] == cand["artifact_id"]

    # Live regression triggers automatic watchdog rollback + candidate lockout!
    daemon.evolution.update_policy({"watchdog_min_samples": 3})
    for _ in range(3):
        wd = daemon.evolution.observe_watchdog(wd["watchdog_id"], tau=4.1, decode_tok_s=74.0)
    assert wd["state"] == "rolled_back"
    assert daemon.models.get_recipe("deepseek-v41-1017")["drafter_artifact_id"] == "art-deepseek-dspark-h8"
    assert daemon.models.get_artifact(cand["artifact_id"])["acceptance_status"] == "invalidated"


# ---- 7. End-to-End HTTP API, SSE, CLI, Autorestore & UI Syntax ----

def test_http_api_sse_cli_and_autorestore(env):
    daemon, _fake, _clock, _cluster = env
    daemon.jobs.start()
    srv = make_server(daemon, "127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # Static SPA served cleanly
        with urllib.request.urlopen(base + "/", timeout=5) as r:
            assert r.status == 200
            html = r.read().decode("utf-8")
            assert "Mirage Studio" in html

        # OPTIONS denied fail-closed
        req_opt = urllib.request.Request(base + "/api/overview", method="OPTIONS")
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(req_opt, timeout=5)
        assert ei.value.code == 405

        # Write without X-Mirage-Control rejected (403)
        req_nohdr = urllib.request.Request(
            base + "/api/leases/acquire",
            data=b'{"kind":"PACK_BUILD","owner":"x","reason":"y"}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(req_nohdr, timeout=5)
        assert ei.value.code == 403

        # Overview + CLI status/recipes/download/lease roundtrip
        assert run_cli(["--hub", base, "status"]) == 0
        assert run_cli(["--hub", base, "recipes"]) == 0
        assert run_cli(["--hub", base, "download", "hf://test/model-1"]) == 0

        # SSE stream returns published events cleanly with once=1
        daemon.events.publish("test.ping", {"ok": True})
        with urllib.request.urlopen(base + "/api/events?since=0&once=1", timeout=5) as r:
            body = r.read().decode("utf-8")
            assert "event: test.ping" in body

        # Autorestore decision directly uses durable desired_serving intent
        ov = json.loads(urllib.request.urlopen(base + "/api/overview", timeout=5).read().decode("utf-8"))
        assert decide_target(ov)[0] is None  # unset -> noop

        req_int = urllib.request.Request(
            base + "/api/leases/intent",
            data=json.dumps({"recipe_id": "glm53-fp8", "reason": "operator choice"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Mirage-Control": "1"},
            method="PUT",
        )
        with urllib.request.urlopen(req_int, timeout=5) as r:
            assert r.status == 200
        ov2 = json.loads(urllib.request.urlopen(base + "/api/overview", timeout=5).read().decode("utf-8"))
        target, _why = decide_target(ov2)
        assert target == "glm53-fp8"
    finally:
        srv.shutdown()
        srv.server_close()


def test_telemetry_prometheus_alerts_and_ui_js_syntax():
    prom = (
        'mirage_num_running_reqs 2\n'
        'mirage_num_queue_reqs 1\n'
        'mirage_spec_accept_length 5.12\n'
        'mirage_token_usage 0.44\n'
        'mirage_generation_tokens_total{model_name="red-snow-5.3-flash-fp8"} 9000\n'
    )
    snap = extract_prometheus_serving(parse_prometheus(prom))
    assert snap["running"] == 2.0
    assert snap["spec_accept_length"] == 5.12
    assert snap["models"]["red-snow-5.3-flash-fp8"]["generated"] == 9000.0

    # Alert evaluator detects hot board & intake stall
    drv = HostDeriver("spark-2a59", 0)
    drv.ingest({
        "ts": 1000.0,
        "host": "spark-2a59",
        "uptime_s": 100.0,
        "gpu": {"temperature.gpu": 70.0},
        "governor": {"cap_mhz": 1800, "board_c": 86.0},
        "mem": {"MemTotal": 128 * 1024**3, "MemAvailable": 6 * 1024**3},
        "intake": {"connections": 3, "unread": 1, "oldest_s": 42.0},
    })
    alerts = evaluate_alerts([drv.snapshot(1005.0)], {"recipe_id": "glm53-fp8", "status": "ok"}, None)
    whats = " | ".join(a["what"] for a in alerts)
    assert "board temp" in whats and "throttling" in whats and "MemAvailable" in whats and "intake stall" in whats

    # Validate app.js parses cleanly under node --check if node is installed
    app_js = str(TP4_DIR / "miraged" / "ui" / "app.js")
    node = subprocess.run(["which", "node"], capture_output=True, text=True)
    if node.returncode == 0:
        chk = subprocess.run(["node", "--check", app_js], capture_output=True, text=True)
        assert chk.returncode == 0, chk.stderr


def test_http_full_route_matrix_and_rollups(env):
    daemon, _fake, clock, cluster = env
    daemon.jobs.start()
    # Add telemetry points & verify rollup + series query
    daemon.store.put_metrics(clock(), {"spark-2a59/gpu/temp_c": 55.0})
    clock.advance(60.0)
    daemon.store.put_metrics(clock(), {"spark-2a59/gpu/temp_c": 57.0})
    daemon.store.rollup_and_prune(clock())
    daemon.store.add_request(ts=clock(), recipe_id="deepseek-v41-1017", model="deepseek-v4.1-flash", status="ok", prompt_tokens=100, generated_tokens=50, decode_tok_s=88.0)

    srv = make_server(daemon, "127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"

    def call(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        headers = {"Accept": "application/json"}
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["X-Mirage-Control"] = "1"
        req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read().decode("utf-8"))

    try:
        assert call("GET", "/api/telemetry/names")[1]["names"]
        ser = call("GET", f"/api/telemetry/series?names=spark-2a59/gpu/temp_c&from={clock()-300}&to={clock()+60}")[1]
        assert len(ser["series"]["spark-2a59/gpu/temp_c"]) >= 2
        assert len(call("GET", "/api/telemetry/requests")[1]["requests"]) == 1
        assert "tokens" in call("GET", "/api/telemetry/tokens?hours=24")[1]

        # Register + verify candidate drafter over HTTP
        code, a = call("POST", "/api/artifacts", {
            "kind": "drafter",
            "name": "DSpark Evo HTTP",
            "source_uri": "local:///tmp/evo",
            "revision": "v2",
            "sha256": "c" * 64,
            "size_bytes": 2_000_000_000,
        })
        assert code == 201
        aid = a["artifact"]["artifact_id"]
        v = call("POST", f"/api/artifacts/{aid}/verify", {"observed_sha256": "c" * 64, "hosts": cluster["host_names"]})[1]
        assert v["artifact"]["acceptance_status"] == "verified"

        # Recipe admit + activate over HTTP
        adm = call("POST", "/api/recipes/glm53-fp8/admit", {})[1]
        assert adm["admission"]["admitted"] is True
        code, act = call("POST", "/api/recipes/glm53-fp8/activate", {"actor": "http-test"})
        assert code == 202
        jid = act["job"]["job_id"]
        for _ in range(40):
            j = call("GET", f"/api/jobs/{jid}")[1]["job"]
            if j["state"] in ("succeeded", "failed"):
                break
            time.sleep(0.05)
        assert j["state"] == "succeeded"
        assert "preflight ok" in call("GET", f"/api/jobs/{jid}/logs")[1]["text"]

        # Gate record -> approve -> promotable over HTTP
        g = call("POST", "/api/gates", {
            "recipe_id": "glm53-fp8",
            "gate_suite": "glm_coolidle",
            "candidate_sha": "111",
            "baseline_sha": "000",
            "verdict": "KEEP",
            "sub_gates": {"L": {"status": "PASS"}},
            "clock_valid": True,
            "twin_verified": True,
        })[1]["gate"]
        assert call("GET", f"/api/gates/{g['gate_id']}/promotable")[1]["promotable"] is False
        call("POST", f"/api/gates/{g['gate_id']}/approve", {"actor": "operator"})
        assert call("GET", f"/api/gates/{g['gate_id']}/promotable")[1]["promotable"] is True

        # Evolution policy -> sample -> trigger -> evaluate -> promote -> watchdog sample & rollback
        call("PUT", "/api/evolution/policy", {"enabled": True, "any_hour_when_idle": True, "watchdog_min_samples": 2})
        call("POST", "/api/evolution/samples", {
            "session_id": "http-s1", "model_family": "deepseek_v41", "domain_tag": "code",
            "prompt_tokens": 500, "generated_tokens": 250000, "verify_steps": 50000, "accepted_tokens": 225000,
            "rejected_positions": 1000, "decode_tok_s": 86.0,
        })
        tr = call("POST", "/api/evolution/trigger", {"force": True, "model_family": "deepseek_v41", "recipe_id": "deepseek-v41-1017"})[1]
        run_id = tr["run"]["run_id"]
        ev = call("POST", f"/api/evolution/runs/{run_id}/evaluate", {
            "candidate_drafter_id": aid, "candidate_sha": "c" * 64, "baseline_sha": "base",
            "target_bit_identical": True, "rank_identical": True,
            "drafter_reserve_bytes": 2_000_000_000, "pinned_reserve_bytes": 2_649_623_144,
            "heldout_net_gain_pct": 4.2, "heldout_se_pct": 0.4, "heldout_anchors": 40,
            "general_slice_deltas_pct": {"code": 1.5, "chat": 0.1},
        })[1]["run"]
        assert ev["state"] == "awaiting_approval"
        pr = call("POST", f"/api/evolution/runs/{run_id}/promote", {"baseline_tau": 4.5, "baseline_tok_s": 85.0})[1]
        wid = pr["watchdog"]["watchdog_id"]
        rb = call("POST", f"/api/evolution/watchdogs/{wid}/rollback", {"reason": "test rollback"})[1]["watchdog"]
        assert rb["state"] == "rolled_back"

        # Audit log populated
        assert len(call("GET", "/api/audit?limit=50")[1]["audit"]) >= 5
    finally:
        srv.shutdown()
        srv.server_close()
