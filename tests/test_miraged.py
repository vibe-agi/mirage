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

CLUSTER_JSON = str(TP4_DIR / "ops" / "cluster.example.json")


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

    fake = FakeCluster(cluster, recipes, active_recipe_id="dsv41-1214-uncensored")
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
    for rid in ("dsv41-1214-uncensored", "glm53-fp8", "glm53-nvfp4-2x1m"):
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

def test_native_unit_follows_cluster_name_and_repairs_old_default(env):
    daemon, _fake, _clock, cluster = env
    rid = "deepseek-v41-1017"
    expected = f"mirage-{cluster['name']}.service"
    assert cluster["unit"] == expected
    daemon.models.save_recipe(
        recipe_id=rid,
        label="Legacy DeepSeek V4.1 1017",
        model_family="deepseek_v41",
        served_model="deepseek-v4.1-flash",
        base_artifact_id="art-dsv41-1214-uncensored",
        deploy={
            "kind": "systemd_containers",
            "unit": "mirage-tp4-" + cluster["name"] + ".service",
            "hosts": cluster["host_names"],
            "containers": [f"mirage-tp4-r{i}" for i in range(len(cluster["host_names"]))],
        },
        runtime_profile={"world_size": len(cluster["host_names"]), "weights_per_rank_gib": 77.6, "kv_gib_override": 9.5},
        status="active",
    )
    daemon.models.seed_defaults(cluster)
    assert daemon.models.get_recipe(rid)["deploy"]["unit"] == expected
    daemon.models.update_recipe_component(rid, deploy_patch={"unit": "custom.service"})
    daemon.models.seed_defaults(cluster)
    assert daemon.models.get_recipe(rid)["deploy"]["unit"] == "custom.service"


def test_switch_reports_starting_and_does_not_reuse_stale_health(env):
    daemon, fake, _clock, _cluster = env
    assert daemon.health.latest["status"] == "ok"
    daemon.switching.set()
    assert daemon.overview()["health"]["status"] == "starting"
    daemon.health.http = lambda *_: (503, b"")
    assert daemon.health.poll_once()["status"] == "down"
    assert daemon.overview()["health"]["status"] == "starting"
    daemon.switching.clear()
    assert daemon.overview()["health"]["status"] == "down"
    daemon.health.http = fake.http
    assert daemon.health.poll_once()["status"] == "ok"


def test_switch_rechecks_busy_at_dispatch_and_kv_restart_requires_nvme(env):
    daemon, fake, _clock, _cluster = env
    job = daemon.activate_recipe("glm53-fp8")
    daemon.health.latest["active"] = 1
    assert daemon.jobs.dispatch_once() == 1
    daemon.jobs._active_threads[job["job_id"]].join(3)
    cur = daemon.jobs.get(job["job_id"])
    assert cur["state"] == "failed" and "in flight" in cur["error"]
    assert fake.active_recipe()["recipe_id"] == "dsv41-1214-uncensored"
    daemon.health.latest["active"] = 0
    with pytest.raises(RuntimeError, match="NVMe"):
        daemon.maintenance_restart_kv()


def test_kv_flush_timeout_does_not_claim_success(env):
    daemon, fake, clock, _cluster = env
    daemon.runtime.sleep = clock.advance
    fake.nvme_metrics = {"nvme_cache": {"enabled": True, "pending": 2, "worker_pending": 1}}
    logs = []
    with pytest.raises(RuntimeSwitchError, match="pending"):
        daemon.runtime.wait_nvme_kv_flush(logs.append, timeout_s=1, required=True)
    assert not any("ready on disk" in line for line in logs)


def test_recipe_activation_and_automatic_rollback(env):
    daemon, fake, _clock, _cluster = env
    daemon.jobs.start()

    # 3a. Successful switch dsv41-1214-uncensored -> glm53-fp8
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
        sub_gates={"greedy_parity": {"status": "PASS"}, "L": {"status": "PASS"}},
        t_ceil_mhz=2000,
        clock_valid=True,
        twin_verified=True,
    )
    ok, why = daemon.gates.check_promotable(g_ok["gate_id"], require_approval=True)
    assert ok is False and "approval" in why
    daemon.gates.approve(g_ok["gate_id"], actor="operator")
    ok, _ = daemon.gates.check_promotable(g_ok["gate_id"], require_approval=True)
    assert ok is True


@pytest.mark.parametrize("checks", [
    {}, {"speed": "PASS"}, {"greedy_parity": {}}, {"greedy_parity": False},
    {"greedy_parity": {"status": "FAILED"}}, {"greedy_parity": "unmeasured"},
    {"eval_mode": "offline_rehearsal", "greedy_parity": "PASS"},
    {"eval_mode": "override", "greedy_parity": "PASS"},
])
def test_gate_rejects_absent_or_unmeasured_evidence(env, checks):
    daemon, *_ = env
    g = daemon.gates.record_verdict(recipe_id="glm53-fp8", gate_suite="glm_coolidle", candidate_sha="new",
                                    baseline_sha="old", verdict="KEEP", sub_gates=checks,
                                    clock_valid=True, twin_verified=True)
    assert g["verdict"] == "INCONCLUSIVE"
    with pytest.raises(GateError):
        daemon.gates.approve(g["gate_id"], actor="operator")


def test_offline_or_unproven_candidate_cannot_be_promoted(env):
    from miraged.evo_pipeline import DSparkAdapter

    d, _, _, cluster = env
    cand = d.models.register_artifact(
        kind="drafter", name="quality-test", source_uri="local:///tmp/quality-test",
        revision="test", sha256="d" * 64, size_bytes=1024, hosts=cluster["host_names"],
        acceptance_status="verified",
    )
    measured = dict(target_bit_identical=True, rank_identical=True, heldout_anchors=4,
                    heldout_net_gain_pct=99.0, heldout_se_pct=0.1, general_slice_deltas_pct={"code": 4.0})
    for evidence in (None, {**measured, "rank_identical": None},
                     {**measured, "target_bit_identical": "false"}, {**measured, "heldout_anchors": 0}):
        run = d.evolution.create_run(
            model_family="deepseek_v41", recipe_id="dsv41-1214-uncensored",
            baseline_drafter_id="art-dsv41-1214-dspark-h5", trigger_reason="test",
        )
        d.evaluator._replay_fn = (lambda *_: evidence) if evidence else None
        result = d.evaluator.evaluate(run=run, candidate_artifact=cand, baseline_sha="base",
                                      adapter=DSparkAdapter(), heldout_anchors=[])
        assert result["state"] == "rejected"
        assert d.gates.get(result["gate_id"])["verdict"] == "INCONCLUSIVE"
        with pytest.raises(EvolutionError):
            d.evolution.promote_run(run["run_id"], baseline_tau=4.0, baseline_tok_s=31.0)


# ---- 6. Self-Evolving Drafter OS: 85/15 Split, Replay Buffer, Double-Exam, Watchdog & Lockout ----

def test_learning_requires_distinct_persisted_examples_and_a_heldout(env):
    d, *_ = env
    e = d.evolution
    e.update_policy({"enabled": True, "any_hour_when_idle": True, "min_new_train_tokens": 100})
    def session(split):
        return next(str(i) for i in range(100) if deterministic_split(str(i), 15) == split)

    train, held = session("train_pool"), session("recent_heldout")
    args = dict(model_family="ergo", domain_tag="code", prompt_tokens=200, generated_tokens=100,
                verify_steps=20, accepted_tokens=90, rejected_positions=5, decode_tok_s=30.)
    def tap(sid, prompt, answer):
        return d.traces.tap_request(**args, session_id=sid,
                                    trace_payload={"prompt_preview": prompt, "response_text": answer})

    def decision():
        return e.evaluate_trigger(model_family="ergo", idle_minutes=45, in_flight=0, max_board_c=60, baseline_tau=4.5)

    # An API telemetry sample cannot assert that there is a trainable trace.
    e.ingest_sample(**args, session_id=train, metadata={"training_key": "forged"})
    tap(train, "", "")
    tap(train, "task", "  ")
    tap(held, "task", "")
    assert e.telemetry_summary("ergo")["total_samples"] == 4
    assert e.telemetry_summary("ergo")["train_tokens"] == 0
    assert not e.select_training_mix("ergo")["selected_ids"]
    assert not d.traces.read_split("shared", "ergo", "train_pool")
    a = tap(train, "task", "answer")
    b = tap(train, "new task", "answer")
    for _ in range(5):
        tap(train, "task", "answer")
    assert not decision()["should_trigger"]
    assert not e.list_heldout_anchors("ergo")
    h = tap(held, "other", "heldout answer")
    tap(held, "other", "heldout answer")
    assert decision()["should_trigger"]
    assert e.telemetry_summary("ergo")["train_tokens"] == 200
    assert e.telemetry_summary("ergo")["heldout_tokens"] == 100
    assert set(e.select_training_mix("ergo")["selected_ids"]) == {a["id"], b["id"]}
    assert [x["id"] for x in e.list_heldout_anchors("ergo")] == [h["id"]]
    assert [x["sample_id"] for x in d.traces.read_split("shared", "ergo", "train_pool", limit=1)] == [b["id"]]
    # A second scan is idempotent. Reusing the ID alone cannot replace
    # the originally selected text in the training manifest.
    record = d.traces.read_split("shared", "ergo", "train_pool", limit=1)[0]
    assert not e.index_trace(record)
    record["trace"]["response_text"] = "other"
    with Path(b["trace_path"]).open("a") as out:
        print(json.dumps(record), file=out)
    assert d.traces.read_split("shared", "ergo", "train_pool", limit=1)[0]["trace"]["response_text"] == "answer"


def test_idle_training_does_not_fall_back_to_a_generic_adapter(env, monkeypatch):
    d, *_ = env
    d.evolution.update_policy({"enabled": True})
    monkeypatch.setattr(d.evolution, "evaluate_trigger", lambda **kw: pytest.fail("unsupported family scheduled"))
    d.evo_scheduler.tick(active_recipe={"recipe_id": "kimi-k31-v2", "model_family": "kimi_k31",
                                       "drafter_artifact_id": "draft"},
                         idle_minutes=45, in_flight=0, intake_connections=0, max_board_c=65)


def test_failed_evolution_job_releases_the_run_and_recovers_legacy_state(env):
    d, *_ = env
    run = d.evolution.create_run(model_family="ergo", recipe_id="ergo-uncensored-308",
                                 baseline_drafter_id="draft", trigger_reason="test")
    rid = run["run_id"]
    job = d.jobs.submit(kind="evo_cycle", title="failed cycle", requires_gpu=False,
                        steps=["extract", "train", "export", "gate"], payload={"run_id": rid, "live_cmd": []})
    d.jobs.start()
    for _ in range(100):
        if d.jobs.get(job["job_id"])["state"] == "failed":
            break
        time.sleep(0.02)
    assert d.jobs.get(job["job_id"])["state"] == "failed"
    assert d.evolution.get_run(rid)["state"] == "failed"
    d.evolution.update_run_state(rid, state="training")
    d.jobs._recover_interrupted()
    assert d.evolution.get_run(rid)["state"] == "failed"
    assert d.evolution.get_run(rid)["finished_ts"] is not None
    d.evolution.update_run_state(rid, state="awaiting_approval")
    d.jobs._recover_interrupted()
    assert d.evolution.get_run(rid)["state"] == "awaiting_approval"


def test_evolution_full_lifecycle_and_watchdog_rollback_lockout(env):
    daemon, _fake, clock, cluster = env

    # Ingest 40 sessions across 2 domains (deterministic 85/15 split, zero leakage)
    for i in range(40):
        dom = "code" if i < 30 else "docs"
        res = daemon.traces.tap_request(
            session_id=f"sess-{i}",
            trace_payload={"prompt_preview": f"question {i}", "response_text": f"answer {i}"},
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
        source_uri="local:///home/mirage/tp4-dspark-evo1",
        revision="evo1",
        sha256="e" * 64,
        size_bytes=2_600_000_000,
        hosts=cluster["host_names"],
        acceptance_status="verified",
    )

    # Create run & fail double-exam if general guardrail regresses > 1%
    run_bad = daemon.evolution.create_run(
        model_family="deepseek_v41",
        recipe_id="dsv41-1214-uncensored",
        baseline_drafter_id="art-dsv41-1214-dspark-h5",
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
        recipe_id="dsv41-1214-uncensored",
        baseline_drafter_id="art-dsv41-1214-dspark-h5",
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
    assert daemon.models.get_recipe("dsv41-1214-uncensored")["drafter_artifact_id"] == cand["artifact_id"]

    # Live regression triggers automatic watchdog rollback + candidate lockout!
    daemon.evolution.update_policy({"watchdog_min_samples": 3})
    for _ in range(3):
        wd = daemon.evolution.observe_watchdog(wd["watchdog_id"], tau=4.1, decode_tok_s=74.0)
    assert wd["state"] == "rolled_back"
    assert daemon.models.get_recipe("dsv41-1214-uncensored")["drafter_artifact_id"] == "art-dsv41-1214-dspark-h5"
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
    drv = HostDeriver("node-0", 0)
    drv.ingest({
        "ts": 1000.0,
        "host": "node-0",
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
    daemon.store.put_metrics(clock(), {"node-0/gpu/temp_c": 55.0})
    clock.advance(60.0)
    daemon.store.put_metrics(clock(), {"node-0/gpu/temp_c": 57.0})
    daemon.store.rollup_and_prune(clock())
    daemon.store.add_request(ts=clock(), recipe_id="dsv41-1214-uncensored", model="deepseek-v4.1-flash", status="ok", prompt_tokens=100, generated_tokens=50, decode_tok_s=88.0)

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
        ser = call("GET", f"/api/telemetry/series?names=node-0/gpu/temp_c&from={clock()-300}&to={clock()+60}")[1]
        assert len(ser["series"]["node-0/gpu/temp_c"]) >= 2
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
            "sub_gates": {"greedy_parity": {"status": "PASS"}, "L": {"status": "PASS"}},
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
        tr = call("POST", "/api/evolution/trigger", {"force": True, "model_family": "deepseek_v41", "recipe_id": "dsv41-1214-uncensored"})[1]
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


# ---- 8. Multi-Tenant API Token Isolation, TraceVault & LoRA Routing ----

def test_multi_tenant_token_isolation_and_lora_routing(env):
    daemon, _fake, _clock, _cluster = env
    tok_zs = "sk-zhangsan-secret-token-111"
    tok_ls = "sk-lisi-secret-token-222"
    tok_ww = "sk-wangwu-optout-token-333"

    t_zs = daemon.tenants.register_tenant(tenant_id="zhangsan", label="Zhang San", raw_token=tok_zs, learning_mode="isolated")
    t_ls = daemon.tenants.register_tenant(tenant_id="lisi", label="Li Si", raw_token=tok_ls, learning_mode="isolated")
    t_ww = daemon.tenants.register_tenant(tenant_id="wangwu", label="Wang Wu", raw_token=tok_ww, learning_mode="off")
    assert t_zs["token_fingerprint"] != t_ls["token_fingerprint"]

    # Plaintext tokens MUST NEVER appear anywhere in SQLite database bytes
    raw_db = Path(daemon.store.path).read_bytes()
    for secret in (tok_zs, tok_ls, tok_ww):
        assert secret.encode("utf-8") not in raw_db

    # Tap live requests via bearer tokens
    for i in range(16):
        r_zs = daemon.traces.tap_request(
            session_id=f"zs-sess-{i}", model_family="deepseek_v41", domain_tag="rust_cuda",
            trace_payload={"prompt_preview": f"code {i}", "response_text": f"answer {i}"},
            prompt_tokens=800, generated_tokens=8000, verify_steps=1600, accepted_tokens=7000,
            rejected_positions=400, decode_tok_s=86.0, bearer_token=f"Bearer {tok_zs}",
        )
        assert r_zs["dropped"] is False and r_zs["tenant_id"] == "zhangsan"
        r_ls = daemon.traces.tap_request(
            session_id=f"ls-sess-{i}", model_family="deepseek_v41", domain_tag="legal_docs",
            trace_payload={"prompt_preview": f"contract {i}", "response_text": f"summary {i}"},
            prompt_tokens=600, generated_tokens=7000, verify_steps=1500, accepted_tokens=6200,
            rejected_positions=300, decode_tok_s=82.0, bearer_token=tok_ls,
        )
        assert r_ls["dropped"] is False and r_ls["tenant_id"] == "lisi"

    # Opt-out tenant (learning_mode="off") captures ZERO DB rows and ZERO disk traces
    r_ww = daemon.traces.tap_request(
        session_id="ww-sess-1", model_family="deepseek_v41", domain_tag="private",
        prompt_tokens=500, generated_tokens=5000, verify_steps=1000, accepted_tokens=4000,
        rejected_positions=200, decode_tok_s=80.0, bearer_token=tok_ww,
    )
    assert r_ww["dropped"] is True
    assert daemon.evolution.telemetry_summary("deepseek_v41", tenant_id="wangwu")["total_samples"] == 0
    assert not (Path(daemon.traces.base_dir) / "wangwu").exists()

    # Strict physical isolation: zhangsan's Replay Buffer sees ONLY rust_cuda (0 of lisi's legal_docs!)
    mix_zs = daemon.evolution.select_training_mix("deepseek_v41", tenant_id="zhangsan", max_samples=50)
    mix_ls = daemon.evolution.select_training_mix("deepseek_v41", tenant_id="lisi", max_samples=50)
    assert mix_zs["tenant_isolated"] is True and mix_zs["heldout_excluded"] is True
    assert set(mix_zs["domain_counts"].keys()) == {"rust_cuda"}
    assert set(mix_ls["domain_counts"].keys()) == {"legal_docs"}

    # Adapter routing: cold start -> base_drafter; after LoRA swap -> tenant_lora + mixed-slot fallback
    assert daemon.tenants.resolve_adapter_route(model_family="deepseek_v41", raw_token=tok_zs)["mode"] == "base_drafter"
    daemon.tenants.set_active_adapter("zhangsan", "deepseek_v41", "art-lora-zs-v1")
    rt_solo = daemon.tenants.resolve_adapter_route(model_family="deepseek_v41", raw_token=tok_zs)
    assert rt_solo["mode"] == "tenant_lora" and rt_solo["adapter_id"] == "art-lora-zs-v1"
    # Lisi is unaffected (still base_drafter)
    assert daemon.tenants.resolve_adapter_route(model_family="deepseek_v41", raw_token=tok_ls)["mode"] == "base_drafter"
    # Mixed-tenant joint step falls back safely when multi_lora_enabled=False, uses batched_lora when True
    rt_mix_safe = daemon.tenants.resolve_adapter_route(
        model_family="deepseek_v41", raw_token=tok_zs, concurrent_tenant_ids=["zhangsan", "lisi"], multi_lora_enabled=False
    )
    assert rt_mix_safe["mode"] == "base_fallback" and rt_mix_safe["adapter_id"] is None
    rt_mix_batched = daemon.tenants.resolve_adapter_route(
        model_family="deepseek_v41", raw_token=tok_zs, concurrent_tenant_ids=["zhangsan", "lisi"], multi_lora_enabled=True
    )
    assert rt_mix_batched["mode"] == "batched_lora" and rt_mix_batched["adapter_id"] == "art-lora-zs-v1"


# ---- 9. Full 4-Stage Self-Learning Cycle, Preemption Resume & Isolated Watchdog Rollback ----

def test_full_4stage_evo_cycle_preemption_resume_and_isolated_rollback(env):
    daemon, _fake, _clock, _cluster = env
    daemon.jobs.start()

    tok_zs = "sk-zs-evo-cycle"
    tok_ls = "sk-ls-evo-cycle"
    daemon.tenants.register_tenant(tenant_id="zhangsan", label="Zhang San", raw_token=tok_zs, learning_mode="isolated")
    daemon.tenants.register_tenant(tenant_id="lisi", label="Li Si", raw_token=tok_ls, learning_mode="isolated")
    daemon.tenants.set_active_adapter("lisi", "deepseek_v41", "art-lora-ls-stable")

    # Seed enough tenant-isolated traces (both train_pool and recent_heldout) for zhangsan
    for i in range(25):
        daemon.traces.tap_request(
            session_id=f"cycle-zs-{i}", model_family="deepseek_v41", domain_tag="code" if i % 2 == 0 else "tool",
            trace_payload={"prompt_preview": f"task {i}", "response_text": f"result {i}"},
            prompt_tokens=500, generated_tokens=6000, verify_steps=1200, accepted_tokens=5400,
            rejected_positions=250, decode_tok_s=85.0, bearer_token=tok_zs,
        )

    daemon.evolution.update_policy({
        "enabled": True,
        "any_hour_when_idle": True,
        "min_idle_minutes": 10.0,
        "tenant_lora_min_train_tokens": 20_000,
        "require_manual_approval": False,  # full auto-canary for this test
        "watchdog_min_samples": 3,
    })

    # 9a. Test user-traffic preemption mid-training -> checkpoint flushed -> resume cleanly on next idle tick!
    run_p = daemon.evolution.create_run(
        model_family="deepseek_v41", recipe_id="dsv41-1214-uncensored", tenant_id="zhangsan",
        baseline_drafter_id="art-dsv41-1214-dspark-h5", trigger_reason="preempt_resume_test",
    )
    j1 = daemon.jobs.submit(
        kind="evo_cycle", title="Preemptible evo cycle", requires_gpu=True,
        recipe_id="dsv41-1214-uncensored",
        steps=["extract_signals", "train_resumable", "export_artifact", "paired_replay_gate"],
        payload={"run_id": run_p["run_id"], "tenant_id": "zhangsan", "model_family": "deepseek_v41", "total_steps": 40, "step_sleep_s": 0.02},
    )
    # Wait until running then trigger user-traffic preemption!
    for _ in range(80):
        if daemon.jobs.get(j1["job_id"])["state"] == "running" and daemon.leases.current():
            break
        time.sleep(0.02)
    assert daemon.evo_scheduler.preempt_for_user_traffic(reason="zhangsan sent prompt") is True
    for _ in range(100):
        if daemon.jobs.get(j1["job_id"])["state"] in ("preempted", "succeeded", "failed"):
            break
        time.sleep(0.02)
    assert daemon.jobs.get(j1["job_id"])["state"] == "preempted"
    preempted_run = daemon.evolution.get_run(run_p["run_id"])
    assert preempted_run["state"] == "preempted"
    assert preempted_run["resume_state"]["resume_step"] >= 0
    assert Path(preempted_run["resume_state"]["ckpt_path"]).exists()

    # Release USER_SERVING lease once user request finishes -> next idle scheduler tick auto-resumes & auto-promotes!
    cur_l = daemon.leases.current()
    if cur_l:
        daemon.leases.release(cur_l["lease_id"], actor="serving-frontend", force=True)
    # Supply the two-arm measurements explicitly. Running the training
    # rehearsal alone must never qualify an artifact for this canary.
    daemon.evaluator._replay_fn = lambda *_: {
        "target_bit_identical": True, "rank_identical": True, "heldout_anchors": 8,
        "heldout_net_gain_pct": 5.0, "heldout_se_pct": 0.25,
        "general_slice_deltas_pct": {"code": 1.5, "chat": 1.0},
    }
    tick_res = daemon.evolution_tick(idle_minutes_override=45.0, max_board_c_override=60.0)
    assert tick_res["actions"] and tick_res["actions"][0]["action"] == "triggered_evo_cycle"
    j2_id = tick_res["actions"][0]["job_id"]
    for _ in range(120):
        j2 = daemon.jobs.get(j2_id)
        if j2["state"] in ("succeeded", "failed"):
            break
        time.sleep(0.03)
    assert daemon.jobs.get(j2_id)["state"] == "succeeded", daemon.jobs.get(j2_id)

    # Verify auto-canary promoted zhangsan's private LoRA adapter (NOT recipe's global drafter!)
    final_run = daemon.evolution.get_run(run_p["run_id"])
    assert final_run["state"] == "promoted"
    cand_id = final_run["candidate_drafter_id"]
    cand_art = daemon.models.get_artifact(cand_id)
    assert cand_art["kind"] == "drafter_adapter" and cand_art["owner_tenant_id"] == "zhangsan"
    assert daemon.tenants.get("zhangsan")["active_adapters"]["deepseek_v41"] == cand_id
    assert daemon.models.get_recipe("dsv41-1214-uncensored")["drafter_artifact_id"] == "art-dsv41-1214-dspark-h5"

    # 9b. Live regression via TraceVault.tap_request auto-rolls back ONLY zhangsan; lisi untouched!
    for i in range(3):
        daemon.traces.tap_request(
            session_id=f"reg-zs-{i}", model_family="deepseek_v41", domain_tag="code",
            prompt_tokens=200, generated_tokens=400, verify_steps=100, accepted_tokens=360,  # tau=3.6 << 4.5
            rejected_positions=60, decode_tok_s=62.0, bearer_token=tok_zs,
        )
    assert "deepseek_v41" not in daemon.tenants.get("zhangsan")["active_adapters"]
    assert daemon.models.get_artifact(cand_id)["acceptance_status"] == "invalidated"
    # Lisi's active LoRA adapter is 100% untouched!
    assert daemon.tenants.get("lisi")["active_adapters"]["deepseek_v41"] == "art-lora-ls-stable"


# ---- 10. Multi-Tenant & Evolution Data-Plane HTTP + CLI Integration ----

def test_tenants_and_evolution_http_cli_end_to_end(env):
    daemon, _fake, _clock, _cluster = env
    daemon.jobs.start()
    srv = make_server(daemon, "127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        assert run_cli(["--hub", base, "tenants", "add", "zhangsan", "--label", "Zhang San", "--token", "sk-cli-zs", "--mode", "isolated"]) == 0
        assert run_cli(["--hub", base, "tenants", "list"]) == 0
        assert run_cli(["--hub", base, "tenants", "route", "--token", "sk-cli-zs", "--family", "deepseek_v41"]) == 0

        # Tap trace over HTTP
        req_tap = urllib.request.Request(
            base + "/api/evolution/tap",
            data=json.dumps({
                "session_id": "http-tap-1", "model_family": "deepseek_v41", "domain_tag": "code",
                "prompt_tokens": 300, "generated_tokens": 5000, "verify_steps": 1000, "accepted_tokens": 4600,
                "rejected_positions": 120, "decode_tok_s": 88.0, "bearer_token": "sk-cli-zs",
            }).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Mirage-Control": "1"},
            method="POST",
        )
        with urllib.request.urlopen(req_tap, timeout=5) as r:
            assert r.status == 201
            assert json.loads(r.read().decode("utf-8"))["tapped"]["tenant_id"] == "zhangsan"

        assert run_cli(["--hub", base, "evolve", "cycle", "--tenant", "zhangsan", "--force", "--steps", "8"]) == 0
        assert run_cli(["--hub", base, "evolve", "tick"]) == 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_rank_memory_and_atomic_recipe_registration(env):
    daemon, _, _, cluster = env
    hosts = cluster["host_names"]
    artifact = {
        "kind": "base_weights",
        "artifact_id": "test-k31",
        "name": "Kimi",
        "source_uri": "local://k31",
        "revision": "test",
        "size_bytes": 100,
        "sha256": "c" * 64,
    }
    profile = {
        "world_size": 4,
        "rank_memory_gib": [{"weights": v, "drafter": 0} for v in (94.32, 95.55, 120.0, 90.35)],
        "kv_gib_override": 9.30,
        "workspace_gib": 1.75,
        "rank0_extra_gib": 3.0,
        "os_baseline_gib": 11.25,
        "mem_floor_gib": 8,
        "mem_crit_gib": 8,
    }
    profile["rank_memory_gib"][3]["drafter"] = 5.20
    bundle = {
        "artifacts": [artifact],
        "recipe": {
            "recipe_id": "k31-test",
            "label": "Kimi",
            "served_model": "k31",
            "model_family": "kimi_k31",
            "base_artifact_id": "test-k31",
            "deploy": {"hosts": hosts},
            "runtime_profile": profile,
        },
        "alias": "kimi-k3.1-pro",
    }
    with pytest.raises(ValueError, match="rank 2"):
        daemon.register_recipe_bundle(bundle)
    assert daemon.models.get_artifact("test-k31") is None
    assert daemon.models.get_recipe("k31-test") is None
    profile["rank_memory_gib"][2]["weights"] = 97.01
    saved = daemon.register_recipe_bundle(bundle)
    assert saved["admission"]["min_headroom_gib"] == 8.38
    assert saved["admission"]["per_rank_gib"][3]["drafter_gib"] == 5.20
    assert daemon.resolve_model_alias("kimi-k3.1-pro")[1]["recipe_id"] == "k31-test"


def test_single_selected_active_alias_across_shared_recipe(env):
    daemon, fake, _clock, cluster = env
    daemon.jobs.start()
    hosts = cluster["host_names"]
    daemon.set_model_alias("custom-glm", "glm53-fp8", actor="studio")
    daemon._active_recipe_override = "glm53-fp8"
    for r, h in enumerate(hosts):
        daemon.derivers[h].containers[f"glm-srv-r{r}"] = {"state": "running", "status": "running"}

    # Canonical alias wins by default when multiple aliases share the active recipe.
    ov = daemon.overview()
    assert ov["active_alias"] == "glm-5.3-flash"
    by_name = {a["alias"]: a for a in ov["model_aliases"]}
    assert by_name["glm-5.3-flash"]["is_active"] is True and by_name["glm-5.3-flash"]["is_selected"] is True
    assert by_name["custom-glm"]["is_active"] is True and by_name["custom-glm"]["is_selected"] is False

    # Selecting the peer alias pointing to the already-running recipe does not launch a restart job.
    res = daemon.set_model_alias("custom-glm", "glm53-fp8", activate=True, actor="studio")
    assert res["job"] is None
    assert daemon.overview()["active_alias"] == "custom-glm"
    by_name = {a["alias"]: a for a in daemon.list_model_aliases()}
    assert by_name["custom-glm"]["is_selected"] is True
    assert by_name["glm-5.3-flash"]["is_selected"] is False

    # Repointing the selected alias away falls back to the remaining active alias.
    daemon.set_model_alias("custom-glm", "glm53-nvfp4-2x1m", activate=False, actor="studio")
    assert daemon.overview()["active_alias"] == "glm-5.3-flash"

    # Switching via activate_recipe(alias=...) records the exact chosen alias on completion,
    # even when another alias targeting the same recipe sorts earlier alphabetically.
    daemon.set_model_alias("a-nvfp4", "glm53-nvfp4-2x1m", activate=False, actor="studio")
    daemon.set_model_alias("z-nvfp4", "glm53-nvfp4-2x1m", activate=False, actor="studio")
    daemon._active_recipe_override = None
    job = daemon.activate_recipe("glm53-nvfp4-2x1m", alias="z-nvfp4", actor="studio")
    assert job["payload"]["alias"] == "z-nvfp4"
    deadline = time.time() + 5.0
    while time.time() < deadline:
        cur = daemon.jobs.get(job["job_id"])
        if cur["state"] in ("succeeded", "failed"):
            break
        time.sleep(0.05)
    assert daemon.jobs.get(job["job_id"])["state"] == "succeeded"
    assert daemon.overview()["active_alias"] == "z-nvfp4"

    # Deleting the selected alias falls back cleanly to the remaining alias on the active recipe.
    daemon.delete_model_alias("z-nvfp4", actor="studio")
    assert daemon.overview()["active_alias"] == "a-nvfp4"



def test_named_thermal_zones_distinguish_warning_emergency_and_expired_readings():
    drv = HostDeriver("node-0", 0)
    governor = {"ts": 1000, "age_s": 0, "board_c": 85.4, "cpu_c": 85.4, "soc_c": 85.4,
                "gpu_hotspot_c": 76.1, "hottest": ["TS1P", "TSOC"], "zones_complete": True,
                "emerg_board": 88, "cap_mhz": 1700, "ceil_mhz": 2418}
    sample = {"ts": 1000, "host": "node-0", "governor": governor, "temps": {"zone1": 85.4}}
    metrics = drv.ingest(sample)
    for field in ("cpu_c", "soc_c", "gpu_hotspot_c"):
        assert metrics[f"node-0/governor/{field}"] == governor[field]

    def thermal_alerts(now):
        return evaluate_alerts([drv.snapshot(now)], {"status": "ok"}, None, now=now)

    alerts = thermal_alerts(1001)
    peak = next(x for x in alerts if "85.4" in x["what"])
    assert "TS1P" in peak["what"] and peak["severity"] == "warn"
    assert any("1700 MHz" in x["what"] for x in alerts)
    drv.ingest(dict(sample, ts=1002, governor=dict(governor, board_c=88.2)))
    assert any("88.2" in x["what"] and x["severity"] == "crit" for x in thermal_alerts(1002))
    drv.ingest(dict(sample, ts=1003, governor=dict(governor, lock_ok=False)))
    assert any("clock lock failed" in x["what"] for x in thermal_alerts(1003))
    drv.ingest(dict(sample, ts=1004, governor=dict(governor, dry_run=True)))
    assert not any("1700 MHz" in x["what"] for x in thermal_alerts(1004))
    drv.ingest(dict(sample, ts=1005, governor=None))
    assert not drv.snapshot(1005)["governor"]
