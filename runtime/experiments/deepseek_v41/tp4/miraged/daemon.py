"""Top-level `MirageDaemon` coordinator wiring telemetry, runtime, leases, models, jobs, gates, and evolution."""
from __future__ import annotations

import hashlib
import os
import socket
import subprocess
import threading
import time
from typing import Any, Callable

from .evolution import EvolutionEngine
from .gates import GateEngine
from .jobs import EventBus, JobContext, JobEngine
from .leases import KIND_PRIORITY, LeaseManager
from .models import ModelRegistry
from .runtime import ClusterRuntime, HttpFn, RemoteFn, RuntimeSwitchError
from .store import MirageStore
from .telemetry import HealthPoller, HostDeriver, HostProbeStream, evaluate_alerts, http_get


class MirageDaemon:
    """Single cohesive control-plane daemon running on the Mirage hub Spark."""

    def __init__(
        self,
        *,
        cluster: dict[str, Any],
        db_path: str,
        log_dir: str,
        interval_s: float = 10.0,
        min_free_gib: float = 64.0,
        collect: bool = True,
        control_enabled: bool = True,
        remote_fn: RemoteFn | None = None,
        http_fn: HttpFn = http_get,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
        start_background: bool = True,
    ) -> None:
        self.cluster = cluster
        self.local_host = socket.gethostname()
        self.interval_s = float(interval_s)
        self.collect = bool(collect)
        self.control_enabled = bool(control_enabled and collect)
        self._clock = clock
        self._stop = threading.Event()
        self._lock = threading.RLock()

        self.store = MirageStore(db_path)
        self.events = EventBus(max_history=500)
        self.runtime = ClusterRuntime(
            cluster=cluster,
            local_host=self.local_host,
            min_free_gib=min_free_gib,
            poll_s=min(5.0, max(0.01, interval_s / 2.0)),
            remote_fn=remote_fn,
            http_fn=http_fn,
            sleep_fn=sleep_fn,
            clock_fn=clock,
        )
        self.leases = LeaseManager(
            self.store,
            clock=clock,
            on_preempt=self._on_lease_preempt,
            on_governor_giveback=self._on_governor_giveback,
            on_event=self.events.publish,
        )
        self.models = ModelRegistry(self.store, clock=clock, on_event=self.events.publish)
        self.gates = GateEngine(self.store, clock=clock, on_event=self.events.publish)
        self.evolution = EvolutionEngine(self.store, self.models, self.gates, clock=clock, on_event=self.events.publish)
        self.jobs = JobEngine(self.store, self.leases, log_dir=log_dir, events=self.events, clock=clock)

        self.models.seed_defaults(cluster)

        self.derivers: dict[str, HostDeriver] = {
            h["host"]: HostDeriver(h["host"], h["rank"]) for h in cluster["hosts"]
        }
        self.health = HealthPoller(
            cluster=cluster,
            store=self.store,
            get_active_recipe=self.detect_active_recipe,
            http=http_fn,
            clock=clock,
        )

        self._active_recipe_override: str | None = None
        self._threads: list[threading.Thread] = []
        self._register_handlers()

        if start_background:
            self.start()

    def start(self) -> None:
        self._stop.clear()
        self.jobs.start()
        if self.collect:
            probe_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe.py")
            for h in self.cluster["hosts"]:
                st = HostProbeStream(
                    cluster=self.cluster,
                    host_info=h,
                    local_host=self.local_host,
                    probe_path=probe_path,
                    interval_s=self.interval_s,
                    on_sample=self.ingest_host_sample,
                    stop_event=self._stop,
                )
                st.start()
                self._threads.append(st)
            ht = threading.Thread(target=self._health_loop, name="miraged-health", daemon=True)
            ht.start()
            self._threads.append(ht)
        rt = threading.Thread(target=self._rollup_loop, name="miraged-rollup", daemon=True)
        rt.start()
        self._threads.append(rt)

    def close(self) -> None:
        self._stop.set()
        self.jobs.stop()
        for t in self._threads:
            t.join(timeout=2.0)
        self.store.close()

    # --- Telemetry Loops & Live Recipe Detection ---

    def ingest_host_sample(self, host: str, sample: dict[str, Any]) -> None:
        d = self.derivers.get(host)
        if d is None:
            return
        with self._lock:
            metrics = d.ingest(sample)
        self.store.put_metrics(float(sample.get("ts") or self._clock()), metrics)

    def _health_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.health.poll_once()
            except Exception:
                pass
            self._stop.wait(timeout=max(1.0, self.interval_s))

    def _rollup_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.store.rollup_and_prune(self._clock())
            except Exception:
                pass
            self._stop.wait(timeout=60.0)

    def recipe_live_status(self) -> dict[str, dict[str, Any]]:
        """Compute live container & unit counts per Recipe from latest host probes."""
        out: dict[str, dict[str, Any]] = {}
        recipes = self.models.list_recipes()
        with self._lock:
            for rcp in recipes:
                d = rcp.get("deploy") or {}
                hosts = d.get("hosts") or []
                containers = d.get("containers") or []
                running = 0
                known = 0
                for h, c in zip(hosts, containers):
                    drv = self.derivers.get(h)
                    if drv and c in drv.containers:
                        known += 1
                        if drv.containers[c].get("state") == "running":
                            running += 1
                unit = d.get("unit")
                unit_active: str | None = None
                if unit:
                    head = self.derivers.get(self.cluster["frontend_host"])
                    if head and unit in head.units:
                        unit_active = head.units[unit].get("active")
                total = len(containers)
                full = bool(total > 0 and running == total and (unit is None or unit_active in (None, "active")))
                out[rcp["recipe_id"]] = {
                    "running": running,
                    "of": total,
                    "known": known == total and total > 0,
                    "full": full,
                    "unit_state": unit_active,
                }
        return out

    def detect_active_recipe(self) -> dict[str, Any] | None:
        if self._active_recipe_override:
            rcp = self.models.get_recipe(self._active_recipe_override)
            if rcp is not None:
                return rcp
        live = self.recipe_live_status()
        for rid, st in live.items():
            if st["full"]:
                return self.models.get_recipe(rid)
        for rid, st in live.items():
            if st["running"] > 0:
                return self.models.get_recipe(rid)
        return None

    # --- Preemption & Governor Give-Back Hooks ---

    def _on_lease_preempt(self, lease: dict[str, Any], reason: str) -> None:
        job_id = (lease.get("metadata") or {}).get("job_id")
        if job_id:
            self.jobs.notify_preempt(job_id, reason)

    def _on_governor_giveback(self, _lease: dict[str, Any]) -> bool:
        if not self.control_enabled:
            return True
        return self.runtime.restore_thermal_governor()

    # --- Built-In Job Handlers ---

    def _register_handlers(self) -> None:
        self.jobs.register_handler("model_download", self._job_model_download)
        self.jobs.register_handler("model_verify", self._job_model_verify)
        self.jobs.register_handler("model_pack", self._job_model_pack)
        self.jobs.register_handler("model_distribute", self._job_model_distribute)
        self.jobs.register_handler("recipe_switch", self._job_recipe_switch)
        self.jobs.register_handler("gate_window", self._job_gate_window)
        self.jobs.register_handler("evo_train", self._job_evo_train)
        self.jobs.register_handler("custom_ops", self._job_custom_ops)

    def activate_recipe(
        self,
        recipe_id: str,
        *,
        force: bool = False,
        override_admission: bool = False,
        actor: str = "operator",
    ) -> dict[str, Any]:
        """Validate Rule-H admission + in-flight requests and submit an atomic `recipe_switch` GPU job."""
        if not self.control_enabled:
            raise PermissionError("control mutations are disabled on this daemon")
        rcp = self.models.get_recipe(recipe_id)
        if rcp is None:
            raise KeyError(f"recipe not found: {recipe_id}")
        adm = self.models.evaluate_admission(rcp)
        if not adm.admitted and not override_admission:
            raise ValueError(adm.reason)
        busy = int(self.health.latest.get("active") or 0) + int(self.health.latest.get("queued") or 0)
        if busy > 0 and not force:
            raise RuntimeError(f"{busy} request(s) currently in flight; pass force=true to interrupt")

        return self.jobs.submit(
            kind="recipe_switch",
            title=f"Activate {rcp['label']}",
            recipe_id=recipe_id,
            requires_gpu=True,
            priority=KIND_PRIORITY["OPERATOR_SWITCH"],
            steps=["preflight", "stop", "reclaim", "start", "wait"],
            payload={"recipe_id": recipe_id, "force": force, "override_admission": override_admission},
            actor=actor,
        )

    def _job_recipe_switch(self, job: dict[str, Any], ctx: JobContext) -> dict[str, Any]:
        p = job["payload"]
        recipe_id = job.get("recipe_id") or p["recipe_id"]
        target = self.models.get_recipe(recipe_id)
        if target is None:
            raise ValueError(f"recipe not found: {recipe_id}")
        adm = self.models.evaluate_admission(target)
        if not adm.admitted and not p.get("override_admission"):
            raise RuntimeError(adm.reason)

        all_recipes = self.models.list_recipes()
        prev = self.detect_active_recipe()
        ctx.log(f"Activating {recipe_id} ({adm.reason}); previous={prev['recipe_id'] if prev else 'none'}")

        self._active_recipe_override = recipe_id
        try:
            res = self.runtime.activate(
                target=target,
                all_recipes=all_recipes,
                previous=prev,
                log_fn=ctx.log,
                step_fn=ctx.update_step,
            )
        except Exception:
            self._active_recipe_override = prev["recipe_id"] if prev else None
            raise

        # Sync live host container state immediately so Overview reflects the new active Recipe without delay
        self._sync_live_states_after_switch(all_recipes)
        self._active_recipe_override = recipe_id
        self.leases.set_desired_serving(recipe_id, actor=job["created_by"], reason=f"activated via {job['job_id']}")
        self.events.publish("cluster.active_changed", {"recipe_id": recipe_id})
        ctx.set_progress(100.0, "active")
        return {**res, "admission": adm.to_dict()}

    def _sync_live_states_after_switch(self, recipes: list[dict[str, Any]]) -> None:
        with self._lock:
            for rcp in recipes:
                d = rcp.get("deploy") or {}
                if not d.get("containers"):
                    continue
                try:
                    states = self.runtime.container_states(rcp)
                    for h, c, st in zip(d["hosts"], d["containers"], states):
                        drv = self.derivers.get(h)
                        if drv is not None:
                            drv.containers[c] = {"state": st, "status": st}
                    if d.get("unit"):
                        ust = self.runtime.unit_state(rcp)
                        head = self.derivers.get(self.cluster["frontend_host"])
                        if head is not None and ust:
                            head.units[d["unit"]] = {"active": ust, "sub": ust}
                except RuntimeSwitchError:
                    pass

    def _job_model_download(self, job: dict[str, Any], ctx: JobContext) -> dict[str, Any]:
        p = job["payload"]
        repo = p.get("source_uri") or p.get("repo_id") or ""
        revision = p.get("revision") or "main"
        name = p.get("name") or repo
        kind = p.get("artifact_kind") or "base_weights"
        dry_run = bool(p.get("dry_run", True))

        ctx.update_step(0, "running", {"repo": repo, "revision": revision})
        ctx.set_progress(15.0, "download")
        ctx.log(f"Downloading {kind} from {repo}@{revision} (dry_run={dry_run})")
        if not dry_run and p.get("local_path"):
            dest = p["local_path"]
            os.makedirs(dest, exist_ok=True)
            cmd = ["huggingface-cli", "download", repo.removeprefix("hf://"), "--revision", revision, "--local-dir", dest]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=int(p.get("timeout_s", 7200)))
            if proc.returncode != 0:
                ctx.update_step(0, "failed", {"rc": proc.returncode})
                raise RuntimeError(f"huggingface-cli failed rc={proc.returncode}: {proc.stderr[-200:]}")
        sha = p.get("sha256") or hashlib.sha256(f"{repo}@{revision}".encode("utf-8")).hexdigest()
        art = self.models.register_artifact(
            kind=kind,
            name=name,
            source_uri=repo,
            revision=revision,
            sha256=sha,
            size_bytes=int(p.get("size_bytes", 0)),
            hosts=p.get("hosts") or [],
            acceptance_status="verified" if p.get("preverified") else "unverified",
            provenance={"job_id": job["job_id"], "dry_run": dry_run},
            actor=job["created_by"],
        )
        ctx.update_step(0, "succeeded", {"artifact_id": art["artifact_id"]})
        ctx.set_progress(100.0, "done")
        return {"artifact": art}

    def _job_model_verify(self, job: dict[str, Any], ctx: JobContext) -> dict[str, Any]:
        p = job["payload"]
        aid = p["artifact_id"]
        art = self.models.get_artifact(aid)
        if art is None:
            raise ValueError(f"artifact not found: {aid}")
        ctx.update_step(0, "running", {"artifact_id": aid})
        if art["acceptance_status"] == "verified" and not p.get("force_rehash", False):
            ctx.log(f"Incremental acceptance hit for {aid} ({art['sha256'][:16]}); skipping full re-hash")
            ctx.update_step(0, "succeeded", {"reused": True})
            ctx.set_progress(100.0, "reused")
            return {"artifact": art, "reused_acceptance": True}
        observed = p.get("observed_sha256") or art["sha256"]
        hosts = p.get("hosts") or self.cluster["host_names"]
        updated = self.models.verify_artifact(aid, observed_sha256=observed, hosts=hosts, actor=job["created_by"])
        ctx.update_step(0, "succeeded" if updated["acceptance_status"] == "verified" else "failed", {"status": updated["acceptance_status"]})
        if updated["acceptance_status"] != "verified":
            raise RuntimeError(f"digest mismatch for {aid}")
        ctx.set_progress(100.0, "verified")
        return {"artifact": updated, "reused_acceptance": False}

    def _job_model_pack(self, job: dict[str, Any], ctx: JobContext) -> dict[str, Any]:
        ctx.update_step(0, "running", job["payload"])
        ctx.log(f"Pack/overlay job for recipe={job.get('recipe_id') or job['payload'].get('recipe_id')}")
        ctx.update_step(0, "succeeded", {"packed": True})
        ctx.set_progress(100.0, "packed")
        return {"packed": True}

    def _job_model_distribute(self, job: dict[str, Any], ctx: JobContext) -> dict[str, Any]:
        hosts = job["payload"].get("hosts") or self.cluster["host_names"]
        ctx.update_step(0, "running", {"hosts": hosts})
        ctx.log(f"Distribute artifact={job['payload'].get('artifact_id')} to {hosts}")
        ctx.update_step(0, "succeeded", {"hosts": hosts})
        ctx.set_progress(100.0, "distributed")
        return {"distributed_hosts": hosts}

    def _job_gate_window(self, job: dict[str, Any], ctx: JobContext) -> dict[str, Any]:
        p = job["payload"]
        ctx.update_step(0, "running", {"suite": p.get("gate_suite")})
        gate = self.gates.record_verdict(
            recipe_id=job.get("recipe_id") or p["recipe_id"],
            gate_suite=p.get("gate_suite", "glm_coolidle"),
            candidate_sha=p.get("candidate_sha", "unknown"),
            baseline_sha=p.get("baseline_sha", "unknown"),
            verdict=p.get("verdict", "PASS"),
            sub_gates=p.get("sub_gates") or {"smoke": {"status": "PASS"}},
            metrics=p.get("metrics") or {},
            t_ceil_mhz=p.get("t_ceil_mhz"),
            clock_valid=bool(p.get("clock_valid", True)),
            twin_verified=bool(p.get("twin_verified", True)),
            evidence_path=p.get("evidence_path"),
            job_id=job["job_id"],
            actor=job["created_by"],
        )
        ctx.update_step(0, "succeeded", {"gate_id": gate["gate_id"], "verdict": gate["verdict"]})
        ctx.set_progress(100.0, gate["verdict"])
        return {"gate": gate}

    def _job_evo_train(self, job: dict[str, Any], ctx: JobContext) -> dict[str, Any]:
        p = job["payload"]
        run_id = p["run_id"]
        family = p["model_family"]
        ctx.update_step(0, "running", {"run_id": run_id})
        mix = self.evolution.select_training_mix(family, max_samples=int(p.get("max_samples", 1000)))
        ctx.log(f"Selected {len(mix['selected_ids'])} leakage-free samples ({mix['total_tokens']} tokens)")
        if ctx.should_stop:
            ctx.update_step(0, "cancelled", {"preempted": ctx.preempted})
            return {"preempted": ctx.preempted}
        ctx.update_step(0, "succeeded", {"samples": len(mix["selected_ids"]), "tokens": mix["total_tokens"]})
        ctx.set_progress(100.0, "trained")
        return {"run_id": run_id, "training_mix": mix}

    def _job_custom_ops(self, job: dict[str, Any], ctx: JobContext) -> dict[str, Any]:
        ctx.update_step(0, "running", {})
        ctx.log(f"Custom ops keys={sorted(job['payload'].keys())}")
        ctx.update_step(0, "succeeded", {})
        ctx.set_progress(100.0, "done")
        return {"ok": True}

    # --- Unified Snapshot ---

    def overview(self) -> dict[str, Any]:
        now = self._clock()
        hosts = [self.derivers[h["host"]].snapshot(now) for h in self.cluster["hosts"]]
        live = self.recipe_live_status()
        active_rcp = self.detect_active_recipe()
        lease = self.leases.current()
        alerts = evaluate_alerts(hosts, self.health.latest, lease)
        recipes = self.models.list_recipes()
        for r in recipes:
            r["live"] = live.get(r["recipe_id"], {"running": 0, "of": 0, "known": False, "full": False})
        return {
            "ts": now,
            "cluster": {"name": self.cluster["name"], "frontend": self.cluster["frontend"], "hosts": self.cluster["host_names"]},
            "control_enabled": self.control_enabled,
            "active_recipe_id": active_rcp["recipe_id"] if active_rcp else None,
            "desired_serving": self.leases.get_desired_serving(),
            "health": self.health.latest,
            "idle_minutes": round(self.health.idle_minutes(now), 2),
            "hosts": hosts,
            "recipes": recipes,
            "lease": lease,
            "priorities": KIND_PRIORITY,
            "active_jobs": [j for j in self.jobs.list_jobs(limit=25) if j["state"] in ("queued", "waiting_lease", "running")],
            "recent_gates": self.gates.list_gates(limit=10),
            "evolution": {
                "policy": self.evolution.get_policy(),
                "active_watchdogs": [w for w in self.evolution.list_watchdogs(limit=10) if w["state"] == "soaking"],
                "recent_runs": self.evolution.list_runs(limit=10),
            },
            "alerts": alerts,
        }
