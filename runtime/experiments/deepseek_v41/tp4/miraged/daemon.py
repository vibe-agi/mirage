"""Top-level `MirageDaemon` coordinator wiring telemetry, runtime, leases, models, jobs, gates, and evolution."""
from __future__ import annotations

import hashlib
import math
import os
import socket
import subprocess
import threading
import time
from typing import Any, Callable

from .evo_pipeline import (
    DsparkRuntimeClient,
    ErgoDSparkAdapter,
    IdleEvolutionScheduler,
    PairedReplayEvaluator,
    ReplayPreempted,
    TraceVault,
    derive_session_id,
    extract_latest_user_text,
    get_adapter,
    infer_domain_tag,
)
from .evolution import EvolutionEngine
from .exl3 import inspect_exl3_dir, pack_exl3_tp4_manifest
from .exl3_repack import Exl3RepackError, build_expert_bits_sidecar
from .expert_memory import ExpertMemoryStore, redact_secrets
from .gates import GateEngine
from .jobs import EventBus, JobContext, JobEngine
from .leases import KIND_PRIORITY, LeaseManager
from .models import ModelRegistry
from .pricing import (
    ALIAS_NAME_RE,
    DEFAULT_CNY_PER_USD,
    compute_cost_usd,
    normalize_pricing_map,
    resolve_price_entry,
    seed_default_aliases,
)
from .router_telemetry import RouterTelemetryManager
from .runtime import ClusterRuntime, HttpFn, RemoteFn, RuntimeSwitchError
from .store import MirageStore
from .telemetry import HealthPoller, HostDeriver, HostProbeStream, evaluate_alerts, http_get
from .tenants import TenantManager
from .trajectory_rsi import TrajectoryRSIEngine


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
        disk_write_level: str | None = None,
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

        self.store = MirageStore(db_path, disk_write_level=disk_write_level)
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
        self.data_dir = os.path.dirname(os.path.abspath(log_dir))
        self.models = ModelRegistry(self.store, clock=clock, on_event=self.events.publish)
        self.tenants = TenantManager(self.store, clock=clock, on_event=self.events.publish)
        self.gates = GateEngine(self.store, clock=clock, on_event=self.events.publish)
        self.evolution = EvolutionEngine(
            self.store,
            self.models,
            self.gates,
            self.tenants,
            clock=clock,
            on_event=self.events.publish,
            on_recipe_rollback=self._on_watchdog_recipe_rollback,
            on_tenant_adapter_sync=self._on_tenant_adapter_sync,
        )
        self.jobs = JobEngine(self.store, self.leases, log_dir=log_dir, events=self.events, clock=clock)
        self.traces = TraceVault(os.path.join(self.data_dir, "traces"), self.evolution)
        self.expert_memory = ExpertMemoryStore(self.store, clock=clock, on_event=self.events.publish)
        self.router_telemetry = RouterTelemetryManager(
            self.store,
            data_dir=self.data_dir,
            runtime_base_url=str(cluster.get("frontend") or "127.0.0.1:18971"),
            api_key_fn=self._upstream_api_key,
            clock=clock,
        )
        self.trajectory_rsi = TrajectoryRSIEngine(self.store, self.expert_memory, clock=clock)
        self.dspark_runtime = DsparkRuntimeClient(
            str(cluster.get("frontend") or "127.0.0.1:18971"),
            api_key_fn=self._upstream_api_key,
        )
        self.evaluator = PairedReplayEvaluator(
            os.path.join(self.data_dir, "evidence"),
            self.evolution,
            runtime_client=self.dspark_runtime if self.collect else None,
            traces=self.traces,
            active_model_fn=self._active_served_model,
            on_inflight=self._track_replay_inflight,
        )
        self.evo_scheduler = IdleEvolutionScheduler(
            evolution=self.evolution,
            tenants=self.tenants,
            leases=self.leases,
            jobs=self.jobs,
            models=self.models,
        )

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
        self._transition_lock = threading.Lock()
        self.switching = threading.Event()
        self._gateway: Any | None = None
        self._kv_cache_status: dict[str, Any] | None = None
        self._kv_cache_ts: float = 0.0
        self._dspark_runtime_custom: bool = False
        self._dspark_status_cache: dict[str, Any] | None = None
        self._dspark_status_ts: float = 0.0
        self._dspark_status_gen: int = 0
        self._last_auto_rsi_ts: dict[str, float] = {}
        self._replay_in_flight: int = 0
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
        et = threading.Thread(target=self._evo_loop, name="miraged-evo-sched", daemon=True)
        et.start()
        self._threads.append(et)

    def close(self) -> None:
        self._stop.set()
        self.jobs.stop()
        for t in self._threads:
            t.join(timeout=2.0)
        if self._dspark_runtime_enabled():
            try:
                self.dspark_runtime.unload_adapter(tenant_id=DsparkRuntimeClient.EVAL_TENANT_ID)
            except Exception:
                pass
        try:
            self.traces.flush_heldout_ngrams()
        except Exception:
            pass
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
        ticks = 0
        while not self._stop.is_set():
            try:
                self.health.poll_once()
            except Exception:
                pass
            if ticks % 6 == 0:
                try:
                    self.refresh_kv_cache_status()
                except Exception:
                    pass
                try:
                    self.reconcile_dspark_adapters()
                except Exception:
                    pass
                try:
                    rcp = self.detect_active_recipe()
                    if rcp and rcp.get("model_family") == "ergo":
                        self.router_telemetry.poll_runtime()
                except Exception:
                    pass
            ticks += 1
            self._stop.wait(timeout=max(1.0, self.interval_s))

    def _rollup_loop(self) -> None:
        while not self._stop.is_set():
            self._stop.wait(timeout=60.0)
            if self._stop.is_set():
                break
            try:
                self.store.flush_telemetry(self._clock(), force=False)
            except Exception:
                pass

    def _evo_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.evolution_tick()
            except Exception:
                pass
            self._stop.wait(timeout=max(5.0, self.interval_s))

    def evolution_tick(self, *, idle_minutes_override: float | None = None, max_board_c_override: float | None = None) -> dict[str, Any]:
        """Run one autonomous self-evolution scheduling, preemption & live-watchdog feeding tick."""
        now = self._clock()
        hosts = [self.derivers[h["host"]].snapshot(now) for h in self.cluster["hosts"]]
        board_temps = [
            float((h.get("governor") or {}).get("board_c") or (h.get("temps") or {}).get("board_max_c") or 55.0)
            for h in hosts
        ]
        max_board = max(board_temps) if board_temps else 55.0
        if max_board_c_override is not None:
            max_board = float(max_board_c_override)
        head = self.derivers.get(self.cluster["frontend_host"])
        with self._lock:
            own_replay = self._replay_in_flight
        gw_in_flight = len(self._gateway.list_in_flight()) if self._gateway is not None else 0
        raw_intake = int(((head.intake if head else None) or {}).get("connections") or 0)
        raw_in_flight = int(self.health.latest.get("active") or 0) + int(self.health.latest.get("queued") or 0)
        # Subtract our own M4 paired-replay connections so M4 never self-preempts,
        # while ANY external gateway request immediately preempts idle evolution!
        intake_conns = max(gw_in_flight, max(0, raw_intake - own_replay))
        in_flight = max(gw_in_flight, max(0, raw_in_flight - own_replay))
        idle_m = self.health.idle_minutes(now) if idle_minutes_override is None else float(idle_minutes_override)
        res = self.evo_scheduler.tick(
            active_recipe=self.detect_active_recipe(),
            idle_minutes=idle_m,
            in_flight=in_flight,
            intake_connections=intake_conns,
            max_board_c=max_board,
            live_spec_tau=self.health.latest.get("spec_tau"),
            live_decode_tok_s=self.health.latest.get("last_decode_tok_s"),
        )
        # S4.2 Automatic Idle Trajectory RSI: lightweight CPU-only (<5 ms), 0 GPU, 0% KV invalidation,
        # gated on control_enabled & zero traffic, throttled to once per 6h per active tenant, zero empty-DB spam.
        if self.control_enabled and in_flight == 0 and intake_conns == 0 and idle_m >= 10.0:
            auto_rsi = self._maybe_run_idle_trajectory_rsi(now)
            if auto_rsi is not None:
                res["auto_rsi"] = auto_rsi
        return res

    def _maybe_run_idle_trajectory_rsi(self, now: float, *, interval_s: float = 21600.0) -> dict[str, Any] | None:
        """Run at most one throttled idle Trajectory RSI pass across active tenants per tick (no 0-trace DB spam)."""
        candidate_tids: list[str] = ["shared"]
        for t in self.tenants.list_tenants():
            if t.get("status") == "active" and t.get("learning_mode") == "isolated":
                candidate_tids.append(str(t["tenant_id"]))
        for tid in candidate_tids:
            if self.evolution.get_policy(tenant_id=tid)["enabled"] is not True:
                continue
            with self._lock:
                last_ts = self._last_auto_rsi_ts.get(tid, 0.0)
            if (now - last_ts) < interval_s:
                continue
            with self._lock:
                self._last_auto_rsi_ts[tid] = now
            try:
                has_any = False
                for fam in ("ergo", "deepseek_v41", "glm53_flash", "generic"):
                    if self.traces.read_split(tid, fam, "train_pool", limit=1):
                        has_any = True
                        break
                if not has_any:
                    continue
                summary = self.run_trajectory_rsi(tenant_id=tid, dry_run=False, max_traces=1200, actor="auto_rsi")
                if summary.get("trajectories_total", 0) > 0:
                    return {
                        "tenant_id": tid,
                        "rsi_run_id": summary.get("rsi_run_id"),
                        "trajectories": summary.get("trajectories_total"),
                        "proposals_created": summary.get("proposals_created"),
                    }
            except Exception:
                continue
        return None

    def _upstream_api_key(self) -> str:
        if self._gateway is not None and hasattr(self._gateway, "upstream_key"):
            k = str(self._gateway.upstream_key() or "")
            if k:
                return k
        key_path = os.path.join(self.data_dir, "upstream.key")
        try:
            if os.path.isfile(key_path):
                with open(key_path, encoding="utf-8") as fh:
                    return fh.read().strip()
        except OSError:
            pass
        return ""

    def _active_served_model(self) -> str:
        rcp = self.detect_active_recipe()
        if isinstance(rcp, dict):
            return str(rcp.get("served_model") or rcp.get("recipe_id") or "")
        return ""

    def _track_replay_inflight(self, delta: int) -> None:
        with self._lock:
            self._replay_in_flight = max(0, self._replay_in_flight + int(delta))

    def _invalidate_dspark_status_cache(self) -> None:
        with self._lock:
            self._dspark_status_cache = None
            self._dspark_status_ts = 0.0
            self._dspark_status_gen += 1

    def set_dspark_runtime(self, client: DsparkRuntimeClient) -> None:
        """Attach an explicit DsparkRuntimeClient (used in tests or custom frontend topologies)."""
        self.dspark_runtime = client
        self.evaluator.runtime_client = client
        self._dspark_runtime_custom = True
        if hasattr(client, "host") and hasattr(client, "port"):
            self.router_telemetry.set_runtime_url(f"http://{client.host}:{client.port}")
        self._invalidate_dspark_status_cache()

    def resolve_effective_rsi_tenant(self, tenant_id: str) -> str:
        tid = (str(tenant_id) or "shared").strip() or "shared"
        if tid != "shared":
            t_rec = self.tenants.get(tid)
            if t_rec is not None and t_rec.get("learning_mode") == "shared":
                return "shared"
        return tid

    def run_trajectory_rsi(
        self,
        *,
        tenant_id: str = "shared",
        dry_run: bool = False,
        max_traces: int = 1600,
        actor: str = "operator",
    ) -> dict[str, Any]:
        """Run an offline S4.1 Trajectory RSI cycle over a tenant's TraceVault traces."""
        tid = (str(tenant_id) or "shared").strip() or "shared"
        if tid != "shared":
            t_rec = self.tenants.get(tid)
            if t_rec is None:
                raise KeyError(f"tenant not found: {tid}")
            if t_rec.get("status") != "active":
                raise PermissionError(f"tenant '{tid}' is disabled")
            if t_rec.get("learning_mode") == "off":
                raise ValueError(f"tenant '{tid}' has learning_mode=off; enable isolated or shared first")
            if t_rec.get("learning_mode") == "shared":
                tid = "shared"
        capped = max(16, min(int(max_traces), 2000))
        families = ("ergo", "deepseek_v41", "glm53_flash", "generic")
        per_bucket = max(10, capped // len(families))
        all_traces: list[dict[str, Any]] = []
        # Read strictly from `train_pool` so M4's `recent_heldout` split stays untouched
        for fam in families:
            all_traces.extend(self.traces.read_split(tid, fam, "train_pool", limit=per_bucket))
        return self.trajectory_rsi.run_cycle(tenant_id=tid, traces=all_traces[:capped], dry_run=dry_run, actor=actor)

    def count_stale_memories(self, *, tenant_id: str = "shared", min_age_days: float = 30.0) -> int:
        eff_tid = self.resolve_effective_rsi_tenant(tenant_id)
        now = self._clock()
        cutoff = now - max(1.0, float(min_age_days)) * 86400.0
        n = 0
        for m in self.expert_memory.list_memories(tenant_id=eff_tid, status="active", limit=500):
            if int(m.get("hits") or 0) == 0 and float(m.get("created_ts") or now) < cutoff:
                n += 1
        return n

    def prune_stale_memories(
        self,
        *,
        tenant_id: str = "shared",
        min_age_days: float = 30.0,
        actor: str = "operator",
    ) -> dict[str, Any]:
        """Disable stale zero-hit active Playbook rules older than `min_age_days` (reversible, audited)."""
        if not self.control_enabled:
            raise PermissionError("control mutations disabled (--read-only)")
        if isinstance(min_age_days, bool):
            raise ValueError("min_age_days must be a finite number in [1, 3650]")
        days = float(min_age_days)
        if not math.isfinite(days) or days < 1.0 or days > 3650.0:
            raise ValueError(f"min_age_days must be finite in [1, 3650], got {min_age_days!r}")
        tid = (str(tenant_id) or "shared").strip() or "shared"
        if tid != "shared":
            t_rec = self.tenants.get(tid)
            if t_rec is None:
                raise KeyError(f"tenant not found: {tid}")
            if t_rec.get("status") != "active":
                raise PermissionError(f"tenant '{tid}' is disabled")
            if t_rec.get("learning_mode") == "off":
                raise ValueError(f"tenant '{tid}' has learning_mode=off")
        eff_tid = self.resolve_effective_rsi_tenant(tid)
        now = self._clock()
        cutoff = now - days * 86400.0
        disabled_ids: list[str] = []
        for m in self.expert_memory.list_memories(tenant_id=eff_tid, status="active", limit=500):
            if int(m.get("hits") or 0) == 0 and float(m.get("created_ts") or now) < cutoff:
                self.expert_memory.update_memory(m["memory_id"], status="disabled", actor=actor)
                disabled_ids.append(m["memory_id"])
        return {
            "tenant_id": eff_tid,
            "min_age_days": days,
            "disabled_count": len(disabled_ids),
            "disabled_ids": disabled_ids,
        }

    def export_s32_bitwidth_plan(self, *, model_family: str = "ergo") -> dict[str, Any]:
        """Export the canonical S3.2 `expert_bits.json` plan from accumulated router telemetry."""
        rep = self.router_telemetry.build_readiness_report(
            model_family=model_family,
            include_bitwidth_plan=True,
        )
        bits = rep.get("per_expert_bits")
        if not bits:
            raise Exl3RepackError(f"no router telemetry accumulated yet for model_family '{model_family}'")
        num_moe = int(rep["num_moe_layers"])
        num_exp = int(rep["num_experts"])
        num_dense = 1 if model_family == "ergo" else 0
        num_hidden = num_moe + num_dense
        up_map = {num_dense + i: row for i, row in enumerate(bits)}
        sidecar = build_expert_bits_sidecar(
            up_bits_by_layer=up_map,
            num_hidden_layers=num_hidden,
            num_dense_blocks=num_dense,
            num_experts=num_exp,
            model_family=model_family,
        )
        return {
            "model_family": model_family,
            "ready_for_repack": bool(rep.get("ready_for_repack")),
            "status": rep.get("status"),
            "observed_tokens": rep.get("observed_tokens"),
            "top20_jaccard": rep.get("top20_jaccard"),
            "tiers": rep.get("tiers"),
            "memory_ledger": rep.get("memory_ledger"),
            "expert_bits": sidecar,
        }

    def _dspark_runtime_enabled(self) -> bool:
        return bool(self.collect or self._dspark_runtime_custom)

    def _on_tenant_adapter_sync(self, tenant_id: str, model_family: str, artifact_id: str | None) -> dict[str, Any]:
        """Push `<0.2 ms` M3DA runtime load/unload to live `dgpp-serve` on promotion or rollback."""
        if model_family != "ergo" or not self._dspark_runtime_enabled():
            return {"required": False, "synced": False, "reason": f"runtime hot-swap disabled or unsupported for family {model_family}"}
        self._invalidate_dspark_status_cache()
        if not artifact_id:
            try:
                res = self.dspark_runtime.unload_adapter(tenant_id=tenant_id)
                self.store.audit(
                    actor="evolution",
                    action="runtime_adapter_unload",
                    resource_kind="dspark_adapter",
                    resource_id=tenant_id,
                    outcome="ok",
                    detail={"model_family": model_family},
                    ts=self._clock(),
                )
                self.events.publish("evolution.adapter_synced", {"tenant_id": tenant_id, "action": "unload"})
                return {"required": True, "synced": True, "action": "unload", "runtime": res}
            except Exception as exc:
                err = str(exc)[:200]
                self.store.audit(
                    actor="evolution",
                    action="runtime_adapter_unload",
                    resource_kind="dspark_adapter",
                    resource_id=tenant_id,
                    outcome="failed",
                    detail={"model_family": model_family, "error": err},
                    ts=self._clock(),
                )
                self.events.publish("evolution.adapter_sync_failed", {"tenant_id": tenant_id, "action": "unload", "error": err})
                return {"required": True, "synced": False, "action": "unload", "error": err}

        art = self.models.get_artifact(artifact_id)
        if art is None:
            return {"required": True, "synced": False, "error": f"artifact not found: {artifact_id}"}
        src = str(art.get("source_uri") or "")
        m3da_path = src.removeprefix("local://") if src.startswith("local://") else ""
        if not m3da_path or not m3da_path.endswith(".m3da") or not os.path.isfile(m3da_path):
            return {"required": False, "synced": False, "reason": "artifact is not a local .m3da bundle"}
        try:
            res = self.dspark_runtime.load_adapter(
                tenant_id=tenant_id,
                adapter_id=artifact_id,
                m3da_path=m3da_path,
                sha256=str(art.get("sha256") or ""),
            )
            self.store.audit(
                actor="evolution",
                action="runtime_adapter_load",
                resource_kind="dspark_adapter",
                resource_id=tenant_id,
                outcome="ok",
                detail={"artifact_id": artifact_id, "sha256": str(art.get("sha256") or "")[:16]},
                ts=self._clock(),
            )
            self.events.publish("evolution.adapter_synced", {"tenant_id": tenant_id, "action": "load", "artifact_id": artifact_id})
            return {"required": True, "synced": True, "action": "load", "artifact_id": artifact_id, "runtime": res}
        except Exception as exc:
            err = str(exc)[:200]
            self.store.audit(
                actor="evolution",
                action="runtime_adapter_load",
                resource_kind="dspark_adapter",
                resource_id=tenant_id,
                outcome="failed",
                detail={"artifact_id": artifact_id, "error": err},
                ts=self._clock(),
            )
            self.events.publish("evolution.adapter_sync_failed", {"tenant_id": tenant_id, "action": "load", "artifact_id": artifact_id, "error": err})
            return {"required": True, "synced": False, "action": "load", "artifact_id": artifact_id, "error": err}

    def reconcile_dspark_adapters(self) -> dict[str, Any]:
        """Re-sync promoted tenant `.m3da` adapters after `dgpp-serve` restarts & scrub stale `__evo_eval__`."""
        if not self._dspark_runtime_enabled() or not self.control_enabled:
            return {"checked": False}
        rcp = self.detect_active_recipe()
        if not isinstance(rcp, dict) or rcp.get("model_family") != "ergo":
            return {"checked": False}
        st = self.dspark_runtime_status(refresh=True)
        if not st.get("reachable") or not st.get("supported"):
            return {"checked": False, "reachable": bool(st.get("reachable"))}
        loaded = st.get("loaded") if isinstance(st.get("loaded"), dict) else {}
        reloaded: list[str] = []
        cleaned_eval = False
        # Scrub stale __evo_eval__ only if no replay is currently in flight
        with self._lock:
            replay_busy = self._replay_in_flight > 0
        if not replay_busy and DsparkRuntimeClient.EVAL_TENANT_ID in loaded:
            try:
                self.dspark_runtime.unload_adapter(tenant_id=DsparkRuntimeClient.EVAL_TENANT_ID)
                cleaned_eval = True
            except Exception:
                pass
        for t in self.tenants.list_tenants(active_only=True):
            tid = str(t["tenant_id"])
            desired_aid = (t.get("active_adapters") or {}).get("ergo")
            if not desired_aid:
                continue
            cur_info = loaded.get(tid) if isinstance(loaded.get(tid), dict) else None
            if cur_info and cur_info.get("adapter_id") == desired_aid:
                continue
            res = self._on_tenant_adapter_sync(tid, "ergo", desired_aid)
            if res.get("synced"):
                reloaded.append(tid)
        return {"checked": True, "reloaded": reloaded, "cleaned_eval": cleaned_eval}

    def dspark_runtime_status(self, *, refresh: bool = False, cached_only: bool = False) -> dict[str, Any]:
        """Thread-safe cached query of live `dgpp-serve` M3 zero-VRAM adapter state."""
        if not self._dspark_runtime_enabled():
            return {"reachable": False, "supported": False, "offline_mode": True, "loaded": {}}
        now = self._clock()
        with self._lock:
            if not refresh and self._dspark_status_cache is not None and (cached_only or (now - self._dspark_status_ts) < 5.0):
                return self._dspark_status_cache
            if cached_only:
                return {"reachable": False, "supported": False, "loaded": {}}
            gen = self._dspark_status_gen
        st = self.dspark_runtime.get_status()
        with self._lock:
            if self._dspark_status_gen == gen:
                self._dspark_status_cache = st
                self._dspark_status_ts = now
        return st

    def unload_runtime_adapter(self, tenant_id: str, *, actor: str = "operator") -> dict[str, Any]:
        """Instant `<0.2 ms` operator rollback to base DSpark weights for a tenant (GPU first, then DB)."""
        if not self.control_enabled:
            raise PermissionError("control mutations are disabled on this daemon")
        tid = str(tenant_id or "").strip()
        if not tid:
            raise ValueError("tenant_id is required")
        if tid == DsparkRuntimeClient.EVAL_TENANT_ID:
            raise PermissionError("cannot manually unload reserved __evo_eval__ replay tenant")
        if tid != "shared" and self.tenants.get(tid) is None:
            raise KeyError(f"tenant not found: {tid}")
        # Unload GPU runtime FIRST so a failed RPC never leaves DB/GPU split-brain!
        self._invalidate_dspark_status_cache()
        res = self.dspark_runtime.unload_adapter(tenant_id=tid) if self._dspark_runtime_enabled() else {"offline": True}
        if tid != "shared":
            self.tenants.set_active_adapter(tid, "ergo", None, actor=actor)
        # Close any soaking watchdog for this tenant on ergo so it doesn't keep watching an unloaded adapter
        for wd in self.evolution.list_watchdogs(limit=20):
            if wd["state"] == "soaking" and wd["tenant_id"] == tid and wd["model_family"] == "ergo":
                try:
                    self.evolution.rollback_watchdog(wd["watchdog_id"], reason="manual runtime adapter unload", actor=actor)
                except Exception:
                    pass
        self.store.audit(
            actor=actor,
            action="runtime_adapter_unload",
            resource_kind="dspark_adapter",
            resource_id=tid,
            outcome="ok",
            detail={},
            ts=self._clock(),
        )
        self.events.publish("evolution.adapter_synced", {"tenant_id": tid, "action": "unload"})
        return {"tenant_id": tid, "runtime": res}

    def sync_tenant_adapter_now(self, tenant_id: str, model_family: str = "ergo") -> dict[str, Any]:
        if not self.control_enabled:
            raise PermissionError("control mutations are disabled on this daemon")
        tid = str(tenant_id or "").strip()
        if not tid:
            raise ValueError("tenant_id is required")
        if tid == DsparkRuntimeClient.EVAL_TENANT_ID:
            raise PermissionError("cannot manually sync reserved __evo_eval__ replay tenant")
        if model_family != "ergo":
            raise ValueError(f"runtime hot-swap only supported for model_family='ergo' (got {model_family!r})")
        aid: str | None = None
        if tid != "shared":
            t = self.tenants.get(tid)
            if t is None:
                raise KeyError(f"tenant not found: {tid}")
            aid = (t.get("active_adapters") or {}).get(model_family)
        return self._on_tenant_adapter_sync(tid, model_family, aid)

    def _on_watchdog_recipe_rollback(self, watchdog: dict[str, Any]) -> None:
        """When a shared recipe-level drafter watchdog rolls back, automatically reactivate the recipe."""
        if not self.control_enabled:
            return
        try:
            self.activate_recipe(watchdog["recipe_id"], force=True, actor="watchdog")
        except Exception:
            pass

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
        self.jobs.register_handler("exl3_inspect", self._job_exl3_inspect)
        self.jobs.register_handler("exl3_pack", self._job_exl3_pack)
        self.jobs.register_handler("recipe_switch", self._run_transition)
        self.jobs.register_handler("kv_maintenance_restart", self._run_transition)
        self.jobs.register_handler("gate_window", self._job_gate_window)
        self.jobs.register_handler("evo_train", self._job_evo_train)
        self.jobs.register_handler("evo_cycle", self._job_evo_cycle)
        self.jobs.register_handler("custom_ops", self._job_custom_ops)

    def _validate_activate_recipe(
        self,
        recipe_id: str,
        *,
        force: bool = False,
        override_admission: bool = False,
    ) -> dict[str, Any]:
        """Validate control permission, recipe existence, Rule-H admission, and in-flight requests."""
        if not self.control_enabled:
            raise PermissionError("control mutations are disabled on this daemon")
        rcp = self.models.get_recipe(recipe_id)
        if rcp is None:
            raise KeyError(f"recipe not found: {recipe_id}")
        adm = self.models.evaluate_admission(rcp)
        if not adm.admitted and not override_admission:
            raise ValueError(adm.reason)
        gw_in_flight = len(self._gateway.list_in_flight()) if self._gateway is not None else 0
        busy = max(
            int(self.health.latest.get("active") or 0) + int(self.health.latest.get("queued") or 0),
            gw_in_flight,
        )
        if busy > 0 and not force:
            raise RuntimeError(f"{busy} request(s) currently in flight; pass force=true to interrupt")
        return rcp

    def activate_recipe(
        self,
        recipe_id: str,
        *,
        force: bool = False,
        override_admission: bool = False,
        actor: str = "operator",
        alias: str | None = None,
    ) -> dict[str, Any]:
        """Validate Rule-H admission + in-flight requests and submit an atomic `recipe_switch` GPU job."""
        rcp = self._validate_activate_recipe(
            recipe_id,
            force=force,
            override_admission=override_admission,
        )
        payload: dict[str, Any] = {
            "recipe_id": recipe_id,
            "force": force,
            "override_admission": override_admission,
        }
        alias_name = str(alias or "").strip()
        if alias_name:
            payload["alias"] = alias_name

        return self.jobs.submit(
            kind="recipe_switch",
            title=f"Activate {rcp['label']}",
            recipe_id=recipe_id,
            requires_gpu=True,
            priority=KIND_PRIORITY["OPERATOR_SWITCH"],
            steps=["preflight", "stop", "reclaim", "start", "wait"],
            payload=payload,
            actor=actor,
        )

    def _run_transition(self, job: dict[str, Any], ctx: JobContext) -> dict[str, Any]:
        # A request can arrive while the operator job waits for its GPU lease.
        # Close intake before rechecking the gateway's locked in-flight list.
        with self._transition_lock:
            self.switching.set()
            try:
                p = job["payload"]
                restart = job["kind"] == "kv_maintenance_restart"
                target = self._validate_activate_recipe(
                    job.get("recipe_id") or p["recipe_id"], force=bool(p.get("force")),
                    override_admission=restart or bool(p.get("override_admission")),
                )
                if restart:
                    if self.active_recipe_id() != target["recipe_id"]:
                        raise RuntimeSwitchError("active recipe changed while waiting for maintenance")
                    return self._job_kv_maintenance_restart(job, ctx, target)
                return self._job_recipe_switch(job, ctx, target)
            finally:
                self.switching.clear()

    def _job_recipe_switch(self, job: dict[str, Any], ctx: JobContext, target: dict[str, Any]) -> dict[str, Any]:
        recipe_id = target["recipe_id"]
        adm = target["admission"]

        all_recipes = self.models.list_recipes()
        prev = self.detect_active_recipe()
        ctx.log(f"Activating {recipe_id} ({adm['reason']}); previous={prev['recipe_id'] if prev else 'none'}")

        try:
            res = self.runtime.activate(
                target=target,
                all_recipes=all_recipes,
                previous=prev,
                log_fn=ctx.log,
                step_fn=ctx.update_step,
            )
        except Exception as exc:
            self._sync_live_states_after_switch(all_recipes)
            if prev is not None and getattr(exc, "rolled_back", False):
                self._active_recipe_override = None if self.collect else prev["recipe_id"]
            else:
                self._active_recipe_override = None
            raise

        # Sync live host container state immediately so Overview reflects the new active Recipe without delay
        self._sync_live_states_after_switch(all_recipes)
        self._active_recipe_override = None if self.collect else recipe_id
        self.leases.set_desired_serving(recipe_id, actor=job["created_by"], reason=f"activated via {job['job_id']}")
        self._set_active_alias(str((job.get("payload") or {}).get("alias") or "").strip() or None, expected_recipe_id=recipe_id)
        try:
            self.refresh_kv_cache_status()
        except Exception:
            pass
        try:
            self.reconcile_dspark_adapters()
        except Exception:
            pass
        self.events.publish("cluster.active_changed", {"recipe_id": recipe_id})
        ctx.set_progress(100.0, "active")
        return {**res, "admission": adm}

    def refresh_kv_cache_status(self) -> dict[str, Any]:
        """Refresh and cache live NVMe KV cache status from the active serving cluster."""
        status = self.runtime.inspect_nvme_kv_cache(self.detect_active_recipe())
        with self._lock:
            self._kv_cache_status = status
            self._kv_cache_ts = self._clock()
        return status

    def kv_cache_status(self, *, refresh: bool = False) -> dict[str, Any]:
        """Return cached NVMe KV cache status (never blocks overview on SSH unless refresh=True)."""
        if refresh:
            return self.refresh_kv_cache_status()
        with self._lock:
            cached = self._kv_cache_status
        if cached is not None:
            return cached
        return {
            "ts": self._clock(),
            "dgpp_running": False,
            "active_recipe_id": self.active_recipe_id(),
            "active_binding": None,
            "supported": False,
            "enabled": False,
            "entries": 0,
            "adopted": 0,
            "restored": 0,
            "spilled": 0,
            "pending": 0,
            "used_gib": 0.0,
            "capacity_gib_per_host": 0.0,
            "prefix_slots": 0,
            "prefix_entries": 0,
            "tokens_saved": 0,
            "total_disk_gib_cluster": 0.0,
            "total_disk_gib_per_host": 0.0,
            "active_disk_gib_cluster": 0.0,
            "stale_bindings": [],
            "stale_count": 0,
            "stale_disk_gib_cluster": 0.0,
            "stale_disk_gib_per_host": 0.0,
            "can_cleanup_stale": False,
            "ready_for_restart": False,
            "scan_errors": 0,
            "bindings": [],
        }

    def cleanup_kv_cache(self, *, include_active: bool = False, actor: str = "operator") -> dict[str, Any]:
        """Safely clean stale (non-active) NVMe KV cache directories across all Sparks."""
        if not self.control_enabled:
            raise PermissionError("control mutations are disabled on this daemon")
        if not self._transition_lock.acquire(blocking=False):
            raise RuntimeSwitchError("cannot clean KV during a serving transition")
        try:
            active_rcp = self.detect_active_recipe()
            res = self.runtime.cleanup_stale_nvme_kv_cache(active_rcp, include_active=include_active)
        finally:
            self._transition_lock.release()
        with self._lock:
            self._kv_cache_status = res["status"]
            self._kv_cache_ts = self._clock()
        self.store.audit(
            actor=actor,
            action="kv_cache_cleanup",
            resource_kind="kv_cache",
            resource_id=str(active_rcp["recipe_id"] if active_rcp else "cluster"),
            outcome="ok",
            detail={
                "removed_bindings": res["removed_bindings"],
                "freed_gib": res["freed_gib"],
                "include_active": include_active,
            },
            ts=self._clock(),
        )
        self.events.publish("kv_cache.updated", {"removed": len(res["removed_bindings"]), "freed_gib": res["freed_gib"]})
        return res

    def maintenance_restart_kv(
        self,
        *,
        force: bool = False,
        auto_cleanup: bool = False,
        actor: str = "operator",
    ) -> dict[str, Any]:
        """Restart only a running NVMe-backed recipe and verify its cache was adopted."""
        if not self.control_enabled:
            raise PermissionError("control mutations are disabled on this daemon")
        active_rcp = self.detect_active_recipe()
        if active_rcp is None:
            raise RuntimeError("no active serving recipe to restart")
        self._validate_activate_recipe(active_rcp["recipe_id"], force=force, override_admission=True)
        if not self.runtime.nvme_kv_metrics().get("enabled"):
            raise RuntimeSwitchError("NVMe KV cache is disabled or metrics unavailable")
        return self.jobs.submit(
            kind="kv_maintenance_restart",
            title=f"Maintenance restart (preserve KV) {active_rcp['label']}",
            recipe_id=active_rcp["recipe_id"],
            requires_gpu=True,
            priority=KIND_PRIORITY["OPERATOR_SWITCH"],
            steps=["flush_kv", "stop", "reclaim", "start", "wait_and_cleanup"],
            payload={
                "recipe_id": active_rcp["recipe_id"],
                "force": bool(force),
                "auto_cleanup": bool(auto_cleanup),
            },
            actor=actor,
        )

    def _job_kv_maintenance_restart(
        self, job: dict[str, Any], ctx: JobContext, target: dict[str, Any],
    ) -> dict[str, Any]:
        p = job["payload"]
        recipe_id = target["recipe_id"]
        all_recipes = self.models.list_recipes()

        # Step 0: Wait for all hot NVMe KV cache spills to finish flushing to disk
        ctx.update_step(0, "running", {"recipe_id": recipe_id})
        pre_kv = self.runtime.wait_nvme_kv_flush(ctx.log, timeout_s=20.0, required=True)
        pre_entries = int(pre_kv.get("entries") or 0)
        pre_binding = self.runtime.active_nvme_binding(target)
        if not pre_binding:
            raise RuntimeSwitchError("cannot verify NVMe KV binding before restart")
        ctx.log(f"pre-restart KV state: entries={pre_entries}, binding={pre_binding or 'none'}")
        ctx.update_step(0, "succeeded", {"entries": pre_entries, "binding": pre_binding})
        ctx.set_progress(15.0, "flushed_kv")

        def _step_cb(idx: int, st: str, detail: dict[str, Any] | None) -> None:
            # Map runtime.activate steps (0=preflight, 1=stop, 2=reclaim, 3=start, 4=wait)
            if idx == 0:
                return
            ctx.update_step(idx, st, detail)
            if st == "succeeded":
                ctx.set_progress(min(85.0, 15.0 + idx * 17.5), f"step_{idx}")

        try:
            res = self.runtime.activate(
                target=target,
                all_recipes=all_recipes,
                previous=target,
                log_fn=ctx.log,
                step_fn=_step_cb,
            )
        except Exception:
            self._sync_live_states_after_switch(all_recipes)
            self._active_recipe_override = None
            raise

        self._sync_live_states_after_switch(all_recipes)
        self._active_recipe_override = None if self.collect else recipe_id
        self.leases.set_desired_serving(recipe_id, actor=job["created_by"], reason=f"maintenance restart via {job['job_id']}")

        kv_after = self.refresh_kv_cache_status()
        if (not kv_after.get("enabled") or kv_after.get("active_binding") != pre_binding
                or kv_after.get("adopted", 0) < pre_entries or kv_after.get("entries", 0) < pre_entries):
            detail = (f"service restarted but KV preservation failed: binding={pre_binding} -> "
                      f"{kv_after.get('active_binding')}, pre={pre_entries}, adopted={kv_after.get('adopted', 0)}, "
                      f"post={kv_after.get('entries', 0)}. No cache deleted.")
            ctx.update_step(4, "failed", {"error": detail})
            raise RuntimeSwitchError(detail)
        cleanup_res: dict[str, Any] = {"removed_bindings": [], "freed_gib": 0.0}
        if p.get("auto_cleanup") and kv_after.get("can_cleanup_stale"):
            try:
                cleanup_res = self.runtime.cleanup_stale_nvme_kv_cache(target, include_active=False, log_fn=ctx.log)
                with self._lock:
                    self._kv_cache_status = cleanup_res["status"]
                    self._kv_cache_ts = self._clock()
                kv_after = cleanup_res["status"]
            except Exception as exc:
                ctx.log(f"post-restart stale KV cleanup skipped: {exc}")

        try:
            rec = self.reconcile_dspark_adapters()
            if rec.get("reloaded"):
                ctx.log(f"re-synced promoted M3DA adapters after restart: {rec['reloaded']}")
        except Exception:
            pass
        ctx.log(
            f"maintenance restart complete: adopted={kv_after.get('adopted', 0)}, "
            f"entries={kv_after.get('entries', 0)} (pre={pre_entries}), freed_stale={cleanup_res.get('freed_gib', 0.0)} GiB"
        )
        ctx.update_step(4, "succeeded", {
            "adopted": kv_after.get("adopted", 0),
            "entries": kv_after.get("entries", 0),
            "freed_gib": cleanup_res.get("freed_gib", 0.0),
        })
        self.events.publish("kv_cache.updated", {"adopted": kv_after.get("adopted", 0), "freed_gib": cleanup_res.get("freed_gib", 0.0)})
        self.events.publish("cluster.active_changed", {"recipe_id": recipe_id})
        ctx.set_progress(100.0, "active")
        return {
            **res,
            "pre_entries": pre_entries,
            "post_entries": kv_after.get("entries", 0),
            "adopted": kv_after.get("adopted", 0),
            "freed_gib": cleanup_res.get("freed_gib", 0.0),
            "removed_bindings": cleanup_res.get("removed_bindings", []),
        }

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

    def _job_exl3_inspect(self, job: dict[str, Any], ctx: JobContext) -> dict[str, Any]:
        p = job["payload"]
        src_dir = p["checkpoint_dir"]
        ctx.update_step(0, "running", {"checkpoint_dir": src_dir})
        info = inspect_exl3_dir(src_dir)
        ctx.log(
            f"EXL3 inspect {src_dir}: layers={info['exl3_layer_count']} codebook={info['primary_codebook']} "
            f"avg_bpw={info['avg_exl3_bpw']} alignment_ok={info['alignment_ok']}"
        )
        art = None
        if p.get("register_artifact", True):
            art = self.models.register_artifact(
                kind="exl3_weights",
                name=p.get("name") or f"{info['model_type']} EXL3-{info['avg_exl3_bpw']}bpw ({info['primary_codebook']})",
                source_uri=f"local://{os.path.abspath(src_dir)}",
                revision=p.get("revision") or info["structural_sha256"][:12],
                sha256=info["structural_sha256"],
                size_bytes=int(info["total_file_bytes"]),
                hosts=p.get("hosts") or [self.local_host],
                acceptance_status="verified" if info["alignment_ok"] else "invalidated",
                provenance={
                    "format": "exl3",
                    "codebook": info["primary_codebook"],
                    "avg_exl3_bpw": info["avg_exl3_bpw"],
                    "avg_expert_bpw": info["avg_expert_bpw"],
                    "avg_dense_bpw": info["avg_dense_bpw"],
                    "exl3_layer_count": info["exl3_layer_count"],
                    "alignment_ok": info["alignment_ok"],
                    "job_id": job["job_id"],
                },
                actor=job["created_by"],
            )
        ctx.update_step(0, "succeeded", {"structural_sha256": info["structural_sha256"][:16], "alignment_ok": info["alignment_ok"]})
        ctx.set_progress(100.0, "inspected")
        return {"inspection": info, "artifact": art}

    def _job_exl3_pack(self, job: dict[str, Any], ctx: JobContext) -> dict[str, Any]:
        p = job["payload"]
        src_dir = p["checkpoint_dir"]
        out_dir = p.get("out_dir") or os.path.join(self.data_dir, "exl3_packs", job["job_id"])
        hosts = p.get("hosts") or self.cluster["host_names"]
        world_size = int(p.get("world_size") or len(hosts))
        ctx.update_step(0, "running", {"checkpoint_dir": src_dir, "out_dir": out_dir, "world_size": world_size})
        manifest = pack_exl3_tp4_manifest(src_dir, out_dir, world_size=world_size, hosts=hosts)
        ctx.log(
            f"EXL3 TP{world_size} manifest generated at {manifest['manifest_path']} "
            f"(codebook={manifest['primary_codebook']}, avg_bpw={manifest['avg_exl3_bpw']})"
        )
        weights_art = self.models.register_artifact(
            kind="exl3_weights",
            name=p.get("name") or f"{manifest['model_type']} EXL3-{manifest['avg_exl3_bpw']}bpw",
            source_uri=f"local://{os.path.abspath(src_dir)}",
            revision=manifest["structural_sha256"][:12],
            sha256=manifest["structural_sha256"],
            size_bytes=int(manifest["total_weight_bytes"]),
            hosts=hosts,
            acceptance_status="verified",
            provenance={"format": "exl3", "codebook": manifest["primary_codebook"], "avg_bpw": manifest["avg_exl3_bpw"], "job_id": job["job_id"]},
            actor=job["created_by"],
        )
        pkg_art = self.models.register_artifact(
            kind="rank_package",
            name=f"{manifest['model_type']} EXL3 TP{world_size} Rank Manifest",
            source_uri=f"local://{manifest['manifest_path']}",
            revision=manifest["manifest_sha256"][:12],
            sha256=manifest["manifest_sha256"],
            size_bytes=os.path.getsize(manifest["manifest_path"]),
            hosts=hosts,
            acceptance_status="verified",
            provenance={"format": manifest["format"], "world_size": world_size, "weights_artifact_id": weights_art["artifact_id"], "job_id": job["job_id"]},
            actor=job["created_by"],
        )
        ctx.update_step(0, "succeeded", {"manifest_sha256": manifest["manifest_sha256"][:16], "rank_package_id": pkg_art["artifact_id"]})
        ctx.set_progress(100.0, "packed")
        return {"manifest": manifest, "weights_artifact": weights_art, "rank_package_artifact": pkg_art}

    def _job_gate_window(self, job: dict[str, Any], ctx: JobContext) -> dict[str, Any]:
        p = job["payload"]
        ctx.update_step(0, "running", {"suite": p.get("gate_suite")})
        gate = self.gates.record_verdict(
            recipe_id=job.get("recipe_id") or p["recipe_id"],
            gate_suite=p.get("gate_suite", "glm_coolidle"),
            candidate_sha=p.get("candidate_sha", "unknown"),
            baseline_sha=p.get("baseline_sha", "unknown"),
            verdict=p.get("verdict", "INCONCLUSIVE"),
            sub_gates=p.get("sub_gates") or {},
            metrics=p.get("metrics") or {},
            t_ceil_mhz=p.get("t_ceil_mhz"),
            clock_valid=p.get("clock_valid") is True,
            twin_verified=p.get("twin_verified") is True,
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
        tenant_id = p.get("tenant_id", "shared")
        ctx.update_step(0, "running", {"run_id": run_id, "tenant_id": tenant_id})
        mix = self.evolution.select_training_mix(family, tenant_id=tenant_id, max_samples=int(p.get("max_samples", 1000)))
        ctx.log(f"Selected {len(mix['selected_ids'])} leakage-free samples for tenant={tenant_id} ({mix['total_tokens']} tokens)")
        if ctx.should_stop:
            ctx.update_step(0, "cancelled", {"preempted": ctx.preempted})
            return {"preempted": ctx.preempted}
        ctx.update_step(0, "succeeded", {"samples": len(mix["selected_ids"]), "tokens": mix["total_tokens"]})
        ctx.set_progress(100.0, "trained")
        return {"run_id": run_id, "training_mix": mix}

    def _job_evo_cycle(self, job: dict[str, Any], ctx: JobContext) -> dict[str, Any]:
        """Full 4-stage tenant-isolated resumable evolution pipeline: extract -> train -> export -> paired gate."""
        p = job["payload"]
        run_id = p["run_id"]
        run = self.evolution.get_run(run_id)
        if run is None:
            raise ValueError(f"evolution run not found: {run_id}")
        family = run["model_family"]
        tenant_id = run["tenant_id"]
        adapter = get_adapter(family)
        work_dir = os.path.join(self.data_dir, "evo_work", run_id)

        # Stage 0: Extract Draft-OPD signals strictly from tenant's train_pool
        ctx.update_step(0, "running", {"tenant_id": tenant_id, "adapter": adapter.name})
        self.evolution.update_run_state(run_id, state="extracting", job_id=job["job_id"])
        max_samples = max(1, min(int(p.get("max_samples", 1000)), 2000))
        mix = self.evolution.select_training_mix(family, tenant_id=tenant_id, max_samples=max_samples)
        traces = self.traces.read_split(tenant_id, family, "train_pool", limit=max_samples,
                                        selected_ids=mix["selected_ids"])
        heldout_ngrams = self.traces.load_heldout_ngrams(tenant_id, family)
        signals = adapter.extract_signals(
            work_dir=work_dir,
            run=run,
            train_mix=mix,
            traces=traces,
            ctx=ctx,
            heldout_ngrams=heldout_ngrams,
        )
        train_tokens = signals["manifest"]["total_tokens"]
        ctx.update_step(0, "succeeded", {"examples": signals["manifest"]["examples_count"], "tokens": train_tokens})
        ctx.set_progress(25.0, "extracted")

        # Stage 1: Resumable training (flushes checkpoint cleanly if preempted by USER_SERVING / OPERATOR_SWITCH)
        resume_step = int((run.get("resume_state") or {}).get("resume_step", 0))
        total_steps = int(p.get("total_steps", 20))
        ctx.update_step(1, "running", {"resume_step": resume_step, "total_steps": total_steps})
        self.evolution.update_run_state(run_id, state="training", train_tokens=train_tokens)
        if p.get("live_cmd") is not None:
            raise PermissionError("arbitrary live_cmd in evo_cycle payload is disabled")
        train_kwargs: dict[str, Any] = {
            "work_dir": work_dir,
            "run": run,
            "signals": signals,
            "total_steps": total_steps,
            "resume_step": resume_step,
            "ctx": ctx,
            "live_cmd": None,
            "step_sleep_s": float(p.get("step_sleep_s", 0.0)),
        }
        if isinstance(adapter, ErgoDSparkAdapter):
            train_kwargs["traces"] = traces
            train_kwargs["runtime_client"] = self.dspark_runtime if self._dspark_runtime_enabled() else None
            if isinstance(p.get("trainer_cfg"), dict):
                train_kwargs["trainer_cfg"] = p["trainer_cfg"]
        train_res = adapter.train_resumable(**train_kwargs)
        if not train_res["completed"]:
            self.evolution.update_run_state(
                run_id,
                state="preempted" if train_res.get("preempted") else "failed",
                resume_state={"resume_step": train_res.get("resume_step", resume_step), "ckpt_path": train_res.get("ckpt_path")},
            )
            ctx.update_step(1, "cancelled", train_res)
            return {"run_id": run_id, "preempted": bool(train_res.get("preempted")), "resume_step": train_res.get("resume_step")}
        ctx.update_step(1, "succeeded", {"final_step": train_res["final_step"], "final_loss": train_res.get("final_loss")})
        ctx.set_progress(75.0, "exported")

        # Stage 2: Quantized export + real streaming SHA256 artifact registration
        ctx.update_step(2, "running", {"adapter_scope": run["adapter_scope"]})
        cand = adapter.export_artifact(
            work_dir=work_dir,
            run=run,
            ckpt_path=train_res["ckpt_path"],
            models=self.models,
            hosts=self.cluster["host_names"],
            actor=job["created_by"],
        )
        ctx.update_step(2, "succeeded", {"artifact_id": cand["artifact_id"], "sha256": cand["sha256"][:16]})
        ctx.set_progress(88.0, "gating")

        # Stage 3: Fail-closed Paired Replay double-exam on tenant's locked recent_heldout + general guardrail
        ctx.update_step(3, "running", {"candidate_id": cand["artifact_id"]})
        self.evolution.update_run_state(run_id, state="gating")
        heldout = self.evolution.list_heldout_anchors(family, tenant_id=tenant_id, limit=128)
        base_art = self.models.get_artifact(run["baseline_drafter_id"])
        baseline_sha = base_art["sha256"] if base_art else run["baseline_drafter_id"]
        default_require_live = bool(self._dspark_runtime_enabled() and isinstance(adapter, ErgoDSparkAdapter))
        require_live = bool(p.get("require_live_replay", default_require_live))
        try:
            gated_run = self.evaluator.evaluate(
                run=run,
                candidate_artifact=cand,
                baseline_sha=baseline_sha,
                adapter=adapter,
                heldout_anchors=heldout,
                override_eval=p.get("override_eval"),
                require_live_replay=require_live,
                should_stop_fn=lambda: ctx.should_stop,
                heartbeat_fn=ctx.heartbeat_lease,
                actor=job["created_by"],
            )
        except ReplayPreempted as exc:
            self.evolution.update_run_state(
                run_id,
                state="preempted" if ctx.preempted else "failed",
                resume_state={"resume_step": total_steps, "candidate_id": cand["artifact_id"], "reason": str(exc)},
            )
            ctx.update_step(3, "cancelled", {"preempted": bool(ctx.preempted)})
            return {"run_id": run_id, "preempted": bool(ctx.preempted), "candidate": cand}
        ctx.update_step(3, "succeeded" if gated_run["state"] == "awaiting_approval" else "failed", {"state": gated_run["state"]})

        # Optional auto-canary promotion if policy explicitly allows auto_policy (never auto-promote offline rehearsal on live!)
        promoted_res = None
        policy = self.evolution.get_policy(tenant_id=tenant_id)
        eval_mode = (gated_run.get("paired_eval") or {}).get("eval_mode")
        allow_auto_mode = not (self.collect and isinstance(adapter, ErgoDSparkAdapter) and eval_mode == "offline_rehearsal")
        if gated_run["state"] == "awaiting_approval" and not policy["require_manual_approval"] and allow_auto_mode and not ctx.should_stop:
            summary = self.evolution.telemetry_summary(family, tenant_id=tenant_id)
            promoted_res = self.evolution.promote_run(
                run_id,
                baseline_tau=float(summary.get("rolling_tau") or 4.5),
                baseline_tok_s=float(summary.get("mean_decode_tok_s") or 80.0),
                auto_policy=True,
            )
            ctx.log(f"Auto-canary promoted {cand['artifact_id']} for tenant={tenant_id}; watchdog={promoted_res['watchdog']['watchdog_id']}")

        ctx.set_progress(100.0, gated_run["state"])
        return {"run": gated_run, "candidate": cand, "promoted": promoted_res}

    def _job_custom_ops(self, job: dict[str, Any], ctx: JobContext) -> dict[str, Any]:
        ctx.update_step(0, "running", {})
        ctx.log(f"Custom ops keys={sorted(job['payload'].keys())}")
        ctx.update_step(0, "succeeded", {})
        ctx.set_progress(100.0, "done")
        return {"ok": True}

    def on_gateway_request_complete(
        self,
        *,
        tenant: dict[str, Any],
        model_family: str,
        recipe_id: str,
        endpoint: str,
        session_id: str,
        req_json: dict[str, Any] | None,
        response_text: str,
        reasoning_chars: int = 0,
        reasoning_tokens: int | None = None,
        sampling: dict[str, Any] | None = None,
        prompt_tokens: int,
        cached_tokens: int,
        generated_tokens: int,
        decode_tok_s: float | None,
        mirage_spec: dict[str, Any] | None,
        playbook_used_ids: list[str] | None = None,
        status: str,
    ) -> dict[str, Any] | None:
        """Online M1 telemetry tap + Pillar-3 preference distillation on completed inference requests."""
        learning_mode = str(tenant.get("learning_mode") or "off").strip().lower()
        if learning_mode == "off" or status != "ok" or generated_tokens <= 0:
            return None
        eff_tid = "shared" if learning_mode == "shared" else str(tenant.get("tenant_id") or "shared")
        family = (model_family or "generic").strip() or "generic"
        sid = session_id or derive_session_id(eff_tid, req_json)
        domain = infer_domain_tag(req_json, response_text)

        # Prefer exact per-request speculative telemetry (`usage.mirage_spec`) emitted by dgpp-serve;
        # gracefully fall back to live cluster `/health` `spec_tau` on legacy engines or malformed values.
        spec_source = "estimated_health_tau"
        lookup_hits = 0
        verify_steps = 0
        accepted_tokens = 0
        rejected_positions = 0
        if isinstance(mirage_spec, dict):
            try:
                raw_vs = mirage_spec.get("verify_steps")
                vs_i = int(raw_vs) if raw_vs is not None else 0
                if vs_i > 0:
                    verify_steps = vs_i
                    raw_acc = mirage_spec.get("accepted_tokens")
                    raw_tau = mirage_spec.get("avg_tau")
                    if raw_tau is not None and math.isfinite(float(raw_tau)) and float(raw_tau) >= 1.0:
                        # Standardize evo_samples.accepted_tokens / verify_steps == avg_tau (tokens per verify)
                        accepted_tokens = max(verify_steps, int(round(float(raw_tau) * verify_steps)))
                    else:
                        accepted_tokens = max(0, int(raw_acc) if raw_acc is not None else int(generated_tokens))
                    raw_drf = mirage_spec.get("drafted_tokens")
                    drafted_tokens = max(0, int(raw_drf)) if raw_drf is not None else max(0, accepted_tokens - verify_steps)
                    raw_rej = mirage_spec.get("rejected_positions")
                    rejected_positions = (
                        max(0, int(raw_rej))
                        if raw_rej is not None
                        else max(0, drafted_tokens - (int(raw_acc) if raw_acc is not None else max(0, accepted_tokens - verify_steps)))
                    )
                    raw_lk = mirage_spec.get("lookup_hits")
                    lookup_hits = max(0, int(raw_lk)) if raw_lk is not None else 0
                    spec_source = "exact_mirage_spec"
            except (TypeError, ValueError):
                verify_steps = 0
        if verify_steps <= 0:
            est_tau = 1.0
            try:
                health_tau = self.health.latest.get("spec_tau") if hasattr(self, "health") else None
                if health_tau is not None and float(health_tau) >= 1.0:
                    est_tau = float(health_tau)
            except (TypeError, ValueError):
                est_tau = 1.0
            verify_steps = max(1, int(round(generated_tokens / max(1.0, est_tau))))
            accepted_tokens = max(0, int(generated_tokens))
            rejected_positions = max(0, verify_steps) if est_tau > 1.05 else 0

        user_text = extract_latest_user_text(req_json)
        trace_payload: dict[str, Any] = {
            "endpoint": endpoint,
            "recipe_id": recipe_id,
            "cached_tokens": int(cached_tokens),
            "spec_source": spec_source,
            "lookup_hits": lookup_hits,
            "reasoning_chars": max(0, int(reasoning_chars or 0)),
            "prompt_preview": redact_secrets(user_text)[:4096],
            "response_text": redact_secrets(response_text)[:8192],
        }
        if sampling:
            trace_payload["sampling"] = dict(sampling)
        if reasoning_tokens is not None:
            trace_payload["reasoning_tokens"] = reasoning_tokens
        thinking = (req_json or {}).get("thinking")
        if isinstance(thinking, dict) and type(thinking.get("budget_tokens")) is int:
            trace_payload["thinking_budget_tokens"] = thinking["budget_tokens"]
        tapped = self.traces.tap_request(
            session_id=sid,
            model_family=family,
            domain_tag=domain,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            verify_steps=verify_steps,
            accepted_tokens=accepted_tokens,
            rejected_positions=rejected_positions,
            decode_tok_s=float(decode_tok_s or 0.0),
            tenant_id=eff_tid,
            error_rate=0.0,
            trace_payload=trace_payload,
        )
        if playbook_used_ids and not tapped.get("dropped"):
            self.expert_memory.record_hits(playbook_used_ids)
        extracted_memories: list[dict[str, Any]] = []
        if user_text and not tapped.get("dropped"):
            try:
                extracted_memories = self.expert_memory.observe_turn(
                    tenant_id=eff_tid,
                    session_id=sid,
                    user_text=user_text,
                    learning_mode=learning_mode,
                )
            except Exception:
                extracted_memories = []
        return {"tapped": tapped, "extracted_memories": len(extracted_memories), "spec_source": spec_source}

    def attach_gateway(self, gw: Any) -> None:
        self._gateway = gw

    def active_recipe_id(self) -> str | None:
        rcp = self.detect_active_recipe()
        return rcp["recipe_id"] if rcp else self._active_recipe_override

    def gateway_status(self) -> dict[str, Any]:
        if self._gateway is None:
            return {
                "enabled": False,
                "listen": None,
                "url": None,
                "openai_base_url": None,
                "anthropic_base_url": None,
                "upstream": f"http://{self.cluster['frontend']}",
                "upstream_key_configured": False,
                "in_flight": 0,
            }
        info = self._gateway.info()
        active = self._gateway.list_in_flight()
        info["in_flight"] = len(active)
        info["repeated_batches"] = max((r.get("repeated_batches", 0) for r in active), default=0)
        return info

    # --- Logical Model Aliases & Official API Pricing ---

    def _raw_aliases(self) -> dict[str, dict[str, Any]]:
        stored = self.store.get_meta("model_aliases_v1", None)
        recipes = self.models.list_recipes()
        seeded = seed_default_aliases(recipes)
        now = self._clock()
        if isinstance(stored, dict):
            out = {str(k): dict(v) for k, v in stored.items() if isinstance(v, dict)}
            deleted_raw = self.store.get_meta("model_aliases_deleted_v1", [])
            deleted = set(str(x) for x in deleted_raw) if isinstance(deleted_raw, list) else set()
            changed = False
            for k, v in seeded.items():
                if k not in out and k not in deleted:
                    entry = dict(v)
                    entry.setdefault("updated_ts", now)
                    out[k] = entry
                    changed = True
            if changed:
                self.store.set_meta("model_aliases_v1", out)
            return out
        if seeded:
            for v in seeded.values():
                v.setdefault("updated_ts", now)
            self.store.set_meta("model_aliases_v1", seeded)
        return seeded

    _CANONICAL_BASE_ALIASES = frozenset({"deepseek-v4.1-flash", "ergo", "glm-5.3-flash", "kimi-k3.1-pro"})

    def _set_active_alias(self, alias: str | None, *, expected_recipe_id: str | None = None) -> None:
        name = str(alias or "").strip() or None
        with self._lock:
            if name is not None:
                entry = self._raw_aliases().get(name)
                if entry is None or (expected_recipe_id and str(entry.get("recipe_id") or "") != expected_recipe_id):
                    name = None
            self.store.set_meta("active_model_alias_v1", name)

    def resolve_active_alias(
        self,
        active_id: str | None,
        *,
        raw: dict[str, dict[str, Any]] | None = None,
    ) -> str | None:
        if not active_id:
            return None
        aliases = raw if raw is not None else self._raw_aliases()
        matches = sorted(
            name for name, entry in aliases.items()
            if str(entry.get("recipe_id") or "") == active_id
        )
        if not matches:
            return None
        stored = self.store.get_meta("active_model_alias_v1", None)
        if isinstance(stored, str) and stored in matches:
            return stored
        for name in matches:
            if name in self._CANONICAL_BASE_ALIASES:
                return name
        return matches[0]

    def list_model_aliases(self) -> list[dict[str, Any]]:
        raw = self._raw_aliases()
        recipes = {r["recipe_id"]: r for r in self.models.list_recipes()}
        active_rcp = self.detect_active_recipe()
        active_id = active_rcp["recipe_id"] if active_rcp else None
        selected_alias = self.resolve_active_alias(active_id, raw=raw)
        out: list[dict[str, Any]] = []
        for alias_name, entry in sorted(raw.items()):
            rid = str(entry.get("recipe_id") or "")
            rcp = recipes.get(rid)
            rprof = (rcp.get("runtime_profile") or {}) if isinstance(rcp, dict) else {}
            out.append({
                "alias": alias_name,
                "recipe_id": rid,
                "description": str(entry.get("description") or ""),
                "updated_ts": entry.get("updated_ts"),
                "recipe_exists": rcp is not None,
                "recipe_label": rcp["label"] if rcp else rid,
                "model_family": rcp["model_family"] if rcp else "unknown",
                "served_model": rcp["served_model"] if rcp else "",
                "quant": str(rprof.get("quant") or rprof.get("format") or ""),
                "max_context": rprof.get("max_context"),
                "is_active": bool(active_id and rid == active_id),
                "is_selected": bool(selected_alias and alias_name == selected_alias),
            })
        return out

    def register_recipe_bundle(self, body: dict[str, Any]) -> dict[str, Any]:
        """Publish verified artifacts, their admitted recipe and alias atomically."""
        artifacts, recipe = body.get("artifacts"), body.get("recipe")
        alias = str(body.get("alias") or "").strip()
        if not isinstance(artifacts, list) or not isinstance(recipe, dict) or not ALIAS_NAME_RE.match(alias):
            raise ValueError("expected artifacts, recipe and a valid alias")
        rid = str(recipe.get("recipe_id") or "")
        if not rid or not all(isinstance(a, dict) and a.get("artifact_id") for a in artifacts):
            raise ValueError("explicit recipe and artifact IDs required")
        # store.tx joins nested writes. Avoid publishing artifact/recipe
        # changes for a bundle that subsequently fails admission.
        registry = ModelRegistry(self.store, clock=self._clock)
        with self._lock, self.store.tx():
            for item in artifacts:
                registry.register_artifact(**item)
            saved = registry.save_recipe(**recipe)
            if not saved["admission"]["admitted"]:
                raise ValueError(saved["admission"]["reason"])
            self.set_model_alias(alias, rid, description=str(body.get("description") or ""))
        self.events.publish("recipe.updated", {"recipe": saved})
        return saved

    def set_model_alias(
        self,
        alias: str,
        recipe_id: str,
        *,
        description: str = "",
        actor: str = "operator",
        activate: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        name = str(alias or "").strip()
        rid = str(recipe_id or "").strip()
        if not name or not ALIAS_NAME_RE.match(name):
            raise ValueError(f"invalid model alias name: {name!r}")
        rcp = self.models.get_recipe(rid)
        if rcp is None:
            raise ValueError(f"unknown target recipe_id: {rid!r}")
        need_switch = False
        if activate:
            if not self.control_enabled:
                raise PermissionError("control mutations are disabled on this daemon")
            if self.active_recipe_id() != rid:
                # Pre-validate admission and in-flight requests before persisting alias mutation
                self._validate_activate_recipe(rid, force=force)
                need_switch = True
        now = self._clock()
        with self._lock:
            raw = self._raw_aliases()
            prev = raw.get(name) or {}
            raw[name] = {
                "alias": name,
                "recipe_id": rid,
                "description": str(description if description != "" else prev.get("description") or ""),
                "updated_ts": now,
            }
            self.store.set_meta("model_aliases_v1", raw)
            deleted_raw = self.store.get_meta("model_aliases_deleted_v1", [])
            if isinstance(deleted_raw, list) and name in deleted_raw:
                self.store.set_meta("model_aliases_deleted_v1", [x for x in deleted_raw if x != name])
            if activate and not need_switch:
                self.store.set_meta("active_model_alias_v1", name)
        self.store.audit(
            actor=actor,
            action="model_alias_set",
            resource_kind="alias",
            resource_id=name,
            outcome="ok",
            detail={"recipe_id": rid, "served_model": rcp.get("served_model"), "activate": activate},
            ts=now,
        )
        self.events.publish("alias.updated", {"alias": name, "recipe_id": rid})
        job: dict[str, Any] | None = None
        if need_switch:
            job = self.activate_recipe(rid, actor=actor, force=force, alias=name)
        item = next((a for a in self.list_model_aliases() if a["alias"] == name), raw[name])
        return {"alias": item, "job": job}

    def delete_model_alias(self, alias: str, *, actor: str = "operator") -> dict[str, Any]:
        name = str(alias or "").strip()
        with self._lock:
            raw = self._raw_aliases()
            if name not in raw:
                raise KeyError(f"model alias not found: {name}")
            removed = raw.pop(name)
            self.store.set_meta("model_aliases_v1", raw)
            deleted_raw = self.store.get_meta("model_aliases_deleted_v1", [])
            deleted = list(deleted_raw) if isinstance(deleted_raw, list) else []
            if name not in deleted:
                deleted.append(name)
                self.store.set_meta("model_aliases_deleted_v1", deleted)
            if self.store.get_meta("active_model_alias_v1", None) == name:
                self.store.set_meta("active_model_alias_v1", None)
        self.store.audit(
            actor=actor,
            action="model_alias_delete",
            resource_kind="alias",
            resource_id=name,
            outcome="ok",
            detail={"previous_recipe_id": removed.get("recipe_id")},
            ts=self._clock(),
        )
        self.events.publish("alias.deleted", {"alias": name})
        return {"deleted": name}

    def resolve_model_alias(self, req_model: str) -> tuple[str | None, dict[str, Any] | None]:
        """Resolve a client-requested logical model alias to `(alias_name, target_recipe)`."""
        key = str(req_model or "").strip()
        if not key:
            return None, None
        raw = self._raw_aliases()
        entry = raw.get(key)
        if entry is None:
            kl = key.lower()
            for k, v in raw.items():
                if k.lower() == kl:
                    entry = v
                    key = k
                    break
        if entry is None:
            return None, None
        rcp = self.models.get_recipe(str(entry.get("recipe_id") or ""))
        return key, rcp

    def get_cny_rate(self) -> float:
        val = self.store.get_meta("pricing_cny_rate", DEFAULT_CNY_PER_USD)
        try:
            r = float(val)
            return r if (math.isfinite(r) and r > 0) else DEFAULT_CNY_PER_USD
        except (TypeError, ValueError):
            return DEFAULT_CNY_PER_USD

    def list_model_pricing(self) -> dict[str, dict[str, Any]]:
        overrides = self.store.get_meta("model_pricing_v1", None)
        return normalize_pricing_map(overrides if isinstance(overrides, dict) else None)

    def set_model_pricing(
        self,
        *,
        pricing: dict[str, Any] | None = None,
        cny_rate: float | None = None,
        actor: str = "operator",
    ) -> dict[str, Any]:
        now = self._clock()
        validated_rate: float | None = None
        if cny_rate is not None:
            rate = float(cny_rate)
            if not math.isfinite(rate) or rate <= 0 or rate > 1000:
                raise ValueError("cny_rate must be a finite number in (0, 1000]")
            validated_rate = round(rate, 4)
        with self._lock:
            if pricing is not None:
                if not isinstance(pricing, dict):
                    raise ValueError("pricing must be an object mapping model keys to rate dicts")
                existing = self.store.get_meta("model_pricing_v1", {})
                if not isinstance(existing, dict):
                    existing = {}
                merged_overrides: dict[str, Any] = {
                    str(k): dict(v) for k, v in existing.items() if isinstance(v, dict)
                }
                for raw_k, raw_v in pricing.items():
                    if not isinstance(raw_v, dict):
                        raise ValueError(f"pricing[{raw_k!r}] must be an object")
                    key = str(raw_k).strip()
                    if not key:
                        continue
                    prev_entry = merged_overrides.get(key)
                    merged_overrides[key] = {**(prev_entry if isinstance(prev_entry, dict) else {}), **raw_v}
                # Validate via normalize_pricing_map before persisting
                normalized = normalize_pricing_map(merged_overrides)
                self.store.set_meta("model_pricing_v1", merged_overrides)
            else:
                normalized = self.list_model_pricing()
            if validated_rate is not None:
                self.store.set_meta("pricing_cny_rate", validated_rate)
        cur_rate = self.get_cny_rate()
        keys = sorted(pricing.keys()) if isinstance(pricing, dict) else []
        self.store.audit(
            actor=actor,
            action="model_pricing_set",
            resource_kind="pricing",
            resource_id="model_pricing_v1",
            outcome="ok",
            detail={"keys": keys, "cny_rate": cur_rate},
            ts=now,
        )
        self.events.publish("pricing.updated", {"keys": keys, "cny_rate": cur_rate})
        return {"pricing": normalized, "cny_rate": cur_rate}

    def reset_model_pricing(self, *, actor: str = "operator") -> dict[str, Any]:
        with self._lock:
            self.store.set_meta("model_pricing_v1", {})
            self.store.set_meta("pricing_cny_rate", DEFAULT_CNY_PER_USD)
        self.store.audit(
            actor=actor,
            action="model_pricing_reset",
            resource_kind="pricing",
            resource_id="model_pricing_v1",
            outcome="ok",
            detail={},
            ts=self._clock(),
        )
        self.events.publish("pricing.updated", {"reset": True, "cny_rate": DEFAULT_CNY_PER_USD})
        return {"pricing": self.list_model_pricing(), "cny_rate": self.get_cny_rate()}

    def _enrich_cost_fields(
        self,
        row: dict[str, Any],
        *,
        recipe_families: dict[str, str],
        pricing_map: dict[str, dict[str, Any]],
        cny_rate: float,
    ) -> dict[str, Any]:
        rid = str(row.get("recipe_id") or "")
        mdl = str(row.get("model") or "")
        fam = recipe_families.get(rid, "")
        pkey, entry = resolve_price_entry(recipe_id=rid, model=mdl, model_family=fam, pricing_map=pricing_map)
        costs = compute_cost_usd(
            int(row.get("prompt_tokens") or 0),
            int(row.get("cached_tokens") or 0),
            int(row.get("generated_tokens") or 0),
            entry,
            cny_rate=cny_rate,
            pricing_map=pricing_map,
        )
        return {
            **row,
            **costs,
            "pricing_key": pkey,
            "price_ref": {
                "label": entry.get("label", pkey),
                "provider": entry.get("provider", ""),
                "source": entry.get("source", ""),
                "input_usd_per_m": entry.get("input_usd_per_m", 0.0),
                "cached_input_usd_per_m": entry.get("cached_input_usd_per_m", 0.0),
                "output_usd_per_m": entry.get("output_usd_per_m", 0.0),
            },
        }

    @staticmethod
    def _sum_costs(rows: list[dict[str, Any]], cny_rate: float) -> dict[str, Any]:
        inp = sum(float(r.get("input_usd") or 0.0) for r in rows)
        cac = sum(float(r.get("cached_usd") or 0.0) for r in rows)
        out = sum(float(r.get("output_usd") or 0.0) for r in rows)
        sav = sum(float(r.get("saved_usd") or 0.0) for r in rows)
        csav = sum(float(r.get("cache_saved_usd") or 0.0) for r in rows)
        son = sum(float(r.get("equiv_claude_sonnet_usd") or 0.0) for r in rows)
        opu = sum(float(r.get("equiv_claude_opus_usd") or 0.0) for r in rows)
        return {
            "input_usd": round(inp, 6),
            "cached_usd": round(cac, 6),
            "output_usd": round(out, 6),
            "saved_usd": round(sav, 6),
            "saved_cny": round(sav * cny_rate, 4),
            "cache_saved_usd": round(csav, 6),
            "equiv_claude_sonnet_usd": round(son, 6),
            "equiv_claude_opus_usd": round(opu, 6),
        }

    def usage_analytics(
        self,
        *,
        hours: float = 24.0,
        tenant_id: str | None = None,
        recipe_id: str | None = None,
        recent_limit: int = 50,
    ) -> dict[str, Any]:
        now = self._clock()
        raw_hrs = float(hours)
        if raw_hrs <= 0:
            hrs = 0.0
            since_ts = 0.0
            bucket_s = 86400
        else:
            hrs = max(0.05, min(raw_hrs, 24.0 * 365.0))
            since_ts = now - hrs * 3600.0
            if hrs <= 1.5:
                bucket_s = 60
            elif hrs <= 8.0:
                bucket_s = 300
            elif hrs <= 36.0:
                bucket_s = 900
            elif hrs <= 192.0:
                bucket_s = 3600
            else:
                bucket_s = 21600

        raw = self.store.usage_analytics(
            since_ts=since_ts,
            tenant_id=tenant_id or None,
            recipe_id=recipe_id or None,
            bucket_s=bucket_s,
            recent_limit=recent_limit,
        )
        all_recipes = self.models.list_recipes()
        recipe_labels = {r["recipe_id"]: r["label"] for r in all_recipes}
        recipe_families = {r["recipe_id"]: str(r.get("model_family") or "") for r in all_recipes}
        pricing_map = self.list_model_pricing()
        cny_rate = self.get_cny_rate()

        tenant_meta = {t["tenant_id"]: t for t in self.tenants.list_tenants()}
        tenant_meta.setdefault("master", {
            "tenant_id": "master",
            "label": "Cluster Master Key",
            "token_fingerprint": "master-key",
            "learning_mode": "shared",
            "status": "active",
        })
        in_flight = self._gateway.list_in_flight() if self._gateway is not None else []
        in_flight_by_tenant: dict[str, int] = {}
        for item in in_flight:
            tid = str(item.get("tenant_id") or "")
            in_flight_by_tenant[tid] = in_flight_by_tenant.get(tid, 0) + 1

        enriched_tm = [
            self._enrich_cost_fields(row, recipe_families=recipe_families, pricing_map=pricing_map, cny_rate=cny_rate)
            for row in raw["by_tenant_model"]
        ]
        models_by_tenant: dict[str, list[dict[str, Any]]] = {}
        for row in enriched_tm:
            models_by_tenant.setdefault(row["tenant_id"], []).append(row)

        seen_tids: set[str] = set()
        enriched_tenants: list[dict[str, Any]] = []
        for row in raw["by_tenant"]:
            tid = row["tenant_id"]
            seen_tids.add(tid)
            meta = tenant_meta.get(tid) or {}
            t_models = models_by_tenant.get(tid, [])
            t_costs = self._sum_costs(t_models, cny_rate)
            enriched_tenants.append({
                **row,
                **t_costs,
                "label": meta.get("label") or tid,
                "token_fingerprint": meta.get("token_fingerprint") or "—",
                "learning_mode": meta.get("learning_mode") or "off",
                "status": meta.get("status") or "active",
                "in_flight": in_flight_by_tenant.get(tid, 0),
                "models": t_models,
            })
        # Include zero-traffic registered tenants when viewing all tenants so operators see every issued key
        if not tenant_id:
            zero_costs = self._sum_costs([], cny_rate)
            for tid, meta in sorted(tenant_meta.items()):
                if tid in seen_tids or tid == "master":
                    continue
                enriched_tenants.append({
                    "tenant_id": tid,
                    "label": meta.get("label") or tid,
                    "token_fingerprint": meta.get("token_fingerprint") or "—",
                    "learning_mode": meta.get("learning_mode") or "isolated",
                    "status": meta.get("status") or "active",
                    "in_flight": in_flight_by_tenant.get(tid, 0),
                    "requests": 0,
                    "error_requests": 0,
                    "error_rate_pct": 0.0,
                    "prompt_tokens": 0,
                    "cached_tokens": 0,
                    "uncached_prompt_tokens": 0,
                    "cache_hit_pct": 0.0,
                    "generated_tokens": 0,
                    "total_tokens": 0,
                    "avg_decode_tok_s": None,
                    "p50_decode_tok_s": None,
                    "p95_decode_tok_s": None,
                    "avg_prefill_tok_s": None,
                    "p50_prefill_tok_s": None,
                    "avg_ttft_ms": None,
                    "p50_ttft_ms": None,
                    "p95_ttft_ms": None,
                    "avg_tpot_ms": None,
                    "p50_tpot_ms": None,
                    "p95_tpot_ms": None,
                    "avg_total_s": None,
                    "last_active_ts": None,
                    **zero_costs,
                    "models": [],
                })

        # Enrich recent requests with tenant label and exact USD cost
        recent = []
        for req in raw["recent_requests"]:
            tid = str(req.get("tenant_id") or "cluster")
            meta = tenant_meta.get(tid) or {}
            er = self._enrich_cost_fields(req, recipe_families=recipe_families, pricing_map=pricing_map, cny_rate=cny_rate)
            recent.append({**er, "tenant_label": meta.get("label") or tid})

        by_model = [
            {
                **self._enrich_cost_fields(row, recipe_families=recipe_families, pricing_map=pricing_map, cny_rate=cny_rate),
                "recipe_label": recipe_labels.get(row["recipe_id"], row["recipe_id"]),
            }
            for row in raw["by_model"]
        ]

        summary = {**raw["summary"], **self._sum_costs(by_model, cny_rate)}

        return {
            "ts": now,
            "hours": hrs,
            "bucket_s": raw["bucket_s"],
            "filter": {"tenant_id": tenant_id or None, "recipe_id": recipe_id or None},
            "gateway": self.gateway_status(),
            "pricing": pricing_map,
            "cny_rate": cny_rate,
            "summary": summary,
            "by_tenant": enriched_tenants,
            "by_model": by_model,
            "by_tenant_model": enriched_tm,
            "timeseries": raw["timeseries"],
            "in_flight": in_flight,
            "recent_requests": recent,
            "cluster_metrics_tokens": self.store.token_summary(since_ts),
        }

    # --- Unified Snapshot ---

    def overview(self) -> dict[str, Any]:
        now = self._clock()
        hosts = [self.derivers[h["host"]].snapshot(now) for h in self.cluster["hosts"]]
        live = self.recipe_live_status()
        active_rcp = self.detect_active_recipe()
        lease = self.leases.current()
        rprof = (active_rcp.get("runtime_profile") or {}) if isinstance(active_rcp, dict) else {}
        explicit_crit = rprof.get("mem_crit_gib")
        weights_gib = float(rprof.get("weights_per_rank_gib") or 0.0)
        max_ctx = int(rprof.get("max_context") or 0)
        floor_gib = rprof.get("mem_floor_gib")
        if explicit_crit is not None:
            mem_crit_gib = max(0.1, float(explicit_crit))
        elif weights_gib >= 95.0 and max_ctx >= 1048576:
            mem_crit_gib = 0.15
        elif weights_gib >= 95.0:
            mem_crit_gib = 0.35
        elif floor_gib is not None and float(floor_gib) < 8.0:
            mem_crit_gib = max(2.0, min(8.0, float(floor_gib) - 2.0))
        else:
            mem_crit_gib = 8.0
        unrestored = self.store.list_unrestored_leases()
        health = self.health.latest
        if self.switching.is_set():
            health = {"ts": now, "status": "starting", "recipe_id": None, "active": 0, "queued": 0}
        alerts = evaluate_alerts(
            hosts,
            health,
            lease,
            mem_crit_gib=mem_crit_gib,
            unrestored_leases=unrestored,
            now=now,
        )
        recipes = self.models.list_recipes()
        for r in recipes:
            r["live"] = live.get(r["recipe_id"], {"running": 0, "of": 0, "known": False, "full": False})
        recipe_families = {r["recipe_id"]: str(r.get("model_family") or "") for r in recipes}
        pricing_map = self.list_model_pricing()
        cny_rate = self.get_cny_rate()

        def _summary_with_cost(since: float) -> dict[str, Any]:
            raw_u = self.store.usage_totals_by_model(since_ts=since)
            bm = [
                self._enrich_cost_fields(row, recipe_families=recipe_families, pricing_map=pricing_map, cny_rate=cny_rate)
                for row in raw_u["by_model"]
            ]
            return {**raw_u["summary"], **self._sum_costs(bm, cny_rate)}

        usage_24h_summary = _summary_with_cost(now - 86400.0)
        usage_all_summary = _summary_with_cost(0.0)
        active_id = active_rcp["recipe_id"] if active_rcp else None
        model_aliases = self.list_model_aliases()
        selected_alias = next((a["alias"] for a in model_aliases if a.get("is_selected")), None)
        gateway = self.gateway_status()
        repeats = gateway.get("repeated_batches", 0)
        if repeats >= 3:
            alerts.append({"severity": "warn", "what": f"最近有 {repeats} 轮工具调用参数相同，部分结果未变，请核对进度。"})
        return {
            "ts": now,
            "cluster": {"name": self.cluster["name"], "frontend": self.cluster["frontend"], "hosts": self.cluster["host_names"]},
            "control_enabled": self.control_enabled,
            "active_recipe_id": active_id,
            "active_alias": selected_alias,
            "desired_serving": self.leases.get_desired_serving(),
            "health": health,
            "gateway": gateway,
            "kv_cache": self.kv_cache_status(refresh=False),
            "disk_endurance": self.store.disk_endurance_status(),
            "usage_24h": usage_24h_summary,
            "usage_all_time": usage_all_summary,
            "model_aliases": model_aliases,
            "pricing": pricing_map,
            "cny_rate": cny_rate,
            "idle_minutes": round(self.health.idle_minutes(now), 2),
            "hosts": hosts,
            "recipes": recipes,
            "lease": lease,
            "priorities": KIND_PRIORITY,
            "active_jobs": [j for j in self.jobs.list_jobs(limit=25) if j["state"] in ("queued", "waiting_lease", "running")],
            "recent_gates": self.gates.list_gates(limit=10),
            "tenants": self.tenants.list_tenants(),
            "evolution": {
                "active_model_family": active_rcp["model_family"] if active_rcp else "ergo",
                "policy": self.evolution.get_policy(),
                "active_watchdogs": [w for w in self.evolution.list_watchdogs(limit=10) if w["state"] == "soaking"],
                "recent_runs": self.evolution.list_runs(limit=10),
                "memories_total": self.expert_memory.count_memories(status="active"),
                "router_stats": self.router_telemetry.build_readiness_report(
                    model_family=active_rcp["model_family"] if active_rcp else "ergo"
                ),
                "runtime_adapters": (
                    self.dspark_runtime_status(refresh=False, cached_only=True)
                    if (active_rcp and active_rcp.get("model_family") == "ergo")
                    else {"supported": False}
                ),
            },
            "alerts": alerts,
        }
