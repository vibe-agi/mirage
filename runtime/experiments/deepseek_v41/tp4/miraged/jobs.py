"""Unified SQLite-backed Job Queue, Disk Log Streamer, and SSE Event Bus (`miraged.jobs`).

Key invariants:
- Concurrent CPU/network jobs (`model_download`, `model_verify`, `model_distribute`) up to `max_bg_jobs`
- Strictly serialized GPU jobs (`recipe_switch`, `gate_window`, `model_pack`, `evo_*`) via `LeaseManager`
- Active priority preemption: a queued higher-priority GPU job automatically invokes `LeaseManager.acquire`
  to preempt a lower-priority running GPU job (e.g. `OPERATOR_SWITCH` preempts `IDLE_EVOLUTION`)
- Bounded memory on hub (`MemoryMax=300M`): logs write directly to `<log_dir>/<job_id>.log`
- Crash recovery on restart: previously active jobs are marked `interrupted` cleanly
"""
from __future__ import annotations

import collections
import json
import os
import threading
import time
from typing import Any, Callable

from .leases import KIND_PRIORITY, LeaseError, LeaseManager
from .store import MirageStore, new_id

VALID_JOB_KINDS = frozenset({
    "model_download",
    "model_verify",
    "model_pack",
    "model_distribute",
    "exl3_inspect",
    "exl3_pack",
    "recipe_switch",
    "kv_maintenance_restart",
    "gate_window",
    "evo_extract",
    "evo_train",
    "evo_gate",
    "evo_promote",
    "evo_cycle",
    "custom_ops",
})
TERMINAL_STATES = frozenset({"succeeded", "failed", "cancelled", "preempted", "interrupted"})


class JobError(RuntimeError):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class EventBus:
    """Bounded thread-safe pub/sub event bus powering `/api/events` SSE."""

    def __init__(self, max_history: int = 400) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._seq = 0
        self._history: collections.deque[dict[str, Any]] = collections.deque(maxlen=max_history)

    def publish(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        with self._cond:
            self._seq += 1
            ev = {"seq": self._seq, "ts": time.time(), "type": event_type, "data": payload}
            self._history.append(ev)
            self._cond.notify_all()
            return ev

    def since(self, last_seq: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            return [ev for ev in self._history if ev["seq"] > last_seq]

    def wait_next(self, last_seq: int, timeout_s: float = 15.0) -> list[dict[str, Any]]:
        deadline = time.monotonic() + timeout_s
        with self._cond:
            while True:
                items = [ev for ev in self._history if ev["seq"] > last_seq]
                if items:
                    return items
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return []
                self._cond.wait(timeout=rem)


class JobContext:
    def __init__(
        self,
        engine: "JobEngine",
        job_id: str,
        log_path: str,
        cancel_event: threading.Event,
        preempt_event: threading.Event,
    ) -> None:
        self._engine = engine
        self.job_id = job_id
        self.log_path = log_path
        self._cancel = cancel_event
        self._preempt = preempt_event
        self._lease_id: str | None = None

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    @property
    def preempted(self) -> bool:
        return self._preempt.is_set()

    @property
    def should_stop(self) -> bool:
        return self._cancel.is_set() or self._preempt.is_set()

    def log(self, message: str) -> None:
        self._engine.append_log(self.job_id, self.log_path, message)

    def set_progress(self, pct: float, step_name: str | None = None) -> None:
        self._engine.update_progress(self.job_id, pct, step_name)

    def update_step(self, step_idx: int, state: str, detail: dict[str, Any] | None = None) -> None:
        self._engine.update_step(self.job_id, step_idx, state, detail)

    def heartbeat_lease(self) -> None:
        if self._lease_id:
            try:
                self._engine.leases.heartbeat(self._lease_id, owner=self.job_id)
            except LeaseError:
                pass


JobHandler = Callable[[dict[str, Any], JobContext], dict[str, Any]]


def _decode_job(row: dict[str, Any], steps: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    out = dict(row)
    out["requires_gpu"] = bool(out["requires_gpu"])
    out["payload"] = json.loads(out.pop("payload_json"))
    out["result"] = json.loads(out.pop("result_json"))
    if steps is not None:
        out["steps"] = [{**dict(s), "detail": json.loads(s["detail_json"])} for s in steps]
        for s in out["steps"]:
            s.pop("detail_json", None)
    return out


class JobEngine:
    """Asynchronous SQLite job queue integrated with `LeaseManager` and `EventBus`."""

    def __init__(
        self,
        store: MirageStore,
        leases: LeaseManager,
        *,
        log_dir: str,
        events: EventBus | None = None,
        max_bg_jobs: int = 2,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.store = store
        self.leases = leases
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        self.events = events or EventBus()
        self.max_bg_jobs = max(1, max_bg_jobs)
        self._clock = clock

        self._lock = threading.RLock()
        self._wakeup = threading.Event()
        self._stop = threading.Event()
        self._handlers: dict[str, JobHandler] = {}
        self._active_cancel: dict[str, threading.Event] = {}
        self._active_preempt: dict[str, threading.Event] = {}
        self._active_threads: dict[str, threading.Thread] = {}
        self._scheduler_thread: threading.Thread | None = None
        self._recover_interrupted()

    @staticmethod
    def _close_failed_runs(conn, now: float) -> None:
        # Only unfinished runs owned by an unsuccessful job. A checkpointed
        # preemption or a completed gate must keep its own state.
        conn.execute(
            """UPDATE evo_runs SET state='failed', updated_ts=?,
                      finished_ts=COALESCE((SELECT finished_ts FROM jobs WHERE job_id=evo_runs.job_id), ?)
               WHERE state IN ('triggered', 'extracting', 'training', 'gating')
               AND job_id IN (SELECT job_id FROM jobs WHERE kind='evo_cycle'
                              AND state IN ('failed', 'interrupted', 'cancelled'))""",
            (now, now),
        )

    def _recover_interrupted(self) -> None:
        now = self._clock()
        rows = self.store.query_all("SELECT job_id FROM jobs WHERE state IN ('running', 'waiting_lease')")
        interrupted_ids = {r["job_id"] for r in rows}
        if rows:
            with self.store.tx() as conn:
                for r in rows:
                    conn.execute(
                        "UPDATE jobs SET state='interrupted', error='hub restarted while job active', finished_ts=? WHERE job_id=?",
                        (now, r["job_id"]),
                    )
        with self.store.tx() as conn:
            self._close_failed_runs(conn, now)
        # Release any orphaned GPU lease owned by a job that was just interrupted
        # (or already in a terminal state from an earlier crash).
        active_lease = self.leases.current()
        if active_lease is not None:
            owner = str(active_lease.get("owner") or "")
            meta_job = str((active_lease.get("metadata") or {}).get("job_id") or "")
            candidate_ids = {cid for cid in (owner, meta_job) if cid.startswith("job-")}
            release_orphan = bool(candidate_ids & interrupted_ids)
            if not release_orphan and candidate_ids:
                for cid in candidate_ids:
                    jrow = self.store.query_one("SELECT state FROM jobs WHERE job_id = ?", (cid,))
                    if jrow is not None and jrow["state"] in TERMINAL_STATES:
                        release_orphan = True
                        break
            if release_orphan:
                try:
                    self.leases.release(active_lease["lease_id"], actor="crash_recovery", force=True)
                except Exception:
                    pass

    def register_handler(self, kind: str, handler: JobHandler) -> None:
        if kind not in VALID_JOB_KINDS:
            raise JobError(f"unknown job kind: {kind}")
        with self._lock:
            self._handlers[kind] = handler

    def start(self) -> None:
        with self._lock:
            if self._scheduler_thread is not None and self._scheduler_thread.is_alive():
                return
            self._stop.clear()
            t = threading.Thread(target=self._scheduler_loop, name="miraged-scheduler", daemon=True)
            t.start()
            self._scheduler_thread = t

    def stop(self, timeout_s: float = 5.0) -> None:
        self._stop.set()
        self._wakeup.set()
        t = self._scheduler_thread
        if t is not None:
            t.join(timeout=timeout_s)
        with self._lock:
            for ev in self._active_cancel.values():
                ev.set()
            threads = list(self._active_threads.values())
        for wt in threads:
            wt.join(timeout=timeout_s)

    def _default_priority(self, kind: str) -> int:
        if kind.startswith("evo_"):
            return KIND_PRIORITY["IDLE_EVOLUTION"]
        if kind in ("recipe_switch", "kv_maintenance_restart"):
            return KIND_PRIORITY["OPERATOR_SWITCH"]
        if kind == "gate_window":
            return KIND_PRIORITY["GATE_WINDOW"]
        return KIND_PRIORITY["PACK_BUILD"]

    def _lease_kind_for_job(self, job: dict[str, Any]) -> str:
        k = job["kind"]
        if k.startswith("evo_"):
            return "IDLE_EVOLUTION"
        if k in ("recipe_switch", "kv_maintenance_restart"):
            return "OPERATOR_SWITCH"
        if k == "gate_window":
            return "GATE_WINDOW"
        return "PACK_BUILD"

    def submit(
        self,
        *,
        kind: str,
        title: str,
        payload: dict[str, Any] | None = None,
        requires_gpu: bool = False,
        priority: int | None = None,
        steps: list[str] | None = None,
        recipe_id: str | None = None,
        parent_job_id: str | None = None,
        actor: str = "operator",
    ) -> dict[str, Any]:
        if kind not in VALID_JOB_KINDS:
            raise JobError(f"invalid job kind: {kind}", status_code=400)
        if not title or not title.strip():
            raise JobError("job title is required", status_code=400)

        prio = self._default_priority(kind) if priority is None else int(priority)
        job_id = new_id("job")
        now = self._clock()
        log_path = os.path.join(self.log_dir, f"{job_id}.log")
        step_names = list(steps or ["execute"])

        with self.store.tx() as conn:
            conn.execute(
                """INSERT INTO jobs(
                       job_id, kind, title, state, requires_gpu, priority, lease_id,
                       recipe_id, parent_job_id, payload_json, result_json, error,
                       progress_pct, current_step, log_path, created_by, created_ts
                   ) VALUES (?, ?, ?, 'queued', ?, ?, NULL, ?, ?, ?, '{}', NULL, 0.0, NULL, ?, ?, ?)""",
                (
                    job_id, kind, title.strip(), 1 if requires_gpu else 0, prio,
                    recipe_id, parent_job_id, json.dumps(payload or {}, sort_keys=True),
                    log_path, actor, now,
                ),
            )
            for idx, name in enumerate(step_names):
                conn.execute(
                    "INSERT INTO job_steps(job_id, step_idx, name, state, detail_json) VALUES (?, ?, ?, 'pending', '{}')",
                    (job_id, idx, name),
                )
        job = self.get(job_id)
        assert job is not None
        self.store.audit(
            actor=actor,
            action="job_submit",
            resource_kind="job",
            resource_id=job_id,
            outcome="queued",
            detail={"kind": kind, "requires_gpu": requires_gpu, "priority": prio},
            ts=now,
        )
        self.events.publish("job.queued", {"job": job})
        self._wakeup.set()
        return job

    def cancel(self, job_id: str, *, actor: str = "operator", reason: str = "cancelled by operator") -> dict[str, Any]:
        now = self._clock()
        with self._lock:
            job = self.get(job_id)
            if job is None:
                raise JobError(f"job not found: {job_id}", status_code=404)
            if job["state"] in TERMINAL_STATES:
                return job
            if job["state"] in ("queued", "waiting_lease"):
                with self.store.tx() as conn:
                    conn.execute(
                        "UPDATE jobs SET state='cancelled', error=?, finished_ts=? WHERE job_id=?",
                        (reason, now, job_id),
                    )
                    conn.execute(
                        "UPDATE job_steps SET state='cancelled' WHERE job_id=? AND state='pending'",
                        (job_id,),
                    )
                updated = self.get(job_id)
                assert updated is not None
                self.events.publish("job.cancelled", {"job": updated})
                return updated
            ev = self._active_cancel.get(job_id)
            if ev is not None:
                ev.set()
            self.append_log(job_id, job["log_path"] or os.path.join(self.log_dir, f"{job_id}.log"), f"CANCEL requested by {actor}: {reason}")
            return job

    def notify_preempt(self, job_id: str, reason: str) -> None:
        with self._lock:
            ev = self._active_preempt.get(job_id)
            if ev is not None:
                ev.set()
            job = self.get(job_id)
            if job and job.get("log_path"):
                self.append_log(job_id, job["log_path"], f"PREEMPT requested: {reason}")

    def append_log(self, job_id: str, log_path: str, message: str) -> None:
        ts_str = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self._clock()))
        line = f"{ts_str} {message.rstrip()}\n"
        with self._lock:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(line)
        self.events.publish("job.log", {"job_id": job_id, "line": line.rstrip("\n")})

    def read_log(self, job_id: str, *, offset: int = 0, max_bytes: int = 65536) -> dict[str, Any]:
        job = self.get(job_id)
        if job is None:
            raise JobError(f"job not found: {job_id}", status_code=404)
        path = job.get("log_path")
        if not path or not os.path.exists(path):
            return {"job_id": job_id, "offset": 0, "next_offset": 0, "size": 0, "text": "", "done": job["state"] in TERMINAL_STATES}
        size = os.path.getsize(path)
        start = max(0, min(offset, size))
        with open(path, "rb") as f:
            f.seek(start)
            data = f.read(max(1, min(max_bytes, 262144)))
        return {
            "job_id": job_id,
            "offset": start,
            "next_offset": start + len(data),
            "size": size,
            "text": data.decode("utf-8", errors="replace"),
            "done": job["state"] in TERMINAL_STATES,
        }

    def update_progress(self, job_id: str, pct: float, step_name: str | None = None) -> None:
        clamped = max(0.0, min(100.0, float(pct)))
        with self.store.tx() as conn:
            if step_name is not None:
                conn.execute("UPDATE jobs SET progress_pct=?, current_step=? WHERE job_id=?", (clamped, step_name, job_id))
            else:
                conn.execute("UPDATE jobs SET progress_pct=? WHERE job_id=?", (clamped, job_id))
        self.events.publish("job.progress", {"job_id": job_id, "progress_pct": clamped, "current_step": step_name})

    def update_step(self, job_id: str, step_idx: int, state: str, detail: dict[str, Any] | None = None) -> None:
        now = self._clock()
        with self.store.tx() as conn:
            if state == "running":
                conn.execute(
                    "UPDATE job_steps SET state=?, started_ts=?, detail_json=? WHERE job_id=? AND step_idx=?",
                    (state, now, json.dumps(detail or {}, sort_keys=True), job_id, step_idx),
                )
            elif state in ("succeeded", "failed", "skipped", "cancelled"):
                conn.execute(
                    "UPDATE job_steps SET state=?, finished_ts=?, detail_json=? WHERE job_id=? AND step_idx=?",
                    (state, now, json.dumps(detail or {}, sort_keys=True), job_id, step_idx),
                )
            else:
                conn.execute(
                    "UPDATE job_steps SET state=?, detail_json=? WHERE job_id=? AND step_idx=?",
                    (state, json.dumps(detail or {}, sort_keys=True), job_id, step_idx),
                )
        self.events.publish("job.step", {"job_id": job_id, "step_idx": step_idx, "state": state})

    def get(self, job_id: str) -> dict[str, Any] | None:
        row = self.store.query_one("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
        if row is None:
            return None
        steps = self.store.query_all(
            "SELECT step_idx, name, state, started_ts, finished_ts, detail_json "
            "FROM job_steps WHERE job_id = ? ORDER BY step_idx ASC",
            (job_id,),
        )
        return _decode_job(row, steps)

    def list_jobs(self, *, state: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        if state:
            rows = self.store.query_all(
                "SELECT job_id FROM jobs WHERE state = ? ORDER BY created_ts DESC LIMIT ?",
                (state, max(1, min(limit, 200))),
            )
        else:
            rows = self.store.query_all(
                "SELECT job_id FROM jobs ORDER BY created_ts DESC LIMIT ?",
                (max(1, min(limit, 200)),),
            )
        return [j for r in rows if (j := self.get(r["job_id"])) is not None]

    def dispatch_once(self) -> int:
        started = 0
        with self._lock:
            for jid in list(self._active_threads):
                if not self._active_threads[jid].is_alive():
                    self._active_threads.pop(jid, None)
                    self._active_cancel.pop(jid, None)
                    self._active_preempt.pop(jid, None)

            running_bg = sum(
                1 for jid in self._active_threads
                if (j := self.get(jid)) is not None and not j["requires_gpu"]
            )
            running_gpu = sum(
                1 for jid in self._active_threads
                if (j := self.get(jid)) is not None and j["requires_gpu"]
            )

            candidates = self.store.query_all(
                "SELECT job_id FROM jobs WHERE state IN ('queued', 'waiting_lease') "
                "ORDER BY priority DESC, created_ts ASC"
            )
            for row in candidates:
                job = self.get(row["job_id"])
                if job is None or job["job_id"] in self._active_threads or job["kind"] not in self._handlers:
                    continue
                if job["requires_gpu"]:
                    lease_kind = self._lease_kind_for_job(job)
                    cur_lease = self.leases.current()
                    # If another GPU job is running at >= priority, wait; if lower priority, trigger preemption!
                    if running_gpu > 0 and (cur_lease is None or cur_lease["priority"] >= KIND_PRIORITY[lease_kind]):
                        continue
                    try:
                        lease = self.leases.acquire(
                            kind=lease_kind,
                            owner=job["job_id"],
                            reason=f"job {job['kind']}: {job['title']}",
                            ttl_s=float(job["payload"].get("lease_ttl_s", 1800.0)),
                            t_ceil_mhz=job["payload"].get("t_ceil_mhz"),
                            preempt_grace_s=float(job["payload"].get("preempt_grace_s", 15.0)),
                            metadata={"job_id": job["job_id"], "job_kind": job["kind"]},
                        )
                    except LeaseError:
                        if job["state"] != "waiting_lease":
                            with self.store.tx() as conn:
                                conn.execute("UPDATE jobs SET state='waiting_lease' WHERE job_id=?", (job["job_id"],))
                        continue
                    running_gpu += 1
                    self._spawn_worker(job, lease_id=lease["lease_id"])
                    started += 1
                else:
                    if running_bg >= self.max_bg_jobs:
                        continue
                    running_bg += 1
                    self._spawn_worker(job, lease_id=None)
                    started += 1
        return started

    def _spawn_worker(self, job: dict[str, Any], *, lease_id: str | None) -> None:
        job_id = job["job_id"]
        now = self._clock()
        with self.store.tx() as conn:
            conn.execute(
                "UPDATE jobs SET state='running', lease_id=?, started_ts=? WHERE job_id=?",
                (lease_id, now, job_id),
            )
        cancel_ev = threading.Event()
        preempt_ev = threading.Event()
        self._active_cancel[job_id] = cancel_ev
        self._active_preempt[job_id] = preempt_ev
        ctx = JobContext(self, job_id, job["log_path"], cancel_ev, preempt_ev)
        ctx._lease_id = lease_id
        handler = self._handlers[job["kind"]]
        self.events.publish("job.started", {"job_id": job_id, "lease_id": lease_id})

        def _run() -> None:
            final_state = "succeeded"
            err_text: str | None = None
            result: dict[str, Any] = {}
            try:
                ctx.log(f"START {job['kind']}: {job['title']}" + (f" (lease={lease_id})" if lease_id else ""))
                result = handler(job, ctx) or {}
                if ctx.preempted:
                    final_state = "preempted"
                    err_text = "preempted by higher-priority cluster lease"
                elif ctx.cancelled:
                    final_state = "cancelled"
                    err_text = "cancelled"
            except Exception as exc:
                if ctx.preempted:
                    final_state = "preempted"
                    err_text = f"preempted: {exc}"
                elif ctx.cancelled:
                    final_state = "cancelled"
                    err_text = f"cancelled: {exc}"
                else:
                    final_state = "failed"
                    err_text = f"{type(exc).__name__}: {exc}"
                ctx.log(f"ERROR: {err_text}")
            finally:
                end_ts = self._clock()
                cur = self.get(job_id)
                pct = 100.0 if final_state == "succeeded" else float((cur or {}).get("progress_pct", 0.0))
                with self.store.tx() as conn:
                    conn.execute(
                        "UPDATE jobs SET state=?, result_json=?, error=?, progress_pct=?, finished_ts=? WHERE job_id=?",
                        (final_state, json.dumps(result, sort_keys=True), err_text, pct, end_ts, job_id),
                    )
                    if job["kind"] == "evo_cycle" and final_state in ("failed", "cancelled"):
                        self._close_failed_runs(conn, end_ts)
                ctx.log(f"END state={final_state}")
                if lease_id:
                    try:
                        self.leases.release(lease_id, actor=job_id, force=True)
                    except LeaseError:
                        pass
                finished = self.get(job_id)
                self.store.audit(
                    actor=job["created_by"],
                    action=f"job_{final_state}",
                    resource_kind="job",
                    resource_id=job_id,
                    outcome=final_state,
                    detail={"kind": job["kind"], "error": err_text},
                    ts=end_ts,
                )
                self.events.publish("job.finished", {"job": finished})
                self._wakeup.set()

        t = threading.Thread(target=_run, name=f"job-{job_id[-6:]}", daemon=True)
        self._active_threads[job_id] = t
        t.start()

    def _scheduler_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.dispatch_once()
            except Exception:
                pass
            self._wakeup.wait(timeout=0.35)
            self._wakeup.clear()
