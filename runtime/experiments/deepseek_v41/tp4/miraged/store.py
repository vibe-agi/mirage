"""Unified SQLite WAL database (`miraged.db`) for Mirage Control Plane & Telemetry.

Single atomic persistence layer holding:
- Telemetry series & tiered rollups (`series`, `t0`, `t1`, `t2`, `requests`, `token_counts`)
- Control-plane state (`meta`, `audit_log`, `leases`, `artifacts`, `recipes`, `jobs`,
  `job_steps`, `gates`, `evo_samples`, `evo_runs`, `watchdogs`)
"""
from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import threading
import time
import uuid
from typing import Any, Iterator

SCHEMA_VERSION = 3

TIER_RETENTION_S = {
    "t0": 24 * 3600,        # raw (~10 s) kept 24 h
    "t1": 14 * 86400,       # 1 min rollups kept 14 d
    "t2": 180 * 86400,      # 5 min rollups kept 180 d
}

_SCHEMA_SQL = """
-- ======================== Telemetry ========================
CREATE TABLE IF NOT EXISTS series (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL
);

CREATE TABLE IF NOT EXISTS t0 (
    sid INTEGER NOT NULL,
    ts REAL NOT NULL,
    v REAL NOT NULL,
    PRIMARY KEY (sid, ts)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS t1 (
    sid INTEGER NOT NULL,
    ts INTEGER NOT NULL,
    v REAL NOT NULL,
    vmin REAL NOT NULL,
    vmax REAL NOT NULL,
    n INTEGER NOT NULL,
    PRIMARY KEY (sid, ts)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS t2 (
    sid INTEGER NOT NULL,
    ts INTEGER NOT NULL,
    v REAL NOT NULL,
    vmin REAL NOT NULL,
    vmax REAL NOT NULL,
    n INTEGER NOT NULL,
    PRIMARY KEY (sid, ts)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    recipe_id TEXT NOT NULL,
    model TEXT NOT NULL,
    status TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    generated_tokens INTEGER NOT NULL DEFAULT 0,
    prefill_tok_s REAL,
    decode_tok_s REAL,
    ttft_s REAL,
    total_s REAL,
    spec_tau REAL
);
CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests(ts DESC);

CREATE TABLE IF NOT EXISTS token_counts (
    ts INTEGER NOT NULL,
    recipe_id TEXT NOT NULL,
    model TEXT NOT NULL,
    requests REAL NOT NULL DEFAULT 0,
    prompt_tokens REAL NOT NULL DEFAULT 0,
    cached_tokens REAL NOT NULL DEFAULT 0,
    generated_tokens REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (ts, recipe_id, model)
) WITHOUT ROWID;

-- ======================== Control Plane ========================
CREATE TABLE IF NOT EXISTS meta (
    k TEXT PRIMARY KEY,
    v TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    resource_kind TEXT NOT NULL,
    resource_id TEXT NOT NULL,
    outcome TEXT NOT NULL,
    detail_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log(ts DESC);

CREATE TABLE IF NOT EXISTS leases (
    lease_id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    kind TEXT NOT NULL,               -- USER_SERVING | OPERATOR_SWITCH | GATE_WINDOW | PACK_BUILD | IDLE_EVOLUTION
    priority INTEGER NOT NULL,
    owner TEXT NOT NULL,
    reason TEXT NOT NULL,
    state TEXT NOT NULL,              -- active | preempting | released | expired | preempted
    t_ceil_mhz INTEGER,
    t_ceil_restored INTEGER NOT NULL DEFAULT 1,
    created_ts REAL NOT NULL,
    heartbeat_ts REAL NOT NULL,
    ttl_s REAL NOT NULL,
    preempt_deadline_ts REAL,
    released_ts REAL,
    metadata_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_leases_scope_state ON leases(scope, state);

CREATE TABLE IF NOT EXISTS tenants (
    tenant_id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    token_sha256 TEXT UNIQUE NOT NULL,
    learning_mode TEXT NOT NULL,      -- off | isolated | shared
    active_adapters_json TEXT NOT NULL, -- {model_family: artifact_id}
    policy_overrides_json TEXT NOT NULL,
    status TEXT NOT NULL,             -- active | disabled
    created_ts REAL NOT NULL,
    updated_ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tenants_token ON tenants(token_sha256);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,               -- base_weights | exl3_weights | overlay | drafter | drafter_adapter | rank_package | engine_release | front_release
    name TEXT NOT NULL,
    source_uri TEXT NOT NULL,
    revision TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    owner_tenant_id TEXT,             -- NULL for shared/cluster artifacts; tenant_id for private LoRA adapters
    hosts_json TEXT NOT NULL,
    acceptance_status TEXT NOT NULL,  -- unverified | verified | invalidated
    verified_at REAL,
    provenance_json TEXT NOT NULL,
    created_ts REAL NOT NULL,
    updated_ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_artifacts_kind_sha ON artifacts(kind, sha256);
CREATE INDEX IF NOT EXISTS idx_artifacts_owner ON artifacts(owner_tenant_id);

CREATE TABLE IF NOT EXISTS recipes (
    recipe_id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    model_family TEXT NOT NULL,       -- deepseek_v41 | glm53_flash | generic
    served_model TEXT NOT NULL,
    base_artifact_id TEXT NOT NULL,
    overlay_artifact_id TEXT,
    drafter_artifact_id TEXT,
    engine_artifact_id TEXT,
    front_artifact_id TEXT,
    deploy_json TEXT NOT NULL,        -- kind, unit, containers, hosts, health_mode, health_path, metrics_path, timeouts
    runtime_profile_json TEXT NOT NULL,
    status TEXT NOT NULL,             -- draft | staging | active | archived
    created_ts REAL NOT NULL,
    updated_ts REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    state TEXT NOT NULL,              -- queued | waiting_lease | running | succeeded | failed | cancelled | preempted | interrupted
    requires_gpu INTEGER NOT NULL,
    priority INTEGER NOT NULL,
    lease_id TEXT,
    recipe_id TEXT,
    parent_job_id TEXT,
    payload_json TEXT NOT NULL,
    result_json TEXT NOT NULL,
    error TEXT,
    progress_pct REAL NOT NULL DEFAULT 0.0,
    current_step TEXT,
    log_path TEXT,
    created_by TEXT NOT NULL,
    created_ts REAL NOT NULL,
    started_ts REAL,
    finished_ts REAL
);
CREATE INDEX IF NOT EXISTS idx_jobs_state_prio ON jobs(state, priority DESC, created_ts ASC);

CREATE TABLE IF NOT EXISTS job_steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    step_idx INTEGER NOT NULL,
    name TEXT NOT NULL,
    state TEXT NOT NULL,
    started_ts REAL,
    finished_ts REAL,
    detail_json TEXT NOT NULL,
    UNIQUE(job_id, step_idx)
);

CREATE TABLE IF NOT EXISTS gates (
    gate_id TEXT PRIMARY KEY,
    recipe_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL DEFAULT 'shared',
    gate_suite TEXT NOT NULL,
    candidate_sha TEXT NOT NULL,
    baseline_sha TEXT NOT NULL,
    t_ceil_mhz INTEGER,
    clock_valid INTEGER NOT NULL,
    twin_verified INTEGER NOT NULL DEFAULT 0,
    verdict TEXT NOT NULL,            -- KEEP | PASS | NOTHING | INCONCLUSIVE | FAILED | ABORTED
    sub_gates_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    evidence_path TEXT,
    job_id TEXT,
    approved_by TEXT,
    approved_ts REAL,
    created_ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_gates_recipe_ts ON gates(recipe_id, created_ts DESC);

CREATE TABLE IF NOT EXISTS evo_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL DEFAULT 'shared',
    session_id TEXT NOT NULL,
    ts REAL NOT NULL,
    model_family TEXT NOT NULL,
    domain_tag TEXT NOT NULL,
    split TEXT NOT NULL,              -- train_pool | recent_heldout
    prompt_tokens INTEGER NOT NULL,
    generated_tokens INTEGER NOT NULL,
    verify_steps INTEGER NOT NULL,
    accepted_tokens INTEGER NOT NULL,
    rejected_positions INTEGER NOT NULL,
    decode_tok_s REAL NOT NULL,
    metadata_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_evo_samples_tenant_family_split ON evo_samples(tenant_id, model_family, split, ts DESC);

CREATE TABLE IF NOT EXISTS evo_runs (
    run_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'shared',
    adapter_scope TEXT NOT NULL DEFAULT 'recipe_drafter', -- recipe_drafter | tenant_adapter
    model_family TEXT NOT NULL,
    recipe_id TEXT NOT NULL,
    baseline_drafter_id TEXT NOT NULL,
    candidate_drafter_id TEXT,
    state TEXT NOT NULL,
    trigger_reason TEXT NOT NULL,
    train_tokens INTEGER NOT NULL DEFAULT 0,
    heldout_anchors INTEGER NOT NULL DEFAULT 0,
    paired_eval_json TEXT NOT NULL,
    resume_state_json TEXT NOT NULL DEFAULT '{}',
    gate_id TEXT,
    job_id TEXT,
    approved_by TEXT,
    created_ts REAL NOT NULL,
    updated_ts REAL NOT NULL,
    finished_ts REAL
);
CREATE INDEX IF NOT EXISTS idx_evo_runs_tenant_family ON evo_runs(tenant_id, model_family, created_ts DESC);

CREATE TABLE IF NOT EXISTS watchdogs (
    watchdog_id TEXT PRIMARY KEY,
    evo_run_id TEXT,
    tenant_id TEXT NOT NULL DEFAULT 'shared',
    adapter_scope TEXT NOT NULL DEFAULT 'recipe_drafter', -- recipe_drafter | tenant_adapter
    model_family TEXT NOT NULL,
    recipe_id TEXT NOT NULL,
    active_drafter_id TEXT NOT NULL,
    rollback_drafter_id TEXT NOT NULL,
    baseline_tau REAL NOT NULL,
    baseline_tok_s REAL NOT NULL,
    max_tau_drop_pct REAL NOT NULL,
    max_error_rate REAL NOT NULL,
    soak_hours REAL NOT NULL,
    state TEXT NOT NULL,              -- soaking | passed | rolled_back | cancelled
    samples_json TEXT NOT NULL,
    started_ts REAL NOT NULL,
    ends_ts REAL NOT NULL,
    finished_ts REAL,
    reason TEXT
);
CREATE INDEX IF NOT EXISTS idx_watchdogs_state ON watchdogs(state, started_ts DESC);

CREATE TABLE IF NOT EXISTS effort_tiers (
    tier_id TEXT PRIMARY KEY,
    model_family TEXT NOT NULL,
    effort_level TEXT NOT NULL,
    recipe_id TEXT NOT NULL,
    precision_mode TEXT NOT NULL,     -- full | fp8 | nvfp4 | exl3
    bpw_target REAL NOT NULL,
    thinking_budget INTEGER NOT NULL,
    verify_tau REAL NOT NULL,
    switch_policy TEXT NOT NULL,      -- prefer_active_fallback | auto_switch | co_resident | strict
    enabled INTEGER NOT NULL DEFAULT 1,
    metadata_json TEXT NOT NULL,
    updated_ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_effort_tiers_family ON effort_tiers(model_family, effort_level);
"""


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def downsample(rows: list[tuple[float, float]], max_points: int) -> list[list[float]]:
    """Bucket-average downsampling preserving first and last points for crisp uPlot charts."""
    if len(rows) <= max_points or max_points < 4:
        return [[float(t), float(v)] for t, v in rows]
    step = len(rows) / float(max_points)
    out: list[list[float]] = []
    idx = 0.0
    n = len(rows)
    while int(idx) < n:
        a = int(idx)
        b = min(n, max(a + 1, int(idx + step)))
        chunk = rows[a:b]
        avg_t = sum(x[0] for x in chunk) / len(chunk)
        avg_v = sum(x[1] for x in chunk) / len(chunk)
        out.append([avg_t, avg_v])
        idx += step
    return out


class MirageStore:
    """Thread-safe unified SQLite WAL store for Mirage telemetry and control plane."""

    def __init__(self, path: str) -> None:
        self.path = path
        if path != ":memory:":
            parent = os.path.dirname(os.path.abspath(path))
            if parent:
                os.makedirs(parent, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._series_cache: dict[str, int] = {}
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.execute(
                "INSERT OR IGNORE INTO meta(k, v) VALUES (?, ?)",
                ("schema_version", str(SCHEMA_VERSION)),
            )
            for row in self._conn.execute("SELECT id, name FROM series"):
                self._series_cache[row["name"]] = int(row["id"])

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextlib.contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        """Acquire RLock and execute an atomic IMMEDIATE transaction."""
        with self._lock:
            in_tx = self._conn.in_transaction
            if not in_tx:
                self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                if not in_tx:
                    self._conn.execute("COMMIT")
            except Exception:
                if not in_tx and self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def query_one(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
            return dict(row) if row is not None else None

    def query_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    # --- Metadata & Audit ---

    def get_meta(self, key: str, default: Any = None) -> Any:
        row = self.query_one("SELECT v FROM meta WHERE k = ?", (key,))
        if row is None:
            return default
        try:
            return json.loads(row["v"])
        except ValueError:
            return row["v"]

    def set_meta(self, key: str, value: Any) -> None:
        encoded = json.dumps(value, sort_keys=True)
        with self.tx() as conn:
            conn.execute(
                "INSERT INTO meta(k, v) VALUES (?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                (key, encoded),
            )

    def audit(
        self,
        *,
        actor: str,
        action: str,
        resource_kind: str,
        resource_id: str,
        outcome: str,
        detail: dict[str, Any] | None = None,
        ts: float | None = None,
    ) -> int:
        now = time.time() if ts is None else ts
        payload = json.dumps(detail or {}, sort_keys=True)
        with self.tx() as conn:
            cur = conn.execute(
                """INSERT INTO audit_log(ts, actor, action, resource_kind, resource_id, outcome, detail_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (now, actor, action, resource_kind, resource_id, outcome, payload),
            )
            return int(cur.lastrowid)

    def list_audit(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self.query_all(
            "SELECT * FROM audit_log ORDER BY ts DESC, id DESC LIMIT ?",
            (max(1, min(limit, 500)),),
        )
        for r in rows:
            r["detail"] = json.loads(r.pop("detail_json"))
        return rows

    # --- Telemetry Series, Rollups, Requests & Tokens ---

    def _sid(self, conn: sqlite3.Connection, name: str) -> int:
        sid = self._series_cache.get(name)
        if sid is not None:
            return sid
        conn.execute("INSERT OR IGNORE INTO series(name) VALUES (?)", (name,))
        row = conn.execute("SELECT id FROM series WHERE name = ?", (name,)).fetchone()
        assert row is not None
        sid = int(row["id"])
        self._series_cache[name] = sid
        return sid

    def put_metrics(self, ts: float, values: dict[str, float]) -> None:
        if not values:
            return
        with self.tx() as conn:
            rows = [(self._sid(conn, k), float(ts), float(v)) for k, v in values.items()]
            conn.executemany("INSERT OR REPLACE INTO t0(sid, ts, v) VALUES (?, ?, ?)", rows)

    def list_series_names(self, prefix: str = "") -> list[str]:
        with self._lock:
            names = sorted(self._series_cache.keys())
        if prefix:
            return [n for n in names if n.startswith(prefix)]
        return names

    def query_series(
        self,
        names: list[str],
        t_from: float,
        t_to: float,
        *,
        max_points: int = 600,
    ) -> dict[str, list[list[float]]]:
        span = max(1.0, t_to - t_from)
        table = "t0" if span <= 12 * 3600 else ("t1" if span <= 7 * 86400 else "t2")
        out: dict[str, list[list[float]]] = {}
        with self._lock:
            for name in names:
                sid = self._series_cache.get(name)
                if sid is None:
                    out[name] = []
                    continue
                rows = self._conn.execute(
                    f"SELECT ts, v FROM {table} WHERE sid = ? AND ts >= ? AND ts <= ? ORDER BY ts ASC",
                    (sid, t_from, t_to),
                ).fetchall()
                if not rows and table != "t0":
                    rows = self._conn.execute(
                        "SELECT ts, v FROM t0 WHERE sid = ? AND ts >= ? AND ts <= ? ORDER BY ts ASC",
                        (sid, t_from, t_to),
                    ).fetchall()
                pairs = [(float(r["ts"]), float(r["v"])) for r in rows]
                out[name] = downsample(pairs, max_points)
        return out

    def rollup_and_prune(self, now: float | None = None) -> None:
        """Roll t0 -> t1 (60s) and t1 -> t2 (300s) and prune expired telemetry."""
        t = time.time() if now is None else now
        with self.tx() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO t1(sid, ts, v, vmin, vmax, n)
                   SELECT sid, (CAST(ts AS INTEGER) / 60) * 60 AS b,
                          AVG(v), MIN(v), MAX(v), COUNT(*)
                   FROM t0
                   WHERE ts >= ?
                   GROUP BY sid, b""",
                (t - 7200,),
            )
            conn.execute(
                """INSERT OR REPLACE INTO t2(sid, ts, v, vmin, vmax, n)
                   SELECT sid, (ts / 300) * 300 AS b,
                          SUM(v * n) / SUM(n), MIN(vmin), MAX(vmax), SUM(n)
                   FROM t1
                   WHERE ts >= ?
                   GROUP BY sid, b""",
                (int(t - 86400),),
            )
            conn.execute("DELETE FROM t0 WHERE ts < ?", (t - TIER_RETENTION_S["t0"],))
            conn.execute("DELETE FROM t1 WHERE ts < ?", (int(t - TIER_RETENTION_S["t1"]),))
            conn.execute("DELETE FROM t2 WHERE ts < ?", (int(t - TIER_RETENTION_S["t2"]),))

    def add_request(
        self,
        *,
        ts: float,
        recipe_id: str,
        model: str,
        status: str,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        generated_tokens: int = 0,
        prefill_tok_s: float | None = None,
        decode_tok_s: float | None = None,
        ttft_s: float | None = None,
        total_s: float | None = None,
        spec_tau: float | None = None,
    ) -> int:
        with self.tx() as conn:
            cur = conn.execute(
                """INSERT INTO requests(
                       ts, recipe_id, model, status, prompt_tokens, cached_tokens, generated_tokens,
                       prefill_tok_s, decode_tok_s, ttft_s, total_s, spec_tau
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    ts, recipe_id, model, status, int(prompt_tokens), int(cached_tokens),
                    int(generated_tokens), prefill_tok_s, decode_tok_s, ttft_s, total_s, spec_tau,
                ),
            )
            return int(cur.lastrowid)

    def recent_requests(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.query_all(
            "SELECT * FROM requests ORDER BY ts DESC, id DESC LIMIT ?",
            (max(1, min(limit, 500)),),
        )

    def add_token_counts(self, ts: float, recipe_id: str, per_model: dict[str, dict[str, float]]) -> None:
        bucket = (int(ts) // 60) * 60
        with self.tx() as conn:
            for model, counts in per_model.items():
                if not any(counts.get(k, 0.0) > 0 for k in ("requests", "prompt", "cached", "generated")):
                    continue
                conn.execute(
                    """INSERT INTO token_counts(ts, recipe_id, model, requests, prompt_tokens, cached_tokens, generated_tokens)
                       VALUES (?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(ts, recipe_id, model) DO UPDATE SET
                           requests = requests + excluded.requests,
                           prompt_tokens = prompt_tokens + excluded.prompt_tokens,
                           cached_tokens = cached_tokens + excluded.cached_tokens,
                           generated_tokens = generated_tokens + excluded.generated_tokens""",
                    (
                        bucket,
                        recipe_id,
                        model,
                        float(counts.get("requests", 0.0)),
                        float(counts.get("prompt", 0.0)),
                        float(counts.get("cached", 0.0)),
                        float(counts.get("generated", 0.0)),
                    ),
                )

    def token_summary(self, since_ts: float) -> list[dict[str, Any]]:
        return self.query_all(
            """SELECT recipe_id, model,
                      SUM(requests) AS requests,
                      SUM(prompt_tokens) AS prompt_tokens,
                      SUM(cached_tokens) AS cached_tokens,
                      SUM(generated_tokens) AS generated_tokens
               FROM token_counts WHERE ts >= ?
               GROUP BY recipe_id, model
               ORDER BY generated_tokens DESC""",
            (int(since_ts),),
        )
