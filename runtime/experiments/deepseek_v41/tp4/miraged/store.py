"""Unified SQLite WAL database (`miraged.db`) for Mirage Control Plane & Telemetry.

Single atomic persistence layer holding:
- Telemetry series & rollups (`series`, `t0`, `telemetry_blocks`, legacy `t1` / `t2`)
- Control-plane state (`meta`, `audit_log`, `leases`, `artifacts`, `recipes`, `jobs`,
  `job_steps`, `gates`, `evo_samples`, `evo_runs`, `watchdogs`)
"""
from __future__ import annotations

import bisect
import collections
import contextlib
import json
import os
import sqlite3
import struct
import threading
import time
import uuid
import zlib
from typing import Any, Iterator

SCHEMA_VERSION = 6

# A block contains up to 4096 rows sorted by (series, timestamp). Store
# whole columns together so zlib can compress repeated samples and IDs.
# All numeric fields keep their original SQLite 64-bit precision.
_BLOCK_ROWS = 4096
_COLUMNS = "qqdddq"  # sid, timestamp, average, min, max, count
_ROW_BYTES = struct.calcsize("<" + _COLUMNS)

TIER_RETENTION_S = {
    "t0": 24 * 3600,        # raw (~10 s) kept 24 h (only written in 'standard' mode)
    "t1": 14 * 86400,       # 1 min rollups kept 14 d
    "t2": 180 * 86400,      # 5 min rollups kept 180 d
}

RAM_T0_MAX_POINTS = 2160    # ~6 hours @ 10 s per series

DISK_WRITE_LEVELS: dict[str, dict[str, Any]] = {
    "ram_only": {
        "flush_s": 0,
        "persist_t0": False,
        "persist_t1": False,
        "persist_t2": False,
        "label": "RAM Only (Zero Telemetry Writes)",
        "desc": "All telemetry stays in RAM (6h live 10s + 24h rollups). Zero SSD wear while idle.",
    },
    "minimal": {
        "flush_s": 1800,
        "persist_t0": False,
        "persist_t1": False,
        "persist_t2": True,
        "label": "Minimal (30m · 5-min Rollups)",
        "desc": "Live 10s charts served from RAM; only completed 5-min rollups flushed every 30 min.",
    },
    "low": {
        "flush_s": 600,
        "persist_t0": False,
        "persist_t1": True,
        "persist_t2": True,
        "label": "Low (Recommended · 10m Batched)",
        "desc": "Live 10s charts served from RAM; only completed 1m/5m rollups flushed once every 10 min.",
    },
    "standard": {
        "flush_s": 60,
        "persist_t0": True,
        "persist_t1": True,
        "persist_t2": True,
        "label": "Standard (60s Batched Raw + Rollups)",
        "desc": "Batches 10s raw samples + incremental rollups into 1 tx per minute (for debugging).",
    },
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

-- Keep existing t1/t2 history readable in place. A flush appends a few
-- adjacent pages, rather than dirtying a separate leaf for each series.
CREATE TABLE IF NOT EXISTS telemetry_blocks (
    tier TEXT NOT NULL,
    first_ts INTEGER NOT NULL,
    last_ts INTEGER NOT NULL,
    payload BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_telemetry_blocks_tier_time ON telemetry_blocks(tier, last_ts);

CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    tenant_id TEXT NOT NULL DEFAULT 'cluster',
    recipe_id TEXT NOT NULL,
    model TEXT NOT NULL,
    endpoint TEXT NOT NULL DEFAULT '',
    stream INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    generated_tokens INTEGER NOT NULL DEFAULT 0,
    prefill_tok_s REAL,
    decode_tok_s REAL,
    ttft_s REAL,
    tpot_ms REAL,
    total_s REAL,
    spec_tau REAL,
    client_ip TEXT,
    error_msg TEXT
);
CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests(ts DESC);

CREATE TABLE IF NOT EXISTS tenant_usage_buckets (
    ts INTEGER NOT NULL,
    tenant_id TEXT NOT NULL,
    recipe_id TEXT NOT NULL,
    model TEXT NOT NULL,
    requests INTEGER NOT NULL DEFAULT 0,
    error_requests INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    generated_tokens INTEGER NOT NULL DEFAULT 0,
    ttft_sum_s REAL NOT NULL DEFAULT 0,
    ttft_count INTEGER NOT NULL DEFAULT 0,
    decode_tok_s_sum REAL NOT NULL DEFAULT 0,
    decode_tok_s_count INTEGER NOT NULL DEFAULT 0,
    prefill_tok_s_sum REAL NOT NULL DEFAULT 0,
    prefill_tok_s_count INTEGER NOT NULL DEFAULT 0,
    tpot_ms_sum REAL NOT NULL DEFAULT 0,
    tpot_ms_count INTEGER NOT NULL DEFAULT 0,
    total_s_sum REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (ts, tenant_id, recipe_id, model)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_tenant_usage_ts ON tenant_usage_buckets(ts DESC);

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
CREATE INDEX IF NOT EXISTS idx_evo_samples_tenant_session ON evo_samples(tenant_id, session_id);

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

CREATE TABLE IF NOT EXISTS tenant_memories (
    memory_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    category TEXT NOT NULL,           -- preference | codebase | tool_pattern | pitfall | workflow
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.8,
    hits INTEGER NOT NULL DEFAULT 0,
    source_session_id TEXT,
    status TEXT NOT NULL DEFAULT 'active', -- proposed | active | disabled
    created_ts REAL NOT NULL,
    updated_ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tenant_memories_tid ON tenant_memories(tenant_id, status, updated_ts DESC);

CREATE TABLE IF NOT EXISTS session_playbook_pins (
    tenant_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    playbook_text TEXT NOT NULL,
    memory_ids_json TEXT NOT NULL DEFAULT '[]',
    updated_ts REAL NOT NULL,
    PRIMARY KEY (tenant_id, session_id)
);
CREATE INDEX IF NOT EXISTS idx_session_playbook_pins_ts ON session_playbook_pins(updated_ts DESC);

CREATE TABLE IF NOT EXISTS router_expert_windows (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    window_id TEXT UNIQUE NOT NULL,
    ts REAL NOT NULL,
    model_family TEXT NOT NULL,
    source TEXT NOT NULL,
    num_moe_layers INTEGER NOT NULL,
    num_experts INTEGER NOT NULL,
    prefill_tokens INTEGER NOT NULL DEFAULT 0,
    decode_tokens INTEGER NOT NULL DEFAULT 0,
    payload_zlib BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_router_windows_family_ts ON router_expert_windows(model_family, ts DESC, id DESC);

CREATE TABLE IF NOT EXISTS rsi_runs (
    rsi_run_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    ts REAL NOT NULL,
    trajectories_total INTEGER NOT NULL DEFAULT 0,
    candidates_mined INTEGER NOT NULL DEFAULT 0,
    proposals_created INTEGER NOT NULL DEFAULT 0,
    summary_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_rsi_runs_tenant_ts ON rsi_runs(tenant_id, ts DESC);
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

    def __init__(self, path: str, *, disk_write_level: str | None = None) -> None:
        self.path = path
        self._started = time.monotonic()
        if path != ":memory:":
            parent = os.path.dirname(os.path.abspath(path))
            if parent:
                os.makedirs(parent, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._series_cache: dict[str, int] = {}
        self._ram_t0: dict[str, collections.deque[tuple[float, float]]] = {}
        self._pending_t0: list[tuple[str, float, float]] = []
        self._t1_acc: dict[tuple[str, int], list[float]] = {}
        self._t2_acc: dict[tuple[str, int], list[float]] = {}
        self._disk_stats: dict[str, Any] = {
            "flushes": 0,
            "rows_t0": 0,
            "rows_t1": 0,
            "rows_t2": 0,
            "last_flush_ts": None,
            "last_prune_ts": 0.0,
        }
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.execute("PRAGMA temp_store=MEMORY")
            self._conn.execute("PRAGMA wal_autocheckpoint=2000")
            self._conn.executescript(_SCHEMA_SQL)
            self._migrate_schema()
            self._conn.execute(
                "INSERT INTO meta(k, v) VALUES (?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                ("schema_version", str(SCHEMA_VERSION)),
            )
            for row in self._conn.execute("SELECT id, name FROM series"):
                self._series_cache[row["name"]] = int(row["id"])
        stored_level = self.get_meta("disk_write_level")
        chosen = disk_write_level or (stored_level if stored_level in DISK_WRITE_LEVELS else "low")
        if chosen not in DISK_WRITE_LEVELS:
            chosen = "low"
        self._disk_write_level: str = chosen
        if disk_write_level is not None and disk_write_level != stored_level:
            self.set_meta("disk_write_level", chosen)

    def get_disk_write_level(self) -> str:
        with self._lock:
            return self._disk_write_level

    def set_disk_write_level(self, level: str) -> dict[str, Any]:
        lvl = (level or "").strip().lower()
        if lvl not in DISK_WRITE_LEVELS:
            raise ValueError(f"invalid disk_write_level '{level}' (expected one of {sorted(DISK_WRITE_LEVELS)})")
        with self._lock:
            prev = self._disk_write_level
            self._disk_write_level = lvl
            if lvl != "standard":
                self._pending_t0.clear()
        self.set_meta("disk_write_level", lvl)
        if prev != lvl and lvl != "ram_only":
            self.flush_telemetry(force=True)
        return self.disk_endurance_status()

    def disk_endurance_status(self) -> dict[str, Any]:
        db_bytes = 0
        wal_bytes = 0
        if self.path != ":memory:":
            try:
                db_bytes = os.path.getsize(self.path)
            except OSError:
                pass
            try:
                wal_bytes = os.path.getsize(self.path + "-wal")
            except OSError:
                pass
        proc_write_bytes: int | None = None
        try:
            with open("/proc/self/io", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("write_bytes:"):
                        proc_write_bytes = int(line.split(":", 1)[1].strip())
                        break
        except OSError:
            pass
        with self._lock:
            lvl = self._disk_write_level
            ram_pts = sum(len(q) for q in self._ram_t0.values())
            pending_t1 = len(self._t1_acc)
            pending_t2 = len(self._t2_acc)
            pending_t0 = len(self._pending_t0)
            stats = dict(self._disk_stats)
        cfg = DISK_WRITE_LEVELS[lvl]
        elapsed = time.monotonic() - self._started
        # Report process writes, including SQLite checkpoints. Avoid extrapolating
        # a startup burst before the first complete flush interval.
        daily_mb = None
        if proc_write_bytes is not None and elapsed >= max(600, cfg["flush_s"]):
            daily_mb = round(proc_write_bytes / 1e6 * 86400 / elapsed, 2)
        return {
            "level": lvl,
            "config": cfg,
            "levels": DISK_WRITE_LEVELS,
            "db_mb": round(db_bytes / 1e6, 2),
            "wal_mb": round(wal_bytes / 1e6, 2),
            "process_write_mb": round(proc_write_bytes / 1e6, 2) if proc_write_bytes is not None else None,
            "process_write_mb_per_day": daily_mb,
            "ram_series_count": len(self._ram_t0),
            "ram_points_buffered": ram_pts,
            "pending_buckets": {"t0": pending_t0, "t1": pending_t1, "t2": pending_t2},
            "stats": stats,
        }

    def _migrate_schema(self) -> None:
        """Idempotently migrate existing v2 databases to v3 (per-tenant request & speed columns)."""
        cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(requests)")}
        additions = (
            ("tenant_id", "TEXT NOT NULL DEFAULT 'cluster'"),
            ("endpoint", "TEXT NOT NULL DEFAULT ''"),
            ("stream", "INTEGER NOT NULL DEFAULT 0"),
            ("tpot_ms", "REAL"),
            ("client_ip", "TEXT"),
            ("error_msg", "TEXT"),
        )
        for name, spec in additions:
            if name not in cols:
                self._conn.execute(f"ALTER TABLE requests ADD COLUMN {name} {spec}")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_requests_tenant_ts ON requests(tenant_id, ts DESC)")
        # Replace legacy (last_ts, tier) index with leading-tier (tier, last_ts) for range scans & pruning.
        self._conn.execute("DROP INDEX IF EXISTS idx_telemetry_blocks_time")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_telemetry_blocks_tier_time ON telemetry_blocks(tier, last_ts)"
        )

    def close(self) -> None:
        try:
            if self._disk_write_level != "ram_only":
                self.flush_telemetry(force=True)
        except Exception:
            pass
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
        """Buffer telemetry in RAM (zero immediate disk I/O) and accumulate 1m/5m rollups."""
        if not values:
            return
        t = float(ts)
        b60 = (int(t) // 60) * 60
        b300 = (int(t) // 300) * 300
        with self._lock:
            persist_t0 = DISK_WRITE_LEVELS[self._disk_write_level]["persist_t0"]
            for name, raw_v in values.items():
                v = float(raw_v)
                q = self._ram_t0.get(name)
                if q is None:
                    q = collections.deque(maxlen=RAM_T0_MAX_POINTS)
                    self._ram_t0[name] = q
                q.append((t, v))
                acc1 = self._t1_acc.get((name, b60))
                if acc1 is None:
                    self._t1_acc[(name, b60)] = [v, v, v, 1.0]
                else:
                    acc1[0] += v
                    if v < acc1[1]:
                        acc1[1] = v
                    if v > acc1[2]:
                        acc1[2] = v
                    acc1[3] += 1.0
                acc2 = self._t2_acc.get((name, b300))
                if acc2 is None:
                    self._t2_acc[(name, b300)] = [v, v, v, 1.0]
                else:
                    acc2[0] += v
                    if v < acc2[1]:
                        acc2[1] = v
                    if v > acc2[2]:
                        acc2[2] = v
                    acc2[3] += 1.0
                if persist_t0:
                    self._pending_t0.append((name, t, v))

    def list_series_names(self, prefix: str = "") -> list[str]:
        with self._lock:
            names = sorted(set(self._series_cache.keys()) | set(self._ram_t0.keys()))
        if prefix:
            return [n for n in names if n.startswith(prefix)]
        return names

    def _write_rollups(
        self, conn: sqlite3.Connection, tier: str, acc: dict[tuple[str, int], list[float]],
        keys: list[tuple[str, int]],
    ) -> None:
        for start in range(0, len(keys), _BLOCK_ROWS):
            rows = []
            for name, ts in keys[start:start + _BLOCK_ROWS]:
                total, low, high, n = acc[name, ts]
                rows.append((self._sid(conn, name), ts, total / n, low, high, int(n)))
            rows.sort()
            columns = tuple(zip(*rows))
            raw = b"".join(struct.pack(f"<{len(rows)}{fmt}", *col) for fmt, col in zip(_COLUMNS, columns))
            conn.execute(
                "INSERT INTO telemetry_blocks(tier, first_ts, last_ts, payload) VALUES (?, ?, ?, ?)",
                (tier, min(columns[1]), max(columns[1]), zlib.compress(raw, 5)),
            )

    def _read_rollups(
        self, tier: str, names: list[str], t_from: float, t_to: float, *, pending: bool,
    ) -> dict[str, dict[float, float]]:
        # A restart, late sample or tier change can split one bucket across
        # the legacy table, several blocks and the live accumulator.
        series = {self._series_cache[name]: name for name in names if name in self._series_cache}
        values = {name: {} for name in names}

        def add(name: str, ts: float, avg: float, n: float) -> None:
            prev = values[name].get(ts)
            if prev:
                avg = (prev[0] * prev[1] + avg * n) / (prev[1] + n)
                n += prev[1]
            values[name][ts] = (avg, n)

        for sid, name in series.items():
            for ts, avg, n in self._conn.execute(
                f"SELECT ts, v, n FROM {tier} WHERE sid = ? AND ts BETWEEN ? AND ?", (sid, t_from, t_to)
            ):
                add(name, ts, avg, n)
        if series:
            blocks = self._conn.execute(
                "SELECT payload FROM telemetry_blocks WHERE tier=? AND last_ts>=? AND first_ts<=? ORDER BY last_ts",
                (tier, t_from, t_to),
            )
            for (payload,) in blocks:
                raw = zlib.decompress(payload)
                count = len(raw) // _ROW_BYTES
                ids = struct.unpack_from(f"<{count}q", raw)
                # Skip min/max for charts. Each column has count 8-byte values.
                stride = 8 * count
                for sid, name in series.items():
                    for i in range(bisect.bisect_left(ids, sid), bisect.bisect_right(ids, sid)):
                        ts = struct.unpack_from("<q", raw, stride + 8 * i)[0]
                        if t_from <= ts <= t_to:
                            avg = struct.unpack_from("<d", raw, 2 * stride + 8 * i)[0]
                            n = struct.unpack_from("<q", raw, 5 * stride + 8 * i)[0]
                            add(name, ts, avg, n)
        if pending:
            acc = self._t1_acc if tier == "t1" else self._t2_acc
            for (name, ts), (total, _, _, n) in acc.items():
                if name in values and t_from <= ts <= t_to and n:
                    add(name, ts, total / n, n)
        return {name: {t: row[0] for t, row in points.items()} for name, points in values.items()}

    def query_series(
        self,
        names: list[str],
        t_from: float,
        t_to: float,
        *,
        max_points: int = 600,
    ) -> dict[str, list[list[float]]]:
        span = max(1.0, t_to - t_from)
        raw = span <= 12 * 3600
        tier = "t1" if span <= 7 * 86400 else "t2"
        out: dict[str, list[list[float]]] = {}
        # Decode the Studio overview together. Limit peak memory for longer ranges.
        batch_size = 32 if span <= 86400 else 4
        for offset in range(0, len(names), batch_size):
            batch = names[offset:offset + batch_size]
            with self._lock:
                history = {name: {} for name in batch}
                need = []
                for name in batch:
                    q = self._ram_t0.get(name)
                    if raw and q and q[0][0] <= t_from:
                        continue
                    if raw and name in self._series_cache:
                        history[name] = dict(self._conn.execute(
                            "SELECT ts, v FROM t0 WHERE sid = ? AND ts BETWEEN ? AND ?",
                            (self._series_cache[name], t_from, t_to),
                        ))
                    if not history[name]:
                        need.append(name)
                if need:
                    history.update(self._read_rollups(tier, need, t_from, t_to, pending=True))
                    if tier == "t1":
                        # In minimal mode (or after switching disk levels), t1 may only cover recent RAM buckets
                        # while older history lives in t2. Stitch older t2 buckets strictly below earliest t1 point.
                        need_t2 = [
                            name for name in need
                            if not history[name] or min(history[name]) > t_from + 300
                        ]
                        if need_t2:
                            t2_map = self._read_rollups("t2", need_t2, t_from, t_to, pending=True)
                            for name in need_t2:
                                t2_pts = t2_map.get(name) or {}
                                if not t2_pts:
                                    continue
                                if not history[name]:
                                    history[name] = t2_pts
                                else:
                                    earliest_t1 = min(history[name])
                                    for ts_k, val_k in t2_pts.items():
                                        if ts_k + 300 <= earliest_t1:
                                            history[name][ts_k] = val_k
                for name, merged in history.items():
                    q = self._ram_t0.get(name)
                    if not raw and not merged and name in self._series_cache:
                        merged.update(self._conn.execute(
                            "SELECT ts, v FROM t0 WHERE sid = ? AND ts BETWEEN ? AND ?",
                            (self._series_cache[name], t_from, t_to),
                        ))
                    if q and (raw or not merged):
                        # Drop rollup buckets whose window overlaps the live _ram_t0 ring buffer.
                        bucket_s = 60 if tier == "t1" else 300
                        cutoff = (int(q[0][0]) // bucket_s) * bucket_s if name in need else q[0][0]
                        merged = {t: v for t, v in merged.items() if t < cutoff}
                        merged.update((t, v) for t, v in q if t_from <= t <= t_to)
                    out[name] = downsample(sorted(merged.items()), max_points)
        return out

    def flush_telemetry(self, now: float | None = None, *, force: bool = False) -> dict[str, int]:
        """Append completed rollups and prune expired history for the configured level."""
        t = time.time() if now is None else float(now)
        with self._lock:
            lvl = self._disk_write_level
            cfg = DISK_WRITE_LEVELS[lvl]
            flush_s = int(cfg["flush_s"])

            if lvl == "ram_only":
                cutoff = int(t - 86400)
                for k in [k for k in self._t1_acc if k[1] < cutoff]:
                    self._t1_acc.pop(k, None)
                for k in [k for k in self._t2_acc if k[1] < cutoff]:
                    self._t2_acc.pop(k, None)
                self._pending_t0.clear()
                return {"t0": 0, "t1": 0, "t2": 0}

            last_f = self._disk_stats["last_flush_ts"]
            if not force and last_f is not None and (t - float(last_f)) < flush_s:
                return {"t0": 0, "t1": 0, "t2": 0}

            cur_b60 = (int(t) // 60) * 60
            cur_b300 = (int(t) // 300) * 300

            t1_keys = [k for k in self._t1_acc if force or k[1] < cur_b60] if cfg["persist_t1"] else []
            if not cfg["persist_t1"]:
                cutoff1 = int(t - 86400)
                for k in [k for k in self._t1_acc if k[1] < cutoff1]:
                    self._t1_acc.pop(k, None)
            t2_keys = [k for k in self._t2_acc if force or k[1] < cur_b300] if cfg["persist_t2"] else []
            counts = {
                "t0": len(self._pending_t0) if cfg["persist_t0"] else 0,
                "t1": len(t1_keys),
                "t2": len(t2_keys),
            }
            need_prune = force or t - float(self._disk_stats["last_prune_ts"]) >= 3600.0
            if not any(counts.values()) and not need_prune:
                if not cfg["persist_t0"]:
                    self._pending_t0.clear()
                self._disk_stats["last_flush_ts"] = t
                return counts

            # Do not detach samples until the transaction has committed.
            try:
                with self.tx() as conn:
                    if cfg["persist_t0"] and self._pending_t0:
                        conn.executemany(
                            "INSERT OR REPLACE INTO t0(sid, ts, v) VALUES (?, ?, ?)",
                            ((self._sid(conn, name), stamp, val) for name, stamp, val in self._pending_t0),
                        )
                    self._write_rollups(conn, "t1", self._t1_acc, t1_keys)
                    self._write_rollups(conn, "t2", self._t2_acc, t2_keys)
                    if need_prune:
                        conn.execute("DELETE FROM t0 WHERE ts < ?", (t - (TIER_RETENTION_S["t0"] if cfg["persist_t0"] else 0),))
                        for tier in ("t1", "t2"):
                            cutoff = int(t - TIER_RETENTION_S[tier])
                            conn.execute(f"DELETE FROM {tier} WHERE ts < ?", (cutoff,))
                            conn.execute("DELETE FROM telemetry_blocks WHERE tier=? AND last_ts<?", (tier, cutoff))
            except Exception:
                self._series_cache = {row["name"]: row["id"] for row in self._conn.execute("SELECT id,name FROM series")}
                raise
            self._pending_t0.clear()
            for k in t1_keys:
                del self._t1_acc[k]
            for k in t2_keys:
                del self._t2_acc[k]
            self._disk_stats["flushes"] += 1
            for tier, n in counts.items():
                self._disk_stats["rows_" + tier] += n
            self._disk_stats["last_flush_ts"] = t
            if need_prune:
                self._disk_stats["last_prune_ts"] = t
            return counts

    def rollup_and_prune(self, now: float | None = None) -> None:
        """Flush buffered telemetry rollups incrementally and prune expired rows."""
        self.flush_telemetry(now=now, force=True)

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
        tpot_ms: float | None = None,
        total_s: float | None = None,
        spec_tau: float | None = None,
        tenant_id: str = "cluster",
        endpoint: str = "",
        stream: bool = False,
        client_ip: str | None = None,
        error_msg: str | None = None,
    ) -> int:
        tid = (tenant_id or "cluster").strip() or "cluster"
        is_err = 0 if status in ("ok", "200") else 1
        bucket = (int(ts) // 60) * 60
        pt = max(0, int(prompt_tokens or 0))
        ct = max(0, min(pt, int(cached_tokens or 0)))
        gt = max(0, int(generated_tokens or 0))
        with self.tx() as conn:
            cur = conn.execute(
                """INSERT INTO requests(
                       ts, tenant_id, recipe_id, model, endpoint, stream, status,
                       prompt_tokens, cached_tokens, generated_tokens,
                       prefill_tok_s, decode_tok_s, ttft_s, tpot_ms, total_s, spec_tau,
                       client_ip, error_msg
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    ts, tid, recipe_id, model, endpoint, 1 if stream else 0, status,
                    pt, ct, gt,
                    prefill_tok_s, decode_tok_s, ttft_s, tpot_ms, total_s, spec_tau,
                    client_ip, error_msg[:240] if error_msg else None,
                ),
            )
            conn.execute(
                """INSERT INTO tenant_usage_buckets(
                       ts, tenant_id, recipe_id, model,
                       requests, error_requests, prompt_tokens, cached_tokens, generated_tokens,
                       ttft_sum_s, ttft_count, decode_tok_s_sum, decode_tok_s_count,
                       prefill_tok_s_sum, prefill_tok_s_count, tpot_ms_sum, tpot_ms_count, total_s_sum
                   ) VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(ts, tenant_id, recipe_id, model) DO UPDATE SET
                       requests = requests + 1,
                       error_requests = error_requests + excluded.error_requests,
                       prompt_tokens = prompt_tokens + excluded.prompt_tokens,
                       cached_tokens = cached_tokens + excluded.cached_tokens,
                       generated_tokens = generated_tokens + excluded.generated_tokens,
                       ttft_sum_s = ttft_sum_s + excluded.ttft_sum_s,
                       ttft_count = ttft_count + excluded.ttft_count,
                       decode_tok_s_sum = decode_tok_s_sum + excluded.decode_tok_s_sum,
                       decode_tok_s_count = decode_tok_s_count + excluded.decode_tok_s_count,
                       prefill_tok_s_sum = prefill_tok_s_sum + excluded.prefill_tok_s_sum,
                       prefill_tok_s_count = prefill_tok_s_count + excluded.prefill_tok_s_count,
                       tpot_ms_sum = tpot_ms_sum + excluded.tpot_ms_sum,
                       tpot_ms_count = tpot_ms_count + excluded.tpot_ms_count,
                       total_s_sum = total_s_sum + excluded.total_s_sum""",
                (
                    bucket, tid, recipe_id, model, is_err,
                    pt, ct, gt,
                    float(ttft_s) if ttft_s is not None else 0.0, 1 if ttft_s is not None else 0,
                    float(decode_tok_s) if decode_tok_s is not None else 0.0, 1 if decode_tok_s is not None else 0,
                    float(prefill_tok_s) if prefill_tok_s is not None else 0.0, 1 if prefill_tok_s is not None else 0,
                    float(tpot_ms) if tpot_ms is not None else 0.0, 1 if tpot_ms is not None else 0,
                    float(total_s) if total_s is not None else 0.0,
                ),
            )
            return int(cur.lastrowid)

    def recent_requests(
        self,
        limit: int = 50,
        *,
        tenant_id: str | None = None,
        recipe_id: str | None = None,
        since_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if tenant_id:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if recipe_id:
            clauses.append("recipe_id = ?")
            params.append(recipe_id)
        if since_ts is not None:
            clauses.append("ts >= ?")
            params.append(float(since_ts))
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(max(1, min(limit, 500)))
        return self.query_all(
            f"SELECT * FROM requests{where} ORDER BY ts DESC, id DESC LIMIT ?",
            tuple(params),
        )

    @staticmethod
    def _percentile(vals: list[float], pct: float) -> float | None:
        if not vals:
            return None
        s = sorted(vals)
        if len(s) == 1:
            return s[0]
        k = (len(s) - 1) * (pct / 100.0)
        lo = int(k)
        hi = min(len(s) - 1, lo + 1)
        frac = k - lo
        return s[lo] + (s[hi] - s[lo]) * frac

    @classmethod
    def _aggregate_request_rows(cls, rows: list[dict[str, Any]]) -> dict[str, Any]:
        req_count = len(rows)
        err_count = 0
        prompt_sum = 0
        cached_sum = 0
        gen_sum = 0
        total_s_vals: list[float] = []
        ttft_ms_vals: list[float] = []
        tpot_ms_vals: list[float] = []
        decode_vals: list[float] = []
        end_to_end_vals: list[float] = []
        prefill_vals: list[float] = []
        last_ts = 0.0

        for r in rows:
            ts = float(r.get("ts") or 0.0)
            if ts > last_ts:
                last_ts = ts
            st = str(r.get("status") or "")
            if st not in ("ok", "200"):
                err_count += 1
            pt = max(0, int(r.get("prompt_tokens") or 0))
            ct = max(0, min(pt, int(r.get("cached_tokens") or 0)))
            gt = max(0, int(r.get("generated_tokens") or 0))
            prompt_sum += pt
            cached_sum += ct
            gen_sum += gt
            if r.get("total_s") is not None:
                duration = float(r["total_s"])
                total_s_vals.append(duration)
                if st in ("ok", "200") and duration > 0 and gt:
                    end_to_end_vals.append(gt / duration)
            if r.get("ttft_s") is not None:
                ttft_ms_vals.append(float(r["ttft_s"]) * 1000.0)
            if r.get("tpot_ms") is not None:
                tpot_ms_vals.append(float(r["tpot_ms"]))
            if r.get("decode_tok_s") is not None:
                decode_vals.append(float(r["decode_tok_s"]))
            if r.get("prefill_tok_s") is not None:
                prefill_vals.append(float(r["prefill_tok_s"]))

        def _avg(vs: list[float], nd: int = 2) -> float | None:
            return round(sum(vs) / len(vs), nd) if vs else None

        def _pct(vs: list[float], p: float, nd: int = 2) -> float | None:
            v = cls._percentile(vs, p)
            return round(v, nd) if v is not None else None

        cache_hit_pct = round(100.0 * cached_sum / prompt_sum, 2) if prompt_sum > 0 else 0.0
        err_rate_pct = round(100.0 * err_count / req_count, 2) if req_count > 0 else 0.0
        return {
            "requests": req_count,
            "error_requests": err_count,
            "error_rate_pct": err_rate_pct,
            "prompt_tokens": prompt_sum,
            "cached_tokens": cached_sum,
            "uncached_prompt_tokens": max(0, prompt_sum - cached_sum),
            "cache_hit_pct": cache_hit_pct,
            "generated_tokens": gen_sum,
            "total_tokens": prompt_sum + gen_sum,
            "avg_decode_tok_s": _avg(decode_vals, 2),
            "p50_decode_tok_s": _pct(decode_vals, 50, 2),
            "p50_end_to_end_tok_s": _pct(end_to_end_vals, 50, 2),
            "p95_decode_tok_s": _pct(decode_vals, 95, 2),
            "avg_prefill_tok_s": _avg(prefill_vals, 1),
            "p50_prefill_tok_s": _pct(prefill_vals, 50, 1),
            "avg_ttft_ms": _avg(ttft_ms_vals, 1),
            "p50_ttft_ms": _pct(ttft_ms_vals, 50, 1),
            "p95_ttft_ms": _pct(ttft_ms_vals, 95, 1),
            "avg_tpot_ms": _avg(tpot_ms_vals, 2),
            "p50_tpot_ms": _pct(tpot_ms_vals, 50, 2),
            "p95_tpot_ms": _pct(tpot_ms_vals, 95, 2),
            "avg_total_s": _avg(total_s_vals, 3),
            "last_active_ts": last_ts if last_ts > 0 else None,
        }

    def usage_analytics(
        self,
        *,
        since_ts: float,
        tenant_id: str | None = None,
        recipe_id: str | None = None,
        bucket_s: int = 300,
        recent_limit: int = 50,
    ) -> dict[str, Any]:
        """Compute full per-tenant, per-model, percentile latency/speed, and timeline analytics."""
        clauses = ["ts >= ?"]
        params: list[Any] = [float(since_ts)]
        if tenant_id:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if recipe_id:
            clauses.append("recipe_id = ?")
            params.append(recipe_id)
        where = " WHERE " + " AND ".join(clauses)
        rows = self.query_all(
            f"SELECT * FROM requests{where} ORDER BY ts DESC, id DESC LIMIT 50000",
            tuple(params),
        )

        summary = self._aggregate_request_rows(rows)

        by_tenant_map: dict[str, list[dict[str, Any]]] = {}
        by_model_map: dict[tuple[str, str], list[dict[str, Any]]] = {}
        by_tm_map: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for r in rows:
            tid = str(r.get("tenant_id") or "cluster")
            rid = str(r.get("recipe_id") or "unknown")
            mdl = str(r.get("model") or "unknown")
            by_tenant_map.setdefault(tid, []).append(r)
            by_model_map.setdefault((rid, mdl), []).append(r)
            by_tm_map.setdefault((tid, rid, mdl), []).append(r)

        by_tenant = [
            {"tenant_id": tid, **self._aggregate_request_rows(grp)}
            for tid, grp in by_tenant_map.items()
        ]
        by_tenant.sort(key=lambda x: (x["total_tokens"], x["requests"]), reverse=True)

        by_model = [
            {"recipe_id": rid, "model": mdl, **self._aggregate_request_rows(grp)}
            for (rid, mdl), grp in by_model_map.items()
        ]
        by_model.sort(key=lambda x: (x["total_tokens"], x["requests"]), reverse=True)

        by_tenant_model = [
            {"tenant_id": tid, "recipe_id": rid, "model": mdl, **self._aggregate_request_rows(grp)}
            for (tid, rid, mdl), grp in by_tm_map.items()
        ]
        by_tenant_model.sort(key=lambda x: (x["tenant_id"], -x["total_tokens"], -x["requests"]))

        # Bucketed timeseries from tenant_usage_buckets for fast uPlot charts
        bs = max(60, int(bucket_s))
        b_clauses = ["ts >= ?"]
        b_params: list[Any] = [int(since_ts)]
        if tenant_id:
            b_clauses.append("tenant_id = ?")
            b_params.append(tenant_id)
        if recipe_id:
            b_clauses.append("recipe_id = ?")
            b_params.append(recipe_id)
        b_where = " WHERE " + " AND ".join(b_clauses)
        b_rows = self.query_all(
            f"""SELECT (CAST(ts / ? AS INTEGER) * ?) AS bts,
                       SUM(requests) AS requests,
                       SUM(error_requests) AS error_requests,
                       SUM(prompt_tokens) AS prompt_tokens,
                       SUM(cached_tokens) AS cached_tokens,
                       SUM(generated_tokens) AS generated_tokens,
                       SUM(ttft_sum_s) AS ttft_sum_s,
                       SUM(ttft_count) AS ttft_count,
                       SUM(decode_tok_s_sum) AS decode_tok_s_sum,
                       SUM(decode_tok_s_count) AS decode_tok_s_count,
                       SUM(prefill_tok_s_sum) AS prefill_tok_s_sum,
                       SUM(prefill_tok_s_count) AS prefill_tok_s_count,
                       SUM(tpot_ms_sum) AS tpot_ms_sum,
                       SUM(tpot_ms_count) AS tpot_ms_count
                FROM tenant_usage_buckets{b_where}
                GROUP BY bts ORDER BY bts ASC""",
            tuple([bs, bs] + b_params),
        )
        timeseries: list[dict[str, Any]] = []
        for b in b_rows:
            ttft_c = int(b["ttft_count"] or 0)
            dec_c = int(b["decode_tok_s_count"] or 0)
            pre_c = int(b["prefill_tok_s_count"] or 0)
            tpot_c = int(b["tpot_ms_count"] or 0)
            timeseries.append({
                "ts": int(b["bts"]),
                "requests": int(b["requests"] or 0),
                "error_requests": int(b["error_requests"] or 0),
                "prompt_tokens": int(b["prompt_tokens"] or 0),
                "cached_tokens": int(b["cached_tokens"] or 0),
                "generated_tokens": int(b["generated_tokens"] or 0),
                "avg_ttft_ms": round((float(b["ttft_sum_s"]) / ttft_c) * 1000.0, 1) if ttft_c > 0 else None,
                "avg_decode_tok_s": round(float(b["decode_tok_s_sum"]) / dec_c, 2) if dec_c > 0 else None,
                "avg_prefill_tok_s": round(float(b["prefill_tok_s_sum"]) / pre_c, 1) if pre_c > 0 else None,
                "avg_tpot_ms": round(float(b["tpot_ms_sum"]) / tpot_c, 2) if tpot_c > 0 else None,
            })

        return {
            "since_ts": since_ts,
            "bucket_s": bs,
            "summary": summary,
            "by_tenant": by_tenant,
            "by_model": by_model,
            "by_tenant_model": by_tenant_model,
            "timeseries": timeseries,
            "recent_requests": rows[: max(1, min(recent_limit, 200))],
        }

    def usage_totals_by_model(
        self,
        *,
        since_ts: float = 0.0,
        tenant_id: str | None = None,
        recipe_id: str | None = None,
    ) -> dict[str, Any]:
        """Fast SQL-side aggregation over `requests` (O(models) RAM, no 50k row cap)."""
        clauses = ["ts >= ?"]
        params: list[Any] = [float(since_ts)]
        if tenant_id:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if recipe_id:
            clauses.append("recipe_id = ?")
            params.append(recipe_id)
        where = " WHERE " + " AND ".join(clauses)
        rows = self.query_all(
            f"""SELECT recipe_id,
                       model,
                       COUNT(*) AS requests,
                       SUM(CASE WHEN status NOT IN ('ok', '200') THEN 1 ELSE 0 END) AS error_requests,
                       SUM(MAX(0, prompt_tokens)) AS prompt_tokens,
                       SUM(MAX(0, MIN(MAX(0, prompt_tokens), cached_tokens))) AS cached_tokens,
                       SUM(MAX(0, generated_tokens)) AS generated_tokens,
                       SUM(CASE WHEN decode_tok_s IS NOT NULL THEN decode_tok_s ELSE 0.0 END) AS decode_sum,
                       COUNT(decode_tok_s) AS decode_cnt,
                       SUM(CASE WHEN prefill_tok_s IS NOT NULL THEN prefill_tok_s ELSE 0.0 END) AS prefill_sum,
                       COUNT(prefill_tok_s) AS prefill_cnt,
                       SUM(CASE WHEN ttft_s IS NOT NULL THEN ttft_s ELSE 0.0 END) AS ttft_sum,
                       COUNT(ttft_s) AS ttft_cnt,
                       SUM(CASE WHEN tpot_ms IS NOT NULL THEN tpot_ms ELSE 0.0 END) AS tpot_sum,
                       COUNT(tpot_ms) AS tpot_cnt,
                       SUM(CASE WHEN total_s IS NOT NULL THEN total_s ELSE 0.0 END) AS total_s_sum,
                       COUNT(total_s) AS total_s_cnt,
                       MAX(ts) AS last_active_ts
                FROM requests{where}
                GROUP BY recipe_id, model""",
            tuple(params),
        )
        by_model: list[dict[str, Any]] = []
        tot_reqs = tot_errs = tot_pt = tot_ct = tot_gt = 0
        dec_sum = pre_sum = ttft_sum = tpot_sum = total_s_sum = 0.0
        dec_cnt = pre_cnt = ttft_cnt = tpot_cnt = total_s_cnt = 0
        last_ts = 0.0
        for r in rows:
            reqs = int(r["requests"] or 0)
            errs = int(r["error_requests"] or 0)
            pt = int(r["prompt_tokens"] or 0)
            ct = min(pt, int(r["cached_tokens"] or 0))
            gt = int(r["generated_tokens"] or 0)
            d_s, d_c = float(r["decode_sum"] or 0.0), int(r["decode_cnt"] or 0)
            p_s, p_c = float(r["prefill_sum"] or 0.0), int(r["prefill_cnt"] or 0)
            t_s, t_c = float(r["ttft_sum"] or 0.0), int(r["ttft_cnt"] or 0)
            tp_s, tp_c = float(r["tpot_sum"] or 0.0), int(r["tpot_cnt"] or 0)
            ts_s, ts_c = float(r["total_s_sum"] or 0.0), int(r["total_s_cnt"] or 0)
            lt = float(r["last_active_ts"] or 0.0)
            if lt > last_ts:
                last_ts = lt

            tot_reqs += reqs
            tot_errs += errs
            tot_pt += pt
            tot_ct += ct
            tot_gt += gt
            dec_sum += d_s
            dec_cnt += d_c
            pre_sum += p_s
            pre_cnt += p_c
            ttft_sum += t_s
            ttft_cnt += t_c
            tpot_sum += tp_s
            tpot_cnt += tp_c
            total_s_sum += ts_s
            total_s_cnt += ts_c

            by_model.append({
                "recipe_id": str(r["recipe_id"] or "unknown"),
                "model": str(r["model"] or "unknown"),
                "requests": reqs,
                "error_requests": errs,
                "error_rate_pct": round(100.0 * errs / reqs, 2) if reqs > 0 else 0.0,
                "prompt_tokens": pt,
                "cached_tokens": ct,
                "uncached_prompt_tokens": max(0, pt - ct),
                "cache_hit_pct": round(100.0 * ct / pt, 2) if pt > 0 else 0.0,
                "generated_tokens": gt,
                "total_tokens": pt + gt,
                "avg_decode_tok_s": round(d_s / d_c, 2) if d_c > 0 else None,
                "avg_prefill_tok_s": round(p_s / p_c, 1) if p_c > 0 else None,
                "avg_ttft_ms": round((t_s / t_c) * 1000.0, 1) if t_c > 0 else None,
                "avg_tpot_ms": round(tp_s / tp_c, 2) if tp_c > 0 else None,
                "avg_total_s": round(ts_s / ts_c, 3) if ts_c > 0 else None,
                "last_active_ts": lt if lt > 0 else None,
            })

        by_model.sort(key=lambda x: (x["total_tokens"], x["requests"]), reverse=True)
        summary = {
            "requests": tot_reqs,
            "error_requests": tot_errs,
            "error_rate_pct": round(100.0 * tot_errs / tot_reqs, 2) if tot_reqs > 0 else 0.0,
            "prompt_tokens": tot_pt,
            "cached_tokens": tot_ct,
            "uncached_prompt_tokens": max(0, tot_pt - tot_ct),
            "cache_hit_pct": round(100.0 * tot_ct / tot_pt, 2) if tot_pt > 0 else 0.0,
            "generated_tokens": tot_gt,
            "total_tokens": tot_pt + tot_gt,
            "avg_decode_tok_s": round(dec_sum / dec_cnt, 2) if dec_cnt > 0 else None,
            "avg_prefill_tok_s": round(pre_sum / pre_cnt, 1) if pre_cnt > 0 else None,
            "avg_ttft_ms": round((ttft_sum / ttft_cnt) * 1000.0, 1) if ttft_cnt > 0 else None,
            "avg_tpot_ms": round(tpot_sum / tpot_cnt, 2) if tpot_cnt > 0 else None,
            "avg_total_s": round(total_s_sum / total_s_cnt, 3) if total_s_cnt > 0 else None,
            "last_active_ts": last_ts if last_ts > 0 else None,
        }
        return {"summary": summary, "by_model": by_model}

    def list_unrestored_leases(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return terminated leases whose T_CEIL thermal cap has not been restored."""
        return self.query_all(
            """SELECT * FROM leases
               WHERE t_ceil_mhz IS NOT NULL
                 AND t_ceil_restored = 0
                 AND state NOT IN ('active', 'preempting')
               ORDER BY created_ts DESC
               LIMIT ?""",
            (max(1, min(int(limit), 50)),),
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
