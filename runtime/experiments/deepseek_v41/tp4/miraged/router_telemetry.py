"""S3.1 Zero-Overhead MoE Router Telemetry, Usage-Aware Convergence Tracker & Historical Log Importer.

Tracks per-layer routed expert hit counts and gate-weight sums across all MoE layers
(e.g., Ergo 1.1T: 63 MoE layers x 256 experts = 16,128 routed experts) with:
- Restart/reset-safe per-stream delta polling from `dgpp-serve` (`GET /v1/internal/router-stats`)
- Constant-RAM streaming SQLite aggregation into flat `array('Q')`/`array('d')` (~1 MiB peak,
  500x smaller than decoded Python lists, safe under `miraged.service`'s `MemoryMax=300M`)
- Automatic compaction of windows beyond 240 into a single cumulative base window
- Usage-Aware S3.2 three-tier mixed-precision EXL3 planner (Tier A 4bpw / Tier B 3bpw / Tier C 2bpw)
  scoring hits + mean gate weight (protecting rare <think> experts)
- Strict convergence gating (min tokens + Top-20% window Jaccard >= 0.90) & non-self-masking
  baseline-vs-recent cold-tier drift detection
- Streaming, symlink-safe, bounded-line, secret-redacted historical Agent chat log importer.

Pure Python stdlib; safe under `miraged.service`'s `MemoryMax=300M`.
"""
from __future__ import annotations

import array
import datetime
import hashlib
import http.client
import json
import math
import os
import stat
import threading
import time
import urllib.parse
import zlib
from typing import Any, Callable

from .expert_memory import redact_secrets
from .store import MirageStore, new_id

DEFAULT_MIN_TOKENS_THRESHOLD = 10_000_000
DEFAULT_JACCARD_THRESHOLD = 0.90
DEFAULT_DRIFT_WARN_RATE = 0.08
DEFAULT_DRIFT_HEALTHY_RATE = 0.05
MAX_ROUTER_CELLS = 65_536                 # Covers up to 64x1024 or 128x512 (Ergo = 16,128)
MAX_LIVE_WINDOWS = 240                    # Active rolling windows before compaction
COMPACT_BATCH_WINDOWS = 120               # Fold oldest 120 windows into 1 compacted_base row
MAX_IMPORT_LOG_RECORDS = 20_000
MAX_IMPORT_JSONL_BYTES = 64 * 1024 * 1024
MAX_IMPORT_LINE_BYTES = 256 * 1024        # 256 KiB/line cap prevents single-line base64 OOM
MAX_SAFE_INT = (1 << 53) - 1
MAX_SAFE_WEIGHT = 1e15

# Ergo 1.1T TP4 exact physical memory constants (63 MoE layers x 256 experts x [up+down] 8192x4096)
ERGO_ROUTED_PARAMS_PER_RANK = (63 * 256 * 2 * 8192 * 4096) / 4.0
ERGO_BASE_ROUTED_BPW = 3.08


def _normalize_base_url(url: str) -> str:
    s = str(url or "").strip()
    if not s:
        return "http://127.0.0.1:18971"
    if "://" not in s:
        s = "http://" + s
    return s.rstrip("/")


def _safe_count(val: Any) -> int:
    try:
        v = int(val)
    except (TypeError, ValueError, OverflowError):
        return 0
    if v < 0:
        return 0
    if v > MAX_SAFE_INT:
        return MAX_SAFE_INT
    return v


def _safe_weight(val: Any) -> float:
    try:
        v = float(val)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(v) or v < 0.0:
        return 0.0
    if v > MAX_SAFE_WEIGHT:
        return MAX_SAFE_WEIGHT
    return v


def _matrix_shape_valid(mat: Any, layers: int, experts: int) -> bool:
    if not isinstance(mat, list) or len(mat) != layers:
        return False
    for row in mat:
        if not isinstance(row, list) or len(row) != experts:
            return False
    return True


def _zero_int_matrix(layers: int, experts: int) -> list[list[int]]:
    return [[0] * experts for _ in range(layers)]


def _zero_float_matrix(layers: int, experts: int) -> list[list[float]]:
    return [[0.0] * experts for _ in range(layers)]


def _extract_claude_or_trace_text(rec: dict[str, Any]) -> tuple[str, str]:
    """Extract (role, redacted_text) from Claude Code JSONL, TraceVault JSONL, or OpenAI/Anthropic log lines."""
    if not isinstance(rec, dict):
        return "", ""
    # Bound raw text BEFORE regex redaction for guaranteed O(N) runtime
    tr = rec.get("trace")
    if isinstance(tr, dict):
        p = str(tr.get("prompt_preview") or tr.get("prompt") or "").strip()[:8192]
        r = str(tr.get("response_text") or tr.get("response") or tr.get("text") or "").strip()[:8192]
        combined = "\n".join(x for x in (p, r) if x)[:8192]
        if combined:
            return "trace", redact_secrets(combined)[:8192]
    msg = rec.get("message")
    if isinstance(msg, dict):
        role = str(msg.get("role") or rec.get("type") or "unknown")[:32]
        content = msg.get("content")
        parts: list[str] = []
        acc_len = 0
        if isinstance(content, str):
            parts.append(content[:8192])
        elif isinstance(content, list):
            for blk in content[:32]:
                if acc_len >= 8192:
                    break
                frag = ""
                if isinstance(blk, str):
                    frag = blk
                elif isinstance(blk, dict):
                    txt = blk.get("text") or blk.get("thinking") or blk.get("content")
                    if isinstance(txt, str) and txt.strip():
                        frag = txt
                    elif blk.get("type") == "tool_use" and blk.get("name"):
                        frag = f"[tool:{str(blk.get('name'))[:64]}]"
                frag = frag.strip()
                if frag:
                    take = frag[: max(0, 8192 - acc_len)]
                    parts.append(take)
                    acc_len += len(take)
        joined = "\n".join(parts)[:8192]
        if joined:
            return role, redact_secrets(joined)[:8192]
    for k in ("text", "content", "response", "prompt"):
        val = rec.get(k)
        if isinstance(val, str) and val.strip():
            return str(rec.get("role") or "text")[:32], redact_secrets(val.strip()[:8192])[:8192]
    return "", ""


class RouterTelemetryManager:
    """Collects, persists, and analyzes MoE router telemetry for Usage-Aware S3.2/S3.3 readiness."""

    def __init__(
        self,
        store: MirageStore,
        *,
        data_dir: str,
        runtime_base_url: str = "http://127.0.0.1:18971",
        api_key_fn: Callable[[], str] | None = None,
        clock: Callable[[], float] = time.time,
        min_tokens_threshold: int = DEFAULT_MIN_TOKENS_THRESHOLD,
        jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
    ) -> None:
        self.store = store
        self.data_dir = data_dir
        self.runtime_base_url = _normalize_base_url(runtime_base_url)
        self._api_key_fn = api_key_fn
        self._clock = clock
        self.min_tokens_threshold = max(1, int(min_tokens_threshold))
        self.jaccard_threshold = float(jaccard_threshold)
        self._lock = threading.RLock()
        self._last_live_raw: dict[str, dict[str, Any]] = {}
        self._last_poll_status: dict[str, Any] = {"reachable": False, "supported": False}
        self._report_cache: dict[tuple[str, int, int, bool], dict[str, Any]] = {}
        self._build_lock = threading.Lock()

    def set_runtime_url(self, url: str) -> None:
        with self._lock:
            self.runtime_base_url = _normalize_base_url(url)

    def _http_get_router_stats(self, timeout_s: float = 2.0) -> tuple[int, dict[str, Any]]:
        u = urllib.parse.urlparse(_normalize_base_url(self.runtime_base_url))
        host = u.hostname or "127.0.0.1"
        port = u.port or (443 if u.scheme == "https" else 80)
        cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        conn = cls(host, port, timeout=timeout_s)
        try:
            hdrs = {"Accept": "application/json"}
            key = self._api_key_fn() if self._api_key_fn is not None else ""
            if key:
                hdrs["Authorization"] = f"Bearer {key}"
            conn.request("GET", "/v1/internal/router-stats", headers=hdrs)
            resp = conn.getresponse()
            raw = resp.read(16 * 1024 * 1024)
            doc = json.loads(raw.decode("utf-8", errors="replace")) if raw else {}
            return resp.status, doc if isinstance(doc, dict) else {}
        finally:
            conn.close()

    def poll_runtime(self) -> dict[str, Any]:
        """Poll live `dgpp-serve` `/v1/internal/router-stats` and persist non-zero delta window."""
        try:
            code, doc = self._http_get_router_stats(timeout_s=2.0)
        except Exception as exc:
            with self._lock:
                self._last_poll_status = {"reachable": False, "supported": False, "error": str(exc)[:180]}
                return dict(self._last_poll_status)
        if code != 200 or not doc.get("supported"):
            with self._lock:
                self._last_poll_status = {
                    "reachable": code == 200,
                    "supported": False,
                    "http_status": code,
                    "error": doc.get("error"),
                }
                return dict(self._last_poll_status)

        family = str(doc.get("model_family") or "ergo")
        layers = _safe_count(doc.get("num_moe_layers"))
        experts = _safe_count(doc.get("num_experts"))
        if layers <= 0 or experts <= 0 or layers * experts > MAX_ROUTER_CELLS:
            with self._lock:
                self._last_poll_status = {"reachable": True, "supported": False, "error": "invalid router-stats geometry"}
                return dict(self._last_poll_status)

        pref = doc.get("prefill") if isinstance(doc.get("prefill"), dict) else {}
        dec = doc.get("decode") if isinstance(doc.get("decode"), dict) else {}
        p_counts = pref.get("counts")
        p_wsums = pref.get("weight_sums")
        d_counts = dec.get("counts")
        d_wsums = dec.get("weight_sums")
        if not (
            _matrix_shape_valid(p_counts, layers, experts)
            and _matrix_shape_valid(p_wsums, layers, experts)
            and _matrix_shape_valid(d_counts, layers, experts)
            and _matrix_shape_valid(d_wsums, layers, experts)
        ):
            with self._lock:
                self._last_poll_status = {"reachable": True, "supported": False, "error": "malformed router-stats matrix"}
                return dict(self._last_poll_status)

        # Sanitize all incoming cells first (never fail on None/NaN/Inf/overflow)
        cur_pc = [[_safe_count(x) for x in row] for row in p_counts]
        cur_pw = [[_safe_weight(x) for x in row] for row in p_wsums]
        cur_dc = [[_safe_count(x) for x in row] for row in d_counts]
        cur_dw = [[_safe_weight(x) for x in row] for row in d_wsums]
        cur_p_tot = sum(sum(r) for r in cur_pc)
        cur_d_tot = sum(sum(r) for r in cur_dc)

        with self._lock:
            prev = self._last_live_raw.get(family)
            geom_changed = prev is None or prev["layers"] != layers or prev["experts"] != experts
            # Per-stream reset detection based on monotonic total hits (immune to single corrupt cell)
            p_reset = geom_changed or (prev is not None and cur_p_tot < prev["p_tot"])
            d_reset = geom_changed or (prev is not None and cur_d_tot < prev["d_tot"])

            dp_c = _zero_int_matrix(layers, experts)
            dp_w = _zero_float_matrix(layers, experts)
            dd_c = _zero_int_matrix(layers, experts)
            dd_w = _zero_float_matrix(layers, experts)
            delta_hits = 0
            for layer_idx in range(layers):
                for e in range(experts):
                    if p_reset or prev is None:
                        dp_c[layer_idx][e], dp_w[layer_idx][e] = cur_pc[layer_idx][e], cur_pw[layer_idx][e]
                    else:
                        dp_c[layer_idx][e] = max(0, cur_pc[layer_idx][e] - prev["p_counts"][layer_idx][e])
                        dp_w[layer_idx][e] = max(0.0, cur_pw[layer_idx][e] - prev["p_wsums"][layer_idx][e])
                    if d_reset or prev is None:
                        dd_c[layer_idx][e], dd_w[layer_idx][e] = cur_dc[layer_idx][e], cur_dw[layer_idx][e]
                    else:
                        dd_c[layer_idx][e] = max(0, cur_dc[layer_idx][e] - prev["d_counts"][layer_idx][e])
                        dd_w[layer_idx][e] = max(0.0, cur_dw[layer_idx][e] - prev["d_wsums"][layer_idx][e])
                    delta_hits += dp_c[layer_idx][e] + dd_c[layer_idx][e]

        # Persist BEFORE advancing `_last_live_raw` so a transient SQLite failure never drops telemetry
        if delta_hits > 0:
            self.ingest_snapshot(
                model_family=family,
                num_moe_layers=layers,
                num_experts=experts,
                prefill_counts=dp_c,
                prefill_weight_sums=dp_w,
                decode_counts=dd_c,
                decode_weight_sums=dd_w,
                source="live_poll",
            )

        with self._lock:
            self._last_live_raw[family] = {
                "layers": layers,
                "experts": experts,
                "p_tot": cur_p_tot,
                "d_tot": cur_d_tot,
                "p_counts": cur_pc,
                "p_wsums": cur_pw,
                "d_counts": cur_dc,
                "d_wsums": cur_dw,
            }
            self._last_poll_status = {
                "reachable": True,
                "supported": True,
                "model_family": family,
                "num_moe_layers": layers,
                "num_experts": experts,
                "ts": self._clock(),
                "delta_hits": delta_hits,
            }
            return dict(self._last_poll_status)

    def _compact_if_needed(self, model_family: str, layers: int, experts: int) -> None:
        """Fold oldest windows beyond MAX_LIVE_WINDOWS into one cumulative `compacted_base` row."""
        cnt_row = self.store.query_one(
            "SELECT COUNT(*) AS n FROM router_expert_windows WHERE model_family = ?",
            (model_family,),
        )
        total_rows = int(cnt_row["n"]) if cnt_row else 0
        if total_rows <= MAX_LIVE_WINDOWS:
            return
        rows = self.store.query_all(
            "SELECT id, ts, num_moe_layers, num_experts, prefill_tokens, decode_tokens, payload_zlib "
            "FROM router_expert_windows WHERE model_family = ? ORDER BY ts ASC, id ASC LIMIT ?",
            (model_family, COMPACT_BATCH_WINDOWS),
        )
        if len(rows) < 2:
            return
        n_cells = layers * experts
        acc_pc = array.array("Q", [0]) * n_cells
        acc_pw = array.array("d", [0.0]) * n_cells
        acc_dc = array.array("Q", [0]) * n_cells
        acc_dw = array.array("d", [0.0]) * n_cells
        sum_pt = 0
        sum_dt = 0
        rolled_ids: list[int] = []
        last_ts = float(rows[0]["ts"])
        for r in rows:
            rolled_ids.append(int(r["id"]))
            last_ts = float(r["ts"])
            if int(r["num_moe_layers"]) != layers or int(r["num_experts"]) != experts:
                continue
            try:
                mat = json.loads(zlib.decompress(r["payload_zlib"]).decode("utf-8"))
            except Exception:
                continue
            pc, pw, dc, dw = mat.get("pc"), mat.get("pw"), mat.get("dc"), mat.get("dw")
            if not (
                _matrix_shape_valid(pc, layers, experts)
                and _matrix_shape_valid(pw, layers, experts)
                and _matrix_shape_valid(dc, layers, experts)
                and _matrix_shape_valid(dw, layers, experts)
            ):
                continue
            sum_pt += _safe_count(r["prefill_tokens"])
            sum_dt += _safe_count(r["decode_tokens"])
            for layer_idx in range(layers):
                off = layer_idx * experts
                rpc, rpw, rdc, rdw = pc[layer_idx], pw[layer_idx], dc[layer_idx], dw[layer_idx]
                for e in range(experts):
                    idx = off + e
                    acc_pc[idx] = min(MAX_SAFE_INT, acc_pc[idx] + _safe_count(rpc[e]))
                    acc_pw[idx] = min(MAX_SAFE_WEIGHT, acc_pw[idx] + _safe_weight(rpw[e]))
                    acc_dc[idx] = min(MAX_SAFE_INT, acc_dc[idx] + _safe_count(rdc[e]))
                    acc_dw[idx] = min(MAX_SAFE_WEIGHT, acc_dw[idx] + _safe_weight(rdw[e]))

        payload = json.dumps(
            {
                "pc": [list(acc_pc[layer_idx * experts : (layer_idx + 1) * experts]) for layer_idx in range(layers)],
                "pw": [[round(x, 5) for x in acc_pw[layer_idx * experts : (layer_idx + 1) * experts]] for layer_idx in range(layers)],
                "dc": [list(acc_dc[layer_idx * experts : (layer_idx + 1) * experts]) for layer_idx in range(layers)],
                "dw": [[round(x, 5) for x in acc_dw[layer_idx * experts : (layer_idx + 1) * experts]] for layer_idx in range(layers)],
            },
            separators=(",", ":"),
        ).encode("utf-8")
        blob = zlib.compress(payload, level=6)
        win_id = new_id("rbase")
        placeholders = ",".join("?" for _ in rolled_ids)
        with self.store.tx() as cur:
            cur.execute(f"DELETE FROM router_expert_windows WHERE id IN ({placeholders})", tuple(rolled_ids))
            cur.execute(
                "INSERT INTO router_expert_windows "
                "(window_id, ts, model_family, source, num_moe_layers, num_experts, prefill_tokens, decode_tokens, payload_zlib) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (win_id, last_ts, str(model_family), "compacted_base", layers, experts, sum_pt, sum_dt, blob),
            )

    def ingest_snapshot(
        self,
        *,
        model_family: str,
        num_moe_layers: int,
        num_experts: int,
        prefill_counts: list[list[int]],
        prefill_weight_sums: list[list[float]],
        decode_counts: list[list[int]] | None = None,
        decode_weight_sums: list[list[float]] | None = None,
        source: str = "offline_scan",
        topk: int = 8,
    ) -> dict[str, Any]:
        """Persist a validated delta/offline router histogram window into SQLite (zlib-compressed)."""
        layers = int(num_moe_layers)
        experts = int(num_experts)
        if layers <= 0 or experts <= 0 or layers * experts > MAX_ROUTER_CELLS:
            raise ValueError(f"invalid router geometry ({layers}x{experts}; max {MAX_ROUTER_CELLS} cells)")
        if not (_matrix_shape_valid(prefill_counts, layers, experts) and _matrix_shape_valid(prefill_weight_sums, layers, experts)):
            raise ValueError("invalid prefill router matrix shape")
        dc = decode_counts if decode_counts is not None else _zero_int_matrix(layers, experts)
        dw = decode_weight_sums if decode_weight_sums is not None else _zero_float_matrix(layers, experts)
        if not (_matrix_shape_valid(dc, layers, experts) and _matrix_shape_valid(dw, layers, experts)):
            raise ValueError("invalid decode router matrix shape")

        clean_pc: list[list[int]] = []
        clean_pw: list[list[float]] = []
        clean_dc: list[list[int]] = []
        clean_dw: list[list[float]] = []
        p_hits = 0
        d_hits = 0
        for layer_idx in range(layers):
            rpc = [_safe_count(x) for x in prefill_counts[layer_idx]]
            rpw = [round(_safe_weight(x), 5) for x in prefill_weight_sums[layer_idx]]
            rdc = [_safe_count(x) for x in dc[layer_idx]]
            rdw = [round(_safe_weight(x), 5) for x in dw[layer_idx]]
            p_hits += sum(rpc)
            d_hits += sum(rdc)
            clean_pc.append(rpc)
            clean_pw.append(rpw)
            clean_dc.append(rdc)
            clean_dw.append(rdw)

        denom = max(1, layers * max(1, int(topk)))
        p_toks = min(MAX_SAFE_INT, p_hits // denom)
        d_toks = min(MAX_SAFE_INT, d_hits // denom)
        payload = json.dumps(
            {"pc": clean_pc, "pw": clean_pw, "dc": clean_dc, "dw": clean_dw},
            separators=(",", ":"),
        ).encode("utf-8")
        blob = zlib.compress(payload, level=6)
        win_id = new_id("rwin")
        now = self._clock()
        with self.store.tx() as cur:
            cur.execute(
                "INSERT INTO router_expert_windows "
                "(window_id, ts, model_family, source, num_moe_layers, num_experts, prefill_tokens, decode_tokens, payload_zlib) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (win_id, now, str(model_family), str(source), layers, experts, int(p_toks), int(d_toks), blob),
            )
        self._compact_if_needed(str(model_family), layers, experts)
        with self._lock:
            self._report_cache.clear()
        return {
            "window_id": win_id,
            "model_family": model_family,
            "source": source,
            "prefill_tokens": p_toks,
            "decode_tokens": d_toks,
            "compressed_bytes": len(blob),
            "ts": now,
        }

    @staticmethod
    def _rank_layer_experts(
        counts: array.array | list[int],
        wsums: array.array | list[float],
        offset: int,
        experts: int,
        prior_scores: list[float] | None = None,
        prior_weight: float = 0.25,
    ) -> list[tuple[int, float]]:
        """Score experts by combining log-frequency AND mean gate weight (protecting rare <think> experts)."""
        log_hits = [math.log1p(counts[offset + i]) for i in range(experts)]
        max_log = max(log_hits) or 1.0
        mean_w = [(wsums[offset + i] / counts[offset + i]) if counts[offset + i] > 0 else 0.0 for i in range(experts)]
        max_mw = max(mean_w) or 1.0
        use_prior = prior_scores is not None and len(prior_scores) == experts
        scored: list[tuple[int, float]] = []
        for i in range(experts):
            emp = 0.55 * (log_hits[i] / max_log) + 0.45 * (mean_w[i] / max_mw)
            score = ((1.0 - prior_weight) * emp + prior_weight * float(prior_scores[i])) if use_prior else emp
            scored.append((i, score))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored

    def build_readiness_report(
        self,
        *,
        model_family: str = "ergo",
        hot_frac: float = 0.20,
        warm_frac: float = 0.30,
        include_bitwidth_plan: bool = False,
    ) -> dict[str, Any]:
        """Compute Usage-Aware S3.2 convergence, tier split, non-self-masking drift, and memory ledger in ~1 MiB RAM."""
        with self._lock:
            poll_info = dict(self._last_poll_status)

        meta_rows = self.store.query_all(
            "SELECT id, ts, num_moe_layers, num_experts, prefill_tokens, decode_tokens "
            "FROM router_expert_windows WHERE model_family = ? ORDER BY ts DESC, id DESC LIMIT ?",
            (model_family, MAX_LIVE_WINDOWS),
        )
        if not meta_rows:
            return {
                "model_family": model_family,
                "windows": 0,
                "observed_tokens": 0,
                "prefill_tokens": 0,
                "decode_tokens": 0,
                "min_tokens_threshold": self.min_tokens_threshold,
                "token_progress_pct": 0.0,
                "top20_jaccard": None,
                "jaccard_threshold": self.jaccard_threshold,
                "ready_for_repack": False,
                "status": "collecting_cold_start",
                "drift_alert": False,
                "live_poll": poll_info,
            }

        latest_id = int(meta_rows[0]["id"])
        cache_key = (model_family, latest_id, len(meta_rows), bool(include_bitwidth_plan))
        with self._lock:
            cached = self._report_cache.get(cache_key)
            if cached is not None:
                out_c = dict(cached)
                out_c["live_poll"] = poll_info
                return out_c

        # Single-flight build lock prevents dual-thread GIL stampede when /api/overview & /api/evolution miss simultaneously
        with self._build_lock:
            with self._lock:
                cached = self._report_cache.get(cache_key)
                if cached is not None:
                    out_c = dict(cached)
                    out_c["live_poll"] = poll_info
                    return out_c
            return self._build_readiness_uncached(
                model_family=model_family,
                meta_rows=meta_rows,
                cache_key=cache_key,
                poll_info=poll_info,
                hot_frac=hot_frac,
                warm_frac=warm_frac,
                include_bitwidth_plan=include_bitwidth_plan,
            )

    def _build_readiness_uncached(
        self,
        *,
        model_family: str,
        meta_rows: list[dict[str, Any]],
        cache_key: tuple[str, int, int, bool],
        poll_info: dict[str, Any],
        hot_frac: float,
        warm_frac: float,
        include_bitwidth_plan: bool,
    ) -> dict[str, Any]:

        layers = int(meta_rows[0]["num_moe_layers"])
        experts = int(meta_rows[0]["num_experts"])
        if layers <= 0 or experts <= 0 or layers * experts > MAX_ROUTER_CELLS:
            return {
                "model_family": model_family,
                "windows": 0,
                "observed_tokens": 0,
                "status": "invalid_geometry",
                "ready_for_repack": False,
                "drift_alert": False,
                "live_poll": poll_info,
            }

        # Chronological order (oldest -> newest) of newest MAX_LIVE_WINDOWS compatible rows
        compat_meta = [
            r for r in reversed(meta_rows)
            if int(r["num_moe_layers"]) == layers and int(r["num_experts"]) == experts
        ]
        n_wins = len(compat_meta)
        mid = n_wins // 2
        n_cells = layers * experts

        # Flat C-typed arrays: ~1.0 MiB total RAM for 63x256 (vs ~516 MiB for decoded Python lists!)
        tot_c = array.array("Q", [0]) * n_cells
        tot_w = array.array("d", [0.0]) * n_cells
        base_c = array.array("Q", [0]) * n_cells
        base_w = array.array("d", [0.0]) * n_cells
        half1_c = array.array("Q", [0]) * n_cells
        half1_w = array.array("d", [0.0]) * n_cells
        half2_c = array.array("Q", [0]) * n_cells
        half2_w = array.array("d", [0.0]) * n_cells
        recent_c = array.array("Q", [0]) * n_cells

        tot_p_toks = 0
        tot_d_toks = 0
        baseline_toks = 0
        valid_wins = 0

        for idx_w, rmeta in enumerate(compat_meta):
            blob_row = self.store.query_one(
                "SELECT payload_zlib FROM router_expert_windows WHERE id = ?",
                (int(rmeta["id"]),),
            )
            if blob_row is None:
                continue
            try:
                mat = json.loads(zlib.decompress(blob_row["payload_zlib"]).decode("utf-8"))
            except Exception:
                continue
            pc, pw, dc, dw = mat.get("pc"), mat.get("pw"), mat.get("dc"), mat.get("dw")
            if not (
                _matrix_shape_valid(pc, layers, experts)
                and _matrix_shape_valid(pw, layers, experts)
                and _matrix_shape_valid(dc, layers, experts)
                and _matrix_shape_valid(dw, layers, experts)
            ):
                continue

            valid_wins += 1
            pt = _safe_count(rmeta["prefill_tokens"])
            dt = _safe_count(rmeta["decode_tokens"])
            tot_p_toks += pt
            tot_d_toks += dt
            is_recent = idx_w == (n_wins - 1)
            if not is_recent:
                baseline_toks += pt + dt
            in_half1 = idx_w < mid

            for layer_idx in range(layers):
                off = layer_idx * experts
                rpc, rpw, rdc, rdw = pc[layer_idx], pw[layer_idx], dc[layer_idx], dw[layer_idx]
                for e in range(experts):
                    ci = off + e
                    c_val = _safe_count(rpc[e]) + _safe_count(rdc[e])
                    w_val = _safe_weight(rpw[e]) + _safe_weight(rdw[e])
                    tot_c[ci] = min(MAX_SAFE_INT, tot_c[ci] + c_val)
                    tot_w[ci] = min(MAX_SAFE_WEIGHT, tot_w[ci] + w_val)
                    if not is_recent:
                        base_c[ci] = min(MAX_SAFE_INT, base_c[ci] + c_val)
                        base_w[ci] = min(MAX_SAFE_WEIGHT, base_w[ci] + w_val)
                    else:
                        recent_c[ci] = c_val
                    if n_wins >= 2:
                        if in_half1:
                            half1_c[ci] = min(MAX_SAFE_INT, half1_c[ci] + c_val)
                            half1_w[ci] = min(MAX_SAFE_WEIGHT, half1_w[ci] + w_val)
                        else:
                            half2_c[ci] = min(MAX_SAFE_INT, half2_c[ci] + c_val)
                            half2_w[ci] = min(MAX_SAFE_WEIGHT, half2_w[ci] + w_val)

        if valid_wins == 0:
            return {
                "model_family": model_family,
                "windows": 0,
                "observed_tokens": 0,
                "status": "collecting_cold_start",
                "ready_for_repack": False,
                "drift_alert": False,
                "live_poll": poll_info,
            }

        n_hot = max(1, int(round(experts * hot_frac)))
        n_warm = max(1, int(round(experts * warm_frac)))
        if n_hot + n_warm > experts:
            n_warm = max(0, experts - n_hot)
        n_cold = max(0, experts - n_hot - n_warm)

        hot_hits = 0
        warm_hits = 0
        cold_hits = 0
        plan_bits: list[list[int]] = []
        j_vals: list[float] = []
        r_cold = 0
        r_tot = 0

        for layer_idx in range(layers):
            off = layer_idx * experts
            ranked = self._rank_layer_experts(tot_c, tot_w, off, experts)
            hot_set = {e for e, _ in ranked[:n_hot]}
            warm_set = {e for e, _ in ranked[n_hot : n_hot + n_warm]}
            layer_bits = [2] * experts
            for e in hot_set:
                layer_bits[e] = 4
                hot_hits += tot_c[off + e]
            for e in warm_set:
                layer_bits[e] = 3
                warm_hits += tot_c[off + e]
            for e in range(experts):
                if e not in hot_set and e not in warm_set:
                    cold_hits += tot_c[off + e]
            if include_bitwidth_plan:
                plan_bits.append(layer_bits)

            if valid_wins >= 2:
                s1 = {e for e, _ in self._rank_layer_experts(half1_c, half1_w, off, experts)[:n_hot]}
                s2 = {e for e, _ in self._rank_layer_experts(half2_c, half2_w, off, experts)[:n_hot]}
                j_vals.append(len(s1 & s2) / float(len(s1 | s2) or 1))

                # Evaluate recent window strictly against HISTORICAL baseline (excluding recent_w!) -> prevents drift self-masking!
                base_ranked = self._rank_layer_experts(base_c, base_w, off, experts)
                base_cold = {e for e, _ in base_ranked[n_hot + n_warm :]}
                for e in range(experts):
                    h = recent_c[off + e]
                    r_tot += h
                    if e in base_cold:
                        r_cold += h

        total_hits = max(1, hot_hits + warm_hits + cold_hits)
        top20_jaccard = round(sum(j_vals) / len(j_vals), 4) if j_vals else None
        recent_cold_hit_rate = round(r_cold / float(r_tot), 4) if r_tot > 0 else None

        observed_tokens = tot_p_toks + tot_d_toks
        progress_pct = round(min(100.0, 100.0 * observed_tokens / float(self.min_tokens_threshold)), 2)
        ready = bool(
            observed_tokens >= self.min_tokens_threshold
            and top20_jaccard is not None
            and top20_jaccard >= self.jaccard_threshold
        )
        # Gate drift alerts on sufficient historical baseline (avoid cold-start false alarms)
        min_drift_base = max(1, self.min_tokens_threshold // 2)
        drift_alert = bool(
            valid_wins >= 3
            and baseline_toks >= min_drift_base
            and recent_cold_hit_rate is not None
            and recent_cold_hit_rate > DEFAULT_DRIFT_WARN_RATE
        )

        avg_bpw = (n_hot * 4.0 + n_warm * 3.0 + n_cold * 2.0) / float(experts)
        mem_ledger: dict[str, Any] = {
            "base_routed_bpw": ERGO_BASE_ROUTED_BPW,
            "proposed_routed_bpw": round(avg_bpw, 3),
        }
        if model_family == "ergo":
            base_gib_rank = (ERGO_ROUTED_PARAMS_PER_RANK * ERGO_BASE_ROUTED_BPW / 8.0) / (1024.0 ** 3)
            new_gib_rank = (ERGO_ROUTED_PARAMS_PER_RANK * avg_bpw / 8.0) / (1024.0 ** 3)
            saved_gib_rank = round(max(0.0, base_gib_rank - new_gib_rank), 2)
            mem_ledger.update(
                {
                    "est_saved_gib_per_rank": saved_gib_rank,
                    "est_saved_gib_cluster": round(saved_gib_rank * 4.0, 2),
                    "est_unlocked_concurrency": 6 if saved_gib_rank >= 9.0 else 4,
                }
            )

        status = "drift_repack_recommended" if drift_alert else ("ready_for_repack" if ready else "collecting_cold_start")
        report: dict[str, Any] = {
            "model_family": model_family,
            "num_moe_layers": layers,
            "num_experts": experts,
            "windows": valid_wins,
            "observed_tokens": observed_tokens,
            "prefill_tokens": tot_p_toks,
            "decode_tokens": tot_d_toks,
            "min_tokens_threshold": self.min_tokens_threshold,
            "token_progress_pct": progress_pct,
            "top20_jaccard": top20_jaccard,
            "jaccard_threshold": self.jaccard_threshold,
            "ready_for_repack": ready,
            "status": status,
            "drift_alert": drift_alert,
            "recent_cold_hit_rate": recent_cold_hit_rate,
            "tiers": {
                "tier_a_hot": {"experts_per_layer": n_hot, "bpw": 4.0, "traffic_share_pct": round(100.0 * hot_hits / total_hits, 2)},
                "tier_b_warm": {"experts_per_layer": n_warm, "bpw": 3.0, "traffic_share_pct": round(100.0 * warm_hits / total_hits, 2)},
                "tier_c_cold": {"experts_per_layer": n_cold, "bpw": 2.0, "traffic_share_pct": round(100.0 * cold_hits / total_hits, 2)},
            },
            "memory_ledger": mem_ledger,
            "live_poll": poll_info,
        }
        if include_bitwidth_plan:
            report["per_expert_bits"] = plan_bits
        with self._lock:
            if len(self._report_cache) > 16:
                self._report_cache.clear()
            self._report_cache[cache_key] = dict(report)
        return report

    def import_historical_agent_logs(
        self,
        *,
        records: list[dict[str, Any]] | None = None,
        source_path: str | None = None,
        allowed_roots: list[str] | None = None,
        label: str = "imported",
    ) -> dict[str, Any]:
        """Stream, redact secrets & build an offline router-scan JSONL corpus in O(1) RAM (symlink-safe)."""
        out_dir = os.path.join(self.data_dir, "router_telemetry")
        os.makedirs(out_dir, exist_ok=True)
        stamp = datetime.datetime.fromtimestamp(self._clock(), tz=datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
        safe_label = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in (label or "imported"))[:32] or "imported"
        out_path = os.path.join(out_dir, f"scan_corpus_{safe_label}_{stamp}_{new_id('imp')[-6:]}.jsonl")
        tmp_path = out_path + ".tmp"

        written = 0
        skipped = 0
        total_chars = 0
        h = hashlib.sha256()

        def _write_one(fh: Any, rec: dict[str, Any]) -> None:
            nonlocal written, skipped, total_chars
            if written >= MAX_IMPORT_LOG_RECORDS:
                skipped += 1
                return
            role, text = _extract_claude_or_trace_text(rec)
            if len(text) < 16:
                skipped += 1
                return
            line = json.dumps({"role": role, "text": text}, ensure_ascii=False) + "\n"
            raw = line.encode("utf-8")
            fh.write(raw)
            h.update(raw)
            written += 1
            total_chars += len(text)

        try:
            with open(tmp_path, "wb") as out_fh:
                if records is not None:
                    for item in records:
                        if isinstance(item, dict):
                            _write_one(out_fh, item)

                if source_path:
                    roots = [os.path.realpath(r) for r in (allowed_roots or [self.data_dir])]
                    if os.path.islink(source_path):
                        raise PermissionError(f"symlink source_path refused: {source_path}")
                    real = os.path.realpath(str(source_path))
                    if not any(real == rt or real.startswith(rt + os.sep) for rt in roots):
                        raise PermissionError(f"import source_path outside allowed roots: {source_path}")
                    if not os.path.exists(real):
                        raise FileNotFoundError(f"source_path not found: {source_path}")
                    files: list[str] = []
                    if os.path.isfile(real):
                        files.append(real)
                    elif os.path.isdir(real):
                        for root_dir, dirnames, fnames in os.walk(real, followlinks=False):
                            # Prune symlinked subdirectories
                            dirnames[:] = [d for d in sorted(dirnames) if not os.path.islink(os.path.join(root_dir, d))]
                            for fn in sorted(fnames):
                                if not fn.endswith(".jsonl"):
                                    continue
                                fp = os.path.join(root_dir, fn)
                                if os.path.islink(fp):
                                    continue
                                try:
                                    st = os.lstat(fp)
                                except OSError:
                                    continue
                                if not stat.S_ISREG(st.st_mode):
                                    continue
                                fp_real = os.path.realpath(fp)
                                if not any(fp_real == rt or fp_real.startswith(rt + os.sep) for rt in roots):
                                    continue
                                files.append(fp_real)
                    bytes_read = 0
                    for fp in files:
                        if bytes_read >= MAX_IMPORT_JSONL_BYTES or written >= MAX_IMPORT_LOG_RECORDS:
                            break
                        with open(fp, "rb") as fh:
                            while bytes_read < MAX_IMPORT_JSONL_BYTES and written < MAX_IMPORT_LOG_RECORDS:
                                raw_line = fh.readline(MAX_IMPORT_LINE_BYTES + 1)
                                if not raw_line:
                                    break
                                bytes_read += len(raw_line)
                                if len(raw_line) > MAX_IMPORT_LINE_BYTES:
                                    # Drain remainder of oversized line in bounded chunks without storing it
                                    skipped += 1
                                    while raw_line and not raw_line.endswith(b"\n"):
                                        raw_line = fh.readline(MAX_IMPORT_LINE_BYTES)
                                        bytes_read += len(raw_line)
                                        if bytes_read >= MAX_IMPORT_JSONL_BYTES:
                                            break
                                    continue
                                sline = raw_line.decode("utf-8", errors="replace").strip()
                                if not sline:
                                    continue
                                try:
                                    obj = json.loads(sline)
                                except ValueError:
                                    skipped += 1
                                    continue
                                if isinstance(obj, dict):
                                    _write_one(out_fh, obj)
            os.replace(tmp_path, out_path)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            except OSError:
                pass
            raise

        return {
            "corpus_path": out_path,
            "records_written": written,
            "records_skipped": skipped,
            "approx_tokens": total_chars // 4,
            "sha256": h.hexdigest(),
            "scan_hint": f"Tokenize corpus JSONL -> comma-separated IDs, then run: ergo_forward_check --model <ergo_dir> --ids-file <ids.txt> --scan-router-stats {out_dir}/scan_result_{stamp}.json",
        }
