"""S3.1 Zero-Overhead MoE Router Telemetry, Usage-Aware Convergence Tracker & Historical Log Importer.

Tracks per-layer routed expert hit counts and gate-weight sums across all MoE layers
(e.g., Ergo 1.1T: 63 MoE layers x 256 experts = 16,128 routed experts) with:
- Restart/reset-safe delta polling from `dgpp-serve` (`GET /v1/internal/router-stats`)
- Persistent rolling-window storage in SQLite (`router_expert_windows`, zlib-compressed)
- Usage-Aware S3.2 three-tier mixed-precision EXL3 planner (Tier A 4bpw / Tier B 3bpw / Tier C 2bpw)
  protected by a general-domain prior and non-frequency-only scoring (hits + gate weight)
- Strict convergence gating (min tokens + Top-20% window Jaccard >= 0.90) & cold-tier drift monitoring
- Secret-redacted historical Agent chat log importer (Claude Code / TraceVault JSONL -> scan corpus)

Pure Python stdlib; safe under `miraged.service`'s `MemoryMax=300M`.
"""
from __future__ import annotations

import datetime
import hashlib
import http.client
import json
import math
import os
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
MAX_IMPORT_LOG_RECORDS = 20_000
MAX_IMPORT_JSONL_BYTES = 64 * 1024 * 1024  # 64 MiB safety cap

# Ergo 1.1T TP4 exact physical memory constants (63 MoE layers x 256 experts x [up+down] 8192x4096)
ERGO_ROUTED_PARAMS_PER_RANK = (63 * 256 * 2 * 8192 * 4096) / 4.0  # ~270.58B params / rank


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
    # TraceVault format
    tr = rec.get("trace")
    if isinstance(tr, dict):
        p = str(tr.get("prompt_preview") or tr.get("prompt") or "").strip()
        r = str(tr.get("response_text") or tr.get("response") or tr.get("text") or "").strip()
        combined = "\n".join(x for x in (p, r) if x)
        if combined:
            return "trace", redact_secrets(combined)[:8192]
    # Claude Code ~/.claude/projects/**/*.jsonl message envelope
    msg = rec.get("message")
    if isinstance(msg, dict):
        role = str(msg.get("role") or rec.get("type") or "unknown")
        content = msg.get("content")
        parts: list[str] = []
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for blk in content[:32]:
                if isinstance(blk, str):
                    parts.append(blk)
                elif isinstance(blk, dict):
                    txt = blk.get("text") or blk.get("thinking") or blk.get("content")
                    if isinstance(txt, str) and txt.strip():
                        parts.append(txt)
                    elif blk.get("type") == "tool_use" and blk.get("name"):
                        parts.append(f"[tool:{blk.get('name')}]")
        joined = "\n".join(p.strip() for p in parts if p and p.strip())
        if joined:
            return role, redact_secrets(joined)[:8192]
    # Generic flat OpenAI/Anthropic/text record
    for k in ("text", "content", "response", "prompt"):
        val = rec.get(k)
        if isinstance(val, str) and val.strip():
            return str(rec.get("role") or "text"), redact_secrets(val.strip())[:8192]
    return "", ""


class RouterTelemetryManager:
    """Collects, persists, and analyzes MoE router telemetry for Usage-Aware S3.2/S3.3 readiness."""

    def __init__(
        self,
        store: MirageStore,
        *,
        data_dir: str,
        runtime_base_url: str = "http://100.64.0.9:18971",
        api_key_fn: Callable[[], str] | None = None,
        clock: Callable[[], float] = time.time,
        min_tokens_threshold: int = DEFAULT_MIN_TOKENS_THRESHOLD,
        jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
    ) -> None:
        self.store = store
        self.data_dir = data_dir
        self.runtime_base_url = runtime_base_url.rstrip("/")
        self._api_key_fn = api_key_fn
        self._clock = clock
        self.min_tokens_threshold = max(1, int(min_tokens_threshold))
        self.jaccard_threshold = float(jaccard_threshold)
        self._lock = threading.RLock()
        # Last raw cumulative counters seen from the live engine process (for restart-safe delta extraction)
        self._last_live_raw: dict[str, dict[str, Any]] = {}
        self._last_poll_status: dict[str, Any] = {"reachable": False, "supported": False}

    def _http_get_router_stats(self, timeout_s: float = 2.0) -> tuple[int, dict[str, Any]]:
        u = urllib.parse.urlparse(self.runtime_base_url)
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
        layers = int(doc.get("num_moe_layers") or 0)
        experts = int(doc.get("num_experts") or 0)
        if layers <= 0 or experts <= 0 or layers > 256 or experts > 4096:
            return {"reachable": True, "supported": False, "error": "invalid router-stats geometry"}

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
            return {"reachable": True, "supported": False, "error": "malformed router-stats matrix"}

        with self._lock:
            prev = self._last_live_raw.get(family)
            restarted = False
            if (
                prev is None
                or prev["layers"] != layers
                or prev["experts"] != experts
            ):
                restarted = True
            else:
                # Detect counter decrease (engine restart or /reset)
                for l in range(layers):
                    for e in range(experts):
                        if int(p_counts[l][e]) < prev["p_counts"][l][e] or int(d_counts[l][e]) < prev["d_counts"][l][e]:
                            restarted = True
                            break
                    if restarted:
                        break

            dp_c = _zero_int_matrix(layers, experts)
            dp_w = _zero_float_matrix(layers, experts)
            dd_c = _zero_int_matrix(layers, experts)
            dd_w = _zero_float_matrix(layers, experts)
            delta_hits = 0
            for l in range(layers):
                for e in range(experts):
                    pc = max(0, int(p_counts[l][e]))
                    pw = max(0.0, float(p_wsums[l][e])) if math.isfinite(float(p_wsums[l][e])) else 0.0
                    dc = max(0, int(d_counts[l][e]))
                    dw = max(0.0, float(d_wsums[l][e])) if math.isfinite(float(d_wsums[l][e])) else 0.0
                    if restarted or prev is None:
                        dp_c[l][e], dp_w[l][e] = pc, pw
                        dd_c[l][e], dd_w[l][e] = dc, dw
                    else:
                        dp_c[l][e] = max(0, pc - prev["p_counts"][l][e])
                        dp_w[l][e] = max(0.0, pw - prev["p_wsums"][l][e])
                        dd_c[l][e] = max(0, dc - prev["d_counts"][l][e])
                        dd_w[l][e] = max(0.0, dw - prev["d_wsums"][l][e])
                    delta_hits += dp_c[l][e] + dd_c[l][e]

            self._last_live_raw[family] = {
                "layers": layers,
                "experts": experts,
                "p_counts": [[max(0, int(x)) for x in row] for row in p_counts],
                "p_wsums": [[max(0.0, float(x)) if math.isfinite(float(x)) else 0.0 for x in row] for row in p_wsums],
                "d_counts": [[max(0, int(x)) for x in row] for row in d_counts],
                "d_wsums": [[max(0.0, float(x)) if math.isfinite(float(x)) else 0.0 for x in row] for row in d_wsums],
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
        return dict(self._last_poll_status)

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
        if layers <= 0 or experts <= 0 or layers > 256 or experts > 4096:
            raise ValueError("invalid router geometry")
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
        for l in range(layers):
            rpc = [max(0, int(x)) for x in prefill_counts[l]]
            rpw = [round(max(0.0, float(x)), 5) if math.isfinite(float(x)) else 0.0 for x in prefill_weight_sums[l]]
            rdc = [max(0, int(x)) for x in dc[l]]
            rdw = [round(max(0.0, float(x)), 5) if math.isfinite(float(x)) else 0.0 for x in dw[l]]
            p_hits += sum(rpc)
            d_hits += sum(rdc)
            clean_pc.append(rpc)
            clean_pw.append(rpw)
            clean_dc.append(rdc)
            clean_dw.append(rdw)

        denom = max(1, layers * max(1, int(topk)))
        p_toks = p_hits // denom
        d_toks = d_hits // denom
        payload = json.dumps(
            {
                "pc": clean_pc,
                "pw": clean_pw,
                "dc": clean_dc,
                "dw": clean_dw,
            },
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
        return {
            "window_id": win_id,
            "model_family": model_family,
            "source": source,
            "prefill_tokens": p_toks,
            "decode_tokens": d_toks,
            "compressed_bytes": len(blob),
            "ts": now,
        }

    def _load_windows(self, model_family: str, limit: int = 240) -> list[dict[str, Any]]:
        rows = self.store.query_all(
            "SELECT window_id, ts, source, num_moe_layers, num_experts, prefill_tokens, decode_tokens, payload_zlib "
            "FROM router_expert_windows WHERE model_family = ? ORDER BY ts ASC, id ASC LIMIT ?",
            (model_family, max(1, min(int(limit), 1000))),
        )
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                raw = zlib.decompress(r["payload_zlib"])
                mat = json.loads(raw.decode("utf-8"))
            except Exception:
                continue
            out.append(
                {
                    "window_id": r["window_id"],
                    "ts": float(r["ts"]),
                    "source": r["source"],
                    "layers": int(r["num_moe_layers"]),
                    "experts": int(r["num_experts"]),
                    "prefill_tokens": int(r["prefill_tokens"]),
                    "decode_tokens": int(r["decode_tokens"]),
                    "pc": mat.get("pc"),
                    "pw": mat.get("pw"),
                    "dc": mat.get("dc"),
                    "dw": mat.get("dw"),
                }
            )
        return out

    @staticmethod
    def _rank_layer_experts(
        counts: list[int],
        wsums: list[float],
        *,
        prior_strength: float = 0.25,
    ) -> list[tuple[int, float]]:
        """Score experts by combining log-frequency AND mean gate weight (protecting rare <think> experts) + prior."""
        n = len(counts)
        log_hits = [math.log1p(max(0, c)) for c in counts]
        max_log = max(log_hits) or 1.0
        mean_w = [(wsums[i] / counts[i]) if counts[i] > 0 else 0.0 for i in range(n)]
        max_mw = max(mean_w) or 1.0
        scored: list[tuple[int, float]] = []
        for i in range(n):
            f_norm = log_hits[i] / max_log
            w_norm = mean_w[i] / max_mw
            emp = 0.55 * f_norm + 0.45 * w_norm
            # General-domain prior floor prevents cold-start overfitting to a single project
            score = (1.0 - prior_strength) * emp + prior_strength * 0.5
            scored.append((i, score))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored

    def build_readiness_report(
        self,
        *,
        model_family: str = "ergo",
        hot_frac: float = 0.20,
        warm_frac: float = 0.30,
        prior_strength: float = 0.25,
        include_bitwidth_plan: bool = False,
    ) -> dict[str, Any]:
        """Compute Usage-Aware S3.2 convergence, tier split, cold-hit drift, and memory savings ledger."""
        wins = self._load_windows(model_family)
        with self._lock:
            poll_info = dict(self._last_poll_status)
        if not wins:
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

        layers = wins[-1]["layers"]
        experts = wins[-1]["experts"]
        compat_wins = [w for w in wins if w["layers"] == layers and w["experts"] == experts]

        tot_c = _zero_int_matrix(layers, experts)
        tot_w = _zero_float_matrix(layers, experts)
        tot_p_toks = 0
        tot_d_toks = 0
        for w in compat_wins:
            tot_p_toks += w["prefill_tokens"]
            tot_d_toks += w["decode_tokens"]
            for l in range(layers):
                pc, pw, dc, dw = w["pc"][l], w["pw"][l], w["dc"][l], w["dw"][l]
                for e in range(experts):
                    tot_c[l][e] += int(pc[e]) + int(dc[e])
                    tot_w[l][e] += float(pw[e]) + float(dw[e])

        n_hot = max(1, int(round(experts * hot_frac)))
        n_warm = max(1, int(round(experts * warm_frac)))
        if n_hot + n_warm > experts:
            n_warm = max(0, experts - n_hot)
        n_cold = max(0, experts - n_hot - n_warm)

        hot_hits = 0
        warm_hits = 0
        cold_hits = 0
        plan_bits: list[list[int]] = []
        top_sets_total: list[set[int]] = []
        for l in range(layers):
            ranked = self._rank_layer_experts(tot_c[l], tot_w[l], prior_strength=prior_strength)
            hot_set = {e for e, _ in ranked[:n_hot]}
            warm_set = {e for e, _ in ranked[n_hot : n_hot + n_warm]}
            top_sets_total.append(hot_set)
            layer_bits = [2] * experts
            for e in hot_set:
                layer_bits[e] = 4
                hot_hits += tot_c[l][e]
            for e in warm_set:
                layer_bits[e] = 3
                warm_hits += tot_c[l][e]
            for e in range(experts):
                if e not in hot_set and e not in warm_set:
                    cold_hits += tot_c[l][e]
            plan_bits.append(layer_bits)

        total_hits = max(1, hot_hits + warm_hits + cold_hits)
        tier_a_share = hot_hits / total_hits
        tier_b_share = warm_hits / total_hits
        tier_c_share = cold_hits / total_hits

        # Window-over-window Top-20% convergence (compare first half vs second half of accumulated windows)
        top20_jaccard: float | None = None
        recent_cold_hit_rate: float | None = None
        if len(compat_wins) >= 2:
            mid = len(compat_wins) // 2
            half1 = compat_wins[:mid]
            half2 = compat_wins[mid:]
            j_vals: list[float] = []
            for l in range(layers):
                c1 = [0] * experts
                w1 = [0.0] * experts
                c2 = [0] * experts
                w2 = [0.0] * experts
                for w in half1:
                    for e in range(experts):
                        c1[e] += int(w["pc"][l][e]) + int(w["dc"][l][e])
                        w1[e] += float(w["pw"][l][e]) + float(w["dw"][l][e])
                for w in half2:
                    for e in range(experts):
                        c2[e] += int(w["pc"][l][e]) + int(w["dc"][l][e])
                        w2[e] += float(w["pw"][l][e]) + float(w["dw"][l][e])
                s1 = {e for e, _ in self._rank_layer_experts(c1, w1, prior_strength=0.0)[:n_hot]}
                s2 = {e for e, _ in self._rank_layer_experts(c2, w2, prior_strength=0.0)[:n_hot]}
                union = len(s1 | s2) or 1
                j_vals.append(len(s1 & s2) / union)
            top20_jaccard = round(sum(j_vals) / len(j_vals), 4)

            # Check recent window drift against Tier C cold set
            recent_w = compat_wins[-1]
            r_cold = 0
            r_tot = 0
            for l in range(layers):
                for e in range(experts):
                    h = int(recent_w["pc"][l][e]) + int(recent_w["dc"][l][e])
                    r_tot += h
                    if plan_bits[l][e] == 2:
                        r_cold += h
            if r_tot > 0:
                recent_cold_hit_rate = round(r_cold / r_tot, 4)

        observed_tokens = tot_p_toks + tot_d_toks
        progress_pct = round(min(100.0, 100.0 * observed_tokens / float(self.min_tokens_threshold)), 2)
        ready = bool(
            observed_tokens >= self.min_tokens_threshold
            and top20_jaccard is not None
            and top20_jaccard >= self.jaccard_threshold
        )
        drift_alert = bool(recent_cold_hit_rate is not None and recent_cold_hit_rate > DEFAULT_DRIFT_WARN_RATE)

        avg_bpw = (n_hot * 4.0 + n_warm * 3.0 + n_cold * 2.0) / float(experts)
        base_bpw = 3.00
        # Exact Ergo per-rank routed-expert memory math
        base_gib_rank = (ERGO_ROUTED_PARAMS_PER_RANK * base_bpw / 8.0) / (1024.0 ** 3)
        new_gib_rank = (ERGO_ROUTED_PARAMS_PER_RANK * avg_bpw / 8.0) / (1024.0 ** 3)
        saved_gib_rank = round(max(0.0, base_gib_rank - new_gib_rank), 2)

        status = "drift_repack_recommended" if drift_alert else ("ready_for_repack" if ready else "collecting_cold_start")
        report: dict[str, Any] = {
            "model_family": model_family,
            "num_moe_layers": layers,
            "num_experts": experts,
            "windows": len(compat_wins),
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
                "tier_a_hot": {"experts_per_layer": n_hot, "bpw": 4.0, "traffic_share_pct": round(100.0 * tier_a_share, 2)},
                "tier_b_warm": {"experts_per_layer": n_warm, "bpw": 3.0, "traffic_share_pct": round(100.0 * tier_b_share, 2)},
                "tier_c_cold": {"experts_per_layer": n_cold, "bpw": 2.0, "traffic_share_pct": round(100.0 * tier_c_share, 2)},
            },
            "memory_ledger": {
                "base_routed_bpw": base_bpw,
                "proposed_routed_bpw": round(avg_bpw, 3),
                "est_saved_gib_per_rank": saved_gib_rank,
                "est_saved_gib_cluster": round(saved_gib_rank * 4.0, 2),
                "est_unlocked_concurrency": 6 if saved_gib_rank >= 9.0 else 4,
            },
            "live_poll": poll_info,
        }
        if include_bitwidth_plan:
            report["per_expert_bits"] = plan_bits
        return report

    def import_historical_agent_logs(
        self,
        *,
        records: list[dict[str, Any]] | None = None,
        source_path: str | None = None,
        allowed_roots: list[str] | None = None,
        label: str = "imported",
    ) -> dict[str, Any]:
        """Redact secrets & build a clean offline router-scan JSONL corpus from Claude Code / Agent logs."""
        extracted: list[dict[str, Any]] = []
        skipped = 0
        total_chars = 0

        def _consume(rec: dict[str, Any]) -> None:
            nonlocal skipped, total_chars
            if len(extracted) >= MAX_IMPORT_LOG_RECORDS:
                skipped += 1
                return
            role, text = _extract_claude_or_trace_text(rec)
            if len(text) < 16:
                skipped += 1
                return
            total_chars += len(text)
            extracted.append({"role": role, "text": text})

        if records is not None:
            for item in records:
                if isinstance(item, dict):
                    _consume(item)

        if source_path:
            real = os.path.realpath(str(source_path))
            roots = [os.path.realpath(r) for r in (allowed_roots or [self.data_dir])]
            if not any(real == rt or real.startswith(rt + os.sep) for rt in roots):
                raise PermissionError(f"import source_path outside allowed roots: {source_path}")
            files: list[str] = []
            if os.path.isfile(real):
                files.append(real)
            elif os.path.isdir(real):
                for root_dir, _, fnames in os.walk(real):
                    for fn in sorted(fnames):
                        if fn.endswith(".jsonl"):
                            files.append(os.path.join(root_dir, fn))
            else:
                raise FileNotFoundError(f"source_path not found: {source_path}")
            bytes_read = 0
            for fp in files:
                if bytes_read >= MAX_IMPORT_JSONL_BYTES or len(extracted) >= MAX_IMPORT_LOG_RECORDS:
                    break
                with open(fp, "r", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        bytes_read += len(line.encode("utf-8", errors="ignore"))
                        if bytes_read > MAX_IMPORT_JSONL_BYTES or len(extracted) >= MAX_IMPORT_LOG_RECORDS:
                            break
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                        except ValueError:
                            skipped += 1
                            continue
                        if isinstance(obj, dict):
                            _consume(obj)

        out_dir = os.path.join(self.data_dir, "router_telemetry")
        os.makedirs(out_dir, exist_ok=True)
        stamp = datetime.datetime.utcfromtimestamp(self._clock()).strftime("%Y%m%d_%H%M%S")
        safe_label = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in (label or "imported"))[:32]
        out_path = os.path.join(out_dir, f"scan_corpus_{safe_label}_{stamp}.jsonl")
        tmp_path = out_path + ".tmp"
        h = hashlib.sha256()
        with open(tmp_path, "w", encoding="utf-8") as fh:
            for item in extracted:
                line = json.dumps(item, ensure_ascii=False) + "\n"
                fh.write(line)
                h.update(line.encode("utf-8"))
        os.replace(tmp_path, out_path)
        return {
            "corpus_path": out_path,
            "records_written": len(extracted),
            "records_skipped": skipped,
            "approx_tokens": total_chars // 4,
            "sha256": h.hexdigest(),
            "scan_hint": f"ergo_forward_check --scan-router-stats {out_dir}/scan_result_{stamp}.json",
        }
