"""S4.1 Trajectory-Level Regularized RSI Engine (`miraged.trajectory_rsi`).

Absorbs 2026 RRSI (Proposal/Selection Regularization), MemRSI (Multi-Turn Procedural Memory),
and Dream-RSI (Offline Holdout Trajectory Replay Gating) while strictly obeying Mirage's
3 iron invariants:
1. Zero intelligence degradation: 1.1T target weights remain 100% frozen; rules are human-auditable.
2. Zero KV-cache invalidation: promoted rules flow through `ExpertMemoryStore`'s SQLite-backed
   `session_playbook_pins`, so active conversations keep byte-identical prefixes.
3. Strict tenant isolation & secret hygiene: `isolated` tenants never cross-pollinate; `off`
   and disabled tenants are skipped; all trace text is redacted BEFORE regex extraction.

Pure Python stdlib; safe under `miraged.service`'s `MemoryMax=300M`.
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
import time
from typing import Any, Callable

from .expert_memory import (
    MAX_PROPOSED_PER_TENANT,
    ExpertMemoryStore,
    _approx_tokens,
    redact_secrets,
)
from .store import MirageStore, new_id

MAX_RULE_TOKENS = 120
STALE_RULE_DAYS = 30.0
DEDUP_JACCARD_THRESHOLD = 0.55
MAX_RSI_RUNS_PER_TENANT = 100

# Concrete error/failure signatures in multi-turn agent trajectories
_ERROR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("python_import_error", re.compile(r"(?i)(?:ModuleNotFoundError|ImportError):\s*([^\n]{4,100})")),
    ("http_error", re.compile(r"(?i)(?:HTTP\s+[45]\d{2}|API Error:\s*[45]\d{2}|status[_\s]*code[:=\s]+[45]\d{2})[^\n]{0,100}")),
    ("command_failed", re.compile(r"(?i)(?:command not found|exit(?:ed with)? code\s+[1-9]\d*|FAILED|PermissionError|FileNotFoundError|Traceback \(most recent call last\))[^\n]{0,100}")),
    ("syntax_or_compile_error", re.compile(r"(?i)(?:SyntaxError|TypeError|UnboundLocalError|error:\s+[^:\n]{4,100})")),
    ("tool_limit_or_schema", re.compile(r"(?i)(?:at most \d+ tools|invalid[_\s]request[_\s]error|tool[_\s]use.*error)[^\n]{0,100}")),
)

# Explicit user correction / redirection patterns (Chinese & English).
# Prohibition patterns capture the negation verb itself so "不要用 X" / "never use X" never flips polarity.
_CORRECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"((?:不要用|别用|千万不要|严禁|禁止使用)[：:\s]*[^\n。！？!?]{4,160})"),
    re.compile(r"(?i)\b((?:don'?t use|never use|stop using|avoid using)\s+[^\n.!?]{4,160})"),
    re.compile(r"(?:不对|错了|请改用|改用|应该用|必须是)[：:\s]*([^\n。！？!?]{6,160})"),
    re.compile(r"(?i)\b(?:no,\s*|wrong[.,]?\s*|actually[,\s]+|instead[,\s]+use\s+)([^\n.!?]{8,160})"),
)

# Concrete positive recovery signals (never match bare "use" so "Do NOT use X" cannot flip polarity!)
_FIX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:改为|换成|修正为|通过.*?修复为?|已通过|解决方式[：:])[：:\s]*([^\n。！？!?]{6,160})"),
    re.compile(r"(?i)\b(?:fixed by|resolved by|resolved with|switched to|workaround is)\b[:,]?\s*([^\n.!?]{6,160})"),
)

# Negation cues for conflict detection & fix-polarity guard
_NEG_RE = re.compile(
    r"(?i)(?:\b(?:never|don'?t|do not|stop using|must not|should not|cannot|can'?t|not use|avoid|forbid|disable)\b|不要用|不要|别用|别|禁止使用|禁止|严禁|切勿|不能|不可|不行|勿)"
)
_ASCII_WORD_RE = re.compile(r"[a-z0-9_./-]{2,}")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")
_STRIP_WRAPPER_RE = re.compile(r"^(?:遵循用户纠偏约束[：:]|始终|一直|默认|务必|always\s+)")


def _norm_tokens(text: str, *, strip_negation: bool = False) -> set[str]:
    """Tokenize ASCII words + CJK character bigrams so Chinese & English overlap work accurately."""
    s = (text or "").lower()
    s = _STRIP_WRAPPER_RE.sub("", s)
    if strip_negation:
        s = _NEG_RE.sub(" ", s)
    toks = set(_ASCII_WORD_RE.findall(s))
    for run in _CJK_RUN_RE.findall(s):
        if len(run) <= 2:
            toks.add(run)
        else:
            for i in range(len(run) - 1):
                toks.add(run[i : i + 2])
    return toks


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def _has_conflict(candidate: str, existing: str) -> bool:
    """Detect direct polarity inversion on overlapping subject terms (works for both EN & ZH)."""
    neg_c = bool(_NEG_RE.search(candidate))
    neg_e = bool(_NEG_RE.search(existing))
    if neg_c == neg_e:
        return False
    t_cand = _norm_tokens(candidate, strip_negation=True)
    t_exist = _norm_tokens(existing, strip_negation=True)
    if not t_cand or not t_exist:
        return False
    if _jaccard(t_cand, t_exist) >= 0.35:
        return True
    smaller = min(len(t_cand), len(t_exist))
    return smaller >= 2 and (len(t_cand & t_exist) / float(smaller)) >= 0.60


def _trace_texts(rec: dict[str, Any]) -> tuple[str, str]:
    """Extract and immediately redact prompt & response text so secrets never touch regexes or DB."""
    tr = rec.get("trace") if isinstance(rec.get("trace"), dict) else {}
    raw_p = str(tr.get("prompt_preview") or rec.get("prompt") or "").strip()[:8192]
    raw_r = str(tr.get("response_text") or rec.get("response") or rec.get("text") or "").strip()[:8192]
    return redact_secrets(raw_p), redact_secrets(raw_r)


def _detect_error_signature(text: str) -> tuple[str, str] | None:
    for kind, pat in _ERROR_PATTERNS:
        m = pat.search(text or "")
        if m:
            snippet = m.group(0).strip()[:120]
            return kind, snippet
    return None


def _specific_error_key(err_kind: str, err_snip: str) -> str:
    """Include specific exception/symbol token so unrelated errors under the same broad class don't collide."""
    toks = sorted(t for t in _norm_tokens(err_snip) if len(t) >= 3)[:3]
    return f"{err_kind}:" + " ".join(toks) if toks else err_kind


class TrajectoryRSIEngine:
    """Offline Multi-Turn Causal Trajectory RSI + Dream-RSI Holdout Replay Gate."""

    def __init__(
        self,
        store: MirageStore,
        expert_memory: ExpertMemoryStore,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.store = store
        self.expert_memory = expert_memory
        self._clock = clock

    @staticmethod
    def build_trajectories(traces: list[dict[str, Any]], *, tenant_id: str) -> list[dict[str, Any]]:
        """Group tenant-scoped traces chronologically into multi-turn session trajectories."""
        by_sess: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for rec in traces:
            if not isinstance(rec, dict):
                continue
            if str(rec.get("tenant_id") or "") != tenant_id:
                continue
            sid = str(rec.get("session_id") or "").strip()
            if not sid:
                continue
            by_sess[sid].append(rec)
        trajectories: list[dict[str, Any]] = []
        for sid, turns in by_sess.items():
            turns.sort(key=lambda r: (float(r.get("ts") or 0.0), int(r.get("sample_id") or 0)))
            trajectories.append(
                {
                    "session_id": sid,
                    "first_ts": float(turns[0].get("ts") or 0.0),
                    "first_sample_id": int(turns[0].get("sample_id") or 0),
                    "turns": turns,
                }
            )
        # Fall back cleanly to monotonic `sample_id` when older TraceVault rows lack `ts`
        trajectories.sort(key=lambda t: (t["first_ts"], t["first_sample_id"], t["session_id"]))
        return trajectories

    @staticmethod
    def _mine_candidates(trajectories: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Mine Error->Recovery loops and User Correction rules from redacted training trajectories."""
        buckets: dict[str, dict[str, Any]] = {}

        def _add_candidate(
            *,
            kind: str,
            category: str,
            trigger_sig: str,
            title: str,
            content: str,
            session_id: str,
            base_conf: float,
        ) -> None:
            clean_title = redact_secrets(title).strip()[:96]
            clean_content = redact_secrets(content).strip()[:360]
            clean_sig = redact_secrets(trigger_sig).strip()[:120]
            if len(clean_content) < 12 or _approx_tokens(clean_content) > MAX_RULE_TOKENS:
                return
            key = hashlib.sha256(f"{category}:{clean_sig}:{clean_content[:64]}".encode("utf-8")).hexdigest()[:16]
            ent = buckets.get(key)
            if ent is None:
                buckets[key] = {
                    "candidate_id": f"rsi-{key}",
                    "signal_kind": kind,
                    "category": category,
                    "trigger_sig": clean_sig,
                    "title": clean_title,
                    "content": clean_content,
                    "sessions": {session_id},
                    "occurrences": 1,
                    "confidence": base_conf,
                }
            else:
                ent["sessions"].add(session_id)
                ent["occurrences"] += 1
                ent["confidence"] = min(0.96, ent["confidence"] + 0.05)

        for traj in trajectories:
            sid = traj["session_id"]
            turns = traj["turns"]
            for i, turn in enumerate(turns):
                prompt, resp = _trace_texts(turn)
                # 1. Explicit User Correction cues in redacted prompt
                for pat in _CORRECTION_PATTERNS:
                    m = pat.search(prompt)
                    if m:
                        directive = m.group(1).strip(" ：:;,.!?")
                        if len(directive) >= 8:
                            sig_terms = sorted(_norm_tokens(directive, strip_negation=True))[:4]
                            _add_candidate(
                                kind="user_correction",
                                category="preference",
                                trigger_sig=" ".join(sig_terms) or "user_correction",
                                title=f"用户纠偏: {directive[:42]}",
                                content=f"遵循用户纠偏约束：{directive}",
                                session_id=sid,
                                base_conf=0.86,
                            )
                        break

                # 2. Multi-Turn Error -> Positive Recovery loop
                err = _detect_error_signature(prompt) or _detect_error_signature(resp)
                if err is not None:
                    err_kind, err_snip = err
                    for j in range(i + 1, min(len(turns), i + 3)):
                        nprompt, nresp = _trace_texts(turns[j])
                        # Skip turns that still carry error traces in either prompt (tool output) or response
                        if _detect_error_signature(nprompt) is not None or _detect_error_signature(nresp) is not None:
                            continue
                        fix_text = ""
                        for src in (nresp, nprompt):
                            for fpat in _FIX_PATTERNS:
                                fm = fpat.search(src)
                                if not fm:
                                    continue
                                # Reject fix matches preceded by negation ("do NOT ...")
                                lead = src[max(0, fm.start() - 24) : fm.start()]
                                if _NEG_RE.search(lead):
                                    continue
                                cand_fix = fm.group(1).strip(" ：:;,.!?")
                                if len(cand_fix) >= 6:
                                    fix_text = cand_fix
                                    break
                            if fix_text:
                                break
                        if fix_text:
                            _add_candidate(
                                kind="error_recovery",
                                category="pitfall",
                                trigger_sig=_specific_error_key(err_kind, err_snip),
                                title=f"避坑[{err_kind}]: {err_snip[:36]}",
                                content=f"遇到 `{err_snip[:70]}` 时，直接采取已验证解法：{fix_text[:180]}",
                                session_id=sid,
                                base_conf=0.82,
                            )
                            break

        out: list[dict[str, Any]] = []
        for ent in buckets.values():
            ent["session_count"] = len(ent["sessions"])
            ent["sessions"] = sorted(ent["sessions"])[:10]
            out.append(ent)
        out.sort(key=lambda c: (-c["session_count"], -c["occurrences"], -c["confidence"], c["candidate_id"]))
        return out

    @staticmethod
    def _score_on_holdout(
        candidate: dict[str, Any],
        heldout_trajs: list[dict[str, Any]],
        existing_memories: list[dict[str, Any]],
        remaining_budget_tokens: int,
    ) -> dict[str, Any]:
        """Dream-RSI Selection Gate: verify generalization, zero conflict, and token budget."""
        cand_toks = _norm_tokens(candidate["content"])
        rule_tokens = _approx_tokens(candidate["title"] + " " + candidate["content"])

        # Proposal regularization: check polarity contradiction BEFORE duplicate check
        for mem in existing_memories:
            if mem.get("status") == "disabled":
                continue
            ex_content = str(mem.get("content") or "")
            ex_txt = f"{mem.get('title') or ''} {ex_content}"
            if _has_conflict(candidate["content"], ex_content) or _has_conflict(candidate["content"], ex_txt):
                return {
                    "verdict": "REJECT_CONFLICT",
                    "conflict_memory_id": mem.get("memory_id"),
                    "rule_tokens": rule_tokens,
                    "heldout_matches": 0,
                    "conflicts": 1,
                    "rsi_score": 0.0,
                }
            if _jaccard(cand_toks, _norm_tokens(ex_txt)) >= DEDUP_JACCARD_THRESHOLD:
                return {
                    "verdict": "REJECT_DUPLICATE",
                    "matched_memory_id": mem.get("memory_id"),
                    "rule_tokens": rule_tokens,
                    "heldout_matches": 0,
                    "conflicts": 0,
                    "rsi_score": 0.0,
                }

        if rule_tokens > remaining_budget_tokens:
            return {
                "verdict": "REJECT_BUDGET",
                "rule_tokens": rule_tokens,
                "heldout_matches": 0,
                "conflicts": 0,
                "rsi_score": 0.0,
            }

        # Heldout trajectory replay scoring across ALL turns (zero session leakage)
        heldout_matches = 0
        heldout_error_trajs = 0
        trig = str(candidate.get("trigger_sig") or "")
        trig_kind, _, trig_rest = trig.partition(":")
        trig_terms = _norm_tokens(trig_rest or trig, strip_negation=True)

        for traj in heldout_trajs:
            traj_errs: list[tuple[str, str]] = []
            traj_toks: set[str] = set()
            for t in traj["turns"]:
                p, r = _trace_texts(t)
                for chunk in (p, r):
                    if not chunk:
                        continue
                    traj_toks.update(_norm_tokens(chunk, strip_negation=True))
                    e = _detect_error_signature(chunk)
                    if e is not None:
                        traj_errs.append(e)
            if traj_errs:
                heldout_error_trajs += 1
            if candidate["signal_kind"] == "error_recovery":
                matched_err = False
                for ek, es in traj_errs:
                    if ek != trig_kind:
                        continue
                    if not trig_terms or len(trig_terms & _norm_tokens(es)) >= 1:
                        matched_err = True
                        break
                if matched_err:
                    heldout_matches += 1
            elif trig_terms and len(trig_terms & traj_toks) >= max(1, min(2, len(trig_terms))):
                heldout_matches += 1

        tok_penalty = min(0.25, rule_tokens / 400.0)
        score = round(
            max(
                0.0,
                0.45 * min(1.0, candidate["session_count"] / 2.0)
                + 0.45 * (1.0 if heldout_matches > 0 else (0.35 if not heldout_trajs else 0.0))
                + 0.10 * candidate["confidence"]
                - tok_penalty,
            ),
            4,
        )
        if heldout_trajs and heldout_matches == 0 and candidate["session_count"] < 2:
            verdict = "REJECT_OVERFIT"
        elif heldout_matches > 0 and score >= 0.65:
            verdict = "PROMOTE_READY"
        else:
            verdict = "PROPOSE_ONLY"

        return {
            "verdict": verdict,
            "rule_tokens": rule_tokens,
            "heldout_trajectories": len(heldout_trajs),
            "heldout_error_trajectories": heldout_error_trajs,
            "heldout_matches": heldout_matches,
            "conflicts": 0,
            "rsi_score": score,
        }

    def run_cycle(
        self,
        *,
        tenant_id: str,
        traces: list[dict[str, Any]],
        dry_run: bool = False,
        actor: str = "trajectory_rsi",
    ) -> dict[str, Any]:
        """Run one complete Trajectory RSI cycle: reconstruct -> mine -> Dream-RSI gate -> persist proposals."""
        tid = (str(tenant_id) or "shared").strip() or "shared"
        trajs = self.build_trajectories(traces, tenant_id=tid)
        if len(trajs) >= 3:
            split_idx = max(1, int(len(trajs) * 0.8))
            if split_idx >= len(trajs):
                split_idx = len(trajs) - 1
            train_trajs = trajs[:split_idx]
            heldout_trajs = trajs[split_idx:]
        else:
            train_trajs = trajs
            heldout_trajs = []

        cfg = self.expert_memory.get_config(tid)
        existing = self.expert_memory.list_memories(tenant_id=tid, limit=500)
        active_tokens = sum(
            _approx_tokens(f"{m.get('title') or ''} {m.get('content') or ''}")
            for m in existing
            if m.get("status") == "active"
        )
        proposed_count = sum(1 for m in existing if m.get("status") == "proposed")
        budget = int(cfg.get("max_tokens_budget", 1200))
        remaining_budget = max(0, budget - active_tokens)

        now = self._clock()
        stale_cutoff = now - STALE_RULE_DAYS * 86400.0
        stale_ids = [
            m["memory_id"]
            for m in existing
            if m.get("status") == "active"
            and int(m.get("hits") or 0) == 0
            and float(m.get("created_ts") or now) < stale_cutoff
        ]

        candidates = self._mine_candidates(train_trajs)
        evaluated: list[dict[str, Any]] = []
        created_memories: list[dict[str, Any]] = []
        auto_act = bool(cfg.get("auto_activate", False))

        for cand in candidates[:12]:
            gate = self._score_on_holdout(cand, heldout_trajs, existing, remaining_budget)
            entry = {**cand, "gate": gate}
            evaluated.append(entry)
            if dry_run or gate["verdict"] not in ("PROMOTE_READY", "PROPOSE_ONLY"):
                continue
            target_status = "active" if (auto_act and gate["verdict"] == "PROMOTE_READY") else "proposed"
            if target_status == "proposed" and proposed_count >= MAX_PROPOSED_PER_TENANT:
                entry["gate"] = {**gate, "verdict": "REJECT_PROPOSED_CAP"}
                continue
            try:
                mem = self.expert_memory.add_memory(
                    tenant_id=tid,
                    category=cand["category"],
                    title=cand["title"],
                    content=cand["content"],
                    confidence=cand["confidence"],
                    status=target_status,
                    source_session_id=cand["sessions"][0] if cand["sessions"] else None,
                    actor=actor,
                )
                created_memories.append(mem)
                existing.append(mem)
                remaining_budget = max(0, remaining_budget - gate["rule_tokens"])
                if target_status == "proposed":
                    proposed_count += 1
            except Exception as exc:
                entry["persist_error"] = str(exc)

        run_id = new_id("rsi")
        summary = {
            "rsi_run_id": run_id,
            "tenant_id": tid,
            "ts": now,
            "dry_run": bool(dry_run),
            "trajectories_total": len(trajs),
            "train_trajectories": len(train_trajs),
            "heldout_trajectories": len(heldout_trajs),
            "candidates_mined": len(candidates),
            "proposals_created": len(created_memories),
            "stale_memory_ids": stale_ids,
            "playbook_tokens_used": active_tokens,
            "playbook_tokens_budget": budget,
            "evaluated": evaluated,
            "created_memory_ids": [m["memory_id"] for m in created_memories],
        }
        if not dry_run:
            with self.store.tx() as cur:
                cur.execute(
                    "INSERT INTO rsi_runs (rsi_run_id, tenant_id, ts, trajectories_total, candidates_mined, proposals_created, summary_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        run_id,
                        tid,
                        now,
                        len(trajs),
                        len(candidates),
                        len(created_memories),
                        json.dumps(summary, ensure_ascii=False),
                    ),
                )
                # Bounded retention: keep latest MAX_RSI_RUNS_PER_TENANT runs per tenant
                cur.execute(
                    "DELETE FROM rsi_runs WHERE tenant_id = ? AND rsi_run_id NOT IN ("
                    "  SELECT rsi_run_id FROM rsi_runs WHERE tenant_id = ? ORDER BY ts DESC LIMIT ?"
                    ")",
                    (tid, tid, MAX_RSI_RUNS_PER_TENANT),
                )
        return summary

    def list_runs(self, *, tenant_id: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        if tenant_id:
            rows = self.store.query_all(
                "SELECT summary_json FROM rsi_runs WHERE tenant_id = ? ORDER BY ts DESC LIMIT ?",
                (tenant_id, max(1, min(int(limit), 100))),
            )
        else:
            rows = self.store.query_all(
                "SELECT summary_json FROM rsi_runs ORDER BY ts DESC LIMIT ?",
                (max(1, min(int(limit), 100)),),
            )
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                out.append(json.loads(r["summary_json"]))
            except Exception:
                pass
        return out
