"""Self-Evolving Speculative Drafter OS (`miraged.evolution`).

Supports DeepSeek DSpark, GLM DFlash2, and future drafters with hard safety invariants:
1. Target bit-identity: only drafter weights evolve; target verification guarantees 0% semantic drift.
2. Leakage-free split at ingest: deterministic `sha256(session_id) % 100 < heldout_pct` locks
   15% of sessions permanently into `recent_heldout` (excluded in SQL from training).
3. Anti-forgetting Replay Buffer: domain-balanced, rejection-prioritized training mix.
4. Idle-window trigger + priority preemption via `IDLE_EVOLUTION` (priority 20) GPU lease.
5. Fail-closed paired replay double-exam (`2*SE` heldout gain + general guardrail + target identity + Rule-H).
6. Immutable version promotion + 24h canary watchdog with automatic rollback & failed-candidate lockout.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Any, Callable

from .gates import GateEngine
from .models import ModelRegistry
from .store import MirageStore, new_id

DEFAULT_POLICY: dict[str, Any] = {
    "enabled": False,
    "window_utc_hours": [2, 3, 4, 5],
    "any_hour_when_idle": False,
    "min_idle_minutes": 30.0,
    "min_new_train_tokens": 200_000,
    "drift_tau_drop_pct": 3.0,
    "max_board_c": 82.0,
    "heldout_pct": 15,
    "min_net_gain_pct": 2.0,
    "max_general_drop_pct": 1.0,
    "require_manual_approval": True,
    "soak_hours": 24.0,
    "watchdog_max_tau_drop_pct": 3.5,
    "watchdog_max_error_rate": 0.02,
    "watchdog_min_samples": 20,
    "max_domain_share": 0.50,
}


class EvolutionError(ValueError):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def deterministic_split(session_id: str, heldout_pct: int = 15) -> str:
    bucket = int(hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "recent_heldout" if bucket < max(1, min(50, int(heldout_pct))) else "train_pool"


def _decode_run(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["paired_eval"] = json.loads(out.pop("paired_eval_json"))
    return out


def _decode_watchdog(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["samples"] = json.loads(out.pop("samples_json"))
    return out


class EvolutionEngine:
    """Orchestrates leakage-free telemetry, idle triggers, paired gates, promotions, and watchdogs."""

    def __init__(
        self,
        store: MirageStore,
        models: ModelRegistry,
        gates: GateEngine,
        *,
        clock: Callable[[], float] = time.time,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.store = store
        self.models = models
        self.gates = gates
        self._clock = clock
        self._on_event = on_event

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        if self._on_event is not None:
            try:
                self._on_event(kind, payload)
            except Exception:
                pass

    def get_policy(self) -> dict[str, Any]:
        stored = self.store.get_meta("evolution_policy")
        policy = dict(DEFAULT_POLICY)
        if isinstance(stored, dict):
            policy.update(stored)
        return policy

    def update_policy(self, patch: dict[str, Any], *, actor: str = "operator") -> dict[str, Any]:
        cur = self.get_policy()
        for k, v in patch.items():
            if k not in DEFAULT_POLICY:
                raise EvolutionError(f"unknown evolution policy key: {k}")
            cur[k] = v
        if not (1 <= int(cur["heldout_pct"]) <= 50):
            raise EvolutionError("heldout_pct must be in [1, 50]")
        if float(cur["min_net_gain_pct"]) < 0.0 or float(cur["max_general_drop_pct"]) < 0.0:
            raise EvolutionError("gain and drop bars must be >= 0")
        if not (0.1 <= float(cur["max_domain_share"]) <= 1.0):
            raise EvolutionError("max_domain_share must be in [0.1, 1.0]")
        self.store.set_meta("evolution_policy", cur)
        self.store.audit(
            actor=actor,
            action="evolution_policy_update",
            resource_kind="evolution",
            resource_id="policy",
            outcome="ok",
            detail=patch,
            ts=self._clock(),
        )
        self._emit("evolution.policy", {"policy": cur})
        return cur

    def ingest_sample(
        self,
        *,
        session_id: str,
        model_family: str,
        domain_tag: str,
        prompt_tokens: int,
        generated_tokens: int,
        verify_steps: int,
        accepted_tokens: int,
        rejected_positions: int,
        decode_tok_s: float,
        metadata: dict[str, Any] | None = None,
        ts: float | None = None,
    ) -> dict[str, Any]:
        if not session_id or not model_family:
            raise EvolutionError("session_id and model_family are required")
        now = self._clock() if ts is None else ts
        policy = self.get_policy()
        existing = self.store.query_one("SELECT split FROM evo_samples WHERE session_id = ? LIMIT 1", (session_id,))
        split = existing["split"] if existing is not None else deterministic_split(session_id, int(policy["heldout_pct"]))
        with self.store.tx() as conn:
            cur = conn.execute(
                """INSERT INTO evo_samples(
                       session_id, ts, model_family, domain_tag, split,
                       prompt_tokens, generated_tokens, verify_steps, accepted_tokens,
                       rejected_positions, decode_tok_s, metadata_json
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    session_id, now, model_family, domain_tag or "general", split,
                    max(0, int(prompt_tokens)), max(0, int(generated_tokens)),
                    max(0, int(verify_steps)), max(0, int(accepted_tokens)),
                    max(0, int(rejected_positions)), float(decode_tok_s),
                    json.dumps(metadata or {}, sort_keys=True),
                ),
            )
            sid = int(cur.lastrowid)
        return {"id": sid, "session_id": session_id, "split": split, "model_family": model_family, "domain_tag": domain_tag}

    def telemetry_summary(self, model_family: str, *, since_ts: float = 0.0) -> dict[str, Any]:
        rows = self.store.query_all(
            "SELECT split, domain_tag, generated_tokens, verify_steps, accepted_tokens, decode_tok_s "
            "FROM evo_samples WHERE model_family = ? AND ts >= ?",
            (model_family, since_ts),
        )
        by_split: dict[str, dict[str, Any]] = {}
        by_domain: dict[str, dict[str, Any]] = {}
        tot_steps = tot_acc = 0
        toks: list[float] = []
        for r in rows:
            for bucket, key in ((by_split, r["split"]), (by_domain, r["domain_tag"])):
                e = bucket.setdefault(key, {"samples": 0, "generated_tokens": 0, "verify_steps": 0, "accepted_tokens": 0})
                e["samples"] += 1
                e["generated_tokens"] += int(r["generated_tokens"])
                e["verify_steps"] += int(r["verify_steps"])
                e["accepted_tokens"] += int(r["accepted_tokens"])
            tot_steps += int(r["verify_steps"])
            tot_acc += int(r["accepted_tokens"])
            if r["decode_tok_s"] > 0:
                toks.append(float(r["decode_tok_s"]))
        for b in (by_split, by_domain):
            for v in b.values():
                v["tau"] = round(v["accepted_tokens"] / v["verify_steps"], 4) if v["verify_steps"] > 0 else 0.0
        return {
            "model_family": model_family,
            "total_samples": len(rows),
            "train_tokens": by_split.get("train_pool", {}).get("generated_tokens", 0),
            "heldout_tokens": by_split.get("recent_heldout", {}).get("generated_tokens", 0),
            "rolling_tau": round(tot_acc / tot_steps, 4) if tot_steps > 0 else 0.0,
            "mean_decode_tok_s": round(sum(toks) / len(toks), 2) if toks else 0.0,
            "by_split": by_split,
            "by_domain": by_domain,
        }

    def select_training_mix(self, model_family: str, *, max_samples: int = 1000) -> dict[str, Any]:
        """Select a domain-balanced, Draft-OPD rejection-prioritized training set (strictly `train_pool`)."""
        policy = self.get_policy()
        max_share = float(policy["max_domain_share"])
        rows = self.store.query_all(
            "SELECT id, session_id, ts, domain_tag, generated_tokens, rejected_positions, split "
            "FROM evo_samples WHERE model_family = ? AND split = 'train_pool' ORDER BY ts DESC LIMIT ?",
            (model_family, max_samples * 4),
        )
        if not rows:
            return {"selected_ids": [], "domain_counts": {}, "total_tokens": 0, "heldout_excluded": True}

        by_dom: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_dom.setdefault(r["domain_tag"], []).append(r)

        cap_per_dom = max(1, int(math.ceil(max_samples * max_share))) if len(by_dom) >= 2 else max_samples
        for d in by_dom:
            by_dom[d].sort(key=lambda x: (x["rejected_positions"] > 0, x["ts"]), reverse=True)

        selected: list[dict[str, Any]] = []
        dom_counts: dict[str, int] = {}
        idx = {d: 0 for d in by_dom}
        doms = sorted(by_dom.keys())
        while len(selected) < max_samples:
            progressed = False
            for d in doms:
                if len(selected) >= max_samples:
                    break
                if dom_counts.get(d, 0) >= cap_per_dom:
                    continue
                i = idx[d]
                if i < len(by_dom[d]):
                    selected.append(by_dom[d][i])
                    idx[d] = i + 1
                    dom_counts[d] = dom_counts.get(d, 0) + 1
                    progressed = True
            if not progressed:
                break

        return {
            "selected_ids": [r["id"] for r in selected],
            "domain_counts": dom_counts,
            "total_tokens": sum(int(r["generated_tokens"]) for r in selected),
            "heldout_excluded": all(r["split"] == "train_pool" for r in selected),
        }

    def evaluate_trigger(
        self,
        *,
        model_family: str,
        idle_minutes: float,
        in_flight: int,
        max_board_c: float,
        baseline_tau: float,
        has_higher_lease: bool = False,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        policy = self.get_policy()
        now = self._clock() if now_ts is None else now_ts
        if not policy["enabled"]:
            return {"should_trigger": False, "reason": "evolution policy disabled"}
        if in_flight > 0:
            return {"should_trigger": False, "reason": f"serving busy (in_flight={in_flight})"}
        if has_higher_lease:
            return {"should_trigger": False, "reason": "higher-priority cluster lease active"}
        if idle_minutes < float(policy["min_idle_minutes"]):
            return {"should_trigger": False, "reason": f"idle {idle_minutes:.1f}m < min_idle_minutes {policy['min_idle_minutes']}"}
        if max_board_c > float(policy["max_board_c"]):
            return {"should_trigger": False, "reason": f"max board temp {max_board_c:.1f}C > cap {policy['max_board_c']}C"}
        if not policy["any_hour_when_idle"]:
            utc_hour = time.gmtime(now).tm_hour
            allowed = [int(h) for h in policy["window_utc_hours"]]
            if utc_hour not in allowed:
                return {"should_trigger": False, "reason": f"UTC hour {utc_hour} outside allowed window {allowed}"}

        active_wd = self.store.query_one(
            "SELECT watchdog_id FROM watchdogs WHERE model_family = ? AND state = 'soaking' LIMIT 1",
            (model_family,),
        )
        if active_wd is not None:
            return {"should_trigger": False, "reason": f"watchdog {active_wd['watchdog_id']} still soaking"}
        active_run = self.store.query_one(
            "SELECT run_id, state FROM evo_runs WHERE model_family = ? "
            "AND state IN ('triggered', 'extracting', 'training', 'gating', 'awaiting_approval') LIMIT 1",
            (model_family,),
        )
        if active_run is not None:
            return {"should_trigger": False, "reason": f"run {active_run['run_id']} already {active_run['state']}"}

        last_done = self.store.query_one(
            "SELECT finished_ts FROM evo_runs WHERE model_family = ? AND state IN ('promoted', 'rejected', 'rolled_back') "
            "ORDER BY finished_ts DESC LIMIT 1",
            (model_family,),
        )
        since_ts = float(last_done["finished_ts"]) if last_done and last_done["finished_ts"] else 0.0
        summary = self.telemetry_summary(model_family, since_ts=since_ts)
        train_tokens = summary["train_tokens"]
        tau_drop_pct = (
            100.0 * (baseline_tau - summary["rolling_tau"]) / baseline_tau
            if baseline_tau > 0 and summary["rolling_tau"] > 0
            else 0.0
        )

        if train_tokens >= int(policy["min_new_train_tokens"]):
            return {"should_trigger": True, "reason": f"token quota met ({train_tokens} >= {policy['min_new_train_tokens']})", "summary": summary}
        if tau_drop_pct >= float(policy["drift_tau_drop_pct"]) and train_tokens >= int(policy["min_new_train_tokens"]) // 4:
            return {"should_trigger": True, "reason": f"tau drift detected (-{tau_drop_pct:.2f}% >= {policy['drift_tau_drop_pct']}%)", "summary": summary}
        return {
            "should_trigger": False,
            "reason": f"insufficient new tokens ({train_tokens} < {policy['min_new_train_tokens']}) and tau drift {tau_drop_pct:.2f}%",
            "summary": summary,
        }

    def create_run(
        self,
        *,
        model_family: str,
        recipe_id: str,
        baseline_drafter_id: str,
        trigger_reason: str,
        train_tokens: int = 0,
        job_id: str | None = None,
        actor: str = "evolution",
    ) -> dict[str, Any]:
        run_id = new_id("evo")
        now = self._clock()
        with self.store.tx() as conn:
            conn.execute(
                """INSERT INTO evo_runs(
                       run_id, model_family, recipe_id, baseline_drafter_id, candidate_drafter_id,
                       state, trigger_reason, train_tokens, heldout_anchors, paired_eval_json,
                       gate_id, job_id, approved_by, created_ts, updated_ts, finished_ts
                   ) VALUES (?, ?, ?, ?, NULL, 'triggered', ?, ?, 0, '{}', NULL, ?, NULL, ?, ?, NULL)""",
                (run_id, model_family, recipe_id, baseline_drafter_id, trigger_reason, int(train_tokens), job_id, now, now),
            )
        run = self.get_run(run_id)
        assert run is not None
        self.store.audit(
            actor=actor,
            action="evo_run_create",
            resource_kind="evolution",
            resource_id=run_id,
            outcome="triggered",
            detail={"model_family": model_family, "trigger_reason": trigger_reason},
            ts=now,
        )
        self._emit("evolution.run", {"run": run})
        return run

    def evaluate_paired_replay(
        self,
        run_id: str,
        *,
        candidate_drafter_id: str,
        candidate_sha: str,
        baseline_sha: str,
        target_bit_identical: bool,
        rank_identical: bool,
        drafter_reserve_bytes: int,
        pinned_reserve_bytes: int,
        heldout_net_gain_pct: float,
        heldout_se_pct: float,
        heldout_anchors: int,
        general_slice_deltas_pct: dict[str, float],
        evidence_path: str | None = None,
        actor: str = "evolution",
    ) -> dict[str, Any]:
        run = self.get_run(run_id)
        if run is None:
            raise EvolutionError(f"evolution run not found: {run_id}", status_code=404)
        cand = self.models.get_artifact(candidate_drafter_id)
        if cand is not None and cand["acceptance_status"] == "invalidated":
            raise EvolutionError(f"candidate drafter {candidate_drafter_id} is invalidated/locked out", status_code=409)

        policy = self.get_policy()
        min_gain = float(policy["min_net_gain_pct"])
        max_drop = float(policy["max_general_drop_pct"])

        lower_bound = float(heldout_net_gain_pct) - 2.0 * float(heldout_se_pct)
        worst_slice = min(general_slice_deltas_pct.items(), key=lambda kv: kv[1]) if general_slice_deltas_pct else ("none", 0.0)
        reserve_ok = int(drafter_reserve_bytes) <= int(pinned_reserve_bytes)
        gain_ok = float(heldout_net_gain_pct) >= min_gain and lower_bound > 0.0
        general_ok = bool(general_slice_deltas_pct) and all(v >= -max_drop for v in general_slice_deltas_pct.values())
        correctness_ok = bool(target_bit_identical) and bool(rank_identical)

        sub_gates = {
            "target_bit_identity": {"status": "PASS" if target_bit_identical else "FAIL"},
            "rank_identity": {"status": "PASS" if rank_identical else "FAIL"},
            "rule_h_reserve": {"status": "PASS" if reserve_ok else "FAIL", "bytes": drafter_reserve_bytes, "pinned_bytes": pinned_reserve_bytes},
            "recent_heldout_gain": {
                "status": "PASS" if gain_ok else "FAIL",
                "gain_pct": round(heldout_net_gain_pct, 3),
                "se_pct": round(heldout_se_pct, 3),
                "lower_2se_pct": round(lower_bound, 3),
                "bar_min_gain_pct": min_gain,
                "anchors": int(heldout_anchors),
            },
            "general_guardrail": {
                "status": "PASS" if general_ok else "FAIL",
                "slices_pct": general_slice_deltas_pct,
                "worst_slice": worst_slice[0],
                "worst_delta_pct": round(worst_slice[1], 3),
                "bar_max_drop_pct": max_drop,
            },
        }
        all_pass = correctness_ok and reserve_ok and gain_ok and general_ok
        verdict = "KEEP" if all_pass else ("FAILED" if not (correctness_ok and reserve_ok) else "NOTHING")

        gate = self.gates.record_verdict(
            recipe_id=run["recipe_id"],
            gate_suite="drafter_paired_replay",
            candidate_sha=candidate_sha,
            baseline_sha=baseline_sha,
            verdict=verdict,
            sub_gates=sub_gates,
            metrics={
                "heldout_net_gain_pct": round(heldout_net_gain_pct, 3),
                "heldout_se_pct": round(heldout_se_pct, 3),
                "worst_general_delta_pct": round(worst_slice[1], 3),
            },
            clock_valid=True,
            twin_verified=True,
            evidence_path=evidence_path,
            job_id=run.get("job_id"),
            actor=actor,
        )

        now = self._clock()
        next_state = "awaiting_approval" if all_pass else "rejected"
        with self.store.tx() as conn:
            conn.execute(
                """UPDATE evo_runs
                   SET candidate_drafter_id=?, state=?, heldout_anchors=?, paired_eval_json=?,
                       gate_id=?, updated_ts=?, finished_ts=?
                   WHERE run_id=?""",
                (
                    candidate_drafter_id, next_state, int(heldout_anchors),
                    json.dumps(sub_gates, sort_keys=True), gate["gate_id"],
                    now, None if all_pass else now, run_id,
                ),
            )
        updated = self.get_run(run_id)
        assert updated is not None
        self._emit("evolution.gated", {"run": updated, "gate": gate})
        return updated

    def promote_run(
        self,
        run_id: str,
        *,
        baseline_tau: float,
        baseline_tok_s: float,
        actor: str = "operator",
        auto_policy: bool = False,
    ) -> dict[str, Any]:
        run = self.get_run(run_id)
        if run is None:
            raise EvolutionError(f"evolution run not found: {run_id}", status_code=404)
        if run["state"] != "awaiting_approval":
            raise EvolutionError(f"evolution run {run_id} is {run['state']}, not awaiting_approval", status_code=409)
        if not run.get("gate_id") or not run.get("candidate_drafter_id"):
            raise EvolutionError(f"evolution run {run_id} missing gate_id or candidate_drafter_id", status_code=409)

        cand = self.models.get_artifact(run["candidate_drafter_id"])
        if cand is None or cand["acceptance_status"] == "invalidated":
            raise EvolutionError(f"candidate drafter {run['candidate_drafter_id']} is missing or invalidated", status_code=409)

        policy = self.get_policy()
        if auto_policy and policy["require_manual_approval"]:
            raise EvolutionError("manual approval is required by evolution policy", status_code=403)

        approver = actor if not auto_policy else "policy:auto_canary"
        self.gates.approve(run["gate_id"], actor=approver, note=f"evo run {run_id}")
        ok, why = self.gates.check_promotable(run["gate_id"], require_approval=True)
        if not ok:
            raise EvolutionError(f"gate not promotable: {why}", status_code=409)

        self.models.update_recipe_component(
            run["recipe_id"],
            drafter_artifact_id=run["candidate_drafter_id"],
            actor=approver,
        )

        now = self._clock()
        soak_hours = float(policy["soak_hours"])
        wd_id = new_id("wd")
        with self.store.tx() as conn:
            conn.execute(
                "UPDATE evo_runs SET state='promoted', approved_by=?, updated_ts=?, finished_ts=? WHERE run_id=?",
                (approver, now, now, run_id),
            )
            conn.execute(
                """INSERT INTO watchdogs(
                       watchdog_id, evo_run_id, model_family, recipe_id,
                       active_drafter_id, rollback_drafter_id, baseline_tau, baseline_tok_s,
                       max_tau_drop_pct, max_error_rate, soak_hours, state, samples_json,
                       started_ts, ends_ts, finished_ts, reason
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'soaking', '[]', ?, ?, NULL, NULL)""",
                (
                    wd_id, run_id, run["model_family"], run["recipe_id"],
                    run["candidate_drafter_id"], run["baseline_drafter_id"],
                    float(baseline_tau), float(baseline_tok_s),
                    float(policy["watchdog_max_tau_drop_pct"]),
                    float(policy["watchdog_max_error_rate"]),
                    soak_hours, now, now + soak_hours * 3600.0,
                ),
            )
        self.store.audit(
            actor=approver,
            action="evo_promote",
            resource_kind="evolution",
            resource_id=run_id,
            outcome="promoted",
            detail={"watchdog_id": wd_id, "drafter": run["candidate_drafter_id"], "rollback_to": run["baseline_drafter_id"]},
            ts=now,
        )
        wd = self.get_watchdog(wd_id)
        updated_run = self.get_run(run_id)
        self._emit("evolution.promoted", {"run": updated_run, "watchdog": wd})
        return {"run": updated_run, "watchdog": wd}

    def observe_watchdog(
        self,
        watchdog_id: str,
        *,
        tau: float,
        decode_tok_s: float,
        error_rate: float = 0.0,
        restarts: int = 0,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        wd = self.get_watchdog(watchdog_id)
        if wd is None:
            raise EvolutionError(f"watchdog not found: {watchdog_id}", status_code=404)
        if wd["state"] != "soaking":
            return wd

        now = self._clock() if now_ts is None else now_ts
        samples = list(wd["samples"])
        samples.append({"ts": now, "tau": float(tau), "decode_tok_s": float(decode_tok_s), "error_rate": float(error_rate), "restarts": int(restarts)})
        samples = samples[-500:]

        policy = self.get_policy()
        min_samples = int(policy["watchdog_min_samples"])
        rollback_reason: str | None = None

        if restarts > 0:
            rollback_reason = f"serving container restart detected ({restarts})"
        elif error_rate > wd["max_error_rate"]:
            rollback_reason = f"error_rate {error_rate:.4f} > max {wd['max_error_rate']:.4f}"
        elif len(samples) >= min_samples and wd["baseline_tau"] > 0:
            mean_tau = sum(s["tau"] for s in samples) / len(samples)
            drop_pct = 100.0 * (wd["baseline_tau"] - mean_tau) / wd["baseline_tau"]
            if drop_pct > wd["max_tau_drop_pct"]:
                rollback_reason = f"rolling tau dropped -{drop_pct:.2f}% (mean {mean_tau:.3f} vs base {wd['baseline_tau']:.3f})"

        if rollback_reason is not None:
            return self.rollback_watchdog(watchdog_id, reason=rollback_reason, actor="watchdog", now_ts=now)

        if now >= wd["ends_ts"]:
            with self.store.tx() as conn:
                conn.execute(
                    "UPDATE watchdogs SET state='passed', samples_json=?, finished_ts=?, reason='soak complete' WHERE watchdog_id=?",
                    (json.dumps(samples), now, watchdog_id),
                )
            passed = self.get_watchdog(watchdog_id)
            assert passed is not None
            self.store.audit(
                actor="watchdog",
                action="watchdog_passed",
                resource_kind="watchdog",
                resource_id=watchdog_id,
                outcome="passed",
                detail={"samples": len(samples)},
                ts=now,
            )
            self._emit("evolution.watchdog_passed", {"watchdog": passed})
            return passed

        with self.store.tx() as conn:
            conn.execute("UPDATE watchdogs SET samples_json=? WHERE watchdog_id=?", (json.dumps(samples), watchdog_id))
        updated = self.get_watchdog(watchdog_id)
        assert updated is not None
        return updated

    def rollback_watchdog(
        self,
        watchdog_id: str,
        *,
        reason: str,
        actor: str = "operator",
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        wd = self.get_watchdog(watchdog_id)
        if wd is None:
            raise EvolutionError(f"watchdog not found: {watchdog_id}", status_code=404)
        now = self._clock() if now_ts is None else now_ts

        # Revert Recipe drafter pointer & lock out failed candidate artifact to prevent retry storms
        self.models.update_recipe_component(wd["recipe_id"], drafter_artifact_id=wd["rollback_drafter_id"], actor=actor)
        if wd["active_drafter_id"] != wd["rollback_drafter_id"]:
            try:
                self.models.invalidate_artifact(wd["active_drafter_id"], reason=f"watchdog rollback: {reason}", actor=actor)
            except Exception:
                pass

        with self.store.tx() as conn:
            conn.execute(
                "UPDATE watchdogs SET state='rolled_back', finished_ts=?, reason=? WHERE watchdog_id=?",
                (now, reason, watchdog_id),
            )
            if wd.get("evo_run_id"):
                conn.execute(
                    "UPDATE evo_runs SET state='rolled_back', updated_ts=?, finished_ts=? WHERE run_id=?",
                    (now, now, wd["evo_run_id"]),
                )
        self.store.audit(
            actor=actor,
            action="watchdog_rollback",
            resource_kind="watchdog",
            resource_id=watchdog_id,
            outcome="rolled_back",
            detail={"reverted_to": wd["rollback_drafter_id"], "locked_out": wd["active_drafter_id"], "reason": reason},
            ts=now,
        )
        rolled = self.get_watchdog(watchdog_id)
        assert rolled is not None
        self._emit("evolution.rolled_back", {"watchdog": rolled, "reason": reason})
        return rolled

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self.store.query_one("SELECT * FROM evo_runs WHERE run_id = ?", (run_id,))
        return _decode_run(row) if row is not None else None

    def list_runs(self, *, model_family: str | None = None, limit: int = 30) -> list[dict[str, Any]]:
        if model_family:
            rows = self.store.query_all(
                "SELECT * FROM evo_runs WHERE model_family = ? ORDER BY created_ts DESC LIMIT ?",
                (model_family, max(1, min(limit, 200))),
            )
        else:
            rows = self.store.query_all("SELECT * FROM evo_runs ORDER BY created_ts DESC LIMIT ?", (max(1, min(limit, 200)),))
        return [_decode_run(r) for r in rows]

    def get_watchdog(self, watchdog_id: str) -> dict[str, Any] | None:
        row = self.store.query_one("SELECT * FROM watchdogs WHERE watchdog_id = ?", (watchdog_id,))
        return _decode_watchdog(row) if row is not None else None

    def list_watchdogs(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.store.query_all("SELECT * FROM watchdogs ORDER BY started_ts DESC LIMIT ?", (max(1, min(limit, 100)),))
        return [_decode_watchdog(r) for r in rows]
