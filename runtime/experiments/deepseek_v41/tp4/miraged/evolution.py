"""Multi-Tenant Token-Isolated Self-Evolving Speculative Drafter OS (`miraged.evolution`).

Supports both:
- **Tenant-isolated LoRA Drafter Adapters** (`tenant_id = "zhangsan"`, `adapter_scope = "tenant_adapter"`,
  8-25 MB/rank, zero-restart `<1 ms` pointer swap & isolated rollback, physically barred from cross-tenant data)
- **Shared Global Base Drafter** (`tenant_id = "shared"`, `adapter_scope = "recipe_drafter"`,
  full DSpark / DFlash2 drafter promotion + automated rollback switch)

Hard mathematical & operational safety invariants:
1. Target bit-identity == 100% (only drafter / drafter LoRA evolves; target model frozen).
2. Physical tenant isolation: every SQL query for samples, Replay Buffer, heldout eval, runs,
   and watchdogs strictly filters `WHERE tenant_id = ?`; `learning_mode == "off"` drops samples before DB write.
3. Leakage-free split at ingest: deterministic `sha256(f"{tenant_id}:{session_id}") % 100 < heldout_pct`
   permanently locks 15% of each tenant's sessions into `recent_heldout`.
4. Anti-forgetting Replay Buffer: domain-balanced, Draft-OPD rejection-prioritized training mix.
5. Idle trigger + priority preemption (`IDLE_EVOLUTION=20`) + checkpoint resume across preemptions.
6. Fail-closed paired replay double-exam (`2*SE` heldout gain + general guardrail + target identity + Rule-H).
7. Immutable version promotion + 24h canary watchdog with automatic rollback & failed-candidate lockout.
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
from .tenants import TenantManager

DEFAULT_POLICY: dict[str, Any] = {
    "enabled": False,
    "window_utc_hours": [2, 3, 4, 5],
    "any_hour_when_idle": False,
    "min_idle_minutes": 30.0,
    "min_new_train_tokens": 200_000,
    "tenant_lora_min_train_tokens": 60_000,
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
    "multi_lora_enabled": False,
}


class EvolutionError(ValueError):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def deterministic_split(session_id: str, heldout_pct: int = 15, *, tenant_id: str = "shared") -> str:
    key = session_id if tenant_id == "shared" else f"{tenant_id}:{session_id}"
    bucket = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "recent_heldout" if bucket < max(1, min(50, int(heldout_pct))) else "train_pool"


def _decode_run(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["paired_eval"] = json.loads(out.pop("paired_eval_json"))
    out["resume_state"] = json.loads(out.pop("resume_state_json"))
    return out


def _decode_watchdog(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["samples"] = json.loads(out.pop("samples_json"))
    return out


class EvolutionEngine:
    """Tenant-aware self-evolving drafter coordinator."""

    def __init__(
        self,
        store: MirageStore,
        models: ModelRegistry,
        gates: GateEngine,
        tenants: TenantManager | None = None,
        *,
        clock: Callable[[], float] = time.time,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        on_recipe_rollback: Callable[[dict[str, Any]], None] | None = None,
        on_tenant_adapter_sync: Callable[[str, str, str | None], dict[str, Any] | None] | None = None,
    ) -> None:
        self.store = store
        self.models = models
        self.gates = gates
        self.tenants = tenants
        self._clock = clock
        self._on_event = on_event
        self._on_recipe_rollback = on_recipe_rollback
        self._on_tenant_adapter_sync = on_tenant_adapter_sync

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        if self._on_event is not None:
            try:
                self._on_event(kind, payload)
            except Exception:
                pass

    def get_policy(self, *, tenant_id: str | None = None) -> dict[str, Any]:
        stored = self.store.get_meta("evolution_policy")
        policy = dict(DEFAULT_POLICY)
        if isinstance(stored, dict):
            policy.update(stored)
        if tenant_id and tenant_id != "shared" and self.tenants is not None:
            globally_enabled = policy["enabled"] is True
            t = self.tenants.get(tenant_id)
            if t and isinstance(t.get("policy_overrides"), dict):
                for k, v in t["policy_overrides"].items():
                    if k in DEFAULT_POLICY:
                        policy[k] = v
            policy["enabled"] = globally_enabled and policy["enabled"] is True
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

    def _resolve_effective_tenant(self, tenant_id: str | None, bearer_token: str | None) -> tuple[str | None, str]:
        """Resolve `(effective_tenant_id, reason)`. Returns `(None, reason)` if sample must be dropped."""
        t = None
        if bearer_token and self.tenants is not None:
            t = self.tenants.resolve_token(bearer_token)
            if t is None:
                return "shared", "unmapped_token_shared"
        elif tenant_id and tenant_id != "shared" and self.tenants is not None:
            t = self.tenants.get(tenant_id)
            if t is None:
                raise EvolutionError(f"unknown tenant: {tenant_id}", status_code=404)
        if t is not None:
            if t["status"] != "active" or t["learning_mode"] == "off":
                return None, "tenant_learning_off"
            if t["learning_mode"] == "shared":
                return "shared", "tenant_shared_opt_in"
            return t["tenant_id"], "tenant_isolated"
        return (tenant_id or "shared"), "default_shared"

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
        tenant_id: str = "shared",
        bearer_token: str | None = None,
        metadata: dict[str, Any] | None = None,
        ts: float | None = None,
    ) -> dict[str, Any]:
        if not session_id or not model_family:
            raise EvolutionError("session_id and model_family are required")
        eff_tenant, route_reason = self._resolve_effective_tenant(tenant_id, bearer_token)
        if eff_tenant is None:
            return {"dropped": True, "reason": route_reason, "session_id": session_id}

        now = self._clock() if ts is None else ts
        policy = self.get_policy(tenant_id=eff_tenant)
        # The telemetry API cannot certify training input. Only the vault can
        # do that after the corresponding redacted trace was persisted.
        metadata = dict(metadata or {})
        metadata.pop("training_key", None)
        existing = self.store.query_one(
            "SELECT split FROM evo_samples WHERE tenant_id = ? AND session_id = ? LIMIT 1",
            (eff_tenant, session_id),
        )
        split = (
            existing["split"]
            if existing is not None
            else deterministic_split(session_id, int(policy["heldout_pct"]), tenant_id=eff_tenant)
        )
        with self.store.tx() as conn:
            cur = conn.execute(
                """INSERT INTO evo_samples(
                       tenant_id, session_id, ts, model_family, domain_tag, split,
                       prompt_tokens, generated_tokens, verify_steps, accepted_tokens,
                       rejected_positions, decode_tok_s, metadata_json
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    eff_tenant, session_id, now, model_family, domain_tag or "general", split,
                    max(0, int(prompt_tokens)), max(0, int(generated_tokens)),
                    max(0, int(verify_steps)), max(0, int(accepted_tokens)),
                    max(0, int(rejected_positions)), float(decode_tok_s),
                    json.dumps(metadata, sort_keys=True),
                ),
            )
            sid = int(cur.lastrowid)
        return {
            "id": sid,
            "dropped": False,
            "tenant_id": eff_tenant,
            "session_id": session_id,
            "split": split,
            "model_family": model_family,
            "domain_tag": domain_tag,
        }

    @staticmethod
    def training_key(entry: dict[str, Any]) -> str | None:
        trace = entry.get("trace")
        if not isinstance(trace, dict):
            return None
        pair = [trace.get("prompt_preview"), trace.get("response_text")]
        if not all(isinstance(value, str) and value.strip() for value in pair):
            return None
        return hashlib.sha256(json.dumps(pair, ensure_ascii=False).encode()).hexdigest()

    def index_trace(self, entry: dict[str, Any]) -> bool:
        """Admit one distinct prompt/answer pair per session, serialized with other writers."""
        key = self.training_key(entry)
        if not key:
            return False
        with self.store.tx() as conn:
            changed = conn.execute(
                """UPDATE evo_samples AS s SET metadata_json=json_set(metadata_json, '$.training_key', ?)
                   WHERE id=? AND tenant_id=? AND model_family=? AND session_id=? AND split=?
                   AND generated_tokens>0 AND json_extract(metadata_json, '$.has_trace')=1
                   AND json_extract(metadata_json, '$.training_key') IS NULL
                   AND NOT EXISTS (
                       SELECT 1 FROM evo_samples AS p WHERE p.tenant_id=s.tenant_id
                       AND p.session_id=s.session_id AND p.model_family=s.model_family
                       AND json_extract(p.metadata_json, '$.training_key')=?
                   )""",
                (key, entry["sample_id"], entry["tenant_id"], entry["model_family"], entry["session_id"],
                 entry["split"], key),
            )
            return changed.rowcount == 1

    def telemetry_summary(
        self,
        model_family: str,
        *,
        tenant_id: str = "shared",
        since_ts: float = 0.0,
    ) -> dict[str, Any]:
        rows = self.store.query_all(
            "SELECT split, domain_tag, COUNT(*) AS samples, SUM(generated_tokens) AS generated_tokens, "
            "SUM(verify_steps) AS verify_steps, SUM(accepted_tokens) AS accepted_tokens, "
            "SUM(CASE WHEN decode_tok_s>0 THEN decode_tok_s ELSE 0 END) AS speed_sum, "
            "SUM(decode_tok_s>0) AS speed_count, json_extract(metadata_json, '$.training_key') IS NOT NULL AS eligible "
            "FROM evo_samples WHERE tenant_id = ? AND model_family = ? AND ts >= ? "
            "GROUP BY split, domain_tag, eligible",
            (tenant_id, model_family, since_ts),
        )
        by_split: dict[str, dict[str, Any]] = {}
        by_domain: dict[str, dict[str, Any]] = {}
        tot_steps = tot_acc = total = speed_count = eligible_samples = 0
        speed_sum = 0.0
        for r in rows:
            total += r["samples"]
            tot_steps += r["verify_steps"]
            tot_acc += r["accepted_tokens"]
            speed_sum += r["speed_sum"]
            speed_count += r["speed_count"]
            if not r["eligible"]:
                continue
            eligible_samples += r["samples"]
            for bucket, key in ((by_split, r["split"]), (by_domain, r["domain_tag"])):
                e = bucket.setdefault(key, {"samples": 0, "generated_tokens": 0, "verify_steps": 0, "accepted_tokens": 0})
                e["samples"] += r["samples"]
                e["generated_tokens"] += int(r["generated_tokens"])
                e["verify_steps"] += int(r["verify_steps"])
                e["accepted_tokens"] += int(r["accepted_tokens"])
        for b in (by_split, by_domain):
            for v in b.values():
                v["tau"] = round(v["accepted_tokens"] / v["verify_steps"], 4) if v["verify_steps"] > 0 else 0.0
        return {
            "tenant_id": tenant_id,
            "model_family": model_family,
            "total_samples": total,
            "eligible_samples": eligible_samples,
            "train_tokens": by_split.get("train_pool", {}).get("generated_tokens", 0),
            "heldout_tokens": by_split.get("recent_heldout", {}).get("generated_tokens", 0),
            "rolling_tau": round(tot_acc / tot_steps, 4) if tot_steps > 0 else 0.0,
            "mean_decode_tok_s": round(speed_sum / speed_count, 2) if speed_count else 0.0,
            "by_split": by_split,
            "by_domain": by_domain,
        }

    def select_training_mix(
        self,
        model_family: str,
        *,
        tenant_id: str = "shared",
        max_samples: int = 1000,
    ) -> dict[str, Any]:
        """Select a tenant-isolated, domain-balanced, rejection-prioritized training set (strictly `train_pool`)."""
        policy = self.get_policy(tenant_id=tenant_id)
        max_share = float(policy["max_domain_share"])
        rows = self.store.query_all(
            "SELECT id, tenant_id, session_id, ts, domain_tag, generated_tokens, rejected_positions, split "
            "FROM evo_samples WHERE tenant_id = ? AND model_family = ? AND split = 'train_pool' "
            "AND json_extract(metadata_json, '$.training_key') IS NOT NULL "
            "ORDER BY ts DESC, id DESC LIMIT ?",
            (tenant_id, model_family, max_samples * 4),
        )
        if not rows:
            return {
                "tenant_id": tenant_id,
                "selected_ids": [],
                "domain_counts": {},
                "total_tokens": 0,
                "heldout_excluded": True,
                "tenant_isolated": True,
            }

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
            "tenant_id": tenant_id,
            "selected_ids": [r["id"] for r in selected],
            "domain_counts": dom_counts,
            "total_tokens": sum(int(r["generated_tokens"]) for r in selected),
            "heldout_excluded": all(r["split"] == "train_pool" for r in selected),
            "tenant_isolated": all(r["tenant_id"] == tenant_id for r in selected),
        }

    def list_heldout_anchors(
        self,
        model_family: str,
        *,
        tenant_id: str = "shared",
        limit: int = 128,
    ) -> list[dict[str, Any]]:
        """Read tenant-isolated `recent_heldout` anchor metadata for paired replay evaluation."""
        rows = self.store.query_all(
            "SELECT id, tenant_id, session_id, domain_tag, prompt_tokens, generated_tokens, "
            "verify_steps, accepted_tokens, rejected_positions, decode_tok_s "
            "FROM evo_samples WHERE tenant_id = ? AND model_family = ? AND split = 'recent_heldout' "
            "AND json_extract(metadata_json, '$.training_key') IS NOT NULL "
            "ORDER BY ts DESC LIMIT ?",
            (tenant_id, model_family, max(1, min(limit, 500))),
        )
        return rows

    def evaluate_trigger(
        self,
        *,
        model_family: str,
        idle_minutes: float,
        in_flight: int,
        max_board_c: float,
        baseline_tau: float,
        tenant_id: str = "shared",
        has_higher_lease: bool = False,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        policy = self.get_policy(tenant_id=tenant_id)
        now = self._clock() if now_ts is None else now_ts
        if policy["enabled"] is not True:
            return {"should_trigger": False, "tenant_id": tenant_id, "reason": "evolution policy disabled"}
        if tenant_id != "shared" and self.tenants is not None:
            t = self.tenants.get(tenant_id)
            if t is None or t["status"] != "active" or t["learning_mode"] != "isolated":
                return {"should_trigger": False, "tenant_id": tenant_id, "reason": "tenant not eligible for isolated learning"}
        if in_flight > 0:
            return {"should_trigger": False, "tenant_id": tenant_id, "reason": f"serving busy (in_flight={in_flight})"}
        if has_higher_lease:
            return {"should_trigger": False, "tenant_id": tenant_id, "reason": "higher-priority cluster lease active"}
        if idle_minutes < float(policy["min_idle_minutes"]):
            return {"should_trigger": False, "tenant_id": tenant_id, "reason": f"idle {idle_minutes:.1f}m < min_idle_minutes {policy['min_idle_minutes']}"}
        if max_board_c > float(policy["max_board_c"]):
            return {"should_trigger": False, "tenant_id": tenant_id, "reason": f"max board temp {max_board_c:.1f}C > cap {policy['max_board_c']}C"}
        if not policy["any_hour_when_idle"]:
            utc_hour = time.gmtime(now).tm_hour
            allowed = [int(h) for h in policy["window_utc_hours"]]
            if utc_hour not in allowed:
                return {"should_trigger": False, "tenant_id": tenant_id, "reason": f"UTC hour {utc_hour} outside allowed window {allowed}"}

        active_wd = self.store.query_one(
            "SELECT watchdog_id FROM watchdogs WHERE tenant_id = ? AND model_family = ? AND state = 'soaking' LIMIT 1",
            (tenant_id, model_family),
        )
        if active_wd is not None:
            return {"should_trigger": False, "tenant_id": tenant_id, "reason": f"watchdog {active_wd['watchdog_id']} still soaking"}
        active_run = self.store.query_one(
            "SELECT run_id, state FROM evo_runs WHERE tenant_id = ? AND model_family = ? "
            "AND state IN ('triggered', 'extracting', 'training', 'gating', 'awaiting_approval') LIMIT 1",
            (tenant_id, model_family),
        )
        if active_run is not None:
            return {"should_trigger": False, "tenant_id": tenant_id, "reason": f"run {active_run['run_id']} already {active_run['state']}"}

        if not self.list_heldout_anchors(model_family, tenant_id=tenant_id, limit=1):
            return {"should_trigger": False, "tenant_id": tenant_id, "reason": "no eligible heldout anchors"}

        # Check if there is a preempted run waiting to resume first!
        preempted_run = self.store.query_one(
            "SELECT run_id FROM evo_runs WHERE tenant_id = ? AND model_family = ? AND state = 'preempted' "
            "ORDER BY updated_ts DESC LIMIT 1",
            (tenant_id, model_family),
        )
        if preempted_run is not None:
            return {
                "should_trigger": True,
                "tenant_id": tenant_id,
                "resume_run_id": preempted_run["run_id"],
                "reason": f"resuming preempted run {preempted_run['run_id']}",
                "summary": self.telemetry_summary(model_family, tenant_id=tenant_id),
            }

        last_done = self.store.query_one(
            "SELECT finished_ts FROM evo_runs WHERE tenant_id = ? AND model_family = ? "
            "AND state IN ('promoted', 'rejected', 'rolled_back') ORDER BY finished_ts DESC LIMIT 1",
            (tenant_id, model_family),
        )
        since_ts = float(last_done["finished_ts"]) if last_done and last_done["finished_ts"] else 0.0
        summary = self.telemetry_summary(model_family, tenant_id=tenant_id, since_ts=since_ts)
        train_tokens = summary["train_tokens"]
        min_tokens = int(
            policy["tenant_lora_min_train_tokens"] if tenant_id != "shared" else policy["min_new_train_tokens"]
        )
        train_tau = summary["by_split"].get("train_pool", {}).get("tau", 0.0)
        tau_drop_pct = (
            100.0 * (baseline_tau - train_tau) / baseline_tau
            if baseline_tau > 0 and train_tau > 0
            else 0.0
        )

        if train_tokens >= min_tokens:
            return {"should_trigger": True, "tenant_id": tenant_id, "reason": f"token quota met ({train_tokens} >= {min_tokens})", "summary": summary}
        if tau_drop_pct >= float(policy["drift_tau_drop_pct"]) and train_tokens >= max(1, min_tokens // 4):
            return {"should_trigger": True, "tenant_id": tenant_id, "reason": f"tau drift detected (-{tau_drop_pct:.2f}% >= {policy['drift_tau_drop_pct']}%)", "summary": summary}
        return {
            "should_trigger": False,
            "tenant_id": tenant_id,
            "reason": f"insufficient new tokens ({train_tokens} < {min_tokens}) and tau drift {tau_drop_pct:.2f}%",
            "summary": summary,
        }

    def create_run(
        self,
        *,
        model_family: str,
        recipe_id: str,
        baseline_drafter_id: str,
        trigger_reason: str,
        tenant_id: str = "shared",
        adapter_scope: str | None = None,
        train_tokens: int = 0,
        job_id: str | None = None,
        actor: str = "evolution",
    ) -> dict[str, Any]:
        run_id = new_id("evo")
        now = self._clock()
        scope = adapter_scope or ("tenant_adapter" if tenant_id != "shared" else "recipe_drafter")
        with self.store.tx() as conn:
            conn.execute(
                """INSERT INTO evo_runs(
                       run_id, tenant_id, adapter_scope, model_family, recipe_id, baseline_drafter_id,
                       candidate_drafter_id, state, trigger_reason, train_tokens, heldout_anchors,
                       paired_eval_json, resume_state_json, gate_id, job_id, approved_by,
                       created_ts, updated_ts, finished_ts
                   ) VALUES (?, ?, ?, ?, ?, ?, NULL, 'triggered', ?, ?, 0, '{}', '{}', NULL, ?, NULL, ?, ?, NULL)""",
                (run_id, tenant_id, scope, model_family, recipe_id, baseline_drafter_id, trigger_reason, int(train_tokens), job_id, now, now),
            )
        run = self.get_run(run_id)
        assert run is not None
        self.store.audit(
            actor=actor,
            action="evo_run_create",
            resource_kind="evolution",
            resource_id=run_id,
            outcome="triggered",
            detail={"tenant_id": tenant_id, "adapter_scope": scope, "model_family": model_family, "trigger_reason": trigger_reason},
            ts=now,
        )
        self._emit("evolution.run", {"run": run})
        return run

    def update_run_state(
        self,
        run_id: str,
        *,
        state: str,
        job_id: str | None = None,
        train_tokens: int | None = None,
        resume_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        run = self.get_run(run_id)
        if run is None:
            raise EvolutionError(f"evolution run not found: {run_id}", status_code=404)
        now = self._clock()
        new_resume = run["resume_state"] if resume_state is None else resume_state
        new_job = run["job_id"] if job_id is None else job_id
        new_toks = run["train_tokens"] if train_tokens is None else int(train_tokens)
        with self.store.tx() as conn:
            conn.execute(
                "UPDATE evo_runs SET state=?, job_id=?, train_tokens=?, resume_state_json=?, updated_ts=? WHERE run_id=?",
                (state, new_job, new_toks, json.dumps(new_resume, sort_keys=True), now, run_id),
            )
        updated = self.get_run(run_id)
        assert updated is not None
        self._emit("evolution.run", {"run": updated})
        return updated

    def evaluate_paired_replay(
        self,
        run_id: str,
        *,
        candidate_drafter_id: str,
        candidate_sha: str,
        baseline_sha: str,
        target_bit_identical: bool | None,
        rank_identical: bool | None,
        drafter_reserve_bytes: int,
        pinned_reserve_bytes: int,
        heldout_net_gain_pct: float,
        heldout_se_pct: float,
        heldout_anchors: int,
        general_slice_deltas_pct: dict[str, float],
        evidence_path: str | None = None,
        eval_mode: str = "direct",
        actor: str = "evolution",
    ) -> dict[str, Any]:
        run = self.get_run(run_id)
        if run is None:
            raise EvolutionError(f"evolution run not found: {run_id}", status_code=404)
        cand = self.models.get_artifact(candidate_drafter_id)
        if not cand or not candidate_sha or cand.get("sha256") != candidate_sha:
            raise EvolutionError("candidate artifact does not match the replay evidence", status_code=409)
        if cand["acceptance_status"] == "invalidated":
            raise EvolutionError(f"candidate drafter {candidate_drafter_id} is invalidated/locked out", status_code=409)
        if run["adapter_scope"] == "tenant_adapter":
            if cand.get("owner_tenant_id") and cand["owner_tenant_id"] != run["tenant_id"]:
                raise EvolutionError(
                    f"tenant isolation violation: artifact owned by {cand['owner_tenant_id']}, run belongs to {run['tenant_id']}",
                    status_code=403,
                )

        policy = self.get_policy(tenant_id=run["tenant_id"])
        min_gain = float(policy["min_net_gain_pct"])
        max_drop = float(policy["max_general_drop_pct"])

        if not all(math.isfinite(v) for v in (heldout_net_gain_pct, heldout_se_pct, *general_slice_deltas_pct.values())):
            raise EvolutionError("non-finite replay metrics")
        if heldout_se_pct < 0 or min(drafter_reserve_bytes, pinned_reserve_bytes) < 0:
            raise EvolutionError("negative standard error or reserve")
        lower_bound = float(heldout_net_gain_pct) - 2.0 * float(heldout_se_pct)
        worst_slice = min(general_slice_deltas_pct.items(), key=lambda kv: kv[1]) if general_slice_deltas_pct else ("none", 0.0)
        reserve_ok = int(drafter_reserve_bytes) <= int(pinned_reserve_bytes)
        gain_ok = float(heldout_net_gain_pct) >= min_gain and lower_bound > 0.0
        general_ok = bool(general_slice_deltas_pct) and all(v >= -max_drop for v in general_slice_deltas_pct.values())

        def identity(value: bool | None) -> str:
            if value is True:
                return "PASS"
            return "FAIL" if value is False else "INCONCLUSIVE"

        measured = (
            eval_mode not in ("offline_rehearsal", "override")
            and bool(baseline_sha) and heldout_anchors >= 2
            and type(target_bit_identical) is bool and type(rank_identical) is bool
        )
        correctness_ok = target_bit_identical is True and rank_identical is True

        sub_gates = {
            "eval_mode": str(eval_mode or "direct"),
            "target_bit_identity": {"status": identity(target_bit_identical)},
            "rank_identity": {"status": identity(rank_identical)},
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
        all_pass = measured and correctness_ok and reserve_ok and gain_ok and general_ok
        if target_bit_identical is False or rank_identical is False or not reserve_ok:
            verdict = "FAILED"
        elif not measured:
            verdict = "INCONCLUSIVE"
        else:
            verdict = "KEEP" if all_pass else "NOTHING"

        gate = self.gates.record_verdict(
            recipe_id=run["recipe_id"],
            tenant_id=run["tenant_id"],
            gate_suite="drafter_paired_replay",
            candidate_sha=candidate_sha,
            baseline_sha=baseline_sha,
            verdict=verdict,
            sub_gates=sub_gates,
            metrics={
                "eval_mode": str(eval_mode or "direct"),
                "tenant_id": run["tenant_id"],
                "adapter_scope": run["adapter_scope"],
                "heldout_net_gain_pct": round(heldout_net_gain_pct, 3),
                "heldout_se_pct": round(heldout_se_pct, 3),
                "worst_general_delta_pct": round(worst_slice[1], 3),
            },
            clock_valid=True,
            twin_verified=measured and correctness_ok,
            evidence_path=evidence_path,
            job_id=run.get("job_id"),
            actor=actor,
        )

        now = self._clock()
        promotable = all_pass and gate["verdict"] == "KEEP"
        next_state = "awaiting_approval" if promotable else "rejected"
        with self.store.tx() as conn:
            conn.execute(
                """UPDATE evo_runs
                   SET candidate_drafter_id=?, state=?, heldout_anchors=?, paired_eval_json=?,
                       gate_id=?, updated_ts=?, finished_ts=?
                   WHERE run_id=?""",
                (
                    candidate_drafter_id, next_state, int(heldout_anchors),
                    json.dumps(sub_gates, sort_keys=True), gate["gate_id"],
                    now, None if promotable else now, run_id,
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
        gate = self.gates.get(run["gate_id"])
        if (not gate or gate["candidate_sha"] != cand.get("sha256")
                or gate["recipe_id"] != run["recipe_id"] or gate["tenant_id"] != run["tenant_id"]):
            raise EvolutionError("candidate no longer matches the replay evidence", status_code=409)

        policy = self.get_policy(tenant_id=run["tenant_id"])
        if auto_policy and policy["require_manual_approval"]:
            raise EvolutionError("manual approval is required by evolution policy", status_code=403)

        approver = actor if not auto_policy else "policy:auto_canary"
        self.gates.approve(run["gate_id"], actor=approver, note=f"evo run {run_id}")
        ok, why = self.gates.check_promotable(run["gate_id"], require_approval=True)
        if not ok:
            raise EvolutionError(f"gate not promotable: {why}", status_code=409)

        rollback_pointer = run["baseline_drafter_id"]
        if run["adapter_scope"] == "tenant_adapter":
            if self.tenants is None:
                raise EvolutionError("TenantManager not configured", status_code=500)
            t = self.tenants.get(run["tenant_id"])
            if t is None:
                raise EvolutionError(f"tenant not found: {run['tenant_id']}", status_code=404)
            rollback_pointer = t["active_adapters"].get(run["model_family"]) or ""
            # Zero-restart atomic LoRA / M3DA pointer swap isolated to this tenant only!
            self.tenants.set_active_adapter(run["tenant_id"], run["model_family"], run["candidate_drafter_id"], actor=approver)
            if self._on_tenant_adapter_sync is not None:
                sync_res = self._on_tenant_adapter_sync(run["tenant_id"], run["model_family"], run["candidate_drafter_id"])
                if isinstance(sync_res, dict) and sync_res.get("required") and not sync_res.get("synced"):
                    # Fail-closed: revert DB pointer so DB and GPU runtime NEVER diverge!
                    self.tenants.set_active_adapter(run["tenant_id"], run["model_family"], rollback_pointer or None, actor=approver)
                    raise EvolutionError(
                        f"runtime adapter hot-swap failed: {sync_res.get('error') or sync_res.get('reason') or 'unknown'}",
                        status_code=502,
                    )
        else:
            self.models.update_recipe_component(run["recipe_id"], drafter_artifact_id=run["candidate_drafter_id"], actor=approver)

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
                       watchdog_id, evo_run_id, tenant_id, adapter_scope, model_family, recipe_id,
                       active_drafter_id, rollback_drafter_id, baseline_tau, baseline_tok_s,
                       max_tau_drop_pct, max_error_rate, soak_hours, state, samples_json,
                       started_ts, ends_ts, finished_ts, reason
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'soaking', '[]', ?, ?, NULL, NULL)""",
                (
                    wd_id, run_id, run["tenant_id"], run["adapter_scope"], run["model_family"], run["recipe_id"],
                    run["candidate_drafter_id"], rollback_pointer,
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
            detail={
                "tenant_id": run["tenant_id"],
                "adapter_scope": run["adapter_scope"],
                "watchdog_id": wd_id,
                "drafter": run["candidate_drafter_id"],
                "rollback_to": rollback_pointer or "base_drafter",
            },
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

        policy = self.get_policy(tenant_id=wd["tenant_id"])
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
                detail={"tenant_id": wd["tenant_id"], "samples": len(samples)},
                ts=now,
            )
            self._emit("evolution.watchdog_passed", {"watchdog": passed})
            return passed

        with self.store.tx() as conn:
            conn.execute("UPDATE watchdogs SET samples_json=? WHERE watchdog_id=?", (json.dumps(samples), watchdog_id))
        updated = self.get_watchdog(watchdog_id)
        assert updated is not None
        return updated

    def feed_live_metric(
        self,
        *,
        model_family: str,
        tau: float,
        decode_tok_s: float,
        tenant_id: str = "shared",
        recipe_id: str | None = None,
        error_rate: float = 0.0,
        restarts: int = 0,
    ) -> list[dict[str, Any]]:
        """Feed live serving metrics into soaking watchdogs matching `(model_family, tenant_id[, recipe_id])`."""
        if recipe_id:
            rows = self.store.query_all(
                "SELECT watchdog_id FROM watchdogs WHERE state = 'soaking' AND model_family = ? AND tenant_id = ? AND recipe_id = ?",
                (model_family, tenant_id, recipe_id),
            )
        else:
            rows = self.store.query_all(
                "SELECT watchdog_id FROM watchdogs WHERE state = 'soaking' AND model_family = ? AND tenant_id = ?",
                (model_family, tenant_id),
            )
        return [
            self.observe_watchdog(
                r["watchdog_id"], tau=tau, decode_tok_s=decode_tok_s, error_rate=error_rate, restarts=restarts
            )
            for r in rows
        ]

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

        runtime_sync: dict[str, Any] | None = None
        if wd["adapter_scope"] == "tenant_adapter" and self.tenants is not None:
            # Instant <1ms per-tenant LoRA / M3DA rollback; zero effect on other tenants!
            prev = wd["rollback_drafter_id"] or None
            self.tenants.set_active_adapter(wd["tenant_id"], wd["model_family"], prev, actor=actor)
            if self._on_tenant_adapter_sync is not None:
                try:
                    runtime_sync = self._on_tenant_adapter_sync(wd["tenant_id"], wd["model_family"], prev)
                except Exception as exc:
                    runtime_sync = {"synced": False, "error": str(exc)[:200]}
        else:
            self.models.update_recipe_component(wd["recipe_id"], drafter_artifact_id=wd["rollback_drafter_id"], actor=actor)

        if wd["active_drafter_id"] and wd["active_drafter_id"] != wd["rollback_drafter_id"]:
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
            detail={
                "tenant_id": wd["tenant_id"],
                "adapter_scope": wd["adapter_scope"],
                "reverted_to": wd["rollback_drafter_id"] or "base",
                "locked_out": wd["active_drafter_id"],
                "reason": reason,
                "runtime_sync": runtime_sync,
            },
            ts=now,
        )
        rolled = self.get_watchdog(watchdog_id)
        assert rolled is not None
        if wd["adapter_scope"] == "recipe_drafter" and self._on_recipe_rollback is not None:
            try:
                self._on_recipe_rollback(rolled)
            except Exception:
                pass
        self._emit("evolution.rolled_back", {"watchdog": rolled, "reason": reason})
        return rolled

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self.store.query_one("SELECT * FROM evo_runs WHERE run_id = ?", (run_id,))
        return _decode_run(row) if row is not None else None

    def list_runs(
        self,
        *,
        model_family: str | None = None,
        tenant_id: str | None = None,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if model_family:
            clauses.append("model_family = ?")
            params.append(model_family)
        if tenant_id:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(max(1, min(limit, 200)))
        rows = self.store.query_all(f"SELECT * FROM evo_runs{where} ORDER BY created_ts DESC LIMIT ?", tuple(params))
        return [_decode_run(r) for r in rows]

    def get_watchdog(self, watchdog_id: str) -> dict[str, Any] | None:
        row = self.store.query_one("SELECT * FROM watchdogs WHERE watchdog_id = ?", (watchdog_id,))
        return _decode_watchdog(row) if row is not None else None

    def list_watchdogs(self, *, tenant_id: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        if tenant_id:
            rows = self.store.query_all(
                "SELECT * FROM watchdogs WHERE tenant_id = ? ORDER BY started_ts DESC LIMIT ?",
                (tenant_id, max(1, min(limit, 100))),
            )
        else:
            rows = self.store.query_all("SELECT * FROM watchdogs ORDER BY started_ts DESC LIMIT ?", (max(1, min(limit, 100)),))
        return [_decode_watchdog(r) for r in rows]
