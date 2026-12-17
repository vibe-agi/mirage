"""Unified Fail-Closed Gate & Release Verification Engine (`miraged.gates`)."""
from __future__ import annotations

import json
import time
from typing import Any, Callable

from .leases import T_CEIL_MAX_MHZ, T_CEIL_MIN_MHZ
from .store import MirageStore, new_id

VALID_SUITES = frozenset({
    "deepseek_tp4",
    "glm_coolidle",
    "glm_m1",
    "glm_phase3",
    "drafter_paired_replay",
})
VALID_VERDICTS = frozenset({"KEEP", "PASS", "NOTHING", "INCONCLUSIVE", "FAILED", "ABORTED"})
PROMOTABLE_VERDICTS = frozenset({"KEEP", "PASS"})


class GateError(ValueError):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def _evidence_error(suite: str, checks: dict[str, Any]) -> str:
    if not isinstance(checks, dict) or not (checks.keys() - {"eval_mode"}):
        return "no measured sub-gates"
    if checks.get("eval_mode") in ("offline_rehearsal", "override"):
        return "rehearsal or override is not promotion evidence"
    if suite == "drafter_paired_replay":
        needed = {"target_bit_identity", "rank_identity", "rule_h_reserve",
                  "recent_heldout_gain", "general_guardrail"}
        if not needed.issubset(checks):
            return "incomplete paired replay"
    elif not {"target_bit_identity", "greedy_parity", "t99_parity"}.intersection(checks):
        return "missing target correctness result"
    for name, value in checks.items():
        if name == "eval_mode":
            continue
        status = value.get("status") if isinstance(value, dict) else value
        if status not in ("PASS", "KEEP"):
            return f"sub-gate '{name}' is {status}"
    return ""


def _decode_gate(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["clock_valid"] = bool(out["clock_valid"])
    out["twin_verified"] = bool(out["twin_verified"])
    out["sub_gates"] = json.loads(out.pop("sub_gates_json"))
    out["metrics"] = json.loads(out.pop("metrics_json"))
    return out


class GateEngine:
    """Stores gate verdicts with provenance and enforces fail-closed promotion checks."""

    def __init__(
        self,
        store: MirageStore,
        *,
        clock: Callable[[], float] = time.time,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.store = store
        self._clock = clock
        self._on_event = on_event

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        if self._on_event is not None:
            try:
                self._on_event(kind, payload)
            except Exception:
                pass

    def record_verdict(
        self,
        *,
        recipe_id: str,
        gate_suite: str,
        candidate_sha: str,
        baseline_sha: str,
        verdict: str,
        sub_gates: dict[str, Any],
        metrics: dict[str, Any] | None = None,
        t_ceil_mhz: int | None = None,
        clock_valid: bool = False,
        twin_verified: bool = False,
        evidence_path: str | None = None,
        job_id: str | None = None,
        gate_id: str | None = None,
        tenant_id: str = "shared",
        actor: str = "gate_runner",
    ) -> dict[str, Any]:
        if gate_suite not in VALID_SUITES:
            raise GateError(f"invalid gate_suite: {gate_suite}")
        if verdict not in VALID_VERDICTS:
            raise GateError(f"invalid verdict: {verdict}")
        if t_ceil_mhz is not None and not (T_CEIL_MIN_MHZ <= int(t_ceil_mhz) <= T_CEIL_MAX_MHZ):
            raise GateError(f"t_ceil_mhz {t_ceil_mhz} out of valid range [{T_CEIL_MIN_MHZ}, {T_CEIL_MAX_MHZ}]")

        clock_valid = clock_valid is True
        twin_verified = twin_verified is True
        effective_verdict = verdict
        if verdict in PROMOTABLE_VERDICTS and (
            not clock_valid or not twin_verified or not recipe_id or
            any(not s or s == "unknown" for s in (candidate_sha, baseline_sha)) or
            _evidence_error(gate_suite, sub_gates)
        ):
            effective_verdict = "INCONCLUSIVE"
        gid = gate_id or new_id("gate")
        now = self._clock()
        with self.store.tx() as conn:
            conn.execute(
                """INSERT INTO gates(
                       gate_id, recipe_id, tenant_id, gate_suite, candidate_sha, baseline_sha,
                       t_ceil_mhz, clock_valid, twin_verified, verdict,
                       sub_gates_json, metrics_json, evidence_path, job_id,
                       approved_by, approved_ts, created_ts
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?)""",
                (
                    gid, recipe_id, tenant_id, gate_suite, candidate_sha, baseline_sha,
                    t_ceil_mhz, 1 if clock_valid else 0, 1 if twin_verified else 0,
                    effective_verdict, json.dumps(sub_gates, sort_keys=True),
                    json.dumps(metrics or {}, sort_keys=True), evidence_path, job_id, now,
                ),
            )
        rec = self.get(gid)
        assert rec is not None
        self.store.audit(
            actor=actor,
            action="gate_record",
            resource_kind="gate",
            resource_id=gid,
            outcome=effective_verdict,
            detail={"recipe_id": recipe_id, "gate_suite": gate_suite, "clock_valid": clock_valid, "twin_verified": twin_verified},
            ts=now,
        )
        self._emit("gate.recorded", {"gate": rec})
        return rec

    def approve(self, gate_id: str, *, actor: str, note: str = "") -> dict[str, Any]:
        rec = self.get(gate_id)
        if rec is None:
            raise GateError(f"gate not found: {gate_id}", status_code=404)
        ok, why = self.check_promotable(gate_id, require_approval=False)
        if not ok:
            raise GateError(f"cannot approve non-promotable gate {gate_id}: {why}", status_code=409)
        now = self._clock()
        with self.store.tx() as conn:
            conn.execute("UPDATE gates SET approved_by=?, approved_ts=? WHERE gate_id=?", (actor, now, gate_id))
        updated = self.get(gate_id)
        assert updated is not None
        self.store.audit(
            actor=actor,
            action="gate_approve",
            resource_kind="gate",
            resource_id=gate_id,
            outcome="approved",
            detail={"note": note},
            ts=now,
        )
        self._emit("gate.approved", {"gate": updated})
        return updated

    def check_promotable(
        self,
        gate_id: str,
        *,
        require_approval: bool = True,
        require_twin: bool = True,
    ) -> tuple[bool, str]:
        rec = self.get(gate_id)
        if rec is None:
            return False, f"gate {gate_id} does not exist"
        if rec["verdict"] not in PROMOTABLE_VERDICTS:
            return False, f"verdict is {rec['verdict']} (need KEEP or PASS)"
        if not rec["clock_valid"]:
            return False, "clock validity failed"
        if require_twin and not rec["twin_verified"]:
            return False, "local twin re-analysis equality not verified"
        reason = _evidence_error(rec["gate_suite"], rec.get("sub_gates") or {})
        if reason:
            return False, reason
        if require_approval and not rec.get("approved_by"):
            return False, "explicit operator approval required before promotion"
        return True, "promotable"

    def get(self, gate_id: str) -> dict[str, Any] | None:
        row = self.store.query_one("SELECT * FROM gates WHERE gate_id = ?", (gate_id,))
        return _decode_gate(row) if row is not None else None

    def list_gates(self, *, recipe_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        if recipe_id:
            rows = self.store.query_all(
                "SELECT * FROM gates WHERE recipe_id = ? ORDER BY created_ts DESC LIMIT ?",
                (recipe_id, max(1, min(limit, 200))),
            )
        else:
            rows = self.store.query_all(
                "SELECT * FROM gates ORDER BY created_ts DESC LIMIT ?",
                (max(1, min(limit, 200)),),
            )
        return [_decode_gate(r) for r in rows]
