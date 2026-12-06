"""Priority-ordered Cluster GPU Lease & Preemption Manager (`miraged.leases`).

Single transactional source of truth for cluster GPU ownership:
- Strict priority ordering:
    USER_SERVING (100) > OPERATOR_SWITCH (80) > GATE_WINDOW (60)
    > PACK_BUILD (40) > IDLE_EVOLUTION (20)
- TTL + heartbeat renewal + automatic stale lease expiry
- Graceful preemption of lower-priority holders (grace deadline + callback)
- Thermal governor `T_CEIL` (2000..2418 MHz) give-back guard on release/expiry
- Durable `desired_serving` recipe intent (consumed by Studio UI & `autorestore.py`)
"""
from __future__ import annotations

import enum
import json
import threading
import time
from typing import Any, Callable

from .store import MirageStore, new_id

T_CEIL_MIN_MHZ = 2000
T_CEIL_MAX_MHZ = 2418
DEFAULT_SCOPE = "gpu_cluster"


class LeasePriority(enum.IntEnum):
    IDLE_EVOLUTION = 20
    PACK_BUILD = 40
    GATE_WINDOW = 60
    OPERATOR_SWITCH = 80
    USER_SERVING = 100


KIND_PRIORITY: dict[str, int] = {m.name: int(m.value) for m in LeasePriority}


class LeaseError(RuntimeError):
    def __init__(self, message: str, status_code: int = 409, holder: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.holder = holder


def _decode_lease(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["metadata"] = json.loads(out.pop("metadata_json"))
    out["t_ceil_restored"] = bool(out["t_ceil_restored"])
    return out


class LeaseManager:
    """Manages exclusive cluster leases, preemption hooks, thermal give-back, and serving intent."""

    def __init__(
        self,
        store: MirageStore,
        *,
        clock: Callable[[], float] = time.time,
        on_preempt: Callable[[dict[str, Any], str], None] | None = None,
        on_governor_giveback: Callable[[dict[str, Any]], bool] | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.store = store
        self._clock = clock
        self._lock = threading.RLock()
        self._on_preempt = on_preempt
        self._on_governor_giveback = on_governor_giveback
        self._on_event = on_event

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        if self._on_event is not None:
            try:
                self._on_event(kind, payload)
            except Exception:
                pass

    def _restore_t_ceil_if_needed(self, lease: dict[str, Any]) -> bool:
        if lease.get("t_ceil_mhz") is None or lease.get("t_ceil_restored"):
            return True
        ok = True
        if self._on_governor_giveback is not None:
            try:
                ok = bool(self._on_governor_giveback(lease))
            except Exception:
                ok = False
        if ok:
            with self.store.tx() as conn:
                conn.execute("UPDATE leases SET t_ceil_restored = 1 WHERE lease_id = ?", (lease["lease_id"],))
        self.store.audit(
            actor="lease_manager",
            action="governor_giveback",
            resource_kind="lease",
            resource_id=lease["lease_id"],
            outcome="ok" if ok else "failed",
            detail={"t_ceil_mhz": lease["t_ceil_mhz"], "target_ceil_mhz": T_CEIL_MAX_MHZ},
            ts=self._clock(),
        )
        return ok

    def expire_stale(self, scope: str = DEFAULT_SCOPE) -> list[dict[str, Any]]:
        now = self._clock()
        expired: list[dict[str, Any]] = []
        with self._lock:
            rows = self.store.query_all(
                "SELECT * FROM leases WHERE scope = ? AND state IN ('active', 'preempting')",
                (scope,),
            )
            for row in rows:
                lease = _decode_lease(row)
                new_state: str | None = None
                if lease["state"] == "active" and now > lease["heartbeat_ts"] + lease["ttl_s"]:
                    new_state = "expired"
                elif lease["state"] == "preempting":
                    deadline = lease["preempt_deadline_ts"] or (lease["heartbeat_ts"] + lease["ttl_s"])
                    if now >= deadline:
                        new_state = "preempted"
                if new_state is not None:
                    with self.store.tx() as conn:
                        conn.execute(
                            "UPDATE leases SET state = ?, released_ts = ? WHERE lease_id = ?",
                            (new_state, now, lease["lease_id"]),
                        )
                    lease["state"] = new_state
                    lease["released_ts"] = now
                    lease["t_ceil_restored"] = self._restore_t_ceil_if_needed(lease)
                    self.store.audit(
                        actor="lease_manager",
                        action=f"lease_{new_state}",
                        resource_kind="lease",
                        resource_id=lease["lease_id"],
                        outcome=new_state,
                        detail={"owner": lease["owner"], "kind": lease["kind"], "t_ceil_restored": lease["t_ceil_restored"]},
                        ts=now,
                    )
                    self._emit("lease.changed", {"lease": lease})
                    expired.append(lease)
        return expired

    def current(self, scope: str = DEFAULT_SCOPE) -> dict[str, Any] | None:
        self.expire_stale(scope)
        row = self.store.query_one(
            "SELECT * FROM leases WHERE scope = ? AND state IN ('active', 'preempting') "
            "ORDER BY created_ts DESC LIMIT 1",
            (scope,),
        )
        return _decode_lease(row) if row is not None else None

    def acquire(
        self,
        *,
        kind: str,
        owner: str,
        reason: str,
        ttl_s: float = 300.0,
        scope: str = DEFAULT_SCOPE,
        t_ceil_mhz: int | None = None,
        preempt_grace_s: float = 30.0,
        allow_preempt: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if kind not in KIND_PRIORITY:
            raise LeaseError(f"unknown lease kind: {kind}", status_code=400)
        if not owner or not owner.strip():
            raise LeaseError("lease owner is required", status_code=400)
        if ttl_s <= 0 or ttl_s > 86400:
            raise LeaseError("ttl_s must be in (0, 86400]", status_code=400)
        if t_ceil_mhz is not None:
            if not isinstance(t_ceil_mhz, int) or isinstance(t_ceil_mhz, bool):
                raise LeaseError("t_ceil_mhz must be an integer", status_code=400)
            if not (T_CEIL_MIN_MHZ <= t_ceil_mhz <= T_CEIL_MAX_MHZ):
                raise LeaseError(
                    f"t_ceil_mhz {t_ceil_mhz} out of registered range [{T_CEIL_MIN_MHZ}, {T_CEIL_MAX_MHZ}]",
                    status_code=400,
                )

        priority = KIND_PRIORITY[kind]
        now = self._clock()
        preempt_target: dict[str, Any] | None = None

        with self._lock:
            self.expire_stale(scope)
            unrestored = self.store.query_one(
                "SELECT * FROM leases WHERE scope = ? AND t_ceil_mhz IS NOT NULL AND t_ceil_restored = 0 "
                "AND state NOT IN ('active', 'preempting') LIMIT 1",
                (scope,),
            )
            if unrestored is not None:
                prev = _decode_lease(unrestored)
                if not self._restore_t_ceil_if_needed(prev):
                    raise LeaseError(
                        f"previous lease {prev['lease_id']} failed governor give-back (t_ceil={prev['t_ceil_mhz']})",
                        status_code=409,
                        holder=prev,
                    )

            holder = self.current(scope)
            if holder is not None:
                if holder["owner"] == owner and holder["kind"] == kind and holder["state"] == "active":
                    return self.heartbeat(holder["lease_id"], owner=owner, ttl_s=ttl_s)

                if priority <= holder["priority"] or not allow_preempt:
                    raise LeaseError(
                        f"scope '{scope}' held by {holder['kind']} (owner={holder['owner']}, priority={holder['priority']})",
                        status_code=409,
                        holder=holder,
                    )

                if preempt_grace_s <= 0:
                    with self.store.tx() as conn:
                        conn.execute(
                            "UPDATE leases SET state = 'preempted', released_ts = ? WHERE lease_id = ?",
                            (now, holder["lease_id"]),
                        )
                    holder["state"] = "preempted"
                    holder["released_ts"] = now
                    holder["t_ceil_restored"] = self._restore_t_ceil_if_needed(holder)
                    self.store.audit(
                        actor=owner,
                        action="lease_preempt_immediate",
                        resource_kind="lease",
                        resource_id=holder["lease_id"],
                        outcome="preempted",
                        detail={"by_kind": kind, "by_owner": owner},
                        ts=now,
                    )
                    preempt_target = holder
                else:
                    if holder["state"] == "active":
                        deadline = now + preempt_grace_s
                        with self.store.tx() as conn:
                            conn.execute(
                                "UPDATE leases SET state = 'preempting', preempt_deadline_ts = ? WHERE lease_id = ?",
                                (deadline, holder["lease_id"]),
                            )
                        holder["state"] = "preempting"
                        holder["preempt_deadline_ts"] = deadline
                        self.store.audit(
                            actor=owner,
                            action="lease_preempt_requested",
                            resource_kind="lease",
                            resource_id=holder["lease_id"],
                            outcome="preempting",
                            detail={"by_kind": kind, "by_owner": owner, "grace_s": preempt_grace_s},
                            ts=now,
                        )
                        preempt_target = holder
                    if preempt_target is not None:
                        self._emit("lease.preempting", {"lease": preempt_target, "by": owner})
                        if self._on_preempt is not None:
                            self._on_preempt(preempt_target, f"preempted by {kind} ({owner})")
                    raise LeaseError(
                        f"preemption requested on {holder['lease_id']} ({holder['kind']}); wait for release or grace",
                        status_code=409,
                        holder=holder,
                    )

            lease_id = new_id("lease")
            t_ceil_restored = 0 if t_ceil_mhz is not None else 1
            meta = dict(metadata or {})
            with self.store.tx() as conn:
                conn.execute(
                    """INSERT INTO leases(
                           lease_id, scope, kind, priority, owner, reason, state,
                           t_ceil_mhz, t_ceil_restored, created_ts, heartbeat_ts, ttl_s,
                           preempt_deadline_ts, released_ts, metadata_json
                       ) VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, NULL, NULL, ?)""",
                    (
                        lease_id, scope, kind, priority, owner, reason,
                        t_ceil_mhz, t_ceil_restored, now, now, ttl_s,
                        json.dumps(meta, sort_keys=True),
                    ),
                )
            lease = self.get(lease_id)
            assert lease is not None
            self.store.audit(
                actor=owner,
                action="lease_acquire",
                resource_kind="lease",
                resource_id=lease_id,
                outcome="active",
                detail={"scope": scope, "kind": kind, "priority": priority, "t_ceil_mhz": t_ceil_mhz},
                ts=now,
            )

        if preempt_target is not None and self._on_preempt is not None:
            self._on_preempt(preempt_target, f"preempted by {kind} ({owner})")
        self._emit("lease.acquired", {"lease": lease})
        return lease

    def heartbeat(self, lease_id: str, *, owner: str | None = None, ttl_s: float | None = None) -> dict[str, Any]:
        now = self._clock()
        with self._lock:
            lease = self.get(lease_id)
            if lease is None:
                raise LeaseError(f"lease not found: {lease_id}", status_code=404)
            if lease["state"] not in ("active", "preempting"):
                raise LeaseError(f"lease {lease_id} is {lease['state']}", status_code=409, holder=lease)
            if owner is not None and lease["owner"] != owner:
                raise LeaseError(f"lease {lease_id} belongs to {lease['owner']}", status_code=403, holder=lease)
            new_ttl = lease["ttl_s"] if ttl_s is None else ttl_s
            if new_ttl <= 0 or new_ttl > 86400:
                raise LeaseError("ttl_s must be in (0, 86400]", status_code=400)
            with self.store.tx() as conn:
                conn.execute(
                    "UPDATE leases SET heartbeat_ts = ?, ttl_s = ? WHERE lease_id = ?",
                    (now, new_ttl, lease_id),
                )
            updated = self.get(lease_id)
            assert updated is not None
            return updated

    def release(self, lease_id: str, *, actor: str = "operator", force: bool = False) -> dict[str, Any]:
        now = self._clock()
        with self._lock:
            lease = self.get(lease_id)
            if lease is None:
                raise LeaseError(f"lease not found: {lease_id}", status_code=404)
            if lease["state"] in ("released", "expired", "preempted"):
                if not lease["t_ceil_restored"]:
                    lease["t_ceil_restored"] = self._restore_t_ceil_if_needed(lease)
                return lease
            if not force and actor != "operator" and lease["owner"] != actor:
                raise LeaseError(f"lease {lease_id} owned by {lease['owner']}", status_code=403, holder=lease)
            with self.store.tx() as conn:
                conn.execute(
                    "UPDATE leases SET state = 'released', released_ts = ? WHERE lease_id = ?",
                    (now, lease_id),
                )
            lease["state"] = "released"
            lease["released_ts"] = now
            lease["t_ceil_restored"] = self._restore_t_ceil_if_needed(lease)
            self.store.audit(
                actor=actor,
                action="lease_release",
                resource_kind="lease",
                resource_id=lease_id,
                outcome="released",
                detail={"force": force, "t_ceil_restored": lease["t_ceil_restored"]},
                ts=now,
            )
        self._emit("lease.released", {"lease": lease})
        return lease

    def get(self, lease_id: str) -> dict[str, Any] | None:
        row = self.store.query_one("SELECT * FROM leases WHERE lease_id = ?", (lease_id,))
        return _decode_lease(row) if row is not None else None

    def list_recent(self, scope: str = DEFAULT_SCOPE, limit: int = 30) -> list[dict[str, Any]]:
        self.expire_stale(scope)
        rows = self.store.query_all(
            "SELECT * FROM leases WHERE scope = ? ORDER BY created_ts DESC LIMIT ?",
            (scope, max(1, min(limit, 200))),
        )
        return [_decode_lease(r) for r in rows]

    def set_desired_serving(
        self,
        recipe_id: str | None,
        *,
        actor: str = "operator",
        reason: str = "",
    ) -> dict[str, Any]:
        intent = {
            "recipe_id": recipe_id,
            "updated_by": actor,
            "reason": reason,
            "updated_ts": self._clock(),
        }
        self.store.set_meta("desired_serving", intent)
        self.store.audit(
            actor=actor,
            action="set_desired_serving",
            resource_kind="cluster",
            resource_id=recipe_id or "none",
            outcome="ok",
            detail=intent,
            ts=intent["updated_ts"],
        )
        self._emit("intent.updated", intent)
        return intent

    def get_desired_serving(self) -> dict[str, Any] | None:
        val = self.store.get_meta("desired_serving")
        return val if isinstance(val, dict) else None
