"""Multi-Tenant API Token Isolation & Per-Tenant LoRA Adapter Routing (`miraged.tenants`).

Key security & isolation invariants:
- Plaintext bearer tokens are NEVER persisted or audited — only `sha256(token)` is stored.
- Each tenant has an explicit `learning_mode`:
    - `off`: zero telemetry/trace capture; always routes to shared frozen base drafter.
    - `isolated`: physically isolated traces, 85/15 split, Replay Buffer, heldout eval,
      private LoRA drafter adapter (8-25 MB/rank), and private 24h canary watchdog.
    - `shared`: explicitly opts into the shared global drafter pool.
- Zero-restart per-request routing (`resolve_adapter_route`): maps `Bearer token -> tenant_id
  -> active_adapter_id`, falling back safely to base drafter on cold start or mixed-tenant
  joint steps when batched multi-LoRA is disabled.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any, Callable

from .store import MirageStore

VALID_LEARNING_MODES = frozenset({"off", "isolated", "shared"})
VALID_TENANT_STATUS = frozenset({"active", "disabled"})
TENANT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")


class TenantError(ValueError):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def hash_token(raw_token: str) -> str:
    """Compute canonical SHA256 digest of a bearer API token (stripping optional 'Bearer ' prefix)."""
    tok = raw_token.strip()
    if tok.lower().startswith("bearer "):
        tok = tok[7:].strip()
    if not tok:
        raise TenantError("API token cannot be empty")
    return hashlib.sha256(tok.encode("utf-8")).hexdigest()


def _decode_tenant(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["active_adapters"] = json.loads(out.pop("active_adapters_json"))
    out["policy_overrides"] = json.loads(out.pop("policy_overrides_json"))
    # Expose only short prefix of token hash in API/UI views for safety
    sha = out["token_sha256"]
    out["token_fingerprint"] = sha[:12]
    return out


class TenantManager:
    """Manages API-token-isolated tenants, per-tenant LoRA pointers, and request adapter routing."""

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

    def register_tenant(
        self,
        *,
        tenant_id: str,
        label: str,
        raw_token: str | None = None,
        token_sha256: str | None = None,
        learning_mode: str = "isolated",
        policy_overrides: dict[str, Any] | None = None,
        actor: str = "operator",
    ) -> dict[str, Any]:
        tid = (tenant_id or "").strip().lower()
        if not TENANT_ID_RE.match(tid) or tid == "shared":
            raise TenantError("tenant_id must match ^[a-z0-9][a-z0-9_-]{0,47}$ and cannot be 'shared'")
        if learning_mode not in VALID_LEARNING_MODES:
            raise TenantError(f"invalid learning_mode: {learning_mode}")
        if not label or not label.strip():
            raise TenantError("tenant label is required")

        if raw_token:
            tok_hash = hash_token(raw_token)
        elif token_sha256 and len(token_sha256) == 64:
            tok_hash = token_sha256.lower()
        else:
            raise TenantError("either raw_token or 64-hex token_sha256 is required")

        # Prevent duplicate token mapping across distinct tenants
        owner = self.store.query_one("SELECT tenant_id FROM tenants WHERE token_sha256 = ?", (tok_hash,))
        if owner is not None and owner["tenant_id"] != tid:
            raise TenantError(f"token already registered to tenant '{owner['tenant_id']}'", status_code=409)

        now = self._clock()
        existing = self.get(tid)
        overrides = dict(policy_overrides or {})
        with self.store.tx() as conn:
            if existing is None:
                conn.execute(
                    """INSERT INTO tenants(
                           tenant_id, label, token_sha256, learning_mode,
                           active_adapters_json, policy_overrides_json, status, created_ts, updated_ts
                       ) VALUES (?, ?, ?, ?, '{}', ?, 'active', ?, ?)""",
                    (tid, label.strip(), tok_hash, learning_mode, json.dumps(overrides, sort_keys=True), now, now),
                )
            else:
                conn.execute(
                    """UPDATE tenants
                       SET label=?, token_sha256=?, learning_mode=?, policy_overrides_json=?, updated_ts=?
                       WHERE tenant_id=?""",
                    (label.strip(), tok_hash, learning_mode, json.dumps(overrides, sort_keys=True), now, tid),
                )
        rec = self.get(tid)
        assert rec is not None
        self.store.audit(
            actor=actor,
            action="tenant_register",
            resource_kind="tenant",
            resource_id=tid,
            outcome=learning_mode,
            detail={"label": label.strip(), "token_fp": tok_hash[:12]},
            ts=now,
        )
        self._emit("tenant.updated", {"tenant": rec})
        return rec

    def update_tenant(
        self,
        tenant_id: str,
        *,
        label: str | None = None,
        learning_mode: str | None = None,
        policy_overrides: dict[str, Any] | None = None,
        status: str | None = None,
        raw_token: str | None = None,
        actor: str = "operator",
    ) -> dict[str, Any]:
        cur = self.get(tenant_id)
        if cur is None:
            raise TenantError(f"tenant not found: {tenant_id}", status_code=404)
        new_mode = cur["learning_mode"] if learning_mode is None else learning_mode
        if new_mode not in VALID_LEARNING_MODES:
            raise TenantError(f"invalid learning_mode: {new_mode}")
        new_status = cur["status"] if status is None else status
        if new_status not in VALID_TENANT_STATUS:
            raise TenantError(f"invalid status: {new_status}")
        new_label = cur["label"] if label is None else label.strip()
        new_hash = hash_token(raw_token) if raw_token else cur["token_sha256"]
        new_overrides = dict(cur["policy_overrides"])
        if policy_overrides is not None:
            new_overrides.update(policy_overrides)
        now = self._clock()
        with self.store.tx() as conn:
            conn.execute(
                """UPDATE tenants
                   SET label=?, token_sha256=?, learning_mode=?, policy_overrides_json=?, status=?, updated_ts=?
                   WHERE tenant_id=?""",
                (new_label, new_hash, new_mode, json.dumps(new_overrides, sort_keys=True), new_status, now, tenant_id),
            )
        updated = self.get(tenant_id)
        assert updated is not None
        self.store.audit(
            actor=actor,
            action="tenant_update",
            resource_kind="tenant",
            resource_id=tenant_id,
            outcome=new_status,
            detail={"learning_mode": new_mode},
            ts=now,
        )
        self._emit("tenant.updated", {"tenant": updated})
        return updated

    def set_active_adapter(
        self,
        tenant_id: str,
        model_family: str,
        artifact_id: str | None,
        *,
        actor: str = "evolution",
    ) -> dict[str, Any]:
        """Atomically hot-swap a tenant's active drafter LoRA adapter pointer (<1 ms, zero restart)."""
        cur = self.get(tenant_id)
        if cur is None:
            raise TenantError(f"tenant not found: {tenant_id}", status_code=404)
        adapters = dict(cur["active_adapters"])
        prev = adapters.get(model_family)
        if artifact_id is None:
            adapters.pop(model_family, None)
        else:
            adapters[model_family] = artifact_id
        now = self._clock()
        with self.store.tx() as conn:
            conn.execute(
                "UPDATE tenants SET active_adapters_json=?, updated_ts=? WHERE tenant_id=?",
                (json.dumps(adapters, sort_keys=True), now, tenant_id),
            )
        updated = self.get(tenant_id)
        assert updated is not None
        self.store.audit(
            actor=actor,
            action="tenant_adapter_swap",
            resource_kind="tenant",
            resource_id=tenant_id,
            outcome="ok",
            detail={"model_family": model_family, "previous": prev, "active": artifact_id},
            ts=now,
        )
        self._emit("tenant.adapter_changed", {"tenant_id": tenant_id, "model_family": model_family, "adapter_id": artifact_id, "previous": prev})
        return updated

    def get(self, tenant_id: str) -> dict[str, Any] | None:
        row = self.store.query_one("SELECT * FROM tenants WHERE tenant_id = ?", (tenant_id,))
        return _decode_tenant(row) if row is not None else None

    def resolve_token(self, raw_token: str) -> dict[str, Any] | None:
        tok_hash = hash_token(raw_token)
        row = self.store.query_one("SELECT * FROM tenants WHERE token_sha256 = ?", (tok_hash,))
        return _decode_tenant(row) if row is not None else None

    def list_tenants(self, *, learning_mode: str | None = None, active_only: bool = False) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if learning_mode:
            clauses.append("learning_mode = ?")
            params.append(learning_mode)
        if active_only:
            clauses.append("status = 'active'")
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self.store.query_all(f"SELECT * FROM tenants{where} ORDER BY tenant_id ASC", tuple(params))
        return [_decode_tenant(r) for r in rows]

    def resolve_adapter_route(
        self,
        *,
        model_family: str,
        raw_token: str | None = None,
        tenant_id: str | None = None,
        concurrent_tenant_ids: list[str] | None = None,
        multi_lora_enabled: bool = False,
    ) -> dict[str, Any]:
        """Resolve incoming request credentials to the exact drafter LoRA adapter (or safe base fallback)."""
        tenant = self.resolve_token(raw_token) if raw_token else (self.get(tenant_id) if tenant_id else None)
        if tenant is None:
            return {
                "tenant_id": "shared",
                "learning_mode": "shared",
                "adapter_id": None,
                "mode": "base_drafter",
                "reason": "unmapped_token_uses_base",
            }
        if tenant["status"] != "active" or tenant["learning_mode"] == "off":
            return {
                "tenant_id": tenant["tenant_id"],
                "learning_mode": tenant["learning_mode"],
                "adapter_id": None,
                "mode": "base_drafter",
                "reason": "tenant_disabled_or_learning_off",
            }
        adapter_id = tenant["active_adapters"].get(model_family)
        if not adapter_id:
            return {
                "tenant_id": tenant["tenant_id"],
                "learning_mode": tenant["learning_mode"],
                "adapter_id": None,
                "mode": "base_drafter",
                "reason": "cold_start_no_adapter",
            }
        others = {t for t in (concurrent_tenant_ids or []) if t and t != tenant["tenant_id"]}
        if others:
            if multi_lora_enabled:
                return {
                    "tenant_id": tenant["tenant_id"],
                    "learning_mode": tenant["learning_mode"],
                    "adapter_id": adapter_id,
                    "mode": "batched_lora",
                    "reason": "multi_lora_joint_step",
                }
            return {
                "tenant_id": tenant["tenant_id"],
                "learning_mode": tenant["learning_mode"],
                "adapter_id": None,
                "mode": "base_fallback",
                "reason": "mixed_tenant_joint_step_fallback",
            }
        return {
            "tenant_id": tenant["tenant_id"],
            "learning_mode": tenant["learning_mode"],
            "adapter_id": adapter_id,
            "mode": "tenant_lora",
            "reason": "isolated_tenant_adapter",
        }
