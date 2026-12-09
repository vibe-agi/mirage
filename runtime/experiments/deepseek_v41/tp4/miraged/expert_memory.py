"""KV-Cache-Safe Per-Tenant Expert Playbook & Distilled Memory Engine (`miraged.expert_memory`).

Improves domain professionalism, coding conventions, and workflow efficiency WITHOUT
modifying a single bit of the frozen 1.1T target model weights (zero intelligence loss).

Key engineering invariants:
1. Zero intelligence degradation: target model weights remain 100% frozen; every memory
   item is concise, human-auditable plain text with provenance and 1-click disable/delete.
2. Zero KV prefix cache invalidation: once a conversation (`session_id`) starts with a
   Playbook snapshot `vN`, every subsequent turn of that session receives the EXACT
   byte-identical snapshot — persisted across daemon restarts in SQLite (`session_playbook_pins`)
   and backed by a 2048-slot RAM LRU cache.
3. Physical tenant isolation: memories are strictly scoped to `tenant_id` (or `shared`
   only when a tenant explicitly opts into `learning_mode == "shared"`); `learning_mode == "off"`
   never extracts or injects memories.
4. Secret-safe: all extracted text passes through `redact_secrets()` before touching SQLite.
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
import threading
import time
from typing import Any, Callable

from .store import MirageStore, new_id

VALID_MEMORY_CATEGORIES = frozenset({"preference", "codebase", "tool_pattern", "pitfall", "workflow"})
VALID_MEMORY_STATUSES = frozenset({"proposed", "active", "disabled"})
MAX_PROPOSED_PER_TENANT = 50
MAX_PINNED_DB_ROWS = 4096

DEFAULT_MEMORY_CFG: dict[str, Any] = {
    "enabled": True,
    "auto_extract": True,
    "auto_activate": False,
    "max_tokens_budget": 1200,
}

# Compiled secret scrubbers — shared by TraceVault and ExpertMemoryStore.
# Ordered from most specific (PEM blocks, prefixed tokens, URLs) to generic key=value pairs,
# preserving enclosing JSON quotes cleanly so JSON strings are never corrupted.
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)"), "[REDACTED_PRIVATE_KEY]"),
    (re.compile(r"\b(?:sk|rk)-(?:live-|test-|proj-|mirage-)?[A-Za-z0-9_-]{12,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(?:sk_live_|rk_live_|sk_test_)[A-Za-z0-9_-]{12,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "[REDACTED_HF_TOKEN]"),
    (re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}\b"), "[REDACTED_GL_TOKEN]"),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"), "[REDACTED_GCP_KEY]"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"), "[REDACTED_SLACK_TOKEN]"),
    (re.compile(r"\bnvapi-[A-Za-z0-9_-]{20,}\b"), "[REDACTED_NVAPI_KEY]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{8,}\b"), "[REDACTED_JWT]"),
    (re.compile(r"(?i)\b((?:Bearer|Basic|Token)\s+)[A-Za-z0-9._~+/=-]{12,}"), r"\1[REDACTED_TOKEN]"),
    (re.compile(r"([a-z][a-z0-9+.-]{1,16}://[^/\s:@]{1,64}:)[^/\s@]{4,}(@)"), r"\1[REDACTED]\2"),
    # Quoted value (JSON or shell/env): anchored with \b + bounded prefix prevents ReDoS on long base64/hex strings
    (
        re.compile(
            r"(?i)\b([A-Za-z0-9_]{0,32}(?:api[_-]?key|auth[_-]?token|access[_-]?token|password|passwd|secret)['\"]?\s*[:=]\s*)(['\"])([^\s'\",;}{]{6,})\2"
        ),
        r"\1\2[REDACTED]\2",
    ),
    # Unquoted value: anchored with \b + bounded prefix prevents ReDoS
    (
        re.compile(
            r"(?i)\b([A-Za-z0-9_]{0,32}(?:api[_-]?key|auth[_-]?token|access[_-]?token|password|passwd|secret)\s*[:=]\s*)([^\s'\",;}{]{6,})"
        ),
        r"\1[REDACTED]",
    ),
)

# High-precision explicit persistent preference / rule cues (Chinese & English)
_RULE_CUES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:以后|今后|每次|默认|务必|记住|请记住|一直)(?:都|要|用|采用|保持|遵守|不要|别)?[：:\s]*([^\n。！？!?]{6,180})"), "preference"),
    (re.compile(r"(?i)\b(?:remember|always|from now on|by default|never)\b[:,]?\s+([^\n.!?]{10,180})"), "preference"),
    (re.compile(r"(?:规范|约定|要求|规则|注意|避坑)[：:]\s*([^\n。！？!?]{6,180})"), "workflow"),
)


def redact_secrets(text: str) -> str:
    """Scrub API keys, bearer/basic tokens, JWTs, URL credentials, env/JSON secrets, and private keys."""
    if not text:
        return ""
    out = text
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


def redact_obj(obj: Any, *, max_str_len: int = 8192) -> Any:
    """Recursively redact secrets across nested JSON-like trace payloads."""
    if isinstance(obj, str):
        cleaned = redact_secrets(obj)
        if len(cleaned) > max_str_len:
            return cleaned[:max_str_len] + "...[truncated]"
        return cleaned
    if isinstance(obj, list):
        return [redact_obj(x, max_str_len=max_str_len) for x in obj[:64]]
    if isinstance(obj, dict):
        return {str(k): redact_obj(v, max_str_len=max_str_len) for k, v in list(obj.items())[:64]}
    return obj


def _approx_tokens(text: str) -> int:
    if not text:
        return 0
    ascii_c = sum(1 for ch in text if ord(ch) < 128)
    non_ascii = len(text) - ascii_c
    return (ascii_c + 3) // 4 + (non_ascii * 2 + 2) // 3


def _parse_bool(val: Any, key: str) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, int) and val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
    raise ExpertMemoryError(f"invalid boolean value for '{key}': {val!r}")


class ExpertMemoryError(ValueError):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class ExpertMemoryStore:
    """Per-tenant distilled procedural memory with persistent KV-cache-safe session pinning."""

    PLAYBOOK_MARKER = "[Mirage Verified Workspace Playbook"

    def __init__(
        self,
        store: MirageStore,
        *,
        clock: Callable[[], float] = time.time,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        max_pinned_sessions: int = 2048,
    ) -> None:
        self.store = store
        self._clock = clock
        self._on_event = on_event
        self._max_pinned = max(64, int(max_pinned_sessions))
        self._lock = threading.RLock()
        # Maps (tenant_id, session_id) -> (rendered_playbook, memory_ids)
        self._session_pins: collections.OrderedDict[tuple[str, str], tuple[str, list[str]]] = collections.OrderedDict()
        self._pin_writes = 0

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        if self._on_event is not None:
            try:
                self._on_event(kind, payload)
            except Exception:
                pass

    def _cfg_map(self) -> dict[str, dict[str, Any]]:
        raw = self.store.get_meta("expert_memory_cfg_v1", {})
        return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)} if isinstance(raw, dict) else {}

    def get_config(self, tenant_id: str = "shared") -> dict[str, Any]:
        tid = (str(tenant_id) if tenant_id is not None else "shared").strip() or "shared"
        cfg = dict(DEFAULT_MEMORY_CFG)
        stored = self._cfg_map().get(tid)
        if stored:
            for k in DEFAULT_MEMORY_CFG:
                if k in stored:
                    cfg[k] = stored[k]
        return cfg

    def update_config(
        self,
        tenant_id: str,
        patch: dict[str, Any],
        *,
        actor: str = "operator",
    ) -> dict[str, Any]:
        if not isinstance(patch, dict):
            raise ExpertMemoryError("config patch must be a JSON object")
        tid = (str(tenant_id) if tenant_id is not None else "shared").strip() or "shared"
        with self._lock:
            cfg = self.get_config(tid)
            for k, v in patch.items():
                if k not in DEFAULT_MEMORY_CFG:
                    raise ExpertMemoryError(f"unknown expert memory config key: {k}")
                if k in ("enabled", "auto_extract", "auto_activate"):
                    cfg[k] = _parse_bool(v, k)
                elif k == "max_tokens_budget":
                    try:
                        b = int(v)
                    except (TypeError, ValueError) as exc:
                        raise ExpertMemoryError("max_tokens_budget must be an integer") from exc
                    if not (100 <= b <= 4096):
                        raise ExpertMemoryError("max_tokens_budget must be in [100, 4096]")
                    cfg[k] = b
            all_cfg = self._cfg_map()
            all_cfg[tid] = cfg
            self.store.set_meta("expert_memory_cfg_v1", all_cfg)
        self.store.audit(
            actor=actor,
            action="expert_memory_config",
            resource_kind="expert_memory",
            resource_id=tid,
            outcome="ok",
            detail=cfg,
            ts=self._clock(),
        )
        self._emit("evolution.memory_updated", {"tenant_id": tid, "config": cfg})
        return cfg

    def count_memories(self, tenant_id: str | None = None, *, status: str | None = None) -> int:
        clauses: list[str] = []
        params: list[Any] = []
        if tenant_id:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        row = self.store.query_one(f"SELECT COUNT(*) AS n FROM tenant_memories{where}", tuple(params))
        return int(row["n"]) if row else 0

    def list_memories(
        self,
        *,
        tenant_id: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if tenant_id:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(max(1, min(int(limit), 500)))
        return self.store.query_all(
            f"SELECT * FROM tenant_memories{where} ORDER BY CASE status WHEN 'proposed' THEN 0 WHEN 'active' THEN 1 ELSE 2 END, updated_ts DESC LIMIT ?",
            tuple(params),
        )

    def get_memory(self, memory_id: str) -> dict[str, Any] | None:
        return self.store.query_one("SELECT * FROM tenant_memories WHERE memory_id = ?", (memory_id,))

    def add_memory(
        self,
        *,
        tenant_id: str,
        category: str,
        title: str,
        content: str,
        confidence: float = 0.9,
        status: str = "active",
        source_session_id: str | None = None,
        actor: str = "operator",
    ) -> dict[str, Any]:
        if not isinstance(category, str):
            raise ExpertMemoryError("category must be a string")
        if not isinstance(status, str):
            raise ExpertMemoryError("status must be a string")
        if not isinstance(title, str) or not isinstance(content, str):
            raise ExpertMemoryError("title and content must be strings")
        if source_session_id is not None and not isinstance(source_session_id, str):
            raise ExpertMemoryError("source_session_id must be a string or null")

        tid = (str(tenant_id) if tenant_id is not None else "shared").strip() or "shared"
        cat = (category or "preference").strip().lower()
        if cat not in VALID_MEMORY_CATEGORIES:
            raise ExpertMemoryError(f"invalid category '{cat}' (expected one of {sorted(VALID_MEMORY_CATEGORIES)})")
        st = (status or "active").strip().lower()
        if st not in VALID_MEMORY_STATUSES:
            raise ExpertMemoryError(f"invalid status '{st}' (expected one of {sorted(VALID_MEMORY_STATUSES)})")
        clean_title = redact_secrets(title).strip()[:140]
        clean_content = redact_secrets(content).strip()[:1200]
        if not clean_title or not clean_content:
            raise ExpertMemoryError("title and content are required")
        clean_src = source_session_id.strip()[:128] if source_session_id else None

        # Deduplicate identical normalized content within the same tenant (full tenant scan)
        norm_key = re.sub(r"\s+", " ", clean_content.lower()).strip()
        existing_rows = self.store.query_all(
            "SELECT * FROM tenant_memories WHERE tenant_id = ?",
            (tid,),
        )
        for existing in existing_rows:
            if re.sub(r"\s+", " ", str(existing["content"]).lower()).strip() == norm_key:
                # If an operator explicitly adds an active rule that already exists as proposed/disabled, promote it!
                if st == "active" and actor != "auto_distill" and existing["status"] != "active":
                    return self.update_memory(
                        str(existing["memory_id"]),
                        title=clean_title,
                        category=cat,
                        status="active",
                        actor=actor,
                    )
                return existing

        now = self._clock()
        mid = new_id("mem")
        try:
            conf = max(0.0, min(1.0, float(confidence)))
        except (TypeError, ValueError) as exc:
            raise ExpertMemoryError("confidence must be a float in [0, 1]") from exc

        with self.store.tx() as conn:
            conn.execute(
                """INSERT INTO tenant_memories(
                       memory_id, tenant_id, category, title, content,
                       confidence, hits, source_session_id, status, created_ts, updated_ts
                   ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)""",
                (mid, tid, cat, clean_title, clean_content, conf, clean_src, st, now, now),
            )
        self.store.audit(
            actor=actor,
            action="expert_memory_add",
            resource_kind="expert_memory",
            resource_id=mid,
            outcome="ok",
            detail={"tenant_id": tid, "category": cat, "status": st},
            ts=now,
        )
        self._emit("evolution.memory_updated", {"tenant_id": tid, "memory_id": mid})
        rec = self.get_memory(mid)
        assert rec is not None
        return rec

    def update_memory(
        self,
        memory_id: str,
        *,
        title: str | None = None,
        content: str | None = None,
        category: str | None = None,
        status: str | None = None,
        actor: str = "operator",
    ) -> dict[str, Any]:
        cur = self.get_memory(memory_id)
        if cur is None:
            raise ExpertMemoryError(f"memory not found: {memory_id}", status_code=404)
        if title is not None and not isinstance(title, str):
            raise ExpertMemoryError("title must be a string")
        if content is not None and not isinstance(content, str):
            raise ExpertMemoryError("content must be a string")
        if category is not None and not isinstance(category, str):
            raise ExpertMemoryError("category must be a string")
        if status is not None and not isinstance(status, str):
            raise ExpertMemoryError("status must be a string")

        new_title = redact_secrets(title).strip()[:140] if title is not None else cur["title"]
        new_content = redact_secrets(content).strip()[:1200] if content is not None else cur["content"]
        new_cat = (category if category is not None else str(cur["category"])).strip().lower()
        new_status = (status if status is not None else str(cur["status"])).strip().lower()
        if new_cat not in VALID_MEMORY_CATEGORIES:
            raise ExpertMemoryError(f"invalid category '{new_cat}'")
        if new_status not in VALID_MEMORY_STATUSES:
            raise ExpertMemoryError(f"invalid status '{new_status}'")
        if not new_title or not new_content:
            raise ExpertMemoryError("title and content must be non-empty")
        now = self._clock()
        with self.store.tx() as conn:
            conn.execute(
                """UPDATE tenant_memories
                   SET title = ?, content = ?, category = ?, status = ?, updated_ts = ?
                   WHERE memory_id = ?""",
                (new_title, new_content, new_cat, new_status, now, memory_id),
            )
        self.store.audit(
            actor=actor,
            action="expert_memory_update",
            resource_kind="expert_memory",
            resource_id=memory_id,
            outcome="ok",
            detail={"tenant_id": cur["tenant_id"], "status": new_status},
            ts=now,
        )
        self._emit("evolution.memory_updated", {"tenant_id": cur["tenant_id"], "memory_id": memory_id})
        rec = self.get_memory(memory_id)
        assert rec is not None
        return rec

    def delete_memory(self, memory_id: str, *, actor: str = "operator") -> dict[str, Any]:
        cur = self.get_memory(memory_id)
        if cur is None:
            raise ExpertMemoryError(f"memory not found: {memory_id}", status_code=404)
        with self.store.tx() as conn:
            conn.execute("DELETE FROM tenant_memories WHERE memory_id = ?", (memory_id,))
        self.store.audit(
            actor=actor,
            action="expert_memory_delete",
            resource_kind="expert_memory",
            resource_id=memory_id,
            outcome="ok",
            detail={"tenant_id": cur["tenant_id"]},
            ts=self._clock(),
        )
        self._emit("evolution.memory_updated", {"tenant_id": cur["tenant_id"], "deleted": memory_id})
        return {"deleted": memory_id, "tenant_id": cur["tenant_id"]}

    def render_playbook(self, tenant_id: str) -> tuple[str, str, int, list[str]]:
        """Render deterministic active Playbook text -> `(text, version_hex, approx_tokens, memory_ids)`."""
        tid = (tenant_id or "shared").strip() or "shared"
        cfg = self.get_config(tid)
        if not cfg.get("enabled", True):
            return "", "off", 0, []
        rows = self.store.query_all(
            """SELECT memory_id, category, title, content, confidence
               FROM tenant_memories
               WHERE tenant_id = ? AND status = 'active'
               ORDER BY category ASC, memory_id ASC""",
            (tid,),
        )
        if not rows:
            return "", "empty", 0, []

        budget = int(cfg.get("max_tokens_budget", 1200))
        lines: list[str] = []
        used_ids: list[str] = []
        used_toks = 40
        for r in rows:
            line = f"- [{r['category']}] {r['title']}: {r['content']}"
            t = _approx_tokens(line) + 2
            if lines and used_toks + t > budget:
                break
            lines.append(line)
            used_ids.append(str(r["memory_id"]))
            used_toks += t
        if not lines:
            return "", "empty", 0, []

        body = "\n".join(lines)
        ver = hashlib.sha256(body.encode("utf-8")).hexdigest()[:8]
        block = (
            f"{self.PLAYBOOK_MARKER} · tenant={tid} · v={ver}]\n"
            f"Follow these verified workspace conventions unless the user explicitly overrides them:\n"
            f"{body}\n"
            f"[/Mirage Verified Workspace Playbook]"
        )
        return block, ver, _approx_tokens(block), used_ids

    def _load_persisted_pin(self, tenant_id: str, session_id: str) -> tuple[str, list[str]] | None:
        row = self.store.query_one(
            "SELECT playbook_text, memory_ids_json FROM session_playbook_pins WHERE tenant_id = ? AND session_id = ?",
            (tenant_id, session_id),
        )
        if row is None:
            return None
        try:
            mids = json.loads(row["memory_ids_json"])
            if not isinstance(mids, list):
                mids = []
        except ValueError:
            mids = []
        return str(row["playbook_text"]), [str(x) for x in mids]

    def _save_persisted_pin(self, tenant_id: str, session_id: str, block: str, used_ids: list[str]) -> None:
        now = self._clock()
        self._pin_writes += 1
        prune = (self._pin_writes % 64) == 0
        try:
            with self.store.tx() as conn:
                conn.execute(
                    """INSERT OR IGNORE INTO session_playbook_pins(
                           tenant_id, session_id, playbook_text, memory_ids_json, updated_ts
                       ) VALUES (?, ?, ?, ?, ?)""",
                    (tenant_id, session_id, block, json.dumps(used_ids, separators=(",", ":")), now),
                )
                if prune:
                    conn.execute(
                        """DELETE FROM session_playbook_pins
                           WHERE rowid NOT IN (
                               SELECT rowid FROM session_playbook_pins
                               ORDER BY updated_ts DESC LIMIT ?
                           )""",
                        (MAX_PINNED_DB_ROWS,),
                    )
        except Exception:
            pass

    def record_hits(self, memory_ids: list[str]) -> None:
        """Record Playbook memory hits post-response so TTFT is never blocked by SQLite writes."""
        if not memory_ids:
            return
        try:
            with self.store.tx() as conn:
                conn.executemany(
                    "UPDATE tenant_memories SET hits = hits + 1 WHERE memory_id = ?",
                    [(mid,) for mid in memory_ids],
                )
        except Exception:
            pass

    def playbook_for_session(
        self,
        tenant_id: str,
        session_id: str,
        *,
        is_mid_conversation: bool = False,
        pin_if_missing: bool = True,
    ) -> tuple[str, list[str]]:
        """Return `(playbook_text, used_memory_ids)` pinned per session for zero KV-cache invalidation.

        Pins survive `miraged` restarts via SQLite `session_playbook_pins` (bounded LRU).
        If an unseen multi-turn conversation arrives (`is_mid_conversation=True`, e.g. started
        before self-evolution was ever enabled), pins `""` so we NEVER retroactively mutate its
        system prompt or bust its warm KV prefix cache.
        """
        tid = (tenant_id or "shared").strip() or "shared"
        sid = (session_id or "").strip()
        key = (tid, sid)
        if sid:
            with self._lock:
                if key in self._session_pins:
                    self._session_pins.move_to_end(key)
                    return self._session_pins[key]
            # Check SQLite persistence (survives daemon restarts and >2048 LRU evictions)
            persisted = self._load_persisted_pin(tid, sid)
            if persisted is not None:
                with self._lock:
                    if key in self._session_pins:
                        return self._session_pins[key]
                    self._session_pins[key] = persisted
                    while len(self._session_pins) > self._max_pinned:
                        self._session_pins.popitem(last=False)
                return persisted

        if is_mid_conversation:
            block, used_ids = "", []
        else:
            block, _ver, _toks, used_ids = self.render_playbook(tid)

        if sid and pin_if_missing:
            with self._lock:
                # Re-check under lock to eliminate TOCTOU on concurrent Turn 1 retries
                if key in self._session_pins:
                    self._session_pins.move_to_end(key)
                    return self._session_pins[key]
                self._session_pins[key] = (block, used_ids)
                while len(self._session_pins) > self._max_pinned:
                    self._session_pins.popitem(last=False)
            self._save_persisted_pin(tid, sid, block, used_ids)
        return block, used_ids

    def summary(self, tenant_id: str) -> dict[str, Any]:
        tid = (tenant_id or "shared").strip() or "shared"
        cfg = self.get_config(tid)
        all_rows = self.list_memories(tenant_id=tid, limit=200)
        block, ver, toks, _ = self.render_playbook(tid)
        return {
            "tenant_id": tid,
            "config": cfg,
            "playbook_version": ver,
            "playbook_tokens": toks,
            "active_count": sum(1 for r in all_rows if r["status"] == "active"),
            "proposed_count": sum(1 for r in all_rows if r["status"] == "proposed"),
            "disabled_count": sum(1 for r in all_rows if r["status"] == "disabled"),
            "playbook_preview": block,
            "memories": all_rows,
        }

    def observe_turn(
        self,
        *,
        tenant_id: str,
        session_id: str,
        user_text: str,
        learning_mode: str = "isolated",
    ) -> list[dict[str, Any]]:
        """Lightweight, zero-LLM-cost extraction of explicit user conventions into proposed memories."""
        if learning_mode == "off":
            return []
        eff_tid = "shared" if learning_mode == "shared" else (tenant_id or "shared")
        cfg = self.get_config(eff_tid)
        if not cfg.get("auto_extract", True):
            return []
        cleaned = redact_secrets(user_text or "").strip()
        if len(cleaned) < 8 or len(cleaned) > 4000:
            return []

        status = "active" if cfg.get("auto_activate", False) else "proposed"
        if status == "proposed":
            row = self.store.query_one(
                "SELECT COUNT(*) AS n FROM tenant_memories WHERE tenant_id = ? AND status = 'proposed'",
                (eff_tid,),
            )
            if row and int(row["n"]) >= MAX_PROPOSED_PER_TENANT:
                return []

        existing_norms = {
            re.sub(r"\s+", " ", str(r["content"]).lower()).strip()
            for r in self.store.query_all("SELECT content FROM tenant_memories WHERE tenant_id = ?", (eff_tid,))
        }
        created: list[dict[str, Any]] = []
        seen_snippets: set[str] = set()
        for pat, cat in _RULE_CUES:
            for m in pat.finditer(cleaned):
                snippet = m.group(1).strip(" \t\r\n,.;:，。；：")
                if len(snippet) < 8 or len(snippet) > 180:
                    continue
                if "```" in snippet or snippet.startswith("http"):
                    continue
                norm = re.sub(r"\s+", " ", snippet.lower()).strip()
                if norm in seen_snippets or norm in existing_norms:
                    continue
                seen_snippets.add(norm)
                title = snippet[:48] + ("…" if len(snippet) > 48 else "")
                rec = self.add_memory(
                    tenant_id=eff_tid,
                    category=cat,
                    title=title,
                    content=snippet,
                    confidence=0.82,
                    status=status,
                    source_session_id=session_id,
                    actor="auto_distill",
                )
                existing_norms.add(norm)
                created.append(rec)
                if len(created) >= 2:
                    return created
        return created
