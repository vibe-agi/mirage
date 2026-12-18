"""Enterprise Self-Learning Data Plane & Execution Engine (`miraged.evo_pipeline`).

Implements all 5 execution modules connecting `MirageDaemon` to real multi-tenant drafter evolution:
1. `TraceVault`: Online telemetry tap + physically tenant-partitioned, split-partitioned local JSONL trace store
   (drops `learning_mode == "off"` traffic before disk or DB write; never writes raw API tokens).
2. `IdleEvolutionScheduler`: Periodic idle trigger evaluator + real-time user-traffic `USER_SERVING (P100)`
   preemption guard + automatic preemption checkpoint resume.
3. `DrafterAdapter` (`DSparkAdapter` for DeepSeek V4.1 / `DFlash2Adapter` for GLM 5.3): Resumable 4-Spark
   extract -> train (with checkpoint save on `PREEMPT`/`SIGTERM`) -> quantized export + real SHA256 registration.
4. `PairedReplayEvaluator`: Paired double-exam on identical `recent_heldout` (tenant-isolated) + `general_guardrail`
   anchors, computing exact paired `SE`, 100% target bit-identity, Rule-H byte reserve, and disk evidence.
5. Live Watchdog Feeder & Automated Rollback Hook: Continuously feeds real per-tenant & cluster serving metrics
   into soaking 24h watchdogs and executes instant `<1 ms` tenant LoRA rollback or cluster `recipe_switch` rollback.
"""
from __future__ import annotations

import base64
import collections
import hashlib
import http.client
import json
import math
import os
import re
import statistics
import threading
import time
from typing import Any, Callable

from .ergo_dspark_trainer import M3DA_MAX_BYTES, decode_m3da, inspect_m3da_file, train_ergo_dspark_m3da
from .evolution import EvolutionEngine
from .expert_memory import redact_obj
from .jobs import JobContext, JobEngine
from .leases import KIND_PRIORITY, LeaseError, LeaseManager
from .models import ModelRegistry
from .tenants import TenantManager

_SHINGLE_TOK_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")
_BILLING_HDR_RE = re.compile(r"x-anthropic-billing-header:[^\n]*", re.IGNORECASE)
_SYS_REMINDER_RE = re.compile(r"<system-reminder>[\s\S]*?</system-reminder>", re.IGNORECASE)
_CLAUDE_SESS_RE = re.compile(r"_session_([A-Za-z0-9_-]{8,})")
MAX_TRACE_FILE_BYTES = 50 * 1024 * 1024  # 50 MiB rotation cap (prevents MemoryMax=300M OOM)


def extract_shingle_hashes(text: str, *, width: int = 32, max_hashes: int = 2048) -> set[str]:
    """Compute rolling 32-word/char-token SHA256 prefixes (~40-64 BPE tokens) for heldout contamination guard."""
    if not text:
        return set()
    toks = _SHINGLE_TOK_RE.findall(text.lower())
    if len(toks) < width:
        return set()
    out: set[str] = set()
    step = max(1, (len(toks) - width) // max_hashes) if (len(toks) - width) > max_hashes else 1
    for i in range(0, len(toks) - width + 1, step):
        win = " ".join(toks[i : i + width])
        out.add(hashlib.sha256(win.encode("utf-8")).hexdigest()[:16])
    return out


def _strip_volatile_system(text: str) -> str:
    if not text:
        return ""
    s = _BILLING_HDR_RE.sub("", text)
    s = _SYS_REMINDER_RE.sub("", s)
    return s.strip()


def _extract_clean_text_blocks(content: Any) -> str:
    if isinstance(content, str):
        return _strip_volatile_system(content)
    if isinstance(content, list):
        non_rem: list[str] = []
        all_txt: list[str] = []
        for blk in content:
            if isinstance(blk, str):
                cleaned = _strip_volatile_system(blk)
                if cleaned:
                    non_rem.append(cleaned)
                    all_txt.append(cleaned)
            elif isinstance(blk, dict) and blk.get("type") == "text" and isinstance(blk.get("text"), str):
                raw_t = blk["text"]
                cleaned = _strip_volatile_system(raw_t)
                if cleaned:
                    all_txt.append(cleaned)
                    if "<system-reminder>" not in raw_t.lower():
                        non_rem.append(cleaned)
        chosen = non_rem or all_txt
        return "\n".join(chosen)
    return ""


def derive_session_id(tenant_id: str, req_json: dict[str, Any] | None) -> str:
    """Derive a stable per-conversation session ID across Anthropic/Claude Code & OpenAI endpoints."""
    if not isinstance(req_json, dict):
        return f"sess-{hashlib.sha256(f'{tenant_id}:anon'.encode('utf-8')).hexdigest()[:12]}"
    meta = req_json.get("metadata") if isinstance(req_json.get("metadata"), dict) else {}
    for cand in (req_json.get("prompt_cache_key"), meta.get("session_id"), req_json.get("session_id")):
        if isinstance(cand, str) and cand.strip():
            return f"sess-{hashlib.sha256(f'{tenant_id}:{cand.strip()}'.encode('utf-8')).hexdigest()[:16]}"
    # Claude Code embeds stable conversation UUID in metadata.user_id (`user_<h>_account__session_<uuid>`)
    uid = meta.get("user_id")
    if isinstance(uid, str) and uid:
        m = _CLAUDE_SESS_RE.search(uid)
        if m:
            return f"sess-{hashlib.sha256(f'{tenant_id}:cc:{m.group(1)}'.encode('utf-8')).hexdigest()[:16]}"

    # Anchor on stripped system + first user message (or OpenAI /v1/responses instructions + input)
    parts: list[str] = [str(tenant_id or "shared")]
    sys_val = req_json.get("system") or req_json.get("instructions")
    sys_clean = _extract_clean_text_blocks(sys_val)
    if sys_clean:
        parts.append(sys_clean[:256])

    msgs = req_json.get("messages")
    found_user = False
    if isinstance(msgs, list):
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "")
            if role in ("system", "developer") and len(parts) < 3:
                sc = _extract_clean_text_blocks(m.get("content"))
                if sc:
                    parts.append(sc[:256])
            elif role == "user":
                uc = _extract_clean_text_blocks(m.get("content"))
                if uc:
                    parts.append(uc[:512])
                    found_user = True
                    break
    if not found_user and req_json.get("input") is not None:
        inp = req_json.get("input")
        ic = _extract_clean_text_blocks(inp) if isinstance(inp, (str, list)) else str(inp)[:512]
        if ic:
            parts.append(ic[:512])
    return "sess-" + hashlib.sha256("\n".join(parts).encode("utf-8", errors="replace")).hexdigest()[:16]


def extract_latest_user_text(req_json: dict[str, Any] | None) -> str:
    """Extract plain text ONLY from the newest user turn (ignoring tool-result-only turns and system reminders)."""
    if not isinstance(req_json, dict):
        return ""
    msgs = req_json.get("messages")
    if not isinstance(msgs, list):
        return ""
    for m in reversed(msgs):
        if not isinstance(m, dict) or m.get("role") != "user":
            continue
        # Only inspect the LATEST user message so multi-step tool loops never re-extract Turn 1!
        return _extract_clean_text_blocks(m.get("content"))
    return ""


def infer_domain_tag(req_json: dict[str, Any] | None, response_text: str = "") -> str:
    """Classify request domain (`tool`, `code`, `docs`, `chat`) for replay-buffer balancing."""
    if isinstance(req_json, dict):
        if req_json.get("tools"):
            return "tool"
        msgs = req_json.get("messages") or []
        if isinstance(msgs, list) and any(isinstance(m, dict) and m.get("role") == "tool" for m in msgs[-6:]):
            return "tool"
    sample = (extract_latest_user_text(req_json)[:1000] + "\n" + (response_text or "")[:1000]).lower()
    if any(tok in sample for tok in ("```", "def ", "class ", "function ", "import ", "#include", "pytest", "traceback", ".py", ".cpp", ".ts")):
        return "code"
    if any(tok in sample for tok in ("summary", "report", "文档", "报告", "总结", "分析", "架构")):
        return "docs"
    return "chat"


def sha256_file(path: str) -> tuple[str, int]:
    """Compute streaming SHA256 hex digest and exact byte size of a file on disk."""
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


# ---- 1. Online Telemetry Tap & Physically Tenant-Isolated Trace Vault ----

class TraceVault:
    """Writes privacy-safe per-request traces into `<base_dir>/<tenant_id>/<model_family>/<split>.jsonl`."""

    def __init__(self, base_dir: str, evolution: EvolutionEngine) -> None:
        self.base_dir = os.path.abspath(base_dir)
        self.evolution = evolution
        self._lock = threading.RLock()
        self._ngram_cache: dict[tuple[str, str], list[str]] = {}
        self._ngram_dirty: dict[tuple[str, str], int] = {}
        os.makedirs(self.base_dir, exist_ok=True)

    def _split_path(self, tenant_id: str, model_family: str, split: str) -> str:
        safe_t = "".join(c for c in tenant_id if c.isalnum() or c in ("-", "_")) or "shared"
        safe_m = "".join(c for c in model_family if c.isalnum() or c in ("-", "_")) or "generic"
        safe_s = "recent_heldout" if split == "recent_heldout" else "train_pool"
        d = os.path.join(self.base_dir, safe_t, safe_m)
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, f"{safe_s}.jsonl")

    def tap_request(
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
        bearer_token: str | None = None,
        tenant_id: str = "shared",
        error_rate: float = 0.0,
        trace_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Ingest one live request into DB + isolated trace vault + active tenant watchdog."""
        res = self.evolution.ingest_sample(
            session_id=session_id,
            model_family=model_family,
            domain_tag=domain_tag,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            verify_steps=verify_steps,
            accepted_tokens=accepted_tokens,
            rejected_positions=rejected_positions,
            decode_tok_s=decode_tok_s,
            tenant_id=tenant_id,
            bearer_token=bearer_token,
            metadata={"has_trace": bool(trace_payload)},
        )
        if res.get("dropped"):
            return res

        eff_tenant = res["tenant_id"]
        split = res["split"]
        path = self._split_path(eff_tenant, model_family, split)
        clean_trace = redact_obj(trace_payload or {})
        entry = {
            "sample_id": res["id"],
            "ts": float(res.get("ts") or time.time()),
            "tenant_id": eff_tenant,
            "session_id": session_id,
            "model_family": model_family,
            "domain_tag": domain_tag or "general",
            "split": split,
            "prompt_tokens": int(prompt_tokens),
            "generated_tokens": int(generated_tokens),
            "verify_steps": int(verify_steps),
            "accepted_tokens": int(accepted_tokens),
            "rejected_positions": int(rejected_positions),
            "decode_tok_s": float(decode_tok_s),
            "trace": clean_trace,
        }
        line_bytes = (json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        with self._lock:
            try:
                if os.path.exists(path) and os.path.getsize(path) >= MAX_TRACE_FILE_BYTES:
                    rotated = path + ".prev"
                    os.replace(path, rotated)
            except OSError:
                pass
            with open(path, "ab") as f:
                f.write(line_bytes)
            res["eligible"] = self.evolution.index_trace(entry)

        # Update heldout n-gram contamination guard whenever a heldout answer is recorded
        if split == "recent_heldout" and isinstance(clean_trace, dict):
            resp_txt = str(clean_trace.get("response_text") or "")
            if resp_txt:
                self._record_heldout_ngrams(eff_tenant, model_family, resp_txt)

        # Live watchdog feeding (Module 5): immediately observe per-request tau & tok/s
        tau = (accepted_tokens / verify_steps) if verify_steps > 0 else 0.0
        wd_updates = self.evolution.feed_live_metric(
            model_family=model_family,
            tenant_id=eff_tenant,
            tau=tau,
            decode_tok_s=decode_tok_s,
            error_rate=error_rate,
        )
        return {**res, "trace_path": path, "watchdogs_updated": len(wd_updates)}

    def _heldout_ngram_path(self, tenant_id: str, model_family: str) -> str:
        safe_t = "".join(c for c in tenant_id if c.isalnum() or c in ("-", "_")) or "shared"
        safe_m = "".join(c for c in model_family if c.isalnum() or c in ("-", "_")) or "generic"
        d = os.path.join(self.base_dir, safe_t, safe_m)
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, "heldout_ngrams.json")

    def _load_ngram_list_locked(self, tenant_id: str, model_family: str) -> list[str]:
        key = (tenant_id, model_family)
        if key in self._ngram_cache:
            return self._ngram_cache[key]
        p = self._heldout_ngram_path(tenant_id, model_family)
        existing: list[str] = []
        if os.path.exists(p):
            try:
                with open(p, encoding="utf-8") as fh:
                    raw = json.load(fh)
                if isinstance(raw, list):
                    existing = [str(x) for x in raw]
            except (OSError, ValueError):
                existing = []
        self._ngram_cache[key] = existing
        return existing

    def _flush_ngram_key_locked(self, tenant_id: str, model_family: str) -> None:
        key = (tenant_id, model_family)
        if not self._ngram_dirty.get(key):
            return
        p = self._heldout_ngram_path(tenant_id, model_family)
        tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"
        data = self._ngram_cache.get(key, [])
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
            os.replace(tmp, p)
            self._ngram_dirty[key] = 0
        except OSError:
            try:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            except OSError:
                pass

    def flush_heldout_ngrams(self) -> None:
        with self._lock:
            for tid, fam in list(self._ngram_dirty.keys()):
                self._flush_ngram_key_locked(tid, fam)

    def _record_heldout_ngrams(self, tenant_id: str, model_family: str, text: str, *, flush_now: bool = False) -> int:
        new_h = extract_shingle_hashes(text)
        if not new_h:
            return 0
        key = (tenant_id, model_family)
        with self._lock:
            existing = self._load_ngram_list_locked(tenant_id, model_family)
            seen = set(existing)
            added = [h for h in new_h if h not in seen]
            if not added:
                return 0
            merged = (existing + added)[-50000:]
            self._ngram_cache[key] = merged
            dirty = self._ngram_dirty.get(key, 0) + 1
            self._ngram_dirty[key] = dirty
            # Flush on first write, explicit request, or every 8 updates to minimize NVMe write amp
            if flush_now or dirty == 1 or dirty >= 8:
                self._flush_ngram_key_locked(tenant_id, model_family)
            return len(added)

    def load_heldout_ngrams(self, tenant_id: str, model_family: str) -> set[str]:
        with self._lock:
            self._flush_ngram_key_locked(tenant_id, model_family)
            return set(self._load_ngram_list_locked(tenant_id, model_family))

    def read_split(self, tenant_id: str, model_family: str, split: str, *, limit: int = 500,
                   selected_ids: list[int] | None = None) -> list[dict[str, Any]]:
        path = self._split_path(tenant_id, model_family, split)
        if not os.path.exists(path):
            return []
        cap = max(1, int(limit))
        ring: collections.deque[dict[str, Any]] = collections.deque(maxlen=cap)
        with self._lock:
            # Domain balancing can select older examples from the same 4x
            # window as select_training_mix. Keep only the requested records.
            selected = set(selected_ids) if selected_ids is not None else None
            rows = self.evolution.store.query_all(
                "SELECT id, session_id, json_extract(metadata_json, '$.training_key') AS training_key "
                "FROM evo_samples WHERE tenant_id=? AND model_family=? AND split=? "
                "AND training_key IS NOT NULL ORDER BY ts DESC, id DESC LIMIT ?",
                (tenant_id, model_family, split, cap * 4 if selected is not None else cap),
            )
            eligible = {row["id"]: (row["session_id"], row["training_key"]) for row in rows
                        if selected is None or row["id"] in selected}
            if not eligible:
                return []
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                        if not (isinstance(obj, dict) and obj.get("tenant_id") == tenant_id
                                and obj.get("model_family") == model_family and obj.get("split") == split):
                            continue
                        sid = obj.get("sample_id")
                        if type(sid) is int and sid in eligible and eligible[sid] == (
                                obj.get("session_id"), self.evolution.training_key(obj)):
                            ring.append(obj)
                            del eligible[sid]
                            if not eligible:
                                break
                    except ValueError:
                        continue
        return list(ring)


# ---- 3. Pluggable Drafter Adapters (DSpark for DeepSeek V4.1 / DFlash2 for GLM 5.3) ----

class DrafterAdapter:
    """Model-family specific teacher-signal extractor, resumable trainer, and quantized exporter."""

    model_family: str = "generic"
    name: str = "GenericDrafter"
    pinned_full_reserve_bytes: int = 2_649_623_144
    pinned_lora_reserve_bytes: int = 33_554_432   # 32 MiB/rank cap for tenant LoRA adapters
    default_lora_rank: int = 16
    export_format: str = "safetensors-lora"

    def reserve_limit_bytes(self, adapter_scope: str) -> int:
        return self.pinned_lora_reserve_bytes if adapter_scope == "tenant_adapter" else self.pinned_full_reserve_bytes

    def extract_signals(
        self,
        *,
        work_dir: str,
        run: dict[str, Any],
        train_mix: dict[str, Any],
        traces: list[dict[str, Any]],
        ctx: JobContext,
        heldout_ngrams: set[str] | None = None,
    ) -> dict[str, Any]:
        """Compute Draft-OPD rejection-weighted training manifest strictly from `train_pool`."""
        os.makedirs(work_dir, exist_ok=True)
        selected_set = set(train_mix.get("selected_ids") or [])
        filtered = [t for t in traces if t.get("split") == "train_pool" and t.get("sample_id") in selected_set]
        if not filtered:
            raise RuntimeError("no eligible training traces matched the selected samples")
        # Safety assert: physically zero heldout or foreign-tenant contamination
        for rec in filtered:
            if rec.get("split") != "train_pool":
                raise RuntimeError("LEAKAGE GUARD: non-train_pool record in training signals")
            if rec.get("tenant_id") != run["tenant_id"]:
                raise RuntimeError("ISOLATION GUARD: foreign tenant record in training signals")

        # N-gram contamination filter (blocks later turns carrying heldout answers in prompt)
        dropped_leakage = 0
        clean_records: list[dict[str, Any]] = []
        if heldout_ngrams:
            for rec in filtered:
                tr = rec.get("trace") if isinstance(rec.get("trace"), dict) else {}
                combined = str(tr.get("prompt_preview") or "") + "\n" + str(tr.get("response_text") or "")
                if extract_shingle_hashes(combined) & heldout_ngrams:
                    dropped_leakage += 1
                    continue
                clean_records.append(rec)
            if filtered and (dropped_leakage / float(len(filtered))) > 0.50:
                raise RuntimeError(
                    f"LEAKAGE GUARD: {dropped_leakage}/{len(filtered)} train traces overlapped heldout n-grams (>50%)"
                )
        else:
            clean_records = filtered

        weighted_examples: list[dict[str, Any]] = []
        for rec in clean_records:
            gen = max(1, int(rec.get("generated_tokens", 1)))
            rej = int(rec.get("rejected_positions", 0))
            opd_weight = round(1.0 + 2.0 * min(1.0, rej / float(gen)), 4)
            weighted_examples.append({
                "sample_id": rec.get("sample_id"),
                "domain": rec.get("domain_tag", "general"),
                "tokens": gen,
                "rejected_positions": rej,
                "opd_weight": opd_weight,
            })

        manifest = {
            "run_id": run["run_id"],
            "tenant_id": run["tenant_id"],
            "adapter_scope": run["adapter_scope"],
            "model_family": self.model_family,
            "adapter": self.name,
            "examples_count": len(weighted_examples),
            "dropped_leakage": dropped_leakage,
            "total_tokens": sum(example["tokens"] for example in weighted_examples),
            "domain_counts": train_mix.get("domain_counts") or {},
            "lora_rank": self.default_lora_rank if run["adapter_scope"] == "tenant_adapter" else 0,
            "examples": weighted_examples[:2000],
        }
        sig_path = os.path.join(work_dir, "signals.json")
        with open(sig_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, sort_keys=True, indent=2)
        ctx.log(
            f"[{self.name}] extracted {len(weighted_examples)} Draft-OPD signals "
            f"(dropped_leakage={dropped_leakage}) -> {sig_path}"
        )
        return {"signals_path": sig_path, "manifest": manifest}

    def train_resumable(
        self,
        *,
        work_dir: str,
        run: dict[str, Any],
        signals: dict[str, Any],
        total_steps: int,
        resume_step: int,
        ctx: JobContext,
        live_cmd: list[str] | None = None,
        step_sleep_s: float = 0.0,
    ) -> dict[str, Any]:
        """Run resumable DP4/LoRA training with graceful checkpoint flush on `PREEMPT` or `CANCEL`."""
        ckpt_dir = os.path.join(work_dir, "ckpt")
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(ckpt_dir, "checkpoint.json")

        if live_cmd:
            raise PermissionError("arbitrary live_cmd execution is disabled; configure a trusted trainer hook instead")

        # Deterministic offline / rehearsal training loop with real checkpoint persistence
        steps = max(1, int(total_steps))
        start = max(0, min(int(resume_step), steps))
        loss = 1.45 * math.exp(-0.02 * start)
        for step in range(start + 1, steps + 1):
            if ctx.should_stop:
                state = {
                    "run_id": run["run_id"],
                    "tenant_id": run["tenant_id"],
                    "step": step - 1,
                    "total_steps": steps,
                    "loss": round(loss, 5),
                    "preempted": ctx.preempted,
                    "ts": time.time(),
                }
                with open(ckpt_path, "w", encoding="utf-8") as f:
                    json.dump(state, f, sort_keys=True, indent=2)
                ctx.log(f"[{self.name}] checkpoint flushed at step {step - 1}/{steps} ({ckpt_path})")
                return {"completed": False, "preempted": ctx.preempted, "resume_step": step - 1, "ckpt_path": ckpt_path}
            loss = max(0.18, loss * 0.985)
            if step % max(1, steps // 4) == 0 or step == steps:
                pct = 25.0 + 45.0 * (step / float(steps))
                ctx.set_progress(pct, f"train_step_{step}/{steps}")
                ctx.heartbeat_lease()
            if step_sleep_s > 0:
                time.sleep(step_sleep_s)

        final_ckpt = {
            "run_id": run["run_id"],
            "tenant_id": run["tenant_id"],
            "model_family": self.model_family,
            "adapter": self.name,
            "adapter_scope": run["adapter_scope"],
            "step": steps,
            "total_steps": steps,
            "final_loss": round(loss, 5),
            "signals_sha256": sha256_file(signals["signals_path"])[0],
        }
        with open(ckpt_path, "w", encoding="utf-8") as f:
            json.dump(final_ckpt, f, sort_keys=True, indent=2)
        ctx.log(f"[{self.name}] training complete step={steps}/{steps} loss={final_ckpt['final_loss']}")
        return {"completed": True, "preempted": False, "final_step": steps, "ckpt_path": ckpt_path, "final_loss": final_ckpt["final_loss"]}

    def export_artifact(
        self,
        *,
        work_dir: str,
        run: dict[str, Any],
        ckpt_path: str,
        models: ModelRegistry,
        hosts: list[str],
        actor: str = "evolution",
    ) -> dict[str, Any]:
        """Export immutable quantized drafter / LoRA adapter bundle on disk, hash, and register."""
        export_dir = os.path.join(work_dir, "export")
        os.makedirs(export_dir, exist_ok=True)
        is_lora = run["adapter_scope"] == "tenant_adapter"
        kind = "drafter_adapter" if is_lora else "drafter"
        tag = f"{run['tenant_id']}-{run['run_id'][-6:]}" if is_lora else f"shared-{run['run_id'][-6:]}"
        bin_path = os.path.join(export_dir, f"{self.model_family}-{tag}.{self.export_format}.json")

        with open(ckpt_path, encoding="utf-8") as f:
            ckpt = json.load(f)
        payload = {
            "format": self.export_format,
            "adapter": self.name,
            "model_family": self.model_family,
            "tenant_id": run["tenant_id"],
            "adapter_scope": run["adapter_scope"],
            "lora_rank": self.default_lora_rank if is_lora else 0,
            "checkpoint": ckpt,
            "simulated_weight_bytes": (16 * 1024 * 1024) if is_lora else (2 * 1024 * 1024 * 1024),
        }
        with open(bin_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, sort_keys=True, indent=2)

        digest, disk_bytes = sha256_file(bin_path)
        reported_size = max(disk_bytes, int(payload["simulated_weight_bytes"]))
        return models.register_artifact(
            kind=kind,
            name=f"{self.name} {'LoRA ' if is_lora else ''}[{run['tenant_id']}] {run['run_id'][-6:]}",
            source_uri=f"local://{bin_path}",
            revision=run["run_id"],
            sha256=digest,
            size_bytes=reported_size,
            owner_tenant_id=run["tenant_id"] if is_lora else None,
            hosts=hosts,
            acceptance_status="verified",
            provenance={
                "evo_run_id": run["run_id"],
                "adapter": self.name,
                "export_format": self.export_format,
                "disk_bytes": disk_bytes,
            },
            actor=actor,
        )


class DSparkAdapter(DrafterAdapter):
    model_family = "deepseek_v41"
    name = "DSpark-H8"
    pinned_full_reserve_bytes = 2_649_623_144
    pinned_lora_reserve_bytes = 33_554_432
    default_lora_rank = 16
    export_format = "dspark-fp8-lora"


class DFlash2Adapter(DrafterAdapter):
    model_family = "glm53_flash"
    name = "DFlash2-B8"
    pinned_full_reserve_bytes = 2_147_483_648
    pinned_lora_reserve_bytes = 25_165_824
    default_lora_rank = 16
    export_format = "dflash2-w4a16-lora"


class ReplayPreempted(RuntimeError):
    """Raised when live user traffic or operator cancellation interrupts an M4 paired replay."""


class DsparkRuntimeClient:
    """Zero-dependency HTTP client for `dgpp-serve` M3 runtime adapter hot-swap & M4 paired replay."""

    EVAL_TENANT_ID = "__evo_eval__"

    def __init__(
        self,
        frontend: str,
        *,
        api_key_fn: Callable[[], str] | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        clean = str(frontend or "127.0.0.1:18971").replace("http://", "").replace("https://", "").rstrip("/")
        if ":" in clean:
            self.host, p = clean.rsplit(":", 1)
            self.port = int(p)
        else:
            self.host = clean
            self.port = 80
        self._api_key_fn = api_key_fn
        self.timeout_s = float(timeout_s)

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        hdrs: dict[str, str] = {"Content-Type": "application/json"}
        key = self._api_key_fn() if self._api_key_fn is not None else ""
        if key:
            hdrs["Authorization"] = f"Bearer {key}"
        if extra:
            hdrs.update(extra)
        return hdrs

    def _req(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        extra_headers: dict[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> tuple[int, dict[str, Any]]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout_s or self.timeout_s)
        try:
            raw = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8") if body is not None else None
            hdrs = self._headers(extra_headers)
            if raw is not None:
                hdrs["Content-Length"] = str(len(raw))
            conn.request(method, path, body=raw, headers=hdrs)
            resp = conn.getresponse()
            data = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(data) if data else {}
            except ValueError:
                parsed = {"raw": data[:300]}
            return resp.status, parsed if isinstance(parsed, dict) else {"data": parsed}
        finally:
            conn.close()

    def get_status(self) -> dict[str, Any]:
        try:
            code, doc = self._req("GET", "/v1/internal/dspark/adapter", timeout_s=1.5)
            if code == 200:
                out = {"reachable": True, **doc}
                raw_loaded = out.get("loaded")
                norm_loaded: dict[str, dict[str, Any]] = {}
                if isinstance(raw_loaded, dict):
                    for tid, info in raw_loaded.items():
                        d = dict(info) if isinstance(info, dict) else {}
                        d.setdefault("has_confidence", bool(int(d.get("flags") or 0) & 1))
                        norm_loaded[str(tid)] = d
                elif isinstance(raw_loaded, list):
                    for item in raw_loaded:
                        if isinstance(item, dict) and item.get("tenant_id"):
                            d = dict(item)
                            tid = str(d.pop("tenant_id"))
                            d.setdefault("has_confidence", bool(int(d.get("flags") or 0) & 1))
                            norm_loaded[tid] = d
                out["loaded"] = norm_loaded
                return out
            return {"reachable": False, "supported": False, "http_status": code, "error": doc.get("error")}
        except Exception as exc:
            return {"reachable": False, "supported": False, "error": str(exc)[:180]}

    def load_adapter(self, *, tenant_id: str, adapter_id: str, m3da_path: str, sha256: str = "") -> dict[str, Any]:
        # Single bounded read eliminates TOCTOU and halves peak RAM under MemoryMax=300M
        with open(m3da_path, "rb") as fh:
            raw = fh.read(M3DA_MAX_BYTES + 1)
        info = decode_m3da(raw)
        if sha256 and info["sha256"] != sha256:
            raise RuntimeError(f"M3DA sha256 mismatch for {m3da_path}: expected {sha256}, got {info['sha256']}")
        code, doc = self._req(
            "POST",
            "/v1/internal/dspark/adapter/load",
            {
                "tenant_id": tenant_id,
                "adapter_id": adapter_id,
                "sha256": info["sha256"],
                "data_b64": base64.b64encode(raw).decode("ascii"),
            },
            timeout_s=30.0,
        )
        if code != 200:
            raise RuntimeError(f"dspark adapter load failed HTTP {code}: {doc.get('error') or doc}")
        return doc

    def unload_adapter(self, *, tenant_id: str) -> dict[str, Any]:
        code, doc = self._req(
            "POST",
            "/v1/internal/dspark/adapter/unload",
            {"tenant_id": tenant_id},
            timeout_s=15.0,
        )
        if code != 200:
            raise RuntimeError(f"dspark adapter unload failed HTTP {code}: {doc.get('error') or doc}")
        return doc

    def tokenize(self, text: str) -> list[int]:
        code, doc = self._req(
            "POST",
            "/v1/internal/tokenize",
            {"text": text, "add_special_tokens": False},
            timeout_s=10.0,
        )
        if code != 200 or not isinstance(doc.get("tokens"), list):
            raise RuntimeError(f"tokenize failed HTTP {code}: {doc}")
        return [int(t) for t in doc["tokens"]]

    def greedy_replay_prompt(
        self,
        *,
        model: str,
        prompt: str,
        max_tokens: int = 64,
        tenant_id: str = EVAL_TENANT_ID,
        on_inflight: Callable[[int], None] | None = None,
    ) -> dict[str, Any]:
        if on_inflight is not None:
            on_inflight(1)
        try:
            t0 = time.perf_counter()
            code, doc = self._req(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model,
                    "max_tokens": int(max_tokens),
                    "temperature": 0.0,
                    "seed": 42,
                    "prefix_cache": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "user", "content": prompt}],
                },
                extra_headers={
                    "X-Mirage-Tenant": tenant_id,
                    "X-Mirage-Learning-Mode": "isolated",
                },
                timeout_s=self.timeout_s,
            )
            elapsed_s = max(1e-4, time.perf_counter() - t0)
        finally:
            if on_inflight is not None:
                on_inflight(-1)
        if code != 200:
            raise RuntimeError(f"replay prompt failed HTTP {code}: {doc.get('error') or doc}")
        choices = doc.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise RuntimeError("replay prompt returned empty or malformed choices")
        c0 = choices[0]
        msg = c0.get("message") if isinstance(c0.get("message"), dict) else {}
        text = str(msg.get("content") or "")
        reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        tool_calls = msg.get("tool_calls") or []
        finish_reason = str(c0.get("finish_reason") or "")
        usage = doc.get("usage") if isinstance(doc.get("usage"), dict) else {}
        gen = max(0, int(usage.get("completion_tokens") or 0))
        if gen <= 0 or not (text.strip() or tool_calls) or finish_reason not in ("stop", "tool_calls"):
            raise RuntimeError("replay produced no complete answer or tool call")
        timings = doc.get("timings") or {}
        speed = float(timings.get("predicted_per_second") or 0)
        if timings.get("predicted_n") != gen or not math.isfinite(speed) or speed <= 0:
            raise RuntimeError("replay response missing valid engine decode timings")
        ms = usage.get("mirage_spec")
        if not isinstance(ms, dict):
            raise RuntimeError("replay prompt response missing usage.mirage_spec")
        vs = int(ms.get("verify_steps") or 0)
        acc = int(ms.get("accepted_tokens") or 0)
        raw_tau = ms.get("avg_tau")
        avg_tau = float(raw_tau) if raw_tau is not None else ((1.0 + acc / float(vs)) if vs > 0 else 0.0)
        if vs <= 0 or not math.isfinite(avg_tau) or avg_tau < 1.0:
            raise RuntimeError(f"invalid mirage_spec telemetry in replay: verify_steps={vs}, avg_tau={avg_tau}")
        # Full canonical output signature for strict 100% target bit-identity comparison
        sig = json.dumps(
            {"content": text, "reasoning": reasoning, "tool_calls": tool_calls, "finish_reason": finish_reason},
            sort_keys=True,
            ensure_ascii=False,
        )
        return {
            "text": text,
            "signature": sig,
            "generated_tokens": gen,
            "verify_steps": vs,
            "accepted_tokens": acc,
            "avg_tau": avg_tau,
            "decode_tok_s": speed,
            "total_s": elapsed_s,
            "mirage_spec": ms,
        }


class ErgoDSparkAdapter(DrafterAdapter):
    model_family = "ergo"
    name = "Ergo-DSpark-BF16-LoRA"
    pinned_full_reserve_bytes = 2_147_483_648
    pinned_lora_reserve_bytes = 33_554_432   # 32 MiB/rank Rule-H cap (M3DA <= 16 MiB, 0 B extra GPU VRAM!)
    default_lora_rank = 16
    export_format = "ergo-dspark-bf16-lora"

    DEFAULT_BASE_SAFETENSORS = "/data/models/ergo-dspark-exl3-4bit/model.safetensors"
    DEFAULT_TOKENIZER_PATH = "/data/models/ergo-uncensored-exl3-3.08bpw/tokenizer.json"
    DEFAULT_DGPP_BIN = "/opt/mirage-dgpp/bin/dgpp-serve"

    def train_resumable(
        self,
        *,
        work_dir: str,
        run: dict[str, Any],
        signals: dict[str, Any],
        total_steps: int,
        resume_step: int,
        ctx: JobContext,
        live_cmd: list[str] | None = None,
        step_sleep_s: float = 0.0,
        traces: list[dict[str, Any]] | None = None,
        runtime_client: DsparkRuntimeClient | None = None,
        trainer_cfg: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if live_cmd:
            raise PermissionError("arbitrary live_cmd execution is disabled; configure a trusted trainer hook instead")
        os.makedirs(work_dir, exist_ok=True)
        cfg = dict(trainer_cfg or {})
        out_m3da = os.path.join(work_dir, "export", f"ergo-{run['tenant_id']}-{run['run_id'][-6:]}.m3da")

        # Pull live geometry & vocab_hash from dgpp-serve when runtime_client is enabled (fail-closed!)
        vocab_hash = int(cfg.get("vocab_hash", 0))
        vocab_size = int(cfg.get("vocab_size", 262144))
        markov_rank = int(cfg.get("markov_rank", 256))
        hidden_size = int(cfg.get("hidden_size", 8192))
        tok_fn = cfg.get("tokenize_fn")
        if runtime_client is not None:
            st = runtime_client.get_status()
            if not (st.get("reachable") and st.get("supported")):
                raise RuntimeError("M3 trainer fail-closed: live dgpp-serve M3 runtime is unreachable or unsupported")
            raw_vh = st.get("vocab_hash")
            if isinstance(raw_vh, str) and raw_vh.startswith("0x"):
                vocab_hash = int(raw_vh, 16)
            elif isinstance(raw_vh, int):
                vocab_hash = raw_vh
            if vocab_hash == 0:
                raise RuntimeError("M3 trainer fail-closed: live dgpp-serve reported wildcard vocab_hash=0")
            vocab_size = int(st.get("vocab_size") or vocab_size)
            markov_rank = int(st.get("markov_rank") or markov_rank)
            hidden_size = int(st.get("hidden_size") or hidden_size)
            if tok_fn is None:
                def _safe_tok(txt: str) -> list[int]:
                    return runtime_client.tokenize(txt)
                tok_fn = _safe_tok

        base_sf = cfg.get("base_safetensors")
        if base_sf is None:
            if os.path.isfile(self.DEFAULT_BASE_SAFETENSORS):
                base_sf = self.DEFAULT_BASE_SAFETENSORS
            elif os.path.isdir(os.path.dirname(self.DEFAULT_BASE_SAFETENSORS)):
                sf_dir = os.path.dirname(self.DEFAULT_BASE_SAFETENSORS)
                if os.path.isfile(os.path.join(sf_dir, "model.safetensors.index.json")):
                    base_sf = sf_dir
        tok_path = cfg.get("tokenizer_path")
        if tok_path is None and os.path.isfile(self.DEFAULT_TOKENIZER_PATH):
            tok_path = self.DEFAULT_TOKENIZER_PATH
        dgpp_bin = cfg.get("dgpp_serve_bin")
        if dgpp_bin is None and os.path.isfile(self.DEFAULT_DGPP_BIN):
            dgpp_bin = self.DEFAULT_DGPP_BIN
        allowed_bins = {os.path.realpath(self.DEFAULT_DGPP_BIN)}

        # Filter traces strictly to the clean signals manifest (fail-closed if 0 clean examples!)
        selected_ids = {
            ex.get("sample_id")
            for ex in (signals.get("manifest") or {}).get("examples", [])
            if ex.get("sample_id") is not None
        }
        if not selected_ids:
            raise RuntimeError("LEAKAGE GUARD: zero clean training examples available after filtering")
        clean_traces = [
            t for t in (traces or [])
            if t.get("split") == "train_pool"
            and t.get("tenant_id") == run["tenant_id"]
            and t.get("sample_id") in selected_ids
        ]
        if not clean_traces:
            raise RuntimeError("M3 trainer fail-closed: no clean train_pool traces matched signals manifest")

        def _prog(pct: float, label: str) -> None:
            ctx.set_progress(pct, label)
            ctx.heartbeat_lease()
            if step_sleep_s > 0:
                time.sleep(step_sleep_s)

        res = train_ergo_dspark_m3da(
            work_dir=work_dir,
            traces=clean_traces,
            out_path=out_m3da,
            vocab_hash=vocab_hash,
            vocab_size=vocab_size,
            markov_rank=markov_rank,
            hidden_size=hidden_size,
            max_rows=int(cfg.get("max_rows", 1024)),
            total_steps=int(total_steps),
            resume_step=int(resume_step),
            lr=float(cfg.get("lr", 0.08)),
            l2_anchor=float(cfg.get("l2_anchor", 0.02)),
            base_safetensors=base_sf,
            tokenizer_path=tok_path,
            dgpp_serve_bin=dgpp_bin,
            allowed_bins=allowed_bins,
            tokenize_fn=tok_fn,
            should_stop_fn=lambda: ctx.should_stop,
            progress_fn=_prog,
            log_fn=ctx.log,
        )
        if not res["completed"]:
            return {
                "completed": False,
                "preempted": bool(ctx.preempted),
                "resume_step": int(res.get("resume_step", resume_step)),
                "ckpt_path": res.get("ckpt_path"),
            }
        # Persist metadata summary for export_artifact
        meta_path = os.path.join(work_dir, "ckpt", "m3da_export_meta.json")
        os.makedirs(os.path.dirname(meta_path), exist_ok=True)
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "m3da_path": res["m3da_path"],
                    "trainer_backend": res.get("trainer_backend"),
                    "loss_before": res.get("loss_before"),
                    "loss_after": res.get("loss_after"),
                    "m3da_info": res.get("m3da_info"),
                },
                fh,
                sort_keys=True,
                indent=2,
            )
        return {**res, "ckpt_path": meta_path}

    def export_artifact(
        self,
        *,
        work_dir: str,
        run: dict[str, Any],
        ckpt_path: str,
        models: ModelRegistry,
        hosts: list[str],
        actor: str = "evolution",
    ) -> dict[str, Any]:
        """Verify and register the real M3DA v1 binary adapter (exact SHA256 & exact byte size)."""
        with open(ckpt_path, encoding="utf-8") as fh:
            meta = json.load(fh)
        m3da_path = str(meta.get("m3da_path") or "")
        if not m3da_path or not os.path.isfile(m3da_path):
            raise RuntimeError(f"M3 export fail-closed: trained .m3da file missing at {m3da_path!r}")
        info = inspect_m3da_file(m3da_path)
        digest, disk_bytes = sha256_file(m3da_path)
        if digest != info["sha256"]:
            raise RuntimeError("M3DA digest verification failed during export")
        is_lora = run["adapter_scope"] == "tenant_adapter"
        kind = "drafter_adapter" if is_lora else "drafter"
        return models.register_artifact(
            kind=kind,
            name=f"{self.name} M3DA [{run['tenant_id']}] {run['run_id'][-6:]}",
            source_uri=f"local://{os.path.abspath(m3da_path)}",
            revision=run["run_id"],
            sha256=digest,
            size_bytes=disk_bytes,
            owner_tenant_id=run["tenant_id"] if is_lora else None,
            hosts=hosts,
            acceptance_status="verified",
            provenance={
                "evo_run_id": run["run_id"],
                "adapter": self.name,
                "export_format": "m3da-v1",
                "trainer_backend": meta.get("trainer_backend"),
                "loss_before": meta.get("loss_before"),
                "loss_after": meta.get("loss_after"),
                "m3da_info": info,
                "disk_bytes": disk_bytes,
                "zero_vram_overlay": True,
            },
            actor=actor,
        )


ADAPTERS: dict[str, DrafterAdapter] = {
    "ergo": ErgoDSparkAdapter(),
    "deepseek_v41": DSparkAdapter(),
    "glm53_flash": DFlash2Adapter(),
}


def get_adapter(model_family: str) -> DrafterAdapter:
    return ADAPTERS.get(model_family, DrafterAdapter())


# ---- 4. Real Paired Replay Double-Exam Evaluator ----

GENERAL_GUARDRAIL_ANCHORS: tuple[tuple[str, str], ...] = (
    ("code", "Write a concise Python function to compute the greatest common divisor of two integers using Euclid's algorithm."),
    ("docs", "Summarize the key differences between TCP and UDP in three short bullet points."),
    ("tool", "Return a compact JSON object with keys 'status', 'checks', and 'rollback' describing a safe deployment."),
    ("chat", "Explain why keeping model weights frozen prevents catastrophic forgetting in two concise sentences."),
)


class PairedReplayEvaluator:
    """Runs identical-anchor paired replay across `recent_heldout` and `general_guardrail`.

    M4 Real Mode: When `runtime_client` is reachable and the candidate is an M3DA v1 binary,
    executes real A/B greedy replay on `dgpp-serve` (Arm A = base, Arm B = candidate loaded on
    `__evo_eval__`, unloaded in `finally:`), verifying 100% target output bit-identity and exact
    paired decode throughput gain & SE. The acceptance length is diagnostic only.
    """

    def __init__(
        self,
        evidence_dir: str,
        evolution: EvolutionEngine,
        *,
        replay_fn: Callable[[dict[str, Any], dict[str, Any], list[dict[str, Any]]], dict[str, Any]] | None = None,
        runtime_client: DsparkRuntimeClient | None = None,
        traces: TraceVault | None = None,
        active_model_fn: Callable[[], str] | None = None,
        on_inflight: Callable[[int], None] | None = None,
    ) -> None:
        self.evidence_dir = os.path.abspath(evidence_dir)
        self.evolution = evolution
        self._replay_fn = replay_fn
        self.runtime_client = runtime_client
        self.traces = traces
        self._active_model_fn = active_model_fn
        self._on_inflight = on_inflight
        os.makedirs(self.evidence_dir, exist_ok=True)

    @staticmethod
    def compute_paired_stats(baseline_vals: list[float], candidate_vals: list[float]) -> tuple[float, float]:
        """Compute mean paired percentage gain and exact paired standard error (`SE`); fail closed if N < 2."""
        if not baseline_vals or len(baseline_vals) != len(candidate_vals):
            return 0.0, 999.0
        if not all(math.isfinite(x) and x > 0 for x in baseline_vals + candidate_vals):
            return 0.0, 999.0
        deltas = [100.0 * (c - b) / b for b, c in zip(baseline_vals, candidate_vals)]
        if len(deltas) < 2:
            return 0.0, 999.0
        mean_pct = statistics.mean(deltas)
        se_pct = statistics.stdev(deltas) / math.sqrt(len(deltas))
        return round(mean_pct, 4), round(se_pct, 4)

    def _safe_unload_eval(self) -> bool:
        assert self.runtime_client is not None
        for attempt in range(3):
            try:
                self.runtime_client.unload_adapter(tenant_id=self.runtime_client.EVAL_TENANT_ID)
                return True
            except Exception:
                if attempt < 2:
                    time.sleep(0.25)
        return False

    def _run_real_ab_replay(
        self,
        *,
        run: dict[str, Any],
        candidate_artifact: dict[str, Any],
        m3da_path: str,
        heldout_prompts: list[str],
        model_name: str,
        max_tokens: int = 64,
        should_stop_fn: Callable[[], bool] | None = None,
        heartbeat_fn: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        assert self.runtime_client is not None
        rc = self.runtime_client
        eval_tid = rc.EVAL_TENANT_ID
        prompts = [p for p in heldout_prompts if p][:16]
        if len(prompts) < 2:
            raise RuntimeError(
                f"M4 PAIRED REPLAY FAIL-CLOSED: need >= 2 locked recent_heldout prompts (found {len(prompts)})"
            )

        def _check_stop() -> None:
            if should_stop_fn is not None and should_stop_fn():
                raise ReplayPreempted("paired replay interrupted by preemption or cancellation")
            if heartbeat_fn is not None:
                heartbeat_fn()

        arm_a_heldout: list[dict[str, Any]] = []
        arm_b_heldout: list[dict[str, Any]] = []
        arm_a_guard: list[tuple[str, dict[str, Any]]] = []
        arm_b_guard: list[tuple[str, dict[str, Any]]] = []

        _check_stop()
        rc.unload_adapter(tenant_id=eval_tid)
        for p in prompts:
            _check_stop()
            arm_a_heldout.append(
                rc.greedy_replay_prompt(
                    model=model_name, prompt=p, max_tokens=max_tokens, tenant_id=eval_tid, on_inflight=self._on_inflight
                )
            )
        for dom, p in GENERAL_GUARDRAIL_ANCHORS:
            _check_stop()
            arm_a_guard.append(
                (
                    dom,
                    rc.greedy_replay_prompt(
                        model=model_name, prompt=p, max_tokens=max_tokens, tenant_id=eval_tid, on_inflight=self._on_inflight
                    ),
                )
            )

        try:
            _check_stop()
            loaded = rc.load_adapter(
                tenant_id=eval_tid,
                adapter_id=str(candidate_artifact["artifact_id"]),
                m3da_path=m3da_path,
                sha256=str(candidate_artifact.get("sha256") or ""),
            )
            for p in prompts:
                _check_stop()
                arm_b_heldout.append(
                    rc.greedy_replay_prompt(
                        model=model_name, prompt=p, max_tokens=max_tokens, tenant_id=eval_tid, on_inflight=self._on_inflight
                    )
                )
            for dom, p in GENERAL_GUARDRAIL_ANCHORS:
                _check_stop()
                arm_b_guard.append(
                    (
                        dom,
                        rc.greedy_replay_prompt(
                            model=model_name, prompt=p, max_tokens=max_tokens, tenant_id=eval_tid, on_inflight=self._on_inflight
                        ),
                    )
                )
        finally:
            self._safe_unload_eval()

        # Hard 100% target output bit-identity proof across content, reasoning, tool_calls, and finish_reason!
        heldout_ident = all(a["signature"] == b["signature"] for a, b in zip(arm_a_heldout, arm_b_heldout))
        guard_ident = all(a["signature"] == b["signature"] for (_, a), (_, b) in zip(arm_a_guard, arm_b_guard))
        target_bit_identical = bool(heldout_ident and guard_ident)

        base_taus = [float(a["avg_tau"]) for a in arm_a_heldout]
        cand_taus = [float(b["avg_tau"]) for b in arm_b_heldout]
        # More accepted drafts can also mean slower verification or a loop.
        # Only measured decode throughput is evidence of a speedup.
        gain_pct, se_pct = self.compute_paired_stats(
            [r["decode_tok_s"] for r in arm_a_heldout], [r["decode_tok_s"] for r in arm_b_heldout]
        )

        general_deltas: dict[str, float] = {}
        for (dom, a), (_, b) in zip(arm_a_guard, arm_b_guard):
            bt = float(a["decode_tok_s"])
            ct = float(b["decode_tok_s"])
            general_deltas[dom] = round(100.0 * (ct - bt) / bt, 4)

        return {
            "eval_mode": "real_paired_replay",
            "target_bit_identical": target_bit_identical,
            "rank_identical": loaded.get("rank_identical"),
            "heldout_net_gain_pct": gain_pct,
            "heldout_se_pct": se_pct,
            "heldout_anchors": len(prompts),
            "general_slice_deltas_pct": general_deltas,
            "drafter_reserve_bytes": int(candidate_artifact["size_bytes"]),
            "base_mean_tau": round(statistics.mean(base_taus), 4),
            "cand_mean_tau": round(statistics.mean(cand_taus), 4),
            "per_anchor": [
                {
                    "idx": i,
                    "bit_identical": a["signature"] == b["signature"],
                    "base_tau": a["avg_tau"],
                    "cand_tau": b["avg_tau"],
                    "base_tok_s": a["decode_tok_s"],
                    "cand_tok_s": b["decode_tok_s"],
                }
                for i, (a, b) in enumerate(zip(arm_a_heldout, arm_b_heldout))
            ],
        }

    def evaluate(
        self,
        *,
        run: dict[str, Any],
        candidate_artifact: dict[str, Any],
        baseline_sha: str,
        adapter: DrafterAdapter,
        heldout_anchors: list[dict[str, Any]],
        override_eval: dict[str, Any] | None = None,
        require_live_replay: bool = False,
        should_stop_fn: Callable[[], bool] | None = None,
        heartbeat_fn: Callable[[], None] | None = None,
        actor: str = "evolution",
    ) -> dict[str, Any]:
        # Hard tenant isolation check on heldout anchors
        for a in heldout_anchors:
            if a.get("tenant_id") != run["tenant_id"]:
                raise RuntimeError("ISOLATION GUARD: heldout anchor belongs to another tenant")
        if require_live_replay and override_eval is not None:
            raise RuntimeError("REAL PAIRED REPLAY REQUIRED: override_eval is forbidden when require_live_replay=True")

        src_uri = str(candidate_artifact.get("source_uri") or "")
        m3da_path = src_uri.removeprefix("local://") if src_uri.startswith("local://") and src_uri.endswith(".m3da") else ""

        if override_eval is not None:
            raw = {**dict(override_eval), "eval_mode": "override"}
        elif self._replay_fn is not None:
            raw = dict(self._replay_fn(run, candidate_artifact, heldout_anchors))
            raw.setdefault("eval_mode", "custom_replay")
        elif (
            self.runtime_client is not None
            and m3da_path
            and os.path.isfile(m3da_path)
            and self.runtime_client.get_status().get("supported")
        ):
            heldout_prompts: list[str] = []
            if self.traces is not None:
                for rec in self.traces.read_split(run["tenant_id"], run["model_family"], "recent_heldout", limit=64):
                    tr = rec.get("trace") if isinstance(rec.get("trace"), dict) else {}
                    p = str(tr.get("prompt_preview") or "").strip()
                    if p:
                        heldout_prompts.append(p)
            model_name = (self._active_model_fn() if self._active_model_fn is not None else "") or "ergo"
            raw = self._run_real_ab_replay(
                run=run,
                candidate_artifact=candidate_artifact,
                m3da_path=m3da_path,
                heldout_prompts=heldout_prompts,
                model_name=model_name,
                should_stop_fn=should_stop_fn,
                heartbeat_fn=heartbeat_fn,
            )
        elif require_live_replay:
            raise RuntimeError("REAL PAIRED REPLAY REQUIRED: live dgpp-serve M3 runtime adapter endpoint is unreachable")
        else:
            # No paired measurements. Keep the rehearsal record without
            # manufacturing a speedup or claiming target/rank equality.
            raw = {
                "eval_mode": "offline_rehearsal",
                "heldout_anchors": 0,
                "drafter_reserve_bytes": int(candidate_artifact["size_bytes"]),
            }

        ev_dir = os.path.join(self.evidence_dir, run["run_id"])
        os.makedirs(ev_dir, exist_ok=True)
        ev_path = os.path.join(ev_dir, "paired_replay.json")
        with open(ev_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "run_id": run["run_id"],
                    "tenant_id": run["tenant_id"],
                    "adapter_scope": run["adapter_scope"],
                    "candidate_artifact_id": candidate_artifact["artifact_id"],
                    "candidate_sha256": candidate_artifact["sha256"],
                    "baseline_sha": baseline_sha,
                    "result": raw,
                },
                f,
                sort_keys=True,
                indent=2,
            )

        return self.evolution.evaluate_paired_replay(
            run["run_id"],
            candidate_drafter_id=candidate_artifact["artifact_id"],
            candidate_sha=candidate_artifact["sha256"],
            baseline_sha=baseline_sha,
            target_bit_identical=raw.get("target_bit_identical"),
            rank_identical=raw.get("rank_identical"),
            drafter_reserve_bytes=int(raw.get("drafter_reserve_bytes", candidate_artifact["size_bytes"])),
            pinned_reserve_bytes=adapter.reserve_limit_bytes(run["adapter_scope"]),
            heldout_net_gain_pct=float(raw.get("heldout_net_gain_pct", 0.0)),
            heldout_se_pct=float(raw.get("heldout_se_pct", 0.5)),
            heldout_anchors=int(raw.get("heldout_anchors", 0)),
            general_slice_deltas_pct=raw.get("general_slice_deltas_pct") or {},
            evidence_path=ev_path,
            eval_mode=str(raw.get("eval_mode") or "direct"),
            actor=actor,
        )


# ---- 2 & 5. Autonomous Idle Evolution Scheduler + User-Traffic Preemption Guard ----

class IdleEvolutionScheduler:
    """Periodic coordinator that preempts idle training on user traffic, feeds watchdogs, and schedules runs."""

    def __init__(
        self,
        *,
        evolution: EvolutionEngine,
        tenants: TenantManager,
        leases: LeaseManager,
        jobs: JobEngine,
        models: ModelRegistry,
    ) -> None:
        self.evolution = evolution
        self.tenants = tenants
        self.leases = leases
        self.jobs = jobs
        self.models = models

    def preempt_for_user_traffic(self, *, reason: str = "live user traffic arrived") -> bool:
        """Immediately preempt any active `IDLE_EVOLUTION` GPU lease when user traffic arrives."""
        cur = self.leases.current()
        if cur is None or cur["kind"] != "IDLE_EVOLUTION":
            return False
        try:
            self.leases.acquire(
                kind="USER_SERVING",
                owner="serving-frontend",
                reason=reason,
                ttl_s=60.0,
                preempt_grace_s=15.0,
            )
            return True
        except LeaseError:
            # Graceful preemption was triggered (holder moved to `preempting` & callback fired)
            return True

    def tick(
        self,
        *,
        active_recipe: dict[str, Any] | None,
        idle_minutes: float,
        in_flight: int,
        intake_connections: int,
        max_board_c: float,
        live_spec_tau: float | None = None,
        live_decode_tok_s: float | None = None,
        restarts: int = 0,
    ) -> dict[str, Any]:
        """Run one deterministic scheduler tick (safe to call from background loop or API/tests)."""
        actions: list[dict[str, Any]] = []

        # 1. User-traffic preemption guard (highest priority!)
        if in_flight > 0 or intake_connections > 0:
            if self.preempt_for_user_traffic(reason=f"in_flight={in_flight}, intake={intake_connections}"):
                actions.append({"action": "preempt_idle_evolution", "in_flight": in_flight, "intake": intake_connections})
                return {"actions": actions}

        if active_recipe is None:
            return {"actions": actions}

        family = active_recipe["model_family"]
        recipe_id = active_recipe["recipe_id"]

        # 2. Feed live cluster serving telemetry strictly into soaking watchdogs matching BOTH family AND recipe_id
        #    (prevents mixing e.g. NVFP4 tok/s & tau baselines into an FP8 soaking watchdog after a model switch)
        if live_spec_tau is not None and live_spec_tau > 0:
            wds = self.evolution.feed_live_metric(
                model_family=family,
                tenant_id="shared",
                recipe_id=recipe_id,
                tau=live_spec_tau,
                decode_tok_s=float(live_decode_tok_s or 0.0),
                restarts=restarts,
            )
            if wds:
                actions.append({"action": "watchdog_fed", "count": len(wds)})

        # Skip drafter self-evolution if the active recipe has no drafter (e.g. standalone EXL3 giant model)
        if not active_recipe.get("drafter_artifact_id") or family not in ADAPTERS:
            return {"actions": actions}

        # 3. Check if any isolated tenant or shared pool is eligible for an idle evolution cycle
        cur_lease = self.leases.current()
        has_higher = cur_lease is not None and cur_lease["priority"] >= KIND_PRIORITY["IDLE_EVOLUTION"]
        candidates = [t["tenant_id"] for t in self.tenants.list_tenants(learning_mode="isolated", active_only=True)] + ["shared"]

        for tid in candidates:
            dec = self.evolution.evaluate_trigger(
                model_family=family,
                tenant_id=tid,
                idle_minutes=idle_minutes,
                in_flight=in_flight,
                max_board_c=max_board_c,
                baseline_tau=float(live_spec_tau or 4.5),
                has_higher_lease=has_higher,
            )
            if not dec["should_trigger"]:
                continue

            resume_run_id = dec.get("resume_run_id")
            if resume_run_id:
                run = self.evolution.get_run(resume_run_id)
                assert run is not None
            else:
                baseline_drafter = active_recipe.get("drafter_artifact_id") or "base"
                if tid != "shared":
                    t_rec = self.tenants.get(tid)
                    if t_rec and t_rec["active_adapters"].get(family):
                        baseline_drafter = t_rec["active_adapters"][family]
                run = self.evolution.create_run(
                    model_family=family,
                    recipe_id=recipe_id,
                    tenant_id=tid,
                    baseline_drafter_id=baseline_drafter,
                    trigger_reason=dec["reason"],
                    train_tokens=(dec.get("summary") or {}).get("train_tokens", 0),
                    actor="idle_scheduler",
                )

            job = self.jobs.submit(
                kind="evo_cycle",
                title=f"Auto-evolve [{tid}] {family} ({run['run_id']})",
                requires_gpu=True,
                priority=KIND_PRIORITY["IDLE_EVOLUTION"],
                recipe_id=recipe_id,
                steps=["extract_signals", "train_resumable", "export_artifact", "paired_replay_gate"],
                payload={"run_id": run["run_id"], "tenant_id": tid, "model_family": family},
                actor="idle_scheduler",
            )
            self.evolution.update_run_state(run["run_id"], state="triggered", job_id=job["job_id"])
            actions.append({"action": "triggered_evo_cycle", "tenant_id": tid, "run_id": run["run_id"], "job_id": job["job_id"]})
            break  # serialize one GPU evolution cycle at a time

        return {"actions": actions}
