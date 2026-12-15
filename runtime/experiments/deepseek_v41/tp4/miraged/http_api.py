"""Clean unified HTTP + SSE API & Studio UI server for `miraged`.

Single orthogonal REST + SSE surface under `/api/*`, plus static Mirage Studio SPA under `/`.
Write guard: `Content-Type: application/json` + `X-Mirage-Control: 1`, body <= 64 KiB, no CORS/OPTIONS.
"""
from __future__ import annotations

import http.server
import json
import mimetypes
import os
import time
import urllib.parse
from typing import Any

from .daemon import MirageDaemon
from .evolution import EvolutionError
from .exl3 import Exl3Error, estimate_giant_model_fit, inspect_exl3_dir
from .exl3_repack import Exl3RepackError
from .expert_memory import ExpertMemoryError
from .gates import GateError
from .jobs import JobError
from .leases import KIND_PRIORITY, LeaseError
from .models import ModelRegistryError
from .tenants import TenantError

CONTROL_HEADER = "X-Mirage-Control"
MAX_BODY_BYTES = 65536
MAX_LARGE_BODY_BYTES = 2 * 1024 * 1024  # 2 MiB cap for 63x256 router-stats ingest & log import
_LARGE_BODY_PATHS = frozenset({"/api/router-stats/ingest", "/api/router-stats/import-logs"})
UI_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui")


def make_handler(daemon: MirageDaemon):
    class MirageHTTPHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_file(self, path: str) -> None:
            real = os.path.realpath(path)
            if not real.startswith(os.path.realpath(UI_DIR) + os.sep) or not os.path.isfile(real):
                return self._send_json(404, {"error": "not found"})
            with open(real, "rb") as f:
                raw = f.read()
            ctype, _ = mimetypes.guess_type(real)
            self.send_response(200)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self, *, max_bytes: int = MAX_BODY_BYTES) -> tuple[int | None, dict[str, Any] | None]:
            if self.headers.get(CONTROL_HEADER) != "1":
                return 403, {"error": f"missing {CONTROL_HEADER}: 1 header"}
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                return 415, {"error": "Content-Type must be application/json"}
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                return 400, {"error": "invalid Content-Length"}
            if length < 0 or length > max_bytes:
                return 413, {"error": f"request body exceeds {max_bytes} bytes"}
            if length == 0:
                return None, {}
            try:
                data = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                return 400, {"error": f"invalid JSON: {exc}"}
            if not isinstance(data, dict):
                return 400, {"error": "JSON body must be an object"}
            return None, data

        def _serve_sse(self, query: dict[str, list[str]]) -> None:
            raw_since = (query.get("since") or [self.headers.get("Last-Event-ID") or "0"])[0]
            try:
                last_seq = max(0, int(raw_since))
            except ValueError:
                return self._send_json(400, {"error": "invalid since / Last-Event-ID"})
            once = (query.get("once") or ["0"])[0] == "1"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close" if once else "keep-alive")
            self.end_headers()
            try:
                self.wfile.write(b": connected\n\n")
                self.wfile.flush()
                while not daemon._stop.is_set():
                    events = daemon.events.wait_next(last_seq, timeout_s=1.0 if once else 2.0)
                    if not events:
                        self.wfile.write(b": heartbeat\n\n")
                        self.wfile.flush()
                        if once:
                            return
                        continue
                    for ev in events:
                        last_seq = ev["seq"]
                        frame = (
                            f"id: {ev['seq']}\n"
                            f"event: {ev['type']}\n"
                            f"data: {json.dumps(ev['data'], separators=(',', ':'))}\n\n"
                        ).encode("utf-8")
                        self.wfile.write(frame)
                    self.wfile.flush()
                    if once:
                        return
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        def do_OPTIONS(self) -> None:
            self._send_json(405, {"error": "OPTIONS not allowed"})

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)
            if not path.startswith("/api/"):
                rel = "index.html" if path in ("/", "/index.html") else path.lstrip("/")
                return self._send_file(os.path.join(UI_DIR, rel))
            if path == "/api/events":
                return self._serve_sse(query)
            self._dispatch("GET", path, query, {})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            cap = MAX_LARGE_BODY_BYTES if parsed.path in _LARGE_BODY_PATHS else MAX_BODY_BYTES
            err, body = self._read_json(max_bytes=cap)
            if err is not None:
                return self._send_json(err, body)
            assert body is not None
            self._dispatch("POST", parsed.path, urllib.parse.parse_qs(parsed.query), body)

        def do_PUT(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            err, body = self._read_json()
            if err is not None:
                return self._send_json(err, body)
            assert body is not None
            self._dispatch("PUT", parsed.path, urllib.parse.parse_qs(parsed.query), body)

        def do_DELETE(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            if self.headers.get(CONTROL_HEADER) != "1":
                return self._send_json(403, {"error": f"missing {CONTROL_HEADER}: 1 header"})
            body: dict[str, Any] = {}
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                return self._send_json(400, {"error": "invalid Content-Length"})
            if length < 0 or length > MAX_BODY_BYTES:
                return self._send_json(413, {"error": f"request body exceeds {MAX_BODY_BYTES} bytes"})
            if length > 0:
                err, parsed_body = self._read_json()
                if err is not None:
                    return self._send_json(err, parsed_body)
                assert parsed_body is not None
                body = parsed_body
            self._dispatch("DELETE", parsed.path, urllib.parse.parse_qs(parsed.query), body)

        def _dispatch(self, method: str, path: str, query: dict[str, list[str]], body: dict[str, Any]) -> None:
            try:
                code, resp = self._route(method, path, query, body)
                self._send_json(code, resp)
            except (LeaseError, ModelRegistryError, JobError, GateError, EvolutionError, TenantError, Exl3Error, ExpertMemoryError) as exc:
                extra = {"holder": exc.holder} if isinstance(exc, LeaseError) and exc.holder else {}
                self._send_json(exc.status_code, {"error": str(exc), **extra})
            except PermissionError as exc:
                self._send_json(403, {"error": str(exc)})
            except (KeyError, FileNotFoundError) as exc:
                self._send_json(404, {"error": str(exc)})
            except (ValueError, TypeError, OverflowError, Exl3RepackError) as exc:
                self._send_json(400, {"error": str(exc)})
            except RuntimeError as exc:
                self._send_json(409, {"error": str(exc)})

        def _route(self, method: str, path: str, query: dict[str, list[str]], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            # --- Overview & Telemetry ---
            if method == "GET" and path == "/api/overview":
                return 200, daemon.overview()

            if method == "GET" and path == "/api/telemetry/names":
                prefix = (query.get("prefix") or [""])[0]
                return 200, {"names": daemon.store.list_series_names(prefix)}

            if method == "GET" and path == "/api/telemetry/series":
                names = [n for n in (query.get("names") or [""])[0].split(",") if n]
                now = time.time()
                t_to = float((query.get("to") or [str(now)])[0])
                t_from = float((query.get("from") or [str(t_to - 3600)])[0])
                points = int((query.get("points") or ["400"])[0])
                return 200, {"series": daemon.store.query_series(names, t_from, t_to, max_points=points)}

            if method == "GET" and path == "/api/telemetry/requests":
                limit = int((query.get("limit") or ["50"])[0])
                tenant_id = (query.get("tenant_id") or [""])[0] or None
                recipe_id = (query.get("recipe_id") or [""])[0] or None
                return 200, {"requests": daemon.store.recent_requests(limit=limit, tenant_id=tenant_id, recipe_id=recipe_id)}

            if method == "GET" and path == "/api/telemetry/tokens":
                hours = float((query.get("hours") or ["24"])[0])
                since = time.time() - hours * 3600.0
                return 200, {"hours": hours, "tokens": daemon.store.token_summary(since)}

            if method == "GET" and path == "/api/settings/disk":
                return 200, {"disk_endurance": daemon.store.disk_endurance_status()}

            if method == "PUT" and path == "/api/settings/disk":
                status = daemon.store.set_disk_write_level(body.get("level", ""))
                daemon.store.audit(
                    actor=body.get("actor", "operator"),
                    action="disk_write_level_set",
                    resource_kind="settings",
                    resource_id="disk_write_level",
                    outcome=status["level"],
                    detail={"level": status["level"]},
                )
                return 200, {"disk_endurance": status}

            if method == "GET" and path == "/api/kv-cache":
                refresh = (query.get("refresh") or ["0"])[0] == "1"
                return 200, {"kv_cache": daemon.kv_cache_status(refresh=refresh)}

            if method == "POST" and path == "/api/kv-cache/maintenance-restart":
                job = daemon.maintenance_restart_kv(
                    force=bool(body.get("force", False)),
                    auto_cleanup=bool(body.get("auto_cleanup", False)),
                    actor=str(body.get("actor") or "operator"),
                )
                return 202, {"job": job}

            if method == "POST" and path == "/api/kv-cache/cleanup":
                res = daemon.cleanup_kv_cache(
                    include_active=bool(body.get("include_active", False)),
                    actor=str(body.get("actor") or "operator"),
                )
                return 200, res

            if method == "GET" and path == "/api/aliases":
                return 200, {
                    "aliases": daemon.list_model_aliases(),
                    "active_recipe_id": daemon.active_recipe_id(),
                }

            if method == "POST" and path == "/api/aliases":
                res = daemon.set_model_alias(
                    alias=str(body.get("alias") or ""),
                    recipe_id=str(body.get("recipe_id") or ""),
                    description=str(body.get("description") or ""),
                    actor=str(body.get("actor") or "operator"),
                    activate=bool(body.get("activate", False)),
                    force=bool(body.get("force", False)),
                )
                return 200, {**res, "aliases": daemon.list_model_aliases()}

            if method == "PUT" and path.startswith("/api/aliases/"):
                alias_name = urllib.parse.unquote(path[len("/api/aliases/"):])
                res = daemon.set_model_alias(
                    alias=alias_name,
                    recipe_id=str(body.get("recipe_id") or ""),
                    description=str(body.get("description") or ""),
                    actor=str(body.get("actor") or "operator"),
                    activate=bool(body.get("activate", False)),
                    force=bool(body.get("force", False)),
                )
                return 200, {**res, "aliases": daemon.list_model_aliases()}

            if method == "DELETE" and path.startswith("/api/aliases/"):
                alias_name = urllib.parse.unquote(path[len("/api/aliases/"):])
                res = daemon.delete_model_alias(alias_name, actor=str(body.get("actor") or "operator"))
                return 200, {**res, "aliases": daemon.list_model_aliases()}

            if method == "GET" and path == "/api/pricing":
                return 200, {"pricing": daemon.list_model_pricing(), "cny_rate": daemon.get_cny_rate()}

            if method == "PUT" and path == "/api/pricing":
                res = daemon.set_model_pricing(
                    pricing=body.get("pricing"),
                    cny_rate=body.get("cny_rate"),
                    actor=str(body.get("actor") or "operator"),
                )
                return 200, res

            if method == "POST" and path == "/api/pricing/reset":
                return 200, daemon.reset_model_pricing(actor=str(body.get("actor") or "operator"))

            if method == "GET" and path == "/api/usage":
                hours = float((query.get("hours") or ["24"])[0])
                tenant_id = (query.get("tenant_id") or [""])[0] or None
                recipe_id = (query.get("recipe_id") or [""])[0] or None
                limit = int((query.get("limit") or ["50"])[0])
                return 200, daemon.usage_analytics(
                    hours=hours,
                    tenant_id=tenant_id,
                    recipe_id=recipe_id,
                    recent_limit=limit,
                )

            if method == "GET" and path == "/api/usage/requests":
                hours = float((query.get("hours") or ["24"])[0])
                tenant_id = (query.get("tenant_id") or [""])[0] or None
                recipe_id = (query.get("recipe_id") or [""])[0] or None
                limit = int((query.get("limit") or ["100"])[0])
                since = 0.0 if hours <= 0 else (time.time() - max(0.05, hours) * 3600.0)
                return 200, {
                    "requests": daemon.store.recent_requests(
                        limit=limit,
                        tenant_id=tenant_id,
                        recipe_id=recipe_id,
                        since_ts=since,
                    )
                }

            # --- Leases & Desired Serving Intent ---
            if method == "GET" and path == "/api/leases":
                limit = int((query.get("limit") or ["30"])[0])
                return 200, {
                    "active": daemon.leases.current(),
                    "desired_serving": daemon.leases.get_desired_serving(),
                    "history": daemon.leases.list_recent(limit=limit),
                }

            if method == "POST" and path == "/api/leases/acquire":
                lease = daemon.leases.acquire(
                    kind=body.get("kind", ""),
                    owner=body.get("owner", ""),
                    reason=body.get("reason", ""),
                    ttl_s=float(body.get("ttl_s", 300.0)),
                    t_ceil_mhz=body.get("t_ceil_mhz"),
                    preempt_grace_s=float(body.get("preempt_grace_s", 30.0)),
                    allow_preempt=bool(body.get("allow_preempt", True)),
                    metadata=body.get("metadata"),
                )
                return 201, {"lease": lease}

            if method == "PUT" and path == "/api/leases/intent":
                intent = daemon.leases.set_desired_serving(
                    body.get("recipe_id"),
                    actor=body.get("actor", "operator"),
                    reason=body.get("reason", ""),
                )
                return 200, {"desired_serving": intent}

            if method == "POST" and path.startswith("/api/leases/") and path.endswith("/heartbeat"):
                lid = path.split("/")[3]
                lease = daemon.leases.heartbeat(lid, owner=body.get("owner"), ttl_s=body.get("ttl_s"))
                return 200, {"lease": lease}

            if method == "POST" and path.startswith("/api/leases/") and path.endswith("/release"):
                lid = path.split("/")[3]
                lease = daemon.leases.release(lid, actor=body.get("actor", "operator"), force=bool(body.get("force", False)))
                return 200, {"lease": lease}

            # --- Artifacts & Recipes ---
            if method == "GET" and path == "/api/artifacts":
                kind = (query.get("kind") or [None])[0]
                return 200, {"artifacts": daemon.models.list_artifacts(kind=kind)}

            if method == "POST" and path == "/api/artifacts":
                art = daemon.models.register_artifact(
                    kind=body.get("kind", ""),
                    name=body.get("name", ""),
                    source_uri=body.get("source_uri", ""),
                    revision=body.get("revision", "main"),
                    sha256=body.get("sha256", ""),
                    size_bytes=int(body.get("size_bytes", 0)),
                    hosts=body.get("hosts"),
                    acceptance_status=body.get("acceptance_status", "unverified"),
                    provenance=body.get("provenance"),
                    artifact_id=body.get("artifact_id"),
                    actor=body.get("actor", "operator"),
                )
                return 201, {"artifact": art}

            if method == "POST" and path == "/api/artifacts/download":
                repo = body.get("source_uri") or body.get("repo_id") or ""
                if not repo:
                    raise ValueError("source_uri or repo_id is required")
                job = daemon.jobs.submit(
                    kind="model_download",
                    title=body.get("title") or f"Download {repo}",
                    requires_gpu=False,
                    steps=["download_and_register"],
                    payload=body,
                    actor=body.get("actor", "operator"),
                )
                return 202, {"job": job}

            if method == "POST" and path.startswith("/api/artifacts/") and path.endswith("/verify"):
                aid = path.split("/")[3]
                art = daemon.models.verify_artifact(
                    aid,
                    observed_sha256=body.get("observed_sha256", ""),
                    hosts=body.get("hosts") or daemon.cluster["host_names"],
                    actor=body.get("actor", "verifier"),
                    note=body.get("note", ""),
                )
                return 200, {"artifact": art}

            if method == "GET" and path == "/api/recipes":
                live = daemon.recipe_live_status()
                recipes = daemon.models.list_recipes()
                for r in recipes:
                    r["live"] = live.get(r["recipe_id"], {"running": 0, "of": 0, "known": False, "full": False})
                return 200, {"recipes": recipes}

            if method == "POST" and path == "/api/recipes/register-bundle":
                return 201, {"recipe": daemon.register_recipe_bundle(body)}

            if method == "POST" and path == "/api/recipes":
                rcp = daemon.models.save_recipe(
                    label=body.get("label", ""),
                    model_family=body.get("model_family", "generic"),
                    served_model=body.get("served_model", ""),
                    base_artifact_id=body.get("base_artifact_id", ""),
                    overlay_artifact_id=body.get("overlay_artifact_id"),
                    drafter_artifact_id=body.get("drafter_artifact_id"),
                    engine_artifact_id=body.get("engine_artifact_id"),
                    front_artifact_id=body.get("front_artifact_id"),
                    deploy=body.get("deploy") or {},
                    runtime_profile=body.get("runtime_profile") or {},
                    status=body.get("status", "draft"),
                    recipe_id=body.get("recipe_id"),
                    actor=body.get("actor", "operator"),
                )
                return 201, {"recipe": rcp}

            if method == "GET" and path.startswith("/api/recipes/") and path.count("/") == 3:
                rid = path.split("/")[3]
                rcp = daemon.models.get_recipe(rid)
                if rcp is None:
                    raise KeyError(f"recipe not found: {rid}")
                rcp["live"] = daemon.recipe_live_status().get(rid, {})
                return 200, {"recipe": rcp}

            if method == "POST" and path.startswith("/api/recipes/") and path.endswith("/admit"):
                rid = path.split("/")[3]
                rcp = daemon.models.get_recipe(rid)
                if rcp is None:
                    raise KeyError(f"recipe not found: {rid}")
                adm = daemon.models.evaluate_admission(rcp, host_ram_gib=body.get("host_ram_gib"))
                return 200, {"recipe_id": rid, "admission": adm.to_dict()}

            if method == "POST" and path.startswith("/api/recipes/") and path.endswith("/activate"):
                rid = path.split("/")[3]
                job = daemon.activate_recipe(
                    rid,
                    force=bool(body.get("force", False)),
                    override_admission=bool(body.get("override_admission", False)),
                    actor=body.get("actor", "operator"),
                    alias=body.get("alias"),
                )
                return 202, {"job": job}

            # --- EXL3 Giant-Model Engine ---
            if method == "POST" and path == "/api/exl3/inspect":
                src_dir = body.get("checkpoint_dir") or ""
                if not src_dir:
                    raise Exl3Error("checkpoint_dir is required")
                info = inspect_exl3_dir(src_dir)
                return 200, {"inspection": info}

            if method == "POST" and path == "/api/exl3/estimate":
                est = estimate_giant_model_fit(
                    total_params_b=float(body.get("total_params_b", 1100.0)),
                    active_params_b=float(body.get("active_params_b", 55.0)),
                    expert_fraction=float(body.get("expert_fraction", 0.94)),
                    expert_bpw=float(body.get("expert_bpw", 3.08)),
                    dense_bpw=float(body.get("dense_bpw", 4.0)),
                    embed_offload_nvme=bool(body.get("embed_offload_nvme", True)),
                    embed_params_b=float(body.get("embed_params_b", 34.0)),
                    embed_gib=float(body.get("embed_gib", 17.0)),
                    world_size=int(body.get("world_size", len(daemon.cluster["host_names"]))),
                    host_ram_gib=float(body.get("host_ram_gib", 128.0)),
                    kv_per_rank_gib=float(body.get("kv_per_rank_gib", 6.0)),
                    drafter_gib=float(body.get("drafter_gib", 0.0)),
                    adapter_bank_gib=float(body.get("adapter_bank_gib", 0.5)),
                    workspace_gib=float(body.get("workspace_gib", 4.5)),
                    os_baseline_gib=float(body.get("os_baseline_gib", 8.0)),
                    rank0_extra_gib=float(body.get("rank0_extra_gib", 2.5)),
                    mem_floor_gib=float(body.get("mem_floor_gib", 8.0)),
                )
                return 200, {"estimate": est}

            if method == "POST" and path == "/api/exl3/pack":
                src_dir = body.get("checkpoint_dir") or ""
                if not src_dir:
                    raise Exl3Error("checkpoint_dir is required")
                job = daemon.jobs.submit(
                    kind="exl3_pack",
                    title=body.get("title") or f"EXL3 TP4 pack {os.path.basename(src_dir.rstrip('/'))}",
                    requires_gpu=False,
                    steps=["inspect_and_pack_tp4"],
                    payload=body,
                    actor=body.get("actor", "operator"),
                )
                return 202, {"job": job}

            # --- Jobs ---
            if method == "GET" and path == "/api/jobs":
                state = (query.get("state") or [None])[0]
                limit = int((query.get("limit") or ["50"])[0])
                return 200, {"jobs": daemon.jobs.list_jobs(state=state, limit=limit)}

            if method == "POST" and path == "/api/jobs":
                if not daemon.control_enabled:
                    raise PermissionError("control mutations are disabled on this daemon")
                kind = str(body.get("kind") or "").strip()
                if kind in ("recipe_switch", "kv_maintenance_restart", "evo_cycle", "evo_train"):
                    raise PermissionError(f"job kind '{kind}' must be submitted via its dedicated endpoint")
                payload = body.get("payload")
                if isinstance(payload, dict) and payload.get("live_cmd") is not None:
                    raise PermissionError("live_cmd is not permitted via API")
                job = daemon.jobs.submit(
                    kind=kind,
                    title=body.get("title", ""),
                    payload=payload,
                    requires_gpu=bool(body.get("requires_gpu", False)),
                    priority=body.get("priority"),
                    steps=body.get("steps"),
                    recipe_id=body.get("recipe_id"),
                    parent_job_id=body.get("parent_job_id"),
                    actor=body.get("actor", "operator"),
                )
                return 202, {"job": job}

            if method == "GET" and path.startswith("/api/jobs/") and path.endswith("/logs"):
                jid = path.split("/")[3]
                offset = int((query.get("offset") or ["0"])[0])
                return 200, daemon.jobs.read_log(jid, offset=offset)

            if method == "POST" and path.startswith("/api/jobs/") and path.endswith("/cancel"):
                jid = path.split("/")[3]
                job = daemon.jobs.cancel(jid, actor=body.get("actor", "operator"), reason=body.get("reason", "cancelled"))
                return 200, {"job": job}

            if method == "GET" and path.startswith("/api/jobs/") and path.count("/") == 3:
                jid = path.split("/")[3]
                job = daemon.jobs.get(jid)
                if job is None:
                    raise KeyError(f"job not found: {jid}")
                return 200, {"job": job}

            # --- Gates ---
            if method == "GET" and path == "/api/gates":
                rid = (query.get("recipe_id") or [None])[0]
                limit = int((query.get("limit") or ["50"])[0])
                return 200, {"gates": daemon.gates.list_gates(recipe_id=rid, limit=limit)}

            if method == "POST" and path == "/api/gates":
                gate = daemon.gates.record_verdict(
                    recipe_id=body.get("recipe_id", ""),
                    gate_suite=body.get("gate_suite", ""),
                    candidate_sha=body.get("candidate_sha", ""),
                    baseline_sha=body.get("baseline_sha", ""),
                    verdict=body.get("verdict", ""),
                    sub_gates=body.get("sub_gates") or {},
                    metrics=body.get("metrics"),
                    t_ceil_mhz=body.get("t_ceil_mhz"),
                    clock_valid=bool(body.get("clock_valid", True)),
                    twin_verified=bool(body.get("twin_verified", True)),
                    evidence_path=body.get("evidence_path"),
                    job_id=body.get("job_id"),
                    actor=body.get("actor", "gate_runner"),
                )
                return 201, {"gate": gate}

            if method == "POST" and path.startswith("/api/gates/") and path.endswith("/approve"):
                gid = path.split("/")[3]
                gate = daemon.gates.approve(gid, actor=body.get("actor", "operator"), note=body.get("note", ""))
                return 200, {"gate": gate}

            if method == "GET" and path.startswith("/api/gates/") and path.endswith("/promotable"):
                gid = path.split("/")[3]
                ok, why = daemon.gates.check_promotable(gid)
                return 200, {"gate_id": gid, "promotable": ok, "reason": why}

            # --- Tenants & API Token Isolation ---
            if method == "GET" and path == "/api/tenants":
                mode = (query.get("learning_mode") or [None])[0]
                return 200, {"tenants": daemon.tenants.list_tenants(learning_mode=mode)}

            if method == "POST" and path == "/api/tenants":
                t = daemon.tenants.register_tenant(
                    tenant_id=body.get("tenant_id", ""),
                    label=body.get("label", ""),
                    raw_token=body.get("raw_token"),
                    token_sha256=body.get("token_sha256"),
                    learning_mode=body.get("learning_mode", "isolated"),
                    policy_overrides=body.get("policy_overrides"),
                    actor=body.get("actor", "operator"),
                )
                return 201, {"tenant": t}

            if method == "POST" and path == "/api/tenants/resolve":
                route = daemon.tenants.resolve_adapter_route(
                    model_family=body.get("model_family", "deepseek_v41"),
                    raw_token=body.get("bearer_token") or body.get("raw_token"),
                    tenant_id=body.get("tenant_id"),
                    concurrent_tenant_ids=body.get("concurrent_tenant_ids"),
                    multi_lora_enabled=bool(daemon.evolution.get_policy().get("multi_lora_enabled", False)),
                )
                return 200, {"route": route}

            if method == "GET" and path.startswith("/api/tenants/") and path.count("/") == 3:
                tid = path.split("/")[3]
                t = daemon.tenants.get(tid)
                if t is None:
                    raise KeyError(f"tenant not found: {tid}")
                return 200, {"tenant": t}

            if method == "PUT" and path.startswith("/api/tenants/") and path.count("/") == 3:
                tid = path.split("/")[3]
                t = daemon.tenants.update_tenant(
                    tid,
                    label=body.get("label"),
                    learning_mode=body.get("learning_mode"),
                    policy_overrides=body.get("policy_overrides"),
                    status=body.get("status"),
                    raw_token=body.get("raw_token"),
                    actor=body.get("actor", "operator"),
                )
                return 200, {"tenant": t}

            # --- Self-Evolving Drafter OS & Per-Tenant Expert Playbook ---
            if method == "GET" and path == "/api/evolution":
                active_rcp = daemon.detect_active_recipe()
                default_family = active_rcp["model_family"] if active_rcp else "ergo"
                family = (query.get("model_family") or [default_family])[0] or default_family
                tid = (query.get("tenant_id") or ["shared"])[0] or "shared"
                families = sorted({
                    str(r.get("model_family") or "")
                    for r in daemon.models.list_recipes()
                    if r.get("model_family")
                } | {default_family, family})
                return 200, {
                    "model_family": family,
                    "active_model_family": default_family,
                    "active_recipe_id": active_rcp["recipe_id"] if active_rcp else None,
                    "model_families": families,
                    "tenant_id": tid,
                    "policy": daemon.evolution.get_policy(tenant_id=tid),
                    "telemetry": daemon.evolution.telemetry_summary(family, tenant_id=tid),
                    "memories": daemon.expert_memory.summary(tid),
                    "runtime_adapters": daemon.dspark_runtime_status() if family == "ergo" else {"supported": False},
                    "router_stats": daemon.router_telemetry.build_readiness_report(model_family=family),
                    "rsi_runs": daemon.trajectory_rsi.list_runs(tenant_id=daemon.resolve_effective_rsi_tenant(tid), limit=10),
                    "stale_memories_count": daemon.count_stale_memories(tenant_id=tid, min_age_days=30.0),
                    "tenants": daemon.tenants.list_tenants(),
                    "runs": daemon.evolution.list_runs(tenant_id=None if (query.get("all_tenants") or ["1"])[0] == "1" else tid, limit=30),
                    "watchdogs": daemon.evolution.list_watchdogs(limit=20),
                }

            if method == "GET" and path == "/api/memories":
                tid = (query.get("tenant_id") or ["shared"])[0] or "shared"
                return 200, daemon.expert_memory.summary(tid)

            if method == "POST" and path == "/api/memories":
                mem = daemon.expert_memory.add_memory(
                    tenant_id=str(body.get("tenant_id") or "shared"),
                    category=str(body.get("category") or "preference"),
                    title=str(body.get("title") or ""),
                    content=str(body.get("content") or ""),
                    confidence=float(body.get("confidence", 0.95)),
                    status=str(body.get("status") or "active"),
                    source_session_id=body.get("source_session_id"),
                    actor=str(body.get("actor") or "operator"),
                )
                return 201, {"memory": mem, "summary": daemon.expert_memory.summary(mem["tenant_id"])}

            if method == "PUT" and path == "/api/memories/config":
                tid = str(body.get("tenant_id") or "shared")
                patch = {k: v for k, v in body.items() if k not in ("tenant_id", "actor")}
                cfg = daemon.expert_memory.update_config(tid, patch, actor=str(body.get("actor") or "operator"))
                return 200, {"tenant_id": tid, "config": cfg, "summary": daemon.expert_memory.summary(tid)}

            if method == "PUT" and path.startswith("/api/memories/") and path.count("/") == 3:
                mid = urllib.parse.unquote(path.split("/")[3])
                mem = daemon.expert_memory.update_memory(
                    mid,
                    title=body.get("title"),
                    content=body.get("content"),
                    category=body.get("category"),
                    status=body.get("status"),
                    actor=str(body.get("actor") or "operator"),
                )
                return 200, {"memory": mem, "summary": daemon.expert_memory.summary(mem["tenant_id"])}

            if method == "DELETE" and path.startswith("/api/memories/") and path.count("/") == 3:
                mid = urllib.parse.unquote(path.split("/")[3])
                res = daemon.expert_memory.delete_memory(mid, actor=str(body.get("actor") or "operator"))
                return 200, {**res, "summary": daemon.expert_memory.summary(res["tenant_id"])}

            if method == "GET" and path == "/api/evolution/runtime-adapters":
                refresh = (query.get("refresh") or ["0"])[0] == "1"
                return 200, {"runtime_adapters": daemon.dspark_runtime_status(refresh=refresh)}

            if method == "POST" and path == "/api/evolution/runtime-adapters/sync":
                res = daemon.sync_tenant_adapter_now(
                    tenant_id=str(body.get("tenant_id") or "").strip(),
                    model_family=str(body.get("model_family") or "ergo").strip(),
                )
                code = 200 if res.get("synced") else 502
                return code, res

            if method == "POST" and path == "/api/evolution/runtime-adapters/unload":
                res = daemon.unload_runtime_adapter(
                    tenant_id=str(body.get("tenant_id") or "").strip(),
                    actor=str(body.get("actor") or "operator"),
                )
                return 200, res

            if method == "PUT" and path == "/api/evolution/policy":
                patch = {k: v for k, v in body.items() if k != "actor"}
                pol = daemon.evolution.update_policy(patch, actor=body.get("actor", "operator"))
                return 200, {"policy": pol}

            if method == "POST" and path == "/api/evolution/samples":
                sample = daemon.evolution.ingest_sample(
                    session_id=body.get("session_id", ""),
                    model_family=body.get("model_family", "deepseek_v41"),
                    domain_tag=body.get("domain_tag", "general"),
                    prompt_tokens=int(body.get("prompt_tokens", 0)),
                    generated_tokens=int(body.get("generated_tokens", 0)),
                    verify_steps=int(body.get("verify_steps", 0)),
                    accepted_tokens=int(body.get("accepted_tokens", 0)),
                    rejected_positions=int(body.get("rejected_positions", 0)),
                    decode_tok_s=float(body.get("decode_tok_s", 0.0)),
                    tenant_id=body.get("tenant_id", "shared"),
                    bearer_token=body.get("bearer_token"),
                    metadata=body.get("metadata"),
                )
                return 201, {"sample": sample}

            if method == "POST" and path == "/api/evolution/tap":
                tapped = daemon.traces.tap_request(
                    session_id=body.get("session_id", ""),
                    model_family=body.get("model_family", "deepseek_v41"),
                    domain_tag=body.get("domain_tag", "general"),
                    prompt_tokens=int(body.get("prompt_tokens", 0)),
                    generated_tokens=int(body.get("generated_tokens", 0)),
                    verify_steps=int(body.get("verify_steps", 0)),
                    accepted_tokens=int(body.get("accepted_tokens", 0)),
                    rejected_positions=int(body.get("rejected_positions", 0)),
                    decode_tok_s=float(body.get("decode_tok_s", 0.0)),
                    tenant_id=body.get("tenant_id", "shared"),
                    bearer_token=body.get("bearer_token"),
                    error_rate=float(body.get("error_rate", 0.0)),
                    trace_payload=body.get("trace"),
                )
                return 201, {"tapped": tapped}

            if method == "POST" and path == "/api/evolution/tick":
                res = daemon.evolution_tick(
                    idle_minutes_override=body.get("idle_minutes"),
                    max_board_c_override=body.get("max_board_c"),
                )
                return 200, res

            if method == "POST" and path in ("/api/evolution/trigger", "/api/evolution/cycle"):
                active_rcp = daemon.detect_active_recipe()
                family = body.get("model_family") or (active_rcp["model_family"] if active_rcp else "ergo")
                recipe_id = body.get("recipe_id")
                if not recipe_id:
                    if active_rcp and active_rcp.get("model_family") == family:
                        recipe_id = active_rcp["recipe_id"]
                    else:
                        matched = next(
                            (
                                r for r in daemon.models.list_recipes()
                                if r.get("model_family") == family and r.get("status") not in ("archived", "draft")
                            ),
                            None,
                        )
                        if matched is None:
                            raise KeyError(f"no active recipe found for model_family: {family}")
                        recipe_id = matched["recipe_id"]
                tid = body.get("tenant_id", "shared")
                rcp = daemon.models.get_recipe(recipe_id)
                if rcp is None:
                    raise KeyError(f"recipe not found: {recipe_id}")
                baseline_drafter = body.get("baseline_drafter_id") or rcp.get("drafter_artifact_id") or "unknown"
                if tid != "shared":
                    t_rec = daemon.tenants.get(tid)
                    if t_rec is None:
                        raise KeyError(f"tenant not found: {tid}")
                    if t_rec["active_adapters"].get(family):
                        baseline_drafter = t_rec["active_adapters"][family]
                if not body.get("force"):
                    decision = daemon.evolution.evaluate_trigger(
                        model_family=family,
                        tenant_id=tid,
                        idle_minutes=float(body.get("idle_minutes", daemon.health.idle_minutes())),
                        in_flight=int(body.get("in_flight", daemon.health.latest.get("active") or 0)),
                        max_board_c=float(body.get("max_board_c", 65.0)),
                        baseline_tau=float(body.get("baseline_tau", 4.5)),
                        has_higher_lease=daemon.leases.current() is not None,
                    )
                    if not decision["should_trigger"]:
                        return 200, {"triggered": False, "decision": decision}
                    reason = decision["reason"]
                    train_tokens = (decision.get("summary") or {}).get("train_tokens", 0)
                else:
                    reason = body.get("reason") or "manual operator trigger"
                    train_tokens = daemon.evolution.telemetry_summary(family, tenant_id=tid)["train_tokens"]

                run = daemon.evolution.create_run(
                    model_family=family,
                    recipe_id=recipe_id,
                    tenant_id=tid,
                    baseline_drafter_id=baseline_drafter,
                    trigger_reason=reason,
                    train_tokens=train_tokens,
                    actor=body.get("actor", "operator"),
                )
                if daemon.collect and body.get("override_eval") is not None:
                    raise PermissionError("override_eval is disabled on live production daemons")
                is_cycle = path == "/api/evolution/cycle" or bool(body.get("full_cycle", False))
                max_samples = max(1, min(int(body.get("max_samples", 1000)), 2000))
                job_payload: dict[str, Any] = {
                    "run_id": run["run_id"],
                    "tenant_id": tid,
                    "model_family": family,
                    "max_samples": max_samples,
                    "total_steps": max(1, min(int(body.get("total_steps", 20)), 500)),
                    "override_eval": body.get("override_eval"),
                }
                if "require_live_replay" in body:
                    job_payload["require_live_replay"] = bool(body["require_live_replay"])
                job = daemon.jobs.submit(
                    kind="evo_cycle" if is_cycle else "evo_train",
                    title=f"Evolution {'cycle' if is_cycle else 'train'} [{tid}] {family} ({run['run_id']})",
                    requires_gpu=True,
                    priority=KIND_PRIORITY["IDLE_EVOLUTION"],
                    recipe_id=recipe_id,
                    steps=["extract_signals", "train_resumable", "export_artifact", "paired_replay_gate"] if is_cycle else ["select_mix_and_train"],
                    payload=job_payload,
                    actor=body.get("actor", "operator"),
                )
                return 202, {"triggered": True, "run": run, "job": job}

            if method == "POST" and path.startswith("/api/evolution/runs/") and path.endswith("/evaluate"):
                rid = path.split("/")[4]
                updated = daemon.evolution.evaluate_paired_replay(
                    rid,
                    candidate_drafter_id=body["candidate_drafter_id"],
                    candidate_sha=body.get("candidate_sha", ""),
                    baseline_sha=body.get("baseline_sha", ""),
                    target_bit_identical=bool(body.get("target_bit_identical", True)),
                    rank_identical=bool(body.get("rank_identical", True)),
                    drafter_reserve_bytes=int(body.get("drafter_reserve_bytes", 0)),
                    pinned_reserve_bytes=int(body.get("pinned_reserve_bytes", 2_649_623_144)),
                    heldout_net_gain_pct=float(body.get("heldout_net_gain_pct", 0.0)),
                    heldout_se_pct=float(body.get("heldout_se_pct", 0.5)),
                    heldout_anchors=int(body.get("heldout_anchors", 0)),
                    general_slice_deltas_pct=body.get("general_slice_deltas_pct") or {},
                    evidence_path=body.get("evidence_path"),
                    actor=body.get("actor", "evolution"),
                )
                return 200, {"run": updated}

            if method == "POST" and path.startswith("/api/evolution/runs/") and path.endswith("/promote"):
                rid = path.split("/")[4]
                res = daemon.evolution.promote_run(
                    rid,
                    baseline_tau=float(body.get("baseline_tau", 4.5)),
                    baseline_tok_s=float(body.get("baseline_tok_s", 80.0)),
                    actor=body.get("actor", "operator"),
                    auto_policy=bool(body.get("auto_policy", False)),
                )
                return 200, res

            if method == "POST" and path.startswith("/api/evolution/watchdogs/") and path.endswith("/sample"):
                wid = path.split("/")[4]
                wd = daemon.evolution.observe_watchdog(
                    wid,
                    tau=float(body.get("tau", 0.0)),
                    decode_tok_s=float(body.get("decode_tok_s", 0.0)),
                    error_rate=float(body.get("error_rate", 0.0)),
                    restarts=int(body.get("restarts", 0)),
                )
                return 200, {"watchdog": wd}

            if method == "POST" and path.startswith("/api/evolution/watchdogs/") and path.endswith("/rollback"):
                wid = path.split("/")[4]
                wd = daemon.evolution.rollback_watchdog(
                    wid,
                    reason=body.get("reason", "manual operator rollback"),
                    actor=body.get("actor", "operator"),
                )
                return 200, {"watchdog": wd}

            # --- S3.1 MoE Router Telemetry & Usage-Aware Readiness ---
            if method == "GET" and path == "/api/router-stats":
                fam = (query.get("model_family") or ["ergo"])[0]
                inc_plan = (query.get("include_plan") or ["0"])[0] in ("1", "true", "yes")
                return 200, {
                    "router_stats": daemon.router_telemetry.build_readiness_report(
                        model_family=fam,
                        include_bitwidth_plan=inc_plan,
                    )
                }

            if method == "GET" and path == "/api/router-stats/plan":
                fam = (query.get("model_family") or ["ergo"])[0]
                return 200, {"plan": daemon.export_s32_bitwidth_plan(model_family=fam)}

            if method == "POST" and path == "/api/router-stats/poll":
                return 200, {"poll": daemon.router_telemetry.poll_runtime()}

            if method == "POST" and path == "/api/router-stats/ingest":
                pref = body.get("prefill") if isinstance(body.get("prefill"), dict) else {}
                dec = body.get("decode") if isinstance(body.get("decode"), dict) else {}
                res = daemon.router_telemetry.ingest_snapshot(
                    model_family=str(body.get("model_family") or "ergo"),
                    num_moe_layers=int(body.get("num_moe_layers") or 0),
                    num_experts=int(body.get("num_experts") or 0),
                    prefill_counts=pref.get("counts") or body.get("prefill_counts") or [],
                    prefill_weight_sums=pref.get("weight_sums") or body.get("prefill_weight_sums") or [],
                    decode_counts=dec.get("counts") if dec.get("counts") is not None else body.get("decode_counts"),
                    decode_weight_sums=dec.get("weight_sums") if dec.get("weight_sums") is not None else body.get("decode_weight_sums"),
                    source=str(body.get("source") or "offline_scan"),
                    topk=int(body.get("topk") or 8),
                )
                return 201, {"window": res}

            if method == "POST" and path == "/api/router-stats/import-logs":
                if not daemon.control_enabled:
                    raise PermissionError("control mutations disabled (--read-only)")
                recs = body.get("records")
                src_path = body.get("source_path")
                if recs is not None and not isinstance(recs, list):
                    raise ValueError("records must be a JSON list")
                res = daemon.router_telemetry.import_historical_agent_logs(
                    records=recs,
                    source_path=str(src_path) if src_path else None,
                    allowed_roots=[daemon.data_dir],
                    label=str(body.get("label") or "agent_logs"),
                )
                return 201, {"import": res}

            # --- S4.1 Trajectory-Level Regularized RSI ---
            if method == "GET" and path == "/api/evolution/rsi":
                raw_tid = (query.get("tenant_id") or [None])[0]
                eff_tid = daemon.resolve_effective_rsi_tenant(raw_tid) if raw_tid else None
                limit = int((query.get("limit") or ["20"])[0])
                return 200, {"rsi_runs": daemon.trajectory_rsi.list_runs(tenant_id=eff_tid, limit=limit)}

            if method == "POST" and path == "/api/evolution/rsi/run":
                tid = str(body.get("tenant_id") or "shared")
                res = daemon.run_trajectory_rsi(
                    tenant_id=tid,
                    dry_run=bool(body.get("dry_run", False)),
                    max_traces=int(body.get("max_traces", 2000)),
                    actor=str(body.get("actor") or "operator"),
                )
                return 200, {"rsi": res}

            if method == "POST" and path == "/api/evolution/rsi/prune-stale":
                tid = str(body.get("tenant_id") or "shared")
                days = float(body.get("min_age_days", 30.0))
                res = daemon.prune_stale_memories(
                    tenant_id=tid,
                    min_age_days=days,
                    actor=str(body.get("actor") or "operator"),
                )
                return 200, {"pruned": res}

            # --- Audit ---
            if method == "GET" and path == "/api/audit":
                limit = int((query.get("limit") or ["100"])[0])
                return 200, {"audit": daemon.store.list_audit(limit=limit)}

            return 404, {"error": f"unknown endpoint: {method} {path}"}

    return MirageHTTPHandler


def make_server(daemon: MirageDaemon, host: str, port: int) -> http.server.ThreadingHTTPServer:
    class ReusableThreadingServer(http.server.ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    return ReusableThreadingServer((host, port), make_handler(daemon))
