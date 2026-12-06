#!/usr/bin/env python3
"""Standalone zero-dependency operator CLI for `miraged`.

Examples:
  python3 -m miraged ctl status
  python3 -m miraged ctl recipes
  python3 -m miraged ctl activate glm53-fp8
  python3 -m miraged ctl download hf://org/model --kind base_weights
  python3 -m miraged ctl lease acquire GATE_WINDOW --owner coolidle --t-ceil 2000
  python3 -m miraged ctl jobs
  python3 -m miraged ctl logs job-abc123
  python3 -m miraged ctl gates
  python3 -m miraged ctl evolve status
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any

DEFAULT_HUB = os.environ.get("MIRAGE_HUB", "http://100.64.0.10:18980")


def _req(hub: str, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    url = hub.rstrip("/") + path
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
        headers["X-Mirage-Control"] = "1"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            err = json.loads(raw)
        except ValueError:
            err = {"error": raw}
        raise SystemExit(f"HTTP {exc.code}: {err.get('error', raw)}")


def run_cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mirage-ctl", description="Mirage Control Plane CLI")
    ap.add_argument("--hub", default=DEFAULT_HUB, help="miraged base URL")
    ap.add_argument("--json", dest="as_json", action="store_true", help="raw JSON output")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Cluster overview")
    sub.add_parser("recipes", help="List serving recipes + Rule-H admission")
    sub.add_parser("artifacts", help="List registered artifacts")

    p_act = sub.add_parser("activate", help="Activate a serving recipe")
    p_act.add_argument("recipe_id")
    p_act.add_argument("--force", action="store_true")

    p_dl = sub.add_parser("download", help="Queue artifact download job")
    p_dl.add_argument("source_uri")
    p_dl.add_argument("--kind", default="base_weights")
    p_dl.add_argument("--revision", default="main")
    p_dl.add_argument("--live", action="store_true", help="execute huggingface-cli (default is dry-run)")
    p_dl.add_argument("--local-path", default="")

    p_lease = sub.add_parser("lease", help="Inspect or manage cluster GPU leases")
    lsub = p_lease.add_subparsers(dest="lease_cmd", required=True)
    lsub.add_parser("status")
    la = lsub.add_parser("acquire")
    la.add_argument("kind")
    la.add_argument("--owner", required=True)
    la.add_argument("--reason", default="cli")
    la.add_argument("--ttl", type=float, default=300.0)
    la.add_argument("--t-ceil", type=int, default=None)
    lr = lsub.add_parser("release")
    lr.add_argument("lease_id")
    lr.add_argument("--force", action="store_true")

    sub.add_parser("jobs", help="List recent jobs")
    p_logs = sub.add_parser("logs", help="Read job log")
    p_logs.add_argument("job_id")
    p_cancel = sub.add_parser("cancel", help="Cancel a job")
    p_cancel.add_argument("job_id")

    p_gates = sub.add_parser("gates", help="List gate verdicts")
    p_gates.add_argument("--approve", default="", help="approve gate_id")

    p_evo = sub.add_parser("evolve", help="Evolution engine status / trigger / promote / rollback")
    esub = p_evo.add_subparsers(dest="evo_cmd", required=True)
    esub.add_parser("status")
    et = esub.add_parser("trigger")
    et.add_argument("--family", default="deepseek_v41")
    et.add_argument("--recipe", default="deepseek-v41-1017")
    et.add_argument("--force", action="store_true")
    ep = esub.add_parser("promote")
    ep.add_argument("run_id")
    er = esub.add_parser("rollback")
    er.add_argument("watchdog_id")
    er.add_argument("--reason", default="cli rollback")

    sub.add_parser("audit", help="Recent audit log")

    args = ap.parse_args(argv)
    hub = args.hub

    if args.cmd == "status":
        out = _req(hub, "GET", "/api/overview")
    elif args.cmd == "recipes":
        out = _req(hub, "GET", "/api/recipes")
    elif args.cmd == "artifacts":
        out = _req(hub, "GET", "/api/artifacts")
    elif args.cmd == "activate":
        out = _req(hub, "POST", f"/api/recipes/{args.recipe_id}/activate", {"force": args.force, "actor": "cli"})
    elif args.cmd == "download":
        out = _req(hub, "POST", "/api/artifacts/download", {
            "source_uri": args.source_uri,
            "artifact_kind": args.kind,
            "revision": args.revision,
            "dry_run": not args.live,
            "local_path": args.local_path or None,
            "actor": "cli",
        })
    elif args.cmd == "lease":
        if args.lease_cmd == "status":
            out = _req(hub, "GET", "/api/leases")
        elif args.lease_cmd == "acquire":
            out = _req(hub, "POST", "/api/leases/acquire", {
                "kind": args.kind, "owner": args.owner, "reason": args.reason,
                "ttl_s": args.ttl, "t_ceil_mhz": args.t_ceil,
            })
        else:
            out = _req(hub, "POST", f"/api/leases/{args.lease_id}/release", {"force": args.force})
    elif args.cmd == "jobs":
        out = _req(hub, "GET", "/api/jobs?limit=30")
    elif args.cmd == "logs":
        out = _req(hub, "GET", f"/api/jobs/{args.job_id}/logs")
        if not args.as_json:
            sys.stdout.write(out.get("text") or "")
            return 0
    elif args.cmd == "cancel":
        out = _req(hub, "POST", f"/api/jobs/{args.job_id}/cancel", {"actor": "cli"})
    elif args.cmd == "gates":
        if args.approve:
            out = _req(hub, "POST", f"/api/gates/{args.approve}/approve", {"actor": "cli"})
        else:
            out = _req(hub, "GET", "/api/gates?limit=30")
    elif args.cmd == "evolve":
        if args.evo_cmd == "status":
            out = _req(hub, "GET", "/api/evolution")
        elif args.evo_cmd == "trigger":
            out = _req(hub, "POST", "/api/evolution/trigger", {"model_family": args.family, "recipe_id": args.recipe, "force": args.force})
        elif args.evo_cmd == "promote":
            out = _req(hub, "POST", f"/api/evolution/runs/{args.run_id}/promote", {"actor": "cli"})
        else:
            out = _req(hub, "POST", f"/api/evolution/watchdogs/{args.watchdog_id}/rollback", {"reason": args.reason, "actor": "cli"})
    elif args.cmd == "audit":
        out = _req(hub, "GET", "/api/audit?limit=40")
    else:
        return 2

    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
