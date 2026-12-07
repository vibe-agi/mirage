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

    p_ten = sub.add_parser("tenants", help="Manage API-token-isolated tenants")
    tsub = p_ten.add_subparsers(dest="tenant_cmd", required=True)
    tsub.add_parser("list")
    ta = tsub.add_parser("add")
    ta.add_argument("tenant_id")
    ta.add_argument("--label", required=True)
    ta.add_argument("--token", required=True, help="raw API bearer token (hashed SHA256 server-side)")
    ta.add_argument("--mode", default="isolated", choices=["off", "isolated", "shared"])
    tr = tsub.add_parser("route")
    tr.add_argument("--family", default="deepseek_v41")
    tr.add_argument("--token", default="")
    tr.add_argument("--tenant", default="")

    p_evo = sub.add_parser("evolve", help="Evolution engine status / cycle / tick / promote / rollback")
    esub = p_evo.add_subparsers(dest="evo_cmd", required=True)
    es = esub.add_parser("status")
    es.add_argument("--family", default="deepseek_v41")
    es.add_argument("--tenant", default="shared")
    et = esub.add_parser("trigger")
    et.add_argument("--family", default="deepseek_v41")
    et.add_argument("--recipe", default="deepseek-v41-1017")
    et.add_argument("--tenant", default="shared")
    et.add_argument("--force", action="store_true")
    ec = esub.add_parser("cycle")
    ec.add_argument("--family", default="deepseek_v41")
    ec.add_argument("--recipe", default="deepseek-v41-1017")
    ec.add_argument("--tenant", default="shared")
    ec.add_argument("--force", action="store_true")
    ec.add_argument("--steps", type=int, default=20)
    esub.add_parser("tick")
    ep = esub.add_parser("promote")
    ep.add_argument("run_id")
    er = esub.add_parser("rollback")
    er.add_argument("watchdog_id")
    er.add_argument("--reason", default="cli rollback")

    p_eff = sub.add_parser("effort", help="Effort-bound precision tiering & routing")
    effsub = p_eff.add_subparsers(dest="effort_cmd", required=True)
    efl = effsub.add_parser("list")
    efl.add_argument("--family", default="")
    efs = effsub.add_parser("set")
    efs.add_argument("--family", required=True)
    efs.add_argument("--effort", required=True)
    efs.add_argument("--recipe", required=True)
    efs.add_argument("--mode", default="exl3", choices=["full", "fp8", "nvfp4", "exl3"])
    efs.add_argument("--bpw", type=float, default=4.0)
    efs.add_argument("--budget", type=int, default=75)
    efs.add_argument("--policy", default="prefer_active_fallback")
    efr = effsub.add_parser("resolve")
    efr.add_argument("--family", default="glm53_flash")
    efr.add_argument("--effort", default="xhigh")
    efr.add_argument("--token", default="")
    efr.add_argument("--tenant", default="")
    efr.add_argument("--allow-switch", action="store_true")

    p_exl = sub.add_parser("exl3", help="EXL3 giant-model inspection, Rule-H estimator, and TP4 packing")
    exsub = p_exl.add_subparsers(dest="exl3_cmd", required=True)
    exi = exsub.add_parser("inspect")
    exi.add_argument("checkpoint_dir")
    exe = exsub.add_parser("estimate")
    exe.add_argument("--params-b", type=float, default=1100.0)
    exe.add_argument("--active-b", type=float, default=55.0)
    exe.add_argument("--expert-bpw", type=float, default=3.08)
    exe.add_argument("--dense-bpw", type=float, default=4.0)
    exe.add_argument("--kv-gib", type=float, default=6.0)
    exp = exsub.add_parser("pack")
    exp.add_argument("checkpoint_dir")
    exp.add_argument("--out-dir", default="")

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
    elif args.cmd == "tenants":
        if args.tenant_cmd == "list":
            out = _req(hub, "GET", "/api/tenants")
        elif args.tenant_cmd == "add":
            out = _req(hub, "POST", "/api/tenants", {
                "tenant_id": args.tenant_id, "label": args.label,
                "raw_token": args.token, "learning_mode": args.mode, "actor": "cli",
            })
        else:
            out = _req(hub, "POST", "/api/tenants/resolve", {
                "model_family": args.family,
                "bearer_token": args.token or None,
                "tenant_id": args.tenant or None,
            })
    elif args.cmd == "evolve":
        if args.evo_cmd == "status":
            out = _req(hub, "GET", f"/api/evolution?model_family={args.family}&tenant_id={args.tenant}")
        elif args.evo_cmd == "trigger":
            out = _req(hub, "POST", "/api/evolution/trigger", {
                "model_family": args.family, "recipe_id": args.recipe, "tenant_id": args.tenant, "force": args.force,
            })
        elif args.evo_cmd == "cycle":
            out = _req(hub, "POST", "/api/evolution/cycle", {
                "model_family": args.family, "recipe_id": args.recipe, "tenant_id": args.tenant,
                "force": args.force, "total_steps": args.steps,
            })
        elif args.evo_cmd == "tick":
            out = _req(hub, "POST", "/api/evolution/tick", {})
        elif args.evo_cmd == "promote":
            out = _req(hub, "POST", f"/api/evolution/runs/{args.run_id}/promote", {"actor": "cli"})
        else:
            out = _req(hub, "POST", f"/api/evolution/watchdogs/{args.watchdog_id}/rollback", {"reason": args.reason, "actor": "cli"})
    elif args.cmd == "effort":
        if args.effort_cmd == "list":
            q = f"?model_family={args.family}" if args.family else ""
            out = _req(hub, "GET", f"/api/effort/tiers{q}")
        elif args.effort_cmd == "set":
            out = _req(hub, "POST", "/api/effort/tiers", {
                "model_family": args.family,
                "effort_level": args.effort,
                "recipe_id": args.recipe,
                "precision_mode": args.mode,
                "bpw_target": args.bpw,
                "thinking_budget": args.budget,
                "switch_policy": args.policy,
                "actor": "cli",
            })
        else:
            out = _req(hub, "POST", "/api/effort/resolve", {
                "model_family": args.family,
                "effort": args.effort,
                "bearer_token": args.token or None,
                "tenant_id": args.tenant or None,
                "allow_switch": args.allow_switch,
                "actor": "cli",
            })
    elif args.cmd == "exl3":
        if args.exl3_cmd == "inspect":
            out = _req(hub, "POST", "/api/exl3/inspect", {"checkpoint_dir": args.checkpoint_dir})
        elif args.exl3_cmd == "estimate":
            out = _req(hub, "POST", "/api/exl3/estimate", {
                "total_params_b": args.params_b,
                "active_params_b": args.active_b,
                "expert_bpw": args.expert_bpw,
                "dense_bpw": args.dense_bpw,
                "kv_per_rank_gib": args.kv_gib,
            })
        else:
            body = {"checkpoint_dir": args.checkpoint_dir, "actor": "cli"}
            if args.out_dir:
                body["out_dir"] = args.out_dir
            out = _req(hub, "POST", "/api/exl3/pack", body)
    elif args.cmd == "audit":
        out = _req(hub, "GET", "/api/audit?limit=40")
    else:
        return 2

    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
