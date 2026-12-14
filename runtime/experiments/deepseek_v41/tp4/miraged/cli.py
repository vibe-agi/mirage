#!/usr/bin/env python3
"""Standalone zero-dependency operator CLI for `miraged`.

Examples:
  mirage-ctl ps                             # concise live cluster status (model, 4 Sparks temp/freq/CPU/RAM/disk)
  mirage-ctl ls                             # list installed models & Rule-H memory headroom
  mirage-ctl use glm53-nvfp4-2x1m           # switch serving model (atomic, prompts if busy)
  mirage-ctl pull hf://org/model            # queue background model download
  mirage-ctl exl3 plan --params-b 1100 --expert-bpw 3.08
  mirage-ctl exl3 inspect /srv/mirage/models/my-exl3
  mirage-ctl usage --hours 24               # per-user / per-API-token usage, cache hit %, decode/prefill speed, TTFT/TPOT
  mirage-ctl tenants list
  mirage-ctl evolve status
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any

DEFAULT_HUB = os.environ.get("MIRAGE_HUB", "http://127.0.0.1:18980")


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

    sub.add_parser("ps", help="Concise live cluster & 4-Spark status (alias for status)")
    sub.add_parser("ls", help="List installed models & memory headroom (alias for recipes)")
    sub.add_parser("status", help="Cluster overview (JSON)")
    sub.add_parser("recipes", help="List serving recipes + Rule-H admission (JSON)")
    sub.add_parser("artifacts", help="List registered artifacts")

    p_use = sub.add_parser("use", help="Switch active serving model (alias for activate)")
    p_use.add_argument("recipe_id")
    p_use.add_argument("--force", action="store_true")

    p_act = sub.add_parser("activate", help="Activate a serving recipe")
    p_act.add_argument("recipe_id")
    p_act.add_argument("--force", action="store_true")

    p_pull = sub.add_parser("pull", help="Queue model download job (alias for download)")
    p_pull.add_argument("source_uri")
    p_pull.add_argument("--kind", default="base_weights")
    p_pull.add_argument("--revision", default="main")
    p_pull.add_argument("--live", action="store_true", help="execute huggingface-cli (default is dry-run)")
    p_pull.add_argument("--local-path", default="")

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
    et.add_argument("--recipe", default="dsv41-1214-uncensored")
    et.add_argument("--tenant", default="shared")
    et.add_argument("--force", action="store_true")
    ec = esub.add_parser("cycle")
    ec.add_argument("--family", default="deepseek_v41")
    ec.add_argument("--recipe", default="dsv41-1214-uncensored")
    ec.add_argument("--tenant", default="shared")
    ec.add_argument("--force", action="store_true")
    ec.add_argument("--steps", type=int, default=20)
    esub.add_parser("tick")
    ep = esub.add_parser("promote")
    ep.add_argument("run_id")
    er = esub.add_parser("rollback")
    er.add_argument("watchdog_id")
    er.add_argument("--reason", default="cli rollback")

    p_exl = sub.add_parser("exl3", help="EXL3 giant-model inspection, Rule-H planner, and TP4 packing")
    exsub = p_exl.add_subparsers(dest="exl3_cmd", required=True)
    exi = exsub.add_parser("inspect")
    exi.add_argument("checkpoint_dir")
    for alias in ("plan", "estimate"):
        exe = exsub.add_parser(alias)
        exe.add_argument("--params-b", type=float, default=1100.0)
        exe.add_argument("--active-b", type=float, default=55.0)
        exe.add_argument("--expert-bpw", type=float, default=3.08)
        exe.add_argument("--dense-bpw", type=float, default=4.0)
        exe.add_argument("--kv-gib", type=float, default=6.0)
    exp = exsub.add_parser("pack")
    exp.add_argument("checkpoint_dir")
    exp.add_argument("--out-dir", default="")

    p_usg = sub.add_parser("usage", help="Per-user / per-API-token usage, cache hit %, decode/prefill speed & latency")
    p_usg.add_argument("--hours", type=float, default=24.0)
    p_usg.add_argument("--tenant", default="")
    p_usg.add_argument("--recipe", default="")

    sub.add_parser("audit", help="Recent audit log")

    args = ap.parse_args(argv)
    hub = args.hub

    if args.cmd == "ps":
        out = _req(hub, "GET", "/api/overview")
        if not args.as_json:
            h = out.get("health") or {}
            print(
                f"ACTIVE: {out.get('active_recipe_id') or 'none'}  "
                f"HEALTH: {h.get('status')}  IN-FLIGHT: {h.get('active', 0)}/{h.get('queued', 0)}  "
                f"IDLE: {out.get('idle_minutes', 0)}m  ALERTS: {len(out.get('alerts') or [])}"
            )
            print(f"{'HOST':12s} {'STATE':7s} {'GPU/BRD':10s} {'SM/CAP':11s} {'PWR':6s} {'CPU':15s} {'MEM_FREE':10s} {'DISK_FREE':12s}")
            for n in out.get("hosts") or []:
                g = n.get("gpu") or {}
                gov = n.get("governor") or {}
                c = n.get("cpu") or {}
                m = n.get("mem") or {}
                d = n.get("disk") or {}
                cpu_s = f"{c.get('util_pct', 0) or 0:.1f}%@{int(c.get('freq_avg_mhz') or 0)}"
                disk_s = f"{(d.get('root_free_gib') or 0)/1024:.2f}/{(d.get('root_total_gib') or 0)/1024:.1f}T" if d.get("root_total_gib") else "-"
                print(
                    f"{n['host']:12s} {'online' if n.get('online') else 'off':7s} "
                    f"{int(g.get('temp_c') or 0):2d}/{int(gov.get('board_c') or 0):2d}C     "
                    f"{int(g.get('sm_mhz') or 0):4d}/{str(gov.get('cap_mhz') or '-'):4s}   "
                    f"{int(g.get('power_w') or 0):3d}W   {cpu_s:15s} "
                    f"{(m.get('available_gib') or 0):5.1f} GiB  {disk_s:12s}"
                )
            return 0
    elif args.cmd == "ls":
        ov = _req(hub, "GET", "/api/overview")
        out = {"recipes": ov.get("recipes") or [], "active_recipe_id": ov.get("active_recipe_id")}
        if not args.as_json:
            print(f"{'MODEL ID':20s} {'STATUS':11s} {'FORMAT':14s} {'CTX/SLOTS':11s} {'RANK0 RAM':16s} {'LABEL'}")
            for r in out["recipes"]:
                if r.get("status") not in ("active", "staging"):
                    continue
                rp = r.get("runtime_profile") or {}
                r0 = ((r.get("admission") or {}).get("per_rank_gib") or [{}])[0]
                st = (
                    "ACTIVE 4/4"
                    if r["recipe_id"] == out["active_recipe_id"]
                    else ("staging" if r.get("status") == "staging" else "stopped")
                )
                ctx = int(rp.get("max_context") or 0)
                ctx_s = f"{ctx // 1048576}M" if ctx >= 1048576 else f"{ctx // 1024}K"
                ram_s = f"{r0.get('used_gib', 0):.1f}/{r0.get('host_ram_gib', 128):.0f} GiB"
                fmt_s = str(rp.get("format") or rp.get("quant") or "-")[:14]
                print(f"{r['recipe_id']:20s} {st:11s} {fmt_s:14s} {ctx_s + 'x' + str(rp.get('slots', 1)):11s} {ram_s:16s} {r['label']}")
            return 0
    elif args.cmd == "status":
        out = _req(hub, "GET", "/api/overview")
    elif args.cmd == "recipes":
        out = _req(hub, "GET", "/api/recipes")
    elif args.cmd == "artifacts":
        out = _req(hub, "GET", "/api/artifacts")
    elif args.cmd in ("use", "activate"):
        out = _req(hub, "POST", f"/api/recipes/{args.recipe_id}/activate", {"force": args.force, "actor": "cli"})
    elif args.cmd in ("pull", "download"):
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
    elif args.cmd == "exl3":
        if args.exl3_cmd == "inspect":
            out = _req(hub, "POST", "/api/exl3/inspect", {"checkpoint_dir": args.checkpoint_dir})
        elif args.exl3_cmd in ("plan", "estimate"):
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
    elif args.cmd == "usage":
        qs = [f"hours={args.hours}"]
        if args.tenant:
            qs.append(f"tenant_id={args.tenant}")
        if args.recipe:
            qs.append(f"recipe_id={args.recipe}")
        out = _req(hub, "GET", "/api/usage?" + "&".join(qs))
        if not args.as_json:
            def _ftok(n: int | float | None) -> str:
                v = float(n or 0)
                if v >= 1e9:
                    return f"{v/1e9:.2f}B"
                if v >= 1e6:
                    return f"{v/1e6:.2f}M"
                if v >= 1e3:
                    return f"{v/1e3:.1f}K"
                return str(int(v))

            def _f(v: float | None, suf: str = "", nd: int = 1) -> str:
                return "-" if v is None else f"{float(v):.{nd}f}{suf}"

            s = out.get("summary") or {}
            gw = out.get("gateway") or {}
            print(
                f"GATEWAY: {gw.get('openai_base_url') or 'disabled'}  "
                f"WINDOW: {out.get('hours', 24):.1f}h  "
                f"IN-FLIGHT: {len(out.get('in_flight') or [])}"
            )
            print(
                f"TOTAL: {s.get('requests', 0)} reqs (err {s.get('error_rate_pct', 0):.1f}%) | "
                f"tokens {_ftok(s.get('total_tokens'))} (in {_ftok(s.get('prompt_tokens'))}, "
                f"cached {_ftok(s.get('cached_tokens'))} [{s.get('cache_hit_pct', 0):.1f}%], out {_ftok(s.get('generated_tokens'))})"
            )
            print(
                f"SPEED: decode avg {_f(s.get('avg_decode_tok_s'), ' tok/s')} / p50 {_f(s.get('p50_decode_tok_s'), ' tok/s')} | "
                f"prefill avg {_f(s.get('avg_prefill_tok_s'), ' tok/s', 0)} | "
                f"TTFT p50 {_f(s.get('p50_ttft_ms'), 'ms', 0)} / p95 {_f(s.get('p95_ttft_ms'), 'ms', 0)} | "
                f"TPOT avg {_f(s.get('avg_tpot_ms'), 'ms', 1)}"
            )
            print("")
            print(
                f"{'TENANT':14s} {'REQS':6s} {'ERR%':6s} {'PROMPT':9s} {'CACHE%':7s} {'OUTPUT':9s} "
                f"{'DEC(AVG/P50)':14s} {'PREFILL':10s} {'TTFT(P50/95)':14s} {'TPOT':8s}"
            )
            for t in out.get("by_tenant") or []:
                dec_s = f"{_f(t.get('avg_decode_tok_s'))}/{_f(t.get('p50_decode_tok_s'))}"
                ttft_s = f"{_f(t.get('p50_ttft_ms'), '', 0)}/{_f(t.get('p95_ttft_ms'), 'ms', 0)}"
                print(
                    f"{str(t.get('tenant_id') or '-'):14s} {int(t.get('requests') or 0):6d} "
                    f"{float(t.get('error_rate_pct') or 0):5.1f}% {_ftok(t.get('prompt_tokens')):9s} "
                    f"{float(t.get('cache_hit_pct') or 0):5.1f}%  {_ftok(t.get('generated_tokens')):9s} "
                    f"{dec_s:14s} {_f(t.get('avg_prefill_tok_s'), 't/s', 0):10s} "
                    f"{ttft_s:14s} {_f(t.get('avg_tpot_ms'), 'ms', 1):8s}"
                )
            return 0
    elif args.cmd == "audit":
        out = _req(hub, "GET", "/api/audit?limit=40")
    else:
        return 2

    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
