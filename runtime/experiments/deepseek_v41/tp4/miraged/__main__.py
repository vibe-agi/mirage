"""Entrypoint for `python3 -m miraged serve|plan|ctl`."""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import tempfile
import threading

from .cli import run_cli
from .config import load_cluster
from .daemon import MirageDaemon
from .gateway import make_gateway_server
from .http_api import make_server
from .runtime import FakeCluster


def _cmd_serve(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="miraged serve")
    ap.add_argument("--cluster", required=True, help="Path to cluster.json")
    ap.add_argument("--db", default="/data/mirage/miraged/miraged.db", help="Unified SQLite WAL path")
    ap.add_argument("--log-dir", default="", help="Job log directory (default: <db_dir>/logs)")
    ap.add_argument("--listen", default="127.0.0.1:18980", help="host:port to bind")
    ap.add_argument("--gateway-listen", default="", help="Optional multi-tenant LLM API gateway host:port (e.g. 192.0.2.11:18970)")
    ap.add_argument("--upstream-key-file", default="", help="Optional upstream master API key file for gateway forwarding")
    ap.add_argument("--interval", type=float, default=10.0, help="Probe & health interval seconds")
    ap.add_argument("--min-free-gib", type=float, default=64.0, help="Min MemAvailable GiB after stop")
    ap.add_argument("--no-collect", action="store_true", help="Serve stored DB without SSH probes")
    ap.add_argument("--read-only", action="store_true", help="Disable live cluster mutations")
    ap.add_argument("--disk-write-level", default="", choices=["", "ram_only", "minimal", "low", "standard"], help="NVMe endurance mode (default: low)")
    args = ap.parse_args(argv)

    cluster = load_cluster(args.cluster)
    log_dir = args.log_dir or os.path.join(os.path.dirname(os.path.abspath(args.db)), "logs")
    host, port_str = args.listen.rsplit(":", 1)
    daemon = MirageDaemon(
        cluster=cluster,
        db_path=args.db,
        log_dir=log_dir,
        interval_s=args.interval,
        min_free_gib=args.min_free_gib,
        collect=not args.no_collect,
        control_enabled=not args.read_only,
        disk_write_level=args.disk_write_level or None,
    )
    server = make_server(daemon, host, int(port_str))
    gw_server = None
    gw_thread = None
    if args.gateway_listen:
        gw_host, gw_port_str = args.gateway_listen.rsplit(":", 1)
        gw_server, gw_state = make_gateway_server(
            daemon,
            gw_host,
            int(gw_port_str),
            upstream_key_file=args.upstream_key_file or None,
        )
        gw_thread = threading.Thread(target=gw_server.serve_forever, name="miraged-gateway", daemon=True)
        gw_thread.start()
        print(
            f"miraged gateway listening on {gw_state.info()['url']} -> {gw_state.info()['upstream']}",
            flush=True,
        )

    def _stop(_sig: int, _frame: object) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()
        if gw_server is not None:
            threading.Thread(target=gw_server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    print(f"miraged listening on http://{host}:{port_str} (cluster={cluster['name']}, db={args.db})", flush=True)
    try:
        server.serve_forever()
    finally:
        if gw_server is not None:
            gw_server.shutdown()
            gw_server.server_close()
        server.server_close()
        daemon.close()
    return 0


def _cmd_plan(argv: list[str]) -> int:
    """Dry-run a full recipe switch against FakeCluster and print the exact command plan."""
    ap = argparse.ArgumentParser(prog="miraged plan")
    ap.add_argument("--cluster", required=True)
    ap.add_argument("--from", dest="frm", default="dsv41-1214-uncensored")
    ap.add_argument("--to", dest="to", default="glm53-fp8")
    args = ap.parse_args(argv)

    cluster = load_cluster(args.cluster)
    with tempfile.TemporaryDirectory() as td:
        tmp_daemon = MirageDaemon(
            cluster=cluster,
            db_path=os.path.join(td, "plan.db"),
            log_dir=os.path.join(td, "logs"),
            collect=False,
            control_enabled=False,
            start_background=False,
        )
        recipes = tmp_daemon.models.list_recipes()
        fake = FakeCluster(cluster, recipes, active_recipe_id=args.frm)
        tmp_daemon.close()

        daemon = MirageDaemon(
            cluster=cluster,
            db_path=os.path.join(td, "plan2.db"),
            log_dir=os.path.join(td, "logs2"),
            collect=True,
            control_enabled=True,
            remote_fn=fake.remote,
            http_fn=fake.http,
            sleep_fn=lambda _s: None,
            start_background=False,
        )
        target = daemon.models.get_recipe(args.to)
        prev = daemon.models.get_recipe(args.frm)
        if target is None:
            raise SystemExit(f"unknown recipe: {args.to}")
        logs: list[str] = []
        res = daemon.runtime.activate(target=target, all_recipes=daemon.models.list_recipes(), previous=prev, log_fn=logs.append)
        daemon.close()
        print(json.dumps({"result": res, "logs": logs, "commands": fake.commands}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("usage: python3 -m miraged <serve|plan|ctl> [args...]", file=sys.stderr)
        return 2
    cmd, rest = args[0], args[1:]
    if cmd == "serve":
        return _cmd_serve(rest)
    if cmd == "plan":
        return _cmd_plan(rest)
    if cmd == "ctl":
        return run_cli(rest)
    print(f"unknown subcommand: {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
