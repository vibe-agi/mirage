#!/usr/bin/env python3
"""Boot-time cluster auto-restorer for `miraged`.

Runs once per boot (`miraged-autorestore.service`) on the hub Spark:
1. Guards against late runs (`uptime <= MAX_UPTIME_S`) and repeats (`boot-<boot_id>` stamp).
2. Waits for `miraged` API and for every Spark in `cluster.json` (docker + GPU + Mirage boot units).
3. Reads `desired_serving.recipe_id` directly from `GET /api/overview` (no docker-exit heuristics!).
4. If the desired Recipe is not already healthy, calls `POST /api/recipes/<id>/activate` and waits
   for the activation job to succeed (up to 3 attempts).
"""
from __future__ import annotations

import datetime
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from typing import Any

from .config import load_cluster, remote_argv

MAX_UPTIME_S = 1800
WAIT_S = 1200
TUNING_WAIT_S = 300
ATTEMPTS = 3


def log(msg: str, log_file: str | None = None) -> None:
    line = f"{datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} {msg}"
    print(line, flush=True)
    if log_file:
        try:
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


def _http(hub: str, method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 15.0) -> dict[str, Any]:
    url = hub.rstrip("/") + path
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
        headers["X-Mirage-Control"] = "1"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _wait(what: str, fn, limit_s: float, every_s: float = 10.0, log_file: str | None = None) -> bool:
    t0 = time.time()
    while True:
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, str(exc)[:140]
        if ok:
            log(f"{what}: ready after {time.time() - t0:.0f}s", log_file)
            return True
        if time.time() - t0 >= limit_s:
            log(f"{what}: NOT ready after {limit_s:.0f}s ({detail})", log_file)
            return False
        time.sleep(every_s)


def decide_target(overview: dict[str, Any]) -> tuple[str | None, str]:
    """Choose the Recipe to restore solely from `miraged`'s durable `desired_serving` intent."""
    desired = (overview.get("desired_serving") or {}).get("recipe_id")
    if not desired:
        return None, "no desired_serving recipe recorded"
    active = overview.get("active_recipe_id")
    health = (overview.get("health") or {}).get("status")
    if active == desired and health == "ok":
        return None, f"{desired} is already active and healthy"
    return str(desired), f"desired={desired}, active={active or 'none'}, health={health or 'unknown'}"


def activate_and_wait(hub: str, recipe_id: str, timeout_s: float = 1200.0) -> tuple[bool, str]:
    resp = _http(hub, "POST", f"/api/recipes/{recipe_id}/activate", {"actor": "autorestore", "force": True})
    job_id = resp["job"]["job_id"]
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        time.sleep(3.0)
        j = _http(hub, "GET", f"/api/jobs/{job_id}")["job"]
        st = j["state"]
        if st == "succeeded":
            return True, f"job {job_id} succeeded"
        if st in ("failed", "cancelled", "preempted", "interrupted"):
            return False, f"job {job_id} {st}: {j.get('error')}"
    return False, f"job {job_id} still running after {timeout_s:.0f}s"


def main() -> int:
    hub = os.environ.get("MIRAGED_HUB", "http://127.0.0.1:18980")
    cluster_path = os.environ.get("MIRAGED_CLUSTER", os.path.expanduser("~/miraged/cluster.json"))
    state_dir = os.environ.get("MIRAGED_AUTORESTORE_STATE", "/data/mirage/miraged/autorestore")
    log_file = os.path.join(state_dir, "autorestore.log")
    dry_run = os.environ.get("AUTORESTORE_DRY_RUN") == "1"
    ignore_guard = os.environ.get("AUTORESTORE_IGNORE_GUARD") == "1"

    boot_id = open("/proc/sys/kernel/random/boot_id", encoding="utf-8").read().strip()
    uptime = float(open("/proc/uptime", encoding="utf-8").read().split()[0])
    log(f"start boot={boot_id[:8]} uptime={uptime:.0f}s dry={dry_run}", log_file)

    if not ignore_guard:
        if uptime > MAX_UPTIME_S:
            log(f"uptime {uptime:.0f}s > {MAX_UPTIME_S}s: not a fresh boot, exiting", log_file)
            return 0
        stamp = os.path.join(state_dir, f"boot-{boot_id}")
        if os.path.exists(stamp):
            log(f"already ran for boot {boot_id[:8]}, exiting", log_file)
            return 0
        os.makedirs(state_dir, exist_ok=True)
        with open(stamp, "w", encoding="utf-8") as f:
            f.write(f"{time.time()}\n")

    cluster = load_cluster(cluster_path)
    local_host = socket.gethostname()

    if not _wait("miraged API", lambda: ("cluster" in _http(hub, "GET", "/api/overview"), ""), WAIT_S, 5.0, log_file):
        return 1

    probe_sh = (
        "docker info --format '{{.ServerVersion}}' >/dev/null 2>&1 && echo docker-ok; "
        "nvidia-smi -L >/dev/null 2>&1 && echo gpu-ok; "
        "systemctl list-jobs --no-legend --no-pager 2>/dev/null | awk '$2 ~ /^mirage-/ {print \"pending:\" $2}'"
    )

    def probe_hosts() -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for h in cluster["host_names"]:
            p = subprocess.run(remote_argv(cluster, h, ["sh", "-c", probe_sh], local_host), capture_output=True, text=True, timeout=30)
            out[h] = p.stdout.split() if p.returncode == 0 else [f"rc={p.returncode}"]
        return out

    def hosts_ready() -> tuple[bool, str]:
        res = probe_hosts()
        bad = [h for h, w in res.items() if "docker-ok" not in w or "gpu-ok" not in w]
        return not bad, f"waiting on {', '.join(bad)}"

    def tuning_done() -> tuple[bool, str]:
        res = probe_hosts()
        pend = [h for h, w in res.items() if any(x.startswith("pending:") for x in w)]
        return not pend, f"pending boot units on {', '.join(pend)}"

    if not _wait("all Sparks (docker + GPU)", hosts_ready, WAIT_S, 15.0, log_file):
        return 1
    _wait("Mirage boot tuning units", tuning_done, TUNING_WAIT_S, 15.0, log_file)

    ov = _http(hub, "GET", "/api/overview")
    target, reason = decide_target(ov)
    log(f"decision: {target or 'noop'} ({reason})", log_file)
    if not target or dry_run:
        return 0

    for attempt in range(1, ATTEMPTS + 1):
        log(f"activating {target} (attempt {attempt}/{ATTEMPTS})", log_file)
        ok, detail = activate_and_wait(hub, target)
        log(f"  result: ok={ok} ({detail})", log_file)
        if ok:
            return 0
        time.sleep(30.0)
    log(f"FAILED to restore {target} after {ATTEMPTS} attempts", log_file)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
