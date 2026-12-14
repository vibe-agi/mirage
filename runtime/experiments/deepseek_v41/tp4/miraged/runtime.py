"""Atomic 4-Spark Recipe Runtime Activator & Deterministic FakeCluster Simulator.

Executes safe, idempotent model transitions strictly inside `recipe_switch` jobs:
  1. preflight : verify every target container exists & systemd unit is loaded (nothing stopped on error)
  2. stop      : stop every running recipe (systemd unit first, then rank containers) + verify frontend port free
  3. reclaim   : drop page cache + compact_memory across all 4 Sparks + wait until MemAvailable >= min_free_gib
  4. start     : systemd_containers (followers r3..r1 -> reset-failed & start unit) or parallel docker start
  5. wait      : poll target health endpoint with early container-exit / unit-failed detection
  6. rollback  : on post-preflight failure, automatically stop target, reclaim memory, and restore previous recipe
"""
from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from typing import Any, Callable

from .config import remote_argv
from .telemetry import http_get

DROP_CACHES = "sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory"
LIVE_STATES = ("running", "restarting", "paused")
UNIT_UP = ("active", "activating", "reloading", "deactivating")
NVME_CACHE_DIR = "/data/dgpp-nvme-cache"
NVME_BINDING_RE = re.compile(r"^(?:[A-Za-z0-9_-]+/)?[0-9a-f]{16}$")
NVME_OPEN_LOG_RE = re.compile(r"/data/dgpp-nvme-cache/((?:[A-Za-z0-9_-]+/)?[0-9a-f]{16})/rank0\.slab")
CONTAINER_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

_NVME_SCAN_PY = (
    "import json,os,re;"
    "root='/data/dgpp-nvme-cache';"
    "pat=re.compile(r'^[0-9a-f]{16}$');"
    "sub=re.compile(r'^[A-Za-z0-9_-]+$');"
    "out={'exists':os.path.isdir(root),'dirs':[],'fs_free_bytes':0};"
    "os.path.isdir(root) and out.update(fs_free_bytes=(lambda s:s.f_bavail*s.f_frsize)(os.statvfs(root)));"
    "rec=lambda p,nm:("
    "{'binding':nm,'bytes':sum(max(st.st_blocks*512,st.st_size) for f in os.listdir(p) for st in [os.lstat(os.path.join(p,f))] if os.path.isfile(os.path.join(p,f))),"
    "'has_index':any(f.endswith('.index') for f in os.listdir(p)),"
    "'mtime':max([os.lstat(p).st_mtime]+[os.lstat(os.path.join(p,f)).st_mtime for f in os.listdir(p)])}"
    ");"
    "cands=[];"
    "[(cands.append((os.path.join(root,nm),nm)) if pat.match(nm) else ("
    "[cands.append((os.path.join(root,nm,cn),nm+'/'+cn)) for cn in sorted(os.listdir(os.path.join(root,nm))) if pat.match(cn) and os.path.isdir(os.path.join(root,nm,cn)) and not os.path.islink(os.path.join(root,nm,cn))]"
    " if sub.match(nm) else None)) for nm in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root,nm)) and not os.path.islink(os.path.join(root,nm))] if out['exists'] else None;"
    "[out['dirs'].append(rec(p,nm)) for p,nm in cands];"
    "print(json.dumps(out))"
)

RemoteFn = Callable[[str, list[str], int], tuple[int, str, str]]
HttpFn = Callable[[str, float], tuple[int, bytes]]


class RuntimeSwitchError(RuntimeError):
    def __init__(self, message: str, *, rolled_back: bool = False) -> None:
        super().__init__(message)
        self.rolled_back = rolled_back


def _fmt_s(sec: float) -> str:
    s = int(max(0.0, sec))
    return f"{s}s" if s < 120 else f"{s // 60}m{s % 60:02d}s"


class ClusterRuntime:
    """Executes real SSH/docker/systemctl recipe activations and thermal governor restores."""

    def __init__(
        self,
        *,
        cluster: dict[str, Any],
        local_host: str,
        min_free_gib: float = 64.0,
        poll_s: float = 5.0,
        remote_fn: RemoteFn | None = None,
        http_fn: HttpFn = http_get,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.cluster = cluster
        self.local_host = local_host
        self.min_free_gib = float(min_free_gib)
        self.poll_s = float(poll_s)
        self.run: RemoteFn = remote_fn or self._ssh
        self.http = http_fn
        self.sleep = sleep_fn
        self.clock = clock_fn

    def _ssh(self, host: str, argv: list[str], timeout: int) -> tuple[int, str, str]:
        try:
            p = subprocess.run(
                remote_argv(self.cluster, host, argv, self.local_host),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired:
            return 124, "", f"timed out after {timeout}s"

    def _must(self, host: str, argv: list[str], timeout: int = 120) -> str:
        rc, out, err = self.run(host, argv, timeout)
        if rc != 0:
            raise RuntimeSwitchError(f"{host}: `{' '.join(argv)}` rc={rc}: {(err or out).strip()[-200:]}")
        return out

    def _query(self, host: str, argv: list[str], timeout: int = 30, missing: str | None = None) -> str:
        rc, out, err = 1, "", ""
        for attempt in range(3):
            rc, out, err = self.run(host, argv, timeout)
            if rc == 0:
                return out.strip()
            if missing is not None and "no such object" in (err + out).lower():
                return missing
            if attempt < 2:
                self.sleep(min(2.0, self.poll_s))
        raise RuntimeSwitchError(f"query {host}: `{' '.join(argv)}` rc={rc}: {(err or out).strip()[-200:]}")

    @staticmethod
    def _parallel(fn: Callable[[Any], None], items: Any) -> None:
        errors: list[Exception] = []
        threads: list[threading.Thread] = []

        def call(item: Any) -> None:
            try:
                fn(item)
            except Exception as exc:
                errors.append(exc)

        for x in items:
            t = threading.Thread(target=call, args=(x,), daemon=True)
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
        if errors:
            raise errors[0]

    def container_states(self, recipe: dict[str, Any]) -> list[str]:
        deploy = recipe["deploy"]
        hosts = deploy["hosts"]
        containers = deploy["containers"]
        res: dict[int, str] = {}

        def one(i: int) -> None:
            res[i] = self._query(
                hosts[i],
                ["docker", "inspect", "-f", "{{.State.Status}}", containers[i]],
                missing="missing",
            )

        self._parallel(one, range(len(containers)))
        return [res[i] for i in range(len(containers))]

    def unit_state(self, recipe: dict[str, Any], prop: str = "ActiveState") -> str | None:
        unit = recipe["deploy"].get("unit")
        if not unit:
            return None
        return self._query(
            self.cluster["frontend_host"],
            ["systemctl", "--user", "show", "-p", prop, "--value", unit],
        )

    def restore_thermal_governor(self) -> bool:
        """Restore default 2418 MHz governor ceiling on all 4 Sparks after a T_CEIL lease."""
        ok = True
        cmd = [
            "sudo", "-n", "bash", "-c",
            'printf \'GOVERNOR_ARGS=""\\n\' > /etc/default/mirage-thermal-governor && systemctl restart mirage-thermal-governor',
        ]
        for host in self.cluster["host_names"]:
            rc, _, _ = self.run(host, cmd, 30)
            if rc != 0:
                ok = False
        return ok

    def preflight(self, recipe: dict[str, Any], log_fn: Callable[[str], None]) -> None:
        deploy = recipe["deploy"]
        states = self.container_states(recipe)
        missing = [f"{c}@{h}" for h, c, s in zip(deploy["hosts"], deploy["containers"], states) if s == "missing"]
        if missing:
            raise RuntimeSwitchError(f"missing container(s): {', '.join(missing)}")
        if deploy.get("unit") and self.unit_state(recipe, "LoadState") != "loaded":
            raise RuntimeSwitchError(f"systemd unit {deploy['unit']} not loaded on {self.cluster['frontend_host']}")
        log_fn(f"preflight ok: {recipe['recipe_id']} ({len(deploy['containers'])} containers)")

    def nvme_kv_metrics(self) -> dict[str, Any]:
        """Query live DGPP NVMe KV cache + prefix cache stats from `/metrics` JSON (non-blocking)."""
        url = f"http://{self.cluster['frontend']}/metrics"
        try:
            code, body = self.http(url, 3.0)
        except Exception:
            return {"supported": False, "enabled": False}
        if code != 200 or not body:
            return {"supported": False, "enabled": False}
        try:
            doc = json.loads(body.decode("utf-8", errors="replace"))
        except ValueError:
            return {"supported": False, "enabled": False}
        if not isinstance(doc, dict) or not isinstance(doc.get("nvme_cache"), dict):
            return {"supported": False, "enabled": False}
        nc = doc["nvme_cache"]
        pc = doc.get("prefix_cache") if isinstance(doc.get("prefix_cache"), dict) else {}
        return {
            "supported": True,
            "enabled": bool(nc.get("enabled", False)),
            "entries": int(nc.get("entries") or 0),
            "spilled": int(nc.get("spilled") or 0),
            "restored": int(nc.get("restored") or 0),
            "adopted": int(nc.get("adopted") or 0),
            "pending": int(nc.get("pending") or 0),
            "worker_pending": int(nc.get("worker_pending") or 0),
            "bytes_used": int(nc.get("bytes_used") or 0),
            "bytes_total": int(nc.get("bytes_total") or 0),
            "spill_failed": int(nc.get("spill_failed") or 0),
            "restore_failed": int(nc.get("restore_failed") or 0),
            "prefix_slots": int(pc.get("slots") or 0),
            "prefix_entries": int(pc.get("entries") or 0),
            "prefix_hits": int(pc.get("hits") or 0),
            "tokens_saved": int(pc.get("tokens_saved") or 0),
            "skipped_no_slot": int(pc.get("skipped_no_slot") or 0),
        }

    def wait_nvme_kv_flush(
        self, log_fn: Callable[[str], None], *, timeout_s: float = 20.0, required: bool = False,
    ) -> dict[str, Any]:
        """Wait for any in-flight NVMe KV cache spills to finish flushing to disk before stopping."""
        m = self.nvme_kv_metrics()
        deadline = self.clock() + max(1.0, float(timeout_s))
        while (int(m.get("pending") or 0) > 0 or int(m.get("worker_pending") or 0) > 0) and self.clock() < deadline:
            log_fn(
                f"waiting for NVMe KV cache flush (pending={m['pending']}, worker_pending={m['worker_pending']}, "
                f"entries={m['entries']})"
            )
            self.sleep(min(1.0, self.poll_s))
            m = self.nvme_kv_metrics()
            if not m.get("supported"):
                break
        if not m.get("enabled"):
            if required:
                raise RuntimeSwitchError("NVMe KV cache is disabled or metrics unavailable")
        elif int(m.get("pending") or 0) or int(m.get("worker_pending") or 0):
            msg = f"NVMe KV flush timed out: pending={m.get('pending', 0)}/{m.get('worker_pending', 0)}"
            if required:
                raise RuntimeSwitchError(msg)
            log_fn(msg)
        else:
            used_gib = float(m.get("bytes_used") or 0) / float(1024 ** 3)
            log_fn(
                f"NVMe KV cache ready on disk: {m.get('entries', 0)} entries ({used_gib:.2f} GiB), "
                f"pending={m.get('pending', 0)}/{m.get('worker_pending', 0)}"
            )
        return m

    def active_nvme_binding(self, recipe: dict[str, Any] | None) -> str | None:
        """Identify the exact 16-hex NVMe KV cache binding directory currently opened by rank 0."""
        if not isinstance(recipe, dict):
            return None
        deploy = recipe.get("deploy") or {}
        hosts = deploy.get("hosts") or []
        containers = deploy.get("containers") or []
        if not hosts or not containers:
            return None
        c0 = str(containers[0])
        h0 = str(hosts[0])
        if not CONTAINER_NAME_RE.match(c0):
            return None
        rc, out, _ = self.run(
            h0,
            ["bash", "-c", f"since=$(docker inspect -f '{{{{.State.StartedAt}}}}' {c0}) && "
             f"docker logs --since \"$since\" {c0} 2>&1 | grep -oE '/data/dgpp-nvme-cache/([A-Za-z0-9_-]+/)?[0-9a-f]{{16}}/rank0\\.slab' | tail -n 1"],
            15,
        )
        if rc != 0 or not out:
            return None
        m = NVME_OPEN_LOG_RE.search(out.strip())
        if m and NVME_BINDING_RE.match(m.group(1)):
            return m.group(1)
        return None

    def inspect_nvme_kv_cache(self, active_recipe: dict[str, Any] | None) -> dict[str, Any]:
        """Inspect live NVMe KV cache status and classify active vs stale slab directories across all hosts."""
        metrics = self.nvme_kv_metrics()
        hosts = list(self.cluster.get("host_names") or [])
        deploy = (active_recipe.get("deploy") or {}) if isinstance(active_recipe, dict) else {}
        containers = deploy.get("containers") or []
        is_dgpp_running = bool(
            metrics.get("supported")
            or (
                isinstance(active_recipe, dict)
                and (deploy.get("metrics_path") == "/metrics/prometheus"
                     or any("dgpp" in str(c) or "ergo" in str(c) or "dsv41-" in str(c) for c in containers))
            )
        )
        active_binding = self.active_nvme_binding(active_recipe) if is_dgpp_running else None

        host_scans: dict[str, dict[str, Any]] = {}

        def _scan(h: str) -> None:
            rc, out, _ = self.run(h, ["python3", "-c", _NVME_SCAN_PY], 15)
            if rc == 0 and out.strip():
                try:
                    doc = json.loads(out.strip().splitlines()[-1])
                    if isinstance(doc, dict):
                        host_scans[h] = doc
                        return
                except ValueError:
                    pass
            host_scans[h] = {"exists": False, "dirs": [], "fs_free_bytes": 0, "error": True}

        if hosts:
            self._parallel(_scan, hosts)

        all_bindings: dict[str, dict[str, Any]] = {}
        total_bytes_cluster = 0
        active_bytes_cluster = 0
        scan_errors = 0
        for h in hosts:
            sc = host_scans.get(h) or {}
            if sc.get("error"):
                scan_errors += 1
            for entry in sc.get("dirs") or []:
                b = str(entry.get("binding") or "")
                if not NVME_BINDING_RE.match(b):
                    continue
                sz = int(entry.get("bytes") or 0)
                total_bytes_cluster += sz
                is_act = bool(active_binding and b == active_binding)
                if is_act:
                    active_bytes_cluster += sz
                agg = all_bindings.setdefault(b, {
                    "binding": b,
                    "is_active": is_act,
                    "bytes_cluster": 0,
                    "hosts": 0,
                    "has_index": False,
                    "mtime": 0.0,
                })
                agg["bytes_cluster"] += sz
                agg["hosts"] += 1
                if entry.get("has_index"):
                    agg["has_index"] = True
                mt = float(entry.get("mtime") or 0.0)
                if mt > agg["mtime"]:
                    agg["mtime"] = mt

        # A binding can be inactive but reusable by another recipe or rollback.
        # Never discard an index seen on ANY rank, even after a partial scan.
        stale_bindings = sorted(
            b for b, info in all_bindings.items() if not info["is_active"] and not info["has_index"]
        )
        stale_bytes_cluster = sum(all_bindings[b]["bytes_cluster"] for b in stale_bindings)
        gib_div = float(1024 ** 3)
        n_hosts = max(1, len(hosts))
        verified = bool(metrics.get("enabled") and active_binding and not scan_errors
                        and all_bindings.get(active_binding, {}).get("hosts") == n_hosts)
        can_cleanup_stale = bool(stale_bindings) and verified
        pending_total = int(metrics.get("pending") or 0) + int(metrics.get("worker_pending") or 0)
        return {
            "ts": self.clock(),
            "cache_dir": NVME_CACHE_DIR,
            "dgpp_running": is_dgpp_running,
            "active_recipe_id": active_recipe["recipe_id"] if isinstance(active_recipe, dict) else None,
            "active_binding": active_binding,
            "supported": bool(metrics.get("supported")),
            "enabled": bool(metrics.get("enabled")),
            "entries": int(metrics.get("entries") or 0),
            "adopted": int(metrics.get("adopted") or 0),
            "restored": int(metrics.get("restored") or 0),
            "spilled": int(metrics.get("spilled") or 0),
            "pending": pending_total,
            "used_gib": round(float(metrics.get("bytes_used") or 0) / gib_div, 2),
            "capacity_gib_per_host": round(float(metrics.get("bytes_total") or 0) / gib_div, 1),
            "prefix_slots": int(metrics.get("prefix_slots") or 0),
            "prefix_entries": int(metrics.get("prefix_entries") or 0),
            "tokens_saved": int(metrics.get("tokens_saved") or 0),
            "total_disk_gib_cluster": round(total_bytes_cluster / gib_div, 1),
            "total_disk_gib_per_host": round((total_bytes_cluster / n_hosts) / gib_div, 1),
            "active_disk_gib_cluster": round(active_bytes_cluster / gib_div, 1),
            "stale_bindings": stale_bindings,
            "stale_count": len(stale_bindings),
            "stale_disk_gib_cluster": round(stale_bytes_cluster / gib_div, 1),
            "stale_disk_gib_per_host": round((stale_bytes_cluster / n_hosts) / gib_div, 1),
            "can_cleanup_stale": can_cleanup_stale,
            "ready_for_restart": verified and pending_total == 0,
            "scan_errors": scan_errors,
            "bindings": sorted(all_bindings.values(), key=lambda x: (not x["is_active"], -x["mtime"])),
        }

    def cleanup_stale_nvme_kv_cache(
        self,
        active_recipe: dict[str, Any] | None,
        *,
        include_active: bool = False,
        log_fn: Callable[[str], None] = lambda _m: None,
    ) -> dict[str, Any]:
        """Safely delete stale (non-active) NVMe KV cache slab directories across all hosts."""
        before = self.inspect_nvme_kv_cache(active_recipe)
        if include_active:
            if active_recipe or before["dgpp_running"] or before["scan_errors"]:
                raise RuntimeSwitchError("cannot clear active KV cache while serving engine is running")
            targets = sorted(str(b["binding"]) for b in before["bindings"] if NVME_BINDING_RE.match(str(b["binding"])))
        else:
            if not before["stale_bindings"]:
                return {"removed_bindings": [], "freed_gib": 0.0, "status": before}
            if not before["can_cleanup_stale"]:
                raise RuntimeSwitchError(
                    "refusing KV cache cleanup: active binding or cluster scan could not be verified"
                )
            act = before["active_binding"]
            targets = [b for b in before["stale_bindings"] if NVME_BINDING_RE.match(b) and b != act]

        if not targets:
            return {"removed_bindings": [], "freed_gib": 0.0, "status": before}

        paths = [f"{NVME_CACHE_DIR}/{b}" for b in targets]
        hosts = list(self.cluster.get("host_names") or [])
        log_fn(f"cleaning {len(targets)} stale NVMe KV cache dir(s) across {len(hosts)} host(s): {', '.join(targets)}")
        self._parallel(lambda h: self._must(h, ["sudo", "-n", "rm", "-rf", *paths], 60), hosts)
        after = self.inspect_nvme_kv_cache(active_recipe)
        freed_gib = round(max(0.0, before["total_disk_gib_cluster"] - after["total_disk_gib_cluster"]), 1)
        log_fn(f"cleaned {len(targets)} stale NVMe KV dir(s), freed {freed_gib:.1f} GiB across cluster")
        return {"removed_bindings": targets, "freed_gib": freed_gib, "status": after}

    def stop_all(self, recipes: list[dict[str, Any]], log_fn: Callable[[str], None]) -> None:
        head = self.cluster["frontend_host"]
        # Automatically wait for any in-flight NVMe KV cache spills to finish before stopping engines
        self.wait_nvme_kv_flush(log_fn, timeout_s=15.0)
        for rcp in recipes:
            deploy = rcp.get("deploy") or {}
            if not deploy.get("containers"):
                continue
            unit = deploy.get("unit")
            if unit and self.unit_state(rcp) in UNIT_UP:
                log_fn(f"stopping unit {unit} on {head}")
                self._must(head, ["systemctl", "--user", "stop", unit], 120)
            states = self.container_states(rcp)
            up = [i for i, st in enumerate(states) if st in LIVE_STATES]
            if up:
                st_timeout = int(deploy.get("stop_timeout_s", 30))
                log_fn(f"stopping {rcp['recipe_id']}: {len(up)} container(s)")
                self._parallel(
                    lambda i, d=deploy, t=st_timeout: self._must(
                        d["hosts"][i], ["docker", "stop", "-t", str(t), d["containers"][i]], t + 60
                    ),
                    up,
                )
        for rcp in recipes:
            deploy = rcp.get("deploy") or {}
            if not deploy.get("containers"):
                continue
            still = [c for c, s in zip(deploy["containers"], self.container_states(rcp)) if s in LIVE_STATES]
            if still:
                raise RuntimeSwitchError(f"still running after stop: {', '.join(still)}")
            if deploy.get("unit") and self.unit_state(rcp) in UNIT_UP:
                raise RuntimeSwitchError(f"unit {deploy['unit']} still active")
        port = str(self.cluster.get("frontend_port", 18971))
        deadline = self.clock() + 60.0
        while self._query(head, ["ss", "-Htln", f"( sport = :{port} )"]):
            if self.clock() >= deadline:
                raise RuntimeSwitchError(f"port {port} on {head} still bound after stopping all recipes")
            self.sleep(min(2.0, self.poll_s))
        log_fn(f"all recipes stopped; port {port} on {head} is free")

    def _mem_avail_gib(self, host: str) -> float:
        out = self._query(host, ["grep", "MemAvailable", "/proc/meminfo"])
        return int(out.split()[1]) / float(1024 * 1024)

    def reclaim_memory(self, log_fn: Callable[[str], None], *, required_free_gib: float | None = None) -> None:
        hosts = self.cluster["host_names"]
        target_free = max(self.min_free_gib, float(required_free_gib or 0.0))

        def drop(h: str) -> None:
            rc, _, _ = self.run(h, ["sudo", "-n", "sh", "-c", DROP_CACHES], 180)
            if rc != 0:
                img = self.cluster.get("image")
                if not img:
                    raise RuntimeSwitchError(f"{h}: sudo drop_caches failed and no cluster image configured")
                self._must(
                    h,
                    ["docker", "run", "--rm", "--privileged", "--network", "none", "--user", "0:0",
                     "--entrypoint", "/bin/sh", img, "-c", DROP_CACHES],
                    240,
                )

        self._parallel(drop, hosts)
        deadline = self.clock() + 300.0
        while True:
            mem = {h: self._mem_avail_gib(h) for h in hosts}
            low = {h: v for h, v in mem.items() if v < target_free}
            if not low:
                log_fn("memory reclaimed: " + " / ".join(f"{h}={mem[h]:.1f}GiB" for h in hosts))
                return
            if self.clock() >= deadline:
                detail = ", ".join(f"{h}={v:.1f}GiB" for h, v in low.items())
                raise RuntimeSwitchError(f"memory reclaim timeout (need >= {target_free:.0f}GiB; {detail})")
            self.sleep(min(5.0, self.poll_s))

    def start_recipe(self, recipe: dict[str, Any], log_fn: Callable[[str], None]) -> None:
        deploy = recipe["deploy"]
        head = self.cluster["frontend_host"]
        if deploy.get("kind") == "systemd_containers":
            for r in range(len(deploy["containers"]) - 1, 0, -1):
                h, c = deploy["hosts"][r], deploy["containers"][r]
                restart = "no" if deploy.get("attached_workers") else "unless-stopped"
                self._must(h, ["docker", "update", f"--restart={restart}", c], 60)
                self._must(h, ["docker", "start", c], 120)
                log_fn(f"started {c} on {h}")
            self.run(head, ["systemctl", "--user", "reset-failed", deploy["unit"]], 30)
            self._must(head, ["systemctl", "--user", "start", deploy["unit"]], 120)
            log_fn(f"started unit {deploy['unit']} on {head}")
        else:
            self._parallel(
                lambda i: self._must(deploy["hosts"][i], ["docker", "start", deploy["containers"][i]], 120),
                range(len(deploy["containers"])),
            )
            log_fn(f"started {len(deploy['containers'])} containers for {recipe['recipe_id']}")

    def _is_healthy(self, recipe: dict[str, Any]) -> tuple[bool, str]:
        deploy = recipe["deploy"]
        url = f"http://{self.cluster['frontend']}{deploy.get('health_path') or '/healthz'}"
        try:
            code, body = self.http(url, 10.0)
        except Exception as exc:
            return False, f"unreachable ({str(exc)[:80]})"
        if deploy.get("health_mode") == "prometheus":
            return code == 200, f"HTTP {code}"
        try:
            d = json.loads((body or b"{}").decode("utf-8", errors="replace"))
        except ValueError:
            return False, f"HTTP {code} invalid JSON"
        ok = code == 200 and d.get("status") == "ok" and not d.get("backend_failure")
        return ok, f"status={d.get('status')}"

    def wait_healthy(self, recipe: dict[str, Any], log_fn: Callable[[str], None]) -> None:
        deploy = recipe["deploy"]
        started_idxs = (
            list(range(1, len(deploy["containers"])))
            if deploy.get("kind") == "systemd_containers"
            else list(range(len(deploy["containers"])))
        )
        t0 = self.clock()
        timeout_s = float(deploy.get("start_timeout_s", 600))
        deadline = t0 + timeout_s
        checks = 0
        prev_dead: set[str] = set()
        while True:
            ok, note = self._is_healthy(recipe)
            if ok:
                log_fn(f"{recipe['recipe_id']} healthy after {_fmt_s(self.clock() - t0)}")
                return
            checks += 1
            if checks % 2 == 0:
                try:
                    u = self.unit_state(recipe) if deploy.get("unit") else None
                    st = self.container_states(recipe)
                except RuntimeSwitchError:
                    u, st = None, None
                if u == "failed":
                    raise RuntimeSwitchError(f"unit {deploy['unit']} failed")
                if st is not None:
                    dead = {deploy["containers"][i] for i in started_idxs if st[i] in ("exited", "dead", "missing")}
                    if dead & prev_dead:
                        raise RuntimeSwitchError(f"containers exited during start: {', '.join(sorted(dead & prev_dead))}")
                    prev_dead = dead
            if self.clock() >= deadline:
                raise RuntimeSwitchError(f"not healthy within {_fmt_s(timeout_s)} ({note})")
            self.sleep(self.poll_s)

    @staticmethod
    def _recipe_reclaim_target_gib(recipe: dict[str, Any]) -> float:
        rp = recipe.get("runtime_profile") or {}
        if rp.get("rank_memory_gib") and recipe.get("admission", {}).get("per_rank_gib"):
            # Wait for the allocated bytes plus the requested reserve, using
            # the actual placement of vision, vocabulary and draft matrices.
            return min(
                112.0,
                max(r["used_gib"] - r["os_baseline_gib"] for r in recipe["admission"]["per_rank_gib"])
                + float(rp.get("mem_floor_gib", 8.0)),
            )
        w = float(rp.get("weights_per_rank_gib") or 0.0)
        if w <= 0.0:
            return 0.0
        kv = float(rp.get("kv_gib_override") or 0.0)
        dr = float(rp.get("drafter_gib") or 0.0)
        ws = float(rp.get("workspace_gib") or 0.0)
        # Cap at 112 GiB so dense 100+ GiB recipes wait for full GPU/page-cache release
        # without deadlocking on a 128 GiB host with ~8-12 GiB OS footprint.
        return min(112.0, w + kv + dr + ws)

    def activate(
        self,
        *,
        target: dict[str, Any],
        all_recipes: list[dict[str, Any]],
        previous: dict[str, Any] | None = None,
        log_fn: Callable[[str], None] = lambda _m: None,
        step_fn: Callable[[int, str, dict[str, Any] | None], None] = lambda _i, _s, _d=None: None,
    ) -> dict[str, Any]:
        """Full atomic switch with automatic rollback to `previous` on post-preflight failure."""
        cur_step = 0
        try:
            step_fn(0, "running", {"recipe_id": target["recipe_id"]})
            self.preflight(target, log_fn)
            step_fn(0, "succeeded", {"recipe_id": target["recipe_id"]})
        except Exception as exc:
            step_fn(0, "failed", {"error": str(exc)[:200]})
            raise

        try:
            cur_step = 1
            step_fn(1, "running", None)
            self.stop_all(all_recipes, log_fn)
            step_fn(1, "succeeded", None)

            cur_step = 2
            step_fn(2, "running", None)
            self.reclaim_memory(log_fn, required_free_gib=self._recipe_reclaim_target_gib(target))
            step_fn(2, "succeeded", None)

            cur_step = 3
            step_fn(3, "running", None)
            self.start_recipe(target, log_fn)
            step_fn(3, "succeeded", None)

            cur_step = 4
            step_fn(4, "running", None)
            self.wait_healthy(target, log_fn)
            step_fn(4, "succeeded", None)
            return {"outcome": "ok", "active_recipe_id": target["recipe_id"], "rolled_back": False}
        except Exception as exc:
            step_fn(cur_step, "failed", {"error": str(exc)[:200]})
            log_fn(f"activation failed ({exc}); starting rollback")
            self.stop_all(all_recipes, log_fn)
            if previous is not None and previous["recipe_id"] != target["recipe_id"]:
                self.reclaim_memory(log_fn, required_free_gib=self._recipe_reclaim_target_gib(previous))
                self.start_recipe(previous, log_fn)
                self.wait_healthy(previous, log_fn)
                raise RuntimeSwitchError(
                    f"activation failed ({exc}); rolled back to {previous['recipe_id']}",
                    rolled_back=True,
                ) from exc
            raise


class FakeCluster:
    """Deterministic in-memory 4-Spark simulator for offline tests & `--plan` dry runs."""

    def __init__(
        self,
        cluster: dict[str, Any],
        recipes: list[dict[str, Any]],
        *,
        active_recipe_id: str | None = None,
        fail_health_for: set[str] | None = None,
        missing_containers: set[tuple[str, str]] | None = None,
    ) -> None:
        self.cluster = cluster
        self.recipes = {r["recipe_id"]: r for r in recipes}
        self.containers: dict[tuple[str, str], str] = {}
        self.units: dict[str, str] = {}
        self.mem_gib: dict[str, float] = {h: 112.0 for h in cluster["host_names"]}
        self.commands: list[tuple[str, list[str]]] = []
        self.fail_health_for = set(fail_health_for or set())
        self.missing = set(missing_containers or set())
        self.port_bound = False
        self.nvme_active_binding: str | None = None
        self.nvme_dirs: dict[str, dict[str, dict[str, Any]]] = {h: {} for h in cluster["host_names"]}
        self.nvme_metrics: dict[str, Any] | None = None

        for r in recipes:
            d = r["deploy"]
            is_active = r["recipe_id"] == active_recipe_id
            for h, c in zip(d["hosts"], d["containers"]):
                if (h, c) not in self.missing:
                    self.containers[(h, c)] = "running" if is_active else "exited"
            if d.get("unit"):
                self.units[d["unit"]] = "active" if is_active else "inactive"
            if is_active:
                self.port_bound = True
                for h in cluster["host_names"]:
                    self.mem_gib[h] = 28.0

    def active_recipe(self) -> dict[str, Any] | None:
        for r in self.recipes.values():
            d = r["deploy"]
            if all(self.containers.get((h, c)) == "running" for h, c in zip(d["hosts"], d["containers"])):
                return r
        return None

    def remote(self, host: str, argv: list[str], _timeout: int) -> tuple[int, str, str]:
        self.commands.append((host, list(argv)))
        if argv[:3] == ["docker", "inspect", "-f"]:
            c = argv[-1]
            st = self.containers.get((host, c))
            if st is None:
                return 1, "", f"Error: No such object: {c}"
            return 0, st + "\n", ""
        if argv[:2] == ["docker", "stop"]:
            c = argv[-1]
            if (host, c) in self.containers:
                self.containers[(host, c)] = "exited"
            self._recompute_port()
            return 0, c + "\n", ""
        if argv[:2] == ["docker", "start"]:
            c = argv[-1]
            if (host, c) not in self.containers:
                return 1, "", f"No such container: {c}"
            self.containers[(host, c)] = "running"
            self._recompute_port()
            return 0, c + "\n", ""
        if argv[:2] == ["docker", "update"]:
            return 0, "", ""
        if argv[:3] == ["systemctl", "--user", "show"]:
            prop = argv[4]
            unit = argv[-1]
            if prop == "LoadState":
                return 0, ("loaded\n" if unit in self.units else "not-found\n"), ""
            return 0, self.units.get(unit, "inactive") + "\n", ""
        if argv[:3] == ["systemctl", "--user", "stop"]:
            unit = argv[-1]
            self.units[unit] = "inactive"
            for r in self.recipes.values():
                if r["deploy"].get("unit") == unit:
                    self.containers[(host, r["deploy"]["containers"][0])] = "exited"
            self._recompute_port()
            return 0, "", ""
        if argv[:3] == ["systemctl", "--user", "start"]:
            unit = argv[-1]
            self.units[unit] = "active"
            for r in self.recipes.values():
                if r["deploy"].get("unit") == unit:
                    self.containers[(host, r["deploy"]["containers"][0])] = "running"
            self._recompute_port()
            return 0, "", ""
        if argv[:3] == ["systemctl", "--user", "reset-failed"]:
            return 0, "", ""
        if argv[:2] == ["ss", "-Htln"]:
            return 0, ("LISTEN 0 128 0.0.0.0:18971\n" if self.port_bound else ""), ""
        if argv[:2] == ["sudo", "-n"] and "drop_caches" in " ".join(argv):
            self.mem_gib[host] = 110.0
            return 0, "", ""
        if argv[:2] == ["sudo", "-n"] and "mirage-thermal-governor" in " ".join(argv):
            return 0, "", ""
        if argv[:4] == ["sudo", "-n", "rm", "-rf"]:
            for p in argv[4:]:
                if p.startswith(NVME_CACHE_DIR + "/"):
                    b = p[len(NVME_CACHE_DIR) + 1:].strip("/")
                    self.nvme_dirs.get(host, {}).pop(b, None)
            return 0, "", ""
        if argv[:2] == ["bash", "-c"] and "docker logs" in argv[2] and "/data/dgpp-nvme-cache/" in argv[2]:
            if self.nvme_active_binding:
                return 0, f"/data/dgpp-nvme-cache/{self.nvme_active_binding}/rank0.slab\n", ""
            return 0, "", ""
        if argv[:2] == ["python3", "-c"] and "/data/dgpp-nvme-cache" in argv[2]:
            hmap = self.nvme_dirs.get(host) or {}
            dirs = [
                {"binding": b, "bytes": int(v.get("bytes", 0)), "has_index": bool(v.get("has_index", True)), "mtime": float(v.get("mtime", 1000.0))}
                for b, v in sorted(hmap.items())
            ]
            return 0, json.dumps({"exists": True, "dirs": dirs, "fs_free_bytes": 1000 * (1024 ** 3)}) + "\n", ""
        if argv[:2] == ["grep", "MemAvailable"]:
            kb = int(self.mem_gib.get(host, 110.0) * 1024 * 1024)
            return 0, f"MemAvailable: {kb} kB\n", ""
        return 0, "", ""

    def _recompute_port(self) -> None:
        self.port_bound = self.active_recipe() is not None

    def http(self, url: str, _timeout: float) -> tuple[int, bytes]:
        act = self.active_recipe()
        if act is None or act["recipe_id"] in self.fail_health_for:
            return 503, b'{"status":"starting"}'
        if url.endswith("/metrics") and self.nvme_metrics is not None:
            return 200, json.dumps(self.nvme_metrics).encode("utf-8")
        if url.endswith("/metrics") or url.endswith("/metrics/prometheus"):
            body = (
                f'mirage_num_running_reqs 0\n'
                f'mirage_num_queue_reqs 0\n'
                f'mirage_spec_accept_length 4.8\n'
                f'mirage_token_usage 0.12\n'
                f'mirage_generation_tokens_total{{model_name="{act["served_model"]}"}} 1200\n'
            )
            return 200, body.encode("utf-8")
        if url.endswith("/health"):
            return 200, b"ok"
        doc = {
            "status": "ok",
            "backend_failure": False,
            "model": act["served_model"],
            "busy": False,
            "resident": {"active": 0, "queued": 0},
            "stats": {"requests": 10, "generated_tokens": 2400, "last_decode_tokens_per_s": 88.5},
        }
        return 200, json.dumps(doc).encode("utf-8")
