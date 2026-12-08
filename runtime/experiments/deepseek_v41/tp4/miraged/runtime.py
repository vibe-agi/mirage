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
import subprocess
import threading
import time
from typing import Any, Callable

from .config import remote_argv
from .telemetry import http_get

DROP_CACHES = "sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory"
LIVE_STATES = ("running", "restarting", "paused")
UNIT_UP = ("active", "activating", "reloading", "deactivating")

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

    def stop_all(self, recipes: list[dict[str, Any]], log_fn: Callable[[str], None]) -> None:
        head = self.cluster["frontend_host"]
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
                self._must(h, ["docker", "update", "--restart=unless-stopped", c], 60)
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
        if url.endswith("/metrics"):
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
