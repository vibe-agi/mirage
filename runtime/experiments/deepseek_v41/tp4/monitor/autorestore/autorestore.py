#!/usr/bin/env python3
"""After a power loss or a reboot, bring back the model that was serving at the end (asked for 2026-11-19, after
the four Sparks were unplugged and the service stayed down for four hours: no container restarts by itself).

Runs once per boot as the user unit mirage-autorestore.service on the monitor host, after the monitor:
1. Guard: acts only within MAX_UPTIME_S of boot and once per boot id (a stamp in STATE_DIR).
2. Waits (up to WAIT_S) for the monitor's API and for every machine of the monitor's cluster file: reachable, docker
   and the GPU answering; then up to TUNING_WAIT_S for their Mirage boot units (host tuning ...) to finish.
3. Reads which containers the end of the last boot stopped. On each machine: after a power loss, State.ExitCode 255
   with State.FinishedAt after that machine's boot (the docker daemon records the containers that were running so
   when it starts after an unclean stop; FINISH_MARGIN_S allows for a clock set late at boot); after an orderly
   shutdown or reboot, any exit code with FinishedAt within SHUTDOWN_WINDOW_S before the previous boot's last journal
   entry (the shutdown stops every running container then; the monitor's switches stop them at other times).
4. Maps them to the monitor's models (the monitor's own cluster / backends loaders, so the names always agree): the
   model whose containers stopped last; GLM test containers (names starting "glm" that belong to no model: a test
   window, which always ends on mirage-glm) stopped last -> mirage-glm; nothing, or only unknown containers ->
   nothing was serving: it does nothing.
5. If the monitor already shows a model fully up, it does nothing (someone restored it already). Otherwise it asks
   the monitor to switch -- the same POST as the page's model selector -- waits, verifies, and tries up to 3 times.

It never stops, removes or starts a container itself; the monitor's switch does that, as for a switch from the page.
Test hooks (environment): AUTORESTORE_DRY_RUN=1 (decide, never switch), AUTORESTORE_IGNORE_GUARD=1 (neither the uptime
guard nor the stamp), AUTORESTORE_FIXTURE=<json file> ({"host": ["container", ...]}: the killed containers instead of
docker's). Log: stdout (the unit's journal) and LOG_FILE.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request

MONITOR_DIR = os.environ.get("AUTORESTORE_MONITOR_DIR", "/home/null/mirage-monitor")
HUB = os.environ.get("AUTORESTORE_HUB", "http://100.64.0.10:18980")
HOME_DIR = os.environ.get("AUTORESTORE_DIR", "/home/null/mirage-autorestore")
STATE_DIR = os.path.join(HOME_DIR, "state")
LOG_FILE = os.path.join(HOME_DIR, "autorestore.log")
MAX_UPTIME_S = 1800         # a later start of the unit (no reboot) does nothing
WAIT_S = 1200               # for the monitor and every machine after power-on
TUNING_WAIT_S = 300         # for the machines' Mirage boot units (host tuning ...), then it goes on without them
FINISH_MARGIN_S = 300       # a container's recorded end may precede the boot by this much (clock set late)
SHUTDOWN_WINDOW_S = 300     # an orderly shutdown stops the running containers within this before the journal's end
SWITCH_ATTEMPTS = 3
DEFAULT_GLM = "mirage-glm"  # where every GLM test window restores the service
PREFERENCE = ["mirage-glm", "mirage-glm-nvfp4", "mirage"]


def log(msg: str) -> None:
    line = "%s %s" % (datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), msg)
    print(line, flush=True)
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def docker_time(s: str):
    """Docker's RFC 3339 time (nanoseconds, Z) -> epoch seconds; None for the zero time or anything unparsable."""
    m = re.match(r"(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)", s or "")
    if not m or int(m.group(1)) < 2000:
        return None
    return datetime.datetime(*map(int, m.groups()), tzinfo=datetime.timezone.utc).timestamp()


def killed_containers(rows, btime: float, prev_end=None, margin: float = FINISH_MARGIN_S,
                      window: float = SHUTDOWN_WINDOW_S) -> list:
    """rows: (name, status, exit_code, finished_at) -> [(name, end epoch, how)] of the containers the end of the last
    boot stopped: "power loss" = exit code 255 recorded after this boot (the daemon marks the containers that were
    running so when it starts after an unclean stop); "shutdown" = stopped (any code) within `window` s before the
    previous boot's last journal entry, prev_end (an orderly shutdown / reboot stops every running container then)."""
    out = []
    for name, status, code, finished in rows:
        t = docker_time(finished)
        if status != "exited" or t is None:
            continue
        if str(code) == "255" and t >= btime - margin:
            out.append((name.lstrip("/"), t, "power loss"))
        elif prev_end is not None and prev_end - window <= t <= prev_end + 60:
            out.append((name.lstrip("/"), t, "shutdown"))
    return sorted(out)


def decide(found: dict, backends: list):
    """found: {host: [(container, end epoch, how), ...]} -> (backend id or None, reason). The model whose containers
    stopped LAST wins (a power-loss record is always later than any shutdown record): a switch shortly before the end
    leaves the previous model's containers stopped a little earlier. A GLM test container stopped last means a test
    window was running (it would have restored mirage-glm)."""
    owner = {}
    for b in backends:
        for host, name in zip(b["hosts"], b["containers"]):
            owner[(host, name)] = b["id"]
    last, ranks, how, glm_tests, unknown = {}, {}, {}, [], []
    for host in sorted(found):
        for item in found[host]:
            name, t, kind = (item, float("inf"), "power loss") if isinstance(item, str) else item
            bid = owner.get((host, name))
            if bid is None and name.startswith("glm"):
                bid = "(GLM test window)"
                glm_tests.append("%s:%s" % (host, name))
            elif bid is None:
                unknown.append("%s:%s" % (host, name))
                continue
            ranks[bid] = ranks.get(bid, 0) + 1
            if t >= last.get(bid, float("-inf")):
                last[bid], how[bid] = t, kind
    if not last:
        if unknown:
            return None, "only containers that belong to no model stopped at the end of the last boot (%s): not guessing" % (
                ", ".join(unknown))
        return None, "no container was running at the end of the last boot"
    best = sorted(last, key=lambda b: (-last[b], -ranks[b], PREFERENCE.index(b) if b in PREFERENCE else len(PREFERENCE)))[0]
    what = "; ".join("%s: %d rank(s), %s" % (b, ranks[b], how[b]) for b in sorted(last))
    if best == "(GLM test window)":
        if DEFAULT_GLM in [b["id"] for b in backends]:
            return DEFAULT_GLM, "a GLM test window was running (%s): it would have restored %s [%s]" % (
                ", ".join(glm_tests), DEFAULT_GLM, what)
        return None, "a GLM test window was running but the monitor has no %s" % DEFAULT_GLM
    if len(last) == 1:
        return best, "serving at the end of the last boot (%s)" % what
    return best, "stopped last of several (%s)" % what


# ---- the monitor and the machines

def load_monitor():
    sys.path.insert(0, MONITOR_DIR)
    import collector  # the monitor's own loaders: model and container names exactly as the switch uses them
    cluster = collector.load_cluster(os.path.join(MONITOR_DIR, "cluster.json"))
    bpath = os.path.join(MONITOR_DIR, "backends.json")
    backends = collector.load_backends(bpath if os.path.exists(bpath) else None, cluster)
    return collector, cluster, backends


def run(collector, cluster, host, script: str, timeout: int = 60):
    argv = collector.remote(cluster, host, ["sh", "-c", script], socket.gethostname())
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired:
        return 124, ""


def hub_get():
    with urllib.request.urlopen(HUB + "/api/backend", timeout=10) as r:
        return json.load(r)


def hub_state():
    d = hub_get()
    st = d["status"]
    a = st.get("active") or "none"
    b = st.get("backends", {}).get(a) or {}
    return {"switching": bool(d.get("switching")), "active": a, "running": b.get("running"), "of": b.get("of"),
            "outcome": (d.get("switch") or {}).get("outcome")}


def fully_up(s) -> bool:
    return s["active"] != "none" and bool(s["of"]) and s["running"] == s["of"]


def wait_for(what: str, test, limit: float, every: float = 10):
    t0 = time.time()
    while True:
        try:
            ok, detail = test()
        except Exception as e:  # noqa: BLE001 -- anything is "not yet" until the limit
            ok, detail = False, str(e)[:160]
        if ok:
            log("%s: ready after %.0f s" % (what, time.time() - t0))
            return True
        if time.time() - t0 > limit:
            log("%s: NOT ready after %.0f s (%s): giving up" % (what, limit, detail))
            return False
        time.sleep(every)


def collect_killed(collector, cluster) -> dict:
    script = ("awk '/^btime/{print \"btime \" $2}' /proc/stat; "
              "echo \"prevend $(journalctl -b -1 -n 1 -o short-unix --no-pager 2>/dev/null | awk 'NR==1{print $1}')\"; "
              "docker ps -aq | xargs -r docker inspect -f "
              "'{{.Name}}|{{.State.Status}}|{{.State.ExitCode}}|{{.State.FinishedAt}}'")
    killed = {}
    for h in cluster["hosts"]:
        rc, out = run(collector, cluster, h["host"], script)
        if rc != 0:
            raise RuntimeError("%s: container query exited %s" % (h["host"], rc))
        lines = out.splitlines()
        btime = float(next(x for x in lines if x.startswith("btime ")).split()[1])
        pe = next((x.split()[1] for x in lines if x.startswith("prevend ") and len(x.split()) > 1), None)
        try:
            prev_end = float(pe) if pe else None
        except ValueError:
            prev_end = None
        rows = [tuple(x.split("|", 3)) for x in lines if x.count("|") == 3]
        killed[h["host"]] = killed_containers(rows, btime, prev_end)
        log("  %s: boot %s, previous boot's last journal entry %s" % (
            h["host"], time.strftime("%H:%M:%SZ", time.gmtime(btime)),
            time.strftime("%H:%M:%SZ", time.gmtime(prev_end)) if prev_end else "unknown"))
    return killed


def switch(target: str, timeout_s: float):
    req = urllib.request.Request(HUB + "/api/backend/switch", data=json.dumps({"to": target}).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "X-Monitor-Switch": "1"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            ans = json.load(r)
    except Exception as e:  # noqa: BLE001
        return False, "switch request failed: %s" % str(e)[:160]
    if not ans.get("ok"):
        return False, "switch refused: %s" % json.dumps(ans)[:200]
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        time.sleep(5)
        try:
            s = hub_state()
        except Exception:  # noqa: BLE001
            continue
        if not s["switching"]:
            ok = s["outcome"] == "ok" and s["active"] == target and fully_up(s)
            return ok, "outcome %s, active %s %s/%s" % (s["outcome"], s["active"], s["running"], s["of"])
    return False, "switch still running after %.0f s" % timeout_s


def main() -> int:
    dry = os.environ.get("AUTORESTORE_DRY_RUN") == "1"
    ignore_guard = os.environ.get("AUTORESTORE_IGNORE_GUARD") == "1"
    fixture = os.environ.get("AUTORESTORE_FIXTURE")
    boot_id = open("/proc/sys/kernel/random/boot_id").read().strip()
    uptime = float(open("/proc/uptime").read().split()[0])
    log("start: boot %s, up %.0f s%s%s%s" % (boot_id[:8], uptime, ", DRY RUN" if dry else "",
                                            ", guard off" if ignore_guard else "", ", fixture %s" % fixture if fixture else ""))
    if not ignore_guard:
        stamp = os.path.join(STATE_DIR, "boot-%s" % boot_id)
        if uptime > MAX_UPTIME_S:
            log("up %.0f s > %d s: not a fresh boot, nothing to do" % (uptime, MAX_UPTIME_S))
            return 0
        if os.path.exists(stamp):
            log("already ran in this boot (%s): nothing to do" % stamp)
            return 0
        os.makedirs(STATE_DIR, exist_ok=True)
        with open(stamp, "w") as f:
            f.write("started %s\n" % time.time())
    collector, cluster, backends = load_monitor()
    hosts = [h["host"] for h in cluster["hosts"]]
    log("models %s; machines %s" % (", ".join(b["id"] for b in backends), ", ".join(hosts)))

    if not wait_for("monitor API", lambda: (hub_state() is not None, ""), WAIT_S):
        return 1

    # Not `systemctl is-system-running`: on the machines with a display manager plymouth-quit-wait never ends after
    # a boot, so they stay "starting" for hours (2026-11-19). Required: docker and the GPU answer. Waited for up to
    # TUNING_WAIT_S, then only logged: no Mirage boot unit (host tuning, GPU clocks, ring forwarding) still pending.
    probe = ("docker info --format '{{.ServerVersion}}' >/dev/null 2>&1 && echo docker-ok; "
             "nvidia-smi -L >/dev/null 2>&1 && echo gpu-ok; "
             "systemctl list-jobs --no-legend --no-pager 2>/dev/null | awk '$2 ~ /^mirage-/ {print \"pending:\" $2}'")

    def probe_all():
        res = {}
        for h in hosts:
            rc, out = run(collector, cluster, h, probe, timeout=30)
            res[h] = out.split() if rc == 0 else ["unreachable(rc %s)" % rc]
        return res

    def machines_ready():
        bad = ["%s (%s)" % (h, " ".join(w)[:60]) for h, w in probe_all().items()
               if "docker-ok" not in w or "gpu-ok" not in w]
        return not bad, "waiting for " + ", ".join(bad)

    def boot_units_done():
        pend = ["%s: %s" % (h, " ".join(x[8:] for x in w if x.startswith("pending:")))
                for h, w in probe_all().items() if any(x.startswith("pending:") for x in w)]
        return not pend, "still pending: " + "; ".join(pend)
    if not wait_for("all %d machines (docker, GPU)" % len(hosts), machines_ready, WAIT_S, every=15):
        return 1
    if not wait_for("Mirage boot units", boot_units_done, TUNING_WAIT_S, every=15):
        log("continuing without them: serving untuned beats not serving")

    if fixture:
        killed = json.load(open(fixture))
    else:
        killed = collect_killed(collector, cluster)
    log("stopped at the end of the last boot: %s" % json.dumps(
        {h: [x if isinstance(x, str) else "%s (%s, %s)" % (x[0], x[2], time.strftime("%H:%M:%SZ", time.gmtime(x[1])))
             for x in v] for h, v in killed.items()}, sort_keys=True))
    target, why = decide(killed, backends)
    log("decision: %s -- %s" % (target or "nothing to restore", why))
    if target is None:
        return 0

    if not wait_for("no switch in progress", lambda: (not hub_state()["switching"], ""), 1800):
        return 1
    s = hub_state()
    if fully_up(s):
        log("the monitor already shows %s %s/%s: nothing to do" % (s["active"], s["running"], s["of"]))
        return 0
    if dry:
        log("dry run: would switch %s -> %s" % (s["active"], target))
        return 0
    tb = next(b for b in backends if b["id"] == target)
    for attempt in range(1, SWITCH_ATTEMPTS + 1):
        log("switch %s -> %s (attempt %d of %d)" % (s["active"], target, attempt, SWITCH_ATTEMPTS))
        ok, detail = switch(target, tb.get("start_timeout_s", 1200) + 300)
        log("  %s: %s" % ("OK" if ok else "not done", detail))
        if ok:
            log("restored %s" % target)
            return 0
        time.sleep(60)
        s = hub_state()
        if fully_up(s):
            log("the monitor now shows %s %s/%s: done" % (s["active"], s["running"], s["of"]))
            return 0
    log("FAILED to restore %s after %d attempts" % (target, SWITCH_ATTEMPTS))
    return 1


if __name__ == "__main__":
    sys.exit(main())
