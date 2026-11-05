"""Shared helpers of the loop's measurement tools (clean_runs.py, sampled_runs.py): the cluster conf (CONF, default
ops/production.conf), commands on rank 0's host, the frontend's /healthz and the request log in its journal.

Outside traffic: another client's request that overlaps a measurement halves its decode rate (the engine
interleaves requests), so every run is checked against the frontend journal and re-done when an outside request
(any prompt size that is not one of the probe's own) overlapped it."""
import json, os, pathlib, re, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
CONF = pathlib.Path(os.environ.get("CONF") or HERE.parent / "ops" / "production.conf")
sys.path.insert(0, str(HERE.parent))
from mirage_cluster import conf_values  # noqa: E402

_c = conf_values(CONF, ["SSH_USER", "HOSTS", "SERVER_ADDR", "RELEASE_DIR", "UNIT"])
HOST = "%s@%s" % (_c["SSH_USER"], _c["HOSTS"][0])
SERVER_ADDR, RELEASE_DIR, UNIT = _c["SERVER_ADDR"], _c["RELEASE_DIR"], _c["UNIT"]
# Prompt sizes (tokens) of harness.py's requests, incl. their cached repeats: never outside traffic.
HARNESS_PROMPTS = {46, 51, 52, 54, 55, 56, 77, 78, 314, 373, 386, 17434, 17435}


def ssh(cmd: str, timeout: int = 120) -> str:
    return subprocess.run(["ssh", "-o", "BatchMode=yes", HOST, cmd], capture_output=True, text=True,
                          timeout=timeout).stdout


def now() -> float:
    """Rank 0's host clock (the journal's), seconds."""
    return float(ssh("date +%s.%N").strip())


def active() -> int:
    """Requests the resident scheduler is running (-1 when /healthz does not answer)."""
    try:
        return json.loads(ssh("curl --noproxy '*' -s -m 5 http://%s/healthz" % SERVER_ADDR))["resident"]["active"]
    except Exception:
        return -1


def outside_overlaps(t0: float, t1: float, own_sizes=frozenset()) -> list:
    """Requests in the frontend journal that overlapped [t0, t1] and are not the probes' own (prompt sizes)."""
    out = ssh("journalctl --user -u %s --since @%d --no-pager -o json" % (UNIT, int(t0) - 5), timeout=180)
    sizes = set(HARNESS_PROMPTS) | set(own_sizes)
    hits = []
    for line in out.splitlines():
        try:
            e = json.loads(line)
        except Exception:
            continue
        m = e.get("MESSAGE", "")
        if not isinstance(m, str) or "] msg_" not in m or " anthropic " not in m:
            continue
        d = dict(re.findall(r"(\w+)=(\S+)", m))
        try:
            prompt, total = int(d.get("prompt", "-1")), float(d.get("total_ms", "0")) / 1000
        except ValueError:
            continue
        end = int(e["__REALTIME_TIMESTAMP"]) / 1e6
        if prompt in sizes or prompt - 1 in sizes or prompt + 1 in sizes:
            continue
        if end - total < t1 and end > t0:
            hits.append({"prompt": prompt, "start": round(end - total - t0, 1), "end": round(end - t0, 1)})
    return hits
