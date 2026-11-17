#!/usr/bin/env python3
"""Mirage monitor collector: host + service metrics into SQLite, served as a web dashboard with trend charts.

  python3 collector.py --cluster ops/cluster.ours.json --db /data/mirage/monitor/monitor.db [--listen ADDR:PORT]

Every host, address and name comes from the cluster file (machines[].host, ring ports and peers, frontend.listen,
name -> unit mirage-NAME.service and containers mirage-NAME-rN). Sources:

- each host: probe.py streamed over one long-lived `ssh HOST python3 - --interval S` (run locally when HOST is
  this machine); reconnects with back-off. Nothing is installed on the hosts.
- the frontend host: `journalctl --user -u UNIT -o json -f`, incrementally from a stored cursor. From each request
  line only numbers and enums are kept (prompt cached kept queued_ms prefill_ms first_token_ms decode_tok_s
  generated total_ms slot class outcome, the served model name, user vs. greedy from `sampling`); request ids,
  connection hashes and any text are never stored. `[v41-speculation]` lines give tokens per verify. Requests
  stored before the model column existed get their model once from the same journal lines (ModelBackfill).
- GET http://FRONTEND/healthz every interval (slots without their affinity ids, queue, counters, MemAvailable).
  With a container-stack model serving instead (RED-SNOW on the native GLM engine): its /healthz (readiness: 200 or
  503) and /metrics (Prometheus counters and gauges under sglang's metric names, which its front exports).

Models (--backends, default backends.json next to this file; without one only DeepSeek on Mirage is known): the
serving stacks ("backends" in the API) that share the frontend address, one at a time. The monitor detects which one
runs from the hosts' containers and units, applies that model's memory floor and health check, and can switch between
them (POST /api/backend/switch with the X-Monitor-Switch header; --no-switch turns it off): stop what runs, drop the
page cache, wait for the memory, start the target, wait until it is healthy, and on failure stop it and start the
previous model. `--plan TO` prints the per-host commands of a switch without contacting any host.

Storage: t0 raw samples (default 2 days), t1 1-minute avg/min/max (45 days), t2 15-minute avg/min/max (2 years),
requests (1 year). Standard library only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
GIB = 1024 ** 3
RULE_H_FLOOR_GIB = 16.0
TIERS = (("t0", 0), ("t1", 60), ("t2", 900))
RETENTION_DAYS = {"t0": 2, "t1": 45, "t2": 730, "requests": 365}
REQ_FIELDS = ("prompt", "cached", "kept", "queued_ms", "prefill_ms", "first_token_ms", "decode_tok_s", "generated",
              "total_ms", "slot")
RDMA_ERRORS = ("link_downed", "symbol_error", "port_rcv_errors", "port_xmit_discards", "link_error_recovery",
               "out_of_buffer", "out_of_sequence", "packet_seq_err", "local_ack_timeout_err",
               "req_transport_retries_exceeded", "rnr_nak_retry_err")
RDMA_CONGESTION = ("np_cnp_sent", "rp_cnp_handled", "np_ecn_marked_roce_packets", "roce_slow_restart")


def log(*a):
    print(time.strftime("%Y-%m-%dT%H:%M:%S"), *a, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------------------------- cluster file

def load_cluster(path: str) -> dict:
    """The parts of a mirage.cluster.v1 file the monitor needs (rank r = machines[r]; rank 0 serves the frontend)."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))  # whatever the unit's locale (labels are not ASCII)
    if doc.get("schema") != "mirage.cluster.v1":
        raise SystemExit("%s: not a mirage.cluster.v1 file" % path)
    machines = doc["machines"]
    addr = {}  # (host, peer) -> this host's address on the link to peer
    for m in machines:
        for p in m.get("ports", []):
            addr[(m["host"], p["peer"])] = p["address"].split("/")[0]
    hosts = []
    for r, m in enumerate(machines):
        peers = [{"peer": p["peer"], "iface": p["iface"], "address": addr.get((p["peer"], m["host"]))}
                 for p in m.get("ports", [])]
        hosts.append({"host": m["host"], "rank": r, "peers": [x for x in peers if x["address"]]})
    name = doc["name"]
    return {"name": name, "ssh_user": doc.get("ssh_user"), "image": doc.get("image"),
            "hosts": hosts, "frontend_host": machines[0]["host"],
            "frontend": doc.get("frontend", {}).get("listen"), "unit": "mirage-%s.service" % name,
            "container_prefix": "mirage-%s-r" % name, "container_re": r"^mirage-%s-r\d+$" % re.escape(name)}


BACKENDS_SCHEMA = "mirage.backends.v1"
# Per kind: health check (GET on the frontend address; json = Mirage's /healthz document with "status":"ok",
# status = the HTTP code alone, readiness: 200 ready, 503 starting), memory floor while it serves, and the switch
# timeouts (Mirage's 20 minutes = autoresearch/redeploy.sh start_group).
#   mirage      this cluster's Mirage TP4 deployment: rank containers + the rank-0 / frontend user unit
#   containers  a stack of rank containers only (docker start / stop all of them) with a status-only /healthz and
#               Prometheus counters at /metrics under sglang's metric names: the native GLM engine's front
#               (glm_front.py) exports those names, as the SGLang server it replaced did
BACKEND_KINDS = {
    "mirage": {"health_path": "/healthz", "health": "json", "metrics_path": None, "mem_floor_gib": RULE_H_FLOOR_GIB,
               "start_timeout_s": 1200, "stop_timeout_s": 30},
    "containers": {"health_path": "/healthz", "health": "status", "metrics_path": "/metrics", "mem_floor_gib": 4.0,
                   "start_timeout_s": 1800, "stop_timeout_s": 60},
}
# Former kind names, still accepted: "sglang" = containers (the kind's name until 2026-11-17, when it served SGLang).
BACKEND_KIND_ALIASES = {"sglang": "containers"}
CONTAINER_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def load_backends(path, cluster) -> list:
    """The models / serving backends (README, Models): rank r's container runs on machines[r]. Without a file:
    Mirage's DeepSeek alone.

    Mirage's containers and unit come from the cluster file; a containers stack names its containers with a {rank}
    template. Each entry gets its kind's defaults, overridable in the file (mem_floor_gib, start_timeout_s, ...).
    A former kind name (BACKEND_KIND_ALIASES) loads as the kind it became."""
    entries = [{"id": "mirage", "kind": "mirage", "label": "DeepSeek V4.1 Flash"}]
    if path:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        if doc.get("schema") != BACKENDS_SCHEMA:
            raise SystemExit("%s: not a %s file" % (path, BACKENDS_SCHEMA))
        entries = doc.get("backends") or []
    hosts = [h["host"] for h in cluster["hosts"]]
    out, seen = [], set()
    for e in entries:
        bid, kind = e.get("id", ""), e.get("kind")
        kind = BACKEND_KIND_ALIASES.get(kind, kind) if isinstance(kind, str) else kind
        if kind not in BACKEND_KINDS:
            raise SystemExit("backend %r: kind must be one of %s" % (bid, ", ".join(
                list(BACKEND_KINDS) + ["%s (= %s)" % x for x in BACKEND_KIND_ALIASES.items()])))
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", bid) or bid in seen:
            raise SystemExit("backend id %r: lowercase letters, digits, - and _, unique" % bid)
        seen.add(bid)
        b = dict(BACKEND_KINDS[kind])
        b.update({k: v for k, v in e.items() if not k.startswith("_")})
        b["kind"] = kind
        if kind == "mirage":
            b["containers"] = ["%s%d" % (cluster["container_prefix"], r) for r in range(len(hosts))]
            b["unit"] = cluster["unit"]
        else:
            tmpl = e.get("containers", "")
            if "{rank}" not in tmpl:
                raise SystemExit("backend %s: containers must be a name template with {rank}" % bid)
            b["containers"] = [tmpl.replace("{rank}", str(r)) for r in range(len(hosts))]
            b["unit"] = None
        for n in b["containers"]:
            if not CONTAINER_NAME_RE.fullmatch(n):
                raise SystemExit("backend %s: bad container name %r" % (bid, n))
        b["hosts"] = hosts
        b.setdefault("label", bid)
        b.setdefault("model", "")
        b.setdefault("served_model", None)  # the API model id clients send (same id + key: no client change)
        b["name_filter"] = b["containers"][0].rstrip("0123456789")  # a `docker ps --filter name=` prefix of every rank
        out.append(b)
    if not out:
        raise SystemExit("%s: no backends" % path)
    return out


# --------------------------------------------------------------------------------------------- parsing

REQ_RE = re.compile(r"\b(\w+)=(\S+)")


def parse_request_line(msg: str):
    """A frontend request line -> dict of numbers/enums, or None. Ids and text are dropped here."""
    if " prompt=" not in msg or " cached=" not in msg or " total_ms=" not in msg:
        return None
    f = dict(REQ_RE.findall(msg))
    r = {}
    for k in REQ_FIELDS:
        v = f.get(k)
        try:
            r[k] = float(v) if v not in (None, "-") else None
        except ValueError:
            r[k] = None
    if r["prompt"] is None or r["total_ms"] is None:
        return None
    cls = f.get("class", "")
    r["cls"] = cls if re.fullmatch(r"[a-z_]{0,16}", cls) else "other"
    out = msg.rstrip().rsplit(" ", 1)[-1]
    r["outcome"] = out if re.fullmatch(r"[a-z_]{1,24}", out) else "other"
    r["user"] = 1 if f.get("sampling", "").startswith("t") else 0
    model = f.get("model")
    r["model"] = None if model is None else model if re.fullmatch(r"[A-Za-z0-9._:/@+-]{1,64}", model) else "other"
    return r


SPEC_MIN_VERIFIES = 256
SPEC_MAX_TOKENS_PER_VERIFY = 16  # k_hist on the speculation line has 16 buckets: at most 15 kept per verify
SPEC_RE = re.compile(r"^\[v41-speculation\] .*?\bverifies=(\d+) .*?\bkept=(\d+)")


def parse_spec_line(msg: str):
    m = SPEC_RE.match(msg)
    return (int(m.group(1)), int(m.group(2))) if m else None


PROM_LINE_RE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{(.*)\})?\s+(\S+)")
PROM_LABEL_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"')


def parse_prometheus(text: str) -> dict:
    """Prometheus text exposition -> {metric name: [(labels, value), ...]} (comments and bad lines skipped)."""
    out = {}
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        m = PROM_LINE_RE.match(line)
        if not m:
            continue
        try:
            v = float(m.group(3))
        except ValueError:
            continue
        labels = {k: re.sub(r"\\(.)", r"\1", x) for k, x in PROM_LABEL_RE.findall(m.group(2) or "")}
        out.setdefault(m.group(1), []).append((labels, v))
    return out


SGLANG_COUNTERS = (("requests", "sglang:num_requests_total"), ("prompt", "sglang:prompt_tokens_total"),
                   ("cached", "sglang:cached_tokens_total"), ("generated", "sglang:generation_tokens_total"))


def sglang_snapshot(m: dict) -> dict:
    """The numbers the monitor keeps from a /metrics page with sglang's metric names (the native GLM front's, as the
    SGLang server's before it): per-model counters (summed over streaming / cache source labels), the scheduler gauges
    of tensor-parallel rank 0, and the time-to-first-token sums. Gauges a server does not export stay None."""
    def total(name, model=None):
        return sum(v for lab, v in m.get(name, [])
                   if (model is None or lab.get("model_name") == model) and not math.isnan(v))

    def gauge(name):
        vals = [v for lab, v in m.get(name, []) if lab.get("tp_rank", "0") == "0" and not math.isnan(v)]
        return sum(vals) if vals else None

    models = sorted({lab.get("model_name", "") for _, name in SGLANG_COUNTERS for lab, _ in m.get(name, [])})
    return {"models": {md: {k: total(name, md) for k, name in SGLANG_COUNTERS} for md in models},
            "running": gauge("sglang:num_running_reqs"), "queued": gauge("sglang:num_queue_reqs"),
            "token_usage": gauge("sglang:token_usage"), "spec_accept_length": gauge("sglang:spec_accept_length"),
            "ttft_sum": total("sglang:time_to_first_token_seconds_sum"),
            "ttft_count": total("sglang:time_to_first_token_seconds_count")}


def counter_increase(cur, prev):
    """Counter increase between two readings; a decrease means the server restarted and counted from zero."""
    if cur is None or prev is None:
        return None
    return cur - prev if cur >= prev else cur


class Deriver:
    """Turns one host's raw probe samples into series values (rates from counter deltas)."""

    def __init__(self, cluster_containers: str):
        self.prev = None
        self.rx = re.compile(cluster_containers)
        self.containers = None
        self.units = None

    @staticmethod
    def _delta(cur, prev):
        if cur is None or prev is None:
            return None
        d = cur - prev
        return d if d >= 0 else None  # counter reset (reboot, driver reload)

    def derive(self, s: dict) -> dict:
        h = s["host"]
        p, out = self.prev, {}
        dt = (s["ts"] - p["ts"]) if p else None
        if dt is not None and dt <= 0:
            dt = None

        def put(k, v):
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                out["%s/%s" % (h, k)] = float(v)

        put("up", 1)
        put("uptime_h", s.get("uptime_s", 0) / 3600)
        g = s.get("gpu") or {}
        for src, dst in (("temperature.gpu", "gpu/temp_c"), ("power.draw", "gpu/power_w"),
                         ("power.draw.average", "gpu/power_avg_w"), ("clocks.sm", "gpu/sm_mhz"),
                         ("clocks.mem", "gpu/mem_mhz"), ("utilization.gpu", "gpu/util_pct"),
                         ("utilization.memory", "gpu/mem_util_pct"), ("pstate", "gpu/pstate"),
                         ("clocks_throttle_reasons.active", "gpu/throttle_mask")):
            put(dst, g.get(src))
        temps = s.get("temps") or {}
        for k, v in temps.items():
            put("temp/" + k, v)
        zones = [v for k, v in temps.items() if k.startswith("zone")]
        if zones:
            put("temp/zone_max", max(zones))
        nics = [v for k, v in temps.items() if k.startswith("nic.")]
        if nics:
            put("temp/nic_max", max(nics))
        nv = [v for k, v in temps.items() if k.startswith("nvme")]
        if nv:
            put("temp/nvme_max", max(nv))
        c = s.get("cpu") or {}
        for k in ("load1", "load5", "freq_avg_mhz", "freq_max_mhz", "freq_min_mhz"):
            put("cpu/" + k, c.get(k))
        if p and dt:
            pc = p.get("cpu") or {}
            dtot = self._delta(c.get("jiffies_total"), pc.get("jiffies_total"))
            didle = self._delta(c.get("jiffies_idle"), pc.get("jiffies_idle"))
            if dtot:
                put("cpu/util_pct", 100.0 * (dtot - (didle or 0)) / dtot)
        m = s.get("mem") or {}
        if "MemAvailable" in m:
            put("mem/available_gib", m["MemAvailable"] / GIB)
            put("mem/used_gib", (m["MemTotal"] - m["MemAvailable"]) / GIB)
        for k, name in (("AnonPages", "anon_gib"), ("Slab", "slab_gib"), ("SUnreclaim", "slab_unreclaim_gib"),
                        ("PageTables", "pagetables_gib")):
            if k in m:
                put("mem/" + name, m[k] / GIB)
        for name, e in (s.get("procs") or {}).items():
            put("proc/%s/anon_gib" % name, e["anon"] / GIB)
            put("proc/%s/rss_gib" % name, e["rss"] / GIB)
        it = s.get("intake")
        if it:
            put("intake/connections", it["connections"])
            put("intake/unread", it["unread"])
            put("intake/oldest_s", it["oldest_s"])
        for k in ("Cached", "MemFree", "Dirty"):
            if k in m:
                put("mem/%s_gib" % k.lower(), m[k] / GIB)
        if m.get("SwapTotal"):
            put("mem/swap_used_gib", (m["SwapTotal"] - m.get("SwapFree", 0)) / GIB)
        for mnt, d in (s.get("disk") or {}).items():
            if d.get("total"):
                put("disk%s/free_pct" % (mnt if mnt != "/" else "/root"), 100.0 * d["free"] / d["total"])
                put("disk%s/free_gib" % (mnt if mnt != "/" else "/root"), d["free"] / GIB)
        if p and dt:
            for dev, io in (s.get("diskio") or {}).items():
                pio = (p.get("diskio") or {}).get(dev, {})
                for k, dst, scale in (("read_bytes", "read_mbps", 1e6), ("write_bytes", "write_mbps", 1e6)):
                    d = self._delta(io.get(k), pio.get(k))
                    put("diskio/%s/%s" % (dev, dst), d / dt / scale if d is not None else None)
                d = self._delta(io.get("busy_ms"), pio.get("busy_ms"))
                put("diskio/%s/busy_pct" % dev, min(100.0, d / (dt * 10)) if d is not None else None)
        for dev, e in (s.get("rdma") or {}).items():
            put("rdma/%s/active" % dev, 1 if e.get("state") == "ACTIVE" else 0)
            if p and dt:
                pe = (p.get("rdma") or {}).get(dev, {})
                for k, dst in (("port_xmit_data", "tx_gbps"), ("port_rcv_data", "rx_gbps")):
                    d = self._delta(e.get(k), pe.get(k))  # IB data counters count 4-byte words
                    put("rdma/%s/%s" % (dev, dst), d * 4 * 8 / dt / 1e9 if d is not None else None)
                errs = [self._delta(e.get(k), pe.get(k)) for k in RDMA_ERRORS if k in e]
                put("rdma/%s/errors" % dev, sum(x for x in errs if x) if errs else None)
                cong = [self._delta(e.get(k), pe.get(k)) for k in RDMA_CONGESTION if k in e]
                put("rdma/%s/congestion" % dev, sum(x for x in cong if x) / dt if cong else None)
        w = s.get("wifi")
        if w:
            put("wifi/connected", w.get("connected"))
            put("wifi/signal_dbm", w.get("signal_dbm"))
            put("wifi/tx_mbps", w.get("tx_mbps"))
            put("wifi/rx_mbps", w.get("rx_mbps"))
        for n, e in (s.get("net") or {}).items():
            if p and dt and n.startswith(("wl", "en")):
                pe = (p.get("net") or {}).get(n, {})
                for k, dst in (("rx_bytes", "rx_mbit"), ("tx_bytes", "tx_mbit")):
                    d = self._delta(e.get(k), pe.get(k))
                    put("net/%s/%s" % (n, dst), d * 8 / dt / 1e6 if d is not None else None)
        for a, r in (s.get("peers") or {}).items():
            put("peer/%s/ok" % a, r.get("ok"))
            put("peer/%s/ms" % a, r.get("ms"))
        if "containers" in s:
            self.containers = {k: v for k, v in s["containers"].items()}
            self.units = s.get("units") or {}
        if self.containers is not None:
            mine = {k: v for k, v in self.containers.items() if self.rx.match(k)}
            put("containers/running", sum(1 for v in mine.values() if v.get("state") == "running"))
        self.prev = s
        return out


# --------------------------------------------------------------------------------------------- storage

class Store:
    def __init__(self, path: str, grid: float = 10.0):
        self.grid = max(1, int(round(grid)))  # raw samples snap to this grid so every host shares timestamps
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.lock = threading.Lock()
        with self.lock:
            self.db.executescript("""
                PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
                CREATE TABLE IF NOT EXISTS series(id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL);
                CREATE TABLE IF NOT EXISTS t0(sid INTEGER, ts INTEGER, v REAL, PRIMARY KEY(sid, ts)) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS t1(sid INTEGER, ts INTEGER, avg REAL, mn REAL, mx REAL,
                                              PRIMARY KEY(sid, ts)) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS t2(sid INTEGER, ts INTEGER, avg REAL, mn REAL, mx REAL,
                                              PRIMARY KEY(sid, ts)) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS requests(ts REAL, prompt REAL, cached REAL, kept REAL, queued_ms REAL,
                    prefill_ms REAL, first_token_ms REAL, decode_tok_s REAL, generated REAL, total_ms REAL,
                    slot REAL, cls TEXT, outcome TEXT, user INTEGER, model TEXT);
                CREATE INDEX IF NOT EXISTS requests_ts ON requests(ts);
                CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
                -- Token counts of a model without request log lines (/metrics counters): increases per poll.
                CREATE TABLE IF NOT EXISTS token_counts(ts REAL, backend TEXT, model TEXT, requests REAL, prompt REAL,
                                                        cached REAL, generated REAL);
                CREATE INDEX IF NOT EXISTS token_counts_ts ON token_counts(ts);
                CREATE TABLE IF NOT EXISTS backend_events(ts REAL, frm TEXT, too TEXT, outcome TEXT, seconds REAL,
                                                          detail TEXT);
            """)
            if "model" not in [r[1] for r in self.db.execute("PRAGMA table_info(requests)")]:
                self.db.execute("ALTER TABLE requests ADD COLUMN model TEXT")  # databases from before 2026-11-06
        self.sids = dict((n, i) for i, n in self.db.execute("SELECT id, name FROM series"))

    def meta(self, k, v=None):
        with self.lock:
            if v is None:
                r = self.db.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
                return r[0] if r else None
            self.db.execute("INSERT OR REPLACE INTO meta VALUES(?, ?)", (k, str(v)))

    def _sid(self, name):
        sid = self.sids.get(name)
        if sid is None:
            self.db.execute("INSERT OR IGNORE INTO series(name) VALUES(?)", (name,))
            sid = self.db.execute("SELECT id FROM series WHERE name=?", (name,)).fetchone()[0]
            self.sids[name] = sid
        return sid

    def put(self, ts: float, values: dict):
        t = int(round(ts / self.grid)) * self.grid
        with self.lock:
            rows = [(self._sid(k), t, v) for k, v in values.items()]
            self.db.execute("BEGIN")
            self.db.executemany("INSERT OR REPLACE INTO t0 VALUES(?, ?, ?)", rows)
            self.db.execute("COMMIT")

    def put_requests(self, rows):
        if not rows:
            return
        cols = ("ts",) + REQ_FIELDS + ("cls", "outcome", "user", "model")
        with self.lock:
            self.db.execute("BEGIN")
            self.db.executemany("INSERT INTO requests(%s) VALUES(%s)" % (",".join(cols), ",".join("?" * len(cols))),
                                [tuple(r.get(c) for c in cols) for r in rows])
            self.db.execute("COMMIT")

    def rollup(self, now=None):
        """t0 -> t1 per minute, t1 -> t2 per 15 minutes, for complete buckets only; prune old rows once an hour.

        Every statement names one series (sid = ?), so SQLite searches the (sid, ts) key instead of scanning the
        table (t0 holds ~6M rows at 2 days, t1 ~24M at 45 days)."""
        now = int(now or time.time())
        with self.lock:
            sids = list(self.sids.values())
            for src, dst, step, avg_expr, mn, mx in (("t0", "t1", 60, "avg(v)", "min(v)", "max(v)"),
                                                     ("t1", "t2", 900, "avg(avg)", "min(mn)", "max(mx)")):
                done = int((self.db.execute("SELECT v FROM meta WHERE k=?", ("rolled_" + dst,)).fetchone() or [0])[0])
                end = now // step * step
                start = (done or end - RETENTION_DAYS[src] * 86400) // step * step
                if start >= end:
                    continue
                self.db.execute("BEGIN")
                for sid in sids:
                    self.db.execute(
                        "INSERT OR REPLACE INTO %s SELECT sid, ts/%d*%d, %s, %s, %s FROM %s WHERE sid=? AND ts>=? "
                        "AND ts<? GROUP BY ts/%d" % (dst, step, step, avg_expr, mn, mx, src, step), (sid, start, end))
                self.db.execute("INSERT OR REPLACE INTO meta VALUES(?, ?)", ("rolled_" + dst, end))
                self.db.execute("COMMIT")
            pruned = int((self.db.execute("SELECT v FROM meta WHERE k='pruned'").fetchone() or [0])[0])
            if now - pruned >= 3600:
                self.db.execute("BEGIN")
                for t in ("t0", "t1", "t2"):
                    for sid in sids:
                        self.db.execute("DELETE FROM %s WHERE sid=? AND ts<?" % t,
                                        (sid, now - RETENTION_DAYS[t] * 86400))
                self.db.execute("DELETE FROM requests WHERE ts < ?", (now - RETENTION_DAYS["requests"] * 86400,))
                self.db.execute("DELETE FROM token_counts WHERE ts < ?", (now - RETENTION_DAYS["requests"] * 86400,))
                self.db.execute("INSERT OR REPLACE INTO meta VALUES('pruned', ?)", (now,))
                self.db.execute("COMMIT")

    def names(self, patterns):
        out = []
        for pat in patterns:
            if "*" in pat:
                rx = re.compile("^" + re.escape(pat).replace(r"\*", "[^/]*") + "$")
                out += sorted(n for n in self.sids if rx.match(n))
            elif pat in self.sids:
                out.append(pat)
        return list(dict.fromkeys(out))

    def query(self, patterns, t_from, t_to, points=800):
        span = max(1, t_to - t_from)
        tier = "t0" if span <= 8 * 3600 else ("t1" if span <= 8 * 86400 else "t2")
        names = self.names(patterns)
        res = {}
        with self.lock:
            for n in names:
                sid = self.sids[n]
                if tier == "t0":
                    rows = self.db.execute("SELECT ts, v, v, v FROM t0 WHERE sid=? AND ts>=? AND ts<=? ORDER BY ts",
                                           (sid, t_from, t_to)).fetchall()
                else:
                    rows = self.db.execute("SELECT ts, avg, mn, mx FROM %s WHERE sid=? AND ts>=? AND ts<=? ORDER BY ts"
                                           % tier, (sid, t_from, t_to)).fetchall()
                    if tier == "t1":  # the newest minutes are not rolled up yet: append raw tail
                        last = rows[-1][0] + 60 if rows else t_from
                        rows += self.db.execute(
                            "SELECT ts/60*60, avg(v), min(v), max(v) FROM t0 WHERE sid=? AND ts>=? AND ts<=? "
                            "GROUP BY ts/60 ORDER BY 1", (sid, last, t_to)).fetchall()
                    elif tier == "t2":
                        last = rows[-1][0] + 900 if rows else t_from
                        rows += self.db.execute(
                            "SELECT ts/900*900, avg(avg), min(mn), max(mx) FROM t1 WHERE sid=? AND ts>=? AND ts<=? "
                            "GROUP BY ts/900 ORDER BY 1", (sid, last, t_to)).fetchall()
                rows = downsample(rows, points)
                res[n] = {"t": [r[0] for r in rows], "v": [r[1] for r in rows],
                          "mn": [r[2] for r in rows], "mx": [r[3] for r in rows]}
        return {"tier": tier, "series": res}

    def request_sums(self, t_from, t_to, step, user_only):
        """Per-bucket counts and sums computed in SQL (no rows materialized)."""
        q = ("SELECT CAST(ts/? AS INTEGER)*?, count(*), sum(outcome!='ok'), sum(outcome NOT IN ('ok','disconnected')), "
             "sum(generated), sum(prompt), sum(cached), sum(prefill_ms) FROM requests WHERE ts>=? AND ts<=?"
             + (" AND user=1" if user_only else "") + " GROUP BY 1")
        with self.lock:
            return {int(r[0]): r[1:] for r in self.db.execute(q, (step, step, t_from, t_to))}

    def request_sample(self, t_from, t_to, user_only, limit):
        """At most ~limit requests spread evenly over the range (rowid stride), as dicts, for percentiles/points."""
        where = "ts>=? AND ts<=?" + (" AND user=1" if user_only else "")
        cols = ("ts",) + REQ_FIELDS + ("cls", "outcome", "user")
        with self.lock:
            n = self.db.execute("SELECT count(*) FROM requests WHERE " + where, (t_from, t_to)).fetchone()[0]
            k = max(1, math.ceil(n / limit))
            rows = self.db.execute("SELECT %s FROM requests WHERE %s%s ORDER BY ts" % (
                ",".join(cols), where, " AND rowid %% %d = 0" % k if k > 1 else ""), (t_from, t_to)).fetchall()
        return [dict(zip(cols, r)) for r in rows], n

    def token_totals(self, since_list, t_to, user_only):
        """Per window start: requests and prompt / cached / generated tokens by model name (SQL sums), from Mirage's
        request lines and the counter increases of models without them (counted as client requests)."""
        q = ("SELECT m, sum(n), sum(p), sum(c), sum(g) FROM ("
             "SELECT coalesce(model, '') m, 1 n, prompt p, cached c, generated g FROM requests WHERE ts>=? AND ts<=?"
             + (" AND user=1" if user_only else "") +
             " UNION ALL SELECT coalesce(model, ''), requests, prompt, cached, generated FROM token_counts"
             " WHERE ts>=? AND ts<=?) GROUP BY 1 ORDER BY 1")
        with self.lock:
            return [[{"model": m, "requests": n or 0, "prompt": p or 0, "cached": c or 0, "generated": g or 0}
                     for m, n, p, c, g in self.db.execute(q, (since, t_to, since, t_to))] for since in since_list]

    def put_token_counts(self, ts, backend, per_model):
        rows = [(ts, backend, m, x["requests"], x["prompt"], x["cached"], x["generated"])
                for m, x in per_model.items() if any(x.values())]
        if rows:
            with self.lock:
                self.db.execute("BEGIN")
                self.db.executemany("INSERT INTO token_counts VALUES(?, ?, ?, ?, ?, ?, ?)", rows)
                self.db.execute("COMMIT")

    def counter_totals(self, t_from, t_to, backend):
        with self.lock:
            r = self.db.execute("SELECT sum(requests), sum(prompt), sum(cached), sum(generated) FROM token_counts "
                                "WHERE ts>=? AND ts<=? AND backend=?", (t_from, t_to, backend)).fetchone()
        return {"requests": r[0] or 0, "prompt": r[1] or 0, "cached": r[2] or 0, "generated": r[3] or 0}

    def add_backend_event(self, ts, frm, to, outcome, seconds, detail):
        with self.lock:
            self.db.execute("INSERT INTO backend_events VALUES(?, ?, ?, ?, ?, ?)",
                            (ts, frm, to, outcome, seconds, (detail or "")[:500]))

    def backend_events(self, limit=10):
        with self.lock:
            rows = self.db.execute("SELECT ts, frm, too, outcome, seconds, detail FROM backend_events "
                                   "ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
        return [dict(zip(("ts", "from", "to", "outcome", "seconds", "detail"), r)) for r in rows]

    def last_start_seconds(self):
        """Per backend: how long its last successful switch took (stop + start + healthy)."""
        with self.lock:
            rows = self.db.execute("SELECT too, seconds FROM backend_events WHERE outcome='ok' ORDER BY ts").fetchall()
        return {to: s for to, s in rows}

    def unrecorded_models(self):
        """(count, oldest ts, newest ts) of requests without a model name (stored before the column existed)."""
        with self.lock:
            return self.db.execute("SELECT count(*), min(ts), max(ts) FROM requests WHERE model IS NULL").fetchone()

    def set_models(self, pairs):
        with self.lock:
            self.db.execute("BEGIN")
            self.db.executemany("UPDATE requests SET model=? WHERE ts=? AND model IS NULL", pairs)
            self.db.execute("COMMIT")

    def last_request_ts(self):
        with self.lock:
            return self.db.execute("SELECT max(ts) FROM requests").fetchone()[0]

    def requests(self, t_from, t_to, limit=None):
        cols = ("ts",) + REQ_FIELDS + ("cls", "outcome", "user")
        q = "SELECT %s FROM requests WHERE ts>=? AND ts<=? ORDER BY ts" % ",".join(cols)
        with self.lock:
            rows = self.db.execute(q + (" DESC LIMIT %d" % limit if limit else ""), (t_from, t_to)).fetchall()
        return [dict(zip(cols, r)) for r in rows]


def downsample(rows, points):
    """Bucket rows (ts, avg, min, max) to at most `points` buckets keeping min/max envelopes."""
    if len(rows) <= points:
        return rows
    k = math.ceil(len(rows) / points)
    out = []
    for i in range(0, len(rows), k):
        b = rows[i:i + k]
        vs = [r[1] for r in b if r[1] is not None]
        out.append((b[0][0], sum(vs) / len(vs) if vs else None,
                    min((r[2] for r in b if r[2] is not None), default=None),
                    max((r[3] for r in b if r[3] is not None), default=None)))
    return out


def thin(rows, n):
    """At most n rows spread evenly over the whole range (always keeping the newest)."""
    if len(rows) <= n:
        return rows
    k = len(rows) / n
    return [rows[min(len(rows) - 1, int(i * k))] for i in range(n - 1)] + [rows[-1]]


def pct(vals, q):
    v = sorted(x for x in vals if x is not None)
    if not v:
        return None
    i = (len(v) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    return v[lo] + (v[hi] - v[lo]) * (i - lo)


PERCENTILE_SAMPLE = 20000  # requests used for percentiles over a long range (a year holds ~450k): ~25 MB


def request_buckets(sums, sample, t_from, t_to, step):
    """Per-bucket request aggregates: counts and sums exact (SQL), percentiles from the even sample."""
    by = {}
    for r in sample:
        by.setdefault(int(r["ts"] // step * step), []).append(r)
    out = {k: [] for k in ("t", "n", "failed", "errors", "gen_tokens", "prompt_rows", "cached_rows", "prefilled_rows",
                           "hit_pct", "ttft_p50", "ttft_p90", "decode_p50", "decode_p10", "prefill_s", "queued_p90")}
    for t in range(int(t_from // step * step), int(t_to) + 1, step):
        n, failed, errors, gen, prompt, cached, prefill_ms = sums.get(t, (0, 0, 0, 0, 0, 0, 0))
        rs = by.get(t, [])
        dec = [r["decode_tok_s"] for r in rs if (r["generated"] or 0) >= 64 and r["decode_tok_s"]]
        ttft = [r["first_token_ms"] / 1000 for r in rs if r["first_token_ms"] is not None]
        prompt, cached = prompt or 0, cached or 0
        out["t"].append(t)
        out["n"].append(n)
        out["failed"].append(failed or 0)
        out["errors"].append(errors or 0)
        out["gen_tokens"].append(gen or 0)
        out["prompt_rows"].append(prompt)
        out["cached_rows"].append(cached)
        out["prefilled_rows"].append(prompt - cached)
        out["hit_pct"].append(100.0 * cached / prompt if prompt else None)
        out["ttft_p50"].append(pct(ttft, .5))
        out["ttft_p90"].append(pct(ttft, .9))
        out["decode_p50"].append(pct(dec, .5))
        out["decode_p10"].append(pct(dec, .1))
        out["prefill_s"].append((prefill_ms or 0) / 1000)
        out["queued_p90"].append(pct([(r["queued_ms"] or 0) / 1000 for r in rs], .9) if rs else None)
    return out


def request_summary(rows):
    """Summary of a (small) row list: the 24-hour KPIs. Long ranges use request_buckets on SQL sums instead."""
    u = [r for r in rows if r["user"]]
    prompt = sum(r["prompt"] or 0 for r in u)
    cached = sum(r["cached"] or 0 for r in u)
    dec = [r["decode_tok_s"] for r in u if (r["generated"] or 0) >= 64 and r["decode_tok_s"]]
    warm = [r["first_token_ms"] / 1000 for r in u
            if r["first_token_ms"] is not None and 0 < (r["prompt"] or 0) - (r["cached"] or 0) <= 8192]
    return {"requests": len(u), "other_requests": len(rows) - len(u),
            "failed": sum(1 for r in u if r["outcome"] != "ok"),
            "disconnected": sum(1 for r in u if r["outcome"] == "disconnected"),
            "outcomes": {o: sum(1 for r in u if r["outcome"] == o) for o in sorted({r["outcome"] for r in u})},
            "hit_pct": 100.0 * cached / prompt if prompt else None, "prefilled_rows": prompt - cached,
            "prefill_h": sum(r["prefill_ms"] or 0 for r in u) / 3.6e6,
            "generated": sum(r["generated"] or 0 for r in u),
            "decode_p50": pct(dec, .5), "decode_p90": pct(dec, .9),
            "warm_ttft_p50": pct(warm, .5), "warm_ttft_p90": pct(warm, .9),
            "prompt_p50": pct([r["prompt"] for r in u], .5), "prompt_max": max((r["prompt"] for r in u), default=None)}


# --------------------------------------------------------------------------------------------- sources

class Source(threading.Thread):
    """Runs a command forever (restarting it with back-off) and hands each stdout line to on_line."""

    def __init__(self, name, cmd_fn, stdin_bytes=None):
        super().__init__(daemon=True, name=name)
        self.cmd_fn, self.stdin_bytes = cmd_fn, stdin_bytes
        self.last_line = 0.0
        self.last_error = None
        self.restarts = 0
        self.stop = threading.Event()
        self.proc = None

    def on_line(self, line: str):
        raise NotImplementedError

    def run(self):
        backoff = 5
        while not self.stop.is_set():
            t0 = time.time()
            try:
                self.proc = subprocess.Popen(self.cmd_fn(), stdin=subprocess.PIPE if self.stdin_bytes else None,
                                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=False)
                if self.stdin_bytes:
                    self.proc.stdin.write(self.stdin_bytes)
                    self.proc.stdin.close()
                for raw in self.proc.stdout:
                    self.last_line = time.time()
                    try:
                        self.on_line(raw.decode("utf-8", "replace"))
                    except Exception as e:  # one bad line never stops the source
                        self.last_error = "parse: %s" % e
                self.proc.wait(timeout=10)
                err = self.proc.stderr.read().decode("utf-8", "replace").strip().splitlines()
                if self.after_exit(self.proc.returncode):
                    self.last_error = None
                    continue  # a planned hand-over (journal catch-up -> follow): restart at once
                self.last_error = (err[-1][:200] if err else "exited %s" % self.proc.returncode)
            except Exception as e:
                self.last_error = str(e)[:200]
            self.after_exit(None)
            self.restarts += 1
            log(self.name, "stopped:", self.last_error)
            backoff = 5 if time.time() - t0 > 120 else min(120, backoff * 2)
            self.stop.wait(backoff)

    def after_exit(self, returncode) -> bool:
        """True when the exit was planned and the command should restart immediately."""
        return False

    def shutdown(self):
        self.stop.set()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def remote(cluster, host, argv, local_host):
    """argv run on host: directly when host is this machine, else over ssh (BatchMode, keep-alives)."""
    if host == local_host:
        return argv
    target = "%s@%s" % (cluster["ssh_user"], host) if cluster.get("ssh_user") else host
    # ssh joins the remote argv into one shell command line: quote each word (journal cursors contain ';').
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=3", target, " ".join(shlex.quote(a) for a in argv)]


class HostSource(Source):
    def __init__(self, mon, h):
        self.mon, self.host = mon, h["host"]
        peers = ",".join(p["address"] for p in h["peers"])
        argv = ["python3", "-", "--interval", str(mon.args.interval), "--peers", peers,
                "--container-filter", ",".join(dict.fromkeys(b["name_filter"] for b in mon.backends))]
        if self.host == mon.cluster["frontend_host"] and mon.cluster.get("frontend"):
            argv += ["--frontend-port", mon.cluster["frontend"].rsplit(":", 1)[1]]  # intake stalls (probe.intake)
        if self.host == mon.local_host:
            argv[1] = str(HERE / "probe.py")
            super().__init__("host:" + self.host, lambda: argv)
        else:
            super().__init__("host:" + self.host, lambda: remote(mon.cluster, self.host, argv, mon.local_host),
                             (HERE / "probe.py").read_bytes())
        self.deriver = Deriver(mon.container_re)
        self.latest = None

    def on_line(self, line):
        s = json.loads(line)
        s["host"] = self.host  # the cluster's name for it, whatever the hostname says
        vals = self.deriver.derive(s)
        self.latest = s
        self.mon.store.put(s["ts"], vals)
        self.mon.latest_values.update(vals)


class JournalSource(Source):
    def __init__(self, mon):
        self.mon = mon
        unit = mon.cluster["unit"]

        # Two phases: catch up without -f (journalctl -f only follows the current boot, so history from before a
        # reboot would be skipped), then follow from the cursor the catch-up stored. Any unplanned exit (ssh
        # dropped, host rebooted) starts a new catch-up.
        def cmd():
            cur = mon.store.meta("journal_cursor")
            if cur and self.last_error and "cursor" in self.last_error.lower():
                cur = None  # an unusable cursor (journal rotated or vacuumed): resume from the newest stored request
            argv = ["journalctl", "--user", "-u", unit, "-o", "json", "--output-fields=MESSAGE", "--no-pager"]
            if self.caught_up:
                argv.append("-f")
            if cur:
                argv += ["--after-cursor", cur]
            elif self.caught_up:
                argv += ["-n", "0"]  # nothing logged yet: follow new lines only
            else:
                last = mon.store.last_request_ts()
                self.skip_until = last or 0
                argv += ["--since", "@%d" % last if last else "-%dd" % mon.args.backfill_days]
            return remote(mon.cluster, mon.cluster["frontend_host"], argv, mon.local_host)

        super().__init__("journal", cmd)
        self.batch, self.last_flush, self.cursor, self.skip_until = [], time.time(), None, 0
        self.caught_up = False
        self.spec_prev = None
        self.requests_seen = 0

    def after_exit(self, returncode):
        self.flush()
        if returncode == 0 and not self.caught_up:
            self.caught_up = True
            return True
        self.caught_up = False
        return False

    def on_line(self, line):
        e = json.loads(line)
        msg = e.get("MESSAGE")
        if isinstance(msg, list):
            msg = bytes(msg).decode("utf-8", "replace")
        ts = int(e.get("__REALTIME_TIMESTAMP", time.time() * 1e6)) / 1e6
        self.cursor = e.get("__CURSOR") or self.cursor
        if msg:
            r = parse_request_line(msg)
            if r and ts <= self.skip_until:
                r = None  # already stored (resumed by time after a lost cursor)
            if r:
                r["ts"] = ts
                self.batch.append(r)
                self.requests_seen += 1
            else:
                sp = parse_spec_line(msg)
                if sp:  # cumulative counters; emit once a window holds enough verify steps to be meaningful
                    if self.spec_prev is None or sp[0] < self.spec_prev[0] or sp[1] < self.spec_prev[1]:
                        self.spec_prev = sp  # first line or the serve restarted
                    elif sp[0] - self.spec_prev[0] >= SPEC_MIN_VERIFIES:
                        dv, dk = sp[0] - self.spec_prev[0], sp[1] - self.spec_prev[1]
                        if dk / dv <= SPEC_MAX_TOKENS_PER_VERIFY:  # larger = counters from two serve runs mixed
                            self.mon.store.put(ts, {"service/spec_tokens_per_verify": dk / dv})
                        self.spec_prev = sp
        if len(self.batch) >= 200 or time.time() - self.last_flush > 2:
            self.flush()

    def flush(self):
        self.mon.store.put_requests(self.batch)
        self.batch = []
        if self.cursor:
            self.mon.store.meta("journal_cursor", self.cursor)
        self.last_flush = time.time()


class ModelBackfill(threading.Thread):
    """Once per start while any are missing: the model name of requests stored before the column existed, read
    from the same journal lines and matched by timestamp (the journal reader stores __REALTIME_TIMESTAMP / 1e6, so
    the same line gives the identical value). Runs at nice 19 on the frontend host, streaming; rows whose lines
    have left the journal stay without a model (shown as "not recorded")."""

    def __init__(self, mon):
        super().__init__(daemon=True, name="model-backfill")
        self.mon = mon

    def run(self):
        n, lo, hi = self.mon.store.unrecorded_models()
        if not n:
            return
        argv = ["nice", "-n", "19", "journalctl", "--user", "-u", self.mon.cluster["unit"], "-o", "json",
                "--output-fields=MESSAGE", "--no-pager", "--since", "@%d" % int(lo), "--until", "@%d" % (int(hi) + 2)]
        t0, found, batch = time.time(), 0, []
        try:
            proc = subprocess.Popen(remote(self.mon.cluster, self.mon.cluster["frontend_host"], argv, self.mon.local_host),
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=False)
            for raw in proc.stdout:
                if b" prompt=" not in raw:
                    continue
                try:
                    e = json.loads(raw)
                    msg = e.get("MESSAGE")
                    if isinstance(msg, list):
                        msg = bytes(msg).decode("utf-8", "replace")
                    r = parse_request_line(msg or "")
                except Exception:
                    continue
                if r and r["model"]:
                    batch.append((r["model"], int(e["__REALTIME_TIMESTAMP"]) / 1e6))
                    found += 1
                if len(batch) >= 1000:
                    self.mon.store.set_models(batch)
                    batch = []
            self.mon.store.set_models(batch)
            proc.wait(timeout=30)
        except Exception as e:
            log("model backfill:", e)
        left = self.mon.store.unrecorded_models()[0]
        log("model backfill: %d requests had no model; %d request lines read from the journal; %d still unrecorded; %.0f s"
            % (n, found, left, time.time() - t0))


def http_get(url, timeout):
    """(status, body) of a GET: HTTP error statuses are returned; no answer (nothing listening, timeout) raises."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class HealthPoller(threading.Thread):
    """Polls the serving model's health every interval: Mirage's /healthz document, or a containers stack's
    readiness and /metrics. Which one: the one a running switch is starting, else the one the hosts show running."""
    COUNTERS = ("requests", "completed", "failed", "cancelled", "prompt_tokens", "cached_tokens",
                "prefilled_tokens", "generated_tokens")

    def __init__(self, mon, http=None):
        super().__init__(daemon=True, name="healthz")
        self.mon, self.prev, self.latest, self.last_error, self.last_ok = mon, None, None, None, 0.0
        self.http = http or http_get
        self.base = "http://%s" % mon.cluster["frontend"]
        self.url = self.base + "/healthz"
        self.backend_id = "?"
        self.counters = {}  # backend id -> the previous counter reading (also kept in meta across restarts)

    def run(self):
        while True:
            t0 = time.time()
            try:
                self.poll_once(t0)
            except Exception as e:
                self.last_error = str(e)[:200]
                self.mon.store.put(t0, {"service/health_ok": 0})
                self.mon.latest_values["service/health_ok"] = 0
            time.sleep(max(1.0, self.mon.args.interval - (time.time() - t0)))

    def poll_once(self, t0):
        b = self.mon.health_backend()
        bid = b["id"] if b else None
        if bid != self.backend_id:
            self.prev, self.backend_id = None, bid  # rates never mix two backends' counters
        if b is None:
            self.latest = {"ts": t0, "backend": None, "status": "stopped", "backend_failure": False, "model": None,
                           "slots": [], "busy": False, "queue_depth": None, "active": None, "queued": None,
                           "stats": {}, "mem_available_gib": self._rank0_mem()}
            self.last_ok, self.last_error = t0, None
            self.mon.store.put(t0, {"service/health_ok": 0})
            self.mon.latest_values["service/health_ok"] = 0
            return
        if b["health"] == "json":
            return self.poll(t0, b)
        return self.poll_metrics(t0, b)

    def _rank0_mem(self):
        return self.mon.latest_values.get(self.mon.cluster["frontend_host"] + "/mem/available_gib")

    def poll_metrics(self, t0, b):
        """A model with a status-only health check and Prometheus counters (kind containers)."""
        code, _ = self.http(self.base + b["health_path"], 5)
        lat = time.time() - t0
        mcode, body = self.http(self.base + b["metrics_path"], 5)
        if mcode != 200:
            raise RuntimeError("%s answered HTTP %d" % (b["metrics_path"], mcode))
        snap = sglang_snapshot(parse_prometheus(body.decode("utf-8", "replace")))
        ok = code == 200
        v = {"service/health_ok": 1 if ok else 0, "service/healthz_ms": lat * 1000,
             "service/busy": 1 if (snap["running"] or 0) > 0 else 0}
        for k, name in (("running", "active"), ("queued", "queued")):
            if snap[k] is not None:
                v["service/" + name] = snap[k]
        if snap["token_usage"] is not None:
            v["service/kv_usage_pct"] = 100.0 * snap["token_usage"]
        mem = self._rank0_mem()
        if mem is not None:
            v["service/mem_available_gib"] = mem
        ttft = None
        inc = self.increase(t0, b["id"], snap)
        if inc:
            dt, per_model, d_ttft_sum, d_ttft_n = inc
            self.mon.store.put_token_counts(t0, b["id"], per_model)
            tot = {k: sum(x[k] for x in per_model.values()) for k, _ in SGLANG_COUNTERS}
            if dt <= 3 * self.mon.args.interval + 30:  # a baseline from before a monitor restart gives no rates
                v["service/requests_per_min"] = tot["requests"] * 60 / dt
                v["service/gen_tok_s"] = tot["generated"] / dt
                v["service/prefill_tok_s"] = max(0.0, tot["prompt"] - tot["cached"]) / dt
                if tot["prompt"]:
                    v["service/hit_pct"] = 100.0 * tot["cached"] / tot["prompt"]
                if tot["generated"] and snap["spec_accept_length"] is not None:
                    v["service/spec_tokens_per_verify"] = snap["spec_accept_length"]
                if d_ttft_n:
                    ttft = d_ttft_sum / d_ttft_n
                    v["service/ttft_mean_s"] = ttft
        models = sorted(m for m in snap["models"] if m)
        self.latest = {"ts": t0, "backend": b["id"], "status": "ok" if ok else ("starting" if code == 503 else
                                                                                  "HTTP %d" % code),
                       "backend_failure": False, "model": ", ".join(models) or None, "slots": [],
                       "busy": bool(snap["running"]), "queue_depth": snap["queued"], "active": snap["running"],
                       "queued": snap["queued"], "stats": {}, "mem_available_gib": mem,
                       "kv_usage_pct": v.get("service/kv_usage_pct"), "spec_accept_length": snap["spec_accept_length"],
                       "ttft_mean_s": ttft}
        self.last_ok, self.last_error = t0, None
        self.mon.store.put(t0, v)
        self.mon.latest_values.update(v)

    def increase(self, t0, bid, snap):
        """Counter increases since the previous reading of this backend (the first reading after a monitor restart
        uses the one stored in meta; none at all: baseline only): (dt, {model: increases}, ttft sum, ttft count)."""
        prev = self.counters.get(bid)
        if prev is None:
            raw = self.mon.store.meta("counters:" + bid)
            prev = json.loads(raw) if raw else None
        cur = {"ts": t0, "models": snap["models"], "ttft_sum": snap["ttft_sum"], "ttft_count": snap["ttft_count"]}
        self.counters[bid] = cur
        self.mon.store.meta("counters:" + bid, json.dumps(cur))
        if not prev or t0 <= prev["ts"]:
            return None
        per_model = {}
        for m, x in snap["models"].items():
            p = prev["models"].get(m) or {}
            per_model[m] = {k: counter_increase(x[k], p.get(k, 0.0)) or 0.0 for k, _ in SGLANG_COUNTERS}
        return (t0 - prev["ts"], per_model, counter_increase(snap["ttft_sum"], prev.get("ttft_sum")) or 0.0,
                counter_increase(snap["ttft_count"], prev.get("ttft_count")) or 0.0)

    def poll(self, t0, b=None):
        code, body = self.http(self.base + (b["health_path"] if b else "/healthz"), 5)
        if code != 200 and not body:
            raise RuntimeError("/healthz answered HTTP %d" % code)
        d = json.loads(body)
        lat = time.time() - t0
        v = {"service/health_ok": 1 if d.get("status") == "ok" and not d.get("backend_failure") else 0,
             "service/healthz_ms": lat * 1000}
        res = d.get("resident") or {}
        for k in ("active", "queued", "cancelling"):
            if k in res:
                v["service/" + k] = res[k]
        v["service/busy"] = 1 if d.get("busy") else 0
        if d.get("queue_depth") is not None:
            v["service/queue_depth"] = d["queue_depth"]
        if d.get("mem_available_bytes"):
            v["service/mem_available_gib"] = d["mem_available_bytes"] / GIB
        if d.get("spliced_turn_bytes") is not None:
            v["service/spliced_mib"] = d["spliced_turn_bytes"] / 2 ** 20
        for i, s in enumerate(d.get("slots") or []):
            v["service/slot%d/tokens_k" % i] = (s.get("tokens") or 0) / 1000
            v["service/slot%d/valid" % i] = 1 if s.get("valid") else 0
        st = d.get("stats") or {}
        for k in ("last_prefill_tokens_per_s", "last_decode_tokens_per_s"):
            if st.get(k) is not None:
                v["service/" + k] = st[k]
        if self.prev:
            dt = t0 - self.prev[0]
            ps = self.prev[1]
            dd = {k: st.get(k, 0) - ps.get(k, 0) for k in self.COUNTERS}
            if dt > 0 and all(x >= 0 for x in dd.values()):  # negative = frontend restarted
                v["service/requests_per_min"] = dd["requests"] * 60 / dt
                v["service/gen_tok_s"] = dd["generated_tokens"] / dt
                v["service/prefill_tok_s"] = dd["prefilled_tokens"] / dt
                v["service/failed_per_min"] = (dd["failed"] + dd["cancelled"]) * 60 / dt
                if dd["prompt_tokens"]:
                    v["service/hit_pct"] = 100.0 * dd["cached_tokens"] / dd["prompt_tokens"]
        self.prev = (t0, st)
        slots = [{k: s.get(k) for k in ("capacity", "tokens", "valid", "main")} | {"agent": bool(s.get("agent"))}
                 for s in d.get("slots") or []]
        self.latest = {"ts": t0, "backend": b["id"] if b else None,
                       "status": d.get("status"), "backend_failure": bool(d.get("backend_failure")),
                       "model": d.get("model"), "slots": slots, "busy": bool(d.get("busy")),
                       "queue_depth": d.get("queue_depth"), "active": res.get("active"), "queued": res.get("queued"),
                       "stats": {k: st.get(k) for k in self.COUNTERS + ("forks", "desyncs", "abandoned_in_queue")},
                       "mem_available_gib": (d.get("mem_available_bytes") or 0) / GIB,
                       "spliced_turn_bytes": d.get("spliced_turn_bytes"),
                       "splice_store_budget_bytes": d.get("splice_store_budget_bytes")}
        self.last_ok, self.last_error = t0, None
        self.mon.store.put(t0, v)
        self.mon.latest_values.update(v)


# --------------------------------------------------------------------------------------------- backend switch

SWITCH_HEADER = "X-Monitor-Switch"  # not a secret: a custom header a page on another origin cannot send unasked
DROP_CACHES = "sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory"
LIVE_STATES = ("running", "restarting", "paused")
UNIT_UP = ("active", "activating", "reloading", "deactivating")


class SwitchError(Exception):
    pass


def fmt_s(s):
    s = int(s)
    return "%d s" % s if s < 120 else "%d min %02d s" % (s // 60, s % 60)


class Switcher:
    """Switches the serving backend (README, Switching), one switch at a time, in a thread:

      preflight  every target container exists (and Mirage's unit is installed); nothing is stopped otherwise
      stop       every backend with anything running, the target's leftovers included. Mirage: its unit, then its
                 containers; others: their containers (docker stop, kept for the next start). Then all stopped, the
                 unit inactive and the frontend port free
      free       drop the page cache on every host (sudo -n, else a privileged container of the cluster image) and
                 wait until every host's MemAvailable is above --switch-min-free-gib (the previous backend's memory
                 is back)
      start      Mirage: docker start r3, r2, r1 (restart unless-stopped), then reset-failed + start its unit, as
                 OPERATIONS.md Persistence and autoresearch/redeploy.sh do; others: docker start every rank
      wait       the target's health check passes (early failure: its unit failed, or a container it started is
                 exited on two checks in a row)

    A failure after preflight stops the target again and starts the previous backend, if one was serving, and waits
    for it. The state is saved after every step; a monitor restart during a switch marks it interrupted and resumes
    nothing (switch again: every step is idempotent)."""

    LOG_LINES = 80

    def __init__(self, mon, run=None, http=None, sleep=None, clock=None, poll_s=15.0):
        self.mon = mon
        self.run = run or self._ssh
        self.http = http or http_get
        self.sleep = sleep or time.sleep
        self.clock = clock or time.time
        self.poll_s = poll_s
        self.min_free_gib = float(getattr(mon.args, "switch_min_free_gib", 64.0))
        self.lock = threading.Lock()
        self.thread = None
        raw = mon.store.meta("switch_state")
        self.state = json.loads(raw) if raw else None
        if self.state and not self.state.get("finished"):
            self._log("the monitor restarted during step '%s'; nothing was resumed: check which model runs and "
                      "switch again" % self.state.get("step"))
            self._finish("interrupted")

    # ---- requests

    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def control_enabled(self):
        """Switching is on unless the monitor runs with --no-switch or only serves a stored database. The
        dashboard is for local use (the hub's Tailscale address): no secret, the page's confirmation is the gate."""
        return not getattr(self.mon.args, "no_switch", False) and not getattr(self.mon.args, "no_collect", False)

    def request(self, to, force=False, client=""):
        """Start a switch to backend `to`: (HTTP status, response)."""
        if getattr(self.mon.args, "no_collect", False):
            return 409, {"error": "this monitor only serves a stored database (--no-collect)"}
        if not self.control_enabled():
            return 403, {"error": "switching is turned off on this monitor (--no-switch)"}
        b = self.mon.backend_by_id.get(to)
        if b is None:
            return 400, {"error": "unknown model %r (known: %s)" % (to, ", ".join(self.mon.backend_by_id))}
        with self.lock:
            if self.running():
                return 409, {"error": "a switch to %s is in progress (%s)" % (self.state["to"], self.state["step"])}
            st = self.mon.backend_status()
            if not st["known"]:
                return 409, {"error": "the machines' container states are not known yet; try again in a minute"}
            frm = st["active"]
            h = (self.mon.health.latest if self.mon.health else None) or {}
            if frm == to and st["backends"][to]["full"] and h.get("backend") == to and h.get("status") == "ok" \
                    and not force:
                return 409, {"error": "%s is already serving" % b["label"]}
            busy = int(h.get("active") or 0) + int(h.get("queued") or 0) if h.get("backend") == frm else 0
            if busy and not force:
                return 409, {"error": "%d request(s) in flight on %s; switching now interrupts them" % (busy, frm),
                             "busy": busy}
            self._begin(frm, to, force, client)
            self.thread = threading.Thread(target=self._switch, args=(frm, to), daemon=True, name="switch")
            self.thread.start()
            return 202, {"ok": True, "switch": self.state}

    def run_now(self, frm, to, client="plan"):
        """The whole switch in this thread, without the request checks (--plan and the tests)."""
        self._begin(frm, to, False, client)
        self._switch(frm, to)
        return self.state

    def _begin(self, frm, to, force, client):
        now = self.clock()
        self.state = {"id": int(now), "from": frm, "to": to, "step": "preflight", "started": now, "finished": None,
                      "outcome": None, "force": bool(force), "client": client, "log": []}
        self._log("switch %s -> %s requested by %s%s" % (frm, to, client or "?", " (forced)" if force else ""))

    # ---- state

    def _save(self):
        self.mon.store.meta("switch_state", json.dumps(self.state))

    def _log(self, msg):
        self.state["log"] = (self.state.get("log") or [])[-(self.LOG_LINES - 1):] + [[self.clock(), msg]]
        self._save()
        log("switch:", msg)

    def _step(self, name):
        self.state["step"] = name
        self._log("step: " + name)

    def _seed(self):
        """Hand the states the switch just verified to the monitor (the probes' docker ps is up to 30 s old)."""
        try:
            for b in self.mon.backends:
                self.mon.seed_backend_states(b, self._states(b), self._unit(b) if b["unit"] else None)
        except Exception as e:
            log("switch: could not refresh the container states: %s" % e)

    def _finish(self, outcome):
        if outcome != "interrupted":
            self._seed()
        self.state["finished"], self.state["outcome"] = self.clock(), outcome
        self._log("finished: %s after %s" % (outcome, fmt_s(self.state["finished"] - self.state["started"])))
        detail = next((m for _, m in reversed(self.state["log"][:-1]) if not m.startswith("step: ")), "")
        self.mon.store.add_backend_event(self.state["started"], self.state["from"], self.state["to"], outcome,
                                         self.state["finished"] - self.state["started"], detail)

    # ---- the switch

    def _switch(self, frm, to):
        t = self.mon.backend_by_id[to]
        prev = self.mon.backend_by_id.get(frm) if frm != to else None
        try:
            self._preflight(t)
        except Exception as e:
            self._log("refused: %s (nothing was stopped)" % e)
            return self._finish("failed")
        try:
            self._step("stop")
            self._stop_all()
            self._step("free")
            self._free()
            self._step("start")
            self._start(t)
            self._step("wait")
            self._wait(t)
            return self._finish("ok")
        except Exception as e:
            self._log("%s failed: %s" % (t["label"], e))
        try:
            self._step("rollback: stop")
            self._stop_all()
            if prev is None:
                return self._finish("failed")
            self._step("rollback: free")
            self._free()
            self._step("rollback: start")
            self._start(prev)
            self._step("rollback: wait")
            self._wait(prev)
            return self._finish("failed; rolled back to %s" % prev["id"])
        except Exception as e:
            self._log("rollback failed: %s" % e)
            return self._finish("failed; rollback failed")

    # ---- host commands

    def _ssh(self, host, argv, timeout):
        """(returncode, stdout, stderr) of argv on host; only stdout is ever parsed (ssh warns on stderr)."""
        try:
            p = subprocess.run(remote(self.mon.cluster, host, argv, self.mon.local_host), capture_output=True,
                               text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return 124, "", "timed out after %d s" % timeout
        return p.returncode, p.stdout, p.stderr

    def _must(self, host, argv, timeout=120):
        rc, out, err = self.run(host, argv, timeout)
        if rc != 0:
            raise SwitchError("%s: `%s` exited %s: %s" % (host, " ".join(argv), rc, (err or out).strip()[-200:]))
        return out

    def _query(self, host, argv, timeout=30, missing=None):
        """A read-only query: stdout stripped, or `missing` when stderr says the object does not exist. Any other
        failure (ssh down, docker daemon, timeout) is retried twice and then raised: it never reads as stopped."""
        for attempt in range(3):
            rc, out, err = self.run(host, argv, timeout)
            if rc == 0:
                return out.strip()
            if missing is not None and "no such object" in (err + out).lower():
                return missing
            if attempt < 2:
                self.sleep(5)
        raise SwitchError("cannot query %s: `%s` exited %s: %s" % (host, " ".join(argv), rc, (err or out).strip()[-200:]))

    @staticmethod
    def _parallel(fn, items):
        """fn(item) for every item at once; the first error is raised once all have finished."""
        errors, threads = [], []

        def call(x):
            try:
                fn(x)
            except Exception as e:
                errors.append(e)
        for x in items:
            th = threading.Thread(target=call, args=(x,), daemon=True)
            th.start()
            threads.append(th)
        for th in threads:
            th.join()
        if errors:
            raise errors[0]

    def _states(self, b):
        res = {}

        def one(i):
            res[i] = self._query(b["hosts"][i], ["docker", "inspect", "-f", "{{.State.Status}}", b["containers"][i]],
                                 missing="missing")
        self._parallel(one, range(len(b["containers"])))
        return [res[i] for i in range(len(b["containers"]))]

    def _unit(self, b, prop="ActiveState"):
        return self._query(self.mon.cluster["frontend_host"],
                           ["systemctl", "--user", "show", "-p", prop, "--value", b["unit"]])

    def _preflight(self, t):
        missing = ["%s on %s" % (n, h) for h, n, s in zip(t["hosts"], t["containers"], self._states(t))
                   if s == "missing"]
        if missing:
            raise SwitchError("container(s) not found: %s" % ", ".join(missing))
        if t["unit"] and self._unit(t, "LoadState") != "loaded":
            raise SwitchError("unit %s is not installed on %s" % (t["unit"], self.mon.cluster["frontend_host"]))
        self._log("preflight: %s's %d containers exist%s" % (t["label"], len(t["containers"]),
                                                            "; unit %s installed" % t["unit"] if t["unit"] else ""))

    def _stop_all(self):
        head = self.mon.cluster["frontend_host"]
        for b in self.mon.backends:
            if b["unit"] and self._unit(b) in UNIT_UP:
                self._log("stopping %s: systemctl --user stop %s on %s" % (b["label"], b["unit"], head))
                self._must(head, ["systemctl", "--user", "stop", b["unit"]], 120)
            up = [i for i, s in enumerate(self._states(b)) if s in LIVE_STATES]
            if up:
                self._log("stopping %s: docker stop %s" % (b["label"], ", ".join(
                    "%s on %s" % (b["containers"][i], b["hosts"][i]) for i in up)))
                st = int(b["stop_timeout_s"])
                self._parallel(lambda i: self._must(b["hosts"][i], ["docker", "stop", "-t", str(st), b["containers"][i]],
                                                    st + 60), up)
        for b in self.mon.backends:
            still = [n for n, s in zip(b["containers"], self._states(b)) if s in LIVE_STATES]
            if still:
                raise SwitchError("still running after docker stop: %s" % ", ".join(still))
            if b["unit"] and self._unit(b) in UNIT_UP:
                raise SwitchError("unit %s is still active" % b["unit"])
        if self.mon.cluster.get("frontend"):
            port = self.mon.cluster["frontend"].rsplit(":", 1)[1]
            deadline = self.clock() + 60
            while self._query(head, ["ss", "-Htln", "( sport = :%s )" % port]):
                if self.clock() >= deadline:
                    raise SwitchError("port %s on %s is still bound after every model stopped" % (port, head))
                self.sleep(5)
            self._log("every model stopped; port %s on %s is free" % (port, head))

    def _mem_gib(self, host):
        out = self._query(host, ["grep", "MemAvailable", "/proc/meminfo"])
        return int(out.split()[1]) / 2 ** 20

    def _free(self):
        hosts = [h["host"] for h in self.mon.cluster["hosts"]]

        def drop(h):
            rc, _, _ = self.run(h, ["sudo", "-n", "sh", "-c", DROP_CACHES], 180)
            if rc != 0:
                if not self.mon.cluster.get("image"):
                    raise SwitchError("%s: no sudo and no cluster image to drop the page cache" % h)
                self._must(h, ["docker", "run", "--rm", "--privileged", "--network", "none", "--user", "0:0",
                               "--entrypoint", "/bin/sh", self.mon.cluster["image"], "-c", DROP_CACHES], 240)
        self._parallel(drop, hosts)
        deadline = self.clock() + 300
        while True:
            mem = {h: self._mem_gib(h) for h in hosts}
            low = {h: m for h, m in mem.items() if m < self.min_free_gib}
            if not low:
                break
            if self.clock() >= deadline:
                raise SwitchError("memory not released within 5 min (MemAvailable %s; need %.0f GiB)" % (
                    ", ".join("%s %.1f GiB" % (h, m) for h, m in low.items()), self.min_free_gib))
            self.sleep(10)
        self._log("page cache dropped; MemAvailable %s GiB" % " / ".join("%.1f" % mem[h] for h in hosts))

    def _start(self, t):
        head = self.mon.cluster["frontend_host"]
        if t["kind"] == "mirage":
            for r in range(len(t["containers"]) - 1, 0, -1):  # followers first: r3, r2, r1
                h, n = t["hosts"][r], t["containers"][r]
                self._must(h, ["docker", "update", "--restart=unless-stopped", n], 60)
                self._must(h, ["docker", "start", n], 120)
                self._log("started %s on %s" % (n, h))
            self.run(head, ["systemctl", "--user", "reset-failed", t["unit"]], 30)  # nonzero when not failed
            self._must(head, ["systemctl", "--user", "start", t["unit"]], 120)
            self._log("started %s on %s (rank 0 + frontend)" % (t["unit"], head))
        else:
            self._parallel(lambda i: self._must(t["hosts"][i], ["docker", "start", t["containers"][i]], 120),
                           range(len(t["containers"])))
            self._log("started %s" % ", ".join("%s on %s" % (n, h) for h, n in zip(t["hosts"], t["containers"])))

    def _healthy(self, t):
        url = "http://%s%s" % (self.mon.cluster["frontend"], t["health_path"])
        try:
            code, body = self.http(url, 10)
        except Exception as e:
            return False, "no answer (%s)" % str(e)[:80]
        if t["health"] == "status":
            return code == 200, "HTTP %d" % code
        try:
            d = json.loads(body or b"{}")
        except ValueError:
            return False, "HTTP %d, not JSON" % code
        return code == 200 and d.get("status") == "ok" and not d.get("backend_failure"), "status %s" % d.get("status")

    def _wait(self, t):
        started = list(range(1, len(t["containers"]))) if t["kind"] == "mirage" else list(range(len(t["containers"])))
        t0 = self.clock()
        deadline, last_note, n, dead_before = t0 + float(t["start_timeout_s"]), t0, 0, set()
        while True:
            ok, note = self._healthy(t)
            if ok:
                self._log("%s is healthy after %s" % (t["label"], fmt_s(self.clock() - t0)))
                return
            n += 1
            if n % 2 == 0:
                try:
                    unit = self._unit(t) if t["unit"] else None
                    states = self._states(t)
                except SwitchError as e:  # a host did not answer: keep waiting for the health check
                    note = "%s; %s" % (note, e)
                    unit, states = None, None
                if unit == "failed":
                    raise SwitchError("unit %s failed (journalctl --user -u %s on %s)" % (
                        t["unit"], t["unit"], self.mon.cluster["frontend_host"]))
                if states is not None:
                    dead = {t["containers"][i] for i in started if states[i] in ("exited", "dead", "missing")}
                    if dead & dead_before:
                        raise SwitchError("exited while starting: %s (docker logs)" % ", ".join(sorted(dead & dead_before)))
                    dead_before = dead
            if self.clock() >= deadline:
                raise SwitchError("not healthy within %s (%s)" % (fmt_s(t["start_timeout_s"]), note))
            if self.clock() - last_note >= 120:
                self._log("waiting for %s: %s (%s)" % (t["label"], note, fmt_s(self.clock() - t0)))
                last_note = self.clock()
            self.sleep(self.poll_s)


class FakeCluster:
    """A simulated cluster for --plan and the tests: answers the Switcher's queries from an assumed state, applies
    its docker / systemctl commands to that state and records every command. Nothing is contacted.

    running: the backends whose processes run at the start; ready_after_s: how long a started backend takes to
    pass its health check; never_ready: backends that never do; unreachable: hosts whose ssh fails (255) for
    every command; flaky: {host: n} fails the host's next n commands."""

    def __init__(self, mon, running=(), ready_after_s=0.0, never_ready=(), mem_gib=110.0, unreachable=(), flaky=None):
        self.mon, self.t, self.cmds = mon, 1.0e9, []
        self.unreachable, self.flaky = set(unreachable), dict(flaky or {})
        self.c = {(h, n): ("running" if b["id"] in running else "exited")
                  for b in mon.backends for h, n in zip(b["hosts"], b["containers"])}
        self.units = {b["unit"]: ("active" if b["id"] in running else "inactive") for b in mon.backends if b["unit"]}
        self.started = {}
        self.ready_after_s, self.never_ready, self.mem_gib = ready_after_s, set(never_ready), mem_gib

    def clock(self):
        return self.t

    def sleep(self, s):
        self.t += s

    def _rank0(self, unit):
        b = next(b for b in self.mon.backends if b["unit"] == unit)
        return b["hosts"][0], b["containers"][0]

    def run(self, host, argv, timeout):
        a = list(argv)
        self.cmds.append((host, a))
        if host in self.unreachable or self.flaky.get(host, 0) > 0:
            self.flaky[host] = self.flaky.get(host, 0) - 1
            return 255, "", "ssh: connect to host %s port 22: Connection timed out" % host
        if a[:2] == ["docker", "inspect"]:
            st = self.c.get((host, a[-1]))
            return (0, st + "\n", "") if st else (1, "", "Error: No such object: " + a[-1])
        if a[:2] == ["docker", "stop"]:
            self.c[(host, a[-1])] = "exited"
            return 0, a[-1] + "\n", ""
        if a[:2] == ["docker", "start"]:
            self.c[(host, a[-1])], self.started[a[-1]] = "running", self.t
            return 0, a[-1] + "\n", ""
        if a[:2] == ["systemctl", "--user"]:
            verb, unit = a[2], a[-1]
            if verb == "show":
                return 0, ("loaded" if "LoadState" in a else self.units.get(unit, "inactive")) + "\n", ""
            if verb == "stop":  # the frontend's rank 0 stops with it
                self.units[unit] = "inactive"
                self.c[self._rank0(unit)] = "exited"
            elif verb == "start":
                self.units[unit], self.started[unit] = "active", self.t
                self.c[self._rank0(unit)] = "running"
            elif verb == "reset-failed":
                return 1, "", "Failed to reset failed state of unit %s: Unit %s not loaded or not failed." % (unit, unit)
            return 0, "", ""
        if a[0] == "grep":
            return 0, "MemAvailable:   %d kB\n" % int(self.mem_gib * 2 ** 20), ""
        return 0, "", ""  # ss (nothing bound), docker update, page cache drop

    def http(self, url, timeout):
        for b in self.mon.backends:  # the backend with every process running answers on the frontend port
            if all(self.c[(h, n)] == "running" for h, n in zip(b["hosts"], b["containers"])) and \
                    (b["unit"] is None or self.units.get(b["unit"]) == "active"):
                since = max(self.started.get(n, 0.0) for n in b["containers"] + ([b["unit"]] if b["unit"] else []))
                ready = b["id"] not in self.never_ready and self.t - since >= self.ready_after_s
                if b["health"] == "status":
                    return (200 if ready else 503), b""
                return (200 if ready else 503), json.dumps({"status": "ok" if ready else "starting"}).encode()
        raise ConnectionRefusedError("nothing listens on %s" % url)

    def plan(self):
        """The recorded commands as `host  $ remote command` lines; queries are marked with `?`."""
        out = []
        for host, a in self.cmds:
            q = a[0] in ("ss", "grep") or a[:2] == ["docker", "inspect"] or a[:3] == ["systemctl", "--user", "show"]
            out.append("%s %-11s $ %s" % ("?" if q else " ", host, " ".join(shlex.quote(x) for x in a)))
        return out


# --------------------------------------------------------------------------------------------- monitor + alerts

class Monitor:
    def __init__(self, args):
        self.args = args
        self.cluster = load_cluster(args.cluster)
        bpath = getattr(args, "backends", None)
        if bpath is None and (HERE / "backends.json").exists():  # the installed copy (install.sh)
            bpath = str(HERE / "backends.json")
        self.backends = load_backends(bpath, self.cluster)
        self.backend_by_id = {b["id"]: b for b in self.backends}
        self.container_re = "^(%s)$" % "|".join(re.escape(n) for b in self.backends for n in b["containers"])
        self.local_host = args.local_host or socket.gethostname()
        self.store = Store(args.db, args.interval)
        self.latest_values = {}
        collect = not args.no_collect
        self.hosts = [HostSource(self, h) for h in self.cluster["hosts"]]  # not started with --no-collect
        self.journal = JournalSource(self) if collect and not args.no_journal else None
        self.health = HealthPoller(self) if collect and self.cluster.get("frontend") else None
        self.switcher = Switcher(self)

    def backend_status(self):
        """Per backend: each rank container's state and the unit's (from the hosts' latest docker ps / user units);
        active = the one backend with anything running, "none", or "conflict" (more than one)."""
        by_host = {s.host: s for s in self.hosts}
        head = by_host.get(self.cluster["frontend_host"])
        per, known = {}, all(s.deriver.containers is not None for s in self.hosts)
        for b in self.backends:
            states = []
            for h, n in zip(b["hosts"], b["containers"]):
                cs = by_host[h].deriver.containers
                states.append(None if cs is None else (cs.get(n) or {}).get("state", "missing"))
            unit = None
            if b["unit"]:
                units = head.deriver.units if head else None
                unit = None if units is None else (units.get(b["unit"]) or {}).get("sub", "dead")
            running = sum(1 for s in states if s in LIVE_STATES)
            up = running > 0 or unit not in (None, "dead", "failed")
            full = running == len(states) and (b["unit"] is None or unit == "running")
            per[b["id"]] = {"containers": states, "running": running, "of": len(states), "unit": unit,
                            "up": up, "full": full}
        ups = [k for k, v in per.items() if v["up"]]
        active = ups[0] if len(ups) == 1 else ("conflict" if ups else "none")
        return {"known": known, "active": active, "backends": per}

    def seed_backend_states(self, b, states, active_state):
        """Container states (and the unit's ActiveState) a switch verified, until the next docker ps sample."""
        by_host = {s.host: s for s in self.hosts}
        for h, n, st in zip(b["hosts"], b["containers"], states):
            d = by_host[h].deriver
            if d.containers is not None:
                d.containers[n] = {"state": st, "status": st + " (verified by the switch)"}
        head = by_host.get(self.cluster["frontend_host"])
        if b["unit"] and head and head.deriver.units is not None:
            sub = {"active": "running", "inactive": "dead", "failed": "failed"}.get(active_state, active_state)
            if sub == "dead":
                head.deriver.units.pop(b["unit"], None)
            else:
                head.deriver.units[b["unit"]] = {"active": active_state, "sub": sub}

    def health_backend(self):
        """The backend whose health the poller checks: a running switch's target, else the active one (before the
        first docker samples: the only backend, if there is one)."""
        if self.switcher.running():
            return self.backend_by_id.get(self.switcher.state["to"])
        st = self.backend_status()
        if not st["known"]:
            return self.backends[0] if len(self.backends) == 1 else None
        return self.backend_by_id.get(st["active"])

    def backend_info(self):
        last = self.store.last_start_seconds()
        sw = self.switcher
        keys = ("id", "kind", "label", "model", "served_model", "source", "containers", "unit", "typical_start_s",
                "mem_floor_gib", "start_timeout_s")
        return {"backends": [dict({k: b.get(k) for k in keys}, last_start_s=last.get(b["id"])) for b in self.backends],
                "status": self.backend_status(), "switching": sw.running(), "switch": sw.state,
                "control": sw.control_enabled(),
                "history": self.store.backend_events(8)}

    def start(self):
        for s in self.hosts if not self.args.no_collect else []:
            s.start()
        if self.journal:
            self.journal.start()
            ModelBackfill(self).start()
        if self.health:
            self.health.start()
        if not self.args.no_collect:
            threading.Thread(target=self._rollup_loop, daemon=True, name="rollup").start()

    def _rollup_loop(self):
        while True:
            time.sleep(60)
            try:
                if self.journal and self.journal.batch:
                    self.journal.flush()
                self.store.rollup()
            except Exception as e:
                log("rollup:", e)

    def floor_gib(self, bs=None):
        """The MemAvailable floor of the backend that serves (or is being started)."""
        b = self.backend_by_id.get(self.switcher.state["to"]) if self.switcher.running() else \
            self.backend_by_id.get((bs or self.backend_status())["active"])
        return float(b["mem_floor_gib"]) if b else RULE_H_FLOOR_GIB

    def alerts(self):
        a, now, t = [], time.time(), self.args
        lv = self.latest_values

        def add(level, where, what):
            a.append({"level": level, "where": where, "what": what})

        bs = self.backend_status()
        switching = self.switcher.running()
        ab = self.backend_by_id.get(bs["active"])
        floor = self.floor_gib(bs)
        if switching:
            st = self.switcher.state
            add("warn", "service", "switching %s -> %s: %s (%s); the service is down until it finishes" % (
                st["from"], st["to"], st["step"], ago(now - st["started"])))
        elif bs["known"]:
            if bs["active"] == "conflict":
                add("crit", "service", "more than one model is running: %s" % ", ".join(
                    k for k, v in bs["backends"].items() if v["up"]))
            elif bs["active"] == "none":
                add("crit", "service", "no model is running (start one under Model)")
            elif not bs["backends"][ab["id"]]["full"]:
                x = bs["backends"][ab["id"]]
                for h, n, state in zip(ab["hosts"], ab["containers"], x["containers"]):
                    if state not in LIVE_STATES:
                        add("crit", h, "%s container %s %s" % (ab["label"], n, state))
                if ab["unit"] and x["unit"] != "running":
                    add("crit", self.cluster["frontend_host"], "%s unit %s %s" % (ab["label"], ab["unit"], x["unit"]))

        for s in self.hosts:
            h = s.host
            if now - s.last_line > 3 * t.interval + 10:
                add("crit", h, "no samples for %s (%s)" % (ago(now - s.last_line) if s.last_line else "ever",
                                                           s.last_error or "starting"))
                continue
            g = lv.get(h + "/gpu/temp_c")
            if g is not None and g >= t.gpu_temp_crit:
                add("crit", h, "GPU %.0f °C" % g)
            elif g is not None and g >= t.gpu_temp_warn:
                add("warn", h, "GPU %.0f °C" % g)
            z = lv.get(h + "/temp/zone_max")
            if z is not None and z >= t.zone_temp_warn:
                add("warn", h, "thermal zone %.0f °C" % z)
            nv = lv.get(h + "/temp/nvme_max")
            if nv is not None and nv >= t.nvme_temp_warn:
                add("warn", h, "NVMe %.0f °C" % nv)
            m = lv.get(h + "/mem/available_gib")
            if switching or ab is None:
                pass  # the floor belongs to the serving model; memory moves while a switch runs
            elif m is not None and m < floor:
                add("crit", h, "MemAvailable %.2f GiB < %s floor %g GiB" % (m, ab["label"], floor))
            elif m is not None and m < floor + t.mem_margin_gib:
                add("warn", h, "MemAvailable %.2f GiB (%s floor %g GiB)" % (m, ab["label"], floor))
            mask = lv.get(h + "/gpu/throttle_mask")
            if mask:
                add("warn", h, "GPU clock event reasons 0x%x" % int(mask))
            if lv.get(h + "/wifi/connected") == 0:
                add("crit", h, "Wi-Fi not connected (NCCL bootstrap interface)")
            sample = s.latest or {}
            it = sample.get("intake") or {}
            if it.get("unread") and it.get("oldest_s", 0) >= t.intake_stall_s:
                add("crit", "service", "frontend intake jammed: %d request(s) unread for %s (a stalled upload holds the "
                    "request-reading turn; on %s: sudo ss -K state established '( sport = :%s and dst CLIENT )')"
                    % (it["unread"], ago(it["oldest_s"]), h, self.cluster["frontend"].rsplit(":", 1)[1]))
            for dev, e in (sample.get("rdma") or {}).items():
                if e.get("state") != "ACTIVE":
                    add("crit", h, "RDMA %s %s" % (dev, e.get("state") or "missing"))
                if (lv.get("%s/rdma/%s/errors" % (h, dev)) or 0) > 0:
                    add("warn", h, "RDMA %s error counters increasing" % dev)
            for a_, r in (sample.get("peers") or {}).items():
                if not r.get("ok"):
                    add("crit", h, "ring peer %s does not answer ping" % a_)
            for mnt, d in (sample.get("disk") or {}).items():
                if d.get("total") and d["free"] / d["total"] < 0.1:
                    add("warn", h, "disk %s %.0f%% free" % (mnt, 100 * d["free"] / d["total"]))
            if s.deriver.containers is not None:
                for u, st in (s.deriver.units or {}).items():
                    if st.get("sub") in ("auto-restart", "failed"):
                        add("warn", h, "user unit %s %s" % (u, st.get("sub")))
        if self.health and not switching and ab is not None:
            hl = self.health.latest
            if self.health.last_error:
                add("crit", "service", "%s health check unreachable: %s" % (ab["label"], self.health.last_error))
            elif hl and hl.get("backend") == ab["id"] and (hl["status"] != "ok" or hl["backend_failure"]):
                add("crit", "service", "%s health: %s" % (ab["label"], hl["status"]))
        if self.journal and self.journal.last_error and self.journal.restarts and \
                now - self.journal.last_line > 600:
            add("warn", "monitor", "journal stream: %s" % self.journal.last_error)
        order = {"crit": 0, "warn": 1}
        return sorted(a, key=lambda x: order[x["level"]])

    def latest(self):
        now = time.time()
        hosts = []
        for s in self.hosts:
            x = s.latest or {}
            hosts.append({"host": s.host, "rank": next(h["rank"] for h in self.cluster["hosts"] if h["host"] == s.host),
                          "last_seen": s.last_line, "error": s.last_error, "uptime_s": x.get("uptime_s"),
                          "gpu": x.get("gpu"), "temps": x.get("temps"), "mem": x.get("mem"), "disk": x.get("disk"),
                          "wifi": x.get("wifi"), "peers": x.get("peers"),
                          "rdma": {k: {"state": e.get("state"), "rate_gbps": e.get("rate_gbps"), "netdev": e.get("netdev"),
                                       "errors_total": sum(e.get(c) or 0 for c in RDMA_ERRORS)}
                                   for k, e in (x.get("rdma") or {}).items()},
                          "containers": {k: v for k, v in (s.deriver.containers or {}).items() if s.deriver.rx.match(k)},
                          "units": s.deriver.units,
                          "values": {k.split("/", 1)[1]: v for k, v in self.latest_values.items()
                                     if k.startswith(s.host + "/")}})
        day = self.store.requests(now - 86400, now)
        info = self.backend_info()
        active = self.backend_by_id.get(info["status"]["active"])
        return {"now": now, "cluster": {k: self.cluster[k] for k in ("name", "frontend", "frontend_host", "unit")},
                "interval": self.args.interval, "floor_gib": self.floor_gib(info["status"]), "hosts": hosts,
                "backend": info,
                "counters_24h": self.store.counter_totals(now - 86400, now, active["id"]) if active else None,
                "service": self.health.latest if self.health else None,
                "service_values": {k.split("/", 1)[1]: v for k, v in self.latest_values.items()
                                   if k.startswith("service/")},
                "requests_24h": request_summary(day), "alerts": self.alerts(),
                "journal": {"requests_seen": self.journal.requests_seen if self.journal else None,
                            "last_line": self.journal.last_line if self.journal else None}}


def ago(s):
    s = int(s)
    return "%ds" % s if s < 120 else ("%dm" % (s // 60) if s < 7200 else "%dh" % (s // 3600))


# --------------------------------------------------------------------------------------------- HTTP

STATIC = {"/static/uPlot.iife.min.js": "application/javascript", "/static/uPlot.min.css": "text/css"}


def make_handler(mon: Monitor):
    index = HERE / "index.html"

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json"):
            b = body if isinstance(body, bytes) else json.dumps(body, separators=(",", ":"),
                                                                  default=float).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[-1] for k, v in parse_qs(u.query).items()}
            now = time.time()
            t_to = float(q.get("to", now))
            t_from = float(q.get("from", t_to - 3600))
            try:
                if u.path in ("/", "/index.html"):
                    return self.send(200, index.read_bytes(), "text/html; charset=utf-8")
                if u.path in STATIC:
                    return self.send(200, (HERE / "static" / u.path[8:]).read_bytes(), STATIC[u.path])
                if u.path == "/api/latest":
                    return self.send(200, mon.latest())
                if u.path == "/api/series":
                    pats = [p for p in q.get("names", "").split(",") if p]
                    return self.send(200, mon.store.query(pats, int(t_from), int(t_to), int(q.get("points", 800))))
                if u.path == "/api/names":
                    return self.send(200, sorted(mon.store.sids))
                if u.path == "/api/requests":
                    step = int(q.get("step", 0)) or max(60, int((t_to - t_from) / 120) // 60 * 60)
                    user_only = q.get("who", "user") == "user"
                    sums = mon.store.request_sums(t_from, t_to, step, user_only)
                    sample, n = mon.store.request_sample(t_from, t_to, user_only, PERCENTILE_SAMPLE)
                    return self.send(200, {"step": step, "requests": n, "sampled": len(sample),
                                           "buckets": request_buckets(sums, sample, t_from, t_to, step),
                                           "points": [[r["ts"], r["decode_tok_s"], r["generated"], r["prompt"],
                                                       r["cached"], (r["first_token_ms"] or 0) / 1000,
                                                       r["outcome"], r["cls"], r["user"]]
                                                      for r in thin(sample, int(q.get("max_points", 6000)))]})
                if u.path == "/api/tokens":
                    # since=TS,TS,...: one window per start (the page sends the last 24 h, 7 days, its local month)
                    since = [float(x) for x in q.get("since", "").split(",") if x][:8] or [t_to - 86400]
                    user_only = q.get("who", "user") == "user"
                    return self.send(200, {"to": t_to, "since": since, "who": "user" if user_only else "all",
                                           "unrecorded": mon.store.unrecorded_models()[0],
                                           "windows": mon.store.token_totals(since, t_to, user_only)})
                if u.path == "/api/requests/recent":
                    return self.send(200, mon.store.requests(0, now, int(q.get("limit", 50))))
                if u.path == "/api/backend":
                    return self.send(200, mon.backend_info())
                return self.send(404, {"error": "not found"})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                return self.send(500, {"error": str(e)})

        def do_POST(self):
            # The only write: start a model switch. It needs JSON and the X-Monitor-Switch header: a page on
            # another origin cannot send either without a CORS preflight, which this server never grants (no OPTIONS
            # handler), so only the dashboard itself (or a deliberate curl) can switch.
            try:
                if urlparse(self.path).path != "/api/backend/switch":
                    return self.send(404, {"error": "not found"})
                n = int(self.headers.get("Content-Length") or 0)
                if n > 4096:
                    return self.send(413, {"error": "body too large"})
                if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                    return self.send(415, {"error": "send application/json"})
                if self.headers.get(SWITCH_HEADER) != "1":
                    return self.send(403, {"error": "send the header %s: 1" % SWITCH_HEADER})
                try:
                    body = json.loads(self.rfile.read(n) or b"{}")
                except ValueError:
                    return self.send(400, {"error": "body is not JSON"})
                if not isinstance(body, dict):
                    return self.send(400, {"error": "body must be a JSON object"})
                code, res = mon.switcher.request(str(body.get("to", "")), bool(body.get("force")),
                                                 self.client_address[0])
                return self.send(code, res)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                return self.send(500, {"error": str(e)})

    return H


def print_check(mon):
    """The switch's read-only queries through the real runner (ssh, or locally on this host): what a switch would
    see now. Exit 1 when a query fails."""
    sw = mon.switcher
    ok = True
    print("# backend check on cluster %s from %s (read-only)" % (mon.cluster["name"], mon.local_host))
    for b in mon.backends:
        try:
            states = sw._states(b)
            unit = " · unit %s: %s / %s" % (b["unit"], sw._unit(b, "LoadState"), sw._unit(b)) if b["unit"] else ""
            print("%-8s %s%s" % (b["id"], ", ".join("%s %s" % (n, st) for n, st in zip(b["containers"], states)), unit))
        except SwitchError as e:
            ok = False
            print("%-8s FAILED: %s" % (b["id"], e))
    head = mon.cluster["frontend_host"]
    try:
        port = mon.cluster["frontend"].rsplit(":", 1)[1]
        bound = sw._query(head, ["ss", "-Htln", "( sport = :%s )" % port])
        print("port     %s on %s: %s" % (port, head, "bound" if bound else "free"))
    except SwitchError as e:
        ok = False
        print("port     FAILED: %s" % e)
    for h in [x["host"] for x in mon.cluster["hosts"]]:
        try:
            mem = sw._mem_gib(h)
            rc, _, err = sw.run(h, ["sudo", "-n", "true"], 30)
            print("host     %s: MemAvailable %.1f GiB · sudo -n %s" % (h, mem, "ok" if rc == 0 else "no (%s)" % err.strip()[:60]))
        except SwitchError as e:
            ok = False
            print("host     %s FAILED: %s" % (h, e))
    print("control  switching %s" % ("off (--no-switch)" if getattr(mon.args, "no_switch", False) else "on"))
    return 0 if ok else 1


def print_plan(mon, frm, to):
    """The per-host commands of a switch from `frm` (assumed fully running; "none" = nothing) to `to`, simulated."""
    fake = FakeCluster(mon, running=[frm] if frm in mon.backend_by_id else [])
    sw = Switcher(mon, run=fake.run, http=fake.http, sleep=fake.sleep, clock=fake.clock, poll_s=15.0)
    state = sw.run_now(frm, to)
    print("# switch %s -> %s on cluster %s (simulated: no host contacted; ? = read-only query)" % (
        frm, to, mon.cluster["name"]))
    print("\n".join(fake.plan()))
    print("# outcome in the simulation: %s" % state["outcome"])
    return 0 if state["outcome"] == "ok" else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cluster", required=True, help="mirage.cluster.v1 file (ops/cluster.ours.json)")
    p.add_argument("--db", help="SQLite file; a durable path (never /tmp on the Sparks); not needed with --plan")
    p.add_argument("--backends", default=None,
                   help="mirage.backends.v1 file, the models (ops/backends.ours.json; default: backends.json next to "
                        "this file, else DeepSeek on Mirage only)")
    p.add_argument("--no-switch", action="store_true",
                   help="show the models but refuse switches (the dashboard is read-only)")
    p.add_argument("--switch-min-free-gib", type=float, default=64.0,
                   help="MemAvailable every host must reach after the stop, before the target starts")
    p.add_argument("--plan", metavar="TO", help="print the commands of a switch to model TO and exit (simulated)")
    p.add_argument("--check", action="store_true",
                   help="run a switch's read-only queries on every host now (containers, unit, port, memory, sudo)")
    p.add_argument("--plan-from", metavar="FROM", default=None,
                   help="with --plan: the model assumed running (default: the first other one; none = nothing)")
    p.add_argument("--listen", default=None, help="ADDR:PORT (default: the frontend address, port 18980)")
    p.add_argument("--interval", type=float, default=10.0, help="seconds between host samples and /healthz polls")
    p.add_argument("--backfill-days", type=int, default=14, help="journal history read on the first start")
    p.add_argument("--local-host", default=None, help="this machine's cluster host name (default: hostname)")
    p.add_argument("--no-journal", action="store_true")
    p.add_argument("--no-collect", action="store_true",
                   help="serve an existing database only: no probes, journal, /healthz polls or rollups (review)")
    p.add_argument("--gpu-temp-warn", type=float, default=85)
    p.add_argument("--gpu-temp-crit", type=float, default=95)
    p.add_argument("--zone-temp-warn", type=float, default=95)
    p.add_argument("--nvme-temp-warn", type=float, default=70)
    p.add_argument("--mem-margin-gib", type=float, default=0.25, help="warn when MemAvailable < floor + this")
    p.add_argument("--intake-stall-s", type=float, default=60,
                   help="alert when a request has sat unread in the frontend's socket this long")
    a = p.parse_args()
    if a.check:
        a.db, a.no_collect = ":memory:", True
        raise SystemExit(print_check(Monitor(a)))
    if a.plan:
        a.db, a.no_collect, a.local_host = ":memory:", True, a.local_host or "plan"
        mon = Monitor(a)
        if a.plan not in mon.backend_by_id:
            raise SystemExit("unknown model %r (known: %s)" % (a.plan, ", ".join(mon.backend_by_id)))
        frm = a.plan_from or next((b["id"] for b in mon.backends if b["id"] != a.plan), "none")
        raise SystemExit(print_plan(mon, frm, a.plan))
    if not a.db:
        p.error("--db is required")
    mon = Monitor(a)
    listen = a.listen or "%s:18980" % (mon.cluster["frontend"] or "127.0.0.1:0").split(":")[0]
    host, port = listen.rsplit(":", 1)
    srv = ThreadingHTTPServer((host, int(port)), make_handler(mon))
    srv.daemon_threads = True
    def on_term(*_):  # systemd stop / kill: end the ssh sessions too, so no probe outlives the collector
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)
    mon.start()
    log("serving http://%s:%s (cluster %s, %d hosts, db %s)" % (host, port, mon.cluster["name"],
                                                               len(mon.hosts), a.db))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for s in mon.hosts:
            s.shutdown()
        if mon.journal:
            mon.journal.shutdown()
            mon.journal.flush()


if __name__ == "__main__":
    main()
