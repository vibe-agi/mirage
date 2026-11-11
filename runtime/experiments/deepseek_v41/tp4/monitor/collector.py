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
    doc = json.loads(Path(path).read_text())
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
    return {"name": name, "ssh_user": doc.get("ssh_user"), "hosts": hosts, "frontend_host": machines[0]["host"],
            "frontend": doc.get("frontend", {}).get("listen"), "unit": "mirage-%s.service" % name,
            "container_prefix": "mirage-%s-r" % name, "container_re": r"^mirage-%s-r\d+$" % re.escape(name)}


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
        """Per window start: requests and prompt / cached / generated tokens by model name (SQL sums)."""
        q = ("SELECT coalesce(model, ''), count(*), sum(prompt), sum(cached), sum(generated) FROM requests "
             "WHERE ts>=? AND ts<=?" + (" AND user=1" if user_only else "") + " GROUP BY 1 ORDER BY 1")
        with self.lock:
            return [[{"model": m, "requests": n, "prompt": p or 0, "cached": c or 0, "generated": g or 0}
                     for m, n, p, c, g in self.db.execute(q, (since, t_to))] for since in since_list]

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
        argv = ["python3", "-", "--interval", str(mon.args.interval), "--peers", peers]
        if self.host == mon.cluster["frontend_host"] and mon.cluster.get("frontend"):
            argv += ["--frontend-port", mon.cluster["frontend"].rsplit(":", 1)[1]]  # intake stalls (probe.intake)
        if self.host == mon.local_host:
            argv[1] = str(HERE / "probe.py")
            super().__init__("host:" + self.host, lambda: argv)
        else:
            super().__init__("host:" + self.host, lambda: remote(mon.cluster, self.host, argv, mon.local_host),
                             (HERE / "probe.py").read_bytes())
        self.deriver = Deriver(mon.cluster["container_re"])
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


class HealthPoller(threading.Thread):
    COUNTERS = ("requests", "completed", "failed", "cancelled", "prompt_tokens", "cached_tokens",
                "prefilled_tokens", "generated_tokens")

    def __init__(self, mon):
        super().__init__(daemon=True, name="healthz")
        self.mon, self.prev, self.latest, self.last_error, self.last_ok = mon, None, None, None, 0.0
        self.url = "http://%s/healthz" % mon.cluster["frontend"]

    def run(self):
        while True:
            t0 = time.time()
            try:
                self.poll(t0)
            except Exception as e:
                self.last_error = str(e)[:200]
                self.mon.store.put(t0, {"service/health_ok": 0})
                self.mon.latest_values["service/health_ok"] = 0
            time.sleep(max(1.0, self.mon.args.interval - (time.time() - t0)))

    def poll(self, t0):
        with urllib.request.urlopen(self.url, timeout=5) as r:
            d = json.loads(r.read())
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
        self.latest = {"ts": t0, "status": d.get("status"), "backend_failure": bool(d.get("backend_failure")),
                       "model": d.get("model"), "slots": slots, "busy": bool(d.get("busy")),
                       "queue_depth": d.get("queue_depth"), "active": res.get("active"), "queued": res.get("queued"),
                       "stats": {k: st.get(k) for k in self.COUNTERS + ("forks", "desyncs", "abandoned_in_queue")},
                       "mem_available_gib": (d.get("mem_available_bytes") or 0) / GIB,
                       "spliced_turn_bytes": d.get("spliced_turn_bytes"),
                       "splice_store_budget_bytes": d.get("splice_store_budget_bytes")}
        self.last_ok, self.last_error = t0, None
        self.mon.store.put(t0, v)
        self.mon.latest_values.update(v)


# --------------------------------------------------------------------------------------------- monitor + alerts

class Monitor:
    def __init__(self, args):
        self.args = args
        self.cluster = load_cluster(args.cluster)
        self.local_host = args.local_host or socket.gethostname()
        self.store = Store(args.db, args.interval)
        self.latest_values = {}
        collect = not args.no_collect
        self.hosts = [HostSource(self, h) for h in self.cluster["hosts"]]  # not started with --no-collect
        self.journal = JournalSource(self) if collect and not args.no_journal else None
        self.health = HealthPoller(self) if collect and self.cluster.get("frontend") else None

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

    def alerts(self):
        a, now, t = [], time.time(), self.args
        lv = self.latest_values

        def add(level, where, what):
            a.append({"level": level, "where": where, "what": what})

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
            if m is not None and m < RULE_H_FLOOR_GIB:
                add("crit", h, "MemAvailable %.2f GiB < %.0f GiB floor" % (m, RULE_H_FLOOR_GIB))
            elif m is not None and m < RULE_H_FLOOR_GIB + t.mem_margin_gib:
                add("warn", h, "MemAvailable %.2f GiB (floor %.0f)" % (m, RULE_H_FLOOR_GIB))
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
                mine = [k for k in s.deriver.containers if s.deriver.rx.match(k)]
                for k in mine:
                    if s.deriver.containers[k].get("state") != "running":
                        add("crit", h, "container %s %s" % (k, s.deriver.containers[k].get("state")))
                if not mine:
                    add("crit", h, "no %s* container" % self.cluster["container_prefix"])
                for u, st in (s.deriver.units or {}).items():
                    if st.get("sub") in ("auto-restart", "failed"):
                        add("warn", h, "user unit %s %s" % (u, st.get("sub")))
        if self.health:
            if self.health.last_error:
                add("crit", "service", "/healthz unreachable: %s" % self.health.last_error)
            elif self.health.latest and (self.health.latest["status"] != "ok" or self.health.latest["backend_failure"]):
                add("crit", "service", "/healthz status %s" % self.health.latest["status"])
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
        return {"now": now, "cluster": {k: self.cluster[k] for k in ("name", "frontend", "frontend_host", "unit")},
                "interval": self.args.interval, "floor_gib": RULE_H_FLOOR_GIB, "hosts": hosts,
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
                return self.send(404, {"error": "not found"})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                return self.send(500, {"error": str(e)})

    return H


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cluster", required=True, help="mirage.cluster.v1 file (ops/cluster.ours.json)")
    p.add_argument("--db", required=True, help="SQLite file; a durable path (never /tmp on the Sparks)")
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
