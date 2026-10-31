"""runtime/experiments/deepseek_v41/tp4/monitor: the cluster monitor (probe, collector, dashboard).

- the cluster file gives hosts, ring peer addresses, unit and container names (no hard-coded hosts);
- a frontend request line keeps numbers and enums only: no request id, no connection hash, no text;
- counters become rates (RDMA data counters are 4-byte words) and a counter reset yields no value;
- storage snaps samples to the sampling grid, rolls up to 1-minute and 15-minute tiers, prunes by retention;
- remote commands are quoted for the remote shell (journal cursors contain ';');
- probe.py runs where sources are missing (no GPU, no RDMA here) and still emits one JSON line;
- the HTTP endpoints serve the page, the bundled chart library and the JSON APIs.
No host is contacted.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
MON = ROOT / "runtime/experiments/deepseek_v41/tp4/monitor"
OURS = ROOT / "runtime/experiments/deepseek_v41/tp4/ops/cluster.ours.json"

spec = importlib.util.spec_from_file_location("mirage_monitor_collector", MON / "collector.py")
col = importlib.util.module_from_spec(spec)
spec.loader.exec_module(col)

REQUEST_LINE = ("[mirage] msg_1a1889ee258000866 anthropic model=deepseek-v4.1-flash prompt=828836 cached=0 "
                "queued_ms=6 prefill_ms=315030 generated=12409 decode_tok_s=72.50 total_ms=491123 "
                "sampling=t=1/p=0.95/k=0/seed=2133900278073506592 effort=75 spliced=0 splice_missed=0 "
                "splice_first_miss=- evicted=4096 kept=0 slot=0 class=main first_token_ms=315100 decode1_ms=12 "
                "emit_ms=1 ok")


def test_cluster_file_gives_hosts_peers_unit_and_containers():
    c = col.load_cluster(str(OURS))
    assert [h["host"] for h in c["hosts"]] == ["spark-2a59", "spark-33bb", "spark-bc70", "spark-c4e4"]
    assert c["frontend_host"] == "spark-2a59" and c["frontend"] == "100.64.0.9:18971"
    assert c["unit"] == "mirage-tp4-20261022-v1.service"
    peers = {h["host"]: sorted(p["address"] for p in h["peers"]) for h in c["hosts"]}
    # each host pings the peer's address on the shared link
    assert peers["spark-2a59"] == ["10.10.12.21", "10.10.14.41"]
    assert peers["spark-bc70"] == ["10.10.23.21", "10.10.34.41"]
    import re
    rx = re.compile(c["container_re"])
    assert rx.match("mirage-tp4-20261022-v1-r0") and rx.match("mirage-tp4-20261022-v1-r3")
    assert not rx.match("mirage-tp4-20261022-v1-r0-official-before-overlay")


def test_request_line_keeps_numbers_and_enums_only():
    r = col.parse_request_line(REQUEST_LINE)
    assert r["prompt"] == 828836 and r["cached"] == 0 and r["prefill_ms"] == 315030 and r["generated"] == 12409
    assert r["first_token_ms"] == 315100 and r["slot"] == 0 and r["cls"] == "main" and r["outcome"] == "ok"
    assert r["user"] == 1
    flat = json.dumps(r)
    assert "msg_" not in flat and "seed" not in flat and "deepseek" not in flat
    greedy = col.parse_request_line(REQUEST_LINE.replace("sampling=t=1/p=0.95/k=0/seed=2133900278073506592",
                                                         "sampling=greedy"))
    assert greedy["user"] == 0
    odd = col.parse_request_line(REQUEST_LINE[:-3] + " Some Text!")
    assert odd["outcome"] == "other"
    assert col.parse_request_line("V4.1 TP4 operator_connection=abc wire_connection=def") is None
    assert col.parse_request_line("[mirage] msg_1 spliced 1 generated assistant turn(s)") is None


def test_speculation_line():
    line = ("[v41-speculation] verifies=368640 rows=1794538 kept=1344027 usable=1842315 draft_hits=286216 "
            "tokens_per_verify=3.52642 k_hist=[154,20207]")
    assert col.parse_spec_line(line) == (368640, 1344027)
    assert col.parse_spec_line("[mirage] prompt=1") is None


def sample(ts, xmit, rcv, jt, ji, gpu_t=60.0):
    return {"ts": ts, "host": "h", "uptime_s": 100, "gpu": {"temperature.gpu": gpu_t, "power.draw": 40.0},
            "temps": {"zone0": 70.0, "zone1": 80.0, "nic.enp1s0f0np0": 72.0, "nvme.composite": 55.0},
            "cpu": {"jiffies_total": jt, "jiffies_idle": ji, "load1": 1.0},
            "mem": {"MemTotal": 128 * col.GIB, "MemAvailable": 17 * col.GIB},
            "rdma": {"rocep1s0f0": {"state": "ACTIVE", "port_xmit_data": xmit, "port_rcv_data": rcv,
                                    "symbol_error": 0, "np_cnp_sent": 0}},
            "wifi": {"connected": 1, "signal_dbm": -55.0}, "peers": {"10.10.12.21": {"ok": 1, "ms": 1.5}},
            "containers": {"mirage-x-r0": {"state": "running"}, "mirage-x-r0-old": {"state": "exited"}}}


def test_deriver_rates_and_counter_reset():
    d = col.Deriver(r"^mirage-x-r\d+$")
    first = d.derive(sample(1000.0, 0, 0, 1000, 900))
    assert first["h/gpu/temp_c"] == 60.0 and first["h/temp/zone_max"] == 80.0 and first["h/mem/available_gib"] == 17
    assert "h/rdma/rocep1s0f0/tx_gbps" not in first  # no previous sample yet
    assert first["h/containers/running"] == 1
    # 10 s later: 1.25e9 words * 4 B * 8 bit / 10 s = 4 Gb/s; CPU 100 of 200 jiffies busy
    second = d.derive(sample(1010.0, 1_250_000_000, 625_000_000, 1200, 1000))
    assert second["h/rdma/rocep1s0f0/tx_gbps"] == pytest.approx(4.0)
    assert second["h/rdma/rocep1s0f0/rx_gbps"] == pytest.approx(2.0)
    assert second["h/cpu/util_pct"] == pytest.approx(50.0)
    third = d.derive(sample(1020.0, 5, 5, 1300, 1050))  # counters went backwards (reboot / driver reload)
    assert "h/rdma/rocep1s0f0/tx_gbps" not in third


def test_store_grid_rollup_query_and_retention(tmp_path):
    st = col.Store(str(tmp_path / "m.db"), grid=10)
    now = 1_800_000_000
    base = now - 3 * 3600
    for i in range(3 * 360):
        st.put(base + i * 10 + 3, {"h/gpu/temp_c": 50 + (i % 6), "h2/gpu/temp_c": 40})
    q = st.query(["*/gpu/temp_c"], base, now, points=100000)
    assert q["tier"] == "t0" and set(q["series"]) == {"h/gpu/temp_c", "h2/gpu/temp_c"}
    assert all(t % 10 == 0 for t in q["series"]["h/gpu/temp_c"]["t"])  # snapped to the grid, shared by hosts
    st.rollup(now)
    with st.lock:
        t1 = st.db.execute("SELECT ts, avg, mn, mx FROM t1 WHERE sid=? ORDER BY ts", (st.sids["h/gpu/temp_c"],)).fetchall()
    assert t1 and all(r[0] % 60 == 0 for r in t1)
    assert t1[1][1] == pytest.approx(52.5) and t1[1][2] == 50 and t1[1][3] == 55
    day = st.query(["h/gpu/temp_c"], now - 2 * 86400, now)
    assert day["tier"] == "t1" and len(day["series"]["h/gpu/temp_c"]["t"]) >= 170
    # retention: raw samples older than 2 days are pruned at the next hourly prune
    st.put(now - 3 * 86400, {"h/gpu/temp_c": 1})
    st.rollup(now + 60)
    with st.lock:
        assert st.db.execute("SELECT min(ts) FROM t0").fetchone()[0] < now - 2 * 86400  # not yet: pruned < 1 h ago
    st.rollup(now + 3600)
    with st.lock:
        assert st.db.execute("SELECT min(ts) FROM t0").fetchone()[0] >= now - 2 * 86400


def test_requests_roundtrip_buckets_and_summary(tmp_path):
    st = col.Store(str(tmp_path / "m.db"))
    rows = []
    for i in range(10):
        r = col.parse_request_line(REQUEST_LINE)
        r.update(ts=1000.0 + i * 30, prompt=100000.0, cached=99000.0, first_token_ms=900.0, decode_tok_s=70.0 + i,
                 generated=200.0, outcome="ok" if i else "disconnected")
        rows.append(r)
    st.put_requests(rows)
    got = st.requests(0, 2000)
    assert len(got) == 10 and st.last_request_ts() == pytest.approx(1270.0)
    s = col.request_summary(got)
    assert s["requests"] == 10 and s["failed"] == 1 and s["disconnected"] == 1 and s["hit_pct"] == pytest.approx(99.0)
    assert s["warm_ttft_p50"] == pytest.approx(0.9)
    sums = st.request_sums(1000, 1299, 60, True)
    sample, n = st.request_sample(1000, 1299, True, 1000)
    b = col.request_buckets(sums, sample, 1000, 1299, 60)
    assert n == 10 and sum(b["n"]) == 10 and b["hit_pct"][0] == pytest.approx(99.0)
    assert sum(b["failed"]) == 1 and sum(b["errors"]) == 0  # a client disconnect is not a server error
    assert b["decode_p50"][0] == pytest.approx(70.0)  # bucket 960-1019 holds only the request at ts 1000
    assert col.thin(list(range(100)), 10)[-1] == 99 and len(col.thin(list(range(100)), 10)) == 10


def test_a_year_of_requests_stays_bounded(tmp_path):
    """~450k requests (a year at the observed ~1,250/day): sums stay exact, the percentile sample stays bounded."""
    st = col.Store(str(tmp_path / "m.db"))
    n = 450_000
    with st.lock:
        st.db.execute("BEGIN")
        st.db.executemany("INSERT INTO requests(ts, prompt, cached, generated, decode_tok_s, first_token_ms, "
                          "prefill_ms, queued_ms, total_ms, outcome, user, cls) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                          ((1e9 + i * 70.0, 1000.0, 990.0, 100.0, 70.0, 900.0, 10.0, 0.0, 2000.0,
                            "ok", 1, "main") for i in range(n)))
        st.db.execute("COMMIT")
    t0 = time.time()
    sums = st.request_sums(0, 2e9, 86400 * 3, True)
    sample, total = st.request_sample(0, 2e9, True, col.PERCENTILE_SAMPLE)
    b = col.request_buckets(sums, sample, 1e9, 1e9 + n * 70.0, 86400 * 3)
    assert time.time() - t0 < 10
    assert total == n and sum(b["n"]) == n and sum(b["gen_tokens"]) == n * 100
    assert len(sample) <= col.PERCENTILE_SAMPLE + 1


def test_rollup_and_prune_search_the_series_key(tmp_path):
    st = col.Store(str(tmp_path / "m.db"))
    st.put(time.time(), {"h/x": 1.0})
    with st.lock:
        for sql in ("SELECT ts/60*60, avg(v) FROM t0 WHERE sid=? AND ts>=? AND ts<? GROUP BY ts/60",
                    "DELETE FROM t1 WHERE sid=? AND ts<?", "SELECT ts, v FROM t0 WHERE sid=? AND ts>=? AND ts<=?"):
            plan = " ".join(r[-1] for r in st.db.execute("EXPLAIN QUERY PLAN " + sql, (1,) * sql.count("?")))
            assert "SEARCH" in plan and "SCAN" not in plan, (sql, plan)


def test_remote_commands_are_quoted_for_the_remote_shell():
    c = {"ssh_user": "null"}
    argv = ["journalctl", "--after-cursor", "s=abc;i=1;b=def"]
    assert col.remote(c, "spark-2a59", argv, "spark-2a59") == argv  # local: run directly
    r = col.remote(c, "spark-2a59", argv, "elsewhere")
    assert r[-2] == "null@spark-2a59" and r[-1] == "journalctl --after-cursor 's=abc;i=1;b=def'"
    assert "BatchMode=yes" in r


def test_probe_runs_without_gpu_or_rdma():
    out = subprocess.run([sys.executable, str(MON / "probe.py"), "--docker-every", "0"], capture_output=True,
                         text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    s = json.loads(out.stdout.strip().splitlines()[-1])
    for k in ("ts", "host", "cpu", "mem", "temps", "rdma", "net", "disk", "peers"):
        assert k in s
    assert s["mem"]["MemAvailable"] > 0 and "/" in s["disk"]


@pytest.fixture
def server(tmp_path):
    args = SimpleNamespace(cluster=str(OURS), db=str(tmp_path / "m.db"), interval=10.0, backfill_days=1,
                           local_host="nowhere", no_journal=True, gpu_temp_warn=85, gpu_temp_crit=95,
                           zone_temp_warn=95, nvme_temp_warn=70, mem_margin_gib=0.25)
    mon = col.Monitor(args)  # sources are not started: no host is contacted
    mon.store.put(time.time(), {"spark-2a59/gpu/temp_c": 61.0})
    srv = ThreadingHTTPServer(("127.0.0.1", 0), col.make_handler(mon))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield "http://127.0.0.1:%d" % srv.server_port
    srv.shutdown()


def get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def test_http_endpoints(server):
    code, ctype, body = get(server + "/")
    assert code == 200 and ctype.startswith("text/html") and b"static/uPlot.iife.min.js" in body
    assert b"cdn." not in body  # the page works without internet access
    code, ctype, body = get(server + "/static/uPlot.iife.min.js")
    assert code == 200 and ctype == "application/javascript" and b"uPlot" in body[:200]
    now = int(time.time())
    code, _, body = get(server + "/api/series?names=*/gpu/temp_c&from=%d&to=%d" % (now - 600, now + 60))
    assert json.loads(body)["series"]["spark-2a59/gpu/temp_c"]["v"] == [61.0]
    latest = json.loads(get(server + "/api/latest")[2])
    assert [h["host"] for h in latest["hosts"]] == ["spark-2a59", "spark-33bb", "spark-bc70", "spark-c4e4"]
    assert any("no samples" in a["what"] for a in latest["alerts"])  # sources were never started
    assert json.loads(get(server + "/api/requests?from=0&to=%d" % now)[2])["requests"] == 0
    with pytest.raises(urllib.error.HTTPError):
        get(server + "/static/../collector.py")


def test_install_script_parses():
    assert subprocess.run(["bash", "-n", str(MON / "install.sh")]).returncode == 0
