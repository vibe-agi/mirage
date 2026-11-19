"""runtime/experiments/deepseek_v41/tp4/monitor: the cluster monitor (probe, collector, dashboard).

- the cluster file gives hosts, ring peer addresses, unit and container names (no hard-coded hosts);
- a frontend request line keeps numbers and enums only: no request id, no connection hash, no text;
- counters become rates (RDMA data counters are 4-byte words) and a counter reset yields no value;
- storage snaps samples to the sampling grid, rolls up to 1-minute and 15-minute tiers, prunes by retention;
- remote commands are quoted for the remote shell (journal cursors contain ';');
- probe.py runs where sources are missing (no GPU, no RDMA here) and still emits one JSON line;
- the HTTP endpoints serve the page, the bundled chart library and the JSON APIs;
- models (ops/backends.ours.json): DeepSeek on Mirage and RED-SNOW's FP8 / NVFP4 container stacks (the SGLang server
  is no longer one; its kind name still loads), which one is active, its memory floor and health check (the GLM
  front's /metrics counters become rates and token counts), and records of the former SGLang entry still load;
- a switch runs the production stop/start sequence on a simulated cluster (FP8 <-> NVFP4 leaves DeepSeek alone),
  rolls back when the target never gets healthy, refuses when turned off, without the switch header, for an unknown
  model or while requests are in flight, and is never resumed after a restart;
- the dashboard says Model, names the models, and tells whether clients must change key and model name.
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
    assert "msg_" not in flat and "seed" not in flat
    assert r["model"] == "deepseek-v4.1-flash"  # the served model name is kept (token consumption by model)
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
    out = subprocess.run([sys.executable, str(MON / "probe.py"), "--docker-every", "0",
                          "--container-filter", "mirage-x-r,red-snow-fp8-rank"], capture_output=True,
                         text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    s = json.loads(out.stdout.strip().splitlines()[-1])
    for k in ("ts", "host", "cpu", "mem", "temps", "rdma", "net", "disk", "peers"):
        assert k in s
    assert s["mem"]["MemAvailable"] > 0 and "/" in s["disk"]


@pytest.fixture
def server(tmp_path):
    args = SimpleNamespace(cluster=str(OURS), db=str(tmp_path / "m.db"), interval=10.0, backfill_days=1,
                           local_host="nowhere", no_journal=True, no_collect=False, gpu_temp_warn=85,
                           gpu_temp_crit=95, zone_temp_warn=95, nvme_temp_warn=70, mem_margin_gib=0.25,
                           intake_stall_s=60)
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


# ---------------------------------------------------------------------------------------------- models + switching

BACKENDS = ROOT / "runtime/experiments/deepseek_v41/tp4/ops/backends.ours.json"
MIRAGE_UNIT = "mirage-tp4-20261022-v1.service"
FP8, NVFP4, LC = "mirage-glm", "mirage-glm-nvfp4", "mirage-glm-lc"
LC_LABEL = "RED-SNOW 5.3 Flash · 1M context"
FP8_LABEL, NVFP4_LABEL, DS_LABEL = "RED-SNOW 5.3 Flash · FP8", "RED-SNOW 5.3 Flash · NVFP4", "DeepSeek V4.1 Flash"
HOSTS = ("spark-2a59", "spark-33bb", "spark-bc70", "spark-c4e4")
# the models file as deployed before 2026-11-17 (bd612e9): the SGLang server as a choice, kind "sglang" everywhere
OLD_BACKENDS = {"schema": "mirage.backends.v1", "backends": [
    {"id": "mirage", "kind": "mirage", "label": "Mirage", "model": "DeepSeek-V4.1-Flash-1017 (TP4)"},
    {"id": "sglang", "kind": "sglang", "label": "SGLang", "model": "RED-SNOW 5.3 Flash FP8 + DFlash2 (TP4)",
     "containers": "red-snow-fp8-rank{rank}", "typical_start_s": 480, "start_timeout_s": 900},
    {"id": "mirage-glm", "kind": "sglang", "label": "Mirage GLM", "containers": "glm-srv-r{rank}",
     "typical_start_s": 40, "start_timeout_s": 600},
    {"id": "mirage-glm-nvfp4", "kind": "sglang", "label": "Mirage GLM NVFP4", "containers": "glm4-srv-r{rank}",
     "typical_start_s": 45, "start_timeout_s": 600}]}


def monitor(tmp_path, backends=str(BACKENDS), no_switch=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(cluster=str(OURS), db=str(tmp_path / "m.db"), interval=10.0, backfill_days=1,
                           local_host="nowhere", no_journal=True, no_collect=False, gpu_temp_warn=85,
                           gpu_temp_crit=95, zone_temp_warn=95, nvme_temp_warn=70, mem_margin_gib=0.25,
                           intake_stall_s=60, backends=backends, no_switch=no_switch,
                           switch_min_free_gib=64.0)
    return col.Monitor(args)  # sources are not started: no host is contacted


def show(mon, running=(), stopped=()):
    """Put docker ps / user unit samples on every host: `running` models' processes run, except `stopped` names."""
    for s in mon.hosts:
        s.deriver.containers, s.deriver.units = {}, {}
        s.last_line = time.time()
    by = {s.host: s for s in mon.hosts}
    for b in mon.backends:
        for h, n in zip(b["hosts"], b["containers"]):
            up = b["id"] in running and n not in stopped
            by[h].deriver.containers[n] = {"state": "running" if up else "exited", "status": ""}
        if b["unit"] and b["id"] in running:
            by[mon.cluster["frontend_host"]].deriver.units[b["unit"]] = {"active": "active", "sub": "running"}


def fake_switcher(mon, **kw):
    fake = col.FakeCluster(mon, **kw)
    sw = col.Switcher(mon, run=fake.run, http=fake.http, sleep=fake.sleep,
                      clock=fake.clock)
    mon.switcher = sw
    return fake, sw


def actions(fake):
    """The commands that change something, as `host: command` (queries dropped)."""
    return ["%s: %s" % (h, " ".join(a)) for h, a in fake.cmds
            if not (a[0] in ("ss", "grep") or a[:2] == ["docker", "inspect"] or a[:3] == ["systemctl", "--user", "show"])]


def test_backends_file_names_the_models(tmp_path):
    import re
    mon = monitor(tmp_path)
    assert [b["id"] for b in mon.backends] == ["mirage", FP8, NVFP4, LC]  # the SGLang server is no longer a choice
    m, f, n = (mon.backend_by_id[i] for i in ("mirage", FP8, NVFP4))
    assert m["containers"] == ["mirage-tp4-20261022-v1-r%d" % r for r in range(4)] and m["unit"] == MIRAGE_UNIT
    assert f["containers"] == ["glm-srv-r%d" % r for r in range(4)] and f["unit"] is None
    assert n["containers"] == ["glm4-srv-r%d" % r for r in range(4)] and n["unit"] is None
    assert m["kind"] == "mirage" and f["kind"] == n["kind"] == "containers"
    assert m["mem_floor_gib"] == 16 and f["mem_floor_gib"] == 4 and f["health"] == "status" and m["health"] == "json"
    assert f["metrics_path"] == n["metrics_path"] == "/metrics" and f["start_timeout_s"] == n["start_timeout_s"] == 600
    # labels name the model; RED-SNOW's two entries are one model in two precisions behind one API model id
    assert (m["label"], f["label"], n["label"]) == (DS_LABEL, FP8_LABEL, NVFP4_LABEL)
    assert m["served_model"] == "deepseek-v4.1-flash" and f["served_model"] == n["served_model"] == "red-snow-5.3-flash-fp8"
    # the 1M-context stack (roadmap #5): the same model id and key, its own containers, one sequence at a time
    lc = mon.backend_by_id[LC]
    assert lc["kind"] == "containers" and lc["label"] == LC_LABEL and lc["served_model"] == "red-snow-5.3-flash-fp8"
    assert lc["containers"] == ["glm-lc-r%d" % r for r in range(4)] and lc["unit"] is None and lc["start_timeout_s"] == 600
    text = BACKENDS.read_text().lower()
    assert "not in use" not in text and "declined" not in text and "red-snow-fp8-rank" not in text
    rx = re.compile(mon.container_re)
    assert rx.match("glm-srv-r0") and rx.match("glm4-srv-r3") and rx.match("mirage-tp4-20261022-v1-r3")
    # the former SGLang server's containers, and older containers sharing a prefix, are no model's rank containers
    assert not rx.match("red-snow-fp8-rank0") and not rx.match("mirage-tp4-20261022-v1-r0-official-before-overlay")
    probe_cmd = mon.hosts[1].cmd_fn()[-1]  # the probe asks docker for the models' containers only
    assert rx.match("glm-lc-r2") and not rx.match("glm-cc-r0")  # the 1M stack's ranks; a test stack's are no model's
    assert "--container-filter mirage-tp4-20261022-v1-r,glm-srv-r,glm4-srv-r,glm-lc-r" in probe_cmd and "red-snow" not in probe_cmd
    assert [b["id"] for b in monitor(tmp_path / "only", backends=None).backends] == ["mirage"]


def test_the_former_sglang_kind_still_loads(tmp_path):
    old = tmp_path / "old.json"
    old.write_text(json.dumps(OLD_BACKENDS))
    mon = monitor(tmp_path / "m", backends=str(old))  # the bd612e9 file loads as is
    assert [b["id"] for b in mon.backends] == ["mirage", "sglang", FP8, NVFP4]
    s = mon.backend_by_id["sglang"]
    assert s["kind"] == "containers" and s["health"] == "status" and s["metrics_path"] == "/metrics"
    assert s["mem_floor_gib"] == 4 and s["containers"] == ["red-snow-fp8-rank%d" % r for r in range(4)]
    assert mon.latest()["backend"]["backends"][1]["kind"] == "containers"
    show(mon, running=[FP8])
    hp = col.HealthPoller(mon, http=lambda url, timeout: (200, b"") if url.endswith("/healthz") else
                          (200, metrics(glm=True).encode()))
    hp.poll_once(1000.0)  # the containers path: readiness + /metrics
    assert hp.latest["backend"] == FP8 and hp.latest["status"] == "ok" and hp.latest["model"] == "red-snow-5.3-flash-fp8"
    f = tmp_path / "bad.json"
    f.write_text(json.dumps({"schema": "mirage.backends.v1", "backends": [{"id": "x", "kind": "vllm"}]}))
    with pytest.raises(SystemExit, match="mirage, containers, sglang"):
        col.load_backends(str(f), col.load_cluster(str(OURS)))


def test_backends_file_is_validated(tmp_path):
    cluster = col.load_cluster(str(OURS))
    for bad in ([{"id": "x", "kind": "vllm"}], [{"id": "Bad Id", "kind": "mirage"}],
                [{"id": "s", "kind": "containers", "containers": "no-rank-placeholder"}],
                [{"id": "s", "kind": "sglang", "containers": "no-rank-placeholder"}],
                [{"id": "s", "kind": "containers", "containers": "bad name {rank}"}],
                [{"id": "m", "kind": "mirage"}, {"id": "m", "kind": "mirage"}], []):
        f = tmp_path / "b.json"
        f.write_text(json.dumps({"schema": "mirage.backends.v1", "backends": bad}))
        with pytest.raises(SystemExit):
            col.load_backends(str(f), cluster)
    f.write_text(json.dumps({"schema": "other", "backends": []}))
    with pytest.raises(SystemExit):
        col.load_backends(str(f), cluster)


def metrics(requests=(13, 16), prompt=(261258, 922922), generated=(410, 554), cached=190976, running=1, queued=0,
            ttft=((62.2, 13), (480.0, 16)), glm=False):
    """/metrics text in the SGLang server's shape (labels as observed on 2026-11-16); glm: only the series the native
    GLM front (glm_front.py) exports, without the KV cache and speculation gauges."""
    m = 'model_name="red-snow-5.3-flash-fp8"'
    lines = ["# HELP sglang:num_requests_total Number of requests processed.", "# TYPE sglang:num_requests_total counter"]
    for i, streaming in enumerate(("false", "true")):
        e = 'engine_type="unified",is_streaming="%s",%s' % (streaming, m)
        lines += ["sglang:num_requests_total{%s} %s" % (e, float(requests[i])),
                  "sglang:prompt_tokens_total{%s} %s" % (e, float(prompt[i])),
                  "sglang:generation_tokens_total{%s} %s" % (e, float(generated[i])),
                  "sglang:time_to_first_token_seconds_sum{%s} %s" % (e, ttft[i][0]),
                  "sglang:time_to_first_token_seconds_count{%s} %s" % (e, float(ttft[i][1]))]
    g = 'engine_type="unified",%s,moe_ep_rank="0",pid="105",pp_rank="0",tp_rank="0"' % m
    lines += ['sglang:cached_tokens_total{cache_source="device",engine_type="unified",%s} %s' % (m, float(cached)),
              "sglang:num_running_reqs{%s} %s" % (g, float(running)), "sglang:num_queue_reqs{%s} %s" % (g, float(queued))]
    if not glm:
        lines += ["sglang:token_usage{%s} 0.25" % g, "sglang:spec_accept_length{%s} 3.275" % g,
                  "sglang:fwd_occupancy{%s} NaN" % g, 'sglang:http_requests_total{endpoint="/healthz",method="GET"} 458.0']
    return "\n".join(lines) + "\n"


def test_prometheus_text_and_sglang_snapshot():
    m = col.parse_prometheus(metrics() + 'odd_metric{label="a \\"quoted\\", value",b="2"} 7\nnot a metric line\n')
    assert m["odd_metric"] == [({"label": 'a "quoted", value', "b": "2"}, 7.0)]
    snap = col.sglang_snapshot(m)
    x = snap["models"]["red-snow-5.3-flash-fp8"]
    assert x == {"requests": 29.0, "prompt": 1184180.0, "cached": 190976.0, "generated": 964.0}
    assert snap["running"] == 1 and snap["queued"] == 0 and snap["token_usage"] == 0.25
    assert snap["ttft_sum"] == pytest.approx(542.2) and snap["ttft_count"] == 29
    assert col.counter_increase(10, 4) == 6 and col.counter_increase(3, 10) == 3  # a restart counts from zero
    glm = col.sglang_snapshot(col.parse_prometheus(metrics(glm=True)))  # the GLM front: no KV / speculation gauges
    assert glm["models"] == snap["models"] and glm["token_usage"] is None and glm["spec_accept_length"] is None


def test_health_poller_reads_the_glm_front_counters(tmp_path):
    mon = monitor(tmp_path)
    show(mon, running=[FP8])
    page = {"healthz": 200, "metrics": metrics(glm=True)}
    http = lambda url, timeout: ((page["healthz"], b"") if url.endswith("/healthz") else (200, page["metrics"].encode()))
    hp = col.HealthPoller(mon, http=http)
    mon.health = hp
    hp.poll_once(1000.0)  # first reading: a baseline only
    assert hp.latest["backend"] == FP8 and hp.latest["status"] == "ok"
    assert hp.latest["model"] == "red-snow-5.3-flash-fp8" and mon.latest_values["service/active"] == 1
    assert hp.latest["kv_usage_pct"] is None and hp.latest["spec_accept_length"] is None
    assert mon.store.counter_totals(0, 2e9, FP8)["requests"] == 0
    page["metrics"] = metrics(requests=(14, 17), prompt=(263258, 925922), generated=(510, 754), cached=194976,
                              ttft=((64.2, 14), (481.0, 17)), glm=True)
    hp.poll_once(1010.0)
    assert mon.store.counter_totals(0, 2e9, FP8) == {"requests": 2, "prompt": 5000, "cached": 4000, "generated": 300}
    lv = mon.latest_values
    assert lv["service/gen_tok_s"] == pytest.approx(30) and lv["service/prefill_tok_s"] == pytest.approx(100)
    assert lv["service/hit_pct"] == pytest.approx(80) and lv["service/requests_per_min"] == pytest.approx(12)
    assert lv["service/ttft_mean_s"] == pytest.approx(1.5) and "service/kv_usage_pct" not in lv
    page["metrics"] = metrics(requests=(1, 0), prompt=(100, 0), generated=(5, 0), cached=0, ttft=((0.5, 1), (0, 0)),
                              glm=True)
    hp.poll_once(1020.0)  # the front restarted (a switch): its counters start again from zero
    assert mon.store.counter_totals(0, 2e9, FP8) == {"requests": 3, "prompt": 5100, "cached": 4000, "generated": 305}
    hp2 = col.HealthPoller(mon, http=http)  # a monitor restart continues from the stored reading
    page["metrics"] = metrics(requests=(2, 0), prompt=(300, 0), generated=(9, 0), cached=0, ttft=((1.0, 2), (0, 0)),
                              glm=True)
    hp2.poll_once(1030.0)
    assert mon.store.counter_totals(0, 2e9, FP8)["requests"] == 4
    tokens = mon.store.token_totals([0], 2e9, True)[0]
    assert tokens == [{"model": "red-snow-5.3-flash-fp8", "requests": 4, "prompt": 5300, "cached": 4000,
                       "generated": 309}]
    show(mon, running=[NVFP4])  # the other precision: its own counter baseline, the same model id
    hp2.poll_once(1040.0)
    assert hp2.latest["backend"] == NVFP4 and mon.store.counter_totals(0, 2e9, NVFP4)["requests"] == 0
    page["healthz"] = 503  # loading: readiness 503
    hp2.poll_once(1050.0)
    assert hp2.latest["status"] == "starting" and mon.latest_values["service/health_ok"] == 0


def test_active_model_floor_and_alerts(tmp_path):
    mon = monitor(tmp_path)
    assert mon.backend_status()["known"] is False and mon.health_backend() is None
    show(mon, running=[FP8])
    st = mon.backend_status()
    assert st["active"] == FP8 and st["backends"][FP8]["full"] and not st["backends"]["mirage"]["up"]
    for s in mon.hosts:
        mon.latest_values[s.host + "/mem/available_gib"] = 8.5  # fine for RED-SNOW (floor 4 GiB)
    assert mon.floor_gib() == 4.0 and not [a for a in mon.alerts() if "MemAvailable" in a["what"]]
    show(mon, running=["mirage"])
    assert mon.backend_status()["active"] == "mirage" and mon.floor_gib() == 16.0
    assert len([a for a in mon.alerts() if DS_LABEL + " floor 16" in a["what"] and a["level"] == "crit"]) == 4
    show(mon, running=["mirage", FP8])
    assert mon.backend_status()["active"] == "conflict"
    assert any("more than one model is running: mirage, mirage-glm" == a["what"] for a in mon.alerts())
    show(mon, running=[FP8, NVFP4])
    assert mon.backend_status()["active"] == "conflict"
    show(mon)
    assert mon.backend_status()["active"] == "none" and mon.health_backend() is None
    assert any(a["what"] == "no model is running (start one under Model)" for a in mon.alerts())
    show(mon, running=[NVFP4], stopped=["glm4-srv-r2"])
    st = mon.backend_status()
    assert st["active"] == NVFP4 and not st["backends"][NVFP4]["full"]
    assert {"level": "crit", "where": "spark-bc70", "what": NVFP4_LABEL + " container glm4-srv-r2 exited"} in mon.alerts()
    info = mon.latest()["backend"]
    assert [b["id"] for b in info["backends"]] == ["mirage", FP8, NVFP4, LC] and info["control"] is True
    assert [b["served_model"] for b in info["backends"]] == ["deepseek-v4.1-flash"] + ["red-snow-5.3-flash-fp8"] * 3
    assert not any("sglang" in a["what"].lower() or "backend" in a["what"].lower() for a in mon.alerts())


def test_switch_redsnow_to_deepseek_runs_the_production_start(tmp_path):
    mon = monitor(tmp_path)
    fake, sw = fake_switcher(mon, running=[FP8], ready_after_s=300)
    st = sw.run_now(FP8, "mirage")
    assert st["outcome"] == "ok", st["log"]
    acts = actions(fake)
    stops = [i for i, a in enumerate(acts) if "docker stop -t 60 glm-srv-r" in a]
    drops = [i for i, a in enumerate(acts) if "drop_caches" in a]
    assert len(stops) == 4 and len(drops) == 4 and max(stops) < min(drops)
    # OPERATIONS.md Persistence / redeploy.sh start_group: followers r3, r2, r1, then the rank-0 + frontend unit
    assert acts[max(drops) + 1:] == [
        "spark-c4e4: docker update --restart=unless-stopped mirage-tp4-20261022-v1-r3",
        "spark-c4e4: docker start mirage-tp4-20261022-v1-r3",
        "spark-bc70: docker update --restart=unless-stopped mirage-tp4-20261022-v1-r2",
        "spark-bc70: docker start mirage-tp4-20261022-v1-r2",
        "spark-33bb: docker update --restart=unless-stopped mirage-tp4-20261022-v1-r1",
        "spark-33bb: docker start mirage-tp4-20261022-v1-r1",
        "spark-2a59: systemctl --user reset-failed " + MIRAGE_UNIT,
        "spark-2a59: systemctl --user start " + MIRAGE_UNIT]
    assert ["spark-2a59", ["ss", "-Htln", "( sport = :18971 )"]] in [list(x) for x in fake.cmds]  # port checked free
    assert not any("red-snow-fp8" in " ".join(a) for _, a in fake.cmds)  # the former SGLang containers: never touched
    ev = mon.store.backend_events()[0]
    assert ev["from"] == FP8 and ev["to"] == "mirage" and ev["outcome"] == "ok" and ev["seconds"] >= 300
    assert mon.store.last_start_seconds()["mirage"] >= 300
    assert any(m == "every model stopped; port 18971 on spark-2a59 is free" for _, m in st["log"])


def test_switch_deepseek_to_redsnow_stops_the_unit_first(tmp_path):
    mon = monitor(tmp_path)
    fake, sw = fake_switcher(mon, running=["mirage"])
    assert sw.run_now("mirage", NVFP4)["outcome"] == "ok"
    acts = actions(fake)
    assert acts[0] == "spark-2a59: systemctl --user stop " + MIRAGE_UNIT
    assert sorted(acts[1:4]) == ["spark-33bb: docker stop -t 30 mirage-tp4-20261022-v1-r1",
                                 "spark-bc70: docker stop -t 30 mirage-tp4-20261022-v1-r2",
                                 "spark-c4e4: docker stop -t 30 mirage-tp4-20261022-v1-r3"]
    assert sorted(a for a in acts if "docker start" in a) == ["%s: docker start glm4-srv-r%d" % (h, r)
                                                              for r, h in enumerate(HOSTS)]
    assert not any("mirage" in a and "start" in a for a in acts) and not any("glm-srv" in a for a in acts)


def test_switch_between_the_precisions_leaves_deepseek_alone(tmp_path):
    """FP8 <-> NVFP4, the switch the user picks per task: stop one RED-SNOW stack, start the other; DeepSeek's unit and
    containers are only queried."""
    mon = monitor(tmp_path)
    fake, sw = fake_switcher(mon, running=[FP8])
    st = sw.run_now(FP8, NVFP4)
    assert st["outcome"] == "ok", st["log"]
    acts = actions(fake)
    assert sorted(a for a in acts if "docker stop" in a) == ["%s: docker stop -t 60 glm-srv-r%d" % (h, r)
                                                             for r, h in enumerate(HOSTS)]
    assert sorted(a for a in acts if "docker start" in a) == ["%s: docker start glm4-srv-r%d" % (h, r)
                                                              for r, h in enumerate(HOSTS)]
    assert max(i for i, a in enumerate(acts) if "docker stop" in a) < min(i for i, a in enumerate(acts) if "docker start" in a)
    assert not any(MIRAGE_UNIT in a or "mirage-tp4" in a for a in acts)
    assert all(fake.c[(h, "glm-srv-r%d" % r)] == "exited" and fake.c[(h, "glm4-srv-r%d" % r)] == "running"
               for r, h in enumerate(HOSTS))
    fake2, sw2 = fake_switcher(mon, running=[NVFP4])
    assert sw2.run_now(NVFP4, FP8)["outcome"] == "ok"
    assert sorted(a for a in actions(fake2) if "docker start" in a) == ["%s: docker start glm-srv-r%d" % (h, r)
                                                                        for r, h in enumerate(HOSTS)]
    assert not any(MIRAGE_UNIT in a or "mirage-tp4" in a for a in actions(fake2))


def test_failed_start_rolls_back_to_the_previous_model(tmp_path):
    mon = monitor(tmp_path)
    mon.backend_by_id[NVFP4]["start_timeout_s"] = 120
    fake, sw = fake_switcher(mon, running=["mirage"], never_ready=[NVFP4])
    st = sw.run_now("mirage", NVFP4)
    assert st["outcome"] == "failed; rolled back to mirage"
    assert any("not healthy within 2 min 00 s" in m for _, m in st["log"])
    assert fake.units[MIRAGE_UNIT] == "active"
    assert all(fake.c[(h, "glm4-srv-r%d" % r)] == "exited" for r, h in enumerate(HOSTS))
    assert all(fake.c[(h, n)] == "running" for h, n in zip(mon.backend_by_id["mirage"]["hosts"],
                                                          mon.backend_by_id["mirage"]["containers"]))
    fake, sw = fake_switcher(mon, running=[FP8], never_ready=[NVFP4])  # FP8 -> NVFP4 that never answers: FP8 again
    st = sw.run_now(FP8, NVFP4)
    assert st["outcome"] == "failed; rolled back to mirage-glm"
    assert all(fake.c[(h, "glm-srv-r%d" % r)] == "running" and fake.c[(h, "glm4-srv-r%d" % r)] == "exited"
               for r, h in enumerate(HOSTS))
    assert not any(MIRAGE_UNIT in a or "mirage-tp4" in a for a in actions(fake))


def test_missing_container_refuses_before_stopping_anything(tmp_path):
    mon = monitor(tmp_path)
    fake, sw = fake_switcher(mon, running=["mirage"])
    del fake.c[("spark-c4e4", "glm4-srv-r3")]  # e.g. while glm_service.sh create nvfp4 recreates them
    st = sw.run_now("mirage", NVFP4)
    assert st["outcome"] == "failed" and actions(fake) == []
    assert any("glm4-srv-r3 on spark-c4e4" in m for _, m in st["log"])


def test_unreleased_memory_stops_the_switch_and_rolls_back(tmp_path):
    mon = monitor(tmp_path)
    fake, sw = fake_switcher(mon, running=[FP8], mem_gib=20.0)  # something still holds the memory
    st = sw.run_now(FP8, "mirage")
    assert st["outcome"].startswith("failed") and any("memory not released" in m for _, m in st["log"])
    assert not any("systemctl --user start" in a for a in actions(fake))  # DeepSeek was never started


def test_switch_requests_are_guarded(tmp_path):
    off = monitor(tmp_path / "off", no_switch=True)
    show(off, running=["mirage"])
    code, r = off.switcher.request(FP8)
    assert code == 403 and "turned off" in r["error"] and off.backend_info()["control"] is False
    mon = monitor(tmp_path / "on")  # local use: switching is on without any secret
    assert mon.backend_info()["control"] is True
    code, r = mon.switcher.request("sglang")  # the former SGLang choice: unknown, before any other check
    assert code == 400 and r["error"] == "unknown model 'sglang' (known: mirage, mirage-glm, mirage-glm-nvfp4, mirage-glm-lc)"
    assert mon.switcher.request("vllm")[0] == 400
    assert mon.switcher.request(NVFP4)[0] == 409  # no docker samples yet: state unknown
    show(mon, running=["mirage"])
    fake, sw = fake_switcher(mon, running=["mirage"])
    mon.health.latest = {"backend": "mirage", "status": "ok", "active": 1, "queued": 2}
    code, r = sw.request(NVFP4)
    assert code == 409 and r["busy"] == 3 and not fake.cmds
    code, r = sw.request(NVFP4, force=True, client="100.64.0.3")
    assert code == 202 and r["switch"]["to"] == NVFP4 and r["switch"]["started"] == sw.state["started"]
    sw.thread.join(30)
    assert sw.state["outcome"] == "ok" and sw.state["client"] == "100.64.0.3" and sw.state["force"]
    show(mon, running=[NVFP4])
    mon.health.latest = {"backend": NVFP4, "status": "ok", "active": 0, "queued": 0}
    code, r = sw.request(NVFP4)
    assert code == 409 and r["error"] == NVFP4_LABEL + " is already serving"
    gate = threading.Event()
    sw.thread = threading.Thread(target=gate.wait, daemon=True)
    sw.thread.start()
    assert sw.request(FP8)[0] == 409  # one switch at a time
    gate.set()


def test_interrupted_switch_is_never_resumed(tmp_path):
    mon = monitor(tmp_path)
    mon.store.meta("switch_state", json.dumps({"id": 1, "from": "mirage", "to": FP8, "step": "start",
                                               "started": 100.0, "finished": None, "outcome": None, "log": []}))
    fake = col.FakeCluster(mon, running=[])
    sw = col.Switcher(mon, run=fake.run, http=fake.http, sleep=fake.sleep, clock=fake.clock)
    assert sw.state["outcome"] == "interrupted" and fake.cmds == [] and not sw.running()
    assert mon.store.backend_events()[0]["outcome"] == "interrupted"
    assert json.loads(mon.store.meta("switch_state"))["outcome"] == "interrupted"


def test_state_saved_with_the_former_sglang_choice_still_loads(tmp_path):
    """The hub's database keeps records of the SGLang entry (a switch state, switch history, its counter baseline,
    token counts); with the entry gone they load, show as history and count in the token tables."""
    old = tmp_path / "old.json"
    old.write_text(json.dumps(OLD_BACKENDS))
    before = monitor(tmp_path, backends=str(old))
    st = before.store
    st.meta("switch_state", json.dumps({"id": 5, "from": "sglang", "to": "mirage", "step": "wait", "started": 500.0,
                                        "finished": None, "outcome": None, "force": False, "client": "x", "log": []}))
    st.meta("counters:sglang", json.dumps({"ts": 400.0, "models": {"red-snow-5.3-flash-fp8": {
        "requests": 25.0, "prompt": 1.0e6, "cached": 5.0e5, "generated": 900.0}}, "ttft_sum": 9.0, "ttft_count": 25.0}))
    st.add_backend_event(300.0, "sglang", "mirage", "ok", 59.0, "Mirage is healthy after 45 s")
    st.add_backend_event(200.0, "mirage", "sglang", "failed; rolled back to mirage", 900.0, "not healthy")
    st.put_token_counts(250.0, "sglang", {"red-snow-5.3-flash-fp8": {"requests": 25.0, "prompt": 1.0e6, "cached": 5.0e5,
                                                                      "generated": 900.0}})
    st.db.close()
    mon = monitor(tmp_path)  # the monitor restarts with the new models file on the same database
    assert mon.switcher.state["outcome"] == "interrupted" and mon.switcher.state["from"] == "sglang"
    assert not mon.switcher.running()
    info = mon.backend_info()
    assert [b["id"] for b in info["backends"]] == ["mirage", FP8, NVFP4, LC]
    assert [(e["from"], e["to"]) for e in info["history"]][:3] == [("sglang", "mirage"), ("sglang", "mirage"),
                                                                   ("mirage", "sglang")]
    assert mon.store.last_start_seconds() == {"mirage": 59.0}
    assert mon.store.token_totals([0], 2e9, True)[0][0]["requests"] == 25  # the old counts stay in the token tables
    show(mon, running=[FP8])
    assert mon.backend_status()["active"] == FP8 and mon.health_backend()["id"] == FP8
    assert mon.latest()["backend"]["switch"]["from"] == "sglang"  # shown as the last switch, by id
    hp = col.HealthPoller(mon, http=lambda url, timeout: (200, b"") if url.endswith("/healthz") else
                          (200, metrics(glm=True).encode()))
    hp.poll_once(1000.0)
    assert hp.latest["backend"] == FP8 and "counters:mirage-glm" in [k for k, in mon.store.db.execute("SELECT k FROM meta")]


def test_backend_http_endpoints(tmp_path):
    mon = monitor(tmp_path)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), col.make_handler(mon))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = "http://127.0.0.1:%d" % srv.server_port
    try:
        info = json.loads(get(base + "/api/backend")[2])
        assert [b["id"] for b in info["backends"]] == ["mirage", FP8, NVFP4, LC] and info["control"] is True
        assert [b["label"] for b in info["backends"]] == [DS_LABEL, FP8_LABEL, NVFP4_LABEL, LC_LABEL]
        assert info["switching"] is False and set(info) == {"backends", "status", "switching", "switch", "control",
                                                            "history"}
        assert json.loads(get(base + "/api/latest")[2])["backend"]["status"]["known"] is False

        def post(path, body, headers):
            req = urllib.request.Request(base + path, data=body, method="POST", headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read() or b"{}")
        js = {"Content-Type": "application/json"}
        assert post("/api/backend/switch", b'{"to":"mirage-glm"}', {"Content-Type": "text/plain"})[0] == 415
        code, r = post("/api/backend/switch", b'{"to":"mirage-glm"}', js)  # without the switch header
        assert code == 403 and "X-Monitor-Switch" in r["error"]
        sh = dict(js, **{"X-Monitor-Switch": "1"})
        assert post("/api/backend/switch", b"[1]", sh)[0] == 400
        assert post("/api/backend/switch", b'{"to":"vllm"}', sh)[0] == 400
        code, r = post("/api/backend/switch", b'{"to":"sglang"}', sh)  # the former choice: rejected cleanly
        assert code == 400 and "unknown model 'sglang'" in r["error"]
        code, r = post("/api/backend/switch", b'{"to":"mirage-glm-nvfp4"}', sh)
        assert code == 409 and "not known yet" in r["error"]
        assert post("/api/other", b"{}", js)[0] == 404
        req = urllib.request.Request(base + "/api/backend/switch", method="OPTIONS")  # no CORS preflight answer
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(req, timeout=10)
    finally:
        srv.shutdown()


def test_plan_prints_the_commands_without_contacting_hosts():
    run = lambda *a: subprocess.run([sys.executable, str(MON / "collector.py"), "--cluster", str(OURS), "--backends",
                                     str(BACKENDS), "--plan", *a], capture_output=True, text=True, timeout=60)
    out = run("mirage")
    assert out.returncode == 0, out.stderr
    lines = out.stdout.splitlines()
    assert lines[0].startswith("# switch mirage-glm -> mirage") and lines[-1] == "# outcome in the simulation: ok"
    acts = [l for l in lines if l.startswith("  ")]
    assert acts[0].split() == ["spark-2a59", "$", "docker", "stop", "-t", "60", "glm-srv-r0"]
    assert acts[-1].split() == ["spark-2a59", "$", "systemctl", "--user", "start", MIRAGE_UNIT]
    out = run(NVFP4, "--plan-from", FP8)
    assert out.returncode == 0, out.stderr
    acts = [l.split()[2:] for l in out.stdout.splitlines() if l.startswith("  ")]
    assert [a[-1] for a in acts if a[:2] == ["docker", "stop"]] == ["glm-srv-r%d" % r for r in range(4)]
    assert sorted(a[-1] for a in acts if a[:2] == ["docker", "start"]) == ["glm4-srv-r%d" % r for r in range(4)]
    assert run("sglang").returncode != 0
    # the models' labels are not ASCII: they load under an ASCII locale too (the hub's unit sets no locale)
    ascii_env = dict(__import__("os").environ, LANG="C", LC_ALL="C", LC_CTYPE="C", PYTHONUTF8="0",
                     PYTHONCOERCECLOCALE="0")
    out = subprocess.run([sys.executable, str(MON / "collector.py"), "--cluster", str(OURS), "--backends", str(BACKENDS),
                          "--plan", NVFP4, "--plan-from", "mirage"], capture_output=True, text=True, timeout=60,
                         env=ascii_env)
    assert out.returncode == 0 and out.stdout.splitlines()[-1] == "# outcome in the simulation: ok", out.stderr[-500:]


def test_unreachable_host_never_reads_as_stopped(tmp_path):
    mon = monitor(tmp_path)
    fake, sw = fake_switcher(mon, running=[FP8], unreachable=["spark-bc70"])
    with pytest.raises(col.SwitchError, match="cannot query spark-bc70"):
        sw._states(mon.backend_by_id[FP8])  # ssh 255 is an error, not a stopped container
    st = sw.run_now(FP8, "mirage")
    assert st["outcome"] == "failed" and actions(fake) == []  # refused in preflight: nothing was stopped
    fake, sw = fake_switcher(mon, running=[FP8], flaky={"spark-bc70": 2})
    assert sw._states(mon.backend_by_id[FP8])[2] == "running"  # two failures, then the third attempt answers


def test_a_host_not_answering_while_waiting_does_not_roll_back(tmp_path):
    mon = monitor(tmp_path)
    fake = col.FakeCluster(mon, running=["mirage"], ready_after_s=300)
    seen = {"started": False, "fail": 6}

    def run(host, argv, timeout):
        if argv[:2] == ["docker", "start"]:
            seen["started"] = True
        if seen["started"] and host == "spark-bc70" and argv[:2] == ["docker", "inspect"] and seen["fail"] > 0:
            seen["fail"] -= 1
            return 255, "", "ssh: connect to host spark-bc70 port 22: Connection timed out"
        return fake.run(host, argv, timeout)
    sw = col.Switcher(mon, run=run, http=fake.http, sleep=fake.sleep, clock=fake.clock)
    st = sw.run_now("mirage", FP8)
    assert seen["fail"] == 0 and st["outcome"] == "ok", st["log"]


def test_a_switch_hands_its_verified_states_to_the_monitor(tmp_path):
    mon = monitor(tmp_path)
    show(mon, running=[FP8])
    fake, sw = fake_switcher(mon, running=[FP8])
    assert sw.run_now(FP8, "mirage")["outcome"] == "ok"
    st = mon.backend_status()  # before the next docker ps sample
    assert st["active"] == "mirage" and st["backends"]["mirage"]["full"] and not st["backends"][FP8]["up"]


PAGE_HARNESS = r"""
const fs = require("fs"), vm = require("vm");
const [, , pagePath, base, scenariosPath] = process.argv;
const code = fs.readFileSync(pagePath, "utf8").match(/<script>\n([\s\S]*)<\/script>/)[1];
class El {
  constructor(id) { this.id = id; this.innerHTML = ""; this.textContent = ""; this.style = {}; this.dataset = {};
    this.clientWidth = 600; this.value = ""; this.checked = false; this.disabled = false;
    this.classList = {toggle() {}, add() {}, remove() {}}; }
  querySelector(s) { return new El(s); } querySelectorAll() { return []; } appendChild(c) { return c; }
  addEventListener() {} closest() { return null; }
}
const els = new Map();
const document = {querySelector: s => { if (!els.has(s)) els.set(s, new El(s)); return els.get(s); },
                  createElement: () => new El("new"), documentElement: new El("html")};
function uPlot() { return {setData() {}, setScale() {}, setSize() {}, destroy() {}}; }
uPlot.join = a => a;
const errors = [];
const ctx = {document, uPlot, localStorage: {getItem: () => null, setItem() {}, removeItem() {}},
  console: {log() {}, error: (...a) => errors.push("console.error: " + a.map(x => (x && x.stack) || x).join(" "))},
  getComputedStyle: () => ({getPropertyValue: () => "#123456"}), matchMedia: () => ({addEventListener() {}}),
  window: {addEventListener() {}}, devicePixelRatio: 1, setTimeout: () => 0, clearTimeout() {},
  fetch: (u, o) => fetch(base + u, o)};
vm.createContext(ctx);
vm.runInContext(code, ctx);  // runs loop(): /api/latest, charts, recent requests, tokens from the real server
(async () => {
  await new Promise(r => setTimeoutReal(r, 1500));
  const out = {};
  for (const [name, d] of Object.entries(JSON.parse(fs.readFileSync(scenariosPath, "utf8")))) {
    try {
      ctx.renderLatest(d);
      const q = s => document.querySelector(s).innerHTML;
      out[name] = {svc: q("#svc"), cards: q("#bcards"), kpis: q("#kpis"), alerts: q("#alerts"), progress: q("#bprogress"),
                   note: document.querySelector("#bnote").textContent};
      const other = d.backend.backends.find(b => b.id !== d.backend.status.active);
      const target = d._confirm || (other && other.id);  // a scenario may name the switch to confirm
      if (d.backend.control && !d.backend.switching && target) {
        ctx.openConfirm(target);
        out[name].confirm = q("#bconfirm");
        ctx.closeConfirm();
      }
    } catch (e) { errors.push(name + ": " + e.stack); }
  }
  for (const f of ["refreshCharts", "refreshTokens", "recent"]) {
    try { await ctx[f](); } catch (e) { errors.push(f + ": " + e.stack); }
  }
  process.stdout.write(JSON.stringify({errors, out}));
})();
""".replace("setTimeoutReal", "setTimeout")


@pytest.mark.skipif(not __import__("shutil").which("node"), reason="node not installed")
def test_dashboard_renders_every_model_state(tmp_path):
    page = (MON / "index.html").read_text()
    assert "<h2>Model " in page and "sglang" not in page.lower()
    mon = monitor(tmp_path)
    mon.store.add_backend_event(time.time() - 7200, "sglang", "mirage", "ok", 59, "Mirage is healthy after 45 s")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), col.make_handler(mon))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    now = time.time()
    scenarios = {}
    for s in mon.hosts:
        mon.latest_values[s.host + "/mem/available_gib"] = 8.5

    def snap(name, running, health=None, confirm=None):
        show(mon, running=running)
        mon.health.latest = health
        scenarios[name] = json.loads(json.dumps(mon.latest(), default=float))
        if confirm:
            scenarios[name]["_confirm"] = confirm
    glm = lambda bid: {"backend": bid, "status": "ok", "backend_failure": False, "model": "red-snow-5.3-flash-fp8",
                       "slots": [], "busy": False, "queue_depth": 0, "active": 0, "queued": 0, "stats": {},
                       "mem_available_gib": 8.5, "kv_usage_pct": None, "spec_accept_length": None, "ttft_mean_s": 2.0}
    mi = {"backend": "mirage", "status": "ok", "backend_failure": False, "model": "deepseek-v4.1-flash",
          "slots": [{"capacity": 1000, "tokens": 10, "valid": True, "main": True, "agent": False}], "busy": False,
          "queue_depth": 0, "active": 0, "queued": 0, "stats": {}, "mem_available_gib": 17.0}
    mon.latest_values["service/health_ok"] = 1
    snap("fp8", [FP8], glm(FP8), confirm=NVFP4)
    snap("fp8-to-deepseek", [FP8], glm(FP8), confirm="mirage")
    snap("nvfp4", [NVFP4], glm(NVFP4), confirm=FP8)
    snap("mirage", ["mirage"], mi, confirm=NVFP4)
    snap("none", [])
    snap("conflict", ["mirage", FP8], glm(FP8))
    gate = threading.Event()
    mon.switcher.thread = threading.Thread(target=gate.wait, daemon=True)
    mon.switcher.thread.start()
    mon.switcher.state = {"id": 1, "from": FP8, "to": "mirage", "step": "wait", "started": now - 100,
                          "finished": None, "outcome": None, "client": "100.64.0.3", "log": [[now - 100, "step: wait"]]}
    snap("switching", [], glm(FP8))
    gate.set()
    mon.switcher.thread.join()
    mon.switcher.state.update(finished=now - 10, outcome="failed; rolled back to mirage-glm")
    mon.store.add_backend_event(now - 100, FP8, "mirage", "failed; rolled back to mirage-glm", 90, "not healthy")
    snap("failed", [FP8], glm(FP8))
    mon.switcher.state = {"id": 2, "from": "sglang", "to": "mirage", "step": "wait", "started": now - 600,
                          "finished": now - 590, "outcome": "interrupted", "client": "x", "log": []}
    snap("stale", ["mirage"], mi)  # a last switch from the former SGLang entry, kept in the database
    path = tmp_path / "scenarios.json"
    path.write_text(json.dumps(scenarios))
    harness = tmp_path / "harness.js"
    harness.write_text(PAGE_HARNESS)
    try:
        out = subprocess.run(["node", str(harness), str(MON / "index.html"), "http://127.0.0.1:%d" % srv.server_port,
                              str(path)], capture_output=True, text=True, timeout=60)
    finally:
        srv.shutdown()
    assert out.returncode == 0, out.stderr
    res = json.loads(out.stdout)
    assert res["errors"] == []
    o = res["out"]
    assert FP8_LABEL + " · serving" in o["fp8"]["svc"] and "Speculative accept" in o["fp8"]["kpis"]
    assert 'data-to="mirage-glm-nvfp4"' in o["fp8"]["cards"] and "Switch to " + NVFP4_LABEL in o["fp8"]["cards"]
    assert "Switch to " + DS_LABEL in o["fp8"]["cards"] and "Faster decode, slightly lower precision" in o["fp8"]["cards"]
    assert "one model serves at a time" in o["fp8"]["note"]
    # FP8 -> NVFP4: the same model id and key, so clients change nothing
    assert "Stop %s, start %s" % (FP8_LABEL, NVFP4_LABEL) in o["fp8"]["confirm"]
    assert "Clients keep their API key and model name (red-snow-5.3-flash-fp8)" in o["fp8"]["confirm"]
    assert "Clients keep their API key and model name (red-snow-5.3-flash-fp8)" in o["nvfp4"]["confirm"]
    # RED-SNOW -> DeepSeek (and back): another key and model name
    assert "Clients need %s's API key and model name (deepseek-v4.1-flash)" % DS_LABEL in o["fp8-to-deepseek"]["confirm"]
    assert "Clients need %s's API key and model name (red-snow-5.3-flash-fp8)" % NVFP4_LABEL in o["mirage"]["confirm"]
    assert "token" not in o["fp8"]["confirm"].lower().replace("api key", "")
    assert DS_LABEL + " · serving" in o["mirage"]["svc"] and "Decode speed (24h)" in o["mirage"]["kpis"]
    assert NVFP4_LABEL + " · serving" in o["nvfp4"]["svc"]
    assert "no model running" in o["none"]["svc"] and "no model is running" in o["none"]["alerts"]
    assert "more than one model" in o["conflict"]["alerts"]
    assert "switching to " + DS_LABEL in o["switching"]["svc"] and "Switching mirage-glm → mirage" in o["switching"]["progress"]
    assert "confirm" not in o["switching"]
    assert "failed; rolled back to mirage-glm" in o["failed"]["progress"]
    assert "sglang → mirage" in o["stale"]["progress"] and "sglang → mirage" in o["failed"]["progress"]  # old history
    for name, x in o.items():  # the SGLang server is gone from everything the page renders, except old history rows
        assert "sglang" not in (x["svc"] + x["cards"] + x["kpis"] + x["alerts"] + x.get("confirm", "")).lower(), name
        assert "backend" not in (x["svc"] + x["alerts"] + x["note"] + x.get("confirm", "")).lower(), name
