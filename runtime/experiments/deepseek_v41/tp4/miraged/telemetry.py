"""Live telemetry derivation, per-Spark probe streaming, health polling, and alerting."""
from __future__ import annotations

import json
import math
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from .config import remote_argv
from .store import MirageStore

GIB = float(1024 ** 3)
RDMA_ERRORS = (
    "link_downed",
    "symbol_error",
    "port_rcv_errors",
    "port_xmit_discards",
    "link_error_recovery",
    "out_of_buffer",
    "out_of_sequence",
    "packet_seq_err",
    "local_ack_timeout_err",
    "req_transport_retries_exceeded",
    "rnr_nak_retry_err",
)
RDMA_CONGESTION = ("roce_slow_restart", "np_cnp_sent", "rp_cnp_handled", "np_ecn_marked_roce_packets")

PROM_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9eE.NaInf]+)")
PROM_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')


def http_get(url: str, timeout: float = 5.0) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return int(r.status), r.read()
    except urllib.error.HTTPError as e:
        return int(e.code), e.read()


def parse_prometheus(text: str) -> dict[str, list[tuple[dict[str, str], float]]]:
    """Parse Prometheus text exposition format into `{metric_name: [(labels, value), ...]}`."""
    metrics: dict[str, list[tuple[dict[str, str], float]]] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = PROM_LINE_RE.match(s)
        if not m:
            continue
        name, raw_labels, raw_val = m.groups()
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if math.isnan(val) or math.isinf(val):
            continue
        labels: dict[str, str] = {}
        if raw_labels:
            for k, v in PROM_LABEL_RE.findall(raw_labels):
                labels[k] = v
        metrics.setdefault(name, []).append((labels, val))
    return metrics


def extract_prometheus_serving(metrics: dict[str, list[tuple[dict[str, str], float]]]) -> dict[str, Any]:
    """Extract normalized serving gauges & counters from frontends exporting Prometheus metrics."""
    def first_gauge(names: tuple[str, ...]) -> float | None:
        for n in names:
            items = metrics.get(n)
            if items:
                return sum(v for _, v in items)
        return None

    running = first_gauge(("mirage_num_running_reqs", "sglang:num_running_reqs", "dgpp_num_requests_running"))
    queued = first_gauge(("mirage_num_queue_reqs", "sglang:num_queue_reqs", "dgpp_num_requests_waiting"))
    token_usage = first_gauge(("mirage_token_usage", "sglang:token_usage", "dgpp_kv_cache_usage_perc"))
    spec_accept = first_gauge(("mirage_spec_accept_length", "sglang:spec_accept_length"))
    spec_accepted_total = first_gauge(("dgpp_spec_decode_num_accepted_tokens_total",))
    spec_drafts_total = first_gauge(("dgpp_spec_decode_num_drafts_total",))
    ttft_sum = first_gauge((
        "mirage_time_to_first_token_seconds_sum",
        "sglang:time_to_first_token_seconds_sum",
        "dgpp_time_to_first_token_seconds_sum",
    ))
    ttft_count = first_gauge((
        "mirage_time_to_first_token_seconds_count",
        "sglang:time_to_first_token_seconds_count",
        "dgpp_time_to_first_token_seconds_count",
    ))

    counter_map = {
        "requests": ("mirage_num_requests_total", "sglang:num_requests_total", "dgpp_requests_total"),
        "prompt": ("mirage_prompt_tokens_total", "sglang:prompt_tokens_total", "dgpp_prompt_tokens_total"),
        "cached": ("mirage_cached_tokens_total", "sglang:cached_tokens_total", "dgpp_prompt_tokens_cached_total"),
        "generated": ("mirage_generation_tokens_total", "sglang:generation_tokens_total", "dgpp_generation_tokens_total"),
    }
    models: dict[str, dict[str, float]] = {}
    for key, metric_names in counter_map.items():
        for mn in metric_names:
            for labels, val in metrics.get(mn, []):
                model = labels.get("model_name") or labels.get("model") or "default"
                entry = models.setdefault(model, {"requests": 0.0, "prompt": 0.0, "cached": 0.0, "generated": 0.0})
                entry[key] += val
            if mn in metrics:
                break

    return {
        "running": running,
        "queued": queued,
        "token_usage": token_usage,
        "spec_accept_length": spec_accept,
        "spec_accepted_total": spec_accepted_total,
        "spec_drafts_total": spec_drafts_total,
        "ttft_sum": ttft_sum,
        "ttft_count": ttft_count,
        "models": models,
    }


def counter_delta(cur: float | None, prev: float | None) -> float | None:
    if cur is None or prev is None:
        return None
    return cur - prev if cur >= prev else cur


class HostDeriver:
    """Converts one Spark's raw probe samples into numeric time-series rates and live host state."""

    def __init__(self, host: str, rank: int) -> None:
        self.host = host
        self.rank = rank
        self.prev: dict[str, Any] | None = None
        self.latest_sample: dict[str, Any] | None = None
        self.containers: dict[str, Any] = {}
        self.units: dict[str, Any] = {}
        self.procs: dict[str, Any] = {}
        self.governor: dict[str, Any] | None = None
        self.gpu_lock: dict[str, Any] | None = None
        self.intake: dict[str, Any] | None = None
        self.last_cpu_util_pct: float | None = None
        self.last_ts: float = 0.0

    @staticmethod
    def _delta(cur: float | int | None, prev: float | int | None) -> float | None:
        if cur is None or prev is None:
            return None
        d = float(cur) - float(prev)
        return d if d >= 0 else None

    def ingest(self, sample: dict[str, Any]) -> dict[str, float]:
        h = self.host
        p = self.prev
        ts = float(sample.get("ts") or time.time())
        dt = (ts - float(p["ts"])) if p else None
        if dt is not None and dt <= 0:
            dt = None

        out: dict[str, float] = {}

        def put(k: str, v: float | int | None) -> None:
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                out[f"{h}/{k}"] = float(v)

        put("up", 1.0)
        put("uptime_h", float(sample.get("uptime_s") or 0.0) / 3600.0)

        g = sample.get("gpu") or {}
        for src, dst in (
            ("temperature.gpu", "gpu/temp_c"),
            ("power.draw", "gpu/power_w"),
            ("power.draw.average", "gpu/power_avg_w"),
            ("clocks.sm", "gpu/sm_mhz"),
            ("clocks.mem", "gpu/mem_mhz"),
            ("utilization.gpu", "gpu/util_pct"),
            ("utilization.memory", "gpu/mem_util_pct"),
            ("pstate", "gpu/pstate"),
            ("clocks_throttle_reasons.active", "gpu/throttle_mask"),
        ):
            put(dst, g.get(src))

        gov = sample.get("governor")
        self.governor = gov if isinstance(gov, dict) else None
        if isinstance(gov, dict):
            if not gov.get("dry_run") and gov.get("lock_ok") is not False:
                put("governor/cap_mhz", gov.get("cap_mhz"))
            for field in ("board_c", "cpu_c", "soc_c", "gpu_hotspot_c"):
                put(f"governor/{field}", gov.get(field))

        temps = sample.get("temps") or {}
        zones = [float(v) for k, v in temps.items() if k.startswith("zone")]
        nics = [float(v) for k, v in temps.items() if k.startswith("nic.")]
        nvmes = [float(v) for k, v in temps.items() if k.startswith("nvme")]
        if zones:
            put("temp/zone_max", max(zones))
        if nics:
            put("temp/nic_max", max(nics))
        if nvmes:
            put("temp/nvme_max", max(nvmes))

        c = sample.get("cpu") or {}
        for k in ("load1", "load5", "freq_avg_mhz", "freq_max_mhz"):
            put(f"cpu/{k}", c.get(k))
        if p and dt:
            pc = p.get("cpu") or {}
            dtot = self._delta(c.get("jiffies_total"), pc.get("jiffies_total"))
            didle = self._delta(c.get("jiffies_idle"), pc.get("jiffies_idle"))
            if dtot:
                util = 100.0 * (dtot - (didle or 0.0)) / dtot
                self.last_cpu_util_pct = round(util, 1)
                put("cpu/util_pct", util)

        m = sample.get("mem") or {}
        if "MemAvailable" in m and "MemTotal" in m:
            put("mem/available_gib", m["MemAvailable"] / GIB)
            put("mem/used_gib", (m["MemTotal"] - m["MemAvailable"]) / GIB)
        for src, dst in (("AnonPages", "anon_gib"), ("Cached", "cached_gib"), ("SUnreclaim", "slab_unreclaim_gib")):
            if src in m:
                put(f"mem/{dst}", m[src] / GIB)

        for mnt, d in (sample.get("disk") or {}).items():
            if d.get("total"):
                tag = "root" if mnt == "/" else mnt.lstrip("/")
                put(f"disk/{tag}/free_pct", 100.0 * d["free"] / d["total"])
                put(f"disk/{tag}/free_gib", d["free"] / GIB)

        if p and dt:
            for dev, io in (sample.get("diskio") or {}).items():
                pio = (p.get("diskio") or {}).get(dev) or {}
                dr = self._delta(io.get("read_bytes"), pio.get("read_bytes"))
                dw = self._delta(io.get("write_bytes"), pio.get("write_bytes"))
                if dr is not None:
                    put(f"diskio/{dev}/read_mbps", dr / dt / 1e6)
                if dw is not None:
                    put(f"diskio/{dev}/write_mbps", dw / dt / 1e6)

        for dev, e in (sample.get("rdma") or {}).items():
            put(f"rdma/{dev}/active", 1.0 if e.get("state") == "ACTIVE" else 0.0)
            if p and dt:
                pe = (p.get("rdma") or {}).get(dev) or {}
                for src, dst in (("port_xmit_data", "tx_gbps"), ("port_rcv_data", "rx_gbps")):
                    d = self._delta(e.get(src), pe.get(src))
                    if d is not None:
                        put(f"rdma/{dev}/{dst}", d * 32.0 / dt / 1e9)
                errs = [self._delta(e.get(k), pe.get(k)) for k in RDMA_ERRORS if k in e]
                if errs:
                    put(f"rdma/{dev}/errors", sum(x for x in errs if x))
                cong = [self._delta(e.get(k), pe.get(k)) for k in RDMA_CONGESTION if k in e]
                if cong:
                    put(f"rdma/{dev}/congestion", sum(x for x in cong if x) / dt)

        for addr, r in (sample.get("peers") or {}).items():
            put(f"peer/{addr}/ok", r.get("ok"))
            put(f"peer/{addr}/ms", r.get("ms"))

        if "containers" in sample:
            self.containers = dict(sample["containers"] or {})
            self.units = dict(sample.get("units") or {})
        if "procs" in sample:
            self.procs = dict(sample["procs"] or {})
            for pname, pe in self.procs.items():
                put(f"proc/{pname}/rss_gib", pe.get("rss", 0) / GIB)
        if "gpu_lock" in sample:
            self.gpu_lock = sample["gpu_lock"]
        if "intake" in sample and sample["intake"] is not None:
            self.intake = sample["intake"]
            put("intake/connections", self.intake.get("connections"))
            put("intake/unread", self.intake.get("unread"))
            put("intake/oldest_s", self.intake.get("oldest_s"))

        self.prev = sample
        self.latest_sample = sample
        self.last_ts = ts
        return out

    def snapshot(self, now: float | None = None) -> dict[str, Any]:
        t = time.time() if now is None else now
        s = self.latest_sample or {}
        g = s.get("gpu") or {}
        m = s.get("mem") or {}
        temps = s.get("temps") or {}
        zones = [float(v) for k, v in temps.items() if k.startswith("zone")]
        nics = [float(v) for k, v in temps.items() if k.startswith("nic.")]
        nvmes = [float(v) for k, v in temps.items() if k.startswith("nvme")]
        mem_tot = float(m.get("MemTotal") or 0) / GIB
        mem_avail = float(m.get("MemAvailable") or 0) / GIB
        raw_cpu = s.get("cpu") or {}
        raw_disk = s.get("disk") or {}
        disk_mounts: dict[str, dict[str, float]] = {}
        for mnt, d in raw_disk.items():
            tot_b = float(d.get("total") or 0)
            free_b = float(d.get("free") or 0)
            if tot_b > 0:
                used_b = max(0.0, tot_b - free_b)
                disk_mounts[mnt] = {
                    "total_gib": round(tot_b / GIB, 1),
                    "free_gib": round(free_b / GIB, 1),
                    "used_gib": round(used_b / GIB, 1),
                    "used_pct": round(100.0 * used_b / tot_b, 1),
                }
        root_disk = disk_mounts.get("/") or (next(iter(disk_mounts.values())) if disk_mounts else {})
        return {
            "host": self.host,
            "rank": self.rank,
            "last_ts": self.last_ts,
            "age_s": round(max(0.0, t - self.last_ts), 1) if self.last_ts else None,
            "online": bool(self.last_ts and (t - self.last_ts) < 60.0),
            "gpu": {
                "temp_c": g.get("temperature.gpu"),
                "power_w": g.get("power.draw"),
                "sm_mhz": g.get("clocks.sm"),
                "max_sm_mhz": g.get("clocks.max.sm"),
                "util_pct": g.get("utilization.gpu"),
                "throttle_mask": g.get("clocks_throttle_reasons.active"),
            },
            "governor": self.governor,
            "temps": {
                "board_max_c": max(zones) if zones else None,
                "nic_max_c": max(nics) if nics else None,
                "nvme_max_c": max(nvmes) if nvmes else None,
            },
            "mem": {
                "total_gib": round(mem_tot, 2) if mem_tot else None,
                "available_gib": round(mem_avail, 2) if mem_tot else None,
                "used_gib": round(mem_tot - mem_avail, 2) if mem_tot else None,
            },
            "cpu": {
                "util_pct": self.last_cpu_util_pct,
                "load1": raw_cpu.get("load1"),
                "load5": raw_cpu.get("load5"),
                "freq_avg_mhz": round(float(raw_cpu["freq_avg_mhz"]), 0) if raw_cpu.get("freq_avg_mhz") is not None else None,
                "freq_max_mhz": round(float(raw_cpu["freq_max_mhz"]), 0) if raw_cpu.get("freq_max_mhz") is not None else None,
                "cores": raw_cpu.get("cores"),
            },
            "disk": {
                "mounts": disk_mounts,
                "root_free_gib": root_disk.get("free_gib"),
                "root_total_gib": root_disk.get("total_gib"),
                "root_used_gib": root_disk.get("used_gib"),
                "root_used_pct": root_disk.get("used_pct"),
            },
            "containers": self.containers,
            "units": self.units,
            "procs": self.procs,
            "gpu_lock": self.gpu_lock,
            "intake": self.intake,
        }


class HostProbeStream(threading.Thread):
    """Streams `probe.py` over SSH (or locally) for one Spark and feeds `HostDeriver` + `MirageStore`."""

    def __init__(
        self,
        *,
        cluster: dict[str, Any],
        host_info: dict[str, Any],
        local_host: str,
        probe_path: str,
        interval_s: float,
        on_sample: Callable[[str, dict[str, Any]], None],
        stop_event: threading.Event,
    ) -> None:
        super().__init__(daemon=True, name=f"probe-{host_info['host']}")
        self.cluster = cluster
        self.host_info = host_info
        self.local_host = local_host
        self.probe_path = probe_path
        self.interval_s = interval_s
        self.on_sample = on_sample
        self.stop_event = stop_event
        self.last_error: str | None = None

    def run(self) -> None:
        host = self.host_info["host"]
        peers = ",".join(p["addr"] for p in self.host_info.get("peers") or [])
        argv = [
            "python3", "-",
            "--interval", str(self.interval_s),
            "--peers", peers,
            "--wifi", self.cluster.get("wifi") or "wlP9s9",
            "--docker-every", "3",
            "--container-filter", "mirage-,glm,ergo-,dsv41-",
        ]
        if host == self.cluster.get("frontend_host"):
            argv += ["--frontend-port", str(self.cluster.get("frontend_port", 18971))]
        cmd = remote_argv(self.cluster, host, argv, self.local_host)
        with open(self.probe_path, "rb") as f:
            script_bytes = f.read()

        backoff = 2.0
        while not self.stop_event.is_set():
            proc = None
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(script_bytes)
                proc.stdin.close()
                backoff = 2.0
                for raw in proc.stdout:
                    if self.stop_event.is_set():
                        break
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        doc = json.loads(line)
                    except ValueError:
                        continue
                    self.last_error = None
                    self.on_sample(host, doc)
            except Exception as exc:
                self.last_error = str(exc)[:200]
            finally:
                if proc is not None and proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
            if self.stop_event.is_set():
                return
            self.stop_event.wait(timeout=backoff)
            backoff = min(30.0, backoff * 1.6)


class HealthPoller:
    """Polls active Recipe's serving frontend (`/healthz` JSON or `/health` + `/metrics` Prometheus)."""

    def __init__(
        self,
        *,
        cluster: dict[str, Any],
        store: MirageStore,
        get_active_recipe: Callable[[], dict[str, Any] | None],
        http: Callable[[str, float], tuple[int, bytes]] = http_get,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.cluster = cluster
        self.store = store
        self.get_active_recipe = get_active_recipe
        self.http = http
        self._clock = clock
        self.latest: dict[str, Any] = {
            "ts": 0.0,
            "recipe_id": None,
            "status": "unknown",
            "active": 0,
            "queued": 0,
            "busy": False,
            "model": None,
            "spec_tau": None,
            "kv_usage_pct": None,
            "last_decode_tok_s": None,
            "last_prefill_tok_s": None,
        }
        self.last_busy_ts: float = self._clock()
        self._prev_prom: dict[str, dict[str, Any]] = {}
        self._prev_json: tuple[float, dict[str, Any]] | None = None
        self._last_recipe_id: str | None = None

    def idle_minutes(self, now: float | None = None) -> float:
        t = self._clock() if now is None else now
        if self.latest.get("busy"):
            return 0.0
        return max(0.0, (t - self.last_busy_ts) / 60.0)

    def poll_once(self) -> dict[str, Any]:
        t0 = self._clock()
        rcp = self.get_active_recipe()
        rid = rcp["recipe_id"] if rcp else None
        if rid != self._last_recipe_id:
            self._prev_json = None
            self._last_recipe_id = rid

        if rcp is None:
            self.latest = {
                "ts": t0,
                "recipe_id": None,
                "status": "stopped",
                "active": 0,
                "queued": 0,
                "busy": False,
                "model": None,
                "spec_tau": None,
                "kv_usage_pct": None,
                "last_decode_tok_s": None,
                "last_prefill_tok_s": None,
            }
            self.store.put_metrics(t0, {"service/health_ok": 0.0, "service/busy": 0.0})
            return self.latest

        deploy = rcp.get("deploy") or {}
        mode = deploy.get("health_mode", "json")
        base = f"http://{self.cluster['frontend']}"
        try:
            if mode == "prometheus":
                return self._poll_prometheus(t0, rcp, base, deploy)
            return self._poll_json(t0, rcp, base, deploy)
        except (OSError, RuntimeError, ValueError) as exc:
            # A failed connection must not keep the previous model's "ok".
            # Preserve outstanding work on this recipe until a poll clears it.
            prev = self.latest if self.latest.get("recipe_id") == rid else {}
            self.latest = {
                "ts": t0, "recipe_id": rid, "status": "down", "model": rcp.get("served_model"),
                "active": prev.get("active", 0), "queued": prev.get("queued", 0),
                "busy": prev.get("busy", False), "error": str(exc),
            }
            self.store.put_metrics(t0, {"service/health_ok": 0.0})
            return self.latest

    def _poll_json(self, t0: float, rcp: dict[str, Any], base: str, deploy: dict[str, Any]) -> dict[str, Any]:
        path = deploy.get("health_path") or "/healthz"
        code, body = self.http(base + path, 5.0)
        lat_ms = (self._clock() - t0) * 1000.0
        if code != 200 and not body:
            raise RuntimeError(f"{path} HTTP {code}")
        d = json.loads(body.decode("utf-8", errors="replace"))
        ok = code == 200 and d.get("status") == "ok" and not d.get("backend_failure")
        res = d.get("resident") or {}
        active = int(res.get("active") or (1 if d.get("busy") else 0))
        queued = int(res.get("queued") or d.get("queue_depth") or 0)
        busy = bool(d.get("busy") or active > 0 or queued > 0)
        if busy:
            self.last_busy_ts = t0

        stats = d.get("stats") or {}
        metrics: dict[str, float] = {
            "service/health_ok": 1.0 if ok else 0.0,
            "service/healthz_ms": lat_ms,
            "service/busy": 1.0 if busy else 0.0,
            "service/active": float(active),
            "service/queued": float(queued),
        }
        if stats.get("last_decode_tokens_per_s") is not None:
            metrics["service/decode_tok_s"] = float(stats["last_decode_tokens_per_s"])
        if stats.get("last_prefill_tokens_per_s") is not None:
            metrics["service/prefill_tok_s"] = float(stats["last_prefill_tokens_per_s"])

        if self._prev_json is not None:
            dt = t0 - self._prev_json[0]
            ps = self._prev_json[1]
            if dt > 0:
                d_req = counter_delta(stats.get("requests"), ps.get("requests")) or 0.0
                d_gen = counter_delta(stats.get("generated_tokens"), ps.get("generated_tokens")) or 0.0
                d_prm = counter_delta(stats.get("prompt_tokens"), ps.get("prompt_tokens")) or 0.0
                d_cac = counter_delta(stats.get("cached_tokens"), ps.get("cached_tokens")) or 0.0
                metrics["service/requests_per_min"] = d_req * 60.0 / dt
                metrics["service/gen_tok_s"] = d_gen / dt
                if d_prm > 0:
                    metrics["service/hit_pct"] = 100.0 * d_cac / d_prm
                self.store.add_token_counts(
                    t0,
                    rcp["recipe_id"],
                    {rcp["served_model"]: {"requests": d_req, "prompt": d_prm, "cached": d_cac, "generated": d_gen}},
                )
        self._prev_json = (t0, stats)
        self.store.put_metrics(t0, metrics)

        self.latest = {
            "ts": t0,
            "recipe_id": rcp["recipe_id"],
            "status": "ok" if ok else str(d.get("status") or f"HTTP {code}"),
            "active": active,
            "queued": queued,
            "busy": busy,
            "model": d.get("model") or rcp["served_model"],
            "slots": d.get("slots") or [],
            "spec_tau": stats.get("spec_tokens_per_verify"),
            "kv_usage_pct": None,
            "last_decode_tok_s": stats.get("last_decode_tokens_per_s"),
            "last_prefill_tok_s": stats.get("last_prefill_tokens_per_s"),
        }
        return self.latest

    def _poll_prometheus(self, t0: float, rcp: dict[str, Any], base: str, deploy: dict[str, Any]) -> dict[str, Any]:
        hpath = deploy.get("health_path") or "/health"
        mpath = deploy.get("metrics_path") or "/metrics"
        code, _ = self.http(base + hpath, 5.0)
        lat_ms = (self._clock() - t0) * 1000.0
        mcode, mbody = self.http(base + mpath, 5.0)
        if mcode != 200:
            raise RuntimeError(f"{mpath} HTTP {mcode}")
        snap = extract_prometheus_serving(parse_prometheus(mbody.decode("utf-8", errors="replace")))
        ok = code == 200
        active = int(snap["running"] or 0)
        queued = int(snap["queued"] or 0)
        busy = active > 0 or queued > 0
        if busy:
            self.last_busy_ts = t0

        metrics: dict[str, float] = {
            "service/health_ok": 1.0 if ok else 0.0,
            "service/healthz_ms": lat_ms,
            "service/busy": 1.0 if busy else 0.0,
            "service/active": float(active),
            "service/queued": float(queued),
        }
        if snap["token_usage"] is not None:
            metrics["service/kv_usage_pct"] = 100.0 * float(snap["token_usage"])

        rid = rcp["recipe_id"]
        served_model = rcp.get("served_model") or rid
        raw_models = snap["models"]
        if list(raw_models.keys()) == ["default"]:
            raw_models = {served_model: raw_models["default"]}

        prev = self._prev_prom.get(rid)
        spec_tau = snap["spec_accept_length"]
        if spec_tau is None and prev is not None:
            d_acc = counter_delta(snap.get("spec_accepted_total"), prev.get("spec_accepted_total"))
            d_drf = counter_delta(snap.get("spec_drafts_total"), prev.get("spec_drafts_total"))
            if d_acc is not None and d_drf is not None and d_drf > 0:
                spec_tau = 1.0 + (d_acc / d_drf)
            elif prev.get("spec_tau") is not None:
                spec_tau = prev.get("spec_tau")
        elif spec_tau is None and snap.get("spec_accepted_total") is not None and (snap.get("spec_drafts_total") or 0.0) > 0:
            spec_tau = 1.0 + (float(snap["spec_accepted_total"]) / float(snap["spec_drafts_total"]))

        if spec_tau is not None:
            metrics["service/spec_tau"] = float(spec_tau)

        self._prev_prom[rid] = {
            "ts": t0,
            "models": raw_models,
            "spec_accepted_total": snap.get("spec_accepted_total"),
            "spec_drafts_total": snap.get("spec_drafts_total"),
            "spec_tau": spec_tau,
        }
        if prev is not None and t0 > prev["ts"]:
            dt = t0 - prev["ts"]
            per_model: dict[str, dict[str, float]] = {}
            tot_gen = tot_prm = tot_cac = tot_req = 0.0
            for mname, cur_m in raw_models.items():
                pm = (prev["models"] or {}).get(mname) or {}
                dm = {k: counter_delta(cur_m.get(k), pm.get(k, 0.0)) or 0.0 for k in ("requests", "prompt", "cached", "generated")}
                per_model[mname] = dm
                tot_req += dm["requests"]
                tot_prm += dm["prompt"]
                tot_cac += dm["cached"]
                tot_gen += dm["generated"]
            self.store.add_token_counts(t0, rid, per_model)
            metrics["service/requests_per_min"] = tot_req * 60.0 / dt
            metrics["service/gen_tok_s"] = tot_gen / dt
            if tot_prm > 0:
                metrics["service/hit_pct"] = 100.0 * tot_cac / tot_prm

        self.store.put_metrics(t0, metrics)
        self.latest = {
            "ts": t0,
            "recipe_id": rid,
            "status": "ok" if ok else ("starting" if code == 503 else f"HTTP {code}"),
            "active": active,
            "queued": queued,
            "busy": busy,
            "model": ", ".join(sorted(raw_models)) or served_model,
            "slots": [],
            "spec_tau": spec_tau,
            "kv_usage_pct": metrics.get("service/kv_usage_pct"),
            "last_decode_tok_s": metrics.get("service/gen_tok_s"),
            "last_prefill_tok_s": None,
        }
        return self.latest


def evaluate_alerts(
    hosts: list[dict[str, Any]],
    health: dict[str, Any],
    lease: dict[str, Any] | None,
    *,
    mem_crit_gib: float = 8.0,
    unrestored_leases: list[dict[str, Any]] | None = None,
    now: float | None = None,
) -> list[dict[str, Any]]:
    """Compute concise, actionable cluster alerts from live host + service + lease state."""
    t = time.time() if now is None else float(now)
    alerts: list[dict[str, Any]] = []
    for h in hosts:
        name = h["host"]
        if not h.get("online"):
            alerts.append({"severity": "crit", "what": f"{name} probe offline", "host": name})
            continue
        gov = h.get("governor") or {}
        gov_age = gov.get("age_s")
        if gov_age is None and isinstance(gov.get("ts"), (int, float)):
            gov_age = max(0.0, t - float(gov["ts"]))
        gov_stale = gov_age is not None and float(gov_age) > 120.0
        if gov_stale:
            alerts.append({
                "severity": "warn",
                "what": f"{name} thermal governor stale ({int(float(gov_age))}s)",
                "host": name,
            })
        live_board_c = (h.get("temps") or {}).get("board_max_c")
        gov_board_c = None if gov_stale else gov.get("board_c")
        board_c = gov_board_c if gov_board_c is not None else live_board_c
        # Keep the conservative legacy alarm when the governor cannot confirm
        # the zone set, thresholds or successful clock lock.
        lock_failed = not gov_stale and gov.get("lock_ok") is False
        effective = not gov_stale and not lock_failed and not gov.get("dry_run")
        labelled = effective and gov.get("zones_complete") and gov_board_c is not None
        limit = min(88.0, float(gov.get("emerg_board") or 85)) if labelled else 85.0
        if board_c is not None and float(board_c) >= min(80.0, limit):
            critical = float(board_c) >= limit
            label = "热区峰值 " + "/".join(gov.get("hottest") or []) if labelled else "board temp"
            what = f"{name} {label} {float(board_c):.1f}C"
            if critical:
                what += f" >= {limit:g}C"
            alerts.append({"severity": "crit" if critical else "warn", "what": what, "host": name})
        if lock_failed:
            alerts.append({"severity": "crit", "what": f"{name} clock lock failed", "host": name})
        cap = gov.get("cap_mhz") if effective else None
        if cap is not None and int(cap) < min(2000, int(gov.get("ceil_mhz") or 2418)):
            message = "温控上限" if labelled else "thermal governor throttling"
            alerts.append({"severity": "warn", "what": f"{name} {message} ({cap} MHz)", "host": name})
        avail = (h.get("mem") or {}).get("available_gib")
        if avail is not None and float(avail) < mem_crit_gib:
            alerts.append({"severity": "crit", "what": f"{name} low MemAvailable {float(avail):.1f} GiB", "host": name})
        intake = h.get("intake") or {}
        if int(intake.get("unread") or 0) > 0:
            alerts.append({
                "severity": "crit",
                "what": f"{name} frontend intake stall ({intake['unread']} unread, oldest {intake.get('oldest_s', 0):.0f}s)",
                "host": name,
            })

    if health.get("recipe_id") and health.get("status") not in ("ok", "starting", "stopped", "unknown"):
        alerts.append({"severity": "crit", "what": f"serving health {health['status']} ({health['recipe_id']})", "host": "cluster"})

    checked_leases: list[dict[str, Any]] = []
    if lease:
        checked_leases.append(lease)
    if unrestored_leases:
        checked_leases.extend(unrestored_leases)
    seen_lids: set[str] = set()
    for lrec in checked_leases:
        lid = str(lrec.get("lease_id") or "")
        if lid and lid in seen_lids:
            continue
        if (
            lrec.get("t_ceil_mhz") is not None
            and not lrec.get("t_ceil_restored")
            and lrec.get("state") not in ("active", "preempting")
        ):
            if lid:
                seen_lids.add(lid)
            alerts.append({"severity": "crit", "what": f"lease {lid} T_CEIL not restored", "host": "cluster"})
    return alerts
