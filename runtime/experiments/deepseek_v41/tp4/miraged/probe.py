#!/usr/bin/env python3
"""Zero-install per-Spark node probe for `miraged`.

Streamed over SSH (`ssh HOST python3 - --interval 10 ... < probe.py`) or run locally.
Emits one JSON document per sample on stdout using pure Python 3.12 stdlib:
- GPU temp, power, SM/mem clocks, util, pstate, throttle bitmask (`nvidia-smi`)
- Thermal governor snapshot (`/run/mirage-thermal-governor.json`)
- Thermal zones + hwmon sensors (NVMe, mlx5 NICs, Wi-Fi)
- CPU util, load average, core frequencies
- Memory breakdown (`/proc/meminfo`) & serving process RSS (`serve`, `glm_engine`, `glm_front`, `frontend`, `journald`, `dockerd`)
- Disk free space & NVMe I/O counters
- RoCEv2/InfiniBand port state, throughput, error & congestion counters
- Netdev rates, Wi-Fi RSSI/link, RoCE ring peer RTT pings
- Serving container states, `mirage-*` systemd user units, `gpu.lock` non-blocking status
- Frontend TCP recv-queue intake stall probe
"""
from __future__ import annotations

import argparse
import fcntl
import glob
import json
import os
import re
import socket
import subprocess
import sys
import time
from typing import Any

GPU_FIELDS = [
    "temperature.gpu",
    "power.draw",
    "power.draw.average",
    "clocks.sm",
    "clocks.mem",
    "clocks.gr",
    "clocks.max.sm",
    "utilization.gpu",
    "utilization.memory",
    "pstate",
    "clocks_throttle_reasons.active",
]
IB_COUNTERS = [
    "port_xmit_data",
    "port_rcv_data",
    "port_xmit_packets",
    "port_rcv_packets",
    "link_downed",
    "symbol_error",
    "port_rcv_errors",
    "port_xmit_discards",
    "link_error_recovery",
]
IB_HW_COUNTERS = [
    "out_of_buffer",
    "out_of_sequence",
    "packet_seq_err",
    "local_ack_timeout_err",
    "roce_slow_restart",
    "req_transport_retries_exceeded",
    "np_cnp_sent",
    "rp_cnp_handled",
    "np_ecn_marked_roce_packets",
    "rnr_nak_retry_err",
]
NET_STATS = ["rx_bytes", "tx_bytes", "rx_errors", "tx_errors", "rx_dropped", "tx_dropped"]
MOUNTS = ["/", "/data", "/home"]
PROC_NAMES = {
    "serve": "serve",
    "glm_engine": "glm_engine",
    "dgpp-serve": "dgpp-serve",
    "systemd-journal": "journald",
    "dockerd": "dockerd",
}


def read_text(path: str, default: str | None = None) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return default


def read_int(path: str) -> int | None:
    v = read_text(path)
    try:
        return int(v) if v is not None else None
    except ValueError:
        return None


def run_cmd(cmd: list[str], timeout: float = 5.0) -> str | None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def parse_num(s: str) -> float | int | None:
    s = s.strip()
    if not s or "N/A" in s or "Not Supported" in s:
        return None
    if s.startswith("0x"):
        return int(s, 16)
    if s[0] == "P" and s[1:].isdigit():
        return int(s[1:])
    try:
        return float(s.split()[0])
    except ValueError:
        return None


def sample_gpu() -> dict[str, Any] | None:
    out = run_cmd(["nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS), "--format=csv,noheader"])
    if not out:
        return None
    vals = out.splitlines()[0].split(",")
    return {k: v for k, raw in zip(GPU_FIELDS, vals) if (v := parse_num(raw)) is not None}


def sample_governor(path: str = "/run/mirage-thermal-governor.json") -> dict[str, Any] | None:
    raw = read_text(path)
    if not raw:
        return None
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            return None
        ts = data.get("ts")
        if isinstance(ts, (int, float)):
            data["age_s"] = round(max(0.0, time.time() - float(ts)), 1)
        return data
    except ValueError:
        return None


def sample_thermal() -> dict[str, float]:
    temps: dict[str, float] = {}
    for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*"), key=lambda p: int(p.rsplit("zone", 1)[1])):
        v = read_int(z + "/temp")
        if v is not None:
            temps["zone" + z.rsplit("zone", 1)[1]] = v / 1000.0
    seen: dict[str, int] = {}
    for h in sorted(glob.glob("/sys/class/hwmon/hwmon*"), key=lambda p: int(p.rsplit("hwmon", 1)[1])):
        name = read_text(h + "/name")
        if not name or name == "acpitz":
            continue
        if name == "mlx5":
            dev = os.path.basename(os.path.realpath(h + "/device"))
            nets = glob.glob(h + "/device/net/*")
            label = "nic." + (os.path.basename(nets[0]) if nets else dev)
            v = read_int(h + "/temp1_input")
            if v is not None:
                temps[label] = v / 1000.0
            continue
        idx = seen[name] = seen.get(name, -1) + 1
        base = name + (str(idx) if idx else "")
        for inp in sorted(glob.glob(h + "/temp*_input")):
            v = read_int(inp)
            if v is None:
                continue
            lab = read_text(inp.replace("_input", "_label"))
            n = inp.rsplit("/", 1)[1].split("_")[0]
            temps[base + "." + (lab.lower().replace(" ", "_") if lab else n)] = v / 1000.0
    return temps


def sample_cpu() -> dict[str, Any]:
    stat = (read_text("/proc/stat", "") or "").splitlines()
    vals = [int(x) for x in stat[0].split()[1:]] if stat else [0, 0, 0, 0]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    freqs = [f / 1000.0 for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq") if (f := read_int(p))]
    la = (read_text("/proc/loadavg", "0 0 0") or "0 0 0").split()
    out: dict[str, Any] = {
        "jiffies_total": sum(vals),
        "jiffies_idle": idle,
        "load1": float(la[0]),
        "load5": float(la[1]),
        "load15": float(la[2]),
        "cores": os.cpu_count() or 1,
    }
    if freqs:
        out.update(freq_min_mhz=min(freqs), freq_max_mhz=max(freqs), freq_avg_mhz=sum(freqs) / len(freqs))
    return out


def sample_memory() -> dict[str, int]:
    keys = {
        "MemTotal", "MemAvailable", "MemFree", "Cached", "Buffers",
        "SwapTotal", "SwapFree", "Dirty", "Shmem", "AnonPages",
        "Slab", "SUnreclaim", "PageTables",
    }
    mem: dict[str, int] = {}
    for line in (read_text("/proc/meminfo", "") or "").splitlines():
        k, _, v = line.partition(":")
        if k in keys:
            mem[k] = int(v.split()[0]) * (1024 if "kB" in v else 1)
    return mem


def sample_disks() -> tuple[dict[str, Any], dict[str, Any]]:
    mounts: dict[str, Any] = {}
    for mnt in MOUNTS:
        if mnt != "/" and not os.path.ismount(mnt):
            continue
        try:
            st = os.statvfs(mnt)
            mounts[mnt] = {"total": st.f_blocks * st.f_frsize, "free": st.f_bavail * st.f_frsize}
        except OSError:
            continue
    io: dict[str, Any] = {}
    for line in (read_text("/proc/diskstats", "") or "").splitlines():
        f = line.split()
        if len(f) > 13 and f[2].startswith("nvme") and "p" not in f[2][4:]:
            io[f[2]] = {"read_bytes": int(f[5]) * 512, "write_bytes": int(f[9]) * 512, "busy_ms": int(f[12])}
    return mounts, io


def sample_rdma() -> dict[str, Any]:
    ports: dict[str, Any] = {}
    for dev in sorted(glob.glob("/sys/class/infiniband/*")):
        p = dev + "/ports/1"
        name = os.path.basename(dev)
        nets = glob.glob(dev + "/device/net/*")
        entry: dict[str, Any] = {
            "netdev": os.path.basename(nets[0]) if nets else None,
            "state": (read_text(p + "/state", "") or "").split(":")[-1].strip(),
            "rate_gbps": parse_num(read_text(p + "/rate", "") or ""),
        }
        for c in IB_COUNTERS:
            entry[c] = read_int(p + "/counters/" + c)
        for c in IB_HW_COUNTERS:
            v = read_int(p + "/hw_counters/" + c)
            if v is not None:
                entry[c] = v
        ports[name] = entry
    return ports


def sample_netdevs() -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        names = sorted(os.listdir("/sys/class/net"))
    except OSError:
        return out
    for n in names:
        if n == "lo" or n.startswith(("veth", "br-", "docker")):
            continue
        base = "/sys/class/net/" + n
        e: dict[str, Any] = {
            "oper": read_text(base + "/operstate"),
            "carrier": read_int(base + "/carrier"),
            "speed": read_int(base + "/speed"),
        }
        for s in NET_STATS:
            e[s] = read_int(base + "/statistics/" + s)
        out[n] = e
    return out


def sample_wifi(iface: str) -> dict[str, Any] | None:
    if not iface or not os.path.exists("/sys/class/net/" + iface):
        return None
    out = run_cmd(["iw", "dev", iface, "link"], timeout=3.0) or ""
    w: dict[str, Any] = {"connected": 0 if ("Not connected" in out or not out) else 1}
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("signal:"):
            w["signal_dbm"] = parse_num(s.split(":", 1)[1])
        elif s.startswith("tx bitrate:"):
            w["tx_mbps"] = parse_num(s.split(":", 1)[1])
        elif s.startswith("rx bitrate:"):
            w["rx_mbps"] = parse_num(s.split(":", 1)[1])
    return w


def ping_peer(addr: str) -> dict[str, Any]:
    t0 = time.monotonic()
    try:
        ok = subprocess.run(["ping", "-c", "1", "-W", "1", "-q", addr], capture_output=True, timeout=3.0).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        ok = False
    return {"ok": int(ok), "ms": round((time.monotonic() - t0) * 1000.0, 1) if ok else None}


def sample_docker_and_units(filters: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    containers: dict[str, Any] = {}
    fargs = [a for flt in filters for a in ("--filter", "name=" + flt)]
    out = run_cmd(["docker", "ps", "-a"] + fargs + ["--format", "{{.Names}}\t{{.State}}\t{{.Status}}"])
    for line in (out or "").splitlines():
        name, state, status = (line.split("\t") + ["", ""])[:3]
        if name:
            containers[name] = {"state": state, "status": status}
    units: dict[str, Any] = {}
    out = run_cmd(["systemctl", "--user", "list-units", "mirage-*", "--all", "--plain", "--no-legend"])
    for line in (out or "").splitlines():
        parts = line.split()
        if len(parts) >= 4:
            units[parts[0]] = {"active": parts[2], "sub": parts[3]}
    return containers, units


def sample_processes() -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for d in glob.glob("/proc/[0-9]*"):
        comm = (read_text(d + "/comm") or "").strip()
        name = PROC_NAMES.get(comm)
        if name is None and comm.startswith("ld-linux"):
            if "mirage-model-server" in (read_text(d + "/cmdline") or ""):
                name = "frontend"
        elif name is None and comm.startswith("python"):
            if "glm_front.py" in (read_text(d + "/cmdline") or ""):
                name = "glm_front"
        if name is None:
            continue
        status_raw = read_text(d + "/status") or ""
        kv = dict(line.split(":", 1) for line in status_raw.splitlines() if ":" in line)
        try:
            anon = int(kv["RssAnon"].split()[0]) * 1024
            rss = int(kv["VmRSS"].split()[0]) * 1024
        except (KeyError, ValueError, IndexError):
            continue
        e = out.setdefault(name, {"anon": 0, "rss": 0})
        e["anon"] += anon
        e["rss"] += rss
    return out


def sample_gpu_lock(path: str | None = None) -> dict[str, Any]:
    path = path or os.path.expanduser("~/tp4-agents/gpu.lock")
    if not os.path.exists(path):
        return {"present": False, "locked": False}
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return {"present": True, "locked": False}
        except BlockingIOError:
            return {"present": True, "locked": True}
        finally:
            os.close(fd)
    except OSError:
        return {"present": True, "locked": None}


def sample_intake(port: int) -> dict[str, Any] | None:
    out = run_cmd(["ss", "-Htnoi", "state", "established", f"( sport = :{port} )"])
    if out is None:
        return None
    n = unread = 0
    oldest = 0.0
    recvq: int | None = None
    for line in out.splitlines():
        if line[:1] not in (" ", "\t"):
            f = line.split()
            recvq = int(f[0]) if f and f[0].isdigit() else None
            n += int(recvq is not None)
        elif recvq:
            m = re.search(r"\blastrcv:(\d+)", line)
            if m and int(m.group(1)) >= 30000:
                unread += 1
                oldest = max(oldest, int(m.group(1)) / 1000.0)
            recvq = None
    return {"connections": n, "unread": unread, "oldest_s": oldest}


def take_sample(
    *,
    peers: list[str],
    wifi_iface: str,
    docker_every: int,
    container_filters: list[str],
    frontend_port: int,
    gpu_lock_path: str,
    seq: int,
) -> dict[str, Any]:
    disk, diskio = sample_disks()
    s: dict[str, Any] = {
        "ts": time.time(),
        "host": socket.gethostname(),
        "uptime_s": float((read_text("/proc/uptime", "0 0") or "0 0").split()[0]),
        "gpu": sample_gpu(),
        "governor": sample_governor(),
        "temps": sample_thermal(),
        "cpu": sample_cpu(),
        "mem": sample_memory(),
        "disk": disk,
        "diskio": diskio,
        "rdma": sample_rdma(),
        "net": sample_netdevs(),
        "wifi": sample_wifi(wifi_iface),
        "peers": {addr: ping_peer(addr) for addr in peers},
    }
    if docker_every and seq % docker_every == 0:
        s["containers"], s["units"] = sample_docker_and_units(container_filters)
        s["procs"] = sample_processes()
        s["gpu_lock"] = sample_gpu_lock(gpu_lock_path)
    if frontend_port:
        s["intake"] = sample_intake(frontend_port)
    return s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--interval", type=float, default=0.0)
    ap.add_argument("--count", type=int, default=0)
    ap.add_argument("--peers", default="")
    ap.add_argument("--wifi", default="wlP9s9")
    ap.add_argument("--docker-every", type=int, default=3)
    ap.add_argument("--frontend-port", type=int, default=0)
    ap.add_argument("--container-filter", default="mirage-,glm,ergo-,dsv41-")
    ap.add_argument("--gpu-lock-path", default=os.path.expanduser("~/tp4-agents/gpu.lock"))
    args = ap.parse_args()

    peers = [p for p in args.peers.split(",") if p]
    filters = [f for f in args.container_filter.split(",") if f] or ["mirage-", "glm", "ergo-", "dsv41-"]
    seq = 0
    while True:
        t0 = time.monotonic()
        doc = take_sample(
            peers=peers,
            wifi_iface=args.wifi,
            docker_every=args.docker_every,
            container_filters=filters,
            frontend_port=args.frontend_port,
            gpu_lock_path=args.gpu_lock_path,
            seq=seq,
        )
        sys.stdout.write(json.dumps(doc, separators=(",", ":")) + "\n")
        sys.stdout.flush()
        seq += 1
        if args.count and seq >= args.count:
            return 0
        if args.interval <= 0:
            return 0
        time.sleep(max(0.05, args.interval - (time.monotonic() - t0)))


if __name__ == "__main__":
    raise SystemExit(main())
