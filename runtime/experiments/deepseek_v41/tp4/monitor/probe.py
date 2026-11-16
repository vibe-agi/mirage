#!/usr/bin/env python3
"""Host probe for the Mirage monitor: one JSON line per sample on stdout, nothing installed on the host.

  python3 probe.py [--interval S] [--count N] [--peers ADDR,ADDR] [--docker-every K]
  ssh HOST python3 - --interval 10 --peers 10.10.12.21,10.10.14.41 < probe.py     (how the collector runs it)

Standard library only (hosts run Python 3.12). Cheap by design, since it runs next to a live rank: sysfs and /proc
reads, one `nvidia-smi --query-gpu` call, `iw dev <wifi> link`, one 1-packet ping per ring peer, and every K-th
sample `docker ps` (the serving backends' containers, --container-filter) and the mirage user units. Counters are emitted raw (cumulative); the collector turns them into
rates. A source that is missing on a host (no /data mount, no Wi-Fi, no GPU) is left out instead of failing.
"""
import argparse
import glob
import json
import os
import re
import socket
import subprocess
import sys
import time

GPU_FIELDS = ["temperature.gpu", "power.draw", "power.draw.average", "clocks.sm", "clocks.mem", "clocks.gr",
              "clocks.max.sm", "utilization.gpu", "utilization.memory", "pstate", "clocks_throttle_reasons.active"]
IB_COUNTERS = ["port_xmit_data", "port_rcv_data", "port_xmit_packets", "port_rcv_packets", "link_downed",
               "symbol_error", "port_rcv_errors", "port_xmit_discards", "link_error_recovery"]
IB_HW_COUNTERS = ["out_of_buffer", "out_of_sequence", "packet_seq_err", "local_ack_timeout_err",
                  "roce_slow_restart", "req_transport_retries_exceeded", "np_cnp_sent", "rp_cnp_handled",
                  "np_ecn_marked_roce_packets", "rnr_nak_retry_err"]
NET_STATS = ["rx_bytes", "tx_bytes", "rx_errors", "tx_errors", "rx_dropped", "tx_dropped"]
MOUNTS = ["/", "/data", "/home"]


def read(path, default=None):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def read_int(path):
    v = read(path)
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def run(cmd, timeout=5):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def num(s):
    """'41.64 W' -> 41.64, '2489 MHz' -> 2489, 'P0' -> 0, '0x00..' -> int, '[N/A]' -> None."""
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


def gpu():
    out = run(["nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS), "--format=csv,noheader"])
    if not out:
        return None
    vals = out.splitlines()[0].split(",")
    return {k: num(v) for k, v in zip(GPU_FIELDS, vals) if num(v) is not None}


def thermal():
    t = {}
    for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*"), key=lambda p: int(p.rsplit("zone", 1)[1])):
        v = read_int(z + "/temp")
        if v is not None:
            t["zone" + z.rsplit("zone", 1)[1]] = v / 1000
    # hwmon chips other than acpitz (which duplicates the thermal zones): nvme, mlx5 (one per NIC function), wifi.
    seen = {}
    for h in sorted(glob.glob("/sys/class/hwmon/hwmon*"), key=lambda p: int(p.rsplit("hwmon", 1)[1])):
        name = read(h + "/name")
        if not name or name == "acpitz":
            continue
        if name == "mlx5":  # name the NIC function by its PCI address (device link), stable across boots
            dev = os.path.basename(os.path.realpath(h + "/device"))
            nets = glob.glob(h + "/device/net/*")
            label = "nic." + (os.path.basename(nets[0]) if nets else dev)
            v = read_int(h + "/temp1_input")
            if v is not None:
                t[label] = v / 1000
            continue
        idx = seen[name] = seen.get(name, -1) + 1
        base = name + (str(idx) if idx else "")
        for inp in sorted(glob.glob(h + "/temp*_input")):
            v = read_int(inp)
            if v is None:
                continue
            lab = read(inp.replace("_input", "_label"))
            n = inp.rsplit("/", 1)[1].split("_")[0]
            t[base + "." + (lab.lower().replace(" ", "_") if lab else n)] = v / 1000
    return t


def cpu():
    line = read("/proc/stat", "").splitlines()[0].split()
    vals = [int(x) for x in line[1:]]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    freqs = [read_int(p) for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")]
    freqs = [f / 1000 for f in freqs if f]
    la = read("/proc/loadavg", "0 0 0").split()
    out = {"jiffies_total": sum(vals), "jiffies_idle": idle, "load1": float(la[0]), "load5": float(la[1]),
           "load15": float(la[2]), "cores": os.cpu_count()}
    if freqs:
        out.update(freq_min_mhz=min(freqs), freq_max_mhz=max(freqs), freq_avg_mhz=sum(freqs) / len(freqs))
    return out


def memory():
    m = {}
    for line in read("/proc/meminfo", "").splitlines():
        k, _, v = line.partition(":")
        if k in ("MemTotal", "MemAvailable", "MemFree", "Cached", "Buffers", "SwapTotal", "SwapFree", "Dirty",
                 "Shmem", "HugePages_Total", "AnonPages", "Slab", "SUnreclaim", "PageTables"):
            m[k] = int(v.split()[0]) * (1024 if "kB" in v else 1)
    return m


def disks():
    d = {}
    for mnt in MOUNTS:
        if mnt != "/" and not os.path.ismount(mnt):
            continue
        try:
            s = os.statvfs(mnt)
        except OSError:
            continue
        d[mnt] = {"total": s.f_blocks * s.f_frsize, "free": s.f_bavail * s.f_frsize}
    io = {}
    for line in read("/proc/diskstats", "").splitlines():
        f = line.split()
        if len(f) > 13 and f[2].startswith("nvme") and "p" not in f[2][4:]:
            io[f[2]] = {"read_bytes": int(f[5]) * 512, "write_bytes": int(f[9]) * 512, "busy_ms": int(f[12])}
    return d, io


def rdma():
    ports = {}
    for dev in sorted(glob.glob("/sys/class/infiniband/*")):
        p = dev + "/ports/1"
        name = os.path.basename(dev)
        nets = glob.glob(dev + "/device/net/*")
        e = {"netdev": os.path.basename(nets[0]) if nets else None,
             "state": (read(p + "/state", "") or "").split(":")[-1].strip(),
             "rate_gbps": num(read(p + "/rate", "") or "")}
        for c in IB_COUNTERS:
            e[c] = read_int(p + "/counters/" + c)
        for c in IB_HW_COUNTERS:
            v = read_int(p + "/hw_counters/" + c)
            if v is not None:
                e[c] = v
        ports[name] = e
    return ports


def netdevs():
    out = {}
    for n in sorted(os.listdir("/sys/class/net")):
        if n == "lo" or n.startswith(("veth", "br-", "docker")):
            continue
        b = "/sys/class/net/" + n
        e = {"oper": read(b + "/operstate"), "carrier": read_int(b + "/carrier"), "speed": read_int(b + "/speed")}
        for s in NET_STATS:
            e[s] = read_int(b + "/statistics/" + s)
        out[n] = e
    return out


def wifi(iface):
    if not os.path.exists("/sys/class/net/" + iface):
        return None
    out = run(["iw", "dev", iface, "link"], timeout=3) or ""
    w = {"connected": 0 if "Not connected" in out or not out else 1}
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("signal:"):
            w["signal_dbm"] = num(line.split(":", 1)[1])
        elif line.startswith("tx bitrate:"):
            w["tx_mbps"] = num(line.split(":", 1)[1])
        elif line.startswith("rx bitrate:"):
            w["rx_mbps"] = num(line.split(":", 1)[1])
    return w


def ping(addr):
    t0 = time.monotonic()
    ok = subprocess.run(["ping", "-c", "1", "-W", "1", "-q", addr], capture_output=True).returncode == 0
    return {"ok": int(ok), "ms": round((time.monotonic() - t0) * 1000, 1) if ok else None}


def docker_and_units(name_filters=("mirage-",)):
    """Containers whose names contain one of name_filters (the serving backends' rank containers), and the mirage-*
    user units."""
    c = {}
    filters = [a for f in name_filters for a in ("--filter", "name=" + f)]
    out = run(["docker", "ps", "-a"] + filters + ["--format", "{{.Names}}\t{{.State}}\t{{.Status}}"])
    for line in (out or "").splitlines():
        name, state, status = (line.split("\t") + ["", ""])[:3]
        c[name] = {"state": state, "status": status}
    u = {}
    out = run(["systemctl", "--user", "list-units", "mirage-*", "--all", "--plain", "--no-legend"])
    for line in (out or "").splitlines():
        f = line.split()
        if len(f) >= 4:
            u[f[0]] = {"active": f[2], "sub": f[3]}
    return c, u


PROC_NAMES = {"serve": "serve", "systemd-journal": "journald", "dockerd": "dockerd"}


def processes():
    """Anonymous and total resident bytes of the serving stack's processes (the rank's serve, the frontend, journald,
    dockerd), summed per name: where a slow MemAvailable drift goes."""
    out = {}
    for d in glob.glob("/proc/[0-9]*"):
        comm = (read(d + "/comm") or "").strip()
        name = PROC_NAMES.get(comm)
        if name is None and comm.startswith("ld-linux"):  # the frontend runs under its bundled loader
            name = "frontend" if "mirage-model-server" in (read(d + "/cmdline") or "") else None
        if name is None:
            continue
        st = dict(l.split(":", 1) for l in (read(d + "/status") or "").splitlines() if ":" in l)
        try:
            anon, rss = int(st["RssAnon"].split()[0]) * 1024, int(st["VmRSS"].split()[0]) * 1024
        except (KeyError, ValueError, IndexError):
            continue
        e = out.setdefault(name, {"anon": 0, "rss": 0})
        e["anon"] += anon
        e["rss"] += rss
    return out


def intake(port):
    """Established connections to the frontend port: how many hold request bytes the frontend has not read for
    30 s or more, and for how long. The frontend reads one request body at a time; an upload that stalls without
    closing keeps that turn, and every later request sits unread in its socket (seen 2026-11-06 and 2026-11-11)."""
    out = run(["ss", "-Htnoi", "state", "established", "( sport = :%d )" % port])
    if out is None:
        return None
    n = unread = 0
    oldest = 0.0
    recvq = None
    for line in out.splitlines():
        if line[:1] not in (" ", "\t"):
            f = line.split()
            recvq = int(f[0]) if f and f[0].isdigit() else None
            n += recvq is not None
        elif recvq:
            m = re.search(r"\blastrcv:(\d+)", line)
            if m and int(m.group(1)) >= 30000:
                unread += 1
                oldest = max(oldest, int(m.group(1)) / 1000)
            recvq = None
    return {"connections": n, "unread": unread, "oldest_s": oldest}


def sample(args, n):
    s = {"ts": time.time(), "host": socket.gethostname(), "uptime_s": float(read("/proc/uptime", "0 0").split()[0])}
    s["gpu"] = gpu()
    s["temps"] = thermal()
    s["cpu"] = cpu()
    s["mem"] = memory()
    s["disk"], s["diskio"] = disks()
    s["rdma"] = rdma()
    s["net"] = netdevs()
    s["wifi"] = wifi(args.wifi)
    s["peers"] = {a: ping(a) for a in args.peers}
    if args.docker_every and n % args.docker_every == 0:
        s["containers"], s["units"] = docker_and_units(args.container_filter)
        s["procs"] = processes()
    if args.frontend_port:
        s["intake"] = intake(args.frontend_port)
    return s


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--interval", type=float, default=0, help="seconds between samples; 0 = one sample")
    p.add_argument("--count", type=int, default=0, help="stop after N samples (0 = forever with --interval)")
    p.add_argument("--peers", default="", help="comma-separated ring peer addresses to ping")
    p.add_argument("--wifi", default="wlP9s9")
    p.add_argument("--docker-every", type=int, default=3)
    p.add_argument("--frontend-port", type=int, default=0, help="the frontend's port on this host (0 = not here)")
    p.add_argument("--container-filter", default="mirage-",
                   help="comma-separated container name filters (docker ps --filter name=, OR'ed)")
    a = p.parse_args()
    a.peers = [x for x in a.peers.split(",") if x]
    a.container_filter = [x for x in a.container_filter.split(",") if x] or ["mirage-"]
    n = 0
    while True:
        t0 = time.monotonic()
        sys.stdout.write(json.dumps(sample(a, n), separators=(",", ":")) + "\n")
        sys.stdout.flush()
        n += 1
        if not a.interval or (a.count and n >= a.count):
            return
        time.sleep(max(0.0, a.interval - (time.monotonic() - t0)))


if __name__ == "__main__":
    try:
        main()
    except (BrokenPipeError, KeyboardInterrupt):
        pass
