#!/usr/bin/env python3
"""Mirage GPU clock governor for DGX Spark.

Observe each ACPI zone and the GPU independently. Keep the hottest raw
reading for protection. Distinguish brief CPU peaks from GPU heating
and try a small clock increase after a stable window with GPU headroom.
Emergency readings act immediately and prevent raises for 60 s.
Incomplete readings block raises and cap the clock after 30 s.
--dry-run records decisions without setting clocks.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


class Controller:
    """The pure control logic (no I/O): feed it readings, it returns the new cap and why when the cap changes."""

    def __init__(self, ceil=2418, floor=1400, target_board=86.0, target_gpu=85.0, hyst=3.0, emerg_board=88.0,
                 emerg_gpu=90.0, period_s=30.0, step=50, big_step=100, emerg_step=200, emerg_cap=2000,
                 emerg_hold_s=60.0, sensor_fail_s=30.0, failsafe_cap=2000, trim_cooldown_s=4.5,
                 high_power_w=45.0):
        if not floor <= emerg_cap <= ceil or not floor <= failsafe_cap <= ceil:
            raise ValueError("need floor <= emerg_cap, failsafe_cap <= ceil")
        self.ceil, self.floor = int(ceil), int(floor)
        self.tb, self.tg, self.hyst = float(target_board), float(target_gpu), float(hyst)
        self.eb, self.eg = float(emerg_board), float(emerg_gpu)
        self.period_s, self.step, self.big_step = float(period_s), int(step), int(big_step)
        self.emerg_step, self.emerg_cap, self.emerg_hold_s = int(emerg_step), int(emerg_cap), float(emerg_hold_s)
        self.sensor_fail_s, self.failsafe_cap = float(sensor_fail_s), int(failsafe_cap)
        self.trim_cooldown_s = max(0.0, float(trim_cooldown_s))
        self.high_power_w = float(high_power_w)
        self.cap = self.ceil
        self.samples: list = []
        self.period_start = None
        self.hold_until = float("-inf")
        self.last_good = None
        self.next_trim = float("-inf")
        self.cool_since = None
        self.raise_step = self.step
        self.last_board = None
        self.last_trim_c = None
        self.cut_hotspot = None
        self.trial_active = False
        self.trial_ceiling = self.ceil

    def _set(self, new, reason):
        new = max(self.floor, min(self.ceil, int(new)))
        if new == self.cap:
            return None
        self.cap = new
        return new, reason

    def prepare_sample(self, seconds, board, gpu, power_w=None):
        if (board is not None and board >= self.eb - 1) or (gpu is not None and gpu >= self.eg - 1):
            return min(seconds, 0.5)
        # Accelerate before the next five-second interval could cross the
        # early trim threshold. A transient sensor miss or sustained GPU power
        # draw also keeps polling at <= 1.0 s.
        if (self.cap < self.ceil or board is None or board >= self.tb - 6
                or gpu is None or gpu >= self.tg - 5
                or (power_w is not None and power_w >= self.high_power_w)
                or (self.last_board is not None and board - self.last_board >= 2)):
            seconds = min(seconds, 1.0)
        return seconds

    def needs_early_wakeup(self, board, interval=5.0):
        """Return True if a lightweight sysfs peek during sleep warrants waking earlier than `interval`."""
        if board is None:
            return True
        if board >= self.eb - 1:
            return True
        if self.last_board is not None and board - self.last_board >= 2.0:
            return True
        if interval > 1.0 and board >= self.tb - 6:
            return True
        return False

    def _cut(self, t, new, board, hotspot, reason):
        if self.trial_active:
            # Thermal lag can exceed one averaging window. Do not keep
            # probing a rejected clock until sustained cooling releases it.
            self.trial_ceiling = max(self.floor, new)
            self.trial_active = False
            self.hold_until = max(self.hold_until, t + self.emerg_hold_s)
        self.last_trim_c, self.cut_hotspot = board, hotspot
        self.next_trim = t + self.trim_cooldown_s
        self.samples, self.period_start = [], t
        return self._set(new, reason)

    def update(self, t, board, gpu, *, reading=None):
        """The legacy board value is the maximum over all ACPI zones."""
        complete = board is not None and gpu is not None and (reading is None or reading["zones_complete"])
        gap = self.last_good is not None and t - self.last_good > 5.5
        hotspot = reading.get("gpu_hotspot_c") if reading else None
        cpu_peak = (complete and hotspot is not None and reading["cpu_c"] == board
                    and hotspot <= self.tb - self.hyst and gpu <= self.tg - self.hyst)
        previous = self.last_board
        if board is not None:
            self.last_board = board
        if complete or self.last_good is None:
            self.last_good = t
        cold = (complete and self.cap < self.ceil and t >= self.hold_until
                and board <= self.tb - 6 and gpu <= self.tg - 6)
        if not cold or gap:
            self.cool_since, self.raise_step = None, self.step
        if cold and self.cool_since is None:
            self.cool_since = t

        # Raw emergency checks always precede filtering, including on partial reads.
        if (board is not None and board >= self.eb) or (gpu is not None and gpu >= self.eg):
            self.hold_until = t + self.emerg_hold_s
            severe = ((board is not None and board >= self.eb + 1.0)
                      or (gpu is not None and gpu >= self.eg + 2.0))
            target_cap = self.floor if severe else min(self.cap - self.emerg_step, self.emerg_cap)
            return self._cut(t, target_cap, None, None,
                             "EMERGENCY board %s C / GPU %s C (limits %g / %g)" % (board, gpu, self.eb, self.eg))
        if not complete and t - self.last_good >= self.sensor_fail_s and self.cap > self.failsafe_cap:
            return self._set(self.failsafe_cap, "incomplete readings for %.0f s: fail-safe cap" % (t - self.last_good))

        # Confirm a brief CPU peak only if both GPU sensors have headroom.
        # If neither sensor is heating after the cut, don't let successive
        # averaging windows push a CPU plateau to the GPU floor.
        if gap or not complete or board < self.tb - 0.5:
            self.last_trim_c = self.cut_hotspot = None
        threshold = self.tb - 0.5 if self.cap > self.emerg_cap else self.tb
        confirm = (cpu_peak and not gap and previous is not None
                   and previous < threshold <= board < min(self.tb + 0.5, self.eb - 1))
        plateau = (cpu_peak and self.cut_hotspot is not None and hotspot < self.cut_hotspot + 0.3
                   and board < min(self.tb + 0.5, self.last_trim_c + 0.3, self.eb - 1))
        rising = board is not None and (previous is None or board > previous)
        # A warmer sample near the limit may only be a rebound. A second
        # early cut requires net heating since the last one, even at 2 Hz.
        # The hard emergency checks above remain unconditional.
        net_rise = board is not None and (self.last_trim_c is None or board >= self.last_trim_c + 0.3)
        urgent = (rising and net_rise and previous is not None and board >= self.tb
                  and (board >= self.eb - 1 or board - previous >= 0.5))
        if board is not None and not confirm and not plateau and (t >= self.next_trim or urgent):
            new = self.cap
            if self.cap > self.emerg_cap and (board >= self.tb or (rising and board >= threshold)):
                new = max(self.emerg_cap, self.cap - self.big_step)
            elif (self.cap <= self.emerg_cap and board >= self.tb
                  and (self.last_trim_c is None or (rising and net_rise))):
                new = max(self.floor, self.cap - self.step)
            if new < self.cap:
                return self._cut(t, new, board, hotspot if cpu_peak else None,
                                 "early trim at peak %.1f C (target %.1f C)" % (board, self.tb))
        if cold and t - self.cool_since >= 10:
            self.trial_active, self.trial_ceiling = False, self.ceil
            step = self.raise_step
            self.raise_step = min(self.emerg_step, step + self.step)
            self.cool_since = self.period_start = t
            self.samples = []
            return self._set(self.cap + step, "cool for 10 s -> +%d MHz" % step)
        if self.period_start is None:
            self.period_start = t
        self.samples.append((board, gpu, complete and not gap, cpu_peak))
        if t - self.period_start < self.period_s:
            return None
        window = self.samples
        self.samples, self.period_start = [], t
        bs = [s[0] for s in window if s[0] is not None]
        gs = [s[1] for s in window if s[1] is not None]
        b = sum(bs) / len(bs) if bs else None
        g = sum(gs) / len(gs) if gs else None
        what = "%.0f s averages peak %s C / GPU %s C" % (
            self.period_s, "%.1f" % b if b is not None else "-", "%.1f" % g if g is not None else "-")
        if (b is not None and b >= self.tb and not plateau) or (g is not None and g >= self.tg):
            severe = (b is not None and b >= self.tb + 2) or (g is not None and g >= self.tg + 2)
            step = self.big_step if severe else self.step
            return self._cut(t, self.cap - step, board, hotspot if cpu_peak else None,
                             "%s: hot -> -%d MHz" % (what, step))
        if self.cap == self.ceil or t < self.hold_until or not all(s[2] for s in window):
            return None
        if max(b, board) <= self.tb - self.hyst and max(g, gpu) <= self.tg - self.hyst:
            self.trial_active, self.trial_ceiling = False, self.ceil
            self.cool_since = None
            return self._set(self.cap + self.step, "%s: cool -> +%d MHz" % (what, self.step))
        # Probe once per stable window. A hot rebound inhibits further trials.
        third = max(1, len(bs) // 3)
        if (self.cap < self.trial_ceiling and all(s[3] for s in window) and max(bs) <= self.tb - 1
                and sum(bs[-third:]) <= sum(bs[:third]) + 0.2 * third):
            self.trial_active = True
            return self._set(min(self.cap + self.step, self.trial_ceiling),
                             "%s: stable CPU peak -> trial +%d MHz" % (what, self.step))
        return None


# ---- the machine

CPU_ZONES = {"TS0E", "TS0P", "TS1E", "TS1P"}
SPARK_ZONES = CPU_ZONES | {"TSOC", "TGPU", "TUNC"}


def thermal_reading(root=Path("/sys/class/thermal")):
    # Firmware assigns zone numbers. Identify the sensors by ACPI path instead.
    zones = {}
    complete = True
    for zone in root.glob("thermal_zone*"):
        try:
            value = int((zone / "temp").read_text()) / 1000.0
        except (OSError, ValueError):
            complete = False
            continue
        try:
            name = (zone / "device/path").read_text().strip().split(".")[-1]
        except OSError:
            name = zone.name
        zones[name] = max(value, zones.get(name, value))
    peak = max(zones.values(), default=None)
    return dict(board_c=peak, zones_c=zones, hottest=sorted(k for k, v in zones.items() if v == peak),
                cpu_c=max((zones[k] for k in CPU_ZONES if k in zones), default=None),
                soc_c=zones.get("TSOC"), gpu_hotspot_c=zones.get("TGPU"),
                zones_complete=complete and SPARK_ZONES.issubset(zones))


def gpu_reading():
    """(temperature C, SM clock MHz, power W) or Nones."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,power.draw",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        t, c, p = [x.strip() for x in out.splitlines()[0].split(",")[:3]]
        return float(t), float(c), (float(p) if p not in ("[N/A]", "N/A", "") else None)
    except Exception:  # noqa: BLE001 -- unreadable is a reading of None, handled by the fail-safe
        return None, None, None


def lock_clock(mhz, dry):
    if dry:
        return True
    try:
        r = subprocess.run(["nvidia-smi", "-lgc", "%d,%d" % (mhz, mhz)], capture_output=True, text=True, timeout=5)
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def log(msg):
    print("%s %s" % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), msg), flush=True)


def watch_sleep(ctl, interval, mono_start, *, watch_s=0.5, read_thermal=thermal_reading,
                sleep_fn=time.sleep, mono_fn=time.monotonic):
    """Sleep up to `interval`, waking early via cheap sysfs peeks on sudden thermal ramps."""
    deadline = mono_start + max(0.5, float(interval))
    if watch_s is None or watch_s <= 0 or interval <= watch_s:
        sleep_fn(max(0.05, deadline - mono_fn()))
        return False
    slept_once = False
    while True:
        now = mono_fn()
        remaining = deadline - now
        if slept_once and remaining <= 0.05:
            return False
        chunk = max(0.05, min(remaining, float(watch_s)))
        sleep_fn(chunk)
        slept_once = True
        after = mono_fn()
        # Preserve single-sleep loop semantics if time.sleep is mocked without advancing monotonic time.
        if after - now < chunk * 0.1:
            return False
        if deadline - after <= 0.05:
            return False
        peek = read_thermal()
        if not isinstance(peek, dict) or peek.get("zones_complete") is False:
            return True
        if ctl.needs_early_wakeup(peek.get("board_c"), interval=interval):
            return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ceil", type=int, default=2418)
    ap.add_argument("--floor", type=int, default=1400)
    ap.add_argument("--target-board", type=float, default=86.0)
    ap.add_argument("--target-gpu", type=float, default=85.0)
    ap.add_argument("--emerg-board", type=float, default=88.0)
    ap.add_argument("--emerg-gpu", type=float, default=90.0)
    ap.add_argument("--sample-s", type=float, default=5.0)
    ap.add_argument("--watch-s", type=float, default=0.5)
    ap.add_argument("--high-power-w", type=float, default=45.0)
    ap.add_argument("--period-s", type=float, default=30.0)
    ap.add_argument("--state-file")
    ap.add_argument("--dry-run", action="store_true", help="decide and log, never touch the clock")
    ap.add_argument("--once", action="store_true", help="print one reading and exit")
    a = ap.parse_args(argv)
    if not a.state_file and not a.dry_run:
        a.state_file = "/run/mirage-thermal-governor.json"
    ctl = Controller(ceil=a.ceil, floor=a.floor, target_board=a.target_board, target_gpu=a.target_gpu,
                     emerg_board=a.emerg_board, emerg_gpu=a.emerg_gpu, period_s=a.period_s,
                     trim_cooldown_s=max(4.5, a.sample_s - 0.5), high_power_w=a.high_power_w)
    if a.once:
        g, c, p = gpu_reading()
        print(json.dumps({**thermal_reading(), "gpu_c": g, "sm_mhz": c, "power_w": p}))
        return 0

    def stop(signum, frame):
        log("signal %d: lock back to the ceiling %d MHz%s" % (signum, a.ceil, " (dry run: untouched)" if a.dry_run else ""))
        lock_clock(a.ceil, a.dry_run)
        sys.exit(0)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    ok = False
    log("start: ceiling %d, floor %d MHz; targets ACPI %g / GPU %g C, emergency %g / %g C; %s" % (
        a.ceil, a.floor, a.target_board, a.target_gpu, a.emerg_board, a.emerg_gpu,
        "DRY RUN" if a.dry_run else "active"))
    last_change, reason = None, "start"
    woke_early = False
    next_log = time.monotonic() + 300
    while True:
        mono = time.monotonic()
        now = time.time()
        reading = thermal_reading()
        b = reading["board_c"]
        g, c, p = gpu_reading()
        interval = ctl.prepare_sample(a.sample_s, b, g, power_w=p)
        r = ctl.update(mono, b, g, reading=reading)
        if ctl.cap < ctl.ceil:
            interval = min(interval, 1.0)
        if r or not ok:
            if r:
                reason = r[1]
            ok = lock_clock(ctl.cap, a.dry_run)
            last_change = now
            log("cap %d MHz%s -- %s (peak %s C %s, GPU %s C, SM %s MHz, %s W)" % (
                ctl.cap, "" if ok else " (the lock FAILED)", reason, b, "/".join(reading.get("hottest", [])), g, c, p))
        if mono >= next_log:
            next_log = mono + 300
            log("status: cap %d MHz, peak %s C, GPU %s C, SM %s MHz, %s W" % (ctl.cap, b, g, c, p))
        try:
            if a.state_file:
                tmp = a.state_file + ".tmp"
                with open(tmp, "w") as f:
                    json.dump({**reading, "ts": now, "cap_mhz": ctl.cap, "ceil_mhz": a.ceil, "gpu_c": g, "sm_mhz": c,
                               "target_board": ctl.tb, "emerg_board": ctl.eb, "sample_s": interval,
                               "watch_s": a.watch_s, "early_wakeup": woke_early,
                               "hold_s": max(0, ctl.hold_until - mono), "trial_active": ctl.trial_active,
                               "lock_ok": ok, "power_w": p, "last_change": last_change,
                               "reason": reason, "dry_run": a.dry_run}, f)
                os.replace(tmp, a.state_file)
        except OSError:
            pass
        woke_early = watch_sleep(ctl, interval, mono, watch_s=a.watch_s,
                                 read_thermal=thermal_reading, sleep_fn=time.sleep, mono_fn=time.monotonic)


if __name__ == "__main__":
    sys.exit(main())
