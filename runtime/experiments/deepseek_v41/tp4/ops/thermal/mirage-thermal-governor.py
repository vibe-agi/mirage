#!/usr/bin/env python3
"""Mirage thermal governor: one per DGX Spark. Caps the GPU clock from the board / GPU temperature so the machine never
reaches its heat limits, and gives the clock back as soon as it has cooled (asked for 2026-11-20, after node-1
powered itself off after 13 min at 93-95 C board under a sustained 1M-token prefill).

Why a cap is enough: the four Sparks run TP4 in lockstep, so the slowest rank sets the pace. Capping the hot machine
costs only what keeping it safe needs; the others then wait a little more and cool too. The clock never changes an
output (the engine's kernels are deterministic), only speed. Decode is memory-bound, so a cap costs it little; long
prefills are compute-bound, which is where the heat comes from and where the cap acts.

Control (every SAMPLE_S, default 5 s, a reading; every PERIOD_S, default 30 s, a decision on that period's averages):
  board = the hottest ACPI thermal zone, gpu = nvidia-smi temperature.gpu
  emergency (on any single reading): board >= EMERG_BOARD (93) or gpu >= EMERG_GPU (90)
      -> cap = max(FLOOR, min(cap - EMERG_STEP, EMERG_CAP))   (at once), no raise for EMERG_HOLD_S (60 s)
  board rising within 0.5 C of target or above target: trim BIG_STEP at most once per 5 s, down to EMERG_CAP.
  period averages: board >= TARGET_BOARD + 2 or gpu >= TARGET_GPU + 2 -> cap -= BIG_STEP (100)
                   board >= TARGET_BOARD (89) or gpu >= TARGET_GPU (85) -> cap -= STEP (50)
                   both <= target - HYST (3)                           -> cap += STEP   (back toward CEIL)
                   otherwise                                           -> hold
  the cap stays in [FLOOR, CEIL]; it is applied with `nvidia-smi -lgc cap,cap` only when it changes.
Fail-safes: no temperature readable for SENSOR_FAIL_S (30 s) -> cap = min(cap, FAILSAFE_CAP); on SIGTERM / SIGINT the
lock goes back to CEIL (the unit's ExecStopPost does the same if the process dies); --dry-run decides and logs but never
touches the clock. State: STATE_FILE (JSON, rewritten every reading) for the monitor; every change is logged (journal).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import signal
import subprocess
import sys
import time


class Controller:
    """The pure control logic (no I/O): feed it readings, it returns the new cap and why when the cap changes."""

    def __init__(self, ceil=2418, floor=1400, target_board=89.0, target_gpu=85.0, hyst=3.0, emerg_board=93.0,
                 emerg_gpu=90.0, period_s=30.0, step=50, big_step=100, emerg_step=200, emerg_cap=2000,
                 emerg_hold_s=60.0, sensor_fail_s=30.0, failsafe_cap=2000, trim_cooldown_s=4.5):
        if not floor <= emerg_cap <= ceil or not floor <= failsafe_cap <= ceil:
            raise ValueError("need floor <= emerg_cap, failsafe_cap <= ceil")
        self.ceil, self.floor = int(ceil), int(floor)
        self.tb, self.tg, self.hyst = float(target_board), float(target_gpu), float(hyst)
        self.eb, self.eg = float(emerg_board), float(emerg_gpu)
        self.period_s, self.step, self.big_step = float(period_s), int(step), int(big_step)
        self.emerg_step, self.emerg_cap, self.emerg_hold_s = int(emerg_step), int(emerg_cap), float(emerg_hold_s)
        self.sensor_fail_s, self.failsafe_cap = float(sensor_fail_s), int(failsafe_cap)
        self.trim_cooldown_s = max(0.0, float(trim_cooldown_s))
        self.cap = self.ceil
        self.samples: list = []
        self.period_start = None
        self.hold_until = float("-inf")
        self.last_good = None
        self.next_trim = float("-inf")
        self.last_board = None

    def _set(self, new, reason):
        new = max(self.floor, min(self.ceil, int(new)))
        if new == self.cap:
            return None
        self.cap = new
        return new, reason

    def update(self, t, board, gpu):
        """One reading at time t (seconds); board / gpu in C or None when unreadable."""
        previous = self.last_board
        if board is not None:
            self.last_board = board
        if board is not None or gpu is not None:
            self.last_good = t
        elif self.last_good is None:
            self.last_good = t
        if board is None and gpu is None:
            if t - self.last_good >= self.sensor_fail_s and self.cap > self.failsafe_cap:
                return self._set(self.failsafe_cap, "no temperature readable for %.0f s: fail-safe cap" % (t - self.last_good))
            return None
        if (board is not None and board >= self.eb) or (gpu is not None and gpu >= self.eg):
            self.hold_until = t + self.emerg_hold_s
            self.samples, self.period_start = [], t
            return self._set(min(self.cap - self.emerg_step, self.emerg_cap),
                             "EMERGENCY board %s C / GPU %s C (limits %g / %g)" % (board, gpu, self.eb, self.eg))
        # A long prefill can cross the target before the 30 s average catches
        # up. Below the emergency cap, leave sustained heat to the normal loop.
        rising = board is not None and (previous is None or board > previous)
        if (board is not None and self.cap > self.emerg_cap
                and (board >= self.tb or (rising and board >= self.tb - 0.5))):
            if t >= self.next_trim:
                self.next_trim = t + self.trim_cooldown_s
                self.samples, self.period_start = [], t
                return self._set(max(self.emerg_cap, self.cap - self.big_step),
                                 "early trim at board %.1f C (target %.1f C)" % (board, self.tb))
        if self.period_start is None:
            self.period_start = t
        self.samples.append((board, gpu))
        if t - self.period_start < self.period_s:
            return None
        bs = [b for b, _ in self.samples if b is not None]
        gs = [g for _, g in self.samples if g is not None]
        b = sum(bs) / len(bs) if bs else None
        g = sum(gs) / len(gs) if gs else None
        self.samples, self.period_start = [], t
        what = "%.0f s averages board %s C / GPU %s C" % (
            self.period_s, "%.1f" % b if b is not None else "-", "%.1f" % g if g is not None else "-")
        if (b is not None and b >= self.tb + 2) or (g is not None and g >= self.tg + 2):
            return self._set(self.cap - self.big_step, "%s: >= target + 2 -> -%d MHz" % (what, self.big_step))
        if (b is not None and b >= self.tb) or (g is not None and g >= self.tg):
            return self._set(self.cap - self.step, "%s: >= target -> -%d MHz" % (what, self.step))
        cool = (b is None or b <= self.tb - self.hyst) and (g is None or g <= self.tg - self.hyst)
        if cool and t >= self.hold_until and self.cap < self.ceil:
            return self._set(self.cap + self.step, "%s: cool -> +%d MHz" % (what, self.step))
        return None


# ---- the machine

def board_temp():
    vals = []
    for z in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            vals.append(int(open(z).read().strip()) / 1000.0)
        except (OSError, ValueError):
            pass
    return max(vals) if vals else None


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
    r = subprocess.run(["nvidia-smi", "-lgc", "%d,%d" % (mhz, mhz)], capture_output=True, text=True, timeout=20)
    return r.returncode == 0


def log(msg):
    print("%s %s" % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), msg), flush=True)


def kimi_worker(previous=None, proc="/proc"):
    """Recognize the two K3 workers (Linux comm is at most 15 bytes)."""
    def active(path):
        try:
            with open(path, "rb") as f:
                return f.read(32).strip() in (b"k31_stage", b"k31_stage_tenso")
        except OSError:
            return False

    if previous and active(previous):
        return previous
    return next((p for p in glob.iglob(os.path.join(proc, "[0-9]*", "comm")) if active(p)), None)


def workload_profile(ctl, args, kimi):
    # Long, fully occupied Kimi stages crossed the board target between
    # five-second samples. Retain any stricter operator limits and hold time.
    period = min(args.sample_s, 1.0) if kimi else args.sample_s
    ctl.tb = min(args.target_board, 86.0) if kimi else args.target_board
    ctl.eb = min(args.emerg_board, 88.0) if kimi else args.emerg_board
    ctl.trim_cooldown_s = max(0.0, period - 0.5)
    return period


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ceil", type=int, default=2418)
    ap.add_argument("--floor", type=int, default=1400)
    ap.add_argument("--target-board", type=float, default=89.0)
    ap.add_argument("--target-gpu", type=float, default=85.0)
    ap.add_argument("--emerg-board", type=float, default=93.0)
    ap.add_argument("--emerg-gpu", type=float, default=90.0)
    ap.add_argument("--sample-s", type=float, default=5.0)
    ap.add_argument("--period-s", type=float, default=30.0)
    ap.add_argument("--state-file", default="/run/mirage-thermal-governor.json")
    ap.add_argument("--dry-run", action="store_true", help="decide and log, never touch the clock")
    ap.add_argument("--once", action="store_true", help="print one reading and exit")
    a = ap.parse_args(argv)
    ctl = Controller(ceil=a.ceil, floor=a.floor, target_board=a.target_board, target_gpu=a.target_gpu,
                     emerg_board=a.emerg_board, emerg_gpu=a.emerg_gpu, period_s=a.period_s,
                     trim_cooldown_s=max(0.0, a.sample_s - 0.5))
    if a.once:
        g, c, p = gpu_reading()
        print(json.dumps({"board_c": board_temp(), "gpu_c": g, "sm_mhz": c, "power_w": p}))
        return 0

    def stop(signum, frame):
        log("signal %d: lock back to the ceiling %d MHz%s" % (signum, a.ceil, " (dry run: untouched)" if a.dry_run else ""))
        lock_clock(a.ceil, a.dry_run)
        sys.exit(0)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    ok = lock_clock(ctl.cap, a.dry_run)
    log("start: ceiling %d, floor %d MHz; targets board %g / GPU %g C, emergency %g / %g C; %s%s" % (
        a.ceil, a.floor, a.target_board, a.target_gpu, a.emerg_board, a.emerg_gpu,
        "DRY RUN" if a.dry_run else "locked %d MHz" % ctl.cap, "" if ok else " (the lock FAILED)"))
    last_change, reason = None, "start"
    worker = None
    next_log = time.monotonic() + 300
    while True:
        mono = time.monotonic()
        now = time.time()
        worker = kimi_worker(worker)
        interval = workload_profile(ctl, a, worker is not None)
        b = board_temp()
        g, c, p = gpu_reading()
        r = ctl.update(mono, b, g)
        if r:
            new, reason = r
            ok = lock_clock(new, a.dry_run)
            last_change = now
            log("cap %d MHz%s -- %s (board %s C, GPU %s C, SM %s MHz, %s W)" % (
                new, "" if ok else " (the lock FAILED)", reason, b, g, c, p))
        if mono >= next_log:
            next_log = mono + 300
            log("status: cap %d MHz, board %s C, GPU %s C, SM %s MHz, %s W" % (ctl.cap, b, g, c, p))
        try:
            tmp = a.state_file + ".tmp"
            with open(tmp, "w") as f:
                json.dump({"ts": now, "cap_mhz": ctl.cap, "ceil_mhz": a.ceil, "board_c": b, "gpu_c": g, "sm_mhz": c,
                           "kimi": bool(worker), "target_board": ctl.tb, "emerg_board": ctl.eb, "sample_s": interval,
                           "power_w": p, "last_change": last_change, "reason": reason, "dry_run": a.dry_run}, f)
            os.replace(tmp, a.state_file)
        except OSError:
            pass
        time.sleep(max(0.5, interval - (time.monotonic() - mono)))


if __name__ == "__main__":
    sys.exit(main())
