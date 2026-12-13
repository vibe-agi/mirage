#!/usr/bin/env python3
"""The governor's control logic against a thermal model of a DGX Spark, fitted to the cluster's 2026-11-20 data:
idle ~70 C board at ~15 W; a sustained 1M-token prefill at 2418 MHz -> ~75 W and ~94 C board (GPU ~8 C lower), time
constant ~5 min. Run: python3 test_governor.py"""
import importlib.util
import os
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("gov", os.path.join(HERE, "mirage-thermal-governor.py"))
gov = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gov)


class Spark:
    """First-order thermal model: dT/dt = (P(f, load) - (T - T0) / R) / C with P = P_IDLE + P_LOAD * load * (f / 2418)^2."""

    def __init__(self, t0=70.0, r=0.4, tau_s=300.0, p_idle=15.0, p_load=60.0, start=None):
        self.t0, self.r, self.c = t0, r, tau_s / r
        self.p_idle, self.p_load = p_idle, p_load
        self.board = t0 if start is None else start

    def step(self, dt, mhz, load):
        p = self.p_idle + self.p_load * load * (mhz / 2418.0) ** 2
        self.board += dt * (p - (self.board - (self.t0 - self.p_idle * self.r)) / self.r) / self.c   # ambient = t0 - P_idle R

    @property
    def gpu(self):
        return self.board - 8.0


def run(ctl, spark, load_fn, minutes, dt=5.0, t_start=0.0):
    t, peak, changes, trace = t_start, 0.0, 0, []
    for _ in range(int(minutes * 60 / dt)):
        spark.step(dt, ctl.cap, load_fn(t))
        t += dt
        r = ctl.update(t, round(spark.board, 1), round(spark.gpu, 1))
        if r:
            changes += 1
        peak = max(peak, spark.board)
        trace.append((t, spark.board, ctl.cap))
    return t, peak, changes, trace


class Model(unittest.TestCase):
    def test_model_matches_the_cluster(self):
        s = Spark(start=75.0)
        for _ in range(int(3600 / 5)):
            s.step(5.0, 2418, 1.0)
        self.assertAlmostEqual(s.board, 94.0, delta=0.5)   # the 1M fill at 2418 MHz: ~94 C board
        s2 = Spark()
        for _ in range(int(3600 / 5)):
            s2.step(5.0, 2418, 0.0)
        self.assertAlmostEqual(s2.board, 70.0, delta=0.5)  # idle


class Governor(unittest.TestCase):
    def test_kimi_profile_switch_preserves_cooldown_and_stricter_limits(self):
        ctl = gov.Controller()
        args = SimpleNamespace(sample_s=5.0, target_board=89.0, emerg_board=93.0)
        self.assertEqual(gov.workload_profile(ctl, args, True), 1)
        self.assertEqual((ctl.tb, ctl.eb, ctl.trim_cooldown_s), (86, 88, 0.5))
        self.assertLessEqual(ctl.update(10, 88, 67)[0], 2000)
        hold = ctl.hold_until
        self.assertEqual(gov.workload_profile(ctl, args, False), 5)
        self.assertEqual((ctl.tb, ctl.eb, ctl.trim_cooldown_s), (89, 93, 4.5))
        self.assertEqual(ctl.hold_until, hold)
        args.sample_s, args.target_board, args.emerg_board = 0.7, 84.0, 87.0
        self.assertEqual(gov.workload_profile(ctl, args, True), 0.7)
        self.assertEqual((ctl.tb, ctl.eb), (84, 87))

    def test_kimi_worker_disappears_or_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "123" / "comm"
            f.parent.mkdir()
            for name in ("k31_stage", "k31_stage_tensor"[:15]):
                f.write_text(name + "\n")
                self.assertEqual(gov.kimi_worker(proc=tmp), str(f))
            f.write_text("glm_engine\n")
            self.assertIsNone(gov.kimi_worker(str(f), tmp))
            f.unlink()
            self.assertIsNone(gov.kimi_worker(str(f), tmp))


    def test_long_fill_stays_below_the_limits(self):
        ctl, s = gov.Controller(), Spark(start=75.0)
        t, peak, changes, trace = run(ctl, s, lambda t: 1.0, 60)
        self.assertLessEqual(peak, ctl.tb, "peak %.1f C" % peak)
        self.assertLess(peak, ctl.eb, "never reaches the emergency limit")
        self.assertTrue(2000 <= ctl.cap <= 2300, "settles at %d MHz" % ctl.cap)
        late = [b for (tt, b, c) in trace if tt > 1800]
        self.assertLess(max(late) - min(late), 2.5, "steady within ~2 C in the second half hour")

    def test_board_rise_between_decisions(self):
        ctl = gov.Controller()
        ctl.update(0, 82.0, 72.0)
        self.assertIsNone(ctl.update(5, 88.0, 77.0))
        self.assertEqual(ctl.update(10, 88.6, 77.0)[0], 2318)
        self.assertIsNone(ctl.update(11, 88.7, 77.0))
        self.assertEqual(len(ctl.samples), 1, "cooldown still records temperature samples")
        self.assertIsNone(ctl.update(15, 88.7, 77.0))
        self.assertIsNone(ctl.update(20, 88.6, 77.0))
        self.assertEqual(ctl.update(25, 89.0, 78.0)[0], 2218)
        self.assertLessEqual(ctl.update(26, 93.0, 80.0)[0], 2000)

    def test_early_trim_survives_subsecond_wakeup_jitter_and_board_none(self):
        ctl = gov.Controller()
        ctl.update(0.0, 82.0, 72.0)
        self.assertEqual(ctl.update(5.0, 89.1, 77.0)[0], 2318)
        # 4.95 s later (slightly early sleep wakeup): must NOT miss the 5 s trim slot.
        self.assertEqual(ctl.update(9.95, 89.4, 77.5)[0], 2218)
        # Transient None reading must preserve last valid board so falling temp is not marked rising.
        ctl2 = gov.Controller()
        ctl2.update(0.0, 88.9, 77.0)
        self.assertIsNone(ctl2.update(5.0, None, 77.0))
        self.assertIsNone(ctl2.update(10.0, 88.6, 77.0), "falling board after None glitch must not early-trim")

    def test_gives_the_clock_back_after_the_load(self):
        ctl, s = gov.Controller(), Spark(start=75.0)
        t, _, _, _ = run(ctl, s, lambda t: 1.0, 60)
        self.assertLess(ctl.cap, 2418)
        t, _, _, _ = run(ctl, s, lambda t: 0.0, 25, t_start=t)
        self.assertEqual(ctl.cap, 2418)

    def test_normal_use_keeps_full_speed(self):
        ctl, s = gov.Controller(), Spark()
        bursts = lambda t: 1.0 if (t % 600) < 60 else 0.1     # a 1-min burst every 10 min (chat / short prompts)
        _, peak, changes, _ = run(ctl, s, bursts, 120)
        self.assertEqual(changes, 0, "no cap change in normal use (peak %.1f C)" % peak)
        self.assertEqual(ctl.cap, 2418)

    def test_starting_hot(self):                                  # back-to-back windows
        ctl, s = gov.Controller(), Spark(start=92.5)
        _, peak, _, _ = run(ctl, s, lambda t: 1.0, 45)
        self.assertLess(peak, 93.5, "peak %.1f C" % peak)

    def test_emergency_acts_at_once_and_holds(self):
        ctl = gov.Controller()
        r = ctl.update(0.0, 94.0, 80.0)
        self.assertIsNotNone(r)
        self.assertLessEqual(ctl.cap, 2000)
        self.assertIn("EMERGENCY", r[1])
        cap = ctl.cap
        for i in range(1, 12):                                     # cool readings inside the 60 s hold: no raise
            ctl.update(5.0 * i, 80.0, 70.0)
        self.assertEqual(ctl.cap, cap)
        for i in range(12, 40):
            ctl.update(5.0 * i, 80.0, 70.0)
        self.assertGreater(ctl.cap, cap)

    def test_gpu_alone_can_drive_it(self):
        ctl = gov.Controller()
        for i in range(1, 13):
            ctl.update(5.0 * i, 80.0, 88.0)
        self.assertLess(ctl.cap, 2418)

    def test_sensor_failure_fails_safe(self):
        ctl = gov.Controller()
        ctl.update(0.0, 80.0, 70.0)
        for i in range(1, 6):
            self.assertIsNone(ctl.update(5.0 * i, None, None))
        r = ctl.update(30.0, None, None)
        self.assertIsNotNone(r)
        self.assertEqual(ctl.cap, ctl.failsafe_cap)

    def test_clamps(self):
        ctl = gov.Controller(floor=1400)
        for i in range(1, 400):
            ctl.update(5.0 * i, 92.0, 80.0)
        self.assertEqual(ctl.cap, 1400)
        for i in range(400, 2000):
            ctl.update(5.0 * i, 60.0, 50.0)
        self.assertEqual(ctl.cap, 2418)

    def test_no_flapping_in_the_dead_band(self):
        ctl = gov.Controller()
        changes = 0
        for i in range(1, 720):                                   # an hour between target - hyst and target
            b = 87.0 + (1.0 if i % 2 else -0.5)
            if ctl.update(5.0 * i, b, b - 8.0):
                changes += 1
        self.assertEqual(changes, 0)

    def test_bad_config(self):
        with self.assertRaises(ValueError):
            gov.Controller(floor=2100, emerg_cap=2000)


if __name__ == "__main__":
    unittest.main(verbosity=1)
