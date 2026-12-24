#!/usr/bin/env python3
"""The governor's control logic against a thermal model of a DGX Spark, fitted to the cluster's 2026-11-20 data:
idle ~70 C board at ~15 W; a sustained 1M-token prefill at 2418 MHz -> ~75 W and ~94 C board (GPU ~8 C lower), time
constant ~5 min. Run: python3 test_governor.py"""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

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


def run(ctl, spark, load_fn, minutes, t_start=0.0):
    t, peak, changes, trace = t_start, 0.0, 0, []
    dt = 5.0
    while t < t_start + minutes * 60:
        spark.step(dt, ctl.cap, load_fn(t))
        t += dt
        b, g = round(spark.board, 1), round(spark.gpu, 1)
        dt = ctl.prepare_sample(5.0, b, g)
        r = ctl.update(t, b, g)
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
    def test_half_second_jitter_near_emergency_does_not_bypass_cooldown(self):
        ctl = gov.Controller()
        ctl.cap = 2000
        for i, b in enumerate((86.4, 87.3, 87.4, 87.5, 87.2, 87.3, 87.2, 87.4, 87.3, 87.5)):
            ctl.prepare_sample(5, b, 74)
            self.cpu_sample(ctl, i / 2, b, 79)
        self.assertEqual(ctl.cap, 1900)
        # A real further climb and an emergency must still act without waiting.
        self.assertEqual(self.cpu_sample(ctl, 5, 87.7, 79)[0], 1850)
        self.assertEqual(self.cpu_sample(ctl, 5.5, 88, 79)[0], 1650)
        self.assertEqual(ctl.hold_until, 65.5)

    def test_rapid_rebound_to_same_temperature_is_not_a_new_rise(self):
        ctl = gov.Controller()
        ctl.cap = 2000
        for i, b in enumerate((85.2, 86.8, 86.2, 86.8, 86.2, 86.8)):
            self.cpu_sample(ctl, i, b, 77)
        self.assertEqual(ctl.cap, 1950)
        self.assertEqual(ctl.update(6, 86.8, 90)[0], 1750)

    def test_failed_clock_write_is_visible_and_retried(self):
        reading = dict(board_c=75.0, cpu_c=75.0, gpu_hotspot_c=72.0, zones_complete=True)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "sample.json"
            states = []

            def observe(_):
                states.append(json.loads(path.read_text()))
                if len(states) == 2:
                    raise StopIteration

            with patch.object(gov.signal, "signal"), patch.object(gov, "thermal_reading", return_value=reading), \
                    patch.object(gov, "gpu_reading", return_value=(70, 2000, 25)), \
                    patch.object(gov, "lock_clock", side_effect=[False, True]), \
                    patch.object(gov.time, "sleep", side_effect=observe), self.assertRaises(StopIteration):
                gov.main(["--state-file", str(path)])
            self.assertEqual([s["lock_ok"] for s in states], [False, True])
            self.assertFalse(states[-1]["trial_active"])

    def test_partial_telemetry_prevents_recovery_and_fails_safe(self):
        ctl = gov.Controller()
        for t in range(65):
            self.cpu_sample(ctl, t, 65, 63, complete=False)
        self.assertEqual(ctl.cap, 2000)
        self.assertIn("EMERGENCY", self.cpu_sample(ctl, 65, 88, 78, complete=False)[1])

    def cpu_sample(self, ctl, t, temp, hotspot=75, complete=True):
        reading = dict(cpu_c=temp, gpu_hotspot_c=hotspot, zones_complete=complete)
        return ctl.update(t, max(temp, hotspot), 70, reading=reading)

    def test_cpu_hotspot_waits_for_confirmed_heat_and_observes_gpu_response(self):
        ctl = gov.Controller()
        ctl.cap = 1900
        for t in range(20):
            self.cpu_sample(ctl, t, 86.1 if t % 4 == 1 else 84.7)
        self.assertEqual(ctl.cap, 1900, "isolated CPU spikes should not ratchet the GPU down")
        for t in range(20, 23):
            self.cpu_sample(ctl, t, 86.1, 77)
        self.assertEqual(ctl.cap, 1850)
        for t in range(23, 101):
            self.cpu_sample(ctl, t, 86.1, 75)
        self.assertEqual(ctl.cap, 1850, "GPU cooled while the CPU plateaued")
        self.cpu_sample(ctl, 101, 87.1)
        self.assertLess(ctl.cap, 1850)
        self.assertIn("EMERGENCY", self.cpu_sample(ctl, 102, 83, 88)[1])

    def test_long_cpu_plateau_does_not_repeat_an_ineffective_cut(self):
        ctl = gov.Controller()
        ctl.cap = 1900
        for t in range(400):
            self.cpu_sample(ctl, t, (85.9, 86, 86.1, 86)[t % 4])
        self.assertEqual(ctl.cap, 1850)
        self.cpu_sample(ctl, 400, 86.6)
        self.assertEqual(ctl.cap, 1800)

    def test_probe_one_step_when_stable_and_back_off_if_it_reheats(self):
        ctl = gov.Controller()
        ctl.cap = 1600
        for t in range(31):
            self.cpu_sample(ctl, t, 84.9)
        self.assertEqual(ctl.cap, 1650)
        self.cpu_sample(ctl, 31, 86.2)
        self.cpu_sample(ctl, 32, 86.2)
        self.assertEqual(ctl.cap, 1600)
        for t in range(33, 78):
            self.cpu_sample(ctl, t, 84.7)
        self.assertEqual(ctl.cap, 1600, "wait after an unsuccessful trial")

    def test_do_not_retry_a_failed_step_until_the_load_cools(self):
        ctl = gov.Controller()
        ctl.cap = 2000
        for t in range(98):
            self.cpu_sample(ctl, t, 84.7 if t <= 30 else min(85.7, 84.7 + (t - 30) / 55))
        self.assertEqual(ctl.cap, 2000)
        for t in range(98, 301):
            self.cpu_sample(ctl, t, 84.7)
        self.assertEqual(ctl.cap, 2000)
        for t in range(301, 381):
            self.cpu_sample(ctl, t, 75)
        self.assertEqual(ctl.cap, ctl.ceil)

    def test_approaching_emergency_is_sampled_twice_per_second(self):
        ctl = gov.Controller()
        ctl.update(0, 85.5, 71)
        self.assertEqual(ctl.prepare_sample(5, 87.2, 72), 0.5)
        self.assertEqual(ctl.prepare_sample(5, 81, 89.1), 0.5)

    def test_never_probe_on_a_hot_gpu_missing_zone_or_rising_temperature(self):
        for why in ("gpu", "missing", "warming", "late jump", "gap"):
            with self.subTest(why=why):
                ctl = gov.Controller()
                ctl.cap = 1600
                for t in range(31):
                    if why == "gap" and 10 <= t <= 20:
                        continue
                    b = 84.8
                    if why == "warming":
                        b = 83.4 + t / 20
                    if why == "late jump":
                        b = 82 if t < 30 else 85.7
                    self.cpu_sample(ctl, t, b, 84.6 if why == "gpu" else 75, why != "missing")
                self.assertLessEqual(ctl.cap, 1600)

    def test_labelled_zones_and_unknown_hotspots(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for i, (name, value) in enumerate([("TGPU", 75100), ("TSOC", 85900), ("TS1P", 85900),
                                                ("TS0E", 70000), ("TS1E", 70700), ("TS0P", 81000),
                                                ("TUNC", 77000), ("AUX", 88900)]):
                zone = root / f"thermal_zone{i}"
                (zone / "device").mkdir(parents=True)
                (zone / "temp").write_text(str(value))
                (zone / "device/path").write_text("\\_TZ_." + name + "\n")
            reading = gov.thermal_reading(root)
            self.assertEqual(reading["cpu_c"], 85.9)
            self.assertEqual(reading["soc_c"], 85.9)
            self.assertEqual(reading["gpu_hotspot_c"], 75.1)
            self.assertEqual(reading["board_c"], 88.9)
            self.assertEqual(reading["hottest"], ["AUX"])
            self.assertTrue(reading["zones_complete"])
            (zone / "device/path").unlink()
            self.assertEqual(gov.thermal_reading(root)["board_c"], 88.9)
            (zone / "temp").write_text("unavailable")
            reading = gov.thermal_reading(root)
            self.assertEqual(reading["hottest"], ["TS1P", "TSOC"])
            self.assertFalse(reading["zones_complete"])

    def test_fast_sampling_does_not_mean_cutting_every_second(self):
        ctl = gov.Controller()
        changes = []
        for t, temp in enumerate([85.2, 85.6, 85.7, 85.8, 85.9, 86.0, 86.1]):
            self.assertEqual(ctl.prepare_sample(5, temp, 74), 1)
            if ctl.update(t, temp, 74):
                changes.append(t)
        self.assertEqual(changes, [1, 6])
        # A fast rise near the limit must not wait for the next ordinary cut.
        self.assertEqual(ctl.update(7, 87.4, 75)[0], 2118)
        self.assertEqual(ctl.update(8, 88, 75)[0], 1918)

    def test_small_oscillations_do_not_ratchet_frequency_to_the_floor(self):
        ctl = gov.Controller()
        ctl.cap = 1900
        for t in range(25):
            b = (85.9, 86.0, 86.1, 86.0)[t % 4]
            ctl.prepare_sample(5, b, 70)
            ctl.update(t, b, 70)
        self.assertGreaterEqual(ctl.cap, 1850)

    def test_adaptive_sampling(self):
        ctl = gov.Controller()
        ctl.update(0, 71, 61)
        self.assertEqual(ctl.prepare_sample(5, 72, 61), 5)
        self.assertEqual(ctl.prepare_sample(5, 74, 61), 1)
        self.assertEqual(ctl.prepare_sample(5, 72, 81), 1)
        self.assertEqual(ctl.prepare_sample(5, None, 61), 1)
        ctl.update(5, 81, 70)
        self.assertEqual(ctl.prepare_sample(5, 80, 70), 1)
        self.assertEqual(ctl.prepare_sample(0.7, 81, 70), 0.7)

    def test_still_heating_at_2000_and_sudden_jump(self):
        ctl = gov.Controller(trim_cooldown_s=0.5)
        ctl.cap = 2000
        self.assertIsNone(ctl.update(0, 85.2, 73))
        self.assertEqual(ctl.update(1, 86.4, 73)[0], 1950)
        self.assertIsNone(ctl.update(2, 86.4, 73))
        self.assertEqual(ctl.update(3, 87.6, 73)[0], 1900)
        self.assertIsNone(ctl.update(4, 87.2, 73))
        self.assertEqual(ctl.update(5, 88, 73)[0], 1700)
        self.assertEqual(ctl.hold_until, 65)
        self.assertEqual(ctl.prepare_sample(5, 76, 70), 1)

    def test_recovery_learns_only_from_continuous_cooling(self):
        ctl = gov.Controller()
        ctl.cap = 1450
        for t in range(31):
            ctl.update(t, 70, 61)
        self.assertEqual(ctl.cap, 1450 + 50 + 100 + 150)
        ctl.update(31, 86.2, 72)
        self.assertEqual(ctl.cap, 1700)
        for t in range(32, 43):
            ctl.update(t, 72, 64)
        self.assertEqual(ctl.cap, 1750)
        ctl.update(49, 72, 64)
        ctl.update(52, 72, 64)
        ctl.update(55, None, 64)
        ctl.update(59, 72, 64)
        self.assertEqual(ctl.cap, 1750)

    def test_recovery_honors_emergency_hold_and_ceiling(self):
        ctl = gov.Controller()
        ctl.update(0, 88, 72)
        for t in range(1, 60):
            ctl.update(t, 65, 58)
        self.assertEqual(ctl.cap, 2000)
        for t in range(60, 111):
            ctl.update(t, 65, 58)
        self.assertEqual(ctl.cap, ctl.ceil)

    def test_long_fill_stays_below_the_limits(self):
        ctl, s = gov.Controller(), Spark(start=75.0)
        t, peak, changes, trace = run(ctl, s, lambda t: 1.0, 60)
        self.assertLessEqual(peak, ctl.tb, "peak %.1f C" % peak)
        self.assertLess(peak, ctl.eb, "never reaches the emergency limit")
        # The fitted steady-state clock for 86 C is 1974 MHz.
        self.assertAlmostEqual(ctl.cap, 1974, delta=ctl.big_step)
        late = [b for (tt, b, c) in trace if tt > 1800]
        self.assertLess(max(late) - min(late), 2.5, "steady within ~2 C in the second half hour")

    def test_board_rise_between_decisions(self):
        ctl = gov.Controller(target_board=89, emerg_board=93)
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
        ctl = gov.Controller(target_board=89, emerg_board=93)
        ctl.update(0.0, 82.0, 72.0)
        self.assertEqual(ctl.update(5.0, 89.1, 77.0)[0], 2318)
        # 4.95 s later (slightly early sleep wakeup): must NOT miss the 5 s trim slot.
        self.assertEqual(ctl.update(9.95, 89.4, 77.5)[0], 2218)
        # Transient None reading must preserve last valid board so falling temp is not marked rising.
        ctl2 = gov.Controller(target_board=89, emerg_board=93)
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
        ctl = gov.Controller(target_board=89, emerg_board=93)
        changes = 0
        for i in range(1, 720):                                   # an hour between target - hyst and target
            b = 87.0 + (1.0 if i % 2 else -0.5)
            if ctl.update(5.0 * i, b, b - 8.0):
                changes += 1
        self.assertEqual(changes, 0)

    def test_bad_config(self):
        with self.assertRaises(ValueError):
            gov.Controller(floor=2100, emerg_cap=2000)

    def test_high_power_draw_accelerates_polling_without_losing_board_delta(self):
        ctl = gov.Controller()
        ctl.update(0.0, 72.6, 65.0)
        # Idle baseline (18.39 W) stays on 5 s full-sample cadence.
        self.assertEqual(ctl.prepare_sample(5.0, 72.6, 65.0, power_w=18.39), 5.0)
        # Sustained active prefill power (74.5 W) locks full-sample polling to <= 1 s even while still < 80 C.
        self.assertEqual(ctl.prepare_sample(5.0, 76.0, 70.0, power_w=74.5), 1.0)
        # Calling prepare_sample BEFORE update preserves the +2 C rise detection even without power_w.
        self.assertEqual(ctl.prepare_sample(5.0, 74.7, 68.0, power_w=None), 1.0)
        self.assertEqual(ctl.prepare_sample(5.0, 74.5, 68.0, power_w=20.0), 5.0)

    def test_missing_gpu_temperature_shortens_the_full_sample_period(self):
        ctl = gov.Controller()
        self.assertEqual(ctl.prepare_sample(5.0, 72, None), 1.0)

    def test_partial_sysfs_peek_wakes_even_if_remaining_zones_are_cool(self):
        ctl = gov.Controller()
        ctl.update(0.0, 72, 65)
        now = [0.0]
        woke = gov.watch_sleep(
            ctl, 5.0, 0.0, read_thermal=lambda: {"board_c": 70, "zones_complete": False},
            sleep_fn=lambda dt: now.__setitem__(0, now[0] + dt), mono_fn=lambda: now[0],
        )
        self.assertTrue(woke)
        self.assertEqual(now[0], 0.5)

    def test_watch_sleep_breaks_5s_idle_blind_spot_on_cold_start_ramp(self):
        """Replays the 72.6 C / 18.39 W cold-idle start followed by a +3.6 C/s prefill ramp."""
        ctl = gov.Controller()
        ctl.update(0.0, 72.6, 65.0)
        interval = ctl.prepare_sample(5.0, 72.6, 65.0, power_w=18.39)
        self.assertEqual(interval, 5.0)

        now = [0.0]
        peeks = []

        def fake_sleep(dt):
            now[0] += dt

        def fake_thermal():
            # Ramp +3.6 C/s from 72.6 C (reproduces 72.6 C -> ~89.2 C over 4.6 s).
            b = round(72.6 + 3.6 * now[0], 1)
            peeks.append((round(now[0], 2), b))
            return {"board_c": b}

        woke = gov.watch_sleep(ctl, interval, 0.0, watch_s=0.5, read_thermal=fake_thermal,
                               sleep_fn=fake_sleep, mono_fn=lambda: now[0])
        self.assertTrue(woke)
        # Must wake within <= 1.0 s (around 76.2 C), long before the old 5.0 s blind-spot wakeup!
        self.assertLessEqual(now[0], 1.05)
        self.assertLess(peeks[-1][1], 80.0)

        # Verify steady idle completes the full 5.0 s without early wakeup and takes 9 intermediate sysfs peeks.
        now_idle = [0.0]
        idle_peeks = []

        def idle_thermal():
            idle_peeks.append(round(now_idle[0], 2))
            return {"board_c": 72.7}

        woke_idle = gov.watch_sleep(ctl, 5.0, 0.0, watch_s=0.5, read_thermal=idle_thermal,
                                    sleep_fn=lambda dt: now_idle.__setitem__(0, now_idle[0] + dt),
                                    mono_fn=lambda: now_idle[0])
        self.assertFalse(woke_idle)
        self.assertAlmostEqual(now_idle[0], 5.0, places=3)
        self.assertEqual(len(idle_peeks), 9)

        # Steady warm polling (interval=1.0 at 82.0 C) must NOT spuriously wake at 0.5 s unless ramping or >= 87 C.
        ctl_warm = gov.Controller()
        ctl_warm.update(0.0, 82.0, 74.0)
        self.assertFalse(ctl_warm.needs_early_wakeup(82.4, interval=1.0))
        self.assertTrue(ctl_warm.needs_early_wakeup(84.2, interval=1.0))
        self.assertTrue(ctl_warm.needs_early_wakeup(87.0, interval=1.0))
        self.assertTrue(ctl_warm.needs_early_wakeup(80.5, interval=5.0))

    def test_cold_start_step_ramp_triggers_control_before_89c_hard_ceiling(self):
        """Offline controller decision replay (not hardware temperature prediction): verifies early cuts before 89 C."""
        ctl = gov.Controller()
        now = [0.0]
        ctl.update(0.0, 72.6, 65.0)
        interval = ctl.prepare_sample(5.0, 72.6, 65.0, power_w=18.39)
        self.assertEqual(interval, 5.0)

        def ramp_board(t):
            # Linearized ramp matching 18:10:29.773 (72.6 C) -> 18:10:34.370 (89.0 C in 4.6 s).
            return round(72.6 + (89.0 - 72.6) * (t / 4.6), 1)

        decisions = []
        while now[0] < 4.55:
            gov.watch_sleep(
                ctl, interval, now[0], watch_s=0.5,
                read_thermal=lambda: {"board_c": ramp_board(now[0])},
                sleep_fn=lambda dt: now.__setitem__(0, now[0] + dt),
                mono_fn=lambda: now[0],
            )
            b = ramp_board(now[0])
            g = round(b - 7.3, 1)
            interval = ctl.prepare_sample(5.0, b, g, power_w=74.5)
            r = ctl.update(now[0], b, g)
            if ctl.cap < ctl.ceil:
                interval = min(interval, 1.0)
            if r:
                decisions.append((round(now[0], 2), b, r[0], r[1]))

        self.assertTrue(decisions, "governor must act before 4.6 s / 89.0 C on a cold-start ramp")
        first_t, first_b, first_cap, _ = decisions[0]
        self.assertLess(first_t, 4.2)
        self.assertLess(first_b, 88.0)
        self.assertLess(first_cap, ctl.ceil)
        self.assertLessEqual(ctl.cap, 2000)

    def test_hard_ceiling_emergency_drops_directly_to_floor(self):
        ctl = gov.Controller()
        # 88.0 C (< eb + 1.0) retains the standard emerg_cap cut (2000 MHz).
        self.assertEqual(ctl.update(0.0, 88.0, 75.0)[0], 2000)
        # 89.0 C (>= eb + 1.0) drops straight to floor (1400 MHz) without 1.5 s step-down delay.
        ctl2 = gov.Controller()
        r = ctl2.update(0.0, 89.0, 78.0)
        self.assertEqual(r[0], ctl2.floor)
        self.assertIn("EMERGENCY", r[1])
        # GPU >= eg + 2.0 (92.0 C) also drops straight to floor.
        ctl3 = gov.Controller()
        self.assertEqual(ctl3.update(0.0, 80.0, 92.0)[0], ctl3.floor)


if __name__ == "__main__":
    unittest.main(verbosity=1)
