#!/usr/bin/env python3
"""autorestore.py's rules on the real cluster / models files (the monitor's own loaders) and on the real container
records of the 2026-11-19 power loss, plus orderly-shutdown cases. Run: python3 test_autorestore.py"""
import datetime
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import autorestore as ar  # noqa: E402
import collector  # noqa: E402

OPS = os.path.join(HERE, "..", "..", "ops")
CLUSTER = collector.load_cluster(os.path.join(OPS, "cluster.ours.json"))
BACKENDS = collector.load_backends(os.path.join(OPS, "backends.ours.json"), CLUSTER)
H = [h["host"] for h in CLUSTER["hosts"]]
DS = CLUSTER["container_prefix"]
BTIME_2A59 = 1795084013    # spark-2a59's boot after the power loss (/proc/stat btime), 10:26:53Z
PREV_END_2A59 = 1795083901  # its previous boot's last journal entry, 18:25:01 local = 10:25:01Z


def iso(t):
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.123456789Z")


# spark-2a59's records as docker showed them after that boot (2026-11-19, before anything was restarted)
REAL_2A59 = [
    ("/glm4-srv-r0", "exited", "143", "2026-11-19T04:34:36.337215998Z"),
    ("/glm-srv-r0", "exited", "255", "2026-11-19T10:27:06.266669856Z"),
    ("/red-snow-fp8-rank0", "exited", "0", "2026-11-16T12:58:59.82517687Z"),
    ("/mirage-tp4-20261022-v1-r0", "exited", "0", "2026-11-19T07:51:10.000000000Z"),
    ("/vllm_anemll_0_1_8_offset_rejected_20260821", "exited", "137", "2026-08-21T08:25:26.303094041Z"),
]


def names(found):
    return [n for n, _, _ in found]


def ranks(tmpl, t, how="shutdown", which=range(4)):
    return {H[r]: [(tmpl % r, t, how)] for r in which}


def merge(*ds):
    out = {}
    for d in ds:
        for h, v in d.items():
            out.setdefault(h, []).extend(v)
    return out


class Found(unittest.TestCase):
    def test_real_power_loss_record(self):
        f = ar.killed_containers(REAL_2A59, BTIME_2A59, PREV_END_2A59)
        self.assertEqual([(n, k) for n, _, k in f], [("glm-srv-r0", "power loss")])

    def test_real_record_without_journal(self):
        self.assertEqual(names(ar.killed_containers(REAL_2A59, BTIME_2A59, None)), ["glm-srv-r0"])

    def test_orderly_shutdown(self):
        rows = [("/glm-srv-r0", "exited", "143", iso(PREV_END_2A59 - 8)), ("/glm4-srv-r0", "exited", "143", iso(PREV_END_2A59 - 3600))]
        self.assertEqual([(n, k) for n, _, k in ar.killed_containers(rows, BTIME_2A59, PREV_END_2A59)], [("glm-srv-r0", "shutdown")])

    def test_orderly_shutdown_exit_0_and_137(self):
        rows = [("/a", "exited", "0", iso(PREV_END_2A59 - 200)), ("/b", "exited", "137", iso(PREV_END_2A59 + 10)),
                ("/c", "exited", "143", iso(PREV_END_2A59 - 400))]
        self.assertEqual(names(ar.killed_containers(rows, BTIME_2A59, PREV_END_2A59)), ["a", "b"])

    def test_stop_after_boot_is_not_evidence(self):
        rows = [("/glm-srv-r0", "exited", "143", "2026-11-19T14:47:35.6Z"), ("/x", "exited", "137", "2026-11-19T14:49:06Z")]
        self.assertEqual(ar.killed_containers(rows, BTIME_2A59, PREV_END_2A59), [])

    def test_running_and_zero_time(self):
        rows = [("/glm-eng-r0", "running", "0", "0001-01-01T00:00:00Z"), ("/y", "exited", "255", "0001-01-01T00:00:00Z")]
        self.assertEqual(ar.killed_containers(rows, BTIME_2A59, PREV_END_2A59), [])

    def test_clock_margin(self):
        self.assertEqual(names(ar.killed_containers([("/a", "exited", "255", iso(BTIME_2A59 - 100))], BTIME_2A59)), ["a"])
        self.assertEqual(ar.killed_containers([("/a", "exited", "255", iso(BTIME_2A59 - 400))], BTIME_2A59), [])

    def test_docker_time(self):
        self.assertEqual(ar.docker_time("2026-11-19T10:26:53Z"), BTIME_2A59)
        self.assertIsNone(ar.docker_time("0001-01-01T00:00:00Z"))
        self.assertIsNone(ar.docker_time("garbage"))


class Decide(unittest.TestCase):
    E = PREV_END_2A59

    def d(self, found):
        return ar.decide(found, BACKENDS)[0]

    def test_legacy_fixture_names(self):
        self.assertEqual(self.d({h: ["glm-srv-r%d" % r] for r, h in enumerate(H)}), "mirage-glm")

    def test_power_loss_fp8(self):
        self.assertEqual(self.d(ranks("glm-srv-r%d", BTIME_2A59 + 10, "power loss")), "mirage-glm")

    def test_one_rank_seen(self):
        self.assertEqual(self.d({H[0]: [("glm-srv-r0", self.E - 5, "shutdown")]}), "mirage-glm")

    def test_orderly_nvfp4(self):
        self.assertEqual(self.d(ranks("glm4-srv-r%d", self.E - 6)), "mirage-glm-nvfp4")

    def test_switch_just_before_reboot(self):  # FP8 -> NVFP4 at E-90, then an orderly reboot
        self.assertEqual(self.d(merge(ranks("glm-srv-r%d", self.E - 90), ranks("glm4-srv-r%d", self.E - 5))), "mirage-glm-nvfp4")

    def test_power_loss_beats_shutdown_records(self):  # NVFP4 running at the cut, FP8 switched away 2 min before
        self.assertEqual(self.d(merge(ranks("glm-srv-r%d", self.E - 120), ranks("glm4-srv-r%d", BTIME_2A59 + 9, "power loss"))),
                         "mirage-glm-nvfp4")

    def test_deepseek_with_a_rank_docker_restarted(self):
        self.assertEqual(self.d(ranks(DS + "%d", self.E - 7, which=[0, 2, 3])), "mirage")

    def test_window_at_orderly_shutdown(self):  # production switched away 25 min earlier is outside the records
        target, why = ar.decide(ranks("glm-eng-r%d", self.E - 10), BACKENDS)
        self.assertEqual(target, "mirage-glm")
        self.assertIn("test window", why)

    def test_window_switch_away_just_before_power_loss(self):
        target, why = ar.decide(merge(ranks("glm-srv-r%d", self.E - 100), ranks("glmx-r%d", BTIME_2A59 + 8, "power loss")), BACKENDS)
        self.assertEqual(target, "mirage-glm")
        self.assertIn("test window", why)

    def test_nothing(self):
        self.assertIsNone(self.d({h: [] for h in H}))

    def test_unknown_only(self):
        self.assertIsNone(self.d({H[1]: [("someone-elses-job", self.E - 5, "shutdown")]}))

    def test_model_plus_unknown_later(self):
        k = merge(ranks("glm4-srv-r%d", self.E - 20), {H[1]: [("someone-elses-job", self.E - 1, "shutdown")]})
        self.assertEqual(self.d(k), "mirage-glm-nvfp4")


if __name__ == "__main__":
    unittest.main(verbosity=1)
