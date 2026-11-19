#!/usr/bin/env python3
"""autorestore.py's decision rules on the real cluster / models files (the monitor's own loaders) and on the real
container records of the 2026-11-19 power loss. Run: python3 test_autorestore.py"""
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
BTIME_2A59 = 1795084013  # spark-2a59's boot after the power loss (/proc/stat btime)

# spark-2a59's records as docker showed them after that boot (2026-11-19, before anything was restarted)
REAL_2A59 = [
    ("/glm4-srv-r0", "exited", "143", "2026-11-19T04:34:36.337215998Z"),
    ("/glm-srv-r0", "exited", "255", "2026-11-19T10:27:06.266669856Z"),
    ("/red-snow-fp8-rank0", "exited", "0", "2026-11-16T12:58:59.82517687Z"),
    ("/mirage-tp4-20261022-v1-r0", "exited", "0", "2026-11-19T07:51:10.000000000Z"),
    ("/vllm_anemll_0_1_8_offset_rejected_20260821", "exited", "137", "2026-08-21T08:25:26.303094041Z"),
]


def ranks(tmpl, which=range(4)):
    return {H[r]: [tmpl % r] for r in which}


class Killed(unittest.TestCase):
    def test_real_power_loss_record(self):
        self.assertEqual(ar.killed_containers(REAL_2A59, BTIME_2A59), ["glm-srv-r0"])

    def test_stop_after_boot_is_not_a_kill(self):
        rows = [("/glm-srv-r0", "exited", "143", "2026-11-19T14:47:35.6Z"), ("/x", "exited", "137", "2026-11-19T14:49:06Z")]
        self.assertEqual(ar.killed_containers(rows, BTIME_2A59), [])

    def test_running_and_zero_time(self):
        rows = [("/glm-eng-r0", "running", "0", "0001-01-01T00:00:00Z"), ("/y", "exited", "255", "0001-01-01T00:00:00Z")]
        self.assertEqual(ar.killed_containers(rows, BTIME_2A59), [])

    def test_clock_margin(self):
        before = lambda s: __import__("datetime").datetime.fromtimestamp(BTIME_2A59 - s, __import__("datetime").timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.5Z")
        self.assertEqual(ar.killed_containers([("/a", "exited", "255", before(100))], BTIME_2A59), ["a"])
        self.assertEqual(ar.killed_containers([("/a", "exited", "255", before(400))], BTIME_2A59), [])

    def test_docker_time(self):
        self.assertEqual(ar.docker_time("2026-11-19T10:26:53Z"), BTIME_2A59)
        self.assertIsNone(ar.docker_time("0001-01-01T00:00:00Z"))
        self.assertIsNone(ar.docker_time("garbage"))


class Decide(unittest.TestCase):
    def d(self, killed):
        return ar.decide(killed, BACKENDS)[0]

    def test_fp8(self):
        self.assertEqual(self.d(ranks("glm-srv-r%d")), "mirage-glm")

    def test_fp8_one_rank_seen(self):
        self.assertEqual(self.d({H[0]: ["glm-srv-r0"]}), "mirage-glm")

    def test_nvfp4(self):
        self.assertEqual(self.d(ranks("glm4-srv-r%d")), "mirage-glm-nvfp4")

    def test_deepseek_with_a_rank_docker_restarted(self):
        self.assertEqual(self.d(ranks(DS + "%d", [0, 2, 3])), "mirage")

    def test_glm_test_window(self):
        target, why = ar.decide(ranks("glm-eng-r%d"), BACKENDS)
        self.assertEqual(target, "mirage-glm")
        self.assertIn("test window", why)

    def test_nothing(self):
        self.assertIsNone(self.d({h: [] for h in H}))

    def test_unknown_only(self):
        self.assertIsNone(self.d({H[1]: ["someone-elses-job"]}))

    def test_model_plus_unknown(self):
        k = ranks("glm4-srv-r%d")
        k[H[1]] = k[H[1]] + ["someone-elses-job"]
        self.assertEqual(self.d(k), "mirage-glm-nvfp4")

    def test_several_models_most_ranks(self):
        k = ranks("glm-srv-r%d")
        k[H[0]] = k[H[0]] + [DS + "0"]
        self.assertEqual(self.d(k), "mirage-glm")
        k2 = ranks(DS + "%d")
        k2[H[0]] = k2[H[0]] + ["glm-srv-r0"]
        self.assertEqual(self.d(k2), "mirage")

    def test_rank_on_the_wrong_host_is_not_the_model(self):
        target, why = ar.decide({H[1]: ["glm-srv-r0"]}, BACKENDS)
        self.assertEqual(target, "mirage-glm")
        self.assertIn("test window", why)


if __name__ == "__main__":
    unittest.main(verbosity=1)
