"""Budget, post-create and factory failure at the real native Model Package seam.

Offline Python only prepares the already accepted two-Pool fixture. The private
native executable checks early budgets and failures after actual Pool creation.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from test_model_package_native_routed import build_fixture


@unittest.skipUnless(os.environ.get("MIRAGE_NATIVE_POOL_FAILURE_TEST"), "private CUDA failure harness not selected")
class PoolPostCreateFailureTest(unittest.TestCase):
    def test_factory_adoption_and_callback_failures_retire_actual_pools(self):
        cases = (
            ("empty", 0, "invalid_plan", "Expert store factory is empty"),
            ("budget", 0, "invalid_plan", "known Model Package allocations exceed ceiling"),
            ("overflow", 0, "invalid_plan", "Model Package allocation overflows"),
            ("null", 2, "invalid_plan", "Expert store factory returned no store"),
            ("throw", 2, "callback_exception", "fixture second Pool factory exception"),
            ("mismatch", 2, "invalid_plan", "Expert store factory changed the admitted pool contract"),
            ("adopt", 2, None, None),
        )
        with tempfile.TemporaryDirectory(prefix="mirage-pool-factory-") as raw:
            # One verified immutable fixture for all failures and the final
            # positive child; neither Python nor callback rebuilds/reopens it.
            activation = build_fixture(Path(raw), two_pools=True)
            ceiling = json.loads(activation.read_bytes())["limits"]["cuda_uma_ceiling_bytes"]
            for case, created, code, message in cases:
                with self.subTest(case=case):
                    mode = f"two-pool-factory-{case}"
                    result = subprocess.run(
                        [os.environ["MIRAGE_NATIVE_POOL_FAILURE_TEST"], str(activation), mode],
                        capture_output=True, text=True, timeout=60, check=False,
                        env={**os.environ, "LC_ALL": "C"},
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertNotRegex(result.stderr, r"runtime error:|(?:Address|UndefinedBehavior|Leak)Sanitizer:")
                    rows = [line.removeprefix("routed-package-two-pool=") for line in result.stdout.splitlines()
                            if line.startswith("routed-package-two-pool=")]
                    self.assertEqual(len(rows), 1, result.stdout)
                    report = json.loads(rows[0])
                    self.assertEqual(report["mode"], mode)
                    self.assertIs(report["activation_returned"], case == "adopt")
                    self.assertEqual(report["error_code"], code)
                    self.assertEqual(report["error_message"], message)
                    self.assertEqual(report["create_calls"], created)
                    self.assertEqual(report["contexts_created"], created)
                    self.assertEqual(report["destroy_counts"], [int(created != 0)] * 2)
                    self.assertEqual(report["live_contexts_final"], 0)
                    self.assertEqual(report["live_contexts_after_admission"], 2 if case == "adopt" else 0)
                    self.assertEqual(report["resident_contexts"], [int(case == "adopt")] * 2)
                    self.assertIs(report["unexpected_callback"], False)
                    self.assertEqual(report["router_launches"], 0)
                    self.assertEqual(report["routed_launches"], 0)
                    self.assertEqual(report["direct_read_attempts"], 0)
                    self.assertEqual(report["direct_read_bytes"], 0)
                    self.assertIs(report["platform_resources_retired"], True)
                    self.assertIs(report["fds_retired"], True)
                    self.assertEqual(report["retired_fd_count"], report["initial_fd_count"])
                    self.assertFalse(any(report["retired_platform"].values()))
                    factory = report["factory"]
                    self.assertEqual(factory["callbacks"], created)
                    self.assertEqual(factory["stores_expired"], [True, True])
                    self.assertIs(factory["expected_rejection_observed"], case != "adopt")
                    self.assertIs(factory["pool_reopened"], False)
                    self.assertEqual(len(factory["rows"]), created)
                    self.assertFalse(report["scope"]["model_session_opened"])
                    self.assertFalse(report["scope"]["official_target_numerics_qualified"])
                    if created == 0:
                        # Exact early rejection, not a post-create failure or
                        # a claim that the unused two-Pool ledger passed.
                        self.assertNotIn("post_create_resources", report)
                        self.assertIsNone(report["admission_snapshot"])
                        self.assertIs(report["scope"]["pool_allocator_ledger_exposed"], False)
                        if case != "empty":
                            extra = factory["additional_allocation_bytes"]
                            self.assertIs(type(extra), int)
                            self.assertEqual(extra, 2 * 1024**2 if case == "budget" else 2**64 - 1)
                            self.assertGreater(extra, ceiling)
                        self.assertIs(type(factory["callbacks"]), int)
                        for field in ("create_calls", "contexts_created", "live_contexts_final"):
                            self.assertIs(type(report[field]), int)
                        continue
                    self.assertEqual([row["pool_index"] for row in factory["rows"]], [0, 1])
                    self.assertEqual([row["kernel_id"] for row in factory["rows"]],
                                     ["fixture.cuda.routed", "fixture.cuda.routed.second"])
                    self.assertEqual([row["plan_layer"] for row in factory["rows"]], [7, 8])
                    self.assertEqual([row["first_store_alive"] for row in factory["rows"]], [False, True])
                    self.assertEqual([row["live_contexts"] for row in factory["rows"]], [1, 2])
                    self.assertEqual([row["returned_store"] for row in factory["rows"]],
                                     [True, case not in ("null", "throw")])
                    self.assertEqual(len({row["pool_address"] for row in factory["rows"]}), 2)
                    for row in factory["rows"]:
                        self.assertGreater(row["pool_address"], 0)
                        self.assertEqual((row["packages"], row["open_files"], row["expert_pages"],
                                          row["arena_slots"], row["arena_slot_bytes"]), (1, 1, 2, 1, 4096))
                    audit = report["post_create_resources"]
                    self.assertIs(audit["injected"], False)
                    self.assertIs(audit["bounded_observation_healthy"], True)
                    self.assertIs(audit["resources_retired"], True)
                    self.assertIs(audit["fd_baseline_restored"], True)
                    self.assertEqual(audit["fd_snapshots"]["after"], audit["fd_snapshots"]["before"])
                    for kind in ("posix_host", "host_registration", "managed"):
                        self.assertEqual(sum(row["kind"] == kind for row in audit["resources"]), 2)
                    for row in audit["resources"] + audit["resident_host_resources"]:
                        self.assertIs(row["live"], False)
                        self.assertEqual(row["release_status"], 0)
                        self.assertGreater(row["released_order"], row["allocation_order"])
                    events = audit["context_events"]
                    self.assertEqual([(row["operation"], row["ordinal"]) for row in events[:2]],
                                     [("created", 0), ("created", 1)])
                    self.assertEqual(sorted((row["operation"], row["ordinal"]) for row in events[2:]),
                                     [("destroyed", 0), ("destroyed", 1)])
                    if case != "adopt":
                        self.assertEqual([row["ordinal"] for row in events[2:]], [1, 0])

    def test_second_pool_registration_failure_retires_both_contexts_and_first_pool(self):
        with tempfile.TemporaryDirectory(prefix="mirage-pool-register-failure-") as raw:
            activation = build_fixture(Path(raw), two_pools=True)
            result = subprocess.run(
                [os.environ["MIRAGE_NATIVE_POOL_FAILURE_TEST"], str(activation),
                 "two-pool-post-create-register"],
                capture_output=True, text=True, timeout=60, check=False,
                env={**os.environ, "LC_ALL": "C"},
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertNotRegex(result.stderr, r"runtime error:|(?:Address|UndefinedBehavior|Leak)Sanitizer:")
            rows = [line.removeprefix("routed-package-two-pool=") for line in result.stdout.splitlines()
                    if line.startswith("routed-package-two-pool=")]
            self.assertEqual(len(rows), 1, result.stdout)
            report = json.loads(rows[0])
            self.assertIs(report["activation_returned"], False)
            self.assertEqual(report["error_code"], "resource_exhausted")
            self.assertTrue(report["error_message"].startswith("cudaHostRegister Arena: "))
            self.assertEqual(report["contexts_created"], 2)
            self.assertEqual(report["destroy_counts"], [1, 1])
            self.assertEqual(report["live_contexts_final"], 0)
            self.assertEqual(report["resident_contexts"], [0, 0])
            self.assertTrue(all(item["returned_context"] is True for item in report["creates"]))
            self.assertIs(report["creates"][1]["first_context_alive"], True)
            self.assertEqual(report["router_launches"], 0)
            self.assertEqual(report["routed_launches"], 0)
            self.assertEqual(report["direct_read_attempts"], 0)
            self.assertIs(report["platform_resources_retired"], True)
            audit = report["post_create_resources"]
            self.assertIs(audit["injected"], True)
            self.assertEqual(audit["injected_operation"], "cudaHostRegister")
            self.assertIs(audit["resources_retired"], True)
            self.assertIs(audit["fd_baseline_restored"], True)
            self.assertEqual(audit["fd_snapshots"]["after"], audit["fd_snapshots"]["before"])
            resources = audit["resources"]
            self.assertEqual(sum(row["kind"] == "posix_host" for row in resources), 2)
            self.assertEqual(sum(row["kind"] == "host_registration" for row in resources), 1)
            self.assertEqual(sum(row["kind"] == "managed" for row in resources), 1)
            self.assertTrue(all(row["live"] is False and row["release_status"] == 0
                                and row["released_order"] > row["allocation_order"] for row in resources))
            failure = [row for row in audit["calls"] if row["injected"] is True]
            self.assertEqual(len(failure), 1)
            self.assertEqual(failure[0]["operation"], "cudaHostRegister")
            self.assertEqual(failure[0]["live_contexts"], 2)
            self.assertEqual(failure[0]["status"], 2)  # cudaErrorMemoryAllocation
            # Owner relationships, not just matching resource counts. These
            # values are independently joined from actual callbacks/calls.
            events = audit["context_events"]
            self.assertEqual([(row["operation"], row["ordinal"]) for row in events],
                             [("created", 0), ("created", 1), ("destroyed", 1), ("destroyed", 0)])
            first, second, destroyed_second, destroyed_first = events
            arenas = {row["pointer"]: row for row in resources if row["kind"] == "posix_host"}
            self.assertEqual(set(arenas), {first["arena"], second["arena"]})
            registration = next(row for row in resources if row["kind"] == "host_registration")
            managed = next(row for row in resources if row["kind"] == "managed")
            self.assertEqual(registration["pointer"], first["arena"])
            self.assertEqual(failure[0]["pointer"], second["arena"])
            self.assertEqual(failure[0]["bytes"], arenas[second["arena"]]["bytes"])
            self.assertLess(first["order"], registration["allocation_order"])
            self.assertLess(registration["allocation_order"], managed["allocation_order"])
            self.assertLess(managed["allocation_order"], second["order"])
            self.assertLess(second["order"], failure[0]["order"])
            self.assertLess(failure[0]["order"], destroyed_second["order"])
            self.assertLess(destroyed_second["order"], arenas[second["arena"]]["released_order"])
            self.assertLess(destroyed_first["order"], managed["released_order"])
            self.assertLess(destroyed_first["order"], registration["released_order"])
            self.assertLess(registration["released_order"], arenas[first["arena"]]["released_order"])
            for created in (first, second):
                self.assertLess(arenas[created["arena"]]["allocation_order"], created["order"])
            resident = audit["resident_host_resources"]
            self.assertEqual(len(resident), 1)
            self.assertGreaterEqual(resident[0]["bytes"], 68)
            self.assertIs(resident[0]["live"], False)
            self.assertEqual(resident[0]["release_status"], 0)
            self.assertLess(destroyed_first["order"], resident[0]["released_order"])
            for row in resources + resident:
                for field in ("pointer", "bytes", "allocation_order", "released_order", "release_status"):
                    self.assertIs(type(row[field]), int)
            self.assertFalse(report["scope"]["official_target_numerics_qualified"])

            # The same immutable fixture must also activate after the failed
            # child, with injection disabled; this is not a fake cleanup-only
            # path that can never create the real second Pool.
            control = subprocess.run(
                [os.environ["MIRAGE_NATIVE_POOL_FAILURE_TEST"], str(activation),
                 "two-pool-post-create-control"], capture_output=True, text=True,
                timeout=60, check=False, env={**os.environ, "LC_ALL": "C"},
            )
            self.assertEqual(control.returncode, 0, control.stdout + control.stderr)
            control_rows = [line.removeprefix("routed-package-two-pool=") for line in control.stdout.splitlines()
                            if line.startswith("routed-package-two-pool=")]
            self.assertEqual(len(control_rows), 1)
            control_report = json.loads(control_rows[0])
            self.assertIs(control_report["activation_returned"], True)
            self.assertEqual(control_report["destroy_counts"], [1, 1])
            self.assertEqual(control_report["resident_contexts"], [1, 1])
            self.assertIs(control_report["post_create_resources"]["injected"], False)
            self.assertIs(control_report["post_create_resources"]["resources_retired"], True)
            self.assertIs(control_report["post_create_resources"]["fd_baseline_restored"], True)


if __name__ == "__main__":
    unittest.main()
