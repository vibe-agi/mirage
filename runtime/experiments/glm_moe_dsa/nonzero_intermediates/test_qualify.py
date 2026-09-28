"""Offline acceptance plumbing, not CUDA or numerical evidence."""
import copy
import unittest
from pathlib import Path

from nonzero_intermediates.qualify import producer_contract, require_distinct_captures


def report_fixture():
    old = {"math": "fixed", "sources": {"helper_source_sha256": {"aot_freeze_support":
        "614829fda3288c179183ea997c7c3f4759716987c67681bfe72e7e233e91885b"}}}
    current = copy.deepcopy(old)
    current["sources"]["helper_source_sha256"]["aot_freeze_support"] = (
        "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380")
    report = {
        "kind": "original-nonzero-layer0-intermediate-capture", "capture_completed": True,
        "numerical_acceptance": False, "mirage_native_qualified": False, "continuous_execution": False,
        "worker_reference_profile": current,
        "fixture": {"source_receipt_sha256": "52c23f08dc5d8b8cd3abb5f62e305eb709a33297c6080b694ed65e4074c38b64",
                    "source_archive_sha256": "67188427dea5ab4839d0ebc05573b43b545eddec4b5959605e344ca9349ce856",
                    "mirage_input_authorized": False, "original_reference_rerun": False,
                    "history_restore_offline_only": True},
        "package_verification": {
            "model_index_sha256": "7a46f36fa0e301e01cdd040be5172e744e469474040abc5c0e5f8422419fb2c5",
            "plan_sha256": "16105dc933667b84cc36a1ff348f2f99f79f0a4e6187db4f9c1ddcc159aac6e6"},
        "rows": [{"position": p, "token": p + 42, "runs": [
            {"hooked": False, "six_states_byte_exact": True, "observation": None, "artifacts": {}},
            {"hooked": True, "six_states_byte_exact": True, "artifacts": {},
             "observation": {"completed": True, "position": p, "context_length": p + 1, "captures": {}}},
        ]} for p in (1,63,64)]}
    return report, old


class QualificationTests(unittest.TestCase):
    def test_two_names_for_one_receipt_are_not_independent_captures(self):
        for roots, hashes in (([Path("/first"), Path("/first")], ["a"*64,"b"*64]),
                              ([Path("/first"), Path("/second")], ["a"*64,"a"*64])):
            with self.assertRaises(RuntimeError):
                require_distinct_captures(roots, hashes)
        require_distinct_captures([Path("/first"),Path("/second")], ["a"*64,"b"*64])

    def test_producer_scopes_are_not_promoted_to_native_acceptance(self):
        report, old = report_fixture()
        producer_contract(report, old)
        for key, invalid in (("capture_completed",False), ("numerical_acceptance",True),
                             ("mirage_native_qualified",True), ("continuous_execution",True)):
            bad = copy.deepcopy(report)
            bad[key] = invalid
            with self.assertRaises(RuntimeError):
                producer_contract(bad, old)

    def test_unhooked_state_failure_and_incomplete_hook_cannot_pass(self):
        report, old = report_fixture()
        for index in (0,1):
            bad = copy.deepcopy(report)
            bad["rows"][index]["runs"][index]["six_states_byte_exact"] = False
            with self.assertRaises(RuntimeError):
                producer_contract(bad, old)
        report["rows"][2]["runs"][1]["observation"]["completed"] = False
        with self.assertRaises(RuntimeError):
            producer_contract(report, old)

    def test_profile_and_original_worker_identity_remain_required(self):
        report, old = report_fixture()
        report["worker_reference_profile"]["math"] = "changed"
        with self.assertRaises(ValueError):
            producer_contract(report, old)
        report, old = report_fixture()
        report["fixture"]["source_archive_sha256"] = "0"*64
        with self.assertRaises(RuntimeError):
            producer_contract(report, old)


if __name__ == "__main__":
    unittest.main()
