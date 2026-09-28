"""External host protocol fixtures, never evidence that CUDA was exercised."""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import protocol

ENTRY = "_ZN4vllm10persistent22persistent_topk_kernelILi2048ELj4EEEvNS0_20PersistentTopKParamsE"


def external_trace(*, library_load=False, unload=None, duplicate_id=False):
    """Literal foreign CUDA/CUPTI responses for one host-only protocol example."""
    rows = [{"event": "begin", "schema_version": 1, "cupti_api_version": 130001}]

    def append(row):
        rows.append({"seq": len(rows) + 1, **row})
        return len(rows)

    def driver(api, cbid, value, output="0", *, query=0, resource=False):
        call = len(rows) + 1
        common = {"thread": 1, "call": call, "parent": 0, "api": api, "cbid": cbid,
                  "correlation": call + 100, "context": "c0", "input": value,
                  "slot": "d0" if output != "0" else "0", "query": query,
                  "origin": "observer-query" if query else "provider-setup"}
        if api == "cuLaunchKernel":
            common["origin"] = "provider-forward"
        append({"event": "driver_enter", **common})
        if resource:
            append({"event": "module_loaded", "thread": 1, "parent": call,
                    "origin": common["origin"], "query": query, "context": "c0",
                    "module_id": 22, "file": f"module-{len(rows) + 1}.cubin", "bytes": 2150816})
        append({"event": "driver_exit", **common, "status": 0, "output": output})
        return call

    load = driver("cuLibraryLoadData" if library_load else "cuModuleLoadData",
                  678 if library_load else 19, "b0", "e0" if library_load else "a0", resource=True)
    if duplicate_id:
        driver("cuModuleLoadData", 19, "b1", "a1", resource=True)
    if unload == "resource":
        append({"event": "module_unload", "thread": 1, "parent": 0, "origin": "provider-setup",
                "query": 0, "context": "c0", "module_id": 22})
    elif unload == "module":
        driver("cuModuleUnload", 22, "a0")
    elif unload == "library":
        driver("cuLibraryUnload", 680, "e0")
    append({"event": "launch_begin", "thread": 1, "kernel": "10", "stream": "0",
            "grid": [1, 1, 1], "block": [1024, 1, 1], "shared_bytes": 35968})
    for index, (api, cbid, value, output) in enumerate((
        ("cuCtxGetCurrent", 304, "0", "c0"),
        ("cuKernelGetName", 719, "10", "f0"),
        ("cuKernelGetFunction", 683, "10", "20"),
        ("cuFuncGetModule", 566, "20", "a0"),
        ("cuKernelGetLibrary", 754, "10", "e0"),
        ("cuLibraryGetModule", 682, "e0", "a0"),
    ), 1):
        driver(api, cbid, value, output, query=index)
        append({"event": "query", "thread": 1, "query": index, "api": api,
                "input": value, "output": output, "status": 0})
    submission = driver("cuLaunchKernel", 307, "20")
    append({"event": "launch_end", "thread": 1, "status": 0, "entry": ENTRY})
    append({"event": "end", "launches": 1, "errors": 0, "unsubscribe_status": 0})
    rows[0]["seq"] = 1
    return rows, load, submission


def encoded(rows):
    return b"".join(json.dumps(row).encode() + b"\n" for row in rows)


class ModuleLinkProtocolTests(unittest.TestCase):
    def test_exact_load_return_and_two_real_query_chains_join_the_resource(self):
        rows, load, submission = external_trace()
        linked = protocol.verify_trace(encoded(rows))
        self.assertEqual(linked["method"], "module-load-return")
        self.assertEqual(linked["load_call"], load)
        self.assertEqual(linked["submission_calls"], [submission])
        self.assertEqual(linked["module_id"], 22)
        self.assertEqual(linked["image_file"], "module-3.cubin")
        self.assertEqual(linked["load_origin"], "provider-setup")
        self.assertNotIn('"a0"', json.dumps(linked))
        self.assertFalse(linked["opaque_handles_are_identity"])

    def test_unloaded_module_library_or_resource_cannot_supply_a_live_association(self):
        for unload in ("resource", "module", "library"):
            with self.subTest(unload=unload):
                rows, _, _ = external_trace(unload=unload)
                with self.assertRaisesRegex(protocol.s.CaptureError, "unload"):
                    protocol.verify_trace(encoded(rows))

    def test_outputs_require_real_slots_and_module_ids_cannot_be_reused(self):
        rows, _, _ = external_trace()
        for row in rows:
            if row.get("api") == "cuModuleLoadData":
                row["slot"] = "0"
        with self.assertRaisesRegex(protocol.s.CaptureError, "output slot"):
            protocol.verify_trace(encoded(rows))
        rows, _, _ = external_trace(duplicate_id=True)
        with self.assertRaisesRegex(protocol.s.CaptureError, "module ID"):
            protocol.verify_trace(encoded(rows))

    def test_only_consistent_same_context_library_return_can_join(self):
        rows, _, _ = external_trace(library_load=True)
        self.assertEqual(protocol.verify_trace(encoded(rows))["method"], "library-load-return")
        for failure in ("query-result", "actual-submission", "context", "pairing", "origin", "unknown-id", "partial"):
            with self.subTest(failure=failure):
                changed = copy.deepcopy(rows)
                if failure == "query-result":
                    next(row for row in changed if row["event"] == "query" and row["query"] == 6)["output"] = "a1"
                elif failure == "actual-submission":
                    for row in changed:
                        if row.get("api") == "cuLaunchKernel":
                            row["input"] = "21"
                elif failure == "context":
                    next(row for row in changed if row["event"] == "module_loaded")["context"] = "c1"
                elif failure == "pairing":
                    next(row for row in changed if row["event"] == "driver_exit")["correlation"] += 1
                elif failure == "origin":
                    next(row for row in changed if row["event"] == "driver_enter" and row["query"] == 3)["origin"] = "provider-forward"
                elif failure == "unknown-id":
                    next(row for row in changed if row["event"] == "driver_enter")["cbid"] = 999
                else:
                    changed.pop()
                with self.assertRaises(protocol.s.CaptureError):
                    protocol.verify_trace(encoded(changed))

    def test_synthetic_protocol_success_cannot_admit_unpinned_image_bytes(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw).resolve()
            rows, _, _ = external_trace()
            (root / "trace.jsonl").write_bytes(encoded(rows))
            (root / "module-3.cubin").write_bytes(bytes(64))
            with self.assertRaisesRegex(protocol.s.CaptureError, "frozen loaded image"):
                protocol.verify_directory(root, root / "not-an-original-cubin")

    def test_actual_frozen_images_close_bytes_without_claiming_the_fixture_is_gpu_evidence(self):
        disk = os.environ.get("MIRAGE_TOPK_DISK_CUBIN")
        loaded = os.environ.get("MIRAGE_TOPK_LOADED_CUBIN")
        if not disk or not loaded:
            self.skipTest("set both MIRAGE_TOPK_*_CUBIN paths to independently retained original artifacts")
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw).resolve()
            rows, _, _ = external_trace()
            (root / "trace.jsonl").write_bytes(encoded(rows))
            original = protocol.s.read_regular(Path(loaded).resolve(strict=True), 2150816)
            (root / "module-3.cubin").write_bytes(original)
            result = protocol.verify_directory(root, Path(disk).resolve(strict=True))
            self.assertEqual(result["loaded_image"]["sha256"],
                             "ff88e51dac9ab30a0f1eef58c9984658a72b9e852c6ff1619a0c439612d26a54")
            self.assertEqual(result["exact_differences"], [{"offset": 49, "disk": 120, "loaded": 121}])
            self.assertEqual((root / "module-3.cubin").read_bytes(), original)
            self.assertFalse(result["producer_publication_qualified"])
            self.assertTrue(result["caller_must_bind_original_provider_and_observer_build"])


if __name__ == "__main__":
    unittest.main()
