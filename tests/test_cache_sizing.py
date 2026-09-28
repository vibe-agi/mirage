from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mirage.cache_sizing import fit_slots, probe_memory, size_activation
from mirage.errors import MirageError
from mirage.model_activation import parse_model_activation_manifest, validate_model_activation
from mirage.model_binding import bind_model_package
from test_model_package import _build_package, _write_activation
from test_activation import _write_package, _manifest
import test_activation


class CacheSizingTest(unittest.TestCase):
    def test_integer_capacity_reserves_and_limits(self):
        common = dict(fixed_bytes=200, slot_bytes=64, minimum_slots=8,
                      maximum_slots=100, ceiling_bytes=2000, reserve_bytes=100)
        self.assertEqual(fit_slots(**common, available_bytes=1100), 12)
        self.assertEqual(fit_slots(**common, available_bytes=9000), 26)
        self.assertEqual(fit_slots(**{**common, "maximum_slots": 9}, available_bytes=9000), 9)
        with self.assertRaisesRegex(MirageError, "minimum"):
            fit_slots(**common, available_bytes=811)
        for invalid in (True, -1, 1.5, 1 << 64):
            with self.assertRaises(MirageError):
                fit_slots(**{**common, "slot_bytes": invalid}, available_bytes=9000)

    def test_model_sizing_preserves_contract_and_paths(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            package = root / "model"
            _build_package(package)
            digest = hashlib.sha256((package / "model.index.json").read_bytes()).hexdigest()
            binding = root / "binding.json"
            bind_model_package(package, binding, expected_model_index_sha256=digest)
            path = _write_activation(root, package, binding, digest)
            original = path.read_bytes()
            expected = json.loads(original)
            # 164 fixed + 8 arena + 10 reserve exactly permits one slot.
            report = size_activation(path, available_bytes=182, ceiling_bytes=1024, reserve_bytes=10)
            actual = report["activation"]
            expected["expert_pools"][0]["slots"] = 1
            expected["io"]["queue_depth"] = 1
            self.assertEqual(actual, expected)
            self.assertEqual(path.read_bytes(), original)
            valid = validate_model_activation(parse_model_activation_manifest(actual, base=root))
            self.assertEqual(valid.budget.minimum_cuda_uma_bytes, 172)
            self.assertEqual(report["budget"]["planned_with_reserve_bytes"], 182)
            with self.assertRaisesRegex(MirageError, "minimum"):
                size_activation(path, available_bytes=181, ceiling_bytes=1024, reserve_bytes=10)

    def test_standalone_includes_workspace_and_preserves_demand_integrity(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            packages = [(*_write_package(root, str(i), "owner", i), "owner") for i in range(3)]
            path = _manifest(root, packages)
            before = json.loads(path.read_bytes())
            result = size_activation(path, available_bytes=20000, ceiling_bytes=20000, reserve_bytes=100)
            expected = json.loads(path.read_bytes())
            expected["arena"]["slots"] = expected["io"]["queue_depth"] = 3
            self.assertEqual(result["activation"], expected)
            self.assertEqual(result["budget"]["slot_budget_bytes"], 4096 + 2 * 256)
            self.assertEqual(result["budget"]["fixed_lower_bound_bytes"], 3 * 24)
            self.assertEqual(json.loads(path.read_bytes()), before)
            with self.assertRaisesRegex(MirageError, "minimum"):
                size_activation(path, available_bytes=3 * 24 + 2 * 4608 + 99,
                                ceiling_bytes=20000, reserve_bytes=100)

    def test_memory_probe_respects_ancestor_limits_without_double_counting_cache(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            proc = root / "proc"
            proc.mkdir()
            (proc / "self").mkdir()
            (proc / "meminfo").write_text("MemTotal: 2000 kB\nMemAvailable: 1000 kB\nCached: 400 kB\n")
            (proc / "self/cgroup").write_text("0::/parent/child\n")
            cg = root / "cgroup"
            leaf = cg / "parent/child"
            leaf.mkdir(parents=True)
            (cg / "cgroup.controllers").write_text("memory\n")
            for directory, maximum, current in ((cg / "parent", "600000", "100000"), (leaf, "max", "20000")):
                (directory / "memory.max").write_text(maximum)
                (directory / "memory.high").write_text("max")
                (directory / "memory.current").write_text(current)
            report = probe_memory(system_reserve_bytes=100000, proc=proc, cgroup=cg)
            self.assertEqual(report["host_available_bytes"], 1024000)
            self.assertEqual(report["available_bytes"], 500000)
            (leaf / "memory.high").write_text("320000")
            self.assertEqual(probe_memory(system_reserve_bytes=100000, proc=proc, cgroup=cg)["available_bytes"], 300000)
            (leaf / "memory.max").unlink()
            with self.assertRaisesRegex(MirageError, "not fully visible"):
                probe_memory(system_reserve_bytes=100000, proc=proc, cgroup=cg)
            (proc / "self/cgroup").write_text("0::/../../outside\n")
            with self.assertRaises(MirageError):
                probe_memory(system_reserve_bytes=100000, proc=proc, cgroup=cg)

    def test_invalid_checkpoint_workspace_cannot_reduce_budget(self):
        original = test_activation._write_json
        for invalid in (-256, True, 1 << 64):
            with self.subTest(invalid=invalid), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)

                def write_index(path, value):
                    if path.name == "index.json":
                        value["workspace"]["bytes_per_token"] = invalid
                    return original(path, value)

                with patch.object(test_activation, "_write_json", write_index):
                    packages = [(*_write_package(root, str(i), "owner", i), "owner") for i in range(3)]
                path = _manifest(root, packages)
                with self.assertRaises(MirageError):
                    size_activation(path, available_bytes=11000, ceiling_bytes=11000, reserve_bytes=100)


if __name__ == "__main__":
    unittest.main()
