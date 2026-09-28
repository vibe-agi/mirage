from __future__ import annotations

import hashlib
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

EXPERIMENT_DIR = Path(__file__).parent
sys.path.insert(0, str(EXPERIMENT_DIR))
MODULE_PATH = EXPERIMENT_DIR / "native_reference_probe.py"
SPEC = importlib.util.spec_from_file_location("native_reference_probe", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
probe = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = probe
SPEC.loader.exec_module(probe)


class NativeReferenceProbeTest(unittest.TestCase):
    def test_source_target_operations_are_unique(self) -> None:
        operations = [target.operation for target in probe.SOURCE_TARGETS]
        self.assertEqual(len(operations), len(set(operations)))

    def test_resolve_walks_nested_qualname(self) -> None:
        module = SimpleNamespace(Outer=SimpleNamespace(value=17), __name__="fixture")
        self.assertEqual(probe._resolve(module, "Outer.value"), 17)

    def test_resolve_rejects_missing_symbol(self) -> None:
        module = SimpleNamespace(__name__="fixture")
        with self.assertRaisesRegex(probe.NativeReferenceProbeError, "missing"):
            probe._resolve(module, "Missing.value")

    def test_relative_source_path_removes_environment_prefix(self) -> None:
        self.assertEqual(
            probe._relative_source_path(
                Path("/usr/local/lib/python3.12/dist-packages/vllm/envs.py")
            ),
            "vllm/envs.py",
        )

    def test_closed_sources_reject_duplicates_and_open_binding(self) -> None:
        row = {
            "path": "vllm/source.py",
            "observed_sha256": "a" * 64,
            "status": "equal",
        }
        with self.assertRaisesRegex(probe.NativeReferenceProbeError, "not closed"):
            probe._closed_image_sources({"python_source": {"all_closed": False}})
        with self.assertRaisesRegex(probe.NativeReferenceProbeError, "duplicate"):
            probe._closed_image_sources(
                {"python_source": {"all_closed": True, "files": [row, row]}}
            )

    def test_graph_shape_derives_acceptance_positions(self) -> None:
        graph = {
            "topology": {
                "hidden_size": 6144,
                "routed_experts_per_layer": 256,
                "selected_experts_per_token": 8,
            },
            "dimensions": {
                "expert_intermediate_size": 2048,
                "maximum_positions": 1048576,
            },
            "session_state_formula": {
                "bytes_at_128_positions": 1280,
                "total_bytes_per_position": 10,
            },
        }
        shape = probe._graph_shape(graph)
        self.assertEqual(shape["acceptance_positions"], 128)
        self.assertEqual(shape["top_k"], 8)

    def test_sha256_reads_content(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture"
            path.write_bytes(b"mirage")
            self.assertEqual(
                probe._sha256(path),
                hashlib.sha256(b"mirage").hexdigest(),
            )


if __name__ == "__main__":
    unittest.main()
