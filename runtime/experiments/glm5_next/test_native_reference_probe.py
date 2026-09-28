from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import native_reference_probe as probe


class NativeReferenceProbeTest(unittest.TestCase):
    def test_source_targets_have_unique_operation_names(self) -> None:
        names = [target.operation for target in probe.SOURCE_TARGETS]
        self.assertEqual(len(names), len(set(names)))

    def test_resolve_walks_nested_qualname(self) -> None:
        module = SimpleNamespace(Outer=SimpleNamespace(value=17), __name__="fixture")
        self.assertEqual(probe._resolve(module, "Outer.value"), 17)

    def test_resolve_rejects_missing_symbol(self) -> None:
        module = SimpleNamespace(__name__="fixture")
        with self.assertRaisesRegex(
            probe.NativeReferenceProbeError, "missing reference symbol"
        ):
            probe._resolve(module, "Missing.value")

    def test_relative_source_path_removes_environment_prefix(self) -> None:
        self.assertEqual(
            probe._relative_source_path(
                Path("/usr/local/lib/python3.12/dist-packages/vllm/envs.py")
            ),
            "vllm/envs.py",
        )
        self.assertEqual(
            probe._relative_source_path(Path("/tmp/custom.py")), "custom.py"
        )

    def test_sha256_reads_file_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "value"
            path.write_bytes(b"mirage")
            self.assertEqual(
                probe._sha256(path),
                "b20459ab886e03b9a00f952b4e2adc167f9af9b53b0909860e9c58c2f1cecd60",
            )


if __name__ == "__main__":
    unittest.main()
