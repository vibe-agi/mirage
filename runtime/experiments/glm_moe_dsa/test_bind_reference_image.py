from __future__ import annotations

import hashlib
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).parent
sys.path.insert(0, str(EXPERIMENT_DIR))
MODULE_PATH = EXPERIMENT_DIR / "bind_reference_image.py"
SPEC = importlib.util.spec_from_file_location("bind_reference_image", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
binding = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = binding
SPEC.loader.exec_module(binding)


def _graph(path: str, payload: bytes) -> dict[str, object]:
    return {
        "reference_sources": {
            "vllm": {
                "revision": "a" * 40,
                "files": [
                    {
                        "path": path,
                        "bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                ],
            }
        }
    }


class BindReferenceImageTest(unittest.TestCase):
    def test_closes_equal_python_and_native_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "vllm").mkdir()
            (root / "vllm/source.py").write_bytes(b"source")
            (root / "vllm/native.so").write_bytes(b"native")
            result = binding.build_binding(
                _graph("vllm/source.py", b"source"),
                root,
                {},
                ("vllm/native.so",),
            )
            self.assertTrue(result["python_source"]["all_closed"])
            self.assertEqual(result["python_source"]["equal_count"], 1)
            self.assertEqual(len(result["native_artifacts"]), 1)

    def test_requires_exact_allowance_for_a_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "vllm").mkdir()
            (root / "vllm/source.py").write_bytes(b"image")
            with self.assertRaisesRegex(Exception, "without an exact allowance"):
                binding.build_binding(
                    _graph("vllm/source.py", b"upstream"), root, {}, ()
                )
            digest = hashlib.sha256(b"image").hexdigest()
            result = binding.build_binding(
                _graph("vllm/source.py", b"upstream"),
                root,
                {"vllm/source.py": (digest, "reviewed delta")},
                (),
            )
            self.assertEqual(
                result["python_source"]["files"][0]["status"],
                "allowed-mismatch",
            )

    def test_rejects_unused_allowance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "vllm").mkdir()
            (root / "vllm/source.py").write_bytes(b"source")
            with self.assertRaisesRegex(Exception, "not exercised"):
                binding.build_binding(
                    _graph("vllm/source.py", b"source"),
                    root,
                    {"vllm/source.py": (hashlib.sha256(b"source").hexdigest(), "x")},
                    (),
                )


if __name__ == "__main__":
    unittest.main()
