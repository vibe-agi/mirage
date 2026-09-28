"""Compile the real observer against only an external CUDA/CUPTI host adapter."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import protocol


class ObserverHostTests(unittest.TestCase):
    def test_real_observer_copies_ephemeral_resource_and_forwards_one_original_call(self):
        compiler = shutil.which("clang++") or shutil.which("c++")
        if compiler is None:
            self.skipTest("host C++ compiler required")
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw).resolve()
            executable = root / "observer-host"
            sanitizers = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"] if (
                os.environ.get("MIRAGE_MODULE_LINK_HOST_SANITIZERS") == "1"
            ) else []
            build = subprocess.run(
                [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pthread",
                 *sanitizers,
                 "-Ddlsym=module_link_test_dlsym", "-I" + str(HERE / "tests/fakes"),
                 str(HERE / "observer.cpp"), str(HERE / "tests/observer_harness.cpp"), "-o", str(executable)],
                capture_output=True, text=True, timeout=30, check=False,
            )
            self.assertEqual(build.returncode, 0, build.stderr)
            accepted = ("module", "library", "query-load")
            for mode in (*accepted, "unscoped", "query-fail", "callback-mismatch", "resource-short",
                         "subscribe-fail", "enable-fail", "unsubscribe-fail", "original-fail",
                         "wrong-module", "two-resources", "cross-thread"):
                with self.subTest(mode=mode):
                    directory = root / mode
                    directory.mkdir(mode=0o700)
                    child = subprocess.run([str(executable), str(directory), mode],
                                           capture_output=True, text=True, timeout=5, check=False)
                    self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
                    trace = (directory / "trace.jsonl").read_bytes()
                    if mode not in accepted:
                        with self.assertRaises(protocol.s.CaptureError):
                            protocol.verify_trace(trace)
                        continue
                    result = protocol.verify_trace(trace)
                    image = directory / result["image_file"]
                    self.assertEqual(image.read_bytes()[:7], b"\x7fELF\x02\x01\x01")
                    self.assertEqual(image.stat().st_mode & 0o077, 0)
                    self.assertEqual(result["method"], "library-load-return" if mode == "library" else "module-load-return")
                    self.assertEqual(result["load_origin"], "observer-query" if mode == "query-load" else "provider-setup")


if __name__ == "__main__":
    unittest.main()
