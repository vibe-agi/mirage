"""Artifact publication race test; fake only the external cuobjdump process."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import admit_cubin as admit


class SelectorArtifactTests(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("MIRAGE_SELECTOR_ORIGINAL_CUBIN"),
        "original pinned binary required",
    )
    def test_embedding_uses_the_same_verified_bytes_after_source_path_changes(self):
        original = Path(os.environ["MIRAGE_SELECTOR_ORIGINAL_CUBIN"]).read_bytes()
        self.assertEqual(admit.source.digest(original), admit.PINS["topk"][0])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            cubin = root / "original.cubin"
            cubin.write_bytes(original)
            args = SimpleNamespace(
                role="topk",
                cubin=cubin,
                cuda_root=root,
                output=root / "receipt.json",
                header=root / "embedded.hpp",
            )
            calls = []

            def cuobjdump(command, **kwargs):
                del kwargs
                self.assertEqual(Path(command[0]).name, "cuobjdump")
                inspected = Path(command[-1])
                # Substitute the public source path before the external tool
                # opens its input. The owned inspected snapshot must not change.
                cubin.write_bytes(b"replacement, never authorized")
                self.assertNotEqual(inspected, cubin)
                self.assertEqual(inspected.read_bytes(), original)
                flag = command[1]
                calls.append(flag)
                output = {
                    "-lelf": "ELF file    1: module.1.sm_120.cubin\n",
                    "-lptx": "No PTX file found\n",
                    "-symbols": "STT_FUNC STO_ENTRY " + admit.PINS["topk"][1] + "\n",
                }[flag]
                return subprocess.CompletedProcess(command, 0, output, "")

            with patch.object(subprocess, "run", side_effect=cuobjdump):
                admit.admit(args)
            text = args.header.read_text()
            body = text.split("selector_topk_cubin[]{", 1)[1].split("};", 1)[0]
            embedded = bytes(
                int(value, 16) for value in body.split(",") if value.strip()
            )
            self.assertEqual(embedded, original)
            self.assertEqual(calls, ["-lelf", "-lptx", "-symbols"])
            self.assertTrue(args.output.is_file())


if __name__ == "__main__":
    unittest.main()
