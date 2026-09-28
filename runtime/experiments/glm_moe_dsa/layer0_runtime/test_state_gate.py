"""Final evidence publication through the filesystem boundary, not CUDA mocks."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_probe


class StateGatePublicationTest(unittest.TestCase):
    def test_success_publishes_once_without_replacing_existing_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            run_probe.publish_review(root, {"completed": True, "case": "first"})
            original = (root / "accepted/review.json").read_bytes()
            self.assertEqual(json.loads(original), {"completed": True, "case": "first"})
            with self.assertRaises(run_probe.aot.AotFreezeError):
                run_probe.publish_review(root, {"completed": True, "case": "second"})
            self.assertEqual((root / "accepted/review.json").read_bytes(), original)
            self.assertEqual(sorted(path.name for path in root.iterdir()), ["accepted"])

    def test_failed_parent_fsync_does_not_leave_a_completed_final_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            parent_inode = root.stat().st_ino
            fsync = os.fsync

            def syncing(fd):
                if os.fstat(fd).st_ino == parent_inode:
                    raise OSError("synthetic final parent fsync failure")
                return fsync(fd)

            with patch("os.fsync", syncing), self.assertRaises(OSError):
                run_probe.publish_review(root, {"completed": True})
            self.assertFalse((root / "accepted").exists())


if __name__ == "__main__":
    unittest.main()
