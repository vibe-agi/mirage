from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).parent
sys.path.insert(0, str(EXPERIMENT_DIR))
MODULE_PATH = EXPERIMENT_DIR / "freeze_readonly_snapshot.py"
SPEC = importlib.util.spec_from_file_location("freeze_readonly_snapshot", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
freeze = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = freeze
SPEC.loader.exec_module(freeze)


def _acquisition() -> dict[str, object]:
    return {
        "schema_version": 1,
        "source": "hf://owner/model@" + "a" * 40,
        "snapshot_manifest_sha256": "b" * 64,
        "hash_mode": "all",
        "file_count": 1,
        "repository_bytes": 4,
        "content_verified_files": 1,
        "content_verified_bytes": 4,
        "content_manifest_sha256": "c" * 64,
    }


class FreezeReadonlySnapshotTest(unittest.TestCase):
    def test_accepts_closed_readonly_cache(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            cache = Path(raw) / "model"
            blob = cache / "blobs" / "abc"
            snapshot = cache / "snapshots" / ("a" * 40)
            snapshot.mkdir(parents=True)
            blob.parent.mkdir(parents=True)
            blob.write_bytes(b"data")
            (snapshot / "config.json").symlink_to(Path("../../blobs/abc"))
            for path in (blob, snapshot, snapshot.parent, blob.parent, cache):
                path.chmod(path.stat().st_mode & ~0o222)
            result = freeze.freeze_receipt(
                cache,
                snapshot,
                _acquisition(),
                acquisition_sha256="d" * 64,
                replica_role="worker-replica",
            )
            self.assertEqual(result["status"], "pass")
            self.assertEqual(
                result["filesystem_entries"]["writable_regular_files_or_directories"],
                0,
            )

    def test_rejects_writable_blob(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            cache = Path(raw) / "model"
            blob = cache / "blobs" / "abc"
            snapshot = cache / "snapshots" / ("a" * 40)
            snapshot.mkdir(parents=True)
            blob.parent.mkdir(parents=True)
            blob.write_bytes(b"data")
            (snapshot / "config.json").symlink_to(Path("../../blobs/abc"))
            for path in (snapshot, snapshot.parent, blob.parent, cache):
                path.chmod(path.stat().st_mode & ~0o222)
            with self.assertRaisesRegex(freeze.ReadonlySnapshotError, "writable"):
                freeze.freeze_receipt(
                    cache,
                    snapshot,
                    _acquisition(),
                    acquisition_sha256="d" * 64,
                    replica_role="worker-replica",
                )


if __name__ == "__main__":
    unittest.main()
