import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from runtime.experiments.deepseek_v41.full_target_build.acquire_plan import _sha256, acquire


class FullTargetAcquireTest(unittest.TestCase):
    def test_regular_extent_and_digest_are_checked_from_open_fd(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "shard"
            path.write_bytes(b"official-shard")
            self.assertEqual(_sha256(path, 14), hashlib.sha256(b"official-shard").hexdigest())
            with self.assertRaisesRegex(ValueError, "extent/type"):
                _sha256(path, 13)

    def test_rank_build_plan_selects_resident_and_engram_shards_once(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = {}
            for name in ("a.safetensors", "b.safetensors", "engram.safetensors"):
                payload = name.encode() * 3
                (root / name).write_bytes(payload)
                rows[name] = {"path": name, "bytes": len(payload),
                              "sha256": hashlib.sha256(payload).hexdigest()}
            engram = dict(rows["engram.safetensors"])
            plan = {"schema_version": 1, "kind": "deepseek-v41-rank-package-build-plan",
                    "identity": {"model_id": "m", "revision": "r"},
                    "sources": {"resident_shards": [rows["b.safetensors"], rows["a.safetensors"],
                                                    rows["engram.safetensors"]]},
                    "ranks": [{"engram_tables": [{"layer_id": 1, "shard": engram.pop("path"),
                                                  **engram}]}, {"engram_tables": []}]}
            path = root / "plan.json"
            path.write_text(json.dumps(plan))
            receipt = acquire(path, root, node="head", endpoint="https://example.invalid")
            self.assertEqual([item["path"] for item in receipt["files"]],
                             ["a.safetensors", "b.safetensors", "engram.safetensors"])


if __name__ == "__main__":
    unittest.main()
