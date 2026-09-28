import hashlib
from pathlib import Path
import tempfile
import unittest

from runtime.experiments.deepseek_v41.full_target_build.acquire_plan import _sha256


class FullTargetAcquireTest(unittest.TestCase):
    def test_regular_extent_and_digest_are_checked_from_open_fd(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "shard"
            path.write_bytes(b"official-shard")
            self.assertEqual(_sha256(path, 14), hashlib.sha256(b"official-shard").hexdigest())
            with self.assertRaisesRegex(ValueError, "extent/type"):
                _sha256(path, 13)


if __name__ == "__main__":
    unittest.main()
