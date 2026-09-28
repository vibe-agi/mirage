from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from mirage.errors import MirageError
from mirage.vllm_patch import patch_routed_experts_capturer

_FIXTURE = '''from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig


def get_routed_experts_attn_gid(kv_cache_config: KVCacheConfig) -> int:
    """Return the full-attention KV cache group used for routed experts."""
    for gid, group in enumerate(kv_cache_config.kv_cache_groups):
        if isinstance(group.kv_cache_spec, FullAttentionSpec):
            return gid
    raise ValueError("Routed-experts capture requires a full-attention KV cache group.")
'''


class VllmPatchTest(unittest.TestCase):
    def test_patches_exact_source_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "capturer.py"
            path.write_text(_FIXTURE)
            self.assertEqual(patch_routed_experts_capturer(path), "patched")
            result = path.read_text()
            self.assertIn("MIRAGE-GLM5-ROUTE-GROUP", result)
            self.assertIn("UniformTypeKVCacheSpecs", result)
            self.assertEqual(
                patch_routed_experts_capturer(path),
                "already_patched",
            )

    def test_fails_closed_on_unknown_source(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "capturer.py"
            path.write_text("# source drift\n")
            with self.assertRaisesRegex(MirageError, "anchor"):
                patch_routed_experts_capturer(path)


if __name__ == "__main__":
    unittest.main()
