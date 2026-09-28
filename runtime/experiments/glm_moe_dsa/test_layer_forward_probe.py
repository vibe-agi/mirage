from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).parent
sys.path.insert(0, str(EXPERIMENT_DIR))
MODULE_PATH = EXPERIMENT_DIR / "layer_forward_probe.py"
SPEC = importlib.util.spec_from_file_location("layer_forward_probe", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
probe = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = probe
SPEC.loader.exec_module(probe)


class LayerForwardProbeTest(unittest.TestCase):
    def test_cache_tiles_and_block_tables_cover_63_to_64(self) -> None:
        self.assertEqual(
            [probe._cache_pages(n, 64) for n in (1, 63, 64, 65, 128)], [1, 1, 1, 2, 2]
        )
        layout = {
            "storage_block_size": 64,
            "physical_blocks_per_logical_page": 2,
            "logical_pages": 2,
            "max_positions": 65,
        }
        for position in (0, 63, 64):
            self.assertEqual(probe._cache_block_table(layout, position), [0, 1, 2, 3])
            self.assertEqual(
                probe._cache_block_table(layout, position, indexer=True), [0, 1]
            )
        for position in (-1, 65, 127, True):
            with self.assertRaises(probe.ForwardProbeError):
                probe._cache_block_table(layout, position)

    def test_legacy_cache_metadata_remains_a_single_tile(self) -> None:
        layout = {"storage_block_size": 64, "physical_blocks_per_logical_page": 1}
        self.assertEqual(probe._cache_block_table(layout, 0), [0])
        with self.assertRaises(probe.ForwardProbeError):
            probe._cache_block_table(layout, 64)
        for maximum, tile in ((0, 64), (True, 64), (65, 0)):
            with self.assertRaises(probe.load_support.ReferenceProbeError):
                probe._cache_pages(maximum, tile)

    def test_canonical_hash_ignores_object_key_order(self) -> None:
        self.assertEqual(
            probe._canonical_sha256({"b": 2, "a": 1}),
            probe._canonical_sha256({"a": 1, "b": 2}),
        )

    def test_read_tensor_row_rejects_missing_tensor_before_importing_cuda(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {}})
            )
            with self.assertRaisesRegex(probe.ForwardProbeError, "absent"):
                probe._read_tensor_row(root, "model.embed_tokens.weight", 0)


if __name__ == "__main__":
    unittest.main()
