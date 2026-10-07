from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mirage.adapters.deepseek_v41_nvfp4_pack import (
    KERNEL_ID, MIN_SLOT_BYTES, QUANTIZATION_ID, load_nvfp4_kernel_layout,
)
from mirage.errors import MirageError


LAYOUT = next(Path('.superpowers/sdd/2026-10-07-v41-nvfp4/probe-evidence/head').glob('*/kernel-layout.json'))


class Nvfp4PackageContractTest(unittest.TestCase):
    def test_layout_is_pinned_and_validated(self):
        layout = load_nvfp4_kernel_layout(LAYOUT)
        self.assertEqual(layout.code_arch, 'sm_121a')
        self.assertGreaterEqual(MIN_SLOT_BYTES, 19_906_584)
        self.assertEqual(KERNEL_ID, 'deepseek_v41.nvfp4_routed_expert.v1')
        self.assertEqual(QUANTIZATION_ID, 'nvfp4-e2m1-e4m3-group16-w4a4-v1')

    def test_corrupt_layout_hash_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'kernel-layout.json'
            value = json.loads(LAYOUT.read_bytes()); value['layout_sha256'] = '0' * 64
            path.write_text(json.dumps(value))
            with self.assertRaises(MirageError): load_nvfp4_kernel_layout(path)


if __name__ == '__main__':
    unittest.main()
