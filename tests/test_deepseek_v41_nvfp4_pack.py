from __future__ import annotations

import importlib.util
import random
import subprocess
import sys
import unittest
from pathlib import Path

from mirage.adapters.deepseek_v41_nvfp4_pack import (
    _scale_permutation,
    load_nvfp4_kernel_layout,
)
from mirage.errors import MirageError


LAYOUT = Path(__file__).resolve().parent / (
    "fixtures/model_metadata/deepseek-v41-nvfp4-source/kernel-layout.synthetic.json"
)


def _scalar_scale_oracle(logical: bytes, rows: int, columns: int) -> bytes:
    """Frozen byte-address oracle, independent of NumPy shapes/transposes."""
    groups = columns // 16
    physical = bytearray(((rows + 127) // 128) * ((columns + 63) // 64) * 512)
    for row in range(rows):
        for group in range(groups):
            offset = ((row // 128) * ((columns + 63) // 64) * 512 +
                      (group // 4) * 512 + (row % 32) * 16 +
                      ((row % 128) // 32) * 4 + group % 4)
            physical[offset] = logical[row * groups + group]
    return bytes(physical)


class Nvfp4ScalePermutationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = load_nvfp4_kernel_layout(LAYOUT)

    def test_production_shapes_match_scalar_oracle_for_all_byte_values(self):
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy is not installed")
        for rows, columns in ((2304, 5120), (5120, 2304)):
            with self.subTest(rows=rows, columns=columns):
                logical = random.Random(rows).randbytes(rows * (columns // 16))
                self.assertEqual(set(logical), set(range(256)))
                packed = _scale_permutation(logical, rows, columns, self.layout)
                self.assertIs(type(packed), bytes)
                self.assertEqual(packed, _scalar_scale_oracle(logical, rows, columns))

    def test_small_and_padded_shapes_match_scalar_oracle(self):
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy is not installed")
        for rows in (1, 31, 32, 33, 127, 128, 129, 255, 256, 257):
            for groups in (1, 3, 4, 5, 7, 8, 9):
                with self.subTest(rows=rows, groups=groups):
                    logical = random.Random(rows * 100 + groups).randbytes(rows * groups)
                    packed = _scale_permutation(logical, rows, groups * 16, self.layout)
                    self.assertEqual(packed, _scalar_scale_oracle(logical, rows, groups * 16))

    def test_padding_stays_zero_across_row_and_group_boundaries(self):
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy is not installed")
        rows, columns = 130, 144
        groups = columns // 16
        # Nonzero source bytes let the oracle comparison also detect any writes
        # into padding, including the second row block and third group block.
        logical = bytes(index % 255 + 1 for index in range(rows * groups))
        packed = _scale_permutation(logical, rows, columns, self.layout)
        self.assertEqual(packed, _scalar_scale_oracle(logical, rows, columns))
        self.assertEqual(len(packed), 256 * 12)
        self.assertEqual(packed.count(0), 256 * 12 - rows * groups)

    def test_length_and_geometry_rejection_preserve_messages_and_order(self):
        cases = (
            (b"", 4, 64, "NVFP4 scale source length differs"),
            (bytes(15), 4, 64, "NVFP4 scale source length differs"),
            (bytes(17), 4, 64, "NVFP4 scale source length differs"),
            (b"", -1, 64, "NVFP4 scale source length differs"),
            (b"", 0, 64, "NVFP4 scale rows do not satisfy physical padding"),
            (b"", 1, 0, "NVFP4 scale rows do not satisfy physical padding"),
            (b"x", -1, -16, "NVFP4 scale rows do not satisfy physical padding"),
            (b"", 1, 1, "NVFP4 scale columns must use group16"),
            (b"x", 1, 17, "NVFP4 scale columns must use group16"),
            (b"", 1, 17, "NVFP4 scale source length differs"),
        )
        for logical, rows, columns, message in cases:
            with self.subTest(rows=rows, columns=columns, length=len(logical)):
                with self.assertRaises(MirageError) as caught:
                    _scale_permutation(logical, rows, columns, self.layout)
                self.assertEqual(str(caught.exception), message)

    def test_numpy_is_lazy_and_missing_build_dependency_is_clear(self):
        # A fresh process proves importing and inspecting the adapter work even
        # when NumPy cannot be imported; no module cache can hide an eager import.
        script = """
import builtins
from pathlib import Path
original_import = builtins.__import__
def without_numpy(name, *args, **kwargs):
    if name == 'numpy' or name.startswith('numpy.'):
        raise ImportError('NumPy deliberately unavailable')
    return original_import(name, *args, **kwargs)
builtins.__import__ = without_numpy
from mirage.adapters.deepseek_v41_nvfp4_pack import _scale_permutation, load_nvfp4_kernel_layout
from mirage.errors import MirageError
layout = load_nvfp4_kernel_layout(Path(__import__('sys').argv[1]))
for logical, message in (
    (b'', 'NVFP4 scale source length differs'),
    (b'x', 'NVFP4 Build scale packing requires NumPy; install mirage-runtime[build]'),
):
    try:
        _scale_permutation(logical, 1, 16, layout)
    except MirageError as error:
        assert str(error) == message, str(error)
        if logical:
            assert isinstance(error.__cause__, ImportError)
    else:
        raise AssertionError('expected MirageError')
"""
        result = subprocess.run(
            [sys.executable, "-c", script, str(LAYOUT)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
