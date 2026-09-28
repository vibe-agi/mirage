"""CPU-only checks; numerical acceptance is woa_driver on both real TP operands."""
import os
from pathlib import Path
import tempfile
import unittest

from freeze_woa import parameter_layout, regular


class ContractTests(unittest.TestCase):
    def test_native_parameter_packing_is_exact(self):
        rows = [(i, i * 8, 8) for i in range(7)]
        rows += [(i, 56 + (i - 7) * 4, 4) for i in range(7, 13)]
        rows += [(i, 128 + (i - 13) * 128, 128) for i in range(13, 18)]
        dump = "\n".join(f"Attribute: EIATTR_KPARAM_INFO\nOrdinal: {i} Offset: {at} Size: {size}"
                         for i, at, size in reversed(rows))
        self.assertEqual(parameter_layout(dump), rows)
        with self.assertRaises(ValueError):
            parameter_layout(dump.replace("Offset: 640", "Offset: 639"))
        with self.assertRaises(ValueError):
            parameter_layout(dump + dump)

    def test_regular_fd_guard_rejects_fifo_and_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            file = root / "bytes"
            file.write_bytes(b"test")
            self.assertEqual(regular(file, 4), b"test")
            with self.assertRaises(ValueError):
                regular(file, 3)
            fifo = root / "fifo"
            os.mkfifo(fifo)
            with self.assertRaises(ValueError):
                regular(fifo, 4)
            link = root / "link"
            link.symlink_to(file)
            with self.assertRaises(ValueError):
                regular(link, 4)
            with self.assertRaises(ValueError):
                regular(root, 4)


if __name__ == "__main__":
    unittest.main()
