"""Compare bulk Kimi prefill with the 32-token path and its continuation on one Spark."""

import argparse
import hashlib
import random
from array import array
from contextlib import closing
from pathlib import Path

from pipeline import TENSOR_PREFILL, Stage, frame_width


def check(root, first, last):
    rng = random.Random(1579)
    width = frame_width(first, True)
    data = array("f", (rng.random() * 2 - 1 for _ in range(32 * width))).tobytes()
    with closing(Stage("-", root, first, last, 1 << 20, 2, False, True)) as worker:
        worker.response()

        def frames(chunks):
            worker.call("R")
            h = hashlib.sha256()
            for n in chunks:
                row = worker.pos % 32
                values = (data * ((n + row + 31) // 32))[
                    row * width * 4 : (n + row) * width * 4
                ]
                h.update(worker.forward(values, n, worker.pos, "F"))
            worker.call("S 0")
            suffix = worker.forward(data[: 4 * width], 1, worker.pos, "F")
            worker.call("L 0")
            if worker.forward(data[: 4 * width], 1, worker.pos, "F") != suffix:
                raise RuntimeError("inconsistent restored state")
            return h.digest(), suffix

        # Compare the same math profile. Ragged rows cross both an MMA
        # tile and the switch to indexed sparse attention at position 2048.
        reference = frames([1024, 1024, 256] if TENSOR_PREFILL else [32] * 72)
        if reference != frames([512, 768, 256, 512, 128, 128]):
            raise RuntimeError(f"prefill mismatch {first}..{last}")
        if reference != frames([65, 447, 753, 271, 512, 129, 127]):
            raise RuntimeError(f"padded batch corrupted continuation {first}..{last}")
        print(first, last, "PASS at 2304, including ragged rows and rollback")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int)
    parser.add_argument("--root", type=Path, default=Path("."))
    opt = parser.parse_args()
    check(opt.root, opt.first, opt.last)
