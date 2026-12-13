"""Round-trip real KDA, DSA or DFlash prefix state in a temporary worker cache."""

import argparse
import hashlib
import os
import tempfile
from array import array
from contextlib import closing
from pathlib import Path

from pipeline import LAYERS, Stage, frame_width


def test(layer, root, folder):
    draft = layer == LAYERS
    os.environ["MIRAGE_K31_PREFIX_DIR"] = str(folder)

    def stage():
        return Stage("-", root, layer, min(layer + 1, LAYERS), 2048, 2, draft, draft)

    cmd = "0 1040 " + hashlib.sha256(b"test-prefix").hexdigest()
    x = array(
        "f", (((i * 19) % 256 - 128) / 128 for i in range(frame_width(layer, draft)))
    )

    def advance(worker):
        if draft:
            return worker.propose(163589)
        return worker.forward(x.tobytes(), 1, worker.pos, "F")

    with closing(stage()) as worker:
        worker.response()
        if draft:
            worker.forward(x[: frame_width(layer)].tobytes() * 16, 16, 0, "p")
        else:
            worker.forward(x.tobytes() * 16, 16, 0, "P")
        for _ in range(32):
            worker.forward(x.tobytes() * 32, 32, worker.pos, "P")
        if array("f", worker.call("W " + cmd, count=1))[0] != 1:
            raise RuntimeError("failed to save prefix")
        expect = advance(worker)
    with closing(stage()) as worker:
        worker.response()
        if array("f", worker.call("H " + cmd, count=1))[0] != 1:
            raise RuntimeError("prefix not found")
        if array("f", worker.call("I " + cmd, count=1))[0] != 1 or worker.pos != 1040:
            raise RuntimeError("failed to reload")
        if advance(worker) != expect:
            raise RuntimeError("continuation differs after restart")
        with (folder / "prefix-0.bin").open("r+b") as f:
            f.seek(1024)
            v = f.read(1)
            f.seek(1024)
            f.write(bytes([v[0] ^ 1]))
        if array("f", worker.call("I " + cmd, count=1))[0] or worker.pos:
            raise RuntimeError("corrupt prefix reused")
    print("PASS", layer, "restart, continuation, corruption")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layer", type=int)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        test(args.layer, args.root, Path(tmp))
