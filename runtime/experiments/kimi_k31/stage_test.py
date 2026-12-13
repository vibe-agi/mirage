"""Run a resident layer or vocabulary head and check rollback and reset on a GB10."""

from __future__ import annotations

import argparse
import math
from array import array
from pathlib import Path

from pipeline import HIDDEN, LAYERS, VOCAB, Stage, frame_width


def test(directory, layer, output):
    last = layer == LAYERS
    stage = Stage("-", directory, layer, min(layer + 1, LAYERS), 64, 2, last)
    try:
        stage.response()

        def step(seed):
            x = array(
                "f",
                (
                    ((i * 73 + 19 + seed * 19) % 256 - 128) / 128
                    for i in range(frame_width(layer))
                ),
            )
            return stage.forward(x.tobytes(), 1, stage.pos, "G" if last else "F")

        if last:
            rows = stage.embed([163584, 163587, 1200])
            if len(rows) != 3 * HIDDEN * 4:
                raise ValueError("missing embeddings")
        y = step(0)
        stage.call("S 0")
        a = step(1)
        stage.call("S 1")
        step(2)
        stage.call("L 0")
        b = step(1)
        stage.call("R")
        c = step(0)
        if a != b or y != c or not all(map(math.isfinite, array("f", a))) or a == y:
            raise ValueError(f"layer {layer} invalid checkpoint or reset")
        if last:
            stage.call("R")
            for seed, full in enumerate((y, a)):
                inputs = array(
                    "f",
                    (
                        ((i * 73 + 19 + seed * 19) % 256 - 128) / 128
                        for i in range(frame_width(layer))
                    ),
                )
                best = array("f", stage.forward(inputs.tobytes(), 1, seed, "V"))
                logits = array("f", full)
                if list(best) != [logits.index(max(logits))]:
                    raise ValueError(
                        "compact greedy selection disagrees with full logits"
                    )
        if output:
            output.write_bytes(y + a)
        stage.call("R")
        # Include a full 32-row group, four-row tail and scalar tail.
        n = 37
        scalar = [step(i) for i in range(n)]
        followup = step(n)
        stage.call("R")
        mixed = array(
            "f",
            (
                ((i * 73 + 19 + seed * 19) % 256 - 128) / 128
                for seed in range(n)
                for i in range(frame_width(layer))
            ),
        )
        vector = stage.forward(mixed.tobytes(), n, 0, "G" if last else "F")
        if vector != (scalar[-1] if last else b"".join(scalar)) or step(n) != followup:
            raise ValueError("batched prefill mismatch")
        print("PASS", layer, "width", len(y) // 4)
    finally:
        stage.close()


def verify_draft_boundaries(directory, layer):
    if layer == LAYERS:
        raise ValueError("choose a transformer layer")
    stage = Stage("-", directory, layer, layer + 1, 128, 8, False, True)
    try:
        stage.response()

        def step(seed):
            data = array(
                "f",
                (
                    ((i * 73 + seed * 19) % 256 - 128) / 128
                    for i in range(frame_width(layer, True))
                ),
            )
            return stage.forward(data.tobytes(), 1, stage.pos, "F")

        ref = [step(i) for i in range(9)]
        stage.call("R")
        step(0)
        stage.call("S 0")
        for cutoff in (7, 6, 5, 4):
            stage.call("L 0")
            for j in range(1, 6):
                if step(j) != ref[j]:
                    raise ValueError("prefix replay diverged")
                if j < 5:
                    stage.call(f"S {j + 3}")
            stage.call(f"L {cutoff}")
            for j in range(cutoff - 2, 9):
                if step(j) != ref[j]:
                    raise ValueError("draft rollback diverged")
        print("PASS all four draft boundaries", layer)
    finally:
        stage.close()


def check_head(directory, output):
    import numpy as np
    from verify_attention import Shard

    m = Shard(directory / "raw/model-00094-of-00096.safetensors", LAYERS)
    m.prefix = "language_model."
    x = (
        (
            (
                np.arange(frame_width(LAYERS))[None, :] * 73
                + 19
                + np.arange(2)[:, None] * 19
            )
            % 256
            - 128
        )
        / 128
    ).reshape(2, 9, HIDDEN)

    def norm(a):
        return a / np.sqrt(np.square(a).mean(-1, keepdims=True) + 1.0e-5)

    scores = (norm(x) * m.tensor("model.output_attn_res_norm.weight")) @ m.tensor(
        "model.output_attn_res_proj.weight"
    ).T
    probs = np.exp(scores - scores.max(1, keepdims=True))
    h = norm((x * probs).sum(1) / probs.sum(1)) * m.tensor("model.norm.weight")
    weights = m.header["language_model.lm_head.weight"]
    logits = np.fromfile(output, "<f4").reshape(2, VOCAB)
    # Include each GPU's top logit and rows spread across the entire head.
    rows = np.unique(np.r_[np.arange(0, VOCAB, 71), logits.argmax(1)])
    matrix = np.memmap(
        m.path,
        mode="r",
        dtype="<u2",
        offset=m.start + weights["data_offsets"][0],
        shape=(VOCAB, HIDDEN),
    )
    ref = h @ (matrix[rows].astype("<u4") << 16).view("<f4").T
    err = np.linalg.norm(ref - logits[:, rows]) / np.linalg.norm(ref)
    if not err < 2.0e-5:
        raise ValueError(f"LM head projection mismatch {err}")
    print("PASS sampled LM head logits", len(rows), "relative L2", err)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layer", type=int)
    parser.add_argument("--directory", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-head", type=Path)
    parser.add_argument("--draft-boundaries", action="store_true")
    args = parser.parse_args()
    if args.draft_boundaries:
        verify_draft_boundaries(args.directory, args.layer)
    elif args.check_head:
        check_head(args.directory, args.check_head)
    else:
        test(args.directory, args.layer, args.output)
