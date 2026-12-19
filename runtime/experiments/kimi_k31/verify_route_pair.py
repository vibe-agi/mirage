"""Compare two isolated K31-V2 captures on the same synthetic token sequence.

The baseline supplies every next token, including after an argmax disagreement.
Compare stored layer state separately from the final target score distribution.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from verify_prefix_state import LAYER_BYTES, STATE_BYTES, prefix_key, read_state


def compare_scores(a, b, teacher):
    if a.shape != b.shape or a.ndim != 2 or not a.size or len(teacher) != len(a):
        raise ValueError("incomplete or unpaired score rows")
    different, choices, tv = [], [], []
    for i, (x, y, label) in enumerate(zip(a, b, teacher)):
        if not np.isfinite(x).all() or not np.isfinite(y).all() or x.argmax() != label:
            raise ValueError("invalid scores or teacher token")
        if not np.array_equal(x, y):
            different.append(i)
        if y.argmax() != label:
            choices.append(i)
        px = np.exp(x.astype("d") - x.max())
        py = np.exp(y.astype("d") - y.max())
        tv.append(float(np.abs(px / px.sum() - py / py.sum()).sum() / 2))
    return dict(rows=len(a), first_different_scores=different[0] if different else None,
                first_different_choice=choices[0] if choices else None, changed_choices=len(choices),
                tv=tv, mean_tv=sum(tv) / len(tv), max_tv=max(tv))


def owned_rows(n, rank):
    return (n // 256) * 64 + min(64, max(0, n % 256 - 64 * rank))


def decode_fp8(bits):
    # E4M3FN, including signed subnormals and the finite top exponent.
    value = bits & 127
    if (value == 127).any():
        raise ValueError("non-finite DSA cache")
    exp = (value >> 3).astype("i")
    frac = (value & 7).astype("f") / 8
    return np.ldexp(np.where(exp, 1 + frac, frac), np.maximum(exp, 1) - 7) * np.where(bits < 128, 1, -1)


def _states(path, rank, n, key):
    with path.open("rb") as stream:
        read_state(stream, rank, n, key)
        stream.seek(0)
        stream.readline(256)

        def take(dtype, count):
            data = np.fromfile(stream, dtype=dtype, count=count)
            if data.size != count:
                raise ValueError("short layer data")
            return data

        def bf16(count):
            return (take("<u2", count).astype("<u4") << 16).view("<f4")

        rows = owned_rows(n, rank)
        for i in range(93):
            if (i + 1) % 4 and i != 92:
                yield i, "state", take("<f4", STATE_BYTES // 4)
                yield i, "conv", bf16((LAYER_BYTES - STATE_BYTES) // 2)
            else:
                latent = decode_fp8(take("u1", rows * 512)).reshape(-1, 128)
                yield i, "kv", latent * take("<f2", rows * 4)[:, None]
                yield i, "position", bf16(rows * 64)
                index = decode_fp8(take("u1", rows * 128)).reshape(-1, 128)
                yield i, "index", index * take("<f2", rows)[:, None]
        # Draft ring and checksum follow the target layers.
        if path.stat().st_size - stream.tell() != 5 * 1024 * 576 * 2 + 32:
            raise ValueError("unexpected V2 snapshot layout")


def compare_capture(baseline, candidate, slot):
    def read(directory, suffix, dtype):
        path = directory / f"{slot}.{suffix}"
        if path.stat().st_size % np.dtype(dtype).itemsize:
            raise ValueError(f"partial element in {path.name}")
        return np.fromfile(path, dtype=dtype)

    ids = read(baseline, "ids", "<u4")
    teacher = read(baseline, "teacher", "<u4")
    if not 1024 <= len(ids) <= 32768 or not np.array_equal(ids, read(candidate, "ids", "<u4")):
        raise ValueError("prefix mismatch")
    if not np.array_equal(teacher, read(candidate, "teacher", "<u4")):
        raise ValueError("teacher mismatch")
    scores = [read(src, "scores", "<f4").reshape(-1, 163840) for src in (baseline, candidate)]
    result = compare_scores(*scores, teacher)
    keys = [prefix_key(src / "k31_v2", ids) for src in (baseline, candidate)]
    totals = {}
    for rank in range(4):
        streams = [_states(src / f"rank-{rank}" / f"prefix-{slot}.bin", rank, len(ids), key)
                   for src, key in zip((baseline, candidate), keys)]
        for (i, name, x), (j, other, y) in zip(*streams, strict=True):
            if (i, name) != (j, other) or not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("invalid or unpaired layer state")
            reference = x.astype("d")
            delta = reference - y
            stat = totals.setdefault((i, name), [0., 0.])
            stat[0] += float(np.sum(delta * delta))
            stat[1] += float(np.sum(reference * reference))
    result["tokens"] = len(ids)
    result["workers"] = [hashlib.sha256((d / "k31_v2").read_bytes()).hexdigest() for d in (baseline, candidate)]
    layers = [{} for _ in range(93)]
    for (i, name), (error, norm) in totals.items():
        if not norm and error:
            raise ValueError("nonzero difference on a zero reference")
        layers[i][name] = (error / norm) ** 0.5 if norm else 0.
    result["relative_l2_by_layer"] = layers
    result["first_changed_layer"] = next((i for i, row in enumerate(layers) if any(row.values())), None)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--slot", type=int, required=True, choices=(0, 1))
    args = parser.parse_args()
    print(json.dumps(compare_capture(args.baseline, args.candidate, args.slot), indent=2, allow_nan=False))
