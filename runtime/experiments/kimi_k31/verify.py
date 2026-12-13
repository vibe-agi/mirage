"""Independent NumPy comparison for the single-token K3.1 MoE probe."""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def table():
    states = np.arange(4096, dtype="<u4")
    halves = (states * np.uint32(636231159)).view("<u2").reshape(-1, 2)
    v = ((halves & 0x8FFF) | 0x3000).view("<f2").astype("f")
    return (v - v.mean(0)) * (np.float32(1) / v.std(0))


def decode_rows(packed, width, bits, book):
    # Rebuild each state's 12 separate bit planes, independent of the C++ two-word reads.
    stream = np.unpackbits(packed.view("u1"), axis=1, bitorder="little")
    q = int(bits * 4)
    s = np.zeros((len(packed), width // 2), dtype=np.uint16)
    for phase, offset in enumerate((0, q // 2)):
        for bit in range(12):
            start = offset + bit
            s[:, phase::2] |= (
                stream[:, start : start + q * (width // 4) : q].astype(np.uint16) << bit
            )
    return book[s].reshape(len(packed), width)


def verify(shard, layer, exe, activation=None, partials=None, ring=None):
    prefix = f"language_model.model.layers.{layer}.block_sparse_moe."
    with shard.open("rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
    mapped = np.memmap(shard, mode="r", dtype="u1")

    def tensor(name):
        h = header[prefix + name]
        a, b = h["data_offsets"]
        dtype = {
            "F16": "<f2",
            "I32": "<u4",
            "F32": "<f4",
            "I8": "i1",
            "U8": "u1",
            "BF16": "<u2",
        }[h["dtype"]]
        v = mapped[8 + size + a : 8 + size + b].view(dtype).reshape(h["shape"])
        if h["dtype"] == "BF16":
            return (v.astype("<u4") << 16).view("<f4")
        return v

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "states.f32"
        cmd = [str(exe.resolve()), str(shard), str(layer), str(path)]
        if activation:
            cmd.append(str(activation))
        log = subprocess.check_output(cmd, text=True)
        print(log, end="", flush=True)
        ids = [
            int(i)
            for i in next(
                s for s in log.splitlines() if s.startswith("experts ")
            ).split()[1:]
        ]
        native = np.fromfile(path, dtype="<f4")
    if native.size != 7168 + 3584 * (1 + len(ids)):
        raise ValueError("incomplete native output")

    def q8(name, x):
        w = tensor("routed_expert_" + name + "_proj.q8_weight")
        scales = tensor("routed_expert_" + name + "_proj.q8_scale")
        return ((w @ x.astype("d")) * scales).astype("f")

    def q6(name, x):
        base = "shared_experts." + name + "_proj.q6_"
        packed, scale, bias = (tensor(base + k) for k in ("packed", "scale", "bias"))
        y = np.empty(len(packed), dtype="f")
        for i in range(0, len(y), 128):
            rows = slice(i, i + 128)
            stream = np.unpackbits(packed[rows], axis=1, bitorder="little")
            codes = stream.reshape(len(stream), -1, 64, 6) @ np.array(
                [1, 2, 4, 8, 16, 32], dtype="u1"
            )
            w = codes.astype("f") * scale[rows, :, None] + bias[rows, :, None]
            y[rows] = w.reshape(len(stream), -1) @ x.astype("d")
        return y

    def situ(gate, up):
        return (4 * np.tanh(gate / 4) / (1 + np.exp(-gate))) * (25 * np.tanh(up / 25))

    book = table()
    hadamard = np.ones((1, 1))
    for _ in range(7):
        hadamard = np.kron(hadamard, [[1, 1], [1, -1]])
    hadamard /= np.sqrt(128)
    bits = tensor("experts.jt_kbits")

    def expert(e, proj, x):
        base = f"experts.{e}.{proj}.jt_"
        signs = tensor("experts.jt_su_dn" if proj == "w2" else "experts.jt_su_gu")
        h = (x * signs * tensor(base + "inv_dpre")).reshape(-1, 128) @ hadamard
        packed = tensor(base + "packed")
        scale = tensor(base + "scale")
        y = np.empty(len(packed), dtype="f")
        for i in range(0, len(y), 256):
            rows = slice(i, i + 256)
            w = decode_rows(packed[rows], len(x), bits[e], book)
            y[rows] = (w @ h.ravel()) * scale[rows]
        return y

    # Compare every stage, including experts outside the routed set that exercise other bit rates.
    def error(actual, ref):
        if actual.shape != ref.shape:
            raise ValueError(f"shape mismatch: {actual.shape} vs {ref.shape}")
        delta = actual.astype("d") - ref
        rel = np.linalg.norm(delta) / max(np.linalg.norm(ref.astype("d")), 1e-12)
        if not np.isfinite(rel) or rel > 2e-5:
            raise ValueError(f"relative L2 error {rel} exceeds 2e-5")
        return rel

    x = (
        np.fromfile(activation, dtype="<f4")
        if activation
        else ((np.arange(7168) * 73 + 19) % 256 - 128).astype("f") / 128
    )
    logits = (tensor("gate.weight") @ x.astype("d")).astype("f")
    scores = 1 / (1 + np.exp(-logits))
    top = np.argsort(-(scores + tensor("gate.e_score_correction_bias")), kind="stable")[
        :16
    ]
    np.testing.assert_array_equal(ids[:16], top)
    weights = scores[top] / scores[top].sum()
    h = q8("down", x)
    error(native[7168:10752], h)
    summed = np.zeros(3584, dtype="f")
    local = np.zeros((4, 3584), dtype="f")
    worst = 0
    for i, e in enumerate(ids):
        mid = situ(expert(e, "w1", h), expert(e, "w3", h))
        out = expert(e, "w2", mid)
        worst = max(
            worst, error(native[10752 + 3584 * i : 10752 + 3584 * (i + 1)], out)
        )
        if i < 16:
            summed += out * weights[i]
            local[e // 224] += out * weights[i]
    if partials:
        received = np.stack(
            [np.fromfile(partials / f"rank{i}.f32", dtype="<f4") for i in range(4)]
        )
        if received.shape != local.shape:
            raise ValueError(
                f"expected four 3584-element partial sums, got {received.shape}"
            )
        worst_rank = max(error(actual, ref) for actual, ref in zip(received, local))
        reduced = ((received[0] + received[1]) + received[2]) + received[3]
        print(
            f"EP4 worst_rank_rel={worst_rank:.3g} sum_rel={error(reduced, summed):.3g}"
        )
    norm = summed / np.sqrt(np.mean(summed.astype("d") ** 2) + 1e-5)
    routed = q8("up", (norm * tensor("routed_expert_norm.weight")).astype("f"))
    shared = q6("down", situ(q6("gate", x), q6("up", x)))
    y = routed + shared
    if ring:
        live = np.fromfile(ring / "latent.f32", dtype="<f4")
        result = np.fromfile(ring / "output.f32", dtype="<f4")
        if partials:
            np.testing.assert_array_equal(live.view("<u4"), reduced.view("<u4"))
        print(
            f"RDMA sum_rel={error(live, summed):.3g} output_rel={error(result, y):.3g} "
            f"max_abs={np.max(np.abs(result - y)):.3g}"
        )
    print(
        f"PASS widths={np.unique(bits[ids]).tolist()} worst_expert_rel={worst:.3g} "
        f"moe_rel={error(native[:7168], y):.3g} max_abs={np.max(np.abs(native[:7168] - y)):.3g}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("layer", type=int)
    parser.add_argument("--exe", type=Path, default=Path("./k31_probe"))
    parser.add_argument("--input", type=Path)
    parser.add_argument(
        "--partials", type=Path, help="directory with rank0.f32 through rank3.f32"
    )
    parser.add_argument("--ring", type=Path, help="directory with ring.py outputs")
    a = parser.parse_args()
    verify(a.shard, a.layer, a.exe, a.input, a.partials, a.ring)
