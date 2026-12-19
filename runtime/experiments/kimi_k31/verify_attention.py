"""Independent CPU oracle for attention_test.cu. Only reads weights and result vectors."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np


def bf(x):
    x = np.ascontiguousarray(x, dtype="<f4").view("<u4")
    return ((x + 32767 + ((x >> 16) & 1)) & 0xFFFF0000).view("<f4")


def sigmoid(a):
    with np.errstate(over="ignore"):
        return 1 / (1 + np.exp(-a))


def rms(x):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)


class Shard:
    def __init__(self, path, layer):
        self.prefix = f"language_model.model.layers.{layer}.self_attn."
        self.path = path
        with path.open("rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            self.start = n + 8
            self.header = json.loads(f.read(n))

    def tensor(self, key, rows=None):
        item = self.header[self.prefix + key]
        typ = {
            "F32": "<f4",
            "BF16": "<u2",
            "F16": "<f2",
            "I8": "i1",
            "I32": "<u4",
            "U8": "u1",
        }[item["dtype"]]
        off = self.start + item["data_offsets"][0]
        a = np.memmap(
            self.path, dtype=typ, mode="r", offset=off, shape=tuple(item["shape"])
        )
        if rows is not None:
            a = a[rows]
        if typ == "<u2":
            return (a.astype("<u4") << 16).view("<f4")
        return a

    def linear(self, x, key):
        if self.prefix + key + ".weight" in self.header:
            return x @ self.tensor(key + ".weight").T
        w = self.tensor(key + ".q8_weight")
        y = np.empty((len(x), len(w)), dtype="f")
        for lo in range(0, len(w), 512):
            y[:, lo : lo + 512] = x @ w[lo : lo + 512].astype("f").T
        return y * self.tensor(key + ".q8_scale")


def kda(m, x):
    def convolve(name):
        raw = bf(m.linear(x, name + "_proj"))
        w = m.tensor(name + "_conv1d.weight")[:, 0]
        rows = np.lib.stride_tricks.sliding_window_view(
            np.pad(raw, ((3, 0), (0, 0))), 4, axis=0
        )
        y = bf((rows * w).sum(axis=2))
        return bf(y * sigmoid(y)).reshape(len(x), 96, 128)

    def l2(v):
        return v / np.sqrt((v * v).sum(-1, keepdims=True) + 1e-6)

    q = l2(convolve("q")) / np.sqrt(np.float32(128))
    k, v = l2(convolve("k")), convolve("v")
    f = bf(m.linear(m.linear(x, "f_a_proj"), "f_b_proj")) + m.tensor("dt_bias")
    rate = np.exp(m.tensor("A_log")[:96, None])
    decay = np.exp(-5 * sigmoid(rate * f.reshape(len(x), 96, 128)))
    beta = bf(sigmoid(bf(m.linear(x, "b_proj"))))
    state = np.zeros((96, 128, 128), dtype="f")
    y = []
    for i in range(len(x)):
        state *= decay[i, :, :, None]
        delta = (v[i] - np.einsum("hij,hi->hj", state, k[i])) * beta[i, :, None]
        state += k[i, :, :, None] * delta[:, None, :]
        y.append(np.einsum("hij,hi->hj", state, q[i]))
    out = rms(bf(y)) * m.tensor("o_norm.weight")
    return m.linear(
        bf(out.reshape(len(x), -1) * sigmoid(bf(m.linear(x, "g_proj")))), "o_proj"
    )


def dsa(m, x, positions):
    hidden = x[positions]
    qa = rms(m.linear(hidden, "q_a_proj")) * m.tensor("q_a_layernorm.weight")
    q = m.linear(qa, "q_b_proj").reshape(-1, 96, 192)
    kv = m.linear(x, "kv_a_proj_with_mqa")
    kv[:, :512] = rms(kv[:, :512]) * m.tensor("kv_a_layernorm.weight")
    kv = bf(kv)
    # Directly expand K and V, independent of the GPU's absorbed query.
    expanded = m.linear(kv[:, :512], "kv_b_proj").reshape(len(x), 96, 256)
    keys = np.concatenate(
        [expanded[:, :, :128], np.broadcast_to(kv[:, None, 512:], (len(x), 96, 64))],
        axis=2,
    )
    index = m.linear(x, "indexer.wk")
    index -= index.mean(-1, keepdims=True)
    index = bf(
        rms(index) * m.tensor("indexer.k_norm.weight") + m.tensor("indexer.k_norm.bias")
    )
    iq = m.linear(qa, "indexer.wq_b").reshape(-1, 32, 128)
    iw = m.linear(hidden, "indexer.weights_proj")
    out = []
    for row, pos in enumerate(positions):
        use = np.arange(pos + 1)
        if len(use) > 2048:
            scores = np.maximum(iq[row] @ index.T, 0).T @ iw[row]
            use = use[np.argsort(-scores[use], kind="stable")[:2048]]
        dot = np.einsum("hd,nhd->nh", q[row], keys[use]) / np.sqrt(192.0)
        prob = np.exp(dot - dot.max(0))
        prob /= prob.sum(0)
        out.append(np.einsum("nh,nhd->hd", prob, expanded[use, :, 128:]))
    return m.linear(
        np.stack(out).reshape(len(hidden), -1).astype("f")
        * sigmoid(m.linear(hidden, "g_proj")),
        "o_proj",
    )


def verify(root, layer, result):
    m = Shard(root / f"model-{layer + 1:05}-of-00096.safetensors", layer)
    gpu = np.fromfile(result, "<f4").reshape(-1, 7168)
    n = len(gpu)
    is_kda = m.prefix + "A_log" in m.header
    if is_kda:
        t = np.arange(n)[:, None]
        x = (((np.arange(7168) * 73 + t * 31 + 19) % 256 - 128) / 128.0).astype("f")
        pos = np.arange(n)
        ref = kda(m, x)
    else:
        u = np.arange(n * 7168, dtype="<u4").reshape(n, 7168) * np.uint32(2654435761)
        u = (u ^ (u >> 16)) * np.uint32(2246822519)
        x = ((u >> 16).astype("f") - 32768) / 32768
        pos = np.unique(np.minimum(np.array([0, 1, 2, 5, 2047, 2048, n - 1]), n - 1))
        ref = dsa(m, x, pos)
    errors = np.linalg.norm((gpu[pos] - ref).astype("d"), axis=1) / np.linalg.norm(
        ref.astype("d"), axis=1
    )
    print("layer", layer, "positions", pos.tolist(), "relative L2", errors.tolist())
    if not np.isfinite(errors).all() or errors.max() > (0.01 if is_kda else 0.002):
        raise SystemExit("attention mismatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("layer", type=int)
    p.add_argument("result", type=Path)
    args = p.parse_args()
    verify(args.root, args.layer, args.result)
