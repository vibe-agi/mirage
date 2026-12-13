"""Numerical acceptance for the actual k31_stage binary using four independent input frames."""

import argparse
from contextlib import closing
from pathlib import Path

import numpy as np
from pipeline import HIDDEN, Stage, frame_width
from verify import decode_rows, table
from verify_attention import Shard, dsa, kda, rms, sigmoid


def situ(x, y):
    return 4 * np.tanh(x / 4) * sigmoid(x) * 25 * np.tanh(y / 25)


def shared(m, x, name):
    key = "block_sparse_moe.shared_experts." + name + "_proj"
    if m.prefix + key + ".weight" in m.header:
        return m.linear(x, key)
    words = m.tensor(key + ".q6_packed")
    scale = m.tensor(key + ".q6_scale")
    bias = m.tensor(key + ".q6_bias")
    parts = []
    for i in range(0, len(words), 256):
        rows = slice(i, i + 256)
        w = words[rows].astype("<u4").reshape(len(words[rows]), -1, 3)
        triplets = w[:, :, 0] + 256 * w[:, :, 1] + 65536 * w[:, :, 2]
        codes = (
            ((triplets[:, :, None] >> np.arange(0, 24, 6)) & 63)
            .astype("f")
            .reshape(len(w), -1, 64)
        )
        weights = codes * scale[rows, :, None] + bias[rows, :, None]
        parts.append(x @ weights.reshape(len(w), -1).T)
    return np.hstack(parts)


def moe(m, x):
    root = "block_sparse_moe."
    shared_y = shared(m, situ(shared(m, x, "gate"), shared(m, x, "up")), "down")
    prob = sigmoid(m.linear(x, root + "gate"))
    ids = np.argsort(
        -(prob + m.tensor(root + "gate.e_score_correction_bias")), axis=1, kind="stable"
    )[:, :16]
    p = np.take_along_axis(prob, ids, axis=1)
    p /= p.sum(1, keepdims=True)
    latent = m.linear(x, root + "routed_expert_down_proj")
    weights = m.tensor(root + "experts.jt_kbits")
    book = table()
    h = np.ones((1, 1))
    for _ in range(7):
        h = np.kron(h, [[1, 1], [1, -1]])
    h = (h / np.sqrt(128)).astype("f")

    def expert(e, proj, v):
        key = f"{root}experts.{e}.{proj}.jt_"
        signs = m.tensor(root + "experts.jt_su_" + ("dn" if proj == "w2" else "gu"))
        rotated = (v * m.tensor(key + "inv_dpre") * signs).reshape(-1, 128) @ h
        rotated = rotated.reshape(len(v), -1)
        packed = m.tensor(key + "packed")
        pieces = []
        for j in range(0, len(packed), 256):
            decoded = decode_rows(packed[j : j + 256], v.shape[1], weights[e], book)
            pieces.append(rotated @ decoded.T)
        return np.hstack(pieces) * m.tensor(key + "scale")

    # Group by expert to avoid decoding any selected matrix twice.
    values = np.empty((*ids.shape, latent.shape[1]), dtype="f")
    for e in np.unique(ids):
        rows, cols = np.where(ids == e)
        z = latent[rows]
        mid = situ(expert(e, "w1", z), expert(e, "w3", z))
        values[rows, cols] = expert(e, "w2", mid)
    combined = np.einsum("ij,ijk->ik", p, values)
    routed = rms(combined) * m.tensor(root + "routed_expert_norm.weight")
    return shared_y + m.linear(routed, root + "routed_expert_up_proj")


def reference(root, l, frames):
    m = Shard(root / f"model-{l + 1:05}-of-00096.safetensors", l)
    attn = m.prefix
    base = attn.removesuffix("self_attn.")

    def residual(bank, name, norm):
        m.prefix = base
        score = (rms(bank) * m.tensor(name + "_norm.weight")) @ m.tensor(
            name + "_proj.weight"
        ).T
        p = np.exp(score - score.max(1, keepdims=True))
        return rms((bank * p).sum(1) / p.sum(1)) * m.tensor(norm + ".weight")

    bank = frames.copy()
    x = residual(bank, "self_attention_res", "input_layernorm")
    m.prefix = attn
    out = kda(m, x) if attn + "A_log" in m.header else dsa(m, x, np.arange(len(x)))
    if l % 12 == 0:
        bank = np.concatenate((bank, out[:, None]), axis=1)
    else:
        bank[:, -1] += out
    x = residual(bank, "mlp_res", "post_attention_layernorm")
    if l:
        bank[:, -1] += moe(m, x)
    else:
        y = situ(m.linear(x, "mlp.gate_proj"), m.linear(x, "mlp.up_proj"))
        bank[:, -1] += m.linear(y, "mlp.down_proj")
    return bank


def check(root, layer):
    rng = np.random.default_rng(911 + layer)
    frames = rng.standard_normal((4, frame_width(layer) // HIDDEN, HIDDEN), dtype="f")
    with closing(Stage("-", root, layer, layer + 1, 64, 2, False)) as worker:
        worker.response()
        group = worker.forward(frames.tobytes(), 4, 0, "F")
        worker.call("R")
        scalar = b"".join(
            worker.forward(x.tobytes(), 1, i, "F") for i, x in enumerate(frames)
        )
        if group != scalar:
            raise RuntimeError("scalar and batched frame mismatch")
    ref = reference(root / "raw", layer, frames)
    result = np.frombuffer(group, dtype="<f4").reshape(ref.shape)
    # Do not hide a bad new residual by averaging it with the unchanged bank.
    if not np.array_equal(result[:, :-1], ref[:, :-1]):
        raise RuntimeError("residual bank changed")
    last = ref[:, -1] if layer % 12 == 0 else ref[:, -1] - frames[:, -1]
    errors = np.linalg.norm(result[:, -1] - ref[:, -1], axis=1) / np.linalg.norm(
        last, axis=1
    )
    print("layer", layer, "new residual relative L2", errors, flush=True)
    if not np.isfinite(errors).all() or errors.max() > 0.002:
        raise RuntimeError("stage reference mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layers", nargs="+", type=int)
    parser.add_argument("--root", type=Path, default=Path("."))
    opts = parser.parse_args()
    for layer in opts.layers:
        check(opts.root, layer)
