"""Numerical cross-check of the 27-block CUDA encoder on a non-square RGB grid."""

import argparse
import math
from pathlib import Path

import numpy as np
from verify_attention import Shard, bf

GH, GW = 4, 6


def reference(root):
    def shard(index, prefix):
        m = Shard(root / f"model-{index:05d}-of-00096.safetensors", 0)
        m.prefix = prefix
        return m.tensor

    vit, proj = shard(96, "vision_tower."), shard(95, "mm_projector.")

    def norm(x, key):
        return bf(
            x
            * vit(key + ".weight")
            / np.sqrt((x * x).mean(-1, keepdims=True) + np.finfo(np.float32).eps)
        )

    rgb = np.arange(GH * GW * 14 * 14 * 3, dtype=np.uint8).reshape(GH, 14, GW, 14, 3)
    x = bf(
        rgb.transpose(0, 2, 4, 1, 3).reshape(-1, 588).astype("f") * np.float32(2 / 255)
        - 1
    )
    x = x @ vit("patch_embed.proj.weight").reshape(1024, -1).T
    grid = vit("patch_embed.pos_emb.weight")

    def interp(n, axis):
        v = (np.arange(n, dtype="f") + 0.5) * 64 / n - 0.5
        f = (v % 1).reshape((-1, 1, 1) if axis == 0 else (1, -1, 1))
        return (
            grid.take(np.floor(v).astype(int), axis, mode="clip") * (1 - f)
            + grid.take(np.floor(v).astype(int) + 1, axis, mode="clip") * f
        )

    grid = interp(GW, 1)
    grid = interp(GH, 0)
    x += grid.reshape(-1, 1024)
    y, z = np.mgrid[:GH, :GW]
    angles = np.stack([z, y], -1)[..., None, :] * 10000 ** (
        -np.arange(32, dtype="f")[:, None] / 32
    )
    phase = np.exp(1j * angles.reshape(1, GH * GW, 64)).astype("complex64")

    def rotary(u):
        return (u.copy().view("complex64") * phase).view("f")

    for i in range(27):
        base = f"encoder.blocks.{i}."
        u = norm(x, base + "norm0") @ vit(base + "wqkv.weight").T
        q, k, v = u.reshape(-1, 3, 12, 128).transpose(1, 2, 0, 3)
        score = rotary(q) @ rotary(k).transpose(0, 2, 1) / math.sqrt(128)
        p = np.exp(score - score.max(-1, keepdims=True))
        a = (p / p.sum(-1, keepdims=True)) @ v
        x += bf(a.transpose(1, 0, 2).reshape(-1, 1536)) @ vit(base + "wo.weight").T
        u = norm(x, base + "norm1") @ vit(base + "mlp.fc0.weight").T
        u = bf(
            u * 0.5 * (1 + np.tanh(math.sqrt(2 / math.pi) * (u + 0.044715 * u * u * u)))
        )
        x += u @ vit(base + "mlp.fc1.weight").T
    x = (
        norm(x, "encoder.final_layernorm")
        .reshape(GH // 2, 2, GW // 2, 2, 1024)
        .transpose(0, 2, 1, 3, 4)
        .reshape(-1, 4096)
    )
    x = x @ proj("proj.0.weight").T
    x = bf(0.5 * x * (1 + np.vectorize(math.erf, otypes=["f"])(x / math.sqrt(2))))
    x = x @ proj("proj.2.weight").T
    return (
        x * proj("post_norm.weight") / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("weights", type=Path)
    ap.add_argument("result", type=Path)
    ap.add_argument(
        "--generate",
        action="store_true",
        help="Run the worker in the parent of the raw directory",
    )
    args = ap.parse_args()
    if args.generate:
        from vision import Vision

        worker = Vision(args.weights.parent)
        try:
            rgb = (bytes(range(256)) * 56)[: GH * GW * 14 * 14 * 3]
            a = worker.image(GH, GW, rgb)
            assert worker.image(GH, GW, rgb) == a
            args.result.write_bytes(a)
        finally:
            worker.close()
    ref = reference(args.weights)
    observed = np.fromfile(args.result, dtype="<f4").reshape(ref.shape)
    errors = np.linalg.norm(ref - observed, axis=1) / np.linalg.norm(ref, axis=1)
    print("vision per-token relative L2", errors)
    assert np.isfinite(errors).all() and errors.max() < 0.03
