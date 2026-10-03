"""Dump the official Indexer score/top-k computation for the long-context gate.

Runs the exact tensor code of inference/model.py (Indexer.forward, decode
branch) in the reference torch (2.11.0+cu130 in the vLLM image) on random
inputs, for a list of compressed-row counts T:

    logits = torch.einsum("bshd,btd->bsht", q, kv[:, :T])      # bf16
    scores = (logits.relu_() * weights.unsqueeze(-1)).sum(dim=2)
    topk   = scores.topk(min(512, T), dim=-1)[1]

and, for tie-heavy synthetic scores, just `topk`. Each case directory holds
raw little-endian files the C++ gate reads (long_context_test --torch=DIR):
q.bf16 [64,128], kv.bf16 [T,128], weights.bf16 [64] (already scaled by
softmax_scale * n_heads**-0.5 like the model), logits.bf16 [64,T],
scores.bf16 [T], topk.i64 [k], and ties.bf16 / ties_topk.i64 for the
synthetic set. Also checks, in Python, the head-sum order and the top-k tie
rule the Mirage kernels implement (docs/plans/deepseek-v4-0731-long-context.md)
and prints a verdict per case.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def head_sum_mirage(products: np.ndarray, count: int) -> np.ndarray:
    """products: float32 [64, T] -> float32 [T] in torch's reduction order."""
    x = products.astype(np.float32)
    if count == 1:
        s = [np.float32(np.float32(np.float32(np.float32(0) + x[t]) + 0) + 0) + np.float32(0)
             for t in range(64)]
        s = [np.float32(s[t] + s[t + 32]) for t in range(32)]
        offset = 16
        while offset:
            s = [np.float32(s[t] + s[t + offset]) for t in range(offset)]
            offset //= 2
        return np.asarray(s[:1], dtype=np.float32)
    if count % 4 == 0 and count >= 128:
        partial = []
        for y in range(4):
            a = []
            for i in range(4):
                acc = np.zeros(x.shape[1], dtype=np.float32)
                for j in range(4):
                    acc = (acc + x[y + 4 * i + 16 * j]).astype(np.float32)
                a.append(acc)
            partial.append((((a[0] + a[1]).astype(np.float32) + a[2]).astype(np.float32)
                            + a[3]).astype(np.float32))
        return ((partial[0] + partial[2]).astype(np.float32) +
                (partial[1] + partial[3]).astype(np.float32)).astype(np.float32)
    acc = []
    for i in range(4):
        s = np.zeros(x.shape[1], dtype=np.float32)
        for j in range(16):
            s = (s + x[i + 4 * j]).astype(np.float32)
        acc.append(s)
    return ((((acc[0] + acc[1]).astype(np.float32) + acc[2]).astype(np.float32)
             + acc[3]).astype(np.float32))


def topk_mirage(values: torch.Tensor, k: int) -> list[int]:
    """Mirage's torch-2.11 top-k emulation (gather order + regime sort)."""
    bits = values.view(torch.int16).numpy().astype(np.int64) & 0xFFFF
    nan = ((bits & 0x7F80) == 0x7F80) & ((bits & 0x7F) != 0)
    key = np.where(nan, 0xFFFF, np.where(bits & 0x8000, bits ^ 0xFFFF, bits ^ 0x8000))
    kth = np.sort(key)[::-1][k - 1]
    greater = [i for i in range(len(key)) if key[i] > kth]
    equal = [i for i in range(len(key)) if key[i] == kth][: k - len(greater)]
    items = greater + equal
    f = values.float().numpy()

    def gt(a: int, b: int) -> bool:
        na, nb = np.isnan(f[a]), np.isnan(f[b])
        return bool((na and not nb) or (not na and not nb and f[a] > f[b]))

    if k <= 1:
        return items
    if k <= 32:
        keys = items + [0] * (32 - k)
        valid = [True] * k + [False] * (32 - k)

        def step(a: int, b: int, direction: bool) -> None:
            swap = (gt(keys[a], keys[b]) and valid[a]) or not valid[b]
            if swap == direction:
                keys[a], keys[b] = keys[b], keys[a]
                valid[a], valid[b] = valid[b], valid[a]

        size = 2
        while size < 32:
            stride = size // 2
            while stride:
                for t in range(16):
                    pos = 2 * t - (t & (stride - 1))
                    step(pos, pos + stride, (t & (size // 2)) != 0)
                stride //= 2
            size *= 2
        stride = 16
        while stride:
            for t in range(16):
                pos = 2 * t - (t & (stride - 1))
                step(pos, pos + stride, False)
            stride //= 2
        return keys[:k]
    import functools
    return sorted(items, key=functools.cmp_to_key(
        lambda a, b: -1 if gt(a, b) else (1 if gt(b, a) else 0)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--counts", default="1,2,3,4,5,8,16,31,32,33,64,100,127,128,129,"
                        "131,132,256,511,512,513,1000,1024,4096,19999,20000,20001,"
                        "65536,262143,262144")
    parser.add_argument("--seed", type=int, default=20260929)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    verdicts = {}
    for count in (int(item) for item in args.counts.split(",")):
        case = args.output / f"T{count}"
        case.mkdir()
        q = torch.randn(1, 1, 64, 128, device=device).bfloat16()
        kv = torch.randn(1, count, 128, device=device).bfloat16()
        raw_weights = torch.randn(1, 1, 64, device=device).bfloat16()
        with torch.inference_mode():
            weights = raw_weights * (128 ** -0.5 * 64 ** -0.5)
            logits = torch.einsum("bshd,btd->bsht", q, kv)
            pre_relu = logits.clone()  # the model's relu_ is in place
            products = logits.relu_() * weights.unsqueeze(-1)
            scores = products.sum(dim=2)
            k = min(512, count)
            topk = scores.topk(k, dim=-1)[1]
        logits = pre_relu
        (case / "q.bf16").write_bytes(q.cpu().view(torch.int16).numpy().tobytes())
        (case / "kv.bf16").write_bytes(kv.cpu().view(torch.int16).numpy().tobytes())
        (case / "weights.bf16").write_bytes(raw_weights.cpu().view(torch.int16).numpy().tobytes())
        (case / "logits.bf16").write_bytes(logits.cpu().contiguous().view(torch.int16).numpy().tobytes())
        (case / "scores.bf16").write_bytes(scores.cpu().view(torch.int16).numpy().tobytes())
        (case / "topk.i64").write_bytes(topk.cpu().numpy().astype(np.int64).tobytes())
        # Python check of the head-sum order on torch's own products.
        emulated = head_sum_mirage(products[0, 0].float().cpu().numpy(), count)
        emulated_bf16 = torch.from_numpy(np.asarray(emulated, dtype=np.float32).reshape(-1)).bfloat16()
        sum_ok = torch.equal(emulated_bf16.view(torch.int16),
                             scores[0, 0].cpu().reshape(-1).view(torch.int16))
        topk_ok = topk_mirage(scores[0, 0].cpu(), k) == topk[0, 0].cpu().tolist()
        # Tie-heavy synthetic scores through torch.topk.
        levels = int(rng.integers(1, 40))
        ties = torch.from_numpy((rng.integers(0, levels, count) * 0.25 - 1.0).astype(np.float32))
        ties[torch.from_numpy(rng.random(count) < 0.001)] = float("nan")
        ties = ties.bfloat16()
        tie_topk = ties.to(device).topk(k)[1].cpu()
        (case / "ties.bf16").write_bytes(ties.view(torch.int16).numpy().tobytes())
        (case / "ties_topk.i64").write_bytes(tie_topk.numpy().astype(np.int64).tobytes())
        ties_ok = topk_mirage(ties, k) == tie_topk.tolist()
        verdicts[count] = {"head_sum": sum_ok, "topk": topk_ok, "ties_topk": ties_ok}
        print(count, verdicts[count], flush=True)
    (args.output / "verdicts.json").write_text(json.dumps(verdicts, indent=1))
    print("torch", torch.__version__, "all", all(all(v.values()) for v in verdicts.values()))


if __name__ == "__main__":
    main()
