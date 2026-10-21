"""Executable models of the official V4.1 decode-path selection arithmetic (torch 2.13).

Mirage must reproduce these library behaviours bit for bit (contract R); each model is
validated against the GPU by ``probe_rules.py`` (results in the V1 report).  For one
decode query at position p of a layer with compress ratio r (c = (p + 1) // r rows):

A. Indexer score, per rank of world N (32 / N local heads: 16 at TP2, 8 at TP4):
   ``s_h[t] = bf16(einsum)``  (R-idx: the pinned kernel), ``x_h[t] = bf16(relu(s_h[t]) *
   w_h)`` with ``w_h = bf16(weights_proj(x)[h] * 2**-6)``, then ``score_r[t] = bf16(sum_h
   x_h[t])`` in torch's reduction order for (c, heads): ``index_head_sum_order`` /
   ``index_head_sum``.  The ranks' scores are then all-reduced in BF16 by R4, the
   rank-ordered fold rounded after every add: ``bf16_r4`` (= ``bf16_all_reduce``, one
   rounding of the exact sum, at N = 2); ``index_score`` is the whole of A.

   The head-sum trees (Reduce.cuh of a contiguous [1, 1, H, c] BF16 tensor, sum(dim=2)):
     c = 1, "lanes" (block.x over the heads, warp shuffles with decreasing offsets):
       H = 16: s_h = 0 + x_h; s_h += s_{h+8}; s_h += s_{h+4}; s_h += s_{h+2}; s_0 + s_1
       H = 8:  s_h = 0 + x_h; s_h += s_{h+4}; s_h += s_{h+2}; s_0 + s_1
     c >= 2, "ilp4" (one thread per output column, vt0 = 4 interleaved accumulators):
       H = 16: acc_i = (((0 + x_i) + x_{i+4}) + x_{i+8}) + x_{i+12}
       H = 8:  acc_i = (0 + x_i) + x_{i+4}
       then ((acc_0 + acc_1) + acc_2) + acc_3, one RN to BF16.
   H = 16 was probed on GB10 (torch 2.13).  H = 8 is derived from the same source: with
   values_per_thread = H = 8 < min(16 block.y, 256) the warp split never happens, so the
   same two configurations apply for every c (``index_head_sum_order(c, 8)``).  The
   derivation is checked on CPU by an executable port of Reduce.cuh
   (tests/test_deepseek_v41_reference_tpn.py, which reproduces the probed 16-head rules)
   and on GB10 by ``probe_row_invariance.py --groups rules`` (``head_sum_rule_h8``).
B. Candidate source (layer 20): ``candidate_mask`` = select_candidate_blocks for one query:
   block maxima over 8 positions (-inf padded), the block holding position c - 1 pinned
   to +inf, ``topk(min(2048, blocks))`` (only the SET matters; ties at the boundary follow
   ``topk_selection``), unreachable (-inf) picks dropped.
C. Index list: ``indexer_list`` = ``score.topk(min(512, c), sorted=False).indices.sort()``:
   only the SET survives the sort; ``topk_selection`` gives it.  Layers 24/28/32/36 first
   mask non-candidates to -inf (never selected in decode: >= 512 candidates exist
   whenever c > 512).
D. Router: ``(scores + bias).topk(6)`` (sorted) -- the ORDER matters because the weights
   are normalised by a sum over the six in that order: ``topk_order``.

``topk_selection``: the k-th largest key by radix select, then every key strictly greater
and the equal keys in ascending index order until k are taken.  Keys are
``TopKTypeConfig`` radix keys, so -0.0 < +0.0 and -inf/+inf order as numbers; NaN is not
modelled (the scorer cannot produce it from finite inputs).
``topk_order`` (sorted=True): the gathered k (strictly greater ascending index, then
ties ascending index) sorted by ``sortKeyValueInplace``: k <= 32 bitonic network
(``GTOp<K, true>``, unstable), 32 < k <= 128 stable by value, 128 < k <= 4096 stable by
radix key.
"""

from __future__ import annotations

import math
import struct

import numpy as np


def _last_pow2(n: int) -> int:
    return 1 << (int(n).bit_length() - 1)


def index_head_sum_order(t: int, heads: int = 16) -> str:
    """Reduce.cuh setReduceConfig for sum(dim=2) of a contiguous [1, 1, heads, t]
    tensor: 'lanes' (t == 1), 'ilp4' (one thread per output, 4 interleaved
    accumulators) or 'ysplitK' (heads split over K y-threads, then a block-y tree)."""
    if t == 1:
        return "lanes"
    vec = 4 if t % 4 == 0 else 2 if t % 2 == 0 else 1  # get_output_vec_size
    max_threads = 512 // vec
    dim0, dim1 = t // vec, heads
    d0 = max_threads if dim0 >= max_threads else _last_pow2(dim0)
    d1 = max_threads if dim1 >= max_threads else _last_pow2(dim1)
    width = min(d0, 32)
    height = min(d1, max_threads // width)
    split = heads >= min(height * 16, 256)  # split_across_warps
    return f"ysplit{height}" if split else "ilp4"


def bf16_round(values) -> np.ndarray:
    """FP32 -> BF16 round-to-nearest-even, returned as FP32 (finite inputs)."""
    bits = (
        np.ascontiguousarray(values, dtype=np.float32).view(np.uint32).astype(np.uint64)
    )
    bits = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16
    return bits.astype(np.uint32).view(np.float32)


def _ilp4(rows: list) -> np.ndarray:
    acc = [np.zeros_like(rows[0]) for _ in range(4)]
    for n, row in enumerate(rows):
        acc[n % 4] = (acc[n % 4] + row).astype(np.float32)
    return (
        ((acc[0] + acc[1]).astype(np.float32) + acc[2]).astype(np.float32) + acc[3]
    ).astype(np.float32)


def index_head_sum(products: np.ndarray, order: str | None = None) -> np.ndarray:
    """products: FP32 [heads, t] holding the BF16 products relu(s) * w.  Returns the BF16
    head sums (as FP32) in the reduction order torch uses for (t, heads)."""
    heads, t = products.shape
    products = products.astype(np.float32)
    order = order or index_head_sum_order(t, heads)
    if order == "lanes":
        lanes = [
            (np.zeros_like(products[h]) + products[h]).astype(np.float32)
            for h in range(heads)
        ]
        width = heads
        while width > 1:
            half = width // 2
            for lane in range(half):
                lanes[lane] = (lanes[lane] + lanes[lane + half]).astype(np.float32)
            width = half
        return bf16_round(lanes[0])
    if order == "ilp4":
        return bf16_round(_ilp4([products[h] for h in range(heads)]))
    split = int(order.removeprefix("ysplit"))
    partial = [
        _ilp4([products[h] for h in range(y, heads, split)]) for y in range(split)
    ]
    offset = split // 2
    while offset > 0:
        for y in range(offset):
            partial[y] = (partial[y] + partial[y + offset]).astype(np.float32)
        offset //= 2
    return bf16_round(partial[0])


def relu_weight_products(scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """bf16(relu(s) * w): scores BF16-valued FP32 [heads, t], weights [heads]."""
    relu = np.maximum(scores.astype(np.float32), np.float32(0.0))
    return bf16_round(relu * weights.astype(np.float32)[:, None])


def bf16_all_reduce(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Two-rank BF16 SUM all-reduce (NCCL __hadd == RN of the exact sum)."""
    return bf16_round(a.astype(np.float32) + b.astype(np.float32))


def bf16_r4(parts: list) -> np.ndarray:
    """R4 in BF16: rank-ordered left fold, each add in FP32 then RN to BF16 (N >= 2)."""
    result = bf16_all_reduce(parts[0], parts[1])
    for part in parts[2:]:
        result = bf16_all_reduce(result, part)
    return result


def index_score(products_by_rank: list) -> np.ndarray:
    """A. for one decode query at world N: products_by_rank[r] is rank r's FP32 [32/N, c]
    of BF16 products relu(s) * w; per-rank head sum in torch's order, then R4 BF16."""
    return bf16_r4([index_head_sum(products) for products in products_by_rank])


def radix_key(value: float) -> int:
    """TopKTypeConfig<float>::convert (BF16 values order identically in FP32)."""
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    return bits ^ (0xFFFFFFFF if bits & 0x80000000 else 0x80000000)


def _gathered(scores: list[float], k: int) -> list[int]:
    n = len(scores)
    if not 0 < k <= n:
        raise ValueError("need 0 < k <= len(scores)")
    keys = [radix_key(v) for v in scores]
    kth = sorted(keys, reverse=True)[k - 1]
    greater = [i for i in range(n) if keys[i] > kth]
    equal = [i for i in range(n) if keys[i] == kth][: k - len(greater)]
    return greater + equal


def topk_selection(scores: list[float], k: int) -> list[int]:
    """The index SET of ``torch.topk(scores, k)`` (any ``sorted``), ascending."""
    return sorted(_gathered(scores, k))


def bitonic32_descending(pairs: list[tuple[float, int]]) -> list[tuple[float, int]]:
    """SortUtils.cuh bitonicSort<32> with GTOp<K,true>, invalid slots last."""
    size_total = 32
    keys = [p[0] for p in pairs] + [0.0] * (size_total - len(pairs))
    vals = [p[1] for p in pairs] + [-1] * (size_total - len(pairs))
    valid = [True] * len(pairs) + [False] * (size_total - len(pairs))

    def swap(a: int, b: int, direction: bool) -> None:
        do = (keys[a] > keys[b] and valid[a]) or not valid[b]
        if do == direction:
            keys[a], keys[b] = keys[b], keys[a]
            vals[a], vals[b] = vals[b], vals[a]
            valid[a], valid[b] = valid[b], valid[a]

    size = 2
    while size < size_total:
        stride = size // 2
        while stride > 0:
            for tid in range(size_total // 2):
                flag = (tid & (size // 2)) != 0
                pos = 2 * tid - (tid & (stride - 1))
                swap(pos, pos + stride, flag)
            stride //= 2
        size *= 2
    stride = size_total // 2
    while stride > 0:
        for tid in range(size_total // 2):
            pos = 2 * tid - (tid & (stride - 1))
            swap(pos, pos + stride, False)
        stride //= 2
    return [(keys[i], vals[i]) for i in range(len(pairs))]


def topk_order(scores: list[float], k: int) -> list[int]:
    """Indices returned by CUDA ``torch.topk(scores, k)`` (largest, sorted=True)."""
    if k > 4096:
        raise ValueError("k > 4096 uses at::sort; not modelled")
    gathered = _gathered(scores, k)
    if k == 1:
        return gathered
    if k <= 32:
        return [i for _, i in bitonic32_descending([(scores[i], i) for i in gathered])]
    if k <= 128:
        return sorted(gathered, key=lambda i: -scores[i])
    keys = {i: radix_key(scores[i]) for i in gathered}
    return sorted(gathered, key=lambda i: -keys[i])


def indexer_list(
    scores: list[float], compress_len: int, *, ratio: int, topk: int = 512
) -> list[int]:
    """Decode-path compressed rows selected for one query (before the +offset)."""
    if compress_len == 0:
        return []
    width = compress_len
    return topk_selection(list(scores[:width]), min(topk, width))


def candidate_mask(
    logits: list[float],
    compress_len: int,
    *,
    topk_blocks: int = 2048,
    block_size: int = 8,
) -> list[bool]:
    """select_candidate_blocks for one decode query: bool per position of ``logits``."""
    width = len(logits)
    blocks = math.ceil(width / block_size)
    padded = list(logits) + [float("-inf")] * (blocks * block_size - width)
    scores = [max(padded[b * block_size : (b + 1) * block_size]) for b in range(blocks)]
    last = (compress_len - 1) // block_size
    scores[last] = float("inf")
    chosen = _gathered(scores, min(topk_blocks, blocks))
    keep = [False] * blocks
    for block in chosen:
        keep[block] = scores[block] > float("-inf")
    return [keep[i // block_size] for i in range(width)]


def router_order(biased_scores: list[float], k: int = 6) -> list[int]:
    """Gate: ``(scores + bias).topk(k)[1]`` (sorted=True) -- order matters."""
    return topk_order(biased_scores, k)


if __name__ == "__main__":
    for count in (2, 3, 5, 6, 8, 16, 31, 32, 33):
        print(count, topk_order([1.0] * count, min(count, 6)))
