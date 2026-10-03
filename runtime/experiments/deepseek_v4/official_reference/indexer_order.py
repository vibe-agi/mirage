"""Executable model of the official decode-path Indexer ordering (torch 2.11 CUDA).

Two library behaviours decide which compressed rows a ratio-4 query attends
to, and in which order; Mirage must reproduce both bit for bit.

A. Head sum ``(relu(score) * w).sum(dim=2)`` of the decode score tensor
   ``[1, 1, H, t]`` (BF16 in, FP32 accumulate, one BF16 rounding).  Torch's
   ``Reduce.cuh`` picks the per-output reduction tree from (t, H):
   ``index_head_sum_order`` returns it and ``index_head_sum`` evaluates it.
   For H = 64 (TP1 / Mirage M-v1): t % 4 == 0 and t >= 128 -> the 64 heads are
   split over 4 y-threads (thread y takes heads y, y+4, ...; 4 interleaved
   accumulators inside), then a block-y tree; other t >= 2 -> one thread per
   output with 4 interleaved accumulators (h mod 4); t == 1 -> a 64-lane tree.
   For H = 32 (official TP2 per rank) it is always the 4-accumulator form.

B. ``index_score.topk(min(512, rows))`` (``TensorTopK.{cpp,cu}``, ``Sort.cu``):
   ``should_use_sort`` is ROCm-only, so selection always uses ``gatherTopK``
   (single- or multi-block).  Both find the k-th value by radix select, write
   every element strictly greater in ascending index order, then elements
   equal to it in ascending index order until k slots are filled.  The k
   results are then sorted by ``sortKeyValueInplace(stable=false)``:
   k <= 32 -> ``SmallBitonicSort`` (32-wide network, ``GTOp<K, true>``, unstable);
   32 < k <= 128 -> ``WarpMergeSort`` (stable, comparator order);
   128 < k <= 4096 -> ``MediumRadixSort`` (stable, radix-key order).
   Keys use the radix order of ``TopKTypeConfig`` (-0.0 < +0.0 for selection);
   NaN is not modelled (the scorer cannot produce it from finite inputs).

Both are validated against the GPU by ``probe_row_invariance.py --groups torch``
(``topk_order_model``, ``index_head_sum_rule``).
"""

from __future__ import annotations

import struct

import numpy as np


def _last_pow2(n: int) -> int:
    return 1 << (int(n).bit_length() - 1)


def index_head_sum_order(t: int, heads: int = 64) -> str:
    """Reduce.cuh setReduceConfig for sum(dim=2) of a contiguous [1, 1, heads, t]
    BF16 tensor: 'lanes' (t == 1), 'ilp4', or 'ysplitK'."""
    if t == 1:
        return "lanes"
    vec = 4 if t % 4 == 0 else 2 if t % 2 == 0 else 1      # get_output_vec_size
    max_threads = 512 // vec
    dim0, dim1 = t // vec, heads
    d0 = max_threads if dim0 >= max_threads else _last_pow2(dim0)
    d1 = max_threads if dim1 >= max_threads else _last_pow2(dim1)
    width = min(d0, 32)
    height = min(d1, max_threads // width)
    split = heads >= min(height * 16, 256)                   # split_across_warps
    return f"ysplit{height}" if split else "ilp4"


def bf16_round(values: np.ndarray) -> np.ndarray:
    """FP32 -> BF16 round-to-nearest-even, returned as FP32 (finite inputs)."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32).astype(np.uint64)
    bits = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16
    return bits.astype(np.uint32).view(np.float32)


def _ilp4(rows: list) -> np.ndarray:
    acc = [np.zeros_like(rows[0]) for _ in range(4)]
    for n, row in enumerate(rows):
        acc[n % 4] = (acc[n % 4] + row).astype(np.float32)
    return (((acc[0] + acc[1]).astype(np.float32) + acc[2]).astype(np.float32)
            + acc[3]).astype(np.float32)


def index_head_sum(products: np.ndarray) -> np.ndarray:
    """products: FP32 array [heads, t] holding the BF16 products relu(s)*w.
    Returns the BF16 head sums (as FP32) exactly as the official decode path."""
    heads, t = products.shape
    products = products.astype(np.float32)
    order = index_head_sum_order(t, heads)
    if order == "lanes":        # heads lanes, shared step (if > 32), then shuffle-down
        # each lane starts from the reduction identity +0.0 (so -0.0 becomes +0.0)
        lanes = [(np.zeros_like(products[h]) + products[h]).astype(np.float32)
                 for h in range(heads)]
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
    partial = [_ilp4([products[h] for h in range(y, heads, split)]) for y in range(split)]
    offset = split // 2
    while offset > 0:
        for y in range(offset):
            partial[y] = (partial[y] + partial[y + offset]).astype(np.float32)
        offset //= 2
    return bf16_round(partial[0])


def radix_key(value: float) -> int:
    """TopKTypeConfig<float>::convert (BF16 values order identically in FP32)."""
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    return bits ^ (0xFFFFFFFF if bits & 0x80000000 else 0x80000000)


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
    """Indices returned by CUDA ``torch.topk(scores, k)`` (largest, sorted)."""
    n = len(scores)
    if not 0 < k <= n:
        raise ValueError("need 0 < k <= len(scores)")
    if k > 4096:
        raise ValueError("k > 4096 uses at::sort; not modelled")
    keys = [radix_key(v) for v in scores]
    kth = sorted(keys, reverse=True)[k - 1]
    greater = [i for i in range(n) if keys[i] > kth]
    equal = [i for i in range(n) if keys[i] == kth][:k - len(greater)]
    gathered = greater + equal
    if k == 1:
        return gathered
    if k <= 32:
        return [i for _, i in bitonic32_descending([(scores[i], i) for i in gathered])]
    if k <= 128:  # WarpMergeSort: stable under the value comparator
        return sorted(gathered, key=lambda i: -scores[i])
    return sorted(gathered, key=lambda i: -keys[i])  # MediumRadixSort: stable, radix key


def indexer_topk(scores: list[float], position: int, index_topk: int = 512,
                 ratio: int = 4) -> list[int]:
    """Decode-path Indexer selection for the query at ``position`` (contract R)."""
    rows = (position + 1) // ratio
    if rows == 0:
        return []
    return topk_order(list(scores[:rows]), min(index_topk, rows))


if __name__ == "__main__":
    for count in (2, 3, 5, 8, 16, 31, 32, 33):
        print(count, topk_order([1.0] * count, count))
