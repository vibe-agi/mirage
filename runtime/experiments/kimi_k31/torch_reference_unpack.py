"""Only the trellis expansion uses a custom GPU kernel. All projections use PyTorch."""

import torch
import triton
import triton.language as tl


@triton.jit
def _expand(data, offsets, rates, book, out, rows: tl.constexpr, cols: tl.constexpr, block: tl.constexpr):
    expert = tl.program_id(2)
    row = tl.program_id(1)
    pair = tl.program_id(0) * block + tl.arange(0, block)
    rate = tl.load(rates + expert)
    bit = pair // 2 * rate + (pair % 2) * (rate // 2)
    stride = cols * rate // 128 + 2
    word = tl.load(offsets + expert) + row * stride + bit // 32
    low = tl.load(data + word).to(tl.uint32).to(tl.uint64)
    high = tl.load(data + word + 1).to(tl.uint32).to(tl.uint64)
    code = (((low | (high << 32)) >> (bit % 32).to(tl.uint64)) & 4095).to(tl.int32)
    pos = (expert * rows + row) * cols + 2 * pair
    tl.store(out + pos, tl.load(book + 2 * code))
    tl.store(out + pos + 1, tl.load(book + 2 * code + 1))


def decode(data, offsets, rates, book, rows, cols):
    if cols % 512:
        raise ValueError("need complete tiles")
    result = torch.empty(len(offsets), rows, cols, device=data.device, dtype=torch.bfloat16)
    # Round once in PyTorch, including when the Triton interpreter truncates BF16 stores.
    _expand[cols // 512, rows, len(offsets)](data, offsets, rates, book.bfloat16(), result, rows, cols, 256)
    return result
