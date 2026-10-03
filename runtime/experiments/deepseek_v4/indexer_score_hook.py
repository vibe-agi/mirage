"""ctypes binding of the R-idx Indexer (libmirage_deepseek_v4_indexer_score.so).

Contract R-idx (runtime/backends/deepseek_v4_ffn/include/mirage/backends/
deepseek_v4_ffn/indexer_score.h): the official Indexer einsum
``einsum("bshd,btd->bsht", q, kv)`` -- whose cuBLAS kernel, and so whose bits,
change with the row count t -- is replaced by one pinned tensor-core chain;
relu, the weights, the head sum and ``topk`` stay official. A reference swaps
only the einsum (the same entry point official_reference/reference.py loads
with --indexer-score-lib):

    pinned = PinnedIndexerScore("/path/to/libmirage_deepseek_v4_indexer_score.so")
    logits = pinned.einsum(q, kv)   # bf16 CUDA [b, s, h, 128] x [b, t, 128] -> [b, s, h, t]

The library is built by the CMake target ``mirage_deepseek_v4_indexer_score``
(static CUDA runtime, so it loads next to torch's own runtime); calls run on
torch's current stream.
"""

from __future__ import annotations

import ctypes

import torch


class PinnedIndexerScore:
    def __init__(self, library: str) -> None:
        self.library = ctypes.CDLL(library)
        score = self.library.mirage_v4_indexer_score
        score.restype = ctypes.c_int
        score.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        contract = self.library.mirage_v4_indexer_contract
        contract.restype = ctypes.c_char_p
        contract.argtypes = []
        self.contract = contract().decode()

    def einsum(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        """The pinned ``einsum("bshd,btd->bsht", q, kv)`` (bf16 in, bf16 out)."""
        if (q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16 or not q.is_cuda or
                q.device != kv.device or q.dim() != 4 or kv.dim() != 3 or
                q.shape[0] != kv.shape[0] or q.shape[3] != 128 or kv.shape[2] != 128):
            raise ValueError("R-idx einsum needs bf16 CUDA q [b, s, h, 128] and kv [b, t, 128]")
        batch, queries, heads, _ = q.shape
        rows = kv.shape[1]
        out = torch.empty(batch, queries, heads, rows, dtype=torch.bfloat16, device=q.device)
        if out.numel() == 0:
            # No Indexer rows yet (positions 0..2) or no queries: nothing to
            # score, and torch's empty tensors carry null data pointers.
            return out
        stream = ctypes.c_void_p(torch.cuda.current_stream(q.device).cuda_stream)
        for b in range(batch):
            q_b = q[b].contiguous()
            kv_b = kv[b].contiguous()
            status = self.library.mirage_v4_indexer_score(
                q_b.data_ptr(), kv_b.data_ptr(), out[b].data_ptr(), queries, heads, rows, stream)
            if status:
                raise RuntimeError(f"mirage_v4_indexer_score failed with CUDA error {status}")
        return out
