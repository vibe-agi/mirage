"""Vocabulary / Engram embeddings that read their rank's rows on demand.

The official ``ParallelEmbedding`` and ``ParallelEngramEmbedding`` hold a rank's whole
shard (the Engram tables have 384,006,168 and 384,016,682 rows).  These replacements keep
the official ``forward`` statement for statement; only ``F.embedding(local, self.weight)``
becomes a read of exactly those rows of this rank's shard from the checkpoint, which is
the same bytes.  Masking, dequantization, the masked zero fill and the value+0
``dist.all_reduce`` are unchanged.
"""

from __future__ import annotations

from official_source import require


def demand_row_classes(official):
    """Return (Embedding, EngramEmbedding) bound to the official module's globals."""
    torch, nn = official.torch, official.nn

    class RowSource(nn.Module):
        def bind(self, ckpt, *names):
            self.source = (ckpt, names)

        def rows(self, local: torch.Tensor, which: int) -> torch.Tensor:
            ckpt, names = self.source
            flat = (local.reshape(-1) + self.vocab_start_idx).tolist()
            require(
                all(row < self.num_rows for row in flat),
                "table row outside the checkpoint",
            )
            values = ckpt.rows(names[which], flat).to(local.device)
            return values.reshape(*local.shape, values.size(-1))

    class DemandRowEmbedding(RowSource):
        """ParallelEmbedding (vocab shard per rank, BF16 value+0 all-reduce)."""

        def __init__(self, vocab_size: int, dim: int):
            super().__init__()
            world = official.world_size
            require(vocab_size % world == 0, "vocabulary not divisible by world size")
            self.vocab_size, self.dim, self.num_rows = vocab_size, dim, vocab_size
            self.part_vocab_size = vocab_size // world
            self.vocab_start_idx = official.rank * self.part_vocab_size
            self.vocab_end_idx = self.vocab_start_idx + self.part_vocab_size

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if official.world_size > 1:
                mask = (x < self.vocab_start_idx) | (x >= self.vocab_end_idx)
                x = x - self.vocab_start_idx
                x[mask] = 0
            y = self.rows(x, 0)  # == F.embedding(x, self.weight)
            if official.world_size > 1:
                y[mask] = 0
                official.dist.all_reduce(y)
            return y

    class DemandRowEngramEmbedding(RowSource):
        """ParallelEngramEmbedding (row halves, FP8 rows dequantized on lookup)."""

        def __init__(self, num_embeddings: int, dim: int):
            super().__init__()
            world = official.world_size
            self.num_embeddings, self.dim, self.num_rows = (
                num_embeddings,
                dim,
                num_embeddings,
            )
            self.part_num_embeddings = (num_embeddings + world - 1) // world
            self.vocab_start_idx = official.rank * self.part_num_embeddings
            self.vocab_end_idx = self.vocab_start_idx + self.part_num_embeddings
            self.block_size = official.fp8_block_size

        def forward(self, indices: torch.Tensor) -> torch.Tensor:
            mask = (indices < self.vocab_start_idx) | (indices >= self.vocab_end_idx)
            local_indices = indices - self.vocab_start_idx
            local_indices = local_indices.masked_fill(mask, 0)
            values = self.rows(
                local_indices, 0
            )  # == F.embedding(local_indices, self.weight)
            scales = self.rows(
                local_indices, 1
            )  # == F.embedding(local_indices, self.scale)
            values = values.float().unflatten(
                -1, (-1, self.block_size)
            ) * scales.float().unsqueeze(-1)
            values = values.flatten(-2).to(torch.bfloat16)
            values = values.masked_fill(mask.unsqueeze(-1), 0)
            if official.world_size > 1:
                official.dist.all_reduce(values)
            return values

    return DemandRowEmbedding, DemandRowEngramEmbedding
