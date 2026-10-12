"""DeepSeek-V4.1 NVFP4 routed experts, TP2 column split ("colsplit2").

The Python mirror of runtime/backends/deepseek_v41_ffn/include/mirage/backends/
deepseek_v41_ffn/nvfp4_colsplit.hpp (tests/test_deepseek_v41_nvfp4_colsplit.py
pins both against each other). Rank r's colsplit2 block holds rank r's half of
one expert in the full NVFP4 layout's format with N halved: W1/W3 output rows
[1152 r, +1152) and W2 output rows [2560 r, +2560). Each half is a contiguous
sub-range of the full block (whole 128-row block-scale tiles), so a colsplit
block is three (weight, scale, scalars) piece copies per projection out of the
full block, plus zero padding to SLOT_BYTES.

See docs/superpowers/plans/2026-10-12-v41-expert-column-split.md.
"""
from __future__ import annotations

from dataclasses import dataclass

KERNEL_ID = "deepseek_v41.nvfp4_routed_expert.colsplit2.v1"
LAYOUT_ID = "mirage.nvfp4.cutlass.sm121.colsplit2.v1"

RANKS = 2
EXPERTS = 384
SPLIT_EXPERT = 192  # sum A: experts < 192 (EP2 rank 0's subset); sum B: the rest
HIDDEN = 5120
INTERMEDIATE = 2304
UP_ROWS = INTERMEDIATE // RANKS  # 1152: W1/W3 output rows per rank
DOWN_ROWS = HIDDEN // RANKS      # 2560: W2 output rows per rank

WEIGHT_BYTES = 2_949_120
SCALE_BYTES = 368_640
SCALE_OFFSET = WEIGHT_BYTES
WEIGHT_SCALE_2_OFFSET = WEIGHT_BYTES + SCALE_BYTES  # 3,317,760
INPUT_SCALE_OFFSET = WEIGHT_SCALE_2_OFFSET + 4      # 3,317,764
PROJECTION_SPAN = INPUT_SCALE_OFFSET + 4            # 3,317,768
PROJECTIONS = ("w1", "w2", "w3")                    # block order, as the full layout
PAYLOAD_BYTES = 3 * PROJECTION_SPAN                 # 9,953,304
ALIGNMENT = 4096
SLOT_BYTES = (PAYLOAD_BYTES + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT  # 9,957,376

FULL_PROJECTION_SPAN = 6_635_528
FULL_WEIGHT_BYTES = 5_898_240
FULL_SCALE_OFFSET = 5_898_240
FULL_SCALE_BYTES = 737_280
FULL_SCALARS_OFFSET = 6_635_520
FULL_SLOT_BYTES = 19_910_656


def projection_offset(projection: int) -> int:
    return projection * PROJECTION_SPAN


def projection_rows(projection: int) -> int:
    return DOWN_ROWS if projection == 1 else UP_ROWS


def projection_k(projection: int) -> int:
    return INTERMEDIATE if projection == 1 else HIDDEN


@dataclass(frozen=True)
class Piece:
    """A byte range of rank r's half: `source` in the full block, `destination`
    in the colsplit block."""
    source: int
    destination: int
    bytes: int


def weight_piece(projection: int, rank: int) -> Piece:
    return Piece(projection * FULL_PROJECTION_SPAN + rank * WEIGHT_BYTES,
                 projection_offset(projection), WEIGHT_BYTES)


def scale_piece(projection: int, rank: int) -> Piece:
    return Piece(projection * FULL_PROJECTION_SPAN + FULL_SCALE_OFFSET + rank * SCALE_BYTES,
                 projection_offset(projection) + SCALE_OFFSET, SCALE_BYTES)


def scalars_piece(projection: int) -> Piece:
    return Piece(projection * FULL_PROJECTION_SPAN + FULL_SCALARS_OFFSET,
                 projection_offset(projection) + WEIGHT_SCALE_2_OFFSET, 8)


def pieces(rank: int) -> tuple[Piece, ...]:
    """Every piece of rank r's colsplit block, in destination order."""
    if rank not in (0, 1):
        raise ValueError("colsplit rank must be 0 or 1")
    return tuple(piece for projection in range(3)
                 for piece in (weight_piece(projection, rank), scale_piece(projection, rank),
                               scalars_piece(projection)))


def colsplit_block(full_block: bytes, rank: int) -> bytes:
    """Rank r's colsplit block cut from one full EP2 block (reference and
    verification helper; the package compiler emits the same bytes)."""
    if len(full_block) < FULL_PROJECTION_SPAN * 3:
        raise ValueError("full NVFP4 block is truncated")
    out = bytearray(SLOT_BYTES)
    for piece in pieces(rank):
        out[piece.destination:piece.destination + piece.bytes] = \
            full_block[piece.source:piece.source + piece.bytes]
    return bytes(out)


def _check() -> None:
    assert UP_ROWS % 128 == 0 and DOWN_ROWS % 128 == 0
    assert WEIGHT_BYTES == UP_ROWS * HIDDEN // 2 == DOWN_ROWS * INTERMEDIATE // 2
    assert SCALE_BYTES == UP_ROWS // 128 * (HIDDEN // 64) * 512 == \
        DOWN_ROWS // 128 * (INTERMEDIATE // 64) * 512
    assert 2 * WEIGHT_BYTES == FULL_WEIGHT_BYTES and 2 * SCALE_BYTES == FULL_SCALE_BYTES
    assert (PROJECTION_SPAN, PAYLOAD_BYTES, SLOT_BYTES) == (3_317_768, 9_953_304, 9_957_376)
    assert projection_offset(1) % 16 == FULL_PROJECTION_SPAN % 16
    assert projection_offset(2) % 16 == (2 * FULL_PROJECTION_SPAN) % 16


_check()
