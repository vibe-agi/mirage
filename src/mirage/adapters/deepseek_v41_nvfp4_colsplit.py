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


# ---- colsplit4 over the official 1017 MXFP4 tensors (the TP4 layout) ----------
#
# Selected for TP4 (integrator decision, 2026-10-21; module M4 implements the
# kernel): the routed experts keep the official MXFP4 format (W4A8 arithmetic,
# fp4-e2m1-ue8m0-group32-v1) of the checkpoint's own tensors: per projection the
# packed E2M1 weight [N, K/2] then the row-major UE8M0 scale [N, K/32], no
# scalars, in the registered native order (profiles/deepseek_v41_mxfp4_layout.json,
# full block 18,800,640 B). Every rank's tensors are row ranges of the official
# safetensors tensors; no requantization. ``TP4_EXPERTS`` names this layout.
# (``COLSPLIT4`` further below is the earlier NVFP4 mirror of M4's header; it is
# kept as geometry only and selected by nothing.)
#
# Rank r holds W1/W3 output rows UP_ROW_RANGES[r] (whole 128-row tiles 5/5/4/4)
# and W2 output rows [1280 r, +1280) (10 tiles) of every expert. Pieces are
# byte-range copies of the full block (row ranges of row-major tensors are
# contiguous), so every output column keeps its position inside its 128-row
# tile and its K order. As in module M4's NVFP4 colsplit4, a rank's tensors are
# packed back to back in the full layout's order (w1, w1 scale, w2, w2 scale,
# w3, w3 scale), so offsets are rank-dependent; the uniform slot is the largest
# rank payload rounded up to 4 KiB.

@dataclass(frozen=True)
class ColumnSplitView:
    role: str
    offset: int          # in the rank-0 (widest) block; see view_offset for others
    capacity: int        # bytes of the widest rank
    full_offset: int     # tensor offset in the full block
    row_bytes: int       # bytes per output row (weight: K/2, scale: K/32)
    k: int               # logical K
    dtype: str
    scale: bool


@dataclass(frozen=True)
class ColumnSplit4Layout:
    kernel_id: str
    layout_id: str
    compiler_id: str
    full_kernel_id: str
    quantization_id: str
    full_layout_sha256: str
    ranks: int
    experts: int
    group_experts: int
    hidden: int
    intermediate: int
    up_row_ranges: tuple[tuple[int, int], ...]
    down_rows: int
    tile_rows: int
    views: tuple[ColumnSplitView, ...]
    payload_bytes: int
    alignment: int
    slot_bytes: int
    full_block_bytes: int

    def rows(self, projection: str, rank: int) -> tuple[int, int]:
        """(first output row, row count) of ``projection`` on ``rank``."""
        _rank4(rank)
        if projection == "w2":
            return rank * self.down_rows, self.down_rows
        _require4(projection in ("w1", "w3"), "unknown projection")
        return self.up_row_ranges[rank]

    def view_offset(self, index: int, rank: int) -> int:
        """Block offset of view ``index`` on ``rank`` (views packed back to back)."""
        return sum(self.rows(view.role.split("_", 1)[0], rank)[1] * view.row_bytes
                   for view in self.views[:index])

    def pieces(self, rank: int) -> tuple[Piece, ...]:
        """Byte ranges (full block -> colsplit4 block), in destination order."""
        result = []
        for index, view in enumerate(self.views):
            begin, count = self.rows(view.role.split("_", 1)[0], rank)
            result.append(Piece(view.full_offset + begin * view.row_bytes,
                                self.view_offset(index, rank), count * view.row_bytes))
        return tuple(result)

    def useful_bytes(self, rank: int) -> int:
        return sum(piece.bytes for piece in self.pieces(rank))

    def block(self, full_block, rank: int) -> bytes:
        """Rank r's colsplit4 block cut from one full 1017 block."""
        _require4(len(full_block) >= self.full_block_bytes, "full block is truncated")
        out = bytearray(self.slot_bytes)
        for piece in self.pieces(rank):
            out[piece.destination:piece.destination + piece.bytes] = \
                full_block[piece.source:piece.source + piece.bytes]
        return bytes(out)

    def view_records(self, rank: int) -> list[tuple[str, int, int, str, list[int]]]:
        """(role, block_offset, length, dtype, shape) of rank r's valid tensors."""
        result = []
        for index, view in enumerate(self.views):
            begin, count = self.rows(view.role.split("_", 1)[0], rank)
            shape = [count, view.k // 32] if view.scale else [count, view.k]
            result.append((view.role, self.view_offset(index, rank), count * view.row_bytes,
                           view.dtype, shape))
        return result

    def to_dict(self) -> dict:
        return {
            "schema_version": 1, "kind": "deepseek-v41-colsplit4-kernel-layout",
            "kernel_id": self.kernel_id, "layout_id": self.layout_id,
            "full_kernel_id": self.full_kernel_id, "quantization_id": self.quantization_id,
            "full_layout_sha256": self.full_layout_sha256, "ranks": self.ranks,
            "experts": self.experts, "group_experts": self.group_experts,
            "hidden": self.hidden, "intermediate": self.intermediate,
            "up_row_ranges": [list(item) for item in self.up_row_ranges],
            "down_rows": self.down_rows, "tile_rows": self.tile_rows,
            "views": [{"role": v.role, "full_offset": v.full_offset, "row_bytes": v.row_bytes,
                       "k": v.k, "dtype": v.dtype,
                       "rank_offsets": [self.view_offset(i, rank) for rank in range(self.ranks)]}
                      for i, v in enumerate(self.views)],
            "payload_bytes": self.payload_bytes, "alignment": self.alignment,
            "slot_bytes": self.slot_bytes, "full_block_bytes": self.full_block_bytes,
            "rank_useful_bytes": [self.useful_bytes(rank) for rank in range(self.ranks)],
        }


def _rank4(rank) -> None:
    if type(rank) is not int or not 0 <= rank < 4:
        raise ValueError("colsplit4 rank must be 0, 1, 2 or 3")


def _colsplit4_mxfp4() -> ColumnSplit4Layout:
    tiles = (5, 5, 4, 4)
    begins = [0]
    for count in tiles[:-1]:
        begins.append(begins[-1] + 128 * count)
    up = tuple((begin, 128 * count) for begin, count in zip(begins, tiles))
    max_up, down = max(count for _, count in up), HIDDEN // 4
    # The registered native (MXFP4) full layout: w1, w1 scale, w2, w2 scale, w3, w3 scale.
    full_offset, offset, views = 0, 0, []
    for name in PROJECTIONS:
        k = _K[name]
        rows_full = _FULL_ROWS_C4[name]
        rows_cap = down if name == "w2" else max_up
        for scale, row_bytes, dtype in ((False, k // 2, "NVFP4_PACKED"), (True, k // 32, "U8")):
            role = f"{name}_scale_e8m0" if scale else f"{name}_weight_fp4"
            views.append(ColumnSplitView(role, offset, rows_cap * row_bytes, full_offset,
                                         row_bytes, k, dtype, scale))
            offset += rows_cap * row_bytes
            full_offset += rows_full * row_bytes
    payload = offset
    slot = (payload + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
    return ColumnSplit4Layout(
        kernel_id="deepseek_v41.fp4_routed_expert.colsplit4.v1",
        layout_id="mirage.mxfp4.sm121.colsplit4.v1",
        compiler_id="mirage.deepseek_v41.mxfp4.colsplit4.v1",
        full_kernel_id="deepseek_v41.fp4_routed_expert.v1",
        quantization_id="fp4-e2m1-ue8m0-group32-v1",
        full_layout_sha256="adf2142788fc99e43023cc1f76d5ef1f73bce8b39969d61352f59d29297026ad",
        ranks=4, experts=EXPERTS, group_experts=EXPERTS // 4, hidden=HIDDEN,
        intermediate=INTERMEDIATE, up_row_ranges=up, down_rows=down, tile_rows=128,
        views=tuple(views), payload_bytes=payload, alignment=ALIGNMENT, slot_bytes=slot,
        full_block_bytes=full_offset)


_FULL_ROWS_C4 = {"w1": INTERMEDIATE, "w2": HIDDEN, "w3": INTERMEDIATE}
_K = {"w1": HIDDEN, "w2": INTERMEDIATE, "w3": HIDDEN}


def _require4(condition: bool, message: str) -> None:
    if not condition:
        from ..errors import MirageError
        raise MirageError("colsplit4 " + message)


COLSPLIT4_MXFP4 = _colsplit4_mxfp4()
TP4_EXPERTS = COLSPLIT4_MXFP4  # the routed-expert layout of the TP4 Plans


def _check4_mxfp4() -> None:
    c = COLSPLIT4_MXFP4
    assert [count for _, count in c.up_row_ranges] == [640, 640, 512, 512]
    assert c.up_row_ranges[-1][0] + c.up_row_ranges[-1][1] == INTERMEDIATE
    assert all(count % 128 == 0 and begin % 128 == 0 for begin, count in c.up_row_ranges)
    assert c.down_rows == 1280 and c.down_rows % 128 == 0
    assert c.full_block_bytes == 18_800_640
    assert [(v.role, v.offset, v.capacity, v.full_offset) for v in c.views] == [
        ("w1_weight_fp4", 0, 1_638_400, 0),
        ("w1_scale_e8m0", 1_638_400, 102_400, 5_898_240),
        ("w2_weight_fp4", 1_740_800, 1_474_560, 6_266_880),
        ("w2_scale_e8m0", 3_215_360, 92_160, 12_165_120),
        ("w3_weight_fp4", 3_307_520, 1_638_400, 12_533_760),
        ("w3_scale_e8m0", 4_945_920, 102_400, 18_432_000)]
    assert (c.payload_bytes, c.slot_bytes) == (5_048_320, 5_050_368)
    assert [c.useful_bytes(rank) for rank in range(4)] == [5_048_320, 5_048_320, 4_352_000, 4_352_000]
    assert [c.view_offset(i, 2) for i in range(6)] == [0, 1_310_720, 1_392_640, 2_867_200,
                                                     2_959_360, 4_270_080]
    # Every view keeps the full layout's alignment (all 256-byte aligned).
    assert all(c.view_offset(i, r) % 256 == 0 for i in range(6) for r in range(4))
    assert all(v.full_offset % 256 == 0 for v in c.views)


_check4_mxfp4()


# ---- Expert package derivation (EP2 packages -> colsplit2 packages) ----------
#
# Each colsplit2 block is a literal cut of the verified EP2 block of the same
# (layer, Expert); its tensor records keep the EP2 roles and dtypes with
# halved shapes, and their sources are row sub-ranges of the very checkpoint
# tensors the EP2 records name.  Block scales are stored permuted (CUTLASS
# 128x4 swizzle); a half is whole 128-row tiles, so its source is the logical
# rows [N_h r, +N_h) of the checkpoint scale tensor.  Every EP2 block is
# verified against its index hash, every permuted scale against its logical
# source hash, and every half's tile contiguity is rechecked, before a byte
# is written.

import collections  # noqa: E402  (derivation helpers below)
from array import array  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import mmap  # noqa: E402
import os  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Callable, Mapping  # noqa: E402

from ..errors import MirageError  # noqa: E402

FULL_KERNEL_ID = "deepseek_v41.nvfp4_routed_expert.v1"
COMPILER_ID = "mirage.deepseek_v41.nvfp4.colsplit2.v1"
_SUFFIXES = ("weight_fp4", "scale_e4m3", "weight_scale_2", "input_scale")
ROLES = tuple(f"{name}_{suffix}" for name in PROJECTIONS for suffix in _SUFFIXES)
_FULL_ROWS = {"w1": INTERMEDIATE, "w2": HIDDEN, "w3": INTERMEDIATE}
_HALF_ROWS = {"w1": UP_ROWS, "w2": DOWN_ROWS, "w3": UP_ROWS}
_K = {"w1": HIDDEN, "w2": INTERMEDIATE, "w3": HIDDEN}


def _sha(value) -> str:
    return hashlib.sha256(value).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise MirageError("colsplit2 " + message)


def _weight_shape(name: str, rows: int) -> list[int]:
    # The layout convention: W1/W3 keep the logical K extent, W2 the packed K/2.
    return [rows, _K[name] // 2 if name == "w2" else _K[name]]


def _scale_units(rows: int, columns: int, size: int) -> tuple[int, int]:
    groups = columns // 16
    _require(rows > 0 and rows % 128 == 0 and groups > 0 and groups % 4 == 0 and
             size == rows * groups, "scale geometry must be whole 128x4 tiles")
    return rows // 128, groups // 4


def _swizzle(source, rows: int, columns: int, *, inverse: bool) -> bytes:
    """Move the 4-byte (group%4) units between row-major [rows, columns/16]
    and the CUTLASS 128x4 tile order.  With T 128-row tiles and G4 = groups/4,
    unit (t, g, r, a) of the tile order (row = 128 t + 32 a + r, group =
    4 g + group%4) is at ((t G4 + g) 32 + r) 4 + a, and at
    (128 t + 32 a + r) G4 + g row-major.  Pure Python: strided array slices,
    T or G4 per (a, r) pair, whichever needs fewer of them."""
    tiles, quads = _scale_units(rows, columns, len(source))
    units = array("I")
    _require(units.itemsize == 4, "requires 32-bit array units")
    units.frombytes(bytes(source))
    result = array("I", bytes(len(units) * 4))
    for a in range(4):
        for r in range(32):
            tiled, linear = r * 4 + a, (a * 32 + r) * quads
            if tiles <= quads:
                for t in range(tiles):
                    tiled_slice = slice(t * quads * 128 + tiled, (t * quads + quads) * 128 + tiled, 128)
                    linear_slice = slice(t * 128 * quads + linear, t * 128 * quads + linear + quads)
                    if inverse:
                        result[linear_slice] = units[tiled_slice]
                    else:
                        result[tiled_slice] = units[linear_slice]
            else:
                for g in range(quads):
                    tiled_slice = slice(g * 128 + tiled, None, quads * 128)
                    linear_slice = slice(linear + g, None, 128 * quads)
                    if inverse:
                        result[linear_slice] = units[tiled_slice]
                    else:
                        result[tiled_slice] = units[linear_slice]
    return result.tobytes()


def scale_physical(logical, rows: int, columns: int) -> bytes:
    """CUTLASS 128x4 block-scale swizzle of row-major [rows, columns/16] scales
    (deepseek_v41_nvfp4_pack._scale_permutation for unpadded shapes)."""
    return _swizzle(logical, rows, columns, inverse=False)


def scale_logical(physical, rows: int, columns: int) -> bytes:
    """Row-major [rows, columns/16] scales of their swizzled tile bytes."""
    return _swizzle(physical, rows, columns, inverse=True)


def _full_view_layout() -> dict[str, tuple[int, int, str, list[int]]]:
    """EP2 role -> (block_offset, length, dtype, shape)."""
    result = {}
    for index, name in enumerate(PROJECTIONS):
        base = index * FULL_PROJECTION_SPAN
        rows = _FULL_ROWS[name]
        result[f"{name}_weight_fp4"] = (base, FULL_WEIGHT_BYTES, "NVFP4_PACKED", _weight_shape(name, rows))
        result[f"{name}_scale_e4m3"] = (base + FULL_SCALE_OFFSET, FULL_SCALE_BYTES, "U8",
                                        [rows, _K[name] // 16])
        result[f"{name}_weight_scale_2"] = (base + FULL_SCALARS_OFFSET, 4, "F32", [1])
        result[f"{name}_input_scale"] = (base + FULL_SCALARS_OFFSET + 4, 4, "F32", [1])
    return result


def _half_view_layout() -> dict[str, tuple[int, int, str, list[int]]]:
    """colsplit2 role -> (block_offset, length, dtype, shape); the same facts as
    the derived kernel layout and nvfp4_colsplit_package_descriptor."""
    result = {}
    for index, name in enumerate(PROJECTIONS):
        base = projection_offset(index)
        rows = _HALF_ROWS[name]
        result[f"{name}_weight_fp4"] = (base, WEIGHT_BYTES, "NVFP4_PACKED", _weight_shape(name, rows))
        result[f"{name}_scale_e4m3"] = (base + SCALE_OFFSET, SCALE_BYTES, "U8", [rows, _K[name] // 16])
        result[f"{name}_weight_scale_2"] = (base + WEIGHT_SCALE_2_OFFSET, 4, "F32", [1])
        result[f"{name}_input_scale"] = (base + INPUT_SCALE_OFFSET, 4, "F32", [1])
    return result


FULL_VIEWS = _full_view_layout()
HALF_VIEWS = _half_view_layout()


def _strides(shape: list[int]) -> list[int]:
    return [shape[1], 1] if len(shape) == 2 else [1]


def _single_source(view: Mapping[str, object], role: str) -> dict[str, object]:
    sources = view.get("sources")
    _require(isinstance(sources, list) and len(sources) == 1 and isinstance(sources[0], dict),
             f"EP2 operand {role} must have exactly one source")
    return dict(sources[0])


def derive_blocks(record: Mapping[str, object], full_block, ranks) -> dict[int, tuple[bytes, list[dict]]]:
    """Every requested rank's colsplit2 block bytes and tensor records for one
    EP2 block (``full_block`` is the stored EP2 slot, whose hash the caller
    checks).  The EP2 records are checked once against the full layout and
    their own bytes; raises if records or bytes contradict the layout."""
    ranks = tuple(ranks)
    _require(bool(ranks) and all(rank in (0, 1) for rank in ranks), "rank must be 0 or 1")
    views = {view.get("role"): view for view in record.get("tensors", [])}
    _require(set(views) == set(ROLES) and len(record["tensors"]) == len(ROLES),
             "EP2 block operand roles differ")
    # One private copy: no view into the caller's (mapped) buffer outlives
    # this call, even when a check raises.
    full = memoryview(bytes(full_block))
    _require(len(full) >= 3 * FULL_PROJECTION_SPAN, "EP2 block is truncated")
    blocks = {rank: bytearray(SLOT_BYTES) for rank in ranks}
    records: dict[int, list[dict]] = {rank: [] for rank in ranks}
    for name in PROJECTIONS:
        for suffix in _SUFFIXES:
            role = f"{name}_{suffix}"
            view = views[role]
            offset, length, dtype, shape = FULL_VIEWS[role]
            _require(view.get("block_offset") == offset and view.get("length") == length and
                     view.get("dtype") == dtype and view.get("shape") == shape and
                     view.get("element_strides") == _strides(shape),
                     f"EP2 operand {role} differs from the full NVFP4 layout")
            source = _single_source(view, role)
            payload = full[offset:offset + length]
            _require(_sha(payload) == view.get("sha256"), f"EP2 operand {role} bytes differ from their hash")
            half_offset, half_length, half_dtype, half_shape = HALF_VIEWS[role]
            logical = None
            if suffix == "weight_fp4":
                # Packed rows are copied verbatim from the checkpoint.
                _require(source.get("length") == length and source.get("sha256") == view["sha256"],
                         f"EP2 weight {role} is not a verbatim source copy")
            elif suffix == "scale_e4m3":
                logical = scale_logical(payload, _FULL_ROWS[name], _K[name])
                _require(source.get("length") == len(logical) and source.get("sha256") == _sha(logical),
                         f"EP2 scale {role} does not invert to its logical source")
            else:
                _require(source.get("length") == 4 and source.get("sha256") == view["sha256"],
                         f"EP2 scalar {role} is not a verbatim source copy")
            for rank in ranks:
                if suffix == "weight_fp4":
                    half = bytes(payload[rank * half_length:(rank + 1) * half_length])
                    half_source = dict(source, offset=int(source["offset"]) + rank * half_length,
                                       length=half_length, sha256=_sha(half))
                elif suffix == "scale_e4m3":
                    half = bytes(payload[rank * half_length:(rank + 1) * half_length])
                    rows_h, columns = _HALF_ROWS[name], _K[name]
                    size = rows_h * (columns // 16)
                    logical_half = logical[rank * size:(rank + 1) * size]
                    _require(scale_physical(logical_half, rows_h, columns) == half,
                             f"EP2 scale {role} half is not whole 128-row tiles")
                    half_source = dict(source, offset=int(source["offset"]) + rank * size,
                                       length=size, sha256=_sha(logical_half))
                else:
                    half = bytes(payload)
                    half_source = dict(source)
                _require(len(half) == half_length, f"{role} half length differs")
                blocks[rank][half_offset:half_offset + half_length] = half
                records[rank].append({"role": role, "block_offset": half_offset, "length": half_length,
                                      "dtype": half_dtype, "shape": list(half_shape),
                                      "element_strides": _strides(half_shape), "sha256": _sha(half),
                                      "sources": [half_source]})
    return {rank: (bytes(blocks[rank]), records[rank]) for rank in ranks}


def derive_block(record: Mapping[str, object], full_block, rank: int) -> tuple[bytes, list[dict]]:
    """Rank r's colsplit2 block bytes and tensor records for one EP2 block."""
    return derive_blocks(record, full_block, (rank,))[rank]


# ---- colsplit_n / colsplit4: the world-generic NVFP4 column split ---------------
#
# The Python mirror of `colsplit_n` and `colsplit4` in nvfp4_colsplit.hpp
# (module M4; tests/test_deepseek_v41_nvfp4_colsplit.py pins both sides).
# RANKS in {2, 4}. Rank r's block is the full NVFP4 layout's format with N =
# its rows: W1/W3 rows in whole 128-row tiles (world 2: 9/9; world 4: 5/5/4/4,
# rows [0, 640), [640, 1280), [1280, 1792), [1792, 2304)), W2 rows
# [5120 r / RANKS, +5120 / RANKS); per projection weight [N, K/2], the block
# scale (N / 128 tiles of (K/64) * 512 B, the full swizzle's contiguous tile
# range) and the 8 bytes of weight_scale_2 + input_scale; projections w1, w2,
# w3 back to back (rank-dependent offsets). The slot is uniform: the largest
# rank payload rounded up to 4 KiB. Routed group g sums experts
# [g * 384 / RANKS, +384 / RANKS); output fl(..fl(G_0 + G_1) .. + G_{RANKS-1}).
# At world 2 this is colsplit2 byte for byte (_check_n below).

TILE_ROWS = 128


def valid_world(ranks: int) -> bool:
    return ranks in (2, 4)


def _world_rank(ranks: int, r: int) -> None:
    if not valid_world(ranks) or type(r) is not int or not 0 <= r < ranks:
        raise ValueError("colsplit_n requires ranks 2 or 4 and 0 <= r < ranks")


def up_tile_begin(ranks: int, r: int) -> int:
    _world_rank(ranks, r)
    return 9 * r if ranks == 2 else 5 * r if r < 2 else 10 + 4 * (r - 2)


def up_tiles(ranks: int, r: int) -> int:
    _world_rank(ranks, r)
    return 9 if ranks == 2 else 5 if r < 2 else 4


def up_begin(ranks: int, r: int) -> int:
    return up_tile_begin(ranks, r) * TILE_ROWS


def up_rows(ranks: int, r: int) -> int:
    return up_tiles(ranks, r) * TILE_ROWS


def up_stride(ranks: int) -> int:
    return up_rows(ranks, 0)


def down_rows(ranks: int) -> int:
    _world_rank(ranks, 0)
    return HIDDEN // ranks


def down_begin(ranks: int, r: int) -> int:
    _world_rank(ranks, r)
    return down_rows(ranks) * r


def group_experts(ranks: int) -> int:
    _world_rank(ranks, 0)
    return EXPERTS // ranks


def projection_rows_n(projection: int, ranks: int, r: int) -> int:
    return down_rows(ranks) if projection == 1 else up_rows(ranks, r)


def first_row(projection: int, ranks: int, r: int) -> int:
    return down_begin(ranks, r) if projection == 1 else up_begin(ranks, r)


def weight_bytes_n(projection: int, ranks: int, r: int) -> int:
    return projection_rows_n(projection, ranks, r) * projection_k(projection) // 2


def scale_bytes_n(projection: int, ranks: int, r: int) -> int:
    return projection_rows_n(projection, ranks, r) // TILE_ROWS * (projection_k(projection) // 64) * 512


def projection_span_n(projection: int, ranks: int, r: int) -> int:
    return weight_bytes_n(projection, ranks, r) + scale_bytes_n(projection, ranks, r) + 8


def projection_offset_n(projection: int, ranks: int, r: int) -> int:
    return sum(projection_span_n(p, ranks, r) for p in range(projection))


def scale_offset_n(projection: int, ranks: int, r: int) -> int:
    return projection_offset_n(projection, ranks, r) + weight_bytes_n(projection, ranks, r)


def weight_scale_2_offset_n(projection: int, ranks: int, r: int) -> int:
    return scale_offset_n(projection, ranks, r) + scale_bytes_n(projection, ranks, r)


def input_scale_offset_n(projection: int, ranks: int, r: int) -> int:
    return weight_scale_2_offset_n(projection, ranks, r) + 4


def payload_bytes_n(ranks: int, r: int) -> int:
    return projection_offset_n(3, ranks, r)


def slot_bytes_n(ranks: int) -> int:
    largest = max(payload_bytes_n(ranks, r) for r in range(ranks))
    return (largest + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def weight_piece_n(projection: int, ranks: int, r: int) -> Piece:
    return Piece(projection * FULL_PROJECTION_SPAN + first_row(projection, ranks, r) * projection_k(projection) // 2,
                 projection_offset_n(projection, ranks, r), weight_bytes_n(projection, ranks, r))


def scale_piece_n(projection: int, ranks: int, r: int) -> Piece:
    return Piece(projection * FULL_PROJECTION_SPAN + FULL_SCALE_OFFSET +
                 first_row(projection, ranks, r) // TILE_ROWS * (projection_k(projection) // 64) * 512,
                 scale_offset_n(projection, ranks, r), scale_bytes_n(projection, ranks, r))


def scalars_piece_n(projection: int, ranks: int, r: int) -> Piece:
    return Piece(projection * FULL_PROJECTION_SPAN + FULL_SCALARS_OFFSET,
                 weight_scale_2_offset_n(projection, ranks, r), 8)


def pieces_n(ranks: int, r: int) -> tuple[Piece, ...]:
    return tuple(piece for p in range(3) for piece in (
        weight_piece_n(p, ranks, r), scale_piece_n(p, ranks, r), scalars_piece_n(p, ranks, r)))


def cut(full_block, ranks: int, r: int) -> bytes:
    """Rank r's block cut from one full block: nine pieces, zero padding to the slot."""
    if len(full_block) < FULL_PROJECTION_SPAN * 3:
        raise ValueError("full NVFP4 block is truncated")
    out = bytearray(slot_bytes_n(ranks))
    for piece in pieces_n(ranks, r):
        out[piece.destination:piece.destination + piece.bytes] = full_block[piece.source:piece.source + piece.bytes]
    return bytes(out)


def shared_up_rows(ranks: int) -> int:
    return INTERMEDIATE // ranks


def shared_down_rows(ranks: int) -> int:
    return HIDDEN // ranks


def _check_n() -> None:
    # World 2 is colsplit2, byte for byte.
    assert up_rows(2, 0) == up_rows(2, 1) == UP_ROWS and down_rows(2) == DOWN_ROWS
    assert group_experts(2) == SPLIT_EXPERT
    assert all(pieces_n(2, r) == pieces(r) for r in (0, 1))
    assert payload_bytes_n(2, 1) == PAYLOAD_BYTES and slot_bytes_n(2) == SLOT_BYTES
    assert projection_offset_n(1, 2, 1) == projection_offset(1) and projection_offset_n(2, 2, 0) == projection_offset(2)
    # World 4: module M4's colsplit4 numbers.
    assert [up_begin(4, r) for r in range(4)] == [0, 640, 1280, 1792]
    assert [up_rows(4, r) for r in range(4)] == [640, 640, 512, 512] and down_rows(4) == 1280
    assert (projection_span_n(0, 4, 0), projection_span_n(2, 4, 3), projection_span_n(1, 4, 2)) == \
        (1_843_208, 1_474_568, 1_658_888)
    assert [payload_bytes_n(4, r) for r in range(4)] == [5_345_304, 5_345_304, 4_608_024, 4_608_024]
    assert slot_bytes_n(4) == 5_349_376 == 1306 * 4096
    assert [projection_offset_n(1, 4, r) for r in (0, 2)] == [1_843_208, 1_474_568]
    assert [projection_offset_n(2, 4, r) for r in (0, 2)] == [3_502_096, 3_133_456]
    # Every view keeps its full-layout alignment mod 16 (W1/W3 0, W2 8).
    assert projection_offset_n(1, 4, 0) % 16 == 8 == projection_offset_n(1, 4, 2) % 16
    assert projection_offset_n(2, 4, 0) % 16 == 0 == projection_offset_n(2, 4, 2) % 16
    assert scale_offset_n(1, 4, 0) % 16 == 8 and scale_offset_n(0, 4, 2) % 16 == 0
    assert shared_up_rows(4) % 32 == 0 and shared_down_rows(4) % 32 == 0


_check_n()


@dataclass(frozen=True)
class ColumnSplit4:
    """colsplit4 (TP4): module M4's ids and numbers; geometry from colsplit_n."""
    kernel_id: str = "deepseek_v41.nvfp4_routed_expert.colsplit4.v1"
    layout_id: str = "mirage.nvfp4.cutlass.sm121.colsplit4.v1"
    compiler_id: str = "mirage.deepseek_v41.nvfp4.colsplit4.v1"
    full_kernel_id: str = FULL_KERNEL_ID
    quantization_id: str = "nvfp4-e2m1-e4m3-group16-w4a4-v1"
    ranks: int = 4
    experts: int = EXPERTS
    group_experts: int = 96
    up_rows_max: int = 640
    down_rows: int = 1280
    up_span_wide: int = 1_843_208
    up_span_narrow: int = 1_474_568
    down_span: int = 1_658_888
    payload_wide: int = 5_345_304
    payload_narrow: int = 4_608_024
    slot_bytes: int = 5_349_376
    alignment: int = ALIGNMENT
    full_block_bytes: int = FULL_SLOT_BYTES

    def rows(self, projection: str, rank: int) -> tuple[int, int]:
        index = PROJECTIONS.index(projection)
        return first_row(index, 4, rank), projection_rows_n(index, 4, rank)

    def pieces(self, rank: int) -> tuple[Piece, ...]:
        return pieces_n(4, rank)

    def useful_bytes(self, rank: int) -> int:
        return payload_bytes_n(4, rank)

    def block(self, full_block, rank: int) -> bytes:
        return cut(full_block, 4, rank)

    def views(self, rank: int) -> dict[str, tuple[int, int, str, list[int]]]:
        """role -> (block_offset, length, dtype, shape) of rank r (rank-dependent descriptor)."""
        result = {}
        for index, name in enumerate(PROJECTIONS):
            rows = projection_rows_n(index, 4, rank)
            result[f"{name}_weight_fp4"] = (projection_offset_n(index, 4, rank), weight_bytes_n(index, 4, rank),
                                            "NVFP4_PACKED", _weight_shape(name, rows))
            result[f"{name}_scale_e4m3"] = (scale_offset_n(index, 4, rank), scale_bytes_n(index, 4, rank), "U8",
                                            [rows, _K[name] // 16])
            result[f"{name}_weight_scale_2"] = (weight_scale_2_offset_n(index, 4, rank), 4, "F32", [1])
            result[f"{name}_input_scale"] = (input_scale_offset_n(index, 4, rank), 4, "F32", [1])
        return result

    def to_dict(self) -> dict[str, object]:
        return {"schema_version": 1, "kind": "deepseek-v41-nvfp4-colsplit4-kernel-layout",
                "kernel_id": self.kernel_id, "layout_id": self.layout_id,
                "full_kernel_id": self.full_kernel_id, "quantization_id": self.quantization_id,
                "ranks": self.ranks, "experts": self.experts, "group_experts": self.group_experts,
                "hidden": HIDDEN, "intermediate": INTERMEDIATE, "tile_rows": TILE_ROWS,
                "up_rows": [[up_begin(4, r), up_rows(4, r)] for r in range(4)],
                "down_rows": self.down_rows, "full_slot_bytes": self.full_block_bytes,
                "slot_bytes": self.slot_bytes, "alignment": self.alignment,
                "rank_views": [{role: list(item[:3]) + [item[3]] for role, item in self.views(r).items()}
                               for r in range(4)],
                "rank_payload_bytes": [self.useful_bytes(r) for r in range(4)]}


COLSPLIT4 = ColumnSplit4()
assert COLSPLIT4.slot_bytes == slot_bytes_n(4) and COLSPLIT4.group_experts == group_experts(4)
assert (COLSPLIT4.payload_wide, COLSPLIT4.payload_narrow) == (payload_bytes_n(4, 0), payload_bytes_n(4, 2))


def derive_blocks_n(record: Mapping[str, object], full_block, ranks, world: int) -> dict[int, tuple[bytes, list[dict]]]:
    """derive_blocks for a world-``world`` column split (the same checks; rank
    tensors are the contiguous row ranges / whole scale tiles of colsplit_n)."""
    ranks = tuple(ranks)
    _require(valid_world(world) and bool(ranks) and all(rank in range(world) for rank in ranks),
             f"rank must be in [0, {world})")
    views = {view.get("role"): view for view in record.get("tensors", [])}
    _require(set(views) == set(ROLES) and len(record["tensors"]) == len(ROLES),
             "EP2 block operand roles differ")
    full = memoryview(bytes(full_block))
    _require(len(full) >= 3 * FULL_PROJECTION_SPAN, "EP2 block is truncated")
    slot = slot_bytes_n(world)
    blocks = {rank: bytearray(slot) for rank in ranks}
    records: dict[int, list[dict]] = {rank: [] for rank in ranks}
    for index, name in enumerate(PROJECTIONS):
        k = _K[name]
        for suffix in _SUFFIXES:
            role = f"{name}_{suffix}"
            view = views[role]
            offset, length, dtype, shape = FULL_VIEWS[role]
            _require(view.get("block_offset") == offset and view.get("length") == length and
                     view.get("dtype") == dtype and view.get("shape") == shape and
                     view.get("element_strides") == _strides(shape),
                     f"EP2 operand {role} differs from the full NVFP4 layout")
            source = _single_source(view, role)
            payload = full[offset:offset + length]
            _require(_sha(payload) == view.get("sha256"), f"EP2 operand {role} bytes differ from their hash")
            logical = None
            if suffix == "weight_fp4":
                _require(source.get("length") == length and source.get("sha256") == view["sha256"],
                         f"EP2 weight {role} is not a verbatim source copy")
            elif suffix == "scale_e4m3":
                logical = scale_logical(payload, _FULL_ROWS[name], k)
                _require(source.get("length") == len(logical) and source.get("sha256") == _sha(logical),
                         f"EP2 scale {role} does not invert to its logical source")
            else:
                _require(source.get("length") == 4 and source.get("sha256") == view["sha256"],
                         f"EP2 scalar {role} is not a verbatim source copy")
            for rank in ranks:
                begin, rows = first_row(index, world, rank), projection_rows_n(index, world, rank)
                if suffix == "weight_fp4":
                    start, size = begin * k // 2, rows * k // 2
                    part = bytes(payload[start:start + size])
                    part_source = dict(source, offset=int(source["offset"]) + start, length=size, sha256=_sha(part))
                    destination, part_shape = projection_offset_n(index, world, rank), _weight_shape(name, rows)
                elif suffix == "scale_e4m3":
                    tile = (k // 64) * 512
                    part = bytes(payload[begin // TILE_ROWS * tile:(begin + rows) // TILE_ROWS * tile])
                    size = rows * (k // 16)
                    logical_part = logical[begin * (k // 16):begin * (k // 16) + size]
                    _require(scale_physical(logical_part, rows, k) == part,
                             f"EP2 scale {role} part is not whole 128-row tiles")
                    part_source = dict(source, offset=int(source["offset"]) + begin * (k // 16), length=size,
                                       sha256=_sha(logical_part))
                    destination, part_shape = scale_offset_n(index, world, rank), [rows, k // 16]
                else:
                    part, part_source, part_shape = bytes(payload), dict(source), [1]
                    destination = (weight_scale_2_offset_n(index, world, rank) if suffix == "weight_scale_2"
                                   else input_scale_offset_n(index, world, rank))
                blocks[rank][destination:destination + len(part)] = part
                records[rank].append({"role": role, "block_offset": destination, "length": len(part),
                                      "dtype": dtype, "shape": list(part_shape),
                                      "element_strides": _strides(part_shape), "sha256": _sha(part),
                                      "sources": [part_source]})
    return {rank: (bytes(blocks[rank]), records[rank]) for rank in ranks}


FULL_MXFP4_ROLES = tuple(view.role for view in COLSPLIT4_MXFP4.views)


def derive_colsplit4_mxfp4_blocks(record: Mapping[str, object], full_block, ranks) -> dict[int, tuple[bytes, list[dict]]]:
    """Every requested rank's colsplit4 block bytes and tensor records for one
    full 1017 (MXFP4) EP2 block whose stored hash the caller checks. Each
    full tensor must be a verbatim checkpoint copy (weights and row-major
    UE8M0 scales); a rank's tensor is the contiguous row range of it, so its
    source is the same checkpoint tensor at offset + first_row * row_bytes."""
    ranks = tuple(ranks)
    _require4(bool(ranks) and all(rank in range(4) for rank in ranks), "rank must be 0..3")
    views = {view.get("role"): view for view in record.get("tensors", [])}
    _require4(set(views) == set(FULL_MXFP4_ROLES) and len(record["tensors"]) == len(FULL_MXFP4_ROLES),
              "EP2 block operand roles differ")
    full = memoryview(bytes(full_block))
    _require4(len(full) >= COLSPLIT4_MXFP4.full_block_bytes, "EP2 block is truncated")
    blocks = {rank: bytearray(COLSPLIT4_MXFP4.slot_bytes) for rank in ranks}
    records: dict[int, list[dict]] = {rank: [] for rank in ranks}
    for spec_index, spec in enumerate(COLSPLIT4_MXFP4.views):
        view = views[spec.role]
        name = spec.role.split("_", 1)[0]
        rows_full = _FULL_ROWS_C4[name]
        length = rows_full * spec.row_bytes
        shape = [rows_full, spec.k // 32] if spec.scale else [rows_full, spec.k]
        _require4(view.get("block_offset") == spec.full_offset and view.get("length") == length and
                  view.get("dtype") == spec.dtype and view.get("shape") == shape and
                  view.get("element_strides") == [shape[1], 1],
                  f"EP2 operand {spec.role} differs from the registered native layout")
        payload = full[spec.full_offset:spec.full_offset + length]
        _require4(_sha(payload) == view.get("sha256"), f"EP2 operand {spec.role} bytes differ from their hash")
        sources = view.get("sources")
        _require4(isinstance(sources, list) and len(sources) == 1 and isinstance(sources[0], dict) and
                  sources[0].get("length") == length and sources[0].get("sha256") == view["sha256"],
                  f"EP2 operand {spec.role} is not a verbatim checkpoint copy")
        for rank in ranks:
            begin, count = COLSPLIT4_MXFP4.rows(name, rank)
            part = bytes(payload[begin * spec.row_bytes:(begin + count) * spec.row_bytes])
            destination = COLSPLIT4_MXFP4.view_offset(spec_index, rank)
            blocks[rank][destination:destination + len(part)] = part
            part_shape = [count, shape[1]]
            records[rank].append({
                "role": spec.role, "block_offset": destination, "length": len(part),
                "dtype": spec.dtype, "shape": part_shape, "element_strides": [shape[1], 1],
                "sha256": _sha(part),
                "sources": [dict(sources[0], offset=int(sources[0]["offset"]) + begin * spec.row_bytes,
                                 length=len(part), sha256=_sha(part))]})
    return {rank: (bytes(blocks[rank]), records[rank]) for rank in ranks}


@dataclass(frozen=True)
class _Geometry:
    """What the shared package derivation needs from one column split."""
    name: str
    ranks: tuple[int, ...]
    kernel_id: str
    compiler_id: str
    full_kernel_id: str
    full_slot_bytes: int
    slot_bytes: int
    useful: Callable[[int], int]
    derive: Callable
    cut: Callable


COLSPLIT2_GEOMETRY = _Geometry(
    "colsplit2", (0, 1), KERNEL_ID, "mirage.deepseek_v41.nvfp4.colsplit2.v1",
    "deepseek_v41.nvfp4_routed_expert.v1", FULL_SLOT_BYTES, SLOT_BYTES,
    lambda rank: PAYLOAD_BYTES, lambda record, block, ranks: derive_blocks(record, block, ranks),
    lambda block, rank: colsplit_block(block, rank))
COLSPLIT4_MXFP4_GEOMETRY = _Geometry(
    "colsplit4-mxfp4", (0, 1, 2, 3), COLSPLIT4_MXFP4.kernel_id, COLSPLIT4_MXFP4.compiler_id,
    COLSPLIT4_MXFP4.full_kernel_id, COLSPLIT4_MXFP4.full_block_bytes, COLSPLIT4_MXFP4.slot_bytes,
    COLSPLIT4_MXFP4.useful_bytes, derive_colsplit4_mxfp4_blocks, COLSPLIT4_MXFP4.block)
COLSPLIT4_GEOMETRY = _Geometry(
    "colsplit4", (0, 1, 2, 3), COLSPLIT4.kernel_id, COLSPLIT4.compiler_id,
    COLSPLIT4.full_kernel_id, COLSPLIT4.full_block_bytes, COLSPLIT4.slot_bytes,
    COLSPLIT4.useful_bytes, lambda record, block, ranks: derive_blocks_n(record, block, ranks, 4),
    COLSPLIT4.block)


def _layout_document(value: dict) -> dict[str, object]:
    value["layout_sha256"] = _sha(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                             allow_nan=False).encode())
    return value


def colsplit4_kernel_layout() -> dict[str, object]:
    """The (NVFP4) colsplit4 kernel-layout document (layout_sha256 over the rest)."""
    return _layout_document(COLSPLIT4.to_dict())


def colsplit4_mxfp4_kernel_layout() -> dict[str, object]:
    """The MXFP4 colsplit4 proposal's layout document."""
    return _layout_document(COLSPLIT4_MXFP4.to_dict())


def _block_record(layer: int, expert: int, rank: int, position: int, data: bytes, views: list[dict],
                  geometry: _Geometry | None = None) -> dict:
    if geometry is not None and geometry.name != "colsplit2":
        slot, useful = geometry.slot_bytes, geometry.useful(rank)
        return {"layer_id": layer, "expert_id": expert, "owner": f"rank{rank}",
                "pack_offset": position * slot, "useful_bytes": useful,
                "stored_bytes": slot, "padding_bytes": slot - useful,
                "sha256": _sha(data), "tensors": views}
    return {"layer_id": layer, "expert_id": expert, "owner": f"rank{rank}",
            "pack_offset": position * SLOT_BYTES, "useful_bytes": PAYLOAD_BYTES,
            "stored_bytes": SLOT_BYTES, "padding_bytes": SLOT_BYTES - PAYLOAD_BYTES,
            "sha256": _sha(data), "tensors": views}


def _ordered(pool, function, items, window):
    """pool.map with at most ``window`` results outstanding."""
    pending = collections.deque()
    for item in items:
        pending.append(pool.submit(function, item))
        if len(pending) >= window:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def _open_reader(path: Path, direct: bool) -> tuple[int, bool]:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    if direct and hasattr(os, "O_DIRECT"):
        try:
            return os.open(path, flags | os.O_DIRECT), True
        except OSError:
            pass
    return os.open(path, flags), False


class _Pread:
    """Whole-range preads into page-aligned buffers; O_DIRECT when the file
    system allows it (falls back to buffered reads otherwise)."""

    def __init__(self, path: Path, direct: bool) -> None:
        self.path = Path(path)
        self.fd, self.direct = _open_reader(self.path, direct)
        self._fallback = threading.Lock()  # readers are shared by worker threads

    def read(self, offset: int, length: int) -> mmap.mmap:
        buffer = mmap.mmap(-1, length)
        try:
            fd = self.fd
            try:
                count = os.preadv(fd, [buffer], offset)
            except OSError:
                # A file system that admits O_DIRECT opens but not these reads:
                # switch this reader to buffered I/O once, for every thread.
                with self._fallback:
                    if self.direct:
                        self.fd, self.direct = _open_reader(self.path, False)
                        self._retired = fd
                    elif fd == self.fd:
                        raise
                count = os.preadv(self.fd, [buffer], offset)
            _require(count == length, f"short read of {self.path}")
        except BaseException:
            buffer.close()
            raise
        return buffer

    def close(self) -> None:
        os.close(self.fd)
        retired = getattr(self, "_retired", None)
        if retired is not None:
            os.close(retired)


class _Pwrite:
    def __init__(self, path: Path, direct: bool) -> None:
        self.path = Path(path)
        flags = os.O_WRONLY | os.O_CREAT | getattr(os, "O_CLOEXEC", 0)
        self.direct = False
        if direct and hasattr(os, "O_DIRECT"):
            try:
                self.fd = os.open(self.path, flags | os.O_DIRECT, 0o644)
                self.direct = True
                return
            except OSError:
                pass
        self.fd = os.open(self.path, flags, 0o644)

    def write(self, offset: int, payload: bytes) -> None:
        buffer = mmap.mmap(-1, len(payload))
        buffer[:] = payload
        try:
            try:
                count = os.pwritev(self.fd, [buffer], offset)
            except OSError:
                if not self.direct:
                    raise
                os.close(self.fd)
                self.fd = os.open(self.path, os.O_WRONLY | getattr(os, "O_CLOEXEC", 0))
                self.direct = False
                count = os.pwritev(self.fd, [buffer], offset)
            _require(count == len(payload), f"short write of {self.path}")
        finally:
            buffer.close()

    def sync_truncate(self, size: int) -> None:
        os.ftruncate(self.fd, size)
        os.fsync(self.fd)

    def close(self) -> None:
        os.close(self.fd)


def _write_json_atomic(path: Path, value: object) -> None:
    payload = (json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    temporary.replace(path)


def _ep2_universe(sources: Mapping[int, tuple[dict, Path]],
                  geometry: _Geometry = COLSPLIT2_GEOMETRY) -> tuple[list, int]:
    """Validated (layer, Expert) order and the EP2 split point."""
    full_kernel, full_slot = geometry.full_kernel_id, geometry.full_slot_bytes
    _require(set(sources) == {0, 1}, "requires the EP2 packages of both ranks")
    indexes = {rank: sources[rank][0] for rank in (0, 1)}
    shared = ("model_id", "revision", "source_layout_sha256", "source_manifest_sha256",
              "config_sha256", "target_sm", "kernel_plugin_abi", "quantization_id",
              "workspace", "alignment", "pack_gap_bytes", "scope", "package_kind")
    for rank, index in indexes.items():
        _require(index.get("owner") == f"rank{rank}" and index.get("kernel_id") == full_kernel and
                 index.get("arena_slot_bytes") == full_slot and index.get("alignment") == ALIGNMENT and
                 index.get("pack_gap_bytes") == 0, f"rank {rank} EP2 package geometry differs")
    _require(all(indexes[0].get(key) == indexes[1].get(key) for key in shared) and
             indexes[0].get("quantization") == indexes[1].get("quantization"),
             "EP2 rank packages describe different sources or kernels")
    owned: dict[int, dict] = {}
    by_layer: dict[int, dict[int, set]] = collections.defaultdict(lambda: {0: set(), 1: set()})
    for rank, index in indexes.items():
        previous = None
        for position, block in enumerate(index.get("blocks", [])):
            key = (block["layer_id"], block["expert_id"])
            _require(previous is None or key > previous, f"rank {rank} EP2 blocks are not in (layer, Expert) order")
            _require(block.get("owner") == f"rank{rank}" and block.get("pack_offset") == position * full_slot and
                     block.get("stored_bytes") == full_slot, f"rank {rank} EP2 block {key} placement differs")
            previous = key
            owned[key] = (rank, block)
            by_layer[key[0]][rank].add(key[1])
    _require(bool(owned), "EP2 packages are empty")
    split = None
    for layer, ranks in sorted(by_layer.items()):
        low, high = ranks[0], ranks[1]
        count = len(low) + len(high)
        _require(len(low) == len(high) and low == set(range(count // 2)) and
                 high == set(range(count // 2, count)), f"layer {layer} EP2 owners are not complementary halves")
        _require(split is None or split == count // 2, "EP2 layers own different Expert counts")
        split = count // 2
    return sorted(owned.items()), split


def colsplit_index(ep2_index: Mapping[str, object], rank: int, *, layout_sha256: str,
                   blocks: list[dict], pack_bytes: int, pack_sha256: str,
                   geometry: _Geometry = COLSPLIT2_GEOMETRY) -> dict[str, object]:
    """Rank r's colsplit2 package index over ``blocks`` (EP2 rank r's
    identity fields; the colsplit2 compiler, kernel, slot and layout)."""
    quantization = dict(ep2_index["quantization"], layout_sha256=layout_sha256)
    return {
        "schema_version": 1, "package_kind": ep2_index["package_kind"], "scope": ep2_index["scope"],
        "compiler_id": geometry.compiler_id, "model_id": ep2_index["model_id"],
        "revision": ep2_index["revision"],
        "source_layout_sha256": ep2_index["source_layout_sha256"],
        "source_manifest_sha256": ep2_index["source_manifest_sha256"],
        "config_sha256": ep2_index["config_sha256"], "owner": f"rank{rank}",
        "target_sm": ep2_index["target_sm"], "kernel_id": geometry.kernel_id, "kernel_plugin_abi": 1,
        "quantization_id": ep2_index["quantization_id"], "quantization": quantization,
        "workspace": dict(ep2_index["workspace"]), "alignment": ALIGNMENT, "pack_gap_bytes": 0,
        "arena_slot_bytes": geometry.slot_bytes, "data_bytes": len(blocks) * geometry.useful(rank),
        "padding_bytes": len(blocks) * (geometry.slot_bytes - geometry.useful(rank)),
        "pack_bytes": pack_bytes,
        "pack_sha256": pack_sha256, "blocks": blocks,
    }


def _fingerprint(sources, layout_sha256, ranks, geometry: _Geometry = COLSPLIT2_GEOMETRY) -> str:
    value = {"sources": {str(rank): sources[rank][0]["pack_sha256"] for rank in (0, 1)},
             "layout_sha256": layout_sha256, "ranks": sorted(ranks)}
    if geometry.name != "colsplit2":
        value["geometry"] = geometry.name
    return _sha(json.dumps(value, sort_keys=True).encode())


def derive_colsplit_packages(sources: Mapping[int, tuple[dict, Path]], outputs: Mapping[int, Path], *,
                             layout_sha256: str, workers: int = 8, direct_io: bool = True,
                             checkpoint_blocks: int = 384,
                             progress: Callable[[dict], None] | None = None,
                             geometry: _Geometry = COLSPLIT2_GEOMETRY) -> dict[int, dict]:
    """Write the colsplit2 package of every rank in ``outputs`` (directories
    receiving experts.pack and index.json) in one ordered pass over both
    verified EP2 packages ``sources`` ({rank: (index value, pack path)}).

    Every EP2 block is read once (from the rank owning it in EP2), checked
    against its index hash and its operands, and cut for every output rank.
    A run interrupted after a checkpoint resumes there (the durable prefix is
    rehashed); returns {rank: index value}.
    """
    _require(outputs and set(outputs) <= set(geometry.ranks),
             f"output ranks must be a subset of {list(geometry.ranks)}")
    SLOT_BYTES, FULL_SLOT_BYTES = geometry.slot_bytes, geometry.full_slot_bytes  # noqa: N806
    _require(type(workers) is int and 1 <= workers <= 64 and type(checkpoint_blocks) is int and
             checkpoint_blocks >= 1, "workers/checkpoint bounds are invalid")
    order, _ = _ep2_universe(sources, geometry)
    ranks = sorted(outputs)
    fingerprint = _fingerprint(sources, layout_sha256, ranks, geometry)
    roots = {rank: Path(outputs[rank]).expanduser().resolve() for rank in ranks}
    for root in roots.values():
        root.mkdir(parents=True, exist_ok=True)
        _require(not (root / "index.json").exists(), f"refusing to overwrite a finished package: {root}")
    progress_paths = {rank: roots[rank] / "colsplit-progress.json" for rank in ranks}
    journals = {rank: roots[rank] / "blocks.jsonl.partial" for rank in ranks}
    packs = {rank: roots[rank] / "experts.pack.partial" for rank in ranks}
    done = 0
    states = {rank: (json.loads(progress_paths[rank].read_bytes()) if progress_paths[rank].exists() else None)
              for rank in ranks}
    if any(state is not None for state in states.values()):
        _require(all(state is not None and state.get("fingerprint") == fingerprint for state in states.values()) and
                 len({state["blocks_done"] for state in states.values()}) == 1,
                 "resume state belongs to other inputs; use new outputs")
        done = next(iter(states.values()))["blocks_done"]
    else:
        for rank in ranks:
            for path in (packs[rank], journals[rank]):
                _require(not path.exists() or path.stat().st_size == 0, f"unowned partial output: {path}")
            # Own the partial outputs before the first byte is written: a crash
            # before the first checkpoint resumes from block 0.
            _write_json_atomic(progress_paths[rank], {"fingerprint": fingerprint, "blocks_done": 0,
                                                      "pack_prefix_sha256": hashlib.sha256().hexdigest()})
    readers = {rank: _Pread(sources[rank][1], direct_io) for rank in (0, 1)}
    writers = {rank: _Pwrite(packs[rank], direct_io) for rank in ranks}
    digests = {rank: hashlib.sha256() for rank in ranks}
    records: dict[int, list[dict]] = {rank: [] for rank in ranks}
    try:
        for rank in ranks:
            pack_bytes = done * SLOT_BYTES
            writers[rank].sync_truncate(pack_bytes)
            lines = journals[rank].read_bytes().splitlines(keepends=True) if journals[rank].exists() else []
            _require(len(lines) >= done, f"rank {rank} journal is shorter than its checkpoint")
            lines = lines[:done]
            journals[rank].write_bytes(b"".join(lines))
            records[rank] = [json.loads(line) for line in lines]
            if done:
                prefix = _Pread(packs[rank], False)
                try:
                    for start in range(0, pack_bytes, 64 * SLOT_BYTES):
                        chunk = prefix.read(start, min(64 * SLOT_BYTES, pack_bytes - start))
                        digests[rank].update(chunk)
                        chunk.close()
                finally:
                    prefix.close()
                _require(digests[rank].hexdigest() == states[rank]["pack_prefix_sha256"],
                         f"rank {rank} durable prefix differs from its checkpoint")

        def work(position):
            (layer, expert), (owner, block) = order[position]
            payload = readers[owner].read(block["pack_offset"], FULL_SLOT_BYTES)
            try:
                _require(_sha(payload) == block["sha256"], f"EP2 block ({layer}, {expert}) differs from its hash")
                derived = geometry.derive(block, payload, ranks)
            finally:
                payload.close()
            return {rank: (data, _block_record(layer, expert, rank, position, data, views, geometry))
                    for rank, (data, views) in derived.items()}

        journal_streams = {rank: journals[rank].open("ab") for rank in ranks}
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                cursor = done
                for derived in _ordered(pool, work, range(done, len(order)), max(2, 2 * workers)):
                    for rank in ranks:
                        data, record = derived[rank]
                        writers[rank].write(cursor * SLOT_BYTES, data)
                        digests[rank].update(data)
                        line = json.dumps(record, sort_keys=True, separators=(",", ":")).encode() + b"\n"
                        journal_streams[rank].write(line)
                        records[rank].append(record)
                    cursor += 1
                    if cursor % checkpoint_blocks == 0 or cursor == len(order):
                        for rank in ranks:
                            os.fsync(writers[rank].fd)
                            journal_streams[rank].flush()
                            os.fsync(journal_streams[rank].fileno())
                            _write_json_atomic(progress_paths[rank], {
                                "fingerprint": fingerprint, "blocks_done": cursor,
                                "pack_prefix_sha256": digests[rank].hexdigest()})
                        if progress is not None:
                            progress({"blocks_done": cursor, "blocks": len(order)})
        finally:
            for stream in journal_streams.values():
                stream.close()
    finally:
        for reader in readers.values():
            reader.close()
        for writer in writers.values():
            writer.close()
    results = {}
    for rank in ranks:
        pack_bytes = len(order) * SLOT_BYTES
        _require(packs[rank].stat().st_size == pack_bytes, f"rank {rank} pack size differs")
        value = colsplit_index(sources[rank if geometry.name == "colsplit2" else 0][0], rank, layout_sha256=layout_sha256,
                               blocks=records[rank], pack_bytes=pack_bytes,
                               pack_sha256=digests[rank].hexdigest(), geometry=geometry)
        packs[rank].replace(roots[rank] / "experts.pack")
        _write_json_atomic(roots[rank] / "index.json", value)
        for path in (journals[rank], progress_paths[rank]):
            path.unlink(missing_ok=True)
        results[rank] = value
    return results


def verify_colsplit_package(root: Path, rank: int, sources: Mapping[int, tuple[dict, Path]], *,
                            layout_sha256: str, workers: int = 8, direct_io: bool = True,
                            geometry: _Geometry = COLSPLIT2_GEOMETRY) -> dict[str, object]:
    """Independent re-read: every colsplit2 block of ``root`` must equal
    colsplit_block() of its EP2 source block, with the derived records, block
    and pack hashes; the index must be exactly colsplit_index()."""
    root = Path(root).expanduser().resolve()
    value = json.loads((root / "index.json").read_bytes())
    _require(rank in geometry.ranks, "rank differs from the column split")
    SLOT_BYTES, FULL_SLOT_BYTES = geometry.slot_bytes, geometry.full_slot_bytes  # noqa: N806
    order, _ = _ep2_universe(sources, geometry)
    _require(len(value.get("blocks", [])) == len(order), "block count differs from the EP2 universe")
    _require((root / "experts.pack").stat().st_size == len(order) * SLOT_BYTES, "pack size differs")
    reader = _Pread(root / "experts.pack", direct_io)
    ep2 = {owner: _Pread(sources[owner][1], direct_io) for owner in (0, 1)}
    digest = hashlib.sha256()
    blocks = []
    try:
        def work(position):
            (layer, expert), (owner, block) = order[position]
            source = ep2[owner].read(block["pack_offset"], FULL_SLOT_BYTES)
            stored = reader.read(position * SLOT_BYTES, SLOT_BYTES)
            try:
                _require(_sha(source) == block["sha256"], f"EP2 block ({layer}, {expert}) differs from its hash")
                expected, views = geometry.derive(block, source, (rank,))[rank]
                _require(stored[:] == expected and expected == geometry.cut(source[:], rank),
                         f"block ({layer}, {expert}) is not the cut of its EP2 block")
            finally:
                source.close()
                stored.close()
            return expected, _block_record(layer, expert, rank, position, expected, views, geometry)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for position, (expected, record) in enumerate(
                    _ordered(pool, work, range(len(order)), max(2, 2 * workers))):
                _require(value["blocks"][position] == record, f"block record {position} differs")
                digest.update(expected)
                blocks.append(record)
    finally:
        reader.close()
        for item in ep2.values():
            item.close()
    expected_value = colsplit_index(sources[rank if geometry.name == "colsplit2" else 0][0], rank, layout_sha256=layout_sha256, blocks=blocks,
                                    pack_bytes=len(order) * SLOT_BYTES, pack_sha256=digest.hexdigest(),
                                    geometry=geometry)
    _require(value == expected_value, "index differs from the derivation")
    return {"rank": rank, "blocks": len(blocks), "pack_sha256": digest.hexdigest(),
            "index_sha256": _sha((root / "index.json").read_bytes()), "verified": True}
