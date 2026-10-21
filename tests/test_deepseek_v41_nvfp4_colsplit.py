import hashlib
import json
import os
import re
from pathlib import Path

import pytest

from mirage.adapters import deepseek_v41_nvfp4_colsplit as c
from mirage.adapters.deepseek_v41_composition_profile import load_native_expert_layout

HEADER = (Path(__file__).resolve().parents[1] / "runtime/backends/deepseek_v41_ffn/include/"
          "mirage/backends/deepseek_v41_ffn/nvfp4_colsplit.hpp")


def _numbers(text):
    return {name: int(value.replace("'", "")) for name, value in
            re.findall(r"inline constexpr std::size_t (\w+) = ([0-9']+);", text)}


def _header_constants():
    text = HEADER.read_text()
    colsplit_part, full_part = text.split("namespace full {", 1)
    strings = dict(re.findall(r'inline constexpr char (\w+)\[\] = "([^"]+)";', text))
    return _numbers(colsplit_part), _numbers(full_part.split("}  // namespace full", 1)[0]), strings


def test_python_mirror_matches_cpp_header():
    values, full, strings = _header_constants()
    assert strings["kernel_id"] == c.KERNEL_ID
    assert strings["layout_id"] == c.LAYOUT_ID
    assert values["weight_bytes"] == c.WEIGHT_BYTES
    assert values["scale_bytes"] == c.SCALE_BYTES
    assert values["hidden"] == c.HIDDEN and values["intermediate"] == c.INTERMEDIATE
    assert values["alignment"] == c.ALIGNMENT
    # The full EP2 block the halves are cut from.
    assert full == {"projection_span": c.FULL_PROJECTION_SPAN, "weight_bytes": c.FULL_WEIGHT_BYTES,
                    "scale_offset": c.FULL_SCALE_OFFSET, "scale_bytes": c.FULL_SCALE_BYTES,
                    "scalars_offset": c.FULL_SCALARS_OFFSET, "slot_bytes": c.FULL_SLOT_BYTES}


def test_pieces_cover_the_colsplit_payload_without_overlap():
    for rank in (0, 1):
        covered = []
        for piece in c.pieces(rank):
            covered.append((piece.destination, piece.destination + piece.bytes))
        covered.sort()
        assert covered[0][0] == 0 and covered[-1][1] == c.PAYLOAD_BYTES
        for (_, end), (begin, _) in zip(covered, covered[1:]):
            assert end == begin


def test_both_ranks_halves_partition_each_full_tensor():
    for projection in range(3):
        w0, w1 = c.weight_piece(projection, 0), c.weight_piece(projection, 1)
        s0, s1 = c.scale_piece(projection, 0), c.scale_piece(projection, 1)
        base = projection * c.FULL_PROJECTION_SPAN
        assert w0.source == base and w1.source == w0.source + w0.bytes
        assert w1.source + w1.bytes == base + c.FULL_WEIGHT_BYTES
        assert s0.source == base + c.FULL_SCALE_OFFSET and s1.source == s0.source + s0.bytes
        assert s1.source + s1.bytes == base + c.FULL_SCALE_OFFSET + c.FULL_SCALE_BYTES


def test_colsplit_block_is_a_literal_cut_of_the_full_block():
    full = bytes((i * 7 + 3) % 251 for i in range(c.FULL_SLOT_BYTES))
    for rank in (0, 1):
        block = c.colsplit_block(full, rank)
        assert len(block) == c.SLOT_BYTES
        assert block[c.PAYLOAD_BYTES:] == bytes(c.SLOT_BYTES - c.PAYLOAD_BYTES)
        for piece in c.pieces(rank):
            assert block[piece.destination:piece.destination + piece.bytes] == \
                full[piece.source:piece.source + piece.bytes]


# ---- colsplit4 (TP4, docs/plans/deepseek-v41-tp4-dspark.md §3.1) ------------

C4 = c.COLSPLIT4
# The names module M4's header is expected to define inside
# `namespace mirage::backends::deepseek_v41_ffn::colsplit4` (same header).
HEADER_C4_SCALARS = {
    "ranks": 4, "experts": 384, "group_experts": 96, "hidden": 5120, "intermediate": 2304,
    "tile_rows": 128, "up_rows_max": 640, "down_rows": 1280,
    "w1_weight_offset": 0, "w1_scale_offset": 1_638_400, "w2_weight_offset": 1_740_800,
    "w2_scale_offset": 3_215_360, "w3_weight_offset": 3_307_520, "w3_scale_offset": 4_945_920,
    "payload_bytes": 5_048_320, "alignment": 4096, "slot_bytes": 5_050_368,
    "full_block_bytes": 18_800_640,
}
HEADER_C4_ARRAYS = {"up_row_begin": [0, 640, 1280, 1792], "up_rows": [640, 640, 512, 512]}


def _colsplit4_header_section():
    text = HEADER.read_text()
    if C4.kernel_id not in text:
        pytest.skip("nvfp4_colsplit.hpp has no colsplit4 section yet (module M4); "
                    f"expected kernel id {C4.kernel_id}")
    start = text.find("namespace colsplit4")
    assert start >= 0, "colsplit4 constants must live in `namespace colsplit4`"
    return text[start:]


def test_colsplit4_python_mirror_matches_cpp_header():
    section = _colsplit4_header_section()
    strings = dict(re.findall(r'inline constexpr char (\w+)\[\] = "([^"]+)";', section))
    scalars = {name: int(value.replace("'", "")) for name, value in re.findall(
        r"inline constexpr std::(?:size_t|uint32_t) (\w+) = ([0-9']+);", section)}
    arrays = {name: [int(v.replace("'", "")) for v in values.split(",")] for name, values in
              re.findall(r"inline constexpr std::(?:size_t|uint32_t) (\w+)\[\w*\] = \{([0-9', ]+)\};",
                         section)}
    assert (strings.get("kernel_id"), strings.get("layout_id")) == (C4.kernel_id, C4.layout_id)
    missing = sorted(set(HEADER_C4_SCALARS) - set(scalars)) + sorted(set(HEADER_C4_ARRAYS) - set(arrays))
    assert not missing, f"colsplit4 header lacks constants: {missing}"
    assert {k: scalars[k] for k in HEADER_C4_SCALARS} == HEADER_C4_SCALARS
    assert {k: arrays[k] for k in HEADER_C4_ARRAYS} == HEADER_C4_ARRAYS


EXAMPLE_C4_SECTION = """
namespace colsplit4 {
inline constexpr char kernel_id[] = "deepseek_v41.nvfp4_routed_expert.colsplit4.v1";
inline constexpr char layout_id[] = "mirage.nvfp4.cutlass.sm121.colsplit4.v1";
inline constexpr std::uint32_t ranks = 4;
inline constexpr std::uint32_t experts = 384;
inline constexpr std::uint32_t group_experts = 96;
inline constexpr std::size_t hidden = 5120;
inline constexpr std::size_t intermediate = 2304;
inline constexpr std::size_t tile_rows = 128;
inline constexpr std::size_t up_rows_max = 640;
inline constexpr std::size_t down_rows = 1280;
inline constexpr std::size_t up_row_begin[4] = {0, 640, 1'280, 1'792};
inline constexpr std::size_t up_rows[4] = {640, 640, 512, 512};
inline constexpr std::size_t w1_weight_offset = 0;
inline constexpr std::size_t w1_scale_offset = 1'638'400;
inline constexpr std::size_t w2_weight_offset = 1'740'800;
inline constexpr std::size_t w2_scale_offset = 3'215'360;
inline constexpr std::size_t w3_weight_offset = 3'307'520;
inline constexpr std::size_t w3_scale_offset = 4'945'920;
inline constexpr std::size_t payload_bytes = 5'048'320;
inline constexpr std::size_t alignment = 4096;
inline constexpr std::size_t slot_bytes = 5'050'368;
inline constexpr std::size_t full_block_bytes = 18'800'640;
}  // namespace colsplit4
"""


def test_colsplit4_header_parser_accepts_the_reference_section(tmp_path, monkeypatch):
    header = tmp_path / "nvfp4_colsplit.hpp"
    header.write_text(HEADER.read_text() + EXAMPLE_C4_SECTION)
    globals()["HEADER"], saved = header, HEADER
    try:
        test_colsplit4_python_mirror_matches_cpp_header()
        header.write_text(HEADER.read_text().replace("5'050'368", "5'349'376"))
        with pytest.raises(AssertionError):
            test_colsplit4_python_mirror_matches_cpp_header()
    finally:
        globals()["HEADER"] = saved


def test_colsplit4_python_constants():
    assert (C4.kernel_id, C4.layout_id) == ("deepseek_v41.nvfp4_routed_expert.colsplit4.v1",
                                            "mirage.nvfp4.cutlass.sm121.colsplit4.v1")
    assert (C4.full_kernel_id, C4.quantization_id) == ("deepseek_v41.fp4_routed_expert.v1",
                                                       "fp4-e2m1-ue8m0-group32-v1")
    assert [list(r) for r in C4.up_row_ranges] == [[0, 640], [640, 640], [1280, 512], [1792, 512]]
    assert [C4.rows("w2", r) for r in range(4)] == [(0, 1280), (1280, 1280), (2560, 1280), (3840, 1280)]
    assert {v.role: v.offset for v in C4.views} == {
        "w1_weight_fp4": HEADER_C4_SCALARS["w1_weight_offset"],
        "w1_scale_e8m0": HEADER_C4_SCALARS["w1_scale_offset"],
        "w2_weight_fp4": HEADER_C4_SCALARS["w2_weight_offset"],
        "w2_scale_e8m0": HEADER_C4_SCALARS["w2_scale_offset"],
        "w3_weight_fp4": HEADER_C4_SCALARS["w3_weight_offset"],
        "w3_scale_e8m0": HEADER_C4_SCALARS["w3_scale_offset"]}
    assert (C4.payload_bytes, C4.slot_bytes, C4.full_block_bytes) == (5_048_320, 5_050_368, 18_800_640)
    native = load_native_expert_layout()  # the registered full layout it is cut from
    assert native.layout_sha256 == C4.full_layout_sha256 and native.block_bytes == C4.full_block_bytes
    assert [(v.role, v.block_offset, v.length) for v in native.views] == [
        (v.role, v.full_offset, v.row_bytes * (5120 if v.role.startswith("w2") else 2304))
        for v in C4.views]
    layout = c.colsplit4_kernel_layout()
    payload = {k: v for k, v in layout.items() if k != "layout_sha256"}
    assert layout["layout_sha256"] == hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def test_colsplit4_pieces_partition_every_full_tensor():
    for view in C4.views:
        rows_full = 5120 if view.role.startswith("w2") else 2304
        sources = sorted((p.source, p.bytes) for rank in range(4)
                         for p in C4.pieces(rank) if p.destination == view.offset)
        assert sources[0][0] == view.full_offset
        for (start, length), (following, _) in zip(sources, sources[1:]):
            assert start + length == following
        assert sources[-1][0] + sources[-1][1] == view.full_offset + rows_full * view.row_bytes
        assert all(length <= view.capacity and length % (128 * view.row_bytes) == 0
                   for _, length in sources)


def test_colsplit4_block_is_a_literal_cut_with_zero_padding():
    full = os.urandom(C4.full_block_bytes)
    for rank in range(4):
        block = C4.block(full, rank)
        assert len(block) == C4.slot_bytes
        covered = bytearray(C4.slot_bytes)
        for piece in C4.pieces(rank):
            assert block[piece.destination:piece.destination + piece.bytes] == \
                full[piece.source:piece.source + piece.bytes]
            covered[piece.destination:piece.destination + piece.bytes] = b"\1" * piece.bytes
        assert sum(covered) == C4.useful_bytes(rank)
        assert bytes(b for b, mark in zip(block, covered) if not mark) == \
            bytes(C4.slot_bytes - C4.useful_bytes(rank))
    # Row level: rank 2's W1 row j is the full block's W1 row 1280 + j.
    block = C4.block(full, 2)
    assert block[5 * 2560:6 * 2560] == full[(1280 + 5) * 2560:(1280 + 6) * 2560]
