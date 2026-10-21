import os
import re
from pathlib import Path

import pytest

from mirage.adapters import deepseek_v41_nvfp4_colsplit as c
from mirage.adapters.deepseek_v41_composition_profile import load_native_expert_layout

HEADER = (Path(__file__).resolve().parents[1] / "runtime/backends/deepseek_v41_ffn/include/"
          "mirage/backends/deepseek_v41_ffn/nvfp4_colsplit.hpp")
_NS = "mirage::backends::deepseek_v41_ffn::"
_STRINGS = r'inline constexpr (?:const )?char (\w+)\[\] = "([^"]+)";'
_SCALARS = r"inline constexpr std::(?:size_t|uint32_t) (\w+) = ([0-9']+);"


def _numbers(text, pattern=r"inline constexpr std::size_t (\w+) = ([0-9']+);"):
    return {name: int(value.replace("'", "")) for name, value in re.findall(pattern, text)}


def _namespace(text, name):
    """The text of `namespace <ns>::<name> {` up to its closing comment."""
    start = text.find(f"namespace {_NS}{name} {{")
    if start < 0:
        return None
    end = text.find(f"}}  // namespace {_NS}{name}", start)
    assert end > start, f"namespace {name} has no closing comment"
    return text[start:end]


def _header_constants(text=None):
    text = HEADER.read_text() if text is None else text
    section = _namespace(text, "colsplit")
    assert section is not None, "colsplit2 constants must live in namespace colsplit"
    colsplit_part, full_part = section.split("namespace full {", 1)
    strings = dict(re.findall(_STRINGS, section))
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
# Module M4's `namespace colsplit4` (identity + plan numbers of colsplit_n at
# world 4), mirrored by deepseek_v41_nvfp4_colsplit.COLSPLIT4 / colsplit_n.

C4 = c.COLSPLIT4
HEADER_C4 = {
    "ranks": 4, "group_experts": 96, "up_rows_max": 640, "down_rows": 1280,
    "up_span_wide": 1_843_208, "up_span_narrow": 1_474_568, "down_span": 1_658_888,
    "payload_wide": 5_345_304, "payload_narrow": 4_608_024, "slot_bytes": 5_349_376,
    "alignment": 4096,
}
# M4's section verbatim (tp4/m4-ffn 7a5ec27), the parser's reference input.
REFERENCE_C4_SECTION = """
namespace mirage::backends::deepseek_v41_ffn::colsplit4 {

// (`const char`: tests/test_deepseek_v41_nvfp4_colsplit.py reads the colsplit2
// `inline constexpr char` ids from this whole header.)
inline constexpr const char kernel_id[] = "deepseek_v41.nvfp4_routed_expert.colsplit4.v1";
inline constexpr const char layout_id[] = "mirage.nvfp4.cutlass.sm121.colsplit4.v1";
inline constexpr std::uint32_t ranks = 4;
inline constexpr std::uint32_t group_experts = 96;
// W1/W3 rows per rank 640/640/512/512 from 0/640/1280/1792; W2 1280 from 1280 r.
inline constexpr std::size_t up_rows_max = 640;
inline constexpr std::size_t down_rows = 1280;
// Projection spans: W1/W3 1,843,208 (ranks 0/1) or 1,474,568 (ranks 2/3), W2 1,658,888.
inline constexpr std::size_t up_span_wide = 1'843'208;
inline constexpr std::size_t up_span_narrow = 1'474'568;
inline constexpr std::size_t down_span = 1'658'888;
// Payload 5,345,304 (ranks 0/1) or 4,608,024 (ranks 2/3); uniform slot 1306 * 4096.
inline constexpr std::size_t payload_wide = 5'345'304;
inline constexpr std::size_t payload_narrow = 4'608'024;
inline constexpr std::size_t slot_bytes = 5'349'376;
inline constexpr std::size_t alignment = 4096;

}  // namespace mirage::backends::deepseek_v41_ffn::colsplit4
"""


def _check_colsplit4_section(text):
    section = _namespace(text, "colsplit4")
    if section is None:
        pytest.skip("nvfp4_colsplit.hpp has no colsplit4 section yet (module M4, branch tp4/m4-ffn); "
                    f"expected namespace {_NS}colsplit4 with kernel id {C4.kernel_id}")
    strings = dict(re.findall(_STRINGS, section))
    scalars = _numbers(section, _SCALARS)
    assert (strings.get("kernel_id"), strings.get("layout_id")) == (C4.kernel_id, C4.layout_id)
    missing = sorted(set(HEADER_C4) - set(scalars))
    assert not missing, f"colsplit4 header lacks constants: {missing}"
    assert {k: scalars[k] for k in HEADER_C4} == HEADER_C4


def test_colsplit4_python_mirror_matches_cpp_header():
    _check_colsplit4_section(HEADER.read_text())


def test_colsplit4_header_parser_accepts_m4s_section_and_rejects_drift():
    header = HEADER.read_text()
    if _namespace(header, "colsplit4") is None:
        header += REFERENCE_C4_SECTION
    _check_colsplit4_section(header)
    _header_constants(header)  # colsplit2 parsing is scoped and unaffected by colsplit4
    with pytest.raises(AssertionError):
        _check_colsplit4_section(header.replace("5'349'376", "5'050'368"))


def test_colsplit4_python_constants_match_colsplit_n():
    assert {name: getattr(C4, name) for name in HEADER_C4} == HEADER_C4
    assert (C4.kernel_id, C4.layout_id, C4.compiler_id, C4.full_kernel_id) == (
        "deepseek_v41.nvfp4_routed_expert.colsplit4.v1", "mirage.nvfp4.cutlass.sm121.colsplit4.v1",
        "mirage.deepseek_v41.nvfp4.colsplit4.v1", "deepseek_v41.nvfp4_routed_expert.v1")
    assert [C4.rows("w1", r) for r in range(4)] == [(0, 640), (640, 640), (1280, 512), (1792, 512)]
    assert [C4.rows("w2", r) for r in range(4)] == [(0, 1280), (1280, 1280), (2560, 1280), (3840, 1280)]
    assert [c.projection_offset_n(p, 4, r) for r in (0, 2) for p in (1, 2)] == \
        [1_843_208, 3_502_096, 1_474_568, 3_133_456]
    assert [C4.useful_bytes(r) for r in range(4)] == [5_345_304, 5_345_304, 4_608_024, 4_608_024]
    # World 2 of colsplit_n is colsplit2.
    assert [c.pieces_n(2, r) for r in (0, 1)] == [c.pieces(0), c.pieces(1)]
    assert c.slot_bytes_n(2) == c.SLOT_BYTES


def test_colsplit4_pieces_partition_every_full_tensor():
    for projection in range(3):
        for kind, full_offset, full_bytes in (("weight", 0, c.FULL_WEIGHT_BYTES if projection != 1 else
                                               c.FULL_WEIGHT_BYTES),
                                              ("scale", c.FULL_SCALE_OFFSET, c.FULL_SCALE_BYTES)):
            make = c.weight_piece_n if kind == "weight" else c.scale_piece_n
            parts = [make(projection, 4, r) for r in range(4)]
            base = projection * c.FULL_PROJECTION_SPAN + full_offset
            assert parts[0].source == base
            for left, right in zip(parts, parts[1:]):
                assert left.source + left.bytes == right.source
            assert parts[-1].source + parts[-1].bytes == base + full_bytes
        assert len({c.scalars_piece_n(projection, 4, r).source for r in range(4)}) == 1


def test_colsplit4_block_is_a_literal_cut_with_zero_padding():
    full = os.urandom(c.FULL_SLOT_BYTES)
    for rank in range(4):
        block = C4.block(full, rank)
        assert len(block) == C4.slot_bytes
        pieces = sorted(C4.pieces(rank), key=lambda piece: piece.destination)
        assert pieces[0].destination == 0
        for left, right in zip(pieces, pieces[1:]):
            assert left.destination + left.bytes == right.destination
        assert pieces[-1].destination + pieces[-1].bytes == C4.useful_bytes(rank)
        for piece in pieces:
            assert block[piece.destination:piece.destination + piece.bytes] == \
                full[piece.source:piece.source + piece.bytes]
        assert block[C4.useful_bytes(rank):] == bytes(C4.slot_bytes - C4.useful_bytes(rank))


# ---- colsplit4 over the 1017 MXFP4 block (proposal, distinct ids) -----------

M4X = c.COLSPLIT4_MXFP4


def test_mxfp4_proposal_has_distinct_ids_and_the_registered_source_layout():
    assert M4X.kernel_id != C4.kernel_id and M4X.layout_id != C4.layout_id
    assert (M4X.full_kernel_id, M4X.quantization_id) == ("deepseek_v41.fp4_routed_expert.v1",
                                                         "fp4-e2m1-ue8m0-group32-v1")
    native = load_native_expert_layout()
    assert native.layout_sha256 == M4X.full_layout_sha256 and native.block_bytes == M4X.full_block_bytes
    assert [(v.role, v.block_offset, v.length) for v in native.views] == [
        (v.role, v.full_offset, v.row_bytes * (5120 if v.role.startswith("w2") else 2304)) for v in M4X.views]
    assert (M4X.payload_bytes, M4X.slot_bytes) == (5_048_320, 5_050_368)
    assert [M4X.useful_bytes(r) for r in range(4)] == [5_048_320, 5_048_320, 4_352_000, 4_352_000]
    full = os.urandom(M4X.full_block_bytes)
    block = M4X.block(full, 2)
    assert block[5 * 2560:6 * 2560] == full[(1280 + 5) * 2560:(1280 + 6) * 2560]
