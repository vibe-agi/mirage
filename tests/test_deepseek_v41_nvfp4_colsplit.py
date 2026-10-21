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
# The selected TP4 layout is the official MXFP4 cut (c.TP4_EXPERTS, module M2),
# defined natively by module M4 in mxfp4_colsplit.hpp, namespace
# mxfp4_colsplit4: ids and scalars as constants, per-rank offsets as constexpr
# functions pinned by static_asserts. Both sides are checked here.

T4 = c.TP4_EXPERTS
C4 = c.COLSPLIT4  # the earlier NVFP4 mirror (geometry only)
MX_HEADER = HEADER.with_name("mxfp4_colsplit.hpp")
MX_STRINGS = {"kernel_id": T4.kernel_id, "layout_id": T4.layout_id,
              "quantization_id": T4.quantization_id, "full_kernel_id": T4.full_kernel_id}
MX_SCALARS = {"ranks": 4, "group_experts": 96, "hidden": 5120, "intermediate": 2304,
              "full_block_bytes": 18_800_640, "alignment": 4096, "slot_bytes": 5_050_368,
              "down_rows": 1280}


def _span(rank, projection):
    return sum(T4.rows(projection, rank)[1] * view.row_bytes for view in T4.views
               if view.role.startswith(projection))


def _python_function(name, args):
    if name == "view_offset":
        return T4.view_offset(*args)
    if name == "full_offset":
        return sum(view.row_bytes * (5120 if view.role.startswith("w2") else 2304)
                   for view in T4.views[:args[0]])
    if name == "payload_bytes":
        return T4.useful_bytes(*args)
    raise AssertionError(name)


def _check_mxfp4_section(text):
    section = _namespace(text, "mxfp4_colsplit4")
    if section is None:
        pytest.skip("mxfp4_colsplit.hpp (namespace mxfp4_colsplit4, module M4) is not in this tree; "
                    f"expected kernel id {T4.kernel_id}")
    strings = dict(re.findall(_STRINGS, section))
    scalars = _numbers(section, _SCALARS)
    assert {k: strings.get(k) for k in MX_STRINGS} == MX_STRINGS
    assert {k: scalars.get(k) for k in MX_SCALARS} == MX_SCALARS
    asserted = re.findall(r"(view_offset|full_offset|payload_bytes)\(([0-9, ]+)\) == ([0-9']+)", section)
    assert len(asserted) >= 8, "mxfp4_colsplit4 has too few pinned offsets"
    for name, args, value in asserted:
        numbers = tuple(int(item) for item in args.split(","))
        assert _python_function(name, numbers) == int(value.replace("'", "")), (name, numbers)


REFERENCE_MX_SECTION = """
namespace mirage::backends::deepseek_v41_ffn::mxfp4_colsplit4 {
inline constexpr const char kernel_id[] = "deepseek_v41.fp4_routed_expert.colsplit4.v1";
inline constexpr const char layout_id[] = "mirage.mxfp4.sm121.colsplit4.v1";
inline constexpr const char quantization_id[] = "fp4-e2m1-ue8m0-group32-v1";
inline constexpr const char full_kernel_id[] = "deepseek_v41.fp4_routed_expert.v1";
inline constexpr std::uint32_t ranks = 4;
inline constexpr std::uint32_t group_experts = 96;
inline constexpr std::size_t hidden = 5120;
inline constexpr std::size_t intermediate = 2304;
inline constexpr std::size_t full_block_bytes = 18'800'640;
inline constexpr std::size_t alignment = 4096;
inline constexpr std::size_t slot_bytes = 5'050'368;  // 1233 * 4096; payload 5,048,320 (ranks 0/1)
inline constexpr std::size_t down_rows = 1280;
static_assert(full_offset(1) == 5'898'240 && full_offset(2) == 6'266'880 && full_offset(3) == 12'165'120 &&
              full_offset(4) == 12'533'760 && full_offset(5) == 18'432'000 && full_offset(6) == full_block_bytes);
static_assert(view_offset(5, 0) == 4'945'920 && view_offset(5, 2) == 4'270'080 &&
              payload_bytes(0) == 5'048'320 && payload_bytes(2) == 4'352'000);
}  // namespace mirage::backends::deepseek_v41_ffn::mxfp4_colsplit4
"""


def test_tp4_mxfp4_python_mirror_matches_cpp_header():
    if not MX_HEADER.exists():
        pytest.skip(f"{MX_HEADER.name} (module M4, branch tp4/m4-ffn) is not in this tree yet")
    _check_mxfp4_section(MX_HEADER.read_text())


def test_mxfp4_header_parser_accepts_the_reference_section_and_rejects_drift():
    text = MX_HEADER.read_text() if MX_HEADER.exists() else REFERENCE_MX_SECTION
    _check_mxfp4_section(text)
    with pytest.raises(AssertionError):
        _check_mxfp4_section(text.replace("5'050'368", "5'349'376"))
    with pytest.raises(AssertionError):
        _check_mxfp4_section(text.replace("view_offset(5, 2) == 4'270'080", "view_offset(5, 2) == 4'945'920"))


def test_tp4_layout_numbers_match_the_header_names():
    assert (T4.kernel_id, T4.layout_id, T4.quantization_id) == (
        "deepseek_v41.fp4_routed_expert.colsplit4.v1", "mirage.mxfp4.sm121.colsplit4.v1",
        "fp4-e2m1-ue8m0-group32-v1")
    assert {"ranks": T4.ranks, "group_experts": T4.group_experts,
            "up_rows_max": T4.rows("w1", 0)[1], "down_rows": T4.down_rows,
            "up_span_wide": _span(0, "w1"), "up_span_narrow": _span(2, "w3"),
            "down_span": _span(3, "w2"), "payload_wide": T4.useful_bytes(1),
            "payload_narrow": T4.useful_bytes(2), "slot_bytes": T4.slot_bytes,
            "alignment": T4.alignment} == {
        "ranks": 4, "group_experts": 96, "up_rows_max": 640, "down_rows": 1280,
        "up_span_wide": 1_740_800, "up_span_narrow": 1_392_640, "down_span": 1_566_720,
        "payload_wide": 5_048_320, "payload_narrow": 4_352_000, "slot_bytes": 5_050_368,
        "alignment": 4096}
    # Per-rank view offsets (w1, w1 scale, w2, w2 scale, w3, w3 scale).
    assert [T4.view_offset(i, 0) for i in range(6)] == [0, 1_638_400, 1_740_800, 3_215_360,
                                                       3_307_520, 4_945_920]
    assert [T4.view_offset(i, 2) for i in range(6)] == [0, 1_310_720, 1_392_640, 2_867_200,
                                                       2_959_360, 4_270_080]


def test_nvfp4_colsplit_n_mirror_constants():
    assert (C4.up_span_wide, C4.up_span_narrow, C4.down_span, C4.slot_bytes) == (
        1_843_208, 1_474_568, 1_658_888, 5_349_376)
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
