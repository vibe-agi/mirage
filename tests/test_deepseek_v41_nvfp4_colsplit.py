import re
from pathlib import Path

from mirage.adapters import deepseek_v41_nvfp4_colsplit as c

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
