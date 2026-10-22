"""CPU checks of the M9a replay converter (dspark_replay.py): the flat trace / drafts layouts pin
the constants serve/dspark_replay.hpp writes (its test serve/tests/dspark_replay_test.cpp checks
the same sizes), the summary follows dspark_reference.summarize, the rank-identity check. Run:
python3 -m pytest -q <this file> (the .pt tests skip without torch).
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dspark_replay as rp  # noqa: E402


def make_trace(n: int, l: int, w: int) -> rp.FlatTrace:
    tokens = [1000 + q for q in range(n + 1)]
    rows = b"".join(struct.pack("<H", (q * 7 + j) & 0xFFFF) for q in range(n) for j in range(w))
    return rp.FlatTrace(n, l, w, tokens, rows)


def test_trace_layout_round_trip(tmp_path):
    trace = make_trace(13, 5, 6)
    rp.write_trace_bin(tmp_path / "t.bin", trace)
    data = (tmp_path / "t.bin").read_bytes()
    assert len(data) == 64 + 14 * 8 + 13 * 6 * 2
    assert data[:8] == b"MIRDSRP1"
    magic, schema, header, n, l, w, dtype, toff, hoff, zero = rp.TRACE_HEADER.unpack_from(data, 0)
    assert (schema, header, n, l, w, dtype, toff, hoff, zero) == (1, 64, 13, 5, 6, 1, 64, 64 + 14 * 8, 0)
    back = rp.read_trace_bin(tmp_path / "t.bin")
    assert back == trace
    with pytest.raises(rp.ReplayError, match="size"):
        (tmp_path / "x.bin").write_bytes(data + b"x")
        rp.read_trace_bin(tmp_path / "x.bin")
    with pytest.raises(rp.ReplayError, match="not a DSpark"):
        (tmp_path / "y.bin").write_bytes(b"MIRMHT01" + data[8:])
        rp.read_trace_bin(tmp_path / "y.bin")
    with pytest.raises(rp.ReplayError, match="shapes"):
        rp.write_trace_bin(tmp_path / "z.bin", rp.FlatTrace(13, 14, 6, trace.tokens, trace.main_hidden))


def drafts_fixture() -> rp.FlatDrafts:
    # Anchors 4..12 (L = 5, N = 13), hits = anchor % 4 leading drafts equal the tokens.
    tokens = [1000 + q for q in range(14)]
    anchors = list(range(4, 13))
    drafts, confidence = [], []
    for a in anchors:
        row = []
        for i in range(5):
            p = a + 2 + i
            row.append(tokens[p] if i < a % 4 and p < len(tokens) else -1)
        drafts.append(row)
        confidence.append([2.0] * 5)
    return rp.FlatDrafts(2, 5, 5, 13, anchors, [tokens[a + 1] for a in anchors], drafts, confidence, [1.875] * 9)


def test_drafts_layout_round_trip_and_summary(tmp_path):
    drafts = drafts_fixture()
    rp.write_drafts_bin(tmp_path / "d.bin", drafts)
    data = (tmp_path / "d.bin").read_bytes()
    assert len(data) == 64 + 9 * 8 * 2 + 45 * 8 + 45 * 4 + 9 * 8
    magic, schema, header, s, b, rank, l, n, *zeros = rp.DRAFTS_HEADER.unpack_from(data, 0)
    assert (magic, schema, header, s, b, rank, l, n, zeros) == (b"MIRDSDR1", 1, 64, 9, 5, 2, 5, 13, [0, 0])
    back = rp.read_drafts_bin(tmp_path / "d.bin")
    assert back == drafts
    tokens = [1000 + q for q in range(14)]
    summary = rp.summarize(back, tokens)
    expected = []
    for a, row in zip(drafts.anchors, drafts.drafts):
        count = 0
        for i, d in enumerate(row):
            if a + 2 + i >= len(tokens) or tokens[a + 2 + i] != d:
                break
            count += 1
        expected.append(count)
    assert summary["steps"] == 9
    assert summary["mean_accepted_drafts_k5"] == sum(expected) / 9
    assert summary["first_draft_hit_rate"] == sum(e > 0 for e in expected) / 9
    assert summary["mean_k_confidence_cap"] == 5  # sigmoid(2)^5 = 0.53 >= 0.1
    assert summary["invalid_drafts"] == sum(v < 0 for row in drafts.drafts for v in row)
    assert summary["seed_step_ms"] == 1.875 and summary["mean_step_ms"] == 1.875
    assert rp.confidence_k([-3.0] * 5) == 0 and rp.confidence_k([3.0, 3.0, -3.0, 3.0, 3.0]) == 2
    with pytest.raises(rp.ReplayError, match="not a DSpark drafts"):
        rp.read_drafts_bin(_trace_as_drafts(tmp_path))


def _trace_as_drafts(tmp_path):
    rp.write_trace_bin(tmp_path / "t2.bin", make_trace(3, 1, 2))
    return tmp_path / "t2.bin"


def test_check_identical(tmp_path):
    a = drafts_fixture()
    b = drafts_fixture()
    b.rank = 3
    report = rp.check_identical(a, b)
    assert report["identical"] and report["ranks"] == [2, 3] and report["draft_tokens_differ"] == 0
    b.drafts[0][0] = 7
    b.confidence[1][2] = 2.5
    report = rp.check_identical(a, b)
    assert not report["identical"] and report["draft_tokens_differ"] == 1 and abs(report["confidence_max_abs_diff"] - 0.5) < 1e-6
    b.anchors[0] = 99
    with pytest.raises(rp.ReplayError):
        rp.check_identical(a, b)


def test_pt_round_trip(tmp_path):
    torch = pytest.importorskip("torch")
    n, l, w = 13, 5, 4
    tokens = torch.arange(1000, 1000 + n + 1, dtype=torch.int64)
    hidden = (torch.arange(n * w, dtype=torch.float32).view(n, w) * 0.25).to(torch.bfloat16)
    torch.save({"tokens": tokens, "main_hidden": hidden, "prefill": l}, tmp_path / "trace.pt")
    report = rp.export_trace(tmp_path / "trace.pt", tmp_path / "trace.bin")
    assert report["steps"] == n - l + 1 and report["width"] == w
    flat = rp.read_trace_bin(tmp_path / "trace.bin")
    assert flat.tokens == tokens.tolist()
    assert torch.frombuffer(bytearray(flat.main_hidden), dtype=torch.bfloat16).view(n, w).equal(hidden)
    drafts = drafts_fixture()
    drafts.positions, drafts.prefill = n, l
    rp.write_drafts_bin(tmp_path / "native.bin", drafts)
    (tmp_path / "native.json").write_text('{"rank": 2, "label": "code"}')
    report = rp.import_drafts(tmp_path / "native.bin", tmp_path / "native.pt", tmp_path / "trace.pt")
    packed = torch.load(tmp_path / "native.pt")
    assert packed["anchors"].tolist() == drafts.anchors and packed["drafts"].shape == (9, 5)
    assert packed["confidence"].dtype == torch.float32 and packed["provenance"]["serve"]["label"] == "code"
    assert packed["summary"]["steps"] == 9 and report["summary"]["steps"] == 9
    # dspark_reference.compare's inputs: anchors equal, agreement over drafts.
    import dspark_reference as ref  # noqa: E402

    assert ref.agreement(packed["drafts"], packed["drafts"]) == 1.0
