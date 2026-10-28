"""CPU checks of the M1 trace converter (main_hidden_trace.py) on synthetic .bin traces.

The byte layout written here is the one serve/main_hidden_trace.hpp pins (its test
serve/tests/main_hidden_trace_test.cpp checks the same constants). Run:
PYTHONPATH=<torch deps> python3 -m pytest -q <this file> (the .pt tests skip without torch).
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import main_hidden_trace as mt  # noqa: E402


# ---- synthetic traces ------------------------------------------------------------------------

def row_bytes(position: int, salt: int = 0) -> bytes:
    """A BF16 [15360] row whose every element encodes (position, salt): distinct per row."""
    value = (position * 7 + salt) & 0xFFFF
    return struct.pack("<H", value) * mt.HIDDEN


def record(slot: int, position: int, token: int, produced: int, run_begin: int, kind: int, salt: int = 0) -> bytes:
    return mt.PREFIX.pack(slot, position, token, produced, run_begin, kind, 0) + row_bytes(position, salt)


def header(rank: int = 0, **overrides) -> bytes:
    fields = dict(magic=mt.MAGIC, schema=mt.SCHEMA, header_bytes=mt.HEADER_BYTES, hidden=mt.HIDDEN, dtype=mt.DTYPE_BF16,
                  prefix_bytes=mt.PREFIX_BYTES, record_bytes=mt.RECORD_BYTES, rank=rank)
    fields.update(overrides)
    return mt.HEADER.pack(fields["magic"], fields["schema"], fields["header_bytes"], fields["hidden"], fields["dtype"],
                          fields["prefix_bytes"], fields["record_bytes"], fields["rank"], *([0] * 7))


def token_records(slot: int, run_begin: int, tokens: list[int]) -> bytes:
    return b"".join(mt.TOKEN_RECORD.pack(slot, run_begin, run_begin + i, t) for i, t in enumerate(tokens))


def prompt_token(q: int) -> int:
    return 1000 + q


def generated(i: int) -> int:
    return 5000 + i


def request(slot: int, prompt: int, steps: int, run_ahead: bool = False, span_from: int | None = None,
            salt: int = 0) -> tuple[bytes, bytes]:
    """A greedy request on an empty slot: one prefill run of the prompt body (prompt - 1 tokens at
    0, exporting its last <= 128 rows), the last prompt token's step, `steps` decode steps whose fed
    token is the previous step's greedy token, optionally one run-ahead step at the end, and with
    `span_from` the decode positions >= span_from as committed verify-span rows (one span of all
    remaining rows). Returns (records, token records)."""
    body = prompt - 1
    fed = {q: prompt_token(q) for q in range(prompt)}
    out = b""
    tokens = b""
    if body >= 1:
        tokens += token_records(slot, 0, [fed[q] for q in range(body)])
        tail_from = max(0, body - mt.WINDOW)
        for q in range(tail_from, body):
            out += record(slot, q, fed[q], -1, 0, mt.KIND_PREFILL_TAIL, salt)
    produced = {}
    for i in range(steps + 1):
        q = prompt - 1 + i
        produced[q] = generated(i)
        if i > 0:
            fed[q] = generated(i - 1)
    span_rows = []
    for i in range(steps + 1):
        q = prompt - 1 + i
        if span_from is not None and q >= span_from:
            span_rows.append(q)
            continue
        out += record(slot, q, fed[q], produced[q], q, mt.KIND_STEP, salt)
    if span_rows:
        p0 = span_rows[0]
        for q in span_rows:
            out += record(slot, q, fed[q], produced[q], p0, mt.KIND_SPAN, salt)
    if run_ahead:
        q = prompt + steps
        out += record(slot, q, generated(steps), generated(steps + 1), q, mt.KIND_STEP, salt)
    return out, tokens


def warm_up(slot: int = 0) -> tuple[bytes, bytes]:
    """tp2::warm_up: prompt {0, 671, 4787}: a 2-token prefill run, a greedy step, a sampled step."""
    out = token_records(slot, 0, [0, 671])
    recs = record(slot, 0, 0, -1, 0, mt.KIND_PREFILL_TAIL) + record(slot, 1, 671, -1, 0, mt.KIND_PREFILL_TAIL)
    recs += record(slot, 2, 4787, 42, 2, mt.KIND_STEP)
    recs += record(slot, 3, 42, 77, 3, mt.KIND_STEP)  # the sampled step: fed 42 (greedy), drew something else
    return recs, out


def write_trace(tmp_path: Path, parts: list[tuple[bytes, bytes]], rank: int = 0, sidecar: bool = True) -> Path:
    path = tmp_path / f"main_hidden-rank{rank}.bin"
    path.write_bytes(header(rank) + b"".join(p[0] for p in parts))
    if sidecar:
        (tmp_path / f"main_hidden-rank{rank}.tokens.bin").write_bytes(b"".join(p[1] for p in parts))
    return path


# ---- tests --------------------------------------------------------------------------------------

def test_layout_constants_match_the_writer():
    assert mt.HEADER.size == 64 and mt.PREFIX_BYTES == 48 and mt.RECORD_BYTES == 30768 and mt.PAYLOAD_BYTES == 30720
    assert mt.TOKEN_RECORD.size == 32 and mt.MAGIC == b"MIRMHT01"


def test_header_checks(tmp_path):
    bad = tmp_path / "bad.bin"
    bad.write_bytes(header(magic=b"XXXXXXXX"))
    with pytest.raises(mt.TraceError, match="magic"):
        mt.read_trace(bad)
    bad.write_bytes(header(schema=2))
    with pytest.raises(mt.TraceError, match="schema"):
        mt.read_trace(bad)
    bad.write_bytes(header() + b"\0" * 10)
    with pytest.raises(mt.TraceError, match="multiple"):
        mt.read_trace(bad)


def test_sequences_split_warm_up_and_requests(tmp_path):
    code = request(slot=1, prompt=201, steps=9, run_ahead=True)
    prose = request(slot=2, prompt=40, steps=5)
    path = write_trace(tmp_path, [warm_up(), code, prose])
    trace = mt.read_trace(path)
    sequences = mt.split_sequences(trace.records)
    assert [(s.slot, s.index, s.first_position, s.last_position) for s in sequences] == [
        (0, 0, 0, 3), (1, 0, 200 - 128, 210), (2, 0, 0, 44)]
    code_seq = sequences[1]
    desc = code_seq.describe()
    assert desc["prefill"] == 201 and desc["window_complete"] and desc["prefill_runs"] == [(0, 200)]
    assert desc["kinds"] == {"step": 11, "prefill_tail": 128, "span": 0}
    # The 40-token prompt exports its whole body (39 rows < 128).
    assert sequences[2].describe()["kinds"]["prefill_tail"] == 39
    # Token runs pair with the prefill runs in order.
    assert [(r.slot, r.run_begin, len(r.tokens)) for r in trace.token_runs] == [(0, 0, 2), (1, 0, 200), (2, 0, 39)]
    assert set(trace.run_tokens) == {0, 4, 4 + 128 + 11}


def test_second_request_on_the_same_slot_starts_a_new_sequence(tmp_path):
    first = request(slot=0, prompt=20, steps=3)
    second = request(slot=0, prompt=300, steps=2)  # tail rows 171..298: above the first sequence's end
    path = write_trace(tmp_path, [first, second])
    sequences = mt.split_sequences(mt.read_trace(path).records)
    assert [(s.index, s.first_position, s.last_position) for s in sequences] == [(0, 0, 22), (1, 171, 301)]
    # A reused prefix (truncate to 10, replay from 10) is a sequence that starts above 0.
    replay = record(0, 10, 7, -1, 10, mt.KIND_PREFILL_TAIL) + record(0, 11, 8, 9, 11, mt.KIND_STEP)
    path = write_trace(tmp_path, [first, (replay, token_records(0, 10, [7]))])
    sequences = mt.split_sequences(mt.read_trace(path).records)
    assert [(s.index, s.first_position) for s in sequences] == [(0, 0), (1, 10)]


def test_next_request_extending_the_conversation_starts_a_new_sequence(tmp_path):
    # Request 2 extends request 1's conversation: the engine keeps the whole prefix (0..22) and
    # prefills only the new tokens from 23 (a run beginning exactly at the first sequence's end).
    first = request(slot=0, prompt=20, steps=3)
    new = b"".join(record(0, q, prompt_token(q), -1, 23, mt.KIND_PREFILL_TAIL, salt=3) for q in range(23, 30))
    new += record(0, 30, prompt_token(30), generated(0), 30, mt.KIND_STEP, salt=3)
    new += record(0, 31, generated(0), generated(1), 31, mt.KIND_STEP, salt=3)
    trace = mt.read_trace(write_trace(tmp_path, [first, (new, token_records(0, 23, [prompt_token(q) for q in range(23, 30)]))]))
    sequences = mt.split_sequences(trace.records)
    assert [(s.index, s.first_position, s.last_position) for s in sequences] == [(0, 0, 22), (1, 23, 31)]
    assert sequences[1].describe()["prefill"] == 31
    converted = mt.convert(trace, sequences[1], earlier=sequences)
    assert converted.meta["stitched_from"] == {"slot": 0, "sequence": 0} and converted.rows[10] == row_bytes(10)
    # Chunked prefill inside one request (no token produced yet) stays one sequence.
    chunked = b"".join(record(1, q, prompt_token(q), -1, 0, mt.KIND_PREFILL_TAIL) for q in range(0, 10))
    chunked += b"".join(record(1, q, prompt_token(q), -1, 10, mt.KIND_PREFILL_TAIL) for q in range(10, 15))
    chunked += record(1, 15, prompt_token(15), generated(0), 15, mt.KIND_STEP)
    (tmp_path / "chunked").mkdir()
    trace = mt.read_trace(write_trace(tmp_path / "chunked", [(chunked, token_records(1, 0, [prompt_token(q) for q in range(10)]) +
                                                                  token_records(1, 10, [prompt_token(q) for q in range(10, 15)]))]))
    assert [s.describe()["prefill_runs"] for s in mt.split_sequences(trace.records)] == [[(0, 10), (10, 15)]]
    # A prefill run that begins above the end after a produced token is still a gap.
    gap = record(0, 25, prompt_token(25), -1, 25, mt.KIND_PREFILL_TAIL)
    (tmp_path / "gap").mkdir()
    with pytest.raises(mt.TraceError, match="skips positions 23"):
        mt.split_sequences(mt.read_trace(write_trace(tmp_path / "gap", [first, (gap, token_records(0, 25, [prompt_token(25)]))])).records)


def test_chunked_prefill_rows_below_the_window_are_not_required(tmp_path):
    # Two prefill runs (0..299, 300..499): each exports its last 128 rows (172..299, 372..499), so
    # 300..371 are absent; the window (prompt 501: rows 373..500) is complete.
    recs = b"".join(record(0, q, prompt_token(q), -1, 0, mt.KIND_PREFILL_TAIL) for q in range(172, 300))
    recs += b"".join(record(0, q, prompt_token(q), -1, 300, mt.KIND_PREFILL_TAIL) for q in range(372, 500))
    recs += record(0, 500, prompt_token(500), generated(0), 500, mt.KIND_STEP)
    recs += record(0, 501, generated(0), generated(1), 501, mt.KIND_STEP)
    toks = token_records(0, 0, [prompt_token(q) for q in range(300)]) + token_records(0, 300, [prompt_token(q) for q in range(300, 500)])
    trace = mt.read_trace(write_trace(tmp_path, [(recs, toks)]))
    sequences = mt.split_sequences(trace.records)
    assert [s.describe()["prefill_runs"] for s in sequences] == [[(0, 300), (300, 500)]]
    converted = mt.convert(trace, sequences[0])
    assert converted.prefill == 501 and converted.first_hidden_row == 372
    assert converted.rows[371] is None and converted.rows[372] == row_bytes(372)
    assert converted.tokens[:501] == [prompt_token(q) for q in range(501)]


def test_missing_rows_are_an_error(tmp_path):
    recs = record(0, 0, 1, -1, 0, mt.KIND_PREFILL_TAIL) + record(0, 1, 2, 3, 1, mt.KIND_STEP)
    recs += record(0, 3, 4, 5, 3, mt.KIND_STEP)  # position 2 never written
    path = write_trace(tmp_path, [(recs, b"")])
    with pytest.raises(mt.TraceError, match="skips positions 2"):
        mt.split_sequences(mt.read_trace(path).records)
    # A prefill run beginning above the sequence end is the same fault.
    recs = record(0, 0, 1, 3, 0, mt.KIND_STEP) + record(0, 5, 4, -1, 4, mt.KIND_PREFILL_TAIL)
    path = write_trace(tmp_path, [(recs, b"")])
    with pytest.raises(mt.TraceError, match="skips positions 1"):
        mt.split_sequences(mt.read_trace(path).records)


def test_token_sidecar_must_match_the_runs(tmp_path):
    recs, tokens = request(slot=0, prompt=10, steps=1)
    path = write_trace(tmp_path, [(recs, tokens[:-32])])  # one token short
    with pytest.raises(mt.TraceError, match="does not match"):
        mt.read_trace(path)
    path = write_trace(tmp_path, [(recs, tokens + token_records(0, 0, [1, 2]))])
    with pytest.raises(mt.TraceError, match="token runs for"):
        mt.read_trace(path)
    # Without the sidecar the trace still reads; prompt tokens below the tail are then unknown.
    (tmp_path / "bare").mkdir()
    path = write_trace(tmp_path / "bare", [request(slot=0, prompt=201, steps=1)], sidecar=False)
    trace = mt.read_trace(path)
    assert trace.run_tokens == {}
    converted = mt.convert(trace, mt.split_sequences(trace.records)[0])
    assert converted.tokens_known_from == 72 and converted.tokens[:72] == [0] * 72
    assert converted.tokens[72] == prompt_token(72)


def test_convert_greedy_request(tmp_path):
    path = write_trace(tmp_path, [warm_up(), request(slot=1, prompt=201, steps=9, run_ahead=True)])
    trace = mt.read_trace(path)
    sequence = mt.select_sequence(mt.split_sequences(trace.records), slot=1, index=0)
    converted = mt.convert(trace, sequence)
    n = 201 + 10  # 201 prompt positions, 9 decode steps, 1 run-ahead row
    assert converted.prefill == 201 and len(converted.tokens) == n + 1 and len(converted.rows) == n
    assert converted.first_hidden_row == 72 and converted.tokens_known_from == 0
    assert converted.tokens[:201] == [prompt_token(q) for q in range(201)]
    assert converted.tokens[201:] == [generated(i) for i in range(11)]
    assert converted.rows[:72] == [None] * 72
    assert converted.rows[72] == row_bytes(72) and converted.rows[200] == row_bytes(200) and converted.rows[210] == row_bytes(210)
    assert converted.meta["greedy_consistent"] and converted.meta["zero_rows"] == 72
    # --positions drops the run-ahead row; tokens[N] is then that row's fed token.
    cut = mt.convert(trace, sequence, positions=210)
    assert len(cut.rows) == 210 and cut.tokens[-1] == generated(9) == converted.tokens[210]
    with pytest.raises(mt.TraceError, match="--positions"):
        mt.convert(trace, sequence, positions=200)
    # The last token may be given explicitly but must agree for a greedy trace.
    assert mt.convert(trace, sequence, last_token=generated(10)).tokens[-1] == generated(10)
    with pytest.raises(mt.TraceError, match="--last-token"):
        mt.convert(trace, sequence, last_token=1)
    # Selection: the default is the last sequence; --sequence needs --slot with several slots.
    assert mt.select_sequence(mt.split_sequences(trace.records), None, None).slot == 1
    with pytest.raises(mt.TraceError, match="--slot"):
        mt.select_sequence(mt.split_sequences(trace.records), None, 0)
    with pytest.raises(mt.TraceError, match="no sequence 3"):
        mt.select_sequence(mt.split_sequences(trace.records), 1, 3)


def test_sampled_requests_need_allow_sampled(tmp_path):
    # The warm-up's sampled step feeds the greedy token and draws another: still consistent, since
    # nothing is fed after it (tokens[N] is the greedy token of the last step).
    path = write_trace(tmp_path, [warm_up()])
    trace = mt.read_trace(path)
    sequence = mt.split_sequences(trace.records)[0]
    converted = mt.convert(trace, sequence)
    assert converted.prefill == 3 and converted.tokens == [0, 671, 4787, 42, 77] and converted.meta["greedy_consistent"]
    # A sampled request: the token fed at 4 is not the greedy token position 3 produced.
    recs = record(0, 0, 1, -1, 0, mt.KIND_PREFILL_TAIL) + record(0, 1, 2, -1, 0, mt.KIND_PREFILL_TAIL)
    recs += record(0, 2, 3, 10, 2, mt.KIND_STEP) + record(0, 3, 10, 11, 3, mt.KIND_STEP)
    recs += record(0, 4, 99, 12, 4, mt.KIND_STEP)
    trace = mt.read_trace(write_trace(tmp_path, [(recs, token_records(0, 0, [1, 2]))]))
    sequence = mt.split_sequences(trace.records)[0]
    with pytest.raises(mt.TraceError, match="sampled"):
        mt.convert(trace, sequence)
    converted = mt.convert(trace, sequence, allow_sampled=True)
    assert converted.tokens == [1, 2, 3, 10, 99, 12] and not converted.meta["greedy_consistent"]
    # --last-token replaces the greedy final token for a sampled request.
    assert mt.convert(trace, sequence, allow_sampled=True, last_token=5).tokens[-1] == 5


def test_span_rows_are_ordinary_positions(tmp_path):
    path = write_trace(tmp_path, [request(slot=3, prompt=150, steps=8, span_from=153)])
    trace = mt.read_trace(path)
    sequence = mt.split_sequences(trace.records)[0]
    assert sequence.describe()["kinds"] == {"step": 4, "prefill_tail": 128, "span": 5}
    converted = mt.convert(trace, sequence)
    assert converted.prefill == 150 and len(converted.rows) == 158
    assert converted.tokens[150:] == [generated(i) for i in range(9)]
    assert converted.rows[157] == row_bytes(157)


def test_window_coverage_and_prefill_inference(tmp_path):
    # A tail that starts above L - 128 cannot seed the recorder's window.
    recs = b"".join(record(0, q, prompt_token(q), -1, 0, mt.KIND_PREFILL_TAIL) for q in range(150, 200))
    recs += record(0, 200, prompt_token(200), generated(0), 200, mt.KIND_STEP)
    path = write_trace(tmp_path, [(recs, b"")])
    trace = mt.read_trace(path)
    sequence = mt.split_sequences(trace.records)[0]
    with pytest.raises(mt.TraceError, match="window needs rows from 73"):
        mt.convert(trace, sequence)
    # A short prompt (L <= 128) needs every row from 0.
    recs, tokens = request(slot=0, prompt=50, steps=2)
    trace = mt.read_trace(write_trace(tmp_path, [(recs, tokens)]))
    sequence = mt.split_sequences(trace.records)[0]
    converted = mt.convert(trace, sequence)
    assert converted.first_hidden_row == 0 and converted.prefill == 50 and len(converted.rows) == 52
    # No produced token at all: L cannot be inferred; an explicit --prefill works.
    recs = b"".join(record(0, q, prompt_token(q), -1, 0, mt.KIND_PREFILL_TAIL) for q in range(5))
    trace = mt.read_trace(write_trace(tmp_path, [(recs, b"")]))
    sequence = mt.split_sequences(trace.records)[0]
    with pytest.raises(mt.TraceError, match="--prefill"):
        mt.convert(trace, sequence)
    with pytest.raises(mt.TraceError, match="--last-token"):
        mt.convert(trace, sequence, prefill=5)
    converted = mt.convert(trace, sequence, prefill=5, last_token=9)
    assert converted.tokens == [prompt_token(q) for q in range(5)] + [9]
    # A token produced inside the prompt contradicts the inferred L.
    recs = record(0, 0, 1, 5, 0, mt.KIND_STEP) + record(0, 1, 5, -1, 1, mt.KIND_STEP) + record(0, 2, 6, 7, 2, mt.KIND_STEP)
    trace = mt.read_trace(write_trace(tmp_path, [(recs, b"")]))
    with pytest.raises(mt.TraceError, match="produced no token"):
        mt.convert(trace, mt.split_sequences(trace.records)[0])


def test_reused_prefix_is_stitched_from_the_preceding_sequence(tmp_path):
    # Request 1: a 30-token prompt (all 29 body rows exported). Request 2 on the same slot shares
    # its first 20 tokens: the engine rolls back to 20 and replays 20.. (a run at 20 of 15 tokens,
    # then the last prompt token's step at 35 and two decode steps).
    first = request(slot=0, prompt=30, steps=2)
    replay = b"".join(record(0, q, prompt_token(q), -1, 20, mt.KIND_PREFILL_TAIL, salt=9) for q in range(20, 35))
    replay += record(0, 35, prompt_token(35), generated(0), 35, mt.KIND_STEP, salt=9)
    replay += record(0, 36, generated(0), generated(1), 36, mt.KIND_STEP, salt=9)
    replay += record(0, 37, generated(1), generated(2), 37, mt.KIND_STEP, salt=9)
    second = (replay, token_records(0, 20, [prompt_token(q) for q in range(20, 35)]))
    trace = mt.read_trace(write_trace(tmp_path, [first, second]))
    sequences = mt.split_sequences(trace.records)
    assert [(s.index, s.first_position, s.last_position) for s in sequences] == [(0, 0, 31), (1, 20, 37)]
    with pytest.raises(mt.TraceError, match="reused prefix"):
        mt.convert(trace, sequences[1])
    converted = mt.convert(trace, sequences[1], earlier=sequences)
    assert converted.prefill == 36 and len(converted.rows) == 38 and converted.first_hidden_row == 0
    assert converted.meta["stitched_rows"] == [0, 20] and converted.meta["stitched_from"] == {"slot": 0, "sequence": 0}
    assert converted.rows[5] == row_bytes(5) and converted.rows[25] == row_bytes(25, 9)
    assert converted.tokens[:36] == [prompt_token(q) for q in range(36)]
    assert converted.tokens[36:] == [generated(0), generated(1), generated(2)]
    # A fork: the replay lands on another slot (2); the most recent earlier sequence holding the
    # rows is used (slot 0's request, not the warm-up, which stops at 3).
    forked = (b"".join(record(2, q, prompt_token(q), -1, 20, mt.KIND_PREFILL_TAIL, salt=5) for q in range(20, 35)) +
              record(2, 35, prompt_token(35), generated(0), 35, mt.KIND_STEP, salt=5),
              token_records(2, 20, [prompt_token(q) for q in range(20, 35)]))
    (tmp_path / "fork").mkdir()
    trace = mt.read_trace(write_trace(tmp_path / "fork", [warm_up(), first, forked]))
    sequences = mt.split_sequences(trace.records)
    assert [(s.slot, s.first_position) for s in sequences] == [(0, 0), (0, 0), (2, 20)]
    converted = mt.convert(trace, sequences[2], earlier=sequences)
    assert converted.meta["stitched_from"] == {"slot": 0, "sequence": 1} and converted.rows[10] == row_bytes(10)
    assert converted.tokens[:36] == [prompt_token(q) for q in range(36)]
    # No earlier sequence holds the rows: an error naming the gap.
    (tmp_path / "orphan").mkdir()
    trace = mt.read_trace(write_trace(tmp_path / "orphan", [warm_up(), forked]))
    sequences = mt.split_sequences(trace.records)
    with pytest.raises(mt.TraceError, match="no earlier sequence holds rows 0..19"):
        mt.convert(trace, sequences[1], earlier=sequences)
    # A long prompt needs nothing from before: earlier sequences are ignored.
    long_first = request(slot=0, prompt=300, steps=1)
    long_second = request(slot=0, prompt=400, steps=1)
    (tmp_path / "long").mkdir()
    trace = mt.read_trace(write_trace(tmp_path / "long", [long_first, long_second]))
    sequences = mt.split_sequences(trace.records)
    converted = mt.convert(trace, sequences[1], earlier=sequences)
    assert converted.meta["stitched_rows"] is None and converted.first_hidden_row == 399 - 128


def test_write_pt_feeds_the_recorder(tmp_path):
    torch = pytest.importorskip("torch")
    import dspark_reference as dr

    path = write_trace(tmp_path, [warm_up(), request(slot=1, prompt=201, steps=9)])
    output = tmp_path / "trace.pt"
    assert mt.main(["convert", str(path), "--slot", "1", "--output", str(output)]) == 0
    saved = torch.load(output, weights_only=True)
    tokens, main_hidden, prefill = saved["tokens"], saved["main_hidden"], int(saved["prefill"])
    assert tokens.dtype == torch.int64 and tuple(tokens.shape) == (211,)
    assert main_hidden.dtype == torch.bfloat16 and tuple(main_hidden.shape) == (210, 15360)
    assert prefill == 201 and saved["meta"]["slot"] == 1
    assert torch.equal(main_hidden[:72], torch.zeros(72, 15360, dtype=torch.bfloat16))
    expected = torch.frombuffer(bytearray(row_bytes(200)), dtype=torch.bfloat16)
    assert torch.equal(main_hidden[200], expected)

    class Stub:
        """What record() asks of a DSparkReference: the seeding, the per-anchor appends, the drafts."""
        def __init__(self):
            self.calls = []
            self.next = 0

        def reset(self):
            self.calls.append(("reset",))
            self.next = 0

        def append_main(self, rows, start):
            assert start == self.next
            self.calls.append(("append", start, int(rows.size(0))))
            self.next = start + rows.size(0)

        def draft(self, token):
            self.calls.append(("draft", self.next - 1, token))
            return token

    stub = Stub()
    steps = dr.record(stub, main_hidden, [int(t) for t in tokens.tolist()], prefill)
    assert steps == [generated(i) for i in range(10)]  # draft(tokens[q + 1]) for q = L-1 .. N-1
    assert stub.calls[:2] == [("reset",), ("append", 0, 201)]
    assert stub.calls[2] == ("draft", 200, generated(0))
    assert stub.calls[3:5] == [("append", 201, 1), ("draft", 201, generated(1))]
    assert stub.calls[-1] == ("draft", 209, generated(9))
    # list runs without touching torch and names both sequences.
    assert mt.main(["list", str(path)]) == 0


# ---- D4: the top-32 sidecar of sampled rows --------------------------------------------------------

def topk_header(rank: int = 0) -> bytes:
    return mt.TOPK_HEADER.pack(mt.TOPK_MAGIC, 1, mt.TOPK, mt.TOPK_RECORD.size, rank, *([0] * 10))


def topk_record(slot: int, position: int, index: int, first_id: int = 100) -> bytes:
    ids = list(range(first_id, first_id + mt.TOPK))
    logits = [10.0 - 0.25 * j for j in range(mt.TOPK)]
    return mt.TOPK_RECORD.pack(slot, position, index, 12.5, 0.7, 0.9, 20, 0, *ids, *logits)


def test_topk_sidecar_attaches_to_its_rows(tmp_path):
    recs, tokens = request(0, prompt=10, steps=4)
    path = write_trace(tmp_path, [(recs, tokens)])
    rows = {r.position: r for r in mt.read_trace(path).records}
    # Sampled rows at positions 10 and 12 (record indices from the trace's file order).
    mt.topk_sidecar(path).write_bytes(topk_header() + topk_record(0, 10, rows[10].index) +
                                      topk_record(0, 12, rows[12].index, 300))
    trace = mt.read_trace(path)
    assert set(trace.topk) == {rows[10].index, rows[12].index}
    converted = mt.convert(trace, mt.select_sequence(mt.split_sequences(trace.records), 0, None))
    assert [r.position for r in converted.topk] == [10, 12] and converted.meta["topk_rows"] == 2
    assert converted.topk[1].ids[0] == 300 and converted.topk[0].temperature == pytest.approx(0.7)
    # A record naming another row's index, a bad header and a truncated body fail closed.
    mt.topk_sidecar(path).write_bytes(topk_header() + topk_record(0, 11, rows[10].index))
    with pytest.raises(mt.TraceError, match="names no matching row"):
        mt.read_trace(path)
    mt.topk_sidecar(path).write_bytes(topk_header(rank=1) + topk_record(0, 10, rows[10].index))
    with pytest.raises(mt.TraceError, match="header differs"):
        mt.read_trace(path)
    mt.topk_sidecar(path).write_bytes(topk_header() + topk_record(0, 10, rows[10].index)[:-4])
    with pytest.raises(mt.TraceError, match="truncated"):
        mt.read_trace(path)


def test_topk_reaches_the_pt(tmp_path):
    torch = pytest.importorskip("torch")
    recs, tokens = request(0, prompt=10, steps=4)
    path = write_trace(tmp_path, [(recs, tokens)])
    rows = {r.position: r for r in mt.read_trace(path).records}
    mt.topk_sidecar(path).write_bytes(topk_header() + topk_record(0, 11, rows[11].index))
    trace = mt.read_trace(path)
    converted = mt.convert(trace, mt.select_sequence(mt.split_sequences(trace.records), 0, None))
    out = tmp_path / "trace.pt"
    mt.write_pt(converted, out)
    value = torch.load(out)
    assert value["topk"]["positions"].tolist() == [11]
    assert tuple(value["topk"]["ids"].shape) == (1, 32) and value["topk"]["logits"][0, 0].item() == 10.0
    assert value["topk"]["logsumexp"].dtype == torch.float64
    assert value["topk"]["sampling"][0].tolist() == pytest.approx([0.7, 0.9, 20.0])
