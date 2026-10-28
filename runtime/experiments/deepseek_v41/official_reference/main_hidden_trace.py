"""M1: the serve's main_hidden trace -> the DSpark recorder's ``trace.pt`` (offline tooling).

The TP4 serve with ``MIRAGE_V41_MAIN_HIDDEN_TRACE=<dir>`` appends one fixed-size record per
committed session position to ``<dir>/main_hidden-rank<r>.bin`` (serve/main_hidden_trace.hpp;
``docs/plans/deepseek-v41-dspark-m1-trace.md``): a 64-byte header, then records of a 48-byte
prefix ``{slot, position, token (fed), produced (-1 none), run_begin: i64; kind, reserved: u32}``
and the BF16 [15360] ``main_hidden`` row of that position (kinds: 0 decode step, 1 prefill-run tail
row, 2 committed verify-span row). ``<dir>/main_hidden-rank<r>.tokens.bin`` holds every token a
prefill run fed (32-byte ``{slot, run_begin, position, token}``): a run exports hidden rows for its
last <= 128 positions only.

A slot's records are split into *sequences* (one per request from an empty slot, plus the warm-up):
a record continues the sequence when its position is the next one, or when it is the first
exported tail row of a prefill run that begins exactly where the sequence ends (the run's older
rows are not exported) and the sequence has not produced a token yet. A record at or below the
sequence's last position starts a new sequence (reset, rollback replay, the next request), and so
does a prefill run after the sequence produced a token, also one that begins exactly at its end (the
next request extends the conversation and the engine keeps the whole prefix: only the new tokens
are prefilled); a step or span row above the next position is an error (a row the sink missed).

``convert`` writes ``{"tokens": int64 [N+1], "main_hidden": bf16 [N, 15360], "prefill": L}`` for one
sequence: ``main_hidden[q]`` is the row of position q, ``tokens[q]`` the token fed there, and
``tokens[N]`` the token the last step produced (the greedy token of the last record, or
``--last-token``). ``L`` (the prompt length) is one more than the position of the first record that
produced a token: the prompt's body is fed as prefill tail rows / unwanted steps (produced -1) and
its last token as the first wanted step. Rows below the first exported one are zeros: the recorder
seeds its drafter from ``main_hidden[:L]`` through ``append_main``, which keeps only the last
``window`` = 128 rows (``window_indices`` never looks further back), so the trace must hold rows
``L - min(L, 128) .. L - 1`` (the prefill tail gives L-129 .. L-2, the last prompt token's step
L-1). Tokens below the first exported row come from the tokens sidecar when present, else 0 (the
recorder reads ``tokens[q]`` for q >= L only).

    python3 main_hidden_trace.py list <main_hidden-rank0.bin>
    python3 main_hidden_trace.py convert <main_hidden-rank0.bin> --slot S --sequence K \
        --output trace.pt [--positions N] [--last-token T] [--prefill L] [--allow-sampled]

``list`` needs no torch; ``convert`` imports it for the .pt.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

MAGIC = b"MIRMHT01"
SCHEMA = 1
HEADER_BYTES = 64
HEADER = struct.Struct("<8sIIIIIII7I")  # magic, schema, header_bytes, hidden, dtype, prefix_bytes, record_bytes, rank, reserved
HIDDEN = 3 * 5120
DTYPE_BF16 = 1
PREFIX = struct.Struct("<qqqqqII")  # slot, position, token, produced, run_begin, kind, reserved
PREFIX_BYTES = PREFIX.size  # 48
PAYLOAD_BYTES = HIDDEN * 2  # 30720
RECORD_BYTES = PREFIX_BYTES + PAYLOAD_BYTES  # 30768
TOKEN_RECORD = struct.Struct("<qqqq")  # slot, run_begin, position, token
KIND_STEP, KIND_PREFILL_TAIL, KIND_SPAN = 0, 1, 2
KIND_NAMES = {KIND_STEP: "step", KIND_PREFILL_TAIL: "prefill_tail", KIND_SPAN: "span"}
WINDOW = 128  # the official window_size (config.json); append_main keeps min(n, window) rows

assert HEADER.size == HEADER_BYTES and PREFIX_BYTES == 48 and RECORD_BYTES == 30768

# D4 fine-tune: the top-32 sidecar of sampled rows (MIRAGE_V41_MAIN_HIDDEN_TRACE_TOPK=1;
# main_hidden_trace.hpp MainHiddenTraceTopk): 64-byte header, then 304-byte records.
TOPK_MAGIC = b"MIRMHK01"
TOPK = 32
TOPK_HEADER = struct.Struct("<8s14I")      # magic, schema, k, record_bytes, rank, reserved x 10
TOPK_RECORD = struct.Struct("<qqqdffII32i32f")  # slot, position, record, logsumexp, temperature, top_p, top_k, reserved, ids, logits
assert TOPK_HEADER.size == 64 and TOPK_RECORD.size == 304


class TraceError(ValueError):
    pass


def require(value: bool, reason: str) -> None:
    if not value:
        raise TraceError(reason)


# ---- reading --------------------------------------------------------------------------------

@dataclass(frozen=True)
class Record:
    index: int  # file order
    slot: int
    position: int
    token: int
    produced: int
    run_begin: int
    kind: int
    offset: int  # byte offset of the BF16 row in the file

    @property
    def kind_name(self) -> str:
        return KIND_NAMES.get(self.kind, f"kind{self.kind}")


@dataclass
class TokenRun:
    slot: int
    run_begin: int
    tokens: list[int] = field(default_factory=list)  # positions run_begin ..

    @property
    def end(self) -> int:
        return self.run_begin + len(self.tokens)


@dataclass
class Trace:
    path: Path
    rank: int
    data: bytes
    records: list[Record]
    token_runs: list[TokenRun]
    # The token run of each prefill run, keyed by the file index of the run's first tail record
    # (empty without the sidecar).
    run_tokens: dict[int, TokenRun]
    # D4: the sampled rows' top-k records, keyed by the file index of their row's record
    # (empty without the top-k sidecar).
    topk: dict[int, "TopkRecord"] = field(default_factory=dict)

    def row(self, record: Record) -> bytes:
        return self.data[record.offset:record.offset + PAYLOAD_BYTES]


def prefill_runs(records: list[Record]) -> list[tuple[Record, Record]]:
    """(first tail record, last tail record) of every prefill run, in file order: consecutive
    prefill_tail records of one slot and run_begin at consecutive positions."""
    runs: list[tuple[Record, Record]] = []
    for record in records:
        if record.kind != KIND_PREFILL_TAIL:
            continue
        if runs:
            first, last = runs[-1]
            if (last.index == record.index - 1 and last.slot == record.slot and
                    last.run_begin == record.run_begin and last.position + 1 == record.position):
                runs[-1] = (first, record)
                continue
        runs.append((record, record))
    return runs


def pair_token_runs(records: list[Record], token_runs: list[TokenRun], path: Path) -> dict[int, TokenRun]:
    """The sink writes a run's tokens right before its tail records, so the k-th prefill run of the
    records pairs with the k-th token run; every pair must agree on slot, begin and end."""
    if not token_runs:
        return {}
    runs = prefill_runs(records)
    require(len(runs) == len(token_runs),
            f"{path}: {len(token_runs)} token runs for {len(runs)} prefill runs (files from different serves?)")
    paired: dict[int, TokenRun] = {}
    for (first, last), tokens in zip(runs, token_runs):
        require(tokens.slot == first.slot and tokens.run_begin == first.run_begin and tokens.end == last.position + 1,
                f"{path}: token run at {tokens.run_begin} (slot {tokens.slot}, {len(tokens.tokens)} tokens) does not "
                f"match the prefill run {first.run_begin}..{last.position + 1} of slot {first.slot}")
        for offset, token in enumerate(tokens.tokens):
            at = first.run_begin + offset
            if first.position <= at <= last.position:
                exported = records[first.index + (at - first.position)]
                require(exported.token == token, f"{path}: token {token} at {at} differs from the exported row's {exported.token}")
        paired[first.index] = tokens
    return paired


def read_header(data: bytes, path: Path) -> int:
    require(len(data) >= HEADER_BYTES, f"{path}: shorter than the header")
    magic, schema, header_bytes, hidden, dtype, prefix_bytes, record_bytes, rank, *reserved = HEADER.unpack_from(data, 0)
    require(magic == MAGIC, f"{path}: not a main_hidden trace (magic {magic!r})")
    require(schema == SCHEMA, f"{path}: schema {schema} differs from {SCHEMA}")
    require(header_bytes == HEADER_BYTES and hidden == HIDDEN and dtype == DTYPE_BF16 and
            prefix_bytes == PREFIX_BYTES and record_bytes == RECORD_BYTES and not any(reserved),
            f"{path}: header fields differ")
    return rank


def read_records(data: bytes, path: Path) -> list[Record]:
    body = len(data) - HEADER_BYTES
    require(body % RECORD_BYTES == 0, f"{path}: {body} record bytes are not a multiple of {RECORD_BYTES} "
                                       "(truncated trace: copy it after the last request finished)")
    records = []
    for index in range(body // RECORD_BYTES):
        at = HEADER_BYTES + index * RECORD_BYTES
        slot, position, token, produced, run_begin, kind, reserved = PREFIX.unpack_from(data, at)
        require(reserved == 0 and kind in KIND_NAMES and slot >= 0 and 0 <= run_begin <= position and
                token >= 0 and produced >= -1, f"{path}: record {index} prefix differs")
        records.append(Record(index, slot, position, token, produced, run_begin, kind, at + PREFIX_BYTES))
    return records


def read_token_runs(path: Path) -> list[TokenRun]:
    """The sidecar's token runs: consecutive records of one (slot, run_begin) with increasing positions."""
    if not path.exists():
        return []
    data = path.read_bytes()
    require(len(data) % TOKEN_RECORD.size == 0, f"{path}: not a multiple of {TOKEN_RECORD.size} bytes")
    runs: list[TokenRun] = []
    for index in range(len(data) // TOKEN_RECORD.size):
        slot, run_begin, position, token = TOKEN_RECORD.unpack_from(data, index * TOKEN_RECORD.size)
        require(slot >= 0 and 0 <= run_begin <= position and token >= 0, f"{path}: token record {index} differs")
        if runs and runs[-1].slot == slot and runs[-1].run_begin == run_begin and runs[-1].end == position:
            runs[-1].tokens.append(token)
        else:
            require(position == run_begin, f"{path}: token record {index} does not start its run")
            runs.append(TokenRun(slot, run_begin, [token]))
    return runs


@dataclass(frozen=True)
class TopkRecord:
    slot: int
    position: int
    record: int
    logsumexp: float
    temperature: float
    top_p: float
    top_k: int
    ids: tuple[int, ...]
    logits: tuple[float, ...]


def topk_sidecar(path: Path) -> Path:
    require(path.suffix == ".bin", f"{path}: expected a .bin trace")
    return path.with_name(path.name[:-len(".bin")] + ".topk.bin")


def read_topk(path: Path, records: list[Record], rank: int) -> dict[int, TopkRecord]:
    """The top-k sidecar keyed by row record index; each record must name a row of the same slot
    and position (the writer stamps the row it follows)."""
    if not path.exists():
        return {}
    data = path.read_bytes()
    require(len(data) >= TOPK_HEADER.size, f"{path}: no header")
    magic, schema, k, record_bytes, header_rank, *reserved = TOPK_HEADER.unpack_from(data, 0)
    require(magic == TOPK_MAGIC and schema == 1 and k == TOPK and record_bytes == TOPK_RECORD.size and
            header_rank == rank and not any(reserved), f"{path}: top-k header differs")
    body = len(data) - TOPK_HEADER.size
    require(body % TOPK_RECORD.size == 0, f"{path}: truncated top-k records")
    out: dict[int, TopkRecord] = {}
    for index in range(body // TOPK_RECORD.size):
        fields = TOPK_RECORD.unpack_from(data, TOPK_HEADER.size + index * TOPK_RECORD.size)
        slot, position, record, lse, temperature, top_p, top_k, reserved_word = fields[:8]
        ids, logits = tuple(fields[8:8 + TOPK]), tuple(fields[8 + TOPK:])
        require(0 <= record < len(records) and records[record].slot == slot and records[record].position == position,
                f"{path}: top-k record {index} names no matching row")
        require(reserved_word == 0 and temperature > 0 and 0 < top_p <= 1 and record not in out and
                all(a >= b for a, b in zip(logits, logits[1:])) and len(set(ids)) == TOPK,
                f"{path}: top-k record {index} differs")
        out[record] = TopkRecord(slot, position, record, lse, temperature, top_p, top_k, ids, logits)
    return out


def tokens_sidecar(path: Path) -> Path:
    require(path.suffix == ".bin", f"{path}: expected a .bin trace")
    return path.with_name(path.name[:-len(".bin")] + ".tokens.bin")


def read_trace(path: Path) -> Trace:
    data = path.read_bytes()
    rank = read_header(data, path)
    records = read_records(data, path)
    token_runs = read_token_runs(tokens_sidecar(path))
    return Trace(path, rank, data, records, token_runs, pair_token_runs(records, token_runs, path),
                 read_topk(topk_sidecar(path), records, rank))


# ---- sequences --------------------------------------------------------------------------------

@dataclass
class Sequence:
    slot: int
    index: int  # per slot, file order
    records: list[Record]

    @property
    def first_position(self) -> int:
        return self.records[0].position

    @property
    def last_position(self) -> int:
        return self.records[-1].position

    @property
    def prefill_runs(self) -> list[tuple[int, int]]:
        """(run_begin, end) of every prefill run whose tail rows are here, in order."""
        runs: list[tuple[int, int]] = []
        for record in self.records:
            if record.kind != KIND_PREFILL_TAIL:
                continue
            if runs and runs[-1][0] == record.run_begin:
                runs[-1] = (record.run_begin, record.position + 1)
            else:
                runs.append((record.run_begin, record.position + 1))
        return runs

    def inferred_prefill(self) -> int | None:
        for record in self.records:
            if record.produced >= 0:
                return record.position + 1
        return None

    def describe(self) -> dict:
        kinds = {name: 0 for name in KIND_NAMES.values()}
        for record in self.records:
            kinds[record.kind_name] += 1
        prefill = self.inferred_prefill()
        return {
            "slot": self.slot, "sequence": self.index, "records": len(self.records),
            "first_position": self.first_position, "last_position": self.last_position,
            "positions": self.last_position + 1, "kinds": kinds, "prefill_runs": self.prefill_runs,
            "prefill": prefill,
            "window_complete": prefill is not None and self.first_position <= prefill - min(prefill, WINDOW),
        }


def split_sequences(records: list[Record]) -> list[Sequence]:
    """Per slot, in file order (see the module docstring for the rule)."""
    by_slot: dict[int, list[Sequence]] = {}
    current_produced: dict[int, bool] = {}  # per slot: the current sequence has produced a token
    for record in records:
        sequences = by_slot.setdefault(record.slot, [])
        if sequences:
            current = sequences[-1]
            expected = current.last_position + 1
            # A prefill run after the sequence produced a token is the next request, also when it
            # begins exactly at the sequence's end (a prompt extending the previous conversation:
            # the engine keeps that prefix and prefills only the new tokens). Within one request
            # every prefill run precedes the first produced token.
            next_request = record.kind == KIND_PREFILL_TAIL and current_produced.get(record.slot, False)
            if not next_request and (record.position == expected or (
                    record.kind == KIND_PREFILL_TAIL and record.run_begin == expected and record.position >= expected)):
                current.records.append(record)
                current_produced[record.slot] = current_produced.get(record.slot, False) or record.produced >= 0
                continue
            if record.kind == KIND_PREFILL_TAIL:
                starts_below = record.run_begin < expected
            else:
                starts_below = record.position < expected
            require(starts_below or (next_request and record.run_begin == expected),
                    f"record {record.index} (slot {record.slot}, {record.kind_name} at "
                    f"{record.position}, run_begin {record.run_begin}) skips positions "
                    f"{expected}..: rows the sink did not write")
        sequences.append(Sequence(record.slot, len(sequences), [record]))
        current_produced[record.slot] = record.produced >= 0
    result = [sequence for sequences in by_slot.values() for sequence in sequences]
    result.sort(key=lambda s: s.records[0].index)
    return result


def select_sequence(sequences: list[Sequence], slot: int | None, index: int | None) -> Sequence:
    candidates = [s for s in sequences if slot is None or s.slot == slot]
    require(bool(candidates), "no sequence" + (f" on slot {slot}" if slot is not None else "") + " in the trace")
    if index is None:
        return candidates[-1]
    slots = {s.slot for s in candidates}
    require(slot is not None or len(slots) == 1, "--sequence needs --slot when the trace holds several slots")
    for sequence in candidates:
        if sequence.index == index:
            return sequence
    raise TraceError(f"slot {slot if slot is not None else slots.pop()} has no sequence {index} (it has {len(candidates)})")


# ---- conversion -------------------------------------------------------------------------------

@dataclass
class Converted:
    tokens: list[int]            # N + 1
    rows: list[bytes | None]     # N rows of PAYLOAD_BYTES, None = unknown (zeros)
    prefill: int                 # L
    first_hidden_row: int        # rows below are zeros
    tokens_known_from: int       # tokens below are 0 (unknown)
    meta: dict
    # D4: the sampled decode rows' top-k (row positions q: the distribution of tokens[q + 1]).
    topk: list[TopkRecord] = field(default_factory=list)


def prompt_tokens(trace: Trace, sequence: Sequence) -> dict[int, int]:
    """Position -> token for the sequence's prefill runs, from the paired sidecar runs."""
    known: dict[int, int] = {}
    for record in sequence.records:
        run = trace.run_tokens.get(record.index)
        if run is not None:
            for offset, token in enumerate(run.tokens):
                known[run.run_begin + offset] = token
    return known


def convert(trace: Trace, sequence: Sequence, positions: int | None = None, last_token: int | None = None,
            prefill: int | None = None, allow_sampled: bool = False,
            earlier: list[Sequence] | None = None) -> Converted:
    """`earlier` (the trace's sequences, any slot): when this sequence starts above the recorder's
    window because the engine reused a prefix (rollback to a checkpoint T and replay from T, or a
    fork from another slot's checkpoint), rows and tokens below the start are stitched from the
    most recent sequence written before this one that holds every missing row: the engine only
    replays above a checkpoint whose prefix tokens match, so that request's rows at those positions
    are the same rows. Reported in meta["stitched_rows"] / meta["stitched_from"]."""
    records = sequence.records
    by_position = {record.position: record for record in records}
    require(len(by_position) == len(records), "duplicate positions inside one sequence")
    first = sequence.first_position
    available = sequence.last_position + 1
    inferred = sequence.inferred_prefill()
    if prefill is None:
        require(inferred is not None, "no record produced a token: the sequence has no decode step (pass --prefill)")
        prefill = inferred
    require(1 <= prefill <= available, f"prefill {prefill} outside 1..{available}")
    n = available if positions is None else positions
    require(prefill <= n <= available, f"--positions {n} outside prefill {prefill}..{available}")
    # The recorder's window: rows L - min(L, 128) .. L - 1 must be real.
    window_from = prefill - min(prefill, WINDOW)
    stitched: list[int] = []
    stitched_from: tuple[int, int] | None = None
    stitched_tokens: dict[int, int] = {}
    if first > window_from and earlier:
        start = sequence.records[0].index
        candidates = sorted((s for s in earlier if s.records[0].index < start), key=lambda s: -s.records[0].index)
        for candidate in candidates:  # the most recent one holding every missing row
            rows = {record.position: record for record in candidate.records}
            if all(q in rows for q in range(window_from, first)):
                for q in range(window_from, first):
                    by_position[q] = rows[q]
                    stitched.append(q)
                candidate_tokens = prompt_tokens(trace, candidate)
                for q in range(0, window_from):
                    if q in rows:
                        stitched_tokens[q] = rows[q].token
                    elif q in candidate_tokens:
                        stitched_tokens[q] = candidate_tokens[q]
                stitched_from = (candidate.slot, candidate.index)
                first = window_from
                break
        require(stitched_from is not None,
                f"the sequence starts at {first} (a reused prefix) and no earlier sequence holds rows "
                f"{window_from}..{first - 1}: the prefix's rows were never exported")
    require(first <= window_from,
            f"the trace's first row is position {first} but the recorder's window needs rows from "
            f"{window_from} (prefill {prefill}): the prefill tail is incomplete (a reused prefix needs the "
            f"earlier sequences, see --no-stitch)")
    # A chunked prefill exports the last <= 128 rows of every run, so rows between runs are absent:
    # start at the lowest row from which the rows are contiguous (never above the window's first).
    for q in range(window_from - 1, first - 1, -1):
        if q not in by_position:
            first = q + 1
            break
    for q in range(first, n):
        require(q in by_position, f"position {q} missing from the sequence")
    # Prompt rows produce nothing; every row from the last prompt token on produces a token (the
    # last row may lack one when --last-token supplies it). Stitched rows are exempt: they may be the
    # earlier request's decode rows (this prompt extends that conversation), fed the same tokens.
    stitched_set = set(stitched)
    for q in range(first, n):
        record = by_position[q]
        if q < prefill - 1:
            require(record.produced < 0 or q in stitched_set,
                    f"position {q} produced a token before the inferred prompt end {prefill}")
        elif q == n - 1:
            require(record.produced >= 0 or last_token is not None, "the last step produced no token: pass --last-token")
        else:
            require(record.produced >= 0, f"position {q} produced no token (unwanted step inside the generation)")
    # tokens[q] = the token fed at q; tokens[N] = what the last step produced.
    known = {**stitched_tokens, **prompt_tokens(trace, sequence)}
    tokens = []
    tokens_known_from = 0
    for q in range(n):
        if q in by_position:
            tokens.append(by_position[q].token)
        elif q in known:
            tokens.append(known[q])
        else:
            tokens.append(0)
            tokens_known_from = q + 1
    mismatches = [q for q in range(prefill - 1, n - 1) if by_position[q].produced != by_position[q + 1].token]
    if mismatches and not allow_sampled:
        q = mismatches[0]
        raise TraceError(f"position {q} produced {by_position[q].produced} but {by_position[q + 1].token} was fed "
                         f"at {q + 1}: a sampled request (pass --allow-sampled) or a broken trace")
    final = by_position[n - 1].produced
    if last_token is not None:
        require(allow_sampled or final < 0 or final == last_token,
                f"--last-token {last_token} differs from the greedy token {final} the last step produced")
        final = last_token
    require(final >= 0, "the last step produced no token: pass --last-token")
    tokens.append(final)
    rows: list[bytes | None] = [None] * first + [trace.row(by_position[q]) for q in range(first, n)]
    meta = {
        "source": str(trace.path), "rank": trace.rank, "slot": sequence.slot, "sequence": sequence.index,
        "positions": n, "prefill": prefill, "first_hidden_row": first, "tokens_known_from": tokens_known_from,
        "zero_rows": first, "prefill_runs": sequence.prefill_runs, "kinds": sequence.describe()["kinds"],
        "truncated_from": available, "greedy_consistent": not mismatches, "schema": SCHEMA,
        "stitched_rows": [stitched[0], stitched[-1] + 1] if stitched else None,
        "stitched_from": {"slot": stitched_from[0], "sequence": stitched_from[1]} if stitched_from else None,
    }
    topk = [trace.topk[by_position[q].index] for q in range(prefill - 1, n - 1)
            if by_position[q].index in trace.topk]
    meta["topk_rows"] = len(topk)
    return Converted(tokens, rows, prefill, first, tokens_known_from, meta, topk)


def write_pt(converted: Converted, output: Path) -> None:
    import torch

    n = len(converted.rows)
    buffer = bytearray(n * PAYLOAD_BYTES)
    for q, row in enumerate(converted.rows):
        if row is not None:
            buffer[q * PAYLOAD_BYTES:(q + 1) * PAYLOAD_BYTES] = row
    main_hidden = torch.frombuffer(buffer, dtype=torch.bfloat16).view(n, HIDDEN).clone()
    tokens = torch.tensor(converted.tokens, dtype=torch.int64)
    value = {"tokens": tokens, "main_hidden": main_hidden, "prefill": int(converted.prefill),
             "meta": json.loads(json.dumps(converted.meta))}
    if converted.topk:
        # D4: the sampled rows' targets for the LK loss (row positions; logits are raw FP32).
        value["topk"] = {
            "positions": torch.tensor([r.position for r in converted.topk], dtype=torch.int64),
            "ids": torch.tensor([r.ids for r in converted.topk], dtype=torch.int64),
            "logits": torch.tensor([r.logits for r in converted.topk], dtype=torch.float32),
            "logsumexp": torch.tensor([r.logsumexp for r in converted.topk], dtype=torch.float64),
            "sampling": torch.tensor([[r.temperature, r.top_p, float(r.top_k)] for r in converted.topk],
                                     dtype=torch.float32),
        }
    torch.save(value, output)


# ---- CLI ----------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    lst = sub.add_parser("list", help="the sequences of every slot (JSON lines)")
    lst.add_argument("trace", type=Path)
    conv = sub.add_parser("convert", help="one sequence -> trace.pt")
    conv.add_argument("trace", type=Path)
    conv.add_argument("--output", type=Path, required=True)
    conv.add_argument("--slot", type=int)
    conv.add_argument("--sequence", type=int, help="per-slot index from `list` (default: the last)")
    conv.add_argument("--positions", type=int, help="keep positions 0..N-1 only (e.g. drop a run-ahead row)")
    conv.add_argument("--last-token", type=int, help="tokens[N] when the last step produced none")
    conv.add_argument("--prefill", type=int, help="L override (default: first produced token + 1)")
    conv.add_argument("--allow-sampled", action="store_true",
                      help="fed tokens may differ from the greedy ones produced (sampled requests)")
    conv.add_argument("--no-stitch", action="store_true",
                      help="never take reused-prefix rows from the slot's preceding sequence")
    ns = parser.parse_args(argv)
    trace = read_trace(ns.trace)
    sequences = split_sequences(trace.records)
    if ns.command == "list":
        print(json.dumps({"trace": str(ns.trace), "rank": trace.rank, "records": len(trace.records),
                          "token_runs": len(trace.token_runs)}))
        for sequence in sequences:
            print(json.dumps(sequence.describe()))
        return 0
    sequence = select_sequence(sequences, ns.slot, ns.sequence)
    converted = convert(trace, sequence, ns.positions, ns.last_token, ns.prefill, ns.allow_sampled,
                        None if ns.no_stitch else sequences)
    write_pt(converted, ns.output)
    print(json.dumps({"output": str(ns.output), **converted.meta}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except TraceError as error:
        print(f"main_hidden_trace: {error}", file=sys.stderr)
        raise SystemExit(2)
