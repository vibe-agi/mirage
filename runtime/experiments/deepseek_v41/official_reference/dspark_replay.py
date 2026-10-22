"""M9a: the serve's DSpark drafter replay files <-> the recorder's .pt files (offline tooling).

The TP4 serve with ``MIRAGE_V41_DSPARK=1 MIRAGE_V41_DSPARK_REPLAY=<trace.bin>`` runs its native
drafter along a recorded target trace exactly as ``dspark_reference.py record`` does (seed the
window with ``main_hidden[:L]``, then one draft step per anchor ``q = L-1 .. N-1`` from
``tokens[q+1]``) and writes one drafts file per rank (serve/dspark_replay.hpp). This module
converts in both directions so ``dspark_reference.py compare`` closes the ≥ 99 % agreement gate:

* ``export <trace.pt> <trace.bin>``: the recorder's trace (``{"tokens": int64 [N+1],
  "main_hidden": bf16 [N, 15360], "prefill": L}``, main_hidden_trace.py convert) -> the flat
  little-endian file the serve reads:
  ``MIRDSRP1 | u32 schema=1 | u32 header_bytes=64 | u64 N | u64 L | u32 width | u32 dtype=1 (bf16)
  | u64 tokens_offset=64 | u64 hidden_offset | u64 0``, then ``tokens`` int64 [N+1] and
  ``main_hidden`` bf16 [N, width] (raw bit patterns).
* ``import <native.bin> <native_drafts.pt> [--trace trace.pt]``: the serve's drafts file
  ``MIRDSDR1 | u32 schema=1 | u32 header_bytes=64 | u64 S | u32 B | u32 rank | u64 L | u64 N | u64 0 x 2``,
  then ``anchors`` int64 [S], ``inputs`` int64 [S], ``drafts`` int64 [S, B], ``confidence`` f32 [S, B],
  ``step_ms`` f64 [S] -> the recorder's ``pack()`` keys (``anchors``, ``inputs``, ``drafts``,
  ``confidence``; no logits) plus ``step_ms``, the serve's JSON sidecar as ``provenance`` and, with
  ``--trace``, the acceptance ``summary`` against the trace's own tokens (``dspark_reference.summarize``
  semantics). ``dspark_reference.py compare drafts.pt native_drafts.pt`` then checks the anchors and
  prints the agreement.
* ``check <a.bin> <b.bin>``: two ranks' drafts files are identical in anchors, drafts and confidence
  (the drafter is rank-identical by construction; torch not needed).

The ``.bin`` readers/writers are pure ``struct``; torch is imported only for the ``.pt`` ends.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

TRACE_MAGIC = b"MIRDSRP1"
DRAFTS_MAGIC = b"MIRDSDR1"
SCHEMA = 1
HEADER_BYTES = 64
DTYPE_BF16 = 1
TRACE_HEADER = struct.Struct("<8sIIQQIIQQQ")   # magic, schema, header, N, L, width, dtype, tokens_off, hidden_off, 0
DRAFTS_HEADER = struct.Struct("<8sIIQIIQQQQ")  # magic, schema, header, S, B, rank, L, N, 0, 0
HIDDEN = 3 * 5120
CONFIDENCE_CAP = 0.1

assert TRACE_HEADER.size == HEADER_BYTES and DRAFTS_HEADER.size == HEADER_BYTES


class ReplayError(ValueError):
    pass


def require(value: bool, reason: str) -> None:
    if not value:
        raise ReplayError(reason)


# ---- the trace file ----------------------------------------------------------------------------

@dataclass
class FlatTrace:
    positions: int          # N
    prefill: int            # L
    width: int
    tokens: list[int]       # N + 1
    main_hidden: bytes      # N x width x 2 (bf16 bit patterns)


def write_trace_bin(path: Path, trace: FlatTrace) -> None:
    n, l, w = trace.positions, trace.prefill, trace.width
    require(n >= 1 and 1 <= l <= n and w >= 1 and len(trace.tokens) == n + 1 and
            len(trace.main_hidden) == n * w * 2, "trace shapes differ")
    require(all(t >= 0 for t in trace.tokens), "negative token")
    tokens_offset = HEADER_BYTES
    hidden_offset = tokens_offset + 8 * (n + 1)
    header = TRACE_HEADER.pack(TRACE_MAGIC, SCHEMA, HEADER_BYTES, n, l, w, DTYPE_BF16, tokens_offset, hidden_offset, 0)
    partial = path.with_name(path.name + ".partial")
    with open(partial, "wb") as out:
        out.write(header)
        out.write(struct.pack(f"<{n + 1}q", *trace.tokens))
        out.write(trace.main_hidden)
    partial.replace(path)


def read_trace_bin(path: Path) -> FlatTrace:
    data = path.read_bytes()
    require(len(data) >= HEADER_BYTES, f"{path}: shorter than the header")
    magic, schema, header, n, l, w, dtype, tokens_offset, hidden_offset, reserved = TRACE_HEADER.unpack_from(data, 0)
    require(magic == TRACE_MAGIC, f"{path}: not a DSpark replay trace")
    require(schema == SCHEMA and header == HEADER_BYTES and dtype == DTYPE_BF16 and reserved == 0, f"{path}: header differs")
    require(n >= 1 and 1 <= l <= n and w >= 1, f"{path}: positions/prefill/width out of range")
    require(tokens_offset == HEADER_BYTES and hidden_offset == tokens_offset + 8 * (n + 1), f"{path}: offsets differ")
    require(len(data) == hidden_offset + n * w * 2, f"{path}: size differs from the layout")
    tokens = list(struct.unpack_from(f"<{n + 1}q", data, tokens_offset))
    return FlatTrace(n, l, w, tokens, data[hidden_offset:])


# ---- the drafts file ---------------------------------------------------------------------------

@dataclass
class FlatDrafts:
    rank: int
    block: int
    prefill: int
    positions: int
    anchors: list[int]
    inputs: list[int]
    drafts: list[list[int]]        # S x B
    confidence: list[list[float]]  # S x B
    step_ms: list[float]           # S


def read_drafts_bin(path: Path) -> FlatDrafts:
    data = path.read_bytes()
    require(len(data) >= HEADER_BYTES, f"{path}: shorter than the header")
    magic, schema, header, s, b, rank, l, n, r0, r1 = DRAFTS_HEADER.unpack_from(data, 0)
    require(magic == DRAFTS_MAGIC, f"{path}: not a DSpark drafts file")
    require(schema == SCHEMA and header == HEADER_BYTES and (r0, r1) == (0, 0), f"{path}: header differs")
    require(s >= 1 and 1 <= b <= 8, f"{path}: steps/block out of range")
    expected = HEADER_BYTES + 8 * s + 8 * s + 8 * s * b + 4 * s * b + 8 * s
    require(len(data) == expected, f"{path}: size {len(data)} differs from the layout ({expected})")
    at = HEADER_BYTES
    anchors = list(struct.unpack_from(f"<{s}q", data, at)); at += 8 * s
    inputs = list(struct.unpack_from(f"<{s}q", data, at)); at += 8 * s
    flat_drafts = struct.unpack_from(f"<{s * b}q", data, at); at += 8 * s * b
    flat_conf = struct.unpack_from(f"<{s * b}f", data, at); at += 4 * s * b
    step_ms = list(struct.unpack_from(f"<{s}d", data, at)); at += 8 * s
    drafts = [list(flat_drafts[i * b:(i + 1) * b]) for i in range(s)]
    confidence = [list(flat_conf[i * b:(i + 1) * b]) for i in range(s)]
    return FlatDrafts(rank, b, l, n, anchors, inputs, drafts, confidence, step_ms)


def write_drafts_bin(path: Path, drafts: FlatDrafts) -> None:
    """The serve's writer, for tests of the importer."""
    s, b = len(drafts.anchors), drafts.block
    require(s >= 1 and 1 <= b <= 8 and len(drafts.inputs) == s and len(drafts.drafts) == s and
            len(drafts.confidence) == s and len(drafts.step_ms) == s and
            all(len(row) == b for row in drafts.drafts) and all(len(row) == b for row in drafts.confidence),
            "drafts shapes differ")
    out = bytearray(DRAFTS_HEADER.pack(DRAFTS_MAGIC, SCHEMA, HEADER_BYTES, s, b, drafts.rank, drafts.prefill,
                                       drafts.positions, 0, 0))
    out += struct.pack(f"<{s}q", *drafts.anchors)
    out += struct.pack(f"<{s}q", *drafts.inputs)
    out += struct.pack(f"<{s * b}q", *[v for row in drafts.drafts for v in row])
    out += struct.pack(f"<{s * b}f", *[v for row in drafts.confidence for v in row])
    out += struct.pack(f"<{s}d", *drafts.step_ms)
    path.write_bytes(bytes(out))


# ---- summary (dspark_reference.summarize semantics, no torch) ---------------------------------

def confidence_k(confidence: list[float], threshold: float = CONFIDENCE_CAP) -> int:
    survival, k = 1.0, 0
    for value in confidence:
        survival *= 1.0 / (1.0 + math.exp(-float(value)))
        if survival < threshold:
            break
        k += 1
    return k


def accepted_drafts(anchor: int, drafts: list[int], tokens: list[int]) -> int:
    count = 0
    for i, draft in enumerate(drafts):
        position = anchor + 2 + i
        if position >= len(tokens) or tokens[position] != draft:
            break
        count += 1
    return count


def summarize(drafts: FlatDrafts, tokens: list[int]) -> dict:
    accepted = [accepted_drafts(a, d, tokens) for a, d in zip(drafts.anchors, drafts.drafts)]
    k_cap = [confidence_k(c) for c in drafts.confidence]
    capped = [min(a, k) for a, k in zip(accepted, k_cap)]
    count = max(len(accepted), 1)
    one_row = drafts.step_ms[1:]
    return {
        "steps": len(accepted),
        "mean_accepted_drafts_k5": sum(accepted) / count,
        "mean_tokens_per_verify_k5": 1 + sum(accepted) / count,
        "mean_k_confidence_cap": sum(k_cap) / count,
        "mean_tokens_per_verify_capped": 1 + sum(capped) / count,
        "first_draft_hit_rate": sum(a > 0 for a in accepted) / count,
        "invalid_drafts": sum(v < 0 for row in drafts.drafts for v in row),
        "seed_step_ms": drafts.step_ms[0] if drafts.step_ms else None,
        "mean_step_ms": (sum(one_row) / len(one_row)) if one_row else None,
        "median_step_ms": sorted(one_row)[len(one_row) // 2] if one_row else None,
    }


def check_identical(a: FlatDrafts, b: FlatDrafts) -> dict:
    """Two ranks' files: same anchors/inputs/block; count of differing draft tokens and the
    confidence max-abs difference (both 0 for a rank-identical drafter)."""
    require(a.anchors == b.anchors and a.inputs == b.inputs and a.block == b.block, "anchors/inputs/block differ")
    draft_differ = sum(x != y for ra, rb in zip(a.drafts, b.drafts) for x, y in zip(ra, rb))
    conf_max_abs = max((abs(x - y) for ra, rb in zip(a.confidence, b.confidence) for x, y in zip(ra, rb)), default=0.0)
    return {"ranks": [a.rank, b.rank], "steps": len(a.anchors), "draft_tokens_differ": draft_differ,
            "confidence_max_abs_diff": conf_max_abs, "identical": draft_differ == 0 and conf_max_abs == 0.0}


# ---- .pt ends ----------------------------------------------------------------------------------

def export_trace(trace_pt: Path, out: Path) -> dict:
    import torch

    trace = torch.load(trace_pt, map_location="cpu")
    tokens = trace["tokens"]
    hidden = trace["main_hidden"]
    prefill = int(trace["prefill"])
    require(tokens.dtype == torch.int64 and tokens.dim() == 1, "tokens must be int64 [N+1]")
    require(hidden.dtype == torch.bfloat16 and hidden.dim() == 2, "main_hidden must be bf16 [N, width]")
    n, width = hidden.shape
    require(tokens.numel() == n + 1, "tokens must hold N + 1 entries")
    raw = hidden.contiguous().view(torch.int16).numpy().tobytes()
    flat = FlatTrace(int(n), prefill, int(width), [int(t) for t in tokens.tolist()], raw)
    write_trace_bin(out, flat)
    return {"output": str(out), "positions": int(n), "prefill": prefill, "width": int(width),
            "steps": int(n) - prefill + 1, "bytes": out.stat().st_size}


def import_drafts(native_bin: Path, out: Path, trace_pt: Path | None = None) -> dict:
    import torch

    drafts = read_drafts_bin(native_bin)
    result = {
        "anchors": torch.tensor(drafts.anchors, dtype=torch.int64),
        "inputs": torch.tensor(drafts.inputs, dtype=torch.int64),
        "drafts": torch.tensor(drafts.drafts, dtype=torch.int64),
        "confidence": torch.tensor(drafts.confidence, dtype=torch.float32),
        "step_ms": torch.tensor(drafts.step_ms, dtype=torch.float64),
    }
    sidecar = native_bin.with_suffix(".json")
    provenance = {"label": "mirage-native-tp4", "source": str(native_bin), "rank": drafts.rank,
                  "prefill": drafts.prefill, "positions": drafts.positions, "block": drafts.block}
    if sidecar.exists():
        provenance["serve"] = json.loads(sidecar.read_text())
    result["provenance"] = json.loads(json.dumps(provenance, default=str))
    report = {"output": str(out), "steps": len(drafts.anchors), "rank": drafts.rank, "block": drafts.block,
              "first_anchor": drafts.anchors[0], "last_anchor": drafts.anchors[-1]}
    if trace_pt is not None:
        trace = torch.load(trace_pt, map_location="cpu")
        tokens = [int(t) for t in trace["tokens"].tolist()]
        require(int(trace["prefill"]) == drafts.prefill and len(tokens) == drafts.positions + 1,
                "the trace does not match the drafts file's prefill/positions")
        require(drafts.anchors[0] == drafts.prefill - 1, "the first anchor is not L - 1")
        summary = summarize(drafts, tokens)
        result["summary"] = json.loads(json.dumps(summary))
        report["summary"] = summary
    torch.save(result, out)
    return report


# ---- CLI ---------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    exp = sub.add_parser("export", help="trace.pt -> the serve's flat trace.bin")
    exp.add_argument("trace_pt", type=Path)
    exp.add_argument("output", type=Path)
    imp = sub.add_parser("import", help="the serve's native drafts .bin -> native_drafts.pt (pack() keys)")
    imp.add_argument("native_bin", type=Path)
    imp.add_argument("output", type=Path)
    imp.add_argument("--trace", type=Path, help="trace.pt: adds the acceptance summary against its tokens")
    chk = sub.add_parser("check", help="two ranks' drafts files are identical")
    chk.add_argument("a", type=Path)
    chk.add_argument("b", type=Path)
    ns = parser.parse_args(argv)
    if ns.command == "export":
        print(json.dumps(export_trace(ns.trace_pt, ns.output)))
        return 0
    if ns.command == "import":
        print(json.dumps(import_drafts(ns.native_bin, ns.output, ns.trace)))
        return 0
    report = check_identical(read_drafts_bin(ns.a), read_drafts_bin(ns.b))
    print(json.dumps(report))
    return 0 if report["identical"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ReplayError as error:
        print(f"dspark_replay: {error}", file=sys.stderr)
        raise SystemExit(2)
