"""Load V4.1 route traces (native_main --route-trace) together with their window metadata.

A trace directory holds routes.i32 ([tokens][40][6] per window, appended), ffn_input.bf16
([tokens][40][5120] for capture windows) and index.jsonl (one commit line per window with the
end offsets). windows.jsonl (make_windows.py) gives each window's session, start offset, BOS flag
and per-token role codes (B BOS, S/M/U/T prompt, A assistant = decode-generated).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LAYERS, TOP_K, HIDDEN, EXPERTS, OWNER_EXPERTS = 40, 6, 5120, 384, 192


@dataclass
class Window:
    id: str
    session: str
    start: int
    bos: bool
    kind: str
    slice: int
    roles: str
    routes: np.ndarray  # int32 [n, 40, 6]
    ffn: np.ndarray | None = None  # uint16 (BF16 bits) [n, 40, 5120]
    elapsed_ms: float = 0.0
    faults: int = 0
    chunk_ms: list = field(default_factory=list)
    chunk_faults: list = field(default_factory=list)

    @property
    def body_offset(self) -> int:
        """Window position of session token `start` (1 when a BOS was prepended)."""
        return 1 if self.bos else 0


def load_windows(trace_dirs, windows_jsonl: Path) -> list[Window]:
    meta = {}
    for line in Path(windows_jsonl).read_text().splitlines():
        record = json.loads(line)
        meta[record["id"]] = record
    windows, seen = [], set()
    for trace_dir in trace_dirs:
        trace_dir = Path(trace_dir)
        index = [
            json.loads(line)
            for line in (trace_dir / "index.jsonl").read_text().splitlines()
            if line.strip()
        ]
        routes = np.memmap(trace_dir / "routes.i32", dtype=np.int32, mode="r")
        ffn_path = trace_dir / "ffn_input.bf16"
        ffn = (
            np.memmap(ffn_path, dtype=np.uint16, mode="r")
            if ffn_path.exists() and ffn_path.stat().st_size
            else None
        )
        for record in index:
            wid = record["window"]
            if wid in seen or wid not in meta:
                continue
            seen.add(wid)
            n = record["tokens"]
            end = record["routes_end"] // 4
            block = np.asarray(routes[end - n * LAYERS * TOP_K : end]).reshape(
                n, LAYERS, TOP_K
            )
            info = meta[wid]
            if len(info["roles"]) != n:
                raise ValueError(f"{wid}: roles/tokens differ")
            capture = None
            if record.get("capture") and ffn is not None:
                fend = record["ffn_end"] // 2
                capture = ffn[fend - n * LAYERS * HIDDEN : fend].reshape(
                    n, LAYERS, HIDDEN
                )
            windows.append(
                Window(
                    wid,
                    info["session"],
                    info["start"],
                    info["bos"],
                    info["kind"],
                    info["slice"],
                    info["roles"],
                    block,
                    capture,
                    record.get("elapsed_ms", 0.0),
                    record.get("faults", 0),
                    record.get("chunk_ms", []),
                    record.get("chunk_faults", []),
                )
            )
    return windows


@dataclass
class Segment:
    """Consecutive session tokens covered by traced windows, in session order."""

    session: str
    start: int
    routes: np.ndarray  # int32 [m, 40, 6]
    roles: str  # m role codes (no B)
    context: np.ndarray  # int32 [m]: tokens of in-window context each routed token had


def session_segments(
    windows: list[Window],
    kinds=("m9-real", "prefix", "early", "mid", "first-request", "m9-mock"),
):
    """Merge each session's windows (partners excluded) into maximal contiguous segments.

    A token covered by two windows keeps the occurrence with the longer in-window context."""
    by_session: dict[str, dict[int, tuple]] = {}
    for w in windows:
        if w.kind not in kinds:
            continue
        tokens = by_session.setdefault(w.session, {})
        for pos in range(w.body_offset, len(w.roles)):
            index = w.start + pos - w.body_offset
            if index not in tokens or tokens[index][2] < pos:
                tokens[index] = (w.routes[pos], w.roles[pos], pos)
    segments = []
    for session, tokens in by_session.items():
        keys = sorted(tokens)
        run = [keys[0]]
        for key in keys[1:] + [None]:
            if key is not None and key == run[-1] + 1:
                run.append(key)
                continue
            segments.append(
                Segment(
                    session,
                    run[0],
                    np.stack([tokens[k][0] for k in run]),
                    "".join(tokens[k][1] for k in run),
                    np.asarray([tokens[k][2] for k in run], dtype=np.int32),
                )
            )
            if key is not None:
                run = [key]
    segments.sort(key=lambda s: (s.session, s.start))
    return segments


def decode_mask(roles: str) -> np.ndarray:
    """Decode steps: assistant tokens, plus the last prompt token before each assistant block
    (the serving rule runs the last prompt token as a normal decode step)."""
    mask = np.frombuffer(roles.encode("ascii"), dtype=np.uint8) == ord("A")
    starts = np.flatnonzero(mask[1:] & ~mask[:-1]) + 1
    mask = mask.copy()
    mask[starts - 1] = True
    return mask


def bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)
