#!/usr/bin/env python3
"""Trace work list for the V4.1 routing profile: 512-token windows in resumable slices.

Input: the encode_corpus.py output directory (<session>.npz + manifest.jsonl).
A window is 512 tokens run from position 0: the session start (which already begins with BOS),
or BOS + 511 session tokens from offset s. Windows are grouped by session and ordered so that
consecutive windows share context; each carries its slice number (1 = highest priority).

Slice 1 (~50 windows, answers the hit-rate question):
  * the real Claude Code TP2 session (M9 cc-bugfix with V4-0731 turns), conversation part;
  * a sample of the shared Claude Code system/tools prefix (3 windows);
  * for N project sessions: 2 "early" windows around the first assistant turns and 3 consecutive
    "mid" windows at a random point with >= 20% assistant tokens;
  * context-sensitivity partners: the mid window shifted by +256 tokens (overlap = 255 tokens with
    different context lengths);
  * Router-input capture (for the early-Router predictor) on one mid window per session, one M9
    window and one prefix window.
Slice 2: the rest of the ~15K-token first request (whole prefix) and more project sessions.
Slices 3-4: more project sessions (breadth for the popularity profile), a second mid-session sample
per session (within-session spread) and the scripted M9 mocks.

Outputs: OUT/windows-slice{1..4}.txt (tracer format "<id> <capture> <tokens...>") and
OUT/windows.jsonl (id, slice, session, start, bos, capture, kind, roles of the 512 window tokens).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

WINDOW = 512
BOS = 0


def load(corpus: Path):
    sessions = {}
    for line in (corpus / "manifest.jsonl").read_text().splitlines():
        meta = json.loads(line)
        data = np.load(corpus / f"{meta['session']}.npz")
        sessions[meta["session"]] = (
            data["tokens"],
            data["roles"].tobytes().decode("ascii"),
        )
    return sessions


def window_at(tokens, roles, start: int):
    """512 tokens from `start` (BOS-prefixed unless it is the session start); None if too short."""
    if start == 0:
        body, body_roles = tokens[:WINDOW], roles[:WINDOW]
        bos = False
    else:
        body = np.concatenate([[BOS], tokens[start : start + WINDOW - 1]])
        body_roles = "B" + roles[start : start + WINDOW - 1]
        bos = True
    usable = len(body) // 16 * 16
    if usable < 256:
        return None
    return body[:usable].astype(np.int64), body_roles[:usable], bos


def prefix_end(roles: str) -> int:
    """End of the shared system/tools prefix (first non-S token)."""
    for index, role in enumerate(roles):
        if role != "S":
            return index
    return len(roles)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--slice1-sessions", type=int, default=7)
    parser.add_argument(
        "--slice-sessions",
        type=int,
        default=10,
        help="project sessions per later slice",
    )
    args = parser.parse_args()
    rng = random.Random(args.seed)
    sessions = load(args.corpus)
    windows = []  # (slice, id, session, start, capture, kind)
    seen = set()

    def add(slice_no, session, start, kind, capture=False):
        key = (session, start)
        if key in seen:
            return
        tokens, roles = sessions[session]
        if window_at(tokens, roles, start) is None:
            return
        seen.add(key)
        windows.append((slice_no, f"{session}@{start}", session, start, capture, kind))

    dump = next(s for s in sessions if s.startswith("m9dump-"))
    tp2 = next(s for s in sessions if s.startswith("m9tp2-"))
    stride = WINDOW - 1
    # Slice 1: the real TP2 Claude Code session (conversation after the shared prefix).
    tokens, roles = sessions[tp2]
    p = prefix_end(roles)
    for i, start in enumerate(range(p, len(tokens) - 256, stride)):
        add(1, tp2, start, "m9-real", capture=(i == 2))
    # Slice 1: shared prefix sample (session start, middle of the tool schemas, prefix end).
    tokens, roles = sessions[dump]
    p = prefix_end(roles)
    for start, capture in (
        (0, True),
        (p // 2 // stride * stride, False),
        (p - 256, False),
    ):
        add(1, dump, start, "prefix", capture)
    project = sorted(s for s in sessions if s.startswith("proj-"))
    rng.shuffle(project)

    def add_project(slice_no, session, mid_windows=3, partner=True, capture=True):
        tokens, roles = sessions[session]
        p = prefix_end(roles)
        first_a = roles.find("A", p)
        if first_a < 0:
            return
        early = max(p, first_a - 200)
        add(slice_no, session, early, "early")
        add(slice_no, session, early + stride, "early")
        span = mid_windows * stride
        start = None
        for _ in range(64):
            candidate = rng.randrange(
                early + 2 * stride, max(early + 2 * stride + 1, len(tokens) - span)
            )
            if roles[candidate : candidate + span].count("A") >= 0.2 * span:
                start = candidate
                break
        if start is None:
            return
        for k in range(mid_windows):
            add(
                slice_no,
                session,
                start + k * stride,
                "mid",
                capture=(capture and k == 1),
            )
            if partner and k == 0:
                add(slice_no, session, start + 256, "partner")

    for session in project[: args.slice1_sessions]:
        add_project(1, session)
    # Slice 2: the rest of the full first request (the shared prefix and the first user turn).
    tokens, roles = sessions[dump]
    first_a = roles.find("A")
    end = first_a if first_a > 0 else len(tokens)
    for start in [0] + list(range(stride, end, stride)):
        add(2, dump, start, "first-request")
    rest = project[args.slice1_sessions :]
    for slice_no in (2, 3, 4):
        take = args.slice_sessions if slice_no > 2 else max(1, args.slice_sessions // 2)
        for session in rest[:take]:
            add_project(slice_no, session, partner=False, capture=False)
        rest = rest[take:]
    # Slice 3: second mid-session sample for the slice-1 sessions (within-session spread).
    for session in project[: args.slice1_sessions]:
        add_project(3, session, mid_windows=2, partner=False, capture=False)
    # Slice 4: second mid-session sample for the slice-2/3 sessions, then the scripted M9 mocks
    # (their tool results are real; their assistant turns are placeholders).
    for session in project[args.slice1_sessions :]:
        add_project(4, session, mid_windows=2, partner=False, capture=False)
    for session in sorted(s for s in sessions if s.startswith("m9mock-")):
        tokens, roles = sessions[session]
        for start in range(prefix_end(roles), len(tokens) - 256, stride):
            add(4, session, start, "m9-mock")

    args.out.mkdir(parents=True, exist_ok=True)
    order = sorted(range(len(windows)), key=lambda i: (windows[i][0], i))
    files = {n: (args.out / f"windows-slice{n}.txt").open("w") for n in (1, 2, 3, 4)}
    with (args.out / "windows.jsonl").open("w") as meta:
        for i in order:
            slice_no, wid, session, start, capture, kind = windows[i]
            tokens, roles = sessions[session]
            body, body_roles, bos = window_at(tokens, roles, start)
            files[slice_no].write(
                f"{wid} {int(capture)} " + " ".join(map(str, body.tolist())) + "\n"
            )
            meta.write(
                json.dumps(
                    {
                        "id": wid,
                        "slice": slice_no,
                        "session": session,
                        "start": start,
                        "bos": bos,
                        "capture": capture,
                        "kind": kind,
                        "tokens": len(body),
                        "roles": body_roles,
                    }
                )
                + "\n"
            )
    for handle in files.values():
        handle.close()
    for n in (1, 2, 3, 4):
        rows = [w for w in windows if w[0] == n]
        print(
            f"slice {n}: {len(rows)} windows, {sum(1 for w in rows if w[4])} capture, "
            f"{len({w[2] for w in rows})} sessions"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
