"""D4 W2: one main_hidden trace (rank 0, sequential single-stream requests) -> one trace.pt per request.

The W2 recorder (drafter_study record.py) sent the requests strictly one at a time and logged them
in order (``rec_*.jsonl``: id, usage.output_tokens, stop_reason, or ``error``). The trace holds the
serve's warm-up first and then, per request, its sequence(s) in file order. This tool pairs them:

* ``plan TRACE REC.jsonl [REC.jsonl ...]``: the pairing (JSON lines: request id, slot, sequence index,
  prefill, generated rows = positions - prefill, the request's output_tokens, ``ok``), checked
  without converting; requests that failed (``error``, e.g. an HTTP 400) produce no sequence.
* ``convert TRACE --out DIR --group NAME=REC.jsonl[:greedy] ...``: writes DIR/NAME/<id>.pt for every
  paired request (main_hidden_trace.convert with stitching; ``--allow-sampled`` unless the group is
  marked ``:greedy``) and DIR/convert.json (per request: the converter's meta, or the error).

Pairing rule: sequences ordered by their first record's file index, the warm-up (sequences that start
before the first request, i.e. fewer than ``--min-positions`` (16) positions) skipped, one sequence
per successful request, in order. ``ok`` requires generated rows within [output_tokens - 1,
output_tokens + 1] (a run-ahead row, or a last step whose token is the stop). A count mismatch
between sequences and successful requests fails the plan (fail closed).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import main_hidden_trace as mht  # noqa: E402


def load_requests(paths: list[tuple[str, Path, bool]]) -> list[dict]:
    """(group, rec.jsonl, greedy) in send order -> the successful requests, each tagged."""
    out = []
    for group, path, greedy in paths:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("error"):
                continue
            out.append({"id": r["id"], "group": group, "greedy": greedy,
                        "output_tokens": int(r["usage"]["output_tokens"]), "stop_reason": r.get("stop_reason")})
    return out


def pair(sequences: list, requests: list[dict], min_positions: int = 16) -> list[dict]:
    ordered = sorted(sequences, key=lambda s: s.records[0].index)
    work = [s for s in ordered if s.last_position + 1 >= min_positions]
    skipped = len(ordered) - len(work)
    mht.require(len(work) == len(requests),
                f"{len(work)} sequences (after {skipped} warm-up) but {len(requests)} successful requests")
    plan = []
    for sequence, request in zip(work, requests):
        d = sequence.describe()
        generated = None if d["prefill"] is None else d["positions"] - d["prefill"]
        ok = generated is not None and abs(generated - request["output_tokens"]) <= 1
        plan.append({**request, "slot": d["slot"], "sequence": d["sequence"], "prefill": d["prefill"],
                     "positions": d["positions"], "generated": generated, "window_complete": d["window_complete"],
                     "ok": ok, "_sequence": sequence})
    return plan


def parse_groups(specs: list[str]) -> list[tuple[str, Path, bool]]:
    out = []
    for spec in specs:
        name, _, rest = spec.partition("=")
        path, _, flag = rest.partition(":")
        mht.require(bool(name) and bool(path) and flag in ("", "greedy"), f"bad --group {spec!r}")
        out.append((name, Path(path), flag == "greedy"))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "convert"):
        cmd = sub.add_parser(name)
        cmd.add_argument("trace", type=Path)
        cmd.add_argument("--group", action="append", required=True, help="NAME=rec.jsonl[:greedy], in send order")
        cmd.add_argument("--min-positions", type=int, default=16)
        if name == "convert":
            cmd.add_argument("--out", type=Path, required=True)
    ns = parser.parse_args(argv)
    trace = mht.read_trace(ns.trace)
    sequences = mht.split_sequences(trace.records)
    plan = pair(sequences, load_requests(parse_groups(ns.group)), ns.min_positions)
    if ns.command == "plan":
        for entry in plan:
            print(json.dumps({k: v for k, v in entry.items() if not k.startswith("_")}))
        bad = [e["id"] for e in plan if not e["ok"]]
        print(json.dumps({"paired": len(plan), "not_ok": bad}))
        return 0 if not bad else 1
    results = []
    for entry in plan:
        target = ns.out / entry["group"] / f"{entry['id']}.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            converted = mht.convert(trace, entry["_sequence"], allow_sampled=not entry["greedy"], earlier=sequences)
            converted.meta.update({"request_id": entry["id"], "group": entry["group"]})
            mht.write_pt(converted, target)
            results.append({"id": entry["id"], "group": entry["group"], "output": str(target), **converted.meta})
        except mht.TraceError as error:
            results.append({"id": entry["id"], "group": entry["group"], "error": str(error)})
        print(json.dumps({k: results[-1].get(k) for k in ("id", "group", "positions", "topk_rows", "error")}),
              flush=True)
    (ns.out / "convert.json").write_text(json.dumps(results, indent=1))
    failed = [r["id"] for r in results if "error" in r]
    print(json.dumps({"converted": len(results) - len(failed), "failed": failed}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
