"""D1 (D4 W2): one main_hidden trace (rank 0, sequential single-stream requests) -> training tensors.

The W2 recorder (drafter_study record.py) sent the requests strictly one at a time and logged them
in order (``rec_*.jsonl``: id, usage.output_tokens, stop_reason, or ``error``). The trace holds the
serve's warm-up first and then, per request, its sequence(s) in file order. This tool pairs them:

* ``plan TRACE --group NAME=REC.jsonl[:greedy] ...``: the pairing (JSON lines: request id, slot,
  sequence index, prefill, generated rows = positions - prefill, the request's output_tokens,
  ``ok``), checked without converting and without torch.
* ``convert TRACE --out DIR --group ... [--holdout-group NAME ...] [--sums SHA256SUMS]
  [--requests requests.jsonl ...]``: writes, under DIR:
  - ``NAME/<id>.pt`` per paired request: the compact training trace (below);
  - ``holdout.json``: the hold-out manifest (dspark_train.py ``holdout``) of the hold-out groups;
  - ``train.txt``: the training traces that pass the hold-out guard (dspark_train.check_holdout
    with drop: a prompt, session or 64-token generated window of a hold-out request), one path
    per line, and ``guard.json`` (what was dropped and why);
  - ``convert.json`` (per request: the converter's meta, or the error), ``summary.json`` and
    ``MANIFEST.sha256`` (``sha256sum -c`` format over every file written, relative to DIR).
  A request the converter rejects is reported in convert.json; more than ``--max-failed`` (0) of
  them fail the run.

Requests: a row with ``error`` (an HTTP 400: an invalid cut) or without ``usage.output_tokens``
(the request that was in flight when the serve stopped) produced no complete sequence; both are
skipped and reported. Pairing rule: sequences ordered by their first record's file index, the
warm-up (sequences shorter than ``--min-positions`` (16) positions) skipped, one sequence per
complete request, in order; up to ``--allow-trailing`` (default 0) unpaired sequences at the END
are allowed and reported (the W2 set ends with a partial request: MANIFEST.txt). Any other count
mismatch fails closed. ``ok`` requires generated rows within [output_tokens - 1, output_tokens + 1]
(a run-ahead row, or a last step whose token is the stop); convert refuses a plan with a not-ok
request.

Compact training trace (``kind`` ``mirage.d1.compact-trace``, schema 1): a W2 prompt is ~30-40 K
tokens but the trace exports only the prefill's last 128 rows, so a full ``[N, 15360]`` main_hidden
(main_hidden_trace.write_pt) would be ~1.2 GB of zeros per request. The compact form keeps rows
``row_base .. N-1`` only: ``{"kind", "schema", "tokens": int64 [N+1], "main_hidden": bf16
[N - row_base, 15360], "row_base", "prefill", "meta", "topk"?}``; ``row_base`` is the first exported
(or stitched) row, at most ``prefill - 128`` (the drafter's window). ``dspark_train.load_sequence``
reads both forms; ``expand_main_hidden`` rebuilds the full tensor for the reference recorder.
The tensors are main_hidden rows, not main_x: main_proj / main_norm are trainable, so main_x is
recomputed every step from these rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import main_hidden_trace as mht  # noqa: E402

COMPACT_KIND = "mirage.d1.compact-trace"
COMPACT_SCHEMA = 1


def require(value: bool, reason: str) -> None:
    mht.require(value, reason)


# ---- requests and pairing ----------------------------------------------------------------------

def load_requests(paths: list[tuple[str, Path, bool]]) -> tuple[list[dict], list[dict]]:
    """(group, rec.jsonl, greedy) in send order -> (complete requests, skipped requests). A request
    is complete when it has no ``error`` and a ``usage.output_tokens``."""
    out, skipped = [], []
    seen: set[str] = set()
    for group, path, greedy in paths:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            require(r["id"] not in seen, f"request {r['id']} appears twice")
            seen.add(r["id"])
            if r.get("error"):
                skipped.append({"id": r["id"], "group": group, "reason": "error"})
                continue
            tokens = (r.get("usage") or {}).get("output_tokens")
            if not isinstance(tokens, int) or tokens <= 0:
                skipped.append({"id": r["id"], "group": group, "reason": "incomplete (no usage.output_tokens)"})
                continue
            out.append({"id": r["id"], "group": group, "greedy": greedy, "output_tokens": tokens,
                        "stop_reason": r.get("stop_reason")})
    return out, skipped


def pair(sequences: list, requests: list[dict], min_positions: int = 16,
         allow_trailing: int = 0) -> tuple[list[dict], list[dict]]:
    """(plan, trailing): one sequence per request in file order; ``trailing`` are the unpaired
    sequences after the last request (at most ``allow_trailing``)."""
    ordered = sorted(sequences, key=lambda s: s.records[0].index)
    work = [s for s in ordered if s.last_position + 1 >= min_positions]
    skipped = len(ordered) - len(work)
    extra = len(work) - len(requests)
    require(0 <= extra <= allow_trailing,
            f"{len(work)} sequences (after {skipped} warm-up) but {len(requests)} complete requests"
            f" (allowed trailing sequences: {allow_trailing})")
    plan = []
    for sequence, request in zip(work, requests):
        d = sequence.describe()
        generated = None if d["prefill"] is None else d["positions"] - d["prefill"]
        ok = generated is not None and abs(generated - request["output_tokens"]) <= 1
        plan.append({**request, "slot": d["slot"], "sequence": d["sequence"], "prefill": d["prefill"],
                     "positions": d["positions"], "generated": generated, "window_complete": d["window_complete"],
                     "ok": ok, "_sequence": sequence})
    trailing = [{k: v for k, v in s.describe().items() if k in ("slot", "sequence", "first_position", "positions",
                                                                "prefill", "records")}
                for s in work[len(requests):]]
    return plan, trailing


def parse_groups(specs: list[str]) -> list[tuple[str, Path, bool]]:
    out = []
    for spec in specs:
        name, _, rest = spec.partition("=")
        path, _, flag = rest.partition(":")
        require(bool(name) and bool(path) and flag in ("", "greedy") and "/" not in name,
                f"bad --group {spec!r}")
        out.append((name, Path(path), flag == "greedy"))
    return out


def load_sessions(paths: list[Path]) -> dict[str, str]:
    """request id -> session: the request's source transcript ``file`` (one conversation; the W2
    hold-out requests carry no ``session`` and the training ones a session named after their
    transcript, so the file is the key both share), else its ``session``."""
    out: dict[str, str] = {}
    for path in paths:
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                session = f"file:{r['file']}" if r.get("file") else r.get("session")
                if session:
                    out[r["id"]] = session
    return out


# ---- digests -------------------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_sums(sums: Path, wanted: list[Path]) -> dict[str, str]:
    """Every ``wanted`` file must be listed in ``sums`` (sha256sum format, names relative to the
    sums file's directory) with a matching digest. Returns name -> sha256."""
    listed = {}
    for line in sums.read_text().splitlines():
        if line.strip():
            digest, _, name = line.partition("  ")
            listed[name.strip().lstrip("*")] = digest.strip()
    out = {}
    for path in wanted:
        key = path.resolve().relative_to(sums.resolve().parent).as_posix() \
            if path.resolve().is_relative_to(sums.resolve().parent) else path.name
        require(key in listed, f"{path} is not listed in {sums}")
        actual = sha256_file(path)
        require(actual == listed[key], f"{path}: sha256 {actual[:16]}... differs from {sums}")
        out[key] = actual
    return out


def write_manifest(root: Path, name: str = "MANIFEST.sha256") -> Path:
    """sha256sum -c format over every file under ``root`` (except the manifest itself)."""
    lines = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != name):
        lines.append(f"{sha256_file(path)}  {path.relative_to(root).as_posix()}")
    target = root / name
    target.write_text("\n".join(lines) + "\n")
    return target


# ---- compact training traces -------------------------------------------------------------------

def compact_value(converted: mht.Converted) -> dict:
    """The compact training trace of one converted sequence (see the module docstring)."""
    import torch

    n = len(converted.rows)
    base = converted.first_hidden_row
    require(all(row is None for row in converted.rows[:base]) and
            all(row is not None for row in converted.rows[base:]), "rows are not contiguous from row_base")
    require(base <= converted.prefill - min(converted.prefill, mht.WINDOW), "row_base above the drafter window")
    payload = b"".join(converted.rows[base:])
    main_hidden = torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).view(n - base, mht.HIDDEN)
    value = {"kind": COMPACT_KIND, "schema": COMPACT_SCHEMA,
             "tokens": torch.tensor(converted.tokens, dtype=torch.int64), "main_hidden": main_hidden,
             "row_base": int(base), "prefill": int(converted.prefill),
             "meta": json.loads(json.dumps(converted.meta))}
    if converted.topk:
        value["topk"] = {
            "positions": torch.tensor([r.position for r in converted.topk], dtype=torch.int64),
            "ids": torch.tensor([r.ids for r in converted.topk], dtype=torch.int64),
            "logits": torch.tensor([r.logits for r in converted.topk], dtype=torch.float32),
            "logsumexp": torch.tensor([r.logsumexp for r in converted.topk], dtype=torch.float64),
            "sampling": torch.tensor([[r.temperature, r.top_p, float(r.top_k)] for r in converted.topk],
                                     dtype=torch.float32),
        }
    return value


def expand_main_hidden(value: dict):
    """The full ``[N, 15360]`` main_hidden of a compact trace (zeros below row_base), or the
    tensor itself for a full trace.pt: what dspark_reference.record reads."""
    import torch

    if "row_base" not in value:
        return value["main_hidden"]
    n = value["tokens"].numel() - 1
    base = int(value["row_base"])
    full = torch.zeros(n, value["main_hidden"].size(1), dtype=value["main_hidden"].dtype)
    full[base:] = value["main_hidden"]
    return full


# ---- CLI ------------------------------------------------------------------------------------------

def _public(entry: dict) -> dict:
    return {k: v for k, v in entry.items() if not k.startswith("_")}


def _plan(ns):
    trace = mht.read_trace(ns.trace)
    sequences = mht.split_sequences(trace.records)
    requests, skipped = load_requests(parse_groups(ns.group))
    plan, trailing = pair(sequences, requests, ns.min_positions, ns.allow_trailing)
    return trace, sequences, plan, skipped, trailing


def convert_all(ns) -> dict:
    groups = parse_groups(ns.group)
    names = {g for g, _, _ in groups}
    holdout_groups = list(ns.holdout_group or [])
    require(all(g in names for g in holdout_groups), f"hold-out groups {holdout_groups} not among {sorted(names)}")
    train_groups = sorted(names - set(holdout_groups))
    out: Path = ns.out
    require(not out.exists() or not any(out.iterdir()), f"{out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    inputs = {}
    if ns.sums is not None:
        wanted = [ns.trace, mht.tokens_sidecar(ns.trace), mht.topk_sidecar(ns.trace)] + [p for _, p, _ in groups]
        inputs = check_sums(ns.sums, [p for p in wanted if p.exists()])
    sessions = load_sessions(list(ns.requests or []))
    trace, sequences, plan, skipped, trailing = _plan(ns)
    bad = [e["id"] for e in plan if not e["ok"]]
    require(not bad, f"requests whose generated rows differ from usage.output_tokens: {bad[:8]}")
    import torch

    results = []
    for entry in plan:
        target = out / entry["group"] / f"{entry['id']}.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            converted = mht.convert(trace, entry["_sequence"], allow_sampled=not entry["greedy"], earlier=sequences)
        except mht.TraceError as error:
            results.append({"id": entry["id"], "group": entry["group"], "error": str(error)})
        else:
            converted.meta.update({"request_id": entry["id"], "group": entry["group"],
                                   "greedy_request": entry["greedy"], "output_tokens": entry["output_tokens"]})
            if entry["id"] in sessions:
                converted.meta["session"] = sessions[entry["id"]]
            generated = converted.meta["positions"] - converted.meta["prefill"]
            converted.meta["topk_coverage"] = converted.meta["topk_rows"] / max(generated, 1)
            torch.save(compact_value(converted), target)
            results.append({"id": entry["id"], "group": entry["group"], "output": str(target), **converted.meta})
        print(json.dumps({k: results[-1].get(k) for k in ("id", "group", "positions", "topk_rows", "error")}),
              flush=True)
    failed = [r for r in results if "error" in r]
    (out / "convert.json").write_text(json.dumps({"results": results, "skipped": skipped, "trailing": trailing},
                                                 indent=1))
    require(len(failed) <= ns.max_failed,
            f"{len(failed)} requests failed to convert (allowed {ns.max_failed}): {[r['id'] for r in failed][:8]}")
    results = [r for r in results if "error" not in r]

    import dspark_train as dt

    holdout_paths = [Path(r["output"]) for r in results if r["group"] in holdout_groups]
    train_paths = [Path(r["output"]) for r in results if r["group"] in train_groups]
    report = {"holdout": None, "guard": None}
    if holdout_paths:
        manifest = dt.holdout_manifest(holdout_paths, ns.ngram)
        (out / "holdout.json").write_text(json.dumps(manifest))
        report["holdout"] = {"traces": len(manifest["traces"]), "ngrams": len(manifest["generated_ngrams"])}
        if train_paths:
            guard = dt.check_holdout([(p, dt.load_sequence(p)) for p in train_paths], manifest, drop=True,
                                     max_drop=ns.max_drop)
            kept = [str(p) for p, _ in guard.pop("kept")]
            (out / "train.txt").write_text("".join(f"{p}\n" for p in kept))
            (out / "guard.json").write_text(json.dumps(guard, indent=1))
            report["guard"] = {"checked": guard["checked"], "kept": len(kept), "dropped": len(guard["dropped"])}
    elif train_paths:
        (out / "train.txt").write_text("".join(f"{p}\n" for p in train_paths))
    by_group: dict[str, dict] = {}
    for r in results:
        g = by_group.setdefault(r["group"], {"requests": 0, "generated": 0, "topk_rows": 0, "rows": 0})
        g["requests"] += 1
        g["generated"] += r["positions"] - r["prefill"]
        g["topk_rows"] += r["topk_rows"]
        g["rows"] += r["positions"] - r["first_hidden_row"]
    summary = {"kind": "mirage.d1.w2-convert", "trace": str(ns.trace), "inputs_sha256": inputs,
               "groups": by_group, "holdout_groups": holdout_groups, "train_groups": train_groups,
               "skipped": skipped, "trailing": trailing, "failed": failed, **report}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    write_manifest(out)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "convert"):
        cmd = sub.add_parser(name)
        cmd.add_argument("trace", type=Path)
        cmd.add_argument("--group", action="append", required=True, help="NAME=rec.jsonl[:greedy], in send order")
        cmd.add_argument("--min-positions", type=int, default=16)
        cmd.add_argument("--allow-trailing", type=int, default=0,
                         help="unpaired sequences allowed after the last complete request")
        if name == "convert":
            cmd.add_argument("--out", type=Path, required=True)
            cmd.add_argument("--holdout-group", action="append", help="groups that form the hold-out set")
            cmd.add_argument("--sums", type=Path, help="SHA256SUMS the inputs must match (checked first)")
            cmd.add_argument("--requests", type=Path, action="append",
                             help="requests*.jsonl: attach meta['session'] (transcript file, else session)")
            cmd.add_argument("--ngram", type=int, default=64)
            cmd.add_argument("--max-drop", type=float, default=0.5)
            cmd.add_argument("--max-failed", type=int, default=0,
                             help="requests allowed to fail conversion (reported in convert.json / summary)")
    ns = parser.parse_args(argv)
    if ns.command == "plan":
        _trace, _sequences, plan, skipped, trailing = _plan(ns)
        for entry in plan:
            print(json.dumps(_public(entry)))
        bad = [e["id"] for e in plan if not e["ok"]]
        print(json.dumps({"paired": len(plan), "not_ok": bad, "skipped": skipped, "trailing": trailing}))
        return 0 if not bad else 1
    summary = convert_all(ns)
    print(json.dumps({k: summary[k] for k in ("groups", "holdout", "guard", "skipped", "trailing", "failed")}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except mht.TraceError as error:
        print(f"w2_convert: {error}", file=sys.stderr)
        raise SystemExit(2)
