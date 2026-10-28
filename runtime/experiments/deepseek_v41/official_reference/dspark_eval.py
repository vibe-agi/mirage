"""D4: a fine-tuned drafter against the unmodified one on the held-out traces (offline tooling).

The GPU reference evaluation of the fine-tune pilot (docs/plans/deepseek-v41-d4-drafter-numerics-
and-finetune.md §2.4 step 3). It loads the official drafter once and records, for every trace in
the hold-out manifest (dspark_train.py holdout: the 44 replays and nothing else), the base drafter
and then the candidate (``--weights``, dspark_train.py overrides) exactly as
``dspark_reference.py record`` does. Outputs in ``--output``:

* ``base/NN-<stem>.pt`` and ``candidate/NN-<stem>.pt``: the recorder's ``pack()`` (paired by
  ``dspark_reference.py paired base/x.pt candidate/x.pt <trace>`` too);
* ``summary.json``: per trace and pooled over all anchors, tokens per verify at k = 5 and under
  the confidence cap for both drafters, and the paired change with its standard error
  (draft_numerics.paired), plus provenance (weights and manifest digests, kernels label).

The evaluation set is the manifest's list, so it cannot drift from what training excluded.

    python3 dspark_eval.py --official DIR --checkpoint DIR --holdout holdout.json \
        --weights overrides.pt --output eval-out/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import draft_numerics as dn  # noqa: E402
import dspark_reference as dr  # noqa: E402


def require(value: bool, reason: str) -> None:
    if not value:
        raise ValueError(reason)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capped(packed: dict, tokens: list[int]) -> tuple[list[int], list[int]]:
    accepted = dr.accepted_rows(packed["drafts"], packed["anchors"], tokens)
    return accepted, [min(a, dr.confidence_k(c)) for a, c in zip(accepted, packed["confidence"])]


def pooled(base: list[tuple[list[int], list[int]]], cand: list[tuple[list[int], list[int]]]) -> dict:
    """Paired change pooled over every anchor of every trace."""
    acc_a = [x for a, _ in base for x in a]
    acc_b = [x for a, _ in cand for x in a]
    cap_a = [x for _, c in base for x in c]
    cap_b = [x for _, c in cand for x in c]
    n = len(acc_a)
    require(n > 0 and n == len(acc_b), "no paired anchors")
    return {"anchors": n,
            "tokens_per_verify_k5": [1 + sum(acc_a) / n, 1 + sum(acc_b) / n],
            "tokens_per_verify_capped": [1 + sum(cap_a) / n, 1 + sum(cap_b) / n],
            "k5": dn.paired(acc_a, acc_b), "capped": dn.paired(cap_a, cap_b)}


def evaluate(modules: dr.DraftModules, traces: list[Path], overrides: dict | None, output: Path,
             markov_numerics: str = "bf16", limit: int | None = None) -> dict:
    """Base recordings of every trace, then (with ``overrides``) the candidate's."""
    loaded = []
    for path in traces:
        trace = torch.load(path, map_location="cpu", weights_only=True)
        # A w2_convert compact trace stores rows from row_base only: expanded per trace when recorded.
        from w2_convert import expand_main_hidden

        loaded.append((path, [int(t) for t in trace["tokens"].tolist()], trace,
                       int(trace["prefill"])))
    names = [f"{i:02d}-{path.stem}" for i, (path, *_rest) in enumerate(loaded)]
    results: dict[str, dict] = {}
    arms = [("base", None)] + ([("candidate", overrides)] if overrides is not None else [])
    for arm, weights in arms:
        if weights is not None:
            replaced = modules.load_overrides(weights)
            results["replaced"] = replaced
            if markov_numerics != "bf16":
                dn.apply(modules.markov_head_weight(), dn.parse(markov_numerics))
        (output / arm).mkdir(parents=True, exist_ok=True)
        reference = dr.DSparkReference(modules)
        for name, (path, tokens, main_hidden, prefill) in zip(names, loaded):
            steps = dr.record(reference, expand_main_hidden(main_hidden), tokens, prefill, limit)  # one at a time
            packed = dr.pack(steps)
            packed["summary"] = dr.summarize(steps, tokens)
            packed["provenance"] = {"trace": str(path), "arm": arm}
            torch.save(packed, output / arm / f"{name}.pt")
            results.setdefault(name, {"trace": str(path)})[arm] = packed["summary"]
            print(json.dumps({"arm": arm, "trace": name, **packed["summary"]}), flush=True)
    if overrides is not None:
        base, cand = [], []
        for name, (path, tokens, *_rest) in zip(names, loaded):
            a = torch.load(output / "base" / f"{name}.pt", map_location="cpu", weights_only=True)
            b = torch.load(output / "candidate" / f"{name}.pt", map_location="cpu", weights_only=True)
            results[name]["paired"] = dr.paired_summary(a, b, tokens)
            base.append(capped(a, tokens))
            cand.append(capped(b, tokens))
        results["pooled"] = pooled(base, cand)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True, help="dspark_train.py holdout manifest")
    parser.add_argument("--weights", type=Path, help="the candidate (dspark_train.py overrides); none = base only")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--kernel-override", type=Path, help="CPU stand-in for kernel.py (CPU-override)")
    parser.add_argument("--head-numerics", default="fp8:32x32:ue8m0", help="the serving head (H8)")
    parser.add_argument("--markov-numerics", default="bf16")
    parser.add_argument("--limit", type=int, help="anchors per trace (smoke runs)")
    ns = parser.parse_args(argv)

    from official_source import (SOURCE_REVISIONS, Checkpoint, environment, install_gb10_sparse_attention,
                                 load_official, official_args, set_globals)

    manifest = json.loads(ns.holdout.read_text())
    require(manifest.get("kind") == "mirage.d4.dspark-holdout" and manifest.get("traces"),
            "not a hold-out manifest")
    traces = [Path(e["path"]) for e in manifest["traces"]]
    for entry, path in zip(manifest["traces"], traces):
        require(path.exists(), f"{path} is missing")
    longest = max(int(torch.load(p, map_location="cpu", weights_only=True)["tokens"].numel()) for p in traces)
    official, _, provenance = load_official(
        ns.official, kernel_override=ns.kernel_override, verify=ns.kernel_override is None,
        source_revision=SOURCE_REVISIONS[1] if ns.kernel_override is None else
        "dba1be0a40aa45a94ad051997016db3960a90277")
    set_globals(official, torch, world=1, rank=0)
    torch.set_default_dtype(torch.bfloat16)
    if ns.device.startswith("cuda"):
        install_gb10_sparse_attention(official, torch)
    args = official_args(official, ns.official, max_batch_size=1,
                         max_seq_len=1 << max(8, math.ceil(math.log2(longest + 8))), temperature=0.0)
    modules = dr.DraftModules(official, args, ns.device)
    checkpoint = Checkpoint(ns.checkpoint)
    loaded = modules.load(checkpoint)
    numerics = modules.apply_numerics(ns.head_numerics, ns.markov_numerics)
    overrides = None
    if ns.weights is not None:
        overrides = torch.load(ns.weights, map_location="cpu", weights_only=True)
    ns.output.mkdir(parents=True, exist_ok=True)
    results = evaluate(modules, traces, overrides, ns.output, ns.markov_numerics, ns.limit)
    results["provenance"] = json.loads(json.dumps({
        **provenance, "label": "CPU-override" if ns.kernel_override else "official-kernels",
        "device": ns.device, "tensors_loaded": loaded, "environment": environment(torch), "numerics": numerics,
        "holdout": {"path": str(ns.holdout), "sha256": _sha256(ns.holdout), "traces": len(traces)},
        "weights": {"path": str(ns.weights), "sha256": _sha256(ns.weights)} if ns.weights else None,
        "limit": ns.limit,
    }, default=str))
    (ns.output / "summary.json").write_text(json.dumps(results, indent=1))
    if "pooled" in results:
        print(json.dumps(results["pooled"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
