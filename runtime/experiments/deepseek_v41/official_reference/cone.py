"""Cone-equivalence harness for exact decoder-cone skipping (CED, design section 3.4).

Claim: decoder layers after the last KV source S (S = 20; layers 21..39) have no
cross-token state except their window rings, their Indexers own no keys, and S reads only
its own input.  So for target rows T (the final prompt row, checkpoints), layer d > S
needs its outputs only at the rows ``out[d]`` and full calls only at ``full[d]``:

    out[last] = T
    full[d]   = union over r in out[d] of [r - window + 1, r]   (its ring's rows)
    out[d-1]  = full[d]
    layer S:   full calls at out[S] = full[S + 1]; every other row only writes its state
               (window slot, index key, compressed row: "projection only")
    layers < S: every row.

``plan`` computes the row sets; ``reference.py --cone T1,T2`` runs them; ``compare`` checks
a cone run against a full run of the same schedule: every recorded output row of every
layer at the rows in ``out`` (hidden, routes, indices, window KV, ...), layer S's
compressed/index-key rows at every row, and the final logits at the targets, bit for bit.
Usage:  cone.py FULL_RUN CONE_RUN   (exit 0 when equivalent)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def plan(
    targets: list[int], positions: int, *, n_layers: int, source: int, window: int
) -> dict[int, dict]:
    """Per layer: {"full": sorted rows with full calls, "project": rows, "out": rows}."""
    if not targets or not all(0 <= t < positions for t in targets):
        raise ValueError("targets must lie inside the schedule")
    everything = set(range(positions))
    out = set(targets)
    result: dict[int, dict] = {}
    for layer in range(n_layers - 1, source, -1):
        full = {q for r in out for q in range(max(0, r - window + 1), r + 1)}
        result[layer] = {"full": sorted(full), "project": [], "out": sorted(out)}
        out = full
    result[source] = {
        "full": sorted(out),
        "project": sorted(everything - out),
        "out": sorted(out),
    }
    for layer in range(source):
        result[layer] = {
            "full": sorted(everything),
            "project": [],
            "out": sorted(everything),
        }
    return result


def row_layer_count(result: dict) -> int:
    return sum(len(v["full"]) for v in result.values())


def _positions(root: Path, layer: int) -> list[int]:
    import numpy as np

    data = (root / "layers" / f"L{layer:02d}" / "positions.bin").read_bytes()
    return np.frombuffer(data, np.int64).tolist()


def compare(full_root: Path, cone_root: Path) -> dict:
    a = json.loads((full_root / "receipt.json").read_text())
    b = json.loads((cone_root / "receipt.json").read_text())
    cone = b["cone"]
    report, ok = {"targets": cone["targets"], "layers": {}}, True
    for key, meta in sorted(b["roles"].items()):
        if meta["kind"] != "row_sha256":
            continue
        layer_text, role = key.split("/")
        layer = int(layer_text[1:])
        rows_b = _positions(cone_root, layer)
        rows_a = _positions(full_root, layer)
        index_a = {p: i for i, p in enumerate(rows_a)}
        wanted = set(cone["plan"][str(layer)]["out"])
        da = (full_root / "layers" / key).read_bytes()
        db = (cone_root / "layers" / key).read_bytes()
        per_step = len(db) // 32 != len(rows_b)
        if per_step:
            continue  # per-call roles (compressed_kv, index_k) are checked through state
        bad = [
            p
            for i, p in enumerate(rows_b)
            if p in wanted
            and db[32 * i : 32 * i + 32] != da[32 * index_a[p] : 32 * index_a[p] + 32]
        ]
        report["layers"].setdefault(layer_text, {})[role] = {
            "checked": len(wanted & set(rows_b)),
            "differing": bad[:10],
        }
        ok = ok and not bad
    for path in sorted((cone_root / "final").glob("*.logits.bin")):
        other = full_root / "final" / path.name
        same = other.exists() and other.read_bytes() == path.read_bytes()
        report.setdefault("logits", {})[path.name] = same
        ok = ok and same
    source = str(cone["source"])
    for name in ("attn.compress_kv_cache", "attn.indexer.k_cache"):
        pa = full_root / "state" / f"L{int(source):02d}" / f"{name}.bin"
        pb = cone_root / "state" / f"L{int(source):02d}" / f"{name}.bin"
        same = pa.exists() and pb.exists() and pa.read_bytes() == pb.read_bytes()
        report.setdefault("source_state", {})[name] = same
        ok = ok and same
    report["row_layers"] = {
        "full_run": a.get("row_layers"),
        "cone_run": b.get("row_layers"),
    }
    report["equivalent"] = bool(ok)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("full", type=Path)
    parser.add_argument("cone", type=Path)
    args = parser.parse_args()
    report = compare(args.full, args.cone)
    print(json.dumps(report, indent=1, sort_keys=True))
    raise SystemExit(0 if report["equivalent"] else 1)


if __name__ == "__main__":
    main()
