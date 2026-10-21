"""Compare two reference.py outputs row by row and report first divergences.

Uses: run-to-run determinism, R-idx vs official einsum, index-k policies, segment
chaining, or a Mirage dump written in the same layout (layers/Lxx/<role>.sha256 per-row
SHA-256, layers/Lxx/<role>.bin rows, final/*.logits.bin).  Exit status 0 only when both
traces declare the same tensor-parallel world (receipt ``world``; absent = 2, the TP2
traces written before world N) and every common role, logits file and greedy id match.

Per-rank roles are named ``rank{r}_<role>`` (``ranks`` in the receipt lists the ranks a
trace holds: all N for the emulated reference, possibly one for a native rank's dump);
only roles present in both traces are compared, and ``roles_only_in_a/b`` list the rest.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load(root: Path) -> dict:
    return json.loads((root / "receipt.json").read_text())


def compare_digests(a: bytes, b: bytes) -> dict:
    rows = min(len(a), len(b)) // 32
    equal = [a[32 * i : 32 * i + 32] == b[32 * i : 32 * i + 32] for i in range(rows)]
    first = next((i for i, same in enumerate(equal) if not same), None)
    return {
        "rows": rows,
        "equal_rows": int(sum(equal)),
        "first_mismatch_row": first,
        "row_count_differs": len(a) != len(b),
    }


def world(receipt: dict) -> int:
    return int(receipt.get("world", 2))


def compare(a_root: Path, b_root: Path) -> dict:
    ra, rb = load(a_root), load(b_root)
    keys = ("prompt_mode", "index_k_policy", "indexer_score", "ranks")
    roles_a, roles_b = set(ra.get("roles", {})), set(rb.get("roles", {}))
    report = {
        "a": {k: ra.get(k) for k in keys},
        "b": {k: rb.get(k) for k in keys},
        "world": [world(ra), world(rb)],
        "same_world": world(ra) == world(rb),
        "roles_only_in_a": sorted(roles_a - roles_b),
        "roles_only_in_b": sorted(roles_b - roles_a),
        "same_tokens": ra.get("tokens_sha256") == rb.get("tokens_sha256"),
        "same_rows": ra.get("row_positions") == rb.get("row_positions"),
        "generated": [ra.get("generated"), rb.get("generated")],
        "roles": {},
        "logits": {},
    }
    base = ra.get("row_positions", [0, 0])[0]
    ok = (
        report["same_world"]
        and report["same_tokens"]
        and report["generated"][0] == report["generated"][1]
    )
    for key, meta in sorted(ra.get("roles", {}).items()):
        if meta["kind"] != "row_sha256" or key not in rb.get("roles", {}):
            continue
        result = compare_digests(
            (a_root / "layers" / key).read_bytes(),
            (b_root / "layers" / key).read_bytes(),
        )
        if result["first_mismatch_row"] is not None:
            result["first_mismatch_position"] = base + result["first_mismatch_row"]
        report["roles"][key] = result
        ok = (
            ok
            and result["equal_rows"] == result["rows"]
            and not result["row_count_differs"]
        )
    for path in sorted((a_root / "final").glob("*.logits.bin")):
        other = b_root / "final" / path.name
        if not other.exists():
            continue
        x = np.frombuffer(path.read_bytes(), np.float32)
        y = np.frombuffer(other.read_bytes(), np.float32)
        top = np.argsort(-x)[:2]
        report["logits"][path.name] = {
            "bit_equal": x.tobytes() == y.tobytes(),
            "max_abs": float(np.max(np.abs(x - y))) if len(x) == len(y) else None,
            "argmax": [int(np.argmax(x)), int(np.argmax(y))],
            "a_top2_margin": float(x[top[0]] - x[top[1]]) if len(x) > 1 else None,
        }
        ok = ok and report["logits"][path.name]["bit_equal"]
    report["all_equal"] = bool(ok)
    by_layer: dict[str, list[str]] = {}
    for key, result in report["roles"].items():
        if result["equal_rows"] != result["rows"] or result["row_count_differs"]:
            layer, role = key.split("/")
            by_layer.setdefault(layer, []).append(role)
    report["mismatching_roles_by_layer"] = by_layer
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--json", type=Path, help="write the full report here")
    args = parser.parse_args()
    report = compare(args.a, args.b)
    if args.json:
        args.json.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    summary = {
        "all_equal": report["all_equal"],
        "world": report["world"],
        "generated": report["generated"],
        "mismatching_roles_by_layer": dict(
            list(report["mismatching_roles_by_layer"].items())[:8]
        ),
        "logits": {
            k: {kk: v[kk] for kk in ("bit_equal", "max_abs", "argmax")}
            for k, v in report["logits"].items()
        },
    }
    print(json.dumps(summary, sort_keys=True))
    raise SystemExit(0 if report["all_equal"] else 1)


if __name__ == "__main__":
    main()
