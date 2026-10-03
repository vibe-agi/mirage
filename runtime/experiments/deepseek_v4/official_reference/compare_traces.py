"""Compare two reference.py outputs row by row and report first divergences.

Typical uses: prefill-vs-stepwise official diagnostics, run-to-run
determinism, TP1-vs-TP2 official, or a Mirage dump written in the same layout
(layers/Lxx/<role>.sha256 per-row SHA-256 and layers/Lxx/<role>.bin rows).
Exit status 0 only when every common role, logits file and greedy id match.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DTYPES = {"bfloat16": np.uint16, "float32": np.uint32, "int32": np.int32, "int64": np.int64}


def load(root: Path) -> dict:
    return json.loads((root / "receipt.json").read_text())


def compare_digests(a: bytes, b: bytes) -> dict:
    rows = min(len(a), len(b)) // 32
    equal = [a[32 * i:32 * i + 32] == b[32 * i:32 * i + 32] for i in range(rows)]
    first = next((i for i, same in enumerate(equal) if not same), None)
    return {"rows": rows, "equal_rows": int(sum(equal)), "first_mismatch_row": first,
            "row_count_differs": len(a) != len(b)}


def compare_rows(a: bytes, b: bytes, meta: dict) -> dict:
    dtype = DTYPES.get(meta.get("dtype"), np.uint8)
    shape = meta.get("shape") or [len(a)]
    if meta.get("kind") == "canonical_index_rows":
        x, y = np.frombuffer(a, np.int32), np.frombuffer(b, np.int32)
        rows, first, at_a, at_b, equal = 0, None, 0, 0, 0
        while at_a < len(x) and at_b < len(y):
            la = 2 + int(x[at_a]) + int(x[at_a + 1])
            lb = 2 + int(y[at_b]) + int(y[at_b + 1])
            same = la == lb and np.array_equal(x[at_a:at_a + la], y[at_b:at_b + lb])
            equal += same
            if not same and first is None:
                first = rows
            rows += 1
            at_a += la
            at_b += lb
        return {"rows": rows, "equal_rows": equal, "first_mismatch_row": first}
    x, y = np.frombuffer(a, dtype), np.frombuffer(b, dtype)
    width = int(np.prod(shape[1:])) if len(shape) > 1 else 1
    rows = min(len(x), len(y)) // max(width, 1)
    x2, y2 = x[:rows * width].reshape(rows, -1), y[:rows * width].reshape(rows, -1)
    same = (x2 == y2).all(axis=1)
    first = int(np.argmin(same)) if not same.all() else None
    return {"rows": rows, "equal_rows": int(same.sum()), "first_mismatch_row": first,
            "row_count_differs": len(x) != len(y)}


def compare_harness(a: Path, b: Path) -> None:
    """Role-by-role SHA-256 of position-N directories (frozen Oracle layout)."""
    report, ok = {}, True
    for directory in sorted(a.glob("position-*")):
        other = b / directory.name
        if not other.is_dir():
            continue
        roles = {}
        receipt_a = {r["role"]: r["sha256"] for r in load(directory)["artifacts"]}
        receipt_b = {r["role"]: r["sha256"] for r in load(other)["artifacts"]}
        for role in sorted(set(receipt_a) & set(receipt_b)):
            roles[role] = receipt_a[role] == receipt_b[role]
            ok = ok and roles[role]
        report[directory.name] = {"equal": sorted(k for k, v in roles.items() if v),
                                  "differ": sorted(k for k, v in roles.items() if not v),
                                  "only_a": sorted(set(receipt_a) - set(receipt_b)),
                                  "only_b": sorted(set(receipt_b) - set(receipt_a))}
    print(json.dumps({"all_common_roles_equal": ok, "positions": report}, indent=1,
                     sort_keys=True))
    raise SystemExit(0 if ok and report else 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--json", type=Path, help="write the full report here")
    parser.add_argument("--harness", action="store_true",
                        help="compare position-N Oracle directories (e.g. frozen WO sequences)")
    args = parser.parse_args()
    if args.harness:
        compare_harness(args.a, args.b)
    ra, rb = load(args.a), load(args.b)
    report = {"a": {k: ra.get(k) for k in ("contract", "prompt_mode", "engine", "world")},
              "b": {k: rb.get(k) for k in ("contract", "prompt_mode", "engine", "world")},
              "same_tokens": ra.get("tokens_sha256") == rb.get("tokens_sha256"),
              "same_rows": ra.get("row_positions") == rb.get("row_positions"),
              "generated": [ra.get("generated"), rb.get("generated")], "roles": {}, "logits": {}}
    base = ra.get("row_positions", [0, 0])[0]
    ok = report["same_tokens"] and report["generated"][0] == report["generated"][1]
    for key, meta in sorted(ra.get("roles", {}).items()):
        if key not in rb.get("roles", {}):
            continue
        pa, pb = args.a / "layers" / key, args.b / "layers" / key
        if meta["kind"] == "row_sha256":
            result = compare_digests(pa.read_bytes(), pb.read_bytes())
        else:
            result = compare_rows(pa.read_bytes(), pb.read_bytes(), meta)
        if result["first_mismatch_row"] is not None and meta.get("kind") != "rows":
            result["first_mismatch_position"] = base + result["first_mismatch_row"]
        report["roles"][key] = result
        ok = ok and result["equal_rows"] == result["rows"] and not result.get("row_count_differs")
    for path in sorted((args.a / "final").glob("*.logits.bin")):
        other = args.b / "final" / path.name
        if not other.exists():
            continue
        x = np.frombuffer(path.read_bytes(), np.float32)
        y = np.frombuffer(other.read_bytes(), np.float32)
        top = np.argsort(-x)[:2]
        report["logits"][path.name] = {
            "bit_equal": x.tobytes() == y.tobytes(),
            "max_abs": float(np.max(np.abs(x - y))) if len(x) == len(y) else None,
            "argmax": [int(np.argmax(x)), int(np.argmax(y))],
            "a_top2_margin": float(x[top[0]] - x[top[1]])}
        ok = ok and report["logits"][path.name]["bit_equal"]
    report["all_equal"] = bool(ok)
    first_layer = {}
    for key, result in report["roles"].items():
        if result["equal_rows"] != result["rows"]:
            layer = key.split("/")[0]
            first_layer.setdefault(layer, []).append(key.split("/")[1])
    report["mismatching_roles_by_layer"] = first_layer
    text = json.dumps(report, indent=1, sort_keys=True)
    if args.json:
        args.json.write_text(text + "\n")
    summary = {"all_equal": report["all_equal"], "generated": report["generated"],
               "mismatching_roles_by_layer": dict(list(first_layer.items())[:8]),
               "logits": {k: {kk: v[kk] for kk in ("bit_equal", "max_abs", "argmax")}
                          for k, v in report["logits"].items()}}
    print(json.dumps(summary, sort_keys=True))
    raise SystemExit(0 if report["all_equal"] else 1)


if __name__ == "__main__":
    main()
