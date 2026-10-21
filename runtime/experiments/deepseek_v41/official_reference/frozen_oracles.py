"""Compare a reference.py output with the frozen V4.1 bring-up Oracles, byte for byte.

Frozen Oracles (real TP2 over NCCL on Head + Worker, official_full_position0_tp2_oracle.py
and its aligned-C16 wrappers in reports/deepseek-v41-flash-admission-20260919):

  position0     token 19923 at position 0: final_hidden_bf16 (normalised), logits_fp32,
                greedy_i64, per-layer selected Experts (receipt).
                reference.py ... --tokens 19923
  generation16  17 teacher-forced tokens (671, 4787, then the 15 fed-back greedy ids),
                streaming: final_hidden_bf16 of every row, greedy_sequence_i64 (argmax of
                every row), greedy_i64, logits_fp32 (last row) and per-layer routes.  The
                driver ran --all-greedy, i.e. ONE ParallelHead GEMM over all 17 rows (M = 17);
                the decode path's M = 1 logits are compared too and reported separately.
                reference.py ... --tokens-file TOKENS --all-logits --batched-head
  p513          32 aligned-C16 chunks + one decode step at position 512 (per-chunk
                position-N/ directories: layer inputs/outputs, routes, attention KV, Engram
                KV/hashes, final hidden, logits of every row).
                reference.py ... --prompt-mode aligned-c16 --all-logits --dump-layers all
Every frozen Oracle is TP2: the output must be a ``--world 2`` run (receipt ``world``).
Exit status 0 only if every frozen artifact is reproduced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read(path: Path) -> bytes:
    return path.read_bytes()


class Report:
    def __init__(self):
        self.items: dict[str, dict] = {}

    def check(self, name: str, ok: bool, **detail) -> None:
        self.items[name] = {"equal": bool(ok), **detail}

    def ok(self) -> bool:
        return bool(self.items) and all(
            v["equal"] for k, v in self.items.items() if not k.startswith("info:")
        )


def tp2_report(outputs: list[Path]) -> Report:
    """A report whose first check is that every output was computed at world 2."""
    report = Report()
    worlds = [json.loads(read(o / "receipt.json")).get("world") for o in outputs]
    report.check("world", all(w == 2 for w in worlds), worlds=worlds)
    return report


def route_rows(output: Path, layer: int) -> np.ndarray:
    data = read(output / "layers" / f"L{layer:02d}" / "route_ids.bin")
    return np.frombuffer(data, np.int32).reshape(-1, 6)


def final(output: Path, key: str, role: str) -> bytes:
    return read(output / "final" / f"{key}.{role}.bin")


def logits_detail(a: bytes, b: bytes) -> dict:
    x, y = np.frombuffer(a, np.float32), np.frombuffer(b, np.float32)
    if x.shape != y.shape:
        return {"shape": [len(x), len(y)]}
    diff = x != y
    return {
        "differing": int(diff.sum()),
        "max_abs": float(np.abs(x - y).max()),
        "argmax": [int(x.argmax()), int(y.argmax())],
    }


def position0(frozen: Path, output: Path) -> Report:
    report = tp2_report([output])
    receipt = json.loads(read(frozen / "receipt.json"))
    mine = json.loads(read(output / "receipt.json"))
    for name, role in (
        ("final_hidden_bf16.bin", "norm"),
        ("logits_fp32.bin", "logits"),
    ):
        a, b = read(frozen / name), final(output, "step-00000", role)
        detail = logits_detail(a, b) if role == "logits" else {}
        report.check(
            name, a == b, frozen_sha256=sha(a), reference_sha256=sha(b), **detail
        )
    greedy = int(np.frombuffer(read(frozen / "greedy_i64.bin"), np.int64)[0])
    report.check(
        "greedy_i64.bin",
        greedy == mine["generated"][0],
        frozen=greedy,
        reference=mine["generated"][0],
    )
    for node in receipt["runtime"]["nodes"]:
        bad = [
            layer
            for layer, experts in node["selected_experts"].items()
            if sorted(set(route_rows(output, int(layer)).flatten().tolist())) != experts
        ]
        report.check(
            f"selected_experts_rank{node['rank']}", not bad, differing_layers=bad
        )
    return report


def generation16(frozen: Path, output: Path) -> Report:
    report = tp2_report([output])
    receipt = json.loads(read(frozen / "receipt.json"))
    mine = json.loads(read(output / "receipt.json"))
    tokens = receipt["token_ids"]
    rows = len(tokens)
    require_tokens = json.loads(read(output / "tokens.json"))["prompt"]
    report.check("token_ids", require_tokens == tokens)
    keys = [f"prompt-{p:07d}" for p in range(rows - 1)] + ["step-00000"]
    hidden = b"".join(final(output, key, "norm") for key in keys)
    a = read(frozen / "final_hidden_bf16.bin")
    per_row = [
        a[i * 10240 : (i + 1) * 10240] == hidden[i * 10240 : (i + 1) * 10240]
        for i in range(rows)
    ]
    report.check(
        "final_hidden_bf16.bin",
        a == hidden,
        equal_rows=sum(per_row),
        first_mismatch=next((i for i, s in enumerate(per_row) if not s), None),
    )
    greedy = np.frombuffer(read(frozen / "greedy_sequence_i64.bin"), np.int64).tolist()
    forced = [row["argmax"] for row in mine["steps"][0].get("teacher_forced", [])]
    decode_greedy = forced + [mine["generated"][0]]
    report.check(
        "greedy_sequence_i64.bin (decode-path M=1 argmax)",
        greedy == decode_greedy,
        frozen=greedy,
        reference=decode_greedy,
    )
    frozen_logits = read(frozen / "logits_fp32.bin")
    batched = output / "final" / "batched-head.logits.bin"
    if batched.exists():
        data = read(batched)
        last = data[(rows - 1) * len(frozen_logits) : rows * len(frozen_logits)]
        report.check(
            "logits_fp32.bin (frozen batched M=17 head)",
            last == frozen_logits,
            **logits_detail(frozen_logits, last),
        )
        batched_greedy = (
            np.frombuffer(data, np.float32).reshape(rows, -1).argmax(1).tolist()
        )
        report.check(
            "greedy_sequence_i64.bin (batched head argmax)", batched_greedy == greedy
        )
    m1 = final(output, "step-00000", "logits")
    report.check(
        "info: last-row logits, decode-path M=1 head vs frozen M=17",
        m1 == frozen_logits,
        **logits_detail(frozen_logits, m1),
    )
    for node in receipt["runtime"]["nodes"]:
        bad = [
            layer
            for layer, routes in node["routes"].items()
            if route_rows(output, int(layer)).tolist() != routes
        ]
        report.check(f"routes_rank{node['rank']}", not bad, differing_layers=bad[:10])
    return report


def ragged(output: Path, layer: int, role: str, dtype) -> list:
    directory = output / "layers" / f"L{layer:02d}"
    data = np.frombuffer(read(directory / f"{role}.bin"), dtype)
    offsets = np.frombuffer(read(directory / f"{role}.offsets.bin"), np.int64)
    return [data[offsets[i] : offsets[i + 1]] for i in range(len(offsets) - 1)]


def p513(frozen: Path, outputs: list[Path]) -> Report:
    """Frozen per-chunk directories vs the reference's per-layer rows (one run, or chained
    layer segments: each layer is read from the output that ran it)."""
    report = tp2_report(outputs)
    receipt = json.loads(read(frozen / "receipt.json"))
    report.check(
        "token_ids",
        json.loads(read(outputs[0] / "tokens.json"))["prompt"] == receipt["token_ids"],
    )
    layers = 40
    width = 4 * 5120 * 2

    def owner(layer: int) -> Path:
        found = [
            o
            for o in outputs
            if (o / "layers" / f"L{layer:02d}" / "hidden_in.bin").exists()
        ]
        if len(found) != 1:
            raise ValueError(f"layer {layer} dumped by {len(found)} outputs")
        return found[0]

    rows = {
        role: [
            read(owner(x) / "layers" / f"L{x:02d}" / f"{role}.bin")
            for x in range(layers)
        ]
        for role in ("hidden_in", "hidden_out")
    }
    routes = [route_rows(owner(x), x) for x in range(layers)]
    kv = [ragged(owner(x), x, "attention_kv", np.uint16) for x in range(layers)]
    engram = {
        x: read(owner(x) / "layers" / f"L{x:02d}" / "engram_kv.bin") for x in (1, 14)
    }
    output = next(o for o in outputs if list((o / "final").glob("row-*.norm.bin")))
    for chunk in receipt["continuation"]["chunks"]:
        start, count = chunk["start_position"], chunk["tokens"]
        directory = frozen / chunk["directory"]
        name = chunk["directory"]
        expected_in = b"".join(
            rows["hidden_in"][x][start * width : (start + count) * width]
            for x in range(layers)
        )
        expected_out = b"".join(
            rows["hidden_out"][x][start * width : (start + count) * width]
            for x in range(layers)
        )
        report.check(
            f"{name}/layer_input_bf16.bin",
            read(directory / "layer_input_bf16.bin") == expected_in,
        )
        report.check(
            f"{name}/layer_hidden_bf16.bin",
            read(directory / "layer_hidden_bf16.bin") == expected_out,
        )
        expected_routes = b"".join(
            routes[x][start : start + count].tobytes() for x in range(layers)
        )
        report.check(
            f"{name}/layer_route_ids_i32.bin",
            read(directory / "layer_route_ids_i32.bin") == expected_routes,
        )
        frozen_kv = np.frombuffer(
            read(directory / "layer_attention_kv_bf16.bin"), np.uint16
        )
        frozen_kv = frozen_kv.reshape(layers, -1, 512)
        bad = []
        for x, kv_rows in enumerate(chunk["attention_kv_rows"]):
            value = kv[x][start].reshape(-1, 512)
            if value.shape[0] != kv_rows or not np.array_equal(
                frozen_kv[x, :kv_rows], value
            ):
                bad.append(x)
        report.check(
            f"{name}/layer_attention_kv_bf16.bin", not bad, differing_layers=bad
        )
        for layer in (1, 14):
            row = 25600 * 2
            got = engram[layer][start * row : (start + count) * row]
            report.check(
                f"{name}/engram_kv_layer{layer}_bf16.bin",
                read(directory / f"engram_kv_layer{layer}_bf16.bin") == got,
            )
        for part in ("final_hidden_bf16.bin", "logits_all_fp32.bin"):
            role = "norm" if part.startswith("final") else "logits"
            got = b"".join(
                final(output, f"row-{p:07d}", role) for p in range(start, start + count)
            )
            report.check(f"{name}/{part}", read(directory / part) == got)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("kind", choices=("position0", "generation16", "p513"))
    parser.add_argument("frozen", type=Path, help="frozen Oracle directory")
    parser.add_argument(
        "output",
        type=Path,
        nargs="+",
        help="reference.py output directory (p513: all chained segments)",
    )
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.kind == "p513":
        report = p513(args.frozen, args.output)
    else:
        report = {"position0": position0, "generation16": generation16}[args.kind](
            args.frozen, args.output[0]
        )
    result = {
        "kind": args.kind,
        "all_frozen_artifacts_equal": report.ok(),
        "checks": report.items,
    }
    text = json.dumps(result, indent=1, sort_keys=True)
    if args.json:
        args.json.write_text(text + "\n")
    print(text)
    raise SystemExit(0 if report.ok() else 1)


if __name__ == "__main__":
    main()
