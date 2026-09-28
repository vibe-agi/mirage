"""Validate bounded prepared/captured bytes and emit the native probe stdin.

Offline only. No CUDA imports, numeric recomputation, weight read by Runtime,
or second Oracle. Nothing is emitted before the complete admission succeeds.
"""
import argparse
from pathlib import Path
import sys
import embed
import oracle


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--oracle", type=Path, required=True)
    p.add_argument("--oracle-sha256", required=True)
    a = p.parse_args()
    try:
        capture, artifacts, _ = embed.capture(a.oracle, a.oracle_sha256)
        _, blocks, inputs = oracle.load_inputs(a.inputs, capture["inputs_sha256"])
        payloads = [inputs["hidden.bf16.raw"], inputs["routes.i32.raw"], inputs["weights.f32.raw"], *blocks]
        payloads += [artifacts[name] for name in ("input.fp8.raw", "input-scale.f32.raw", "gate-up-rows.bf16.raw",
            "activation-rows.fp8.raw", "activation-scale-rows.i32.raw", "route-rows.bf16.raw", "expected.bf16.raw")]
        for raw in payloads:
            sys.stdout.buffer.write(raw)
        sys.stdout.buffer.flush()
    except (OSError, ValueError, KeyError, TypeError, oracle.prep.MirageError) as error:
        p.exit(1, f"Qwen replay input rejected: {error}\n")


if __name__ == "__main__":
    main()
