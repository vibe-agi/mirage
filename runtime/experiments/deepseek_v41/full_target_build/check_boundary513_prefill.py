"""Compare the bounded 513-position native run against its pinned TP2 Oracle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import check_aligned_prefill as aligned

EVIDENCE = Path(__file__).resolve().parents[4] / "reports/deepseek-v41-flash-admission-20260919"
sys.path.insert(0, str(EVIDENCE))
import official_boundary513_tp2_oracle as boundary  # noqa: E402

BOUNDARY_SHA256 = "82a8e286210a27faf0541618be8a586dc62027b6415157599d5ac56576a40abf"


def setup() -> None:
    if hashlib.sha256(Path(boundary.__file__).read_bytes()).hexdigest() != BOUNDARY_SHA256:
        raise ValueError("position-512 Oracle wrapper SHA changed")
    boundary.CONTROLS = boundary.base.CONTROLS
    boundary.ROUTED_SHA256 = boundary.base.ROUTED_SHA256
    aligned.oracle = boundary
    aligned.adapter.LIMIT = 513


def self_test() -> None:
    setup()
    chunks = boundary.chunks(512, [671] * 513)
    execution = {
        "tokens": [671] * 513, "prefill_tokens": 512, "decode_tokens": 1,
        "numeric_qualified": False, "kv_trace_rows": 655,
        "reset_requires_zero_expert_io": False,
        "reset_expert_io_bytes": len(chunks) * 4096,
        "steps": [
            {"pass": p, "position": start, "tokens": end - begin,
             "elapsed_ns": 1, "faults": p * len(chunks) + i + 1,
             "filesystem_bytes": (p * len(chunks) + i + 1) * 4096}
            for p in (0, 1) for i, (start, begin, end) in enumerate(chunks)
        ],
    }
    assert aligned.execution_schedule(execution) == chunks
    print("position-512 checker: frozen wrapper and complete cold/reset schedule pass")


def main() -> None:
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    args = parser.parse_args()
    setup()
    result = aligned.run(args.capture, args.reference)
    with args.output.open("xb") as stream:
        stream.write(aligned.canonical(result))
    print(json.dumps({key: result.get(key) for key in (
        "all_reset_outputs_bit_exact", "bit_exact_artifacts",
        "total_artifacts", "boundary_exact_artifacts", "differences")}, sort_keys=True))


if __name__ == "__main__":
    main()
