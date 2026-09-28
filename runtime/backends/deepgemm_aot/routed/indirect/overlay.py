"""Reuse the admitted Qwen producer-address overlay for GLM grouped Experts."""
from __future__ import annotations

import argparse
import difflib
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
BASE_PATH = REPO / "runtime/backends/qwen3_moe_resident/routed/indirect/overlay.py"
BASE_SHA256 = "8194ffa1d9b3b52a5d823c4179370234a9ea6b7b94ec647d580a9ba30318f88d"

spec = importlib.util.spec_from_file_location("mirage_qwen_indirect_overlay", BASE_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot load admitted Qwen indirect overlay")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

require = base.require
digest = base.digest
regular = base.regular
write_new = base.write_new
SOURCE_SHA = base.SOURCE_SHA
SCHEDULER_SHA = base.SCHEDULER_SHA
TMA_COPY_SHA = base.TMA_COPY_SHA
DEEPGEMM_REVISION = base.DEEPGEMM_REVISION
VLLM_REVISION = base.VLLM_REVISION


def transform(raw: bytes) -> tuple[bytes, dict[str, object], bytes]:
    require(digest(regular(BASE_PATH)) == BASE_SHA256, "admitted Qwen overlay source differs")
    candidate, record, _ = base.transform(raw)
    text = candidate.decode()

    def replace(old: str, new: str) -> None:
        nonlocal text
        require(text.count(old) == 1, "GLM overlay anchor is not unique")
        text = text.replace(old, new, 1)

    replace("kNumGroups == 128,", "kNumGroups == 256,")
    replace(
        "(SHAPE_N == 1536 and SHAPE_K == 2048) or (SHAPE_N == 2048 and SHAPE_K == 768)",
        "(SHAPE_N == 4096 and SHAPE_K == 6144) or (SHAPE_N == 6144 and SHAPE_K == 2048)",
    )
    replace("admitted Qwen projections", "admitted GLM projections")
    require(text.count("#pragma once") == 1, "overlaid DeepGEMM source boundary differs")
    modified_source = "#pragma once" + text.split("#pragma once", 1)[1]
    patch = "".join(
        difflib.unified_diff(
            raw.decode().splitlines(True),
            modified_source.splitlines(True),
            fromfile="installed/sm120_fp8_fp4_gemm_1d1d.cuh",
            tofile="overlay/mirage_glm_sm120_indirect_fp8_gemm.cuh",
        )
    ).encode()
    record = dict(record)
    record.update(
        overlay_sha256=digest(text.encode()),
        base_qwen_overlay_sha256=BASE_SHA256,
        admitted_model_family="glm-moe-dsa-fp8",
        changes=[*record["changes"], "admit256-group GLM w13/w2 shapes"],
    )
    return text.encode(), record, patch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        source = regular(args.source)
        output, record, _ = transform(source)
        require(not args.output.exists(), "output already exists")
        require(regular(args.source) == source, "installed source changed during overlay")
        write_new(args.output, output)
        print(record)
    except (OSError, ValueError, base.MirageError) as error:
        parser.exit(1, f"GLM indirect overlay rejected: {error}\n")


if __name__ == "__main__":
    main()
