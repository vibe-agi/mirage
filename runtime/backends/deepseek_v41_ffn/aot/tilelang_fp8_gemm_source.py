#!/usr/bin/env python3
"""Generate the CUDA source of the official TileLang fp8_gemm kernel for one (N, K).

TP4 needs wo_b at K = 2,048 (one rank's quarter of the 8,192-wide o_lora); the
admitted wo_b cubin (sources/wo_b.cu) bakes K = 4,096. The decode and prefill do
not need the cubin (both run the bit-exact FP8 twins, which take K at run time);
the cubin is the independent reference for the twins' K = 2,048 gate and the
MIRAGE_V41_AOT_FP8_GEMM fallback.

The generator first regenerates the admitted shape (wo_b, N = 5,120, K = 4,096)
and requires it to equal sources/wo_b.cu byte for byte, so the pipeline is the
one that produced the frozen sources; only then it writes the requested shape.

Run (main session, a host with TileLang 0.1.12 from the SHA-pinned wheel and the
official inference/kernel.py; TileLang's JIT may need a visible sm_121 GPU):
  python3 aot/tilelang_fp8_gemm_source.py --kernel-py OFFICIAL/inference/kernel.py \
      --frozen aot/sources/wo_b.cu --n 5120 --k 2048 --output aot/sources/wo_b_k2048.cu
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
from pathlib import Path


def load_official(path: Path):
    spec = importlib.util.spec_from_file_location("official_kernel", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_of(kernel_module, n: int, k: int) -> str:
    import tilelang  # noqa: F401  (the pinned 0.1.12)

    # model.py's linear(): fp8_gemm(x, s, weight, weight.scale, scale_dtype=float8_e8m0fnu,
    # block_size=fp8_block_size = 32) -> fp8_gemm_kernel(N, K, block_size=32, scale_dtype=FE8M0).
    kernel = kernel_module.fp8_gemm_kernel(n, k, block_size=32, scale_dtype=kernel_module.FE8M0)
    return kernel.get_kernel_source()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kernel-py", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True, help="sources/wo_b.cu (K = 4,096)")
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    official = load_official(args.kernel_py)
    regenerated = source_of(official, 5120, 4096)
    frozen = args.frozen.read_text()
    if regenerated != frozen:
        raise SystemExit("regenerated wo_b (5120 x 4096) differs from the frozen source: wrong toolchain")
    text = source_of(official, args.n, args.k)
    args.output.write_text(text)
    print(f"{args.output}: {len(text.encode())} bytes, sha256 {hashlib.sha256(text.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
