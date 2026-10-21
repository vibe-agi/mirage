# TP4 shapes of the admitted AOT kernels (module M3)

The TileLang `fp8_gemm_kernel(N, K)` cubins bake N and K into the source: K sets the
K-block loop and the A/B row strides, N only the C row stride (and the grid). At
M = 1 (every rank-local decode launch) the C row stride is never used, so a cubin
runs a smaller N through its grid; a different K needs a different cubin. The
`act_quant` cubins bake their column count as the row stride (unused at M = 1).

| Kernel | TP2 shape (N x K) | TP4 shape | Decode at TP4 | Prefill at TP4 | AOT cubin |
| --- | --- | --- | --- | --- | --- |
| q_b (wq_b) | 16,384 x 1,280 | 8,192 x 1,280 (16 heads) | FP8 M=1 twin (new case 8192 x 1280) | `fp8_gemm_rows` twin (runtime N, K) | reused: grid 64 tiles (`MIRAGE_V41_AOT_FP8_GEMM`) |
| index_q (indexer wq_b) | 2,048 x 1,280 | 1,024 x 1,280 (8 index heads) | FP8 M=1 twin (new case 1024 x 1280) | `fp8_gemm_rows` per rank share | reused: grid 8 tiles |
| wo_b | 5,120 x 4,096 | 5,120 x 2,048 (K quarter) | FP8 M=1 twin (new case 5120 x 2048) | `fp8_gemm_rows` (k = 2,048) | **new shape, not generated**: TP4 refuses the K = 4,096 cubin (fails closed with `MIRAGE_V41_AOT_FP8_GEMM`) |
| quant_o_lora (act_quant) | 1 x 4,096 | 1 x 2,048 | `mirage_v41_act_quant` twin (columns at run time); cubin at M = 1 with 64 groups | twin (the cubin's row stride is 4,096) | reused at M = 1 only |
| q_a, kv, compressors, indexer wk, Engram wkv | unchanged (replicated) | unchanged | unchanged | unchanged | unchanged |
| shared_up / shared_down (FFN, M4) | see module M4 | 576 x 5120 / 1280 x 2304 | twin (M4) | M4 | M4 |
| csa2 (sparse_attn, 16 heads per launch) | 2 launches per rank | 1 launch per rank | twin, one 16-head group | per-(query, chunk) twin, 1 chunk | reused (head count is per launch) |

The FP8 twin's per-column arithmetic does not depend on N or K beyond the number of
K blocks (cuda/fp8_gemv_m1.cu), and the official kernel at K = 2,048 runs the same
chain over 64 blocks. Gate without the new cubin (tests/v41_fp8_gemv_test.cu,
`run_tp4`): the K = 4,096 cubin on inputs whose K blocks 64..127 are zero with unit
scales computes the K = 2,048 chain plus exact `+0` steps (a `-0` result becomes
`+0`, counted separately); the twin at K = 2,048 must match every other bit. The
q_b / index_q TP4 twins are compared with the cubins' columns directly.

## Generating the K = 2,048 wo_b cubin (main session)

Needs the pinned TileLang 0.1.12 wheel (spark-bc70
`/home/null/mirage-four-spark-20261021/gpu-build-deps-a15/inputs/tilelang.whl`) installed in a
Python with torch, the official `inference/kernel.py` of the checkpoint, and possibly a visible
sm_121 GPU (TileLang's JIT). Not run by M3 (no GPU code).

1. `python3 runtime/backends/deepseek_v41_ffn/aot/tilelang_fp8_gemm_source.py --kernel-py
   ~/models/DeepSeek-V4.1-Flash-1017/inference/kernel.py --frozen
   runtime/backends/deepseek_v41_ffn/aot/sources/wo_b.cu --n 5120 --k 2048 --output
   runtime/backends/deepseek_v41_ffn/aot/sources/wo_b_k2048.cu` (it first regenerates
   the frozen 5,120 x 4,096 source and requires byte equality).
2. Admit it as a frozen source: add `wo_b_k2048` to `FROZEN` in aot/generate.py and the
   symbol count check (27 -> 28), add the manifest entry (path, bytes, sha256, entries
   `fp8_gemm_kernel__kernel`, the frozen flags) in sorted order, add the legacy pin if a
   legacy build is wanted, then `embed_admitted_cubin(wo_b_k2048 ...)` in CMakeLists.txt.
3. In src/plugin.cpp load it as `instance->wo_b_k2048` and use it for the AOT fallback at
   world 4 (today: the twin only), and add it to tests/v41_fp8_gemv_test.cu as a shape
   (twin 5120 x 2048 vs that cubin, zero tolerance) to replace the masked-cubin gate.
