// HC (hyper-connection) passes of the V4 prefill attention side as two
// persistent, pipelined launches (src/prefill_hc.cu):
//
//   mirage_deepseek_v4_prefill_hc_attn      = the layer-start pair
//       hc_linear_decode(state, attn_fn) + hc_coeff_pre_norm_quant(state, ...)
//   mirage_deepseek_v4_prefill_hc_post_ffn  = the after-attention triple
//       hc_post(branch, state, post, comb) -> residual,
//       hc_linear_decode(residual, ffn_fn) + hc_coeff_pre_norm_quant(residual, ...)
//
// Every output byte equals those kernel sequences (which are the M = 1 decode
// twins, prefill contract R): linear, pre/post/comb (fp32), the BF16 norm
// output, its act_quant FP8 + UE8M0 scales and the hc_post residual.
// tests/prefill_hc_test.cu gates this at zero mismatches, including row-offset
// pointers with any row count (row ranges / 512-row slices as prefill_layer.cu
// calls them) and CUDA-graph capture + replay.
//
// Rows are independent: pass pointers already offset to the first row and the
// row count n >= 1 (e.g. at(hc_state, t0, 32768), at(post, t0, 16), n).
// SM use: the kernel is persistent, one 256-thread CTA per SM with 255
// registers per thread, i.e. each CTA owns its SM's register file until the
// kernel exits. A kernel of another stream (e.g. an overlapped TP2 all-reduce)
// only gets SMs this launch leaves free: with max_ctas = 0 it waits for the
// whole launch. Cap max_ctas (e.g. 40 of 48 SMs) when overlapping.
#pragma once

#include <cuda_runtime.h>

extern "C" {

// Scratch bytes for launches of up to `rows` rows (dot partials fp32
// [rows][24][18], per-row rsqrt, pipeline counters; monotonic in rows, about
// 1.7 KiB per row). 16-byte aligned (the layer's 256-byte carve is fine);
// contents need no initialization (each launch clears its counters with
// cudaMemsetAsync). Launches in order on one stream may share it; launches that
// may run concurrently need separate scratch.
// Alignment (else cudaErrorInvalidValue): bf16 row arrays and post/comb inputs
// 16 bytes, fn / gamma / FP8 8 bytes, fp32 outputs 4 bytes.
unsigned long long mirage_deepseek_v4_prefill_hc_workspace(int rows);

// Layer start, rows tokens:
//   state bf16 [rows][4][4096]; fn fp32 [24][16384] (hc_attn_fn); hc_scale fp32 [3];
//   hc_base fp32 [24]; gamma bf16 [4096] (attn_norm)
//   -> linear fp32 [rows][24] (may be null), pre fp32 [rows][4] (may be null),
//      post fp32 [rows][4], comb fp32 [rows][16], x bf16 [rows][4096],
//      x_fp8 e4m3 [rows][4096], x_scale ue8m0 [rows][32].
// One cudaMemsetAsync + one persistent kernel on `stream` (graph-capturable);
// max_ctas caps its CTAs (0: one per SM; see "SM use" above).
cudaError_t mirage_deepseek_v4_prefill_hc_attn(const void* state, const void* fn, const void* hc_scale,
                                               const void* hc_base, const void* gamma, void* linear, void* pre,
                                               void* post, void* comb, void* x, void* x_fp8, void* x_scale,
                                               void* workspace, int rows, int max_ctas, cudaStream_t stream);

// After attention (and its all-reduce), rows tokens:
//   branch bf16 [rows][4096] (attention output); state bf16 [rows][4][4096] (the
//   layer's hc_state); post fp32 [rows][4], comb fp32 [rows][16] (from
//   mirage_deepseek_v4_prefill_hc_attn); fn fp32 [24][16384] (hc_ffn_fn);
//   hc_scale fp32 [3]; hc_base fp32 [24]; gamma bf16 [4096] (ffn_norm)
//   -> residual bf16 [rows][4][4096] = hc_post(branch, state, post, comb),
//      linear fp32 [rows][24] (may be null), pre fp32 [rows][4] (may be null),
//      ffn_post fp32 [rows][4], ffn_comb fp32 [rows][16], ffn_input bf16 [rows][4096],
//      ffn_fp8 e4m3 [rows][4096], ffn_scale ue8m0 [rows][32].
// residual must not alias state/branch. One cudaMemsetAsync + one kernel
// (max_ctas as above).
cudaError_t mirage_deepseek_v4_prefill_hc_post_ffn(const void* branch, const void* state, const void* post,
                                                   const void* comb, const void* fn, const void* hc_scale,
                                                   const void* hc_base, const void* gamma, void* residual,
                                                   void* linear, void* pre, void* ffn_post, void* ffn_comb,
                                                   void* ffn_input, void* ffn_fp8, void* ffn_scale,
                                                   void* workspace, int rows, int max_ctas, cudaStream_t stream);

// Test/benchmark hook: pipeline shape (0 = default for each field): rows per
// row block (multiple of 8, >= 16), D lag and C lag in pipeline steps, grid
// limit. Any shape gives the same bytes (the gate runs several).
void mirage_deepseek_v4_prefill_hc_tune(int block_rows, int lag_d, int lag_c, int grid_limit);
// Test hook: per-ticket timeline {start, ready, end, kind | rb << 8 | sm << 40}
// (globaltimer ns, kind 0 P / 1 D / 2 C) into buffer (records of 4 u64, used
// when records >= the launch's tickets; null disables).
void mirage_deepseek_v4_prefill_hc_trace(void* buffer, long long records);

}  // extern "C"
