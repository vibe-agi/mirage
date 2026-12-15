// Grouped-GEMM MoE for large prefill chunks (RED-SNOW-5.3-FLASH-FP8; cuda/moe_gemm.cu has the numeric contract).
//
// The decode / span path (fp8t.cu moe_rows) streams the *union* of a 16-row span's routed experts once per span, so a
// large prefill chunk re-streams popular experts dozens of times. This path routes all `rows` chunk tokens, permutes
// them by expert, runs one FP8 GEMM per expert over its gathered tokens (each expert's gate / up / down loaded once),
// the clamped SwiGLU, then a per-token combine. The per-token output is **bitwise identical** to moe_rows on the same
// routing: the gate / up / down use moe_rows' exact E4M3 MMA chains (same K order), and the combine applies
// `fmaf(acc, in_down * w_down * routing_weight, total)` over the token's routed experts in ascending expert id, shared
// last -- the same operands and order moe_down_rows uses (its zero-weight union slots are exact no-ops). The cross-
// expert sum is therefore batch-invariant (a token alone, in a 16-row span, or in a 1024-token chunk => same bytes).
#pragma once

#include <cuda_runtime.h>

extern "C" {
// A safe upper bound on the number of (expert, shared) 16-row groups for `rows` tokens at `top_k`: every active expert
// is at least one group, plus a group per 16 extra assignments, plus the shared expert's ceil(rows / 16) groups.
int mirage_glm53_moe_gemm_max_groups(int rows, int top_k, int experts);

// Build the grouped layout from the chunk's routing (idx[rows][top_k], wt[rows][top_k], as mirage_glm53_router):
//   group_expert[g]  the expert id of 16-row group g (-1 = the shared expert), for g < *ngroups (ngroups[0]); the
//                    routed groups (ascending expert id) come first, then ceil(rows / 16) shared groups.
//   perm_token[g*16 + r]  the token in row r of group g, or -1 (padding past the expert's token count).
//   ngroups[0] = total groups, ngroups[1] = the first shared group (= routed group count).
//   combine_pos[t*(top_k+1) + j], combine_coef[...]  the per-token combine plan: j < top_k = the token's routed
//                    experts in ascending id (perm row + in_down*w_down*weight), j = top_k = the shared slot.
// scratch: int[3 * experts] (expert histogram, group offsets, fill cursors). max_groups from the bound above.
cudaError_t mirage_glm53_moe_gemm_prep(const int* idx, const float* wt, int rows, int top_k, int experts, int collapse,
                                       const float* scales, const float* shared_scales, int max_groups, int* scratch,
                                       int* group_expert, int* perm_token, int* ngroups, int* combine_pos,
                                       float* combine_coef, cudaStream_t stream);

// out[rows][hidden] FP32 = the grouped MoE (bitwise == moe_rows). Layout as moe_rows: gate_up[experts][2*inter][hidden]
// E4M3 (gate rows then up rows), down[experts][hidden][inter] E4M3, scales[6][experts] (+ 2 collapsed maxima at
// [6*experts] when collapse != 0), shared_* the shared expert (shared_scales[6], applied to every token). Scratch: hq
// [max_groups*16][inter] E4M3, acc [max_groups*16][hidden] FP32 (the raw down sums, combined per token afterward). The
// 3 dense FFN layers have no routed experts (nothing to de-duplicate), so the engine keeps them on moe_rows.
cudaError_t mirage_glm53_moe_gemm(const void* x, int rows, int top_k, int max_groups, const int* group_expert,
                                  const int* perm_token, const int* ngroups, const int* combine_pos,
                                  const float* combine_coef, const void* gate_up, const void* down,
                                  const float* scales, int experts, int inter, int hidden, const void* shared_gate_up,
                                  const void* shared_down, const float* shared_scales, int collapse, float limit,
                                  void* hq_scratch, float* acc_scratch, float* out, cudaStream_t stream);

// NVFP4 experts (fp4moe.h layout; fp4moe.h mirage_glm53_moe_gemm_fp4 runs the GEMMs): the same layout as
// mirage_glm53_moe_gemm_prep (group_expert / perm_token / ngroups / combine_pos), with fp4_down_rows' combine
// coefficient gs_down[e] * weight (gs [3][experts + 1]: gate, up, down; the shared expert at index `experts`, weight 1).
cudaError_t mirage_glm53_moe_gemm_prep_fp4(const int* idx, const float* wt, int rows, int top_k, int experts,
                                           const float* gs, int max_groups, int* scratch, int* group_expert,
                                           int* perm_token, int* ngroups, int* combine_pos, float* combine_coef,
                                           cudaStream_t stream);

// The per-token combine alone (what mirage_glm53_moe_gemm runs last): out[t][c] = the fmaf chain over the plan's slots
// j = 0 .. top_k of acc[combine_pos[t][j]][c] * combine_coef[t][j], from 0. acc [groups * 16][hidden] FP32.
cudaError_t mirage_glm53_moe_gemm_combine(const float* acc, int rows, int top_k, const int* combine_pos,
                                          const float* combine_coef, int hidden, float* out, cudaStream_t stream);

// Fast prefill phase 2d: mirage_glm53_moe_gemm's gate / up kernel with each group's activations quantized once per
// CTA (gg_gate_up_qs; the same hq bytes as gg_gate_up). 1 = on (MIRAGE_GLM53_MOE_QSHARE=1), default 0; the setter
// (tests) overrides the environment.
void mirage_glm53_set_moe_qshare(int on);
int mirage_glm53_moe_qshare();

// Phase B L2-resident MoE expert-loop (cuda_core/moe_expert_loop.cuh): each CTA tiles up to 16 contiguous groups of
// the same expert in reverse order (shared expert first), loading expert weights once per 4/8 groups via L2-cached
// loads and preserving exact per-(token, expert) MMA order (hq and out byte-identical). 1 = on (default, unless
// MIRAGE_GLM53_MOE_ELOOP=0); the setter overrides the environment.
void mirage_glm53_set_moe_eloop(int on);
int mirage_glm53_moe_eloop();

// Prefill #3 (MIRAGE_GLM53_MOE_PREQUANT=1, default 1): when collapse != 0 (shared layer-wide in_gate == in_up scale),
// pre-quantize x BF16 -> E4M3 ONCE per chunk into acc_scratch (idle during gate/up; zero extra VRAM) instead of
// re-quantizing BF16 -> E4M3 8x per token per expert inside gg_gate_up_eloop. Bitwise identical hq and out.
void mirage_glm53_set_moe_prequant(int on);
int mirage_glm53_moe_prequant();

// Prefill #3 opt-in (MIRAGE_GLM53_MOE_ATOMIC_COMBINE=1, default 0): fuse gg_down + gg_combine via FP32 atomicAdd into
// `out`, eliminating the ~604 MB acc_scratch write + 604 MB read per layer (~1.2 GB/layer). Default 0 (OFF) to keep
// prefill 100% bit-exact (deterministic expert combine order); opt-in 1 for A/B benchmarking.
void mirage_glm53_set_moe_atomic_combine(int on);
int mirage_glm53_moe_atomic_combine();

// Prefill #2 (MIRAGE_GLM53_DENSE_CHUNK=1): chunk-wide exact ModelOpt FP8 W8A8 dense FFN (replaces 16-row moe_rows
// loops on the 3 dense FFN layers). Bitwise identical to calling moe_rows per 16-row sub-span with shared_scales[0..5]
// = {w_gate, w_up, w_down, in_gate, in_up, in_down}.
// Scratch: xq_scratch >= 2 * rows * hidden bytes (e.g. gg_acc), hq_scratch >= rows * inter bytes (e.g. gg_hq).
cudaError_t mirage_glm53_dense_ffn_chunk(const void* x, int rows, const void* gate_up, const void* down,
                                         const float* scales, int inter, int hidden, float limit, void* xq_scratch,
                                         void* hq_scratch, float* out, cudaStream_t stream);
}
