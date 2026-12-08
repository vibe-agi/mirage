// GLM-5.3-Flash KDA decode step (one token). Contract: cuda/kda.cu.
#pragma once

#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

// x [channels] BF16 (q | k | v projections), state [channels][4] BF16 (updated), weight [channels][4] BF16.
cudaError_t mirage_glm53_kda_conv_step(const void* x, void* state, const void* weight, void* out, int channels,
                                       cudaStream_t stream);
// qkv [3][heads][128] BF16 (post-conv), f [heads][128] BF16 (f_b output), b [heads] BF16 (b_proj output),
// dt_bias [heads][128] / a_log [heads] FP32, state [heads][128][128] FP32 (updated), out [heads][128] BF16.
cudaError_t mirage_glm53_kda_recurrent_step(const void* qkv, int heads, const void* f, const void* b,
                                            const float* dt_bias, const float* a_log, float lower, float* state,
                                            void* out, cudaStream_t stream);
// x, gate [heads][128] BF16, weight [128] BF16 -> out [heads][128] BF16.
cudaError_t mirage_glm53_gated_rmsnorm(const void* x, const void* gate, const void* weight, float eps, void* out,
                                       int heads, cudaStream_t stream);

// Span variants (cuda/span.cu). The sequence = *n_pend pending rows (x_pend / f_pend / b_pend, accepted earlier,
// not yet in the state; n_pend == nullptr: none) then `rows` new rows. conv: x rows `channels` apart, out
// [n_pend + rows][channels] (post-conv, every sequence row). recurrent: qkv = that conv output (rows qkv_ld apart),
// f rows f_ld, b rows b_ld, out [rows] new rows only (out_ld apart). The states are written after the whole
// sequence (commit_all) or after the pending rows only (verify). active (nullable, verify only): new rows past
// *active are skipped (a verify's rows past the drafter's cutoff; their outputs keep stale values).
cudaError_t mirage_glm53_kda_conv_span(const void* x_pend, const void* x_new, const int* n_pend, int rows,
                                       int channels, void* state, const void* weight, void* out, int commit_all,
                                       const int* active, cudaStream_t stream);
cudaError_t mirage_glm53_kda_recurrent_span(const void* qkv, long long qkv_ld, int heads, const void* f_pend,
                                            const void* f_new, long long f_ld, const void* b_pend, const void* b_new,
                                            long long b_ld, const float* dt_bias, const float* a_log, float lower,
                                            float* state, void* out, long long out_ld, const int* n_pend, int rows,
                                            int commit_all, const int* active, cudaStream_t stream);
// buf [layers][2][rmax][row_elems] BF16: rows < *n_commit of half 1 (new) -> half 0 (pending).
cudaError_t mirage_glm53_kda_stash(void* buf, int layers, int rmax, int row_elems, const int* n_commit,
                                   cudaStream_t stream);
cudaError_t mirage_glm53_gated_rmsnorm_rows(const void* x, const void* gate, const void* weight, float eps, void* out,
                                            int heads, int rows, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
