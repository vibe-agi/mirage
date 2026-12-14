// GLM-5.3-Flash mHC (hc_mult 4) pre / post block steps. Contract: cuda/mhc.cu.
#pragma once

#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

// streams [rows][4][h] BF16, fn [24][4h] BF16, base [24] / scale [3] FP32 -> post [rows][4], comb [rows][4][4]
// FP32, collapsed [rows][h] BF16.
cudaError_t mirage_glm53_mhc_pre(const void* streams, int rows, int h, const void* fn, const float* base,
                                 const float* scale, float rms_eps, float hc_eps, int iters, float* post, float* comb,
                                 void* collapsed, cudaStream_t stream);

// hidden [rows][h] (the block output), residual [rows][4][h] (the block's input streams) BF16 -> out [rows][4][h].
cudaError_t mirage_glm53_mhc_post(const void* hidden, const void* residual, const float* post, const float* comb,
                                  int rows, int h, void* out, cudaStream_t stream);

// The same with an FP32 hidden (the all-reduced partials, rounded to BF16 in the kernel).
cudaError_t mirage_glm53_mhc_post_f32(const float* hidden, const void* residual, const float* post, const float* comb,
                                      int rows, int h, void* out, cudaStream_t stream);

// The same with the all-gathered partials [world][rows][h] FP32 summed in rank order (deterministic, independent
// of the row count), rounded to BF16. active (nullable): rows past *active are skipped (a verify's rows past the
// drafter's cutoff).
cudaError_t mirage_glm53_mhc_post_gathered(const float* gathered, int world, const void* residual, const float* post,
                                           const float* comb, int rows, int h, void* out, const int* active,
                                           cudaStream_t stream);

// Fused RdmaFabric collect + deterministic rank-order FP32 sum (world == 4) + BF16 round + mHC post-block.
// Reads this rank's `own_partial` directly and peers directly from `recv_ring`, eliminating own-copy and
// `gathered` DRAM roundtrips. Bit-exact to gather + mirage_glm53_mhc_post_gathered.
// Supports full rows (`active == nullptr`), solo trimmed rows (`active != nullptr, rows1 == nullptr`),
// and 2-way joint dual-bank packed rows (`active != nullptr, rows1 != nullptr, row1_at > 0`).
cudaError_t mirage_glm53_mhc_post_rdma(const float* own_partial, const char* recv_ring,
                                       const unsigned long long* flags, const unsigned long long* seq,
                                       const unsigned long long* abort_word, int rank, int slots,
                                       unsigned long long max_bytes, const void* residual, const float* post,
                                       const float* comb, int rows, int h, void* out, const int* active,
                                       const int* rows1, int row1_at, cudaStream_t stream);

// One token row: the pre-block (parallel form, mhc.cu) fused with the block's input RMSNorm of the collapsed row
// (glue.cu rmsnorm numerics) -> normed [h] BF16. partials_scratch: 64 * 25 floats.
cudaError_t mirage_glm53_mhc_pre_norm(const void* streams, int h, const void* fn, const float* base,
                                      const float* scale, float rms_eps, float hc_eps, int iters, const void* norm_w,
                                      float norm_eps, float* partials_scratch, float* post, float* comb, void* normed,
                                      cudaStream_t stream);

// The same for `rows` token rows (streams [rows][4][h], partials_scratch rows * 64 * 25 floats, post [rows][4],
// comb [rows][16], normed [rows][h]). active (nullable): rows past *active are skipped.
cudaError_t mirage_glm53_mhc_pre_norm_rows(const void* streams, int rows, int h, const void* fn, const float* base,
                                           const float* scale, float rms_eps, float hc_eps, int iters,
                                           const void* norm_w, float norm_eps, float* partials_scratch, float* post,
                                           float* comb, void* normed, const int* active, cudaStream_t stream);

// Fast prefill phase 2a: mhc_pre_norm_rows over a whole prefill chunk (any rows >= 1; partials_scratch rows * 64 * 25
// floats) in two launches of the same kernels, so every row's outputs are bytes the 16-row launches produce. h <= 4096.
cudaError_t mirage_glm53_mhc_pre_norm_chunk(const void* streams, int rows, int h, const void* fn, const float* base,
                                            const float* scale, float rms_eps, float hc_eps, int iters,
                                            const void* norm_w, float norm_eps, float* partials_scratch, float* post,
                                            float* comb, void* normed, cudaStream_t stream);

// mhc_pre_norm_rows' partial sums: one fn pass per CTA for every row group (1, the default, unless
// MIRAGE_GLM53_MHC_ONCE=0) or one CTA per (slice, group of 4 rows) (0); the partials are the same. The setter (tests)
// overrides the environment.
void mirage_glm53_set_mhc_once(int on);
int mirage_glm53_mhc_once();

// Fast prefill phase 3 K1 (MIRAGE_GLM53_MHC_TREE=1, default 0, read once): mirage_glm53_mhc_pre_norm_chunk's partial
// sums come from mhc_pre_partial_t, the transposed butterfly schedule (the same partials, byte for byte). Decode and
// verify (mhc_pre_norm_rows) are unaffected. The setter (tests) overrides the environment.
void mirage_glm53_set_mhc_tree(int on);
int mirage_glm53_mhc_tree();

// Test / bench entry (mhc_chunk_test --bench): mhc_pre_norm_chunk's partial launch alone, tree 0 mhc_pre_partial or
// tree 1 mhc_pre_partial_t, whatever the switch says -> partials_scratch [rows][64][25] FP32. h <= 4096.
cudaError_t mirage_glm53_mhc_pre_partial_chunk(const void* streams, int rows, int h, const void* fn,
                                               float* partials_scratch, int tree, cudaStream_t stream);
#ifdef __cplusplus
}
#endif
