// W4A16 few-row GEMV (gemv4.cu) for the DFlash2 drafter's matrices: w[n][k] = e2m1(q) * e4m3(sb[n][k / 16]) * g[n].
#pragma once

#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

// Load time: q [n][k / 2] (low nibble = even k), sb [n][k / 16], g [n] from w [n][k]: E4M3 with per-row scale rs
// (bf16 == 0) or BF16 (bf16 != 0, rs ignored). k % 128 == 0.
cudaError_t mirage_glm53_w4a16_quantize(const void* w, int bf16, const float* rs, int n, int k, void* q, void* sb,
                                        float* g, cudaStream_t stream);
// y[r][n] = sum_k w[n][k] * x[r][k] for rows <= 16 (BF16 x, rows ldx apart); out BF16 or FP32 (out_f32).
cudaError_t mirage_glm53_w4a16_gemv(const void* x, long long ldx, int rows, int k, const void* q, const void* sb,
                                    const float* g, int n, void* y, long long ldy, int out_f32, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
