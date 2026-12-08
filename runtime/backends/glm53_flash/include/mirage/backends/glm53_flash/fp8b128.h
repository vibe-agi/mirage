// GLM-5.3-Flash block-FP8 (W8A8, 128 x 128 weight blocks, dynamic 1 x 128 activation groups) for <= 16 rows.
// Contract and layouts: cuda/fp8b128.cu.
#pragma once

#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

// x [rows][ldx] BF16 -> q [rows][k] E4M3, s [rows][k / 128] FP32 (vLLM v0.33.0 per-token-group quantizer).
cudaError_t mirage_glm53_act_quant_128(const void* x, long long ldx, int rows, int k, void* q, float* s,
                                       cudaStream_t stream);

// y [rows][ldy] BF16 = q x W^T with W [n][k] E4M3 and w_scale [ceil(n / 128)][k / 128] FP32; q [rows][k], s
// [rows][k / 128] (only the first `rows` rows are read).
cudaError_t mirage_glm53_fp8b128_gemv(const void* q, const float* s, int rows, int k, const void* w,
                                      const float* w_scale, int n, void* y, long long ldy, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
