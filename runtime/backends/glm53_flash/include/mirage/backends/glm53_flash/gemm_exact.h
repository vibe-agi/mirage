// GLM-5.3-Flash fast prefill phase 2b: exact-order chunk GEMMs. Contract: cuda/gemm_exact.cu.
#pragma once

#include <cuda_runtime.h>

#include "mirage/backends/glm53_flash/bf16_gemv.h"

#ifdef __cplusplus
extern "C" {
#endif

// The split-K count gemv.cu's few-row GEMVs pick for an (n, k) matrix (independent of the rows). fp8: 1 = w8a16.
int mirage_glm53_gemv_splits(int fp8, int n, int k);

// y [rows][ldy] = x [rows][ldx] x W^T for ANY rows >= 1, bit for bit what mirage_glm53_{w8a16,bf16}_gemv computes when
// called once per 16-row slice of x (rows 16 t .. 16 t + 15 -> slice t, the last one shorter): every output element
// keeps its MMA sequence (the same fragments, physical-k map and chunk order), its split-K partials and their fold in
// split order (splits == 1: stored directly). The same argument rules as the GEMVs (k % chunk == 0, n % 8 == 0,
// ldx % 8 == 0); w8a16: W [n][k] E4M3 with a per-row scale (row_scale) or the per-tensor `scale`.
cudaError_t mirage_glm53_w8a16_gemm_exact(const void* x, long long ldx, int rows, int k, const void* w,
                                          const float* row_scale, float scale, int n, void* y, long long ldy,
                                          int out_f32, cudaStream_t stream);
cudaError_t mirage_glm53_bf16_gemm_exact(const void* x, long long ldx, int rows, int k, const void* w, int n, void* y,
                                         long long ldy, int out_f32, cudaStream_t stream);
// The multi-matrix GEMVs' segments, one exact GEMM per segment (each segment == a lone GEMV, as there).
cudaError_t mirage_glm53_w8a16_gemm_exact_multi(const void* x, long long ldx, int rows, int k,
                                                const mirage_glm53_gemv_seg* segs, int count, cudaStream_t stream);
cudaError_t mirage_glm53_bf16_gemm_exact_multi(const void* x, long long ldx, int rows, int k,
                                               const mirage_glm53_gemv_seg* segs, int count, cudaStream_t stream);

// Wave 2 (MIRAGE_GLM53_CUBLAS_PREFILL=1): vectorized E4M3 -> BF16 weight dequantization matching gemm_exact.cu's
// exact fp8x2_to_bf16x2_scaled conversion (E4M3 -> half -> float * scale -> bf16 rn). w [n][k] E4M3 (k % 16 == 0),
// row_scale [n] FP32 (nullable -> scalar `scale`), out [n][k] BF16.
cudaError_t mirage_glm53_deq_fp8_to_bf16(const void* w, const float* row_scale, float scale, int n, int k, void* out,
                                         cudaStream_t stream);

#ifdef __cplusplus
}
#endif
