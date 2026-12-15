// GLM-5.3-Flash BF16 few-row linear (rows <= 16, FP32 accumulation). Contract: cuda/bf16_gemv.cu.
#pragma once

#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

// y [rows][ldy] = x [rows][ldx] x W^T, W [n][k] BF16. out_f32: FP32 output (the router), else BF16.
// k % 32 == 0, n % 8 == 0, ldx % 8 == 0 (16-byte aligned rows).
cudaError_t mirage_glm53_bf16_gemv(const void* x, long long ldx, int rows, int k, const void* w, int n, void* y,
                                   long long ldy, int out_f32, cudaStream_t stream);
// Concurrent-stream-safe variant (Decode #1 draft_ctx overlap): forces splits = 1 so it never touches gemv.cu's
// global split-K workspace/counters when executing on a child stream alongside target GEMVs on the main stream.
cudaError_t mirage_glm53_bf16_gemv_nosplit(const void* x, long long ldx, int rows, int k, const void* w, int n,
                                           void* y, long long ldy, int out_f32, cudaStream_t stream);

// One matrix of a multi-matrix launch (gemv.cu): every segment shares x / rows / k; its results equal a lone
// mirage_glm53_{w8a16,bf16}_gemv call's (same split-K choice and order). Up to 8 segments.
typedef struct {
  const void* w;
  const float* row_scale;  // w8a16 only (nullptr: `scale`)
  float scale;
  int n;
  void* y;
  long long ldy;
  int out_f32;
} mirage_glm53_gemv_seg;
cudaError_t mirage_glm53_w8a16_gemv_multi(const void* x, long long ldx, int rows, int k,
                                          const mirage_glm53_gemv_seg* segs, int count, cudaStream_t stream);
cudaError_t mirage_glm53_bf16_gemv_multi(const void* x, long long ldx, int rows, int k,
                                         const mirage_glm53_gemv_seg* segs, int count, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
