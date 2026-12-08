// GLM-5.3-Flash per-row glue: RMSNorm, LayerNorm, router top-k, clamped SwiGLU. Contract: cuda/glue.cu.
#pragma once

#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

cudaError_t mirage_glm53_rmsnorm(const void* x, long long ldx, const void* w, int rows, int n, float eps, void* y,
                                 long long ldy, cudaStream_t stream);
cudaError_t mirage_glm53_layernorm(const void* x, long long ldx, const void* w, const void* b, int rows, int n,
                                   float eps, void* y, long long ldy, cudaStream_t stream);
// logits [rows][experts] FP32, bias [experts] FP32 -> index [rows][top_k] int32, weight [rows][top_k] FP32.
cudaError_t mirage_glm53_router(const float* logits, const float* bias, int rows, int experts, int top_k,
                                float scale, int* index, float* weight, cudaStream_t stream);
// The router for `rows` <= 16 rows fused with fp8t.h moe_prep (with the shared slot): index / weight as
// mirage_glm53_router, slot_expert [129], slot_w [129][16], nslots. active (nullable): only rows < *active (>= 1)
// route; the others keep zero routed weights (a verify step's rows past the drafter's cutoff).
cudaError_t mirage_glm53_router_union(const float* logits, const float* bias, int rows, int experts, int top_k,
                                      float scale, int* index, float* weight, int* slot_expert, float* slot_w,
                                      int* nslots, const int* active, cudaStream_t stream);
// The same with a row mask (mask [rows] int, nullable = every row) instead of the prefix cutoff: rows with mask[r] == 0
// neither route nor add experts to the union (the 2-bank joint verify step's two live ranges). A separate kernel: the
// solo graphs keep router_union's code. A prefix mask gives router_union's outputs bit for bit.
cudaError_t mirage_glm53_router_union_mask(const float* logits, const float* bias, int rows, int experts, int top_k,
                                           float scale, int* index, float* weight, int* slot_expert, float* slot_w,
                                           int* nslots, const int* mask, cudaStream_t stream);
cudaError_t mirage_glm53_swiglu(const void* gate, const void* up, long long n, float limit, void* out,
                                cudaStream_t stream);
// Prefetch up to 6 address ranges (ptrs[i], bytes[i]) into L2 (a 32 x 256-thread launch on `stream`).
cudaError_t mirage_glm53_l2_prefetch(const void* const* ptrs, const unsigned long long* bytes, int count,
                                     cudaStream_t stream);

#ifdef __cplusplus
}
#endif
