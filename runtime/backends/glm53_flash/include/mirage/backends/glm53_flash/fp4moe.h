// GLM-5.3-Flash routed experts in NVFP4 (opt-in experiment). Contract: cuda/fp4moe.cu.
#pragma once

#include <cuda_runtime.h>

extern "C" {
// Requantize `tensors` FP8 tensors (rows x k E4M3 at w8 + t * stride + off, per-tensor weight scale w_scale[t]) to
// NVFP4: values at q + t * q_stride + q_off (rows x k / 2 bytes), block scales at s + t * s_stride + s_off
// (rows x k / 16 E4M3), global scales gs[t]. amax_scratch: tensors floats. mse: each block scale is the candidate
// (amax / 6 times 1, 0.95, ..., 0.75) with the least squared error, else amax / 6.
cudaError_t mirage_glm53_nvfp4_quantize(const void* w8, int tensors, long long stride, long long off, int rows, int k,
                                        const float* w_scale, void* q, long long q_stride, long long q_off, void* s,
                                        long long s_stride, long long s_off, float* amax_scratch, float* gs, int mse,
                                        cudaStream_t stream);
// The multi-row MoE of fp8t.h moe_rows with NVFP4 experts (W4A16). Arrays hold experts + 1 tensors (the shared
// expert last, slot id -1): q_gu [experts + 1][2 * inter][hidden / 2], s_gu [..][2 * inter][hidden / 16],
// q_dn [..][hidden][inter / 2], s_dn [..][hidden][inter / 16], gs [3][experts + 1] (gate, up, down).
// h_scratch: max_slots * 16 * inter FP16. out [rows][hidden] FP32.
cudaError_t mirage_glm53_moe_rows_fp4(const void* x, int rows, int max_slots, const int* slot_expert,
                                      const float* slot_w, const int* nslots, const void* q_gu, const void* s_gu,
                                      const void* q_dn, const void* s_dn, const float* gs, int experts, int inter,
                                      int hidden, float limit, void* h_scratch, float* out, cudaStream_t stream);
// moe_rows_fp4 with row_mask (int per row, 1 = live; the 2-way joint step's live rows): a masked row's activations and
// h are not loaded and its out row is 0, which moe_rows_fp4 writes for it when its slot weights are all 0 (as
// router_union_mask gives a dead row). Every unmasked row's out is moe_rows_fp4's, byte for byte.
cudaError_t mirage_glm53_moe_rows_fp4_masked(const void* x, int rows, int max_slots, const int* slot_expert,
                                             const float* slot_w, const int* nslots, const void* q_gu,
                                             const void* s_gu, const void* q_dn, const void* s_dn, const float* gs,
                                             int experts, int inter, int hidden, float limit, void* h_scratch,
                                             float* out, const int* row_mask, cudaStream_t stream);
// The down kernel: fp4_down_rows2 (1, the default, unless MIRAGE_GLM53_MOE_DOWN2=0: the next slot's first weights in
// flight, the row mask) or fp4_down_rows (0); the same out. The setter (tests) overrides the environment.
void mirage_glm53_set_moe_down2(int on);
int mirage_glm53_moe_down2();
// The grouped-GEMM MoE of a large prefill chunk with NVFP4 experts (moe_gemm.h has the FP8 twin and the layout:
// mirage_glm53_moe_gemm_prep_fp4 builds group_expert / perm_token / ngroups / combine_pos / combine_coef from the
// chunk's routing). out [rows][hidden] FP32 is bitwise equal to mirage_glm53_moe_rows_fp4 run over the same tokens in
// 16-row spans with the same routing (fp4moe.cu has the argument). Scratch: h [max_groups * 16][inter] FP16, acc
// [max_groups * 16][hidden] FP32. Then the combine (moe_gemm.cu, mirage_glm53_moe_gemm_combine).
cudaError_t mirage_glm53_moe_gemm_fp4(const void* x, int rows, int top_k, int max_groups, const int* group_expert,
                                      const int* perm_token, const int* ngroups, const int* combine_pos,
                                      const float* combine_coef, const void* q_gu, const void* s_gu, const void* q_dn,
                                      const void* s_dn, const float* gs, int experts, int inter, int hidden,
                                      float limit, void* h_scratch, float* acc_scratch, float* out,
                                      cudaStream_t stream);
}
