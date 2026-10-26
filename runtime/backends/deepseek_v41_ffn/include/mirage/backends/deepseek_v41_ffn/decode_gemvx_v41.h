// M = 1 decode twins of cuBLAS gemvx on the checkpoint's own weight storage (V3, S5 storage pair,
// 2026-10-01; cuda/decode_gemvx_v41.cu). Each returns cudaErrorInvalidValue before launching
// anything when it declines a shape. Both are programmatic dependent launches (cuda/pdl_v41.cuh;
// MIRAGE_V41_PDL=0 makes them ordinary); they prefetch only the constant weights before
// griddepcontrol.wait.
#pragma once

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

// The rank-local LM head: logits[r] (FP32) for r in [0, rows) =
// cublasGemmEx(T, N, rows, 1, k, float(W) [rows][k], float(x) [k], COMPUTE_32F_PEDANTIC) bit for
// bit (gemvx Tx 16, V 1), from the BF16 rows W and the BF16 input x. rows % 32 == 0,
// k % 256 == 0, k <= 5,120 (V4.1: 64,640 x 5,120; logits = the output + rank * 64,640).
cudaError_t mirage_v41_lm_head_bf16(const void* x_bf16, const void* w_bf16, float* logits, int rows,
                                    int k, cudaStream_t stream);

// The LM head for `tokens` rows (1..8) over one weight read (speculative verify): logits[t * logits_ld + r]
// for t < tokens, each row bit for bit the single-row result above (same Tx 16 chain). x: BF16
// [tokens][x_ld], 4-byte aligned, x_ld even and >= k. tokens == 1 runs mirage_v41_lm_head_bf16.
cudaError_t mirage_v41_lm_head_bf16_rows(const void* x_bf16, long long x_ld, const void* w_bf16, float* logits,
                                         long long logits_ld, int rows, int tokens, int k, cudaStream_t stream);

// D4 (H8): the drafter's FP8 LM head for `tokens` rows (1..8) over one weight read:
// logits[t * logits_ld + r] (FP32) for t < tokens, r < rows, with each weight widened as
// BF16_RN(float(E4M3 W[r][j]) * 2^(S[r / 32][j / 32] - 127)) and accumulated in FP32 in the FP8
// gemvx Tx 32 chain order (wo_a's twin); every token's row is bit for bit the tokens == 1 result.
// x: BF16 [tokens][x_ld], 8-byte aligned, x_ld % 4 == 0 and >= k; W: E4M3 [rows][k]; S: UE8M0
// [rows / 32][k / 32]. rows % 32 == 0, k % 512 == 0, k <= 8,192.
cudaError_t mirage_v41_lm_head_fp8_rows(const void* x_bf16, long long x_ld, const void* w_fp8,
                                        const void* scale_e8m0, float* logits, long long logits_ld, int rows,
                                        int tokens, int k, cudaStream_t stream);

// The rank-local wo_a of the 4 o-groups: y[g][r] (BF16) for g < 4, r < 1,024 =
// cublasGemmStridedBatchedEx(T, N, 1024, 1, 4096, W_bf16, x, batch 4, COMPUTE_32F) bit for bit
// (gemvx Tx 32, V 1) with W_bf16[g][r][j] = BF16_RN(float(E4M3 W[1024 g + r][j]) *
// 2^(S[(1024 g + r) / 32][j / 32] - 127)). x: BF16 [4][4096]; W: E4M3 [4096][4096]; S: UE8M0
// [128][128]; y: BF16 [4][1024].
cudaError_t mirage_v41_wo_a_fp8(const void* x_bf16, const void* w_fp8, const void* scale_e8m0,
                                void* y_bf16, cudaStream_t stream);

// Multi-token wo_a (2..8): chunk-major x BF16 [2][tokens][8192], y BF16 [tokens][4096].
// Per (token, group, row) bit-exact with repeated mirage_v41_wo_a_fp8 after packing; one
// weight stage serves all tokens. tokens == 1 runs mirage_v41_wo_a_fp8 (decode store).
cudaError_t mirage_v41_wo_a_fp8_rows(const void* x_bf16, const void* w_fp8, const void* scale_e8m0,
                                     void* y_bf16, int tokens, cudaStream_t stream);

// The same for one rank's `groups` local o-groups: 4 (TP2, the entries above) or 2 (TP4: x BF16
// [2][4096] / chunk-major [1][tokens][8192], W E4M3 [2048][4096], S UE8M0 [64][128], y BF16
// [tokens][2048]). Per (group, row) the same gemvx Tx 32 chain; whether cuBLAS's batch-2 call
// (the official world-4 einsum) also runs it is gated by tests/v41_gemvx_storage_twins_test.cu.
cudaError_t mirage_v41_wo_a_fp8_groups(const void* x_bf16, const void* w_fp8, const void* scale_e8m0,
                                       void* y_bf16, int groups, cudaStream_t stream);
cudaError_t mirage_v41_wo_a_fp8_rows_groups(const void* x_bf16, const void* w_fp8,
                                            const void* scale_e8m0, void* y_bf16, int tokens,
                                            int groups, cudaStream_t stream);

#ifdef __cplusplus
}  // extern "C"
#endif
