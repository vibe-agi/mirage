// Decode twins of the last admitted AOT / cuBLAS kernels between the V4.1
// decode's source-built kernels (V3, 2026-10-01; cuda/decode_twins_v41.cu).
// Each returns cudaErrorInvalidValue before launching anything when it
// declines a shape, so callers keep the admitted kernel. All launches are
// programmatic dependent launches (cuda/pdl_v41.cuh; MIRAGE_V41_PDL=0 makes
// them ordinary).
#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// The admitted TileLang act_quant_kernel (1 x 32 blocks, UE8M0 scales):
// x BF16 [rows][columns] -> fp8 E4M3 [rows][columns] and scale bytes
// [rows][columns / 32]. columns % 32 == 0; 1 <= rows <= 65,536.
cudaError_t mirage_v41_act_quant(const void* x, void* fp8, void* scale_bytes, int rows,
                                 int columns, cudaStream_t stream);

// Its in-place form: x = BF16(float(E4M3(x / s)) * s) per block, and the
// scale bytes as above.
cudaError_t mirage_v41_act_quant_inplace(void* x, void* scale_bytes, int rows, int columns,
                                         cudaStream_t stream);

// Profile-selected main attention Q/DQ before WO-A. September is a no-op;
// 1017 writes attended BF16 [rows][16384] and temporary [rows][512] scale
// bytes. Callers reuse o_fp8 [rows][4096], before quant_o_lora overwrites it.
cudaError_t mirage_v41_attention_input_quant(void* attended, void* temporary_scale_bytes, int rows,
                                             std::uint32_t profile, cudaStream_t stream);
// The same over rows of `heads` x 512 columns: 32 heads (TP2, the entry above) or 16 (TP4:
// attended [rows][8192], [rows][256] scale bytes).
cudaError_t mirage_v41_attention_input_quant_heads(void* attended, void* temporary_scale_bytes,
                                                   int rows, int heads, std::uint32_t profile,
                                                   cudaStream_t stream);

// The decode mHC projection at tokens == 1: mixes[24] =
// cublasGemmEx(T, N, 24, 1, 20480, fn FP32 [24][20480], flat FP32 [20480],
// COMPUTE_32F_PEDANTIC) bit for bit (cuBLAS 13.1.1 on GB10: dot_kernel grid
// (18, 1, 24) + reduce_1Block_kernel; schedule from prefill_mhc_v41.cu) in one
// launch. partial: 24 x 18 floats of workspace; counter: one zeroed unsigned
// that the launch leaves zeroed (stream-ordered reuse only).
cudaError_t mirage_v41_mhc_dot(const float* fn, const float* flat, float* partial, float* mixes,
                               unsigned* counter, cudaStream_t stream);

// The DSpark drafter's mHC projection at rows == 5: mixes[r * 24 + j] =
// cublasGemmEx(T, N, 24, 5, 20480, fn FP32 [24][20480], flat FP32 [5][20480],
// COMPUTE_32F_PEDANTIC, ldc 24) bit for bit (cuBLAS 13.0.2.14 on GB10:
// gemmSN_TN_kernel<float, 128, 16, 2, 4, 6, 7, false>, grid (3, 1); order in
// cuda/decode_twins_v41.cu) in one launch of 48 CTAs. partial: a device
// buffer of MIRAGE_V41_MHC_SN_SCRATCH_BYTES (16-byte aligned) whose first
// MIRAGE_V41_MHC_SN_PARTIAL_BYTES hold the per-(output, column, K step, lane)
// accumulators; counters: the 3 unsigned at MIRAGE_V41_MHC_SN_COUNTER_OFFSET
// of that buffer, zeroed once; every launch leaves them zeroed
// (stream-ordered reuse only). rows must be MIRAGE_V41_MHC_SN_ROWS; fn and
// flat 16-byte aligned. mixes is never read (beta = 0).
#define MIRAGE_V41_MHC_SN_ROWS 5
#define MIRAGE_V41_MHC_SN_PARTIAL_BYTES (24U * 5U * 80U * 16U * 4U)  /* 614,400 */
#define MIRAGE_V41_MHC_SN_COUNTER_OFFSET MIRAGE_V41_MHC_SN_PARTIAL_BYTES
#define MIRAGE_V41_MHC_SN_SCRATCH_BYTES (MIRAGE_V41_MHC_SN_PARTIAL_BYTES + 256U)
cudaError_t mirage_v41_mhc_dot_sn(const float* fn, const float* flat, int rows, float* partial,
                                  float* mixes, unsigned* counters, cudaStream_t stream);

#ifdef __cplusplus
}  // extern "C"
#endif
