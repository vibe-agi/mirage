// Decode twins of the last admitted AOT / cuBLAS kernels between the V4.1
// decode's source-built kernels (V3, 2026-10-01; cuda/decode_twins_v41.cu).
// Each returns cudaErrorInvalidValue before launching anything when it
// declines a shape, so callers keep the admitted kernel. All launches are
// programmatic dependent launches (cuda/pdl_v41.cuh; MIRAGE_V41_PDL=0 makes
// them ordinary).
#pragma once

#include <cuda_runtime_api.h>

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

// The decode mHC projection at tokens == 1: mixes[24] =
// cublasGemmEx(T, N, 24, 1, 20480, fn FP32 [24][20480], flat FP32 [20480],
// COMPUTE_32F_PEDANTIC) bit for bit (cuBLAS 13.1.1 on GB10: dot_kernel grid
// (18, 1, 24) + reduce_1Block_kernel; schedule from prefill_mhc_v41.cu) in one
// launch. partial: 24 x 18 floats of workspace; counter: one zeroed unsigned
// that the launch leaves zeroed (stream-ordered reuse only).
cudaError_t mirage_v41_mhc_dot(const float* fn, const float* flat, float* partial, float* mixes,
                               unsigned* counter, cudaStream_t stream);

#ifdef __cplusplus
}  // extern "C"
#endif
