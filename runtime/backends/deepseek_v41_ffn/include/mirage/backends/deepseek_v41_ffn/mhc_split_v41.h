// PDL twin of the admitted mHC Sinkhorn split cubin (hc_split_sinkhorn_kernel__kernel,
// aot/sources/mhc.cu; cuda/mhc_split_v41.cu): the same instructions plus the
// griddepcontrol entry, so the launches around it overlap like the decode's other
// programmatic dependent launches (cuda/pdl_v41.cuh; MIRAGE_V41_PDL=0 makes it ordinary).
#pragma once

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

// MIRAGE_V41_MHC_SPLIT_TWIN=1 (read once): the callers of the admitted cubin launch the
// twin instead (prefill_mhc_v41.cu mhc_split, plugin.cpp launch_mhc, the DSpark
// attention's launch_dspark_mhc). Off by default.
bool mirage_v41_mhc_split_twin_enabled(void);

// The cubin's arguments and launch: one 64-thread CTA per row, 96 B of dynamic shared
// memory. mixes FP32 [rows][24] (scaled) -> pre [rows][4], post [rows][4], comb
// [rows][16]; base FP32 [24], scale FP32 [3]. cudaErrorInvalidValue (nothing
// launched) for a null pointer or rows < 1.
cudaError_t mirage_v41_mhc_split(float* comb, const float* base, const float* scale, const float* mixes,
                                 float* post, float* pre, int rows, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
