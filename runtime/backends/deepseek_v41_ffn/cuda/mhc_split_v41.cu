// PDL twin of the admitted mHC Sinkhorn split (aot/sources/mhc.cu,
// hc_split_sinkhorn_kernel__kernel, TileLang 0.1.12; source sha256 661b9c94..). The
// admitted cubin cannot be PDL-launched (no griddepcontrol.wait), so every launch of it
// fully serializes both of its stream edges: twice per layer in the verify span
// (prefill_mhc_v41.cu mhc_split, between the PDL mhc_reduce_scale_rows and
// hc_pre_norm_rows), in launch_mhc and in the DSpark drafter's attention.
//
// The body below is the frozen source's statement for statement, with the TileLang
// templates it instantiates written out (tl::AllReduce<Op, threads, scale> for threads
// <= 32 is x = op(x, __shfl_xor_sync(~0, x, threads / 2)), .., down to offset == scale;
// tl::MaxOp on float is fmaxf; red_buf and the named barrier are unused at these
// sizes) and the 1e-6 literal spelled as the float it rounds to (0x358637bd). Only the
// entry differs: MIRAGE_V41_PDL_ENTRY before the first global read.
//
// Same SASS: compiled by the build's nvcc 13.0.88 (-O3, sm_121a; also sm_121), this
// kernel's code is the admitted cubin's 502 instructions plus PREEXIT and ACQBULK (the
// two griddepcontrol instructions): the first 16 instructions are the same multiset
// (ptxas hoists the shared-window setup above the pair; one operand-reuse hint), the
// other 477 are identical in order and operands with code addresses mapped
// (aot/sass_equiv.py; tests/v41_mhc_split_twin_test.cu compares the outputs bit for
// bit on the GPU). So pre / post / comb are the cubin's bits for every input.
//
// Off unless MIRAGE_V41_MHC_SPLIT_TWIN=1 (read once); MIRAGE_V41_PDL=0 makes the
// launch an ordinary one (both PDL instructions are then no-ops).
#include "mirage/backends/deepseek_v41_ffn/mhc_split_v41.h"
#include "pdl_launch_v41.hpp"
#include "pdl_v41.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

__device__ __forceinline__ float split_max4(float x) {  // tl::AllReduce<tl::MaxOp, 4, 1>
  x = fmaxf(x, __shfl_xor_sync(0xffffffffU, x, 2));
  x = fmaxf(x, __shfl_xor_sync(0xffffffffU, x, 1));
  return x;
}
__device__ __forceinline__ float split_sum4(float x) {  // tl::AllReduce<tl::SumOp, 4, 1>
  x = x + __shfl_xor_sync(0xffffffffU, x, 2);
  x = x + __shfl_xor_sync(0xffffffffU, x, 1);
  return x;
}
__device__ __forceinline__ float split_sum16_stride4(float x) {  // tl::AllReduce<tl::SumOp, 16, 4>
  x = x + __shfl_xor_sync(0xffffffffU, x, 8);
  x = x + __shfl_xor_sync(0xffffffffU, x, 4);
  return x;
}

// One CTA of 64 threads per row, 96 B of dynamic shared memory, as the cubin's launch.
__global__ void __launch_bounds__(64, 1)
mhc_split_pdl(float* __restrict__ comb, const float* __restrict__ hc_base, const float* __restrict__ hc_scale,
              const float* __restrict__ mixes, float* __restrict__ post, float* __restrict__ pre, int n) {
  MIRAGE_V41_PDL_ENTRY();
  extern __shared__ __align__(1024) float mixes_shared[];
  float comb_frag[1];
  float row_max[1];
  float row_sum[1];
  float col_sum[1];
  if (((int)threadIdx.x) < 24) {
    mixes_shared[((int)threadIdx.x)] = mixes[((((int64_t)((int)blockIdx.x)) * (int64_t)24) + ((int64_t)((int)threadIdx.x)))];
  }
  __syncthreads();
  if (((int)threadIdx.x) < 4) {
    pre[((((int64_t)((int)blockIdx.x)) * (int64_t)4) + ((int64_t)((int)threadIdx.x)))] = ((0x1p+0f / (0x1p+0f + expf((0x0p+0f - ((mixes_shared[((int)threadIdx.x)] * hc_scale[0]) + hc_base[((int)threadIdx.x)]))))) + 0x1.0c6f7ap-20f);
    post[((((int64_t)((int)blockIdx.x)) * (int64_t)4) + ((int64_t)((int)threadIdx.x)))] = (0x1p+1f * (0x1p+0f / (0x1p+0f + expf((0x0p+0f - ((mixes_shared[(((int)threadIdx.x) + 4)] * hc_scale[1]) + hc_base[(((int)threadIdx.x) + 4)]))))));
  }
  comb_frag[0] = ((mixes_shared[((((int)threadIdx.x) & 15) + 8)] * hc_scale[2]) + hc_base[((((int)threadIdx.x) & 15) + 8)]);
  row_max[0] = -CUDART_INF_F;
  row_max[0] = fmaxf(row_max[0], comb_frag[0]);
  row_max[0] = split_max4(row_max[0]);
  comb_frag[0] = expf((comb_frag[0] - row_max[0]));
  row_sum[0] = 0x0p+0f;
  row_sum[0] = (row_sum[0] + comb_frag[0]);
  row_sum[0] = split_sum4(row_sum[0]);
  comb_frag[0] = ((comb_frag[0] / row_sum[0]) + 0x1.0c6f7ap-20f);
  col_sum[0] = 0x0p+0f;
  col_sum[0] = (col_sum[0] + comb_frag[0]);
  col_sum[0] = split_sum16_stride4(col_sum[0]);
  comb_frag[0] = (comb_frag[0] / (col_sum[0] + 0x1.0c6f7ap-20f));
  for (int __1 = 0; __1 < 19; ++__1) {
    row_sum[0] = 0x0p+0f;
    row_sum[0] = (row_sum[0] + comb_frag[0]);
    row_sum[0] = split_sum4(row_sum[0]);
    comb_frag[0] = (comb_frag[0] / (row_sum[0] + 0x1.0c6f7ap-20f));
    col_sum[0] = 0x0p+0f;
    col_sum[0] = (col_sum[0] + comb_frag[0]);
    col_sum[0] = split_sum16_stride4(col_sum[0]);
    comb_frag[0] = (comb_frag[0] / (col_sum[0] + 0x1.0c6f7ap-20f));
  }
  if ((((int)threadIdx.x) >> 4) == 0) {
    comb[((((int64_t)((int)blockIdx.x)) * (int64_t)16) + (((int64_t)((int)threadIdx.x)) & (int64_t)15))] = comb_frag[0];
  }
}

}  // namespace

extern "C" bool mirage_v41_mhc_split_twin_enabled(void) {
  static const bool enabled = [] {
    const char* value = std::getenv("MIRAGE_V41_MHC_SPLIT_TWIN");
    return value != nullptr && std::strcmp(value, "1") == 0;
  }();
  return enabled;
}

extern "C" cudaError_t mirage_v41_mhc_split(float* comb, const float* base, const float* scale, const float* mixes,
                                            float* post, float* pre, int rows, cudaStream_t stream) {
  if (comb == nullptr || base == nullptr || scale == nullptr || mixes == nullptr || post == nullptr ||
      pre == nullptr || rows < 1)
    return cudaErrorInvalidValue;
  return mirage_v41_pdl_launch(mhc_split_pdl, dim3(static_cast<unsigned>(rows)), dim3(64), 96, stream, comb, base,
                               scale, mixes, post, pre, rows);
}
