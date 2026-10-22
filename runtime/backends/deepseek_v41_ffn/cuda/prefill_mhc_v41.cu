// mHC of the V4.1 prefill (M rows): each row equals the C1 decode's
// launch_mhc (src/plugin.cpp) and its hc_post glue kernel.
//
// launch_mhc at tokens == 1:
//   flat = bf16_to_fp32(hc)                               (glue, exact widening)
//   raw  = cublasGemmEx(T, N, 24, 1, 20480, fn, flat)     FP32 PEDANTIC
//        = dot_kernel<float, 128, 0> grid (18, 1, 24) + reduce_1Block_kernel<float, 128, 7>
//          (cuBLAS 13.1.1 on GB10, identified with nsys and matched bit for bit
//          by the component gates): per output j, virtual thread g of
//          18 x 128 keeps acc0/acc1 over e = 2g + 4608 i and e + 1 (fma(fn, x,
//          acc) from +0); per block red[t] = (0 + acc0) + acc1, tree 64..2,
//          partial = red[0] + red[1]; four lanes sum partial slots l, l + 4, ..
//          from +0, ((((0 + r0) + r1) + r2) + r3), y = fma(sum, 1, 0) + 0.
//   mixes = raw * rsqrtf(sum(flat^2) * 0x1.99999ap-15 + 1e-20)   (glue scale_mhc,
//          512 x 1 threads: float4 lanes, ((s0 + s1) + s2) + s3, shared tree
//          256..32, shfl_down 16..1)
//   pre/post/comb = hc_split_sinkhorn_kernel__kernel (admitted cubin, one CTA per row)
// The dot schedule follows the V4-0731 twin (prefill_decode_rows.cu hc_dot_rows)
// with K = 20480 (five 4608-element steps instead of four).
#include "prefill_common_v41.cuh"
#include "prefill_internal_v41.hpp"

#include <array>

namespace mirage_v41_prefill {
namespace {

constexpr int kHcK = 20480;
constexpr int kHcBlocks = 18;
constexpr int kHcSteps = 5;  // ceil(20480 / 4608)
constexpr int kHcOutputs = 12;
constexpr int kHcRowsPerCta = 32;

__global__ void __launch_bounds__(128) mhc_dot_rows(const __nv_bfloat16* __restrict__ hc,
                                                    const float* __restrict__ fn,
                                                    float* __restrict__ partial, int rows) {
  __shared__ float red[kHcOutputs][128];
  const int b = static_cast<int>(blockIdx.x);
  const int j0 = static_cast<int>(blockIdx.y) * kHcOutputs;
  const int row0 = static_cast<int>(blockIdx.z) * kHcRowsPerCta;
  const int t = static_cast<int>(threadIdx.x);
  const int g = b * 128 + t;
  float f0[kHcOutputs][kHcSteps], f1[kHcOutputs][kHcSteps];
#pragma unroll
  for (int jj = 0; jj < kHcOutputs; ++jj)
#pragma unroll
    for (int i = 0; i < kHcSteps; ++i) {
      const int e = 2 * g + 4608 * i;
      f0[jj][i] = e < kHcK ? fn[static_cast<std::size_t>(j0 + jj) * kHcK + e] : 0.0F;
      f1[jj][i] = e < kHcK ? fn[static_cast<std::size_t>(j0 + jj) * kHcK + e + 1] : 0.0F;
    }
  for (int r = 0; r < kHcRowsPerCta; ++r) {
    const int row = row0 + r;
    if (row >= rows) break;  // uniform
    const auto* x = reinterpret_cast<const unsigned*>(hc + static_cast<std::size_t>(row) * kHcK);
    float x0[kHcSteps], x1[kHcSteps];
#pragma unroll
    for (int i = 0; i < kHcSteps; ++i) {
      const int e = 2 * g + 4608 * i;
      const unsigned pair = e < kHcK ? x[e / 2] : 0U;
      x0[i] = bf_lo(pair);
      x1[i] = bf_hi(pair);
    }
#pragma unroll
    for (int jj = 0; jj < kHcOutputs; ++jj) {
      float acc0 = 0.0F, acc1 = 0.0F;
#pragma unroll
      for (int i = 0; i < kHcSteps; ++i)
        if (2 * g + 4608 * i < kHcK) {
          acc0 = fma_rn(f0[jj][i], x0[i], acc0);
          acc1 = fma_rn(f1[jj][i], x1[i], acc1);
        }
      red[jj][t] = add_rn(add_rn(0.0F, acc0), acc1);
    }
    __syncthreads();
    if (t < 64) {
#pragma unroll
      for (int jj = 0; jj < kHcOutputs; ++jj) red[jj][t] = add_rn(red[jj][t], red[jj][t + 64]);
    }
    __syncthreads();
    if (t < 32) {
#pragma unroll
      for (int jj = 0; jj < kHcOutputs; ++jj) {
        float v = add_rn(red[jj][t], red[jj][t + 32]);
#pragma unroll
        for (int h = 16; h > 0; h >>= 1) v = add_rn(v, __shfl_down_sync(0xffffffffU, v, h));
        if (t == 0) partial[(static_cast<std::size_t>(row) * 24 + j0 + jj) * kHcBlocks + b] = v;
      }
    }
    __syncthreads();
  }
}

__global__ void mhc_reduce_rows(const float* __restrict__ partial, float* __restrict__ mixes,
                                long long outputs) {
  const long long o = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (o >= outputs) return;
  const float* p = partial + o * kHcBlocks;
  float lane[4];
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    float v = 0.0F;
    for (int j = l; j < 32; j += 4) v = add_rn(j < kHcBlocks ? p[j] : 0.0F, v);
    lane[l] = v;
  }
  float sum = add_rn(0.0F, lane[0]);
  sum = add_rn(sum, lane[1]);
  sum = add_rn(sum, lane[2]);
  sum = add_rn(sum, lane[3]);
  mixes[o] = add_rn(fma_rn(sum, 1.0F, 0.0F), 0.0F);
}

// glue deepseek_v41_scale_mhc at tokens == 1 (block 512 x 1) on the bf16 row.
__global__ void __launch_bounds__(512) mhc_scale_rows(const __nv_bfloat16* __restrict__ hc,
                                                      float* __restrict__ mixes) {
  const int row = static_cast<int>(blockIdx.x);
  const auto* vectors = reinterpret_cast<const uint2*>(hc + static_cast<std::size_t>(row) * kHcK);
  float* m = mixes + static_cast<std::size_t>(row) * 24;
  const int t = static_cast<int>(threadIdx.x);
  float sums[4]{};
  for (int index = t; index < kHcK / 4; index += 512) {
    const uint2 v = vectors[index];
    const float a = bf_lo(v.x), b = bf_hi(v.x), c = bf_lo(v.y), d = bf_hi(v.y);
    sums[0] = add_rn(sums[0], mul_rn(a, a));
    sums[1] = add_rn(sums[1], mul_rn(b, b));
    sums[2] = add_rn(sums[2], mul_rn(c, c));
    sums[3] = add_rn(sums[3], mul_rn(d, d));
  }
  float square_sum = add_rn(add_rn(add_rn(sums[0], sums[1]), sums[2]), sums[3]);
  __shared__ float partial[512];
  partial[t] = square_sum;
  for (int offset = 256; offset >= 32; offset /= 2) {
    __syncthreads();
    if (t < offset) {
      square_sum = add_rn(square_sum, partial[t + offset]);
      partial[t] = square_sum;
    }
  }
  __syncthreads();
  if (t < 32) {
    for (int offset = 16; offset != 0; offset /= 2)
      square_sum = add_rn(square_sum, __shfl_down_sync(0xffffffffU, square_sum, offset));
  }
  __shared__ float scale;
  if (t == 0) scale = rsqrtf(add_rn(mul_rn(square_sum, 0x1.99999ap-15F), 1e-20F));
  __syncthreads();
  if (t < 24) m[t] = mul_rn(m[t], scale);
}

// glue deepseek_v41_hc_post per element; one thread owns a column of all four
// copies, so the update can be in place.
__global__ void __launch_bounds__(256) hc_post_rows(const __nv_bfloat16* __restrict__ branch_in,
                                                    __nv_bfloat16* hc, const float* __restrict__ post,
                                                    const float* __restrict__ comb) {
  const int column = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  if (column >= 5120) return;
  __nv_bfloat16* h = hc + static_cast<std::size_t>(row) * 4 * 5120;
  const float* p = post + row * 4;
  const float* c = comb + row * 16;
  const float branch = __bfloat162float(branch_in[static_cast<std::size_t>(row) * 5120 + column]);
  float residual[4];
#pragma unroll
  for (int source = 0; source < 4; ++source) residual[source] = __bfloat162float(h[source * 5120 + column]);
  float out[4];
#pragma unroll
  for (int destination = 0; destination < 4; ++destination) {
    float residual_sum = 0.0F;
#pragma unroll
    for (int source = 0; source < 4; ++source)
      residual_sum = add_rn(residual_sum, mul_rn(c[source * 4 + destination], residual[source]));
    out[destination] = add_rn(mul_rn(p[destination], branch), residual_sum);
  }
#pragma unroll
  for (int destination = 0; destination < 4; ++destination)
    h[destination * 5120 + column] = __float2bfloat16_rn(out[destination]);
}

}  // namespace

std::size_t mhc_scratch_floats(int rows) { return static_cast<std::size_t>(rows) * 24 * (kHcBlocks + 1); }

cudaError_t mhc_mixes(const MirageV41Prefill& k, const void* hc, const float* fn, const float* scale,
                      const float* base, float* scratch, float* pre, float* post, float* comb, int rows,
                      cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  float* partial = scratch;
  float* mixes = scratch + static_cast<std::size_t>(rows) * 24 * kHcBlocks;
  const dim3 grid(kHcBlocks, 24 / kHcOutputs, static_cast<unsigned>((rows + kHcRowsPerCta - 1) / kHcRowsPerCta));
  mhc_dot_rows<<<grid, 128, 0, stream>>>(static_cast<const __nv_bfloat16*>(hc), fn, partial, rows);
  mark_stage("mhc.dot", stream);
  const long long outputs = static_cast<long long>(rows) * 24;
  mhc_reduce_rows<<<static_cast<unsigned>((outputs + 255) / 256), 256, 0, stream>>>(partial, mixes, outputs);
  mark_stage("mhc.reduce", stream);
  mhc_scale_rows<<<static_cast<unsigned>(rows), 512, 0, stream>>>(static_cast<const __nv_bfloat16*>(hc), mixes);
  mark_stage("mhc.scale", stream);
  if (const cudaError_t status = cudaGetLastError(); status != cudaSuccess) return status;
  CUdeviceptr comb_arg = reinterpret_cast<CUdeviceptr>(comb), base_arg = reinterpret_cast<CUdeviceptr>(base),
              scale_arg = reinterpret_cast<CUdeviceptr>(scale), mixes_arg = reinterpret_cast<CUdeviceptr>(mixes),
              post_arg = reinterpret_cast<CUdeviceptr>(post), pre_arg = reinterpret_cast<CUdeviceptr>(pre);
  int n = rows;
  std::array<void*, 7> arguments{&comb_arg, &base_arg, &scale_arg, &mixes_arg, &post_arg, &pre_arg, &n};
  return cuLaunchKernel(k.mhc_split, static_cast<unsigned>(rows), 1, 1, 64, 1, 1, 96,
                        reinterpret_cast<CUstream>(stream), arguments.data(), nullptr) == CUDA_SUCCESS
             ? cudaSuccess
             : cudaErrorLaunchFailure;
}

cudaError_t hc_post_inplace(const void* branch, void* hc, const float* post, const float* comb, int rows,
                            cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  hc_post_rows<<<dim3(20, static_cast<unsigned>(rows)), 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(branch), static_cast<__nv_bfloat16*>(hc), post, comb);
  return cudaGetLastError();
}

}  // namespace mirage_v41_prefill
