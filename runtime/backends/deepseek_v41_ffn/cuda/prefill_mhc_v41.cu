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
//
// P2 (default; MIRAGE_V41_PREFILL_MHC_FUSED=0 restores the three kernels
// above): mhc_mix_rows is one launch that reads hc once. Its dot CTAs keep the
// per-thread chains of mhc_dot_rows (6 of the 24 outputs per CTA, the next
// row's x loaded while a row is computed) and stage 4 rows of red[6][128] at a
// time, then each warp folds whole (row, output) trees in registers (lane l
// holds t = l, l + 32, l + 64, l + 96: the same adds as the shared 64 / 32
// steps, then the same shuffles), so a row costs no barrier of its own. The
// four output quarters of a row group run side by side, so a row is read from
// DRAM about once. Beside them, one CTA per
// row computes scale_mhc's sum of squares (128 threads as its 512: thread t
// keeps t, t + 128, t + 256, t + 384, the 256 and 128 steps in registers, the
// 64 and 32 steps in shared memory, the same shuffles) while the dot CTAs of the
// same 32 rows read them, so the row comes from L2. The scale parks in the
// row's mixes[0] until mhc_reduce_scale_rows (one warp per row: every lane
// reads it before any lane writes) multiplies the reduced mixes by it.
#include "prefill_common_v41.cuh"
#include "prefill_internal_v41.hpp"
#include "mirage/backends/deepseek_v41_ffn/mhc_split_v41.h"

#include <array>
#include <cstdint>
#include <cstdlib>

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
  MIRAGE_V41_PDL_ENTRY();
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
  MIRAGE_V41_PDL_ENTRY();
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
  MIRAGE_V41_PDL_ENTRY();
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

// ---- P2: mixes in one read of hc ----------------------------------------------
// Measured on GB10 (4,096 rows, both mixes of a layer): 6 outputs per dot CTA
// and 4 staged rows 1.9 ms (12 / 8: 3.1 ms; 12 / 4: 2.4; 4 / 4: 2.1; 8 / 4:
// 2.2; 6 / 8: 2.6) against 4.0 ms for mhc_dot_rows + mhc_scale_rows.
constexpr int kMixOutputs = 6;  // outputs per dot CTA (grid.y = 24 / kMixOutputs)
constexpr int kMixBatch = 4;    // rows of red[kMixOutputs][128] staged per barrier pair
constexpr int kMixSquareCtas = kHcRowsPerCta;  // one sum-of-squares CTA per row of the group

__device__ __forceinline__ void mix_square_row(const __nv_bfloat16* __restrict__ hc, float* __restrict__ mixes,
                                               float* shared, int row) {
  // scale_mhc's 512 threads: virtual thread v = tid + 128 q sums vectors v + 512 n (n = 0..9).
  const int tid = static_cast<int>(threadIdx.x);
  const auto* vectors = reinterpret_cast<const uint2*>(hc + static_cast<std::size_t>(row) * kHcK);
  float sums[4][4]{};
#pragma unroll
  for (int n = 0; n < kHcK / 4 / 512; ++n)
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint2 v = vectors[tid + 128 * q + 512 * n];
      const float a = bf_lo(v.x), b = bf_hi(v.x), c = bf_lo(v.y), d = bf_hi(v.y);
      sums[q][0] = add_rn(sums[q][0], mul_rn(a, a));
      sums[q][1] = add_rn(sums[q][1], mul_rn(b, b));
      sums[q][2] = add_rn(sums[q][2], mul_rn(c, c));
      sums[q][3] = add_rn(sums[q][3], mul_rn(d, d));
    }
  float square[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) square[q] = add_rn(add_rn(add_rn(sums[q][0], sums[q][1]), sums[q][2]), sums[q][3]);
  // Offsets 256 (v < 256: q 0 += q 2, q 1 += q 3) and 128 (q 0 += q 1) stay in registers.
  float square_sum = add_rn(add_rn(square[0], square[2]), add_rn(square[1], square[3]));
  shared[tid] = square_sum;
  __syncthreads();
  if (tid < 64) {
    square_sum = add_rn(square_sum, shared[tid + 64]);
    shared[tid] = square_sum;
  }
  __syncthreads();
  if (tid < 32) {
    square_sum = add_rn(square_sum, shared[tid + 32]);
    for (int offset = 16; offset != 0; offset /= 2)
      square_sum = add_rn(square_sum, __shfl_down_sync(0xffffffffU, square_sum, offset));
    if (tid == 0)  // parked in the row's mixes[0] for mhc_reduce_scale_rows
      mixes[static_cast<std::size_t>(row) * 24] = rsqrtf(add_rn(mul_rn(square_sum, 0x1.99999ap-15F), 1e-20F));
  }
}

// grid (kHcBlocks + kMixSquareCtas, 24 / kMixOutputs, row groups of kHcRowsPerCta).
__global__ void __launch_bounds__(128) mhc_mix_rows(const __nv_bfloat16* __restrict__ hc,
                                                    const float* __restrict__ fn, float* __restrict__ partial,
                                                    float* __restrict__ mixes, int rows) {
  MIRAGE_V41_PDL_ENTRY();
  __shared__ float red[kMixBatch][kMixOutputs][128];
  const int b = static_cast<int>(blockIdx.x);
  const int row0 = static_cast<int>(blockIdx.z) * kHcRowsPerCta;
  if (b >= kHcBlocks) {
    const int row = row0 + b - kHcBlocks;
    if (blockIdx.y == 0 && row < rows) mix_square_row(hc, mixes, &red[0][0][0], row);
    return;
  }
  const int j0 = static_cast<int>(blockIdx.y) * kMixOutputs;
  const int t = static_cast<int>(threadIdx.x), warp = t >> 5, lane = t & 31;
  const int g = b * 128 + t;
  float f0[kMixOutputs][kHcSteps], f1[kMixOutputs][kHcSteps];
#pragma unroll
  for (int jj = 0; jj < kMixOutputs; ++jj)
#pragma unroll
    for (int i = 0; i < kHcSteps; ++i) {
      const int e = 2 * g + 4608 * i;  // even: the pair is one 8-byte load
      const float2 f = e < kHcK ? *reinterpret_cast<const float2*>(fn + static_cast<std::size_t>(j0 + jj) * kHcK + e)
                                : make_float2(0.0F, 0.0F);
      f0[jj][i] = f.x;
      f1[jj][i] = f.y;
    }
  const int group_rows = min(kHcRowsPerCta, rows - row0);
  // x pairs of the next row are loaded while this row is computed.
  unsigned next[kHcSteps];
  auto load = [&](int row) {
    const auto* x = reinterpret_cast<const unsigned*>(hc + static_cast<std::size_t>(row) * kHcK);
#pragma unroll
    for (int i = 0; i < kHcSteps; ++i) {
      const int e = 2 * g + 4608 * i;
      next[i] = e < kHcK ? x[e / 2] : 0U;
    }
  };
  load(row0);
  for (int r0 = 0; r0 < group_rows; r0 += kMixBatch) {
    const int batch = min(kMixBatch, group_rows - r0);
    for (int r = 0; r < batch; ++r) {
      float x0[kHcSteps], x1[kHcSteps];
#pragma unroll
      for (int i = 0; i < kHcSteps; ++i) {
        x0[i] = bf_lo(next[i]);
        x1[i] = bf_hi(next[i]);
      }
      if (r0 + r + 1 < group_rows) load(row0 + r0 + r + 1);
#pragma unroll
      for (int jj = 0; jj < kMixOutputs; ++jj) {
        float acc0 = 0.0F, acc1 = 0.0F;
#pragma unroll
        for (int i = 0; i < kHcSteps; ++i)
          if (2 * g + 4608 * i < kHcK) {
            acc0 = fma_rn(f0[jj][i], x0[i], acc0);
            acc1 = fma_rn(f1[jj][i], x1[i], acc1);
          }
        red[r][jj][t] = add_rn(add_rn(0.0F, acc0), acc1);
      }
    }
    __syncthreads();
    for (int tree = warp; tree < batch * kMixOutputs; tree += 4) {
      const float* p = red[tree / kMixOutputs][tree % kMixOutputs];
      float v = add_rn(add_rn(p[lane], p[lane + 64]), add_rn(p[lane + 32], p[lane + 96]));
#pragma unroll
      for (int h = 16; h > 0; h >>= 1) v = add_rn(v, __shfl_down_sync(0xffffffffU, v, h));
      if (lane == 0)
        partial[(static_cast<std::size_t>(row0 + r0 + tree / kMixOutputs) * 24 + j0 + tree % kMixOutputs) * kHcBlocks +
                b] = v;
    }
    __syncthreads();
  }
}

// mhc_reduce_rows then scale_mhc's multiply, one warp per row (lane j: output j).
__global__ void __launch_bounds__(256) mhc_reduce_scale_rows(const float* __restrict__ partial, float* mixes,
                                                             int rows) {
  MIRAGE_V41_PDL_ENTRY();
  const int row = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int j = static_cast<int>(threadIdx.x & 31);
  if (row >= rows) return;  // warp-uniform
  float* m = mixes + static_cast<std::size_t>(row) * 24;
  const float scale = m[0];  // parked by mix_square_row
  __syncwarp();
  if (j >= 24) return;
  const float* p = partial + (static_cast<std::size_t>(row) * 24 + j) * kHcBlocks;
  float lane[4];
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    float v = 0.0F;
    for (int jj = l; jj < 32; jj += 4) v = add_rn(jj < kHcBlocks ? p[jj] : 0.0F, v);
    lane[l] = v;
  }
  float sum = add_rn(0.0F, lane[0]);
  sum = add_rn(sum, lane[1]);
  sum = add_rn(sum, lane[2]);
  sum = add_rn(sum, lane[3]);
  m[j] = mul_rn(add_rn(fma_rn(sum, 1.0F, 0.0F), 0.0F), scale);
}


// P2: glue deepseek_v41_hc_pre then deepseek_v41_rmsnorm (5120 elements, the
// decode's one CTA of 512 x 1 threads per row) in one pass: thread t computes
// the hc_pre columns of its rmsnorm vectors (4 (t + 512 i) .. + 3) with
// hc_pre's arithmetic, keeps the BF16 row in shared memory for the output loop
// and sums the squares of exactly the values rmsnorm reads back, in rmsnorm's
// order; tree, scale and output are rmsnorm's. hc is read once and the
// unnormalized row never goes to memory.
__global__ void __launch_bounds__(512) hc_pre_norm_rows(const __nv_bfloat16* __restrict__ hc,
                                                        const float* __restrict__ pre,
                                                        const __nv_bfloat16* __restrict__ weight,
                                                        __nv_bfloat16* __restrict__ out) {
  MIRAGE_V41_PDL_ENTRY();
  constexpr int kElements = 5120, kVectors = kElements / 4;
  __shared__ __align__(16) __nv_bfloat16 row_x[kElements];
  __shared__ float partial[512];
  __shared__ float scale;
  const int row = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);
  const __nv_bfloat16* in = hc + static_cast<std::size_t>(row) * 4 * kElements;
  float p[4];
#pragma unroll
  for (int copy = 0; copy < 4; ++copy) p[copy] = pre[row * 4 + copy];
  float sums[4]{};
  for (int index = t; index < kVectors; index += 512) {
    uint2 v[4];
#pragma unroll
    for (int copy = 0; copy < 4; ++copy)
      v[copy] = *reinterpret_cast<const uint2*>(in + copy * kElements + 4 * index);
    unsigned short bits[4];
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      float sum = 0.0F;
#pragma unroll
      for (int copy = 0; copy < 4; ++copy) {
        const unsigned word = lane < 2 ? v[copy].x : v[copy].y;
        sum = add_rn(sum, mul_rn(p[copy], (lane & 1) ? bf_hi(word) : bf_lo(word)));
      }
      bits[lane] = bf16_bits(sum);
      const float value = bf(bits[lane]);
      sums[lane] = add_rn(sums[lane], mul_rn(value, value));
    }
    *reinterpret_cast<uint2*>(row_x + 4 * index) =
        make_uint2(static_cast<unsigned>(bits[0]) | (static_cast<unsigned>(bits[1]) << 16),
                   static_cast<unsigned>(bits[2]) | (static_cast<unsigned>(bits[3]) << 16));
  }
  float square_sum = add_rn(add_rn(add_rn(sums[0], sums[1]), sums[2]), sums[3]);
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
  if (t == 0) scale = rsqrtf(add_rn(mul_rn(square_sum, 0x1.99999ap-13F), 1e-20F));
  __syncthreads();  // also publishes row_x
  const float s = scale;
  __nv_bfloat16* o = out + static_cast<std::size_t>(row) * kElements;
  for (int index = t; index < kVectors; index += 512) {
    const uint2 x = *reinterpret_cast<const uint2*>(row_x + 4 * index);
    const uint2 w = *reinterpret_cast<const uint2*>(weight + 4 * index);
    const float n0 = mul_rn(bf_lo(x.x), s), n1 = mul_rn(bf_hi(x.x), s), n2 = mul_rn(bf_lo(x.y), s),
                n3 = mul_rn(bf_hi(x.y), s);
    *reinterpret_cast<uint2*>(o + 4 * index) =
        make_uint2(pack_bf16(mul_rn(bf_lo(w.x), n0), mul_rn(bf_hi(w.x), n1)),
                   pack_bf16(mul_rn(bf_lo(w.y), n2), mul_rn(bf_hi(w.y), n3)));
  }
}

// glue deepseek_v41_hc_post per element; one thread owns a column of all four
// copies, so the update can be in place.
__global__ void __launch_bounds__(256) hc_post_rows(const __nv_bfloat16* __restrict__ branch_in,
                                                    __nv_bfloat16* hc, const float* __restrict__ post,
                                                    const float* __restrict__ comb) {
  MIRAGE_V41_PDL_ENTRY();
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

bool mhc_fused_enabled() {
  const char* value = std::getenv("MIRAGE_V41_PREFILL_MHC_FUSED");
  return value == nullptr || value[0] != '0';
}

cudaError_t mhc_mix_part(const void* hc, const float* fn, float* scratch, int rows, int row0, int count,
                         cudaStream_t stream) {
  if (count <= 0) return cudaSuccess;
  if (row0 < 0 || row0 + count > rows) return cudaErrorInvalidValue;
  float* partial = scratch + static_cast<std::size_t>(row0) * 24 * kHcBlocks;
  float* mixes = scratch + static_cast<std::size_t>(rows) * 24 * kHcBlocks + static_cast<std::size_t>(row0) * 24;
  const unsigned groups = static_cast<unsigned>((count + kHcRowsPerCta - 1) / kHcRowsPerCta);
  pdl_launch(mhc_mix_rows, dim3(dim3(kHcBlocks + kMixSquareCtas, 24 / kMixOutputs, groups)), dim3(128), 0, stream,
             static_cast<const __nv_bfloat16*>(hc) + static_cast<std::size_t>(row0) * kHcK, fn, partial, mixes, count);
  return cudaGetLastError();
}

cudaError_t mhc_mix_finish(const MirageV41Prefill& k, const float* scale, const float* base, float* scratch,
                           float* pre, float* post, float* comb, int rows, cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  float* partial = scratch;
  float* mixes = scratch + static_cast<std::size_t>(rows) * 24 * kHcBlocks;
  pdl_launch(mhc_reduce_scale_rows, dim3(static_cast<unsigned>((rows + 7) / 8)), dim3(256), 0, stream, partial, mixes,
             rows);
  mark_stage("mhc.reduce", stream);
  if (const cudaError_t status = cudaGetLastError(); status != cudaSuccess) return status;
  return mhc_split(k, scale, base, mixes, pre, post, comb, rows, stream);
}

cudaError_t mhc_mixes(const MirageV41Prefill& k, const void* hc, const float* fn, const float* scale,
                      const float* base, float* scratch, float* pre, float* post, float* comb, int rows,
                      cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  if (mhc_fused_enabled()) {
    const cudaError_t status = mhc_mix_part(hc, fn, scratch, rows, 0, rows, stream);
    mark_stage("mhc.mix", stream);
    return status != cudaSuccess ? status : mhc_mix_finish(k, scale, base, scratch, pre, post, comb, rows, stream);
  }
  float* partial = scratch;
  float* mixes = scratch + static_cast<std::size_t>(rows) * 24 * kHcBlocks;
  const unsigned groups = static_cast<unsigned>((rows + kHcRowsPerCta - 1) / kHcRowsPerCta);
  pdl_launch(mhc_dot_rows, dim3(dim3(kHcBlocks, 24 / kHcOutputs, groups)), dim3(128), 0, stream,
             static_cast<const __nv_bfloat16*>(hc), fn, partial, rows);
  mark_stage("mhc.dot", stream);
  const long long outputs = static_cast<long long>(rows) * 24;
  pdl_launch(mhc_reduce_rows, dim3(static_cast<unsigned>((outputs + 255) / 256)), dim3(256), 0, stream, partial, mixes,
             outputs);
  mark_stage("mhc.reduce", stream);
  pdl_launch(mhc_scale_rows, dim3(static_cast<unsigned>(rows)), dim3(512), 0, stream,
             static_cast<const __nv_bfloat16*>(hc), mixes);
  mark_stage("mhc.scale", stream);
  if (const cudaError_t status = cudaGetLastError(); status != cudaSuccess) return status;
  return mhc_split(k, scale, base, mixes, pre, post, comb, rows, stream);
}

// The admitted Sinkhorn cubin (one CTA per row) on the scaled mixes, or its PDL twin
// (MIRAGE_V41_MHC_SPLIT_TWIN=1; cuda/mhc_split_v41.cu: the same instructions, same bits),
// so the edges from mhc_reduce_scale_rows and to hc_pre_norm_rows overlap.
cudaError_t mhc_split(const MirageV41Prefill& k, const float* scale, const float* base, const float* mixes,
                      float* pre, float* post, float* comb, int rows, cudaStream_t stream) {
  if (mirage_v41_mhc_split_twin_enabled())
    return mirage_v41_mhc_split(comb, base, scale, mixes, post, pre, rows, stream);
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

cudaError_t hc_pre_norm(const void* hc, const float* pre, const void* weight, void* out, int rows,
                        cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  if (reinterpret_cast<std::uintptr_t>(hc) % 8 != 0 || reinterpret_cast<std::uintptr_t>(weight) % 8 != 0 ||
      reinterpret_cast<std::uintptr_t>(out) % 8 != 0)
    return cudaErrorInvalidValue;
  pdl_launch(hc_pre_norm_rows, dim3(static_cast<unsigned>(rows)), dim3(512), 0, stream,
             static_cast<const __nv_bfloat16*>(hc), pre, static_cast<const __nv_bfloat16*>(weight),
             static_cast<__nv_bfloat16*>(out));
  return cudaGetLastError();
}

cudaError_t hc_post_inplace(const void* branch, void* hc, const float* post, const float* comb, int rows,
                            cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  pdl_launch(hc_post_rows, dim3(dim3(20, static_cast<unsigned>(rows))), dim3(256), 0, stream,
             static_cast<const __nv_bfloat16*>(branch), static_cast<__nv_bfloat16*>(hc), post, comb);
  return cudaGetLastError();
}

}  // namespace mirage_v41_prefill
