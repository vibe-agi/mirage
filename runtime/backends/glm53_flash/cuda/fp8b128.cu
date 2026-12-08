// GLM-5.3-Flash block-FP8 linear (W8A8, 128 x 128 weight blocks, dynamic 1 x 128 activation groups) for few
// rows (decode and verify spans, rows <= 16). Contract (runtime/experiments/glm53_flash/official_reference/
// w8a8.py, quantizer = vLLM v0.33.0 _per_token_group_quant_fp8):
//
//   act_quant:  s[r][g] = fmaxf(max_k |x[r][128 g + k]|, 1e-10f) * (1.0f / 448.0f)          (FP32)
//               q[r][k] = e4m3_rn_satfinite(clamp(x[r][k] / s[r][g], -448, 448))           (IEEE division)
//   gemv:       for every 128-wide group g, ascending:
//                 p   = sum of the group's 4 m16n8k32 E4M3 MMAs chained from +0           (FP32, hardware order)
//                 acc = fmaf(p, s[r][g] * w_scale[n / 128][g], acc)                        (FP32, rn)
//               y[r][n] = bf16_rn(acc)
//
// The quantizer is bit-exact against the reference; the GEMV equals the reference formula to FP32 rounding
// (the per-group sums and their scaled sum are FP32 in both, in a different order). Layout: x [rows][K] BF16,
// W [N][K] E4M3 row-major (the checkpoint's [out][in]), w_scale [ceil(N/128)][K/128] FP32, y [rows][ldy] BF16.
// K must be a multiple of 128, N of 8.
#include "mirage/backends/glm53_flash/pdl.cuh"
#include "mirage/backends/glm53_flash/fp8b128.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace {

constexpr int kGroup = 128;
constexpr int kWarps = 4;

__device__ __forceinline__ unsigned char e4m3_rn(float v) {
  unsigned short pair;
  // cvt.rn.satfinite.e4m3x2.f32 d, a, b packs (a -> high byte, b -> low byte).
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(pair) : "f"(0.0f), "f"(v));
  return static_cast<unsigned char>(pair & 0xffU);
}

// One warp per (row, 128-group): 4 values per lane.
__global__ void act_quant_128(const __nv_bfloat16* __restrict__ x, long long ldx, int rows, int k,
                              std::uint8_t* __restrict__ q, float* __restrict__ s) {
  glm53_pdl::wait();
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x % 32;
  const int groups = k / kGroup;
  if (warp >= rows * groups) return;
  const int r = warp / groups, g = warp % groups;
  const __nv_bfloat16* src = x + r * ldx + g * kGroup;
  float v[4];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = __bfloat162float(src[lane + 32 * i]);
    amax = fmaxf(amax, fabsf(v[i]));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, off));
  const float scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
  std::uint8_t* dst = q + static_cast<long long>(r) * k + g * kGroup;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float t = fminf(fmaxf(__fdiv_rn(v[i], scale), -448.0f), 448.0f);
    dst[lane + 32 * i] = e4m3_rn(t);
  }
  if (lane == 0) s[r * groups + g] = scale;
}

__device__ __forceinline__ void mma_acc(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                        unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 load_u128(const std::uint8_t* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

// Grid: N / (8 * kWarps) CTAs; one warp per 8-column tile. A (the quantized rows, rows <= 16) and the
// activation scales are read through L1.
//
// K order inside a 128-group (the group sum is order-free; only the MMA's internal rounding order changes):
// lane (row group gr, quad qd) streams the 32 contiguous bytes [32 qd, 32 qd + 32) of its W row with two
// 16-byte loads; for MMA j (0..3) its B registers are bytes 8 j .. 8 j + 3 and 8 j + 4 .. 8 j + 7 of that
// span, and its A registers the same bytes of A rows gr and gr + 8. Every lane therefore multiplies matching
// physical k on both operands, and each MMA covers 32 distinct k of the group.
__global__ void __launch_bounds__(kWarps * 32) gemv_128(const std::uint8_t* __restrict__ qa,
                                                        const float* __restrict__ sa, int rows, int k,
                                                        const std::uint8_t* __restrict__ w,
                                                        const float* __restrict__ w_scale, int n,
                                                        __nv_bfloat16* __restrict__ y, long long ldy) {
  glm53_pdl::wait();
  const int groups = k / kGroup;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n0 = (blockIdx.x * kWarps + warp) * 8;
  if (n0 >= n) return;
  const int gr = lane / 4, qd = lane % 4;
  const std::uint8_t* wrow = w + static_cast<long long>(n0 + gr) * k + 32 * qd;
  // A rows gr and gr + 8 and their scales straight from global memory through L1 (every warp of the CTA reads
  // the same rows; any K); rows >= `rows` are zero registers and zero scales.
  const bool live0 = gr < rows, live1 = gr + 8 < rows;
  const std::uint8_t* arow0 = qa + static_cast<long long>(live0 ? gr : 0) * k + 32 * qd;
  const std::uint8_t* arow1 = qa + static_cast<long long>(live1 ? gr + 8 : 0) * k + 32 * qd;
  const float* sx0 = sa + static_cast<long long>(live0 ? gr : 0) * groups;
  const float* sx1 = sa + static_cast<long long>(live1 ? gr + 8 : 0) * groups;
  const uint4 zero = make_uint4(0, 0, 0, 0);
  const float* wsc = w_scale + static_cast<long long>(n0 / kGroup) * groups;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};  // (row gr, col 2qd), (gr, 2qd+1), (gr+8, 2qd), (gr+8, 2qd+1)
  uint4 b_lo = load_u128(wrow), b_hi = load_u128(wrow + 16);
  for (int g = 0; g < groups; ++g) {
    const uint4 cur_lo = b_lo, cur_hi = b_hi;
    if (g + 1 < groups) {  // next group's weights in flight while this group multiplies
      b_lo = load_u128(wrow + (g + 1) * kGroup);
      b_hi = load_u128(wrow + (g + 1) * kGroup + 16);
    }
    const uint4 a0v = live0 ? __ldg(reinterpret_cast<const uint4*>(arow0 + g * kGroup)) : zero;
    const uint4 a0w = live0 ? __ldg(reinterpret_cast<const uint4*>(arow0 + g * kGroup + 16)) : zero;
    const uint4 a1v = live1 ? __ldg(reinterpret_cast<const uint4*>(arow1 + g * kGroup)) : zero;
    const uint4 a1w = live1 ? __ldg(reinterpret_cast<const uint4*>(arow1 + g * kGroup + 16)) : zero;
    float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    mma_acc(p, a0v.x, a1v.x, a0v.y, a1v.y, cur_lo.x, cur_lo.y);
    mma_acc(p, a0v.z, a1v.z, a0v.w, a1v.w, cur_lo.z, cur_lo.w);
    mma_acc(p, a0w.x, a1w.x, a0w.y, a1w.y, cur_hi.x, cur_hi.y);
    mma_acc(p, a0w.z, a1w.z, a0w.w, a1w.w, cur_hi.z, cur_hi.w);
    const float ws = wsc[g];
    const float s0 = live0 ? __ldg(sx0 + g) * ws : 0.0f, s1 = live1 ? __ldg(sx1 + g) * ws : 0.0f;
    acc[0] = fmaf(p[0], s0, acc[0]);
    acc[1] = fmaf(p[1], s0, acc[1]);
    acc[2] = fmaf(p[2], s1, acc[2]);
    acc[3] = fmaf(p[3], s1, acc[3]);
  }
  const int c = n0 + 2 * qd;
  if (gr < rows) {
    y[gr * ldy + c] = __float2bfloat16_rn(acc[0]);
    y[gr * ldy + c + 1] = __float2bfloat16_rn(acc[1]);
  }
  if (gr + 8 < rows) {
    y[(gr + 8) * ldy + c] = __float2bfloat16_rn(acc[2]);
    y[(gr + 8) * ldy + c + 1] = __float2bfloat16_rn(acc[3]);
  }
}

}  // namespace

extern "C" cudaError_t mirage_glm53_act_quant_128(const void* x, long long ldx, int rows, int k, void* q, float* s,
                                                  cudaStream_t stream) {
  if (rows <= 0 || rows > 16 || k <= 0 || k % kGroup != 0) return cudaErrorInvalidValue;
  const int warps = rows * (k / kGroup);
  glm53_pdl::launch(act_quant_128, (warps + 7) / 8, 256, 0, stream, static_cast<const __nv_bfloat16*>(x), ldx, rows, k,
                                                     static_cast<std::uint8_t*>(q), s);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_fp8b128_gemv(const void* qa, const float* sa, int rows, int k, const void* w,
                                                 const float* w_scale, int n, void* y, long long ldy,
                                                 cudaStream_t stream) {
  if (rows <= 0 || rows > 16 || k <= 0 || k % kGroup != 0 || n <= 0 || n % 8 != 0) return cudaErrorInvalidValue;
  const int ctas = (n / 8 + kWarps - 1) / kWarps;
  glm53_pdl::launch(gemv_128, ctas, kWarps * 32, 0, stream, static_cast<const std::uint8_t*>(qa), sa, rows, k,
                                                static_cast<const std::uint8_t*>(w), w_scale, n,
                                                static_cast<__nv_bfloat16*>(y), ldy);
  return cudaGetLastError();
}
