// GLM-5.3-Flash fast prefill phase 2b: exact-order chunk GEMMs -- the few-row GEMVs of gemv.cu (rows <= 16) for a
// whole prefill chunk, bit for bit. y[r][n] = sum_k w[n][k] * x[r][k], BF16 MMAs m16n8k16 with FP32 accumulation.
//
// The contract (gemv.cu, called once per 16-row slice of the chunk) is kept per output element:
//   - row r of the chunk is row r % 16 of slice r / 16, so it sits in the same MMA row (lane gr, register half);
//   - column n sits in the same MMA column (warp column base n - n % 8, lane gr of its B fragment);
//   - the K chunks (64 k w8a16 / 32 k bf16), each lane's contiguous bytes [16 qd, 16 qd + 16), the fragment <-> physical
//     k map and the MMA order inside a chunk (m = 0..3 / 0..1) are gemv.cu's chunk_mma, so every MMA multiplies the
//     same operands in the same positions and accumulates in the same order;
//   - w8a16 weights go through the same conversion (E4M3 -> half -> float * scale -> bf16 rn) with the same scale;
//   - split-K: the GEMV's split count for (n, k) (mirage_glm53_gemv_splits); each split starts from zero and the
//     partials fold as t = 0.0f + p_0 + p_1 + ... in split order; splits == 1 stores the accumulator directly (so a
//     -0.0 stays -0.0, as there); outputs round with __float2bfloat16_rn or stay FP32 as there.
// What changes is the schedule: one CTA = 4 warps x 8 columns (the GEMV's 32-column tile) x 128 rows (8 slices); each
// lane loads and converts its weight chunk once and reuses it for the 8 slices, and the splits run in order inside
// the CTA instead of across CTAs, so each weight streams once per 128 rows instead of once per 16.
#include "mirage/backends/glm53_flash/gemm_exact.h"
#include "mirage/backends/glm53_flash/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace {

constexpr int kWarps = 4;    // warps per CTA (as gemv.cu)
constexpr int kSlices = 8;   // 16-row slices per CTA: 128 rows

__device__ __forceinline__ uint4 load_w(const void* p) {  // gemv.cu's Hint 0 weight load
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                         unsigned b0, unsigned b1) {  // gemv.cu's, verbatim
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned fp8x2_to_bf16x2_scaled(unsigned short two, float s) {  // gemv.cu's, verbatim
  __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(two), __NV_E4M3);
  const __half2 h = *reinterpret_cast<__half2*>(&h2);
  const __nv_bfloat162 b = __floats2bfloat162_rn(__low2float(h) * s, __high2float(h) * s);
  return *reinterpret_cast<const unsigned*>(&b);
}

template <bool Fp8, bool OutF32>
__global__ void __launch_bounds__(kWarps * 32) gemm_exact_kernel(const __nv_bfloat16* __restrict__ x, long long ldx,
                                                                 int rows, int k, const void* __restrict__ w_,
                                                                 const float* __restrict__ row_scale, float scale,
                                                                 int n, void* __restrict__ y, long long ldy,
                                                                 int splits) {
  constexpr int CH = Fp8 ? 64 : 32;  // k per chunk
  constexpr int EB = Fp8 ? 1 : 2;    // weight bytes per element
  constexpr int AE = Fp8 ? 16 : 8;   // activation elements per lane per chunk
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int gr = lane / 4, qd = lane % 4;
  const int n0 = (blockIdx.x * kWarps + warp) * 8;  // this warp's 8 columns (n % 8 == 0: all live or none)
  const int slice0 = blockIdx.y * kSlices;          // this CTA's first 16-row slice
  glm53_pdl::wait();
  if (n0 >= n) return;  // no barrier below: a dead warp may leave
  const std::uint8_t* wrow = static_cast<const std::uint8_t*>(w_) + (static_cast<long long>(n0 + gr) * k) * EB + 16 * qd;
  const float sc = Fp8 ? (row_scale ? row_scale[n0 + gr] : scale) : 0.0f;
  const int nslices = min(kSlices, (rows + 15) / 16 - slice0);  // > 0: the grid covers ceil(rows / 16) slices
  const uint4 z = make_uint4(0, 0, 0, 0);
  const int kspan = k / splits;
  float t[kSlices][4], d[kSlices][4];
#pragma unroll
  for (int i = 0; i < kSlices; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) t[i][j] = 0.0f;
  for (int sp = 0; sp < splits; ++sp) {
    const int k0 = sp * kspan, k1 = k0 + kspan;
#pragma unroll
    for (int i = 0; i < kSlices; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) d[i][j] = 0.0f;
    for (int c = k0; c < k1; c += CH) {
      const uint4 wv = load_w(wrow + static_cast<long long>(c) * EB);
      // the chunk's B fragments, converted once for every slice (gemv.cu converts them per slice: the same values)
      unsigned b0[4], b1[4];
      if constexpr (Fp8) {
        const unsigned wb[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          b0[m] = fp8x2_to_bf16x2_scaled(static_cast<unsigned short>(wb[m] & 0xffffU), sc);
          b1[m] = fp8x2_to_bf16x2_scaled(static_cast<unsigned short>(wb[m] >> 16), sc);
        }
      } else {
        b0[0] = wv.x; b1[0] = wv.y; b0[1] = wv.z; b1[1] = wv.w;
        b0[2] = b1[2] = b0[3] = b1[3] = 0U;  // unused (two MMAs per bf16 chunk)
      }
#pragma unroll
      for (int i = 0; i < kSlices; ++i) {
        if (i >= nslices) break;
        const int R = min(16, rows - (slice0 + i) * 16);  // this slice's rows (the GEMV's `rows`)
        const bool live0 = gr < R, live1 = gr + 8 < R;
        const __nv_bfloat16* a0p = x + static_cast<long long>((slice0 + i) * 16 + (live0 ? gr : 0)) * ldx + AE * qd + c;
        const __nv_bfloat16* a1p = x + static_cast<long long>((slice0 + i) * 16 + (live1 ? gr + 8 : 0)) * ldx + AE * qd + c;
        if constexpr (Fp8) {  // gemv.cu's chunk_mma<true>
          const uint4 x0a = live0 ? __ldg(reinterpret_cast<const uint4*>(a0p)) : z;
          const uint4 x0b = live0 ? __ldg(reinterpret_cast<const uint4*>(a0p + 8)) : z;
          const uint4 x1a = live1 ? __ldg(reinterpret_cast<const uint4*>(a1p)) : z;
          const uint4 x1b = live1 ? __ldg(reinterpret_cast<const uint4*>(a1p + 8)) : z;
          const unsigned xa[8] = {x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w};
          const unsigned xb[8] = {x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w};
#pragma unroll
          for (int m = 0; m < 4; ++m) mma_bf16(d[i], xa[2 * m], xb[2 * m], xa[2 * m + 1], xb[2 * m + 1], b0[m], b1[m]);
        } else {  // gemv.cu's chunk_mma<false>
          const uint4 av = live0 ? __ldg(reinterpret_cast<const uint4*>(a0p)) : z;
          const uint4 aw = live1 ? __ldg(reinterpret_cast<const uint4*>(a1p)) : z;
          mma_bf16(d[i], av.x, aw.x, av.y, aw.y, b0[0], b1[0]);
          mma_bf16(d[i], av.z, aw.z, av.w, aw.w, b0[1], b1[1]);
        }
      }
    }
    if (splits == 1) break;  // stored directly below (gemv.cu: no fold for one split)
#pragma unroll
    for (int i = 0; i < kSlices; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) t[i][j] += d[i][j];  // gemv.cu's t = 0.0f; t += ws[q] in split order
  }
  const int col = n0 + 2 * qd;
#pragma unroll
  for (int i = 0; i < kSlices; ++i) {
    if (i >= nslices) break;
    const int R = min(16, rows - (slice0 + i) * 16);
    const long long r0 = static_cast<long long>(slice0 + i) * 16 + gr;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = splits == 1 ? d[i][j] : t[i][j];
    if constexpr (OutF32) {
      float* yo = static_cast<float*>(y);
      if (gr < R) { yo[r0 * ldy + col] = v[0]; yo[r0 * ldy + col + 1] = v[1]; }
      if (gr + 8 < R) { yo[(r0 + 8) * ldy + col] = v[2]; yo[(r0 + 8) * ldy + col + 1] = v[3]; }
    } else {
      __nv_bfloat16* yo = static_cast<__nv_bfloat16*>(y);
      if (gr < R) { yo[r0 * ldy + col] = __float2bfloat16_rn(v[0]); yo[r0 * ldy + col + 1] = __float2bfloat16_rn(v[1]); }
      if (gr + 8 < R) {
        yo[(r0 + 8) * ldy + col] = __float2bfloat16_rn(v[2]);
        yo[(r0 + 8) * ldy + col + 1] = __float2bfloat16_rn(v[3]);
      }
    }
  }
}

template <bool Fp8>
cudaError_t launch(const void* x, long long ldx, int rows, int k, const void* w, const float* row_scale, float scale,
                   int n, void* y, long long ldy, int out_f32, cudaStream_t stream) {
  constexpr int CH = Fp8 ? 64 : 32;
  if (rows <= 0 || k <= 0 || k % CH != 0 || n <= 0 || n % 8 != 0 || ldx % 8 != 0) return cudaErrorInvalidValue;
  const int splits = mirage_glm53_gemv_splits(Fp8 ? 1 : 0, n, k);
  if (splits < 1 || k % (splits * CH) != 0) return cudaErrorInvalidValue;
  const long long nslices = (rows + 15) / 16;
  const dim3 grid((n + kWarps * 8 - 1) / (kWarps * 8), static_cast<unsigned>((nslices + kSlices - 1) / kSlices));
  if (grid.y > 65535U) return cudaErrorInvalidValue;
  const auto* xp = static_cast<const __nv_bfloat16*>(x);
  if (out_f32)
    glm53_pdl::launch(gemm_exact_kernel<Fp8, true>, grid, kWarps * 32, 0, stream, xp, ldx, rows, k, w, row_scale, scale,
                      n, y, ldy, splits);
  else
    glm53_pdl::launch(gemm_exact_kernel<Fp8, false>, grid, kWarps * 32, 0, stream, xp, ldx, rows, k, w, row_scale, scale,
                      n, y, ldy, splits);
  return cudaGetLastError();
}

template <bool Fp8>
cudaError_t launch_multi(const void* x, long long ldx, int rows, int k, const mirage_glm53_gemv_seg* segs, int count,
                         cudaStream_t stream) {
  if (count <= 0 || count > 8) return cudaErrorInvalidValue;
  for (int i = 0; i < count; ++i) {
    const mirage_glm53_gemv_seg& g = segs[i];
    const cudaError_t e = launch<Fp8>(x, ldx, rows, k, g.w, Fp8 ? g.row_scale : nullptr, Fp8 ? g.scale : 0.0f, g.n, g.y,
                                      g.ldy, g.out_f32, stream);
    if (e != cudaSuccess) return e;
  }
  return cudaSuccess;
}

// Vectorized 1D FP8 E4M3 -> BF16 weight dequantization (16 bytes -> 32 bytes per thread, matching fp8x2_to_bf16x2_scaled).
__global__ void __launch_bounds__(256) deq_fp8_to_bf16_kernel(
    const std::uint8_t* __restrict__ w, const float* __restrict__ row_scale, float scale, int n, int k16,
    __nv_bfloat16* __restrict__ out) {
  glm53_pdl::wait();
  const long long idx = static_cast<long long>(blockIdx.x) * 256 + threadIdx.x;
  const long long total16 = static_cast<long long>(n) * k16;
  if (idx >= total16) return;
  const int r = static_cast<int>(idx / k16);
  const float sc = row_scale ? row_scale[r] : scale;
  const uint4 raw = load_w(w + idx * 16);
  const unsigned wb[4] = {raw.x, raw.y, raw.z, raw.w};
  uint4 o0, o1;
  o0.x = fp8x2_to_bf16x2_scaled(static_cast<unsigned short>(wb[0] & 0xffffU), sc);
  o0.y = fp8x2_to_bf16x2_scaled(static_cast<unsigned short>(wb[0] >> 16), sc);
  o0.z = fp8x2_to_bf16x2_scaled(static_cast<unsigned short>(wb[1] & 0xffffU), sc);
  o0.w = fp8x2_to_bf16x2_scaled(static_cast<unsigned short>(wb[1] >> 16), sc);
  o1.x = fp8x2_to_bf16x2_scaled(static_cast<unsigned short>(wb[2] & 0xffffU), sc);
  o1.y = fp8x2_to_bf16x2_scaled(static_cast<unsigned short>(wb[2] >> 16), sc);
  o1.z = fp8x2_to_bf16x2_scaled(static_cast<unsigned short>(wb[3] & 0xffffU), sc);
  o1.w = fp8x2_to_bf16x2_scaled(static_cast<unsigned short>(wb[3] >> 16), sc);
  __nv_bfloat16* dst = out + idx * 16;
  *reinterpret_cast<uint4*>(dst) = o0;
  *reinterpret_cast<uint4*>(dst + 8) = o1;
}

}  // namespace

extern "C" cudaError_t mirage_glm53_deq_fp8_to_bf16(const void* w, const float* row_scale, float scale, int n, int k,
                                                    void* out, cudaStream_t stream) {
  if (!w || !out || n <= 0 || k <= 0 || k % 16 != 0) return cudaErrorInvalidValue;
  const int k16 = k / 16;
  const long long total16 = static_cast<long long>(n) * k16;
  const long long ctas = (total16 + 255) / 256;
  if (ctas > 0x7fffffffLL) return cudaErrorInvalidValue;
  glm53_pdl::launch(deq_fp8_to_bf16_kernel, static_cast<unsigned>(ctas), 256, 0, stream,
                    static_cast<const std::uint8_t*>(w), row_scale, scale, n, k16, static_cast<__nv_bfloat16*>(out));
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_w8a16_gemm_exact(const void* x, long long ldx, int rows, int k, const void* w,
                                                     const float* row_scale, float scale, int n, void* y,
                                                     long long ldy, int out_f32, cudaStream_t stream) {
  return launch<true>(x, ldx, rows, k, w, row_scale, scale, n, y, ldy, out_f32, stream);
}

extern "C" cudaError_t mirage_glm53_bf16_gemm_exact(const void* x, long long ldx, int rows, int k, const void* w, int n,
                                                    void* y, long long ldy, int out_f32, cudaStream_t stream) {
  return launch<false>(x, ldx, rows, k, w, nullptr, 0.0f, n, y, ldy, out_f32, stream);
}

extern "C" cudaError_t mirage_glm53_w8a16_gemm_exact_multi(const void* x, long long ldx, int rows, int k,
                                                           const mirage_glm53_gemv_seg* segs, int count,
                                                           cudaStream_t stream) {
  return launch_multi<true>(x, ldx, rows, k, segs, count, stream);
}

extern "C" cudaError_t mirage_glm53_bf16_gemm_exact_multi(const void* x, long long ldx, int rows, int k,
                                                          const mirage_glm53_gemv_seg* segs, int count,
                                                          cudaStream_t stream) {
  return launch_multi<false>(x, ldx, rows, k, segs, count, stream);
}
