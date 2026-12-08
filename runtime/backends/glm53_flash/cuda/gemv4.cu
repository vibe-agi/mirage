// W4A16 few-row GEMV for the DFlash2 drafter's matrices (opt-in, MIRAGE_GLM53_DRAFT_FP4=1): the drafter's precision
// only moves the acceptance rate, never the verified output. Format (from the FP8 draft shards, quantized at load):
//
//   w[n][k] = e2m1(q[n][k]) * e4m3(sb[n][k / 16]) * g[n]
//   q   [N][K / 2] bytes, two values per byte (low nibble = even k)
//   sb  [N][K / 16] E4M3 block scales, sb = e4m3_rn(max |w block| / 6 / g[n])
//   g   [N] FP32 row scale = max |w row| / (6 * 448)
//
// y[r][n] = g[n] * sum_k (q * sb)[n][k] * x[r][k]: the products q * sb are exact in FP16 and in BF16 (<= 6
// significant bits, |.| <= 2688), BF16 MMAs m16n8k16 with FP32 accumulation, g applied to the sum. Same tiling as
// gemv.cu: a warp = 8 output columns over a K range, a 64-byte (128-value) chunk per row is 16 bytes for each of 4
// lanes (lane (gr, qd): W row n0 + gr, values [32 qd, 32 qd + 32) of the chunk, which take the activations at the
// same k), 4 chunks in flight per lane, split-K with the deterministic last-CTA reduction.
#include "mirage/backends/glm53_flash/pdl.cuh"
#include "mirage/backends/glm53_flash/gemv4.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace {

constexpr int kWarps = 4;
constexpr int kTargetWarps = 768;
constexpr int kChunk = 128;  // values per chunk and row (64 bytes)
constexpr long long kWsFloats = 1 << 20;
constexpr int kTiles = 8192;

__device__ float g_ws4[kWsFloats];
__device__ unsigned g_cnt4[kTiles];

__device__ __forceinline__ uint4 load_stream(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ unsigned short load_u16(const void* p) {
  unsigned short v;
  asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];\n" : "=h"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                         unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Four E2M1 values (16 bits: byte 0 -> values 0, 1, byte 1 -> values 2, 3; low nibble first) times an E4M3 scale
// -> two BF16x2 (exact: <= 6 significant bits).
__device__ __forceinline__ void e2m1x4_scaled(unsigned short v, __half2 scale, unsigned& b0, unsigned& b1) {
  unsigned lo, hi;
  asm("{ .reg .b8 t, u; mov.b16 {t, u}, %2; cvt.rn.f16x2.e2m1x2 %0, t; cvt.rn.f16x2.e2m1x2 %1, u; }"
      : "=r"(lo), "=r"(hi) : "h"(v));
  const __half2 l = __hmul2(*reinterpret_cast<const __half2*>(&lo), scale);
  const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&hi), scale);
  const __nv_bfloat162 bl = __floats2bfloat162_rn(__low2float(l), __high2float(l));
  const __nv_bfloat162 bh = __floats2bfloat162_rn(__low2float(h), __high2float(h));
  b0 = *reinterpret_cast<const unsigned*>(&bl);
  b1 = *reinterpret_cast<const unsigned*>(&bh);
}

__device__ __forceinline__ __half2 e4m3_to_half2(unsigned byte) {
  const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(byte & 0xffU), __NV_E4M3);
  const __half h = *reinterpret_cast<const __half*>(&hr);
  return __halves2half2(h, h);
}

// One chunk of a lane: 16 weight bytes (32 values), its 2 block scales, the 32 activations of rows gr / gr + 8.
__device__ __forceinline__ void chunk4(float (&d)[4], const uint4 w, unsigned short sc, const __nv_bfloat16* a0p,
                                       const __nv_bfloat16* a1p, bool live0, bool live1) {
  const uint4 z = make_uint4(0, 0, 0, 0);
  unsigned xa[16], xb[16];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const uint4 va = live0 ? __ldg(reinterpret_cast<const uint4*>(a0p + 8 * t)) : z;
    const uint4 vb = live1 ? __ldg(reinterpret_cast<const uint4*>(a1p + 8 * t)) : z;
    xa[4 * t] = va.x; xa[4 * t + 1] = va.y; xa[4 * t + 2] = va.z; xa[4 * t + 3] = va.w;
    xb[4 * t] = vb.x; xb[4 * t + 1] = vb.y; xb[4 * t + 2] = vb.z; xb[4 * t + 3] = vb.w;
  }
  const __half2 s0 = e4m3_to_half2(sc), s1 = e4m3_to_half2(sc >> 8);
  const unsigned wb[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int m = 0; m < 8; ++m) {  // values 4m .. 4m + 3 = bytes 2m, 2m + 1; block m / 4
    unsigned b0, b1;
    e2m1x4_scaled(static_cast<unsigned short>(wb[m / 2] >> (16 * (m % 2))), m < 4 ? s0 : s1, b0, b1);
    mma_bf16(d, xa[2 * m], xb[2 * m], xa[2 * m + 1], xb[2 * m + 1], b0, b1);
  }
}

__global__ void __launch_bounds__(kWarps * 32) gemv4_splitk(const __nv_bfloat16* __restrict__ x, long long ldx,
                                                            int rows, int k, const std::uint8_t* __restrict__ q,
                                                            const std::uint8_t* __restrict__ sb,
                                                            const float* __restrict__ g, int n, void* __restrict__ y,
                                                            long long ldy, int out_f32) {
  const int tile = blockIdx.x, s = blockIdx.y, splits = gridDim.y;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n0 = (tile * kWarps + warp) * 8;
  const bool live_cols = n0 < n;
  const int gr = lane / 4, qd = lane % 4;
  const int kspan = k / splits, k0 = s * kspan, k1 = k0 + kspan;
  const long long row = live_cols ? n0 + gr : 0;
  const std::uint8_t* wrow = q + row * (k / 2) + 16 * qd;
  const std::uint8_t* srow = sb + row * (k / 16) + 2 * qd;
  const bool live0 = gr < rows, live1 = gr + 8 < rows;
  const __nv_bfloat16* a0p = x + (live0 ? gr : 0) * ldx + 32 * qd;
  const __nv_bfloat16* a1p = x + (live1 ? gr + 8 : 0) * ldx + 32 * qd;
  float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int c = k0;
  uint4 w0, w1, w2, w3;
  unsigned short c0, c1, c2, c3;
  bool have = live_cols && c + 4 * kChunk <= k1;
  if (have) {  // the first group streams before the inputs exist (programmatic launch)
    w0 = load_stream(wrow + c / 2); w1 = load_stream(wrow + (c + kChunk) / 2);
    w2 = load_stream(wrow + (c + 2 * kChunk) / 2); w3 = load_stream(wrow + (c + 3 * kChunk) / 2);
    c0 = load_u16(srow + c / 16); c1 = load_u16(srow + (c + kChunk) / 16);
    c2 = load_u16(srow + (c + 2 * kChunk) / 16); c3 = load_u16(srow + (c + 3 * kChunk) / 16);
  }
  glm53_pdl::wait();
  if (live_cols) {
    while (have) {
      const int cn = c + 4 * kChunk;
      const bool next = cn + 4 * kChunk <= k1;
      uint4 h0, h1, h2, h3;
      unsigned short e0, e1, e2, e3;
      if (next) {
        h0 = load_stream(wrow + cn / 2); h1 = load_stream(wrow + (cn + kChunk) / 2);
        h2 = load_stream(wrow + (cn + 2 * kChunk) / 2); h3 = load_stream(wrow + (cn + 3 * kChunk) / 2);
        e0 = load_u16(srow + cn / 16); e1 = load_u16(srow + (cn + kChunk) / 16);
        e2 = load_u16(srow + (cn + 2 * kChunk) / 16); e3 = load_u16(srow + (cn + 3 * kChunk) / 16);
      }
      chunk4(d, w0, c0, a0p + c, a1p + c, live0, live1);
      chunk4(d, w1, c1, a0p + c + kChunk, a1p + c + kChunk, live0, live1);
      chunk4(d, w2, c2, a0p + c + 2 * kChunk, a1p + c + 2 * kChunk, live0, live1);
      chunk4(d, w3, c3, a0p + c + 3 * kChunk, a1p + c + 3 * kChunk, live0, live1);
      c = cn;
      if (next) { w0 = h0; w1 = h1; w2 = h2; w3 = h3; c0 = e0; c1 = e1; c2 = e2; c3 = e3; }
      have = next;
    }
    for (; c < k1; c += kChunk)
      chunk4(d, load_stream(wrow + c / 2), load_u16(srow + c / 16), a0p + c, a1p + c, live0, live1);
  }
  const int col = n0 + 2 * qd;
  auto store = [&](int r, int cc, float v) {
    if (out_f32) static_cast<float*>(y)[r * ldy + cc] = v;
    else static_cast<__nv_bfloat16*>(y)[r * ldy + cc] = __float2bfloat16_rn(v);
  };
  if (splits == 1) {
    if (live_cols) {
      const float g0 = g[col], g1 = g[col + 1];
      if (live0) { store(gr, col, d[0] * g0); store(gr, col + 1, d[1] * g1); }
      if (live1) { store(gr + 8, col, d[2] * g0); store(gr + 8, col + 1, d[3] * g1); }
    }
    return;
  }
  if (live_cols) {
    float* ws = g_ws4 + static_cast<long long>(s) * 16 * n;
    if (live0) { ws[gr * n + col] = d[0]; ws[gr * n + col + 1] = d[1]; }
    if (live1) { ws[(gr + 8) * n + col] = d[2]; ws[(gr + 8) * n + col + 1] = d[3]; }
  }
  __shared__ bool last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(&g_cnt4[tile], 1U) == static_cast<unsigned>(splits - 1);
  __syncthreads();
  if (!last) return;
  __threadfence();
  const int base = tile * kWarps * 8;
  for (int i = threadIdx.x; i < rows * kWarps * 8; i += blockDim.x) {
    const int r = i / (kWarps * 8), cc = base + i % (kWarps * 8);
    if (cc >= n) continue;
    float t = 0.0f;
    for (int p = 0; p < splits; ++p) t += __ldcg(g_ws4 + (static_cast<long long>(p) * 16 + r) * n + cc);
    store(r, cc, t * g[cc]);
  }
  if (threadIdx.x == 0) g_cnt4[tile] = 0;
}

// Load time, one CTA (256 threads) per row: from E4M3 w8 [N][K] with per-row scale rs (w = w8 * rs[n]) or BF16
// (rs == nullptr) to q / sb / g.
__global__ void __launch_bounds__(256) quantize_rows(const void* __restrict__ w, int bf16, const float* __restrict__ rs,
                                                     int k, std::uint8_t* __restrict__ q,
                                                     std::uint8_t* __restrict__ sb, float* __restrict__ g) {
  __shared__ float red[8];
  __shared__ float g_s;
  const long long row = blockIdx.x;
  const float rsc = rs ? rs[row] : 1.0f;
  auto val = [&](int i) -> float {
    if (bf16) return __bfloat162float(static_cast<const __nv_bfloat16*>(w)[row * k + i]);
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<const __nv_fp8_storage_t*>(w)[row * k + i], __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr)) * rsc;
  };
  float m = 0.0f;
  for (int i = threadIdx.x; i < k; i += blockDim.x) m = fmaxf(m, fabsf(val(i)));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffU, m, off));
  if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = m;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int i = 0; i < 8; ++i) t = fmaxf(t, red[i]);
    g_s = t > 0.0f ? t / (6.0f * 448.0f) : 1.0f;
    g[row] = g_s;
  }
  __syncthreads();
  const float gr = g_s;
  for (int b = threadIdx.x; b < k / 16; b += blockDim.x) {  // one 16-value block per thread
    float v[16], bm = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) { v[j] = val(16 * b + j); bm = fmaxf(bm, fabsf(v[j])); }
    const __nv_fp8_storage_t s8 = __nv_cvt_float_to_fp8(bm / 6.0f / gr, __NV_SATFINITE, __NV_E4M3);
    const __half_raw sh = __nv_cvt_fp8_to_halfraw(s8, __NV_E4M3);
    const float sv = __half2float(*reinterpret_cast<const __half*>(&sh));
    sb[row * (k / 16) + b] = s8;
    const float inv = sv > 0.0f ? 1.0f / (sv * gr) : 0.0f;
#pragma unroll
    for (int j = 0; j < 16; j += 2) {
      unsigned short pair;  // low nibble = v[j]
      asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u16.u8 %0, t; }"
          : "=h"(pair) : "f"(v[j + 1] * inv), "f"(v[j] * inv));
      q[row * (k / 2) + 8 * b + j / 2] = static_cast<std::uint8_t>(pair & 0xffU);
    }
  }
}

int pick_splits(int n, int k) {
  const int warps = (n + 7) / 8;
  int s = 1;
  while (warps * s < kTargetWarps && k % (2 * s * kChunk) == 0 && 2LL * s * 16 * n <= kWsFloats) s *= 2;
  return s;
}

}  // namespace

extern "C" cudaError_t mirage_glm53_w4a16_quantize(const void* w, int bf16, const float* rs, int n, int k, void* q,
                                                   void* sb, float* g, cudaStream_t stream) {
  if (n <= 0 || k <= 0 || k % kChunk != 0) return cudaErrorInvalidValue;
  quantize_rows<<<n, 256, 0, stream>>>(w, bf16, rs, k, static_cast<std::uint8_t*>(q), static_cast<std::uint8_t*>(sb), g);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_w4a16_gemv(const void* x, long long ldx, int rows, int k, const void* q,
                                               const void* sb, const float* g, int n, void* y, long long ldy,
                                               int out_f32, cudaStream_t stream) {
  if (rows <= 0 || rows > 16 || k <= 0 || k % kChunk != 0 || n <= 0 || n % 8 != 0 || ldx % 8 != 0)
    return cudaErrorInvalidValue;
  const int splits = pick_splits(n, k);
  const dim3 grid((n + kWarps * 8 - 1) / (kWarps * 8), splits);
  if (splits > 1 && grid.x > kTiles) return cudaErrorInvalidValue;
  glm53_pdl::launch(gemv4_splitk, grid, kWarps * 32, 0, stream, static_cast<const __nv_bfloat16*>(x), ldx, rows, k,
                    static_cast<const std::uint8_t*>(q), static_cast<const std::uint8_t*>(sb), g, n, y, ldy, out_f32);
  return cudaGetLastError();
}
