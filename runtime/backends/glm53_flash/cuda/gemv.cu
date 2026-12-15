// GLM-5.3-Flash few-row GEMVs (rows <= 16) with split-K, for the decode step's mix of large (KDA qkv 6144 x 4096,
// lm_head 38720 x 4096) and small (routers 288, f_a / g_a / indexer 128, b_proj 16, ...) shapes. Two weight formats:
//
//   w8a16  W [N][K] E4M3 + per-tensor scale s (or per-row s[n]): w = bf16_rn(float(w8) * s) (fp8t.h contract)
//   bf16   W [N][K] BF16
//
// y[r][n] = sum_k w[n][k] * x[r][k] (BF16 MMAs m16n8k16, FP32 accumulation), out BF16 (rn) or FP32.
// One warp = 8 output columns over a K range. Small N splits K over S CTAs (S chosen so ~768 warps are in flight):
// each split writes an FP32 partial to a device workspace and the last CTA of a 32-column tile (atomic counter)
// sums the S partials in split order (deterministic) and writes y. Each lane issues 4 chunk loads back to back
// (64 bytes in flight per lane). K order inside a chunk: as fp8t.cu / bf16_gemv.cu (each lane's contiguous bytes;
// the A operand takes the same physical k), so only the MMA summation order differs from a plain dot product.
#include "mirage/backends/glm53_flash/pdl.cuh"
#include "mirage/backends/glm53_flash/bf16_gemv.h"
#include "mirage/backends/glm53_flash/fp8t.h"
#include "sm121_ptx.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <cstdlib>

namespace {

constexpr int kWarps = 4;
constexpr int kTargetWarps = 768;
constexpr long long kWsFloats = 1 << 20;
constexpr int kTiles = 8192;
constexpr int kMaxSegs = 8;

__device__ float g_ws[kWsFloats];
__device__ unsigned g_cnt[kTiles];

// Hint: 0 plain, 1 / 2 an L2 prefetch of the surrounding 128 / 256 bytes with every weight load (fewer, larger DRAM
// requests for the row streams); MIRAGE_GLM53_L2HINT selects it at launch (default 0).
template <int Hint>
__device__ __forceinline__ uint4 load_hint(const void* p) {
  return mirage::cuda_core::ld_stream_v4<Hint>(p);
}

using mirage::cuda_core::mma_bf16;

__device__ __forceinline__ unsigned fp8x2_to_bf16x2_scaled(unsigned short two, float s) {
  __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(two), __NV_E4M3);
  const __half2 h = *reinterpret_cast<__half2*>(&h2);
  const __nv_bfloat162 b = __floats2bfloat162_rn(__low2float(h) * s, __high2float(h) * s);
  return *reinterpret_cast<const unsigned*>(&b);
}

// One chunk: w8a16 = 64 k (16 FP8 bytes per lane, 4 MMAs); bf16 = 32 k (8 BF16 per lane, 2 MMAs).
template <bool Fp8>
struct Chunk {
  static constexpr int k = Fp8 ? 64 : 32;
};

template <bool Fp8>
__device__ __forceinline__ void chunk_mma(float (&d)[4], const uint4 w, const __nv_bfloat16* a0p,
                                          const __nv_bfloat16* a1p, bool live0, bool live1, float s) {
  const uint4 z = make_uint4(0, 0, 0, 0);
  if constexpr (Fp8) {
    const uint4 x0a = live0 ? __ldg(reinterpret_cast<const uint4*>(a0p)) : z;
    const uint4 x0b = live0 ? __ldg(reinterpret_cast<const uint4*>(a0p + 8)) : z;
    const uint4 x1a = live1 ? __ldg(reinterpret_cast<const uint4*>(a1p)) : z;
    const uint4 x1b = live1 ? __ldg(reinterpret_cast<const uint4*>(a1p + 8)) : z;
    const unsigned wb[4] = {w.x, w.y, w.z, w.w};
    const unsigned xa[8] = {x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w};
    const unsigned xb[8] = {x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w};
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const unsigned b0 = fp8x2_to_bf16x2_scaled(static_cast<unsigned short>(wb[m] & 0xffffU), s);
      const unsigned b1 = fp8x2_to_bf16x2_scaled(static_cast<unsigned short>(wb[m] >> 16), s);
      mma_bf16(d, xa[2 * m], xb[2 * m], xa[2 * m + 1], xb[2 * m + 1], b0, b1);
    }
  } else {
    const uint4 av = live0 ? __ldg(reinterpret_cast<const uint4*>(a0p)) : z;
    const uint4 aw = live1 ? __ldg(reinterpret_cast<const uint4*>(a1p)) : z;
    mma_bf16(d, av.x, aw.x, av.y, aw.y, w.x, w.y);
    mma_bf16(d, av.z, aw.z, av.w, aw.w, w.z, w.w);
  }
}

// One CTA: 32 output columns (tile) of one K split; split-K partials -> ws [split][16 rows][n], the tile's last CTA
// (atomic counter cnt[tile]) reduces them in split order. Lane (gr, qd): W row n0 + gr, bytes [16 qd, 16 qd + 16)
// of each chunk.
template <bool Fp8, int Hint = 0>
__device__ __forceinline__ void gemv_tile(const __nv_bfloat16* __restrict__ x, long long ldx, int rows, int k,
                                          const void* __restrict__ w_, const float* __restrict__ row_scale, float scale,
                                          int n, void* __restrict__ y, long long ldy, bool out_f32, int tile, int s,
                                          int splits, float* __restrict__ ws_base, unsigned* __restrict__ cnt) {
  constexpr int CH = Chunk<Fp8>::k;
  constexpr int EB = Fp8 ? 1 : 2;  // weight bytes per element
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n0 = (tile * kWarps + warp) * 8;
  const bool live_cols = n0 < n;
  const int gr = lane / 4, qd = lane % 4;
  const int kspan = k / splits, k0 = s * kspan, k1 = k0 + kspan;
  const std::uint8_t* w = static_cast<const std::uint8_t*>(w_);
  const std::uint8_t* wrow = w + (static_cast<long long>(live_cols ? n0 + gr : 0) * k) * EB + 16 * qd;
  const float sc = Fp8 ? (row_scale ? row_scale[live_cols ? n0 + gr : 0] : scale) : 0.0f;
  const bool live0 = gr < rows, live1 = gr + 8 < rows;
  const int ae = Fp8 ? 16 : 8;  // activation elements per lane per chunk
  const __nv_bfloat16* a0p = x + (live0 ? gr : 0) * ldx + ae * qd;
  const __nv_bfloat16* a1p = x + (live1 ? gr + 8 : 0) * ldx + ae * qd;
  float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  // Software pipeline: the next group of 4 chunks is in flight while the current group's MMAs run (8 loads per lane
  // outstanding); the first group streams before the inputs exist (programmatic launch). Chunk order unchanged.
  int c = k0;
  uint4 g0, g1, g2, g3;
  bool have = live_cols && c + 4 * CH <= k1;
  if (have) {
    g0 = load_hint<Hint>(wrow + static_cast<long long>(c) * EB);
    g1 = load_hint<Hint>(wrow + static_cast<long long>(c + CH) * EB);
    g2 = load_hint<Hint>(wrow + static_cast<long long>(c + 2 * CH) * EB);
    g3 = load_hint<Hint>(wrow + static_cast<long long>(c + 3 * CH) * EB);
  }
  glm53_pdl::wait();
  if (live_cols) {
    while (have) {
      const int cn = c + 4 * CH;
      const bool next = cn + 4 * CH <= k1;
      uint4 h0, h1, h2, h3;
      if (next) {
        h0 = load_hint<Hint>(wrow + static_cast<long long>(cn) * EB);
        h1 = load_hint<Hint>(wrow + static_cast<long long>(cn + CH) * EB);
        h2 = load_hint<Hint>(wrow + static_cast<long long>(cn + 2 * CH) * EB);
        h3 = load_hint<Hint>(wrow + static_cast<long long>(cn + 3 * CH) * EB);
      }
      chunk_mma<Fp8>(d, g0, a0p + c, a1p + c, live0, live1, sc);
      chunk_mma<Fp8>(d, g1, a0p + c + CH, a1p + c + CH, live0, live1, sc);
      chunk_mma<Fp8>(d, g2, a0p + c + 2 * CH, a1p + c + 2 * CH, live0, live1, sc);
      chunk_mma<Fp8>(d, g3, a0p + c + 3 * CH, a1p + c + 3 * CH, live0, live1, sc);
      c = cn;
      if (next) { g0 = h0; g1 = h1; g2 = h2; g3 = h3; }
      have = next;
    }
    for (; c < k1; c += CH) chunk_mma<Fp8>(d, load_hint<Hint>(wrow + static_cast<long long>(c) * EB), a0p + c, a1p + c, live0, live1, sc);
  }
  const int col = n0 + 2 * qd;
  auto store = [&](int r, int cc, float v) {
    if (out_f32) static_cast<float*>(y)[r * ldy + cc] = v;
    else static_cast<__nv_bfloat16*>(y)[r * ldy + cc] = __float2bfloat16_rn(v);
  };
  if (splits == 1) {
    if (live_cols) {
      if (live0) { store(gr, col, d[0]); store(gr, col + 1, d[1]); }
      if (live1) { store(gr + 8, col, d[2]); store(gr + 8, col + 1, d[3]); }
    }
    return;
  }
  // split-K: partial -> workspace [s][row][n]; the tile's last CTA reduces in split order
  if (live_cols) {
    float* ws = ws_base + static_cast<long long>(s) * 16 * n;
    if (live0) { ws[gr * n + col] = d[0]; ws[gr * n + col + 1] = d[1]; }
    if (live1) { ws[(gr + 8) * n + col] = d[2]; ws[(gr + 8) * n + col + 1] = d[3]; }
  }
  __shared__ bool last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(&cnt[tile], 1U) == static_cast<unsigned>(splits - 1);
  __syncthreads();
  if (!last) return;
  __threadfence();
  const int c0 = tile * kWarps * 8;
  for (int i = threadIdx.x; i < rows * kWarps * 8; i += blockDim.x) {
    const int r = i / (kWarps * 8), cc = c0 + i % (kWarps * 8);
    if (cc >= n) continue;
    float t = 0.0f;
    for (int q = 0; q < splits; ++q) t += __ldcg(ws_base + (static_cast<long long>(q) * 16 + r) * n + cc);
    store(r, cc, t);
  }
  if (threadIdx.x == 0) cnt[tile] = 0;
}

// Grid (ceil(N / 32), S).
template <bool Fp8, bool OutF32, int Hint = 0>
__global__ void __launch_bounds__(kWarps * 32) gemv_splitk(const __nv_bfloat16* __restrict__ x, long long ldx, int rows,
                                                           int k, const void* __restrict__ w_,
                                                           const float* __restrict__ row_scale, float scale, int n,
                                                           void* __restrict__ y, long long ldy) {
  gemv_tile<Fp8, Hint>(x, ldx, rows, k, w_, row_scale, scale, n, y, ldy, OutF32, blockIdx.x, blockIdx.y, gridDim.y,
                       g_ws, g_cnt);
}

__device__ __forceinline__ int stage_peer_row(int r, int r0_lim, int r1_lim, int row1_at, bool two_range) {
  if (!two_range) return r < r0_lim ? r : -1;
  if (r < row1_at) return r < r0_lim ? r : -1;
  return (r - row1_at < r1_lim) ? (r0_lim + (r - row1_at)) : -1;
}

// Phase B fused producer+RDMA-stage GEMV (FP32 output): identical math & split-K reduction order as gemv_tile,
// writing the final reduced output simultaneously to `y` (own partial) and RdmaFabric `send_ring[slot]` (single-range
// prefix or 2-range joint bank packing matching mhc_post_rdma_kernel) and ringing `doorbell` on the last tile.
template <bool Fp8, int Hint = 0>
__global__ void __launch_bounds__(kWarps * 32) gemv_splitk_rdma_stage(
    const __nv_bfloat16* __restrict__ x, long long ldx, int rows, int k, const void* __restrict__ w_,
    const float* __restrict__ row_scale, float scale, int n, float* __restrict__ y, long long ldy,
    mirage::cuda_core::RdmaStageView rv, const int* __restrict__ active, const int* __restrict__ rows1, int row1_at) {
  constexpr int CH = Chunk<Fp8>::k;
  constexpr int EB = Fp8 ? 1 : 2;
  const int tile = blockIdx.x, s = blockIdx.y, splits = gridDim.y;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n0 = (tile * kWarps + warp) * 8;
  const bool live_cols = n0 < n;
  const int gr = lane / 4, qd = lane % 4;
  const int kspan = k / splits, k0 = s * kspan, k1 = k0 + kspan;
  const std::uint8_t* w = static_cast<const std::uint8_t*>(w_);
  const std::uint8_t* wrow = w + (static_cast<long long>(live_cols ? n0 + gr : 0) * k) * EB + 16 * qd;
  const float sc = Fp8 ? (row_scale ? row_scale[live_cols ? n0 + gr : 0] : scale) : 0.0f;
  const bool live0 = gr < rows, live1 = gr + 8 < rows;
  const int ae = Fp8 ? 16 : 8;
  const __nv_bfloat16* a0p = x + (live0 ? gr : 0) * ldx + ae * qd;
  const __nv_bfloat16* a1p = x + (live1 ? gr + 8 : 0) * ldx + ae * qd;
  float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int c = k0;
  uint4 g0, g1, g2, g3;
  bool have = live_cols && c + 4 * CH <= k1;
  if (have) {
    g0 = load_hint<Hint>(wrow + static_cast<long long>(c) * EB);
    g1 = load_hint<Hint>(wrow + static_cast<long long>(c + CH) * EB);
    g2 = load_hint<Hint>(wrow + static_cast<long long>(c + 2 * CH) * EB);
    g3 = load_hint<Hint>(wrow + static_cast<long long>(c + 3 * CH) * EB);
  }
  glm53_pdl::wait();
  if (live_cols) {
    while (have) {
      const int cn = c + 4 * CH;
      const bool next = cn + 4 * CH <= k1;
      uint4 h0, h1, h2, h3;
      if (next) {
        h0 = load_hint<Hint>(wrow + static_cast<long long>(cn) * EB);
        h1 = load_hint<Hint>(wrow + static_cast<long long>(cn + CH) * EB);
        h2 = load_hint<Hint>(wrow + static_cast<long long>(cn + 2 * CH) * EB);
        h3 = load_hint<Hint>(wrow + static_cast<long long>(cn + 3 * CH) * EB);
      }
      chunk_mma<Fp8>(d, g0, a0p + c, a1p + c, live0, live1, sc);
      chunk_mma<Fp8>(d, g1, a0p + c + CH, a1p + c + CH, live0, live1, sc);
      chunk_mma<Fp8>(d, g2, a0p + c + 2 * CH, a1p + c + 2 * CH, live0, live1, sc);
      chunk_mma<Fp8>(d, g3, a0p + c + 3 * CH, a1p + c + 3 * CH, live0, live1, sc);
      c = cn;
      if (next) { g0 = h0; g1 = h1; g2 = h2; g3 = h3; }
      have = next;
    }
    for (; c < k1; c += CH)
      chunk_mma<Fp8>(d, load_hint<Hint>(wrow + static_cast<long long>(c) * EB), a0p + c, a1p + c, live0, live1, sc);
  }
  const int col = n0 + 2 * qd;
  const bool two_range = (active != nullptr && rows1 != nullptr);
  int r0_lim = rows, r1_lim = 0, send_rows = rows;
  if (two_range) {
    r0_lim = min(max(1, *active), row1_at);
    r1_lim = min(max(1, *rows1), rows - row1_at);
    send_rows = r0_lim + r1_lim;
  } else if (active) {
    r0_lim = min(max(1, *active), rows);
    send_rows = r0_lim;
  }
  const std::uint64_t send_bytes =
      static_cast<std::uint64_t>(send_rows) * static_cast<std::uint64_t>(n) * sizeof(float);
  __shared__ std::uint64_t s_seq;
  if (splits == 1) {
    const std::uint64_t q = mirage::cuda_core::rdma_stage_acquire_slot(rv, send_bytes, tile == 0, s_seq);
    const auto slot = static_cast<std::uint32_t>(q % rv.slots);
    float* dst_ring = reinterpret_cast<float*>(rv.send_ring + static_cast<std::size_t>(slot) * rv.max_bytes);
    if (live_cols) {
      if (live0) {
        y[gr * ldy + col] = d[0];
        y[gr * ldy + col + 1] = d[1];
        const int pr0 = stage_peer_row(gr, r0_lim, r1_lim, row1_at, two_range);
        if (pr0 >= 0) {
          dst_ring[static_cast<std::size_t>(pr0) * n + col] = d[0];
          dst_ring[static_cast<std::size_t>(pr0) * n + col + 1] = d[1];
        }
      }
      if (live1) {
        y[(gr + 8) * ldy + col] = d[2];
        y[(gr + 8) * ldy + col + 1] = d[3];
        const int pr1 = stage_peer_row(gr + 8, r0_lim, r1_lim, row1_at, two_range);
        if (pr1 >= 0) {
          dst_ring[static_cast<std::size_t>(pr1) * n + col] = d[2];
          dst_ring[static_cast<std::size_t>(pr1) * n + col + 1] = d[3];
        }
      }
    }
    mirage::cuda_core::rdma_stage_publish_tile(rv, q, gridDim.x);
    return;
  }
  if (live_cols) {
    float* ws = g_ws + static_cast<long long>(s) * 16 * n;
    if (live0) { ws[gr * n + col] = d[0]; ws[gr * n + col + 1] = d[1]; }
    if (live1) { ws[(gr + 8) * n + col] = d[2]; ws[(gr + 8) * n + col + 1] = d[3]; }
  }
  __shared__ bool last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(&g_cnt[tile], 1U) == static_cast<unsigned>(splits - 1);
  __syncthreads();
  if (!last) return;
  __threadfence();
  const std::uint64_t q = mirage::cuda_core::rdma_stage_acquire_slot(rv, send_bytes, tile == 0, s_seq);
  const auto slot = static_cast<std::uint32_t>(q % rv.slots);
  float* dst_ring = reinterpret_cast<float*>(rv.send_ring + static_cast<std::size_t>(slot) * rv.max_bytes);
  const int c0 = tile * kWarps * 8;
  for (int i = threadIdx.x; i < rows * kWarps * 8; i += blockDim.x) {
    const int r = i / (kWarps * 8), cc = c0 + i % (kWarps * 8);
    if (cc >= n) continue;
    float t = 0.0f;
    for (int sp = 0; sp < splits; ++sp) t += __ldcg(g_ws + (static_cast<long long>(sp) * 16 + r) * n + cc);
    y[r * ldy + cc] = t;
    const int pr = stage_peer_row(r, r0_lim, r1_lim, row1_at, two_range);
    if (pr >= 0) dst_ring[static_cast<std::size_t>(pr) * n + cc] = t;
  }
  if (threadIdx.x == 0) g_cnt[tile] = 0;
  mirage::cuda_core::rdma_stage_publish_tile(rv, q, gridDim.x);
}

// Several matrices sharing x / rows / k (one launch): segment i owns CTAs [cta0[i], cta0[i + 1]), its own split
// count (as a lone launch would pick, so the results are identical), workspace and counters.
struct MultiSegs {
  mirage_glm53_gemv_seg seg[kMaxSegs];
  int cta0[kMaxSegs + 1];
  int tiles[kMaxSegs], splits[kMaxSegs], tile0[kMaxSegs];
  long long ws0[kMaxSegs];
  int count;
};

template <bool Fp8, int Hint = 0>
__global__ void __launch_bounds__(kWarps * 32) gemv_multi(const __nv_bfloat16* __restrict__ x, long long ldx, int rows,
                                                          int k, const __grid_constant__ MultiSegs m) {
  int i = 0;  // (gemv_tile waits for the inputs after its first weight loads)
  while (i + 1 < m.count && static_cast<int>(blockIdx.x) >= m.cta0[i + 1]) ++i;
  const int local = blockIdx.x - m.cta0[i];
  const mirage_glm53_gemv_seg& g = m.seg[i];
  gemv_tile<Fp8, Hint>(x, ldx, rows, k, g.w, g.row_scale, g.scale, g.n, g.y, g.ldy, g.out_f32 != 0, local % m.tiles[i],
                 local / m.tiles[i], m.splits[i], g_ws + m.ws0[i], g_cnt + m.tile0[i]);
}

int l2_hint() {
  static const int h = [] {
    const char* e = std::getenv("MIRAGE_GLM53_L2HINT");
    return e ? std::atoi(e) : 0;
  }();
  return h;
}

template <bool Fp8>
int pick_splits(int n, int k) {
  constexpr int CH = Chunk<Fp8>::k;
  const int warps = (n + 7) / 8;
  int s = 1;
  while (warps * s < kTargetWarps && k % (2 * s * CH) == 0 && 2LL * s * 16 * n <= kWsFloats) s *= 2;
  return s;
}

template <bool Fp8>
cudaError_t launch(const void* x, long long ldx, int rows, int k, const void* w, const float* row_scale, float scale,
                   int n, void* y, long long ldy, int out_f32, cudaStream_t stream, bool no_split = false) {
  constexpr int CH = Chunk<Fp8>::k;
  if (rows <= 0 || rows > 16 || k <= 0 || k % CH != 0 || n <= 0 || n % 8 != 0 || ldx % 8 != 0) return cudaErrorInvalidValue;
  const int splits = no_split ? 1 : pick_splits<Fp8>(n, k);
  const dim3 grid((n + kWarps * 8 - 1) / (kWarps * 8), splits);
  if (splits > 1 && grid.x > kTiles) return cudaErrorInvalidValue;
  const auto* xp = static_cast<const __nv_bfloat16*>(x);
  const int hint = l2_hint();
  if (out_f32) {
    if (hint == 2) glm53_pdl::launch(gemv_splitk<Fp8, true, 2>, grid, kWarps * 32, 0, stream, xp, ldx, rows, k, w, row_scale, scale, n, y, ldy);
    else if (hint == 1) glm53_pdl::launch(gemv_splitk<Fp8, true, 1>, grid, kWarps * 32, 0, stream, xp, ldx, rows, k, w, row_scale, scale, n, y, ldy);
    else glm53_pdl::launch(gemv_splitk<Fp8, true, 0>, grid, kWarps * 32, 0, stream, xp, ldx, rows, k, w, row_scale, scale, n, y, ldy);
  } else {
    if (hint == 2) glm53_pdl::launch(gemv_splitk<Fp8, false, 2>, grid, kWarps * 32, 0, stream, xp, ldx, rows, k, w, row_scale, scale, n, y, ldy);
    else if (hint == 1) glm53_pdl::launch(gemv_splitk<Fp8, false, 1>, grid, kWarps * 32, 0, stream, xp, ldx, rows, k, w, row_scale, scale, n, y, ldy);
    else glm53_pdl::launch(gemv_splitk<Fp8, false, 0>, grid, kWarps * 32, 0, stream, xp, ldx, rows, k, w, row_scale, scale, n, y, ldy);
  }
  return cudaGetLastError();
}

template <bool Fp8>
cudaError_t launch_multi(const void* x, long long ldx, int rows, int k, const mirage_glm53_gemv_seg* segs, int count,
                         cudaStream_t stream) {
  constexpr int CH = Chunk<Fp8>::k;
  if (rows <= 0 || rows > 16 || k <= 0 || k % CH != 0 || ldx % 8 != 0 || count <= 0 || count > kMaxSegs)
    return cudaErrorInvalidValue;
  MultiSegs m{};
  m.count = count;
  int cta = 0, tile = 0;
  long long ws = 0;
  for (int i = 0; i < count; ++i) {
    const int n = segs[i].n;
    if (n <= 0 || n % 8 != 0) return cudaErrorInvalidValue;
    m.seg[i] = segs[i];
    m.tiles[i] = (n + kWarps * 8 - 1) / (kWarps * 8);
    m.splits[i] = pick_splits<Fp8>(n, k);
    m.cta0[i] = cta;
    m.tile0[i] = tile;
    m.ws0[i] = ws;
    cta += m.tiles[i] * m.splits[i];
    if (m.splits[i] > 1) { tile += m.tiles[i]; ws += static_cast<long long>(m.splits[i]) * 16 * n; }
  }
  m.cta0[count] = cta;
  if (tile > kTiles || ws > kWsFloats) return cudaErrorInvalidValue;
  const int hint = l2_hint();
  const auto* xb = static_cast<const __nv_bfloat16*>(x);
  if (hint == 2) glm53_pdl::launch(gemv_multi<Fp8, 2>, cta, kWarps * 32, 0, stream, xb, ldx, rows, k, m);
  else if (hint == 1) glm53_pdl::launch(gemv_multi<Fp8, 1>, cta, kWarps * 32, 0, stream, xb, ldx, rows, k, m);
  else glm53_pdl::launch(gemv_multi<Fp8, 0>, cta, kWarps * 32, 0, stream, xb, ldx, rows, k, m);
  return cudaGetLastError();
}

}  // namespace

extern "C" cudaError_t mirage_glm53_w8a16_gemv(const void* x, long long ldx, int rows, int k, const void* w,
                                               const float* row_scale, float scale, int n, void* y, long long ldy,
                                               int out_f32, cudaStream_t stream) {
  return launch<true>(x, ldx, rows, k, w, row_scale, scale, n, y, ldy, out_f32, stream, false);
}

extern "C" cudaError_t mirage_glm53_w8a16_gemv_nosplit(const void* x, long long ldx, int rows, int k, const void* w,
                                                       const float* row_scale, float scale, int n, void* y,
                                                       long long ldy, int out_f32, cudaStream_t stream) {
  return launch<true>(x, ldx, rows, k, w, row_scale, scale, n, y, ldy, out_f32, stream, true);
}

extern "C" cudaError_t mirage_glm53_w8a16_gemv_rdma_stage2(
    const void* x, long long ldx, int rows, int k, const void* w, const float* row_scale, float scale, int n, void* y,
    long long ldy, char* send_ring, unsigned long long* sizes, unsigned long long* doorbell,
    const unsigned long long* sent, unsigned long long* seq, const unsigned long long* abort_word, unsigned* staged,
    unsigned slots, unsigned long long max_bytes, const int* active, const int* rows1, int row1_at,
    cudaStream_t stream) {
  constexpr int CH = Chunk<true>::k;
  if (rows <= 0 || rows > 16 || k <= 0 || k % CH != 0 || n <= 0 || n % 8 != 0 || ldx % 8 != 0 || !send_ring ||
      slots == 0 || static_cast<unsigned long long>(rows) * static_cast<unsigned long long>(n) * 4ULL > max_bytes)
    return cudaErrorInvalidValue;
  const int splits = pick_splits<true>(n, k);
  const dim3 grid((n + kWarps * 8 - 1) / (kWarps * 8), splits);
  if (splits > 1 && grid.x > kTiles) return cudaErrorInvalidValue;
  mirage::cuda_core::RdmaStageView rv{send_ring,
                                      reinterpret_cast<std::uint64_t*>(sizes),
                                      reinterpret_cast<std::uint64_t*>(doorbell),
                                      reinterpret_cast<const std::uint64_t*>(sent),
                                      reinterpret_cast<std::uint64_t*>(seq),
                                      reinterpret_cast<const std::uint64_t*>(abort_word),
                                      staged,
                                      static_cast<std::uint32_t>(slots),
                                      static_cast<std::uint64_t>(max_bytes)};
  const auto* xp = static_cast<const __nv_bfloat16*>(x);
  auto* yp = static_cast<float*>(y);
  const int hint = l2_hint();
  if (hint == 2)
    glm53_pdl::launch(gemv_splitk_rdma_stage<true, 2>, grid, kWarps * 32, 0, stream, xp, ldx, rows, k, w, row_scale,
                      scale, n, yp, ldy, rv, active, rows1, row1_at);
  else if (hint == 1)
    glm53_pdl::launch(gemv_splitk_rdma_stage<true, 1>, grid, kWarps * 32, 0, stream, xp, ldx, rows, k, w, row_scale,
                      scale, n, yp, ldy, rv, active, rows1, row1_at);
  else
    glm53_pdl::launch(gemv_splitk_rdma_stage<true, 0>, grid, kWarps * 32, 0, stream, xp, ldx, rows, k, w, row_scale,
                      scale, n, yp, ldy, rv, active, rows1, row1_at);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_w8a16_gemv_rdma_stage(
    const void* x, long long ldx, int rows, int k, const void* w, const float* row_scale, float scale, int n, void* y,
    long long ldy, char* send_ring, unsigned long long* sizes, unsigned long long* doorbell,
    const unsigned long long* sent, unsigned long long* seq, const unsigned long long* abort_word, unsigned* staged,
    unsigned slots, unsigned long long max_bytes, const int* active, cudaStream_t stream) {
  return mirage_glm53_w8a16_gemv_rdma_stage2(x, ldx, rows, k, w, row_scale, scale, n, y, ldy, send_ring, sizes,
                                             doorbell, sent, seq, abort_word, staged, slots, max_bytes, active, nullptr,
                                             0, stream);
}

extern "C" cudaError_t mirage_glm53_bf16_gemv(const void* x, long long ldx, int rows, int k, const void* w, int n,
                                              void* y, long long ldy, int out_f32, cudaStream_t stream) {
  return launch<false>(x, ldx, rows, k, w, nullptr, 0.0f, n, y, ldy, out_f32, stream, false);
}

extern "C" cudaError_t mirage_glm53_bf16_gemv_nosplit(const void* x, long long ldx, int rows, int k, const void* w,
                                                      int n, void* y, long long ldy, int out_f32, cudaStream_t stream) {
  return launch<false>(x, ldx, rows, k, w, nullptr, 0.0f, n, y, ldy, out_f32, stream, true);
}

extern "C" cudaError_t mirage_glm53_w8a16_gemv_multi(const void* x, long long ldx, int rows, int k,
                                                     const mirage_glm53_gemv_seg* segs, int count, cudaStream_t stream) {
  return launch_multi<true>(x, ldx, rows, k, segs, count, stream);
}

extern "C" cudaError_t mirage_glm53_bf16_gemv_multi(const void* x, long long ldx, int rows, int k,
                                                    const mirage_glm53_gemv_seg* segs, int count, cudaStream_t stream) {
  return launch_multi<false>(x, ldx, rows, k, segs, count, stream);
}

// Fast prefill phase 2b: the split-K count these GEMVs pick for an (n, k) matrix (independent of the rows), so the
// exact-order chunk GEMM (gemm_exact.cu) folds the same partials in the same order. fp8: 1 = w8a16, 0 = bf16.
extern "C" int mirage_glm53_gemv_splits(int fp8, int n, int k) {
  return fp8 ? pick_splits<true>(n, k) : pick_splits<false>(n, k);
}
