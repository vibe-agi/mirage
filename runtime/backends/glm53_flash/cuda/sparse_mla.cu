// GLM-5.3-Flash sparse NoPE MLA attention for one query (decode), absorbed form, for the heads of one rank.
// Official (Glm5NextTextAttention + eager attention, Transformers 5.20.2): per head h, over the selected tokens t
// (the indexer's top-k + tail),
//   k_t = W_uk[h] c_t, v_t = W_uv[h] c_t          (kv_b_proj of the latent c_t = kv_a_layernorm(kv_a(x_t)), 512)
//   p = softmax_t(q_h . k_t * 256^-0.5),  o_h = sum_t p_t v_t
// with BF16 roundings of k_t, v_t, the scores and p in between. This kernel evaluates the same sums with the
// projections folded into the query and the output (no per-token k_t / v_t):
//   q_lat[h][c] = sum_d q[h][d] W_uk[h][d][c]                    (FP32; kv_b rows h * 512 + d, d < 256)
//   s_t = (q_lat[h] . c_t) * 0.0625, p = softmax(s)               (FP32, online across token chunks)
//   o_lat[h][c] = sum_t p_t c_t[c],  o[h][e] = sum_c W_uv[h][e][c] o_lat[h][c]   (kv_b rows h * 512 + 256 + e)
//   out = bf16(o)
// so it differs from the official path by those BF16 roundings (gated against the official output and FP64).
// Layouts: q [heads][256] BF16 (q_b output), kv_b [heads_total * 512][512] BF16 row-major (the checkpoint),
// head0 = this rank's first head, latent [T][512] BF16, tokens [n] int32 (-1 = unused), out [heads][256] BF16.
#include "mirage/backends/glm53_flash/pdl.cuh"
#include "mirage/backends/glm53_flash/sparse_mla.h"
#include "sm121_ptx.cuh"
#include "sparse_mla_core.cuh"

#include <cuda_bf16.h>

#include <cstdlib>

namespace {

constexpr int kLat = 512;
constexpr int kNope = 256;
constexpr int kV = 256;
constexpr int kChunk = 32;     // tokens per CTA in the attend step (latent rows kept in BF16 in shared memory)
constexpr int kMaxHeads = 16;  // heads per rank

// q_lat[h][c] = sum_d q[h][d] W_uk[h][d][c]: grid (heads, 512 / 64), 256 threads = 64 c x 4 d-groups of 64 d;
// the 4 group sums are added in group order.
// Rows share the CTA: every kv_b element is read once and applied to all `rows` query rows (per row the products and
// the summation order of the one-row form).
template <int R>
__global__ void __launch_bounds__(256) q_absorb(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kv_b,
                                                int head0, float* __restrict__ q_lat, long long q_ld, long long scratch_ld,
                                                int rows, const int* __restrict__ active) {
  glm53_pdl::wait();
  if (active) rows = min(rows, max(1, *active));
  __shared__ float part[4][R][64];
  const int h = blockIdx.x, c = blockIdx.y * 64 + threadIdx.x % 64, g = threadIdx.x / 64;
  const __nv_bfloat16* w = kv_b + static_cast<long long>(head0 + h) * (kNope + kV) * kLat;
  float acc[R][4];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.0f;
  for (int d = g * 64; d < g * 64 + 64; d += 4) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const float wv = __bfloat162float(w[(d + u) * kLat + c]);
#pragma unroll
      for (int r = 0; r < R; ++r)
        if (r < rows) acc[r][u] = fmaf(__bfloat162float(q[r * q_ld + h * kNope + d + u]), wv, acc[r][u]);
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) part[g][r][threadIdx.x % 64] = ((acc[r][0] + acc[r][1]) + acc[r][2]) + acc[r][3];
  __syncthreads();
  if (g == 0) {
    const int i = threadIdx.x;
#pragma unroll
    for (int r = 0; r < R; ++r)
      if (r < rows) q_lat[r * scratch_ld + h * kLat + c] = ((part[0][r][i] + part[1][r][i]) + part[2][r][i]) + part[3][r][i];
  }
}

// One CTA per chunk of kChunk token slots, 256 threads. Per head: the chunk's scores, its max m, sum l and
// o_lat partial (relative to m). Partials: m, l [chunks][heads], o [chunks][heads][512].
__global__ void __launch_bounds__(256) attend(const float* __restrict__ q_lat, int heads,
                                             const __nv_bfloat16* __restrict__ latent,
                                             const int* __restrict__ tokens, int n, float* __restrict__ pm,
                                             float* __restrict__ pl, float* __restrict__ po, long long q_ld,
                                             long long part_ld) {
  glm53_pdl::wait();
  __shared__ __nv_bfloat16 lat[kChunk][kLat + 8];  // padded rows
  q_lat += blockIdx.z * q_ld; pm += blockIdx.z * part_ld; pl += blockIdx.z * part_ld;
  po += blockIdx.z * part_ld; tokens += static_cast<long long>(blockIdx.z) * n;
  __shared__ float s[kMaxHeads][kChunk];
  __shared__ int tok[kChunk];
  const int chunk = blockIdx.x, base = chunk * kChunk;
  for (int i = threadIdx.x; i < kChunk; i += blockDim.x) tok[i] = base + i < n ? tokens[base + i] : -1;
  __syncthreads();
  for (int i = threadIdx.x; i < kChunk * (kLat / 8); i += blockDim.x) {  // 16-byte copies
    const int r = i / (kLat / 8), c8 = i % (kLat / 8);
    uint4 v = make_uint4(0, 0, 0, 0);
    if (tok[r] >= 0) v = __ldg(reinterpret_cast<const uint4*>(latent + static_cast<long long>(tok[r]) * kLat) + c8);
    *reinterpret_cast<uint4*>(&lat[r][8 * c8]) = v;
  }
  __syncthreads();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = blockDim.x / 32;
  for (int pair = warp; pair < heads * kChunk; pair += warps) {
    const int h = pair / kChunk, r = pair % kChunk;
    float acc = 0.0f;
    for (int c = lane; c < kLat; c += 32) acc = fmaf(q_lat[h * kLat + c], __bfloat162float(lat[r][c]), acc);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffU, acc, off);
    if (lane == 0) s[h][r] = tok[r] >= 0 ? acc * 0.0625f : -INFINITY;
  }
  __syncthreads();
  for (int h = warp; h < heads; h += warps) {
    float m = -INFINITY;
    for (int r = lane; r < kChunk; r += 32) m = fmaxf(m, s[h][r]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffU, m, off));
    float l = 0.0f;
    for (int r = lane; r < kChunk; r += 32) {
      const float e = m == -INFINITY ? 0.0f : expf(s[h][r] - m);
      s[h][r] = e;
      l += e;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) l += __shfl_xor_sync(0xffffffffU, l, off);
    if (lane == 0) { pm[chunk * heads + h] = m; pl[chunk * heads + h] = l; }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < heads * kLat; i += blockDim.x) {
    const int h = i / kLat, c = i % kLat;
    float acc = 0.0f;
#pragma unroll 8
    for (int r = 0; r < kChunk; ++r) acc = fmaf(s[h][r], __bfloat162float(lat[r][c]), acc);
    po[(static_cast<long long>(chunk) * heads + h) * kLat + c] = acc;
  }
}

// grid (heads, 512 / 64), 64 threads: merge the chunks in chunk order -> o_lat[h][c] (normalized).
// Tensor-core form of `attend` (the default; MIRAGE_GLM53_MLA_FMA=1 selects the FMA kernel above): one CTA per
// 128 selected tokens (kCtaTok) of one row, 4 warps, 32-token sub-chunks with an online softmax. S = Ql . Lat^T and
// O += P . Lat as BF16 MMAs (m16n8k16, the 16 heads as M) with FP32 accumulation: q_lat and p are rounded to BF16
// for the MMA (as FlashMLA-style kernels run them), the max / exp / sums stay FP32. Partials as `attend`.
constexpr int kCtaTok = 128;
constexpr int kSub = 32;
constexpr int kPadL = kLat + 8;  // BF16 row pitch (conflict-free 32-bit fragment loads)
constexpr size_t kMmaSmem = sizeof(__nv_bfloat16) * (16 * kPadL + kSub * kPadL + 16 * (kSub + 8)) +
                            sizeof(float) * (16 * (kSub + 1) + 3 * 16) + sizeof(int) * kSub;

using mirage::cuda_core::mma_bf16;

__device__ __forceinline__ unsigned ld32(const __nv_bfloat16* p) { return *reinterpret_cast<const unsigned*>(p); }
__device__ __forceinline__ unsigned pack2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
  return static_cast<unsigned>(__bfloat16_as_ushort(lo)) | (static_cast<unsigned>(__bfloat16_as_ushort(hi)) << 16);
}

__global__ void __launch_bounds__(128) attend_mma(const float* __restrict__ q_lat, int heads,
                                                 const __nv_bfloat16* __restrict__ latent,
                                                 const int* __restrict__ tokens, int n, float* __restrict__ pm,
                                                 float* __restrict__ pl, float* __restrict__ po,
                                                 long long q_ld, long long part_ld, const int* __restrict__ active) {
  glm53_pdl::wait();
  if (active && static_cast<int>(blockIdx.z) >= max(1, *active)) return;
  extern __shared__ __align__(16) unsigned char smem[];
  auto* ql = reinterpret_cast<__nv_bfloat16*>(smem);                // [16][kPadL]
  auto* lat = ql + 16 * kPadL;                                      // [kSub][kPadL]
  auto* pb = lat + kSub * kPadL;                                    // [16][kSub + 8]
  auto* sc = reinterpret_cast<float*>(pb + 16 * (kSub + 8));        // [16][kSub + 1]
  float* m_s = sc + 16 * (kSub + 1);
  float* l_s = m_s + 16;
  float* al_s = l_s + 16;
  int* tok = reinterpret_cast<int*>(al_s + 16);
  q_lat += blockIdx.z * q_ld; pm += blockIdx.z * part_ld; pl += blockIdx.z * part_ld;
  po += blockIdx.z * part_ld; tokens += static_cast<long long>(blockIdx.z) * n;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, gr = lane / 4, qd = lane % 4;
  const int chunk = blockIdx.x;
  for (int i = threadIdx.x; i < 16 * kLat; i += blockDim.x) {
    const int h = i / kLat, c = i % kLat;
    ql[h * kPadL + c] = __float2bfloat16_rn(h < heads ? q_lat[h * kLat + c] : 0.0f);
  }
  if (threadIdx.x < 16) { m_s[threadIdx.x] = -INFINITY; l_s[threadIdx.x] = 0.0f; }
  float o[16][4];
#pragma unroll
  for (int t = 0; t < 16; ++t) o[t][0] = o[t][1] = o[t][2] = o[t][3] = 0.0f;
  for (int sub = 0; sub < kCtaTok / kSub; ++sub) {
    const int base = chunk * kCtaTok + sub * kSub;
    __syncthreads();  // the previous sub-chunk's lat / pb reads are done
    if (threadIdx.x < kSub) tok[threadIdx.x] = base + threadIdx.x < n ? tokens[base + threadIdx.x] : -1;
    __syncthreads();
    for (int i = threadIdx.x; i < kSub * (kLat / 8); i += blockDim.x) {
      const int r = i / (kLat / 8), c8 = i % (kLat / 8);
      uint4 v = make_uint4(0, 0, 0, 0);
      if (tok[r] >= 0) v = __ldg(reinterpret_cast<const uint4*>(latent + static_cast<long long>(tok[r]) * kLat) + c8);
      *reinterpret_cast<uint4*>(&lat[r * kPadL + 8 * c8]) = v;
    }
    __syncthreads();
    // S: warp w -> tokens 8w .. 8w + 7 (one n-tile), K = 512 (32 k-steps)
    {
      float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      const __nv_bfloat16* brow = lat + (8 * warp + gr) * kPadL + 2 * qd;
#pragma unroll 8
      for (int k0 = 0; k0 < kLat; k0 += 16) {
        const unsigned a0 = ld32(ql + gr * kPadL + k0 + 2 * qd), a1 = ld32(ql + (gr + 8) * kPadL + k0 + 2 * qd);
        const unsigned a2 = ld32(ql + gr * kPadL + k0 + 8 + 2 * qd), a3 = ld32(ql + (gr + 8) * kPadL + k0 + 8 + 2 * qd);
        mma_bf16(d, a0, a1, a2, a3, ld32(brow + k0), ld32(brow + k0 + 8));
      }
      const int t0 = 8 * warp + 2 * qd;
      sc[gr * (kSub + 1) + t0] = tok[t0] >= 0 ? d[0] * 0.0625f : -INFINITY;
      sc[gr * (kSub + 1) + t0 + 1] = tok[t0 + 1] >= 0 ? d[1] * 0.0625f : -INFINITY;
      sc[(gr + 8) * (kSub + 1) + t0] = tok[t0] >= 0 ? d[2] * 0.0625f : -INFINITY;
      sc[(gr + 8) * (kSub + 1) + t0 + 1] = tok[t0 + 1] >= 0 ? d[3] * 0.0625f : -INFINITY;
    }
    __syncthreads();
    // online softmax: warp w -> heads 4w .. 4w + 3, lane = token
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int h = 4 * warp + j;
      const float v = sc[h * (kSub + 1) + lane];
      float mx = v;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, off));
      const float m_old = m_s[h], m_new = fmaxf(m_old, mx);
      const float p = m_new == -INFINITY ? 0.0f : expf(v - m_new);
      float sum = p;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffU, sum, off);
      pb[h * (kSub + 8) + lane] = __float2bfloat16_rn(p);
      if (lane == 0) {
        const float alpha = m_old == -INFINITY ? 0.0f : expf(m_old - m_new);
        al_s[h] = alpha;
        l_s[h] = l_s[h] * alpha + sum;
        m_s[h] = m_new;
      }
    }
    __syncthreads();
    // O = O * alpha + P . Lat: warp w -> dims 128w .. 128w + 127 (16 n-tiles), K = 32 tokens (2 k-steps)
    const float a_lo = al_s[gr], a_hi = al_s[gr + 8];
#pragma unroll
    for (int t = 0; t < 16; ++t) { o[t][0] *= a_lo; o[t][1] *= a_lo; o[t][2] *= a_hi; o[t][3] *= a_hi; }
#pragma unroll
    for (int ks = 0; ks < kSub; ks += 16) {
      const unsigned a0 = ld32(pb + gr * (kSub + 8) + ks + 2 * qd), a1 = ld32(pb + (gr + 8) * (kSub + 8) + ks + 2 * qd);
      const unsigned a2 = ld32(pb + gr * (kSub + 8) + ks + 8 + 2 * qd);
      const unsigned a3 = ld32(pb + (gr + 8) * (kSub + 8) + ks + 8 + 2 * qd);
      const __nv_bfloat16* r0 = lat + (ks + 2 * qd) * kPadL;
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        const int dcol = 128 * warp + 8 * t + gr;
        const unsigned b0 = pack2(r0[dcol], r0[kPadL + dcol]);
        const unsigned b1 = pack2(r0[8 * kPadL + dcol], r0[9 * kPadL + dcol]);
        mma_bf16(o[t], a0, a1, a2, a3, b0, b1);
      }
    }
  }
  __syncthreads();
  if (threadIdx.x < heads) { pm[chunk * heads + threadIdx.x] = m_s[threadIdx.x]; pl[chunk * heads + threadIdx.x] = l_s[threadIdx.x]; }
#pragma unroll
  for (int t = 0; t < 16; ++t) {
    const int dcol = 128 * warp + 8 * t + 2 * qd;
    if (gr < heads) {
      po[(static_cast<long long>(chunk) * heads + gr) * kLat + dcol] = o[t][0];
      po[(static_cast<long long>(chunk) * heads + gr) * kLat + dcol + 1] = o[t][1];
    }
    if (gr + 8 < heads) {
      po[(static_cast<long long>(chunk) * heads + gr + 8) * kLat + dcol] = o[t][2];
      po[(static_cast<long long>(chunk) * heads + gr + 8) * kLat + dcol + 1] = o[t][3];
    }
  }
}

// Prefill #4: batched MMA attend across up to `max_batch` rows (<= 63 in existing 16-row FMA scratch, zero extra
// VRAM) supporting both contiguous tokens (`world == 0`) and cyclic row-owner c_lists (`world > 0`). Every row's
// BF16 MMA and online-softmax arithmetic is verbatim attend_mma -> 100% bit-exact.
__global__ void __launch_bounds__(128) attend_mma_batched(
    const float* __restrict__ q_lat, int heads, const __nv_bfloat16* __restrict__ latent,
    const int* __restrict__ tokens, int n, int r0, int ss0, int world, int s4, float* __restrict__ pm,
    float* __restrict__ pl, float* __restrict__ po, long long q_ld, long long part_ld) {
  glm53_pdl::wait();
  extern __shared__ __align__(16) unsigned char smem[];
  auto* ql = reinterpret_cast<__nv_bfloat16*>(smem);                // [16][kPadL]
  auto* lat = ql + 16 * kPadL;                                      // [kSub][kPadL]
  auto* pb = lat + kSub * kPadL;                                    // [16][kSub + 8]
  auto* sc = reinterpret_cast<float*>(pb + 16 * (kSub + 8));        // [16][kSub + 1]
  float* m_s = sc + 16 * (kSub + 1);
  float* l_s = m_s + 16;
  float* al_s = l_s + 16;
  int* tok = reinterpret_cast<int*>(al_s + 16);
  const int z = static_cast<int>(blockIdx.z);
  const int r = r0 + z;
  long long tok_row = r;
  if (world > 0) {
    const int ss = ss0 + (r >> 4);
    tok_row = (static_cast<long long>(ss % world) * s4 + (ss / world)) * 16LL + (r & 15);
  }
  q_lat += static_cast<long long>(r) * q_ld;
  pm += static_cast<long long>(z) * part_ld;
  pl += static_cast<long long>(z) * part_ld;
  po += static_cast<long long>(z) * part_ld;
  tokens += tok_row * n;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, gr = lane / 4, qd = lane % 4;
  const int chunk = blockIdx.x;
  for (int i = threadIdx.x; i < 16 * kLat; i += blockDim.x) {
    const int h = i / kLat, c = i % kLat;
    ql[h * kPadL + c] = __float2bfloat16_rn(h < heads ? q_lat[h * kLat + c] : 0.0f);
  }
  if (threadIdx.x < 16) { m_s[threadIdx.x] = -INFINITY; l_s[threadIdx.x] = 0.0f; }
  float o[16][4];
#pragma unroll
  for (int t = 0; t < 16; ++t) o[t][0] = o[t][1] = o[t][2] = o[t][3] = 0.0f;
  for (int sub = 0; sub < kCtaTok / kSub; ++sub) {
    const int base = chunk * kCtaTok + sub * kSub;
    __syncthreads();
    if (threadIdx.x < kSub) tok[threadIdx.x] = base + threadIdx.x < n ? tokens[base + threadIdx.x] : -1;
    __syncthreads();
    for (int i = threadIdx.x; i < kSub * (kLat / 8); i += blockDim.x) {
      const int rr = i / (kLat / 8), c8 = i % (kLat / 8);
      uint4 v = make_uint4(0, 0, 0, 0);
      if (tok[rr] >= 0) v = __ldg(reinterpret_cast<const uint4*>(latent + static_cast<long long>(tok[rr]) * kLat) + c8);
      *reinterpret_cast<uint4*>(&lat[rr * kPadL + 8 * c8]) = v;
    }
    __syncthreads();
    {
      float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      const __nv_bfloat16* brow = lat + (8 * warp + gr) * kPadL + 2 * qd;
#pragma unroll 8
      for (int k0 = 0; k0 < kLat; k0 += 16) {
        const unsigned a0 = ld32(ql + gr * kPadL + k0 + 2 * qd), a1 = ld32(ql + (gr + 8) * kPadL + k0 + 2 * qd);
        const unsigned a2 = ld32(ql + gr * kPadL + k0 + 8 + 2 * qd), a3 = ld32(ql + (gr + 8) * kPadL + k0 + 8 + 2 * qd);
        mma_bf16(d, a0, a1, a2, a3, ld32(brow + k0), ld32(brow + k0 + 8));
      }
      const int t0 = 8 * warp + 2 * qd;
      sc[gr * (kSub + 1) + t0] = tok[t0] >= 0 ? d[0] * 0.0625f : -INFINITY;
      sc[gr * (kSub + 1) + t0 + 1] = tok[t0 + 1] >= 0 ? d[1] * 0.0625f : -INFINITY;
      sc[(gr + 8) * (kSub + 1) + t0] = tok[t0] >= 0 ? d[2] * 0.0625f : -INFINITY;
      sc[(gr + 8) * (kSub + 1) + t0 + 1] = tok[t0 + 1] >= 0 ? d[3] * 0.0625f : -INFINITY;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int h = 4 * warp + j;
      const float v = sc[h * (kSub + 1) + lane];
      float mx = v;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, off));
      const float m_old = m_s[h], m_new = fmaxf(m_old, mx);
      const float p = m_new == -INFINITY ? 0.0f : expf(v - m_new);
      float sum = p;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffU, sum, off);
      pb[h * (kSub + 8) + lane] = __float2bfloat16_rn(p);
      if (lane == 0) {
        const float alpha = m_old == -INFINITY ? 0.0f : expf(m_old - m_new);
        al_s[h] = alpha;
        l_s[h] = l_s[h] * alpha + sum;
        m_s[h] = m_new;
      }
    }
    __syncthreads();
    const float a_lo = al_s[gr], a_hi = al_s[gr + 8];
#pragma unroll
    for (int t = 0; t < 16; ++t) { o[t][0] *= a_lo; o[t][1] *= a_lo; o[t][2] *= a_hi; o[t][3] *= a_hi; }
#pragma unroll
    for (int ks = 0; ks < kSub; ks += 16) {
      const unsigned a0 = ld32(pb + gr * (kSub + 8) + ks + 2 * qd), a1 = ld32(pb + (gr + 8) * (kSub + 8) + ks + 2 * qd);
      const unsigned a2 = ld32(pb + gr * (kSub + 8) + ks + 8 + 2 * qd);
      const unsigned a3 = ld32(pb + (gr + 8) * (kSub + 8) + ks + 8 + 2 * qd);
      const __nv_bfloat16* r0_lat = lat + (ks + 2 * qd) * kPadL;
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        const int dcol = 128 * warp + 8 * t + gr;
        const unsigned b0 = pack2(r0_lat[dcol], r0_lat[kPadL + dcol]);
        const unsigned b1 = pack2(r0_lat[8 * kPadL + dcol], r0_lat[9 * kPadL + dcol]);
        mma_bf16(o[t], a0, a1, a2, a3, b0, b1);
      }
    }
  }
  __syncthreads();
  if (threadIdx.x < heads) { pm[chunk * heads + threadIdx.x] = m_s[threadIdx.x]; pl[chunk * heads + threadIdx.x] = l_s[threadIdx.x]; }
#pragma unroll
  for (int t = 0; t < 16; ++t) {
    const int dcol = 128 * warp + 8 * t + 2 * qd;
    if (gr < heads) {
      po[(static_cast<long long>(chunk) * heads + gr) * kLat + dcol] = o[t][0];
      po[(static_cast<long long>(chunk) * heads + gr) * kLat + dcol + 1] = o[t][1];
    }
    if (gr + 8 < heads) {
      po[(static_cast<long long>(chunk) * heads + gr + 8) * kLat + dcol] = o[t][2];
      po[(static_cast<long long>(chunk) * heads + gr + 8) * kLat + dcol + 1] = o[t][3];
    }
  }
}

bool mla_fma() {
  static const bool on = [] { const char* e = std::getenv("MIRAGE_GLM53_MLA_FMA"); return e && e[0] == '1'; }();
  return on;
}

__global__ void __launch_bounds__(64) combine_lat(const float* __restrict__ pm, const float* __restrict__ pl,
                                                  const float* __restrict__ po, int chunks, int heads,
                                                  float* __restrict__ o_lat, long long part_ld, long long o_ld,
                                                  const int* __restrict__ active) {
  glm53_pdl::wait();
  if (active && static_cast<int>(blockIdx.z) >= max(1, *active)) return;
  pm += blockIdx.z * part_ld; pl += blockIdx.z * part_ld; po += blockIdx.z * part_ld;
  o_lat += blockIdx.z * o_ld;
  const int h = blockIdx.x, c = blockIdx.y * 64 + threadIdx.x;
  float m = -INFINITY;
  for (int k = 0; k < chunks; ++k) m = fmaxf(m, pm[k * heads + h]);
  float l = 0.0f, acc = 0.0f;
  for (int k = 0; k < chunks; ++k) {
    const float mk = pm[k * heads + h];
    const float f = mk == -INFINITY ? 0.0f : expf(mk - m);
    l += f * pl[k * heads + h];
    acc = fmaf(f, po[(static_cast<long long>(k) * heads + h) * kLat + c], acc);
  }
  o_lat[h * kLat + c] = acc / l;
}

// grid (heads, 256 / 32), 256 threads (8 warps x 4 outputs): out[h][e] = sum_c W_uv[h][e][c] o_lat[h][c].
template <int R>
__global__ void __launch_bounds__(256) uv_proj(const float* __restrict__ o_lat, const __nv_bfloat16* __restrict__ kv_b,
                                               int head0, __nv_bfloat16* __restrict__ out, long long out_ld,
                                               long long scratch_ld, int rows, const int* __restrict__ active) {
  glm53_pdl::wait();
  if (active) rows = min(rows, max(1, *active));
  const int h = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const __nv_bfloat16* wv = kv_b + (static_cast<long long>(head0 + h) * (kNope + kV) + kNope) * kLat;
  for (int t = 0; t < 4; ++t) {
    const int e = blockIdx.y * 32 + warp * 4 + t;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int c = lane; c < kLat; c += 32) {
      const float w = __bfloat162float(wv[e * kLat + c]);
#pragma unroll
      for (int r = 0; r < R; ++r)
        if (r < rows) acc[r] = fmaf(w, o_lat[r * scratch_ld + h * kLat + c], acc[r]);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) acc[r] += __shfl_xor_sync(0xffffffffU, acc[r], off);
    }
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < R; ++r)
        if (r < rows) out[r * out_ld + h * kV + e] = __float2bfloat16_rn(acc[r]);
    }
  }
}

// ------------------------------------------- fast prefill phase 2e: the absorb / output projections over a chunk
// q_absorb<16> and uv_proj<16> with a row-group grid dimension (blockIdx.z = rows 16 z .. 16 z + 15): the bodies are
// theirs verbatim, so every row keeps the one-row form's products and summation order (as q_absorb<R> / uv_proj<R>
// keep it for any R); q_lat / o_lat rows lat_ld apart. rows: the chunk's (the last group shorter).
__global__ void __launch_bounds__(256) q_absorb_chunk(const __nv_bfloat16* __restrict__ q,
                                                      const __nv_bfloat16* __restrict__ kv_b, int head0,
                                                      float* __restrict__ q_lat, long long q_ld, long long lat_ld,
                                                      int rows) {
  glm53_pdl::wait();
  constexpr int R = 16;
  const int r0 = blockIdx.z * R;
  rows = min(R, rows - r0);  // >= 1: the grid covers ceil(rows / 16) groups
  q += static_cast<long long>(r0) * q_ld;
  q_lat += static_cast<long long>(r0) * lat_ld;
  __shared__ float part[4][R][64];
  const int h = blockIdx.x, c = blockIdx.y * 64 + threadIdx.x % 64, g = threadIdx.x / 64;
  const __nv_bfloat16* w = kv_b + static_cast<long long>(head0 + h) * (kNope + kV) * kLat;
  float acc[R][4];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.0f;
  for (int d = g * 64; d < g * 64 + 64; d += 4) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const float wv = __bfloat162float(w[(d + u) * kLat + c]);
#pragma unroll
      for (int r = 0; r < R; ++r)
        if (r < rows) acc[r][u] = fmaf(__bfloat162float(q[r * q_ld + h * kNope + d + u]), wv, acc[r][u]);
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) part[g][r][threadIdx.x % 64] = ((acc[r][0] + acc[r][1]) + acc[r][2]) + acc[r][3];
  __syncthreads();
  if (g == 0) {
    const int i = threadIdx.x;
#pragma unroll
    for (int r = 0; r < R; ++r)
      if (r < rows) q_lat[r * lat_ld + h * kLat + c] = ((part[0][r][i] + part[1][r][i]) + part[2][r][i]) + part[3][r][i];
  }
}

__global__ void __launch_bounds__(256) uv_proj_chunk(const float* __restrict__ o_lat,
                                                     const __nv_bfloat16* __restrict__ kv_b, int head0,
                                                     __nv_bfloat16* __restrict__ out, long long out_ld,
                                                     long long lat_ld, int rows) {
  glm53_pdl::wait();
  constexpr int R = 16;
  const int r0 = blockIdx.z * R;
  rows = min(R, rows - r0);
  o_lat += static_cast<long long>(r0) * lat_ld;
  out += static_cast<long long>(r0) * out_ld;
  const int h = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const __nv_bfloat16* wv = kv_b + (static_cast<long long>(head0 + h) * (kNope + kV) + kNope) * kLat;
  for (int t = 0; t < 4; ++t) {
    const int e = blockIdx.y * 32 + warp * 4 + t;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int c = lane; c < kLat; c += 32) {
      const float w = __bfloat162float(wv[e * kLat + c]);
#pragma unroll
      for (int r = 0; r < R; ++r)
        if (r < rows) acc[r] = fmaf(w, o_lat[r * lat_ld + h * kLat + c], acc[r]);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) acc[r] += __shfl_xor_sync(0xffffffffU, acc[r], off);
    }
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < R; ++r)
        if (r < rows) out[r * out_ld + h * kV + e] = __float2bfloat16_rn(acc[r]);
    }
  }
}

}  // namespace

extern "C" size_t mirage_glm53_sparse_mla_scratch_bytes(int heads, int max_tokens) {
  const int chunks = (max_tokens + kChunk - 1) / kChunk;
  return sizeof(float) * (static_cast<size_t>(heads) * kLat + 2 * static_cast<size_t>(chunks) * heads +
                          static_cast<size_t>(chunks) * heads * kLat + static_cast<size_t>(heads) * kLat);
}

extern "C" cudaError_t mirage_glm53_sparse_mla_rows_impl(const void* q, int rows, int heads, const void* kv_b,
                                                         int head0, const void* latent, const int* tokens, int n,
                                                         void* scratch, void* out, int fma, const int* active,
                                                         cudaStream_t stream) {
  if (rows <= 0 || rows > 16 || heads <= 0 || heads > kMaxHeads || n <= 0) return cudaErrorInvalidValue;
  const int chunks = fma ? (n + kChunk - 1) / kChunk : (n + kCtaTok - 1) / kCtaTok;
  // per-row scratch (floats): q_lat | pm | pl | po | o_lat, rows apart (sized for the FMA kernel's 32-token chunks)
  const long long per_row = static_cast<long long>(mirage_glm53_sparse_mla_scratch_bytes(heads, n) / sizeof(float));
  float* q_lat = static_cast<float*>(scratch);
  float* pm = q_lat + heads * kLat;
  float* pl = pm + chunks * heads;
  float* po = pl + chunks * heads;
  float* o_lat = po + static_cast<size_t>(chunks) * heads * kLat;
  const auto* kvb = static_cast<const __nv_bfloat16*>(kv_b);
  const long long q_ld = static_cast<long long>(heads) * kNope;
  const auto* qb = static_cast<const __nv_bfloat16*>(q);
  if (rows <= 4)
    glm53_pdl::launch(q_absorb<4>, dim3(heads, kLat / 64), 256, 0, stream, qb, kvb, head0, q_lat, q_ld, per_row, rows,
                      active);
  else if (rows <= 8)
    glm53_pdl::launch(q_absorb<8>, dim3(heads, kLat / 64), 256, 0, stream, qb, kvb, head0, q_lat, q_ld, per_row, rows,
                      active);
  else
    glm53_pdl::launch(q_absorb<16>, dim3(heads, kLat / 64), 256, 0, stream, qb, kvb, head0, q_lat, q_ld, per_row, rows,
                      active);
  if (fma) {
    glm53_pdl::launch(attend, dim3(chunks, 1, rows), 256, 0, stream, q_lat, heads,
                      static_cast<const __nv_bfloat16*>(latent), tokens, n, pm, pl, po, per_row, per_row);
  } else {
    static bool attr = [] {
      return cudaFuncSetAttribute(attend_mma, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  static_cast<int>(kMmaSmem)) == cudaSuccess;
    }();
    if (!attr) return cudaErrorInvalidValue;
    glm53_pdl::launch(attend_mma, dim3(chunks, 1, rows), 128, kMmaSmem, stream, q_lat, heads,
                      static_cast<const __nv_bfloat16*>(latent), tokens, n, pm, pl, po, per_row, per_row, active);
  }
  glm53_pdl::launch(combine_lat, dim3(heads, kLat / 64, rows), 64, 0, stream, pm, pl, po, chunks, heads, o_lat, per_row,
                    per_row, active);
  auto* ob = static_cast<__nv_bfloat16*>(out);
  const long long out_ld = static_cast<long long>(heads) * kV;
  if (rows <= 4)
    glm53_pdl::launch(uv_proj<4>, dim3(heads, kV / 32), 256, 0, stream, o_lat, kvb, head0, ob, out_ld, per_row, rows,
                      active);
  else if (rows <= 8)
    glm53_pdl::launch(uv_proj<8>, dim3(heads, kV / 32), 256, 0, stream, o_lat, kvb, head0, ob, out_ld, per_row, rows,
                      active);
  else
    glm53_pdl::launch(uv_proj<16>, dim3(heads, kV / 32), 256, 0, stream, o_lat, kvb, head0, ob, out_ld, per_row, rows,
                      active);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_sparse_mla_rows(const void* q, int rows, int heads, const void* kv_b, int head0,
                                                    const void* latent, const int* tokens, int n, void* scratch,
                                                    void* out, const int* active, cudaStream_t stream) {
  return mirage_glm53_sparse_mla_rows_impl(q, rows, heads, kv_b, head0, latent, tokens, n, scratch, out,
                                           mla_fma() ? 1 : 0, active, stream);
}

extern "C" cudaError_t mirage_glm53_sparse_mla(const void* q, int heads, const void* kv_b, int head0, const void* latent,
                                               const int* tokens, int n, void* scratch, void* out, cudaStream_t stream) {
  return mirage_glm53_sparse_mla_rows(q, 1, heads, kv_b, head0, latent, tokens, n, scratch, out, nullptr, stream);
}

namespace {
cudaError_t sparse_mla_chunk_after_absorb_impl(int rows, int heads, const void* kv_b, int head0, const void* latent,
                                               const int* tokens, int n, int ss0, int world, int s4, void* scratch,
                                               const float* q_lat_c, float* o_lat_c, void* out, cudaStream_t stream) {
  if (rows <= 0 || heads <= 0 || heads > kMaxHeads || n <= 0) return cudaErrorInvalidValue;
  if (world < 0 || (world > 0 && (ss0 < 0 || s4 <= 0))) return cudaErrorInvalidValue;
  const int fma = mla_fma() ? 1 : 0;
  const int chunks = fma ? (n + kChunk - 1) / kChunk : (n + kCtaTok - 1) / kCtaTok;
  const long long per_row = static_cast<long long>(mirage_glm53_sparse_mla_scratch_bytes(heads, n) / sizeof(float));
  const auto* kvb = static_cast<const __nv_bfloat16*>(kv_b);
  const long long lat_ld = static_cast<long long>(heads) * kLat;
  const long long out_ld = static_cast<long long>(heads) * kV;
  const int groups = (rows + 15) / 16;
  if (!fma) {
    static bool attr_b = [] {
      return cudaFuncSetAttribute(attend_mma_batched, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  static_cast<int>(kMmaSmem)) == cudaSuccess;
    }();
    if (!attr_b) return cudaErrorInvalidValue;
    // Existing 16-row FMA scratch holds 16 * per_row floats; MMA attend only needs (pm, pl, po) per row
    // (= chunks * heads * (2 + kLat) floats), so up to ~63 rows fit per batched launch with zero extra VRAM.
    const long long per_row_mma = static_cast<long long>(chunks) * heads * (2 + kLat);
    const long long total_floats = 16LL * per_row;
    const int max_batch = static_cast<int>(total_floats / per_row_mma);
    const int batch_cap = max_batch >= 1 ? max_batch : 1;
    float* pm_b = static_cast<float*>(scratch);
    float* pl_b = pm_b + static_cast<long long>(chunks) * heads;
    float* po_b = pl_b + static_cast<long long>(chunks) * heads;
    for (int r0 = 0; r0 < rows; r0 += batch_cap) {
      const int B = rows - r0 < batch_cap ? rows - r0 : batch_cap;
      glm53_pdl::launch(attend_mma_batched, dim3(chunks, 1, B), 128, kMmaSmem, stream, q_lat_c, heads,
                        static_cast<const __nv_bfloat16*>(latent), tokens, n, r0, ss0, world, s4, pm_b, pl_b, po_b,
                        lat_ld, per_row_mma);
      glm53_pdl::launch(combine_lat, dim3(heads, kLat / 64, B), 64, 0, stream, pm_b, pl_b, po_b, chunks, heads,
                        o_lat_c + static_cast<long long>(r0) * lat_ld, per_row_mma, lat_ld,
                        static_cast<const int*>(nullptr));
    }
  } else {
    float* q_lat = static_cast<float*>(scratch);
    float* pm = q_lat + heads * kLat;
    float* pl = pm + chunks * heads;
    float* po = pl + chunks * heads;
    for (int gi = 0; gi < groups; ++gi) {
      const int R = rows - 16 * gi < 16 ? rows - 16 * gi : 16;
      const float* ql_g = q_lat_c + 16LL * gi * lat_ld;
      float* ol_g = o_lat_c + 16LL * gi * lat_ld;
      const int ss = ss0 + gi;
      const long long tok_row =
          (world > 0) ? (static_cast<long long>(ss % world) * s4 + ss / world) * 16LL : 16LL * gi;
      const int* tk = tokens + tok_row * n;
      glm53_pdl::launch(attend, dim3(chunks, 1, R), 256, 0, stream, ql_g, heads,
                        static_cast<const __nv_bfloat16*>(latent), tk, n, pm, pl, po, lat_ld, per_row);
      glm53_pdl::launch(combine_lat, dim3(heads, kLat / 64, R), 64, 0, stream, pm, pl, po, chunks, heads, ol_g, per_row,
                        lat_ld, static_cast<const int*>(nullptr));
    }
  }
  glm53_pdl::launch(uv_proj_chunk, dim3(heads, kV / 32, groups), 256, 0, stream, o_lat_c, kvb, head0,
                    static_cast<__nv_bfloat16*>(out), out_ld, lat_ld, rows);
  return cudaGetLastError();
}

cudaError_t sparse_mla_chunk_impl(const void* q, int rows, int heads, const void* kv_b, int head0, const void* latent,
                                  const int* tokens, int n, int ss0, int world, int s4, void* scratch, float* q_lat_c,
                                  float* o_lat_c, void* out, cudaStream_t stream) {
  cudaError_t e = mirage_glm53_sparse_mla_q_absorb(q, rows, heads, kv_b, head0, q_lat_c, stream);
  if (e != cudaSuccess) return e;
  return sparse_mla_chunk_after_absorb_impl(rows, heads, kv_b, head0, latent, tokens, n, ss0, world, s4, scratch,
                                            q_lat_c, o_lat_c, out, stream);
}
}  // namespace

extern "C" cudaError_t mirage_glm53_sparse_mla_q_absorb(const void* q, int rows, int heads, const void* kv_b,
                                                        int head0, float* q_lat_c, cudaStream_t stream) {
  if (rows <= 0 || heads <= 0 || heads > kMaxHeads) return cudaErrorInvalidValue;
  const long long q_ld = static_cast<long long>(heads) * kNope, lat_ld = static_cast<long long>(heads) * kLat;
  const int groups = (rows + 15) / 16;
  glm53_pdl::launch(q_absorb_chunk, dim3(heads, kLat / 64, groups), 256, 0, stream,
                    static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(kv_b), head0, q_lat_c,
                    q_ld, lat_ld, rows);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_sparse_mla_chunk_owner_after_absorb(int rows, int heads, const void* kv_b,
                                                                        int head0, const void* latent,
                                                                        const int* c_lists, int n, int ss0, int world,
                                                                        int s4, void* scratch, const float* q_lat_c,
                                                                        float* o_lat_c, void* out,
                                                                        cudaStream_t stream) {
  if (world <= 0 || s4 <= 0 || ss0 < 0) return cudaErrorInvalidValue;
  return sparse_mla_chunk_after_absorb_impl(rows, heads, kv_b, head0, latent, c_lists, n, ss0, world, s4, scratch,
                                            q_lat_c, o_lat_c, out, stream);
}

// Fast prefill phase 2e: the sparse MLA of `rows` (any) query rows: q_absorb once over the rows (q_absorb_chunk ->
// q_lat_c [rows][heads][512] FP32), then per 16-row group the unchanged attend (FMA or MMA, as mla_fma) and combine on
// the 16-row scratch (sparse_mla_scratch_bytes rows apart; q_lat copied in, o_lat copied out: the same bytes), then
// uv_proj once over the rows (uv_proj_chunk, o_lat_c -> out [rows][heads][256] BF16). Per row the bytes
// mirage_glm53_sparse_mla_rows gives when called per 16-row group. tokens [rows][n]; no verify cutoff.
extern "C" cudaError_t mirage_glm53_sparse_mla_chunk(const void* q, int rows, int heads, const void* kv_b, int head0,
                                                     const void* latent, const int* tokens, int n, void* scratch,
                                                     float* q_lat_c, float* o_lat_c, void* out, cudaStream_t stream) {
  return sparse_mla_chunk_impl(q, rows, heads, kv_b, head0, latent, tokens, n, 0, 0, 0, scratch, q_lat_c, o_lat_c, out,
                               stream);
}

// Track P2: IDX_OWNER=1 + MLA_CHUNK=1 composition (reads cyclic `[world][s4][16][n]` c_lists directly, zero copy).
extern "C" cudaError_t mirage_glm53_sparse_mla_chunk_owner(const void* q, int rows, int heads, const void* kv_b,
                                                           int head0, const void* latent, const int* c_lists, int n,
                                                           int ss0, int world, int s4, void* scratch, float* q_lat_c,
                                                           float* o_lat_c, void* out, cudaStream_t stream) {
  if (world <= 0 || s4 <= 0 || ss0 < 0) return cudaErrorInvalidValue;
  return sparse_mla_chunk_impl(q, rows, heads, kv_b, head0, latent, c_lists, n, ss0, world, s4, scratch, q_lat_c,
                               o_lat_c, out, stream);
}
