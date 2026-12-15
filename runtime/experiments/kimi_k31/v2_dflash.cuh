#pragma once
// Mirage Kimi K3.1 V2 TP4-Sharded W4A16 (NVFP4) DFlash2 Speculative Drafter.
//
// - Quantizes all DFlash2 linear layers + sharded draft lm_head on-the-fly at load time
//   to NVFP4 (via mirage_glm53_w4a16_quantize / gemv4.cu) -> ~0.55 GiB/rank, ~3-4.5 ms/propose!
// - Zero target intelligence degradation: target verification remains 100% exact.
// - 100% GPU-side distributed Top-32 + candidate_selector -> ZERO D2H read_back, ZERO CPU sort!
// - Fully CUDA-Graph-capturable using device-side `*d_pos` and `*d_anchor` pointers!
#include "v2_kernels.cuh"
#include "v2_prefill.cuh"
#include "rdma_fabric.hpp"
#include "mirage/backends/glm53_flash/gemv4.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <array>
#include <vector>

namespace mirage::k31::v2 {

constexpr int kDraftLayers = 5;
constexpr int kDraftLen = 5;         // 1 anchor + 4 draft tokens
constexpr int kDraftSteps = 4;       // draft_len - 1
constexpr int kDraftWindow = 1024;
constexpr int kDraftGroup = 16;
constexpr int kDraftCoefs = 4 * kHidden / kDraftGroup;  // 1792
constexpr int kDraftLocalFf = 14336 / kWorld;           // 3584
constexpr int kDraftSelRank = 256;
constexpr int kDraftMaskId = 163824;
constexpr int kTapLayers[6] = {8, 24, 52, 68, 84, 92};
constexpr int kNumTaps = 6;
constexpr int kTapWidth = kNumTaps * kHidden;           // 43008
constexpr int kLocalTapWidth = kTapWidth / kWorld;      // 10752

// ---------------------------------------------------------------------------
// Device kernels for DFlash2 (all PDL-ready & CUDA-Graph-safe via *d_pos!)
// ---------------------------------------------------------------------------

// BF16 two-tap gated conv: side=0 writes y = conv(x), side=1 adds y += conv(x) (residual!).
__global__ void __launch_bounds__(256)
k_draft_conv_bf16(const BF* __restrict__ x, const float* __restrict__ delta,
                  const BF* __restrict__ base, BF* __restrict__ y, int side) {
  glm53_pdl::wait();
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= kDraftLen * kHidden) return;
  const int row = i / kHidden;
  const int c = i % kHidden;
  float acc = 0.f;
  const int max_tap = min(1, row);
  for (int tap = 0; tap <= max_tap; ++tap) {
    int idx = side * 2 + tap;
    float coeff = __bfloat162float(base[idx * kHidden + c]) +
                  delta[row * kDraftCoefs + idx * (kHidden / kDraftGroup) + c / kDraftGroup];
    acc = fmaf(coeff, __bfloat162float(x[i - tap * kHidden]), acc);
  }
  if (side)
    y[i] = __float2bfloat16_rn(__bfloat162float(y[i]) + acc);
  else
    y[i] = __float2bfloat16_rn(acc);
}

__global__ void __launch_bounds__(256)
k_draft_silu_bf16(BF* __restrict__ gate, const BF* __restrict__ up, int n) {
  glm53_pdl::wait();
  int i = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (i >= n) return;
  uint2 gv = *reinterpret_cast<const uint2*>(gate + i);
  uint2 uv = *reinterpret_cast<const uint2*>(up + i);
  const BF* gb = reinterpret_cast<const BF*>(&gv);
  const BF* ub = reinterpret_cast<const BF*>(&uv);
  auto fn = [](BF g, BF u) {
    float x = __bfloat162float(g);
    return x / (1.f + expf(-x)) * __bfloat162float(u);
  };
  __nv_bfloat162 o0 = __floats2bfloat162_rn(fn(gb[0], ub[0]), fn(gb[1], ub[1]));
  __nv_bfloat162 o1 = __floats2bfloat162_rn(fn(gb[2], ub[2]), fn(gb[3], ub[3]));
  *reinterpret_cast<uint2*>(gate + i) =
      make_uint2(*reinterpret_cast<const unsigned*>(&o0), *reinterpret_cast<const unsigned*>(&o1));
}

// Interleaved YaRN RoPE on last 64 dims in FP64 phase (accurate up to 1M context!).
// Reads position from *d_pos + pos_offset (or literal pos if d_pos == nullptr).
__global__ void __launch_bounds__(32)
k_draft_rope_bf16(BF* __restrict__ x, const int* __restrict__ d_pos, int pos_literal,
                  int stride, int count_rows) {
  glm53_pdl::wait();
  if (static_cast<int>(blockIdx.x) >= count_rows) return;
  const int j = threadIdx.x;  // 0..31 -> 32 pairs = 64 dims
  const int pos = d_pos ? *d_pos : pos_literal;
  constexpr double theta = 50000.0, factor = 32.0;
  constexpr double two_pi = 6.283185307179586476925;
  const double fast = floor(32.0 * log(32768.0 / (two_pi * 32.0)) / log(theta));
  const double slow = ceil(32.0 * log(32768.0 / two_pi) / log(theta));
  const double mix = fmin(1.0, fmax(0.0, (double(j) - fast) / (slow - fast)));
  const double angle = double(pos + static_cast<int>(blockIdx.x)) * pow(theta, -double(j) / 32.0) *
                       (1.0 - mix + mix / factor);
  double ds, dc;
  sincos(angle, &ds, &dc);
  float s = float(ds), c = float(dc);
  BF* p = x + (static_cast<size_t>(blockIdx.x) * gridDim.y + blockIdx.y) * stride + stride - kRope + 2 * j;
  float u = __bfloat162float(p[0]);
  float v = __bfloat162float(p[1]);
  p[0] = __float2bfloat16_rn(u * c - v * s);
  p[1] = __float2bfloat16_rn(u * s + v * c);
}

// Copy rows [0..count-1] of KV [count][kKvWidth] BF16 into circular ring[kDraftWindow][kKvWidth] at (*d_pos + r) % 1024!
// When d_limit != nullptr, skips rows r >= *d_limit (CUDA-Graph-safe accepted-only ring commit!).
__global__ void __launch_bounds__(256)
k_draft_ring_write(const BF* __restrict__ kv_in, BF* __restrict__ ring,
                   const int* __restrict__ d_pos, int pos_literal, int count,
                   const int* __restrict__ d_limit = nullptr) {
  glm53_pdl::wait();
  const int r = blockIdx.x;
  const int lim = d_limit ? min(count, *d_limit) : count;
  if (r >= lim) return;
  const int pos = (d_pos ? *d_pos : pos_literal) + r;
  const int slot = mirage::cuda_core::dflash_ring_slot(pos, kDraftWindow);
  const BF* src = kv_in + static_cast<size_t>(r) * kKvWidth;
  BF* dst = ring + static_cast<size_t>(slot) * kKvWidth;
  for (int i = threadIdx.x * 8; i < kKvWidth; i += 256 * 8)
    *reinterpret_cast<uint4*>(dst + i) = *reinterpret_cast<const uint4*>(src + i);
}

// Wave-5 Shared-Weight 5-Row Local MLA Absorb for DFlash2 (reads BF16 kvb ONCE across all 5 draft rows -> 5x less HBM!).
// Grid: (kCdim / 64, kLocalHeads), 256 threads (64 cols x 4 d-groups).
__global__ void __launch_bounds__(256)
k_draft_absorb_5r(const BF* __restrict__ q, const BF* __restrict__ kvb, float* __restrict__ latent_q) {
  glm53_pdl::wait();
  const int hl = blockIdx.y;
  const int c = blockIdx.x * 64 + (threadIdx.x & 63);
  const int g = threadIdx.x >> 6;
  const BF* wb = kvb + static_cast<size_t>(hl) * 2 * kDim * kCdim;
  float acc[kDraftLen];
#pragma unroll
  for (int r = 0; r < kDraftLen; ++r) acc[r] = 0.f;
  const int d0 = g * 32;
#pragma unroll 4
  for (int d = d0; d < d0 + 32; ++d) {
    float wv = __bfloat162float(wb[d * kCdim + c]);
#pragma unroll
    for (int r = 0; r < kDraftLen; ++r)
      acc[r] = fmaf(__bfloat162float(__ldg(&q[(r * kLocalHeads + hl) * (kDim + kRope) + d])), wv, acc[r]);
  }
  __shared__ float part[4][kDraftLen][64];
  const int lc = threadIdx.x & 63;
#pragma unroll
  for (int r = 0; r < kDraftLen; ++r) part[g][r][lc] = acc[r];
  __syncthreads();
  if (g == 0) {
#pragma unroll
    for (int r = 0; r < kDraftLen; ++r) {
      latent_q[(r * kLocalHeads + hl) * kCdim + c] =
          (part[0][r][lc] + part[1][r][lc]) + (part[2][r][lc] + part[3][r][lc]);
    }
  }
}

// Local 24-head MLA absorb for DFlash2 (BF16 kv_b_K: [24, 256, 512]).
// Grid: (kCdim / 64, kLocalHeads, kDraftLen), 256 threads (64 cols x 4 d-groups).
__global__ void __launch_bounds__(256)
k_draft_absorb(const BF* __restrict__ q, const BF* __restrict__ kvb, float* __restrict__ latent_q) {
  glm53_pdl::wait();
  const int r = blockIdx.z;
  const int hl = blockIdx.y;
  const int c = blockIdx.x * 64 + (threadIdx.x & 63);
  const int g = threadIdx.x >> 6;
  const BF* qh = q + (r * kLocalHeads + hl) * (kDim + kRope);
  const BF* wb = kvb + static_cast<size_t>(hl) * 2 * kDim * kCdim;
  float acc = 0.f;
  const int d0 = g * 32;
#pragma unroll 8
  for (int d = d0; d < d0 + 32; ++d)
    acc = fmaf(__bfloat162float(qh[d]), __bfloat162float(wb[d * kCdim + c]), acc);
  __shared__ float part[4][64];
  part[g][threadIdx.x & 63] = acc;
  __syncthreads();
  if (g == 0) {
    int i = threadIdx.x;
    latent_q[(r * kLocalHeads + hl) * kCdim + c] =
        (part[0][i] + part[1][i]) + (part[2][i] + part[3][i]);
  }
}

// Fused online-softmax local MLA attention for DFlash2 (24 owned heads x 5 draft rows).
// 1 CTA per (row, head) = 120 CTAs, 256 threads -> loads entire 512+64 query into registers/SMEM
// and streams through ring (<= 1024 tokens) + 5 block tokens in ONE fused pass!
__global__ void __launch_bounds__(256)
k_draft_mla_fused(const BF* __restrict__ q, const float* __restrict__ latent_q,
                  const BF* __restrict__ ring, const BF* __restrict__ block_kv,
                  const int* __restrict__ d_pos, float* __restrict__ out_vals) {
  glm53_pdl::wait();
  const int rh = blockIdx.x;  // 0 .. kDraftLen * kLocalHeads - 1
  const int row_q = rh / kLocalHeads;
  const int tid = threadIdx.x;
  const int pos = *d_pos;
  const int hist = min(pos, kDraftWindow);
  const int total_n = hist + row_q + 1;  // Causal within the 5-token draft block!
  const int skip_old = max(0, total_n - kDraftWindow);
  const int eff_start = skip_old;

  // Stage q_lat[512] and q_pe[64] into SMEM once (2.3 KB!).
  __shared__ float s_ql[kCdim];
  __shared__ float s_qp[kRope];
  const float* ql_src = latent_q + static_cast<size_t>(rh) * kCdim;
  const BF* q_src = q + static_cast<size_t>(rh) * (kDim + kRope) + kDim;
  for (int i = tid; i < kCdim; i += 256) s_ql[i] = ql_src[i];
  if (tid < kRope) s_qp[tid] = __bfloat162float(q_src[tid]);
  __syncthreads();

  constexpr float m_yarn = 1.f + 0.1f * 3.4657359027997265f;  // 1 + 0.1 * ln(32)
  const float scale = (m_yarn * m_yarn) * rsqrtf(float(kDim + kRope));

  // Pass 1: compute scores for all j in [eff_start .. total_n - 1] (8 warps, 1 key per warp!).
  __shared__ float s_scores[kDraftWindow + kDraftLen];
  const int warp = tid >> 5, lane = tid & 31;
  for (int j = eff_start + warp; j < total_n; j += 8) {
    int offset = j - hist;  // < 0 -> ring, >= 0 -> block_kv
    const BF* kv = (offset < 0)
                       ? (ring + static_cast<size_t>((pos + offset) & (kDraftWindow - 1)) * kKvWidth)
                       : (block_kv + static_cast<size_t>(offset) * kKvWidth);
    float dot = 0.f;
    // 512 / 32 = 16 elements per lane (2 uint4 loads!).
    uint4 k0 = *reinterpret_cast<const uint4*>(kv + lane * 16);
    uint4 k1 = *reinterpret_cast<const uint4*>(kv + lane * 16 + 8);
    const BF* b0 = reinterpret_cast<const BF*>(&k0);
    const BF* b1 = reinterpret_cast<const BF*>(&k1);
#pragma unroll
    for (int u = 0; u < 8; ++u)
      dot = fmaf(__bfloat162float(b0[u]), s_ql[lane * 16 + u], dot);
#pragma unroll
    for (int u = 0; u < 8; ++u)
      dot = fmaf(__bfloat162float(b1[u]), s_ql[lane * 16 + 8 + u], dot);
    // 64 / 32 = 2 elements per lane for k_pe.
    dot = fmaf(__bfloat162float(kv[kCdim + lane]), s_qp[lane], dot);
    dot = fmaf(__bfloat162float(kv[kCdim + lane + 32]), s_qp[lane + 32], dot);
    dot = warp_sum(dot);
    if (lane == 0) s_scores[j] = dot * scale;
  }
  __syncthreads();

  // Pass 2: Softmax over [eff_start .. total_n - 1].
  float mx = -INFINITY;
  for (int j = eff_start + tid; j < total_n; j += 256)
    mx = fmaxf(mx, s_scores[j]);
  // Block max
  __shared__ float sm_red[8];
#pragma unroll
  for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
  if (lane == 0) sm_red[warp] = mx;
  __syncthreads();
  float gmx = (tid < 8) ? sm_red[tid] : -INFINITY;
#pragma unroll
  for (int d = 4; d; d >>= 1) gmx = fmaxf(gmx, __shfl_xor_sync(0xffffffffu, gmx, d));
  if (tid == 0) sm_red[0] = gmx;
  __syncthreads();
  gmx = sm_red[0];

  float lsum = 0.f;
  for (int j = eff_start + tid; j < total_n; j += 256) {
    float p = expf(s_scores[j] - gmx);
    s_scores[j] = p;
    lsum += p;
  }
  float inv_l = 1.f / block_sum_256(lsum);
  for (int j = eff_start + tid; j < total_n; j += 256)
    s_scores[j] *= inv_l;
  __syncthreads();

  // Pass 3: Weighted sum over 512 latent dims (256 threads x 2 cols each!).
  float acc0 = 0.f, acc1 = 0.f;
  for (int j = eff_start; j < total_n; ++j) {
    float p = s_scores[j];
    int offset = j - hist;
    const BF* kv = (offset < 0)
                       ? (ring + static_cast<size_t>((pos + offset) & (kDraftWindow - 1)) * kKvWidth)
                       : (block_kv + static_cast<size_t>(offset) * kKvWidth);
    acc0 = fmaf(p, __bfloat162float(kv[tid]), acc0);
    acc1 = fmaf(p, __bfloat162float(kv[tid + 256]), acc1);
  }
  float* dst = out_vals + static_cast<size_t>(rh) * kCdim;
  dst[tid] = acc0;
  dst[tid + 256] = acc1;
}

// Wave-6F Shared-Ring 5-Row Local MLA Attention for DFlash2 (reads ring ONCE across all 5 draft rows -> 5x less L2!).
// Grid: (kLocalHeads) = 24 CTAs, 256 threads -> bit-identical math to k_draft_mla_fused, ~4x faster (-0.53 ms/rd!).
__global__ void __launch_bounds__(256)
k_draft_mla_fused_5r(const BF* __restrict__ q, const float* __restrict__ latent_q,
                     const BF* __restrict__ ring, const BF* __restrict__ block_kv,
                     const int* __restrict__ d_pos, float* __restrict__ out_vals) {
  glm53_pdl::wait();
  const int hl = blockIdx.x;  // 0 .. kLocalHeads - 1
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int pos = *d_pos;
  const int hist = min(pos, kDraftWindow);
  const int min_eff = max(0, hist + 1 - kDraftWindow);
  const int max_total = hist + kDraftLen;

  // Stage q_lat[5][512] and q_pe[5][64] into SMEM once (11.5 KB).
  __shared__ float s_ql[kDraftLen][kCdim];
  __shared__ float s_qp[kDraftLen][kRope];
  __shared__ float s_scores[kDraftLen][kDraftWindow + kDraftLen];
  __shared__ float sm_red[8];

#pragma unroll
  for (int r = 0; r < kDraftLen; ++r) {
    const int rh = r * kLocalHeads + hl;
    const float* ql_src = latent_q + static_cast<size_t>(rh) * kCdim;
    const BF* q_src = q + static_cast<size_t>(rh) * (kDim + kRope) + kDim;
    s_ql[r][tid] = ql_src[tid];
    s_ql[r][tid + 256] = ql_src[tid + 256];
    if (tid < kRope) s_qp[r][tid] = __bfloat162float(q_src[tid]);
  }
  __syncthreads();

  constexpr float m_yarn = 1.f + 0.1f * 3.4657359027997265f;
  const float scale = (m_yarn * m_yarn) * rsqrtf(float(kDim + kRope));

  // Pass 1: Load each KV key ONCE across all 5 draft rows!
  for (int j = min_eff + warp; j < max_total; j += 8) {
    const int offset = j - hist;
    const BF* kv = (offset < 0)
                       ? (ring + static_cast<size_t>((pos + offset) & (kDraftWindow - 1)) * kKvWidth)
                       : (block_kv + static_cast<size_t>(offset) * kKvWidth);
    const uint4 k0 = *reinterpret_cast<const uint4*>(kv + lane * 16);
    const uint4 k1 = *reinterpret_cast<const uint4*>(kv + lane * 16 + 8);
    const BF* b0 = reinterpret_cast<const BF*>(&k0);
    const BF* b1 = reinterpret_cast<const BF*>(&k1);
    float kf0[8], kf1[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      kf0[u] = __bfloat162float(b0[u]);
      kf1[u] = __bfloat162float(b1[u]);
    }
    const float kp0 = __bfloat162float(kv[kCdim + lane]);
    const float kp1 = __bfloat162float(kv[kCdim + lane + 32]);
#pragma unroll
    for (int r = 0; r < kDraftLen; ++r) {
      float dot = 0.f;
#pragma unroll
      for (int u = 0; u < 8; ++u) dot = fmaf(kf0[u], s_ql[r][lane * 16 + u], dot);
#pragma unroll
      for (int u = 0; u < 8; ++u) dot = fmaf(kf1[u], s_ql[r][lane * 16 + 8 + u], dot);
      dot = fmaf(kp0, s_qp[r][lane], dot);
      dot = fmaf(kp1, s_qp[r][lane + 32], dot);
      dot = warp_sum(dot);
      if (lane == 0) s_scores[r][j] = dot * scale;
    }
  }
  __syncthreads();

  // Pass 2: Exact per-row causal softmax over [eff_start(r) .. total_n(r) - 1], zeroing out-of-window slots!
#pragma unroll
  for (int r = 0; r < kDraftLen; ++r) {
    const int total_n = hist + r + 1;
    const int eff_start = max(0, total_n - kDraftWindow);
    float mx = -INFINITY;
    for (int j = eff_start + tid; j < total_n; j += 256)
      mx = fmaxf(mx, s_scores[r][j]);
#pragma unroll
    for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
    if (lane == 0) sm_red[warp] = mx;
    __syncthreads();
    float gmx = (tid < 8) ? sm_red[tid] : -INFINITY;
#pragma unroll
    for (int d = 4; d; d >>= 1) gmx = fmaxf(gmx, __shfl_xor_sync(0xffffffffu, gmx, d));
    if (tid == 0) sm_red[0] = gmx;
    __syncthreads();
    gmx = sm_red[0];

    float lsum = 0.f;
    for (int j = eff_start + tid; j < total_n; j += 256) {
      float p = expf(s_scores[r][j] - gmx);
      s_scores[r][j] = p;
      lsum += p;
    }
    const float inv_l = 1.f / block_sum_256(lsum);
    for (int j = eff_start + tid; j < total_n; j += 256)
      s_scores[r][j] *= inv_l;
    if (tid < kDraftLen) {
      if (min_eff + tid < eff_start) s_scores[r][min_eff + tid] = 0.f;
      if (total_n + tid < max_total) s_scores[r][total_n + tid] = 0.f;
    }
  }
  __syncthreads();

  // Pass 3: Weighted sum over 512 latent dims, loading each KV value ONCE across all 5 draft rows!
  float acc0[kDraftLen] = {}, acc1[kDraftLen] = {};
  for (int j = min_eff; j < max_total; ++j) {
    const int offset = j - hist;
    const BF* kv = (offset < 0)
                       ? (ring + static_cast<size_t>((pos + offset) & (kDraftWindow - 1)) * kKvWidth)
                       : (block_kv + static_cast<size_t>(offset) * kKvWidth);
    const float v0 = __bfloat162float(kv[tid]);
    const float v1 = __bfloat162float(kv[tid + 256]);
#pragma unroll
    for (int r = 0; r < kDraftLen; ++r) {
      const float p = s_scores[r][j];
      acc0[r] = fmaf(p, v0, acc0[r]);
      acc1[r] = fmaf(p, v1, acc1[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < kDraftLen; ++r) {
    float* dst = out_vals + static_cast<size_t>(r * kLocalHeads + hl) * kCdim;
    dst[tid] = acc0[r];
    dst[tid + 256] = acc1[r];
  }
}

// Wave-5 Shared-Weight 5-Row Local Value Expand for DFlash2 (reads BF16 kvb ONCE across all 5 draft rows -> 5x less HBM!).
// Grid: (kLocalWide / 8), 256 threads (8 warps, 1 warp/dim).
__global__ void __launch_bounds__(256)
k_draft_expand_5r(const float* __restrict__ vals, const BF* __restrict__ kvb, BF* __restrict__ out) {
  glm53_pdl::wait();
  const int i = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int hl = i / kDim;
  const int d = i % kDim;
  const int wrow = hl * 2 * kDim + kDim + d;
  const BF* wr = kvb + static_cast<size_t>(wrow) * kCdim;
  uint4 w0 = *reinterpret_cast<const uint4*>(wr + lane * 16);
  uint4 w1 = *reinterpret_cast<const uint4*>(wr + lane * 16 + 8);
  const BF* b0 = reinterpret_cast<const BF*>(&w0);
  const BF* b1 = reinterpret_cast<const BF*>(&w1);
  float wf0[8], wf1[8];
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    wf0[u] = __bfloat162float(b0[u]);
    wf1[u] = __bfloat162float(b1[u]);
  }
#pragma unroll
  for (int r = 0; r < kDraftLen; ++r) {
    const float* v = vals + static_cast<size_t>(r * kLocalHeads + hl) * kCdim + lane * 16;
    float dot = 0.f;
#pragma unroll
    for (int u = 0; u < 8; ++u) dot = fmaf(v[u], wf0[u], dot);
#pragma unroll
    for (int u = 0; u < 8; ++u) dot = fmaf(v[8 + u], wf1[u], dot);
    dot = warp_sum(dot);
    if (lane == 0) out[static_cast<size_t>(r) * kLocalWide + i] = __float2bfloat16_rn(dot);
  }
}

// Local 24-head value expand (BF16 kv_b_V) -> BF16 [kDraftLen][kLocalWide].
// Grid: (kLocalWide / 8, kDraftLen), 256 threads (8 warps, 1 warp/dim).
__global__ void __launch_bounds__(256)
k_draft_expand_bf16(const float* __restrict__ vals, const BF* __restrict__ kvb, BF* __restrict__ out) {
  glm53_pdl::wait();
  const int r = blockIdx.y;
  const int i = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int hl = i / kDim;
  const int d = i % kDim;
  const int wrow = hl * 2 * kDim + kDim + d;
  const float* v = vals + static_cast<size_t>(r * kLocalHeads + hl) * kCdim;
  const BF* wr = kvb + static_cast<size_t>(wrow) * kCdim;
  float dot = 0.f;
  // 512 / 32 = 16 elements/lane (2 uint4 loads!).
  uint4 w0 = *reinterpret_cast<const uint4*>(wr + lane * 16);
  uint4 w1 = *reinterpret_cast<const uint4*>(wr + lane * 16 + 8);
  const BF* b0 = reinterpret_cast<const BF*>(&w0);
  const BF* b1 = reinterpret_cast<const BF*>(&w1);
#pragma unroll
  for (int u = 0; u < 8; ++u) dot = fmaf(v[lane * 16 + u], __bfloat162float(b0[u]), dot);
#pragma unroll
  for (int u = 0; u < 8; ++u) dot = fmaf(v[lane * 16 + 8 + u], __bfloat162float(b1[u]), dot);
  dot = warp_sum(dot);
  if (lane == 0)
    out[static_cast<size_t>(r) * kLocalWide + i] = __float2bfloat16_rn(dot);
}

// Fill rows 1..4 of draft input x with precomputed mask_embed (row 0 already reduced directly into x!).
__global__ void __launch_bounds__(256)
k_draft_fill_mask(const BF* __restrict__ mask_embed, BF* __restrict__ x) {
  glm53_pdl::wait();
  const int r = blockIdx.y + 1;
  const int idx = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (idx >= kHidden || r >= kDraftLen) return;
  *reinterpret_cast<uint2*>(x + static_cast<size_t>(r) * kHidden + idx) =
      *reinterpret_cast<const uint2*>(mask_embed + idx);
}

// Wave-6E W4A16 (NVFP4) -> BF16 dequantizer for bulk 1024-row DFlash2 tap append (6.4x faster than 64x W4 GEMV!).
__global__ void __launch_bounds__(256)
k_w4_dequant_bf16(const uint8_t* __restrict__ q, const uint8_t* __restrict__ sb,
                  const float* __restrict__ g, BF* __restrict__ out, int m, int k) {
  const int blk_per_row = k / 16;
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  const size_t tot = static_cast<size_t>(m) * blk_per_row;
  if (idx >= tot) return;
  const int row = static_cast<int>(idx / blk_per_row);
  const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(sb[idx]), __NV_E4M3);
  const float scale = __half2float(*reinterpret_cast<const __half*>(&hr)) * g[row];
  const uint2 raw = *reinterpret_cast<const uint2*>(q + idx * 8);
  const uint32_t words[2] = {raw.x, raw.y};
  uint4 out0, out1;
  __nv_bfloat162* ob0 = reinterpret_cast<__nv_bfloat162*>(&out0);
  __nv_bfloat162* ob1 = reinterpret_cast<__nv_bfloat162*>(&out1);
  auto dec4 = [&](unsigned short v, __nv_bfloat162* dst) {
    unsigned lo, hi;
    asm("{ .reg .b8 t, u; mov.b16 {t, u}, %2; cvt.rn.f16x2.e2m1x2 %0, t; cvt.rn.f16x2.e2m1x2 %1, u; }"
        : "=r"(lo), "=r"(hi) : "h"(v));
    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&lo));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hi));
    dst[0] = __floats2bfloat162_rn(f0.x * scale, f0.y * scale);
    dst[1] = __floats2bfloat162_rn(f1.x * scale, f1.y * scale);
  };
  dec4(static_cast<unsigned short>(words[0] & 0xffffu), &ob0[0]);
  dec4(static_cast<unsigned short>(words[0] >> 16),     &ob0[2]);
  dec4(static_cast<unsigned short>(words[1] & 0xffffu), &ob1[0]);
  dec4(static_cast<unsigned short>(words[1] >> 16),     &ob1[2]);
  BF* dp = out + idx * 16;
  *reinterpret_cast<uint4*>(dp) = out0;
  *reinterpret_cast<uint4*>(dp + 8) = out1;
}

// ---------------------------------------------------------------------------
// W4A16 (NVFP4) Linear Wrapper for DFlash2 (0.25x memory, 4x faster reads!)
// ---------------------------------------------------------------------------
struct W4Linear {
  void* q = nullptr;   // [m, k/2] uint8
  void* sb = nullptr;  // [m, k/16] E4M3
  float* g = nullptr;  // [m] FP32
  int m = 0, k = 0;

  void build_from_bf16(const BF* w_bf16, int rows, int cols, cudaStream_t stream) {
    m = rows; k = cols;
    ck(cudaMalloc(&q, static_cast<size_t>(m) * (k / 2)), "w4 q");
    ck(cudaMalloc(&sb, static_cast<size_t>(m) * (k / 16)), "w4 sb");
    ck(cudaMalloc(&g, static_cast<size_t>(m) * sizeof(float)), "w4 g");
    ck(mirage_glm53_w4a16_quantize(w_bf16, 1, nullptr, m, k, q, sb, g, stream), "w4 quantize");
  }
  void free_all() {
    cudaFree(q); cudaFree(sb); cudaFree(g);
    q = nullptr; sb = nullptr; g = nullptr;
  }
  void gemv(const BF* x, long long ldx, int rows, void* y, long long ldy, bool out_f32,
            cudaStream_t stream) const {
    ck(mirage_glm53_w4a16_gemv(x, ldx, rows, k, q, sb, g, m, y, ldy, out_f32 ? 1 : 0, stream),
       "w4 gemv");
  }
  void gemm_bulk(const PrefillBlas& blas, PrefillWorkspace ar, const BF* x, int ldx,
                 int rows, BF* y, int ldy, cudaStream_t stream) const {
    BF* wb = ar.take<BF>(static_cast<size_t>(m) * k);
    const size_t tot = static_cast<size_t>(m) * (k / 16);
    k_w4_dequant_bf16<<<(tot + 255) / 256, 256, 0, stream>>>(
        static_cast<const uint8_t*>(q), static_cast<const uint8_t*>(sb), g, wb, m, k);
    float alpha = 1.f, beta = 0.f;
    ck_blas(cublasGemmEx(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, m, rows, k, &alpha,
                         wb, CUDA_R_16BF, k, x, CUDA_R_16BF, ldx, &beta,
                         y, CUDA_R_16BF, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
            "w4 gemm_bulk");
  }
};

struct DraftLayerV2 {
  W4Linear att_kp, mlp_kp;
  W4Linear qa, qb, kva, o, gate, up, down;
  const BF *att_base = nullptr, *mlp_base = nullptr;
  const BF *kvb = nullptr;  // Kept BF16 [6144, 512] = 6.3 MB/layer
  const BF *in_ln = nullptr, *post_ln = nullptr, *qn = nullptr, *kvn = nullptr;

  void free_w4() {
    att_kp.free_all(); mlp_kp.free_all();
    qa.free_all(); qb.free_all(); kva.free_all(); o.free_all();
    gate.free_all(); up.free_all(); down.free_all();
  }
};

struct DFlash2V2 {
  static constexpr size_t kRingElems = kDraftLayers * kDraftWindow * kKvWidth;  // 5 * 1024 * 576
  int rank = 0;
  W4Linear fc;
  W4Linear lm_head_w4;  // Optional W4A16 copy of sharded target lm_head (155 MB/rank!)
  const BF *sel_proj = nullptr, *hn = nullptr, *norm = nullptr, *pred = nullptr, *succ = nullptr;
  std::vector<DraftLayerV2> layers;
  std::vector<void*> raw_allocs;  // small BF16 buffers kept resident

  // Device buffers
  BF* ring = nullptr;           // [5][1024][576] BF16 (5.625 MiB)
  BF* saved = nullptr;          // [max_snaps][5][1024][576] BF16
  BF* mask_embed = nullptr;     // [7168] BF16 precomputed embed(mask_id)
  BF* x = nullptr;              // [5][7168] BF16
  BF* a = nullptr;              // [5][7168] BF16
  BF* b = nullptr;              // [5][7168] BF16
  BF* c = nullptr;              // [5][7168] BF16
  BF* q = nullptr;              // [5][24*192] BF16
  BF* kv_tmp = nullptr;         // [16][576] BF16 (used for block & append up to 16 rows)
  BF* o_local = nullptr;        // [5][3072] BF16
  BF* mlp_g = nullptr;          // [5][3584] BF16
  BF* mlp_u = nullptr;          // [5][3584] BF16
  BF* send_buf = nullptr;       // [5][7168] BF16
  BF* recv_buf = nullptr;       // [4][5][7168] BF16
  float* delta = nullptr;       // [5][1792] FP32
  float* lat_q = nullptr;       // [5][24][512] FP32
  float* att_vals = nullptr;    // [5][24][512] FP32
  float* projected = nullptr;   // [4][256] FP32
  float* logits = nullptr;      // [4][40960] FP32
  ArgmaxPair* top32_send = nullptr;  // [4][32]
  ArgmaxPair* top32_recv = nullptr;  // [4][4][32]

  // Temporary host-loaded BF16 tensor helper -> GPU copy (or W4 quantize + free temp!)
  void alloc_scratch(int max_snaps) {
    ck(cudaMalloc(&ring, kRingElems * sizeof(BF)), "df ring");
    ck(cudaMemset(ring, 0, kRingElems * sizeof(BF)), "df ring zero");
    if (max_snaps > 0)
      ck(cudaMalloc(&saved, static_cast<size_t>(max_snaps) * kRingElems * sizeof(BF)), "df saved");
    ck(cudaMalloc(&mask_embed, kHidden * sizeof(BF)), "df mask_embed");
    ck(cudaMalloc(&x, kDraftLen * kHidden * sizeof(BF)), "df x");
    ck(cudaMalloc(&a, 16 * kHidden * sizeof(BF)), "df a");
    ck(cudaMalloc(&b, kDraftLen * kHidden * sizeof(BF)), "df b");
    ck(cudaMalloc(&c, kDraftLen * kHidden * sizeof(BF)), "df c");
    ck(cudaMalloc(&q, kDraftLen * kLocalHeads * (kDim + kRope) * sizeof(BF)), "df q");
    ck(cudaMalloc(&kv_tmp, 16 * kKvWidth * sizeof(BF)), "df kv_tmp");
    ck(cudaMalloc(&o_local, kDraftLen * kLocalWide * sizeof(BF)), "df o_local");
    ck(cudaMalloc(&mlp_g, kDraftLen * kDraftLocalFf * sizeof(BF)), "df mlp_g");
    ck(cudaMalloc(&mlp_u, kDraftLen * kDraftLocalFf * sizeof(BF)), "df mlp_u");
    ck(cudaMalloc(&send_buf, 16 * kHidden * sizeof(BF)), "df send");
    ck(cudaMalloc(&recv_buf, kWorld * 16 * kHidden * sizeof(BF)), "df recv");
    ck(cudaMalloc(&delta, kDraftLen * kDraftCoefs * sizeof(float)), "df delta");
    ck(cudaMalloc(&lat_q, kDraftLen * kLocalHeads * kCdim * sizeof(float)), "df lat_q");
    ck(cudaMalloc(&att_vals, kDraftLen * kLocalHeads * kCdim * sizeof(float)), "df att_vals");
    ck(cudaMalloc(&projected, kDraftSteps * kDraftSelRank * sizeof(float)), "df proj");
    ck(cudaMalloc(&logits, kDraftSteps * kLocalVocab * sizeof(float)), "df logits");
    ck(cudaMalloc(&top32_send, kDraftSteps * 32 * sizeof(ArgmaxPair)), "df t32s");
    ck(cudaMalloc(&top32_recv, kWorld * kDraftSteps * 32 * sizeof(ArgmaxPair)), "df t32r");
  }

  BF* ring_layer(int l) const { return ring + static_cast<size_t>(l) * kDraftWindow * kKvWidth; }

  void checkpoint(int slot, bool save, cudaStream_t s) const {
    BF* dst = saved + static_cast<size_t>(slot) * kRingElems;
    ck(cudaMemcpyAsync(save ? dst : ring, save ? ring : dst, kRingElems * sizeof(BF),
                       cudaMemcpyDeviceToDevice, s),
       "df ckpt");
  }

  // Append `count` (1..16) target tap rows [count][kTapWidth] BF16 at position `*d_pos` (or pos_lit).
  // When d_limit != nullptr, commits only the first *d_limit rows into ring (CUDA-Graph-safe!).
  void append_rows(const BF* taps, int count, const int* d_pos, int pos_lit,
                   RdmaFabric& ring_comm, cudaStream_t s,
                   const int* d_limit = nullptr) const {
    if (count <= 0) return;
    fc.gemv(taps + static_cast<size_t>(rank) * kLocalTapWidth, kTapWidth, count, send_buf, kHidden, false, s);
    if (!ring_comm.allreduce_bf16(send_buf, a, static_cast<size_t>(count) * kHidden * sizeof(BF), s))
      throw std::runtime_error("DFlash2 fc allreduce failed: " + ring_comm.failure());
    glm53_pdl::launch(k_rmsnorm_bf16, dim3(count), 256, 0, s, a, kHidden, hn, a, kHidden, kHidden,
                      static_cast<__half*>(nullptr));
    for (int l = 0; l < kDraftLayers; ++l) {
      layers[l].kva.gemv(a, kHidden, count, kv_tmp, kKvWidth, false, s);
      glm53_pdl::launch(k_rmsnorm_bf16, dim3(count), 256, 0, s, kv_tmp, kKvWidth, layers[l].kvn,
                        kv_tmp, kKvWidth, kCdim, static_cast<__half*>(nullptr));
      glm53_pdl::launch(k_draft_rope_bf16, dim3(count, 1), 32, 0, s, kv_tmp, d_pos, pos_lit,
                        kKvWidth, count);
      glm53_pdl::launch(k_draft_ring_write, dim3(count), 256, 0, s, kv_tmp, ring_layer(l), d_pos,
                        pos_lit, count, d_limit);
    }
  }

  // Wave-6E Bulk BF16 Tensor-Core Tap Append for Prefill (`count` up to 1024 rows in 1x fc + 1x AR + 5x kva!).
  // Replaces 64x W4A16 GEMV + 64x RDMA + 320x kva GEMV (~50-70 ms) with ~5 ms!
  void append_rows_bulk(PrefillWorkspace ar, const PrefillBlas& blas, const BF* taps,
                        int count, int pos_lit, RdmaFabric& bulk_ring, cudaStream_t s) const {
    if (count <= 0) return;
    BF* h_buf = ar.take<BF>(static_cast<size_t>(count) * kHidden);
    BF* kv_buf = ar.take<BF>(static_cast<size_t>(count) * kKvWidth);
    fc.gemm_bulk(blas, ar, taps + static_cast<size_t>(rank) * kLocalTapWidth, kTapWidth,
                 count, h_buf, kHidden, s);
    if (!bulk_ring.allreduce_bf16(h_buf, h_buf, static_cast<size_t>(count) * kHidden * sizeof(BF), s))
      throw std::runtime_error("DFlash2 bulk fc allreduce failed: " + bulk_ring.failure());
    k_rmsnorm_bf16<<<count, 256, 0, s>>>(h_buf, kHidden, hn, h_buf, kHidden, kHidden,
                                         static_cast<__half*>(nullptr));
    for (int l = 0; l < kDraftLayers; ++l) {
      layers[l].kva.gemm_bulk(blas, ar, h_buf, kHidden, count, kv_buf, kKvWidth, s);
      k_rmsnorm_bf16<<<count, 256, 0, s>>>(kv_buf, kKvWidth, layers[l].kvn, kv_buf, kKvWidth, kCdim,
                                           static_cast<__half*>(nullptr));
      k_draft_rope_bf16<<<dim3(count, 1), 32, 0, s>>>(kv_buf, nullptr, pos_lit, kKvWidth, count);
      k_draft_ring_write<<<count, 256, 0, s>>>(kv_buf, ring_layer(l), nullptr, pos_lit, count, nullptr);
    }
  }

  // Propose 4 draft tokens anchored on `*d_anchor` at position `*d_pos`.
  // Writes [anchor, d1, d2, d3, d4] to `out_tokens` on ALL 4 RANKS (100% CUDA-Graph-capturable!).
  // When `samp_params != nullptr`, samples d_i ~ Top-32 reranked softmax q_i and writes (out_q_ids, out_q_probs).
  void propose_graph(const BF* embed_shard, const int* d_anchor, const int* d_pos,
                     int* out_tokens, RdmaFabric& ring_comm,
                     cudaStream_t s,
                     const SampleParams* samp_params = nullptr,
                     int* out_q_ids = nullptr,
                     float* out_q_probs = nullptr) const {
    // Row 0: vocab-sharded embed(anchor) -> fused BF16 AllReduce straight into x[0]; rows 1..4 = mask_embed!
    glm53_pdl::launch(k_vocab_embed, dim3((kHidden + 1023) / 1024, 1), 256, 0, s,
                      embed_shard, d_anchor, send_buf, 1, rank);
    if (!ring_comm.allreduce_bf16_begin(send_buf, kHidden * sizeof(BF), s))
      throw std::runtime_error("DFlash2 embed allreduce_begin failed: " + ring_comm.failure());
    glm53_pdl::launch(k_draft_fill_mask, dim3((kHidden + 1023) / 1024, kDraftLen - 1), 256, 0, s,
                      mask_embed, x);
    if (!ring_comm.allreduce_bf16_end(send_buf, x, kHidden * sizeof(BF), s))
      throw std::runtime_error("DFlash2 embed allreduce_end failed: " + ring_comm.failure());

    for (int l = 0; l < kDraftLayers; ++l) {
      const auto& ly = layers[l];
      // Attention conv pre
      glm53_pdl::launch(k_rmsnorm_bf16, dim3(kDraftLen), 256, 0, s, x, kHidden, ly.in_ln, a, kHidden, kHidden,
                        static_cast<__half*>(nullptr));
      ly.att_kp.gemv(a, kHidden, kDraftLen, delta, kDraftCoefs, true, s);
      glm53_pdl::launch(k_draft_conv_bf16, dim3((kDraftLen * kHidden + 255) / 256), 256, 0, s,
                        a, delta, ly.att_base, b, 0);
      // Block KV
      ly.kva.gemv(b, kHidden, kDraftLen, kv_tmp, kKvWidth, false, s);
      glm53_pdl::launch(k_rmsnorm_bf16, dim3(kDraftLen), 256, 0, s, kv_tmp, kKvWidth, ly.kvn,
                        kv_tmp, kKvWidth, kCdim, static_cast<__half*>(nullptr));
      glm53_pdl::launch(k_draft_rope_bf16, dim3(kDraftLen, 1), 32, 0, s, kv_tmp, d_pos, 0,
                        kKvWidth, kDraftLen);
      // Q
      ly.qa.gemv(b, kHidden, kDraftLen, c, kQrank, false, s);
      glm53_pdl::launch(k_rmsnorm_bf16, dim3(kDraftLen), 256, 0, s, c, kQrank, ly.qn, c, kQrank, kQrank,
                        static_cast<__half*>(nullptr));
      ly.qb.gemv(c, kQrank, kDraftLen, q, kLocalHeads * (kDim + kRope), false, s);
      glm53_pdl::launch(k_draft_rope_bf16, dim3(kDraftLen, kLocalHeads), 32, 0, s,
                        q, d_pos, 0, kDim + kRope, kDraftLen);
      // Local 24-head MLA (Wave-5/6F shared-weight/ring 5-row absorb + mla + expand -> 5x less kvb & ring L2!)
      glm53_pdl::launch(k_draft_absorb_5r, dim3(kCdim / 64, kLocalHeads), 256, 0, s,
                        q, ly.kvb, lat_q);
      glm53_pdl::launch(k_draft_mla_fused_5r, dim3(kLocalHeads), 256, 0, s,
                        q, lat_q, ring_layer(l), kv_tmp, d_pos, att_vals);
      glm53_pdl::launch(k_draft_expand_5r, dim3(kLocalWide / 8), 256, 0, s,
                        att_vals, ly.kvb, o_local);
      // Column-sharded O -> 70 KB fused BF16 AllReduce -> conv post + residual into x!
      ly.o.gemv(o_local, kLocalWide, kDraftLen, send_buf, kHidden, false, s);
      if (!ring_comm.allreduce_bf16(send_buf, c, kDraftLen * kHidden * sizeof(BF), s))
        throw std::runtime_error("DFlash2 attn O allreduce failed: " + ring_comm.failure());
      glm53_pdl::launch(k_draft_conv_bf16, dim3((kDraftLen * kHidden + 255) / 256), 256, 0, s,
                        c, delta, ly.att_base, x, 1);

      // MLP conv pre
      glm53_pdl::launch(k_rmsnorm_bf16, dim3(kDraftLen), 256, 0, s, x, kHidden, ly.post_ln, a, kHidden, kHidden,
                        static_cast<__half*>(nullptr));
      ly.mlp_kp.gemv(a, kHidden, kDraftLen, delta, kDraftCoefs, true, s);
      glm53_pdl::launch(k_draft_conv_bf16, dim3((kDraftLen * kHidden + 255) / 256), 256, 0, s,
                        a, delta, ly.mlp_base, b, 0);
      // Row-sharded gate & up -> silu -> column-sharded down -> 70 KB fused BF16 AllReduce -> conv post!
      ly.gate.gemv(b, kHidden, kDraftLen, mlp_g, kDraftLocalFf, false, s);
      ly.up.gemv(b, kHidden, kDraftLen, mlp_u, kDraftLocalFf, false, s);
      glm53_pdl::launch(k_draft_silu_bf16, dim3((kDraftLen * kDraftLocalFf + 1023) / 1024), 256, 0, s,
                        mlp_g, mlp_u, kDraftLen * kDraftLocalFf);
      ly.down.gemv(mlp_g, kDraftLocalFf, kDraftLen, send_buf, kHidden, false, s);
      if (!ring_comm.allreduce_bf16(send_buf, b, kDraftLen * kHidden * sizeof(BF), s))
        throw std::runtime_error("DFlash2 mlp down allreduce failed: " + ring_comm.failure());
      glm53_pdl::launch(k_draft_conv_bf16, dim3((kDraftLen * kHidden + 255) / 256), 256, 0, s,
                        b, delta, ly.mlp_base, x, 1);
    }

    // Final norm -> W4A16 sharded lm_head -> GPU Top-32 -> overlap 1 KB AllGather with sel_proj -> GPU select!
    glm53_pdl::launch(k_rmsnorm_bf16, dim3(kDraftLen), 256, 0, s, x, kHidden, norm, x, kHidden, kHidden,
                      static_cast<__half*>(nullptr));
    lm_head_w4.gemv(x + kHidden, kHidden, kDraftSteps, logits, kLocalVocab, true, s);
    glm53_pdl::launch(k_local_top32, dim3(kDraftSteps), 256, 0, s, logits, kDraftSteps, rank, top32_send);
    if (!ring_comm.gather_begin(top32_send, top32_recv, kDraftSteps * 32 * sizeof(ArgmaxPair), s))
      throw std::runtime_error("DFlash2 top32 gather_begin failed: " + ring_comm.failure());
    bf16_gemv(x + kHidden, kHidden, kDraftSteps, kHidden, sel_proj, kDraftSelRank,
              projected, kDraftSelRank, true, false, s);
    if (!ring_comm.gather_end(top32_send, top32_recv, kDraftSteps * 32 * sizeof(ArgmaxPair), s))
      throw std::runtime_error("DFlash2 top32 gather_end failed: " + ring_comm.failure());
    glm53_pdl::launch(k_global_draft_select, dim3(1), 1024, 0, s,
                      top32_recv, kDraftSteps, projected, pred, succ, d_anchor, out_tokens,
                      samp_params, d_pos, out_q_ids, out_q_probs);
  }
};

}  // namespace mirage::k31::v2
