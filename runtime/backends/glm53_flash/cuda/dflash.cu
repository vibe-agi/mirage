// DFlash2 draft model (GLM-5.3-Flash-DFlash2) kernels for the native engine's speculative decoding. Semantics follow
// SGLang's DFLASH worker as served (the DFlash2 spec recorded in docs/plans/glm-red-snow-native.md); drafting
// numerics only move the acceptance rate (the verify argmax alone decides the output).
//
//   aux_capture      X[r][slot * H + d] = bf16((((s0 + s1) + s2) + s3) * 0.25): the mean of the 4 mHC streams after
//                    target layers 5 / 14 / 24 / 33 / 42 (slots 0..4)
//   rmsnorm1         y = bf16(x * rsqrt(mean(x^2) + eps) * w) (one rounding; sgl_kernel rmsnorm)
//   add_rmsnorm1     res = bf16(h + res) (stored), y = bf16(sum * rsqrt(mean(sum^2) + eps) * w) with the FP32 sum
//   ctx_kv_write     per context row (position pos0 + r) and layer l, this rank's 2 kv heads: K = bf16(RoPE(k * inv *
//                    w_knorm)) (FP32 into RoPE), V = raw -> the K / V rings (slot = position & (ring - 1))
//   gconv            two-tap dynamic grouped convolution (16-channel groups): out[r][c] = bf16(c0 z[r][c] +
//                    c1 z[r - 1][c]) (row 0 of the block: c0 z only), c_t = base[side][t][c] + coeff[r][side 512 +
//                    t 256 + c / 16]
//   qk_norm_rope     block rows: q / k head RMSNorm (rounded to BF16 before RoPE), neox RoPE (FP32 cos / sin), K / V
//                    into the rings at positions pos0 + j
//   draft_attn       non-causal attention of the block rows over ring positions [max(0, pos0 - window), pos0 + B)
//                    (context + block), GQA 4 q heads per kv head, scale 1 / sqrt(128), FP32 softmax
//   silu_mul         out = bf16(g / (1 + exp(-g)) * u) (FP32, one rounding)
//   cand_topk        per row the 16 largest bf16(logit) of this rank's vocab slice, (value desc, id asc)
//   cand_merge       per row the 16 best of the all-gathered [world][16] (value desc, id asc)
//   selector_walk    greedy chain: v = bf16(A[prev] * hp[s]), S[c] = U[s][c] + bf16(v . Bk[cand[s][c]]), first max
#include "mirage/backends/glm53_flash/dflash.h"
#include "mirage/backends/glm53_flash/pdl.cuh"
#include "dflash_core.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace {

using bf16 = __nv_bfloat16;
constexpr int kHd = 128;

__device__ __forceinline__ float f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ float block_sum(float v, float* red) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffU, v, off);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  __syncthreads();
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float t = 0.0f;
  for (int w = 0; w < static_cast<int>(blockDim.x / 32); ++w) t += red[w];
  return t;
}

// ------------------------------------------------------------------------------------------------ capture / norms
__global__ void aux_capture(const bf16* __restrict__ streams, int h, bf16* __restrict__ x, long long ldx, int slot) {
  glm53_pdl::wait();
  const int d = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  if (d >= h) return;
  const bf16* s = streams + static_cast<long long>(r) * 4 * h;
  float t = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) t += f(s[i * h + d]);
  x[r * ldx + static_cast<long long>(slot) * h + d] = __float2bfloat16_rn(t * 0.25f);
}

// One CTA (256 threads) per row. res != nullptr: sum = h + res (FP32), res <- bf16(sum), normalize the FP32 sum.
__global__ void __launch_bounds__(256) rmsnorm1(const bf16* __restrict__ x, bf16* __restrict__ res,
                                                const bf16* __restrict__ w, int n, float eps, bf16* __restrict__ y) {
  glm53_pdl::wait();
  __shared__ float red[8];
  const long long base = static_cast<long long>(blockIdx.x) * n;
  float v[16];
  float ss = 0.0f;
  int k = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x, ++k) {
    float t = f(x[base + i]);
    if (res) {
      t += f(res[base + i]);
      res[base + i] = __float2bfloat16_rn(t);
    }
    v[k] = t;
    ss = fmaf(t, t, ss);
  }
  const float r = rsqrtf(block_sum(ss, red) / static_cast<float>(n) + eps);
  k = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x, ++k) y[base + i] = __float2bfloat16_rn(v[k] * r * f(w[i]));
}

// ------------------------------------------------------------------------------------------------ RoPE
__device__ __forceinline__ void rope_cs(int pos, int i, float theta_log2, float& c, float& s) {
  // inv_freq[i] = theta^(-2i/128) (FP32), angle = pos * inv_freq (FP32)
  const float inv = exp2f(-theta_log2 * (2.0f * static_cast<float>(i) / 128.0f));
  sincosf(static_cast<float>(pos) * inv, &s, &c);
}

// Grid (rows, layers), 64 threads x 2 heads (warps 0, 1 = kv head 0, 1; lane i handles dims i, i + 32 and their
// rotary partners i + 64, i + 96). kv: [rows][layers][k 256 | v 256] BF16 (the ctx_kv GEMV output).
__global__ void ctx_kv_write(const bf16* __restrict__ kv, const bf16* __restrict__ k_norm, const int* __restrict__ state,
                             int layers, float eps, float theta_log2, int ring, bf16* __restrict__ kring,
                             bf16* __restrict__ vring) {
  glm53_pdl::wait();
  const int r = blockIdx.x, l = blockIdx.y, e = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int pos = state[1] + r;
  const bf16* k = kv + (static_cast<long long>(r) * layers + l) * 512 + e * kHd;
  const bf16* v = k + 256;
  float x[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) x[t] = f(k[lane + 32 * t]);
  float ss = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffU, ss, off);
  const float inv = rsqrtf(ss / 128.0f + eps);
  const bf16* w = k_norm + l * kHd;
  float kn[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) kn[t] = x[t] * inv * f(w[lane + 32 * t]);
  const long long slot = ((static_cast<long long>(l) * ring + (pos & (ring - 1))) * 2 + e) * kHd;
#pragma unroll
  for (int t = 0; t < 2; ++t) {  // dims i = lane + 32 t (< 64) pair with i + 64 = lane + 32 (t + 2)
    const int i = lane + 32 * t;
    float c, s;
    rope_cs(pos, i, theta_log2, c, s);
    kring[slot + i] = __float2bfloat16_rn(kn[t] * c - kn[t + 2] * s);
    kring[slot + i + 64] = __float2bfloat16_rn(kn[t + 2] * c + kn[t] * s);
  }
#pragma unroll
  for (int t = 0; t < 4; ++t) vring[slot + lane + 32 * t] = v[lane + 32 * t];
}

// Block rows: qkv [rows][q heads * 128 | kv heads * 128 (k) | kv heads * 128 (v)]. Grid (rows), warps = q heads +
// kv heads (one head each). Q -> q_out [rows][q heads][128]; K / V -> the rings of layer l at positions pos0 + j.
__global__ void qk_norm_rope(const bf16* __restrict__ qkv, int qh, int kh, const bf16* __restrict__ q_norm,
                             const bf16* __restrict__ k_norm, const int* __restrict__ state, float eps, float theta_log2,
                             int ring, int layer, bf16* __restrict__ q_out, bf16* __restrict__ kring,
                             bf16* __restrict__ vring) {
  glm53_pdl::wait();
  const int r = blockIdx.x, hw = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int pos = state[1] + r;
  const int width = (qh + 2 * kh) * kHd;
  const bool is_q = hw < qh;
  const bf16* src = qkv + static_cast<long long>(r) * width + hw * kHd;
  const bf16* w = is_q ? q_norm : k_norm;
  float x[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) x[t] = f(src[lane + 32 * t]);
  float ss = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffU, ss, off);
  const float inv = 1.0f / sqrtf(ss / 128.0f + eps);
  float y[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) y[t] = bfr(x[t] * inv * f(w[lane + 32 * t]));
  bf16* dst;
  if (is_q) {
    dst = q_out + (static_cast<long long>(r) * qh + hw) * kHd;
  } else {
    const int e = hw - qh;
    const long long slot = ((static_cast<long long>(layer) * ring + (pos & (ring - 1))) * kh + e) * kHd;
    dst = kring + slot;
    const bf16* vs = qkv + static_cast<long long>(r) * width + (qh + kh + e) * kHd;
#pragma unroll
    for (int t = 0; t < 4; ++t) vring[slot + lane + 32 * t] = vs[lane + 32 * t];
  }
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const int i = lane + 32 * t;
    float c, s;
    rope_cs(pos, i, theta_log2, c, s);
    dst[i] = __float2bfloat16_rn(y[t] * c - y[t + 2] * s);
    dst[i + 64] = __float2bfloat16_rn(y[t + 2] * c + y[t] * s);
  }
}

// ------------------------------------------------------------------------------------------------ attention
// Split over key chunks of kChunkK: grid (q heads, chunks), 128 threads. Keys: ring positions [first, last) with
// first = max(0, pos0 - window), last = pos0 + rows. Each CTA: K / V chunk in shared memory, per block row r: the
// chunk's scores, max, exp sum and unnormalized output -> partials [rows][q heads][chunks] (m, l, o[128]).
constexpr int kChunkK = 64;
__global__ void __launch_bounds__(128) draft_attn_part(const bf16* __restrict__ q, int rows, int qh, int kh,
                                                       const int* __restrict__ state, int window, int ring, int layer,
                                                       const bf16* __restrict__ kring, const bf16* __restrict__ vring,
                                                       int max_chunks, float* __restrict__ pm, float* __restrict__ pl,
                                                       float* __restrict__ po) {
  glm53_pdl::wait();
  __shared__ bf16 ks[kChunkK][kHd + 8];
  __shared__ bf16 vs[kChunkK][kHd + 8];
  __shared__ float qf[kHd];
  __shared__ float p[kChunkK];
  __shared__ float red[4];
  const int h = blockIdx.x, chunk = blockIdx.y, e = h / (qh / kh);
  const int pos0 = state[1];
  const int first = pos0 > window ? pos0 - window : 0, last = pos0 + rows;
  const int k0 = first + chunk * kChunkK;
  const int nk = min(kChunkK, last - k0);
  for (int r = 0; r < rows; ++r) {  // empty chunks still write m = -inf, l = 0
    if (nk <= 0) {
      if (threadIdx.x == 0) { pm[(r * qh + h) * max_chunks + chunk] = -INFINITY; pl[(r * qh + h) * max_chunks + chunk] = 0.0f; }
      po[((static_cast<long long>(r) * qh + h) * max_chunks + chunk) * kHd + threadIdx.x] = 0.0f;
    }
  }
  if (nk <= 0) return;
  for (int i = threadIdx.x; i < nk * (kHd / 8); i += blockDim.x) {
    const int t = i / (kHd / 8), c8 = i % (kHd / 8);
    const long long slot = ((static_cast<long long>(layer) * ring + ((k0 + t) & (ring - 1))) * kh + e) * kHd;
    *reinterpret_cast<uint4*>(&ks[t][8 * c8]) = *reinterpret_cast<const uint4*>(kring + slot + 8 * c8);
    *reinterpret_cast<uint4*>(&vs[t][8 * c8]) = *reinterpret_cast<const uint4*>(vring + slot + 8 * c8);
  }
  constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)
  for (int r = 0; r < rows; ++r) {
    __syncthreads();
    qf[threadIdx.x] = f(q[(static_cast<long long>(r) * qh + h) * kHd + threadIdx.x]);
    __syncthreads();
    float s = -INFINITY;
    if (threadIdx.x < nk) {
      float acc = 0.0f;
#pragma unroll 8
      for (int d = 0; d < kHd; ++d) acc = fmaf(qf[d], f(ks[threadIdx.x][d]), acc);
      s = acc * kScale;
    }
    float m = s;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffU, m, off));
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = m;
    __syncthreads();
    m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    const float ev = threadIdx.x < nk ? expf(s - m) : 0.0f;
    if (threadIdx.x < kChunkK) p[threadIdx.x] = ev;
    float l = ev;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) l += __shfl_xor_sync(0xffffffffU, l, off);
    __syncthreads();
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = l;
    __syncthreads();
    l = ((red[0] + red[1]) + red[2]) + red[3];
    float o = 0.0f;
    for (int t = 0; t < nk; ++t) o = fmaf(p[t], f(vs[t][threadIdx.x]), o);
    const long long idx = (static_cast<long long>(r) * qh + h) * max_chunks + chunk;
    if (threadIdx.x == 0) { pm[idx] = m; pl[idx] = l; }
    po[idx * kHd + threadIdx.x] = o;
  }
}

// Phase B shared-KV GQA draft attention (cuda_core/dflash_core.cuh):
// Grid (kh, max_chunks), 256 threads = 4 parallel sub-groups of 64 threads (one per GQA Q-head for gqa == 4).
// Loads K/V chunk ONCE into shared memory (4x fewer KV DRAM reads & CTAs), keeps all 256 threads busy during QK,
// and skips po zero-writes on empty chunks (combine handles mc == -INFINITY with exact sign preservation).
__global__ void __launch_bounds__(256) draft_attn_part_gqa4(const bf16* __restrict__ q, int rows, int qh, int kh,
                                                            const int* __restrict__ state, int window, int ring,
                                                            int layer, const bf16* __restrict__ kring,
                                                            const bf16* __restrict__ vring, int max_chunks,
                                                            float* __restrict__ pm, float* __restrict__ pl,
                                                            float* __restrict__ po) {
  glm53_pdl::wait();
  __shared__ bf16 ks[kChunkK][kHd + 8];
  __shared__ bf16 vs[kChunkK][kHd + 8];
  __shared__ float qf[4][kHd];
  __shared__ float p[4][kChunkK];
  __shared__ float red[4][2];
  const int e = blockIdx.x, chunk = blockIdx.y;
  const int h0 = e * 4;
  const int pos0 = state[1];
  const int first = pos0 > window ? pos0 - window : 0, last = pos0 + rows;
  const int k0 = first + chunk * kChunkK;
  const int nk = min(kChunkK, last - k0);
  if (nk <= 0) {
    const int tot = rows * 4;
    for (int i = threadIdx.x; i < tot; i += blockDim.x) {
      const int r = i >> 2, h = h0 + (i & 3);
      const long long idx = (static_cast<long long>(r) * qh + h) * max_chunks + chunk;
      pm[idx] = -INFINITY;
      pl[idx] = 0.0f;
    }
    return;
  }
  for (int i = threadIdx.x; i < nk * (kHd / 8); i += blockDim.x) {
    const int t = i / (kHd / 8), c8 = i % (kHd / 8);
    const long long slot =
        ((static_cast<long long>(layer) * ring + mirage::cuda_core::dflash_ring_slot(k0 + t, ring)) * kh + e) * kHd;
    *reinterpret_cast<uint4*>(&ks[t][8 * c8]) = *reinterpret_cast<const uint4*>(kring + slot + 8 * c8);
    *reinterpret_cast<uint4*>(&vs[t][8 * c8]) = *reinterpret_cast<const uint4*>(vring + slot + 8 * c8);
  }
  const int sub = threadIdx.x >> 6;        // 0..3 -> GQA head offset
  const int tid = threadIdx.x & 63;        // 0..63 -> key slot (QK) & dim pair (V)
  const int w_in_sub = tid >> 5;           // 0..1
  const int lane = tid & 31;               // 0..31
  const int h = h0 + sub;
  constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)
  for (int r = 0; r < rows; ++r) {
    __syncthreads();
    const long long qbase = (static_cast<long long>(r) * qh + h) * kHd;
    qf[sub][tid] = f(q[qbase + tid]);
    qf[sub][tid + 64] = f(q[qbase + tid + 64]);
    __syncthreads();
    float s = -INFINITY;
    if (tid < nk) {
      float acc = 0.0f;
#pragma unroll 8
      for (int d = 0; d < kHd; ++d) acc = fmaf(qf[sub][d], f(ks[tid][d]), acc);
      s = acc * kScale;
    }
    float m = mirage::cuda_core::warp_max_f32(s);
    if (lane == 0) red[sub][w_in_sub] = m;
    __syncthreads();
    m = fmaxf(red[sub][0], red[sub][1]);
    const float ev = tid < nk ? expf(s - m) : 0.0f;
    p[sub][tid] = ev;
    float l = mirage::cuda_core::warp_sum_f32(ev);
    __syncthreads();
    if (lane == 0) red[sub][w_in_sub] = l;
    __syncthreads();
    l = red[sub][0] + red[sub][1];
    float o0 = 0.0f, o1 = 0.0f;
    for (int t = 0; t < nk; ++t) {
      const float pt = p[sub][t];
      o0 = fmaf(pt, f(vs[t][tid]), o0);
      o1 = fmaf(pt, f(vs[t][tid + 64]), o1);
    }
    const long long idx = (static_cast<long long>(r) * qh + h) * max_chunks + chunk;
    if (tid == 0) { pm[idx] = m; pl[idx] = l; }
    po[idx * kHd + tid] = o0;
    po[idx * kHd + tid + 64] = o1;
  }
}

// Grid (rows, q heads), 128 threads: combine the chunk partials -> out [rows][q heads][128] BF16.
__global__ void draft_attn_combine(const float* __restrict__ pm, const float* __restrict__ pl,
                                   const float* __restrict__ po, int qh, int chunks, int max_chunks,
                                   bf16* __restrict__ out) {
  glm53_pdl::wait();
  const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const long long base = (static_cast<long long>(r) * qh + h) * max_chunks;
  float m = -INFINITY;
  for (int c = 0; c < chunks; ++c) m = fmaxf(m, pm[base + c]);
  float l = 0.0f, acc = 0.0f;
  for (int c = 0; c < chunks; ++c) {
    const float mc = pm[base + c];
    if (mc == -INFINITY) {
      acc = fmaf(0.0f, 0.0f, acc);  // preserve exact IEEE-754 signed zero without reading po
      continue;
    }
    const float sc = expf(mc - m);
    l = fmaf(sc, pl[base + c], l);
    acc = fmaf(sc, po[(base + c) * kHd + d], acc);
  }
  out[(static_cast<long long>(r) * qh + h) * kHd + d] = __float2bfloat16_rn(acc / l);
}

// ------------------------------------------------------------------------------------------------ conv, MLP glue
__global__ void gconv(const bf16* __restrict__ z, int h, const bf16* __restrict__ coeff, int side,
                      const bf16* __restrict__ base, bf16* __restrict__ out) {
  glm53_pdl::wait();
  const int c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  if (c >= h) return;
  const int g = c / 16;
  const bf16* cr = coeff + static_cast<long long>(r) * 1024 + side * 512;
  const float c0 = f(base[(side * 2 + 0) * h + c]) + f(cr[g]);
  float y = c0 * f(z[static_cast<long long>(r) * h + c]);
  if (r >= 1) {
    const float c1 = f(base[(side * 2 + 1) * h + c]) + f(cr[256 + g]);
    y = fmaf(c1, f(z[static_cast<long long>(r - 1) * h + c]), y);
  }
  out[static_cast<long long>(r) * h + c] = __float2bfloat16_rn(y);
}

// gconv over several banks of `bank` rows in one launch (the 2-way joint step: two 8-row blocks): row r mixes row
// r - 1 only inside its own bank, so each bank's rows get gconv's values on its rows alone (the same products and
// fmaf, the same bytes as one gconv launch per bank).
__global__ void gconv_banked(const bf16* __restrict__ z, int h, const bf16* __restrict__ coeff, int side,
                             const bf16* __restrict__ base, bf16* __restrict__ out, int bank) {
  glm53_pdl::wait();
  const int c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  if (c >= h) return;
  const int g = c / 16;
  const bf16* cr = coeff + static_cast<long long>(r) * 1024 + side * 512;
  const float c0 = f(base[(side * 2 + 0) * h + c]) + f(cr[g]);
  float y = c0 * f(z[static_cast<long long>(r) * h + c]);
  if (r % bank >= 1) {
    const float c1 = f(base[(side * 2 + 1) * h + c]) + f(cr[256 + g]);
    y = fmaf(c1, f(z[static_cast<long long>(r - 1) * h + c]), y);
  }
  out[static_cast<long long>(r) * h + c] = __float2bfloat16_rn(y);
}

__global__ void silu_mul(const bf16* __restrict__ gu, int inter, bf16* __restrict__ out) {
  glm53_pdl::wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  if (i >= inter) return;
  const float g = f(gu[static_cast<long long>(r) * 2 * inter + i]);
  const float u = f(gu[static_cast<long long>(r) * 2 * inter + inter + i]);
  out[static_cast<long long>(r) * inter + i] = __float2bfloat16_rn(g / (1.0f + expf(-g)) * u);
}

// out = bf16(sum over ranks in order of gathered [world][n]) (the draft's row-parallel reductions)
__global__ void sum_gathered(const float* __restrict__ g, int world, long long n, bf16* __restrict__ out) {
  glm53_pdl::wait();
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float t = g[i];
  for (int w = 1; w < world; ++w) t += g[w * n + i];
  out[i] = __float2bfloat16_rn(t);
}

__global__ void draft_embed(const bf16* __restrict__ embed, const int* __restrict__ anchor, int mask_token, int h,
                            bf16* __restrict__ out) {
  glm53_pdl::wait();
  const int d = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  if (d >= h) return;
  const long long tok = r == 0 ? *anchor : mask_token;
  out[static_cast<long long>(r) * h + d] = embed[tok * h + d];
}

// ------------------------------------------------------------------------------------------------ candidates
__device__ __forceinline__ bool better(float v, int id, float bv, int bid) { return v > bv || (v == bv && id < bid); }

// One CTA (1024 threads) per row: the 16 best (bf16(logit), global id) of logits [rows][n], (value desc, id asc),
// and the shard's softmax normalizer of the same bf16 values: max m and sum exp(v - m) (the drafter's confidence).
// Each warp takes its slice's 16 best by 16 rounds of a warp argmax; warp 0 then merges the 32 x 16.
constexpr int kCandRec = 36;  // per row: 16 values | 16 ids | m | sum exp(v - m) | 2 unused
__device__ __forceinline__ void lse_join(float& m, float& z, float om, float oz) {
  const float nm = fmaxf(m, om);
  z = (m == -INFINITY ? 0.0f : z * __expf(m - nm)) + (om == -INFINITY ? 0.0f : oz * __expf(om - nm));
  m = nm;
}
__global__ void __launch_bounds__(1024) cand_topk(const float* __restrict__ logits, int n, int id_base,
                                                  float* __restrict__ out /* [rows][kCandRec] */) {
  glm53_pdl::wait();
  __shared__ float wv[32][16];
  __shared__ int wi[32][16];
  __shared__ float wm[32], wz[32];
  const int r = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const float* lg = logits + static_cast<long long>(r) * n;
  const int per_warp = (n + 31) / 32;
  const int w0 = warp * per_warp, w1 = min(n, w0 + per_warp);
  unsigned long long taken = 0;  // per lane: which of its (<= 64) elements were picked
  {
    float m = -INFINITY, z = 0.0f;
    for (int i = w0 + lane; i < w1; i += 32) lse_join(m, z, bfr(lg[i]), 1.0f);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lse_join(m, z, __shfl_xor_sync(0xffffffffU, m, off), __shfl_xor_sync(0xffffffffU, z, off));
    if (lane == 0) { wm[warp] = m; wz[warp] = z; }
  }
  for (int k = 0; k < 16; ++k) {
    float bv = -INFINITY;
    int bid = 0x7fffffff, bj = -1;
    int j = 0;
    for (int i = w0 + lane; i < w1; i += 32, ++j) {
      if (taken >> j & 1ULL) continue;
      const float v = bfr(lg[i]);
      if (better(v, i, bv, bid)) { bv = v; bid = i; bj = j; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffU, bv, off);
      const int oi = __shfl_xor_sync(0xffffffffU, bid, off);
      if (better(ov, oi, bv, bid)) { bv = ov; bid = oi; }
    }
    if (bj >= 0 && w0 + lane + 32 * bj == bid) taken |= 1ULL << bj;
    if (lane == 0) { wv[warp][k] = bv; wi[warp][k] = bid; }
  }
  __syncthreads();
  if (warp == 0) {
    float m = wm[lane], z = wz[lane];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lse_join(m, z, __shfl_xor_sync(0xffffffffU, m, off), __shfl_xor_sync(0xffffffffU, z, off));
    if (lane == 0) { out[static_cast<long long>(r) * kCandRec + 32] = m; out[static_cast<long long>(r) * kCandRec + 33] = z; }
    int head = 0;  // lane l walks warp l's 16 (already in descending order)
    for (int k = 0; k < 16; ++k) {
      float bv = head < 16 ? wv[lane][head] : -INFINITY;
      int bid = head < 16 ? wi[lane][head] : 0x7fffffff;
      const float mv = bv;
      const int mi = bid;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffU, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffU, bid, off);
        if (better(ov, oi, bv, bid)) { bv = ov; bid = oi; }
      }
      if (head < 16 && mv == bv && mi == bid) ++head;
      if (lane == 0) {
        out[static_cast<long long>(r) * kCandRec + k] = bv;
        out[static_cast<long long>(r) * kCandRec + 16 + k] = __int_as_float(bid + id_base);
      }
    }
  }
}

// One warp per row: merge the all-gathered [world][rows][kCandRec] -> U [rows][16], cand [rows][16], and the row's
// log-sum-exp over the whole vocabulary, lse [rows].
__global__ void cand_merge(const float* __restrict__ g, int world, int rows, float* __restrict__ U, int* __restrict__ cand,
                           float* __restrict__ lse) {
  glm53_pdl::wait();
  const int r = blockIdx.x, lane = threadIdx.x;
  {
    float m = -INFINITY, z = 0.0f;
    if (lane < world) {
      const float* s = g + (static_cast<long long>(lane) * rows + r) * kCandRec;
      m = s[32];
      z = s[33];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lse_join(m, z, __shfl_xor_sync(0xffffffffU, m, off), __shfl_xor_sync(0xffffffffU, z, off));
    if (lane == 0) lse[r] = m + __logf(z);
  }
  int head = 0;  // lane w < world walks rank w's sorted 16
  for (int k = 0; k < 16; ++k) {
    float bv = -INFINITY;
    int bid = 0x7fffffff;
    if (lane < world && head < 16) {
      const float* s = g + (static_cast<long long>(lane) * rows + r) * kCandRec;
      bv = s[head];
      bid = __float_as_int(s[16 + head]);
    }
    const float mv = bv;
    const int mi = bid;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffU, bv, off);
      const int oi = __shfl_xor_sync(0xffffffffU, bid, off);
      if (better(ov, oi, bv, bid)) { bv = ov; bid = oi; }
    }
    if (lane < world && head < 16 && mv == bv && mi == bid) ++head;
    if (lane == 0) { U[r * 16 + k] = bv; cand[r * 16 + k] = bid; }
  }
}

// One CTA (256 threads = selector rank): slots s = 0 .. slots - 1, prev = tok[0] (the anchor), tok[s + 1] = pick.
// Verify width: the confidence of pick s is pb = exp(U[pick] - lse) (the drafter's probability) or, conf_mode 1,
// ps = (the candidates' mass) x (the pick's softmax share of the selector scores); row s + 1 of the next verify is
// worth its MoE experts while the product of the confidences up to it stays >= tau, so *limit = 1 + the longest such
// prefix (tau 0: every row). dlog (nullable): [4096][16] per verify step i (= stats[0]): [1 + s] = pb, [8 + s] = ps.
__global__ void __launch_bounds__(256) selector_walk(const bf16* __restrict__ hp, const float* __restrict__ U,
                                                     const int* __restrict__ cand, const bf16* __restrict__ A,
                                                     const bf16* __restrict__ Bk, int slots, int* __restrict__ tok,
                                                     const float* __restrict__ lse, float tau, int conf_mode,
                                                     int* __restrict__ limit, float* __restrict__ dlog,
                                                     const int* __restrict__ stats) {
  glm53_pdl::wait();
  __shared__ float v[256];
  __shared__ float sc[16];
  __shared__ int prev_s;
  const int t = threadIdx.x, warp = t / 32, lane = t % 32;
  float P = 1.0f;  // thread 0: the product of the confidences so far
  int act = 1;     // thread 0: active verify rows
  const int li = dlog ? (stats[0] & 4095) : 0;
  if (t == 0) prev_s = tok[0];
  __syncthreads();
  for (int s = 0; s < slots; ++s) {
    const int prev = prev_s;
    v[t] = bfr(f(A[static_cast<long long>(prev) * 256 + t]) * f(hp[s * 256 + t]));
    __syncthreads();
    for (int c = warp; c < 16; c += 8) {  // warp w: candidates w, w + 8
      const int id = cand[s * 16 + c];
      float acc = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) acc = fmaf(v[lane + 32 * k], f(Bk[static_cast<long long>(id) * 256 + lane + 32 * k]), acc);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffU, acc, off);
      if (lane == 0) sc[c] = U[s * 16 + c] + bfr(acc);
    }
    __syncthreads();
    if (t == 0) {
      int best = 0;
      for (int c = 1; c < 16; ++c)
        if (sc[c] > sc[best] || (sc[c] != sc[c] && sc[best] == sc[best])) best = c;  // first max; first NaN wins
      const int pick = cand[s * 16 + best];
      tok[s + 1] = pick;
      prev_s = pick;
      if (lse) {
        const float L = lse[s];
        float zs = 0.0f, mc = 0.0f;
        for (int c = 0; c < 16; ++c) {
          zs += __expf(sc[c] - sc[best]);
          mc += __expf(U[s * 16 + c] - L);
        }
        const float pb = __expf(U[s * 16 + best] - L), ps = mc / zs;
        P *= conf_mode ? ps : pb;
        if (P >= tau && act == s + 1) act = s + 2;
        if (dlog && s < 7) {
          dlog[li * 16 + 1 + s] = pb;
          dlog[li * 16 + 8 + s] = ps;
        }
      }
    }
    __syncthreads();
  }
  if (t == 0 && limit) *limit = lse ? act : slots + 1;
}

// Load time: one CTA (256 threads) per row: scale = max|w| / 448, q = e4m3_rn(w / scale) (the draft candidates'
// FP8 copy of the target lm_head; only the acceptance rate depends on it).
__global__ void __launch_bounds__(256) rows_to_fp8(const bf16* __restrict__ w, int k, unsigned char* __restrict__ q,
                                                   float* __restrict__ scale) {
  __shared__ float red[8];
  const long long base = static_cast<long long>(blockIdx.x) * k;
  float m = 0.0f;
  for (int i = threadIdx.x; i < k; i += blockDim.x) m = fmaxf(m, fabsf(f(w[base + i])));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffU, m, off));
  if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = m;
  __syncthreads();
  m = 0.0f;
  for (int i = 0; i < 8; ++i) m = fmaxf(m, red[i]);
  const float s = fmaxf(m, 1e-30f) / 448.0f, inv = 1.0f / s;
  if (threadIdx.x == 0) scale[blockIdx.x] = s;
  for (int i = threadIdx.x; i < k; i += blockDim.x) {
    unsigned short pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(pair) : "f"(0.0f), "f"(f(w[base + i]) * inv));
    q[base + i] = static_cast<unsigned char>(pair & 0xffU);
  }
}

}  // namespace

extern "C" {
cudaError_t mirage_glm53_rows_to_fp8(const void* w, int rows, int k, void* q, float* scale, cudaStream_t s) {
  glm53_pdl::launch(rows_to_fp8, rows, 256, 0, s, static_cast<const bf16*>(w), k, static_cast<unsigned char*>(q), scale);
  return cudaGetLastError();
}
cudaError_t mirage_glm53_aux_capture(const void* streams, int rows, int h, void* x, long long ldx, int slot,
                                     cudaStream_t s) {
  glm53_pdl::launch(aux_capture, dim3((h + 255) / 256, rows), 256, 0, s, static_cast<const bf16*>(streams), h,
                    static_cast<bf16*>(x), ldx, slot);
  return cudaGetLastError();
}
cudaError_t mirage_glm53_rmsnorm1(const void* x, void* res, const void* w, int rows, int n, float eps, void* y,
                                  cudaStream_t s) {
  if (n > 16 * 256) return cudaErrorInvalidValue;
  glm53_pdl::launch(rmsnorm1, rows, 256, 0, s, static_cast<const bf16*>(x), static_cast<bf16*>(res),
                    static_cast<const bf16*>(w), n, eps, static_cast<bf16*>(y));
  return cudaGetLastError();
}
cudaError_t mirage_glm53_ctx_kv_write(const void* kv, int rows, int layers, const void* k_norm, const int* state,
                                      float eps, float theta, int ring, void* kring, void* vring, cudaStream_t s) {
  if ((ring & (ring - 1)) != 0) return cudaErrorInvalidValue;
  glm53_pdl::launch(ctx_kv_write, dim3(rows, layers), 64, 0, s, static_cast<const bf16*>(kv),
                    static_cast<const bf16*>(k_norm), state, layers, eps, log2f(theta), ring, static_cast<bf16*>(kring),
                    static_cast<bf16*>(vring));
  return cudaGetLastError();
}
cudaError_t mirage_glm53_qk_norm_rope(const void* qkv, int rows, int qh, int kh, const void* q_norm, const void* k_norm,
                                      const int* state, float eps, float theta, int ring, int layer, void* q_out,
                                      void* kring, void* vring, cudaStream_t s) {
  if ((ring & (ring - 1)) != 0 || (qh + kh) > 32) return cudaErrorInvalidValue;
  glm53_pdl::launch(qk_norm_rope, rows, (qh + kh) * 32, 0, s, static_cast<const bf16*>(qkv), qh, kh,
                    static_cast<const bf16*>(q_norm), static_cast<const bf16*>(k_norm), state, eps, log2f(theta), ring,
                    layer, static_cast<bf16*>(q_out), static_cast<bf16*>(kring), static_cast<bf16*>(vring));
  return cudaGetLastError();
}
size_t mirage_glm53_draft_attn_scratch_bytes(int rows, int qh, int window) {
  const size_t chunks = (static_cast<size_t>(window) + 16 + kChunkK - 1) / kChunkK;
  return sizeof(float) * static_cast<size_t>(rows) * qh * chunks * (2 + kHd);
}
cudaError_t mirage_glm53_draft_attn(const void* q, int rows, int qh, int kh, const int* state, int window, int ring,
                                    int layer, const void* kring, const void* vring, void* scratch, void* out,
                                    cudaStream_t s) {
  if (rows <= 0 || rows > 16 || qh % kh != 0) return cudaErrorInvalidValue;
  const int max_chunks = (window + 16 + kChunkK - 1) / kChunkK;
  float* pm = static_cast<float*>(scratch);
  float* pl = pm + static_cast<size_t>(rows) * qh * max_chunks;
  float* po = pl + static_cast<size_t>(rows) * qh * max_chunks;
  if (qh / kh == 4) {
    glm53_pdl::launch(draft_attn_part_gqa4, dim3(kh, max_chunks), 256, 0, s, static_cast<const bf16*>(q), rows, qh, kh,
                      state, window, ring, layer, static_cast<const bf16*>(kring), static_cast<const bf16*>(vring),
                      max_chunks, pm, pl, po);
  } else {
    glm53_pdl::launch(draft_attn_part, dim3(qh, max_chunks), 128, 0, s, static_cast<const bf16*>(q), rows, qh, kh, state,
                      window, ring, layer, static_cast<const bf16*>(kring), static_cast<const bf16*>(vring), max_chunks,
                      pm, pl, po);
  }
  glm53_pdl::launch(draft_attn_combine, dim3(rows, qh), 128, 0, s, pm, pl, po, qh, max_chunks, max_chunks,
                    static_cast<bf16*>(out));
  return cudaGetLastError();
}
cudaError_t mirage_glm53_gconv(const void* z, int rows, int h, const void* coeff, int side, const void* base, void* out,
                               cudaStream_t s) {
  glm53_pdl::launch(gconv, dim3((h + 255) / 256, rows), 256, 0, s, static_cast<const bf16*>(z), h,
                    static_cast<const bf16*>(coeff), side, static_cast<const bf16*>(base), static_cast<bf16*>(out));
  return cudaGetLastError();
}
cudaError_t mirage_glm53_gconv_banked(const void* z, int rows, int h, const void* coeff, int side, const void* base,
                                      void* out, int bank, cudaStream_t s) {
  if (bank <= 0 || rows % bank != 0) return cudaErrorInvalidValue;
  glm53_pdl::launch(gconv_banked, dim3((h + 255) / 256, rows), 256, 0, s, static_cast<const bf16*>(z), h,
                    static_cast<const bf16*>(coeff), side, static_cast<const bf16*>(base), static_cast<bf16*>(out), bank);
  return cudaGetLastError();
}
cudaError_t mirage_glm53_silu_mul(const void* gu, int rows, int inter, void* out, cudaStream_t s) {
  glm53_pdl::launch(silu_mul, dim3((inter + 255) / 256, rows), 256, 0, s, static_cast<const bf16*>(gu), inter,
                    static_cast<bf16*>(out));
  return cudaGetLastError();
}
cudaError_t mirage_glm53_sum_gathered(const float* gathered, int world, long long n, void* out, cudaStream_t s) {
  glm53_pdl::launch(sum_gathered, static_cast<unsigned>((n + 255) / 256), 256, 0, s, gathered, world, n,
                    static_cast<bf16*>(out));
  return cudaGetLastError();
}
cudaError_t mirage_glm53_draft_embed(const void* embed, const int* anchor, int mask_token, int rows, int h, void* out,
                                     cudaStream_t s) {
  glm53_pdl::launch(draft_embed, dim3((h + 255) / 256, rows), 256, 0, s, static_cast<const bf16*>(embed), anchor,
                    mask_token, h, static_cast<bf16*>(out));
  return cudaGetLastError();
}
cudaError_t mirage_glm53_cand_topk(const float* logits, int rows, int n, int id_base, float* out, cudaStream_t s) {
  if (n > 32 * 32 * 64) return cudaErrorInvalidValue;  // <= 64 elements per lane
  glm53_pdl::launch(cand_topk, rows, 1024, 0, s, logits, n, id_base, out);
  return cudaGetLastError();
}
cudaError_t mirage_glm53_cand_merge(const float* gathered, int world, int rows, float* U, int* cand, float* lse,
                                    cudaStream_t s) {
  if (world > 32) return cudaErrorInvalidValue;
  glm53_pdl::launch(cand_merge, rows, 32, 0, s, gathered, world, rows, U, cand, lse);
  return cudaGetLastError();
}
int mirage_glm53_cand_record_floats() { return kCandRec; }
cudaError_t mirage_glm53_selector_walk(const void* hp, const float* U, const int* cand, const void* pred_codebook,
                                       const void* succ_codebook, int slots, int* tok, const float* lse, float tau,
                                       int conf_mode, int* limit, float* dlog, const int* stats, cudaStream_t s) {
  if (slots > 15) return cudaErrorInvalidValue;
  glm53_pdl::launch(selector_walk, 1, 256, 0, s, static_cast<const bf16*>(hp), U, cand,
                    static_cast<const bf16*>(pred_codebook), static_cast<const bf16*>(succ_codebook), slots, tok, lse,
                    tau, conf_mode, limit, dlog, stats);
  return cudaGetLastError();
}
}
