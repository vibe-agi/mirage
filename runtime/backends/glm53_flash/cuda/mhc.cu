// GLM-5.3-Flash manifold-constrained hyper-connections (Glm5NextTextHyperConnection, Transformers 5.20.2), per
// token row, hc_mult = 4, hidden H:
//
//   pre-block (mhc_pre):  x = streams[4][H] as FP32 [4H]
//                         xn = x * rsqrt(mean(x^2) + rms_eps)                                  (FP32)
//                         m = fn[24][4H] . xn                                                  (FP32 dot, fn BF16)
//                         pre  = sigmoid(m[0:4] * scale[0] + base[0:4]) + hc_eps
//                         post = 2 * sigmoid(m[4:8] * scale[1] + base[4:8])
//                         comb = softmax_row(m[8:24] * scale[2] + base[8:24]) + hc_eps
//                         comb /= colsum(comb) + hc_eps; (iters - 1) x { comb /= rowsum + hc_eps; comb /= colsum + hc_eps }
//                         collapsed[d] = bf16(sum_i pre[i] * streams[i][d])                    (FP32 sum)
//   post-block (mhc_post): out[j][d] = bf16( bf16(bf16(post[j]) * h[d]) + bf16(sum_i bf16(comb[i][j]) * residual[i][d]) )
//
// Every step is FP32 (or the BF16 roundings named above) in the official order where it is defined; the reduction
// orders (sum of squares, the 24 dots, 4-term sums) are this kernel's (tolerance-gated). One CTA per row.
#include "mirage/backends/glm53_flash/pdl.cuh"
#include "mirage/backends/glm53_flash/mhc.h"

#include <cuda_bf16.h>
#include <cstdlib>

namespace {

constexpr int kThreads = 512;

__device__ __forceinline__ float block_sum(float v, float* red) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffU, v, off);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  __syncthreads();
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float t = 0.0f;
  if (threadIdx.x < 32) {
    t = threadIdx.x < kThreads / 32 ? red[threadIdx.x] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffU, t, off);
    if (threadIdx.x == 0) red[0] = t;
  }
  __syncthreads();
  return red[0];
}

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

__global__ void __launch_bounds__(kThreads) mhc_pre_kernel(const __nv_bfloat16* __restrict__ streams, int h,
                                                           const __nv_bfloat16* __restrict__ fn,
                                                           const float* __restrict__ base,
                                                           const float* __restrict__ scale, float rms_eps,
                                                           float hc_eps, int iters, float* __restrict__ post_out,
                                                           float* __restrict__ comb_out,
                                                           __nv_bfloat16* __restrict__ collapsed) {
  glm53_pdl::wait();
  __shared__ float red[kThreads / 32];
  __shared__ float mix[24];
  __shared__ float pre_s[4];
  const int row = blockIdx.x;
  const int width = 4 * h;
  const __nv_bfloat16* x = streams + static_cast<long long>(row) * width;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < width; i += kThreads) {
    const float v = __bfloat162float(x[i]);
    ss = fmaf(v, v, ss);
  }
  const float total = block_sum(ss, red);
  const float r = rsqrtf(total / static_cast<float>(width) + rms_eps);
  for (int j = 0; j < 24; ++j) {
    const __nv_bfloat16* f = fn + static_cast<long long>(j) * width;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < width; i += kThreads) acc = fmaf(__bfloat162float(f[i]), __bfloat162float(x[i]) * r, acc);
    const float t = block_sum(acc, red);
    if (threadIdx.x == 0) mix[j] = t;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float pre[4], post[4], c[4][4];
    for (int i = 0; i < 4; ++i) {
      pre[i] = sigmoidf_(mix[i] * scale[0] + base[i]) + hc_eps;
      post[i] = 2.0f * sigmoidf_(mix[4 + i] * scale[1] + base[4 + i]);
    }
    for (int i = 0; i < 4; ++i) {
      float row_v[4], mx = -INFINITY;
      for (int j = 0; j < 4; ++j) { row_v[j] = mix[8 + 4 * i + j] * scale[2] + base[8 + 4 * i + j]; mx = fmaxf(mx, row_v[j]); }
      float s = 0.0f;
      for (int j = 0; j < 4; ++j) { row_v[j] = expf(row_v[j] - mx); s += row_v[j]; }
      for (int j = 0; j < 4; ++j) c[i][j] = row_v[j] / s + hc_eps;
    }
    auto col_norm = [&] {
      for (int j = 0; j < 4; ++j) {
        const float s = ((c[0][j] + c[1][j]) + c[2][j]) + c[3][j];
        for (int i = 0; i < 4; ++i) c[i][j] = c[i][j] / (s + hc_eps);
      }
    };
    auto row_norm = [&] {
      for (int i = 0; i < 4; ++i) {
        const float s = ((c[i][0] + c[i][1]) + c[i][2]) + c[i][3];
        for (int j = 0; j < 4; ++j) c[i][j] = c[i][j] / (s + hc_eps);
      }
    };
    col_norm();
    for (int it = 0; it < iters - 1; ++it) { row_norm(); col_norm(); }
    for (int i = 0; i < 4; ++i) {
      pre_s[i] = pre[i];
      post_out[row * 4 + i] = post[i];
      for (int j = 0; j < 4; ++j) comb_out[row * 16 + 4 * i + j] = c[i][j];
    }
  }
  __syncthreads();
  for (int d = threadIdx.x; d < h; d += kThreads) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc += pre_s[i] * __bfloat162float(x[i * h + d]);
    collapsed[static_cast<long long>(row) * h + d] = __float2bfloat16_rn(acc);
  }
}

__device__ __forceinline__ float hidden_value(const __nv_bfloat16* p, long long i) { return __bfloat162float(p[i]); }
// FP32 hidden (the all-reduced partials): rounded to BF16 first, as a separate conversion pass would
__device__ __forceinline__ float hidden_value(const float* p, long long i) {
  return __bfloat162float(__float2bfloat16_rn(p[i]));
}

// The all-gathered tensor-parallel partials [world][rows][h] (FP32), summed in rank order, then rounded to BF16:
// the same value on every rank and for every row count.
struct Gathered {
  const float* p;
  int world;
  long long stride;  // rows * h
};
__device__ __forceinline__ float hidden_value(const Gathered& g, long long i) {
  float t = g.p[i];
  for (int r = 1; r < g.world; ++r) t += g.p[r * g.stride + i];
  return __bfloat162float(__float2bfloat16_rn(t));
}

template <class T>
__global__ void mhc_post_kernel(const T hidden, const __nv_bfloat16* __restrict__ residual,
                                const float* __restrict__ post, const float* __restrict__ comb, int h,
                                __nv_bfloat16* __restrict__ out, const int* __restrict__ active) {
  glm53_pdl::wait();
  const int row = blockIdx.y;
  if (active && row >= max(1, *active)) return;  // a verify row past the drafter's cutoff
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= h) return;
  const float hv = hidden_value(hidden, static_cast<long long>(row) * h + d);
  const __nv_bfloat16* res = residual + static_cast<long long>(row) * 4 * h;
  float rv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) rv[i] = __bfloat162float(res[i * h + d]);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float p = __bfloat162float(__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(post[row * 4 + j])) * hv));
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) m = fmaf(__bfloat162float(__float2bfloat16_rn(comb[row * 16 + 4 * i + j])), rv[i], m);
    const float mb = __bfloat162float(__float2bfloat16_rn(m));
    out[(static_cast<long long>(row) * 4 + j) * h + d] = __float2bfloat16_rn(p + mb);
  }
}

__device__ __forceinline__ unsigned long long rdma_load_sys_u64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__global__ void mhc_post_rdma_kernel(const float* __restrict__ own_partial, const char* __restrict__ recv_ring,
                                     const unsigned long long* __restrict__ flags,
                                     const unsigned long long* __restrict__ seq,
                                     const unsigned long long* __restrict__ abort_word, int rank, int slots,
                                     unsigned long long max_bytes, const __nv_bfloat16* __restrict__ residual,
                                     const float* __restrict__ post, const float* __restrict__ comb, int rows, int h,
                                     __nv_bfloat16* __restrict__ out, const int* __restrict__ active,
                                     const int* __restrict__ rows1, int row1_at) {
  glm53_pdl::wait();
  const int row = blockIdx.y;
  int peer_row = row;
  if (active && rows1) {
    const int r0 = min(max(1, *active), row1_at);
    const int r1 = min(max(1, *rows1), rows - row1_at);
    if (row < row1_at) {
      if (row >= r0) return;
      peer_row = row;
    } else {
      if (row - row1_at >= r1) return;
      peer_row = r0 + (row - row1_at);
    }
  } else if (active) {
    const int r0 = min(max(1, *active), rows);
    if (row >= r0) return;
    peer_row = row;
  }
  const unsigned long long q = *seq;
  const unsigned slot = static_cast<unsigned>(q % static_cast<unsigned>(slots));
  if (threadIdx.x < 4 && static_cast<int>(threadIdx.x) != rank) {
    const unsigned long long* fp = flags + static_cast<size_t>(slot) * 4 + threadIdx.x;
    for (unsigned i = 1; rdma_load_sys_u64(fp) < q; ++i)
      if ((i & 1023U) == 0 && rdma_load_sys_u64(abort_word)) break;
  }
  __syncthreads();
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= h) return;
  const long long own_idx = static_cast<long long>(row) * h + d;
  const long long peer_idx = static_cast<long long>(peer_row) * h + d;
  float t = 0.0f;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const float val =
        (r == rank)
            ? own_partial[own_idx]
            : __ldcv(reinterpret_cast<const float*>(recv_ring + (static_cast<size_t>(slot) * 4 + r) * max_bytes) +
                     peer_idx);
    t = (r == 0) ? val : (t + val);
  }
  const float hv = __bfloat162float(__float2bfloat16_rn(t));
  const __nv_bfloat16* res = residual + static_cast<long long>(row) * 4 * h;
  float rv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) rv[i] = __bfloat162float(res[i * h + d]);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float p =
        __bfloat162float(__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(post[row * 4 + j])) * hv));
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) m = fmaf(__bfloat162float(__float2bfloat16_rn(comb[row * 16 + 4 * i + j])), rv[i], m);
    const float mb = __bfloat162float(__float2bfloat16_rn(m));
    out[(static_cast<long long>(row) * 4 + j) * h + d] = __float2bfloat16_rn(p + mb);
  }
}

// ---------------------------------------------------------------------------------------- parallel pre-block
// Same math as mhc_pre_kernel, for one token row, split for decode latency (the single-CTA version is ~83 us):
//   partial: kPreCtas CTAs, each one 256-element slice of x = streams[4][H]: sum of squares and the 24 dots
//            fn[j] . x over the slice (FP32, fixed order) -> partials[cta][25]
//   finish:  one CTA: reduces the partials in CTA order, r = rsqrt(ss / 4H + eps), mix[j] = r * dot[j] (the
//            normalization factored out of the dot: FP32 rounding differs from the fused form), the same
//            sigmoid / softmax / Sinkhorn as mhc_pre_kernel, collapsed = bf16(sum_i pre[i] * streams[i]), then
//            the block's input RMSNorm (glue.cu rmsnorm) of `collapsed` with `norm_w` -> normed.
constexpr int kPreCtas = 64;
constexpr int kPreSlice = 256;

// Up to kRowGroup rows per CTA (grid (kPreCtas, ceil(rows / kRowGroup))): the fn slice is read once for the group.
// Per row, the products and the reduction orders equal the one-row form (one element per thread when
// width == kPreCtas * kPreSlice).
constexpr int kRowGroup = 4;
__global__ void __launch_bounds__(kPreSlice) mhc_pre_partial(const __nv_bfloat16* __restrict__ x, int width, int rows,
                                                             const __nv_bfloat16* __restrict__ fn,
                                                             float* __restrict__ partials,
                                                             const int* __restrict__ active) {
  glm53_pdl::wait();
  __shared__ float red[kPreSlice / 32][kRowGroup][25];
  if (active) rows = min(rows, max(1, *active));  // a verify's rows past the drafter's cutoff: skipped
  const int r0 = blockIdx.y * kRowGroup;
  if (r0 >= rows) return;
  const int nr = min(kRowGroup, rows - r0);
  const int i = blockIdx.x * kPreSlice + threadIdx.x;
  float v[kRowGroup][25];
#pragma unroll
  for (int rr = 0; rr < kRowGroup; ++rr)
#pragma unroll
    for (int j = 0; j < 25; ++j) v[rr][j] = 0.0f;
  for (int k = i; k < width; k += kPreCtas * kPreSlice) {
    float f[24];
#pragma unroll
    for (int j = 0; j < 24; ++j) f[j] = __bfloat162float(fn[static_cast<long long>(j) * width + k]);
#pragma unroll
    for (int rr = 0; rr < kRowGroup; ++rr) {
      if (rr >= nr) break;
      const float xv = __bfloat162float(x[static_cast<long long>(r0 + rr) * width + k]);
      v[rr][24] = fmaf(xv, xv, v[rr][24]);
#pragma unroll
      for (int j = 0; j < 24; ++j) v[rr][j] = fmaf(f[j], xv, v[rr][j]);
    }
  }
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
#pragma unroll
  for (int rr = 0; rr < kRowGroup; ++rr) {
    if (rr >= nr) break;
#pragma unroll
    for (int j = 0; j < 25; ++j) {
      float t = v[rr][j];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffU, t, off);
      if (lane == 0) red[warp][rr][j] = t;
    }
  }
  __syncthreads();
  if (threadIdx.x < nr * 25) {
    const int rr = threadIdx.x / 25, j = threadIdx.x % 25;
    float t = 0.0f;
    for (int w = 0; w < kPreSlice / 32; ++w) t += red[w][rr][j];
    partials[(static_cast<long long>(r0 + rr) * kPreCtas + blockIdx.x) * 25 + j] = t;
  }
}

// mhc_pre_partial with every row in one CTA (MIRAGE_GLM53_MHC_ONCE, default on): grid (kPreCtas) instead of
// (kPreCtas, row groups), so each CTA reads its fn slice (24 x kPreSlice values) once for all rows instead of once per
// group of kRowGroup rows (16 rows: one fn pass instead of four), with every row's activations in flight alongside it.
// A row at a time keeps the registers low (one wave of CTAs). Per row the arithmetic is mhc_pre_partial's: width ==
// kPreCtas * kPreSlice (h == 4096) gives each thread one k, so v = fmaf(f, x, 0) and fmaf(x, x, 0); then the same
// warp shuffles and the same cross-warp sum in warp order -- the same partials, byte for byte. Needs
// width <= kPreCtas * kPreSlice (the host's h <= 4096).
__global__ void __launch_bounds__(kPreSlice) mhc_pre_partial_once(const __nv_bfloat16* __restrict__ x, int width,
                                                                  int rows, const __nv_bfloat16* __restrict__ fn,
                                                                  float* __restrict__ partials,
                                                                  const int* __restrict__ active) {
  glm53_pdl::wait();
  __shared__ float red[kPreSlice / 32][kRowGroup][25];
  if (active) rows = min(rows, max(1, *active));  // a verify's rows past the drafter's cutoff: skipped
  const int i = blockIdx.x * kPreSlice + threadIdx.x;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const bool on = i < width;  // this thread's k (one k per thread: width <= kPreCtas * kPreSlice)
  float f[24], xs[16];
#pragma unroll
  for (int j = 0; j < 24; ++j) f[j] = on ? __bfloat162float(fn[static_cast<long long>(j) * width + i]) : 0.0f;
#pragma unroll
  for (int r = 0; r < 16; ++r)
    xs[r] = on && r < rows ? __bfloat162float(x[static_cast<long long>(r) * width + i]) : 0.0f;
#pragma unroll
  for (int r0 = 0; r0 < 16; r0 += kRowGroup) {
    if (r0 >= rows) break;
    const int nr = min(kRowGroup, rows - r0);
    if (r0 > 0) __syncthreads();  // the previous group's red reads are done
#pragma unroll
    for (int rr = 0; rr < kRowGroup; ++rr) {
      if (rr >= nr) break;
      const float xv = xs[r0 + rr];
      float v[25];
      v[24] = on ? fmaf(xv, xv, 0.0f) : 0.0f;
#pragma unroll
      for (int j = 0; j < 24; ++j) v[j] = on ? fmaf(f[j], xv, 0.0f) : 0.0f;
#pragma unroll
      for (int j = 0; j < 25; ++j) {
        float t = v[j];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffU, t, off);
        if (lane == 0) red[warp][rr][j] = t;
      }
    }
    __syncthreads();
    if (threadIdx.x < nr * 25) {
      const int rr = threadIdx.x / 25, j = threadIdx.x % 25;
      float t = 0.0f;
      for (int w = 0; w < kPreSlice / 32; ++w) t += red[w][rr][j];
      partials[(static_cast<long long>(r0 + rr) * kPreCtas + blockIdx.x) * 25 + j] = t;
    }
  }
}

// Fast prefill phase 3, P3.2 "K1" (MIRAGE_GLM53_MHC_TREE=1, default 0; docs/plans/glm-prefill-phase3.md P3.2): the
// chunk path's mhc_pre_partial on a transposed butterfly schedule -- the same leaves, tree nodes, 8-warp sum and
// partials layout (so the same partials, byte for byte), 99 shuffles per thread instead of 500. Launched only by the
// chunk entry's partial launch (launch_pre_partial_chunk): mhc_pre_partial's grid, one k per thread (width <=
// kPreCtas * kPreSlice: the chunk entry's h <= 4096).
//   mhc_pre_partial reduces each of a thread's 100 sums (4 rows x 25) by its own xor butterfly (16, 8, 4, 2, 1). FP32
//   addition is commutative and GPU NaN results are canonical, so both partners of every level hold the same value:
//   the butterfly is one fixed tree whose level-k nodes pair lanes that differ in bit 4, 3, 2, 1, 0 (lane 0 stores
//   the root). Here every node is built from the same two children, but only one lane of each pair keeps it. The
//   xor-16 and xor-8 levels split the rows: each lane's row slots are permuted at product time (slot s holds row
//   s ^ m, m = 2 b4 + b3), so the partner always sends the row this lane keeps. The xor-4 / 2 / 1 levels split j within
//   an octet of 8 (selects). After five levels lane l holds the root of (row m, j = 8 o + (l & 7)) for octets o = 0, 1,
//   2; the sums of squares (j = 24) take the two row levels and then the plain xor-4 / 2 / 1 butterfly, and lane
//   8 m stores row m's. The leaves are mhc_pre_partial's fmaf(f, x, +0); an idle k gives +0 (today's untouched 0.0f);
//   a dead row (r0 + rr >= rows) is never loaded, and its sums, built only from its own leaves (rows never mix), land
//   in red slots that are never read. red[warp][row][j], the 8-warp sum from 0.0f in warp order and the partials
//   store are mhc_pre_partial's. tests/mhc_tree_emul_test.cpp emulates this schedule on a CPU against the butterfly.
__global__ void __launch_bounds__(kPreSlice) mhc_pre_partial_t(const __nv_bfloat16* __restrict__ x, int width, int rows,
                                                               const __nv_bfloat16* __restrict__ fn,
                                                               float* __restrict__ partials,
                                                               const int* __restrict__ active) {
  glm53_pdl::wait();
  __shared__ float red[kPreSlice / 32][kRowGroup][25];
  if (active) rows = min(rows, max(1, *active));  // a verify's rows past the drafter's cutoff: skipped
  const int r0 = blockIdx.y * kRowGroup;
  if (r0 >= rows) return;
  const int nr = min(kRowGroup, rows - r0);
  const int i = blockIdx.x * kPreSlice + threadIdx.x;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const bool on = i < width;  // this thread's k (one k per thread)
  float f[24], xs[kRowGroup];
#pragma unroll
  for (int j = 0; j < 24; ++j) f[j] = on ? __bfloat162float(fn[static_cast<long long>(j) * width + i]) : 0.0f;
#pragma unroll
  for (int rr = 0; rr < kRowGroup; ++rr)  // zero for an idle k or a dead row (never loaded)
    xs[rr] = on && rr < nr ? __bfloat162float(x[static_cast<long long>(r0 + rr) * width + i]) : 0.0f;
  const int m = ((lane >> 4) & 1) * 2 + ((lane >> 3) & 1);  // the row this lane's roots belong to
  const int b2 = (lane >> 2) & 1, b1 = (lane >> 1) & 1, b0 = lane & 1;
  float xp[kRowGroup];  // row slot s holds row s ^ m
#pragma unroll
  for (int s = 0; s < kRowGroup; ++s) {
    const int r = s ^ m;
    xp[s] = (r & 2) ? ((r & 1) ? xs[3] : xs[2]) : ((r & 1) ? xs[1] : xs[0]);
  }
#pragma unroll
  for (int o = 0; o < 3; ++o) {  // j octet o: the sums (row, 8 o + jj)
    float a[kRowGroup][8];
#pragma unroll
    for (int s = 0; s < kRowGroup; ++s)
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) a[s][jj] = fmaf(f[8 * o + jj], xp[s], 0.0f);
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {  // xor 16: keep the rows with bit 1 = b4 (slots 0, 1); the partner sends its 2, 3
      a[0][jj] = a[0][jj] + __shfl_xor_sync(0xffffffffU, a[2][jj], 16);
      a[1][jj] = a[1][jj] + __shfl_xor_sync(0xffffffffU, a[3][jj], 16);
    }
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) a[0][jj] = a[0][jj] + __shfl_xor_sync(0xffffffffU, a[1][jj], 8);  // xor 8: row m
    float v[8];
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) v[jj] = a[0][jj];
#pragma unroll
    for (int p = 0; p < 4; ++p) {  // xor 4: keep jj with bit 2 = b2
      const float send = b2 ? v[p] : v[p + 4], keep = b2 ? v[p + 4] : v[p];
      v[p] = keep + __shfl_xor_sync(0xffffffffU, send, 4);
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {  // xor 2: keep bit 1 = b1
      const float send = b1 ? v[p] : v[p + 2], keep = b1 ? v[p + 2] : v[p];
      v[p] = keep + __shfl_xor_sync(0xffffffffU, send, 2);
    }
    {  // xor 1: keep bit 0 = b0
      const float send = b0 ? v[0] : v[1], keep = b0 ? v[1] : v[0];
      v[0] = keep + __shfl_xor_sync(0xffffffffU, send, 1);
    }
    red[warp][m][8 * o + 4 * b2 + 2 * b1 + b0] = v[0];
  }
  {  // j = 24, the sums of squares: the two row levels, then the plain xor-4 / 2 / 1 butterfly
    float q[kRowGroup];
#pragma unroll
    for (int s = 0; s < kRowGroup; ++s) q[s] = fmaf(xp[s], xp[s], 0.0f);
    q[0] = q[0] + __shfl_xor_sync(0xffffffffU, q[2], 16);
    q[1] = q[1] + __shfl_xor_sync(0xffffffffU, q[3], 16);
    q[0] = q[0] + __shfl_xor_sync(0xffffffffU, q[1], 8);
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) q[0] += __shfl_xor_sync(0xffffffffU, q[0], off);
    if ((lane & 7) == 0) red[warp][m][24] = q[0];
  }
  __syncthreads();
  if (threadIdx.x < nr * 25) {  // mhc_pre_partial's cross-warp sum and store
    const int rr = threadIdx.x / 25, j = threadIdx.x % 25;
    float t = 0.0f;
    for (int w = 0; w < kPreSlice / 32; ++w) t += red[w][rr][j];
    partials[(static_cast<long long>(r0 + rr) * kPreCtas + blockIdx.x) * 25 + j] = t;
  }
}

__global__ void __launch_bounds__(1024) mhc_pre_finish(const __nv_bfloat16* __restrict__ x, int h,
                                                       const float* __restrict__ partials,
                                                       const float* __restrict__ base, const float* __restrict__ scale,
                                                       float rms_eps, float hc_eps, int iters,
                                                       const __nv_bfloat16* __restrict__ norm_w, float norm_eps,
                                                       float* __restrict__ post_out, float* __restrict__ comb_out,
                                                       __nv_bfloat16* __restrict__ normed,
                                                       const int* __restrict__ active) {
  glm53_pdl::wait();
  if (active && static_cast<int>(blockIdx.x) >= max(1, *active)) return;  // past the drafter's cutoff
  __shared__ float mix[24];
  __shared__ float pre_s[4];
  __shared__ float red[32];
  __shared__ float r_s;
  const int row = blockIdx.x;
  x += static_cast<long long>(row) * 4 * h;
  partials += static_cast<long long>(row) * kPreCtas * 25;
  post_out += row * 4;
  comb_out += row * 16;
  normed += static_cast<long long>(row) * h;
  {  // warp j < 25 reduces column j of the 64 CTA partials (two per lane, then a fixed shuffle order)
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (warp < 25) {
      float t = partials[lane * 25 + warp] + partials[(lane + 32) * 25 + warp];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffU, t, off);
      if (lane == 0) {
        if (warp == 24) r_s = rsqrtf(t / static_cast<float>(4 * h) + rms_eps);
        else mix[warp] = t;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x < 32) {  // warp 0: lane 4i + j = comb[i][j] (lanes 0..15), lane 16 + i = pre / post[i]
    const int lane = threadIdx.x;
    const float r = r_s;
    const unsigned m = 0xffffffffU;
    if (lane >= 16 && lane < 20) {
      const int i = lane - 16;
      pre_s[i] = sigmoidf_(mix[i] * r * scale[0] + base[i]) + hc_eps;
      post_out[i] = 2.0f * sigmoidf_(mix[4 + i] * r * scale[1] + base[4 + i]);
    }
    const int i = (lane & 15) / 4, j = lane & 3;
    // row softmax: the same expressions per element; the row max / sum in j order (as the serial loops)
    const float v = mix[8 + 4 * i + j] * r * scale[2] + base[8 + 4 * i + j];
    const int r0 = (lane & 16) | (4 * i);
    const float v0 = __shfl_sync(m, v, r0), v1 = __shfl_sync(m, v, r0 + 1), v2 = __shfl_sync(m, v, r0 + 2),
                v3 = __shfl_sync(m, v, r0 + 3);
    const float mx = fmaxf(fmaxf(fmaxf(fmaxf(-INFINITY, v0), v1), v2), v3);
    const float e = expf(v - mx);
    const float e0 = __shfl_sync(m, e, r0), e1 = __shfl_sync(m, e, r0 + 1), e2 = __shfl_sync(m, e, r0 + 2),
                e3 = __shfl_sync(m, e, r0 + 3);
    float c = e / (((e0 + e1) + e2) + e3) + hc_eps;
    auto col_norm = [&] {
      const int b = (lane & 16) | j;
      const float s = ((__shfl_sync(m, c, b) + __shfl_sync(m, c, b + 4)) + __shfl_sync(m, c, b + 8)) + __shfl_sync(m, c, b + 12);
      c = c / (s + hc_eps);
    };
    auto row_norm = [&] {
      const float s = ((__shfl_sync(m, c, r0) + __shfl_sync(m, c, r0 + 1)) + __shfl_sync(m, c, r0 + 2)) + __shfl_sync(m, c, r0 + 3);
      c = c / (s + hc_eps);
    };
    col_norm();
    for (int it = 0; it < iters - 1; ++it) { row_norm(); col_norm(); }
    if (lane < 16) comb_out[lane] = c;
  }
  __syncthreads();
  // collapse (each thread up to 4 d) and the RMSNorm of the collapsed row
  float cv[4];
  float ss = 0.0f;
  int nd = 0;
  for (int d = threadIdx.x; d < h; d += blockDim.x, ++nd) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc += pre_s[i] * __bfloat162float(x[i * h + d]);
    cv[nd] = __bfloat162float(__float2bfloat16_rn(acc));
    ss = fmaf(cv[nd], cv[nd], ss);
  }
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffU, ss, off);
  if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = ss;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int w = 0; w < blockDim.x / 32; ++w) t += red[w];
    r_s = rsqrtf(t / static_cast<float>(h) + norm_eps);
  }
  __syncthreads();
  const float rn = r_s;
  nd = 0;
  for (int d = threadIdx.x; d < h; d += blockDim.x, ++nd) {
    const float nrm = __bfloat162float(__float2bfloat16_rn(cv[nd] * rn));
    normed[d] = __float2bfloat16_rn(__bfloat162float(norm_w[d]) * nrm);
  }
}

}  // namespace

extern "C" cudaError_t mirage_glm53_mhc_pre(const void* streams, int rows, int h, const void* fn, const float* base,
                                            const float* scale, float rms_eps, float hc_eps, int iters, float* post,
                                            float* comb, void* collapsed, cudaStream_t stream) {
  if (rows <= 0 || h <= 0 || iters < 1) return cudaErrorInvalidValue;
  glm53_pdl::launch(mhc_pre_kernel, rows, kThreads, 0, stream, static_cast<const __nv_bfloat16*>(streams), h,
                                                static_cast<const __nv_bfloat16*>(fn), base, scale, rms_eps, hc_eps,
                                                iters, post, comb, static_cast<__nv_bfloat16*>(collapsed));
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_mhc_post(const void* hidden, const void* residual, const float* post,
                                             const float* comb, int rows, int h, void* out, cudaStream_t stream) {
  if (rows <= 0 || h <= 0) return cudaErrorInvalidValue;
  glm53_pdl::launch(mhc_post_kernel<const __nv_bfloat16*>, dim3((h + 255) / 256, rows), 256, 0, stream, 
      static_cast<const __nv_bfloat16*>(hidden), static_cast<const __nv_bfloat16*>(residual), post, comb, h,
      static_cast<__nv_bfloat16*>(out), static_cast<const int*>(nullptr));
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_mhc_post_f32(const float* hidden, const void* residual, const float* post,
                                                 const float* comb, int rows, int h, void* out, cudaStream_t stream) {
  if (rows <= 0 || h <= 0) return cudaErrorInvalidValue;
  glm53_pdl::launch(mhc_post_kernel<const float*>, dim3((h + 255) / 256, rows), 256, 0, stream, 
      hidden, static_cast<const __nv_bfloat16*>(residual), post, comb, h, static_cast<__nv_bfloat16*>(out),
      static_cast<const int*>(nullptr));
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_mhc_post_gathered(const float* gathered, int world, const void* residual,
                                                      const float* post, const float* comb, int rows, int h, void* out,
                                                      const int* active, cudaStream_t stream) {
  if (rows <= 0 || h <= 0 || world <= 0) return cudaErrorInvalidValue;
  const Gathered g{gathered, world, static_cast<long long>(rows) * h};
  glm53_pdl::launch(mhc_post_kernel<Gathered>, dim3((h + 255) / 256, rows), 256, 0, stream, 
      g, static_cast<const __nv_bfloat16*>(residual), post, comb, h, static_cast<__nv_bfloat16*>(out), active);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_mhc_post_rdma(const float* own_partial, const char* recv_ring,
                                                  const unsigned long long* flags, const unsigned long long* seq,
                                                  const unsigned long long* abort_word, int rank, int slots,
                                                  unsigned long long max_bytes, const void* residual, const float* post,
                                                  const float* comb, int rows, int h, void* out, const int* active,
                                                  const int* rows1, int row1_at, cudaStream_t stream) {
  if (rows <= 0 || h <= 0 || rank < 0 || rank >= 4 || slots < 4) return cudaErrorInvalidValue;
  glm53_pdl::launch(mhc_post_rdma_kernel, dim3((h + 255) / 256, rows), 256, 0, stream, own_partial, recv_ring, flags,
                    seq, abort_word, rank, slots, max_bytes, static_cast<const __nv_bfloat16*>(residual), post, comb,
                    rows, h, static_cast<__nv_bfloat16*>(out), active, rows1, row1_at);
  return cudaGetLastError();
}

namespace {
int mhc_once_flag = -1;  // -1: unset (MIRAGE_GLM53_MHC_ONCE, default 1)
}  // namespace

extern "C" void mirage_glm53_set_mhc_once(int on) { mhc_once_flag = on ? 1 : 0; }

extern "C" int mirage_glm53_mhc_once() {
  if (mhc_once_flag < 0) {
    const char* e = std::getenv("MIRAGE_GLM53_MHC_ONCE");
    mhc_once_flag = (e && e[0] == '0') ? 0 : 1;
  }
  return mhc_once_flag;
}

namespace {
int mhc_tree_flag = -1;  // -1: read MIRAGE_GLM53_MHC_TREE once (default 0)
}  // namespace

extern "C" void mirage_glm53_set_mhc_tree(int on) { mhc_tree_flag = on ? 1 : 0; }

extern "C" int mirage_glm53_mhc_tree() {
  if (mhc_tree_flag < 0) {
    const char* v = std::getenv("MIRAGE_GLM53_MHC_TREE");
    mhc_tree_flag = v && v[0] == '1' ? 1 : 0;
  }
  return mhc_tree_flag;
}

extern "C" cudaError_t mirage_glm53_mhc_pre_norm_rows(const void* streams, int rows, int h, const void* fn,
                                                      const float* base, const float* scale, float rms_eps,
                                                      float hc_eps, int iters, const void* norm_w, float norm_eps,
                                                      float* partials_scratch, float* post, float* comb, void* normed,
                                                      const int* active, cudaStream_t stream) {
  if (rows <= 0 || rows > 16 || h <= 0 || h > 4 * 1024 || iters < 1) return cudaErrorInvalidValue;
  if (mirage_glm53_mhc_once() && 4 * h <= kPreCtas * kPreSlice)  // one fn pass per CTA for every row (the same partials)
    glm53_pdl::launch(mhc_pre_partial_once, dim3(kPreCtas), kPreSlice, 0, stream,
                      static_cast<const __nv_bfloat16*>(streams), 4 * h, rows, static_cast<const __nv_bfloat16*>(fn),
                      partials_scratch, active);
  else
  glm53_pdl::launch(mhc_pre_partial, dim3(kPreCtas, (rows + kRowGroup - 1) / kRowGroup), kPreSlice, 0, stream,
                    static_cast<const __nv_bfloat16*>(streams), 4 * h, rows, static_cast<const __nv_bfloat16*>(fn),
                    partials_scratch, active);
  glm53_pdl::launch(mhc_pre_finish, rows, 1024, 0, stream, static_cast<const __nv_bfloat16*>(streams), h, partials_scratch, base, scale,
                                         rms_eps, hc_eps, iters, static_cast<const __nv_bfloat16*>(norm_w), norm_eps,
                                         post, comb, static_cast<__nv_bfloat16*>(normed), active);
  return cudaGetLastError();
}

namespace {
// The chunk entry's partial sums over (kPreCtas, ceil(rows / kRowGroup)) CTAs: mhc_pre_partial, or with tree (fast
// prefill phase 3 K1, MIRAGE_GLM53_MHC_TREE=1) mhc_pre_partial_t -- the same grid, arguments and partials.
void launch_pre_partial_chunk(const void* streams, int rows, int h, const void* fn, float* partials_scratch, bool tree,
                              cudaStream_t stream) {
  const dim3 grid(kPreCtas, (rows + kRowGroup - 1) / kRowGroup);
  if (tree)
    glm53_pdl::launch(mhc_pre_partial_t, grid, kPreSlice, 0, stream, static_cast<const __nv_bfloat16*>(streams), 4 * h,
                      rows, static_cast<const __nv_bfloat16*>(fn), partials_scratch, static_cast<const int*>(nullptr));
  else
    glm53_pdl::launch(mhc_pre_partial, grid, kPreSlice, 0, stream, static_cast<const __nv_bfloat16*>(streams), 4 * h,
                      rows, static_cast<const __nv_bfloat16*>(fn), partials_scratch, static_cast<const int*>(nullptr));
}
}  // namespace

// Fast prefill phase 2a: mhc_pre_norm_rows for a whole prefill chunk (any number of rows) in two launches. The kernels
// are the 16-row path's: mhc_pre_partial over (kPreCtas, ceil(rows / kRowGroup)) CTAs and mhc_pre_finish with one CTA
// per row, so every row's partials (one k per thread when 4h == kPreCtas * kPreSlice, the same fmaf / butterfly /
// warp-order sums as mhc_pre_partial_once) and its post / comb / normed are bytes the 16-row launches would produce;
// only the launch shape changes. Requires 4h <= kPreCtas * kPreSlice (h <= 4096), as the 16-row path's ONCE variant.
// Fast prefill phase 3 K1: with MIRAGE_GLM53_MHC_TREE=1 the partials come from mhc_pre_partial_t (the same bytes).
extern "C" cudaError_t mirage_glm53_mhc_pre_norm_chunk(const void* streams, int rows, int h, const void* fn,
                                                       const float* base, const float* scale, float rms_eps,
                                                       float hc_eps, int iters, const void* norm_w, float norm_eps,
                                                       float* partials_scratch, float* post, float* comb, void* normed,
                                                       cudaStream_t stream) {
  if (rows <= 0 || h <= 0 || 4 * h > kPreCtas * kPreSlice || iters < 1) return cudaErrorInvalidValue;
  launch_pre_partial_chunk(streams, rows, h, fn, partials_scratch, mirage_glm53_mhc_tree() != 0, stream);
  glm53_pdl::launch(mhc_pre_finish, rows, 1024, 0, stream, static_cast<const __nv_bfloat16*>(streams), h, partials_scratch, base, scale,
                                         rms_eps, hc_eps, iters, static_cast<const __nv_bfloat16*>(norm_w), norm_eps,
                                         post, comb, static_cast<__nv_bfloat16*>(normed), static_cast<const int*>(nullptr));
  return cudaGetLastError();
}

// Test / bench entry (mhc_chunk_test --bench, window A's K1-bench): the chunk entry's partial launch alone,
// mhc_pre_partial (tree 0) or mhc_pre_partial_t (tree 1), whatever MIRAGE_GLM53_MHC_TREE says.
extern "C" cudaError_t mirage_glm53_mhc_pre_partial_chunk(const void* streams, int rows, int h, const void* fn,
                                                          float* partials_scratch, int tree, cudaStream_t stream) {
  if (rows <= 0 || h <= 0 || 4 * h > kPreCtas * kPreSlice) return cudaErrorInvalidValue;
  launch_pre_partial_chunk(streams, rows, h, fn, partials_scratch, tree != 0, stream);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_mhc_pre_norm(const void* streams, int h, const void* fn, const float* base,
                                                 const float* scale, float rms_eps, float hc_eps, int iters,
                                                 const void* norm_w, float norm_eps, float* partials_scratch,
                                                 float* post, float* comb, void* normed, cudaStream_t stream) {
  return mirage_glm53_mhc_pre_norm_rows(streams, 1, h, fn, base, scale, rms_eps, hc_eps, iters, norm_w, norm_eps,
                                        partials_scratch, post, comb, normed, nullptr, stream);
}
