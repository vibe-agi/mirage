// Prototype: bandwidth-oriented NVFP4 small-M projection that keeps the exact
// arithmetic of production small_mma (same SM120_16x8x64_TN_VS atom, operands,
// ascending K64 order and epilogue) and only changes how weights/scales reach
// registers: a 128-column CTA stages K256 chunks in shared memory with
// multi-stage cp.async. Benchmarked against a verbatim copy of small_mma on
// arena-like write-combined mapped memory; outputs must be byte-identical.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "cute/tensor.hpp"
#include "cute/arch/mma_sm120.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

struct View { const void* weight; const void* block_scale; const float* weight_scale_2; const float* input_scale; int k, n; };
using Atom = cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<cutlass::float_e2m1_t, cutlass::float_e2m1_t, float,
                                                             cutlass::float_ue4m3_t, 16>;

__host__ __device__ size_t scale_at(int row, int group, int k) {
  return (row / 128) * (k / 64) * 512 + (group / 4) * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 + group % 4;
}

// ---- reference: production small_mma body (non-prefetch), verbatim logic ----
__global__ void __launch_bounds__(128) small_mma(const unsigned char* a, const unsigned char* sa, View w, int rows,
                                                 __nv_bfloat16* out, const int* error) {
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32, quad = lane % 4, group = lane / 4;
  int col = (blockIdx.x * 4 + warp) * 8;
  int row = blockIdx.y * 16 + group;
  if (col >= w.n) return;
  const auto* b = static_cast<const unsigned char*>(w.weight);
  const auto* sb = static_cast<const unsigned char*>(w.block_scale);
  float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll 4
  for (int kb = 0; kb < w.k; kb += 64) {
    unsigned a0 = row < rows ? *reinterpret_cast<const unsigned*>(a + row * (w.k / 2) + kb / 2 + quad * 4) : 0;
    unsigned a1 = row + 8 < rows ? *reinterpret_cast<const unsigned*>(a + (row + 8) * (w.k / 2) + kb / 2 + quad * 4) : 0;
    unsigned a2 = row < rows ? *reinterpret_cast<const unsigned*>(a + row * (w.k / 2) + kb / 2 + quad * 4 + 16) : 0;
    unsigned a3 = row + 8 < rows ? *reinterpret_cast<const unsigned*>(a + (row + 8) * (w.k / 2) + kb / 2 + quad * 4 + 16) : 0;
    unsigned b0 = *reinterpret_cast<const unsigned*>(b + (col + group) * (w.k / 2) + kb / 2 + quad * 4);
    unsigned b1 = *reinterpret_cast<const unsigned*>(b + (col + group) * (w.k / 2) + kb / 2 + quad * 4 + 16);
    int sr = row + (lane % 2) * 8;
    unsigned sfa = sr < rows ? *reinterpret_cast<const unsigned*>(sa + scale_at(sr, kb / 16, w.k)) : 0;
    unsigned sfb = *reinterpret_cast<const unsigned*>(sb + scale_at(col + group, kb / 16, w.k));
    Atom::fma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3, sfa, sfb);
  }
  float alpha = __fmul_rn(*w.weight_scale_2, *w.input_scale);
  bool bad = *error || !isfinite(alpha) || *w.weight_scale_2 <= 0.f;
  if (row < rows) {
    out[row * w.n + col + quad * 2] = __float2bfloat16_rn(bad ? nanf("") : __fmul_rn(d0, alpha));
    out[row * w.n + col + quad * 2 + 1] = __float2bfloat16_rn(bad ? nanf("") : __fmul_rn(d1, alpha));
  }
  if (row + 8 < rows) {
    out[(row + 8) * w.n + col + quad * 2] = __float2bfloat16_rn(bad ? nanf("") : __fmul_rn(d2, alpha));
    out[(row + 8) * w.n + col + quad * 2 + 1] = __float2bfloat16_rn(bad ? nanf("") : __fmul_rn(d3, alpha));
  }
}

// ---- prototype: staged weights (and scales when Cols==128), identical arithmetic ----
struct Views { View v[6]; };
template <int Bytes>
__device__ __forceinline__ void cp_async(void* smem, const void* gmem) {
  unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  if constexpr (Bytes == 16)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
  else if constexpr (Bytes == 17)   // 16-byte copy through L1 (.ca)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
  else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(s), "l"(gmem));
}
template <int Cols, int Steps> struct Geometry {
  static constexpr int col_stride = Steps * 32 + 16;   // 16 B pad: conflict-free 4-byte reads
  static constexpr int stage_w = Cols * col_stride;
  static constexpr int stage_s = Cols == 128 ? Steps * 512 : 0;
  static constexpr int stage = stage_w + stage_s;
  static constexpr int threads = Cols * 4;              // one warp per 8 columns
};
template <int Cols, int Steps, int Stages, int Bytes, int Mode = 0>
__global__ void __launch_bounds__(Cols * 4) staged_mma(const unsigned char* a, const unsigned char* sa, Views views,
                                                       int rows, __nv_bfloat16* out, int out_stride, const int* error) {
  using G = Geometry<Cols, Steps>;
  extern __shared__ __align__(16) unsigned char smem[];
  const View w = views.v[blockIdx.z];
  const int col0 = blockIdx.x * Cols;
  if (col0 >= w.n) return;
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, quad = lane % 4, group = lane / 4;
  const int local = warp * 8 + group, col = col0 + warp * 8, row = blockIdx.y * 16 + group;
  const auto* b = static_cast<const unsigned char*>(w.weight);
  const auto* sb = static_cast<const unsigned char*>(w.block_scale);
  const int total_steps = w.k / 64, chunks = (total_steps + Steps - 1) / Steps;
  const size_t scale_block = size_t(col0 / 128) * total_steps * 512;
  auto load = [&](int chunk) {
    unsigned char* stage = smem + (chunk % Stages) * G::stage;
    const int steps = min(Steps, total_steps - chunk * Steps), per_col = steps * 32 / Bytes;
    for (int i = tid; i < Cols * per_col; i += G::threads) {
      const int c = i / per_col, part = i % per_col;
      cp_async<Bytes>(stage + c * G::col_stride + part * Bytes,
                      b + size_t(col0 + c) * (w.k / 2) + chunk * (Steps * 32) + part * Bytes);
    }
    if constexpr (Cols == 128)
      for (int i = tid; i < steps * 512 / Bytes; i += G::threads)
        cp_async<Bytes>(stage + G::stage_w + i * Bytes, sb + scale_block + size_t(chunk * Steps) * 512 + i * Bytes);
  };
  for (int c = 0; c < Stages - 1; ++c) {
    if (c < chunks) load(c);
    asm volatile("cp.async.commit_group;\n" ::);
  }
  float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
  for (int c = 0; c < chunks; ++c) {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(Stages - 2));
    __syncthreads();
    if (c + Stages - 1 < chunks) load(c + Stages - 1);
    asm volatile("cp.async.commit_group;\n" ::);
    const unsigned char* stage = smem + (c % Stages) * G::stage;
    const int steps = min(Steps, total_steps - c * Steps);
    for (int s = 0; s < steps; ++s) {
      const int kb = (c * Steps + s) * 64;
      const bool la = Mode != 1;
      unsigned a0 = la && row < rows ? *reinterpret_cast<const unsigned*>(a + row * (w.k / 2) + kb / 2 + quad * 4) : 0;
      unsigned a1 = la && row + 8 < rows ? *reinterpret_cast<const unsigned*>(a + (row + 8) * (w.k / 2) + kb / 2 + quad * 4) : 0;
      unsigned a2 = la && row < rows ? *reinterpret_cast<const unsigned*>(a + row * (w.k / 2) + kb / 2 + quad * 4 + 16) : 0;
      unsigned a3 = la && row + 8 < rows ? *reinterpret_cast<const unsigned*>(a + (row + 8) * (w.k / 2) + kb / 2 + quad * 4 + 16) : 0;
      const unsigned char* bw = stage + local * G::col_stride + s * 32 + quad * 4;
      unsigned b0 = *reinterpret_cast<const unsigned*>(bw), b1 = *reinterpret_cast<const unsigned*>(bw + 16);
      int sr = row + (lane % 2) * 8;
      unsigned sfa = la && sr < rows ? *reinterpret_cast<const unsigned*>(sa + scale_at(sr, kb / 16, w.k)) : 0;
      unsigned sfb;
      if constexpr (Cols == 128)
        sfb = *reinterpret_cast<const unsigned*>(stage + G::stage_w + s * 512 + (local % 32) * 16 + (local / 32) * 4);
      else
        sfb = *reinterpret_cast<const unsigned*>(sb + scale_at(col + group, kb / 16, w.k));
      if constexpr (Mode == 0) Atom::fma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3, sfa, sfb);
      else if constexpr (Mode == 1) d0 += __uint_as_float((b0 ^ b1 ^ sfb) & 0x3f7fffff);           // no MMA, keep A loads
      else d0 += __uint_as_float((b0 ^ b1 ^ sfb ^ a0 ^ a1 ^ a2 ^ a3 ^ sfa) & 0x3f7fffff);
    }
    __syncthreads();
  }
  asm volatile("cp.async.wait_group 0;\n" ::);
  out += size_t(blockIdx.z) * out_stride;
  float alpha = __fmul_rn(*w.weight_scale_2, *w.input_scale);
  bool bad = *error || !isfinite(alpha) || *w.weight_scale_2 <= 0.f;
  if (row < rows) {
    out[row * w.n + col + quad * 2] = __float2bfloat16_rn(bad ? nanf("") : __fmul_rn(d0, alpha));
    out[row * w.n + col + quad * 2 + 1] = __float2bfloat16_rn(bad ? nanf("") : __fmul_rn(d1, alpha));
  }
  if (row + 8 < rows) {
    out[(row + 8) * w.n + col + quad * 2] = __float2bfloat16_rn(bad ? nanf("") : __fmul_rn(d2, alpha));
    out[(row + 8) * w.n + col + quad * 2 + 1] = __float2bfloat16_rn(bad ? nanf("") : __fmul_rn(d3, alpha));
  }
}


// ---- variant: each CTA copies its columns' full contiguous K span, then computes ----
template <int Warps, int Bytes>
__global__ void __launch_bounds__(Warps * 32) fullk_mma(const unsigned char* a, const unsigned char* sa, Views views,
                                                         int rows, __nv_bfloat16* out, int out_stride, const int* error) {
  extern __shared__ __align__(16) unsigned char smem[];
  const View w = views.v[blockIdx.z];
  const int cols = Warps * 8, col0 = blockIdx.x * cols;
  if (col0 >= w.n) return;
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, quad = lane % 4, group = lane / 4;
  const int local = warp * 8 + group, col = col0 + warp * 8, row = blockIdx.y * 16 + group;
  const int span = w.k / 2, stride = span + 16;
  const auto* b = static_cast<const unsigned char*>(w.weight) + size_t(col0) * span;   // contiguous cols*span bytes
  const auto* sb = static_cast<const unsigned char*>(w.block_scale);
  const int per_col = span / Bytes;
  for (int i = tid; i < cols * per_col; i += Warps * 32) {
    const int c = i / per_col, part = i % per_col;
    cp_async<Bytes>(smem + c * stride + part * Bytes, b + size_t(c) * span + part * Bytes);
  }
  asm volatile("cp.async.commit_group;\n" ::);
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();
  float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
  const unsigned char* mine = smem + local * stride + quad * 4;
#pragma unroll 4
  for (int kb = 0; kb < w.k; kb += 64) {
    unsigned a0 = row < rows ? *reinterpret_cast<const unsigned*>(a + row * (w.k / 2) + kb / 2 + quad * 4) : 0;
    unsigned a1 = row + 8 < rows ? *reinterpret_cast<const unsigned*>(a + (row + 8) * (w.k / 2) + kb / 2 + quad * 4) : 0;
    unsigned a2 = row < rows ? *reinterpret_cast<const unsigned*>(a + row * (w.k / 2) + kb / 2 + quad * 4 + 16) : 0;
    unsigned a3 = row + 8 < rows ? *reinterpret_cast<const unsigned*>(a + (row + 8) * (w.k / 2) + kb / 2 + quad * 4 + 16) : 0;
    unsigned b0 = *reinterpret_cast<const unsigned*>(mine + kb / 2);
    unsigned b1 = *reinterpret_cast<const unsigned*>(mine + kb / 2 + 16);
    int sr = row + (lane % 2) * 8;
    unsigned sfa = sr < rows ? *reinterpret_cast<const unsigned*>(sa + scale_at(sr, kb / 16, w.k)) : 0;
    unsigned sfb = *reinterpret_cast<const unsigned*>(sb + scale_at(col + group, kb / 16, w.k));
    Atom::fma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3, sfa, sfb);
  }
  out += size_t(blockIdx.z) * out_stride;
  float alpha = __fmul_rn(*w.weight_scale_2, *w.input_scale);
  bool bad = *error || !isfinite(alpha) || *w.weight_scale_2 <= 0.f;
  if (row < rows) {
    out[row * w.n + col + quad * 2] = __float2bfloat16_rn(bad ? nanf("") : __fmul_rn(d0, alpha));
    out[row * w.n + col + quad * 2 + 1] = __float2bfloat16_rn(bad ? nanf("") : __fmul_rn(d1, alpha));
  }
  if (row + 8 < rows) {
    out[(row + 8) * w.n + col + quad * 2] = __float2bfloat16_rn(bad ? nanf("") : __fmul_rn(d2, alpha));
    out[(row + 8) * w.n + col + quad * 2 + 1] = __float2bfloat16_rn(bad ? nanf("") : __fmul_rn(d3, alpha));
  }
}


__global__ void read_ldg(const uint4* __restrict__ p, size_t n, unsigned* out) {
  unsigned acc = 0; size_t stride = (size_t)gridDim.x * blockDim.x, i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  for (; i + 3 * stride < n; i += 4 * stride) { uint4 x = __ldg(p + i), y = __ldg(p + i + stride), z = __ldg(p + i + 2 * stride), t = __ldg(p + i + 3 * stride);
    acc ^= x.x ^ x.y ^ x.z ^ x.w ^ y.x ^ y.y ^ y.z ^ y.w ^ z.x ^ z.y ^ z.z ^ z.w ^ t.x ^ t.y ^ t.z ^ t.w; }
  for (; i < n; i += stride) { uint4 x = __ldg(p + i); acc ^= x.x ^ x.y ^ x.z ^ x.w; }
  if (acc == 0x9e3779b9u) out[0] = acc;
}
template <int Bytes>
__global__ void read_cpasync(const unsigned char* p, size_t bytes, unsigned* out) {
  __shared__ __align__(16) unsigned char buf[4][256 * 16];
  size_t stride = (size_t)gridDim.x * 256 * 16; unsigned acc = 0; int s = 0;
  for (size_t base = blockIdx.x * (size_t)256 * 16; base < bytes; base += stride, s = (s + 1) % 4) {
    for (int j = 0; j < 16 / Bytes; ++j) cp_async<Bytes>(buf[s] + threadIdx.x * 16 + j * Bytes, p + base + threadIdx.x * 16 + j * Bytes);
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 2;\n" ::);
  }
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();
  acc ^= *reinterpret_cast<unsigned*>(buf[0] + threadIdx.x * 16);
  if (acc == 0x9e3779b9u) out[0] = acc;
}

// raw copy patterns, no compute: each CTA copies `span` contiguous bytes (or column chunks) into smem
template <int Threads>
__global__ void __launch_bounds__(Threads) raw_span(const unsigned char* p, int span, unsigned* out) {
  extern __shared__ __align__(16) unsigned char sm[];
  const unsigned char* src = p + size_t(blockIdx.x) * span;
  for (int i = threadIdx.x; i < span / 16; i += Threads) cp_async<16>(sm + i * 16, src + i * 16);
  asm volatile("cp.async.commit_group;\n" ::); asm volatile("cp.async.wait_group 0;\n" ::); __syncthreads();
  if (*reinterpret_cast<unsigned*>(sm + threadIdx.x * 16) == 0x9e3779b9u) out[0] = 1;
}
// column-chunk pattern of staged c64 s8 st3: 64 rows of `row_bytes`, 256 B per row per chunk, 3 stages
__global__ void __launch_bounds__(256) raw_chunks(const unsigned char* p, int row_bytes, unsigned* out) {
  extern __shared__ __align__(16) unsigned char sm[];
  const unsigned char* base = p + size_t(blockIdx.x) * 64 * row_bytes;
  const int chunks = row_bytes / 256;
  auto load = [&](int c) { unsigned char* st = sm + (c % 3) * 64 * 272;
    for (int i = threadIdx.x; i < 64 * 16; i += 256) cp_async<16>(st + (i / 16) * 272 + (i % 16) * 16, base + size_t(i / 16) * row_bytes + c * 256 + (i % 16) * 16); };
  for (int c = 0; c < 2; ++c) { load(c); asm volatile("cp.async.commit_group;\n" ::); }
  unsigned acc = 0;
  for (int c = 0; c < chunks; ++c) {
    asm volatile("cp.async.wait_group 1;\n" ::); __syncthreads();
    if (c + 2 < chunks) load(c + 2);
    asm volatile("cp.async.commit_group;\n" ::);
    acc ^= *reinterpret_cast<unsigned*>(sm + (c % 3) * 64 * 272 + threadIdx.x * 4);
    __syncthreads();
  }
  if (acc == 0x9e3779b9u) out[0] = 1;
}

// ---- variant: 4 warps take the 8-column tile r8 of each 32-column group j, so the CTA's scale words
// for every K step form one fully used 128-B span; weights stream as 8 contiguous rows per warp ----
template <int Steps> struct GroupedGeometry {
  static constexpr int col_stride = Steps * 32 + 16;
  static constexpr int stage_w = 32 * col_stride;
  static constexpr int stage = stage_w + Steps * 128;
};
template <int Steps, int Stages, int Bytes>
__global__ void __launch_bounds__(128) grouped_mma(const unsigned char* a, const unsigned char* sa, Views views,
                                                   int rows, __nv_bfloat16* out, int out_stride, const int* error) {
  using G = GroupedGeometry<Steps>;
  extern __shared__ __align__(16) unsigned char smem[];
  const View w = views.v[blockIdx.z];
  const int blk = blockIdx.x / 4, r8 = blockIdx.x % 4;            // 128-column block, 8-column tile in each group
  if (blk * 128 >= w.n) return;
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, quad = lane % 4, group = lane / 4;
  const int col = blk * 128 + 32 * warp + 8 * r8;                 // this warp's first output column (j = warp)
  const int row = blockIdx.y * 16 + group;
  const int span = w.k / 2, total_steps = w.k / 64, chunks = (total_steps + Steps - 1) / Steps;
  const auto* b = static_cast<const unsigned char*>(w.weight);
  const auto* sb = static_cast<const unsigned char*>(w.block_scale) + size_t(blk) * total_steps * 512 + r8 * 128;
  auto load = [&](int chunk) {
    unsigned char* stage = smem + (chunk % Stages) * G::stage;
    const int steps = min(Steps, total_steps - chunk * Steps), per_col = steps * 32 / Bytes;
    for (int i = tid; i < 32 * per_col; i += 128) {                // 4 warps x 8 contiguous columns
      const int c = i / per_col, part = i % per_col;
      const int column = blk * 128 + 32 * (c / 8) + 8 * r8 + c % 8;
      cp_async<Bytes>(stage + c * G::col_stride + part * Bytes, b + size_t(column) * span + chunk * (Steps * 32) + part * Bytes);
    }
    for (int i = tid; i < steps * 128 / Bytes; i += 128) {
      const int s = i / (128 / Bytes), part = i % (128 / Bytes);
      cp_async<Bytes>(stage + G::stage_w + s * 128 + part * Bytes, sb + size_t(chunk * Steps + s) * 512 + part * Bytes);
    }
  };
  for (int c = 0; c < Stages - 1; ++c) { if (c < chunks) load(c); asm volatile("cp.async.commit_group;\n" ::); }
  float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
  for (int c = 0; c < chunks; ++c) {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(Stages - 2));
    __syncthreads();
    if (c + Stages - 1 < chunks) load(c + Stages - 1);
    asm volatile("cp.async.commit_group;\n" ::);
    const unsigned char* stage = smem + (c % Stages) * G::stage;
    const unsigned char* mine = stage + (warp * 8 + group) * G::col_stride + quad * 4;
    const int steps = min(Steps, total_steps - c * Steps);
    for (int s = 0; s < steps; ++s) {
      const int kb = (c * Steps + s) * 64;
      unsigned a0 = row < rows ? *reinterpret_cast<const unsigned*>(a + row * (w.k / 2) + kb / 2 + quad * 4) : 0;
      unsigned a1 = row + 8 < rows ? *reinterpret_cast<const unsigned*>(a + (row + 8) * (w.k / 2) + kb / 2 + quad * 4) : 0;
      unsigned a2 = row < rows ? *reinterpret_cast<const unsigned*>(a + row * (w.k / 2) + kb / 2 + quad * 4 + 16) : 0;
      unsigned a3 = row + 8 < rows ? *reinterpret_cast<const unsigned*>(a + (row + 8) * (w.k / 2) + kb / 2 + quad * 4 + 16) : 0;
      unsigned b0 = *reinterpret_cast<const unsigned*>(mine + s * 32), b1 = *reinterpret_cast<const unsigned*>(mine + s * 32 + 16);
      int sr = row + (lane % 2) * 8;
      unsigned sfa = sr < rows ? *reinterpret_cast<const unsigned*>(sa + scale_at(sr, kb / 16, w.k)) : 0;
      unsigned sfb = *reinterpret_cast<const unsigned*>(stage + G::stage_w + s * 128 + group * 16 + warp * 4);
      Atom::fma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3, sfa, sfb);
    }
    __syncthreads();
  }
  asm volatile("cp.async.wait_group 0;\n" ::);
  out += size_t(blockIdx.z) * out_stride;
  float alpha = __fmul_rn(*w.weight_scale_2, *w.input_scale);
  bool bad = *error || !isfinite(alpha) || *w.weight_scale_2 <= 0.f;
  if (row < rows) {
    out[row * w.n + col + quad * 2] = __float2bfloat16_rn(bad ? nanf("") : __fmul_rn(d0, alpha));
    out[row * w.n + col + quad * 2 + 1] = __float2bfloat16_rn(bad ? nanf("") : __fmul_rn(d1, alpha));
  }
  if (row + 8 < rows) {
    out[(row + 8) * w.n + col + quad * 2] = __float2bfloat16_rn(bad ? nanf("") : __fmul_rn(d2, alpha));
    out[(row + 8) * w.n + col + quad * 2 + 1] = __float2bfloat16_rn(bad ? nanf("") : __fmul_rn(d3, alpha));
  }
}

// ---- grouped v2: also stage the valid A rows and their scale words per chunk; unrolled steps ----
template <int Steps> struct Grouped2Geometry {
  static constexpr int col_stride = Steps * 32 + 16;
  static constexpr int stage_w = 32 * col_stride;                // weights: 32 columns
  static constexpr int stage_s = Steps * 128;                    // weight scales: one 128-B span per step
  static constexpr int stage_a = 16 * Steps * 32;                // A codes: up to 16 rows
  static constexpr int stage_as = Steps * 16 * 16;               // A scales: 16 B per row per step
  static constexpr int stage = stage_w + stage_s + stage_a + stage_as;
};
template <int Steps, int Stages, int CopyKind, bool NoMma = false, int Skip = 0>
__global__ void __launch_bounds__(128) grouped2_mma(const unsigned char* a, const unsigned char* sa, Views views,
                                                    int rows, __nv_bfloat16* out, int out_stride, const int* error) {
  constexpr int Bytes = CopyKind == 17 ? 16 : CopyKind;
  using G = Grouped2Geometry<Steps>;
  extern __shared__ __align__(16) unsigned char smem[];
  const View w = views.v[blockIdx.z];
  const int blk = blockIdx.x / 4, r8 = blockIdx.x % 4;
  if (blk * 128 >= w.n) return;
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, quad = lane % 4, group = lane / 4;
  const int col = blk * 128 + 32 * warp + 8 * r8, row = blockIdx.y * 16 + group;
  const int row0 = blockIdx.y * 16, valid = min(16, rows - row0);   // A rows this CTA consumes
  const int span = w.k / 2, total_steps = w.k / 64, chunks = (total_steps + Steps - 1) / Steps;
  const auto* b = static_cast<const unsigned char*>(w.weight);
  const auto* sb = static_cast<const unsigned char*>(w.block_scale) + size_t(blk) * total_steps * 512 + r8 * 128;
  auto load = [&](int chunk) {
    unsigned char* stage = smem + (chunk % Stages) * G::stage;
    const int steps = min(Steps, total_steps - chunk * Steps), per_col = steps * 32 / Bytes;
    for (int i = tid; i < 32 * per_col; i += 128) {
      const int c = i / per_col, part = i % per_col;
      const int column = (Skip & 4) ? blockIdx.x * 32 + c : blk * 128 + 32 * (c / 8) + 8 * r8 + c % 8;
      cp_async<CopyKind>(stage + c * G::col_stride + part * Bytes, b + size_t(column) * span + chunk * (Steps * 32) + part * Bytes);
    }
    if (!(Skip & 1))
    for (int i = tid; i < steps * 128 / Bytes; i += 128) {
      const int s = i / (128 / Bytes), part = i % (128 / Bytes);
      cp_async<CopyKind>(stage + G::stage_w + s * 128 + part * Bytes, sb + size_t(chunk * Steps + s) * 512 + part * Bytes);
    }
    if (Skip & 2) return;
    // A (device scratch, 16-B aligned): valid rows x steps*32 bytes; A scales: 16 B per row per step
    for (int i = tid; i < valid * steps * 2; i += 128) {
      const int r = i / (steps * 2), part = i % (steps * 2);
      cp_async<17>(stage + G::stage_w + G::stage_s + r * (Steps * 32) + part * 16,
                   a + size_t(row0 + r) * span + chunk * (Steps * 32) + part * 16);
    }
    for (int i = tid; i < valid * steps; i += 128) {
      const int r = i / steps, s = i % steps, ar = row0 + r;
      cp_async<17>(stage + G::stage_w + G::stage_s + G::stage_a + (s * 16 + r) * 16,
                   sa + (scale_at(ar, (chunk * Steps + s) * 4, w.k) & ~size_t(15)));
    }
  };
  for (int c = 0; c < Stages - 1; ++c) { if (c < chunks) load(c); asm volatile("cp.async.commit_group;\n" ::); }
  float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
  const int sr = row + (lane % 2) * 8;
  const int sr_word = (scale_at(sr, 0, w.k) & 15);               // byte offset of this row's word in its 16-B row
  for (int c = 0; c < chunks; ++c) {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(Stages - 2));
    __syncthreads();
    if (c + Stages - 1 < chunks) load(c + Stages - 1);
    asm volatile("cp.async.commit_group;\n" ::);
    const unsigned char* stage = smem + (c % Stages) * G::stage;
    const unsigned char* mine = stage + (warp * 8 + group) * G::col_stride + quad * 4;
    const unsigned char* sw = stage + G::stage_w + group * 16 + warp * 4;
    const unsigned char* ar = stage + G::stage_w + G::stage_s;
    const unsigned char* as = ar + G::stage_a;
    const int steps = min(Steps, total_steps - c * Steps);
#pragma unroll 4
    for (int s = 0; s < steps; ++s) {
      const int r0 = group, r1 = group + 8;                     // CTA-local A rows of this lane
      unsigned a0 = r0 < valid ? *reinterpret_cast<const unsigned*>(ar + r0 * (Steps * 32) + s * 32 + quad * 4) : 0;
      unsigned a1 = r1 < valid ? *reinterpret_cast<const unsigned*>(ar + r1 * (Steps * 32) + s * 32 + quad * 4) : 0;
      unsigned a2 = r0 < valid ? *reinterpret_cast<const unsigned*>(ar + r0 * (Steps * 32) + s * 32 + quad * 4 + 16) : 0;
      unsigned a3 = r1 < valid ? *reinterpret_cast<const unsigned*>(ar + r1 * (Steps * 32) + s * 32 + quad * 4 + 16) : 0;
      unsigned b0 = *reinterpret_cast<const unsigned*>(mine + s * 32), b1 = *reinterpret_cast<const unsigned*>(mine + s * 32 + 16);
      const int lr = sr - row0;
      unsigned sfa = lr < valid ? *reinterpret_cast<const unsigned*>(as + (s * 16 + lr) * 16 + sr_word) : 0;
      unsigned sfb = *reinterpret_cast<const unsigned*>(sw + s * 128);
      if constexpr (NoMma) d0 += __uint_as_float((a0 ^ a1 ^ a2 ^ a3 ^ b0 ^ b1 ^ sfa ^ sfb) & 0x3f7fffff);
      else Atom::fma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3, sfa, sfb);
    }
    __syncthreads();
  }
  asm volatile("cp.async.wait_group 0;\n" ::);
  out += size_t(blockIdx.z) * out_stride;
  float alpha = __fmul_rn(*w.weight_scale_2, *w.input_scale);
  bool bad = *error || !isfinite(alpha) || *w.weight_scale_2 <= 0.f;
  if (row < rows) {
    out[row * w.n + col + quad * 2] = __float2bfloat16_rn(bad ? nanf("") : __fmul_rn(d0, alpha));
    out[row * w.n + col + quad * 2 + 1] = __float2bfloat16_rn(bad ? nanf("") : __fmul_rn(d1, alpha));
  }
  if (row + 8 < rows) {
    out[(row + 8) * w.n + col + quad * 2] = __float2bfloat16_rn(bad ? nanf("") : __fmul_rn(d2, alpha));
    out[(row + 8) * w.n + col + quad * 2 + 1] = __float2bfloat16_rn(bad ? nanf("") : __fmul_rn(d3, alpha));
  }
}
// ---- harness ----
constexpr size_t kProjection = 6'635'528, kBlock = 19'910'656, kScaleOffset = 5'898'240;

int main(int argc, char** argv) {
  const int blocks = argc > 1 ? atoi(argv[1]) : 24;
  std::mt19937 rng(671);
  // Arena-like: write-combined mapped host memory, 4096-aligned blocks.
  unsigned char* host;
  CK(cudaHostAlloc((void**)&host, size_t(blocks) * kBlock + 4096, cudaHostAllocMapped | cudaHostAllocWriteCombined));
  {
    std::vector<unsigned char> block(kBlock);
    for (int e = 0; e < blocks; ++e) {
      for (int p = 0; p < 3; ++p) {
        unsigned char* base = block.data() + p * kProjection;
        for (size_t i = 0; i < kScaleOffset; ++i) base[i] = rng() & 0xff;              // e2m1 codes
        for (size_t i = kScaleOffset; i < kProjection - 8; ++i) base[i] = 0x28 + rng() % 0x20;  // finite ue4m3
        float s2 = 0.002f + (rng() % 1000) * 1e-6f, in = 0.01f + (rng() % 1000) * 1e-5f;
        memcpy(base + kProjection - 8, &s2, 4);
        memcpy(base + kProjection - 4, &in, 4);
      }
      memcpy(host + size_t(e) * kBlock, block.data(), kBlock);
    }
  }
  unsigned char* dev_block;
  CK(cudaHostGetDevicePointer((void**)&dev_block, host, 0));
  // Quantized activations (A) for up to 16 rows and their scales, both K.
  unsigned char *a, *sa;
  int* error;
  __nv_bfloat16 *ref_out, *new_out;
  CK(cudaMalloc(&a, 16 * 5120 / 2));
  CK(cudaMalloc(&sa, scale_at(127, 5120 / 16 - 1, 5120) + 16));
  CK(cudaMalloc(&error, 4));
  CK(cudaMemset(error, 0, 4));
  CK(cudaMalloc(&ref_out, 16 * 5120 * 2));
  CK(cudaMalloc(&new_out, 16 * 5120 * 2 * 12));
  {
    std::vector<unsigned char> h(16 * 5120 / 2);
    for (auto& v : h) v = rng() & 0xff;
    CK(cudaMemcpy(a, h.data(), h.size(), cudaMemcpyHostToDevice));
    std::vector<unsigned char> hs(scale_at(127, 5120 / 16 - 1, 5120) + 16);
    for (auto& v : hs) v = 0x30 + rng() % 0x10;
    CK(cudaMemcpy(sa, hs.data(), hs.size(), cudaMemcpyHostToDevice));
  }
  auto view = [&](int e, int p) {
    const unsigned char* base = dev_block + size_t(e) * kBlock + p * kProjection;
    return View{base, base + kScaleOffset, reinterpret_cast<const float*>(base + kProjection - 8),
                reinterpret_cast<const float*>(base + kProjection - 4), p == 1 ? 2304 : 5120, p == 1 ? 5120 : 2304};
  };
  std::vector<unsigned char> r(16 * 5120 * 2), n(16 * 5120 * 2);
  cudaEvent_t t0, t1;
  CK(cudaEventCreate(&t0));
  CK(cudaEventCreate(&t1));
  auto ref_layer = [&](int e0, int experts, int rows) {   // production order: per expert W1, W3, W2
    for (int e = e0; e < e0 + experts; ++e)
      for (int p : {0, 2, 1})
        small_mma<<<dim3((view(e, p).n + 31) / 32, (rows + 15) / 16), 128>>>(a, sa, view(e, p), rows, ref_out, error);
  };
  int total_mismatches = 0;
  auto sweep = [&](auto kernel16, auto kernel8, int cols, int stage_bytes, const char* name) {
    CK(cudaFuncSetAttribute(kernel16, cudaFuncAttributeMaxDynamicSharedMemorySize, stage_bytes));
    CK(cudaFuncSetAttribute(kernel8, cudaFuncAttributeMaxDynamicSharedMemorySize, stage_bytes));
    // gate+up of `experts` in one launch, then all W2 in one launch (W2 is 8 mod 16)
    auto layer = [&](int e0, int experts, int rows) {
      Views gu{}, dn{};
      for (int i = 0; i < experts; ++i) { gu.v[2 * i] = view(e0 + i, 0); gu.v[2 * i + 1] = view(e0 + i, 2); dn.v[i] = view(e0 + i, 1); }
      kernel16<<<dim3(2304 / cols, (rows + 15) / 16, 2 * experts), cols * 4, stage_bytes>>>(a, sa, gu, rows, new_out, 16 * 2304, error);
      kernel8<<<dim3(5120 / cols, (rows + 15) / 16, experts), cols * 4, stage_bytes>>>(a, sa, dn, rows, new_out + 6 * 16 * 2304, 16 * 5120, error);
    };
    // exactness: compare every projection of 3-expert layers against small_mma
    int mismatches = 0, cases = 0;
    for (int rows : {1, 2, 4, 16})
      for (int e0 = 0; e0 + 3 <= blocks; e0 += 3) {
        CK(cudaMemset(new_out, 0x11, 16 * 5120 * 2 * 12));
        layer(e0, 3, rows);
        CK(cudaDeviceSynchronize());
        for (int i = 0; i < 3; ++i)
          for (int p : {0, 2, 1}) {
            View w = view(e0 + i, p);
            CK(cudaMemset(ref_out, 0x7f, 16 * 5120 * 2));
            small_mma<<<dim3((w.n + 31) / 32, (rows + 15) / 16), 128>>>(a, sa, w, rows, ref_out, error);
            CK(cudaDeviceSynchronize());
            const __nv_bfloat16* got = p == 1 ? new_out + 6 * 16 * 2304 + size_t(i) * 16 * 5120
                                              : new_out + size_t(2 * i + (p == 2)) * 16 * 2304;
            size_t bytes = size_t(rows) * w.n * 2;
            CK(cudaMemcpy(r.data(), ref_out, bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(n.data(), got, bytes, cudaMemcpyDeviceToHost));
            ++cases;
            mismatches += memcmp(r.data(), n.data(), bytes) != 0;
          }
      }
    total_mismatches += mismatches;
    for (int rows : {1, 4}) {
      float med[2];
      for (int variant = 0; variant < 2; ++variant) {
        std::vector<float> ms;
        for (int it = 0; it < 3 * (blocks / 3); ++it) {
          int e0 = (it % (blocks / 3)) * 3;
          CK(cudaEventRecord(t0));
          if (variant) layer(e0, 3, rows); else ref_layer(e0, 3, rows);
          CK(cudaEventRecord(t1));
          CK(cudaEventSynchronize(t1));
          float t;
          CK(cudaEventElapsedTime(&t, t0, t1));
          if (it >= blocks / 3) ms.push_back(t);
        }
        CK(cudaGetLastError());
        std::sort(ms.begin(), ms.end());
        med[variant] = ms[ms.size() / 2];
      }
      printf("%-22s rows=%d  3-expert layer: small_mma %.3f ms (%.0f GB/s)  new %.3f ms (%.0f GB/s)  x%.2f  exact %d/%d\n",
             name, rows, med[0], 3 * kBlock / (med[0] * 1e-3) / 1e9, med[1], 3 * kBlock / (med[1] * 1e-3) / 1e9,
             med[0] / med[1], cases - mismatches, cases);
    }
  };
#define SWEEP(C, S, ST) sweep(staged_mma<C, S, ST, 16>, staged_mma<C, S, ST, 8>, C, ST * Geometry<C, S>::stage, \
                              "cols" #C " steps" #S " stages" #ST)
  // smem for full K: cols * (2560 + 16) covers both shapes (W2 span is 1152)
  {
    unsigned* sink; CK(cudaMalloc(&sink, 64));
    int sms; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    for (int variant = 0; variant < 3; ++variant) {
      std::vector<float> ms;
      for (int it = 0; it < 3 * (blocks / 3); ++it) {
        const unsigned char* p = dev_block + size_t((it % (blocks / 3)) * 3) * kBlock;
        CK(cudaEventRecord(t0));
        if (variant == 0) read_ldg<<<sms * 8, 512>>>(reinterpret_cast<const uint4*>(p), 3 * kBlock / 16, sink);
        else if (variant == 1) read_cpasync<16><<<sms * 8, 256>>>(p, 3 * kBlock, sink);
        else read_cpasync<8><<<sms * 8, 256>>>(p, 3 * kBlock, sink);
        CK(cudaEventRecord(t1)); CK(cudaEventSynchronize(t1));
        float t; CK(cudaEventElapsedTime(&t, t0, t1)); if (it >= blocks / 3) ms.push_back(t);
      }
      std::sort(ms.begin(), ms.end()); float med = ms[ms.size() / 2];
      printf("raw read of a 3-expert layer (59.7 MB) via %-12s %.3f ms -> %.0f GB/s\n",
             variant == 0 ? "ldg.v4" : variant == 1 ? "cp.async16" : "cp.async8", med, 3 * kBlock / (med * 1e-3) / 1e9);
    }
  }



  auto gsweep = [&](auto k16, auto k8, int stage_bytes, const char* name) {
    // grouped kernels launch n/32 CTAs (4 per 128-column block), 128 threads
    CK(cudaFuncSetAttribute(k16, cudaFuncAttributeMaxDynamicSharedMemorySize, stage_bytes));
    CK(cudaFuncSetAttribute(k8, cudaFuncAttributeMaxDynamicSharedMemorySize, stage_bytes));
    int occ = 0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k16, 128, stage_bytes));
    auto layer = [&](int e0, int rows) {
      Views gu{}, dn{};
      for (int i = 0; i < 3; ++i) { gu.v[2 * i] = view(e0 + i, 0); gu.v[2 * i + 1] = view(e0 + i, 2); dn.v[i] = view(e0 + i, 1); }
      k16<<<dim3(2304 / 32, (rows + 15) / 16, 6), 128, stage_bytes>>>(a, sa, gu, rows, new_out, 16 * 2304, error);
      k8<<<dim3(5120 / 32, (rows + 15) / 16, 3), 128, stage_bytes>>>(a, sa, dn, rows, new_out + 6 * 16 * 2304, 16 * 5120, error);
    };
    int mismatches = 0, cases = 0;
    for (int rows : {1, 2, 4, 16})
      for (int e0 = 0; e0 + 3 <= blocks; e0 += 3) {
        CK(cudaMemset(new_out, 0x11, 16 * 5120 * 2 * 12));
        layer(e0, rows);
        CK(cudaDeviceSynchronize());
        for (int i = 0; i < 3; ++i)
          for (int p : {0, 2, 1}) {
            View w = view(e0 + i, p);
            CK(cudaMemset(ref_out, 0x7f, 16 * 5120 * 2));
            small_mma<<<dim3((w.n + 31) / 32, (rows + 15) / 16), 128>>>(a, sa, w, rows, ref_out, error);
            CK(cudaDeviceSynchronize());
            const __nv_bfloat16* got = p == 1 ? new_out + 6 * 16 * 2304 + size_t(i) * 16 * 5120
                                              : new_out + size_t(2 * i + (p == 2)) * 16 * 2304;
            size_t bytes = size_t(rows) * w.n * 2;
            CK(cudaMemcpy(r.data(), ref_out, bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(n.data(), got, bytes, cudaMemcpyDeviceToHost));
            ++cases; mismatches += memcmp(r.data(), n.data(), bytes) != 0;
          }
      }
    total_mismatches += mismatches;
    for (int rows : {1, 4}) {
      float med[2];
      for (int variant = 0; variant < 2; ++variant) {
        std::vector<float> ms;
        for (int it = 0; it < 3 * (blocks / 3); ++it) {
          int e0 = (it % (blocks / 3)) * 3;
          CK(cudaEventRecord(t0));
          if (variant) layer(e0, rows); else ref_layer(e0, 3, rows);
          CK(cudaEventRecord(t1)); CK(cudaEventSynchronize(t1));
          float t; CK(cudaEventElapsedTime(&t, t0, t1)); if (it >= blocks / 3) ms.push_back(t);
        }
        CK(cudaGetLastError());
        std::sort(ms.begin(), ms.end()); med[variant] = ms[ms.size() / 2];
      }
      printf("%-24s occ %d rows=%d  layer: small_mma %.3f ms (%.0f GB/s)  new %.3f ms (%.0f GB/s)  x%.2f  exact %d/%d\n",
             name, occ, rows, med[0], 3 * kBlock / (med[0] * 1e-3) / 1e9, med[1], 3 * kBlock / (med[1] * 1e-3) / 1e9,
             med[0] / med[1], cases - mismatches, cases);
    }
  };
#define GSWEEP(S, ST) gsweep(grouped_mma<S, ST, 16>, grouped_mma<S, ST, 8>, ST * GroupedGeometry<S>::stage, "grouped steps" #S " stages" #ST)
#define G2SWEEP(S, ST) gsweep(grouped2_mma<S, ST, 16>, grouped2_mma<S, ST, 8>, ST * Grouped2Geometry<S>::stage, "grouped2 steps" #S " stages" #ST)


  auto split = [&](auto k16, auto k8, int stage_bytes, const char* name) {
    CK(cudaFuncSetAttribute(k16, cudaFuncAttributeMaxDynamicSharedMemorySize, stage_bytes));
    CK(cudaFuncSetAttribute(k8, cudaFuncAttributeMaxDynamicSharedMemorySize, stage_bytes));
    cudaEvent_t tm; CK(cudaEventCreate(&tm));
    std::vector<float> g, d;
    for (int it = 0; it < 3 * (blocks / 3); ++it) {
      int e0 = (it % (blocks / 3)) * 3;
      Views gu{}, dn{};
      for (int i = 0; i < 3; ++i) { gu.v[2 * i] = view(e0 + i, 0); gu.v[2 * i + 1] = view(e0 + i, 2); dn.v[i] = view(e0 + i, 1); }
      CK(cudaEventRecord(t0));
      k16<<<dim3(2304 / 32, 1, 6), 128, stage_bytes>>>(a, sa, gu, 1, new_out, 16 * 2304, error);
      CK(cudaEventRecord(tm));
      k8<<<dim3(5120 / 32, 1, 3), 128, stage_bytes>>>(a, sa, dn, 1, new_out + 6 * 16 * 2304, 16 * 5120, error);
      CK(cudaEventRecord(t1)); CK(cudaEventSynchronize(t1));
      float x, y; CK(cudaEventElapsedTime(&x, t0, tm)); CK(cudaEventElapsedTime(&y, tm, t1));
      if (it >= blocks / 3) { g.push_back(x); d.push_back(y); }
    }
    CK(cudaGetLastError());
    std::sort(g.begin(), g.end()); std::sort(d.begin(), d.end());
    float gm = g[g.size() / 2], dm = d[d.size() / 2];
    printf("%-24s gate+up %.3f ms %.0f GB/s | down %.3f ms %.0f GB/s\n", name, gm, 6 * kProjection / (gm * 1e-3) / 1e9,
           dm, 3 * kProjection / (dm * 1e-3) / 1e9);
  };
  {
    auto k16 = grouped2_mma<16, 2, 17>; auto k8 = grouped2_mma<16, 2, 8>;
    const int sm = 2 * Grouped2Geometry<16>::stage;
    CK(cudaFuncSetAttribute(k16, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
    CK(cudaFuncSetAttribute(k8, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
    for (int mode = 0; mode < 3; ++mode) {
      std::vector<float> ms;
      for (int it = 0; it < 3 * (blocks / 3); ++it) {
        int e0 = (it % (blocks / 3)) * 3;
        CK(cudaEventRecord(t0));
        if (mode == 0) ref_layer(e0, 3, 1);
        else if (mode == 1) {           // new kernel, one projection per launch, production order
          for (int e = e0; e < e0 + 3; ++e) for (int p : {0, 2, 1}) {
            Views v{}; v.v[0] = view(e, p);
            if (p == 1) k8<<<dim3(5120 / 32, 1, 1), 128, sm>>>(a, sa, v, 1, new_out, 0, error);
            else k16<<<dim3(2304 / 32, 1, 1), 128, sm>>>(a, sa, v, 1, new_out, 0, error);
          }
        } else {                        // new kernel, batched: gate+up of 3 experts, then 3 downs
          Views gu{}, dn{};
          for (int i = 0; i < 3; ++i) { gu.v[2 * i] = view(e0 + i, 0); gu.v[2 * i + 1] = view(e0 + i, 2); dn.v[i] = view(e0 + i, 1); }
          k16<<<dim3(72, 1, 6), 128, sm>>>(a, sa, gu, 1, new_out, 16 * 2304, error);
          k8<<<dim3(160, 1, 3), 128, sm>>>(a, sa, dn, 1, new_out + 6 * 16 * 2304, 16 * 5120, error);
        }
        CK(cudaEventRecord(t1)); CK(cudaEventSynchronize(t1));
        float t; CK(cudaEventElapsedTime(&t, t0, t1)); if (it >= blocks / 3) ms.push_back(t);
      }
      CK(cudaGetLastError());
      std::sort(ms.begin(), ms.end()); float med = ms[ms.size() / 2];
      printf("ATTRIB %-40s %.3f ms  %.0f GB/s\n", mode == 0 ? "small_mma, 9 launches (production)" :
             mode == 1 ? "new kernel, 9 launches (same structure)" : "new kernel, 2 batched launches", med,
             3 * kBlock / (med * 1e-3) / 1e9);
    }
  }
  int mismatches = total_mismatches;
  return mismatches != 0;
}
