// GLM-5.3-Flash routed experts in NVFP4 (opt-in experiment, docs/plans/glm-red-snow-native.md): the ModelOpt FP8
// experts are requantized at load time and the MoE runs W4A16.
//
//   format     per tensor (an expert's gate rows, up rows, or down): global scale gs (FP32); per row and 16-value
//              block along K: block scale sb (E4M3); values q (E2M1, two per byte: low nibble = even k).
//              w[n][k] = q[n][k] * sb[n][k / 16] * gs
//   quantize   (from FP8 w8 with per-tensor weight_scale s8; in FP8 units, s8 folded into gs at the end)
//              amax = max |w8| over the tensor; g = amax / (6 * 448);  per block: sb = e4m3_rn(max|w8 block| / 6 / g)
//              q = e2m1_rn(w8 / (dec(sb) * g));  gs = g * s8
//   gate / up  y = bf16(sum_k x[k] * (q * sb)[n][k]) * gs ... : the MMA operands are FP16: x (BF16 -> FP16, exact in
//              FP16's normal range) and q * sb (exact: <= 5 significant bits, |.| in [2^-12, 2688]); FP32
//              accumulation. g = bf16(acc_g * gs_g), u = bf16(acc_u * gs_u), h = the clamped SwiGLU of fp8t.cu
//              (BF16 roundings), stored as FP16 (no activation quantization before down).
//   down       out[r][c] = sum over slots j: w_j[r] * gs_d(j) * sum_n h_j[r][n] * (q * sb)[c][n]   (FP32)
//
// Slots as fp8t.cu moe_rows (moe_prep: the union of the rows' routed experts, ascending, then the shared expert,
// stored as expert index `experts` of the NVFP4 arrays). Lane (gr, qd) of a warp streams bytes [32 qd, 32 qd + 32)
// of each 128-byte (256-value) chunk of its weight row plus that span's 4 block scales; MMA i of the chunk takes the
// lane's values 4i .. 4i + 3 (B: b0 = values 4i, 4i + 1, b1 = 4i + 2, 4i + 3; A likewise from the activations).
#include "mirage/backends/glm53_flash/pdl.cuh"
#include "mirage/backends/glm53_flash/fp4moe.h"
#include "mirage/backends/glm53_flash/fp8t.h"
#include "mirage/backends/glm53_flash/moe_gemm.h"
#include "moe_expert_loop.cuh"
#include "sm121_ptx.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <cstdlib>

namespace {

constexpr int kWarps = 4;
constexpr int kMaxSlots = 129;

using mirage::cuda_core::bf16r;
using mirage::cuda_core::ld_l2_u32;
using mirage::cuda_core::ld_l2_v4;
using mirage::cuda_core::mma_f16;
__device__ __forceinline__ uint4 load_stream(const void* p) { return mirage::cuda_core::ld_stream_v4<0>(p); }
__device__ __forceinline__ unsigned load_stream_u32(const void* p) { return mirage::cuda_core::ld_stream_u32(p); }

// Four E2M1 values (16 bits; byte 0 -> lo, byte 1 -> hi; in each byte the low nibble -> the low half) -> 2 FP16x2.
__device__ __forceinline__ void e2m1x4_to_f16x2(unsigned short v, unsigned& lo, unsigned& hi) {
  asm("{ .reg .b8 t, u; mov.b16 {t, u}, %2; cvt.rn.f16x2.e2m1x2 %0, t; cvt.rn.f16x2.e2m1x2 %1, u; }"
      : "=r"(lo), "=r"(hi) : "h"(v));
}

// Two E4M3 values (16 bits; low byte -> low half) -> FP16x2.
__device__ __forceinline__ unsigned e4m3x2_to_f16x2(unsigned two) {
  unsigned r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(static_cast<unsigned short>(two)));
  return r;
}

__device__ __forceinline__ unsigned hmul2u(unsigned a, unsigned b) {
  unsigned r;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ unsigned bf16x2_to_f16x2(unsigned v) {
  const float lo = __uint_as_float(v << 16), hi = __uint_as_float(v & 0xffff0000U);
  unsigned r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

// The lane's 64 activations of one chunk (BF16 at p) -> 32 FP16x2 (a[m] = values 2m, 2m + 1).
__device__ __forceinline__ void load_act64(const __nv_bfloat16* p, bool live, unsigned (&a)[32]) {
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (!live) { a[4 * t] = a[4 * t + 1] = a[4 * t + 2] = a[4 * t + 3] = 0u; continue; }
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(p + 8 * t));
    a[4 * t] = bf16x2_to_f16x2(raw.x);
    a[4 * t + 1] = bf16x2_to_f16x2(raw.y);
    a[4 * t + 2] = bf16x2_to_f16x2(raw.z);
    a[4 * t + 3] = bf16x2_to_f16x2(raw.w);
  }
}

__device__ __forceinline__ void load_h64(const __half* p, bool live, unsigned (&a)[32]) {
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (!live) { a[4 * t] = a[4 * t + 1] = a[4 * t + 2] = a[4 * t + 3] = 0u; continue; }
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(p + 8 * t));
    a[4 * t] = raw.x; a[4 * t + 1] = raw.y; a[4 * t + 2] = raw.z; a[4 * t + 3] = raw.w;
  }
}

// 16 MMAs over one lane chunk: weights w0 (bytes 0..15) / w1 (16..31), scales sc (4 E4M3 bytes, block = 16 values),
// activations a0 (row gr) / a1 (row gr + 8, Hi only).
template <bool Hi>
__device__ __forceinline__ void chunk16(float (&acc)[4], const uint4 w0, const uint4 w1, unsigned sc,
                                        const unsigned (&a0)[32], const unsigned (&a1)[32]) {
  const unsigned s01 = e4m3x2_to_f16x2(sc & 0xffffU), s23 = e4m3x2_to_f16x2(sc >> 16);
  const unsigned sb[4] = {__byte_perm(s01, 0, 0x1010), __byte_perm(s01, 0, 0x3232), __byte_perm(s23, 0, 0x1010),
                          __byte_perm(s23, 0, 0x3232)};
  const unsigned ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    unsigned b0, b1;
    e2m1x4_to_f16x2(static_cast<unsigned short>(ww[i / 2] >> (16 * (i % 2))), b0, b1);
    b0 = hmul2u(b0, sb[i / 4]);
    b1 = hmul2u(b1, sb[i / 4]);
    mma_f16(acc, a0[2 * i], Hi ? a1[2 * i] : 0u, a0[2 * i + 1], Hi ? a1[2 * i + 1] : 0u, b0, b1);
  }
}

struct Fp4Slot {
  const std::uint8_t *q, *s;
  float gs_a, gs_b;  // gate_up: gate, up; down: down, -
};

template <bool Hi>
__global__ void __launch_bounds__(kWarps * 32) fp4_gate_up_rows(
    const __nv_bfloat16* __restrict__ x, int rows, const int* __restrict__ slot_expert, const int* __restrict__ nslots,
    const std::uint8_t* __restrict__ q_gu, const std::uint8_t* __restrict__ s_gu, const float* __restrict__ gs,
    int experts, int inter, int hidden, float limit, __half* __restrict__ h_out) {
  glm53_pdl::wait();
  // slots last to first: the shared expert (the last slot, whose weights an L2 prefetch may hold) runs first; each
  // slot's h is independent of the others
  const int j = *nslots - 1 - static_cast<int>(blockIdx.y);
  if (j < 0) return;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n0 = (blockIdx.x * kWarps + warp) * 8;
  if (n0 >= inter) return;
  int e = slot_expert[j];
  if (e < 0) e = experts;  // the shared expert's slot
  const int gr = lane / 4, qd = lane % 4;
  const long long qrow = hidden / 2, srow = hidden / 16;
  const std::uint8_t* qe = q_gu + static_cast<long long>(e) * 2 * inter * qrow;
  const std::uint8_t* se = s_gu + static_cast<long long>(e) * 2 * inter * srow;
  const std::uint8_t* gq = qe + (n0 + gr) * qrow + 32 * qd;
  const std::uint8_t* uq = qe + (inter + n0 + gr) * qrow + 32 * qd;
  const std::uint8_t* gs_p = se + (n0 + gr) * srow + 4 * qd;
  const std::uint8_t* us_p = se + (inter + n0 + gr) * srow + 4 * qd;
  const float gsg = gs[e], gsu = gs[(experts + 1) + e];
  const bool live0 = gr < rows, live1 = Hi && gr + 8 < rows;
  const __nv_bfloat16* x0 = x + static_cast<long long>(live0 ? gr : 0) * hidden + 64 * qd;
  const __nv_bfloat16* x1 = x + static_cast<long long>(live1 ? gr + 8 : 0) * hidden + 64 * qd;
  float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f}, au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  unsigned a0[32], a1[32];
  if constexpr (!Hi) {
#pragma unroll
    for (int i = 0; i < 32; ++i) a1[i] = 0u;
  }
  uint4 g0 = load_stream(gq), g1 = load_stream(gq + 16), u0 = load_stream(uq), u1 = load_stream(uq + 16);
  unsigned gsc = load_stream_u32(gs_p), usc = load_stream_u32(us_p);
  for (int c = 0; c < hidden; c += 256) {  // chunk: 256 values = 128 bytes per row; the next chunk's loads in flight
    const uint4 cg0 = g0, cg1 = g1, cu0 = u0, cu1 = u1;
    const unsigned cgs = gsc, cus = usc;
    if (c + 256 < hidden) {
      const int nb = (c + 256) / 2, ns = (c + 256) / 16;
      g0 = load_stream(gq + nb); g1 = load_stream(gq + nb + 16);
      u0 = load_stream(uq + nb); u1 = load_stream(uq + nb + 16);
      gsc = load_stream_u32(gs_p + ns); usc = load_stream_u32(us_p + ns);
    }
    load_act64(x0 + c, live0, a0);
    if constexpr (Hi) load_act64(x1 + c, live1, a1);
    chunk16<Hi>(ag, cg0, cg1, cgs, a0, a1);
    chunk16<Hi>(au, cu0, cu1, cus, a0, a1);
  }
#pragma unroll
  for (int half = 0; half < (Hi ? 2 : 1); ++half) {
    const int r = gr + 8 * half;
    if (r >= rows) continue;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const float g = fminf(bf16r(ag[2 * half + t] * gsg), limit);
      const float u = fminf(fmaxf(bf16r(au[2 * half + t] * gsu), -limit), limit);
      const float h = bf16r(bf16r(g / (1.0f + expf(-g))) * u);
      h_out[(static_cast<long long>(j) * 16 + r) * inter + n0 + 2 * qd + t] = __float2half_rn(h);
    }
  }
}

// The staged twin of fp4_gate_up_rows (MIRAGE_GLM53_MOE_SMEM, default on; fp8t.h mirage_glm53_moe_set_staged). The
// four warps of a CTA share one slot, so each converted the same activations: here the CTA converts each 256-value
// chunk once into shared memory and every lane reads back the FP16x2 words load_act64 gave it. Entry (r, u) holds row
// r's values c + 8 u .. c + 8 u + 7 (u = 0 .. 31) as 4 words, made by load_act64's own conversion; lane (gr, qd) takes
// entries (gr, 8 qd + t) and (gr + 8, 8 qd + t), t = 0 .. 7: the registers of the unstaged kernel, so the same chunk16
// MMAs and the same h. Rows past `rows` hold zeros, as the unstaged kernel's dead rows. The entry index is swizzled
// (bits 0..2 of u by row parity and u >> 3) so a warp's 16-byte reads and writes are free of bank conflicts.
__device__ __forceinline__ int fp4_stage_slot(int r, int u) { return r * 32 + (u ^ (((r & 1) << 2) | (u >> 3))); }

// A staged row: below `rows` and not masked off (row_mask: the joint step's live rows, nullptr: every row). A masked
// row stages zeros, as a row past `rows`: its MMA rows are zeros, nothing of another row changes.
__device__ __forceinline__ bool fp4_stage_row(int r, int rows, const int* __restrict__ row_mask) {
  return r < rows && (row_mask == nullptr || row_mask[r] != 0);
}

template <bool Hi>
__device__ __forceinline__ void fp4_stage_load(const __nv_bfloat16* __restrict__ x, int rows, int hidden, int c,
                                               uint4 (&raw)[Hi ? 4 : 2], const int* __restrict__ row_mask) {
#pragma unroll
  for (int i = 0; i < (Hi ? 4 : 2); ++i) {
    const int k = static_cast<int>(threadIdx.x) + kWarps * 32 * i, r = k >> 5, u = k & 31;
    raw[i] = fp4_stage_row(r, rows, row_mask)
                 ? __ldg(reinterpret_cast<const uint4*>(x + static_cast<long long>(r) * hidden + c + 8 * u))
                 : make_uint4(0, 0, 0, 0);
  }
}

template <bool Hi>
__device__ __forceinline__ void fp4_stage_store(uint4* __restrict__ xs, int rows, const uint4 (&raw)[Hi ? 4 : 2],
                                                const int* __restrict__ row_mask) {
#pragma unroll
  for (int i = 0; i < (Hi ? 4 : 2); ++i) {
    const int k = static_cast<int>(threadIdx.x) + kWarps * 32 * i, r = k >> 5, u = k & 31;
    uint4 e = make_uint4(0, 0, 0, 0);
    if (fp4_stage_row(r, rows, row_mask)) {  // load_act64's conversion
      e.x = bf16x2_to_f16x2(raw[i].x);
      e.y = bf16x2_to_f16x2(raw[i].y);
      e.z = bf16x2_to_f16x2(raw[i].z);
      e.w = bf16x2_to_f16x2(raw[i].w);
    }
    xs[fp4_stage_slot(r, u)] = e;
  }
}

template <bool Hi>
__global__ void __launch_bounds__(kWarps * 32) fp4_gate_up_rows_staged(
    const __nv_bfloat16* __restrict__ x, int rows, const int* __restrict__ slot_expert, const int* __restrict__ nslots,
    const std::uint8_t* __restrict__ q_gu, const std::uint8_t* __restrict__ s_gu, const float* __restrict__ gs,
    int experts, int inter, int hidden, float limit, __half* __restrict__ h_out,
    const int* __restrict__ row_mask = nullptr) {
  glm53_pdl::wait();
  // slots last to first, as fp4_gate_up_rows; the whole CTA returns or none
  const int j = *nslots - 1 - static_cast<int>(blockIdx.y);
  if (j < 0) return;
  __shared__ uint4 xs[2][(Hi ? 16 : 8) * 32];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n0 = (blockIdx.x * kWarps + warp) * 8;
  const bool active = n0 < inter;  // a warp past inter still stages (every thread reaches the barriers)
  int e = slot_expert[j];
  if (e < 0) e = experts;  // the shared expert's slot
  const int gr = lane / 4, qd = lane % 4;
  const int nr = active ? n0 : 0;
  const long long qrow = hidden / 2, srow = hidden / 16;
  const std::uint8_t* qe = q_gu + static_cast<long long>(e) * 2 * inter * qrow;
  const std::uint8_t* se = s_gu + static_cast<long long>(e) * 2 * inter * srow;
  const std::uint8_t* gq = qe + (nr + gr) * qrow + 32 * qd;
  const std::uint8_t* uq = qe + (inter + nr + gr) * qrow + 32 * qd;
  const std::uint8_t* gs_p = se + (nr + gr) * srow + 4 * qd;
  const std::uint8_t* us_p = se + (inter + nr + gr) * srow + 4 * qd;
  const float gsg = gs[e], gsu = gs[(experts + 1) + e];
  float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f}, au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  unsigned a0[32], a1[32];
  if constexpr (!Hi) {
#pragma unroll
    for (int i = 0; i < 32; ++i) a1[i] = 0u;
  }
  uint4 raw[Hi ? 4 : 2];
  fp4_stage_load<Hi>(x, rows, hidden, 0, raw, row_mask);
  fp4_stage_store<Hi>(xs[0], rows, raw, row_mask);
  uint4 g0 = make_uint4(0, 0, 0, 0), g1 = g0, u0 = g0, u1 = g0;
  unsigned gsc = 0, usc = 0;
  if (active) {
    g0 = load_stream(gq); g1 = load_stream(gq + 16); u0 = load_stream(uq); u1 = load_stream(uq + 16);
    gsc = load_stream_u32(gs_p); usc = load_stream_u32(us_p);
  }
  __syncthreads();
  for (int c = 0, b = 0; c < hidden; c += 256, b ^= 1) {  // chunk: 256 values = 128 bytes per row; next loads in flight
    const bool more = c + 256 < hidden;
    const uint4 cg0 = g0, cg1 = g1, cu0 = u0, cu1 = u1;
    const unsigned cgs = gsc, cus = usc;
    if (active && more) {
      const int nb = (c + 256) / 2, ns = (c + 256) / 16;
      g0 = load_stream(gq + nb); g1 = load_stream(gq + nb + 16);
      u0 = load_stream(uq + nb); u1 = load_stream(uq + nb + 16);
      gsc = load_stream_u32(gs_p + ns); usc = load_stream_u32(us_p + ns);
    }
    if (more) fp4_stage_load<Hi>(x, rows, hidden, c + 256, raw, row_mask);
    if (active) {
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        const uint4 v0 = xs[b][fp4_stage_slot(gr, 8 * qd + t)];
        a0[4 * t] = v0.x; a0[4 * t + 1] = v0.y; a0[4 * t + 2] = v0.z; a0[4 * t + 3] = v0.w;
        if constexpr (Hi) {
          const uint4 v1 = xs[b][fp4_stage_slot(gr + 8, 8 * qd + t)];
          a1[4 * t] = v1.x; a1[4 * t + 1] = v1.y; a1[4 * t + 2] = v1.z; a1[4 * t + 3] = v1.w;
        }
      }
      chunk16<Hi>(ag, cg0, cg1, cgs, a0, a1);
      chunk16<Hi>(au, cu0, cu1, cus, a0, a1);
    }
    if (more) fp4_stage_store<Hi>(xs[b ^ 1], rows, raw, row_mask);
    __syncthreads();
  }
  if (!active) return;
#pragma unroll
  for (int half = 0; half < (Hi ? 2 : 1); ++half) {
    const int r = gr + 8 * half;
    if (r >= rows) continue;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const float g = fminf(bf16r(ag[2 * half + t] * gsg), limit);
      const float u = fminf(fmaxf(bf16r(au[2 * half + t] * gsu), -limit), limit);
      const float h = bf16r(bf16r(g / (1.0f + expf(-g))) * u);
      h_out[(static_cast<long long>(j) * 16 + r) * inter + n0 + 2 * qd + t] = __float2half_rn(h);
    }
  }
}

template <bool Hi>
__global__ void __launch_bounds__(kWarps * 32) fp4_down_rows(
    const __half* __restrict__ h, int rows, const int* __restrict__ slot_expert, const float* __restrict__ slot_w,
    const int* __restrict__ nslots, const std::uint8_t* __restrict__ q_dn, const std::uint8_t* __restrict__ s_dn,
    const float* __restrict__ gs, int experts, int inter, int hidden, float* __restrict__ out) {
  glm53_pdl::wait();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c0 = (blockIdx.x * kWarps + warp) * 8;
  if (c0 >= hidden) return;
  const int gr = lane / 4, qd = lane % 4;
  const bool live0 = gr < rows, live1 = Hi && gr + 8 < rows;
  const long long qrow = inter / 2, srow = inter / 16;
  float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  unsigned a0[32], a1[32];
  if constexpr (!Hi) {
#pragma unroll
    for (int i = 0; i < 32; ++i) a1[i] = 0u;
  }
  const int ns = *nslots;
  for (int j = 0; j < ns; ++j) {
    int e = slot_expert[j];
    if (e < 0) e = experts;
    const std::uint8_t* wq = q_dn + (static_cast<long long>(e) * hidden + c0 + gr) * qrow + 32 * qd;
    const std::uint8_t* ws = s_dn + (static_cast<long long>(e) * hidden + c0 + gr) * srow + 4 * qd;
    const __half* h0 = h + (static_cast<long long>(j) * 16 + (live0 ? gr : 0)) * inter + 64 * qd;
    const __half* h1 = h + (static_cast<long long>(j) * 16 + (live1 ? gr + 8 : 0)) * inter + 64 * qd;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int c = 0;
    for (; c + 512 <= inter; c += 512) {  // two chunks in flight
      const uint4 w0 = load_stream(wq + c / 2), w1 = load_stream(wq + c / 2 + 16);
      const uint4 w2 = load_stream(wq + c / 2 + 128), w3 = load_stream(wq + c / 2 + 144);
      const unsigned s0 = load_stream_u32(ws + c / 16), s1 = load_stream_u32(ws + c / 16 + 16);
      load_h64(h0 + c, live0, a0);
      if constexpr (Hi) load_h64(h1 + c, live1, a1);
      chunk16<Hi>(acc, w0, w1, s0, a0, a1);
      load_h64(h0 + c + 256, live0, a0);
      if constexpr (Hi) load_h64(h1 + c + 256, live1, a1);
      chunk16<Hi>(acc, w2, w3, s1, a0, a1);
    }
    for (; c < inter; c += 256) {
      const uint4 w0 = load_stream(wq + c / 2), w1 = load_stream(wq + c / 2 + 16);
      const unsigned s0 = load_stream_u32(ws + c / 16);
      load_h64(h0 + c, live0, a0);
      if constexpr (Hi) load_h64(h1 + c, live1, a1);
      chunk16<Hi>(acc, w0, w1, s0, a0, a1);
    }
    const float gd = gs[2 * (experts + 1) + e];
    const float w0 = live0 ? slot_w[j * 16 + gr] : 0.0f, w1 = live1 ? slot_w[j * 16 + gr + 8] : 0.0f;
    total[0] = fmaf(acc[0], gd * w0, total[0]);
    total[1] = fmaf(acc[1], gd * w0, total[1]);
    total[2] = fmaf(acc[2], gd * w1, total[2]);
    total[3] = fmaf(acc[3], gd * w1, total[3]);
  }
  const int col = c0 + 2 * qd;
  if (live0) { out[static_cast<long long>(gr) * hidden + col] = total[0]; out[static_cast<long long>(gr) * hidden + col + 1] = total[1]; }
  if (live1) { out[static_cast<long long>(gr + 8) * hidden + col] = total[2]; out[static_cast<long long>(gr + 8) * hidden + col + 1] = total[3]; }
}

// fp4_down_rows' twin (MIRAGE_GLM53_MOE_DOWN2, default on): the same per-row arithmetic, two changes.
// - row_mask (the joint step's live rows; nullptr: every row < rows): a masked row loads no h (its MMA rows are zeros)
//   and writes 0, which is what fp4_down_rows writes for such a row (its slot weights are all 0 and its h is finite).
// - The next slot's first weights and scales are loaded before the current slot's MMAs, so a slot's weight latency
//   overlaps the previous slot's work. Per slot the chunks run in the same order (c = 0, 256, 512, ...): the same
//   chunk16 chain from a zero accumulator, the same fmaf(acc, gs_down * w, total) over the slots in order.
template <bool Hi>
__global__ void __launch_bounds__(kWarps * 32, 2) fp4_down_rows2(
    const __half* __restrict__ h, int rows, const int* __restrict__ slot_expert, const float* __restrict__ slot_w,
    const int* __restrict__ nslots, const std::uint8_t* __restrict__ q_dn, const std::uint8_t* __restrict__ s_dn,
    const float* __restrict__ gs, int experts, int inter, int hidden, float* __restrict__ out,
    const int* __restrict__ row_mask) {
  glm53_pdl::wait();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c0 = (blockIdx.x * kWarps + warp) * 8;
  if (c0 >= hidden) return;
  const int gr = lane / 4, qd = lane % 4;
  const bool in0 = gr < rows, in1 = Hi && gr + 8 < rows;  // the rows written
  const bool live0 = in0 && (row_mask == nullptr || row_mask[gr] != 0);
  const bool live1 = in1 && (row_mask == nullptr || row_mask[gr + 8] != 0);
  const long long qrow = inter / 2, srow = inter / 16;
  const bool two = inter >= 512;  // the first group of a slot: one 512-value group (else one 256-value chunk)
  float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  unsigned a0[32], a1[32];
  if constexpr (!Hi) {
#pragma unroll
    for (int i = 0; i < 32; ++i) a1[i] = 0u;
  }
  const int ns = *nslots;
  auto expert_of = [&](int j) {
    const int e = slot_expert[j];
    return e < 0 ? experts : e;
  };
  // slot 0's first group in flight
  int e = ns > 0 ? expert_of(0) : 0;
  const std::uint8_t* wq = q_dn + (static_cast<long long>(e) * hidden + c0 + gr) * qrow + 32 * qd;
  const std::uint8_t* ws = s_dn + (static_cast<long long>(e) * hidden + c0 + gr) * srow + 4 * qd;
  uint4 p0 = make_uint4(0, 0, 0, 0), p1 = p0, p2 = p0, p3 = p0;
  unsigned ps0 = 0, ps1 = 0;
  if (ns > 0) {
    p0 = load_stream(wq); p1 = load_stream(wq + 16); ps0 = load_stream_u32(ws);
    if (two) { p2 = load_stream(wq + 128); p3 = load_stream(wq + 144); ps1 = load_stream_u32(ws + 16); }
  }
  for (int j = 0; j < ns; ++j) {
    const uint4 w0 = p0, w1 = p1, w2 = p2, w3 = p3;
    const unsigned s0 = ps0, s1 = ps1;
    const int ej = e;
    const std::uint8_t* const wqj = wq;
    const std::uint8_t* const wsj = ws;
    if (j + 1 < ns) {  // the next slot's first group
      e = expert_of(j + 1);
      wq = q_dn + (static_cast<long long>(e) * hidden + c0 + gr) * qrow + 32 * qd;
      ws = s_dn + (static_cast<long long>(e) * hidden + c0 + gr) * srow + 4 * qd;
      p0 = load_stream(wq); p1 = load_stream(wq + 16); ps0 = load_stream_u32(ws);
      if (two) { p2 = load_stream(wq + 128); p3 = load_stream(wq + 144); ps1 = load_stream_u32(ws + 16); }
    }
    const __half* h0 = h + (static_cast<long long>(j) * 16 + (live0 ? gr : 0)) * inter + 64 * qd;
    const __half* h1 = h + (static_cast<long long>(j) * 16 + (live1 ? gr + 8 : 0)) * inter + 64 * qd;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int c;
    if (two) {
      load_h64(h0, live0, a0);
      if constexpr (Hi) load_h64(h1, live1, a1);
      chunk16<Hi>(acc, w0, w1, s0, a0, a1);
      load_h64(h0 + 256, live0, a0);
      if constexpr (Hi) load_h64(h1 + 256, live1, a1);
      chunk16<Hi>(acc, w2, w3, s1, a0, a1);
      c = 512;
    } else {
      load_h64(h0, live0, a0);
      if constexpr (Hi) load_h64(h1, live1, a1);
      chunk16<Hi>(acc, w0, w1, s0, a0, a1);
      c = 256;
    }
    for (; c + 512 <= inter; c += 512) {  // the rest of the slot as fp4_down_rows: two chunks in flight
      const uint4 x0 = load_stream(wqj + c / 2), x1 = load_stream(wqj + c / 2 + 16);
      const uint4 x2 = load_stream(wqj + c / 2 + 128), x3 = load_stream(wqj + c / 2 + 144);
      const unsigned t0 = load_stream_u32(wsj + c / 16), t1 = load_stream_u32(wsj + c / 16 + 16);
      load_h64(h0 + c, live0, a0);
      if constexpr (Hi) load_h64(h1 + c, live1, a1);
      chunk16<Hi>(acc, x0, x1, t0, a0, a1);
      load_h64(h0 + c + 256, live0, a0);
      if constexpr (Hi) load_h64(h1 + c + 256, live1, a1);
      chunk16<Hi>(acc, x2, x3, t1, a0, a1);
    }
    for (; c < inter; c += 256) {
      const uint4 x0 = load_stream(wqj + c / 2), x1 = load_stream(wqj + c / 2 + 16);
      const unsigned t0 = load_stream_u32(wsj + c / 16);
      load_h64(h0 + c, live0, a0);
      if constexpr (Hi) load_h64(h1 + c, live1, a1);
      chunk16<Hi>(acc, x0, x1, t0, a0, a1);
    }
    const float gd = gs[2 * (experts + 1) + ej];
    const float v0 = live0 ? slot_w[j * 16 + gr] : 0.0f, v1 = live1 ? slot_w[j * 16 + gr + 8] : 0.0f;
    total[0] = fmaf(acc[0], gd * v0, total[0]);
    total[1] = fmaf(acc[1], gd * v0, total[1]);
    total[2] = fmaf(acc[2], gd * v1, total[2]);
    total[3] = fmaf(acc[3], gd * v1, total[3]);
  }
  const int col = c0 + 2 * qd;
  if (in0) { out[static_cast<long long>(gr) * hidden + col] = total[0]; out[static_cast<long long>(gr) * hidden + col + 1] = total[1]; }
  if (in1) { out[static_cast<long long>(gr + 8) * hidden + col] = total[2]; out[static_cast<long long>(gr + 8) * hidden + col + 1] = total[3]; }
}

// ------------------------------------------------------------------------------- grouped GEMM (prefill chunks)
// The NVFP4 twin of moe_gemm.cu (the layout: mirage_glm53_moe_gemm_prep_fp4). Group g = 16 rows of one expert's
// gathered chunk tokens (perm_token[g * 16 + r], -1 = padding); the routed groups ascending by expert id, then the
// shared expert's (group_expert -1 -> NVFP4 index `experts`). The two kernels below are fp4_gate_up_rows<true> /
// fp4_down_rows<true> with only the row source changed: a span's contiguous rows -> the group's gathered tokens (MMA
// row r of group g holds token perm_token[g * 16 + r]). Per (token, expert) everything else is the same: the same
// chunk16 MMA chain over K in ascending chunks (B = E2M1 * the E4M3 block scale in FP16, exact; A = the token's
// activations or h in FP16), the same SwiGLU roundings and FP16 h, the same down chain from a zero accumulator. An
// mma.sync output row depends only on its own A row (fp4_test: R-row call == one-row calls, bitwise), so each
// (token, expert) accumulator is the same bytes however the tokens are batched. The down writes that raw FP32
// accumulator; mirage_glm53_moe_gemm_combine then replays fp4_down_rows' fmaf(acc, gs_down * w, total) over the
// token's own experts in ascending id, shared last (the span's other union slots have w = 0: exact fmaf no-ops).
__global__ void __launch_bounds__(kWarps * 32) fp4_gate_up_groups(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ group_expert, const int* __restrict__ perm_token,
    const int* __restrict__ ngroups, const std::uint8_t* __restrict__ q_gu, const std::uint8_t* __restrict__ s_gu,
    const float* __restrict__ gs, int experts, int inter, int hidden, float limit, __half* __restrict__ h_out) {
  glm53_pdl::wait();
  const int grp = blockIdx.y;
  if (grp >= ngroups[0]) return;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n0 = (blockIdx.x * kWarps + warp) * 8;
  if (n0 >= inter) return;
  int e = group_expert[grp];
  if (e < 0) e = experts;  // the shared expert's groups
  const int gr = lane / 4, qd = lane % 4;
  const long long qrow = hidden / 2, srow = hidden / 16;
  const std::uint8_t* qe = q_gu + static_cast<long long>(e) * 2 * inter * qrow;
  const std::uint8_t* se = s_gu + static_cast<long long>(e) * 2 * inter * srow;
  const std::uint8_t* gq = qe + (n0 + gr) * qrow + 32 * qd;
  const std::uint8_t* uq = qe + (inter + n0 + gr) * qrow + 32 * qd;
  const std::uint8_t* gs_p = se + (n0 + gr) * srow + 4 * qd;
  const std::uint8_t* us_p = se + (inter + n0 + gr) * srow + 4 * qd;
  const float gsg = gs[e], gsu = gs[(experts + 1) + e];
  const int tok0 = perm_token[grp * 16 + gr], tok1 = perm_token[grp * 16 + gr + 8];
  const bool live0 = tok0 >= 0, live1 = tok1 >= 0;
  const __nv_bfloat16* x0 = x + static_cast<long long>(live0 ? tok0 : 0) * hidden + 64 * qd;
  const __nv_bfloat16* x1 = x + static_cast<long long>(live1 ? tok1 : 0) * hidden + 64 * qd;
  float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f}, au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  unsigned a0[32], a1[32];
  uint4 g0 = load_stream(gq), g1 = load_stream(gq + 16), u0 = load_stream(uq), u1 = load_stream(uq + 16);
  unsigned gsc = load_stream_u32(gs_p), usc = load_stream_u32(us_p);
  for (int c = 0; c < hidden; c += 256) {  // as fp4_gate_up_rows: chunk c's MMAs, the next chunk's loads in flight
    const uint4 cg0 = g0, cg1 = g1, cu0 = u0, cu1 = u1;
    const unsigned cgs = gsc, cus = usc;
    if (c + 256 < hidden) {
      const int nb = (c + 256) / 2, ns = (c + 256) / 16;
      g0 = load_stream(gq + nb); g1 = load_stream(gq + nb + 16);
      u0 = load_stream(uq + nb); u1 = load_stream(uq + nb + 16);
      gsc = load_stream_u32(gs_p + ns); usc = load_stream_u32(us_p + ns);
    }
    load_act64(x0 + c, live0, a0);
    load_act64(x1 + c, live1, a1);
    chunk16<true>(ag, cg0, cg1, cgs, a0, a1);
    chunk16<true>(au, cu0, cu1, cus, a0, a1);
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    if (!(half ? live1 : live0)) continue;
    const int r = gr + 8 * half;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const float g = fminf(bf16r(ag[2 * half + t] * gsg), limit);
      const float u = fminf(fmaxf(bf16r(au[2 * half + t] * gsu), -limit), limit);
      const float h = bf16r(bf16r(g / (1.0f + expf(-g))) * u);
      h_out[(static_cast<long long>(grp) * 16 + r) * inter + n0 + 2 * qd + t] = __float2half_rn(h);
    }
  }
}

// fp4_down_rows' per-slot accumulation for one group's expert alone, writing the raw FP32 accumulator (no gs_down, no
// routing weight, no cross-expert sum): acc_out[(g * 16 + r) * hidden + col] = sum_n h[g * 16 + r][n] * w_down[col][n].
__global__ void __launch_bounds__(kWarps * 32) fp4_down_groups(
    const __half* __restrict__ h, const int* __restrict__ group_expert, const int* __restrict__ perm_token,
    const int* __restrict__ ngroups, const std::uint8_t* __restrict__ q_dn, const std::uint8_t* __restrict__ s_dn,
    int experts, int inter, int hidden, float* __restrict__ acc_out) {
  glm53_pdl::wait();
  const int grp = blockIdx.y;
  if (grp >= ngroups[0]) return;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c0 = (blockIdx.x * kWarps + warp) * 8;
  if (c0 >= hidden) return;
  int e = group_expert[grp];
  if (e < 0) e = experts;
  const int gr = lane / 4, qd = lane % 4;
  const bool live0 = perm_token[grp * 16 + gr] >= 0, live1 = perm_token[grp * 16 + gr + 8] >= 0;
  const long long qrow = inter / 2, srow = inter / 16;
  unsigned a0[32], a1[32];
  const std::uint8_t* wq = q_dn + (static_cast<long long>(e) * hidden + c0 + gr) * qrow + 32 * qd;
  const std::uint8_t* ws = s_dn + (static_cast<long long>(e) * hidden + c0 + gr) * srow + 4 * qd;
  const __half* h0 = h + (static_cast<long long>(grp) * 16 + (live0 ? gr : 0)) * inter + 64 * qd;
  const __half* h1 = h + (static_cast<long long>(grp) * 16 + (live1 ? gr + 8 : 0)) * inter + 64 * qd;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int c = 0;
  for (; c + 512 <= inter; c += 512) {  // as fp4_down_rows: two chunks in flight
    const uint4 w0 = load_stream(wq + c / 2), w1 = load_stream(wq + c / 2 + 16);
    const uint4 w2 = load_stream(wq + c / 2 + 128), w3 = load_stream(wq + c / 2 + 144);
    const unsigned s0 = load_stream_u32(ws + c / 16), s1 = load_stream_u32(ws + c / 16 + 16);
    load_h64(h0 + c, live0, a0);
    load_h64(h1 + c, live1, a1);
    chunk16<true>(acc, w0, w1, s0, a0, a1);
    load_h64(h0 + c + 256, live0, a0);
    load_h64(h1 + c + 256, live1, a1);
    chunk16<true>(acc, w2, w3, s1, a0, a1);
  }
  for (; c < inter; c += 256) {
    const uint4 w0 = load_stream(wq + c / 2), w1 = load_stream(wq + c / 2 + 16);
    const unsigned s0 = load_stream_u32(ws + c / 16);
    load_h64(h0 + c, live0, a0);
    load_h64(h1 + c, live1, a1);
    chunk16<true>(acc, w0, w1, s0, a0, a1);
  }
  const int col = c0 + 2 * qd;
  const long long r0 = (static_cast<long long>(grp) * 16 + gr) * hidden;
  const long long r1 = (static_cast<long long>(grp) * 16 + gr + 8) * hidden;
  if (live0) { acc_out[r0 + col] = acc[0]; acc_out[r0 + col + 1] = acc[1]; }
  if (live1) { acc_out[r1 + col] = acc[2]; acc_out[r1 + col + 1] = acc[3]; }
}

// Phase B L2-resident NVFP4 expert-loop grouped kernels (cuda_core/moe_expert_loop.cuh):
// Load NVFP4 weights & block scales ONCE per BG=4 groups via L2-cached loads AND dequantize E2M1 -> FP16x2 ONCE
// per MMA step across all BG groups in registers (0 spills, exact per-(token, expert) MMA order).
constexpr int kFp4EloopMaxGrp = 16;

template <int BG>
__global__ void __launch_bounds__(kWarps * 32) fp4_gate_up_eloop(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ group_expert, const int* __restrict__ perm_token,
    const int* __restrict__ ngroups, const std::uint8_t* __restrict__ q_gu, const std::uint8_t* __restrict__ s_gu,
    const float* __restrict__ gs, int experts, int inter, int hidden, float limit, __half* __restrict__ h_out) {
  glm53_pdl::wait();
  mirage::cuda_core::MoeExpertTile tile{};
  if (!mirage::cuda_core::moe_elect_expert_tile(static_cast<int>(blockIdx.y), group_expert, ngroups, kFp4EloopMaxGrp,
                                                tile))
    return;
  __shared__ uint4 xs[BG][16 * 32];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n0 = (blockIdx.x * kWarps + warp) * 8;
  const bool active = n0 < inter;
  const int e = tile.expert < 0 ? experts : tile.expert;
  const int gr = lane / 4, qd = lane % 4;
  const int nr = active ? n0 : 0;
  const long long qrow = hidden / 2, srow = hidden / 16;
  const std::uint8_t* qe = q_gu + static_cast<long long>(e) * 2 * inter * qrow;
  const std::uint8_t* se = s_gu + static_cast<long long>(e) * 2 * inter * srow;
  const std::uint8_t* gq = qe + (nr + gr) * qrow + 32 * qd;
  const std::uint8_t* uq = qe + (inter + nr + gr) * qrow + 32 * qd;
  const std::uint8_t* gs_p = se + (nr + gr) * srow + 4 * qd;
  const std::uint8_t* us_p = se + (inter + nr + gr) * srow + 4 * qd;
  const float gsg = gs[e], gsu = gs[(experts + 1) + e];
  for (int g0 = tile.g_start; g0 < tile.g_end; g0 += BG) {
    const int ng = (tile.g_end - g0 < BG) ? (tile.g_end - g0) : BG;
    unsigned live_mask = 0u;
#pragma unroll
    for (int b = 0; b < BG; ++b) {
      if (b < ng) {
        const int g = g0 + b;
        if (perm_token[g * 16 + gr] >= 0) live_mask |= (1u << b);
        if (perm_token[g * 16 + gr + 8] >= 0) live_mask |= (1u << (BG + b));
      }
    }
    float ag[BG][4], au[BG][4];
#pragma unroll
    for (int b = 0; b < BG; ++b) {
      ag[b][0] = ag[b][1] = ag[b][2] = ag[b][3] = 0.0f;
      au[b][0] = au[b][1] = au[b][2] = au[b][3] = 0.0f;
    }
    for (int c = 0; c < hidden; c += 256) {
      uint4 g0v = make_uint4(0, 0, 0, 0), g1v = g0v, u0v = g0v, u1v = g0v;
      unsigned gsc = 0, usc = 0;
      if (active) {
        const int nb = c / 2, ns = c / 16;
        g0v = ld_l2_v4(gq + nb); g1v = ld_l2_v4(gq + nb + 16);
        u0v = ld_l2_v4(uq + nb); u1v = ld_l2_v4(uq + nb + 16);
        gsc = ld_l2_u32(gs_p + ns); usc = ld_l2_u32(us_p + ns);
      }
#pragma unroll
      for (int b = 0; b < BG; ++b) {
        if (b < ng) {
          const int g = g0 + b;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int k = static_cast<int>(threadIdx.x) + kWarps * 32 * i, r = k >> 5, u = k & 31;
            const int tok = perm_token[g * 16 + r];
            uint4 ev = make_uint4(0, 0, 0, 0);
            if (tok >= 0) {
              const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                  x + static_cast<long long>(tok) * hidden + c + 8 * u));
              ev.x = bf16x2_to_f16x2(raw.x);
              ev.y = bf16x2_to_f16x2(raw.y);
              ev.z = bf16x2_to_f16x2(raw.z);
              ev.w = bf16x2_to_f16x2(raw.w);
            }
            xs[b][fp4_stage_slot(r, u)] = ev;
          }
        }
      }
      __syncthreads();
      if (active) {
        const unsigned gs01 = e4m3x2_to_f16x2(gsc & 0xffffU), gs23 = e4m3x2_to_f16x2(gsc >> 16);
        const unsigned gsb[4] = {__byte_perm(gs01, 0, 0x1010), __byte_perm(gs01, 0, 0x3232),
                                 __byte_perm(gs23, 0, 0x1010), __byte_perm(gs23, 0, 0x3232)};
        const unsigned us01 = e4m3x2_to_f16x2(usc & 0xffffU), us23 = e4m3x2_to_f16x2(usc >> 16);
        const unsigned usb[4] = {__byte_perm(us01, 0, 0x1010), __byte_perm(us01, 0, 0x3232),
                                 __byte_perm(us23, 0, 0x1010), __byte_perm(us23, 0, 0x3232)};
        const unsigned gw[8] = {g0v.x, g0v.y, g0v.z, g0v.w, g1v.x, g1v.y, g1v.z, g1v.w};
        const unsigned uw[8] = {u0v.x, u0v.y, u0v.z, u0v.w, u1v.x, u1v.y, u1v.z, u1v.w};
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          unsigned gb0, gb1, gb2, gb3, ub0, ub1, ub2, ub3;
          e2m1x4_to_f16x2(static_cast<unsigned short>(gw[t] & 0xffffU), gb0, gb1);
          e2m1x4_to_f16x2(static_cast<unsigned short>(gw[t] >> 16), gb2, gb3);
          e2m1x4_to_f16x2(static_cast<unsigned short>(uw[t] & 0xffffU), ub0, ub1);
          e2m1x4_to_f16x2(static_cast<unsigned short>(uw[t] >> 16), ub2, ub3);
          const unsigned sbg = gsb[t / 2], sbu = usb[t / 2];
          gb0 = hmul2u(gb0, sbg); gb1 = hmul2u(gb1, sbg);
          gb2 = hmul2u(gb2, sbg); gb3 = hmul2u(gb3, sbg);
          ub0 = hmul2u(ub0, sbu); ub1 = hmul2u(ub1, sbu);
          ub2 = hmul2u(ub2, sbu); ub3 = hmul2u(ub3, sbu);
          const int sl0 = fp4_stage_slot(gr, 8 * qd + t);
          const int sl1 = fp4_stage_slot(gr + 8, 8 * qd + t);
#pragma unroll
          for (int b = 0; b < BG; ++b) {
            if (b < ng) {
              const uint4 v0 = xs[b][sl0];
              const uint4 v1 = xs[b][sl1];
              mma_f16(ag[b], v0.x, v1.x, v0.y, v1.y, gb0, gb1);
              mma_f16(ag[b], v0.z, v1.z, v0.w, v1.w, gb2, gb3);
              mma_f16(au[b], v0.x, v1.x, v0.y, v1.y, ub0, ub1);
              mma_f16(au[b], v0.z, v1.z, v0.w, v1.w, ub2, ub3);
            }
          }
        }
      }
      __syncthreads();
    }
    if (active) {
#pragma unroll
      for (int b = 0; b < BG; ++b) {
        if (b < ng) {
          const long long g = g0 + b;
          const bool l0 = (live_mask >> b) & 1u;
          const bool l1 = (live_mask >> (BG + b)) & 1u;
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            if (!(half ? l1 : l0)) continue;
            const int r = gr + 8 * half;
#pragma unroll
            for (int t = 0; t < 2; ++t) {
              const float gv = fminf(bf16r(ag[b][2 * half + t] * gsg), limit);
              const float u = fminf(fmaxf(bf16r(au[b][2 * half + t] * gsu), -limit), limit);
              const float h = bf16r(bf16r(gv / (1.0f + expf(-gv))) * u);
              h_out[(g * 16 + r) * inter + n0 + 2 * qd + t] = __float2half_rn(h);
            }
          }
        }
      }
    }
  }
}

template <int BG>
__global__ void __launch_bounds__(kWarps * 32) fp4_down_eloop(
    const __half* __restrict__ h, const int* __restrict__ group_expert, const int* __restrict__ perm_token,
    const int* __restrict__ ngroups, const std::uint8_t* __restrict__ q_dn, const std::uint8_t* __restrict__ s_dn,
    int experts, int inter, int hidden, float* __restrict__ acc_out) {
  glm53_pdl::wait();
  mirage::cuda_core::MoeExpertTile tile{};
  if (!mirage::cuda_core::moe_elect_expert_tile(static_cast<int>(blockIdx.y), group_expert, ngroups, kFp4EloopMaxGrp,
                                                tile))
    return;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c0 = (blockIdx.x * kWarps + warp) * 8;
  if (c0 >= hidden) return;
  const int e = tile.expert < 0 ? experts : tile.expert;
  const int gr = lane / 4, qd = lane % 4;
  const long long qrow = inter / 2, srow = inter / 16;
  const std::uint8_t* wq = q_dn + (static_cast<long long>(e) * hidden + c0 + gr) * qrow + 32 * qd;
  const std::uint8_t* ws = s_dn + (static_cast<long long>(e) * hidden + c0 + gr) * srow + 4 * qd;
  const uint4 z = make_uint4(0, 0, 0, 0);
  const int col = c0 + 2 * qd;
  for (int g0 = tile.g_start; g0 < tile.g_end; g0 += BG) {
    const int ng = (tile.g_end - g0 < BG) ? (tile.g_end - g0) : BG;
    unsigned live_mask = 0u;
#pragma unroll
    for (int b = 0; b < BG; ++b) {
      if (b < ng) {
        const int g = g0 + b;
        if (perm_token[g * 16 + gr] >= 0) live_mask |= (1u << b);
        if (perm_token[g * 16 + gr + 8] >= 0) live_mask |= (1u << (BG + b));
      }
    }
    float acc[BG][4];
#pragma unroll
    for (int b = 0; b < BG; ++b) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.0f;
    uint4 w0 = ld_l2_v4(wq), w1 = ld_l2_v4(wq + 16);
    unsigned s0 = ld_l2_u32(ws);
    for (int c = 0; c < inter; c += 256) {
      uint4 nw0 = z, nw1 = z;
      unsigned ns0 = 0;
      if (c + 256 < inter) {
        nw0 = ld_l2_v4(wq + (c + 256) / 2);
        nw1 = ld_l2_v4(wq + (c + 256) / 2 + 16);
        ns0 = ld_l2_u32(ws + (c + 256) / 16);
      }
      const unsigned s01 = e4m3x2_to_f16x2(s0 & 0xffffU), s23 = e4m3x2_to_f16x2(s0 >> 16);
      const unsigned sb[4] = {__byte_perm(s01, 0, 0x1010), __byte_perm(s01, 0, 0x3232),
                              __byte_perm(s23, 0, 0x1010), __byte_perm(s23, 0, 0x3232)};
      const unsigned ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        unsigned b0, b1, b2, b3;
        e2m1x4_to_f16x2(static_cast<unsigned short>(ww[t] & 0xffffU), b0, b1);
        e2m1x4_to_f16x2(static_cast<unsigned short>(ww[t] >> 16), b2, b3);
        const unsigned sc = sb[t / 2];
        b0 = hmul2u(b0, sc); b1 = hmul2u(b1, sc);
        b2 = hmul2u(b2, sc); b3 = hmul2u(b3, sc);
#pragma unroll
        for (int b = 0; b < BG; ++b) {
          if (b < ng) {
            const long long g = g0 + b;
            const bool l0 = (live_mask >> b) & 1u;
            const bool l1 = (live_mask >> (BG + b)) & 1u;
            const uint4 v0 = l0 ? __ldg(reinterpret_cast<const uint4*>(
                                      h + (g * 16 + gr) * inter + 64 * qd + c + 8 * t))
                                : z;
            const uint4 v1 = l1 ? __ldg(reinterpret_cast<const uint4*>(
                                      h + (g * 16 + gr + 8) * inter + 64 * qd + c + 8 * t))
                                : z;
            mma_f16(acc[b], v0.x, v1.x, v0.y, v1.y, b0, b1);
            mma_f16(acc[b], v0.z, v1.z, v0.w, v1.w, b2, b3);
          }
        }
      }
      w0 = nw0; w1 = nw1; s0 = ns0;
    }
#pragma unroll
    for (int b = 0; b < BG; ++b) {
      if (b < ng) {
        const long long g = g0 + b;
        if ((live_mask >> b) & 1u) {
          const long long r0 = (g * 16 + gr) * hidden;
          acc_out[r0 + col] = acc[b][0];
          acc_out[r0 + col + 1] = acc[b][1];
        }
        if ((live_mask >> (BG + b)) & 1u) {
          const long long r1 = (g * 16 + gr + 8) * hidden;
          acc_out[r1 + col] = acc[b][2];
          acc_out[r1 + col + 1] = acc[b][3];
        }
      }
    }
  }
}

// ------------------------------------------------------------------------------------------------ quantization
// |E4M3| order = the order of (byte & 0x7f) (0x7f is NaN, absent from weights): the amax byte, then decoded.
__device__ __forceinline__ float e4m3_to_f(unsigned b) {
  const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
  return __half2float(*reinterpret_cast<const __half*>(&hr));
}

// Grid (tensors), 512 threads: amax of tensor t = bytes [t * stride + off, + rows * k).
__global__ void fp8_amax(const std::uint8_t* __restrict__ w, long long stride, long long off, long long n,
                         float* __restrict__ amax) {
  glm53_pdl::wait();
  const std::uint8_t* p = w + blockIdx.x * stride + off;
  unsigned m = 0;
  for (long long i = static_cast<long long>(threadIdx.x) * 16; i < n; i += 16LL * blockDim.x) {
    const uint4 v = *reinterpret_cast<const uint4*>(p + i);
    m = __vmaxu4(m, __vmaxu4(__vmaxu4(v.x & 0x7f7f7f7fU, v.y & 0x7f7f7f7fU), __vmaxu4(v.z & 0x7f7f7f7fU, v.w & 0x7f7f7f7fU)));
  }
  m = max(max(m & 0xffU, (m >> 8) & 0xffU), max((m >> 16) & 0xffU, m >> 24));
  for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffU, m, o));
  __shared__ unsigned red[16];
  if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = m;
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned t = 0;
    for (int i = 0; i < static_cast<int>(blockDim.x / 32); ++i) t = max(t, red[i]);
    amax[blockIdx.x] = e4m3_to_f(t);
  }
}

__device__ __forceinline__ unsigned char e4m3_rn_u8(float v) {
  unsigned short pair;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(pair) : "f"(0.0f), "f"(v));
  return static_cast<unsigned char>(pair & 0xffU);
}

__device__ __forceinline__ float e2m1_val(unsigned v) {
  const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  return (v & 8U) ? -mag[v & 7U] : mag[v & 7U];
}

__device__ __forceinline__ unsigned char e2m1x2_rn(float even, float odd) {  // low nibble = even
  unsigned short r;
  asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u16.u8 %0, t; }" : "=h"(r) : "f"(odd), "f"(even));
  return static_cast<unsigned char>(r & 0xffU);
}

// Grid (blocks of 16 values / 256, tensors). Tensor t: rows x k FP8 at w + t * stride + off -> q (rows x k / 2) at
// q + t * q_stride + q_off, scales (rows x k / 16) at s + t * s_stride + s_off; g = amax[t] / (6 * 448).
__global__ void fp8_to_nvfp4(const std::uint8_t* __restrict__ w, long long stride, long long off, long long blocks,
                             const float* __restrict__ amax, std::uint8_t* __restrict__ q, long long q_stride,
                             long long q_off, std::uint8_t* __restrict__ s, long long s_stride, long long s_off,
                             int mse) {
  glm53_pdl::wait();
  const long long b = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= blocks) return;
  const int t = blockIdx.y;
  const float g = fmaxf(amax[t], 1e-30f) / (6.0f * 448.0f);
  const uint4 v = *reinterpret_cast<const uint4*>(w + t * stride + off + 16 * b);
  const unsigned wd[4] = {v.x, v.y, v.z, v.w};
  float f[16], m = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    f[i] = e4m3_to_f((wd[i / 4] >> (8 * (i % 4))) & 0xffU);
    m = fmaxf(m, fabsf(f[i]));
  }
  // block scale: the candidate (amax / 6 times 1, 0.95, ..., 0.75, E4M3-rounded) with the least squared error
  unsigned char sb = e4m3_rn_u8(m / 6.0f / g);
  if (mse) {
    float best = INFINITY;
    unsigned char cand_best = sb;
    const float factor[6] = {1.0f, 0.95f, 0.9f, 0.85f, 0.8f, 0.75f};
#pragma unroll
    for (int ci = 0; ci < 6; ++ci) {  // explicit roundings (no contraction): the host test reproduces the choice
      const unsigned char cs = e4m3_rn_u8(__fmul_rn(m / 6.0f / g, factor[ci]));
      const float csd = __fmul_rn(e4m3_to_f(cs), g);
      const float cinv = csd > 0.0f ? 1.0f / csd : 0.0f;
      float err = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; i += 2) {
        const unsigned char qb = e2m1x2_rn(__fmul_rn(f[i], cinv), __fmul_rn(f[i + 1], cinv));
        const float d0 = __fsub_rn(f[i], __fmul_rn(e2m1_val(qb & 0xfU), csd));
        const float d1 = __fsub_rn(f[i + 1], __fmul_rn(e2m1_val(qb >> 4), csd));
        err = fmaf(d0, d0, fmaf(d1, d1, err));
      }
      if (err < best) { best = err; cand_best = cs; }
    }
    sb = cand_best;
  }
  const float sd = __fmul_rn(e4m3_to_f(sb), g);
  const float inv = sd > 0.0f ? 1.0f / sd : 0.0f;
  std::uint8_t* qo = q + t * q_stride + q_off + 8 * b;
  unsigned lo = 0, hi = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) lo |= static_cast<unsigned>(e2m1x2_rn(f[2 * i] * inv, f[2 * i + 1] * inv)) << (8 * i);
#pragma unroll
  for (int i = 0; i < 4; ++i) hi |= static_cast<unsigned>(e2m1x2_rn(f[8 + 2 * i] * inv, f[8 + 2 * i + 1] * inv)) << (8 * i);
  *reinterpret_cast<uint2*>(qo) = make_uint2(lo, hi);
  s[t * s_stride + s_off + b] = sb;
}

__global__ void finish_gs(const float* __restrict__ amax, const float* __restrict__ w_scale, int n,
                          float* __restrict__ gs) {
  glm53_pdl::wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) gs[i] = fmaxf(amax[i], 1e-30f) / (6.0f * 448.0f) * w_scale[i];
}

}  // namespace

extern "C" {
cudaError_t mirage_glm53_nvfp4_quantize(const void* w8, int tensors, long long stride, long long off, int rows, int k,
                                        const float* w_scale, void* q, long long q_stride, long long q_off, void* s,
                                        long long s_stride, long long s_off, float* amax_scratch, float* gs, int mse,
                                        cudaStream_t stream) {
  if (tensors <= 0 || rows <= 0 || k % 32 != 0 || off % 16 != 0 || stride % 16 != 0 || q_off % 8 != 0 ||
      q_stride % 8 != 0)
    return cudaErrorInvalidValue;
  const auto* w = static_cast<const std::uint8_t*>(w8);
  const long long n = static_cast<long long>(rows) * k;
  glm53_pdl::launch(fp8_amax, tensors, 512, 0, stream, w, stride, off, n, amax_scratch);
  const long long blocks = n / 16;
  glm53_pdl::launch(fp8_to_nvfp4, dim3(static_cast<unsigned>((blocks + 255) / 256), tensors), 256, 0, stream, 
      w, stride, off, blocks, amax_scratch, static_cast<std::uint8_t*>(q), q_stride, q_off,
      static_cast<std::uint8_t*>(s), s_stride, s_off, mse);
  glm53_pdl::launch(finish_gs, (tensors + 255) / 256, 256, 0, stream, amax_scratch, w_scale, tensors, gs);
  return cudaGetLastError();
}

namespace {
int moe_down2_flag = -1;  // -1: unset (MIRAGE_GLM53_MOE_DOWN2, default 1)

cudaError_t moe_rows_fp4(const void* x, int rows, int max_slots, const int* slot_expert, const float* slot_w,
                         const int* nslots, const void* q_gu, const void* s_gu, const void* q_dn, const void* s_dn,
                         const float* gs, int experts, int inter, int hidden, float limit, void* h_scratch, float* out,
                         const int* row_mask, cudaStream_t stream) {
  if (rows <= 0 || rows > 16 || max_slots <= 0 || max_slots > kMaxSlots || inter % (8 * kWarps) != 0 ||
      inter % 256 != 0 || hidden % 256 != 0 || hidden % (8 * kWarps) != 0)
    return cudaErrorInvalidValue;
  const auto* xg = static_cast<const __nv_bfloat16*>(x);
  const auto* qg = static_cast<const std::uint8_t*>(q_gu);
  const auto* sg = static_cast<const std::uint8_t*>(s_gu);
  const auto* qd = static_cast<const std::uint8_t*>(q_dn);
  const auto* sd = static_cast<const std::uint8_t*>(s_dn);
  auto* hs = static_cast<__half*>(h_scratch);
  const dim3 grid(inter / (8 * kWarps), max_slots);
  const bool staged = mirage_glm53_moe_staged() != 0;  // the staged gate / up twin: the same h (fp4_gate_up_rows_staged)
  const bool down2 = mirage_glm53_moe_down2() != 0;    // the down twin: the same out (fp4_down_rows2)
  // row_mask reaches the kernels only where they take it (the staged gate / up, the down twin); without them every
  // row is computed, which is the same out on the unmasked rows (a masked row's slot weights are 0)
  const int* gmask = staged ? row_mask : nullptr;
  const int* dmask = down2 ? row_mask : nullptr;
  if (rows > 8) {
    if (staged)
      glm53_pdl::launch(fp4_gate_up_rows_staged<true>, grid, kWarps * 32, 0, stream, xg, rows, slot_expert, nslots, qg,
                        sg, gs, experts, inter, hidden, limit, hs, gmask);
    else
      glm53_pdl::launch(fp4_gate_up_rows<true>, grid, kWarps * 32, 0, stream, xg, rows, slot_expert, nslots, qg, sg, gs,
                        experts, inter, hidden, limit, hs);
    if (down2)
      glm53_pdl::launch(fp4_down_rows2<true>, hidden / (8 * kWarps), kWarps * 32, 0, stream, hs, rows, slot_expert,
                        slot_w, nslots, qd, sd, gs, experts, inter, hidden, out, dmask);
    else
      glm53_pdl::launch(fp4_down_rows<true>, hidden / (8 * kWarps), kWarps * 32, 0, stream, hs, rows, slot_expert,
                        slot_w, nslots, qd, sd, gs, experts, inter, hidden, out);
  } else {
    if (staged)
      glm53_pdl::launch(fp4_gate_up_rows_staged<false>, grid, kWarps * 32, 0, stream, xg, rows, slot_expert, nslots, qg,
                        sg, gs, experts, inter, hidden, limit, hs, gmask);
    else
      glm53_pdl::launch(fp4_gate_up_rows<false>, grid, kWarps * 32, 0, stream, xg, rows, slot_expert, nslots, qg, sg, gs,
                        experts, inter, hidden, limit, hs);
    if (down2)
      glm53_pdl::launch(fp4_down_rows2<false>, hidden / (8 * kWarps), kWarps * 32, 0, stream, hs, rows, slot_expert,
                        slot_w, nslots, qd, sd, gs, experts, inter, hidden, out, dmask);
    else
      glm53_pdl::launch(fp4_down_rows<false>, hidden / (8 * kWarps), kWarps * 32, 0, stream, hs, rows, slot_expert,
                        slot_w, nslots, qd, sd, gs, experts, inter, hidden, out);
  }
  return cudaGetLastError();
}
}  // namespace

void mirage_glm53_set_moe_down2(int on) { moe_down2_flag = on ? 1 : 0; }

int mirage_glm53_moe_down2() {
  if (moe_down2_flag < 0) {
    const char* e = std::getenv("MIRAGE_GLM53_MOE_DOWN2");
    moe_down2_flag = (e && e[0] == '0') ? 0 : 1;
  }
  return moe_down2_flag;
}

cudaError_t mirage_glm53_moe_rows_fp4(const void* x, int rows, int max_slots, const int* slot_expert,
                                      const float* slot_w, const int* nslots, const void* q_gu, const void* s_gu,
                                      const void* q_dn, const void* s_dn, const float* gs, int experts, int inter,
                                      int hidden, float limit, void* h_scratch, float* out, cudaStream_t stream) {
  return moe_rows_fp4(x, rows, max_slots, slot_expert, slot_w, nslots, q_gu, s_gu, q_dn, s_dn, gs, experts, inter,
                      hidden, limit, h_scratch, out, nullptr, stream);
}

cudaError_t mirage_glm53_moe_rows_fp4_masked(const void* x, int rows, int max_slots, const int* slot_expert,
                                             const float* slot_w, const int* nslots, const void* q_gu,
                                             const void* s_gu, const void* q_dn, const void* s_dn, const float* gs,
                                             int experts, int inter, int hidden, float limit, void* h_scratch,
                                             float* out, const int* row_mask, cudaStream_t stream) {
  return moe_rows_fp4(x, rows, max_slots, slot_expert, slot_w, nslots, q_gu, s_gu, q_dn, s_dn, gs, experts, inter,
                      hidden, limit, h_scratch, out, row_mask, stream);
}

cudaError_t mirage_glm53_moe_gemm_fp4(const void* x, int rows, int top_k, int max_groups, const int* group_expert,
                                      const int* perm_token, const int* ngroups, const int* combine_pos,
                                      const float* combine_coef, const void* q_gu, const void* s_gu, const void* q_dn,
                                      const void* s_dn, const float* gs, int experts, int inter, int hidden,
                                      float limit, void* h_scratch, float* acc_scratch, float* out,
                                      cudaStream_t stream) {
  if (rows <= 0 || top_k <= 0 || top_k > 8 || max_groups <= 0 || max_groups > 65535 || inter % (8 * kWarps) != 0 ||
      inter % 256 != 0 || hidden % 256 != 0 || hidden % (8 * kWarps) != 0)
    return cudaErrorInvalidValue;
  const auto* xg = static_cast<const __nv_bfloat16*>(x);
  const auto* qg = static_cast<const std::uint8_t*>(q_gu);
  const auto* sg = static_cast<const std::uint8_t*>(s_gu);
  const auto* qd = static_cast<const std::uint8_t*>(q_dn);
  const auto* sd = static_cast<const std::uint8_t*>(s_dn);
  auto* hs = static_cast<__half*>(h_scratch);
  if (mirage_glm53_moe_eloop()) {
    glm53_pdl::launch(fp4_gate_up_eloop<4>, dim3(inter / (8 * kWarps), max_groups), kWarps * 32, 0, stream, xg,
                      group_expert, perm_token, ngroups, qg, sg, gs, experts, inter, hidden, limit, hs);
    glm53_pdl::launch(fp4_down_eloop<4>, dim3(hidden / (8 * kWarps), max_groups), kWarps * 32, 0, stream,
                      static_cast<const __half*>(hs), group_expert, perm_token, ngroups, qd, sd, experts, inter, hidden,
                      acc_scratch);
  } else {
    glm53_pdl::launch(fp4_gate_up_groups, dim3(inter / (8 * kWarps), max_groups), kWarps * 32, 0, stream, xg,
                      group_expert, perm_token, ngroups, qg, sg, gs, experts, inter, hidden, limit, hs);
    glm53_pdl::launch(fp4_down_groups, dim3(hidden / (8 * kWarps), max_groups), kWarps * 32, 0, stream,
                      static_cast<const __half*>(hs), group_expert, perm_token, ngroups, qd, sd, experts, inter, hidden,
                      acc_scratch);
  }
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return e;
  return mirage_glm53_moe_gemm_combine(acc_scratch, rows, top_k, combine_pos, combine_coef, hidden, out, stream);
}
}
