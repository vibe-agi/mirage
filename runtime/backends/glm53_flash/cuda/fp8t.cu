// GLM-5.3-Flash ModelOpt per-tensor FP8 linears (the w8a16 GEMV lives in gemv.cu) (RED-SNOW-5.3-FLASH-FP8, docs/plans/glm-red-snow-native.md) for
// few rows (decode / verify, rows <= 16). Two numerics, matching what the service computes:
//
//   w8a16  (attention: KDA / DSA / indexer projections; the service runs them as BF16 weights restored from FP8,
//          derive_attention_bf16.py: bf16(float(w8) * scale), with BF16 activations)
//          w[n][k] = bf16_rn(float(w8[n][k]) * s[n])      (s = the tensor's weight_scale, or a per-row array)
//          y[r][n] = sum_k w[n][k] * x[r][k]              (BF16 MMAs, FP32 accumulation)
//   w8a8   (dense FFN, experts: ModelOpt W8A8 with a static per-tensor input scale)
//          q[r][k] = e4m3_rn_satfinite(x[r][k] * (1 / s_in))
//          y[r][n] = (sum_k q[r][k] * w8[n][k]) * (s_in * s_w)  (E4M3 MMAs, FP32 accumulation)
//
// The fused MoE kernels evaluate, for up to kSlots experts (the routed top-k plus the shared expert) of one
// token row, gate / up (w8a8, each with its own input and weight scale), the clamped SwiGLU (BF16 roundings of
// glue.cu), the down projection's static activation quantization, and the weighted down projection, summed over
// the slots in slot order into an FP32 partial (the rank's share of the tensor-parallel all-reduce).
#include "mirage/backends/glm53_flash/pdl.cuh"
#include "mirage/backends/glm53_flash/fp8t.h"
#include "sm121_ptx.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <cstdlib>

namespace {

constexpr int kWarps = 4;

using mirage::cuda_core::bf16r;
using mirage::cuda_core::mma_e4m3;
__device__ __forceinline__ uint4 load_stream(const void* p) { return mirage::cuda_core::ld_stream_v4<0>(p); }

__device__ __forceinline__ unsigned char e4m3_rn(float v) {
  unsigned short pair;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(pair) : "f"(0.0f), "f"(v));
  return static_cast<unsigned char>(pair & 0xffU);
}

__device__ __forceinline__ unsigned pack_e4m3x4(float a, float b, float c, float d) {
  unsigned short lo, hi;  // cvt packs (first operand -> high byte)
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(d), "f"(c));
  return static_cast<unsigned>(lo) | (static_cast<unsigned>(hi) << 16);
}

// ------------------------------------------------------------------------------------------- static act quant
__global__ void act_quant_static(const __nv_bfloat16* __restrict__ x, long long ldx, int rows, int k, float inv_s,
                                 std::uint8_t* __restrict__ q, long long ldq) {
  glm53_pdl::wait();
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<long long>(rows) * k) return;
  const int r = static_cast<int>(i / k), c = static_cast<int>(i % k);
  q[r * ldq + c] = e4m3_rn(__bfloat162float(x[r * ldx + c]) * inv_s);
}

// ------------------------------------------------------------------------------------------------ w8a8 GEMV
// One scale per tensor: the E4M3 MMAs chain over all of K into one FP32 accumulator, scaled once.
// Lane (gr, qd) streams bytes [32 qd, 32 qd + 32) of each 128-chunk (two 16-byte loads), as fp8b128.cu.
template <bool OutF32>
__global__ void __launch_bounds__(kWarps * 32) w8a8_gemv(const std::uint8_t* __restrict__ qa, long long ldq, int rows,
                                                         int k, const std::uint8_t* __restrict__ w, float out_scale,
                                                         int n, void* __restrict__ y, long long ldy) {
  glm53_pdl::wait();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n0 = (blockIdx.x * kWarps + warp) * 8;
  if (n0 >= n) return;
  const int gr = lane / 4, qd = lane % 4;
  const std::uint8_t* wrow = w + static_cast<long long>(n0 + gr) * k + 32 * qd;
  const bool live0 = gr < rows, live1 = gr + 8 < rows;
  const std::uint8_t* arow0 = qa + (live0 ? gr : 0) * ldq + 32 * qd;
  const std::uint8_t* arow1 = qa + (live1 ? gr + 8 : 0) * ldq + 32 * qd;
  const uint4 zero = make_uint4(0, 0, 0, 0);
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  uint4 b_lo = load_stream(wrow), b_hi = load_stream(wrow + 16);
  for (int c = 0; c < k; c += 128) {
    const uint4 lo = b_lo, hi = b_hi;
    if (c + 128 < k) { b_lo = load_stream(wrow + c + 128); b_hi = load_stream(wrow + c + 144); }
    const uint4 a0v = live0 ? __ldg(reinterpret_cast<const uint4*>(arow0 + c)) : zero;
    const uint4 a0w = live0 ? __ldg(reinterpret_cast<const uint4*>(arow0 + c + 16)) : zero;
    const uint4 a1v = live1 ? __ldg(reinterpret_cast<const uint4*>(arow1 + c)) : zero;
    const uint4 a1w = live1 ? __ldg(reinterpret_cast<const uint4*>(arow1 + c + 16)) : zero;
    mma_e4m3(acc, a0v.x, a1v.x, a0v.y, a1v.y, lo.x, lo.y);
    mma_e4m3(acc, a0v.z, a1v.z, a0v.w, a1v.w, lo.z, lo.w);
    mma_e4m3(acc, a0w.x, a1w.x, a0w.y, a1w.y, hi.x, hi.y);
    mma_e4m3(acc, a0w.z, a1w.z, a0w.w, a1w.w, hi.z, hi.w);
  }
  const int col = n0 + 2 * qd;
  if constexpr (OutF32) {
    auto* out = static_cast<float*>(y);
    if (live0) { out[gr * ldy + col] = acc[0] * out_scale; out[gr * ldy + col + 1] = acc[1] * out_scale; }
    if (live1) { out[(gr + 8) * ldy + col] = acc[2] * out_scale; out[(gr + 8) * ldy + col + 1] = acc[3] * out_scale; }
  } else {
    auto* out = static_cast<__nv_bfloat16*>(y);
    if (live0) {
      out[gr * ldy + col] = __float2bfloat16_rn(acc[0] * out_scale);
      out[gr * ldy + col + 1] = __float2bfloat16_rn(acc[1] * out_scale);
    }
    if (live1) {
      out[(gr + 8) * ldy + col] = __float2bfloat16_rn(acc[2] * out_scale);
      out[(gr + 8) * ldy + col + 1] = __float2bfloat16_rn(acc[3] * out_scale);
    }
  }
}

// ------------------------------------------------------------------------------------------------ fused MoE
// R token rows (R <= 16). A slot table (moe_prep, or a fixed one for dense layers) lists the experts to run: the
// union of the rows' routed top-k (ascending id), then the shared expert (id -1, weight 1 for every row); slot_w[j][r]
// = row r's routing weight for slot j's expert (0 = not routed). Per slot, the expert's per-rank slice:
//   gate_up [2 * inter][hidden] E4M3 (gate rows, then up rows), down [hidden][inter] E4M3,
//   scales[6][experts] FP32: w_gate, w_up, w_down, in_gate, in_up, in_down (shared: 6 floats).
// gate_up kernel: grid (inter / (8 * kWarps), max_slots); warp = 8 intermediate rows of one slot, every token row:
//   g = bf16(sum_k q_g[k] w_g[n][k] * s_in_g * s_w_g) (q_g = the row's BF16 input quantized with the expert's input
//   scale, built on the fly), u likewise, h = swiglu(g, u) (glue.cu), hq[j][r][n] = e4m3(h * (1 / s_in_down))
// down kernel: grid hidden / (8 * kWarps); warp = 8 output columns, all slots in slot order:
//   out[r][c] = sum_j slot_w[j][r] * (sum_n hq[j][r][n] w_d[c][n]) * s_in_down * s_w_down      (FP32)
constexpr int kMaxSlots = 8 * 16 + 1;

struct SlotView {
  const std::uint8_t* gate_up;
  const std::uint8_t* down;
  float w_gate, w_up, w_down, in_gate, in_up, in_down;
};

__device__ __forceinline__ SlotView slot_view(int e, const std::uint8_t* gu_base, const std::uint8_t* dn_base,
                                              const float* __restrict__ scales, int experts, int inter, int hidden,
                                              const std::uint8_t* sh_gate_up, const std::uint8_t* sh_down,
                                              const float* __restrict__ sh_scales, int collapse) {
  SlotView v;
  if (e >= 0) {
    v.gate_up = gu_base + static_cast<long long>(e) * 2 * inter * hidden;
    v.down = dn_base + static_cast<long long>(e) * hidden * inter;
    v.w_gate = scales[0 * experts + e]; v.w_up = scales[1 * experts + e]; v.w_down = scales[2 * experts + e];
    v.in_gate = scales[3 * experts + e]; v.in_up = scales[4 * experts + e]; v.in_down = scales[5 * experts + e];
  } else {
    v.gate_up = sh_gate_up; v.down = sh_down;
    v.w_gate = sh_scales[0]; v.w_up = sh_scales[1]; v.w_down = sh_scales[2];
    v.in_gate = sh_scales[3]; v.in_up = sh_scales[4]; v.in_down = sh_scales[5];
  }
  if (collapse) {  // sglang ModelOptFp8MoEMethod: one activation scale per layer (max over experts); as before,
                   // the shared slot takes the routed maxima too
    v.in_gate = v.in_up = scales[6 * experts + 0];
    v.in_down = scales[6 * experts + 1];
  }
  return v;
}

// One CTA of 512 threads (experts <= 512): the union of idx[rows][top_k] in ascending expert id (ballot scan), then
// the shared slot (with_shared). top_k == 0: the shared slot alone (a dense layer's fixed table).
__global__ void __launch_bounds__(512) moe_prep(const int* __restrict__ idx, const float* __restrict__ wt, int rows,
                                                int top_k, int experts, int with_shared, int* __restrict__ slot_expert,
                                                float* __restrict__ slot_w, int* __restrict__ nslots) {
  glm53_pdl::wait();
  __shared__ int flag[512];
  __shared__ int pos[512];
  __shared__ int warp_tot[16];
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  flag[t] = 0;
  for (int i = t; i < kMaxSlots * 16; i += 512) slot_w[i] = 0.0f;
  __syncthreads();
  for (int i = t; i < rows * top_k; i += 512) flag[idx[i]] = 1;
  __syncthreads();
  const int f = t < experts ? flag[t] : 0;
  const unsigned bal = __ballot_sync(0xffffffffU, f);
  if (lane == 0) warp_tot[warp] = __popc(bal);
  __syncthreads();
  int base = 0, total = 0;
#pragma unroll
  for (int w = 0; w < 16; ++w) { base += w < warp ? warp_tot[w] : 0; total += warp_tot[w]; }
  const int p = base + __popc(bal & ((1u << lane) - 1u));
  pos[t] = p;
  if (f) slot_expert[p] = t;
  if (t == 0) {
    if (with_shared) slot_expert[total] = -1;
    *nslots = total + (with_shared ? 1 : 0);
  }
  __syncthreads();
  for (int i = t; i < rows * top_k; i += 512) slot_w[pos[idx[i]] * 16 + i / top_k] = wt[i];
  if (with_shared && t < rows) slot_w[total * 16 + t] = 1.0f;
}

__device__ __forceinline__ void quant_row32(const __nv_bfloat16* xr, int c, float inv_g, float inv_u, bool live,
                                            unsigned (&qg)[8], unsigned (&qu)[8]) {
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    if (!live) { qg[2 * t] = qg[2 * t + 1] = qu[2 * t] = qu[2 * t + 1] = 0u; continue; }
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(xr + c + 8 * t));
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
    const float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
    qg[2 * t] = pack_e4m3x4(f0.x * inv_g, f0.y * inv_g, f1.x * inv_g, f1.y * inv_g);
    qg[2 * t + 1] = pack_e4m3x4(f2.x * inv_g, f2.y * inv_g, f3.x * inv_g, f3.y * inv_g);
    qu[2 * t] = pack_e4m3x4(f0.x * inv_u, f0.y * inv_u, f1.x * inv_u, f1.y * inv_u);
    qu[2 * t + 1] = pack_e4m3x4(f2.x * inv_u, f2.y * inv_u, f3.x * inv_u, f3.y * inv_u);
  }
}

// Hi: rows > 8 (MMA rows 8 .. 15 live); rows <= 8 keeps the upper A registers zero (no second row's quantization).
template <bool Hi>
__global__ void __launch_bounds__(kWarps * 32) moe_gate_up_rows(
    const __nv_bfloat16* __restrict__ x, int rows, const int* __restrict__ slot_expert, const int* __restrict__ nslots,
    const std::uint8_t* __restrict__ gu_base, const std::uint8_t* __restrict__ dn_base, const float* __restrict__ scales,
    int experts, int inter, int hidden, const std::uint8_t* __restrict__ sh_gate_up,
    const std::uint8_t* __restrict__ sh_down, const float* __restrict__ sh_scales, int collapse, float limit,
    std::uint8_t* __restrict__ hq) {
  glm53_pdl::wait();
  // slots last to first: the shared expert (the last slot, whose weights an L2 prefetch may hold) runs first; each
  // slot's h is independent of the others
  const int j = *nslots - 1 - static_cast<int>(blockIdx.y);
  if (j < 0) return;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n0 = (blockIdx.x * kWarps + warp) * 8;
  if (n0 >= inter) return;
  const SlotView v = slot_view(slot_expert[j], gu_base, dn_base, scales, experts, inter, hidden, sh_gate_up, sh_down,
                               sh_scales, collapse);
  const int gr = lane / 4, qd = lane % 4;
  const std::uint8_t* grow = v.gate_up + static_cast<long long>(n0 + gr) * hidden + 32 * qd;
  const std::uint8_t* urow = v.gate_up + static_cast<long long>(inter + n0 + gr) * hidden + 32 * qd;
  const float ig = 1.0f / v.in_gate, iu = 1.0f / v.in_up;
  const bool live0 = gr < rows, live1 = Hi && gr + 8 < rows;
  const __nv_bfloat16* x0 = x + static_cast<long long>(live0 ? gr : 0) * hidden + 32 * qd;
  const __nv_bfloat16* x1 = x + static_cast<long long>(live1 ? gr + 8 : 0) * hidden + 32 * qd;
  float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f}, au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  auto one_chunk = [&](int c, const uint4 gl, const uint4 gh, const uint4 ul, const uint4 uh) {
    unsigned g0[8], u0[8], g1[8] = {}, u1[8] = {};
    quant_row32(x0, c, ig, iu, live0, g0, u0);
    if constexpr (Hi) quant_row32(x1, c, ig, iu, live1, g1, u1);
    mma_e4m3(ag, g0[0], g1[0], g0[1], g1[1], gl.x, gl.y);
    mma_e4m3(ag, g0[2], g1[2], g0[3], g1[3], gl.z, gl.w);
    mma_e4m3(ag, g0[4], g1[4], g0[5], g1[5], gh.x, gh.y);
    mma_e4m3(ag, g0[6], g1[6], g0[7], g1[7], gh.z, gh.w);
    mma_e4m3(au, u0[0], u1[0], u0[1], u1[1], ul.x, ul.y);
    mma_e4m3(au, u0[2], u1[2], u0[3], u1[3], ul.z, ul.w);
    mma_e4m3(au, u0[4], u1[4], u0[5], u1[5], uh.x, uh.y);
    mma_e4m3(au, u0[6], u1[6], u0[7], u1[7], uh.z, uh.w);
  };
  int c = 0;
  for (; c + 256 <= hidden; c += 256) {  // two chunks of gate and up in flight (128 bytes per lane)
    const uint4 ga = load_stream(grow + c), gb = load_stream(grow + c + 16);
    const uint4 gc = load_stream(grow + c + 128), gd = load_stream(grow + c + 144);
    const uint4 ua = load_stream(urow + c), ub = load_stream(urow + c + 16);
    const uint4 uc = load_stream(urow + c + 128), ud = load_stream(urow + c + 144);
    one_chunk(c, ga, gb, ua, ub);
    one_chunk(c + 128, gc, gd, uc, ud);
  }
  for (; c < hidden; c += 128)
    one_chunk(c, load_stream(grow + c), load_stream(grow + c + 16), load_stream(urow + c), load_stream(urow + c + 16));
  // D: rows gr (ag[0], ag[1]) and gr + 8 (ag[2], ag[3]); intermediate rows n0 + 2 qd, n0 + 2 qd + 1
  const float sg = v.in_gate * v.w_gate, su = v.in_up * v.w_up, idn = 1.0f / v.in_down;
#pragma unroll
  for (int half = 0; half < (Hi ? 2 : 1); ++half) {
    const int r = gr + 8 * half;
    if (r >= rows) continue;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const float g = fminf(bf16r(ag[2 * half + t] * sg), limit);
      const float u = fminf(fmaxf(bf16r(au[2 * half + t] * su), -limit), limit);
      const float h = bf16r(bf16r(g / (1.0f + expf(-g))) * u);
      hq[(static_cast<long long>(j) * 16 + r) * inter + n0 + 2 * qd + t] = e4m3_rn(h * idn);
    }
  }
}

// The staged twin of moe_gate_up_rows (MIRAGE_GLM53_MOE_SMEM, default on; mirage_glm53_moe_set_staged). The four
// warps of a CTA share one slot, so they quantized the same activations four times over: here the CTA quantizes each
// 256-value block once into shared memory and every lane reads back the words quant_row32 gave it. Entry (r, u) holds
// row r's values c + 8 u .. c + 8 u + 7 (u = 0 .. 31) as {gate words 0, 1; up words 0, 1}, made by quant_row32's own
// expressions (the same products, the same packing); lane (gr, qd) takes entries (gr, 16 h + 4 qd + t) and (gr + 8,
// ...) for half h and t = 0 .. 3: the registers of the unstaged kernel, so the same MMAs and the same h bytes. Rows past
// `rows` hold zeros, as the unstaged kernel's dead rows. The entry index is swizzled (bits 0..1 of u by row parity and
// u bit 3) so a warp's 16-byte reads and writes are free of bank conflicts. Needs hidden % 256 == 0.
__device__ __forceinline__ int fp8_stage_slot(int r, int u) { return r * 32 + (u ^ (((r & 1) << 1) | ((u >> 3) & 1))); }

template <bool Hi>
__device__ __forceinline__ void fp8_stage_load(const __nv_bfloat16* __restrict__ x, int rows, int hidden, int c,
                                               uint4 (&raw)[Hi ? 4 : 2]) {
#pragma unroll
  for (int i = 0; i < (Hi ? 4 : 2); ++i) {
    const int k = static_cast<int>(threadIdx.x) + kWarps * 32 * i, r = k >> 5, u = k & 31;
    raw[i] = r < rows ? __ldg(reinterpret_cast<const uint4*>(x + static_cast<long long>(r) * hidden + c + 8 * u))
                      : make_uint4(0, 0, 0, 0);
  }
}

template <bool Hi>
__device__ __forceinline__ void fp8_stage_store(uint4* __restrict__ qs, int rows, float inv_g, float inv_u,
                                                const uint4 (&raw)[Hi ? 4 : 2]) {
#pragma unroll
  for (int i = 0; i < (Hi ? 4 : 2); ++i) {
    const int k = static_cast<int>(threadIdx.x) + kWarps * 32 * i, r = k >> 5, u = k & 31;
    uint4 e = make_uint4(0, 0, 0, 0);
    if (r < rows) {  // quant_row32's expressions
      const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw[i]);
      const float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
      const float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
      e.x = pack_e4m3x4(f0.x * inv_g, f0.y * inv_g, f1.x * inv_g, f1.y * inv_g);
      e.y = pack_e4m3x4(f2.x * inv_g, f2.y * inv_g, f3.x * inv_g, f3.y * inv_g);
      e.z = pack_e4m3x4(f0.x * inv_u, f0.y * inv_u, f1.x * inv_u, f1.y * inv_u);
      e.w = pack_e4m3x4(f2.x * inv_u, f2.y * inv_u, f3.x * inv_u, f3.y * inv_u);
    }
    qs[fp8_stage_slot(r, u)] = e;
  }
}

template <bool Hi>
__global__ void __launch_bounds__(kWarps * 32) moe_gate_up_rows_staged(
    const __nv_bfloat16* __restrict__ x, int rows, const int* __restrict__ slot_expert, const int* __restrict__ nslots,
    const std::uint8_t* __restrict__ gu_base, const std::uint8_t* __restrict__ dn_base, const float* __restrict__ scales,
    int experts, int inter, int hidden, const std::uint8_t* __restrict__ sh_gate_up,
    const std::uint8_t* __restrict__ sh_down, const float* __restrict__ sh_scales, int collapse, float limit,
    std::uint8_t* __restrict__ hq) {
  glm53_pdl::wait();
  const int j = *nslots - 1 - static_cast<int>(blockIdx.y);  // as moe_gate_up_rows: the whole CTA returns or none
  if (j < 0) return;
  __shared__ uint4 qs[2][(Hi ? 16 : 8) * 32];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n0 = (blockIdx.x * kWarps + warp) * 8;
  const bool active = n0 < inter;  // a warp past inter still stages (every thread reaches the barriers)
  const SlotView v = slot_view(slot_expert[j], gu_base, dn_base, scales, experts, inter, hidden, sh_gate_up, sh_down,
                               sh_scales, collapse);
  const int gr = lane / 4, qd = lane % 4;
  const int nr = active ? n0 : 0;
  const std::uint8_t* grow = v.gate_up + static_cast<long long>(nr + gr) * hidden + 32 * qd;
  const std::uint8_t* urow = v.gate_up + static_cast<long long>(inter + nr + gr) * hidden + 32 * qd;
  const float ig = 1.0f / v.in_gate, iu = 1.0f / v.in_up;
  float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f}, au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  uint4 raw[Hi ? 4 : 2];
  fp8_stage_load<Hi>(x, rows, hidden, 0, raw);
  fp8_stage_store<Hi>(qs[0], rows, ig, iu, raw);
  __syncthreads();
  auto one_chunk = [&](const uint4* __restrict__ buf, int h, const uint4 gl, const uint4 gh, const uint4 ul,
                       const uint4 uh) {
    unsigned g0[8], u0[8], g1[8] = {}, u1[8] = {};
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const uint4 e0 = buf[fp8_stage_slot(gr, 16 * h + 4 * qd + t)];
      g0[2 * t] = e0.x; g0[2 * t + 1] = e0.y; u0[2 * t] = e0.z; u0[2 * t + 1] = e0.w;
      if constexpr (Hi) {
        const uint4 e1 = buf[fp8_stage_slot(gr + 8, 16 * h + 4 * qd + t)];
        g1[2 * t] = e1.x; g1[2 * t + 1] = e1.y; u1[2 * t] = e1.z; u1[2 * t + 1] = e1.w;
      }
    }
    mma_e4m3(ag, g0[0], g1[0], g0[1], g1[1], gl.x, gl.y);
    mma_e4m3(ag, g0[2], g1[2], g0[3], g1[3], gl.z, gl.w);
    mma_e4m3(ag, g0[4], g1[4], g0[5], g1[5], gh.x, gh.y);
    mma_e4m3(ag, g0[6], g1[6], g0[7], g1[7], gh.z, gh.w);
    mma_e4m3(au, u0[0], u1[0], u0[1], u1[1], ul.x, ul.y);
    mma_e4m3(au, u0[2], u1[2], u0[3], u1[3], ul.z, ul.w);
    mma_e4m3(au, u0[4], u1[4], u0[5], u1[5], uh.x, uh.y);
    mma_e4m3(au, u0[6], u1[6], u0[7], u1[7], uh.z, uh.w);
  };
  for (int c = 0, b = 0; c < hidden; c += 256, b ^= 1) {  // two chunks of gate and up in flight (128 bytes per lane)
    const bool more = c + 256 < hidden;
    if (more) fp8_stage_load<Hi>(x, rows, hidden, c + 256, raw);  // the next block's activations in flight too
    if (active) {
      const uint4 ga = load_stream(grow + c), gb = load_stream(grow + c + 16);
      const uint4 gc = load_stream(grow + c + 128), gd = load_stream(grow + c + 144);
      const uint4 ua = load_stream(urow + c), ub = load_stream(urow + c + 16);
      const uint4 uc = load_stream(urow + c + 128), ud = load_stream(urow + c + 144);
      one_chunk(qs[b], 0, ga, gb, ua, ub);
      one_chunk(qs[b], 1, gc, gd, uc, ud);
    }
    if (more) fp8_stage_store<Hi>(qs[b ^ 1], rows, ig, iu, raw);
    __syncthreads();
  }
  if (!active) return;
  // D: rows gr (ag[0], ag[1]) and gr + 8 (ag[2], ag[3]); intermediate rows n0 + 2 qd, n0 + 2 qd + 1 (as unstaged)
  const float sg = v.in_gate * v.w_gate, su = v.in_up * v.w_up, idn = 1.0f / v.in_down;
#pragma unroll
  for (int half = 0; half < (Hi ? 2 : 1); ++half) {
    const int r = gr + 8 * half;
    if (r >= rows) continue;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const float g = fminf(bf16r(ag[2 * half + t] * sg), limit);
      const float u = fminf(fmaxf(bf16r(au[2 * half + t] * su), -limit), limit);
      const float h = bf16r(bf16r(g / (1.0f + expf(-g))) * u);
      hq[(static_cast<long long>(j) * 16 + r) * inter + n0 + 2 * qd + t] = e4m3_rn(h * idn);
    }
  }
}

__global__ void __launch_bounds__(kWarps * 32) moe_down_rows(
    const std::uint8_t* __restrict__ hq, int rows, const int* __restrict__ slot_expert, const float* __restrict__ slot_w,
    const int* __restrict__ nslots, const std::uint8_t* __restrict__ gu_base, const std::uint8_t* __restrict__ dn_base,
    const float* __restrict__ scales, int experts, int inter, int hidden, const std::uint8_t* __restrict__ sh_gate_up,
    const std::uint8_t* __restrict__ sh_down, const float* __restrict__ sh_scales, int collapse,
    float* __restrict__ out) {
  glm53_pdl::wait();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c0 = (blockIdx.x * kWarps + warp) * 8;
  if (c0 >= hidden) return;
  const int gr = lane / 4, qd = lane % 4;
  const bool live0 = gr < rows, live1 = gr + 8 < rows;
  float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int ns = *nslots;
  for (int j = 0; j < ns; ++j) {
    const SlotView v = slot_view(slot_expert[j], gu_base, dn_base, scales, experts, inter, hidden, sh_gate_up, sh_down,
                                 sh_scales, collapse);
    const std::uint8_t* wrow = v.down + static_cast<long long>(c0 + gr) * inter + 32 * qd;
    const std::uint8_t* a0 = hq + (static_cast<long long>(j) * 16 + (live0 ? gr : 0)) * inter + 32 * qd;
    const std::uint8_t* a1 = hq + (static_cast<long long>(j) * 16 + (live1 ? gr + 8 : 0)) * inter + 32 * qd;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint4 z = make_uint4(0, 0, 0, 0);
    auto one = [&](int c, const uint4 lo, const uint4 hi) {
      const uint4 p = live0 ? __ldg(reinterpret_cast<const uint4*>(a0 + c)) : z;
      const uint4 pb = live0 ? __ldg(reinterpret_cast<const uint4*>(a0 + c + 16)) : z;
      const uint4 q = live1 ? __ldg(reinterpret_cast<const uint4*>(a1 + c)) : z;
      const uint4 qb = live1 ? __ldg(reinterpret_cast<const uint4*>(a1 + c + 16)) : z;
      mma_e4m3(acc, p.x, q.x, p.y, q.y, lo.x, lo.y);
      mma_e4m3(acc, p.z, q.z, p.w, q.w, lo.z, lo.w);
      mma_e4m3(acc, pb.x, qb.x, pb.y, qb.y, hi.x, hi.y);
      mma_e4m3(acc, pb.z, qb.z, pb.w, qb.w, hi.z, hi.w);
    };
    int c = 0;
    for (; c + 512 <= inter; c += 512) {  // four chunks (128 bytes per lane) in flight
      const uint4 l0 = load_stream(wrow + c), h0 = load_stream(wrow + c + 16);
      const uint4 l1 = load_stream(wrow + c + 128), h1 = load_stream(wrow + c + 144);
      const uint4 l2 = load_stream(wrow + c + 256), h2 = load_stream(wrow + c + 272);
      const uint4 l3 = load_stream(wrow + c + 384), h3 = load_stream(wrow + c + 400);
      one(c, l0, h0); one(c + 128, l1, h1); one(c + 256, l2, h2); one(c + 384, l3, h3);
    }
    for (; c < inter; c += 128) one(c, load_stream(wrow + c), load_stream(wrow + c + 16));
    const float sd = v.in_down * v.w_down;
    const float w0 = live0 ? slot_w[j * 16 + gr] : 0.0f, w1 = live1 ? slot_w[j * 16 + gr + 8] : 0.0f;
    total[0] = fmaf(acc[0], sd * w0, total[0]);
    total[1] = fmaf(acc[1], sd * w0, total[1]);
    total[2] = fmaf(acc[2], sd * w1, total[2]);
    total[3] = fmaf(acc[3], sd * w1, total[3]);
  }
  const int col = c0 + 2 * qd;
  if (live0) { out[static_cast<long long>(gr) * hidden + col] = total[0]; out[static_cast<long long>(gr) * hidden + col + 1] = total[1]; }
  if (live1) { out[static_cast<long long>(gr + 8) * hidden + col] = total[2]; out[static_cast<long long>(gr + 8) * hidden + col + 1] = total[3]; }
}

__device__ __forceinline__ int moe_stage_peer_row(int r, int r0_lim, int r1_lim, int row1_at, bool two_range) {
  if (!two_range) return r < r0_lim ? r : -1;
  if (r < row1_at) return r < r0_lim ? r : -1;
  return (r - row1_at < r1_lim) ? (r0_lim + (r - row1_at)) : -1;
}

// Phase B fused producer+RDMA-stage MoE down kernel: identical slot order & FMA chain as moe_down_rows, writing
// simultaneously to `out` (own partial) and RdmaFabric `send_ring[slot]` (single-range or 2-range joint bank packing)
// and ringing `doorbell` on the last tile (`gridDim.x = hidden / 32`).
__global__ void __launch_bounds__(kWarps * 32) moe_down_rows_rdma_stage(
    const std::uint8_t* __restrict__ hq, int rows, const int* __restrict__ slot_expert, const float* __restrict__ slot_w,
    const int* __restrict__ nslots, const std::uint8_t* __restrict__ gu_base, const std::uint8_t* __restrict__ dn_base,
    const float* __restrict__ scales, int experts, int inter, int hidden, const std::uint8_t* __restrict__ sh_gate_up,
    const std::uint8_t* __restrict__ sh_down, const float* __restrict__ sh_scales, int collapse,
    float* __restrict__ out, mirage::cuda_core::RdmaStageView rv, const int* __restrict__ active,
    const int* __restrict__ rows1, int row1_at) {
  glm53_pdl::wait();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c0 = (blockIdx.x * kWarps + warp) * 8;
  const int gr = lane / 4, qd = lane % 4;
  const bool live0 = gr < rows, live1 = gr + 8 < rows;
  float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int ns = *nslots;
  for (int j = 0; j < ns; ++j) {
    const SlotView v = slot_view(slot_expert[j], gu_base, dn_base, scales, experts, inter, hidden, sh_gate_up, sh_down,
                                 sh_scales, collapse);
    const std::uint8_t* wrow = v.down + static_cast<long long>(c0 + gr) * inter + 32 * qd;
    const std::uint8_t* a0 = hq + (static_cast<long long>(j) * 16 + (live0 ? gr : 0)) * inter + 32 * qd;
    const std::uint8_t* a1 = hq + (static_cast<long long>(j) * 16 + (live1 ? gr + 8 : 0)) * inter + 32 * qd;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint4 z = make_uint4(0, 0, 0, 0);
    auto one = [&](int c, const uint4 lo, const uint4 hi) {
      const uint4 p = live0 ? __ldg(reinterpret_cast<const uint4*>(a0 + c)) : z;
      const uint4 pb = live0 ? __ldg(reinterpret_cast<const uint4*>(a0 + c + 16)) : z;
      const uint4 q = live1 ? __ldg(reinterpret_cast<const uint4*>(a1 + c)) : z;
      const uint4 qb = live1 ? __ldg(reinterpret_cast<const uint4*>(a1 + c + 16)) : z;
      mma_e4m3(acc, p.x, q.x, p.y, q.y, lo.x, lo.y);
      mma_e4m3(acc, p.z, q.z, p.w, q.w, lo.z, lo.w);
      mma_e4m3(acc, pb.x, qb.x, pb.y, qb.y, hi.x, hi.y);
      mma_e4m3(acc, pb.z, qb.z, pb.w, qb.w, hi.z, hi.w);
    };
    int c = 0;
    for (; c + 512 <= inter; c += 512) {
      const uint4 l0 = load_stream(wrow + c), h0 = load_stream(wrow + c + 16);
      const uint4 l1 = load_stream(wrow + c + 128), h1 = load_stream(wrow + c + 144);
      const uint4 l2 = load_stream(wrow + c + 256), h2 = load_stream(wrow + c + 272);
      const uint4 l3 = load_stream(wrow + c + 384), h3 = load_stream(wrow + c + 400);
      one(c, l0, h0); one(c + 128, l1, h1); one(c + 256, l2, h2); one(c + 384, l3, h3);
    }
    for (; c < inter; c += 128) one(c, load_stream(wrow + c), load_stream(wrow + c + 16));
    const float sd = v.in_down * v.w_down;
    const float w0 = live0 ? slot_w[j * 16 + gr] : 0.0f, w1 = live1 ? slot_w[j * 16 + gr + 8] : 0.0f;
    total[0] = fmaf(acc[0], sd * w0, total[0]);
    total[1] = fmaf(acc[1], sd * w0, total[1]);
    total[2] = fmaf(acc[2], sd * w1, total[2]);
    total[3] = fmaf(acc[3], sd * w1, total[3]);
  }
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
      static_cast<std::uint64_t>(send_rows) * static_cast<std::uint64_t>(hidden) * sizeof(float);
  __shared__ std::uint64_t s_seq;
  const std::uint64_t q = mirage::cuda_core::rdma_stage_acquire_slot(rv, send_bytes, blockIdx.x == 0, s_seq);
  const auto slot = static_cast<std::uint32_t>(q % rv.slots);
  float* dst_ring = reinterpret_cast<float*>(rv.send_ring + static_cast<std::size_t>(slot) * rv.max_bytes);
  const int col = c0 + 2 * qd;
  if (live0) {
    out[static_cast<long long>(gr) * hidden + col] = total[0];
    out[static_cast<long long>(gr) * hidden + col + 1] = total[1];
    const int pr0 = moe_stage_peer_row(gr, r0_lim, r1_lim, row1_at, two_range);
    if (pr0 >= 0) {
      dst_ring[static_cast<std::size_t>(pr0) * hidden + col] = total[0];
      dst_ring[static_cast<std::size_t>(pr0) * hidden + col + 1] = total[1];
    }
  }
  if (live1) {
    out[static_cast<long long>(gr + 8) * hidden + col] = total[2];
    out[static_cast<long long>(gr + 8) * hidden + col + 1] = total[3];
    const int pr1 = moe_stage_peer_row(gr + 8, r0_lim, r1_lim, row1_at, two_range);
    if (pr1 >= 0) {
      dst_ring[static_cast<std::size_t>(pr1) * hidden + col] = total[2];
      dst_ring[static_cast<std::size_t>(pr1) * hidden + col + 1] = total[3];
    }
  }
  mirage::cuda_core::rdma_stage_publish_tile(rv, q, gridDim.x);
}

}  // namespace

namespace {
int moe_staged_flag = -1;  // -1: unset (MIRAGE_GLM53_MOE_SMEM, default 1)
}  // namespace

extern "C" void mirage_glm53_moe_set_staged(int on) { moe_staged_flag = on ? 1 : 0; }

extern "C" int mirage_glm53_moe_staged() {
  if (moe_staged_flag < 0) {
    const char* e = std::getenv("MIRAGE_GLM53_MOE_SMEM");
    moe_staged_flag = (e && e[0] == '0') ? 0 : 1;
  }
  return moe_staged_flag;
}

extern "C" cudaError_t mirage_glm53_act_quant_static(const void* x, long long ldx, int rows, int k, float input_scale,
                                                     void* q, long long ldq, cudaStream_t stream) {
  if (rows <= 0 || k <= 0 || !(input_scale > 0.0f)) return cudaErrorInvalidValue;
  const long long total = static_cast<long long>(rows) * k;
  glm53_pdl::launch(act_quant_static, static_cast<unsigned>((total + 255) / 256), 256, 0, stream, 
      static_cast<const __nv_bfloat16*>(x), ldx, rows, k, 1.0f / input_scale, static_cast<std::uint8_t*>(q), ldq);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_w8a8_gemv(const void* qa, long long ldq, int rows, int k, const void* w,
                                              float input_scale, float weight_scale, int n, void* y, long long ldy,
                                              int out_f32, cudaStream_t stream) {
  if (rows <= 0 || rows > 16 || k <= 0 || k % 128 != 0 || n <= 0 || n % 8 != 0 || ldq % 16 != 0)
    return cudaErrorInvalidValue;
  const int ctas = (n / 8 + kWarps - 1) / kWarps;
  const float s = input_scale * weight_scale;
  const auto* qp = static_cast<const std::uint8_t*>(qa);
  const auto* wp = static_cast<const std::uint8_t*>(w);
  if (out_f32)
    glm53_pdl::launch(w8a8_gemv<true>, ctas, kWarps * 32, 0, stream, qp, ldq, rows, k, wp, s, n, y, ldy);
  else
    glm53_pdl::launch(w8a8_gemv<false>, ctas, kWarps * 32, 0, stream, qp, ldq, rows, k, wp, s, n, y, ldy);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_moe_prep(const int* idx, const float* wt, int rows, int top_k, int experts,
                                             int with_shared, int* slot_expert, float* slot_w, int* nslots,
                                             cudaStream_t stream) {
  if (rows <= 0 || rows > 16 || top_k < 0 || top_k > 8 || experts <= 0 || experts > 512 || (top_k == 0 && !with_shared))
    return cudaErrorInvalidValue;
  glm53_pdl::launch(moe_prep, 1, 512, 0, stream, idx, wt, rows, top_k, experts, with_shared, slot_expert, slot_w, nslots);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_moe_rows(const void* x, int rows, int max_slots, const int* slot_expert,
                                             const float* slot_w, const int* nslots, const void* gate_up,
                                             const void* down, const float* scales, int experts, int inter, int hidden,
                                             const void* shared_gate_up, const void* shared_down,
                                             const float* shared_scales, int collapse, float limit, void* hq_scratch,
                                             float* out, cudaStream_t stream) {
  if (rows <= 0 || rows > 16 || max_slots <= 0 || max_slots > kMaxSlots || inter % (8 * kWarps) != 0 ||
      inter % 128 != 0 || hidden % 128 != 0 || hidden % (8 * kWarps) != 0)
    return cudaErrorInvalidValue;
  const auto* gu = static_cast<const std::uint8_t*>(gate_up);
  const auto* dn = static_cast<const std::uint8_t*>(down);
  const auto* sgu = static_cast<const std::uint8_t*>(shared_gate_up);
  const auto* sdn = static_cast<const std::uint8_t*>(shared_down);
  auto* hq = static_cast<std::uint8_t*>(hq_scratch);
  const dim3 grid(inter / (8 * kWarps), max_slots);
  const auto* xb = static_cast<const __nv_bfloat16*>(x);
  if (hidden % 256 == 0 && mirage_glm53_moe_staged()) {  // the staged twins: the same bytes (moe_gate_up_rows_staged)
    if (rows > 8)
      glm53_pdl::launch(moe_gate_up_rows_staged<true>, grid, kWarps * 32, 0, stream, xb, rows, slot_expert, nslots, gu,
                        dn, scales, experts, inter, hidden, sgu, sdn, shared_scales, collapse, limit, hq);
    else
      glm53_pdl::launch(moe_gate_up_rows_staged<false>, grid, kWarps * 32, 0, stream, xb, rows, slot_expert, nslots, gu,
                        dn, scales, experts, inter, hidden, sgu, sdn, shared_scales, collapse, limit, hq);
  } else if (rows > 8)
    glm53_pdl::launch(moe_gate_up_rows<true>, grid, kWarps * 32, 0, stream, static_cast<const __nv_bfloat16*>(x), rows, slot_expert,
                                                             nslots, gu, dn, scales, experts, inter, hidden, sgu, sdn,
                                                             shared_scales, collapse, limit, hq);
  else
    glm53_pdl::launch(moe_gate_up_rows<false>, grid, kWarps * 32, 0, stream, static_cast<const __nv_bfloat16*>(x), rows, slot_expert,
                                                              nslots, gu, dn, scales, experts, inter, hidden, sgu, sdn,
                                                              shared_scales, collapse, limit, hq);
  glm53_pdl::launch(moe_down_rows, hidden / (8 * kWarps), kWarps * 32, 0, stream, hq, rows, slot_expert, slot_w, nslots, gu, dn, scales,
                                                                     experts, inter, hidden, sgu, sdn, shared_scales,
                                                                     collapse, out);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_moe_rows_rdma_stage2(
    const void* x, int rows, int max_slots, const int* slot_expert, const float* slot_w, const int* nslots,
    const void* gate_up, const void* down, const float* scales, int experts, int inter, int hidden,
    const void* shared_gate_up, const void* shared_down, const float* shared_scales, int collapse, float limit,
    void* hq_scratch, float* out, char* send_ring, unsigned long long* sizes, unsigned long long* doorbell,
    const unsigned long long* sent, unsigned long long* seq, const unsigned long long* abort_word, unsigned* staged,
    unsigned slots, unsigned long long max_bytes, const int* active, const int* rows1, int row1_at,
    cudaStream_t stream) {
  if (rows <= 0 || rows > 16 || max_slots <= 0 || max_slots > kMaxSlots || inter % (8 * kWarps) != 0 ||
      inter % 128 != 0 || hidden % 128 != 0 || hidden % (8 * kWarps) != 0 || !send_ring || slots == 0 ||
      static_cast<unsigned long long>(rows) * static_cast<unsigned long long>(hidden) * 4ULL > max_bytes)
    return cudaErrorInvalidValue;
  const auto* gu = static_cast<const std::uint8_t*>(gate_up);
  const auto* dn = static_cast<const std::uint8_t*>(down);
  const auto* sgu = static_cast<const std::uint8_t*>(shared_gate_up);
  const auto* sdn = static_cast<const std::uint8_t*>(shared_down);
  auto* hq = static_cast<std::uint8_t*>(hq_scratch);
  const dim3 grid(inter / (8 * kWarps), max_slots);
  const auto* xb = static_cast<const __nv_bfloat16*>(x);
  if (hidden % 256 == 0 && mirage_glm53_moe_staged()) {
    if (rows > 8)
      glm53_pdl::launch(moe_gate_up_rows_staged<true>, grid, kWarps * 32, 0, stream, xb, rows, slot_expert, nslots, gu,
                        dn, scales, experts, inter, hidden, sgu, sdn, shared_scales, collapse, limit, hq);
    else
      glm53_pdl::launch(moe_gate_up_rows_staged<false>, grid, kWarps * 32, 0, stream, xb, rows, slot_expert, nslots, gu,
                        dn, scales, experts, inter, hidden, sgu, sdn, shared_scales, collapse, limit, hq);
  } else if (rows > 8)
    glm53_pdl::launch(moe_gate_up_rows<true>, grid, kWarps * 32, 0, stream, xb, rows, slot_expert, nslots, gu, dn,
                      scales, experts, inter, hidden, sgu, sdn, shared_scales, collapse, limit, hq);
  else
    glm53_pdl::launch(moe_gate_up_rows<false>, grid, kWarps * 32, 0, stream, xb, rows, slot_expert, nslots, gu, dn,
                      scales, experts, inter, hidden, sgu, sdn, shared_scales, collapse, limit, hq);
  mirage::cuda_core::RdmaStageView rv{send_ring,
                                      reinterpret_cast<std::uint64_t*>(sizes),
                                      reinterpret_cast<std::uint64_t*>(doorbell),
                                      reinterpret_cast<const std::uint64_t*>(sent),
                                      reinterpret_cast<std::uint64_t*>(seq),
                                      reinterpret_cast<const std::uint64_t*>(abort_word),
                                      staged,
                                      static_cast<std::uint32_t>(slots),
                                      static_cast<std::uint64_t>(max_bytes)};
  glm53_pdl::launch(moe_down_rows_rdma_stage, hidden / (8 * kWarps), kWarps * 32, 0, stream, hq, rows, slot_expert,
                    slot_w, nslots, gu, dn, scales, experts, inter, hidden, sgu, sdn, shared_scales, collapse, out, rv,
                    active, rows1, row1_at);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_moe_rows_rdma_stage(
    const void* x, int rows, int max_slots, const int* slot_expert, const float* slot_w, const int* nslots,
    const void* gate_up, const void* down, const float* scales, int experts, int inter, int hidden,
    const void* shared_gate_up, const void* shared_down, const float* shared_scales, int collapse, float limit,
    void* hq_scratch, float* out, char* send_ring, unsigned long long* sizes, unsigned long long* doorbell,
    const unsigned long long* sent, unsigned long long* seq, const unsigned long long* abort_word, unsigned* staged,
    unsigned slots, unsigned long long max_bytes, const int* active, cudaStream_t stream) {
  return mirage_glm53_moe_rows_rdma_stage2(x, rows, max_slots, slot_expert, slot_w, nslots, gate_up, down, scales,
                                           experts, inter, hidden, shared_gate_up, shared_down, shared_scales, collapse,
                                           limit, hq_scratch, out, send_ring, sizes, doorbell, sent, seq, abort_word,
                                           staged, slots, max_bytes, active, nullptr, 0, stream);
}
