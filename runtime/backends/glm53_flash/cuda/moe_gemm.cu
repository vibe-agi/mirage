// Grouped-GEMM MoE for large prefill chunks (RED-SNOW-5.3-FLASH-FP8; moe_gemm.h has the API). The decode / span MoE
// (fp8t.cu moe_rows) streams the union of a 16-row span's routed experts once per span, so a 1024-token prefill chunk
// re-streams popular experts dozens of times. Here all `rows` chunk tokens are routed, permuted by expert into 16-row
// groups (padded per expert), and each expert's gate / up / down is streamed once over its gathered tokens.
//
// Bitwise contract with moe_rows (gated in fp8t_test.cu): the gate / up / down kernels are moe_gate_up_rows /
// moe_down_rows with the row source changed from a span's contiguous rows to this group's gathered tokens -- same
// E4M3 MMA chains, same ascending-K order, same SwiGLU / E4M3 roundings, so the per-(token, expert) results are the
// same bytes regardless of how the tokens were batched. moe_down_rows then does, per token,
//   total = fmaf(acc, in_down * w_down * routing_weight, total)   over the span's union slots in ascending expert id
//           (shared last; a slot the token did not route to has weight 0, an exact fmaf no-op).
// The down kernel here writes the raw FP32 `acc` of each (token, expert) to scratch; a per-token combine replays that
// exact fmaf chain over the token's own experts in ascending id, shared last. Non-routed union slots being no-ops,
// the result is identical to moe_rows whether the token stood alone, in a 16-row span, or in a 1024-token chunk.
#include "mirage/backends/glm53_flash/pdl.cuh"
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

// ------------------------------------------------------- arithmetic shared via cuda_core/sm121_ptx.cuh (bitwise identity)
using mirage::cuda_core::bf16r;
using mirage::cuda_core::ld_l2_v4;
using mirage::cuda_core::mma_e4m3;
__device__ __forceinline__ uint4 load_stream(const void* p) { return mirage::cuda_core::ld_stream_v4<0>(p); }
__device__ __forceinline__ void st_stream_f2(float* p, float a, float b) {
  asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};\n" :: "l"(p), "f"(a), "f"(b) : "memory");
}
__device__ __forceinline__ float4 ld_stream_f4(const float* p) {
  float4 r;
  asm("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];\n"
      : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
      : "l"(p));
  return r;
}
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
  if (collapse) { v.in_gate = v.in_up = scales[6 * experts + 0]; v.in_down = scales[6 * experts + 1]; }
  return v;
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

// ------------------------------------------------------------------------------------------------------- prep
// Expert histogram over idx[rows][top_k].
__global__ void gg_hist(const int* __restrict__ idx, int n, int* __restrict__ count) {
  glm53_pdl::wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  atomicAdd(&count[idx[i]], 1);
}

// One block: ceil(count[e] / 16) groups per active expert, exclusive-scanned into group_offset; group_expert filled
// (routed ascending, then the shared groups = -1); ngroups = {total, first shared group}. (experts <= 512.)
__global__ void __launch_bounds__(512) gg_layout(const int* __restrict__ count, int rows, int experts,
                                                 int* __restrict__ group_offset, int* __restrict__ fill,
                                                 int* __restrict__ group_expert, int* __restrict__ ngroups) {
  glm53_pdl::wait();
  __shared__ int sh[512];
  const int t = threadIdx.x;
  const int ge = (t < experts && count[t] > 0) ? (count[t] + 15) / 16 : 0;
  sh[t] = ge;
  __syncthreads();
  for (int off = 1; off < 512; off <<= 1) {
    const int v = (t >= off) ? sh[t - off] : 0;
    __syncthreads();
    sh[t] += v;
    __syncthreads();
  }
  const int excl = sh[t] - ge;         // group_offset[t]
  const int n_routed = sh[511];        // total routed groups (ge == 0 for t >= experts)
  const int shared_groups = (rows + 15) / 16;
  if (t < experts) { group_offset[t] = excl; fill[t] = 0; for (int i = 0; i < ge; ++i) group_expert[excl + i] = t; }
  for (int s = t; s < shared_groups; s += 512) group_expert[n_routed + s] = -1;
  if (t == 0) { ngroups[0] = n_routed + shared_groups; ngroups[1] = n_routed; }
}

// Scatter each (token, slot) into its expert's next free group row; record the router-order perm row in combine_pos.
__global__ void gg_scatter(const int* __restrict__ idx, const int* __restrict__ group_offset, int rows, int top_k,
                           int* __restrict__ fill, int* __restrict__ perm_token, int* __restrict__ combine_pos) {
  glm53_pdl::wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * top_k) return;
  const int t = i / top_k, e = idx[i];
  const int row = group_offset[e] * 16 + atomicAdd(&fill[e], 1);
  perm_token[row] = t;
  combine_pos[t * (top_k + 1) + (i % top_k)] = row;
}

// The shared expert's groups: token t at row shared_base*16 + t (identity), plus its combine slot.
__global__ void gg_shared(int rows, int top_k, const int* __restrict__ ngroups, int* __restrict__ perm_token,
                          int* __restrict__ combine_pos) {
  glm53_pdl::wait();
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows) return;
  const int row = ngroups[1] * 16 + t;
  perm_token[row] = t;
  combine_pos[t * (top_k + 1) + top_k] = row;
}

// Per token: sort its top_k experts by ascending id (the moe_down_rows slot order), and record each slot's perm row
// and combine coefficient in_down * w_down * routing_weight (the exact `sd * w0` of moe_down_rows); shared slot last.
__global__ void gg_plan(const int* __restrict__ idx, const float* __restrict__ wt, int rows, int top_k, int experts,
                        int collapse, const float* __restrict__ scales, const float* __restrict__ sh_scales,
                        int* __restrict__ combine_pos, float* __restrict__ combine_coef) {
  glm53_pdl::wait();
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows) return;
  int es[8], rw[8];
  float ws[8];
  const int base = t * (top_k + 1);
#pragma unroll
  for (int k = 0; k < 8; ++k)
    if (k < top_k) { es[k] = idx[t * top_k + k]; ws[k] = wt[t * top_k + k]; rw[k] = combine_pos[base + k]; }
  for (int a = 1; a < top_k; ++a) {  // insertion sort by expert id
    const int ke = es[a], kr = rw[a];
    const float kw = ws[a];
    int b = a - 1;
    for (; b >= 0 && es[b] > ke; --b) { es[b + 1] = es[b]; ws[b + 1] = ws[b]; rw[b + 1] = rw[b]; }
    es[b + 1] = ke; ws[b + 1] = kw; rw[b + 1] = kr;
  }
  for (int k = 0; k < top_k; ++k) {
    const int e = es[k];
    const float in_d = collapse ? scales[6 * experts + 1] : scales[5 * experts + e];
    const float sd = in_d * scales[2 * experts + e];
    combine_pos[base + k] = rw[k];
    combine_coef[base + k] = sd * ws[k];
  }
  const float in_d_sh = collapse ? scales[6 * experts + 1] : sh_scales[5];
  combine_coef[base + top_k] = (in_d_sh * sh_scales[2]) * 1.0f;  // shared weight is 1 (moe_down_rows slot_w)
}

// The NVFP4 experts' plan (fp4moe.cu fp4_down_rows): the same ascending-id slot order, coefficient gs_down * weight --
// the one multiply fp4_down_rows feeds its fmaf (gs [3][experts + 1]: gate, up, down; the shared expert at index
// `experts`, routing weight 1, its slot last).
__global__ void gg_plan_fp4(const int* __restrict__ idx, const float* __restrict__ wt, int rows, int top_k,
                            int experts, const float* __restrict__ gs, int* __restrict__ combine_pos,
                            float* __restrict__ combine_coef) {
  glm53_pdl::wait();
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows) return;
  int es[8], rw[8];
  float ws[8];
  const int base = t * (top_k + 1);
#pragma unroll
  for (int k = 0; k < 8; ++k)
    if (k < top_k) { es[k] = idx[t * top_k + k]; ws[k] = wt[t * top_k + k]; rw[k] = combine_pos[base + k]; }
  for (int a = 1; a < top_k; ++a) {  // insertion sort by expert id
    const int ke = es[a], kr = rw[a];
    const float kw = ws[a];
    int b = a - 1;
    for (; b >= 0 && es[b] > ke; --b) { es[b + 1] = es[b]; ws[b + 1] = ws[b]; rw[b + 1] = rw[b]; }
    es[b + 1] = ke; ws[b + 1] = kw; rw[b + 1] = kr;
  }
  const float* gd = gs + 2 * (experts + 1);
  for (int k = 0; k < top_k; ++k) {
    combine_pos[base + k] = rw[k];
    combine_coef[base + k] = gd[es[k]] * ws[k];
  }
  combine_coef[base + top_k] = gd[experts] * 1.0f;  // the shared slot: fp4_down_rows' gd * slot_w (= 1)
}

// --------------------------------------------------------------------------------------- grouped gate / up (-> hq)
// moe_gate_up_rows<true> with the row source gathered through perm_token: group g = blockIdx.y runs expert
// group_expert[g] over the (<= 16) tokens perm_token[g*16 + r], producing hq[(g*16 + r)*inter] = e4m3(SwiGLU / s_in_down).
__global__ void __launch_bounds__(kWarps * 32) gg_gate_up(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ group_expert,
    const int* __restrict__ perm_token, const int* __restrict__ ngroups, const std::uint8_t* __restrict__ gu_base,
    const std::uint8_t* __restrict__ dn_base, const float* __restrict__ scales, int experts, int inter, int hidden,
    const std::uint8_t* __restrict__ sh_gate_up, const std::uint8_t* __restrict__ sh_down,
    const float* __restrict__ sh_scales, int collapse, float limit, std::uint8_t* __restrict__ hq) {
  glm53_pdl::wait();
  const int g = blockIdx.y;
  if (g >= ngroups[0]) return;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n0 = (blockIdx.x * kWarps + warp) * 8;
  if (n0 >= inter) return;
  const SlotView v = slot_view(group_expert[g], gu_base, dn_base, scales, experts, inter, hidden, sh_gate_up, sh_down,
                               sh_scales, collapse);
  const int gr = lane / 4, qd = lane % 4;
  const std::uint8_t* grow = v.gate_up + static_cast<long long>(n0 + gr) * hidden + 32 * qd;
  const std::uint8_t* urow = v.gate_up + static_cast<long long>(inter + n0 + gr) * hidden + 32 * qd;
  const float ig = 1.0f / v.in_gate, iu = 1.0f / v.in_up;
  const int tok0 = perm_token[g * 16 + gr], tok1 = perm_token[g * 16 + gr + 8];
  const bool live0 = tok0 >= 0, live1 = tok1 >= 0;
  const __nv_bfloat16* x0 = x + static_cast<long long>(live0 ? tok0 : 0) * hidden + 32 * qd;
  const __nv_bfloat16* x1 = x + static_cast<long long>(live1 ? tok1 : 0) * hidden + 32 * qd;
  float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f}, au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  auto one_chunk = [&](int c, const uint4 gl, const uint4 gh, const uint4 ul, const uint4 uh) {
    unsigned g0[8], u0[8], g1[8] = {}, u1[8] = {};
    quant_row32(x0, c, ig, iu, live0, g0, u0);
    quant_row32(x1, c, ig, iu, live1, g1, u1);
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
  for (; c + 256 <= hidden; c += 256) {
    const uint4 ga = load_stream(grow + c), gb = load_stream(grow + c + 16);
    const uint4 gc = load_stream(grow + c + 128), gd = load_stream(grow + c + 144);
    const uint4 ua = load_stream(urow + c), ub = load_stream(urow + c + 16);
    const uint4 uc = load_stream(urow + c + 128), ud = load_stream(urow + c + 144);
    one_chunk(c, ga, gb, ua, ub);
    one_chunk(c + 128, gc, gd, uc, ud);
  }
  for (; c < hidden; c += 128)
    one_chunk(c, load_stream(grow + c), load_stream(grow + c + 16), load_stream(urow + c), load_stream(urow + c + 16));
  const float sg = v.in_gate * v.w_gate, su = v.in_up * v.w_up, idn = 1.0f / v.in_down;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const bool live = half ? live1 : live0;
    if (!live) continue;
    const int r = gr + 8 * half;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const float gv = fminf(bf16r(ag[2 * half + t] * sg), limit);
      const float u = fminf(fmaxf(bf16r(au[2 * half + t] * su), -limit), limit);
      const float h = bf16r(bf16r(gv / (1.0f + expf(-gv))) * u);
      hq[(static_cast<long long>(g) * 16 + r) * inter + n0 + 2 * qd + t] = e4m3_rn(h * idn);
    }
  }
}

// ------------------------------------------------------------ grouped gate / up, quantization shared (phase 2d)
// gg_gate_up with each group's activations quantized ONCE per CTA and 128-k chunk instead of once per warp: in
// gg_gate_up every one of a group's inter / 32 CTAs x 4 warps re-runs quant_row32 on the same 16 rows (the kernel is
// bound by that FMUL + cvt work, not by its MMAs). Here a CTA is 8 warps x 8 columns (64 columns, inter / 64 CTAs per
// group); per chunk its 256 threads quantize the group's 16 rows x 128 k for the gate and the up scale into shared
// memory with quant_row32's arithmetic per element (bf16 -> float, * inv, cvt.rn.satfinite.e4m3x2; dead rows 0), and
// every lane reads back exactly the qg / qu words quant_row32 would have built in its registers (row gr / gr + 8,
// bytes [32 qd, 32 qd + 32) of the chunk, natural order). The weights, the MMAs and their order, and the SwiGLU /
// E4M3 epilogue are gg_gate_up's, so hq is the same bytes.
constexpr int kQsWarps = 8;
constexpr int kQsPitch = 128 + 16;  // bytes per quantized row in shared memory (padded against bank conflicts)
__global__ void __launch_bounds__(kQsWarps * 32) gg_gate_up_qs(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ group_expert,
    const int* __restrict__ perm_token, const int* __restrict__ ngroups, const std::uint8_t* __restrict__ gu_base,
    const std::uint8_t* __restrict__ dn_base, const float* __restrict__ scales, int experts, int inter, int hidden,
    const std::uint8_t* __restrict__ sh_gate_up, const std::uint8_t* __restrict__ sh_down,
    const float* __restrict__ sh_scales, int collapse, float limit, std::uint8_t* __restrict__ hq) {
  glm53_pdl::wait();
  const int g = blockIdx.y;
  if (g >= ngroups[0]) return;  // the whole CTA (uniform): no barrier is left half-arrived
  __shared__ __align__(16) std::uint8_t qsg[16][kQsPitch];
  __shared__ __align__(16) std::uint8_t qsu[16][kQsPitch];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n0 = (blockIdx.x * kQsWarps + warp) * 8;
  const bool live_cols = n0 < inter;  // a dead warp still quantizes and meets every barrier
  const SlotView v = slot_view(group_expert[g], gu_base, dn_base, scales, experts, inter, hidden, sh_gate_up, sh_down,
                               sh_scales, collapse);
  const int gr = lane / 4, qd = lane % 4;
  const std::uint8_t* grow = v.gate_up + static_cast<long long>(live_cols ? n0 + gr : 0) * hidden + 32 * qd;
  const std::uint8_t* urow = v.gate_up + static_cast<long long>(inter + (live_cols ? n0 + gr : 0)) * hidden + 32 * qd;
  const float ig = 1.0f / v.in_gate, iu = 1.0f / v.in_up;
  const bool live0 = perm_token[g * 16 + gr] >= 0, live1 = perm_token[g * 16 + gr + 8] >= 0;
  // the quantizer's share: thread t -> row qr = t / 16, elements [8 * (t % 16), +8) of the 128-k chunk
  const int qr = threadIdx.x / 16, qe = 8 * (threadIdx.x % 16);
  const int qtok = perm_token[g * 16 + qr];
  const __nv_bfloat16* qx = x + static_cast<long long>(qtok >= 0 ? qtok : 0) * hidden + qe;
  float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f}, au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int c = 0; c < hidden; c += 128) {
    // weights first (independent of the barrier), as gg_gate_up streams them
    uint4 gl = make_uint4(0, 0, 0, 0), gh = gl, ul = gl, uh = gl;
    if (live_cols) {
      gl = load_stream(grow + c); gh = load_stream(grow + c + 16);
      ul = load_stream(urow + c); uh = load_stream(urow + c + 16);
    }
    if (qtok >= 0) {  // quant_row32's arithmetic for these 8 elements (one of its t-steps)
      const uint4 raw = __ldg(reinterpret_cast<const uint4*>(qx + c));
      const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
      const float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
      *reinterpret_cast<uint2*>(&qsg[qr][qe]) =
          make_uint2(pack_e4m3x4(f0.x * ig, f0.y * ig, f1.x * ig, f1.y * ig), pack_e4m3x4(f2.x * ig, f2.y * ig, f3.x * ig, f3.y * ig));
      *reinterpret_cast<uint2*>(&qsu[qr][qe]) =
          make_uint2(pack_e4m3x4(f0.x * iu, f0.y * iu, f1.x * iu, f1.y * iu), pack_e4m3x4(f2.x * iu, f2.y * iu, f3.x * iu, f3.y * iu));
    } else {
      *reinterpret_cast<uint2*>(&qsg[qr][qe]) = make_uint2(0u, 0u);
      *reinterpret_cast<uint2*>(&qsu[qr][qe]) = make_uint2(0u, 0u);
    }
    __syncthreads();
    if (live_cols) {
      unsigned g0[8], u0[8], g1[8], u1[8];
      const uint4* pg0 = reinterpret_cast<const uint4*>(&qsg[gr][32 * qd]);
      const uint4* pu0 = reinterpret_cast<const uint4*>(&qsu[gr][32 * qd]);
      const uint4* pg1 = reinterpret_cast<const uint4*>(&qsg[gr + 8][32 * qd]);
      const uint4* pu1 = reinterpret_cast<const uint4*>(&qsu[gr + 8][32 * qd]);
      const uint4 a = pg0[0], b = pg0[1], cc = pu0[0], d = pu0[1], e = pg1[0], f = pg1[1], h = pu1[0], i = pu1[1];
      g0[0] = a.x; g0[1] = a.y; g0[2] = a.z; g0[3] = a.w; g0[4] = b.x; g0[5] = b.y; g0[6] = b.z; g0[7] = b.w;
      u0[0] = cc.x; u0[1] = cc.y; u0[2] = cc.z; u0[3] = cc.w; u0[4] = d.x; u0[5] = d.y; u0[6] = d.z; u0[7] = d.w;
      g1[0] = e.x; g1[1] = e.y; g1[2] = e.z; g1[3] = e.w; g1[4] = f.x; g1[5] = f.y; g1[6] = f.z; g1[7] = f.w;
      u1[0] = h.x; u1[1] = h.y; u1[2] = h.z; u1[3] = h.w; u1[4] = i.x; u1[5] = i.y; u1[6] = i.z; u1[7] = i.w;
      if (!live0) { for (int j = 0; j < 8; ++j) { g0[j] = 0u; u0[j] = 0u; } }  // as quant_row32 (already 0)
      if (!live1) { for (int j = 0; j < 8; ++j) { g1[j] = 0u; u1[j] = 0u; } }
      // gg_gate_up's one_chunk, verbatim
      mma_e4m3(ag, g0[0], g1[0], g0[1], g1[1], gl.x, gl.y);
      mma_e4m3(ag, g0[2], g1[2], g0[3], g1[3], gl.z, gl.w);
      mma_e4m3(ag, g0[4], g1[4], g0[5], g1[5], gh.x, gh.y);
      mma_e4m3(ag, g0[6], g1[6], g0[7], g1[7], gh.z, gh.w);
      mma_e4m3(au, u0[0], u1[0], u0[1], u1[1], ul.x, ul.y);
      mma_e4m3(au, u0[2], u1[2], u0[3], u1[3], ul.z, ul.w);
      mma_e4m3(au, u0[4], u1[4], u0[5], u1[5], uh.x, uh.y);
      mma_e4m3(au, u0[6], u1[6], u0[7], u1[7], uh.z, uh.w);
    }
    __syncthreads();  // the next chunk overwrites the shared rows
  }
  if (!live_cols) return;
  const float sg = v.in_gate * v.w_gate, su = v.in_up * v.w_up, idn = 1.0f / v.in_down;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const bool live = half ? live1 : live0;
    if (!live) continue;
    const int r = gr + 8 * half;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const float gv = fminf(bf16r(ag[2 * half + t] * sg), limit);
      const float u = fminf(fmaxf(bf16r(au[2 * half + t] * su), -limit), limit);
      const float h = bf16r(bf16r(gv / (1.0f + expf(-gv))) * u);
      hq[(static_cast<long long>(g) * 16 + r) * inter + n0 + 2 * qd + t] = e4m3_rn(h * idn);
    }
  }
}

// --------------------------------------------------------------------------------------- grouped down (-> raw acc)
// moe_down_rows' per-slot accumulation, but one group's expert alone and writing the raw FP32 acc (no scaling, no
// weight, no cross-slot sum): acc[(g*16 + r)*hidden + col] = sum_n hq[row][n] * w_down[col][n]. The combine applies
// in_down * w_down * weight and sums across the token's experts.
__global__ void __launch_bounds__(kWarps * 32) gg_down(
    const std::uint8_t* __restrict__ hq, const int* __restrict__ group_expert, const int* __restrict__ perm_token,
    const int* __restrict__ ngroups, const std::uint8_t* __restrict__ gu_base, const std::uint8_t* __restrict__ dn_base,
    const float* __restrict__ scales, int experts, int inter, int hidden, const std::uint8_t* __restrict__ sh_gate_up,
    const std::uint8_t* __restrict__ sh_down, const float* __restrict__ sh_scales, int collapse,
    float* __restrict__ acc_out) {
  glm53_pdl::wait();
  const int g = blockIdx.y;
  if (g >= ngroups[0]) return;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c0 = (blockIdx.x * kWarps + warp) * 8;
  if (c0 >= hidden) return;
  const SlotView v = slot_view(group_expert[g], gu_base, dn_base, scales, experts, inter, hidden, sh_gate_up, sh_down,
                               sh_scales, collapse);
  const int gr = lane / 4, qd = lane % 4;
  const int tok0 = perm_token[g * 16 + gr], tok1 = perm_token[g * 16 + gr + 8];
  const bool live0 = tok0 >= 0, live1 = tok1 >= 0;
  const std::uint8_t* wrow = v.down + static_cast<long long>(c0 + gr) * inter + 32 * qd;
  const std::uint8_t* a0 = hq + (static_cast<long long>(g) * 16 + gr) * inter + 32 * qd;
  const std::uint8_t* a1 = hq + (static_cast<long long>(g) * 16 + gr + 8) * inter + 32 * qd;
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
  const int col = c0 + 2 * qd;
  const long long r0 = (static_cast<long long>(g) * 16 + gr) * hidden;
  const long long r1 = (static_cast<long long>(g) * 16 + gr + 8) * hidden;
  if (live0) { acc_out[r0 + col] = acc[0]; acc_out[r0 + col + 1] = acc[1]; }
  if (live1) { acc_out[r1 + col] = acc[2]; acc_out[r1 + col + 1] = acc[3]; }
}

// ------------------------------------------------- Phase B: L2-resident expert-loop gate/up & down (cuda_core)
// Each elected CTA owns up to kEloopMaxGrp contiguous 16-row groups of a single expert (reverse scheduled so the
// large shared expert launches first). Weights are loaded ONCE per BG-group sub-batch via 256B L2-cached loads and
// reused in registers across BG groups (and across sub-batches in L2), while keeping every (token, expert)'s E4M3
// quantization, MMA chain, and SwiGLU epilogue 100% bit-identical to gg_gate_up / gg_down.
constexpr int kEloopMaxGrp = 16;

template <int BG>
__global__ void __launch_bounds__(kQsWarps * 32) gg_gate_up_eloop(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ group_expert,
    const int* __restrict__ perm_token, const int* __restrict__ ngroups, const std::uint8_t* __restrict__ gu_base,
    const std::uint8_t* __restrict__ dn_base, const float* __restrict__ scales, int experts, int inter, int hidden,
    const std::uint8_t* __restrict__ sh_gate_up, const std::uint8_t* __restrict__ sh_down,
    const float* __restrict__ sh_scales, int collapse, float limit, std::uint8_t* __restrict__ hq) {
  glm53_pdl::wait();
  mirage::cuda_core::MoeExpertTile tile{};
  if (!mirage::cuda_core::moe_elect_expert_tile(static_cast<int>(blockIdx.y), group_expert, ngroups, kEloopMaxGrp, tile))
    return;
  __shared__ __align__(16) std::uint8_t qsg[BG][16][kQsPitch];
  __shared__ __align__(16) std::uint8_t qsu[BG][16][kQsPitch];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n0 = (blockIdx.x * kQsWarps + warp) * 8;
  const bool live_cols = n0 < inter;
  const SlotView v = slot_view(tile.expert, gu_base, dn_base, scales, experts, inter, hidden, sh_gate_up, sh_down,
                               sh_scales, collapse);
  const int gr = lane / 4, qd = lane % 4;
  const std::uint8_t* grow = v.gate_up + static_cast<long long>(live_cols ? n0 + gr : 0) * hidden + 32 * qd;
  const std::uint8_t* urow = v.gate_up + static_cast<long long>(inter + (live_cols ? n0 + gr : 0)) * hidden + 32 * qd;
  const float ig = 1.0f / v.in_gate, iu = 1.0f / v.in_up;
  const float sg = v.in_gate * v.w_gate, su = v.in_up * v.w_up, idn = 1.0f / v.in_down;
  const int qr = threadIdx.x / 16, qe = 8 * (threadIdx.x % 16);
  for (int g0 = tile.g_start; g0 < tile.g_end; g0 += BG) {
    const int ng = (tile.g_end - g0 < BG) ? (tile.g_end - g0) : BG;
    int qtok[BG];
    unsigned live_mask = 0u;  // bits 0..BG-1: live0, bits BG..2*BG-1: live1
#pragma unroll
    for (int b = 0; b < BG; ++b) {
      if (b < ng) {
        const int g = g0 + b;
        qtok[b] = perm_token[g * 16 + qr];
        if (perm_token[g * 16 + gr] >= 0) live_mask |= (1u << b);
        if (perm_token[g * 16 + gr + 8] >= 0) live_mask |= (1u << (BG + b));
      } else {
        qtok[b] = -1;
      }
    }
    float ag[BG][4], au[BG][4];
#pragma unroll
    for (int b = 0; b < BG; ++b) {
      ag[b][0] = ag[b][1] = ag[b][2] = ag[b][3] = 0.0f;
      au[b][0] = au[b][1] = au[b][2] = au[b][3] = 0.0f;
    }
    for (int c = 0; c < hidden; c += 128) {
      uint4 gl = make_uint4(0, 0, 0, 0), gh = gl, ul = gl, uh = gl;
      if (live_cols) {
        gl = ld_l2_v4(grow + c);
        gh = ld_l2_v4(grow + c + 16);
        ul = ld_l2_v4(urow + c);
        uh = ld_l2_v4(urow + c + 16);
      }
#pragma unroll
      for (int b = 0; b < BG; ++b) {
        if (b < ng) {
          if (qtok[b] >= 0) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                x + static_cast<long long>(qtok[b]) * hidden + qe + c));
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
            const float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
            *reinterpret_cast<uint2*>(&qsg[b][qr][qe]) =
                make_uint2(pack_e4m3x4(f0.x * ig, f0.y * ig, f1.x * ig, f1.y * ig),
                           pack_e4m3x4(f2.x * ig, f2.y * ig, f3.x * ig, f3.y * ig));
            *reinterpret_cast<uint2*>(&qsu[b][qr][qe]) =
                make_uint2(pack_e4m3x4(f0.x * iu, f0.y * iu, f1.x * iu, f1.y * iu),
                           pack_e4m3x4(f2.x * iu, f2.y * iu, f3.x * iu, f3.y * iu));
          } else {
            *reinterpret_cast<uint2*>(&qsg[b][qr][qe]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&qsu[b][qr][qe]) = make_uint2(0u, 0u);
          }
        }
      }
      __syncthreads();
      if (live_cols) {
#pragma unroll
        for (int b = 0; b < BG; ++b) {
          if (b < ng) {
            const uint4* pg0 = reinterpret_cast<const uint4*>(&qsg[b][gr][32 * qd]);
            const uint4* pu0 = reinterpret_cast<const uint4*>(&qsu[b][gr][32 * qd]);
            const uint4* pg1 = reinterpret_cast<const uint4*>(&qsg[b][gr + 8][32 * qd]);
            const uint4* pu1 = reinterpret_cast<const uint4*>(&qsu[b][gr + 8][32 * qd]);
            const uint4 a = pg0[0], bb = pg0[1], cc = pu0[0], dd = pu0[1];
            const uint4 ee = pg1[0], ff = pg1[1], hh = pu1[0], ii = pu1[1];
            mma_e4m3(ag[b], a.x, ee.x, a.y, ee.y, gl.x, gl.y);
            mma_e4m3(ag[b], a.z, ee.z, a.w, ee.w, gl.z, gl.w);
            mma_e4m3(ag[b], bb.x, ff.x, bb.y, ff.y, gh.x, gh.y);
            mma_e4m3(ag[b], bb.z, ff.z, bb.w, ff.w, gh.z, gh.w);
            mma_e4m3(au[b], cc.x, hh.x, cc.y, hh.y, ul.x, ul.y);
            mma_e4m3(au[b], cc.z, hh.z, cc.w, hh.w, ul.z, ul.w);
            mma_e4m3(au[b], dd.x, ii.x, dd.y, ii.y, uh.x, uh.y);
            mma_e4m3(au[b], dd.z, ii.z, dd.w, ii.w, uh.z, uh.w);
          }
        }
      }
      __syncthreads();
    }
    if (live_cols) {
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
              const float gv = fminf(bf16r(ag[b][2 * half + t] * sg), limit);
              const float u = fminf(fmaxf(bf16r(au[b][2 * half + t] * su), -limit), limit);
              const float h = bf16r(bf16r(gv / (1.0f + expf(-gv))) * u);
              hq[(g * 16 + r) * inter + n0 + 2 * qd + t] = e4m3_rn(h * idn);
            }
          }
        }
      }
    }
  }
}

// --------------------------------------------- Prefill #3: Pre-quantized E4M3 activations (collapse != 0, bit-exact)
// Quantizes x[rows][hidden] BF16 -> xq[rows][hidden] E4M3 ONCE per chunk using scales[6 * experts + 0] (the single
// layer-wide in_gate == in_up scale when collapse != 0), matching quant_row32's exact BF16->FP32->*inv->E4M3 chain.
__global__ void gg_prequant_x_single(const __nv_bfloat16* __restrict__ x, long long elems8,
                                     const float* __restrict__ scales, int experts, std::uint8_t* __restrict__ xq) {
  glm53_pdl::wait();
  const long long idx8 = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx8 >= elems8) return;
  const float inv = 1.0f / scales[6 * experts + 0];
  const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x + idx8 * 8));
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
  const float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
  *reinterpret_cast<uint2*>(xq + idx8 * 8) =
      make_uint2(pack_e4m3x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv),
                 pack_e4m3x4(f2.x * inv, f2.y * inv, f3.x * inv, f3.y * inv));
}

// L2-resident expert-loop gate/up reading pre-quantized E4M3 xq[rows][hidden] (half the shared memory, half the smem
// loads, zero redundant BF16->E4M3 ALU, 100% bit-exact with gg_gate_up_eloop when collapse != 0).
template <int BG>
__global__ void __launch_bounds__(kQsWarps * 32) gg_gate_up_eloop_prequant(
    const std::uint8_t* __restrict__ xq, const int* __restrict__ group_expert,
    const int* __restrict__ perm_token, const int* __restrict__ ngroups, const std::uint8_t* __restrict__ gu_base,
    const std::uint8_t* __restrict__ dn_base, const float* __restrict__ scales, int experts, int inter, int hidden,
    const std::uint8_t* __restrict__ sh_gate_up, const std::uint8_t* __restrict__ sh_down,
    const float* __restrict__ sh_scales, float limit, std::uint8_t* __restrict__ hq) {
  glm53_pdl::wait();
  mirage::cuda_core::MoeExpertTile tile{};
  if (!mirage::cuda_core::moe_elect_expert_tile(static_cast<int>(blockIdx.y), group_expert, ngroups, kEloopMaxGrp, tile))
    return;
  __shared__ __align__(16) std::uint8_t qs[BG][16][kQsPitch];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n0 = (blockIdx.x * kQsWarps + warp) * 8;
  const bool live_cols = n0 < inter;
  const SlotView v = slot_view(tile.expert, gu_base, dn_base, scales, experts, inter, hidden, sh_gate_up, sh_down,
                               sh_scales, 1);
  const int gr = lane / 4, qd = lane % 4;
  const std::uint8_t* grow = v.gate_up + static_cast<long long>(live_cols ? n0 + gr : 0) * hidden + 32 * qd;
  const std::uint8_t* urow = v.gate_up + static_cast<long long>(inter + (live_cols ? n0 + gr : 0)) * hidden + 32 * qd;
  const float sg = v.in_gate * v.w_gate, su = v.in_up * v.w_up, idn = 1.0f / v.in_down;
  const int qr = threadIdx.x / 16, qe = 8 * (threadIdx.x % 16);
  for (int g0 = tile.g_start; g0 < tile.g_end; g0 += BG) {
    const int ng = (tile.g_end - g0 < BG) ? (tile.g_end - g0) : BG;
    int qtok[BG];
    unsigned live_mask = 0u;
#pragma unroll
    for (int b = 0; b < BG; ++b) {
      if (b < ng) {
        const int g = g0 + b;
        qtok[b] = perm_token[g * 16 + qr];
        if (perm_token[g * 16 + gr] >= 0) live_mask |= (1u << b);
        if (perm_token[g * 16 + gr + 8] >= 0) live_mask |= (1u << (BG + b));
      } else {
        qtok[b] = -1;
      }
    }
    float ag[BG][4], au[BG][4];
#pragma unroll
    for (int b = 0; b < BG; ++b) {
      ag[b][0] = ag[b][1] = ag[b][2] = ag[b][3] = 0.0f;
      au[b][0] = au[b][1] = au[b][2] = au[b][3] = 0.0f;
    }
    for (int c = 0; c < hidden; c += 128) {
      uint4 gl = make_uint4(0, 0, 0, 0), gh = gl, ul = gl, uh = gl;
      if (live_cols) {
        gl = ld_l2_v4(grow + c);
        gh = ld_l2_v4(grow + c + 16);
        ul = ld_l2_v4(urow + c);
        uh = ld_l2_v4(urow + c + 16);
      }
#pragma unroll
      for (int b = 0; b < BG; ++b) {
        if (b < ng) {
          if (qtok[b] >= 0) {
            *reinterpret_cast<uint2*>(&qs[b][qr][qe]) =
                __ldg(reinterpret_cast<const uint2*>(xq + static_cast<long long>(qtok[b]) * hidden + qe + c));
          } else {
            *reinterpret_cast<uint2*>(&qs[b][qr][qe]) = make_uint2(0u, 0u);
          }
        }
      }
      __syncthreads();
      if (live_cols) {
#pragma unroll
        for (int b = 0; b < BG; ++b) {
          if (b < ng) {
            const uint4* p0 = reinterpret_cast<const uint4*>(&qs[b][gr][32 * qd]);
            const uint4* p1 = reinterpret_cast<const uint4*>(&qs[b][gr + 8][32 * qd]);
            const uint4 a = p0[0], bb = p0[1], ee = p1[0], ff = p1[1];
            mma_e4m3(ag[b], a.x, ee.x, a.y, ee.y, gl.x, gl.y);
            mma_e4m3(ag[b], a.z, ee.z, a.w, ee.w, gl.z, gl.w);
            mma_e4m3(ag[b], bb.x, ff.x, bb.y, ff.y, gh.x, gh.y);
            mma_e4m3(ag[b], bb.z, ff.z, bb.w, ff.w, gh.z, gh.w);
            mma_e4m3(au[b], a.x, ee.x, a.y, ee.y, ul.x, ul.y);
            mma_e4m3(au[b], a.z, ee.z, a.w, ee.w, ul.z, ul.w);
            mma_e4m3(au[b], bb.x, ff.x, bb.y, ff.y, uh.x, uh.y);
            mma_e4m3(au[b], bb.z, ff.z, bb.w, ff.w, uh.z, uh.w);
          }
        }
      }
      __syncthreads();
    }
    if (live_cols) {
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
              const float gv = fminf(bf16r(ag[b][2 * half + t] * sg), limit);
              const float u = fminf(fmaxf(bf16r(au[b][2 * half + t] * su), -limit), limit);
              const float h = bf16r(bf16r(gv / (1.0f + expf(-gv))) * u);
              hq[(g * 16 + r) * inter + n0 + 2 * qd + t] = e4m3_rn(h * idn);
            }
          }
        }
      }
    }
  }
}

template <int BG>
__global__ void __launch_bounds__(kWarps * 32) gg_down_eloop(
    const std::uint8_t* __restrict__ hq, const int* __restrict__ group_expert, const int* __restrict__ perm_token,
    const int* __restrict__ ngroups, const std::uint8_t* __restrict__ gu_base, const std::uint8_t* __restrict__ dn_base,
    const float* __restrict__ scales, int experts, int inter, int hidden, const std::uint8_t* __restrict__ sh_gate_up,
    const std::uint8_t* __restrict__ sh_down, const float* __restrict__ sh_scales, int collapse,
    float* __restrict__ acc_out) {
  glm53_pdl::wait();
  mirage::cuda_core::MoeExpertTile tile{};
  if (!mirage::cuda_core::moe_elect_expert_tile(static_cast<int>(blockIdx.y), group_expert, ngroups, kEloopMaxGrp, tile))
    return;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c0 = (blockIdx.x * kWarps + warp) * 8;
  if (c0 >= hidden) return;
  const SlotView v = slot_view(tile.expert, gu_base, dn_base, scales, experts, inter, hidden, sh_gate_up, sh_down,
                               sh_scales, collapse);
  const int gr = lane / 4, qd = lane % 4;
  const std::uint8_t* wrow = v.down + static_cast<long long>(c0 + gr) * inter + 32 * qd;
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
    uint4 lo = ld_l2_v4(wrow), hi = ld_l2_v4(wrow + 16);
    for (int c = 0; c < inter; c += 128) {
      uint4 lo_n = z, hi_n = z;
      if (c + 128 < inter) {
        lo_n = ld_l2_v4(wrow + c + 128);
        hi_n = ld_l2_v4(wrow + c + 144);
      }
#pragma unroll
      for (int b = 0; b < BG; ++b) {
        if (b < ng) {
          const long long g = g0 + b;
          const bool l0 = (live_mask >> b) & 1u;
          const bool l1 = (live_mask >> (BG + b)) & 1u;
          const std::uint8_t* a0 = hq + (g * 16 + gr) * inter + 32 * qd + c;
          const std::uint8_t* a1 = hq + (g * 16 + gr + 8) * inter + 32 * qd + c;
          const uint4 p = l0 ? __ldg(reinterpret_cast<const uint4*>(a0)) : z;
          const uint4 pb = l0 ? __ldg(reinterpret_cast<const uint4*>(a0 + 16)) : z;
          const uint4 q = l1 ? __ldg(reinterpret_cast<const uint4*>(a1)) : z;
          const uint4 qb = l1 ? __ldg(reinterpret_cast<const uint4*>(a1 + 16)) : z;
          mma_e4m3(acc[b], p.x, q.x, p.y, q.y, lo.x, lo.y);
          mma_e4m3(acc[b], p.z, q.z, p.w, q.w, lo.z, lo.w);
          mma_e4m3(acc[b], pb.x, qb.x, pb.y, qb.y, hi.x, hi.y);
          mma_e4m3(acc[b], pb.z, qb.z, pb.w, qb.w, hi.z, hi.w);
        }
      }
      lo = lo_n;
      hi = hi_n;
    }
#pragma unroll
    for (int b = 0; b < BG; ++b) {
      if (b < ng) {
        const long long g = g0 + b;
        if ((live_mask >> b) & 1u) {
          const long long r0 = (g * 16 + gr) * hidden;
          st_stream_f2(acc_out + r0 + col, acc[b][0], acc[b][1]);
        }
        if ((live_mask >> (BG + b)) & 1u) {
          const long long r1 = (g * 16 + gr + 8) * hidden;
          st_stream_f2(acc_out + r1 + col, acc[b][2], acc[b][3]);
        }
      }
    }
  }
}

// Opt-in Prefill #3 (MIRAGE_GLM53_MOE_ATOMIC_COMBINE=1): invert combine_pos/combine_coef -> perm_coef[perm_row] in the
// first max_groups*16 floats of acc_scratch, then scatter-add directly into zeroed `out` via atomicAdd (eliminating
// the ~604 MB acc_out write + ~604 MB read per layer).
__global__ void gg_build_perm_coef(const int* __restrict__ combine_pos, const float* __restrict__ combine_coef, int n,
                                   float* __restrict__ perm_coef) {
  glm53_pdl::wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  perm_coef[combine_pos[i]] = combine_coef[i];
}

template <int BG>
__global__ void __launch_bounds__(kWarps * 32) gg_down_eloop_atomic(
    const std::uint8_t* __restrict__ hq, const int* __restrict__ group_expert, const int* __restrict__ perm_token,
    const float* __restrict__ perm_coef, const int* __restrict__ ngroups, const std::uint8_t* __restrict__ gu_base,
    const std::uint8_t* __restrict__ dn_base, const float* __restrict__ scales, int experts, int inter, int hidden,
    const std::uint8_t* __restrict__ sh_gate_up, const std::uint8_t* __restrict__ sh_down,
    const float* __restrict__ sh_scales, int collapse, float* __restrict__ out) {
  glm53_pdl::wait();
  mirage::cuda_core::MoeExpertTile tile{};
  if (!mirage::cuda_core::moe_elect_expert_tile(static_cast<int>(blockIdx.y), group_expert, ngroups, kEloopMaxGrp, tile))
    return;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c0 = (blockIdx.x * kWarps + warp) * 8;
  if (c0 >= hidden) return;
  const SlotView v = slot_view(tile.expert, gu_base, dn_base, scales, experts, inter, hidden, sh_gate_up, sh_down,
                               sh_scales, collapse);
  const int gr = lane / 4, qd = lane % 4;
  const std::uint8_t* wrow = v.down + static_cast<long long>(c0 + gr) * inter + 32 * qd;
  const uint4 z = make_uint4(0, 0, 0, 0);
  const int col = c0 + 2 * qd;
  for (int g0 = tile.g_start; g0 < tile.g_end; g0 += BG) {
    const int ng = (tile.g_end - g0 < BG) ? (tile.g_end - g0) : BG;
    int tok0[BG], tok1[BG];
    float cf0[BG], cf1[BG];
#pragma unroll
    for (int b = 0; b < BG; ++b) {
      if (b < ng) {
        const int r0 = (g0 + b) * 16 + gr, r1 = r0 + 8;
        tok0[b] = perm_token[r0];
        tok1[b] = perm_token[r1];
        cf0[b] = tok0[b] >= 0 ? perm_coef[r0] : 0.0f;
        cf1[b] = tok1[b] >= 0 ? perm_coef[r1] : 0.0f;
      } else {
        tok0[b] = tok1[b] = -1;
        cf0[b] = cf1[b] = 0.0f;
      }
    }
    float acc[BG][4];
#pragma unroll
    for (int b = 0; b < BG; ++b) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.0f;
    uint4 lo = ld_l2_v4(wrow), hi = ld_l2_v4(wrow + 16);
    for (int c = 0; c < inter; c += 128) {
      uint4 lo_n = z, hi_n = z;
      if (c + 128 < inter) {
        lo_n = ld_l2_v4(wrow + c + 128);
        hi_n = ld_l2_v4(wrow + c + 144);
      }
#pragma unroll
      for (int b = 0; b < BG; ++b) {
        if (b < ng) {
          const long long g = g0 + b;
          const bool l0 = tok0[b] >= 0, l1 = tok1[b] >= 0;
          const std::uint8_t* a0 = hq + (g * 16 + gr) * inter + 32 * qd + c;
          const std::uint8_t* a1 = hq + (g * 16 + gr + 8) * inter + 32 * qd + c;
          const uint4 p = l0 ? __ldg(reinterpret_cast<const uint4*>(a0)) : z;
          const uint4 pb = l0 ? __ldg(reinterpret_cast<const uint4*>(a0 + 16)) : z;
          const uint4 q = l1 ? __ldg(reinterpret_cast<const uint4*>(a1)) : z;
          const uint4 qb = l1 ? __ldg(reinterpret_cast<const uint4*>(a1 + 16)) : z;
          mma_e4m3(acc[b], p.x, q.x, p.y, q.y, lo.x, lo.y);
          mma_e4m3(acc[b], p.z, q.z, p.w, q.w, lo.z, lo.w);
          mma_e4m3(acc[b], pb.x, qb.x, pb.y, qb.y, hi.x, hi.y);
          mma_e4m3(acc[b], pb.z, qb.z, pb.w, qb.w, hi.z, hi.w);
        }
      }
      lo = lo_n;
      hi = hi_n;
    }
#pragma unroll
    for (int b = 0; b < BG; ++b) {
      if (b < ng) {
        if (tok0[b] >= 0) {
          const long long o0 = static_cast<long long>(tok0[b]) * hidden + col;
          atomicAdd(&out[o0], acc[b][0] * cf0[b]);
          atomicAdd(&out[o0 + 1], acc[b][1] * cf0[b]);
        }
        if (tok1[b] >= 0) {
          const long long o1 = static_cast<long long>(tok1[b]) * hidden + col;
          atomicAdd(&out[o1], acc[b][2] * cf1[b]);
          atomicAdd(&out[o1 + 1], acc[b][3] * cf1[b]);
        }
      }
    }
  }
}

// ------------------------------------------------ Prefill #2: Chunk-wide exact ModelOpt FP8 W8A8 Dense FFN
// Replaces the 16-row moe_rows loop on the 3 dense FFN layers (i_dense = 3072, H = 4096), streaming dense weights
// once per 256-token CTA tile instead of every 16 rows while staying 100% bit-identical to moe_rows.
constexpr int kDenseTileGrp = 16;  // up to 16 x 16 = 256 rows per CTA

__global__ void dense_prequant_x(const __nv_bfloat16* __restrict__ x, long long elems8,
                                 const float* __restrict__ scales, std::uint8_t* __restrict__ xq_g,
                                 std::uint8_t* __restrict__ xq_u) {
  glm53_pdl::wait();
  const long long idx8 = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx8 >= elems8) return;
  const float in_g = scales[3], in_u = scales[4];
  const float ig = 1.0f / in_g, iu = 1.0f / in_u;
  const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x + idx8 * 8));
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
  const float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
  const uint2 qg = make_uint2(pack_e4m3x4(f0.x * ig, f0.y * ig, f1.x * ig, f1.y * ig),
                              pack_e4m3x4(f2.x * ig, f2.y * ig, f3.x * ig, f3.y * ig));
  *reinterpret_cast<uint2*>(xq_g + idx8 * 8) = qg;
  if (in_u != in_g) {
    *reinterpret_cast<uint2*>(xq_u + idx8 * 8) =
        make_uint2(pack_e4m3x4(f0.x * iu, f0.y * iu, f1.x * iu, f1.y * iu),
                   pack_e4m3x4(f2.x * iu, f2.y * iu, f3.x * iu, f3.y * iu));
  }
}

template <int BG>
__global__ void __launch_bounds__(kQsWarps * 32) dense_gate_up_chunk(
    const std::uint8_t* __restrict__ xq_g, const std::uint8_t* __restrict__ xq_u, int rows,
    const std::uint8_t* __restrict__ gate_up, const float* __restrict__ scales, int inter, int hidden, float limit,
    std::uint8_t* __restrict__ hq) {
  glm53_pdl::wait();
  const int total_groups = (rows + 15) / 16;
  const int g_start = static_cast<int>(blockIdx.y) * kDenseTileGrp;
  if (g_start >= total_groups) return;
  const int g_end = (total_groups - g_start < kDenseTileGrp) ? total_groups : (g_start + kDenseTileGrp);
  __shared__ __align__(16) std::uint8_t qsg[BG][16][kQsPitch];
  __shared__ __align__(16) std::uint8_t qsu[BG][16][kQsPitch];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n0 = (blockIdx.x * kQsWarps + warp) * 8;
  const bool live_cols = n0 < inter;
  const float w_g = scales[0], w_u = scales[1], in_g = scales[3], in_u = scales[4], in_d = scales[5];
  const bool same = (in_g == in_u);
  const float sg = in_g * w_g, su = in_u * w_u, idn = 1.0f / in_d;
  const int gr = lane / 4, qd = lane % 4;
  const std::uint8_t* grow = gate_up + static_cast<long long>(live_cols ? n0 + gr : 0) * hidden + 32 * qd;
  const std::uint8_t* urow = gate_up + static_cast<long long>(inter + (live_cols ? n0 + gr : 0)) * hidden + 32 * qd;
  const int qr = threadIdx.x / 16, qe = 8 * (threadIdx.x % 16);
  for (int g0 = g_start; g0 < g_end; g0 += BG) {
    const int ng = (g_end - g0 < BG) ? (g_end - g0) : BG;
    float ag[BG][4], au[BG][4];
#pragma unroll
    for (int b = 0; b < BG; ++b) {
      ag[b][0] = ag[b][1] = ag[b][2] = ag[b][3] = 0.0f;
      au[b][0] = au[b][1] = au[b][2] = au[b][3] = 0.0f;
    }
    for (int c = 0; c < hidden; c += 128) {
      uint4 gl = make_uint4(0, 0, 0, 0), gh = gl, ul = gl, uh = gl;
      if (live_cols) {
        gl = ld_l2_v4(grow + c);
        gh = ld_l2_v4(grow + c + 16);
        ul = ld_l2_v4(urow + c);
        uh = ld_l2_v4(urow + c + 16);
      }
#pragma unroll
      for (int b = 0; b < BG; ++b) {
        if (b < ng) {
          const int tok = (g0 + b) * 16 + qr;
          if (tok < rows) {
            *reinterpret_cast<uint2*>(&qsg[b][qr][qe]) =
                __ldg(reinterpret_cast<const uint2*>(xq_g + static_cast<long long>(tok) * hidden + qe + c));
            if (!same) {
              *reinterpret_cast<uint2*>(&qsu[b][qr][qe]) =
                  __ldg(reinterpret_cast<const uint2*>(xq_u + static_cast<long long>(tok) * hidden + qe + c));
            }
          } else {
            *reinterpret_cast<uint2*>(&qsg[b][qr][qe]) = make_uint2(0u, 0u);
            if (!same) *reinterpret_cast<uint2*>(&qsu[b][qr][qe]) = make_uint2(0u, 0u);
          }
        }
      }
      __syncthreads();
      if (live_cols) {
#pragma unroll
        for (int b = 0; b < BG; ++b) {
          if (b < ng) {
            const uint4* pg0 = reinterpret_cast<const uint4*>(&qsg[b][gr][32 * qd]);
            const uint4* pg1 = reinterpret_cast<const uint4*>(&qsg[b][gr + 8][32 * qd]);
            const uint4 a = pg0[0], bb = pg0[1], ee = pg1[0], ff = pg1[1];
            mma_e4m3(ag[b], a.x, ee.x, a.y, ee.y, gl.x, gl.y);
            mma_e4m3(ag[b], a.z, ee.z, a.w, ee.w, gl.z, gl.w);
            mma_e4m3(ag[b], bb.x, ff.x, bb.y, ff.y, gh.x, gh.y);
            mma_e4m3(ag[b], bb.z, ff.z, bb.w, ff.w, gh.z, gh.w);
            if (same) {
              mma_e4m3(au[b], a.x, ee.x, a.y, ee.y, ul.x, ul.y);
              mma_e4m3(au[b], a.z, ee.z, a.w, ee.w, ul.z, ul.w);
              mma_e4m3(au[b], bb.x, ff.x, bb.y, ff.y, uh.x, uh.y);
              mma_e4m3(au[b], bb.z, ff.z, bb.w, ff.w, uh.z, uh.w);
            } else {
              const uint4* pu0 = reinterpret_cast<const uint4*>(&qsu[b][gr][32 * qd]);
              const uint4* pu1 = reinterpret_cast<const uint4*>(&qsu[b][gr + 8][32 * qd]);
              const uint4 cc = pu0[0], dd = pu0[1], hh = pu1[0], ii = pu1[1];
              mma_e4m3(au[b], cc.x, hh.x, cc.y, hh.y, ul.x, ul.y);
              mma_e4m3(au[b], cc.z, hh.z, cc.w, hh.w, ul.z, ul.w);
              mma_e4m3(au[b], dd.x, ii.x, dd.y, ii.y, uh.x, uh.y);
              mma_e4m3(au[b], dd.z, ii.z, dd.w, ii.w, uh.z, uh.w);
            }
          }
        }
      }
      __syncthreads();
    }
    if (live_cols) {
#pragma unroll
      for (int b = 0; b < BG; ++b) {
        if (b < ng) {
          const int r_base = (g0 + b) * 16;
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int r = r_base + gr + 8 * half;
            if (r >= rows) continue;
#pragma unroll
            for (int t = 0; t < 2; ++t) {
              const float gv = fminf(bf16r(ag[b][2 * half + t] * sg), limit);
              const float u = fminf(fmaxf(bf16r(au[b][2 * half + t] * su), -limit), limit);
              const float h = bf16r(bf16r(gv / (1.0f + expf(-gv))) * u);
              hq[static_cast<long long>(r) * inter + n0 + 2 * qd + t] = e4m3_rn(h * idn);
            }
          }
        }
      }
    }
  }
}

template <int BG>
__global__ void __launch_bounds__(kWarps * 32) dense_down_chunk(
    const std::uint8_t* __restrict__ hq, int rows, const std::uint8_t* __restrict__ down,
    const float* __restrict__ scales, int inter, int hidden, float* __restrict__ out) {
  glm53_pdl::wait();
  const int total_groups = (rows + 15) / 16;
  const int g_start = static_cast<int>(blockIdx.y) * kDenseTileGrp;
  if (g_start >= total_groups) return;
  const int g_end = (total_groups - g_start < kDenseTileGrp) ? total_groups : (g_start + kDenseTileGrp);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c0 = (blockIdx.x * kWarps + warp) * 8;
  if (c0 >= hidden) return;
  const int gr = lane / 4, qd = lane % 4;
  const std::uint8_t* wrow = down + static_cast<long long>(c0 + gr) * inter + 32 * qd;
  const uint4 z = make_uint4(0, 0, 0, 0);
  const int col = c0 + 2 * qd;
  const float sd = (scales[5] * scales[2]) * 1.0f;  // exact moe_down_rows operand: (in_down * w_down) * 1.0f
  for (int g0 = g_start; g0 < g_end; g0 += BG) {
    const int ng = (g_end - g0 < BG) ? (g_end - g0) : BG;
    float acc[BG][4];
#pragma unroll
    for (int b = 0; b < BG; ++b) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.0f;
    uint4 lo = ld_l2_v4(wrow), hi = ld_l2_v4(wrow + 16);
    for (int c = 0; c < inter; c += 128) {
      uint4 lo_n = z, hi_n = z;
      if (c + 128 < inter) {
        lo_n = ld_l2_v4(wrow + c + 128);
        hi_n = ld_l2_v4(wrow + c + 144);
      }
#pragma unroll
      for (int b = 0; b < BG; ++b) {
        if (b < ng) {
          const int r0 = (g0 + b) * 16 + gr, r1 = r0 + 8;
          const bool l0 = r0 < rows, l1 = r1 < rows;
          const std::uint8_t* a0 = hq + static_cast<long long>(l0 ? r0 : 0) * inter + 32 * qd + c;
          const std::uint8_t* a1 = hq + static_cast<long long>(l1 ? r1 : 0) * inter + 32 * qd + c;
          const uint4 p = l0 ? __ldg(reinterpret_cast<const uint4*>(a0)) : z;
          const uint4 pb = l0 ? __ldg(reinterpret_cast<const uint4*>(a0 + 16)) : z;
          const uint4 q = l1 ? __ldg(reinterpret_cast<const uint4*>(a1)) : z;
          const uint4 qb = l1 ? __ldg(reinterpret_cast<const uint4*>(a1 + 16)) : z;
          mma_e4m3(acc[b], p.x, q.x, p.y, q.y, lo.x, lo.y);
          mma_e4m3(acc[b], p.z, q.z, p.w, q.w, lo.z, lo.w);
          mma_e4m3(acc[b], pb.x, qb.x, pb.y, qb.y, hi.x, hi.y);
          mma_e4m3(acc[b], pb.z, qb.z, pb.w, qb.w, hi.z, hi.w);
        }
      }
      lo = lo_n;
      hi = hi_n;
    }
#pragma unroll
    for (int b = 0; b < BG; ++b) {
      if (b < ng) {
        const int r0 = (g0 + b) * 16 + gr, r1 = r0 + 8;
        if (r0 < rows) {
          const long long o0 = static_cast<long long>(r0) * hidden + col;
          out[o0] = fmaf(acc[b][0], sd, 0.0f);
          out[o0 + 1] = fmaf(acc[b][1], sd, 0.0f);
        }
        if (r1 < rows) {
          const long long o1 = static_cast<long long>(r1) * hidden + col;
          out[o1] = fmaf(acc[b][2], sd, 0.0f);
          out[o1 + 1] = fmaf(acc[b][3], sd, 0.0f);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------------------- per-token combine (-> out)
// out[t][c] = sum over the token's combine plan (ascending expert id, shared last) of fmaf(acc[perm_row][c], coef, .),
// coef = in_down * w_down * weight -- the exact fmaf chain of moe_down_rows, its zero-weight union slots elided.
__global__ void gg_combine(const float* __restrict__ acc, int rows, int top_k, const int* __restrict__ combine_pos,
                           const float* __restrict__ combine_coef, int hidden, float* __restrict__ out) {
  glm53_pdl::wait();
  const int t = blockIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows || col >= hidden) return;
  const int base = t * (top_k + 1);
  float total = 0.0f;
  for (int j = 0; j <= top_k; ++j) {
    const long long pos = combine_pos[base + j];
    total = fmaf(acc[pos * hidden + col], combine_coef[base + j], total);
  }
  out[static_cast<long long>(t) * hidden + col] = total;
}

// Vectorized float4 + streaming-read combine (hidden % 4 == 0, top_k <= 8): caches the token's <= 9 (pos, coef) in
// shared memory once per CTA and uses ld.global.cs.v4.f32 so acc_scratch reads do not evict L2 weights; bit-exact.
__global__ void __launch_bounds__(256) gg_combine_v4(
    const float* __restrict__ acc, int rows, int top_k, const int* __restrict__ combine_pos,
    const float* __restrict__ combine_coef, int hidden, float* __restrict__ out) {
  glm53_pdl::wait();
  const int t = blockIdx.y;
  if (t >= rows) return;
  __shared__ int s_pos[9];
  __shared__ float s_coef[9];
  const int base = t * (top_k + 1);
  if (threadIdx.x <= top_k) {
    s_pos[threadIdx.x] = combine_pos[base + threadIdx.x];
    s_coef[threadIdx.x] = combine_coef[base + threadIdx.x];
  }
  __syncthreads();
  const int col4 = blockIdx.x * blockDim.x + threadIdx.x;
  const int h4 = hidden / 4;
  if (col4 >= h4) return;
  float4 tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const int col = col4 * 4;
  for (int j = 0; j <= top_k; ++j) {
    const long long pos = s_pos[j];
    const float coef = s_coef[j];
    const float4 a = ld_stream_f4(acc + pos * hidden + col);
    tot.x = fmaf(a.x, coef, tot.x);
    tot.y = fmaf(a.y, coef, tot.y);
    tot.z = fmaf(a.z, coef, tot.z);
    tot.w = fmaf(a.w, coef, tot.w);
  }
  *reinterpret_cast<float4*>(out + static_cast<long long>(t) * hidden + col) = tot;
}

}  // namespace

namespace {
int moe_qshare_flag = -1;          // -1: read MIRAGE_GLM53_MOE_QSHARE once
int moe_eloop_flag = -1;           // -1: read MIRAGE_GLM53_MOE_ELOOP once (default 1)
int moe_prequant_flag = -1;        // -1: read MIRAGE_GLM53_MOE_PREQUANT once (default 1)
int moe_atomic_combine_flag = -1;  // -1: read MIRAGE_GLM53_MOE_ATOMIC_COMBINE once (default 0)
}  // namespace
extern "C" void mirage_glm53_set_moe_qshare(int on) { moe_qshare_flag = on ? 1 : 0; }
extern "C" int mirage_glm53_moe_qshare() {
  if (moe_qshare_flag < 0) {
    const char* v = std::getenv("MIRAGE_GLM53_MOE_QSHARE");
    moe_qshare_flag = v && v[0] == '1' ? 1 : 0;
  }
  return moe_qshare_flag;
}
extern "C" void mirage_glm53_set_moe_eloop(int on) { moe_eloop_flag = on ? 1 : 0; }
extern "C" int mirage_glm53_moe_eloop() {
  if (moe_eloop_flag < 0) {
    const char* v = std::getenv("MIRAGE_GLM53_MOE_ELOOP");
    moe_eloop_flag = (v && v[0] == '0') ? 0 : 1;
  }
  return moe_eloop_flag;
}
extern "C" void mirage_glm53_set_moe_prequant(int on) { moe_prequant_flag = on ? 1 : 0; }
extern "C" int mirage_glm53_moe_prequant() {
  if (moe_prequant_flag < 0) {
    const char* v = std::getenv("MIRAGE_GLM53_MOE_PREQUANT");
    moe_prequant_flag = (v && v[0] == '0') ? 0 : 1;
  }
  return moe_prequant_flag;
}
extern "C" void mirage_glm53_set_moe_atomic_combine(int on) { moe_atomic_combine_flag = on ? 1 : 0; }
extern "C" int mirage_glm53_moe_atomic_combine() {
  if (moe_atomic_combine_flag < 0) {
    const char* v = std::getenv("MIRAGE_GLM53_MOE_ATOMIC_COMBINE");
    moe_atomic_combine_flag = (v && v[0] == '1') ? 1 : 0;
  }
  return moe_atomic_combine_flag;
}

extern "C" int mirage_glm53_moe_gemm_max_groups(int rows, int top_k, int experts) {
  if (rows <= 0 || top_k < 0 || experts <= 0) return 0;
  // every active expert >= 1 group (<= experts), plus one per 16 assignments, plus the shared expert's groups
  return experts + (rows * top_k + 15) / 16 + (rows + 15) / 16;
}

extern "C" cudaError_t mirage_glm53_moe_gemm_prep(const int* idx, const float* wt, int rows, int top_k, int experts,
                                                  int collapse, const float* scales, const float* shared_scales,
                                                  int max_groups, int* scratch, int* group_expert, int* perm_token,
                                                  int* ngroups, int* combine_pos, float* combine_coef,
                                                  cudaStream_t stream) {
  if (rows <= 0 || top_k <= 0 || top_k > 8 || experts <= 0 || experts > 512) return cudaErrorInvalidValue;
  int* count = scratch;              // [experts]
  int* group_offset = scratch + experts;
  int* fill = scratch + 2 * experts;
  cudaError_t e;
  if ((e = cudaMemsetAsync(count, 0, static_cast<size_t>(experts) * 4, stream)) != cudaSuccess) return e;
  if ((e = cudaMemsetAsync(perm_token, 0xff, static_cast<size_t>(max_groups) * 16 * 4, stream)) != cudaSuccess)
    return e;  // 0xff bytes => int -1 (padding rows)
  glm53_pdl::launch(gg_hist, dim3((rows * top_k + 255) / 256), 256, 0, stream, idx, rows * top_k, count);
  glm53_pdl::launch(gg_layout, 1, 512, 0, stream, count, rows, experts, group_offset, fill, group_expert, ngroups);
  glm53_pdl::launch(gg_scatter, dim3((rows * top_k + 255) / 256), 256, 0, stream, idx, group_offset, rows, top_k, fill,
                    perm_token, combine_pos);
  glm53_pdl::launch(gg_shared, dim3((rows + 255) / 256), 256, 0, stream, rows, top_k, ngroups, perm_token, combine_pos);
  glm53_pdl::launch(gg_plan, dim3((rows + 255) / 256), 256, 0, stream, idx, wt, rows, top_k, experts, collapse, scales,
                    shared_scales, combine_pos, combine_coef);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_moe_gemm(const void* x, int rows, int top_k, int max_groups,
                                             const int* group_expert, const int* perm_token, const int* ngroups,
                                             const int* combine_pos, const float* combine_coef, const void* gate_up,
                                             const void* down, const float* scales, int experts, int inter, int hidden,
                                             const void* shared_gate_up, const void* shared_down,
                                             const float* shared_scales, int collapse, float limit, void* hq_scratch,
                                             float* acc_scratch, float* out, cudaStream_t stream) {
  if (rows <= 0 || top_k <= 0 || max_groups <= 0 || inter % (8 * kWarps) != 0 || inter % 128 != 0 ||
      hidden % 128 != 0 || hidden % (8 * kWarps) != 0)
    return cudaErrorInvalidValue;
  const bool eloop = mirage_glm53_moe_eloop() != 0;
  const bool prequant = mirage_glm53_moe_prequant() != 0 && collapse != 0;
  const bool atomic_cmb = mirage_glm53_moe_atomic_combine() != 0 && eloop;
  const bool qs = mirage_glm53_moe_qshare() != 0;
  if (qs && inter % (8 * kQsWarps) != 0) return cudaErrorInvalidValue;
  const auto* gu = static_cast<const std::uint8_t*>(gate_up);
  const auto* dn = static_cast<const std::uint8_t*>(down);
  const auto* sgu = static_cast<const std::uint8_t*>(shared_gate_up);
  const auto* sdn = static_cast<const std::uint8_t*>(shared_down);
  auto* hq = static_cast<std::uint8_t*>(hq_scratch);
  if (eloop && inter % (8 * kQsWarps) == 0) {
    if (prequant) {
      // Reuse acc_scratch (idle during gate/up; >= 4 * rows * hidden bytes) to hold xq[rows][hidden] E4M3.
      const long long elems8 = (static_cast<long long>(rows) * hidden) / 8;
      auto* xq = reinterpret_cast<std::uint8_t*>(acc_scratch);
      glm53_pdl::launch(gg_prequant_x_single, static_cast<unsigned>((elems8 + 255) / 256), 256, 0, stream,
                        static_cast<const __nv_bfloat16*>(x), elems8, scales, experts, xq);
      glm53_pdl::launch(gg_gate_up_eloop_prequant<4>, dim3(inter / (8 * kQsWarps), max_groups), kQsWarps * 32, 0,
                        stream, xq, group_expert, perm_token, ngroups, gu, dn, scales, experts, inter, hidden, sgu,
                        sdn, shared_scales, limit, hq);
    } else {
      glm53_pdl::launch(gg_gate_up_eloop<4>, dim3(inter / (8 * kQsWarps), max_groups), kQsWarps * 32, 0, stream,
                        static_cast<const __nv_bfloat16*>(x), group_expert, perm_token, ngroups, gu, dn, scales,
                        experts, inter, hidden, sgu, sdn, shared_scales, collapse, limit, hq);
    }
  } else if (qs) {  // fast prefill phase 2d: the group's activations quantized once per CTA (the same hq bytes)
    glm53_pdl::launch(gg_gate_up_qs, dim3(inter / (8 * kQsWarps), max_groups), kQsWarps * 32, 0, stream,
                      static_cast<const __nv_bfloat16*>(x), group_expert, perm_token, ngroups, gu, dn, scales, experts,
                      inter, hidden, sgu, sdn, shared_scales, collapse, limit, hq);
  } else {
    const dim3 gu_grid(inter / (8 * kWarps), max_groups);
    glm53_pdl::launch(gg_gate_up, gu_grid, kWarps * 32, 0, stream, static_cast<const __nv_bfloat16*>(x),
                      group_expert, perm_token, ngroups, gu, dn, scales, experts, inter, hidden, sgu, sdn,
                      shared_scales, collapse, limit, hq);
  }
  const dim3 dn_grid(hidden / (8 * kWarps), max_groups);
  if (atomic_cmb) {
    const int n_assign = rows * (top_k + 1);
    glm53_pdl::launch(gg_build_perm_coef, static_cast<unsigned>((n_assign + 255) / 256), 256, 0, stream, combine_pos,
                      combine_coef, n_assign, acc_scratch);
    cudaError_t e = cudaMemsetAsync(out, 0, static_cast<size_t>(rows) * hidden * sizeof(float), stream);
    if (e != cudaSuccess) return e;
    glm53_pdl::launch(gg_down_eloop_atomic<8>, dn_grid, kWarps * 32, 0, stream, hq, group_expert, perm_token,
                      acc_scratch, ngroups, gu, dn, scales, experts, inter, hidden, sgu, sdn, shared_scales, collapse,
                      out);
    return cudaGetLastError();
  }
  if (eloop) {
    glm53_pdl::launch(gg_down_eloop<8>, dn_grid, kWarps * 32, 0, stream, hq, group_expert, perm_token, ngroups, gu, dn,
                      scales, experts, inter, hidden, sgu, sdn, shared_scales, collapse, acc_scratch);
  } else {
    glm53_pdl::launch(gg_down, dn_grid, kWarps * 32, 0, stream, hq, group_expert, perm_token, ngroups, gu, dn, scales,
                      experts, inter, hidden, sgu, sdn, shared_scales, collapse, acc_scratch);
  }
  if (hidden % 4 == 0 && top_k <= 8) {
    const dim3 cmb_grid((hidden / 4 + 255) / 256, rows);
    glm53_pdl::launch(gg_combine_v4, cmb_grid, 256, 0, stream, acc_scratch, rows, top_k, combine_pos, combine_coef,
                      hidden, out);
  } else {
    const dim3 cmb_grid((hidden + 255) / 256, rows);
    glm53_pdl::launch(gg_combine, cmb_grid, 256, 0, stream, acc_scratch, rows, top_k, combine_pos, combine_coef,
                      hidden, out);
  }
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_dense_ffn_chunk(const void* x, int rows, const void* gate_up, const void* down,
                                                    const float* scales, int inter, int hidden, float limit,
                                                    void* xq_scratch, void* hq_scratch, float* out,
                                                    cudaStream_t stream) {
  if (rows <= 0 || inter % (8 * kQsWarps) != 0 || inter % 128 != 0 || hidden % 128 != 0 ||
      hidden % (8 * kWarps) != 0)
    return cudaErrorInvalidValue;
  auto* xq_g = static_cast<std::uint8_t*>(xq_scratch);
  auto* xq_u = xq_g + static_cast<long long>(rows) * hidden;
  const long long elems8 = (static_cast<long long>(rows) * hidden) / 8;
  glm53_pdl::launch(dense_prequant_x, static_cast<unsigned>((elems8 + 255) / 256), 256, 0, stream,
                    static_cast<const __nv_bfloat16*>(x), elems8, scales, xq_g, xq_u);
  const int total_groups = (rows + 15) / 16;
  const int y_tiles = (total_groups + kDenseTileGrp - 1) / kDenseTileGrp;
  glm53_pdl::launch(dense_gate_up_chunk<4>, dim3(inter / (8 * kQsWarps), y_tiles), kQsWarps * 32, 0, stream, xq_g,
                    xq_u, rows, static_cast<const std::uint8_t*>(gate_up), scales, inter, hidden, limit,
                    static_cast<std::uint8_t*>(hq_scratch));
  glm53_pdl::launch(dense_down_chunk<8>, dim3(hidden / (8 * kWarps), y_tiles), kWarps * 32, 0, stream,
                    static_cast<const std::uint8_t*>(hq_scratch), rows, static_cast<const std::uint8_t*>(down), scales,
                    inter, hidden, out);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_moe_gemm_prep_fp4(const int* idx, const float* wt, int rows, int top_k,
                                                      int experts, const float* gs, int max_groups, int* scratch,
                                                      int* group_expert, int* perm_token, int* ngroups,
                                                      int* combine_pos, float* combine_coef, cudaStream_t stream) {
  if (rows <= 0 || top_k <= 0 || top_k > 8 || experts <= 0 || experts > 512) return cudaErrorInvalidValue;
  int* count = scratch;              // [experts]
  int* group_offset = scratch + experts;
  int* fill = scratch + 2 * experts;
  cudaError_t e;
  if ((e = cudaMemsetAsync(count, 0, static_cast<size_t>(experts) * 4, stream)) != cudaSuccess) return e;
  if ((e = cudaMemsetAsync(perm_token, 0xff, static_cast<size_t>(max_groups) * 16 * 4, stream)) != cudaSuccess)
    return e;  // 0xff bytes => int -1 (padding rows)
  glm53_pdl::launch(gg_hist, dim3((rows * top_k + 255) / 256), 256, 0, stream, idx, rows * top_k, count);
  glm53_pdl::launch(gg_layout, 1, 512, 0, stream, count, rows, experts, group_offset, fill, group_expert, ngroups);
  glm53_pdl::launch(gg_scatter, dim3((rows * top_k + 255) / 256), 256, 0, stream, idx, group_offset, rows, top_k, fill,
                    perm_token, combine_pos);
  glm53_pdl::launch(gg_shared, dim3((rows + 255) / 256), 256, 0, stream, rows, top_k, ngroups, perm_token, combine_pos);
  glm53_pdl::launch(gg_plan_fp4, dim3((rows + 255) / 256), 256, 0, stream, idx, wt, rows, top_k, experts, gs,
                    combine_pos, combine_coef);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_moe_gemm_combine(const float* acc, int rows, int top_k, const int* combine_pos,
                                                     const float* combine_coef, int hidden, float* out,
                                                     cudaStream_t stream) {
  if (rows <= 0 || top_k <= 0 || top_k > 8 || hidden <= 0) return cudaErrorInvalidValue;
  if (hidden % 4 == 0) {
    const dim3 cmb_grid((hidden / 4 + 255) / 256, rows);
    glm53_pdl::launch(gg_combine_v4, cmb_grid, 256, 0, stream, acc, rows, top_k, combine_pos, combine_coef, hidden,
                      out);
  } else {
    const dim3 cmb_grid((hidden + 255) / 256, rows);
    glm53_pdl::launch(gg_combine, cmb_grid, 256, 0, stream, acc, rows, top_k, combine_pos, combine_coef, hidden, out);
  }
  return cudaGetLastError();
}
