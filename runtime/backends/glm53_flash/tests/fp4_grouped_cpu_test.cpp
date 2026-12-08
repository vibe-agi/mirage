// CPU check of roadmap 2b's bitwise claim, no GPU: the NVFP4 grouped-GEMM MoE (moe_gemm.cu prep_fp4 + gg_combine,
// fp4moe.cu fp4_gate_up_groups / fp4_down_groups) reproduces the span path (fp8t.cu moe_prep's union slots +
// fp4moe.cu fp4_gate_up_rows<Hi> / fp4_down_rows<Hi> over 16-row spans) to the bit.
//
// Both paths are emulated warp by warp and lane by lane, transcribed from the kernels: each lane's registers are built
// as the kernel builds them (the 32 weight bytes and 4 block-scale bytes it streams per 256-value chunk, load_act64's
// BF16 -> FP16 activations, load_h64's FP16 h, chunk16's E2M1 -> FP16 times the broadcast E4M3 block scale), and a
// modeled mma.sync.m16n8k16.f32.f16.f16.f32 consumes the 32 lanes' fragments in the PTX layout (A: a0 rows gr / cols
// 2qd.., a1 rows gr + 8, a2 / a3 cols + 8; B: b0 rows 2qd.., b1 + 8, col gr; C/D: rows gr / gr + 8, cols 2qd, 2qd + 1).
// The modeled MMA is row-independent like the hardware's and order-sensitive: D[r][n] = an fmaf chain over k = 0..15
// starting from C[r][n]. So the two paths give equal bytes only if the same values reach the same MMA slots in the
// same K order with the same expert, block scales and global scales, and the combine replays the same coefficients in
// the same order. The prep scatters in a shuffled arrival order (the kernel's atomics give any order), several times.
// Negative controls must change the bytes (else the test could not see an order error): the combine in router order
// (unsorted), the shared slot first, the coefficient applied as two roundings (fmaf(acc * gs, w, .)), the down's K
// chunks reversed. A stress test checks the combine's elision of the span's zero-weight union slots on adversarial
// values (signed zeros, exact cancellation, subnormals): fmaf(acc, +0, total) is an exact no-op for finite acc because
// a chain from +0 never holds -0 in round-to-nearest.
// Not covered here: the hardware's row independence itself (fp4_test on the GB10 gates that, and the end-to-end gate).
//   g++ -O2 -std=c++20 -ffp-contract=off fp4_grouped_cpu_test.cpp -o fp4_grouped_cpu_test && ./fp4_grouped_cpu_test
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;

constexpr int kMaxSlots = 129;
int fails = 0;

float bits_f(u32 b) { float f; std::memcpy(&f, &b, 4); return f; }
u32 f_bits(float f) { u32 b; std::memcpy(&b, &f, 4); return b; }
float bf16_to_f(u16 b) { return bits_f(static_cast<u32>(b) << 16); }
u16 f_to_bf16(float f) {  // round to nearest even (inputs here are finite)
  u32 x = f_bits(f);
  x += 0x7fffu + ((x >> 16) & 1u);
  return static_cast<u16>(x >> 16);
}
float bf16r(float f) { return bf16_to_f(f_to_bf16(f)); }
u16 f_to_f16(float f) {  // round to nearest even, subnormals, overflow to inf
  const u32 x = f_bits(f), sign = (x >> 16) & 0x8000u, ax = x & 0x7fffffffu;
  if (ax > 0x7f800000u) return static_cast<u16>(sign | 0x7e00u);
  if (ax >= 0x47800000u) return static_cast<u16>(sign | 0x7c00u);  // >= 65536 (65520 .. 65536 round up below)
  if (ax < 0x38800000u) {                                          // < 2^-14: a multiple of 2^-24
    const double r = std::nearbyint(static_cast<double>(bits_f(ax)) * 16777216.0);
    return static_cast<u16>(sign | static_cast<u32>(r));
  }
  const u32 e = (ax >> 23) - 112, m = ax & 0x7fffffu;
  u32 h = (e << 10) | (m >> 13);
  const u32 rem = m & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;  // a carry moves into the exponent (65504 -> inf)
  return static_cast<u16>(sign | h);
}
float f16_table[65536];
void init_f16_table() {
  for (u32 h = 0; h < 65536; ++h) {
    const u32 s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    float v;
    if (e == 0) v = std::ldexp(static_cast<float>(m), -24), v = s ? -v : v;
    else if (e == 31) v = bits_f(s | 0x7f800000u | (m << 13));
    else v = bits_f(s | ((e + 112) << 23) | (m << 13));
    f16_table[h] = v;
  }
}
inline float f16_to_f(u16 h) { return f16_table[h]; }
float e4m3_to_f(u32 b) {
  const int s = (b >> 7) & 1, e = (b >> 3) & 0xf, m = b & 7;
  if (e == 15 && m == 7) return NAN;
  const float v = e == 0 ? std::ldexp(m / 8.0f, -6) : std::ldexp(1.0f + m / 8.0f, e - 7);
  return s ? -v : v;
}
float e2m1_to_f(u32 v) {
  static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  return (v & 8u) ? -mag[v & 7u] : mag[v & 7u];
}
inline u32 pack2(u16 lo, u16 hi) { return lo | (static_cast<u32>(hi) << 16); }
inline u16 lo16(u32 v) { return static_cast<u16>(v & 0xffffu); }
inline u16 hi16(u32 v) { return static_cast<u16>(v >> 16); }
inline u32 rd32(const u8* p) { u32 v; std::memcpy(&v, p, 4); return v; }

// ------------------------------------------------------------------- fp4moe.cu's device helpers, host twins
void e2m1x4_to_f16x2(u16 v, u32& lo, u32& hi) {  // byte 0 -> lo, byte 1 -> hi; the low nibble -> the low half
  const u32 t = v & 0xffu, u = v >> 8;
  lo = pack2(f_to_f16(e2m1_to_f(t & 0xfu)), f_to_f16(e2m1_to_f(t >> 4)));
  hi = pack2(f_to_f16(e2m1_to_f(u & 0xfu)), f_to_f16(e2m1_to_f(u >> 4)));
}
u32 e4m3x2_to_f16x2(u32 two) {  // low byte -> low half (exact: every E4M3 value is an FP16 value)
  return pack2(f_to_f16(e4m3_to_f(two & 0xffu)), f_to_f16(e4m3_to_f((two >> 8) & 0xffu)));
}
u32 hmul2u(u32 a, u32 b) {  // mul.rn.f16x2 (the FP32 product of two FP16 values is exact; one rounding to FP16)
  return pack2(f_to_f16(f16_to_f(lo16(a)) * f16_to_f(lo16(b))), f_to_f16(f16_to_f(hi16(a)) * f16_to_f(hi16(b))));
}
u32 bf16x2_to_f16x2(u32 v) { return pack2(f_to_f16(bits_f(v << 16)), f_to_f16(bits_f(v & 0xffff0000u))); }
u32 byte_perm(u32 x, u32 y, u32 s) {
  u8 src[8];
  for (int i = 0; i < 4; ++i) { src[i] = (x >> (8 * i)) & 0xffu; src[4 + i] = (y >> (8 * i)) & 0xffu; }
  u32 r = 0;
  for (int i = 0; i < 4; ++i) r |= static_cast<u32>(src[(s >> (4 * i)) & 7u]) << (8 * i);
  return r;
}

// The warp: per-lane registers. The modeled m16n8k16 MMA over the 32 lanes' fragments (PTX layout).
using Acc = float[32][4];
void warp_mma(Acc d, const u32 (&a)[32][4], const u32 (&b)[32][2]) {
  float A[16][16], B[16][8], C[16][8];
  for (int lane = 0; lane < 32; ++lane) {
    const int gr = lane / 4, qd = lane % 4;
    A[gr][2 * qd] = f16_to_f(lo16(a[lane][0]));         A[gr][2 * qd + 1] = f16_to_f(hi16(a[lane][0]));
    A[gr + 8][2 * qd] = f16_to_f(lo16(a[lane][1]));     A[gr + 8][2 * qd + 1] = f16_to_f(hi16(a[lane][1]));
    A[gr][2 * qd + 8] = f16_to_f(lo16(a[lane][2]));     A[gr][2 * qd + 9] = f16_to_f(hi16(a[lane][2]));
    A[gr + 8][2 * qd + 8] = f16_to_f(lo16(a[lane][3])); A[gr + 8][2 * qd + 9] = f16_to_f(hi16(a[lane][3]));
    B[2 * qd][gr] = f16_to_f(lo16(b[lane][0]));         B[2 * qd + 1][gr] = f16_to_f(hi16(b[lane][0]));
    B[2 * qd + 8][gr] = f16_to_f(lo16(b[lane][1]));     B[2 * qd + 9][gr] = f16_to_f(hi16(b[lane][1]));
    C[gr][2 * qd] = d[lane][0]; C[gr][2 * qd + 1] = d[lane][1];
    C[gr + 8][2 * qd] = d[lane][2]; C[gr + 8][2 * qd + 1] = d[lane][3];
  }
  for (int r = 0; r < 16; ++r)
    for (int n = 0; n < 8; ++n) {
      float v = C[r][n];
      for (int k = 0; k < 16; ++k) v = std::fma(A[r][k], B[k][n], v);
      C[r][n] = v;
    }
  for (int lane = 0; lane < 32; ++lane) {
    const int gr = lane / 4, qd = lane % 4;
    d[lane][0] = C[gr][2 * qd]; d[lane][1] = C[gr][2 * qd + 1];
    d[lane][2] = C[gr + 8][2 * qd]; d[lane][3] = C[gr + 8][2 * qd + 1];
  }
}

// One lane's chunk operands: 32 weight bytes (w[0..7] = the two uint4 loads), the 4 block-scale bytes, 64 activations
// as 32 FP16x2 for row gr (a0) and row gr + 8 (a1).
struct LaneChunk { u32 w[8]; u32 sc; u32 a0[32], a1[32]; };

// chunk16<Hi>: 16 MMAs over one chunk (MMA i: the lane's values 4i .. 4i + 3; block scale i / 4)
void chunk16(bool Hi, Acc acc, const LaneChunk (&L)[32]) {
  u32 sb[32][4];
  for (int lane = 0; lane < 32; ++lane) {
    const u32 s01 = e4m3x2_to_f16x2(L[lane].sc & 0xffffu), s23 = e4m3x2_to_f16x2(L[lane].sc >> 16);
    sb[lane][0] = byte_perm(s01, 0, 0x1010); sb[lane][1] = byte_perm(s01, 0, 0x3232);
    sb[lane][2] = byte_perm(s23, 0, 0x1010); sb[lane][3] = byte_perm(s23, 0, 0x3232);
  }
  for (int i = 0; i < 16; ++i) {
    u32 A[32][4], B[32][2];
    for (int lane = 0; lane < 32; ++lane) {
      u32 b0, b1;
      e2m1x4_to_f16x2(static_cast<u16>(L[lane].w[i / 2] >> (16 * (i % 2))), b0, b1);
      B[lane][0] = hmul2u(b0, sb[lane][i / 4]);
      B[lane][1] = hmul2u(b1, sb[lane][i / 4]);
      A[lane][0] = L[lane].a0[2 * i];
      A[lane][1] = Hi ? L[lane].a1[2 * i] : 0u;
      A[lane][2] = L[lane].a0[2 * i + 1];
      A[lane][3] = Hi ? L[lane].a1[2 * i + 1] : 0u;
    }
    warp_mma(acc, A, B);
  }
}

void load_w32(const u8* p, u32 (&w)[8]) { for (int i = 0; i < 8; ++i) w[i] = rd32(p + 4 * i); }  // two uint4 loads
void load_act64(const u16* p, bool live, u32 (&a)[32]) {  // BF16 [64] -> FP16x2 [32] (a[m] = values 2m, 2m + 1)
  for (int m = 0; m < 32; ++m) a[m] = live ? bf16x2_to_f16x2(p[2 * m] | (static_cast<u32>(p[2 * m + 1]) << 16)) : 0u;
}
void load_h64(const u16* p, bool live, u32 (&a)[32]) {
  for (int m = 0; m < 32; ++m) a[m] = live ? (p[2 * m] | (static_cast<u32>(p[2 * m + 1]) << 16)) : 0u;
}
void zero32(u32 (&a)[32]) { for (auto& v : a) v = 0u; }

float swiglu_h(float ag, float au, float gsg, float gsu, float limit) {  // the kernels' epilogue, then FP16
  const float g = std::fmin(bf16r(ag * gsg), limit);
  const float u = std::fmin(std::fmax(bf16r(au * gsu), -limit), limit);
  return bf16r(bf16r(g / (1.0f + std::exp(-g))) * u);
}

struct Model {  // NVFP4 experts as fp4moe.h lays them out: experts + 1 tensors, the shared expert at index `experts`
  int experts, inter, hidden;
  std::vector<u8> q_gu, s_gu, q_dn, s_dn;
  std::vector<float> gs;  // [3][experts + 1]
  float limit = 10.0f;
};

// ------------------------------------------------------------------- the span path (fp8t.cu moe_prep + fp4moe.cu)
void moe_prep(const int* idx, const float* wt, int rows, int top_k, int experts, std::vector<int>& slot_expert,
              std::vector<float>& slot_w, int& nslots) {
  std::vector<int> flag(experts, 0), pos(experts, 0);
  slot_w.assign(kMaxSlots * 16, 0.0f);
  slot_expert.assign(kMaxSlots, 0);
  for (int i = 0; i < rows * top_k; ++i) flag[idx[i]] = 1;
  int total = 0;
  for (int e = 0; e < experts; ++e)
    if (flag[e]) { pos[e] = total; slot_expert[total++] = e; }
  slot_expert[total] = -1;
  nslots = total + 1;
  for (int i = 0; i < rows * top_k; ++i) slot_w[pos[idx[i]] * 16 + i / top_k] = wt[i];
  for (int t = 0; t < rows; ++t) slot_w[total * 16 + t] = 1.0f;
}

void gate_up_rows(bool Hi, const Model& M, const u16* x, int rows, const std::vector<int>& slot_expert, int nslots,
                  std::vector<u16>& h_out) {
  const long long qrow = M.hidden / 2, srow = M.hidden / 16;
  for (int j = nslots - 1; j >= 0; --j) {  // the kernel's blockIdx.y order (slots are independent)
    int e = slot_expert[j];
    if (e < 0) e = M.experts;
    const u8* qe = M.q_gu.data() + static_cast<long long>(e) * 2 * M.inter * qrow;
    const u8* se = M.s_gu.data() + static_cast<long long>(e) * 2 * M.inter * srow;
    const float gsg = M.gs[e], gsu = M.gs[(M.experts + 1) + e];
    for (int n0 = 0; n0 < M.inter; n0 += 8) {  // one warp
      Acc ag = {}, au = {};
      for (int c = 0; c < M.hidden; c += 256) {
        static LaneChunk G[32], U[32];
        for (int lane = 0; lane < 32; ++lane) {
          const int gr = lane / 4, qd = lane % 4;
          const bool live0 = gr < rows, live1 = Hi && gr + 8 < rows;
          load_w32(qe + (n0 + gr) * qrow + 32 * qd + c / 2, G[lane].w);
          load_w32(qe + (M.inter + n0 + gr) * qrow + 32 * qd + c / 2, U[lane].w);
          G[lane].sc = rd32(se + (n0 + gr) * srow + 4 * qd + c / 16);
          U[lane].sc = rd32(se + (M.inter + n0 + gr) * srow + 4 * qd + c / 16);
          load_act64(x + static_cast<long long>(live0 ? gr : 0) * M.hidden + 64 * qd + c, live0, G[lane].a0);
          if (Hi) load_act64(x + static_cast<long long>(live1 ? gr + 8 : 0) * M.hidden + 64 * qd + c, live1, G[lane].a1);
          else zero32(G[lane].a1);
          std::memcpy(U[lane].a0, G[lane].a0, sizeof G[lane].a0);
          std::memcpy(U[lane].a1, G[lane].a1, sizeof G[lane].a1);
        }
        chunk16(Hi, ag, G);
        chunk16(Hi, au, U);
      }
      for (int lane = 0; lane < 32; ++lane) {
        const int gr = lane / 4, qd = lane % 4;
        for (int half = 0; half < (Hi ? 2 : 1); ++half) {
          const int r = gr + 8 * half;
          if (r >= rows) continue;
          for (int t = 0; t < 2; ++t)
            h_out[(static_cast<long long>(j) * 16 + r) * M.inter + n0 + 2 * qd + t] =
                f_to_f16(swiglu_h(ag[lane][2 * half + t], au[lane][2 * half + t], gsg, gsu, M.limit));
        }
      }
    }
  }
}

// one expert's down accumulation for a warp (8 columns c0..), the h rows of slot / group `blk` (rows gr / gr + 8)
void down_acc(bool Hi, const Model& M, const u16* h, long long blk, int e, int c0, const bool (&live0)[32],
              const bool (&live1)[32], Acc acc, bool reverse_k = false) {
  const long long qrow = M.inter / 2, srow = M.inter / 16;
  std::vector<int> chunks;
  {  // the kernels' order: the 512-loop (chunks c, c + 256), then the 256-tail; reverse_k: a negative control
    int c = 0;
    for (; c + 512 <= M.inter; c += 512) { chunks.push_back(c); chunks.push_back(c + 256); }
    for (; c < M.inter; c += 256) chunks.push_back(c);
    if (reverse_k) std::reverse(chunks.begin(), chunks.end());
  }
  static LaneChunk L[32];
  for (int c : chunks) {
    for (int lane = 0; lane < 32; ++lane) {
      const int gr = lane / 4, qd = lane % 4;
      const u8* wq = M.q_dn.data() + (static_cast<long long>(e) * M.hidden + c0 + gr) * qrow + 32 * qd;
      const u8* ws = M.s_dn.data() + (static_cast<long long>(e) * M.hidden + c0 + gr) * srow + 4 * qd;
      load_w32(wq + c / 2, L[lane].w);
      L[lane].sc = rd32(ws + c / 16);
      load_h64(h + (blk * 16 + (live0[lane] ? gr : 0)) * M.inter + 64 * qd + c, live0[lane], L[lane].a0);
      if (Hi) load_h64(h + (blk * 16 + (live1[lane] ? gr + 8 : 0)) * M.inter + 64 * qd + c, live1[lane], L[lane].a1);
      else zero32(L[lane].a1);
    }
    chunk16(Hi, acc, L);
  }
}

void down_rows(bool Hi, const Model& M, const std::vector<u16>& h, int rows, const std::vector<int>& slot_expert,
               const std::vector<float>& slot_w, int nslots, float* out) {
  for (int c0 = 0; c0 < M.hidden; c0 += 8) {
    Acc total = {};
    bool live0[32], live1[32];
    for (int lane = 0; lane < 32; ++lane) { live0[lane] = lane / 4 < rows; live1[lane] = Hi && lane / 4 + 8 < rows; }
    for (int j = 0; j < nslots; ++j) {
      int e = slot_expert[j];
      if (e < 0) e = M.experts;
      Acc acc = {};
      down_acc(Hi, M, h.data(), j, e, c0, live0, live1, acc);
      const float gd = M.gs[2 * (M.experts + 1) + e];
      for (int lane = 0; lane < 32; ++lane) {
        const int gr = lane / 4;
        const float w0 = live0[lane] ? slot_w[j * 16 + gr] : 0.0f, w1 = live1[lane] ? slot_w[j * 16 + gr + 8] : 0.0f;
        total[lane][0] = std::fma(acc[lane][0], gd * w0, total[lane][0]);
        total[lane][1] = std::fma(acc[lane][1], gd * w0, total[lane][1]);
        total[lane][2] = std::fma(acc[lane][2], gd * w1, total[lane][2]);
        total[lane][3] = std::fma(acc[lane][3], gd * w1, total[lane][3]);
      }
    }
    for (int lane = 0; lane < 32; ++lane) {
      const int gr = lane / 4, col = c0 + 2 * (lane % 4);
      if (live0[lane]) { out[gr * M.hidden + col] = total[lane][0]; out[gr * M.hidden + col + 1] = total[lane][1]; }
      if (live1[lane]) { out[(gr + 8) * M.hidden + col] = total[lane][2]; out[(gr + 8) * M.hidden + col + 1] = total[lane][3]; }
    }
  }
}

// moe_rows_fp4 over C tokens as 16-row spans (the engine's prefill span path); h_span keeps each span's slots
void span_path(const Model& M, const std::vector<u16>& x, const std::vector<int>& idx, const std::vector<float>& wt,
               int C, int top_k, std::vector<float>& out, std::vector<std::vector<u16>>& h_span,
               std::vector<std::vector<int>>& slots_span) {
  out.assign(static_cast<size_t>(C) * M.hidden, 0.0f);
  h_span.clear();
  slots_span.clear();
  for (int s = 0; s * 16 < C; ++s) {
    const int R = std::min(16, C - s * 16);
    std::vector<int> slot_expert;
    std::vector<float> slot_w;
    int ns = 0;
    moe_prep(idx.data() + s * 16 * top_k, wt.data() + s * 16 * top_k, R, top_k, M.experts, slot_expert, slot_w, ns);
    std::vector<u16> h(static_cast<size_t>(kMaxSlots) * 16 * M.inter, 0);
    const bool Hi = R > 8;  // mirage_glm53_moe_rows_fp4's template choice
    gate_up_rows(Hi, M, x.data() + static_cast<size_t>(s) * 16 * M.hidden, R, slot_expert, ns, h);
    down_rows(Hi, M, h, R, slot_expert, slot_w, ns, out.data() + static_cast<size_t>(s) * 16 * M.hidden);
    h_span.push_back(std::move(h));
    slot_expert.resize(ns);
    slots_span.push_back(slot_expert);
  }
}

// ------------------------------------------------------------------- the grouped path (moe_gemm.cu + fp4moe.cu)
struct Plan {
  std::vector<int> group_expert, perm_token, combine_pos;
  std::vector<float> combine_coef, gd_of, w_of;  // gd_of / w_of: the coefficient's factors (a negative control only)
  int ngroups = 0, nrouted = 0;
};
enum class PlanMode { exact, router_order, shared_first };

int max_groups(int rows, int top_k, int experts) { return experts + (rows * top_k + 15) / 16 + (rows + 15) / 16; }

Plan prep_fp4(const std::vector<int>& idx, const std::vector<float>& wt, int rows, int top_k, const Model& M,
              std::mt19937& arrival, PlanMode mode = PlanMode::exact) {
  const int E = M.experts, mg = max_groups(rows, top_k, E);
  Plan p;
  std::vector<int> count(E, 0), group_offset(E, 0), fill(E, 0);
  for (int i = 0; i < rows * top_k; ++i) ++count[idx[i]];  // gg_hist
  int n_routed = 0;                                          // gg_layout
  p.group_expert.assign(mg, 0);
  for (int e = 0; e < E; ++e) {
    const int ge = count[e] > 0 ? (count[e] + 15) / 16 : 0;
    group_offset[e] = n_routed;
    for (int i = 0; i < ge; ++i) p.group_expert[n_routed + i] = e;
    n_routed += ge;
  }
  const int shared_groups = (rows + 15) / 16;
  for (int s = 0; s < shared_groups; ++s) p.group_expert[n_routed + s] = -1;
  p.ngroups = n_routed + shared_groups;
  p.nrouted = n_routed;
  p.perm_token.assign(static_cast<size_t>(mg) * 16, -1);  // the 0xff memset
  p.combine_pos.assign(static_cast<size_t>(rows) * (top_k + 1), 0);
  std::vector<int> order(rows * top_k);  // gg_scatter: the atomics' arrival order is arbitrary -> a shuffled one
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), arrival);
  for (int i : order) {
    const int t = i / top_k, e = idx[i];
    const int row = group_offset[e] * 16 + fill[e]++;
    p.perm_token[row] = t;
    p.combine_pos[t * (top_k + 1) + (i % top_k)] = row;
  }
  for (int t = 0; t < rows; ++t) {  // gg_shared
    const int row = n_routed * 16 + t;
    p.perm_token[row] = t;
    p.combine_pos[t * (top_k + 1) + top_k] = row;
  }
  p.combine_coef.assign(static_cast<size_t>(rows) * (top_k + 1), 0.0f);
  p.gd_of = p.w_of = p.combine_coef;
  const float* gd = M.gs.data() + 2 * (E + 1);
  for (int t = 0; t < rows; ++t) {  // gg_plan_fp4
    int es[8], rw[8];
    float ws[8];
    const int base = t * (top_k + 1);
    for (int k = 0; k < top_k; ++k) { es[k] = idx[t * top_k + k]; ws[k] = wt[t * top_k + k]; rw[k] = p.combine_pos[base + k]; }
    if (mode != PlanMode::router_order)
      for (int a = 1; a < top_k; ++a) {
        const int ke = es[a], kr = rw[a];
        const float kw = ws[a];
        int b = a - 1;
        for (; b >= 0 && es[b] > ke; --b) { es[b + 1] = es[b]; ws[b + 1] = ws[b]; rw[b + 1] = rw[b]; }
        es[b + 1] = ke; ws[b + 1] = kw; rw[b + 1] = kr;
      }
    const int sh = p.combine_pos[base + top_k];
    const int off = mode == PlanMode::shared_first ? 1 : 0;
    for (int k = 0; k < top_k; ++k) {
      p.combine_pos[base + off + k] = rw[k];
      p.combine_coef[base + off + k] = gd[es[k]] * ws[k];
      p.gd_of[base + off + k] = gd[es[k]];
      p.w_of[base + off + k] = ws[k];
    }
    const int js = mode == PlanMode::shared_first ? 0 : top_k;
    p.combine_pos[base + js] = sh;
    p.combine_coef[base + js] = gd[E] * 1.0f;
    p.gd_of[base + js] = gd[E];
    p.w_of[base + js] = 1.0f;
  }
  return p;
}

void gate_up_groups(const Model& M, const std::vector<u16>& x, const Plan& p, std::vector<u16>& h_out) {
  const long long qrow = M.hidden / 2, srow = M.hidden / 16;
  for (int grp = 0; grp < p.ngroups; ++grp) {
    int e = p.group_expert[grp];
    if (e < 0) e = M.experts;
    const u8* qe = M.q_gu.data() + static_cast<long long>(e) * 2 * M.inter * qrow;
    const u8* se = M.s_gu.data() + static_cast<long long>(e) * 2 * M.inter * srow;
    const float gsg = M.gs[e], gsu = M.gs[(M.experts + 1) + e];
    for (int n0 = 0; n0 < M.inter; n0 += 8) {
      Acc ag = {}, au = {};
      for (int c = 0; c < M.hidden; c += 256) {
        static LaneChunk G[32], U[32];
        for (int lane = 0; lane < 32; ++lane) {
          const int gr = lane / 4, qd = lane % 4;
          const int tok0 = p.perm_token[grp * 16 + gr], tok1 = p.perm_token[grp * 16 + gr + 8];
          const bool live0 = tok0 >= 0, live1 = tok1 >= 0;
          load_w32(qe + (n0 + gr) * qrow + 32 * qd + c / 2, G[lane].w);
          load_w32(qe + (M.inter + n0 + gr) * qrow + 32 * qd + c / 2, U[lane].w);
          G[lane].sc = rd32(se + (n0 + gr) * srow + 4 * qd + c / 16);
          U[lane].sc = rd32(se + (M.inter + n0 + gr) * srow + 4 * qd + c / 16);
          load_act64(x.data() + static_cast<long long>(live0 ? tok0 : 0) * M.hidden + 64 * qd + c, live0, G[lane].a0);
          load_act64(x.data() + static_cast<long long>(live1 ? tok1 : 0) * M.hidden + 64 * qd + c, live1, G[lane].a1);
          std::memcpy(U[lane].a0, G[lane].a0, sizeof G[lane].a0);
          std::memcpy(U[lane].a1, G[lane].a1, sizeof G[lane].a1);
        }
        chunk16(true, ag, G);
        chunk16(true, au, U);
      }
      for (int lane = 0; lane < 32; ++lane) {
        const int gr = lane / 4, qd = lane % 4;
        for (int half = 0; half < 2; ++half) {
          if (p.perm_token[grp * 16 + gr + 8 * half] < 0) continue;
          const int r = gr + 8 * half;
          for (int t = 0; t < 2; ++t)
            h_out[(static_cast<long long>(grp) * 16 + r) * M.inter + n0 + 2 * qd + t] =
                f_to_f16(swiglu_h(ag[lane][2 * half + t], au[lane][2 * half + t], gsg, gsu, M.limit));
        }
      }
    }
  }
}

void down_groups(const Model& M, const std::vector<u16>& h, const Plan& p, std::vector<float>& acc_out,
                 bool reverse_k = false) {
  for (int grp = 0; grp < p.ngroups; ++grp) {
    int e = p.group_expert[grp];
    if (e < 0) e = M.experts;
    bool live0[32], live1[32];
    for (int lane = 0; lane < 32; ++lane) {
      live0[lane] = p.perm_token[grp * 16 + lane / 4] >= 0;
      live1[lane] = p.perm_token[grp * 16 + lane / 4 + 8] >= 0;
    }
    for (int c0 = 0; c0 < M.hidden; c0 += 8) {
      Acc acc = {};
      down_acc(true, M, h.data(), grp, e, c0, live0, live1, acc, reverse_k);
      for (int lane = 0; lane < 32; ++lane) {
        const int gr = lane / 4, col = c0 + 2 * (lane % 4);
        const long long r0 = (static_cast<long long>(grp) * 16 + gr) * M.hidden, r1 = r0 + 8LL * M.hidden;
        if (live0[lane]) { acc_out[r0 + col] = acc[lane][0]; acc_out[r0 + col + 1] = acc[lane][1]; }
        if (live1[lane]) { acc_out[r1 + col] = acc[lane][2]; acc_out[r1 + col + 1] = acc[lane][3]; }
      }
    }
  }
}

enum class CombineMode { exact, two_roundings };
void combine(const std::vector<float>& acc, int rows, int top_k, const Plan& p, int hidden, std::vector<float>& out,
             CombineMode mode = CombineMode::exact) {
  out.assign(static_cast<size_t>(rows) * hidden, 0.0f);
  for (int t = 0; t < rows; ++t)
    for (int col = 0; col < hidden; ++col) {
      const int base = t * (top_k + 1);
      float total = 0.0f;
      for (int j = 0; j <= top_k; ++j) {
        const long long pos = p.combine_pos[base + j];
        const float a = acc[pos * hidden + col];
        if (mode == CombineMode::exact) total = std::fma(a, p.combine_coef[base + j], total);
        else total = std::fma(a * p.gd_of[base + j], p.w_of[base + j], total);
      }
      out[static_cast<size_t>(t) * hidden + col] = total;
    }
}

struct Grouped { Plan plan; std::vector<u16> h; std::vector<float> acc, out; };
Grouped grouped_path(const Model& M, const std::vector<u16>& x, const std::vector<int>& idx,
                     const std::vector<float>& wt, int C, int top_k, std::mt19937& arrival) {
  Grouped g;
  g.plan = prep_fp4(idx, wt, C, top_k, M, arrival);
  const int mg = max_groups(C, top_k, M.experts);
  g.h.assign(static_cast<size_t>(mg) * 16 * M.inter, 0x7e00);  // NaN fill: a row read before written would show
  g.acc.assign(static_cast<size_t>(mg) * 16 * M.hidden, NAN);
  gate_up_groups(M, x, g.plan, g.h);
  down_groups(M, g.h, g.plan, g.acc);
  combine(g.acc, C, top_k, g.plan, M.hidden, g.out);
  return g;
}

int bytes_differ(const std::vector<float>& a, const std::vector<float>& b) {
  int d = 0;
  for (size_t i = 0; i < a.size(); ++i) d += std::memcmp(&a[i], &b[i], 4) != 0;
  return d;
}

Model make_model(int experts, int inter, int hidden, std::mt19937& rng) {
  Model M;
  M.experts = experts; M.inter = inter; M.hidden = hidden;
  const long long gu_v = 2LL * inter * hidden, dn_v = static_cast<long long>(hidden) * inter;
  M.q_gu.resize((experts + 1) * gu_v / 2); M.s_gu.resize((experts + 1) * gu_v / 16);
  M.q_dn.resize((experts + 1) * dn_v / 2); M.s_dn.resize((experts + 1) * dn_v / 16);
  std::uniform_int_distribution<int> byte(0, 255), scale(0x20, 0x4f);  // any E2M1 pair; E4M3 scales in [2^-3, 7.5]
  for (auto& v : M.q_gu) v = static_cast<u8>(byte(rng));
  for (auto& v : M.q_dn) v = static_cast<u8>(byte(rng));
  for (auto& v : M.s_gu) v = static_cast<u8>(scale(rng));
  for (auto& v : M.s_dn) v = static_cast<u8>(scale(rng));
  M.gs.resize(3 * (experts + 1));
  std::uniform_real_distribution<float> g(0.003f, 0.006f);
  for (auto& v : M.gs) v = g(rng);
  return M;
}

// Zipf popularity + token locality (fp4_test's / fp8t_test's generator), distinct top_k per token
void routing(int C, int top_k, int E, std::mt19937& rng, std::vector<int>& idx, std::vector<float>& wt) {
  std::vector<double> popw(E);
  for (int i = 0; i < E; ++i) popw[i] = 1.0 / std::pow(i + 1, 0.9);
  std::discrete_distribution<int> pop(popw.begin(), popw.end());
  std::uniform_real_distribution<float> uw(0.05f, 0.6f);
  std::bernoulli_distribution keep(0.22);
  idx.assign(static_cast<size_t>(C) * top_k, 0);
  wt.assign(static_cast<size_t>(C) * top_k, 0.0f);
  for (int t = 0; t < C; ++t) {
    int picked[8], np = 0;
    if (t > 0)
      for (int k = 0; k < top_k && np < top_k; ++k)
        if (keep(rng)) {
          const int e = idx[(t - 1) * top_k + k];
          bool dup = false;
          for (int j = 0; j < np; ++j) dup = dup || picked[j] == e;
          if (!dup) picked[np++] = e;
        }
    while (np < top_k) {
      const int e = pop(rng);
      bool dup = false;
      for (int j = 0; j < np; ++j) dup = dup || picked[j] == e;
      if (!dup) picked[np++] = e;
    }
    for (int k = 0; k < top_k; ++k) { idx[t * top_k + k] = picked[k]; wt[t * top_k + k] = uw(rng); }
  }
}

// expert 7: 17 tokens (16 + 1), expert 5: exactly 16, expert 9: none; each token's top-k shuffled (non-ascending)
void edge_routing(int C, int top_k, int E, std::mt19937& rng, std::vector<int>& idx, std::vector<float>& wt) {
  std::uniform_real_distribution<float> uw(0.05f, 0.6f);
  idx.assign(static_cast<size_t>(C) * top_k, 0);
  wt.assign(static_cast<size_t>(C) * top_k, 0.0f);
  for (int t = 0; t < C; ++t) {
    int pk[8], np = 0;
    if (t < 17) pk[np++] = 7;
    if (t < 16) pk[np++] = 5;
    while (np < top_k) {
      const int e = static_cast<int>(rng() % E);
      if (e == 9 || e == 7 || e == 5) continue;
      bool dup = false;
      for (int j = 0; j < np; ++j) dup = dup || pk[j] == e;
      if (!dup) pk[np++] = e;
    }
    for (int a = 0; a < top_k; ++a) std::swap(pk[a], pk[rng() % top_k]);
    for (int k = 0; k < top_k; ++k) { idx[t * top_k + k] = pk[k]; wt[t * top_k + k] = uw(rng); }
  }
}

void expect(bool ok, const char* what) {
  std::printf("  %-74s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) ++fails;
}

// One case: span vs grouped (three arrival orders), the per-(token, expert) h bytes, the negative controls.
void run_case(const char* name, const Model& M, int C, int top_k, bool edge, std::mt19937& rng) {
  std::vector<u16> x(static_cast<size_t>(C) * M.hidden);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (auto& v : x) v = f_to_bf16(nd(rng));
  std::vector<int> idx;
  std::vector<float> wt;
  if (edge) edge_routing(C, top_k, M.experts, rng, idx, wt);
  else routing(C, top_k, M.experts, rng, idx, wt);
  std::vector<float> ref;
  std::vector<std::vector<u16>> h_span;
  std::vector<std::vector<int>> slots_span;
  span_path(M, x, idx, wt, C, top_k, ref, h_span, slots_span);
  int clamp = 0, nonzero = 0;
  for (size_t i = 0; i < ref.size(); ++i) nonzero += ref[i] != 0.0f;
  std::printf("%s: C=%d experts=%d hidden=%d inter=%d top_k=%d (spans: %d, last %d rows)\n", name, C, M.experts,
              M.hidden, M.inter, top_k, (C + 15) / 16, C - 16 * ((C - 1) / 16));
  std::mt19937 arrival(1234);
  Grouped g = grouped_path(M, x, idx, wt, C, top_k, arrival);
  {
    int mx = 0, sizes[3] = {0, 0, 0};
    for (int e = 0; e < M.experts; ++e) {
      int n = 0;
      for (int i = 0; i < C * top_k; ++i) n += idx[i] == e;
      mx = std::max(mx, n);
      sizes[n == 0 ? 0 : (n % 16 == 0 ? 1 : 2)]++;
    }
    std::printf("  groups %d (routed %d, shared %d); experts with 0 / a multiple of 16 / other tokens: %d / %d / %d; "
                "busiest %d tokens; nonzero outputs %d of %zu\n", g.plan.ngroups, g.plan.nrouted,
                g.plan.ngroups - g.plan.nrouted, sizes[0], sizes[1], sizes[2], mx, nonzero, ref.size());
  }
  char buf[160];
  std::snprintf(buf, sizeof buf, "grouped == span, every output element bitwise (%d differ)", bytes_differ(ref, g.out));
  expect(bytes_differ(ref, g.out) == 0, buf);
  {  // h: each (token, expert) FP16 row equal in both paths
    int hd = 0, hc = 0;
    for (int t = 0; t < C; ++t) {
      const int s = t / 16, r = t % 16;
      const std::vector<int>& sl = slots_span[s];
      for (int j = 0; j <= top_k; ++j) {
        const int row = g.plan.combine_pos[t * (top_k + 1) + j];
        const int ge = g.plan.group_expert[row / 16];
        const int js = static_cast<int>(std::find(sl.begin(), sl.end(), ge) - sl.begin());
        for (int n = 0; n < M.inter; ++n) {
          ++hc;
          hd += h_span[s][(static_cast<size_t>(js) * 16 + r) * M.inter + n] != g.h[static_cast<size_t>(row) * M.inter + n];
        }
        for (int n = 0; n < M.inter; ++n) clamp += std::fabs(f16_to_f(g.h[static_cast<size_t>(row) * M.inter + n])) >= 99.0f;
      }
    }
    std::snprintf(buf, sizeof buf, "h (FP16) per (token, expert) equal to the span slot's (%d of %d differ)", hd, hc);
    expect(hd == 0, buf);
  }
  {  // the elision precondition on this case's data: every live accumulator on the 2^-34 lattice, every coefficient
     // >= 2^-92 (elision_stress has the argument)
    long long checked = 0, off = 0, small = 0;
    for (int grp = 0; grp < g.plan.ngroups; ++grp)
      for (int r = 0; r < 16; ++r) {
        if (g.plan.perm_token[grp * 16 + r] < 0) continue;
        for (int c = 0; c < M.hidden; ++c) {
          const float a = g.acc[(static_cast<size_t>(grp) * 16 + r) * M.hidden + c];
          ++checked;
          const float sc = std::ldexp(a, 34);
          off += !(std::isfinite(a) && (a == 0.0f || (std::fabs(a) >= std::ldexp(1.0f, -34) && sc == std::nearbyint(sc))));
        }
      }
    for (float c : g.plan.combine_coef) small += !(std::isfinite(c) && c >= std::ldexp(1.0f, -92));
    std::snprintf(buf, sizeof buf, "lattice: %lld accumulators on 2^-34 (%lld off), coefficients >= 2^-92 (%lld below)",
                  checked, off, small);
    expect(off == 0 && small == 0, buf);
  }
  for (unsigned seed : {7u, 99u}) {  // other arrival orders: other token order inside the groups, same bytes
    std::mt19937 arr(seed);
    Grouped g2 = grouped_path(M, x, idx, wt, C, top_k, arr);
    const bool moved = g2.plan.perm_token != g.plan.perm_token;
    std::snprintf(buf, sizeof buf, "arrival order %u (token order in groups %s): bitwise == span (%d differ)", seed,
                  moved ? "changed" : "same", bytes_differ(ref, g2.out));
    expect(bytes_differ(ref, g2.out) == 0 && (moved || C <= 16), buf);
  }
  {  // negative controls: each must change bytes
    std::mt19937 a1(1234), a2(1234);
    std::vector<float> o;
    Plan pr = prep_fp4(idx, wt, C, top_k, M, a1, PlanMode::router_order);
    // router order: only tokens whose top-k is not already ascending can differ; count them
    int unsorted = 0;
    for (int t = 0; t < C; ++t) unsorted += !std::is_sorted(idx.begin() + t * top_k, idx.begin() + (t + 1) * top_k);
    // the acc rows are the same (same arrival seed): reuse g.acc
    combine(g.acc, C, top_k, pr, M.hidden, o);
    std::snprintf(buf, sizeof buf, "control: combine in router order differs (%d elements; %d tokens unsorted)",
                  bytes_differ(ref, o), unsorted);
    expect(bytes_differ(ref, o) > 0, buf);
    Plan ps = prep_fp4(idx, wt, C, top_k, M, a2, PlanMode::shared_first);
    combine(g.acc, C, top_k, ps, M.hidden, o);
    std::snprintf(buf, sizeof buf, "control: the shared slot first differs (%d elements)", bytes_differ(ref, o));
    expect(bytes_differ(ref, o) > 0, buf);
    combine(g.acc, C, top_k, g.plan, M.hidden, o, CombineMode::two_roundings);
    std::snprintf(buf, sizeof buf, "control: fmaf(acc * gs, w, .) (two roundings) differs (%d elements)",
                  bytes_differ(ref, o));
    expect(bytes_differ(ref, o) > 0, buf);
    std::vector<float> acc_r(g.acc.size(), NAN);
    down_groups(M, g.h, g.plan, acc_r, true);
    combine(acc_r, C, top_k, g.plan, M.hidden, o);
    std::snprintf(buf, sizeof buf, "control: the down's K chunks reversed differs (%d elements)", bytes_differ(ref, o));
    expect(bytes_differ(ref, o) > 0, buf);
  }
  (void)clamp;
}

// The combine's elision of the span's zero-weight union slots. The span chain is total = fmaf(acc_j, c_j, total) over
// every union slot (c_j = gs_down * w, +0 for a slot the token did not route to); the grouped chain skips c_j = 0.
// fmaf(acc, +0, total) = total + (+-0) is the identity unless total is -0. From +0 a chain reaches -0 only through
// underflow (an exact nonzero sum rounding to zero keeps its sign; an exact zero sum is +0 in round-to-nearest). The
// kernels' values cannot underflow: h and the dequantized weights are FP16, the weights are E2M1 (a multiple of 0.5)
// times an E4M3 block scale (a multiple of 2^-9), so each down product is a multiple of 2^-34 and every FP32 partial sum
// is too (a multiple of 2^-34 below 2^-11 is exact in FP32, above it FP32's own ulp is >= 2^-34): acc is 0 or
// |acc| >= 2^-34. With |c| >= 2^-92 (gs_down ~ 1e-4 .. 1e-2 times a routing weight) every acc * c is a multiple of
// 2^-149, so every exact sum is too: a nonzero one rounds to a nonzero FP32, an exact zero is +0, -0 never appears and
// the elision is exact. run_case checks that lattice on every emulated accumulator; this stress test checks the
// claim on adversarial chains drawn from it (signed zeros, exact cancellations, the lattice's extremes), and that it
// fails off the lattice (underflowing products), so the precondition is real and the test can see a -0 slip.
float lattice_value(std::mt19937& rng) {  // 0, -0, or a multiple of 2^-34 with |v| in [2^-34, 2^24]
  std::uniform_int_distribution<int> kind(0, 9), ex(-34, 24);
  std::uniform_real_distribution<float> m(1.0f, 2.0f);
  const int k = kind(rng);
  if (k == 0) return 0.0f;
  if (k == 1) return -0.0f;
  float v = std::ldexp(m(rng), ex(rng)) * ((rng() & 1u) ? -1.0f : 1.0f);
  if (k == 2) v = std::ldexp(static_cast<float>(1 + rng() % 7) * ((rng() & 1u) ? -1.0f : 1.0f), -34);  // the bottom
  return std::ldexp(std::nearbyint(std::ldexp(v, 34)), -34);  // onto the lattice (ldexp is exact)
}
void elision_stress() {
  char buf[160];
  for (int pass = 0; pass < 2; ++pass) {  // 0: the kernels' lattice (must be exact); 1: off it (must break)
    std::mt19937 rng(2026 + pass);
    std::uniform_int_distribution<int> len(1, 24), kind(0, 9), cex(-40, 0);
    std::uniform_real_distribution<float> m(1.0f, 2.0f), u(-1.0f, 1.0f);
    long long cases = 0, neg_zero = 0, mismatch = 0;
    for (int it = 0; it < 2000000; ++it) {
      const int n = len(rng);
      std::vector<float> acc(n), coef(n);
      for (int j = 0; j < n; ++j) {
        acc[j] = pass == 0 ? lattice_value(rng) : std::ldexp(u(rng), -140 + static_cast<int>(rng() % 40));
        coef[j] = kind(rng) < 4 ? 0.0f : std::ldexp(m(rng), pass == 0 ? cex(rng) : -60);  // +0: a slot not routed
      }
      if (it % 3 == 0 && n >= 2) {  // an exact cancellation: a slot that undoes the running total
        float t = 0.0f;
        for (int j = 0; j + 1 < n; ++j) t = std::fma(acc[j], coef[j], t);
        acc[n - 1] = -t;
        coef[n - 1] = 1.0f;
      }
      float all = 0.0f, routed = 0.0f;
      for (int j = 0; j < n; ++j) {
        all = std::fma(acc[j], coef[j], all);
        if (std::signbit(all) && all == 0.0f) ++neg_zero;
        if (coef[j] != 0.0f) routed = std::fma(acc[j], coef[j], routed);
      }
      ++cases;
      mismatch += std::memcmp(&all, &routed, 4) != 0;
    }
    if (pass == 0) {
      std::snprintf(buf, sizeof buf, "elision on the lattice: %lld chains, all slots == routed only (%lld differ, %lld -0)",
                    cases, mismatch, neg_zero);
      expect(mismatch == 0 && neg_zero == 0, buf);
    } else {
      std::snprintf(buf, sizeof buf, "control: off the lattice (underflow) -0 appears and elision breaks (%lld, %lld)",
                    mismatch, neg_zero);
      expect(mismatch > 0 && neg_zero > 0, buf);
    }
  }
}

}  // namespace

int main() {
  init_f16_table();
  {  // the host FP16 conversion against known values (the emulation's own correctness)
    const bool ok = f_to_f16(1.0f) == 0x3c00 && f_to_f16(65504.0f) == 0x7bff && f_to_f16(65520.0f) == 0x7c00 &&
                    f_to_f16(65519.0f) == 0x7bff && f_to_f16(std::ldexp(1.0f, -24)) == 0x0001 &&
                    f_to_f16(std::ldexp(1.0f, -25)) == 0x0000 && f_to_f16(std::ldexp(3.0f, -25)) == 0x0002 &&
                    f_to_f16(std::ldexp(1.0f, -14)) == 0x0400 && f_to_f16(-2.0f) == 0xc000 &&
                    f_to_f16(1.0f + std::ldexp(1.0f, -11)) == 0x3c00 && f_to_f16(1.0f + std::ldexp(3.0f, -11)) == 0x3c02 &&
                    f16_to_f(0x0001) == std::ldexp(1.0f, -24) && f16_to_f(0x7bff) == 65504.0f &&
                    e4m3_to_f(0x7e) == 448.0f && e4m3_to_f(0x01) == std::ldexp(1.0f, -9) && e4m3_to_f(0x38) == 1.0f;
    int rt = 0;  // every finite FP16 value round-trips
    for (u32 h = 0; h < 65536; ++h)
      if (((h >> 10) & 0x1f) != 31 && f_to_f16(f16_to_f(static_cast<u16>(h))) != h) ++rt;
    expect(ok && rt == 0, "host FP16 / E4M3 conversions (known values, all finite FP16 round-trip)");
  }
  std::mt19937 rng(17);
  const Model A = make_model(16, 512, 512, rng);   // gate / up: 2 K chunks; down: one 512-step (2 chunks)
  const Model B = make_model(40, 768, 768, rng);   // gate / up: 3 chunks; down: a 512-step + the 256 tail
  run_case("A random", A, 64, 8, false, rng);
  run_case("A random, partial last span", A, 200, 8, false, rng);   // 12 spans of 16, then 8 rows (Hi = false)
  run_case("B random", B, 48, 8, false, rng);
  run_case("B edge groups", B, 64, 8, true, rng);                   // 17 / 16 / 0 tokens, top-k shuffled
  run_case("B partial last span", B, 37, 8, false, rng);            // last span 5 rows
  elision_stress();
  std::printf("fp4 grouped CPU emulation: %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
