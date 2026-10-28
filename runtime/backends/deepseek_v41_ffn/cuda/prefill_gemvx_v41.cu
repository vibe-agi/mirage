// M-row twin of the cuBLAS 13.1.1 gemvx kernels that serve the V4.1 C1
// decode's n = 1 GEMVs (src/plugin.cpp launch_fp32_gemv / launch_bf16_gemv /
// launch_bf16_grouped_gemv), identified with nsys on GB10 and matched with
// absorption-structured operands (x = 1, W = small integers + 2^24 - 2^24,
// whose BF16 result reveals the accumulation order; 4096 experiments per shape,
// 0 mismatches; the component gates of tests/v41_prefill_attention_test.cu
// compare every serving shape with the decode's cuBLAS call):
//   internal::gemvx::kernel, Tx chains per output; element j belongs to chain
//   (j / V) % Tx; each chain accumulates acc = fma(W[o][j], x[j], acc) in
//   ascending j from +0; the Tx chain sums meet in the halving tree
//   s[t] += s[t + w/2], w = Tx .. 2; y = fma(1, s[0], +0) + (+0), stored as
//   fp32 or rounded to bf16.
//   Tx 32, V 1: ratio-2 compressor (fp32 W 512 x 5120), weights_proj (16 x
//     5120), wo_a (4 x 1024 x 4096, COMPUTE_32F), Router (384 x 5120);
//   Tx 16, V 1: ratio-1 compressor wkv (bf16 512 x 5120);
//   Tx 32, V 16: index wk (128 x 512; the T7 specialization, block (32, 8),
//     each lane a contiguous run of 16 elements).
// x holds bf16 values (the fp32 compressor input is the exact widening of the
// bf16 attention norm); W is bf16 or fp32.
//
// Schedules (only the schedule differs from the decode; every (token, output)
// keeps the chains and the tree above):
//  * BF16 W, V = 1 (wo_a, weights_proj, ratio-1 wkv): the V4-0731 M3c tile
//    (runtime/backends/deepseek_v4_ffn/src/prefill_gemvx.cu, gated there against
//    the same cuBLAS order), ported for one projection: FP32 operands in shared
//    memory, k-major, staged by TMA two chunks ahead into a 128-byte-swizzled
//    BF16 ring and converted once per chunk; a warp is H lane groups, lane group
//    s owns chains s % CW + CW c, so its lanes read the same k-row (broadcast
//    LDS.128) and a thread keeps a 12 x 8 block of each of its two chains; the
//    chain sums meet once, after the k loop, in shared memory, where one thread
//    per (token, output) applies the halving tree in chain order.
//  * FP32 W (ratio-2 compressor): 256 threads; lane group g of Tx lanes owns an
//    RT x RO block of (token, output) accumulators of chain t = lane; operands
//    are widened to fp32 in shared memory in k-major layout ([k][token],
//    [k][output], padded by 4 floats so a quarter warp's LDS.128 of 8
//    consecutive k-rows hits distinct bank quads), and the next K chunk is
//    fetched into registers while the current one is consumed.
//  * V = 16 (index wk, 268 MFLOP per 4096 rows): a plain tile.
#include "decode_gemvx_v41.cuh"
#include "prefill_common_v41.cuh"

#include <cstdlib>
#include "prefill_internal_v41.hpp"

#include <cuda.h>

#include <mutex>

namespace mirage_v41_prefill {
namespace {

template <int TX>
struct Geometry {
  static constexpr int kGroups = 256 / TX;           // lane groups of Tx chains
  static constexpr int GT = TX == 32 ? 2 : 4;        // groups along tokens
  static constexpr int GO = kGroups / GT;            // groups along outputs
  static constexpr int RT = 16, RO = 8;               // accumulator block per thread
  static constexpr int TOK = GT * RT, OUT = GO * RO;  // CTA tile
  static constexpr int STEPS = 8;                     // chain elements per K chunk
  static constexpr int KC = TX * STEPS;               // K elements per chunk
  static constexpr int TOKP = TOK + 4, OUTP = OUT + 4;
  static constexpr int kSmem = KC * (TOKP + OUTP) * 4;
  // Global fetch per chunk: x TOK x KC bf16 and W OUT x KC (bf16 or fp32) in 16 B vectors.
  static constexpr int XV = TOK * KC / 8;
};

template <int TX, bool WFp32>
struct Fetch {
  using G = Geometry<TX>;
  static constexpr int WPER = WFp32 ? 4 : 8;          // elements per 16-byte vector
  static constexpr int WV = G::OUT * G::KC / WPER;
  static constexpr int XN = (G::XV + 255) / 256, WN = (WV + 255) / 256;
  uint4 xr[XN];
  uint4 wr[WN];
};

template <int TX, bool WFp32, bool YBf16>
__global__ void __launch_bounds__(256, 1) gemvx_fast(const __nv_bfloat16* __restrict__ x, int ldx,
                                                     const void* __restrict__ w_raw, int ldw, void* __restrict__ y,
                                                     int ldy, int tokens, int outputs, int k) {
  using G = Geometry<TX>;
  using F = Fetch<TX, WFp32>;
  extern __shared__ __align__(16) float smem[];
  float* xs = smem;                        // [KC][TOKP]
  float* ws = smem + G::KC * G::TOKP;      // [KC][OUTP]
  const int tid = static_cast<int>(threadIdx.x);
  const int t = tid % TX, g = tid / TX, gt = g % G::GT, go = g / G::GT;
  const int token0 = static_cast<int>(blockIdx.y) * G::TOK, out0 = static_cast<int>(blockIdx.x) * G::OUT;
  F f;
  auto fetch = [&](int k0) {
#pragma unroll
    for (int n = 0; n < F::XN; ++n) {
      const int i = tid + 256 * n;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (i < G::XV) {
        const int r = (i / 2) % G::TOK, c = (i / (2 * G::TOK)) * 2 + i % 2;
        if (token0 + r < tokens)
          v = __ldg(reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(token0 + r) * ldx + k0 + c * 8));
      }
      f.xr[n] = v;
    }
#pragma unroll
    for (int n = 0; n < F::WN; ++n) {
      const int i = tid + 256 * n;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (i < F::WV) {
        const int r = (i / 2) % G::OUT, c = (i / (2 * G::OUT)) * 2 + i % 2;
        if (out0 + r < outputs) {
          if constexpr (WFp32)
            v = __ldg(reinterpret_cast<const uint4*>(static_cast<const float*>(w_raw) +
                                                     static_cast<std::size_t>(out0 + r) * ldw + k0 + c * 4));
          else
            v = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(w_raw) +
                                                     static_cast<std::size_t>(out0 + r) * ldw + k0 + c * 8));
        }
      }
      f.wr[n] = v;
    }
  };
  auto store = [&] {
#pragma unroll
    for (int n = 0; n < F::XN; ++n) {
      const int i = tid + 256 * n;
      if (i < G::XV) {
        const int r = (i / 2) % G::TOK, c = (i / (2 * G::TOK)) * 2 + i % 2;
        const uint4 v = f.xr[n];
        float* d = xs + (c * 8) * G::TOKP + r;
        d[0 * G::TOKP] = bf_lo(v.x); d[1 * G::TOKP] = bf_hi(v.x);
        d[2 * G::TOKP] = bf_lo(v.y); d[3 * G::TOKP] = bf_hi(v.y);
        d[4 * G::TOKP] = bf_lo(v.z); d[5 * G::TOKP] = bf_hi(v.z);
        d[6 * G::TOKP] = bf_lo(v.w); d[7 * G::TOKP] = bf_hi(v.w);
      }
    }
#pragma unroll
    for (int n = 0; n < F::WN; ++n) {
      const int i = tid + 256 * n;
      if (i < F::WV) {
        const int r = (i / 2) % G::OUT, c = (i / (2 * G::OUT)) * 2 + i % 2;
        const uint4 v = f.wr[n];
        float* d = ws + (c * F::WPER) * G::OUTP + r;
        if constexpr (WFp32) {
          d[0 * G::OUTP] = __uint_as_float(v.x); d[1 * G::OUTP] = __uint_as_float(v.y);
          d[2 * G::OUTP] = __uint_as_float(v.z); d[3 * G::OUTP] = __uint_as_float(v.w);
        } else {
          d[0 * G::OUTP] = bf_lo(v.x); d[1 * G::OUTP] = bf_hi(v.x);
          d[2 * G::OUTP] = bf_lo(v.y); d[3 * G::OUTP] = bf_hi(v.y);
          d[4 * G::OUTP] = bf_lo(v.z); d[5 * G::OUTP] = bf_hi(v.z);
          d[6 * G::OUTP] = bf_lo(v.w); d[7 * G::OUTP] = bf_hi(v.w);
        }
      }
    }
  };
  float acc[G::RT][G::RO];
#pragma unroll
  for (int i = 0; i < G::RT; ++i)
#pragma unroll
    for (int j = 0; j < G::RO; ++j) acc[i][j] = 0.0F;
  fetch(0);
  for (int k0 = 0; k0 < k; k0 += G::KC) {
    __syncthreads();  // the previous chunk's reads are done
    store();
    __syncthreads();
    if (k0 + G::KC < k) fetch(k0 + G::KC);
#pragma unroll
    for (int u = 0; u < G::STEPS; ++u) {
      const int kk = t + TX * u;  // chain t's element, ascending
      float xv[G::RT], wv[G::RO];
      const float* xrow = xs + kk * G::TOKP + gt * G::RT;
      const float* wrow = ws + kk * G::OUTP + go * G::RO;
#pragma unroll
      for (int i = 0; i < G::RT; i += 4) {
        const float4 v = *reinterpret_cast<const float4*>(xrow + i);
        xv[i] = v.x; xv[i + 1] = v.y; xv[i + 2] = v.z; xv[i + 3] = v.w;
      }
#pragma unroll
      for (int j = 0; j < G::RO; j += 4) {
        const float4 v = *reinterpret_cast<const float4*>(wrow + j);
        wv[j] = v.x; wv[j + 1] = v.y; wv[j + 2] = v.z; wv[j + 3] = v.w;
      }
#pragma unroll
      for (int i = 0; i < G::RT; ++i)
#pragma unroll
        for (int j = 0; j < G::RO; ++j) acc[i][j] = fma_rn(wv[j], xv[i], acc[i][j]);
    }
  }
#pragma unroll
  for (int i = 0; i < G::RT; ++i)
#pragma unroll
    for (int j = 0; j < G::RO; ++j) {
      float v = acc[i][j];
#pragma unroll
      for (int h = TX / 2; h >= 1; h >>= 1) {
        const float other = __shfl_down_sync(0xffffffffU, v, h, TX);
        if (t < h) v = add_rn(v, other);
      }
      const int token = token0 + gt * G::RT + i, output = out0 + go * G::RO + j;
      if (t == 0 && token < tokens && output < outputs) {
        const float result = add_rn(fma_rn(1.0F, v, 0.0F), 0.0F);
        const std::size_t o = static_cast<std::size_t>(token) * ldy + output;
        if constexpr (YBf16) static_cast<__nv_bfloat16*>(y)[o] = __float2bfloat16_rn(result);
        else static_cast<float*>(y)[o] = result;
      }
    }
}

// Tx 32 chains of V = 16 contiguous elements (index wk: K = 512 = one period).
__global__ void __launch_bounds__(256) gemvx_v16_kernel(const __nv_bfloat16* __restrict__ x, int ldx,
                                                 const __nv_bfloat16* __restrict__ w, void* __restrict__ y, int ldy,
                                                 int tokens, int outputs, int k) {
  // One warp per (token, 8 outputs); lane t = chain t; K = 512.
  const int warp = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) / 32);
  const int t = static_cast<int>(threadIdx.x % 32);
  const int groups = (outputs + 7) / 8;
  const int token = warp / groups, o0 = (warp % groups) * 8;
  if (token >= tokens) return;
  float xv[16];
  {
    const auto* xr = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(token) * ldx + t * 16);
    const uint4 a = xr[0], b = xr[1];
    const unsigned words[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      xv[2 * i] = bf_lo(words[i]);
      xv[2 * i + 1] = bf_hi(words[i]);
    }
  }
  for (int j = 0; j < 8; ++j) {
    const int output = o0 + j;
    float acc = 0.0F;
    if (output < outputs) {
      const auto* wr = reinterpret_cast<const uint4*>(w + static_cast<std::size_t>(output) * k + t * 16);
      const uint4 a = wr[0], b = wr[1];
      const unsigned words[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc = fma_rn(bf_lo(words[i]), xv[2 * i], acc);
        acc = fma_rn(bf_hi(words[i]), xv[2 * i + 1], acc);
      }
    }
#pragma unroll
    for (int h = 16; h >= 1; h >>= 1) {
      const float other = __shfl_down_sync(0xffffffffU, acc, h);
      if (t < h) acc = add_rn(acc, other);
    }
    if (t == 0 && output < outputs)
      static_cast<__nv_bfloat16*>(y)[static_cast<std::size_t>(token) * ldy + output] =
          __float2bfloat16_rn(add_rn(fma_rn(1.0F, acc, 0.0F), 0.0F));
  }
}

// ------------------------------------------------ TMA tiles (BF16 W, V = 1)
namespace tma {

// NW warps of H lane groups (LG = 32 / H lanes): S = NW H chain slots. CW =
// min(Tx, S) slots own distinct chain sets (CPS chains each); G = S / CW slot
// groups split the tile (GT along tokens, G / GT along outputs). A lane group is
// LT (tokens) x LO (outputs) lanes; a thread keeps RT x RO values of each of its
// chains. KC = 64 k elements per pipeline chunk (one TMA box row of 128 bytes).
// F8: W is E4M3 with UE8M0 scales of 32 x 32 blocks (the checkpoint's wo_a); its
// box is [OUT][64] bytes without swizzle and the conversion dequantizes it as the
// package's official fold did (mirage_v41_gemvx::Fp8W, the decode twin's own
// arithmetic): the FP32 stage holds exactly the floats the BF16 fold widens to.
template <int TX_, int NW_, int H_, int LT_, int RT_, int RO_, int GT_, bool F8_ = false>
struct Tile {
  static constexpr int TX = TX_, NW = NW_, H = H_, LT = LT_, RT = RT_, RO = RO_, GT = GT_, KC = 64;
  static constexpr bool F8 = F8_;
  static constexpr int kThreads = NW * 32;
  static constexpr int LG = 32 / H, S = NW * H;
  static constexpr int CW = TX < S ? TX : S;
  static constexpr int G = S / CW;
  static constexpr int CPS = TX / CW;
  static constexpr int LO = LG / LT, GO = G / GT;
  static constexpr int TOK = GT * LT * RT, OUT = GO * LO * RO;
  static_assert(32 % H == 0 && LG % LT == 0 && S % CW == 0 && TX % CW == 0 && G % GT == 0, "tile");
  static_assert(RT % 4 == 0 && RO % 4 == 0, "operands are LDS.128 granules");
  static_assert(KC % TX == 0 && TX % 8 == 0, "a chunk holds whole periods of Tx elements");
  // Shared FP32 rows in 16-byte granules; when a thread's span is 2, 4 or 8
  // granules, one pad granule per 8 spreads a quarter warp over distinct quads.
  static constexpr int QX = TOK / 4, QW = OUT / 4;
  static constexpr bool PX = RT == 8 || RT == 16 || RT == 32;
  static constexpr bool PW = RO == 8 || RO == 16 || RO == 32;
  static constexpr int XP = 4 * (QX + (PX ? (QX + 7) / 8 : 0));  // floats per x k-row
  static constexpr int WP = 4 * (QW + (PW ? (QW + 7) / 8 : 0));  // floats per w k-row
  static constexpr int KV = KC / 8;
  // k-row j starts kSkew * (j / 8) floats later, so the conversion stores of a
  // quarter warp hit distinct bank quads; kSkew * (j / 8) splits into chain and
  // row parts because Tx is a multiple of 8.
  static constexpr int kSkew = 8;
  static constexpr int XR = KC * XP + kSkew * (KV - 1);
  static constexpr int WR = KC * WP + kSkew * (KV - 1);
  static constexpr int kStage = XR + WR;  // floats per FP32 stage
  static __host__ __device__ constexpr int row_x(int j) { return j * XP + kSkew * (j >> 3); }
  static __host__ __device__ constexpr int row_w(int j) { return j * WP + kSkew * (j >> 3); }
  // Per stage an x box [TOK][64] and a W box [OUT][64] of BF16 with the 128-byte
  // swizzle (16-byte chunk c of row r at c ^ (r & 7)); warp w < SWX converts x
  // quads 4w .. 4w + 3, the next SWW warps the W quads; lane l takes quad
  // 4 w' + (l >> 2 & 1) + 2 (l >> 4), k-vector (l & 3) + 4 (l >> 3 & 1).
  static constexpr int SWX = (QX + 3) / 4, SWW = (QW + 3) / 4;
  static constexpr int kBoxX = TOK * 128, kBoxW = OUT * (F8 ? 64 : 128);
  static constexpr int kRingBytes = 2 * (kBoxX + kBoxW);
  // [FP32 stage 0][stage 1][BF16 ring (1024-aligned)][2 barriers]
  static constexpr int kRingOffset = (2 * kStage * 4 + 1023) / 1024 * 1024;
  static constexpr int kBarOffset = kRingOffset + kRingBytes;
  // Epilogue slices: RS thread rows at a time, part[TX][SLT][OUTP] over the
  // stages and the ring (no copy is in flight then).
  static constexpr int OUTP = OUT + 4;
  static constexpr int kSpace = kBarOffset / 4;
  static constexpr int rs_fit(int rs) {
    return rs == 0 ? 1 : (RT % rs == 0 && TX * GT * LT * rs * OUTP <= kSpace) ? rs : rs_fit(rs - 1);
  }
  static constexpr int RS = rs_fit(RT);
  static constexpr int SLT = GT * LT * RS;
  static_assert(TX * SLT * OUTP <= kSpace, "epilogue slice fits the shared memory");
  // + 1024: the dynamic shared memory base is aligned up to 1024 for the swizzle.
  static constexpr int kSmemBytes = kBarOffset + 16 + 1024;
  static_assert(kSmemBytes <= 101376, "shared memory");
  static constexpr int kIssuer = kThreads - 32;  // lane 0 of the last warp issues the copies
  static_assert(SWX + SWW < NW && QX % 4 == 0 && QW % 4 == 0 && TOK <= 256 && OUT <= 256,
                "TMA staging layout");
  static __host__ __device__ constexpr int pad_x(int g) { return PX ? g + (g >> 3) : g; }
  static __host__ __device__ constexpr int pad_w(int g) { return PW ? g + (g >> 3) : g; }
};

//                    Tx  NW  H LT  RT  RO GT
using Tile16 = Tile<16, 8, 1, 4, 12, 8, 1>;  // 48 x 64, 2 chains of 12 x 8 per thread
using Tile32 = Tile<32, 8, 2, 4, 12, 8, 1>;  // 48 x 32, 2 chains of 12 x 8 per thread
using Tile32F8 = Tile<32, 8, 2, 4, 12, 8, 1, true>;  // the same tile, E4M3 W (wo_a)

struct Maps {
  CUtensorMap x, w;
};
// F8 tiles: the UE8M0 scale of W row r, k-block b is scale[(r / 32) * scale_ld + b].
struct Scales {
  const std::uint8_t* scale;
  int scale_ld;
};

// Raster: groups of kGroup token tiles; consecutive CTAs walk the group's token
// tiles for one output tile, then the next output tile (x of a group stays in
// L2 while the output tiles pass; W is streamed once per group).
constexpr int kGroup = 8;

__device__ __forceinline__ unsigned word_of(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
// Eight k-rows of four consecutive granule values: raw[r] holds 8 BF16 (k = 8kv
// .. 8kv + 7) of row r; k-row e of the result goes to d + e * pitch.
__device__ __forceinline__ void store_converted(const uint4 (&raw)[4], float* d, int pitch) {
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    float4 v;
    const unsigned w0 = word_of(raw[0], e >> 1), w1 = word_of(raw[1], e >> 1), w2 = word_of(raw[2], e >> 1),
                   w3 = word_of(raw[3], e >> 1);
    if (e & 1) v = make_float4(bf_hi(w0), bf_hi(w1), bf_hi(w2), bf_hi(w3));
    else v = make_float4(bf_lo(w0), bf_lo(w1), bf_lo(w2), bf_lo(w3));
    *reinterpret_cast<float4*>(d + e * pitch) = v;
  }
}

// F8: rows 4 quad .. 4 quad + 3, k = 8 kv .. 8 kv + 7, already dequantized.
__device__ __forceinline__ void store_rows(const float (&w)[4][8], float* d, int pitch) {
#pragma unroll
  for (int e = 0; e < 8; ++e)
    *reinterpret_cast<float4*>(d + e * pitch) = make_float4(w[0][e], w[1][e], w[2][e], w[3][e]);
}

__device__ __forceinline__ void mbar_init(unsigned bar, unsigned count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(unsigned bar, unsigned bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(unsigned bar, unsigned parity) {
  asm volatile(
      "{\n"
      ".reg .pred done;\n"
      "WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
      "@!done bra WAIT_%=;\n"
      "}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void tma_2d(unsigned dst, const CUtensorMap* map, unsigned bar, int x, int y) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n" ::"r"(
          dst),
      "l"(reinterpret_cast<std::uint64_t>(map)), "r"(bar), "r"(x), "r"(y)
      : "memory");
}

// SS (P2, F8 only; the wo_a prefill tile): the tile's UE8M0 scales are
// widened once into shared memory before the k loop. Without SS the W
// conversion reads them from global memory per chunk: four dependent loads
// per W lane on the critical path of every chunk's barrier. The same floats
// reach the same decode, so the bits are the same.
constexpr int kMaxScaleBlocks = 256;  // k <= 8192 for SS
template <class T>
constexpr int scale_bytes() {
  return T::F8 ? T::OUT / 32 * kMaxScaleBlocks * 4 : 0;
}

template <class T, bool YBf16, bool SS = false>
__global__ void __launch_bounds__(T::kThreads, 1)
    tile_kernel(int rows, int k, int outputs, void* __restrict__ y, int ldy, int token_tiles, int out_tiles,
                Scales scales, const __grid_constant__ Maps maps) {
  constexpr int TX = T::TX, CW = T::CW, CPS = T::CPS, LT = T::LT, LO = T::LO, LG = T::LG, RT = T::RT, RO = T::RO,
                GT = T::GT, KC = T::KC, XP = T::XP, WP = T::WP;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  float* const smem = reinterpret_cast<float*>(
      smem_raw + ((1024 - (static_cast<unsigned>(__cvta_generic_to_shared(smem_raw)) & 1023)) & 1023));
  const unsigned smem_base = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int block = static_cast<int>(blockIdx.x);
  const int group = block / (kGroup * out_tiles);
  const int group_tiles = min(kGroup, token_tiles - group * kGroup);
  const int local = block - group * kGroup * out_tiles;
  const int token0 = (group * kGroup + local % group_tiles) * T::TOK;
  const int out0 = (local / group_tiles) * T::OUT;
  const int chunks = k / KC;
  const unsigned char* const ring = reinterpret_cast<const unsigned char*>(smem) + T::kRingOffset;
  const unsigned bars = smem_base + T::kBarOffset;
  float* const sscale = smem + (T::kBarOffset + 16) / 4;  // SS: [OUT / 32][kMaxScaleBlocks]
  if constexpr (T::F8 && SS) {
    static_assert(T::OUT % 32 == 0, "SS: tiles cover whole 32-row scale blocks");
    const int blocks = k / 32, scale_rows = T::OUT / 32;
    for (int i = tid; i < scale_rows * blocks; i += T::kThreads) {
      const int rb = i / blocks, b = i % blocks, row = out0 + 32 * rb;
      sscale[rb * kMaxScaleBlocks + b] =
          row < outputs ? mirage_v41_gemvx::e8m0_to_float(__ldg(
                              scales.scale + static_cast<std::size_t>(row / 32) * scales.scale_ld + b))
                        : 1.0F;  // blocks past `outputs`: zero-filled box, never stored
    }
    // Published by the __syncthreads after the barrier init below.
  }

  // Conversion slot of this thread (warps >= SWX + SWW only wait).
  const bool converts = warp < T::SWX + T::SWW;
  const bool is_x = warp < T::SWX;
  const int quad = 4 * (is_x ? warp : warp - T::SWX) + ((lane >> 2) & 1) + 2 * (lane >> 4);
  const unsigned kv = static_cast<unsigned>((lane & 3) + 4 * ((lane >> 3) & 1));
  const unsigned odd = static_cast<unsigned>(quad & 1);
  const int box_offset = is_x ? 4 * quad * 128 : T::kBoxX + 4 * quad * (T::F8 ? 64 : 128);
  const int dst = is_x ? T::row_x(8 * static_cast<int>(kv)) + 4 * T::pad_x(quad)
                       : T::XR + T::row_w(8 * static_cast<int>(kv)) + 4 * T::pad_w(quad);

  // Chunk -> ring stage chunk & 1: one TMA transaction on barrier chunk & 1
  // (nothing past the last chunk).
  auto fetch = [&](int chunk) {
    if (tid == T::kIssuer && chunk < chunks) {
      const unsigned bar = bars + 8 * (chunk & 1);
      const unsigned stage = smem_base + T::kRingOffset + (chunk & 1) * (T::kBoxX + T::kBoxW);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      mbar_expect_tx(bar, T::kBoxX + T::kBoxW);
      tma_2d(stage, &maps.x, bar, chunk * KC, token0);
      tma_2d(stage + T::kBoxX, &maps.w, bar, chunk * KC, out0);
    }
  };
  // Waits for chunk (issued two iterations earlier) to land in the ring.
  auto landed = [&](int chunk) {
    if (chunk < chunks) mbar_wait(bars + 8 * (chunk & 1), (chunk >> 1) & 1);
  };
  // Ring stage chunk & 1 -> FP32 stage chunk & 1 (own slot).
  auto convert = [&](int chunk) {
    if (!converts) return;  // warp-uniform
    const unsigned char* box = ring + (chunk & 1) * (T::kBoxX + T::kBoxW) + box_offset;
    if constexpr (T::F8) {
      if (!is_x) {  // warp-uniform: 8 E4M3 of each of the quad's 4 rows, one scale block
        float w[4][8];
        if constexpr (SS) {  // the quad's four rows share one 32-row scale block
          const float s =
              sscale[((4 * quad) / 32) * kMaxScaleBlocks + (chunk * KC + 8 * static_cast<int>(kv)) / 32];
#pragma unroll
          for (int r = 0; r < 4; ++r)
            mirage_v41_gemvx::Fp8W<8>::decode(*reinterpret_cast<const uint2*>(box + r * 64 + 8 * kv), s, w[r]);
          store_rows(w, smem + (chunk & 1) * T::kStage + dst, WP);
          return;
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int row = out0 + 4 * quad + r;
          const float s = row < outputs
                              ? mirage_v41_gemvx::e8m0_to_float(__ldg(
                                    scales.scale + static_cast<std::size_t>(row / 32) * scales.scale_ld +
                                    (chunk * KC + 8 * static_cast<int>(kv)) / 32))
                              : 1.0F;  // rows past `outputs`: zero-filled box, never stored
          const uint2 q = *reinterpret_cast<const uint2*>(box + r * 64 + 8 * kv);
          mirage_v41_gemvx::Fp8W<8>::decode(q, s, w[r]);
        }
        store_rows(w, smem + (chunk & 1) * T::kStage + dst, WP);
        return;
      }
    }
    uint4 raw[4];
#pragma unroll
    for (int r = 0; r < 4; ++r)  // swizzled 16-byte chunk kv of quad row 4 quad + r
      raw[r] = *reinterpret_cast<const uint4*>(box + r * 128 + ((kv ^ (4U * odd + static_cast<unsigned>(r))) << 4));
    store_converted(raw, smem + (chunk & 1) * T::kStage + dst, is_x ? XP : WP);
  };

  // This thread's chains and operand offsets.
  const int slot = tid / LG, lg = tid % LG;
  const int g = slot / CW, cs = slot % CW;
  const int gt = g % GT, go = g / GT;
  const int lt = lg / LO, lo = lg % LO;
  const int xg = (gt * LT + lt) * (RT / 4), wg = (go * LO + lo) * (RO / 4);
  int xoff[CPS], woff[CPS];
#pragma unroll
  for (int c = 0; c < CPS; ++c) {
    const int chain = cs + CW * c;
    xoff[c] = T::row_x(chain) + 4 * T::pad_x(xg);
    woff[c] = T::XR + T::row_w(chain) + 4 * T::pad_w(wg);
  }
  float acc[CPS][RT][RO];
#pragma unroll
  for (int c = 0; c < CPS; ++c)
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
      for (int o = 0; o < RO; ++o) acc[c][i][o] = 0.0F;

  // k loop: chunk c computes from FP32 stage c & 1 while chunk c + 2 is in
  // flight; then chunk c + 1 (landed) is converted into the other stage.
  constexpr int kRowsPerChain = KC / TX;
  constexpr int kRows = CPS * kRowsPerChain;
  if (tid == T::kIssuer) {
    mbar_init(bars, 1);
    mbar_init(bars + 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  fetch(0);
  fetch(1);
  landed(0);
  convert(0);
  __syncthreads();
  for (int chunk = 0; chunk < chunks; ++chunk) {
    const float* stage = smem + (chunk & 1) * T::kStage;
    fetch(chunk + 2);
#pragma unroll
    for (int idx = 0; idx < kRows; ++idx) {
      const int c = idx / kRowsPerChain, row = (idx % kRowsPerChain) * TX;  // chain element k = row + chain
      const float* xb = stage + xoff[c] + T::row_x(row);
      const float* wb = stage + woff[c] + T::row_w(row);
      float xv[RT], wv[RO];
#pragma unroll
      for (int q = 0; q < RT / 4; ++q)
        *reinterpret_cast<float4*>(&xv[4 * q]) = *reinterpret_cast<const float4*>(xb + 4 * q);
#pragma unroll
      for (int q = 0; q < RO / 4; ++q)
        *reinterpret_cast<float4*>(&wv[4 * q]) = *reinterpret_cast<const float4*>(wb + 4 * q);
#pragma unroll
      for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int o = 0; o < RO; ++o) acc[c][i][o] = fma_rn(wv[o], xv[i], acc[c][i][o]);
    }
    if (chunk + 1 < chunks) {
      landed(chunk + 1);
      convert(chunk + 1);
    }
    __syncthreads();
  }

  // The chain sums meet in shared memory, RS thread rows per slice; one thread
  // per (token, output) folds the Tx sums with the halving tree in chain order.
  float* part = smem;  // [TX][SLT][OUTP]
  constexpr int RS = T::RS, SLT = T::SLT, OUTP = T::OUTP, OUT = T::OUT;
#pragma unroll
  for (int s0 = 0; s0 < RT; s0 += RS) {
#pragma unroll
    for (int c = 0; c < CPS; ++c) {
      const int chain = cs + CW * c;
#pragma unroll
      for (int i = 0; i < RS; ++i) {
        float* d = part + (chain * SLT + (gt * LT + lt) * RS + i) * OUTP + (go * LO + lo) * RO;
#pragma unroll
        for (int o = 0; o < RO; o += 4)
          *reinterpret_cast<float4*>(d + o) =
              make_float4(acc[c][s0 + i][o], acc[c][s0 + i][o + 1], acc[c][s0 + i][o + 2], acc[c][s0 + i][o + 3]);
      }
    }
    __syncthreads();
    for (int j = tid; j < SLT * OUT; j += T::kThreads) {
      const int st = j / OUT, n = j % OUT;
      const float* p = part + st * OUTP + n;
      float sums[TX];
#pragma unroll
      for (int t = 0; t < TX; ++t) sums[t] = p[t * SLT * OUTP];
#pragma unroll
      for (int w = TX; w > 1; w >>= 1)
#pragma unroll
        for (int t = 0; t < w / 2; ++t) sums[t] = add_rn(sums[t], sums[t + w / 2]);
      const int token = token0 + (st / RS) * RT + s0 + st % RS, output = out0 + n;
      if (token < rows && output < outputs) {
        const float result = add_rn(fma_rn(1.0F, sums[0], 0.0F), 0.0F);
        const std::size_t o = static_cast<std::size_t>(token) * ldy + output;
        if constexpr (YBf16) static_cast<__nv_bfloat16*>(y)[o] = __float2bfloat16_rn(result);
        else static_cast<float*>(y)[o] = result;
      }
    }
    __syncthreads();
  }
}

// BF16: box [box_rows][64] with the 128-byte swizzle; bytes (E4M3): box
// [box_rows][64] bytes, no swizzle.
bool encode(CUtensorMap* map, const void* pointer, int k, int rows, int ld, int box_rows, bool bytes = false) {
  const cuuint64_t dims[2] = {static_cast<cuuint64_t>(k), static_cast<cuuint64_t>(rows)};
  const cuuint64_t strides[1] = {static_cast<cuuint64_t>(ld) * (bytes ? 1 : 2)};
  const cuuint32_t box[2] = {64, static_cast<cuuint32_t>(box_rows)};
  const cuuint32_t elements[2] = {1, 1};
  return cuTensorMapEncodeTiled(map, bytes ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
                                const_cast<void*>(pointer), dims, strides, box, elements,
                                CU_TENSOR_MAP_INTERLEAVE_NONE,
                                bytes ? CU_TENSOR_MAP_SWIZZLE_NONE : CU_TENSOR_MAP_SWIZZLE_128B,
                                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <class T, bool YBf16, bool SS = false>
cudaError_t launch(const void* x, int ldx, const void* w, void* y, int ldy, int rows, int outputs, int k,
                   cudaStream_t stream, Scales scales = {}) {
  constexpr int smem_bytes = T::kSmemBytes + (SS ? scale_bytes<T>() : 0);
  static_assert(smem_bytes <= 101376, "shared memory");
  if (SS && k / 32 > kMaxScaleBlocks) return cudaErrorInvalidValue;
  static std::once_flag once;
  static cudaError_t configured = cudaSuccess;
  std::call_once(once, [] {
    configured = cudaFuncSetAttribute(tile_kernel<T, YBf16, SS>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      smem_bytes);
  });
  if (configured != cudaSuccess) return configured;
  const int token_tiles = (rows + T::TOK - 1) / T::TOK, out_tiles = (outputs + T::OUT - 1) / T::OUT;
  const long long blocks = static_cast<long long>(token_tiles) * out_tiles;
  if (blocks > 0x7fffffffLL) return cudaErrorInvalidValue;
  Maps maps{};
  if (!encode(&maps.x, x, k, rows, ldx, T::TOK) || !encode(&maps.w, w, k, outputs, k, T::OUT, T::F8))
    return cudaErrorInvalidValue;
  tile_kernel<T, YBf16, SS><<<static_cast<unsigned>(blocks), T::kThreads, smem_bytes, stream>>>(
      rows, k, outputs, y, ldy, token_tiles, out_tiles, scales, maps);
  return cudaGetLastError();
}

// ---- K1: tile 2 (MIRAGE_V41_WO_A_TILE=2: wo_a; MIRAGE_V41_COMPRESSOR_TILE=2: the
// ratio-2 compressor's fp32-W gemvx). Window 7 (ncu, 4,096 rows): tile_kernel ran
// wo_a at 12.4 TFLOPS with the FMA pipe 43 % busy and issue ~56 % active; the
// SASS of its k loop is ~80 % FFMA, so the SM idles rather than overissues. Per
// 64-element chunk every warp computes, then warps 0-2 (x) and 3-4 (E4M3 W:
// UNPACK, HADD2.F32, FMUL, F2F.BF16 per element, narrow pipes) convert the next
// chunk while warps 5-7 wait at the barrier: the conversion sits serialized
// between the chunks' FFMA phases. Tile 2 keeps the compute tile, its FP32
// stage layout and its epilogue (Tile<32, 8, 2, 4, 12, 8, 1>: 48 tokens x 32
// outputs, a thread keeps 12 x 8 values of its two chains cs and cs + 16; one
// CTA per SM, register bound) and changes only the staging schedule:
//  * every thread converts the same share of the next chunk (x rows 4 w .. 4 w +
//    3 and 32 + 2 w .. 33 + 2 w, W rows 4 w .. 4 w + 3, k-pair p per lane), so
//    no warp-divergent branch splits the conversion from the FFMAs: the
//    conversion of chunk c + 1 and the FFMAs of chunk c form one straight block
//    per iteration, and the narrow-pipe work hides under the FMA pipe;
//  * three TMA ring stages (chunk j in stage j % 3), so chunk c + 3 is fetched
//    at the top of iteration c and still lands two iterations ahead.
// Arithmetic: chain t of output (token, o) accumulates fma(W[o][k], x[t][k], acc)
// for k = t, t + 32, .. ascending from +0 (idx order of the compute block below
// is tile_kernel's), the halving tree and fma(1, s, 0) + 0 are tile_kernel's
// epilogue verbatim; W is float(BF16_RN(float(E4M3) * s)) through the same
// fp8x2_dequant (tile_kernel's Fp8W<8>::decode) or the fp32 bits (gemvx_fast's
// operand); x is the exact widening of its bf16. Only where and when the operand
// floats are written to shared memory differs.
enum class W2 { kE4M3, kF32 };

template <W2 WK>
struct Tile2 {
  using C = Tile<32, 8, 2, 4, 12, 8, 1, WK == W2::kE4M3>;  // compute geometry and FP32 stage layout
  static constexpr int TX = C::TX, KC = C::KC, TOK = C::TOK, OUT = C::OUT, kThreads = C::kThreads;
  static_assert(TX == 32 && KC == 64 && TOK == 48 && OUT == 32 && kThreads == 256 && C::CPS == 2 && C::CW == 16,
                "the conversion shares below are written for this tile");
  static_assert(!C::PX && C::pad_w(7) == 7, "x rows are unpadded, W quads 0..7 unpadded");
  static constexpr int kRing = 3;
  static constexpr int kBoxX = TOK * 128;                               // [48][64] BF16, 128-byte swizzle
  static constexpr int kBoxW = OUT * KC * (WK == W2::kE4M3 ? 1 : 4);  // [32][64] E4M3 or FP32, no swizzle
  static constexpr int kRingStage = kBoxX + kBoxW;
  static_assert(kBoxX % 1024 == 0 && kRingStage % 1024 == 0, "every swizzled x box starts 1024-aligned");
  // [FP32 stage 0][stage 1][ring 0..2 (1024-aligned)][3 barriers][E4M3: scales]
  static constexpr int kRingOffset = (2 * C::kStage * 4 + 1023) / 1024 * 1024;
  static constexpr int kBarOffset = kRingOffset + kRing * kRingStage;
  static constexpr int kScaleOffset = kBarOffset + 32;
  static constexpr int kScaleBytes = WK == W2::kE4M3 ? kMaxScaleBlocks * 4 : 0;  // OUT == 32: one row block
  static constexpr int kSmemBytes = kScaleOffset + kScaleBytes + 1024;  // + 1024: base aligned up for the swizzle
  static_assert(kSmemBytes <= 101376, "shared memory");
  // Epilogue slices over the stages and the ring (no copy is in flight then).
  static constexpr int OUTP = OUT + 4;
  static constexpr int kSpace = kBarOffset / 4;
  static constexpr int rs_fit(int rs) {
    return rs == 0 ? 1 : (C::RT % rs == 0 && TX * C::GT * C::LT * rs * OUTP <= kSpace) ? rs : rs_fit(rs - 1);
  }
  static constexpr int RS = rs_fit(C::RT);
  static constexpr int SLT = C::GT * C::LT * RS;
  static_assert(TX * SLT * OUTP <= kSpace, "epilogue slice fits the shared memory");
  static constexpr int kIssuer = kThreads - 32;
};

template <W2 WK, bool YBf16>
__global__ void __launch_bounds__(256, 1)
    tile2_kernel(int rows, int k, int outputs, void* __restrict__ y, int ldy, int token_tiles, int out_tiles,
                 Scales scales, const __grid_constant__ Maps maps) {
  using L = Tile2<WK>;
  using C = typename L::C;
  constexpr int TX = C::TX, CW = C::CW, CPS = C::CPS, LT = C::LT, LO = C::LO, LG = C::LG, RT = C::RT, RO = C::RO,
                GT = C::GT, KC = C::KC, XP = C::XP, WP = C::WP;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  float* const smem = reinterpret_cast<float*>(
      smem_raw + ((1024 - (static_cast<unsigned>(__cvta_generic_to_shared(smem_raw)) & 1023)) & 1023));
  const unsigned smem_base = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int block = static_cast<int>(blockIdx.x);
  const int group = block / (kGroup * out_tiles);
  const int group_tiles = min(kGroup, token_tiles - group * kGroup);
  const int local = block - group * kGroup * out_tiles;
  const int token0 = (group * kGroup + local % group_tiles) * C::TOK;
  const int out0 = (local / group_tiles) * C::OUT;
  const int chunks = k / KC;
  const unsigned char* const ring = reinterpret_cast<const unsigned char*>(smem) + L::kRingOffset;
  const unsigned bars = smem_base + L::kBarOffset;
  float* const sscale = smem + L::kScaleOffset / 4;  // E4M3: [k / 32] of the tile's one 32-row block
  if constexpr (WK == W2::kE4M3) {
    const int blocks = k / 32;
    for (int b = tid; b < blocks; b += C::kThreads)
      sscale[b] = out0 < outputs ? mirage_v41_gemvx::e8m0_to_float(__ldg(
                                       scales.scale + static_cast<std::size_t>(out0 / 32) * scales.scale_ld + b))
                                 : 1.0F;
    // Published by the __syncthreads after the barrier init below.
  }

  // Conversion share of this thread, per chunk: k-pair p (k = 2 p, 2 p + 1 of
  // the chunk); x rows 4 w .. 4 w + 3 (float4 per k-row) and 32 + 2 w, 33 + 2 w
  // (float2), W rows 4 w .. 4 w + 3 (float4). The 8 lanes of a store phase take
  // p = 4 j + a (j = lane & 7, a = lane >> 3): their k-rows 2 p spread over four
  // bank quads; the 32 lanes read 32 distinct words of each box row.
  const int p = 4 * (lane & 7) + (lane >> 3);
  const int xq = 4 * warp, xr2 = 32 + 2 * warp, wq = 4 * warp;
  auto convert = [&](int chunk) {
    const unsigned char* const box = ring + (chunk % L::kRing) * L::kRingStage;
    float* const st = smem + (chunk & 1) * C::kStage;
    // x: BF16 [48][64], 16-byte chunk c of row r at c ^ (r & 7); word (p & 3) of chunk p >> 2.
    unsigned xa[4], xb[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = xq + i;
      xa[i] = *reinterpret_cast<const unsigned*>(box + r * 128 + ((((p >> 2) ^ (r & 7)) << 4) | ((p & 3) << 2)));
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = xr2 + i;
      xb[i] = *reinterpret_cast<const unsigned*>(box + r * 128 + ((((p >> 2) ^ (r & 7)) << 4) | ((p & 3) << 2)));
    }
    // W rows wq .. wq + 3 at k = 2 p, 2 p + 1.
    float wlo[4], whi[4];
    const unsigned char* const wbox = box + L::kBoxX;
    if constexpr (WK == W2::kE4M3) {
      const float s = sscale[(chunk * KC + 2 * p) / 32];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        mirage_v41_gemvx::fp8x2_dequant(*reinterpret_cast<const unsigned short*>(wbox + (wq + i) * KC + 2 * p), s,
                                        wlo[i], whi[i]);
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 v = *reinterpret_cast<const float2*>(wbox + (wq + i) * KC * 4 + 8 * p);
        wlo[i] = v.x;
        whi[i] = v.y;
      }
    }
    // k-rows 2 p and 2 p + 1 share j >> 3, so row 2 p + 1 starts XP / WP floats later.
    float* const dx = st + C::row_x(2 * p);
    *reinterpret_cast<float4*>(dx + xq) = make_float4(bf_lo(xa[0]), bf_lo(xa[1]), bf_lo(xa[2]), bf_lo(xa[3]));
    *reinterpret_cast<float4*>(dx + XP + xq) = make_float4(bf_hi(xa[0]), bf_hi(xa[1]), bf_hi(xa[2]), bf_hi(xa[3]));
    *reinterpret_cast<float2*>(dx + xr2) = make_float2(bf_lo(xb[0]), bf_lo(xb[1]));
    *reinterpret_cast<float2*>(dx + XP + xr2) = make_float2(bf_hi(xb[0]), bf_hi(xb[1]));
    float* const dw = st + C::XR + C::row_w(2 * p) + 4 * C::pad_w(warp);
    *reinterpret_cast<float4*>(dw) = make_float4(wlo[0], wlo[1], wlo[2], wlo[3]);
    *reinterpret_cast<float4*>(dw + WP) = make_float4(whi[0], whi[1], whi[2], whi[3]);
  };

  // Chunk -> ring stage chunk % 3, barrier chunk % 3, phase (chunk / 3) & 1.
  auto fetch = [&](int chunk) {
    if (tid == L::kIssuer && chunk < chunks) {
      const int s = chunk % L::kRing;
      const unsigned bar = bars + 8 * s;
      const unsigned stage = smem_base + L::kRingOffset + s * L::kRingStage;
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      mbar_expect_tx(bar, L::kRingStage);
      tma_2d(stage, &maps.x, bar, chunk * KC, token0);
      tma_2d(stage + L::kBoxX, &maps.w, bar, chunk * KC, out0);
    }
  };
  auto landed = [&](int chunk) { mbar_wait(bars + 8 * (chunk % L::kRing), (chunk / L::kRing) & 1); };

  // This thread's chains and operand offsets (tile_kernel's).
  const int slot = tid / LG, lg = tid % LG;
  const int g = slot / CW, cs = slot % CW;
  const int gt = g % GT, go = g / GT;
  const int lt = lg / LO, lo = lg % LO;
  const int xg = (gt * LT + lt) * (RT / 4), wg = (go * LO + lo) * (RO / 4);
  int xoff[CPS], woff[CPS];
#pragma unroll
  for (int c = 0; c < CPS; ++c) {
    const int chain = cs + CW * c;
    xoff[c] = C::row_x(chain) + 4 * C::pad_x(xg);
    woff[c] = C::XR + C::row_w(chain) + 4 * C::pad_w(wg);
  }
  float acc[CPS][RT][RO];
#pragma unroll
  for (int c = 0; c < CPS; ++c)
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
      for (int o = 0; o < RO; ++o) acc[c][i][o] = 0.0F;
  constexpr int kRowsPerChain = KC / TX;
  constexpr int kRows = CPS * kRowsPerChain;
  // tile_kernel's k block, one k-row at a time: idx = (chain c = idx / 2, element
  // row + chain), ascending per chain (idx 0, 1: chain cs; 2, 3: chain cs + 16).
  static_assert(kRows == 4, "the iteration below splits the k block after idx 1");
  auto compute = [&](int chunk, int idx) {
    const float* stage = smem + (chunk & 1) * C::kStage;
    const int c = idx / kRowsPerChain, row = (idx % kRowsPerChain) * TX;
    const float* xb = stage + xoff[c] + C::row_x(row);
    const float* wb = stage + woff[c] + C::row_w(row);
    float xv[RT], wv[RO];
#pragma unroll
    for (int q = 0; q < RT / 4; ++q)
      *reinterpret_cast<float4*>(&xv[4 * q]) = *reinterpret_cast<const float4*>(xb + 4 * q);
#pragma unroll
    for (int q = 0; q < RO / 4; ++q)
      *reinterpret_cast<float4*>(&wv[4 * q]) = *reinterpret_cast<const float4*>(wb + 4 * q);
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
      for (int o = 0; o < RO; ++o) acc[c][i][o] = fma_rn(wv[o], xv[i], acc[c][i][o]);
  };

  if (tid == L::kIssuer) {
#pragma unroll
    for (int s = 0; s < L::kRing; ++s) mbar_init(bars + 8 * s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
#pragma unroll
  for (int s = 0; s < L::kRing; ++s) fetch(s);
  landed(0);
  convert(0);
  __syncthreads();
  // Iteration c: fetch c + 3 into the ring stage chunk c left (converted in
  // iteration c - 1, released by its barrier); compute c with the conversion of
  // c + 1 (into the FP32 stage chunk c - 1 left) between its k-rows 1 and 2, so
  // the conversion's arithmetic can fill rows 0-1 (its stores may not pass the
  // later rows' operand loads); the barrier publishes c + 1 and releases c.
  for (int chunk = 0; chunk + 1 < chunks; ++chunk) {
    fetch(chunk + L::kRing);
    landed(chunk + 1);
    compute(chunk, 0);
    compute(chunk, 1);
    convert(chunk + 1);
    compute(chunk, 2);
    compute(chunk, 3);
    __syncthreads();
  }
#pragma unroll
  for (int idx = 0; idx < kRows; ++idx) compute(chunks - 1, idx);
  __syncthreads();  // every stage read is done before the epilogue reuses the space

  // tile_kernel's epilogue: the chain sums meet in shared memory, RS thread rows
  // per slice; one thread per (token, output) folds the Tx sums with the halving
  // tree in chain order.
  float* part = smem;  // [TX][SLT][OUTP]
  constexpr int RS = L::RS, SLT = L::SLT, OUTP = L::OUTP, OUT = C::OUT;
#pragma unroll
  for (int s0 = 0; s0 < RT; s0 += RS) {
#pragma unroll
    for (int c = 0; c < CPS; ++c) {
      const int chain = cs + CW * c;
#pragma unroll
      for (int i = 0; i < RS; ++i) {
        float* d = part + (chain * SLT + (gt * LT + lt) * RS + i) * OUTP + (go * LO + lo) * RO;
#pragma unroll
        for (int o = 0; o < RO; o += 4)
          *reinterpret_cast<float4*>(d + o) =
              make_float4(acc[c][s0 + i][o], acc[c][s0 + i][o + 1], acc[c][s0 + i][o + 2], acc[c][s0 + i][o + 3]);
      }
    }
    __syncthreads();
    for (int j = tid; j < SLT * OUT; j += C::kThreads) {
      const int st = j / OUT, n = j % OUT;
      const float* pp = part + st * OUTP + n;
      float sums[TX];
#pragma unroll
      for (int t = 0; t < TX; ++t) sums[t] = pp[t * SLT * OUTP];
#pragma unroll
      for (int w = TX; w > 1; w >>= 1)
#pragma unroll
        for (int t = 0; t < w / 2; ++t) sums[t] = add_rn(sums[t], sums[t + w / 2]);
      const int token = token0 + (st / RS) * RT + s0 + st % RS, output = out0 + n;
      if (token < rows && output < outputs) {
        const float result = add_rn(fma_rn(1.0F, sums[0], 0.0F), 0.0F);
        const std::size_t o = static_cast<std::size_t>(token) * ldy + output;
        if constexpr (YBf16) static_cast<__nv_bfloat16*>(y)[o] = __float2bfloat16_rn(result);
        else static_cast<float*>(y)[o] = result;
      }
    }
    __syncthreads();
  }
}

// FP32 W box [box_rows][64] floats, no swizzle (tile 2's compressor W).
bool encode_f32(CUtensorMap* map, const void* pointer, int k, int rows, int box_rows) {
  const cuuint64_t dims[2] = {static_cast<cuuint64_t>(k), static_cast<cuuint64_t>(rows)};
  const cuuint64_t strides[1] = {static_cast<cuuint64_t>(k) * 4};
  const cuuint32_t box[2] = {64, static_cast<cuuint32_t>(box_rows)};
  const cuuint32_t elements[2] = {1, 1};
  return cuTensorMapEncodeTiled(map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, const_cast<void*>(pointer), dims, strides,
                                box, elements, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <W2 WK, bool YBf16>
cudaError_t launch2(const void* x, int ldx, const void* w, void* y, int ldy, int rows, int outputs, int k,
                    cudaStream_t stream, Scales scales = {}) {
  using L = Tile2<WK>;
  if (k % L::KC != 0 || (WK == W2::kE4M3 && k / 32 > kMaxScaleBlocks)) return cudaErrorInvalidValue;
  static std::once_flag once;
  static cudaError_t configured = cudaSuccess;
  std::call_once(once, [] {
    configured = cudaFuncSetAttribute(tile2_kernel<WK, YBf16>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      L::kSmemBytes);
  });
  if (configured != cudaSuccess) return configured;
  const int token_tiles = (rows + L::TOK - 1) / L::TOK, out_tiles = (outputs + L::OUT - 1) / L::OUT;
  const long long blocks = static_cast<long long>(token_tiles) * out_tiles;
  if (blocks > 0x7fffffffLL) return cudaErrorInvalidValue;
  Maps maps{};
  if (!encode(&maps.x, x, k, rows, ldx, L::TOK) ||
      !(WK == W2::kE4M3 ? encode(&maps.w, w, k, outputs, k, L::OUT, true) : encode_f32(&maps.w, w, k, outputs, L::OUT)))
    return cudaErrorInvalidValue;
  tile2_kernel<WK, YBf16><<<static_cast<unsigned>(blocks), L::kThreads, L::kSmemBytes, stream>>>(
      rows, k, outputs, y, ldy, token_tiles, out_tiles, scales, maps);
  return cudaGetLastError();
}

// Read per call (a gate compares both tiles in one process): "2" selects tile 2.
bool tile2_selected(const char* name) {
  const char* value = std::getenv(name);
  return value != nullptr && value[0] == '2' && value[1] == '\0';
}

}  // namespace tma

template <int TX, bool WFp32, bool YBf16>
cudaError_t launch(const void* x, int ldx, const void* w, void* y, int ldy, int rows, int outputs, int k,
                   cudaStream_t stream) {
  using G = Geometry<TX>;
  static std::once_flag once;
  static cudaError_t configured = cudaSuccess;
  std::call_once(once, [] {
    configured = cudaFuncSetAttribute(gemvx_fast<TX, WFp32, YBf16>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      G::kSmem);
  });
  if (configured != cudaSuccess) return configured;
  const dim3 grid(static_cast<unsigned>((outputs + G::OUT - 1) / G::OUT),
                  static_cast<unsigned>((rows + G::TOK - 1) / G::TOK));
  gemvx_fast<TX, WFp32, YBf16><<<grid, 256, G::kSmem, stream>>>(static_cast<const __nv_bfloat16*>(x), ldx, w, k, y,
                                                               ldy, rows, outputs, k);
  return cudaGetLastError();
}

}  // namespace

cudaError_t gemvx(const void* x, int ldx, const void* w, bool w_fp32, void* y, int ldy, bool y_bf16, int rows,
                  int outputs, int k, int tx, cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  if (outputs <= 0 || k <= 0 || ldx % 8 != 0 || reinterpret_cast<std::uintptr_t>(x) % 16 != 0 ||
      reinterpret_cast<std::uintptr_t>(w) % 16 != 0)
    return cudaErrorInvalidValue;
  // TMA tiles win at larger M; nsys on verify/small-span shows them slower than
  // gemvx_fast for M<=8 (span width). Prefer gemvx_fast when its K schedule fits;
  // force TMA with MIRAGE_V41_PREFILL_GEMVX_TMA=1.
  const char* force_tma = std::getenv("MIRAGE_V41_PREFILL_GEMVX_TMA");
  const bool fast_ok =
      (tx == 32 && k % (32 * Geometry<32>::STEPS) == 0) || (tx == 16 && k % (16 * Geometry<16>::STEPS) == 0);
  // K1: MIRAGE_V41_COMPRESSOR_TILE=2 runs the fp32-W Tx 32 GEMV (the ratio-2
  // compressor) on tile 2 instead of gemvx_fast (same chains and tree).
  if (w_fp32 && tx == 32 && k % 64 == 0 && tma::tile2_selected("MIRAGE_V41_COMPRESSOR_TILE"))
    return y_bf16 ? tma::launch2<tma::W2::kF32, true>(x, ldx, w, y, ldy, rows, outputs, k, stream)
                  : tma::launch2<tma::W2::kF32, false>(x, ldx, w, y, ldy, rows, outputs, k, stream);
  const bool use_tma =
      !fast_ok || rows > 8 || (force_tma != nullptr && force_tma[0] == '1');
  if (use_tma && !w_fp32 && (tx == 16 || tx == 32) && k % 64 == 0) {
    if (tx == 16) return y_bf16 ? tma::launch<tma::Tile16, true>(x, ldx, w, y, ldy, rows, outputs, k, stream)
                                : tma::launch<tma::Tile16, false>(x, ldx, w, y, ldy, rows, outputs, k, stream);
    return y_bf16 ? tma::launch<tma::Tile32, true>(x, ldx, w, y, ldy, rows, outputs, k, stream)
                  : tma::launch<tma::Tile32, false>(x, ldx, w, y, ldy, rows, outputs, k, stream);
  }
  if (tx == 32 && k % (32 * Geometry<32>::STEPS) == 0) {
    if (w_fp32) return y_bf16 ? launch<32, true, true>(x, ldx, w, y, ldy, rows, outputs, k, stream)
                              : launch<32, true, false>(x, ldx, w, y, ldy, rows, outputs, k, stream);
    return y_bf16 ? launch<32, false, true>(x, ldx, w, y, ldy, rows, outputs, k, stream)
                  : launch<32, false, false>(x, ldx, w, y, ldy, rows, outputs, k, stream);
  }
  if (tx == 16 && k % (16 * Geometry<16>::STEPS) == 0) {
    if (w_fp32) return y_bf16 ? launch<16, true, true>(x, ldx, w, y, ldy, rows, outputs, k, stream)
                              : launch<16, true, false>(x, ldx, w, y, ldy, rows, outputs, k, stream);
    return y_bf16 ? launch<16, false, true>(x, ldx, w, y, ldy, rows, outputs, k, stream)
                  : launch<16, false, false>(x, ldx, w, y, ldy, rows, outputs, k, stream);
  }
  return cudaErrorInvalidValue;
}

cudaError_t gemvx_fp8(const void* x, int ldx, const void* w, const void* scale, int scale_ld, void* y, int ldy,
                      int rows, int outputs, int k, cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  if (outputs <= 0 || k <= 0 || k % 64 != 0 || ldx % 8 != 0 || scale_ld < k / 32 || scale == nullptr ||
      reinterpret_cast<std::uintptr_t>(x) % 16 != 0 || reinterpret_cast<std::uintptr_t>(w) % 16 != 0)
    return cudaErrorInvalidValue;
  const tma::Scales scales{static_cast<const std::uint8_t*>(scale), scale_ld};
  // K1: MIRAGE_V41_WO_A_TILE=2 = tile 2 (same chains, tree and W decode; unset
  // or anything else = the tiles below).
  if (k / 32 <= tma::kMaxScaleBlocks && tma::tile2_selected("MIRAGE_V41_WO_A_TILE"))
    return tma::launch2<tma::W2::kE4M3, true>(x, ldx, w, y, ldy, rows, outputs, k, stream, scales);
  // P2: MIRAGE_V41_PREFILL_WO_A_SMEM_SCALES unset or 1 = staged scales (SS), 0 = the
  // P1 tile (read per call so a gate can compare both; the same bits).
  const char* tile2 = std::getenv("MIRAGE_V41_PREFILL_WO_A_SMEM_SCALES");
  if ((tile2 == nullptr || tile2[0] != '0') && k / 32 <= tma::kMaxScaleBlocks)
    return tma::launch<tma::Tile32F8, true, true>(x, ldx, w, y, ldy, rows, outputs, k, stream, scales);
  return tma::launch<tma::Tile32F8, true>(x, ldx, w, y, ldy, rows, outputs, k, stream, scales);
}

cudaError_t gemvx_v16(const void* x, int ldx, const void* w, void* y, int ldy, int rows, int outputs, int k,
                      cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  if (k != 512 || ldx % 8 != 0 || reinterpret_cast<std::uintptr_t>(x) % 16 != 0 ||
      reinterpret_cast<std::uintptr_t>(w) % 16 != 0)
    return cudaErrorInvalidValue;
  const long long warps = static_cast<long long>(rows) * ((outputs + 7) / 8);
  gemvx_v16_kernel<<<static_cast<unsigned>((warps * 32 + 255) / 256), 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x), ldx, static_cast<const __nv_bfloat16*>(w), y, ldy, rows, outputs, k);
  return cudaGetLastError();
}

// ---- M10-3: few-row gemvx (the verify span's compressor) ----------------------
// gemvx_fast's tile is 32 outputs x 32 tokens per CTA: at the span's 1..8 rows
// a 512-output GEMV is 16 CTAs and reads 5-10 MB of weights at 40-100 GB/s.
// Here a CTA owns R outputs (8 lanes each; lane l keeps chains [l CPT, l CPT +
// CPT), CPT = Tx / 8, as gemv_staged) for all T rows; KC-element chunks of the
// R weight rows and of the T x rows ride one cp.async ring (STAGES deep), so
// every period reads both from shared memory. Per (row, output): chain t
// accumulates fma(w[j], x[j], acc) for j = t, t + Tx, .. ascending from +0, the
// halving tree s[t] += s[t + w], w = Tx / 2 .. 1, y = fma(1, s, 0) + 0 — the
// gemvx order (KC and STAGES only partition the ascending loop). Two matrices
// that share x (the ratio-2 wkv / wgate) run in one launch (blockIdx.y).
// L1: (Tx 32, bf16 W, bf16 y) for the verify span's Indexer weights_proj (all
// four TP4 index shares in one launch; `split` places output o at
// (o / split) * split_stride + t * ldy + o % split, the per-share arrays).
namespace {
namespace gx = mirage_v41_gemvx;

template <int TX, bool WFp32>
struct RowsW {
  static constexpr int kLanes = 8, CPT = TX / kLanes, kElem = WFp32 ? 4 : 2;
  static_assert(TX == 32 || (!WFp32 && TX == 16), "the compressor's two gemvx shapes and the Indexer weights");
  static constexpr int kLaneBytes = CPT * kElem;  // 16 (fp32 Tx 32), 8 (bf16 Tx 32) or 4 (bf16 Tx 16) bytes
};

template <int TX, bool WFp32, bool YBf16, int KC, int STAGES, int R, int T>
struct RowsGeometry {
  using W = RowsW<TX, WFp32>;
  static constexpr int kThreads = R * W::kLanes;
  static constexpr int kRowBytes = KC * W::kElem;
  // bf16: 4 rows of a warp read 64 B each per period; a 64-byte shift puts
  // rows 0/2 and 1/3 in different bank halves (2-way at most).
  static constexpr int kStride = kRowBytes + (WFp32 ? 16 : 64);
  static constexpr int kWStage = R * kStride;
  static constexpr int kXStage = T * KC * 2;
  static constexpr int kStage = kWStage + kXStage;
  static constexpr int kWVec = R * kRowBytes / 16, kXVec = kXStage / 16;
  static constexpr int kPeriods = KC / TX;
  static constexpr std::size_t kSmem = static_cast<std::size_t>(STAGES) * kStage;
  static_assert(KC % TX == 0 && kRowBytes % 16 == 0 && kXStage % 16 == 0 && kWStage % 16 == 0, "chunk shape");
  static_assert(R % 4 == 0, "whole warps of 4 outputs");
};

template <int TX, bool WFp32, bool YBf16, int KC, int STAGES, int R, int T>
__global__ void __launch_bounds__(R * 8) gemvx_rows_kernel(const __nv_bfloat16* __restrict__ x, int ldx,
                                                           const void* __restrict__ w0, const void* __restrict__ w1,
                                                           void* __restrict__ y0, void* __restrict__ y1, int ldy,
                                                           int k, int split, long long split_stride) {
  using G = RowsGeometry<TX, WFp32, YBf16, KC, STAGES, R, T>;
  using W = typename G::W;
  extern __shared__ __align__(16) unsigned char rows_smem[];
  const int tid = static_cast<int>(threadIdx.x);
  const bool second = blockIdx.y != 0;
  const int out0 = static_cast<int>(blockIdx.x) * R;
  const auto* wbase = static_cast<const unsigned char*>(second ? w1 : w0) +
                      static_cast<std::size_t>(out0) * static_cast<std::size_t>(k) * W::kElem;
  const std::size_t w_row_bytes = static_cast<std::size_t>(k) * W::kElem;
  const auto* xbase = reinterpret_cast<const unsigned char*>(x);
  const std::size_t x_row_bytes = static_cast<std::size_t>(ldx) * 2;
  const int chunks = k / KC;
  const auto issue = [&](int chunk) {
    if (chunk < chunks) {
      unsigned char* stage = rows_smem + (chunk % STAGES) * G::kStage;
      for (int v = tid; v < G::kWVec; v += G::kThreads) {
        const int r = v / (G::kRowBytes / 16), c = v % (G::kRowBytes / 16);
        gx::cp_async16(stage + r * G::kStride + c * 16,
                       wbase + static_cast<std::size_t>(r) * w_row_bytes +
                           static_cast<std::size_t>(chunk) * G::kRowBytes + c * 16);
      }
      unsigned char* xs = stage + G::kWStage;
      for (int v = tid; v < G::kXVec; v += G::kThreads) {
        const int t = v / (KC * 2 / 16), c = v % (KC * 2 / 16);
        gx::cp_async16(xs + t * KC * 2 + c * 16, xbase + static_cast<std::size_t>(t) * x_row_bytes +
                                                     static_cast<std::size_t>(chunk) * KC * 2 + c * 16);
      }
    }
    gx::cp_async_commit();  // possibly empty: keeps the group count uniform
  };
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) issue(s);
  const int l = tid % W::kLanes, r = tid / W::kLanes;
  float acc[T][W::CPT];
#pragma unroll
  for (int t = 0; t < T; ++t)
#pragma unroll
    for (int c = 0; c < W::CPT; ++c) acc[t][c] = 0.0F;
  for (int chunk = 0; chunk < chunks; ++chunk) {
    issue(chunk + STAGES - 1);
    gx::cp_async_wait<STAGES - 1>();
    __syncthreads();
    const unsigned char* stage = rows_smem + (chunk % STAGES) * G::kStage;
    const unsigned char* wrow = stage + r * G::kStride;
    const auto* xs = reinterpret_cast<const __nv_bfloat16*>(stage + G::kWStage);
#pragma unroll
    for (int p = 0; p < G::kPeriods; ++p) {
      const int e = p * TX + l * W::CPT;  // first of this lane's chains in the chunk
      float wv[W::CPT];
      if constexpr (WFp32) {
        const float4 v = *reinterpret_cast<const float4*>(wrow + e * 4);
        wv[0] = v.x; wv[1] = v.y; wv[2] = v.z; wv[3] = v.w;
      } else if constexpr (W::CPT == 4) {
        const uint2 v = *reinterpret_cast<const uint2*>(wrow + e * 2);
        wv[0] = gx::bf_lo(v.x); wv[1] = gx::bf_hi(v.x); wv[2] = gx::bf_lo(v.y); wv[3] = gx::bf_hi(v.y);
      } else {
        const unsigned v = *reinterpret_cast<const unsigned*>(wrow + e * 2);
        wv[0] = gx::bf_lo(v); wv[1] = gx::bf_hi(v);
      }
#pragma unroll
      for (int t = 0; t < T; ++t) {
        if constexpr (W::CPT == 4) {
          const uint2 xx = *reinterpret_cast<const uint2*>(xs + t * KC + e);
          acc[t][0] = gx::fma_rn(wv[0], gx::bf_lo(xx.x), acc[t][0]);
          acc[t][1] = gx::fma_rn(wv[1], gx::bf_hi(xx.x), acc[t][1]);
          acc[t][2] = gx::fma_rn(wv[2], gx::bf_lo(xx.y), acc[t][2]);
          acc[t][3] = gx::fma_rn(wv[3], gx::bf_hi(xx.y), acc[t][3]);
        } else {
          const unsigned xx = *reinterpret_cast<const unsigned*>(xs + t * KC + e);
          acc[t][0] = gx::fma_rn(wv[0], gx::bf_lo(xx), acc[t][0]);
          acc[t][1] = gx::fma_rn(wv[1], gx::bf_hi(xx), acc[t][1]);
        }
      }
    }
    __syncthreads();  // the stage is refilled next
  }
  gx::cp_async_wait<0>();
#pragma unroll
  for (int t = 0; t < T; ++t) {
    gx::halving_tree<TX / 2, W::CPT, W::kLanes>(acc[t], l);
    if (l == 0) {
      const float result = gx::add_rn(gx::fma_rn(1.0F, acc[t][0], 0.0F), 0.0F);
      const int o = out0 + r;
      const std::size_t at = static_cast<std::size_t>(o / split) * static_cast<std::size_t>(split_stride) +
                             static_cast<std::size_t>(t) * static_cast<std::size_t>(ldy) + o % split;
      if constexpr (YBf16) static_cast<__nv_bfloat16*>(second ? y1 : y0)[at] = __float2bfloat16_rn(result);
      else static_cast<float*>(second ? y1 : y0)[at] = result;
    }
  }
}

template <int TX, bool WFp32, bool YBf16, int KC, int STAGES, int R, int T>
cudaError_t launch_rows(const void* x, int ldx, const void* w0, const void* w1, void* y0, void* y1, int ldy,
                        int outputs, int k, int split, long long split_stride, cudaStream_t stream) {
  using G = RowsGeometry<TX, WFp32, YBf16, KC, STAGES, R, T>;
  const auto kernel = gemvx_rows_kernel<TX, WFp32, YBf16, KC, STAGES, R, T>;
  static_assert(G::kSmem <= 48 * 1024, "no dynamic shared memory opt-in needed");
  if (outputs % R != 0 || k % KC != 0) return cudaErrorInvalidValue;
  const dim3 grid(static_cast<unsigned>(outputs / R), w1 != nullptr ? 2U : 1U);
  kernel<<<grid, G::kThreads, G::kSmem, stream>>>(static_cast<const __nv_bfloat16*>(x), ldx, w0, w1, y0, y1, ldy, k,
                                                  split, split_stride);
  return cudaGetLastError();
}

template <int TX, bool WFp32, bool YBf16, int KC, int STAGES, int R>
cudaError_t dispatch_rows(const void* x, int ldx, const void* w0, const void* w1, void* y0, void* y1, int ldy,
                          int rows, int outputs, int k, int split, long long split_stride, cudaStream_t stream) {
  switch (rows) {
#define MIRAGE_V41_GEMVX_ROWS(T) \
  case T:                                                                                                        \
    return launch_rows<TX, WFp32, YBf16, KC, STAGES, R, T>(x, ldx, w0, w1, y0, y1, ldy, outputs, k, split,        \
                                                           split_stride, stream);
    MIRAGE_V41_GEMVX_ROWS(1)
    MIRAGE_V41_GEMVX_ROWS(2)
    MIRAGE_V41_GEMVX_ROWS(3)
    MIRAGE_V41_GEMVX_ROWS(4)
    MIRAGE_V41_GEMVX_ROWS(5)
    MIRAGE_V41_GEMVX_ROWS(6)
    MIRAGE_V41_GEMVX_ROWS(7)
    MIRAGE_V41_GEMVX_ROWS(8)
    // A1b: 9..16 span rows (MIRAGE_V41_PREFILL_ROWS16); <= 42 KB of stages at 16.
    MIRAGE_V41_GEMVX_ROWS(9)
    MIRAGE_V41_GEMVX_ROWS(10)
    MIRAGE_V41_GEMVX_ROWS(11)
    MIRAGE_V41_GEMVX_ROWS(12)
    MIRAGE_V41_GEMVX_ROWS(13)
    MIRAGE_V41_GEMVX_ROWS(14)
    MIRAGE_V41_GEMVX_ROWS(15)
    MIRAGE_V41_GEMVX_ROWS(16)
#undef MIRAGE_V41_GEMVX_ROWS
    default:
      return cudaErrorInvalidValue;
  }
}

}  // namespace

cudaError_t gemvx_rows(const void* x, int ldx, const void* w0, const void* w1, bool w_fp32, void* y0, void* y1,
                       int ldy, bool y_bf16, int rows, int outputs, int k, int tx, cudaStream_t stream, int split,
                       long long split_stride) {
  static const bool enabled = [] {
    const char* value = std::getenv("MIRAGE_V41_PREFILL_GEMVX_ROWS");
    return value == nullptr || value[0] != '0';
  }();
  const auto misaligned = [](const void* pointer) { return reinterpret_cast<std::uintptr_t>(pointer) % 16 != 0; };
  if (split == 0) {  // one [rows][ldy] array
    split = outputs;
    split_stride = 0;
  }
  if (!enabled || rows < 1 || rows > span_twin_rows() || outputs <= 0 || k <= 0 || ldx % 8 != 0 || split < 1 ||
      split_stride < 0 ||
      (split == outputs ? ldy < outputs : (ldy < split || outputs % split != 0)) || x == nullptr ||
      w0 == nullptr || y0 == nullptr || (w1 == nullptr) != (y1 == nullptr) || misaligned(x) || misaligned(w0) ||
      (w1 != nullptr && misaligned(w1)))
    return cudaErrorInvalidValue;
  if (tx == 32 && w_fp32 && !y_bf16)  // ratio-2 compressor: fp32 W, fp32 y
    return dispatch_rows<32, true, false, 128, 4, 8>(x, ldx, w0, w1, y0, y1, ldy, rows, outputs, k, split,
                                                     split_stride, stream);
  if (tx == 16 && !w_fp32 && y_bf16)  // ratio-1 wkv: bf16 W, bf16 y
    return dispatch_rows<16, false, true, 256, 4, 4>(x, ldx, w0, w1, y0, y1, ldy, rows, outputs, k, split,
                                                     split_stride, stream);
  if (tx == 32 && !w_fp32 && y_bf16)  // L1: Indexer weights_proj (raw bf16 W, bf16 y)
    return dispatch_rows<32, false, true, 256, 4, 4>(x, ldx, w0, w1, y0, y1, ldy, rows, outputs, k, split,
                                                     split_stride, stream);
  return cudaErrorInvalidValue;
}

}  // namespace mirage_v41_prefill
