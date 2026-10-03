// Fast M-row twin of the decode's cuBLAS gemvx order (declarations and the exact
// arithmetic contract: prefill_gemvx.cuh). Same bytes as prefill_decode_rows.cu
// gemvx_tile and, per row, as the decode twin bf16_gemv.cu; only the schedule
// differs:
//
//  * FP32 operands in shared memory, k-major ([k][token], [k][output]), converted
//    from BF16 once per chunk while staging (TMA two chunks ahead into a swizzled
//    BF16 ring, then LDS.128 -> 32 shifts/masks -> STS.128; the Tx 1 / 8 policy
//    tiles use per-thread cp.async instead), so the inner loop is LDS.128 + FFMA
//    only and no prefetch registers compete with the accumulators;
//  * chains -> lane groups: a warp is H lane groups of 32 / H lanes; lane group
//    s of the CTA owns chains t = s % CW + CW c (CW = min(Tx, 8 H)) for its part
//    of the tile, so its lanes read the same k-row, and a thread keeps a RT x RO
//    block of each chain it owns (serving tiles: two chains of 12 x 8, 5 LDS.128
//    per 96 FFMA; measured faster than one chain of 12 x 16 per thread, whose
//    operands leave no registers to prefetch the next k-row). The k-rows of chain
//    t are visited in ascending k;
//  * the chain sums meet only once, after the k loop: every thread writes its
//    partials to shared memory (slices of the tile) and one thread per (token,
//    output) applies the policy's tree in chain order, then y = fma(1, s, 0) + 0.
//
// Changing the chain order (M1b may retarget the decode's order) is local to a
// policy struct (StridedHalving below): kChains / kPeriod / kSpan / offset() give
// the k-rows of each chain in ascending order (chain c visits offset(c, 0..kSpan)
// of every period of kPeriod elements; offset must be affine: offset(c, r) =
// offset(c, 0) + offset(0, r)), combine() folds the kChains sums given in chain
// order. A single sequential chain is StridedHalving<1>; "vectorized" chains of V
// consecutive elements are StridedHalving<Tx, V> (chain (j / V) % Tx); another
// tree is another combine(). A Tile instantiates a policy with a geometry (the
// chunk must hold whole periods: KC % kPeriod == 0; the registers bound
// chains-per-thread x RT x RO at ~192).
#include "prefill_gemvx.cuh"

#include <cuda.h>
#include <cuda_bf16.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace {

// ------------------------------------------------------------------ policy
// Tx chains, chain of element j = (j / V) % Tx, each ascending in j from +0;
// halving tree s[t] += s[t + w/2], w = Tx .. 2 (cuBLAS gemvx for V = 1).
template <int TX, int V = 1>
struct StridedHalving {
  static constexpr int kChains = TX;
  static constexpr int kSpan = V;         // elements of one chain per period
  static constexpr int kPeriod = TX * V;  // elements per period
  static_assert(TX >= 1 && (TX & (TX - 1)) == 0, "halving tree needs a power-of-two Tx");
  // k offset (within a period) of element r (< kSpan) of chain c; ascending in r.
  __device__ __forceinline__ static constexpr int offset(int c, int r) { return c * V + r; }
  // Folds the chain sums get(0) .. get(kChains - 1).
  template <class Get>
  __device__ __forceinline__ static float combine(Get get) {
    float s[TX];
#pragma unroll
    for (int t = 0; t < TX; ++t) s[t] = get(t);
#pragma unroll
    for (int w = TX; w > 1; w >>= 1)
#pragma unroll
      for (int t = 0; t < w / 2; ++t) s[t] = __fadd_rn(s[t], s[t + w / 2]);
    return s[0];
  }
};

// ------------------------------------------------------------------ geometry
// NW warps of H lane groups (LG = 32 / H lanes): S = NW H chain slots. CW =
// min(Tx, S) slots own distinct chain sets (CPS chains each); G = S / CW slot
// groups split the tile (GT along tokens, G / GT along outputs). A lane group is
// LT (tokens) x LO (outputs) lanes; a thread keeps RT x RO values of each of its
// chains. KC = k elements per pipeline chunk. Tma: TMA staging (KC == 64).
template <class Chains_, int NW_, int H_, int LT_, int RT_, int RO_, int GT_, int KC_, bool Tma_>
struct Tile {
  using Chains = Chains_;
  static constexpr int TX = Chains::kChains;
  static constexpr int NW = NW_, H = H_, LT = LT_, RT = RT_, RO = RO_, GT = GT_, KC = KC_;
  static constexpr bool Tma = Tma_;
  static constexpr int kThreads = NW * 32;
  static constexpr int LG = 32 / H, S = NW * H;
  static constexpr int CW = TX < S ? TX : S;
  static constexpr int G = S / CW;
  static constexpr int CPS = TX / CW;
  static constexpr int LO = LG / LT, GO = G / GT;
  static constexpr int TOK = GT * LT * RT, OUT = GO * LO * RO;
  static_assert(32 % H == 0 && LG % LT == 0 && S % CW == 0 && TX % CW == 0 && G % GT == 0, "tile");
  static_assert(RT % 4 == 0 && RO % 4 == 0, "operands are LDS.128 granules");
  static_assert(KC % Chains::kPeriod == 0 && KC % 8 == 0, "a chunk holds whole periods");
  // Shared FP32 rows in 16-byte granules. A quarter warp (one LDS.128 phase)
  // reads a few granules of one row, a thread RT / 4 (RO / 4) consecutive ones;
  // when that span is 2, 4 or 8 granules, one pad granule per 8 spreads them over
  // distinct bank quads (the span never crosses a pad).
  static constexpr int QX = TOK / 4, QW = OUT / 4;
  static constexpr bool PX = RT == 8 || RT == 16 || RT == 32;
  static constexpr bool PW = RO == 8 || RO == 16 || RO == 32;
  static constexpr int XP = 4 * (QX + (PX ? (QX + 7) / 8 : 0));  // floats per x row
  static constexpr int WP = 4 * (QW + (PW ? (QW + 7) / 8 : 0));  // floats per w row
  static constexpr int KV = KC / 8;
  // TMA layout: k-row j starts kSkew * (j / 8) floats later (2 granules per
  // k-vector), so the conversion stores of 4 k-vectors x 2 quads (a quarter warp)
  // hit distinct bank quads; kSkew * (j / 8) splits into chain and row parts.
  static constexpr int kSkew = Tma ? 8 : 0;
  static constexpr int XR = KC * XP + kSkew * (KV - 1);  // floats of the x region
  static constexpr int WR = KC * WP + kSkew * (KV - 1);  // floats of the w region
  static constexpr int kStage = XR + WR;                 // floats per FP32 stage
  static __host__ __device__ constexpr int row_x(int j) { return j * XP + kSkew * (j >> 3); }
  static __host__ __device__ constexpr int row_w(int j) { return j * WP + kSkew * (j >> 3); }
  // cp.async staging: slots of 4 rows x 8 k of x or W per chunk. The owner thread
  // copies them (four 16-byte cp.async, zero-filled past the last row) into its
  // BF16 ring slot ([4][kSlots][16 B] per stage: conflict-free) and, after the
  // wait, converts its own slot into eight FP32 k-rows (STS.128); eight
  // consecutive lanes take eight consecutive granules of one k-vector, so those
  // stores are conflict-free too.
  static constexpr int SX = (QX + 7) / 8 * 8 * KV, SW = (QW + 7) / 8 * 8 * KV;
  static constexpr int kSlots = SX + SW;
  static constexpr int kSlotsPerThread = (kSlots + kThreads - 1) / kThreads;
  // TMA staging: per stage an x box [TOK][64] and a W box [OUT][64] of BF16 with
  // the 128-byte swizzle (16-byte chunk c of row r at c ^ (r & 7)); warp w < SWX
  // converts x quads 4w .. 4w + 3, the next SWW warps the W quads; lane l takes
  // quad 4 w' + (l >> 2 & 1) + 2 (l >> 4), k-vector (l & 3) + 4 (l >> 3 & 1), so a
  // quarter warp reads 8 distinct swizzled chunks and stores 8 distinct bank quads.
  static constexpr int SWX = (QX + 3) / 4, SWW = (QW + 3) / 4;
  static constexpr int kBoxX = TOK * 128, kBoxW = OUT * 128;  // bytes per box
  static constexpr int kRingBytes = Tma ? 2 * (kBoxX + kBoxW) : 2 * kSlots * 64;
  // Shared memory: [FP32 stage 0][stage 1][ring (1024-aligned for TMA)][2 barriers]
  static constexpr int kRingOffset = Tma ? (2 * kStage * 4 + 1023) / 1024 * 1024 : 2 * kStage * 4;
  static constexpr int kBarOffset = kRingOffset + kRingBytes;
  static constexpr int kSmemBytesCore = kBarOffset + 16;
  // Epilogue slices: RS thread rows at a time, part[TX][SLT][OUTP] in the stages
  // and ring (no copy is in flight then).
  static constexpr int OUTP = OUT + 4;
  static constexpr int kSpace = kBarOffset / 4;
  static constexpr int rs_fit(int rs) {
    return rs == 0 ? 1 : (RT % rs == 0 && TX * GT * LT * rs * OUTP <= kSpace) ? rs : rs_fit(rs - 1);
  }
  static constexpr int RS = rs_fit(RT);
  static constexpr int SLT = GT * LT * RS;
  static_assert(TX * SLT * OUTP <= kSpace, "epilogue slice fits the shared memory");
  // + 1024 slack: the dynamic shared memory base is aligned up to 1024 for TMA.
  static constexpr std::size_t kSmemBytes = kSmemBytesCore + (Tma ? 1024 : 0);
  static_assert(kSmemBytes <= 101376, "shared memory");
  // The last warp has no conversion slot: its lane 0 issues the TMA copies.
  static constexpr int kIssuer = kThreads - 32;
  static_assert(!Tma || (KC == 64 && Chains::kSpan == 1 && Chains::kPeriod % 8 == 0 && SWX + SWW < NW &&
                         QX % 4 == 0 && QW % 4 == 0 && TOK <= 256 && OUT <= 256),
                "TMA staging layout");
  static __host__ __device__ constexpr int pad_x(int g) { return PX ? g + (g >> 3) : g; }
  static __host__ __device__ constexpr int pad_w(int g) { return PW ? g + (g >> 3) : g; }
};

struct Projections {
  const __nv_bfloat16* w0;
  const __nv_bfloat16* w1;
  void* y0;
  void* y1;
  int ldw0, ldw1, ldy0, ldy1, outputs0, outputs1;
  int tiles0;       // output tiles of projection 0
  int out_tiles;    // output tiles of both projections
  int token_tiles;  // ceil(rows / TOK)
};

// TMA descriptors of x, W0, W1 (unused by the cp.async kernels).
struct Maps {
  CUtensorMap x, w0, w1;
};

// Raster: groups of kGroup token tiles; inside a group consecutive CTAs walk the
// group's token tiles for one output tile, then the next output tile. The CTAs
// running together share few x / W tiles, x of a group stays in L2 while all
// output tiles pass, and W is streamed once per group.
constexpr int kGroup = 8;

__device__ __forceinline__ float bf16_lo(unsigned word) { return __uint_as_float(word << 16); }
__device__ __forceinline__ float bf16_hi(unsigned word) { return __uint_as_float(word & 0xffff0000U); }
__device__ __forceinline__ unsigned word_of(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
// Eight k-rows of four consecutive granule values: raw[r] holds 8 BF16 (k = 8kv
// .. 8kv + 7) of row r; row e of the result goes to d + e * pitch.
__device__ __forceinline__ void store_converted(const uint4 (&raw)[4], float* d, int pitch) {
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    float4 v;
    const unsigned w0 = word_of(raw[0], e >> 1), w1 = word_of(raw[1], e >> 1), w2 = word_of(raw[2], e >> 1),
                   w3 = word_of(raw[3], e >> 1);
    if (e & 1) v = make_float4(bf16_hi(w0), bf16_hi(w1), bf16_hi(w2), bf16_hi(w3));
    else v = make_float4(bf16_lo(w0), bf16_lo(w1), bf16_lo(w2), bf16_lo(w3));
    *reinterpret_cast<float4*>(d + e * pitch) = v;
  }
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

template <class T, bool Bf16Out>
__global__ void __launch_bounds__(T::kThreads, 1)
    gemvx_fast_kernel(const __nv_bfloat16* __restrict__ x, int ldx, int rows, int k, Projections pr,
                      const __grid_constant__ Maps maps) {
  using Chains = typename T::Chains;
  constexpr int CW = T::CW, CPS = T::CPS, LT = T::LT, LO = T::LO, LG = T::LG, RT = T::RT, RO = T::RO,
                GT = T::GT, KC = T::KC, XP = T::XP, WP = T::WP;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  // TMA: base aligned up to 1024 bytes (the swizzle atom), slack reserved.
  float* const smem = reinterpret_cast<float*>(
      T::Tma ? smem_raw + ((1024 - (static_cast<unsigned>(__cvta_generic_to_shared(smem_raw)) & 1023)) & 1023)
             : smem_raw);
  const unsigned smem_base = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  // Projection and tile of this CTA.
  const int block = static_cast<int>(blockIdx.x);
  const int group = block / (kGroup * pr.out_tiles);
  const int group_tiles = min(kGroup, pr.token_tiles - group * kGroup);
  const int local = block - group * kGroup * pr.out_tiles;
  const int token_tile = group * kGroup + local % group_tiles;
  const int tile = local / group_tiles;
  const bool first = tile < pr.tiles0;
  const int out_tile = first ? tile : tile - pr.tiles0;
  const __nv_bfloat16* __restrict__ w = first ? pr.w0 : pr.w1;
  const int ldw = first ? pr.ldw0 : pr.ldw1;
  const int outputs = first ? pr.outputs0 : pr.outputs1;
  const int token0 = token_tile * T::TOK, out0 = out_tile * T::OUT;
  const int chunks = k / KC;
  float* const ring = smem + T::kRingOffset / 4;
  const unsigned bars = smem_base + T::kBarOffset;

  // ---- cp.async staging. Per slot: element offset of its first row / k-vector
  // in x or W, float offset of its first FP32 k-row in the stage, flags (bit
  // r < 4: row r exists; 16: slot used; 32: x).
  constexpr int SPT = T::Tma ? 1 : T::kSlotsPerThread;
  unsigned src[SPT], dst[SPT], live[SPT];
  if constexpr (!T::Tma) {
#pragma unroll
    for (int i = 0; i < SPT; ++i) {
      const int s = tid + i * T::kThreads;
      const bool is_x = s < T::SX;
      const int local = is_x ? s : s - T::SX;
      const int kv = (local >> 3) % T::KV;
      const int q = (local / (8 * T::KV)) * 8 + (local & 7);
      const int quads = is_x ? T::QX : T::QW;
      const int row0 = (is_x ? token0 : out0) + 4 * q;
      const int limit = is_x ? rows : outputs;
      const bool used = s < T::kSlots && q < quads;
      unsigned m = (used ? 16U : 0U) | (is_x ? 32U : 0U);
#pragma unroll
      for (int r = 0; r < 4; ++r) m |= (used && row0 + r < limit ? 1U : 0U) << r;
      live[i] = m;
      src[i] = used ? static_cast<unsigned>(row0 < limit ? row0 : 0) * static_cast<unsigned>(is_x ? ldx : ldw) +
                          8U * kv
                    : 0U;
      dst[i] = is_x ? 8 * kv * XP + 4 * T::pad_x(q) : T::XR + 8 * kv * WP + 4 * T::pad_w(q);
    }
  } else {
    // TMA conversion slot of this thread (warps >= SWX + SWW only wait).
    const bool is_x = warp < T::SWX;
    const int q = 4 * (is_x ? warp : warp - T::SWX) + ((lane >> 2) & 1) + 2 * (lane >> 4);
    const int kv = (lane & 3) + 4 * ((lane >> 3) & 1);
    live[0] = (warp < T::SWX + T::SWW ? 16U : 0U) | (is_x ? 32U : 0U);
    // bits 0..23: ring bytes of the quad's row 0 in a stage; 24..26: k-vector;
    // 27: quad parity ((4 q + r) & 7 == 4 (q & 1) + r, the swizzle row input).
    src[0] = static_cast<unsigned>((is_x ? 0 : T::kBoxX) + 4 * q * 128) | (static_cast<unsigned>(kv) << 24) |
             (static_cast<unsigned>(q & 1) << 27);
    dst[0] = is_x ? T::row_x(8 * kv) + 4 * T::pad_x(q) : T::XR + T::row_w(8 * kv) + 4 * T::pad_w(q);
  }

  // Fetch chunk into ring stage chunk & 1: one TMA transaction on barrier
  // chunk & 1 (nothing past the last chunk), or one cp.async group (chunk <
  // chunks).
  auto fetch = [&](int chunk) {
    if constexpr (T::Tma) {
      if (tid == T::kIssuer && chunk < chunks) {
        const unsigned bar = bars + 8 * (chunk & 1);
        const unsigned stage = smem_base + T::kRingOffset + (chunk & 1) * (T::kBoxX + T::kBoxW);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        mbar_expect_tx(bar, T::kBoxX + T::kBoxW);
        tma_2d(stage, &maps.x, bar, chunk * KC, token0);
        // Separate calls keep each descriptor address a constant (no waterfall).
        if (first) tma_2d(stage + T::kBoxX, &maps.w0, bar, chunk * KC, out0);
        else tma_2d(stage + T::kBoxX, &maps.w1, bar, chunk * KC, out0);
      }
    } else {
      const unsigned base =
          smem_base + T::kRingOffset + static_cast<unsigned>((chunk & 1) * T::kSlots * 64);
#pragma unroll
      for (int i = 0; i < SPT; ++i) {
        if (!(live[i] & 16U)) continue;
        const int s = tid + i * T::kThreads;
        const bool is_x = live[i] & 32U;
        const __nv_bfloat16* row = (is_x ? x : w) + src[i] + static_cast<std::size_t>(chunk) * KC;
        const std::size_t ld = static_cast<unsigned>(is_x ? ldx : ldw);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const bool copy = live[i] >> r & 1U;
          const unsigned d = base + static_cast<unsigned>((r * T::kSlots + s) * 16);
          const __nv_bfloat16* g = row + (copy ? r * ld : 0);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(g), "r"(copy ? 16U : 0U)
                       : "memory");
        }
      }
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
  };
  // Waits for chunk (issued two iterations earlier) to land in the ring.
  auto landed = [&](int chunk) {
    if constexpr (T::Tma) {
      if (chunk < chunks) mbar_wait(bars + 8 * (chunk & 1), (chunk >> 1) & 1);
    } else {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    }
  };
  // Ring stage chunk & 1 -> FP32 stage chunk & 1 (own slot).
  auto convert = [&](int chunk) {
    if constexpr (T::Tma) {
      if (!(live[0] & 16U)) return;  // warps past the conversion slots (warp-uniform)
      const unsigned kv = (src[0] >> 24) & 7U, odd = src[0] >> 27;
      const unsigned char* box = reinterpret_cast<const unsigned char*>(ring) +
                                 (chunk & 1) * (T::kBoxX + T::kBoxW) + (src[0] & 0xffffffU);
      uint4 raw[4];
#pragma unroll
      for (int r = 0; r < 4; ++r)  // swizzled 16-byte chunk kv of quad row 4q + r
        raw[r] = *reinterpret_cast<const uint4*>(box + r * 128 + ((kv ^ (4U * odd + r)) << 4));
      store_converted(raw, smem + (chunk & 1) * T::kStage + dst[0], live[0] & 32U ? XP : WP);
    } else {
      const float* from = ring + (chunk & 1) * T::kSlots * 16;
#pragma unroll
      for (int i = 0; i < SPT; ++i) {
        if (!(live[i] & 16U)) continue;
        const int s = tid + i * T::kThreads;
        uint4 raw[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) raw[r] = *reinterpret_cast<const uint4*>(from + (r * T::kSlots + s) * 4);
        store_converted(raw, smem + (chunk & 1) * T::kStage + dst[i], live[i] & 32U ? XP : WP);
      }
    }
  };

  // ---- this thread's chains and operand offsets
  const int slot = tid / LG, lg = tid % LG;
  const int g = slot / CW, cs = slot % CW;
  const int gt = g % GT, go = g / GT;
  const int lt = lg / LO, lo = lg % LO;
  const int xg = (gt * LT + lt) * (RT / 4), wg = (go * LO + lo) * (RO / 4);
  int xoff[CPS], woff[CPS];
#pragma unroll
  for (int c = 0; c < CPS; ++c) {
    const int chain = cs + CW * c;
    xoff[c] = T::row_x(Chains::offset(chain, 0)) + 4 * T::pad_x(xg);
    woff[c] = T::XR + T::row_w(Chains::offset(chain, 0)) + 4 * T::pad_w(wg);
  }
  float acc[CPS][RT][RO];
#pragma unroll
  for (int c = 0; c < CPS; ++c)
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
      for (int o = 0; o < RO; ++o) acc[c][i][o] = 0.0F;

  // ---- k loop: chunk c computes from FP32 stage c & 1 while chunk c + 2 is in
  // flight; then chunk c + 1 (landed) is converted into the other stage.
  constexpr int kRowsPerChain = KC / Chains::kPeriod * Chains::kSpan;
  constexpr int kRows = CPS * kRowsPerChain;
  if constexpr (T::Tma) {
    if (tid == T::kIssuer) {
      mbar_init(bars, 1);
      mbar_init(bars + 8, 1);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    fetch(0);
    fetch(1);
  } else {
    fetch(0);
    if (chunks > 1) fetch(1);
    else asm volatile("cp.async.commit_group;\n" ::: "memory");  // one group per iteration
  }
  landed(0);
  convert(0);
  __syncthreads();
  for (int chunk = 0; chunk < chunks; ++chunk) {
    const float* stage = smem + (chunk & 1) * T::kStage;
    if (T::Tma || chunk + 2 < chunks) fetch(chunk + 2);
    else asm volatile("cp.async.commit_group;\n" ::: "memory");
#pragma unroll
    for (int idx = 0; idx < kRows; ++idx) {
      const int c = idx / kRowsPerChain, pr_ = idx % kRowsPerChain;
      // Row p kPeriod + offset(chain, r): offset(chain, 0) is in xoff / woff.
      const int row = pr_ / Chains::kSpan * Chains::kPeriod + Chains::offset(0, pr_ % Chains::kSpan);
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
        for (int o = 0; o < RO; ++o) acc[c][i][o] = __fmaf_rn(wv[o], xv[i], acc[c][i][o]);
    }
    if (chunk + 1 < chunks) {
      landed(chunk + 1);
      convert(chunk + 1);
    }
    __syncthreads();
  }
  // Every issued copy was waited for by its issuer's CTA before the last barrier
  // (only empty cp.async groups remain), so the partials may reuse the ring.
  if constexpr (!T::Tma) asm volatile("cp.async.wait_group 0;\n" ::: "memory");

  // ---- chain sums meet in shared memory, RS thread rows per slice
  float* part = smem;  // [TX][SLT][OUTP]
  void* y = first ? pr.y0 : pr.y1;
  const int ldy = first ? pr.ldy0 : pr.ldy1;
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
      const float sum = Chains::combine([&](int t) { return p[t * SLT * OUTP]; });
      const int token = token0 + (st / RS) * RT + s0 + st % RS, output = out0 + n;
      if (token < rows && output < outputs) {
        const float result = __fadd_rn(__fmaf_rn(1.0F, sum, 0.0F), 0.0F);
        const std::size_t o = static_cast<std::size_t>(token) * ldy + output;
        if constexpr (Bf16Out) static_cast<__nv_bfloat16*>(y)[o] = __float2bfloat16_rn(result);
        else static_cast<float*>(y)[o] = result;
      }
    }
    __syncthreads();
  }
}

// ------------------------------------------------------------------ variants
// Serving tiles (Tx 16: Compressors; Tx 32: Indexer compressor, weights_proj) and
// the Tx 1 / 8 policy-coverage tiles.
//                         policy               NW  H LT  RT  RO GT  KC  TMA
using Tile16 = Tile<StridedHalving<16>, 8, 1, 4, 12, 8, 1, 64, true>;    // 48 x 64, 2 chains of 12 x 8
using Tile32 = Tile<StridedHalving<32>, 8, 2, 4, 12, 8, 1, 64, true>;    // 48 x 32, 2 chains of 12 x 8
using Tile8 = Tile<StridedHalving<8>, 8, 1, 8, 12, 16, 1, 32, false>;    // 96 x 64, 1 chain / thread
using Tile1 = Tile<StridedHalving<1>, 8, 1, 8, 12, 16, 2, 16, false>;    // 192 x 256, 8 slot groups

template <class T, bool B>
cudaError_t opt_in() {
  return cudaFuncSetAttribute(gemvx_fast_kernel<T, B>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(T::kSmemBytes));
}

std::atomic<bool> prepared{false};

cudaError_t prepare() {
  if (prepared.load(std::memory_order_acquire)) return cudaSuccess;
  cudaError_t status = cudaSuccess;
  for (cudaError_t s : {opt_in<Tile16, false>(), opt_in<Tile16, true>(), opt_in<Tile32, false>(),
                        opt_in<Tile32, true>(), opt_in<Tile8, false>(), opt_in<Tile8, true>(),
                        opt_in<Tile1, false>(), opt_in<Tile1, true>()})
    if (s != cudaSuccess) status = s;
  if (status == cudaSuccess) prepared.store(true, std::memory_order_release);
  return status;
}

bool encode(CUtensorMap* map, const void* pointer, int k, int rows, int ld, int box_rows) {
  const cuuint64_t dims[2] = {static_cast<cuuint64_t>(k), static_cast<cuuint64_t>(rows)};
  const cuuint64_t strides[1] = {static_cast<cuuint64_t>(ld) * 2};
  const cuuint32_t box[2] = {64, static_cast<cuuint32_t>(box_rows)};
  const cuuint32_t elements[2] = {1, 1};
  return cuTensorMapEncodeTiled(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(pointer), dims, strides,
                                box, elements, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <class T>
cudaError_t launch(const void* x, int ldx, int rows, int k, int bf16_out, Projections pr, cudaStream_t stream) {
  if (k % T::KC) return cudaErrorInvalidValue;
  pr.tiles0 = (pr.outputs0 + T::OUT - 1) / T::OUT;
  pr.out_tiles = pr.tiles0 + (pr.outputs1 > 0 ? (pr.outputs1 + T::OUT - 1) / T::OUT : 0);
  pr.token_tiles = (rows + T::TOK - 1) / T::TOK;
  const long long blocks = static_cast<long long>(pr.token_tiles) * pr.out_tiles;
  if (blocks > 0x7fffffffLL) return cudaErrorInvalidValue;
  Maps maps{};
  if constexpr (T::Tma) {
    if (!encode(&maps.x, x, k, rows, ldx, T::TOK) || !encode(&maps.w0, pr.w0, k, pr.outputs0, pr.ldw0, T::OUT) ||
        !encode(&maps.w1, pr.w1, k, pr.outputs1 > 0 ? pr.outputs1 : pr.outputs0, pr.ldw1, T::OUT))
      return cudaErrorInvalidValue;
  }
  const dim3 grid(static_cast<unsigned>(blocks));
  const auto* xb = static_cast<const __nv_bfloat16*>(x);
  if (bf16_out) gemvx_fast_kernel<T, true><<<grid, T::kThreads, T::kSmemBytes, stream>>>(xb, ldx, rows, k, pr, maps);
  else gemvx_fast_kernel<T, false><<<grid, T::kThreads, T::kSmemBytes, stream>>>(xb, ldx, rows, k, pr, maps);
  return cudaGetLastError();
}

bool aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0; }

}  // namespace

extern "C" cudaError_t mirage_deepseek_v4_prefill_gemvx_prepare() { return prepare(); }

extern "C" cudaError_t mirage_deepseek_v4_prefill_gemvx_pair(const void* x, int ldx, int rows, int k, int tx,
                                                             int bf16_out, const void* w0, int ldw0, void* y0,
                                                             int ldy0, int outputs0, const void* w1, int ldw1,
                                                             void* y1, int ldy1, int outputs1,
                                                             cudaStream_t stream) {
  // Staging offsets are 32-bit element offsets from x / W.
  constexpr long long kOffsetLimit = 0xffffffffLL;
  if (rows <= 0 || outputs0 <= 0 || outputs1 < 0 || k <= 0 || ldx < k || ldw0 < k || ldx % 8 || ldw0 % 8 ||
      !aligned16(x) || !aligned16(w0) || !y0 || static_cast<long long>(rows) * ldx > kOffsetLimit ||
      static_cast<long long>(outputs0) * ldw0 > kOffsetLimit ||
      (outputs1 > 0 && (ldw1 < k || ldw1 % 8 || !aligned16(w1) || !y1 ||
                        static_cast<long long>(outputs1) * ldw1 > kOffsetLimit)))
    return cudaErrorInvalidValue;
  if (const cudaError_t status = prepare(); status != cudaSuccess) return status;
  Projections pr{static_cast<const __nv_bfloat16*>(w0),
                 static_cast<const __nv_bfloat16*>(outputs1 > 0 ? w1 : w0),
                 y0,
                 outputs1 > 0 ? y1 : y0,
                 ldw0,
                 outputs1 > 0 ? ldw1 : ldw0,
                 ldy0,
                 outputs1 > 0 ? ldy1 : ldy0,
                 outputs0,
                 outputs1,
                 0,
                 0,
                 0};
  switch (tx) {
    case 16: return launch<Tile16>(x, ldx, rows, k, bf16_out, pr, stream);
    case 32: return launch<Tile32>(x, ldx, rows, k, bf16_out, pr, stream);
    case 8: return launch<Tile8>(x, ldx, rows, k, bf16_out, pr, stream);
    case 1: return launch<Tile1>(x, ldx, rows, k, bf16_out, pr, stream);
    default: return cudaErrorInvalidValue;
  }
}

extern "C" cudaError_t mirage_deepseek_v4_prefill_gemvx_fast(const void* x, int ldx, const void* w, int ldw,
                                                             void* y, int ldy, int rows, int outputs, int k,
                                                             int tx, int bf16_out, cudaStream_t stream) {
  return mirage_deepseek_v4_prefill_gemvx_pair(x, ldx, rows, k, tx, bf16_out, w, ldw, y, ldy, outputs, nullptr,
                                               0, nullptr, 0, 0, stream);
}
