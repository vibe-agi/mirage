// M-token twins of the serving WO providers (M-v1 contract): the frozen vLLM
// DeepGEMM sm120_fp8_fp4_gemm_1d1d instance (A/B swapped: weights are the MMA A
// operand, tokens the N columns) used for WO-A (4 groups x 1024 x 4096 per TP
// rank) and WO-B (4096 x 4096 per rank), and the packed-UE8M0 WO-B input
// quantizer (quant_m1.cu mirage_qwen_quantize_4096_*).
//
// Per output (weight row r, token t) the admitted kernel computes
//   acc = 0; for every 32-wide K step s in ascending order:
//     acc = mma.sync.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.e4m3.e4m3
//             (A[r][32s..], B[t][32s..], acc, sfa = weight UE8M0 byte of (r, s/4),
//              sfb = activation UE8M0 byte of (t, s/4))
//   out = bf16_rn(acc)
// (sm120_fp8_fp4_gemm_1d1d.cuh, SF-major path: accumulators start at 0, no
// promotion, split-K 1). The per-lane scale registers are the admitted
// kernel's: lane l passes the byte of row (l/4) + ((l%4)&1)*8 of the m16 tile
// and of token column l/4 of the n8 tile, selectors {0, 0}. An MMA element
// depends only on its row, column and C input, so tiling over many tokens
// reproduces the M = 1 launch per token; the prefill gates check it against
// the frozen cubins token by token.
//
// Schedule (M3c): persistent CTAs (one per SM) walk BM x BN (weight rows x
// tokens) tiles in bands of row tiles (row tiles fastest inside a band, then
// token tiles): band 1 = tokens fastest (the activations stay in L2, weights
// stream once); larger bands keep the band's weights in L2 when the
// activations do not fit. Operand tiles arrive by TMA (swizzled,
// zero fill past the last token) in a STAGES-deep mbarrier ring that runs across
// tiles; eight math warps read fragments with ldmatrix (double-buffered over
// k32 steps) and the last warp to finish reading a stage issues its refill.
#include "prefill_common.cuh"

#include <cuda.h>

#include <atomic>

namespace {

using namespace mirage_v4_prefill;

// The block-scaled MMA exists only for the arch-specific target (sm_121a /
// sm_120a); this file is built with -gencode arch=compute_121a,code=sm_121a
// (CMake: a separate object library). Other targets trap.
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM121_ALL) && !defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define MIRAGE_V4_NO_BLOCK_SCALED_MMA 1
#endif
__device__ __forceinline__ void mma_block_scaled(float (&d)[4], const unsigned (&a)[4], unsigned b0,
                                                 unsigned b1, std::uint8_t sfa, std::uint8_t sfb) {
#ifdef MIRAGE_V4_NO_BLOCK_SCALED_MMA
  (void)d, (void)a, (void)b0, (void)b1, (void)sfa, (void)sfb;
  __trap();
#else
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
      "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "r"(static_cast<unsigned>(sfa)), "n"(0), "n"(0),
        "r"(static_cast<unsigned>(sfb)), "n"(0), "n"(0));
#endif
}
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], unsigned address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address) : "memory");
}
__device__ __forceinline__ void mbar_init(unsigned bar, unsigned count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(unsigned bar, unsigned bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(unsigned bar, unsigned parity) {
  asm volatile(
      "{\n"
      ".reg .pred done;\n"
      "WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
      "@!done bra WAIT;\n"
      "}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_3d(unsigned dst, const CUtensorMap* map, unsigned bar, int x, int y, int z) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
      :: "r"(dst), "l"(reinterpret_cast<std::uint64_t>(map)), "r"(bar), "r"(x), "r"(y), "r"(z) : "memory");
}
// Byte offset of 16-byte chunk ch of row r in a tile of BK-byte rows written by
// TMA with the BK-byte swizzle (conflict-free ldmatrix of 8 rows x 16 bytes).
template <int BK>
__device__ __forceinline__ unsigned swizzled(int r, int ch) {
  return static_cast<unsigned>(r * BK + ((ch ^ ((r * BK >> 7) & (BK / 16 - 1))) << 4));
}

constexpr int kScaleBlock = 128;  // K per UE8M0 byte; 4 bytes (512 K) per scale word
constexpr int kMathWarps = 8;
constexpr int kThreads = kMathWarps * 32;
constexpr int kSmemLimit = 101376;

struct WoArgs {
  const int* sfa;             // weight scale words: (g, w, r) at g * sfa_group + w * sfa_word + r
  const int* sfb;             // activation scale words: (g, w, t) at g * sfb_group + w * sfb_word + t
  __nv_bfloat16* c;           // out: (g, t, r) at g * c_group + t * c_token + r
  long long sfa_group, sfb_group, c_group;
  int sfa_word, sfb_word, c_token;
  int rows, tokens, k, groups;
  int row_tiles, tok_tiles, band;  // tile grid and the raster band (row tiles per band)
  int act_group_inner;             // activation map dims {k, group, token} (else {k, token, group})
};

// BM weight rows x BN tokens per CTA, WM x (8 / WM) math warps, BK-byte K stages.
template <int BM, int BN, int WM, int BK, int STAGES>
struct WoPlan {
  static constexpr int WN = kMathWarps / WM;
  static constexpr int warp_rows = BM / WM, warp_toks = BN / WN;
  static constexpr int m_tiles = warp_rows / 16, n_tiles = warp_toks / 8;
  static constexpr int a_bytes = BM * BK, b_bytes = BN * BK, stage_bytes = a_bytes + b_bytes;
  static constexpr int steps = BK / 32;
  static constexpr int smem = 1024 + STAGES * stage_bytes + 16 * STAGES;
  static_assert(m_tiles >= 1 && n_tiles >= 2 && n_tiles % 2 == 0);
  static_assert(BK == 64 || BK == 128);
  static_assert(a_bytes % 1024 == 0 && b_bytes % 1024 == 0 && smem <= kSmemLimit);
};

// Tile t -> (group, row tile, token tile): groups outermost, then bands of
// `band` row tiles; inside a band the row tiles are fastest, then token tiles.
__device__ __forceinline__ void wo_tile(const WoArgs& p, int t, int& g, int& rt, int& tt) {
  const int per_group = p.row_tiles * p.tok_tiles;
  g = t / per_group;
  t -= g * per_group;
  const int band_tiles = p.band * p.tok_tiles;
  const int b = t / band_tiles;
  t -= b * band_tiles;
  const int rows_in_band = min(p.band, p.row_tiles - b * p.band);
  tt = t / rows_in_band;
  rt = b * p.band + (t - tt * rows_in_band);
}

template <int BM, int BN, int WM, int BK, int STAGES>
__global__ void __launch_bounds__(kThreads, 1)
wo_gemm(const __grid_constant__ CUtensorMap map_a, const __grid_constant__ CUtensorMap map_b, const WoArgs p) {
  using P = WoPlan<BM, BN, WM, BK, STAGES>;
  extern __shared__ unsigned char smem_raw[];
  const unsigned base = (smem_u32(smem_raw) + 1023U) & ~1023U;
  const unsigned full0 = base + STAGES * P::stage_bytes;  // full[s]    = full0 + 8 s
  const unsigned count0 = full0 + 8 * STAGES;             // readers[s] = count0 + 4 s
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int tiles = p.row_tiles * p.tok_tiles * p.groups;
  const int kstages = p.k / BK;
  const int grid = static_cast<int>(gridDim.x), cta = static_cast<int>(blockIdx.x);
  const int my_tiles = (tiles - cta + grid - 1) / grid;
  const int loads = my_tiles * kstages;
  // Load cursor (tile of this CTA, K stage, group / row / token origin),
  // advanced one load at a time so the refill path needs no division.
  struct Cursor {
    int local, ks, g, row0, tok0;
  };
  auto locate = [&](Cursor& cur) {
    int rt, tt;
    wo_tile(p, cta + cur.local * grid, cur.g, rt, tt);
    cur.row0 = rt * BM;
    cur.tok0 = tt * BN;
  };
  auto advance = [&](Cursor& cur) {
    if (++cur.ks == kstages) {
      cur.ks = 0;
      if (++cur.local < my_tiles) locate(cur);
    }
  };
  auto issue = [&](const Cursor& cur, int slot) {
    const unsigned full = full0 + 8 * slot;
    const unsigned a_s = base + slot * P::stage_bytes;
    mbar_expect_tx(full, P::stage_bytes);
    tma_3d(a_s, &map_a, full, cur.ks * BK, cur.row0, cur.g);
    if (p.act_group_inner) tma_3d(a_s + P::a_bytes, &map_b, full, cur.ks * BK, cur.g, cur.tok0);
    else tma_3d(a_s + P::a_bytes, &map_b, full, cur.ks * BK, cur.tok0, cur.g);
  };
  // `ahead` = the load that refills the slot of the stage being consumed (load
  // consumed + STAGES); every warp advances it once per consumed stage.
  Cursor ahead{0, 0, 0, 0, 0};
  if (my_tiles > 0) locate(ahead);
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(full0 + 8 * s, 1);
      asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(count0 + 4 * s) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  for (int l = 0; l < STAGES && l < loads; ++l) {
    if (tid == 0) issue(ahead, l);
    advance(ahead);
  }
  __syncthreads();

  const int warp_m = warp % WM, warp_n = warp / WM;
  const int group_id = lane >> 2, thread_id = lane & 3;
  const int a_row = warp_m * P::warp_rows + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int a_hi = lane >> 4;
  const int b_row = warp_n * P::warp_toks + (lane & 7) + (lane >> 4) * 8;
  const int b_hi = (lane >> 3) & 1;
  const int kblocks = p.k / kScaleBlock, words = (kblocks + 3) / 4;
  int stage = 0, consumed = 0;
  unsigned phase = 0;
  for (int local = 0; local < my_tiles; ++local) {
    int g, rt, tt;
    wo_tile(p, cta + local * grid, g, rt, tt);
    const int row0 = rt * BM, tok0 = tt * BN;
    const int* sfa = p.sfa + g * p.sfa_group;
    const int* sfb = p.sfb + g * p.sfb_group;
    // Scale rows/tokens of this lane (the admitted kernel's register contents).
    int sfa_row[P::m_tiles], sfb_tok[P::n_tiles];
#pragma unroll
    for (int mt = 0; mt < P::m_tiles; ++mt)
      sfa_row[mt] = row0 + warp_m * P::warp_rows + mt * 16 + group_id + (thread_id & 1) * 8;
#pragma unroll
    for (int nt = 0; nt < P::n_tiles; ++nt) {
      const int t = tok0 + warp_n * P::warp_toks + nt * 8 + group_id;
      sfb_tok[nt] = t < p.tokens ? t : 0;
    }
    int next_a[P::m_tiles], next_b[P::n_tiles];
#pragma unroll
    for (int mt = 0; mt < P::m_tiles; ++mt) next_a[mt] = __ldg(sfa + sfa_row[mt]);
#pragma unroll
    for (int nt = 0; nt < P::n_tiles; ++nt) next_b[nt] = __ldg(sfb + sfb_tok[nt]);
    float acc[P::m_tiles][P::n_tiles][4];
#pragma unroll
    for (int mt = 0; mt < P::m_tiles; ++mt)
#pragma unroll
      for (int nt = 0; nt < P::n_tiles; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.0F;
    for (int w = 0; w < words; ++w) {
      int words_a[P::m_tiles], words_b[P::n_tiles];
#pragma unroll
      for (int mt = 0; mt < P::m_tiles; ++mt) words_a[mt] = next_a[mt];
#pragma unroll
      for (int nt = 0; nt < P::n_tiles; ++nt) words_b[nt] = next_b[nt];
      if (w + 1 < words) {  // prefetch the next 512-K scale words
#pragma unroll
        for (int mt = 0; mt < P::m_tiles; ++mt) next_a[mt] = __ldg(sfa + (w + 1) * p.sfa_word + sfa_row[mt]);
#pragma unroll
        for (int nt = 0; nt < P::n_tiles; ++nt) next_b[nt] = __ldg(sfb + (w + 1) * p.sfb_word + sfb_tok[nt]);
      }
#pragma unroll
      for (int byte = 0; byte < 4; ++byte) {
        if (w * 4 + byte >= kblocks) break;
        std::uint8_t sa[P::m_tiles], sb[P::n_tiles];
#pragma unroll
        for (int mt = 0; mt < P::m_tiles; ++mt) sa[mt] = static_cast<std::uint8_t>((words_a[mt] >> (byte * 8)) & 0xff);
#pragma unroll
        for (int nt = 0; nt < P::n_tiles; ++nt) sb[nt] = static_cast<std::uint8_t>((words_b[nt] >> (byte * 8)) & 0xff);
#pragma unroll
        for (int hs = 0; hs < kScaleBlock / BK; ++hs) {
          mbar_wait(full0 + 8 * stage, phase);
          const unsigned a_s = base + stage * P::stage_bytes;
          const unsigned b_s = a_s + P::a_bytes;
          unsigned af[2][P::m_tiles][4], bfr[2][P::n_tiles][2];
          auto load = [&](int s, int buf) {
#pragma unroll
            for (int mt = 0; mt < P::m_tiles; ++mt)
              ldsm_x4(af[buf][mt], a_s + swizzled<BK>(a_row + mt * 16, 2 * s + a_hi));
#pragma unroll
            for (int nt = 0; nt < P::n_tiles; nt += 2) {
              unsigned x[4];
              ldsm_x4(x, b_s + swizzled<BK>(b_row + nt * 8, 2 * s + b_hi));
              bfr[buf][nt][0] = x[0];
              bfr[buf][nt][1] = x[1];
              bfr[buf][nt + 1][0] = x[2];
              bfr[buf][nt + 1][1] = x[3];
            }
          };
          load(0, 0);
#pragma unroll
          for (int s = 0; s < P::steps; ++s) {
            if (s + 1 < P::steps) load(s + 1, (s + 1) & 1);
#pragma unroll
            for (int mt = 0; mt < P::m_tiles; ++mt)
#pragma unroll
              for (int nt = 0; nt < P::n_tiles; ++nt)
                mma_block_scaled(acc[mt][nt], af[s & 1][mt], bfr[s & 1][nt][0], bfr[s & 1][nt][1], sa[mt],
                                 sb[nt]);
          }
          // The last of the 8 warps to finish reading this slot refills it.
          __syncwarp();
          if (lane == 0) {
            unsigned before;
            asm volatile("atom.shared.add.u32 %0, [%1], 1;\n" : "=r"(before) : "r"(count0 + 4 * stage) : "memory");
            if (before == kMathWarps - 1) {
              asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(count0 + 4 * stage) : "memory");
              if (consumed + STAGES < loads) issue(ahead, stage);
            }
          }
          __syncwarp();
          advance(ahead);
          ++consumed;
          if (++stage == STAGES) {
            stage = 0;
            phase ^= 1U;
          }
        }
      }
    }
    // Epilogue: lanes g and g ^ 1 of a quad column exchange values so each
    // stores a bf16 pair of adjacent weight rows for one token.
    __nv_bfloat16* c = p.c + g * p.c_group;
    const bool odd = (group_id & 1) != 0;
#pragma unroll
    for (int mt = 0; mt < P::m_tiles; ++mt) {
      const int r = row0 + warp_m * P::warp_rows + mt * 16 + (group_id & ~1);
#pragma unroll
      for (int nt = 0; nt < P::n_tiles; ++nt) {
        const float* d = acc[mt][nt];
        const float lo_other = __shfl_xor_sync(0xffffffffU, odd ? d[0] : d[1], 4);
        const float hi_other = __shfl_xor_sync(0xffffffffU, odd ? d[2] : d[3], 4);
        const int t = tok0 + warp_n * P::warp_toks + nt * 8 + 2 * thread_id + (odd ? 1 : 0);
        if (t < p.tokens) {
          __nv_bfloat16* out = c + static_cast<std::size_t>(t) * p.c_token + r;
          const float first = odd ? lo_other : d[0], second = odd ? d[1] : lo_other;
          const float first8 = odd ? hi_other : d[2], second8 = odd ? d[3] : hi_other;
          *reinterpret_cast<__nv_bfloat162*>(out) =
              __halves2bfloat162(__float2bfloat16_rn(first), __float2bfloat16_rn(second));
          *reinterpret_cast<__nv_bfloat162*>(out + 8) =
              __halves2bfloat162(__float2bfloat16_rn(first8), __float2bfloat16_rn(second8));
        }
      }
    }
  }
}

// quant_m1.cu quantize<4096, true>: CTA (512-column chunk x, row y) of 128
// threads = four 128-column groups; lane owns columns group*128 + lane + 32 i.
// Scale = UE8M0 round-up of max(amax / 448, 1e-10); value = clamp(x * (1 /
// scale), +-448) -> E4M3 satfinite. Scale words [k/512][rows padded to 4],
// padding rows written 0.
__global__ void __launch_bounds__(128) quantize_rows(const __nv_bfloat16* __restrict__ input,
                                                     int input_stride, std::uint8_t* __restrict__ output,
                                                     int output_stride, std::uint32_t* __restrict__ scales,
                                                     int tokens) {
  const unsigned row = blockIdx.y;
  const unsigned sf_rows = (static_cast<unsigned>(tokens) + 3) / 4 * 4;
  if (row >= static_cast<unsigned>(tokens)) {
    if (threadIdx.x == 0) scales[blockIdx.x * sf_rows + row] = 0;
    return;
  }
  const unsigned lane = threadIdx.x % 32, group = threadIdx.x / 32;
  const unsigned column = blockIdx.x * 512 + group * 128 + lane;
  const __nv_bfloat16* in = input + static_cast<std::size_t>(row) * input_stride;
  float values[4];
  float maximum = 0.0F;
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    values[i] = __bfloat162float(in[column + i * 32]);
    maximum = fmaxf(maximum, fabsf(values[i]));
  }
#pragma unroll
  for (int distance = 16; distance > 0; distance /= 2)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, distance));
  const float raw_scale = fmaxf(div_rn(maximum, 448.0F), 1.0e-10F);
  const std::uint32_t bits = __float_as_uint(raw_scale);
  const unsigned exponent = ((bits >> 23U) & 255U) + ((bits & 0x7fffffU) != 0U);
  const unsigned encoded = exponent > 255U ? 255U : exponent;
  const float scale = __uint_as_float(encoded << 23U);
  const float reciprocal = div_rn(1.0F, scale);
  __shared__ unsigned bytes[4];
  if (lane == 0) bytes[group] = encoded;
  __syncthreads();
  if (threadIdx.x == 0)
    scales[blockIdx.x * sf_rows + row] = bytes[0] | (bytes[1] << 8U) | (bytes[2] << 16U) | (bytes[3] << 24U);
  std::uint8_t* out = output + static_cast<std::size_t>(row) * output_stride;
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    const float value = fminf(448.0F, fmaxf(-448.0F, mul_rn(values[i], reciprocal)));
    out[column + i * 32] = __nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3);
  }
}

int l2_bytes() {
  static std::atomic<int> cached{0};
  int value = cached.load(std::memory_order_acquire);
  if (value == 0) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&value, cudaDevAttrL2CacheSize, device) != cudaSuccess || value <= 0)
      value = 16 << 20;
    cached.store(value, std::memory_order_release);
  }
  return value;
}

int sm_count() {
  static std::atomic<int> cached{0};
  int value = cached.load(std::memory_order_acquire);
  if (value == 0) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || value <= 0)
      value = 48;
    cached.store(value, std::memory_order_release);
  }
  return value;
}

// 3-D uint8 map {k, d1, d2} (strides in bytes), box {box_k, box1, box2}.
bool encode_3d(CUtensorMap* map, const void* pointer, int k, int d1, int d2, long long stride1, long long stride2,
               int box_k, int box1, int box2) {
  const cuuint64_t dims[3] = {static_cast<cuuint64_t>(k), static_cast<cuuint64_t>(d1), static_cast<cuuint64_t>(d2)};
  const cuuint64_t strides[2] = {static_cast<cuuint64_t>(stride1), static_cast<cuuint64_t>(stride2)};
  const cuuint32_t box[3] = {static_cast<cuuint32_t>(box_k), static_cast<cuuint32_t>(box1),
                             static_cast<cuuint32_t>(box2)};
  const cuuint32_t elements[3] = {1, 1, 1};
  const CUtensorMapSwizzle swizzle = box_k == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
  return cuTensorMapEncodeTiled(map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(pointer), dims, strides,
                                box, elements, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                                CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <int BM, int BN, int WM, int BK, int STAGES>
cudaError_t configure() {
  static std::atomic<bool> configured{false};  // once per process, outside capture
  if (configured.load(std::memory_order_acquire)) return cudaSuccess;
  const cudaError_t status = cudaFuncSetAttribute(wo_gemm<BM, BN, WM, BK, STAGES>,
                                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                  WoPlan<BM, BN, WM, BK, STAGES>::smem);
  if (status == cudaSuccess) configured.store(true, std::memory_order_release);
  return status;
}

struct WoCall {
  const void* weights;
  long long a_group;
  const void* weight_scales;
  long long sfa_group;
  int sfa_word;
  const void* act;
  long long b_group;
  int b_token;
  const void* act_scales;
  long long sfb_group;
  int sfb_word;
  void* out;
  long long c_group;
  int c_token, groups, rows, tokens, k;
};

template <int BM, int BN, int WM, int BK, int STAGES>
cudaError_t launch(const WoCall& q, int ctas, int band, cudaStream_t stream) {
  using P = WoPlan<BM, BN, WM, BK, STAGES>;
  if (q.rows % BM) return cudaErrorInvalidValue;
  if (const cudaError_t status = configure<BM, BN, WM, BK, STAGES>(); status != cudaSuccess) return status;
  // Strides of a single-group problem are unused; give TMA a valid one.
  const long long a_group = q.groups > 1 ? q.a_group : static_cast<long long>(q.rows) * q.k;
  const long long b_group = q.groups > 1 ? q.b_group : static_cast<long long>(q.tokens) * q.b_token;
  // Dimensions in ascending stride order (WO-A's activations interleave the
  // groups inside a token row).
  const bool group_inner = b_group < q.b_token;
  CUtensorMap map_a, map_b;
  const bool ok =
      encode_3d(&map_a, q.weights, q.k, q.rows, q.groups, q.k, a_group, BK, BM, 1) &&
      (group_inner ? encode_3d(&map_b, q.act, q.k, q.groups, q.tokens, b_group, q.b_token, BK, 1, BN)
                   : encode_3d(&map_b, q.act, q.k, q.tokens, q.groups, q.b_token, b_group, BK, BN, 1));
  if (!ok) return cudaErrorInvalidValue;
  WoArgs p{};
  p.sfa = static_cast<const int*>(q.weight_scales);
  p.sfb = static_cast<const int*>(q.act_scales);
  p.c = static_cast<__nv_bfloat16*>(q.out);
  p.sfa_group = q.sfa_group;
  p.sfb_group = q.sfb_group;
  p.c_group = q.c_group;
  p.sfa_word = q.sfa_word;
  p.sfb_word = q.sfb_word;
  p.c_token = q.c_token;
  p.rows = q.rows;
  p.tokens = q.tokens;
  p.k = q.k;
  p.groups = q.groups;
  p.act_group_inner = group_inner ? 1 : 0;
  p.row_tiles = q.rows / BM;
  p.tok_tiles = (q.tokens + BN - 1) / BN;
  if (band <= 0) {
    // Tokens fastest while a group's activations fit in half the L2; otherwise
    // as many row tiles (BM x k weight bytes each) per band as fit there.
    const long long half = l2_bytes() / 2;
    band = static_cast<long long>(q.tokens) * q.k <= half ? 1
                                                         : static_cast<int>(half / (static_cast<long long>(BM) * q.k));
  }
  p.band = band < 1 ? 1 : band > p.row_tiles ? p.row_tiles : band;
  const long long tiles = static_cast<long long>(p.row_tiles) * p.tok_tiles * q.groups;
  const int grid = static_cast<int>(tiles < ctas ? tiles : ctas);
  wo_gemm<BM, BN, WM, BK, STAGES><<<grid, kThreads, P::smem, stream>>>(map_a, map_b, p);
  return cudaGetLastError();
}

}  // namespace

// Opts the WO GEMM into its shared-memory plans; call once per device context
// before capturing launches (a launch does it lazily otherwise).
extern "C" cudaError_t mirage_deepseek_v4_prefill_wo_prepare() {
  cudaError_t status = configure<128, 128, 2, 128, 3>();
  if (status == cudaSuccess) status = configure<256, 128, 4, 64, 4>();
  if (status == cudaSuccess) status = configure<128, 64, 4, 64, 8>();
  return status;
}

// Tile knobs behind mirage_deepseek_v4_prefill_wo_gemm (gate and benchmark):
// config 1 = 128 weight rows x 128 tokens (K stages of 128, 3 deep; 64 x 32
// warps), 2 = 256 x 128 (K stages of 64, 4 deep; 64 x 64 warps), 3 = 128 x 64
// (K stages of 64, 8 deep), 0 = by size; ctas = persistent CTAs (0 = SMs); band
// = row tiles per raster band (0 = by the L2 size).
extern "C" cudaError_t mirage_deepseek_v4_prefill_wo_gemm_tuned(
    const void* weights, long long a_group, const void* weight_scales, long long sfa_group, int sfa_word,
    const void* act, long long b_group, int b_token, const void* act_scales, long long sfb_group, int sfb_word,
    void* out, long long c_group, int c_token, int groups, int rows, int tokens, int k, int config, int ctas,
    int band, cudaStream_t stream) {
  if (groups <= 0 || rows <= 0 || rows % 128 || tokens <= 0 || k <= 0 || k % kScaleBlock || b_token % 16 ||
      (groups > 1 && (a_group % 16 || b_group % 16)) || c_token % 2 || c_group % 2 ||
      reinterpret_cast<std::uintptr_t>(weights) % 16 || reinterpret_cast<std::uintptr_t>(act) % 16 ||
      reinterpret_cast<std::uintptr_t>(out) % 4)
    return cudaErrorInvalidValue;
  const WoCall q{weights, a_group, weight_scales, sfa_group, sfa_word, act,     b_group,  b_token, act_scales,
                 sfb_group, sfb_word, out,          c_group,   c_token,  groups, rows,    tokens,   k};
  if (ctas <= 0) ctas = sm_count();
  if (config == 0) config = tokens <= 64 ? 3 : 1;
  switch (config) {
    case 1: return launch<128, 128, 2, 128, 3>(q, ctas, band, stream);
    case 2: return launch<256, 128, 4, 64, 4>(q, ctas, band, stream);
    case 3: return launch<128, 64, 4, 64, 8>(q, ctas, band, stream);
    default: return cudaErrorInvalidValue;
  }
}

// out(g, t, r) = bf16(block-scaled FP8 MMA chain over k) for `groups` batched
// problems of `rows` x `k` weights and `tokens` activations (layouts in the
// WoArgs comment; strides in elements of the pointer types). rows % 128 == 0,
// k % 128 == 0, 16-byte aligned rows, even output strides.
extern "C" cudaError_t mirage_deepseek_v4_prefill_wo_gemm(
    const void* weights, long long a_group, const void* weight_scales, long long sfa_group,
    int sfa_word, const void* act, long long b_group, int b_token, const void* act_scales,
    long long sfb_group, int sfb_word, void* out, long long c_group, int c_token, int groups,
    int rows, int tokens, int k, cudaStream_t stream) {
  return mirage_deepseek_v4_prefill_wo_gemm_tuned(weights, a_group, weight_scales, sfa_group, sfa_word, act, b_group,
                                                  b_token, act_scales, sfb_group, sfb_word, out, c_group, c_token,
                                                  groups, rows, tokens, k, 0, 0, 0, stream);
}

// WO-B input quantizer for `tokens` rows of 4096 BF16 (row stride): FP8 rows
// (output stride) + packed UE8M0 words [8][tokens padded to 4].
extern "C" cudaError_t mirage_deepseek_v4_prefill_wo_quant_rows(const void* input, int input_stride,
                                                                void* output, int output_stride,
                                                                void* scales, int tokens,
                                                                cudaStream_t stream) {
  if (tokens <= 0) return cudaErrorInvalidValue;
  const unsigned padded = (static_cast<unsigned>(tokens) + 3) / 4 * 4;
  quantize_rows<<<dim3(8, padded), 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(input), input_stride, static_cast<std::uint8_t*>(output),
      output_stride, static_cast<std::uint32_t*>(scales), tokens);
  return cudaGetLastError();
}
