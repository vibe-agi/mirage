// M-row twin of the admitted TileLang fp8_gemm_kernel (block 32x128x128, FP8
// E4M3 x E4M3 -> FP32 MMA, per-128 UE8M0 scales on both operands, BF16 out),
// for the prefill projections (WQ-A|WKV, WQ-B, Indexer WQ-B, WO-B, shared).
//
// Per output element (row r, column c) the arithmetic is the AOT kernel's:
//   acc = 0
//   for each 128-wide K block kb:
//     p = 0; p = mma.m16n8k32.e4m3(A[r, 32s..], B[c, 32s..], p) for s = 0..3
//     acc = fma(p, float(sa[r][kb]) * float(sb[c / 128][kb]), acc)
//   C[r][c] = bf16_rn(acc)
// An MMA output element depends only on its own A row, B column and C input
// (the per-row equality of this kernel, the AOT cubin at any grid.y and the
// M=1 twin is what the prefill gates check), so only the schedule differs.
//
// Schedule (M3c): persistent CTAs (one per SM) walk BM x 128 output tiles in
// bands of 128-column weight slabs (slabs fastest inside a band, then row
// tiles): band 1 = rows fastest (co-running CTAs share a weight slab, the
// activation stays in L2); when the activation exceeds half the L2, a band
// holds as many weight slabs as fit there and the activation streams once.
// BM x BK / 128 x BK operand tiles arrive by TMA (128B/64B swizzle, zero fill
// past row M) in a STAGES-deep mbarrier ring that runs across tile boundaries,
// so the next tile's loads overlap this tile's last K blocks and epilogue.
// Eight math warps (2 along M x 4 along N, (BM/2) x 32 each) read fragments
// with ldmatrix (double-buffered across k32 steps); the last warp to finish
// reading a stage (shared counter) issues its refill, so no warp waits for
// another and all 255 registers stay available (a ninth, producer warp would
// cap them at 168). The epilogue transposes bf16 pairs within lane quads for
// 16-byte stores when C rows are 16-byte aligned.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int kBn = 128;          // CTA columns: 4 warps x 32
constexpr int kScaleBlock = 128;  // K per UE8M0 scale (promotion interval)
constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kSmemLimit = 101376;

__device__ __forceinline__ unsigned smem_u32(const void* pointer) {
  return static_cast<unsigned>(__cvta_generic_to_shared(pointer));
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
__device__ __forceinline__ void tma_2d(unsigned dst, const CUtensorMap* map, unsigned bar, int x, int y) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(dst), "l"(reinterpret_cast<std::uint64_t>(map)), "r"(bar), "r"(x), "r"(y) : "memory");
}
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], unsigned address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address) : "memory");
}
// cute::SM89_16x8x32_F32E4M3E4M3F32_TN, the atom TileLang's mma_sync emits.
__device__ __forceinline__ void mma_e4m3(float (&d)[4], const unsigned (&a)[4], unsigned b0,
                                         unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float e8m0(std::uint8_t bits) {
  __nv_fp8_e8m0 value;
  value.__x = bits;
  return static_cast<float>(value);
}
__device__ __forceinline__ float fma_rn(float a, float b, float c) {
  float r;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}
__device__ __forceinline__ float mul_rn(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
// bf16_rn(low) | bf16_rn(high) << 16 (the columns c, c + 1 of one row).
__device__ __forceinline__ unsigned pack_bf16x2(float low, float high) {
  const __nv_bfloat162 pair = __halves2bfloat162(__float2bfloat16_rn(low), __float2bfloat16_rn(high));
  return *reinterpret_cast<const unsigned*>(&pair);
}

// BM rows x 128 columns per CTA, BK-byte K stages, STAGES-deep ring.
template <int BM, int BK, int STAGES>
struct Plan {
  static_assert(BM == 32 || BM == 64 || BM == 128);
  static_assert(BK == 64 || BK == 128);
  static constexpr int warp_rows = BM / 2;          // 2 warps along M
  static constexpr int m_tiles = warp_rows / 16;
  static constexpr int n_tiles = 4;                 // 4 warps along N, 32 columns each
  static constexpr int a_bytes = BM * BK;
  static constexpr int b_bytes = kBn * BK;
  static constexpr int stage_bytes = a_bytes + b_bytes;
  static constexpr int steps = BK / 32;             // k32 MMA steps per stage
  static constexpr int stages_per_block = kScaleBlock / BK;
  // 1 KiB alignment slack (128B swizzle atoms) + the stage ring + a barrier and
  // a reader counter per stage.
  static constexpr int smem = 1024 + STAGES * stage_bytes + 16 * STAGES;
  static_assert(smem <= kSmemLimit && m_tiles >= 1);
  static_assert(a_bytes % 1024 == 0 && b_bytes % 1024 == 0);
};

// Byte offset of 16-byte chunk ch of row r in a tile of BK-byte rows written by
// TMA with the BK-byte swizzle (XOR of address bits [4, 4+log2(BK/16)) with
// bits [7, ...)): conflict-free ldmatrix of 8 rows x 16 bytes.
template <int BK>
__device__ __forceinline__ unsigned swizzled(int r, int ch) {
  return static_cast<unsigned>(r * BK + ((ch ^ ((r * BK >> 7) & (BK / 16 - 1))) << 4));
}

// Tile t -> (row tile, column slab): bands of `band` slabs, slabs fastest
// inside a band, then row tiles.
__device__ __forceinline__ void fp8_tile(int t, int m_tiles, int n_tiles, int band, int& mt, int& nt) {
  const int band_tiles = band * m_tiles;
  const int b = t / band_tiles;
  t -= b * band_tiles;
  const int cols = min(band, n_tiles - b * band);
  mt = t / cols;
  nt = b * band + (t - mt * cols);
}

// grid: min(tiles, SMs) persistent CTAs walking tiles cta, cta + grid, ...
// A [M][lda] fp8 (map_a: {k, m}, box {BK, BM}), B [N][K] fp8 (map_b: {k, n},
// box {BK, 128}), C [M][ldc] bf16, sa [M][K/128] UE8M0 (row stride sa_stride),
// sb [N/128][K/128] UE8M0. wide: 16-byte output stores.
template <int BM, int BK, int STAGES>
__global__ void __launch_bounds__(kThreads, 1)
prefill_fp8_gemm(const __grid_constant__ CUtensorMap map_a, const __grid_constant__ CUtensorMap map_b,
                 __nv_bfloat16* __restrict__ c, const std::uint8_t* __restrict__ sa,
                 const std::uint8_t* __restrict__ sb, int m, int n, int k, int ldc, int sa_stride, int band,
                 int wide) {
  using P = Plan<BM, BK, STAGES>;
  extern __shared__ unsigned char smem_raw[];
  const unsigned base = (smem_u32(smem_raw) + 1023U) & ~1023U;
  const unsigned full0 = base + STAGES * P::stage_bytes;  // full[s]  = full0 + 8 s
  const unsigned count0 = full0 + 8 * STAGES;             // readers[s] = count0 + 4 s
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int m_tiles = (m + BM - 1) / BM, n_tiles = n / kBn;
  const int tiles = m_tiles * n_tiles;
  const int kstages = k / BK, kblocks = k / kScaleBlock;
  const int grid = static_cast<int>(gridDim.x), cta = static_cast<int>(blockIdx.x);
  const int my_tiles = (tiles - cta + grid - 1) / grid;
  // Loads of this CTA: its tiles x K stages, load l into ring slot l % STAGES.
  const int loads = my_tiles * kstages;
  // Load cursor (tile of this CTA, K stage, tile origin), advanced one load at a
  // time so the refill path needs no division.
  struct Cursor {
    int local, ks, row0, col0;
  };
  auto locate = [&](Cursor& cur) {
    int mt, nt;
    fp8_tile(cta + cur.local * grid, m_tiles, n_tiles, band, mt, nt);
    cur.row0 = mt * BM;
    cur.col0 = nt * kBn;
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
    tma_2d(a_s, &map_a, full, cur.ks * BK, cur.row0);
    tma_2d(a_s + P::a_bytes, &map_b, full, cur.ks * BK, cur.col0);
  };
  // `ahead` = the load that refills the slot of the stage being consumed (load
  // consumed + STAGES); every warp advances it once per consumed stage.
  Cursor ahead{0, 0, 0, 0};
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

  const int warp_m = warp & 1, warp_n = warp >> 1;
  const int g = lane >> 2, t4 = lane & 3;
  // ldmatrix row/chunk of this lane: A matrices = rows 0-7 / 8-15 x k bytes
  // 0-15 / 16-31 of an m16 tile; B = columns 0-7 (k 0-15, 16-31), 8-15 (...).
  const int a_row = warp_m * P::warp_rows + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int a_hi = lane >> 4;
  const int b_row = warp_n * 32 + (lane & 7) + (lane >> 4) * 8;
  const int b_hi = (lane >> 3) & 1;
  int stage = 0, consumed = 0;
  unsigned phase = 0;
  for (int local = 0; local < my_tiles; ++local) {
    int mt, nt;
    fp8_tile(cta + local * grid, m_tiles, n_tiles, band, mt, nt);
    const int row0 = mt * BM, col0 = nt * kBn;
    const std::uint8_t* col_scales = sb + static_cast<std::size_t>(nt) * kblocks;
    // This thread's accumulator rows (g and g + 8 of every m16 tile); rows past M
    // read row 0's scales and are never stored.
    int scale_off[P::m_tiles][2];
#pragma unroll
    for (int i = 0; i < P::m_tiles; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = row0 + warp_m * P::warp_rows + i * 16 + g + 8 * h;
        scale_off[i][h] = (r < m ? r : 0) * sa_stride;
      }
    std::uint8_t sa_next[P::m_tiles][2], sb_next;
#pragma unroll
    for (int i = 0; i < P::m_tiles; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) sa_next[i][h] = __ldg(sa + scale_off[i][h]);
    sb_next = __ldg(col_scales);

    float acc[P::m_tiles][P::n_tiles][4];
#pragma unroll
    for (int i = 0; i < P::m_tiles; ++i)
#pragma unroll
      for (int j = 0; j < P::n_tiles; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0F;

    for (int kb = 0; kb < kblocks; ++kb) {
      std::uint8_t sa_cur[P::m_tiles][2];
#pragma unroll
      for (int i = 0; i < P::m_tiles; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) sa_cur[i][h] = sa_next[i][h];
      const std::uint8_t sb_cur = sb_next;
      if (kb + 1 < kblocks) {  // prefetch the next block's scales
#pragma unroll
        for (int i = 0; i < P::m_tiles; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) sa_next[i][h] = __ldg(sa + scale_off[i][h] + kb + 1);
        sb_next = __ldg(col_scales + kb + 1);
      }
      float part[P::m_tiles][P::n_tiles][4];
#pragma unroll
      for (int i = 0; i < P::m_tiles; ++i)
#pragma unroll
        for (int j = 0; j < P::n_tiles; ++j)
#pragma unroll
          for (int e = 0; e < 4; ++e) part[i][j][e] = 0.0F;
#pragma unroll
      for (int hs = 0; hs < P::stages_per_block; ++hs) {
        mbar_wait(full0 + 8 * stage, phase);
        const unsigned a_s = base + stage * P::stage_bytes;
        const unsigned b_s = a_s + P::a_bytes;
        unsigned af[2][P::m_tiles][4], bfr[2][P::n_tiles][2];
        auto load = [&](int s, int buf) {
#pragma unroll
          for (int i = 0; i < P::m_tiles; ++i)
            ldsm_x4(af[buf][i], a_s + swizzled<BK>(a_row + i * 16, 2 * s + a_hi));
#pragma unroll
          for (int j = 0; j < P::n_tiles; j += 2) {
            unsigned x[4];
            ldsm_x4(x, b_s + swizzled<BK>(b_row + j * 8, 2 * s + b_hi));
            bfr[buf][j][0] = x[0];
            bfr[buf][j][1] = x[1];
            bfr[buf][j + 1][0] = x[2];
            bfr[buf][j + 1][1] = x[3];
          }
        };
        load(0, 0);
#pragma unroll
        for (int s = 0; s < P::steps; ++s) {
          if (s + 1 < P::steps) load(s + 1, (s + 1) & 1);
#pragma unroll
          for (int i = 0; i < P::m_tiles; ++i)
#pragma unroll
            for (int j = 0; j < P::n_tiles; ++j)
              mma_e4m3(part[i][j], af[s & 1][i], bfr[s & 1][j][0], bfr[s & 1][j][1]);
        }
        // This warp is done reading the slot: count it (lane 0) while the
        // promotion runs; the last of the 8 warps refills the slot.
        __syncwarp();
        unsigned before = 0;
        if (lane == 0)
          asm volatile("atom.shared.add.u32 %0, [%1], 1;\n" : "=r"(before) : "r"(count0 + 4 * stage) : "memory");
        if (hs + 1 == P::stages_per_block) {
          const float sb_value = e8m0(sb_cur);
#pragma unroll
          for (int i = 0; i < P::m_tiles; ++i) {
            const float s_lo = mul_rn(e8m0(sa_cur[i][0]), sb_value);
            const float s_hi = mul_rn(e8m0(sa_cur[i][1]), sb_value);
#pragma unroll
            for (int j = 0; j < P::n_tiles; ++j) {
              acc[i][j][0] = fma_rn(part[i][j][0], s_lo, acc[i][j][0]);
              acc[i][j][1] = fma_rn(part[i][j][1], s_lo, acc[i][j][1]);
              acc[i][j][2] = fma_rn(part[i][j][2], s_hi, acc[i][j][2]);
              acc[i][j][3] = fma_rn(part[i][j][3], s_hi, acc[i][j][3]);
            }
          }
        }
        if (lane == 0 && before == kWarps - 1) {
          asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(count0 + 4 * stage) : "memory");
          if (consumed + STAGES < loads) issue(ahead, stage);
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

    if (wide) {
      // 16-byte stores: a 4 x 4 transpose of the bf16 pairs across each lane
      // quad (two xor-shuffle rounds) gives lane t4 the 8 columns of n-tile t4.
#pragma unroll
      for (int i = 0; i < P::m_tiles; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          unsigned x[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) x[j] = pack_bf16x2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const bool upper = (t4 & 2) != 0;
            const unsigned recv = __shfl_xor_sync(0xffffffffU, upper ? x[q] : x[q + 2], 2);
            if (upper) x[q] = recv;
            else x[q + 2] = recv;
          }
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const bool odd = (t4 & 1) != 0;
            const unsigned recv = __shfl_xor_sync(0xffffffffU, odd ? x[2 * q] : x[2 * q + 1], 1);
            if (odd) x[2 * q] = recv;
            else x[2 * q + 1] = recv;
          }
          const int r = row0 + warp_m * P::warp_rows + i * 16 + g + 8 * h;
          if (r < m)
            *reinterpret_cast<uint4*>(c + static_cast<std::size_t>(r) * ldc + col0 + warp_n * 32 + t4 * 8) =
                make_uint4(x[0], x[1], x[2], x[3]);
        }
      continue;
    }
#pragma unroll
    for (int i = 0; i < P::m_tiles; ++i) {
      const int r = row0 + warp_m * P::warp_rows + i * 16 + g;
#pragma unroll
      for (int j = 0; j < P::n_tiles; ++j) {
        const int col = col0 + warp_n * 32 + j * 8 + 2 * t4;
        if (r < m)
          *reinterpret_cast<unsigned*>(c + static_cast<std::size_t>(r) * ldc + col) =
              pack_bf16x2(acc[i][j][0], acc[i][j][1]);
        if (r + 8 < m)
          *reinterpret_cast<unsigned*>(c + static_cast<std::size_t>(r + 8) * ldc + col) =
              pack_bf16x2(acc[i][j][2], acc[i][j][3]);
      }
    }
  }
}

int device_attribute(cudaDeviceAttr attribute, std::atomic<int>& cached, int fallback) {
  int value = cached.load(std::memory_order_acquire);
  if (value == 0) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetAttribute(&value, attribute, device) != cudaSuccess ||
        value <= 0)
      value = fallback;
    cached.store(value, std::memory_order_release);
  }
  return value;
}
int sm_count() {
  static std::atomic<int> cached{0};
  return device_attribute(cudaDevAttrMultiProcessorCount, cached, 48);
}
int l2_bytes() {
  static std::atomic<int> cached{0};
  return device_attribute(cudaDevAttrL2CacheSize, cached, 16 << 20);
}

// 2-D uint8 tensor map {inner, outer} (row stride in bytes), box {box_inner,
// box_outer}, swizzle = the box row size (64 or 128 bytes), zero fill.
bool encode_2d(CUtensorMap* map, const void* pointer, int inner, int outer, long long stride, int box_inner,
               int box_outer) {
  const cuuint64_t dims[2] = {static_cast<cuuint64_t>(inner), static_cast<cuuint64_t>(outer)};
  const cuuint64_t strides[1] = {static_cast<cuuint64_t>(stride)};
  const cuuint32_t box[2] = {static_cast<cuuint32_t>(box_inner), static_cast<cuuint32_t>(box_outer)};
  const cuuint32_t elements[2] = {1, 1};
  const CUtensorMapSwizzle swizzle = box_inner == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
  return cuTensorMapEncodeTiled(map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(pointer), dims, strides,
                                box, elements, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                                CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <int BM, int BK, int STAGES>
cudaError_t configure() {
  static std::atomic<bool> configured{false};  // once per process, outside capture
  if (configured.load(std::memory_order_acquire)) return cudaSuccess;
  const cudaError_t status = cudaFuncSetAttribute(prefill_fp8_gemm<BM, BK, STAGES>,
                                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                  Plan<BM, BK, STAGES>::smem);
  if (status == cudaSuccess) configured.store(true, std::memory_order_release);
  return status;
}

template <int BM, int BK, int STAGES>
cudaError_t launch(const void* a, const void* b, void* c, const void* sa, const void* sb, int m, int n, int k,
                   int lda, int ldc, int sa_stride, int ctas, int band, int wide, cudaStream_t stream) {
  using P = Plan<BM, BK, STAGES>;
  if (const cudaError_t status = configure<BM, BK, STAGES>(); status != cudaSuccess) return status;
  CUtensorMap map_a, map_b;
  if (!encode_2d(&map_a, a, k, m, lda, BK, BM) || !encode_2d(&map_b, b, k, n, k, BK, kBn))
    return cudaErrorInvalidValue;
  const int n_tiles = n / kBn;
  if (band <= 0) {
    // Rows fastest while the activation fits in half the L2; otherwise as many
    // weight slabs (128 x k bytes) per band as fit there.
    const long long half = l2_bytes() / 2;
    band = static_cast<long long>(m) * k <= half ? 1 : static_cast<int>(half / (static_cast<long long>(kBn) * k));
  }
  band = band < 1 ? 1 : band > n_tiles ? n_tiles : band;
  const long long tiles = static_cast<long long>((m + BM - 1) / BM) * n_tiles;
  const int grid = static_cast<int>(tiles < ctas ? tiles : ctas);
  prefill_fp8_gemm<BM, BK, STAGES><<<grid, kThreads, P::smem, stream>>>(
      map_a, map_b, static_cast<__nv_bfloat16*>(c), static_cast<const std::uint8_t*>(sa),
      static_cast<const std::uint8_t*>(sb), m, n, k, ldc, sa_stride, band, wide);
  return cudaGetLastError();
}

}  // namespace

// Opts the kernels into their shared-memory plans; call once outside graph capture.
extern "C" cudaError_t mirage_deepseek_v4_prefill_fp8_gemm_prepare() {
  cudaError_t status = configure<128, 128, 3>();
  if (status == cudaSuccess) status = configure<64, 64, 8>();
  if (status == cudaSuccess) status = configure<32, 64, 8>();
  return status;
}

// Tile knobs behind mirage_deepseek_v4_prefill_fp8_gemm (gate and benchmark):
// block_m 128 (K stages of 128, 3 deep), 64 or 32 (K stages of 64, 8 deep), 0 =
// by size; ctas = persistent CTAs (0 = SMs); band = weight slabs per raster band
// (0 = by the L2 size); store 0 = 16-byte stores when C rows are 16-byte
// aligned, 1 = 4-byte stores, 2 = 16-byte stores (C must be aligned).
extern "C" cudaError_t mirage_deepseek_v4_prefill_fp8_gemm_tuned(
    const void* a, const void* b, void* c, const void* scales_a, const void* scales_b, int m, int n, int k,
    int lda, int ldc, int sa_stride, int block_m, int ctas, int band, int store, cudaStream_t stream) {
  if (m <= 0 || n <= 0 || n % kBn || k <= 0 || k % kScaleBlock || lda % 16 || ldc % 2 ||
      sa_stride < k / kScaleBlock || reinterpret_cast<std::uintptr_t>(a) % 16 ||
      reinterpret_cast<std::uintptr_t>(b) % 16 || reinterpret_cast<std::uintptr_t>(c) % 4)
    return cudaErrorInvalidValue;
  if (ctas <= 0) ctas = sm_count();
  const bool aligned = ldc % 8 == 0 && reinterpret_cast<std::uintptr_t>(c) % 16 == 0;
  if (store == 2 && !aligned) return cudaErrorInvalidValue;
  const int wide = store == 2 || (store == 0 && aligned) ? 1 : 0;
  if (block_m == 0) {
    // The smallest tile that holds all rows of a short chunk; otherwise the
    // largest whose tile count still fills the SMs.
    const long long slabs = n / kBn;
    block_m = m <= 32                                  ? 32
              : m <= 64                                ? 64
              : slabs * ((m + 127) / 128) >= ctas      ? 128
              : slabs * ((m + 63) / 64) >= ctas        ? 64
                                                       : 32;
  }
  switch (block_m) {
    case 128: return launch<128, 128, 3>(a, b, c, scales_a, scales_b, m, n, k, lda, ldc, sa_stride, ctas, band, wide,
                                         stream);
    case 64: return launch<64, 64, 8>(a, b, c, scales_a, scales_b, m, n, k, lda, ldc, sa_stride, ctas, band, wide,
                                      stream);
    case 32: return launch<32, 64, 8>(a, b, c, scales_a, scales_b, m, n, k, lda, ldc, sa_stride, ctas, band, wide,
                                      stream);
    default: return cudaErrorInvalidValue;
  }
}

// C[m][ldc] (first n columns) = A[m][lda] * B[n][k]^T with per-128 UE8M0 block
// scales, exactly as the admitted fp8_gemm_kernel computes each row. n % 128 == 0,
// k % 128 == 0, 16-byte aligned A/B rows, 4-byte aligned C. block_m selects the
// CTA height (32, 64 or 128; 0 = by size).
extern "C" cudaError_t mirage_deepseek_v4_prefill_fp8_gemm(
    const void* a, const void* b, void* c, const void* scales_a, const void* scales_b,
    int m, int n, int k, int lda, int ldc, int sa_stride, int block_m, cudaStream_t stream) {
  return mirage_deepseek_v4_prefill_fp8_gemm_tuned(a, b, c, scales_a, scales_b, m, n, k, lda, ldc, sa_stride,
                                                   block_m, 0, 0, 0, stream);
}
