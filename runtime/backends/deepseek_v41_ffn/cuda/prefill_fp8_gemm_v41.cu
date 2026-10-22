// M-row twin of the admitted V4.1 TileLang fp8_gemm_kernel__kernel cubins
// (q_a, q_b, kv, wo_b, index_q; block 32 x 128 x 32, FP8 E4M3 x E4M3 -> FP32
// MMA, UE8M0 scales per 1 x 32 activation block and 32 x 32 weight block,
// BF16 out). Per output element (row r, column n) the cubin computes
// (native-layer0-full/oracle/generated/q_a.cu, and cuda/fp8_gemv_m1.cu's SASS
// reading):
//   acc = +0
//   for every 32-wide K block kb, ascending:
//     c   = mma.m16n8k32.row.col.f32.e4m3.e4m3.f32(A[r, kb], B[n, kb], +0)
//     t   = c * float(sa[r][kb])            (FMUL, rn)
//     acc = fma(t, float(sb[n / 32][kb]), acc)  (FFMA, rn)
//   C[r][n] = bf16_rn(acc)
// with float(ue8m0 e) = e << 23, 0x00 -> 2^-127, 0xff -> NaN (0x7fff0000).
// An MMA output element depends only on its A row, B column and the (zero)
// accumulator, so only the schedule differs: 128 x 128 CTA tiles, 8 warps of
// 64 x 32, a 6-stage cp.async ring of one K block each (rows padded to 48 B
// so ldmatrix is conflict-free), activation scales transposed to
// [K / 32][rows] first so a stage's 128 row scales are one contiguous copy.
// The output column range may be split into chunks (the chunk-major query
// layout of the sparse attention: column n goes to chunk n / split).
//
// Small M (rows <= 16, speculative verify and short turns): the per-element
// chain is split at its two operations. Each K block's c * sa (MMA + FMUL) only
// depends on that block, so 8 warps compute 8 consecutive K blocks of a 16 x 32
// tile at once into shared memory, and then each element's FFMA chain folds them
// in ascending K order from +0 (the same FMUL / FFMA, operands and order). The
// CTA tile is 32 columns wide, so N / 32 CTAs stream B with 8 K blocks per round
// in flight.
#include "prefill_common_v41.cuh"
#include "prefill_internal_v41.hpp"

#include <mutex>

namespace mirage_v41_prefill {
namespace {

constexpr int kBm = 128, kBn = 128, kStages = 6, kThreads = 256;
constexpr int kRow = 48;  // shared bytes per 32-byte K row
constexpr int kA = kBm * kRow, kB = kBn * kRow, kSa = kBm;
constexpr int kStage = kA + kB + kSa;
constexpr int kSmem = kStages * kStage;

__device__ __forceinline__ float ue8m0(unsigned bits) {
  return __uint_as_float(bits == 0U ? 0x00400000U : bits == 0xffU ? 0x7fff0000U : bits << 23);
}
__device__ __forceinline__ void cp16(void* shared, const void* global, bool full) {
  const auto address = static_cast<unsigned>(__cvta_generic_to_shared(shared));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(address), "l"(global), "r"(full ? 16 : 0)
               : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wait_groups() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], const void* shared) {
  const auto address = static_cast<unsigned>(__cvta_generic_to_shared(shared));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(address)
               : "memory");
}
// The cubin's tl::mma_sync<e4m3, e4m3, f32, 16, 8, 32> on a cleared accumulator.
__device__ __forceinline__ void mma_zero(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
  const float z = 0.0F;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z));
}

__global__ void transpose_scales(const unsigned char* __restrict__ s, int blocks, int rows, int ld,
                                 unsigned char* __restrict__ t) {
  const int kb = static_cast<int>(blockIdx.y);
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row < ld) t[static_cast<std::size_t>(kb) * ld + row] = row < rows ? s[static_cast<std::size_t>(row) * blocks + kb] : 0;
}

__global__ void __launch_bounds__(kThreads, 1)
    fp8_gemm_tile(const unsigned char* __restrict__ a, const unsigned char* __restrict__ sa_t, int ld_sa,
                  const unsigned char* __restrict__ b, const unsigned char* __restrict__ sb,
                  __nv_bfloat16* __restrict__ c, long long ldc, int split, long long split_stride, int rows, int n,
                  int k) {
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 2, wn = warp & 3;
  const int n0 = static_cast<int>(blockIdx.x) * kBn, m0 = static_cast<int>(blockIdx.y) * kBm;
  const int blocks = k / 32;
  auto stage_base = [&](int s) { return smem + s * kStage; };
  auto load = [&](int s, int kb) {
    unsigned char* base = stage_base(s);
    const int row = tid >> 1, half = tid & 1;
    const bool live = m0 + row < rows;
    cp16(base + row * kRow + half * 16,
         a + static_cast<std::size_t>(live ? m0 + row : 0) * k + kb * 32 + half * 16, live);
    cp16(base + kA + row * kRow + half * 16, b + static_cast<std::size_t>(n0 + row) * k + kb * 32 + half * 16,
         true);
    if (tid < 8) cp16(base + kA + kB + tid * 16, sa_t + static_cast<std::size_t>(kb) * ld_sa + m0 + tid * 16, true);
  };
#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < blocks) load(s, s);
    commit();
  }
  float acc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0F;
  const unsigned char* sb_row = sb + static_cast<std::size_t>((n0 + wn * 32) / 32) * blocks;
  for (int kb = 0; kb < blocks; ++kb) {
    wait_groups<kStages - 2>();
    __syncthreads();
    const int next = kb + kStages - 1;
    if (next < blocks) load(next % kStages, next);
    commit();
    const unsigned char* base = stage_base(kb % kStages);
    const float scale_b = ue8m0(__ldg(sb_row + kb));
    unsigned bf[4][2];
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
      unsigned r[4];
      const int col = wn * 32 + pair * 16 + (lane & 7) + ((lane >> 4) << 3);
      ldsm_x4(r, base + kA + col * kRow + ((lane >> 3) & 1) * 16);
      bf[pair * 2][0] = r[0];
      bf[pair * 2][1] = r[1];
      bf[pair * 2 + 1][0] = r[2];
      bf[pair * 2 + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      unsigned af[4];
      const int row = wm * 64 + mt * 16 + (lane & 15);
      ldsm_x4(af, base + row * kRow + (lane >> 4) * 16);
      const int r0 = wm * 64 + mt * 16 + (lane >> 2);
      const float scale_lo = ue8m0(base[kA + kB + r0]);
      const float scale_hi = ue8m0(base[kA + kB + r0 + 8]);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        float d[4];
        mma_zero(d, af, bf[nt][0], bf[nt][1]);
        acc[mt][nt][0] = fma_rn(mul_rn(d[0], scale_lo), scale_b, acc[mt][nt][0]);
        acc[mt][nt][1] = fma_rn(mul_rn(d[1], scale_lo), scale_b, acc[mt][nt][1]);
        acc[mt][nt][2] = fma_rn(mul_rn(d[2], scale_hi), scale_b, acc[mt][nt][2]);
        acc[mt][nt][3] = fma_rn(mul_rn(d[3], scale_hi), scale_b, acc[mt][nt][3]);
      }
    }
  }
  wait_groups<0>();
#pragma unroll
  for (int mt = 0; mt < 4; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int row = m0 + wm * 64 + mt * 16 + (lane >> 2) + half * 8;
        if (row >= rows) continue;
        const int col = n0 + wn * 32 + nt * 8 + (lane & 3) * 2;
        const std::size_t o =
            static_cast<std::size_t>(col / split) * split_stride + static_cast<std::size_t>(row) * ldc + col % split;
        *reinterpret_cast<unsigned*>(c + o) = pack_bf16(acc[mt][nt][half * 2], acc[mt][nt][half * 2 + 1]);
      }
}

// ---- small M -----------------------------------------------------------------
constexpr int kSmallRows = 16, kSmallN = 32, kSmallKb = 8, kSmallStages = 3, kSmallThreads = 256;
constexpr int kSmallA = kSmallKb * kSmallRows * kRow, kSmallB = kSmallKb * kSmallN * kRow;
constexpr int kSmallStage = kSmallA + kSmallB;
constexpr int kSmallT = kSmallKb * kSmallRows * kSmallN * 4;  // fp32 c * sa per (block, row, column)
constexpr int kSmallSmem = kSmallStages * kSmallStage + kSmallT;

__global__ void __launch_bounds__(kSmallThreads, 1)
    fp8_gemm_small(const unsigned char* __restrict__ a, const unsigned char* __restrict__ sa,
                   const unsigned char* __restrict__ b, const unsigned char* __restrict__ sb,
                   __nv_bfloat16* __restrict__ c, long long ldc, int split, long long split_stride, int rows,
                   int k) {
  extern __shared__ __align__(128) unsigned char smem[];
  float* const tbuf = reinterpret_cast<float*>(smem + kSmallStages * kSmallStage);  // [kb][16][32]
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int n0 = static_cast<int>(blockIdx.x) * kSmallN;
  const int blocks = k / 32;
  const int rounds = (blocks + kSmallKb - 1) / kSmallKb;
  // Round r -> stage r % kSmallStages: A [kb][16 rows][48 B], B [kb][32 rows][48 B].
  auto load = [&](int r) {
    unsigned char* base = smem + (r % kSmallStages) * kSmallStage;
    for (int i = tid; i < kSmallKb * (kSmallRows + kSmallN) * 2; i += kSmallThreads) {
      const int half = i & 1, item = i >> 1;
      const int kb_local = item / (kSmallRows + kSmallN), row = item % (kSmallRows + kSmallN);
      const int kb = r * kSmallKb + kb_local;
      if (row < kSmallRows) {
        const bool live = kb < blocks && row < rows;
        cp16(base + (kb_local * kSmallRows + row) * kRow + half * 16,
             a + static_cast<std::size_t>(live ? row : 0) * k + (live ? kb : 0) * 32 + half * 16, live);
      } else {
        const int col = row - kSmallRows;
        const bool live = kb < blocks;
        cp16(base + kSmallA + (kb_local * kSmallN + col) * kRow + half * 16,
             b + static_cast<std::size_t>(n0 + col) * k + (live ? kb : 0) * 32 + half * 16, live);
      }
    }
  };
#pragma unroll
  for (int st = 0; st < kSmallStages - 1; ++st) {
    if (st < rounds) load(st);
    commit();
  }
  // Fold state: elements e = tid and tid + 256 of the 16 x 32 tile.
  float acc[2] = {0.0F, 0.0F};
  const unsigned char* sb_row = sb + static_cast<std::size_t>(n0 / 32) * blocks;
  for (int r = 0; r < rounds; ++r) {
    wait_groups<kSmallStages - 2>();
    __syncthreads();  // round r landed; the previous round's fold is done (tbuf free)
    if (r + kSmallStages - 1 < rounds) load(r + kSmallStages - 1);
    commit();
    const unsigned char* base = smem + (r % kSmallStages) * kSmallStage;
    const int kb = r * kSmallKb + warp;  // this warp's K block
    if (kb < blocks) {
      const unsigned char* sa_base = base + warp * kSmallRows * kRow;
      const unsigned char* sb_base = base + kSmallA + warp * kSmallN * kRow;
      unsigned bf[4][2];
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        unsigned q[4];
        const int col = pair * 16 + (lane & 7) + ((lane >> 4) << 3);
        ldsm_x4(q, sb_base + col * kRow + ((lane >> 3) & 1) * 16);
        bf[pair * 2][0] = q[0];
        bf[pair * 2][1] = q[1];
        bf[pair * 2 + 1][0] = q[2];
        bf[pair * 2 + 1][1] = q[3];
      }
      unsigned af[4];
      ldsm_x4(af, sa_base + (lane & 15) * kRow + (lane >> 4) * 16);
      const int r0 = lane >> 2;
      const float scale_lo = ue8m0(r0 < rows ? __ldg(sa + static_cast<std::size_t>(r0) * blocks + kb) : 0U);
      const float scale_hi = ue8m0(r0 + 8 < rows ? __ldg(sa + static_cast<std::size_t>(r0 + 8) * blocks + kb) : 0U);
      float* t = tbuf + warp * kSmallRows * kSmallN;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        float d[4];
        mma_zero(d, af, bf[nt][0], bf[nt][1]);
        const int col = nt * 8 + (lane & 3) * 2;
        t[r0 * kSmallN + col] = mul_rn(d[0], scale_lo);
        t[r0 * kSmallN + col + 1] = mul_rn(d[1], scale_lo);
        t[(r0 + 8) * kSmallN + col] = mul_rn(d[2], scale_hi);
        t[(r0 + 8) * kSmallN + col + 1] = mul_rn(d[3], scale_hi);
      }
    }
    __syncthreads();
    const int count = blocks - r * kSmallKb < kSmallKb ? blocks - r * kSmallKb : kSmallKb;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int e = tid + h * kSmallThreads;
      for (int j = 0; j < count; ++j)
        acc[h] = fma_rn(tbuf[j * kSmallRows * kSmallN + e], ue8m0(__ldg(sb_row + r * kSmallKb + j)), acc[h]);
    }
  }
  wait_groups<0>();
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int e = tid + h * kSmallThreads, row = e / kSmallN, col = n0 + e % kSmallN;
    if (row >= rows) continue;
    const std::size_t o =
        static_cast<std::size_t>(col / split) * split_stride + static_cast<std::size_t>(row) * ldc + col % split;
    c[o] = __float2bfloat16_rn(acc[h]);
  }
}

}  // namespace

std::size_t fp8_gemm_scratch_bytes(int rows, int k) {
  return static_cast<std::size_t>(k / 32) * ((rows + kBm - 1) / kBm * kBm);
}

cudaError_t fp8_gemm_rows(const void* a, const void* a_scale, const void* b, const void* b_scale, void* c,
                          long long ldc, int split, long long split_stride, int rows, int n, int k, void* scratch,
                          cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  if (n % kBn != 0 || k % 32 != 0 || split <= 0 || split % 8 != 0 || ldc % 2 != 0) return cudaErrorInvalidValue;
  // Verify spans: the decode twin's schedule over the rows (B read once).
  if (const cudaError_t status = fp8_gemv_rows(a, a_scale, b, b_scale, c, ldc, split, split_stride, rows, n, k, stream);
      status != cudaErrorInvalidValue)
    return status;
  if (rows <= kSmallRows) {
    static std::once_flag small_once;
    static cudaError_t small_configured = cudaSuccess;
    std::call_once(small_once, [] {
      small_configured =
          cudaFuncSetAttribute(fp8_gemm_small, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmallSmem);
    });
    if (small_configured != cudaSuccess) return small_configured;
    fp8_gemm_small<<<static_cast<unsigned>(n / kSmallN), kSmallThreads, kSmallSmem, stream>>>(
        static_cast<const unsigned char*>(a), static_cast<const unsigned char*>(a_scale),
        static_cast<const unsigned char*>(b), static_cast<const unsigned char*>(b_scale),
        static_cast<__nv_bfloat16*>(c), ldc, split, split_stride, rows, k);
    return cudaGetLastError();
  }
  static std::once_flag once;
  static cudaError_t configured = cudaSuccess;
  std::call_once(once, [] {
    configured = cudaFuncSetAttribute(fp8_gemm_tile, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
  });
  if (configured != cudaSuccess) return configured;
  const int blocks = k / 32;
  const int ld_sa = (rows + kBm - 1) / kBm * kBm;
  auto* sa_t = static_cast<unsigned char*>(scratch);
  transpose_scales<<<dim3(static_cast<unsigned>((ld_sa + 255) / 256), static_cast<unsigned>(blocks)), 256, 0, stream>>>(
      static_cast<const unsigned char*>(a_scale), blocks, rows, ld_sa, sa_t);
  fp8_gemm_tile<<<dim3(static_cast<unsigned>(n / kBn), static_cast<unsigned>(ld_sa / kBm)), kThreads, kSmem, stream>>>(
      static_cast<const unsigned char*>(a), sa_t, ld_sa, static_cast<const unsigned char*>(b),
      static_cast<const unsigned char*>(b_scale), static_cast<__nv_bfloat16*>(c), ldc, split, split_stride, rows, n,
      k);
  return cudaGetLastError();
}

}  // namespace mirage_v41_prefill
