// Single-token (M=1) twin of the admitted V4.1 routed-expert TileLang
// fp4_gemm_kernel cubins (gemm_up: N=2304, K=5120; gemm_down: N=5120,
// K=2304; SHA-256 pins in ../CMakeLists.txt).
//
// Arithmetic contract, read from the cubins' SASS (identical in both):
//   * B: FP4 E2M1 [N][K/2], low nibble first, converted per element through
//     half/float to FP8 E4M3 (F2FP.SATFINITE; exact for all 16 codes, -0 ->
//     0x80). Here a byte-permute table does the same code -> byte map.
//   * per 32-wide K block kb: D = QMMA.16832.F32.E4M3.E4M3(A, B, C=RZ), with
//     the token in A row 0 (a0: k 4t..4t+3, a2: k 16+4t.., lanes 0-3), all
//     other A rows zero, output column n%8 = B column (lane group) n%8;
//   * scales: UE8M0 -> float as e<<23, e==0 -> 0x00400000 (2^-127),
//     e==255 -> 0x7fff0000 (NaN); activation scale per (row, kb), weight
//     scale per (n, kb);
//   * acc = FFMA(sb, FMUL(sa, D), acc) for kb = 0, 1, ... in order, acc0 =
//     +0, no FTZ anywhere; out = F2F.BF16.F32 (round to nearest even).
// The MMA runs with the same instruction and the same fragment slots, so
// every output element sees the same products in the same k slots.
//
// Schedule (the only difference): one warp owns 8 output columns over the
// whole K range. Per step (8 K blocks) it loads 128 B of each of its 8 rows
// (every load instruction covers four whole 128 B lines) and their 64 weight
// scales into registers two steps ahead, stores the step into a private
// 2-slot shared buffer for the fragment transpose and converts the scales
// once (one per lane); the activation (pre-permuted into fragment order) and
// its converted scales are staged once per CTA. Up to 12 GEMVs (all gate/up
// projections of a token) or 6 down projections run in one launch; the down
// variant can also finish the Plugin's ordered FP32 accumulation (memset +
// add_bf16_to_fp32 per route + add_fp32) for its columns.
#include "fp4_gemv_m1.cuh"
#include "pdl_v41.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kKbPerStep = 8;                   // 8 x 32 K = 128 B per row
constexpr int kRowStride = 144;                 // 128 B payload + 16 B pad
constexpr int kSlotBytes = 8 * kRowStride;      // one step of the 8 rows
constexpr int kScratchFloats = 64;              // converted weight scales
constexpr int kWarpSmem = 2 * kSlotBytes + kScratchFloats * 4;  // 2560
static_assert(kSlotBytes % 16 == 0 && kWarpSmem % 16 == 0);

// Activation staged per CTA in fragment order: quad q, kb, (a0, a2); the
// per-quad stride is padded by 16 B so the four token lanes hit distinct banks.
template <int K> constexpr int act_quad_stride = K / 4 + 16;
template <int K>  // + converted activation scales
constexpr int act_smem_bytes = 4 * act_quad_stride<K> + (K / 32) * 4;

// Streaming 16 B weight load (read once: no L1 allocation). LDG into
// registers + STS measured ~232 GB/s on GB10 for this pattern, a cp.async
// ring only ~190 GB/s.
__device__ __forceinline__ uint4 load_stream(const void* global) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(global));
  return v;
}

// (float)fp8_e8_t exactly as the cubins compute it.
__device__ __forceinline__ float e8m0(unsigned bits) {
  unsigned value = bits << 23;
  value = bits == 0U ? 0x00400000U : value;
  value = bits == 255U ? 0x7fff0000U : value;
  return __uint_as_float(value);
}

// Eight FP4 codes (low 16 bits: k 4t..4t+3, high 16 bits: k 16+4t..) to the
// two FP8 E4M3 B-fragment registers. |code| -> byte by table, sign -> 0x80.
__device__ __forceinline__ void fp4x8_to_e4m3(unsigned w, unsigned& lo,
                                              unsigned& hi) {
  constexpr unsigned table_lo = 0x3c383000U;  // 0, 0.5, 1, 1.5
  constexpr unsigned table_hi = 0x4c484440U;  // 2, 3, 4, 6
  const unsigned magnitude = w & 0x77777777U;
  const unsigned negative = (w >> 1) & 0x44444444U;  // selector 4 -> 0x80
  lo = __byte_perm(table_lo, table_hi, magnitude) |
       __byte_perm(0U, 0x80808080U, negative);
  hi = __byte_perm(table_lo, table_hi, magnitude >> 16) |
       __byte_perm(0U, 0x80808080U, negative >> 16);
}

// cute::SM89_16x8x32_F32E4M3E4M3F32_TN, the atom of TileLang's mma_sync;
// rows 1-15 of A are zero, C = 0 (RZ, like the cubin's QMMA).
__device__ __forceinline__ void mma_row0(float& d0, float& d1, unsigned a0,
                                         unsigned a2, unsigned b0,
                                         unsigned b1) {
  float d[4];
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(0U), "r"(a2), "r"(0U), "r"(b0), "r"(b1), "f"(0.0F));
  d0 = d[0];
  d1 = d[1];
}

// Cooperative per-CTA staging of one activation row: FP8 words permuted into
// fragment order (quad q = word % 4 of its 16 B half, kb, a0/a2 = half) and
// UE8M0 scales converted to float. Caller synchronizes.
template <int K>
__device__ __forceinline__ void stage_activation(const std::uint8_t* a,
                                                 const std::uint8_t* sa,
                                                 std::uint8_t* smem, int thread,
                                                 int threads) {
  auto* words = reinterpret_cast<unsigned*>(smem);
  const auto* source = reinterpret_cast<const unsigned*>(a);
  for (int word = thread; word < K / 4; word += threads) {
    const int kb = word >> 3, within = word & 7;
    words[(within & 3) * (act_quad_stride<K> / 4) + kb * 2 + (within >> 2)] =
        __ldg(source + word);
  }
  auto* scales = reinterpret_cast<float*>(smem + 4 * act_quad_stride<K>);
  for (int kb = thread; kb < K / 32; kb += threads) scales[kb] = e8m0(__ldg(sa + kb));
}

struct WarpTask {
  const std::uint8_t* b;   // first of the warp's 8 weight rows [8][K / 2]
  const std::uint8_t* sb;  // first of its 8 scale rows [8][K / 32]
};

// One warp, 8 output columns, whole K. Lanes 0-3 return the accumulators of
// columns 2*lane and 2*lane+1 (other lanes return rows 1-7 of the MMA, zero).
template <int K>
__device__ __forceinline__ void warp_columns(const WarpTask& task,
                                             const std::uint8_t* activation,
                                             std::uint8_t* smem, int lane,
                                             float& acc0, float& acc1) {
  constexpr int steps = K / (32 * kKbPerStep);
  constexpr int row_bytes = K / 2, scale_row = K / 32;
  static_assert(K % (32 * kKbPerStep) == 0 && steps >= 2);
  float* scratch = reinterpret_cast<float*>(smem + 2 * kSlotBytes);
  const int group = lane >> 2, quad = lane & 3;
  // Loads of this lane per step: 16 B chunk lane%8 of rows lane/8 and
  // 4 + lane/8 (each instruction = four whole 128 B lines), and the weight
  // scales (row lane/8, kb lane%8) and (row 4 + lane/8, kb lane%8).
  const int chunk = lane & 7, copy_row = lane >> 3;
  const int b_dst = copy_row * kRowStride + chunk * 16;
  const std::uint8_t* b_src = task.b + copy_row * row_bytes + chunk * 16;
  const std::uint8_t* s_src = task.sb + copy_row * scale_row + chunk;
  struct Step {
    uint4 low, high;
    unsigned scale_low, scale_high;
  };
  auto load = [&](int step) {
    Step value;
    value.low = load_stream(b_src + step * 128);
    value.high = load_stream(b_src + 4 * row_bytes + step * 128);
    value.scale_low = __ldg(s_src + step * 8);
    value.scale_high = __ldg(s_src + 4 * scale_row + step * 8);
    return value;
  };
  // Scale value v = lane (+32): row v/8, kb v%8 -> layout quad, kb, row parity.
  const int scale_low = (copy_row >> 1) * 16 + chunk * 2 + (copy_row & 1);
  const int scale_high = ((copy_row + 4) >> 1) * 16 + chunk * 2 + (copy_row & 1);
  // Fragment reads: B unit pair (k 4q.., k 16+4q..) of each 16 B K block.
  const int b_read = group * kRowStride + 4 * (quad >> 1);
  const unsigned halves = (quad & 1) ? 0x7632U : 0x5410U;
  const bool token_lane = lane < 4;
  const auto* act_words =
      reinterpret_cast<const uint4*>(activation + quad * act_quad_stride<K>);
  const auto* act_scales = reinterpret_cast<const float4*>(
      activation + 4 * act_quad_stride<K>);
  Step current = load(0), ahead = load(1);
  acc0 = 0.0F;
  acc1 = 0.0F;
  for (int step = 0; step < steps; ++step) {
    __syncwarp();  // every lane is done with slot step%2 (step - 2) and scratch
    std::uint8_t* slot = smem + (step & 1) * kSlotBytes;
    *reinterpret_cast<uint4*>(slot + b_dst) = current.low;
    *reinterpret_cast<uint4*>(slot + b_dst + 4 * kRowStride) = current.high;
    scratch[scale_low] = e8m0(current.scale_low);
    scratch[scale_high] = e8m0(current.scale_high);
    current = ahead;
    if (step + 2 < steps) ahead = load(step + 2);
    __syncwarp();  // the step's weights and converted scales are visible
    float4 sb[4], sa[2];
    uint4 frag[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sb[i] = reinterpret_cast<const float4*>(scratch)[quad * 4 + i];
      frag[i] = token_lane ? act_words[step * 4 + i] : make_uint4(0U, 0U, 0U, 0U);
    }
    sa[0] = act_scales[step * 2];
    sa[1] = act_scales[step * 2 + 1];
    const float scale_a[8]{sa[0].x, sa[0].y, sa[0].z, sa[0].w,
                           sa[1].x, sa[1].y, sa[1].z, sa[1].w};
    const float scale_b0[8]{sb[0].x, sb[0].z, sb[1].x, sb[1].z,
                            sb[2].x, sb[2].z, sb[3].x, sb[3].z};
    const float scale_b1[8]{sb[0].y, sb[0].w, sb[1].y, sb[1].w,
                            sb[2].y, sb[2].w, sb[3].y, sb[3].w};
    const unsigned frag_a0[8]{frag[0].x, frag[0].z, frag[1].x, frag[1].z,
                              frag[2].x, frag[2].z, frag[3].x, frag[3].z};
    const unsigned frag_a2[8]{frag[0].y, frag[0].w, frag[1].y, frag[1].w,
                              frag[2].y, frag[2].w, frag[3].y, frag[3].w};
#pragma unroll
    for (int kb = 0; kb < kKbPerStep; ++kb) {
      const unsigned first =
          *reinterpret_cast<const unsigned*>(slot + b_read + kb * 16);
      const unsigned second =
          *reinterpret_cast<const unsigned*>(slot + b_read + kb * 16 + 8);
      unsigned b0, b1;
      fp4x8_to_e4m3(__byte_perm(first, second, halves), b0, b1);
      float d0, d1;
      mma_row0(d0, d1, frag_a0[kb], frag_a2[kb], b0, b1);
      acc0 = __fmaf_rn(__fmul_rn(d0, scale_a[kb]), scale_b0[kb], acc0);
      acc1 = __fmaf_rn(__fmul_rn(d1, scale_a[kb]), scale_b1[kb], acc1);
    }
  }
}

constexpr int kGemvWarps = MIRAGE_V41_FP4_GEMV_THREADS / 32;

template <int K>
__device__ __forceinline__ void gemv_batch(const MirageV41Fp4Batch& batch,
                                           int n) {
  __shared__ __align__(16) std::uint8_t activation[act_smem_bytes<K>];
  __shared__ __align__(16) std::uint8_t smem[kGemvWarps][kWarpSmem];
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int groups = n / 8;
  // n % 32 == 0: the CTA's warps share one matrix and its activation.
  const int matrix = static_cast<int>(blockIdx.x) * kGemvWarps / groups;
  if (matrix >= batch.count) return;  // whole CTA
  stage_activation<K>(batch.a[matrix], batch.sa[matrix], activation,
                      static_cast<int>(threadIdx.x), MIRAGE_V41_FP4_GEMV_THREADS);
  __syncthreads();
  const int column0 = ((static_cast<int>(blockIdx.x) * kGemvWarps + warp) % groups) * 8;
  const WarpTask task{batch.b[matrix] + static_cast<std::size_t>(column0) * (K / 2),
                      batch.sb[matrix] + static_cast<std::size_t>(column0) * (K / 32)};
  float acc0, acc1;
  warp_columns<K>(task, activation, smem[warp], lane, acc0, acc1);
  if (lane < 4)
    reinterpret_cast<__nv_bfloat162*>(batch.c[matrix] + column0)[lane] =
        __halves2bfloat162(__float2bfloat16_rn(acc0), __float2bfloat16_rn(acc1));
}

}  // namespace

extern "C" __global__ void __launch_bounds__(MIRAGE_V41_FP4_GEMV_THREADS)
mirage_v41_fp4_gemv_m1_k5120(MirageV41Fp4Batch batch, int n) {
  MIRAGE_V41_PDL_ENTRY();
  gemv_batch<5120>(batch, n);
}

extern "C" __global__ void __launch_bounds__(MIRAGE_V41_FP4_GEMV_THREADS)
mirage_v41_fp4_gemv_m1_k2304(MirageV41Fp4Batch batch, int n) {
  MIRAGE_V41_PDL_ENTRY();
  gemv_batch<2304>(batch, n);
}

// CTA x = output columns 8x..8x+7 of every route; warp r = route r.
extern "C" __global__ void __launch_bounds__(MIRAGE_V41_FP4_COMBINE_THREADS)
mirage_v41_fp4_down_combine_k2304(MirageV41Fp4DownCombine p) {
  MIRAGE_V41_PDL_ENTRY();
  constexpr int K = 2304;
  __shared__ __align__(16) std::uint8_t
      activation[MIRAGE_V41_FP4_MAX_ROUTES][act_smem_bytes<K>];
  __shared__ __align__(16) std::uint8_t smem[MIRAGE_V41_FP4_MAX_ROUTES][kWarpSmem];
  __shared__ __nv_bfloat16 result[MIRAGE_V41_FP4_MAX_ROUTES][8];
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int column0 = static_cast<int>(blockIdx.x) * 8;
  for (int route = 0; route < p.count; ++route)
    stage_activation<K>(p.a[route], p.sa[route], activation[route],
                        static_cast<int>(threadIdx.x), MIRAGE_V41_FP4_COMBINE_THREADS);
  __syncthreads();
  if (warp < p.count) {
    const WarpTask task{p.b[warp] + static_cast<std::size_t>(column0) * (K / 2),
                        p.sb[warp] + static_cast<std::size_t>(column0) * (K / 32)};
    float acc0, acc1;
    warp_columns<K>(task, activation[warp], smem[warp], lane, acc0, acc1);
    if (lane < 4) {
      const __nv_bfloat162 value = __halves2bfloat162(
          __float2bfloat16_rn(acc0), __float2bfloat16_rn(acc1));
      reinterpret_cast<__nv_bfloat162*>(result[warp])[lane] = value;
      if (p.c[warp] != nullptr)
        reinterpret_cast<__nv_bfloat162*>(p.c[warp] + column0)[lane] = value;
    }
  }
  __syncthreads();
  if (threadIdx.x < 8) {
    // memset(0) + add_bf16_to_fp32 per route (ascending expert id) into the
    // rank-0 or rank-1 accumulator, then add_fp32(rank1 -> rank0).
    const int column = static_cast<int>(threadIdx.x);
    float rank0 = 0.0F, rank1 = 0.0F;
    for (int route = 0; route < p.count; ++route) {
      const float value = __bfloat162float(result[route][column]);
      if ((p.rank1_mask >> route) & 1U) rank1 = __fadd_rn(rank1, value);
      else rank0 = __fadd_rn(rank0, value);
    }
    p.out[column0 + column] = __fadd_rn(rank0, rank1);
  }
}

// ---- Runtime-API launchers (tests and benchmarks) ------------------------

extern "C" cudaError_t mirage_v41_fp4_gemv_m1_batched(
    const MirageV41Fp4Batch* batch, int n, int k, cudaStream_t stream) {
  if (batch == nullptr || batch->count < 1 ||
      batch->count > MIRAGE_V41_FP4_MAX_MATRICES || n <= 0 || n % 32 != 0)
    return cudaErrorInvalidValue;
  const unsigned grid = static_cast<unsigned>(batch->count * (n / 32));
  switch (k) {
    case 5120:
      mirage_v41_fp4_gemv_m1_k5120<<<grid, MIRAGE_V41_FP4_GEMV_THREADS, 0, stream>>>(*batch, n);
      break;
    case 2304:
      mirage_v41_fp4_gemv_m1_k2304<<<grid, MIRAGE_V41_FP4_GEMV_THREADS, 0, stream>>>(*batch, n);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

// C[1, n] = A[1, k] x B[n, k]^T exactly as the admitted fp4_gemm_kernel
// computes row 0 (argument order of the AOT kernel plus the shape).
extern "C" cudaError_t mirage_v41_fp4_gemv_m1(const void* a, const void* b,
                                              void* c, const void* scales_a,
                                              const void* scales_b, int n,
                                              int k, cudaStream_t stream) {
  MirageV41Fp4Batch batch{};
  batch.a[0] = static_cast<const std::uint8_t*>(a);
  batch.sa[0] = static_cast<const std::uint8_t*>(scales_a);
  batch.b[0] = static_cast<const std::uint8_t*>(b);
  batch.sb[0] = static_cast<const std::uint8_t*>(scales_b);
  batch.c[0] = static_cast<std::uint16_t*>(c);
  batch.count = 1;
  return mirage_v41_fp4_gemv_m1_batched(&batch, n, k, stream);
}

extern "C" cudaError_t mirage_v41_fp4_down_combine(
    const MirageV41Fp4DownCombine* params, cudaStream_t stream) {
  if (params == nullptr || params->count < 1 ||
      params->count > MIRAGE_V41_FP4_MAX_ROUTES || params->out == nullptr)
    return cudaErrorInvalidValue;
  mirage_v41_fp4_down_combine_k2304<<<MIRAGE_V41_FP4_COMBINE_GRID,
                                      MIRAGE_V41_FP4_COMBINE_THREADS, 0,
                                      stream>>>(*params);
  return cudaGetLastError();
}
