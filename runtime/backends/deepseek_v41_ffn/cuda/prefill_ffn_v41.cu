// DeepSeek-V4.1 prefill FFN side for M rows on one rank (module V6). Contract
// and entry points: prefill_ffn_v41.cuh. Every per-element operation is the
// decode path's (C1) own; only the schedule differs:
//
//  * Router logits: the V4-0731 decode-order gemvx twin (prefill_gemvx.cu,
//    Tx = 32), compiled into this TU with renamed C entries. Probed on GB10
//    (cuBLAS 13.1.1): the decode's cublasGemmEx(T, N, 384, 1, 5120, BF16, BF16,
//    FP32, COMPUTE_32F_PEDANTIC) is the Tx = 32 strided chain for workspace 0,
//    4 MiB and 32 MiB alike. Selection: router_top6.cuh verbatim (renamed).
//  * act_quant (quant_hidden / quant_swiglu cubins, 1x32 blocks): amax of |x|
//    from +0 (fmaxf, order-free), clamp 1e-4, scale = 2^ceil(log2(amax *
//    fl(1/448))), E4M3 satfinite of clamp(x / scale, -448, 448); the scale byte
//    is __nv_cvt_float_to_e8m0(scale, satfinite, +inf rounding) and the GEMMs
//    read it back as e << 23 (0 -> 2^-127, 255 -> NaN).
//  * GEMMs (gemm_up / gemm_down FP4 cubins and the fp8 twins): per output
//    element acc = +0; for every 32-wide K block in order: C = QMMA.16832.F32.
//    E4M3.E4M3(A row, B column, RZ); t = FMUL(C, sa); acc = FFMA(t, sb, acc);
//    out = BF16 RN. FP4 E2M1 is widened to E4M3 by the decode twin's table. The
//    A row / B column may sit in any MMA slot: probed on GB10, 0 mismatches over
//    4,096 cases x 128 slot placements (edge codes, NaN / Inf neighbours).
//  * SwiGLU: the glue kernels' source expressions, compiled with the glue's
//    flags (-O3, no fast math), so the `1.0F + expf(-g)` contraction into the
//    exp's final FFMA is the same (checked in SASS).
//  * y: per row +0, then FADD of the BF16 down output of every owned route in
//    ascending Expert id (the owner-subset decode's memset + add_bf16_to_fp32).
//
// Schedule: the rank's owned Experts arrive in any order and are launched in
// grouped GEMMs over pieces (Expert, pair range); pairs (row, Expert) are
// numbered by (Expert, row). Up: one CTA = one piece's <= 128 pairs x 64 gate +
// 64 up columns, fused weighted SwiGLU + act_quant into launch-local h rows.
// Down: one CTA = <= 128 pairs x 128 columns -> BF16 pair outputs in a ring of
// max_wave_pairs slots (pair % ring). Combine (side stream): once the lowest
// uncombined Experts are all launched, per row y += their pair outputs in
// ascending Expert id; a pair is launched only inside [first uncombined pair,
// + ring), so no live slot is ever overwritten. 16 warps share a 3-stage
// cp.async activation ring and cooperatively stream / convert the weight
// columns (FP4 -> E4M3) into double-buffered shared memory.
//
// Column split (mirage_v41_prefill_ffn_create_colsplit; colsplit2 packages at
// world 2, colsplit4 at world 4, nvfp4_colsplit.hpp colsplit_n): every rank
// applies all 384 Experts to its rows. A wave's up projections + SwiGLU write
// this rank's SwiGLU columns of every pair rank-major, one all-gather
// completes the rows, the down projection writes this rank's 5120 / world
// output columns into a ring of part rows, and the combine keeps the EP-world
// owners' group sums apart (G_g: Experts in [g 384 / world, +384 / world),
// each in ascending id; world 2: y_A and y_B) until partial() folds them:
// fl(..fl(G_0 + G_1) .. + G_{world-1}), the official reduction's result. Waves are deterministic (prefill_colsplit_waves_v41.hpp)
// because each one carries a collective. Small spans (rows <= kSpanRows) use
// the decode colsplit M1 schedule (nvfp4_colsplit_m1_up/down per token) so
// verify does not pay large-M grouped_mma over sparse pair waves.
#include "prefill_ffn_v41.cuh"
#include "prefill_colsplit_waves_v41.hpp"
#include "mirage/backends/deepseek_v41_ffn/nvfp4_colsplit.hpp"
#include "mirage/backends/deepseek_v41_ffn/mxfp4_colsplit.hpp"
#ifdef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
#include "nvfp4_projection.cuh"
#endif

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <new>

// ---- Router logits: the V4-0731 decode-order gemvx twin, renamed ----------
#define mirage_deepseek_v4_prefill_gemvx_fast mirage_v41_router_gemvx_fast
#define mirage_deepseek_v4_prefill_gemvx_pair mirage_v41_router_gemvx_pair
#define mirage_deepseek_v4_prefill_gemvx_prepare mirage_v41_router_gemvx_prepare
#include "../../deepseek_v4_ffn/src/prefill_gemvx.cu"
#undef mirage_deepseek_v4_prefill_gemvx_fast
#undef mirage_deepseek_v4_prefill_gemvx_pair
#undef mirage_deepseek_v4_prefill_gemvx_prepare

// ---- Router selection: the decode's parallel top-6 kernel, renamed --------
#define deepseek_v41_router_top6_parallel mirage_v41_prefill_router_top6
#include "router_top6.cuh"
#undef deepseek_v41_router_top6_parallel

namespace v41_prefill {

#ifdef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
// The native projection declarations keep the public backend namespace.  Bind
// only this translation unit's NVFP4 path to those declarations; the legacy
// MXFP4 path remains unchanged when the build define is absent.
using mirage::backends::deepseek_v41_ffn::Nvfp4ColsplitBatchM1;
using mirage::backends::deepseek_v41_ffn::Nvfp4ProjectionView;
using mirage::backends::deepseek_v41_ffn::nvfp4_colsplit_m1_down;
using mirage::backends::deepseek_v41_ffn::nvfp4_colsplit_m1_staging;
using mirage::backends::deepseek_v41_ffn::nvfp4_colsplit_m1_staging_stride;
using mirage::backends::deepseek_v41_ffn::nvfp4_colsplit_m1_up;
using mirage::backends::deepseek_v41_ffn::nvfp4_colsplit_span_down;
using mirage::backends::deepseek_v41_ffn::nvfp4_colsplit_span_down_mx;
using mirage::backends::deepseek_v41_ffn::nvfp4_colsplit_span_up;
using mirage::backends::deepseek_v41_ffn::nvfp4_colsplit_span_up_mx;
using mirage::backends::deepseek_v41_ffn::nvfp4_colsplit_m1_workspace_bytes;
using mirage::backends::deepseek_v41_ffn::nvfp4_project;
using mirage::backends::deepseek_v41_ffn::nvfp4_project_gathered;
using mirage::backends::deepseek_v41_ffn::nvfp4_projection_workspace_bytes;
using mirage::backends::deepseek_v41_ffn::nvfp4_row_weighted_swiglu;
#endif

constexpr int kHidden = MIRAGE_V41_PREFILL_HIDDEN;  // 5120
constexpr int kInter = MIRAGE_V41_PREFILL_INTER;    // 2304
constexpr int kExperts = MIRAGE_V41_PREFILL_EXPERTS;
constexpr int kOwned = MIRAGE_V41_PREFILL_OWNED;        // an EP2 owner's local Experts
constexpr int kMaxOwned = MIRAGE_V41_PREFILL_MAX_OWNED;  // a column-split rank's: all of them
constexpr int kHalf = kHidden / 2;                      // column split: output columns per rank
static_assert(kMaxOwned == kExperts && kOwned * 2 == kExperts);
constexpr int kTopK = MIRAGE_V41_PREFILL_TOP_K;
constexpr int kMaxRows = MIRAGE_V41_PREFILL_MAX_ROWS;
constexpr int kMaxIntervals = MIRAGE_V41_PREFILL_MAX_INTERVALS;
// Package block layout of one routed Expert (w1, w1 scale, w2, w2 scale, w3,
// w3 scale): FP4 [N][K / 2] and UE8M0 [N][K / 32].
constexpr std::size_t kW1 = 0, kS1 = 5'898'240, kW2 = 6'266'880, kS2 = 12'165'120,
                      kW3 = 12'533'760, kS3 = 18'432'000;
static_assert(kS3 + 2304 * 160 == MIRAGE_V41_EXPERT_BLOCK_BYTES);

// ------------------------------------------------------------------ helpers
__device__ __forceinline__ float e8m0_to_float(unsigned bits) {
  unsigned value = bits << 23;
  value = bits == 0U ? 0x00400000U : value;
  value = bits == 255U ? 0x7fff0000U : value;
  return __uint_as_float(value);
}

// Eight FP4 codes (low 16 bits: k 4q..4q+3, high 16 bits: k 16+4q..) to the
// two E4M3 B-fragment registers (fp4_gemv_m1.cu's table).
__device__ __forceinline__ void fp4x8_to_e4m3(unsigned w, unsigned& lo, unsigned& hi) {
  constexpr unsigned table_lo = 0x3c383000U;  // 0, 0.5, 1, 1.5
  constexpr unsigned table_hi = 0x4c484440U;  // 2, 3, 4, 6
  const unsigned magnitude = w & 0x77777777U;
  const unsigned negative = (w >> 1) & 0x44444444U;
  lo = __byte_perm(table_lo, table_hi, magnitude) | __byte_perm(0U, 0x80808080U, negative);
  hi = __byte_perm(table_lo, table_hi, magnitude >> 16) |
       __byte_perm(0U, 0x80808080U, negative >> 16);
}

// cute::SM89_16x8x32_F32E4M3E4M3F32_TN with C = 0 (RZ), as the admitted cubins.
__device__ __forceinline__ void mma_e4m3(float (&d)[4], const unsigned (&a)[4], unsigned b0,
                                         unsigned b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
      "{%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.0F));
}

__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], unsigned address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(address));
}

__device__ __forceinline__ unsigned smem_address(const void* pointer) {
  return static_cast<unsigned>(__cvta_generic_to_shared(pointer));
}

// 16-byte cp.async; bytes = 0 zero-fills the destination.
__device__ __forceinline__ void cp_async16(unsigned destination, const void* source, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(destination), "l"(source),
               "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

// Streaming 16-byte weight load (read once per CTA: no L1 allocation).
__device__ __forceinline__ uint4 load_stream(const void* global) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(global));
  return v;
}
__device__ __forceinline__ unsigned load_stream32(const void* global) {
  unsigned v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(v) : "l"(global));
  return v;
}

__device__ __forceinline__ float bf16_bits_to_float(unsigned bits16) {
  return __uint_as_float(bits16 << 16);
}
__device__ __forceinline__ float bf16_round(float value) {
  return __bfloat162float(__float2bfloat16_rn(value));
}
__device__ __forceinline__ unsigned bf16_pair(float low, float high) {
  return static_cast<unsigned>(__bfloat16_as_ushort(__float2bfloat16_rn(low))) |
         (static_cast<unsigned>(__bfloat16_as_ushort(__float2bfloat16_rn(high))) << 16);
}

// ---- act_quant (the admitted TileLang act_quant_kernel, block 32) --------
// The admitted source's literals 0x1.a36e2eb1c432dp-14f (1e-4) and
// 0x1.2492492492492p-9f (1/448) as the floats they round to.
__device__ __forceinline__ float act_quant_scale(float amax) {
  const float v = fmaxf(amax, __uint_as_float(0x38d1b717U)) * __uint_as_float(0x3b124925U);
  const unsigned bits = __float_as_uint(v);
  const int biased =
      static_cast<int>(((bits >> 23) & 255U) - 127U + ((bits & 0x7fffffU) != 0U ? 1U : 0U)) + 127;
  return __int_as_float(biased << 23);
}
__device__ __forceinline__ unsigned act_quant_pair(float a, float b, float scale) {
  const float2 clamped = make_float2(fminf(fmaxf(__fdiv_rn(a, scale), -448.0F), 448.0F),
                                     fminf(fmaxf(__fdiv_rn(b, scale), -448.0F), 448.0F));
  return __nv_cvt_float2_to_fp8x2(clamped, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ unsigned act_quant_byte(float scale) {
  return __nv_cvt_float_to_e8m0(scale, __NV_SATFINITE, cudaRoundPosInf);
}
// Four values of a 32-wide block held by 8 consecutive lanes (lane & 7 = the
// quarter): E4M3 word, the block's scale byte and its GEMM-side float.
__device__ __forceinline__ unsigned act_quant4(const float (&v)[4], unsigned& byte,
                                               float& scale_float) {
  float amax = 0.0F;
#pragma unroll
  for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(v[i]));
#pragma unroll
  for (int distance = 4; distance != 0; distance /= 2)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, distance));
  const float scale = act_quant_scale(amax);
  byte = act_quant_byte(scale);
  scale_float = e8m0_to_float(byte);
  return act_quant_pair(v[0], v[1], scale) | (act_quant_pair(v[2], v[3], scale) << 16);
}

// ---- SwiGLU: glue.cu deepseek_v41_weighted_swiglu / deepseek_v41_swiglu ---
// Same source expressions and compile flags as the admitted glue cubin.
__device__ __forceinline__ float weighted_swiglu(float gate, float up, float weight) {
  const float gate_value = fminf(gate, 10.0F);
  const float up_value = fminf(fmaxf(up, -10.0F), 10.0F);
  const float activation = __fmul_rn(gate_value / (1.0F + expf(-gate_value)), up_value);
  return __fmul_rn(weight, activation);
}
__device__ __forceinline__ float plain_swiglu(float gate, float up) {
  const float gate_value = fminf(gate, 10.0F);
  const float up_value = fminf(fmaxf(up, -10.0F), 10.0F);
  return (gate_value / (1.0F + expf(-gate_value))) * up_value;
}

// ------------------------------------------------------------------ act_quant rows
// One thread = 4 consecutive BF16 of a row; 8 lanes = one 32-wide block.
__global__ void __launch_bounds__(256) act_quant_kernel(const __nv_bfloat16* __restrict__ x,
                                                        const int32_t* __restrict__ row_ids,
                                                        int rows, int columns,
                                                        uint8_t* __restrict__ fp8,
                                                        float* __restrict__ scale,
                                                        uint8_t* __restrict__ scale_bytes) {
  const int quads = columns / 4;
  const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool active = index < static_cast<long long>(rows) * quads;
  const long long row = active ? index / quads : 0;
  const int quad = active ? static_cast<int>(index % quads) : 0;
  const long long source = row_ids != nullptr ? row_ids[row] : row;
  uint2 raw = make_uint2(0U, 0U);
  if (active) raw = *reinterpret_cast<const uint2*>(x + source * columns + 4LL * quad);
  const float v[4]{bf16_bits_to_float(raw.x & 0xffffU), bf16_bits_to_float(raw.x >> 16),
                   bf16_bits_to_float(raw.y & 0xffffU), bf16_bits_to_float(raw.y >> 16)};
  unsigned byte;
  float scale_float;
  const unsigned word = act_quant4(v, byte, scale_float);  // whole warp (shuffles)
  if (!active) return;
  *reinterpret_cast<unsigned*>(fp8 + row * columns + 4LL * quad) = word;
  if ((quad & 7) == 0) {
    const long long block = row * (columns / 32) + quad / 8;
    scale[block] = scale_float;
    if (scale_bytes != nullptr) scale_bytes[block] = static_cast<uint8_t>(byte);
  }
}

// ------------------------------------------------------------------ route plan
struct Intervals {
  int begin[kMaxIntervals];
  int offset[kMaxIntervals + 1];  // compact index of each interval's first row
  int count;
};

__global__ void expand_rows_kernel(const __grid_constant__ Intervals intervals,
                                   int32_t* __restrict__ row_ids) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= intervals.offset[intervals.count]) return;
  int i = 0;
  while (i + 1 < intervals.count && intervals.offset[i + 1] <= index) ++i;
  row_ids[index] = intervals.begin[i] + (index - intervals.offset[i]);
}

// Mapped host block of a context: counts [0, owned) (owned <= 384), route
// check status [384], publication flag [385], route ids of spans of <=
// kSpanRows rows from kHostRoutes on ([rows][6]).
constexpr int kHostStatus = kMaxOwned;
constexpr int kHostFlag = kMaxOwned + 1;
constexpr int kHostRoutes = 512;
constexpr int kSpanRows = MIRAGE_V41_PREFILL_SPAN_ROWS;
constexpr int kNvfp4SpanMaxRows = 8;  // nvfp4_colsplit_span_* tokens bound (nvfp4_projection.cu)
constexpr int kHostWords = kHostRoutes + kSpanRows * kTopK;
static_assert(kHostRoutes > kHostFlag);

// route(): this owner's counts, the status word and (span_words > 0) the route
// ids into the mapped host block, then the call's sequence number in the flag
// word after a system-scope fence: once the host sees the flag, the rest is
// visible.
__global__ void __launch_bounds__(256) publish_route_kernel(const uint32_t* __restrict__ counts, int owned,
                                                            const uint32_t* __restrict__ status,
                                                            const int32_t* __restrict__ route_ids, int span_words,
                                                            uint32_t* host, uint32_t sequence) {
  volatile uint32_t* out = host;
  for (int i = static_cast<int>(threadIdx.x); i < owned; i += static_cast<int>(blockDim.x)) out[i] = counts[i];
  for (int i = static_cast<int>(threadIdx.x); i < span_words; i += static_cast<int>(blockDim.x))
    out[kHostRoutes + i] = static_cast<uint32_t>(route_ids[i]);
  if (threadIdx.x == 0) out[kHostStatus] = *status;
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) out[kHostFlag] = sequence;
}

// Skipped Experts (expert(id, nullptr)): their pairs' ring slots = +0, so the
// ordered combine adds exactly +0 (y + +0 == y: partial sums from +0 are never -0).
__global__ void __launch_bounds__(320) zero_pairs_kernel(uint16_t* __restrict__ pair_out, int ring, int pair0) {
  const int pair = pair0 + static_cast<int>(blockIdx.x);
  uint4* target = reinterpret_cast<uint4*>(pair_out + static_cast<std::size_t>(pair % ring) * kHidden +
                                           16 * static_cast<int>(threadIdx.x));
  target[0] = make_uint4(0U, 0U, 0U, 0U);
  target[1] = make_uint4(0U, 0U, 0U, 0U);
}

// predict(): this owner's per-Expert counts of speculative routes (no route
// check; ids outside the owner's local Experts [first, first + owned) are skipped).
__global__ void __launch_bounds__(256) predict_counts_kernel(const int32_t* __restrict__ route_ids, int routes,
                                                             int first, int owned, uint32_t* __restrict__ counts) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= routes) return;
  const int local = route_ids[i] - first;
  if (local >= 0 && local < owned) atomicAdd(counts + local, 1U);
}

// The decode route check (ids in [0, 384), distinct in the row) and this owner's
// counts. status bit 0: a bad route.
__global__ void __launch_bounds__(256) validate_rows_kernel(const int32_t* __restrict__ route_ids,
                                                            int rows, int first, int owned,
                                                            uint32_t* __restrict__ counts,
                                                            int32_t* __restrict__ row_count,
                                                            uint32_t* __restrict__ status) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= rows) return;
  int ids[kTopK];
#pragma unroll
  for (int s = 0; s < kTopK; ++s) ids[s] = route_ids[row * kTopK + s];
  bool bad = false;
  int local = 0;
#pragma unroll
  for (int s = 0; s < kTopK; ++s) {
    bad |= ids[s] < 0 || ids[s] >= kExperts;
#pragma unroll
    for (int t = 0; t < s; ++t) bad |= ids[s] == ids[t];
  }
  if (bad) {  // the layer fails; the row is not placed
    atomicOr(status, 1U);
    row_count[row] = -1;
    return;
  }
#pragma unroll
  for (int s = 0; s < kTopK; ++s) {
    const int e = ids[s] - first;
    if (e >= 0 && e < owned) {
      ++local;
      atomicAdd(counts + e, 1U);
    }
  }
  row_count[row] = local;
}

__global__ void scan_counts_kernel(const uint32_t* __restrict__ counts, int owned, int32_t* __restrict__ offsets) {
  __shared__ int32_t values[kMaxOwned];
  for (int i = static_cast<int>(threadIdx.x); i < owned; i += static_cast<int>(blockDim.x))
    values[i] = static_cast<int32_t>(counts[i]);
  __syncthreads();
  if (threadIdx.x == 0) {
    int32_t sum = 0;
    for (int e = 0; e < owned; ++e) {
      offsets[e] = sum;
      sum += values[e];
    }
    offsets[owned] = sum;
  }
}

// CTA e places the pairs of owned Expert e in ascending row order:
// pair_row / pair_weight / pair_rank (index among the row's owned routes in
// ascending id) and row_pair[row][rank].
__global__ void __launch_bounds__(256) place_pairs_kernel(
    const int32_t* __restrict__ route_ids, const float* __restrict__ route_weights, int rows, int first,
    const int32_t* __restrict__ offsets, const int32_t* __restrict__ row_count, int32_t* __restrict__ pair_row,
    float* __restrict__ pair_weight, int32_t* __restrict__ pair_rank, int32_t* __restrict__ row_pair) {
  __shared__ int warp_totals[8];
  const int local = static_cast<int>(blockIdx.x);
  const int expert = first + local;
  const int lane = static_cast<int>(threadIdx.x & 31), warp = static_cast<int>(threadIdx.x >> 5);
  int base = offsets[local];
  for (int chunk = 0; chunk < rows; chunk += 256) {
    const int row = chunk + static_cast<int>(threadIdx.x);
    int slot = -1, rank = 0;
    if (row < rows && row_count[row] > 0) {
#pragma unroll
      for (int s = 0; s < kTopK; ++s) {
        const int id = route_ids[row * kTopK + s];
        if (id == expert) slot = s;
        rank += id >= first && id < expert;
      }
    }
    const unsigned ballot = __ballot_sync(0xffffffffU, slot >= 0);
    if (lane == 0) warp_totals[warp] = __popc(ballot);
    __syncthreads();
    int before = 0, total = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      before += w < warp ? warp_totals[w] : 0;
      total += warp_totals[w];
    }
    if (slot >= 0) {
      const int pair = base + before + __popc(ballot & ((1U << lane) - 1U));
      pair_row[pair] = row;
      pair_weight[pair] = route_weights[row * kTopK + slot];
      pair_rank[pair] = rank;
      row_pair[row * kTopK + rank] = pair;
    }
    base += total;
    __syncthreads();
  }
}

// Tiny layers (<= kSmallRows rows): expand_rows + validate_rows + scan_counts +
// place_pairs + zero_rows (y of rows without an owned route; y null: none)
// + publish_route in one CTA, with the same results (integers; pairs numbered
// by (Expert, row)); given routes are copied into the workspace here as well.
// Local Experts [first, first + owned), owned <= kMaxOwned (strided by the
// CTA's threads).
constexpr int kSmallRows = 16;
__global__ void __launch_bounds__(256) plan_small_kernel(
    const __grid_constant__ Intervals intervals, const int32_t* __restrict__ source_ids,
    const float* __restrict__ source_weights, int rows, int first, int owned, int32_t* __restrict__ row_ids,
    int32_t* __restrict__ route_ids, float* __restrict__ route_weights, uint32_t* __restrict__ counts_out,
    int32_t* __restrict__ offsets_out, uint32_t* __restrict__ status_out, int32_t* __restrict__ row_count,
    int32_t* __restrict__ pair_row, float* __restrict__ pair_weight, int32_t* __restrict__ pair_rank,
    int32_t* __restrict__ row_pair, float* __restrict__ y, uint32_t* host, uint32_t sequence) {
  __shared__ uint32_t counts[kMaxOwned];
  __shared__ int32_t offsets[kMaxOwned + 1];
  __shared__ int32_t local_count[kSmallRows];
  __shared__ int32_t ids[kSmallRows * kTopK];
  __shared__ uint32_t bad;
  const int t = static_cast<int>(threadIdx.x);
  const int threads = static_cast<int>(blockDim.x);
  for (int e = t; e < owned; e += threads) counts[e] = 0U;
  if (t == 0) bad = 0U;
  if (t < rows * kTopK) {
    ids[t] = source_ids[t];
    if (source_ids != route_ids) {
      route_ids[t] = source_ids[t];
      route_weights[t] = source_weights[t];
    }
  }
  __syncthreads();
  if (t < rows) {
    int i = 0;
    while (i + 1 < intervals.count && intervals.offset[i + 1] <= t) ++i;
    row_ids[t] = intervals.begin[i] + (t - intervals.offset[i]);
    bool wrong = false;
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      wrong |= ids[t * kTopK + s] < 0 || ids[t * kTopK + s] >= kExperts;
#pragma unroll
      for (int u = 0; u < s; ++u) wrong |= ids[t * kTopK + s] == ids[t * kTopK + u];
    }
    int local = -1;
    if (wrong) {
      atomicOr(&bad, 1U);
    } else {
      local = 0;
#pragma unroll
      for (int s = 0; s < kTopK; ++s) {
        const int e = ids[t * kTopK + s] - first;
        if (e >= 0 && e < owned) {
          ++local;
          atomicAdd(&counts[e], 1U);
        }
      }
    }
    local_count[t] = local;
    row_count[t] = local;
  }
  __syncthreads();
  if (t == 0) {
    int32_t sum = 0;
    for (int e = 0; e < owned; ++e) {
      offsets[e] = sum;
      sum += static_cast<int32_t>(counts[e]);
    }
    offsets[owned] = sum;
  }
  __syncthreads();
  for (int e = t; e < owned; e += threads) {
    counts_out[e] = counts[e];
    offsets_out[e] = offsets[e];
  }
  if (t == 0) {
    offsets_out[owned] = offsets[owned];
    *status_out = bad;
  }
  for (int e = t; e < owned; e += threads) {  // Expert e's pairs in ascending row order
    if (counts[e] == 0U) continue;
    const int expert = first + e;
    int pair = offsets[e];
    for (int row = 0; row < rows; ++row) {
      if (local_count[row] <= 0) continue;
      int slot = -1, rank = 0;
#pragma unroll
      for (int s = 0; s < kTopK; ++s) {
        const int id = ids[row * kTopK + s];
        if (id == expert) slot = s;
        rank += id >= first && id < expert;
      }
      if (slot < 0) continue;
      pair_row[pair] = row;
      pair_weight[pair] = source_weights[row * kTopK + slot];
      pair_rank[pair] = rank;
      row_pair[row * kTopK + rank] = pair;
      ++pair;
    }
  }
  if (y != nullptr)
    for (int i = t; i < rows * (kHidden / 4); i += threads)
      if (local_count[i / (kHidden / 4)] == 0) reinterpret_cast<float4*>(y)[i] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  // Publication (publish_route_kernel).
  volatile uint32_t* out = host;
  for (int i = t; i < owned; i += threads) out[i] = counts[i];
  const int span_words = rows <= kSpanRows ? rows * kTopK : 0;
  for (int i = t; i < span_words; i += static_cast<int>(blockDim.x)) out[kHostRoutes + i] = static_cast<uint32_t>(ids[i]);
  if (t == 0) out[kHostStatus] = bad;
  __threadfence_system();
  __syncthreads();
  if (t == 0) out[kHostFlag] = sequence;
}

// ------------------------------------------------------------------ grouped GEMM
// EP2 launches (an owner holds at most kOwned Experts); the column split
// launches its own deterministic waves (launch_colsplit_wave).
constexpr int kMaxWaveExperts = kOwned;
// One launch: pair ranges [pair_begin, pair_end) of owned Experts in any
// order (pairs are numbered by (Expert, row)); each range's pairs use the
// launch-local h rows h_begin + (pair - pair_begin). Passed by value (~4 KB of
// kernel parameters).
struct Wave {
  const uint8_t* block[kMaxWaveExperts];
  int pair_begin[kMaxWaveExperts];      // absolute pair index
  int pair_end[kMaxWaveExperts];
  int h_begin[kMaxWaveExperts];         // launch-local h row of pair_begin
  int tile_begin[kMaxWaveExperts + 1];  // m-tile prefix; [experts] = total
  int experts;
};

struct GemmArgs {
  const uint8_t* a;        // E4M3 activations [a rows][K]
  const float* a_scale;    // [a rows][K / 32]
  const int32_t* a_row;    // pair -> a row; null: a_local ? the h row : the pair
  int a_local;
  int out_ring;            // down output row: pair % out_ring (0: the pair itself)
  // Shared Expert (FP8) weights; routed ones come from Wave::block.
  const uint8_t* w0;       // gate (up GEMM) or down
  const uint8_t* s0;
  const uint8_t* w1;       // up (up GEMM)
  const uint8_t* s1;
  // Up GEMM epilogue.
  const float* pair_weight;  // null: unweighted SwiGLU (shared Expert)
  uint8_t* h;                // E4M3 [out rows][2304]
  float* h_scale;            // [out rows][72]
  uint16_t* debug_gate;      // optional BF16 [out rows][2304]
  uint16_t* debug_up;
  uint16_t* debug_h;
  // Down GEMM epilogue.
  uint16_t* out;             // BF16 [out rows][out_stride]
  // Routed MXFP4 block views: byte offsets of w1, w1 scale, w2, w2 scale, w3,
  // w3 scale in Wave::block (the full layout's, or a colsplit4 rank block's).
  uint32_t fp4_views[6];
  // Column split: this rank's output columns only (0: the full N), the up
  // GEMM's BF16 SwiGLU into h_bf16 rows (stride h_stride; no act_quant: the
  // rows are gathered and quantized whole), the down rows' stride (0: 5120).
  int n_columns;
  uint16_t* h_bf16;
  int h_stride;
  int out_stride;
  // Up GEMM's E4M3 h rows: bytes per h row and floats per h_scale row (0: the
  // full rows' kInter / kInter / 32). P1 shared split: a rank's 576-column
  // part rows (FP8 + scales) of the rank-major gather staging.
  int h_row_bytes;
  int h_scale_row;
  // Rasterization: 0 = n-tiles fastest (a routed Expert's weights stay in L2
  // across its few m-tiles); g > 0 = groups of g n-tiles sweep every m-tile
  // (the shared Expert's many m-tiles reuse a group's weight slices from L2).
  int n_group;
};

// CTA shapes: 16 warps (<= 128 registers), each warp (16 MT) pairs x 32 B
// columns (4 m16n8 tiles), WM x WN warps. BM = pairs per CTA.
template <int BM_>
struct TileConfig;
template <>
struct TileConfig<128> {
  static constexpr int WM = 4, MT = 2;
};
template <>
struct TileConfig<64> {
  static constexpr int WM = 4, MT = 1;
};

template <int BM_, bool Fp4, bool UpGemm>
struct GemmShape {
  static constexpr int kThreads = 512, kWarps = 16;
  static constexpr int BM = BM_;
  static constexpr int WM = TileConfig<BM>::WM, MT = TileConfig<BM>::MT, WN = kWarps / WM;
  static_assert(WM * MT * 16 == BM && kWarps % WM == 0);
  // B columns per CTA; the up GEMM's are 16 WN gate columns then the same 16 WN
  // up columns (a warp owns 16 of each, so SwiGLU pairs stay in its registers).
  static constexpr int BN = 32 * WN;
  static constexpr int kOutColumns = UpGemm ? 16 * WN : BN;  // per matrix
  static constexpr int kNTiles = (UpGemm ? kInter : kHidden) / kOutColumns;
  static constexpr int K = UpGemm ? kHidden : kInter;
  static constexpr int kStages = K / 128;  // 128 K (4 blocks of 32) per stage
  static constexpr int kRing = 3;          // cp.async stages of A
  // A stage: E4M3 rows (16-byte chunks swizzled by row & 7) + FP32 scales
  // [row][4]; B stage: E4M3 columns (swizzled by column & 7) + FP32 scales
  // [kb][column]; B is double buffered.
  static constexpr int kAStage = BM * 128 + BM * 16;
  static constexpr int kBStage = BN * 128 + BN * 16;
  static constexpr int kBOffset = kRing * kAStage;
  static constexpr int kRowsOffset = kBOffset + 2 * kBStage;
  static constexpr int kSmemBytes = kRowsOffset + BM * 4;
  // B streaming: 16-byte chunks per column and stage (FP4 64 B, FP8 128 B).
  static constexpr int kChunksPerColumn = Fp4 ? 4 : 8;
  static constexpr int kBLoads = BN * kChunksPerColumn / kThreads;
  static_assert(BN * kChunksPerColumn % kThreads == 0 && BN <= kThreads);
  // Epilogue staging over the A / B buffers: up h BF16 [BM][16 WN], down BF16 [BM][BN].
  static constexpr int kStagePitch = (UpGemm ? 16 * WN : BN) * 2 + 16;
  static_assert(BM * kStagePitch <= kRowsOffset, "epilogue staging");
  static_assert(kSmemBytes <= 101376, "shared memory");
  static_assert(K % 128 == 0 && kStages >= 2);
};

// Column (within the CTA's B tile) of m16n8 tile j of warp column wn.
template <class S>
__device__ __forceinline__ int b_column(int wn, int j) {
  if constexpr (S::kOutColumns != S::BN) return (j >> 1) * (16 * S::WN) + 16 * wn + 8 * (j & 1);
  else return 32 * wn + 8 * j;
}

template <int BM, bool Fp4, bool UpGemm>
__global__ void __launch_bounds__(512, 1) ffn_gemm_kernel(const __grid_constant__ GemmArgs args,
                                                          const __grid_constant__ Wave wave) {
  using S = GemmShape<BM, Fp4, UpGemm>;
  constexpr int K = S::K, MT = S::MT, BN = S::BN;
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, q = lane & 3;
  const int wm = warp / S::WN, wn = warp % S::WN;

  // ---- tile -> Expert, pair range
  int m_tile = static_cast<int>(blockIdx.y), n_tile = static_cast<int>(blockIdx.x);
  if (args.n_group > 0) {
    const int linear = n_tile + m_tile * static_cast<int>(gridDim.x);
    const int per_group = args.n_group * static_cast<int>(gridDim.y);
    const int within = linear % per_group;
    m_tile = within / args.n_group;
    n_tile = (linear / per_group) * args.n_group + within % args.n_group;
  }
  int lo = 0, hi = wave.experts;  // last e with tile_begin[e] <= m_tile
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (wave.tile_begin[mid] <= m_tile) lo = mid;
    else hi = mid;
  }
  const int expert = lo;
  const int p0 = wave.pair_begin[expert] + (m_tile - wave.tile_begin[expert]) * BM;
  const int p1 = min(p0 + BM, wave.pair_end[expert]);
  const int h0 = wave.h_begin[expert] + (p0 - wave.pair_begin[expert]);  // h row of p0
  const int n0 = n_tile * S::kOutColumns;

  int32_t* rows_s = reinterpret_cast<int32_t*>(smem + S::kRowsOffset);
  for (int r = tid; r < BM; r += S::kThreads) {
    const int p = p0 + r;
    rows_s[r] = p < p1 ? (args.a_row != nullptr ? args.a_row[p] : args.a_local ? h0 + r : p) : -1;
  }

  // ---- weights: [N][K] rows (FP4: K / 2 bytes) and UE8M0 scale rows (FP4:
  // per column [N][K / 32]; FP8: per 32 columns [N / 32][K / 32]).
  constexpr int kRowBytes = Fp4 ? K / 2 : K;
  constexpr int kScaleRow = K / 32;
  constexpr int kChunks = S::kChunksPerColumn, kLoads = S::kBLoads;
  const uint8_t* w_base[2];
  const uint8_t* s_base[2];
  if constexpr (Fp4) {
    const uint8_t* block = wave.block[expert];
    w_base[0] = block + args.fp4_views[UpGemm ? 0 : 2];
    w_base[1] = block + args.fp4_views[UpGemm ? 4 : 2];
    s_base[0] = block + args.fp4_views[UpGemm ? 1 : 3];
    s_base[1] = block + args.fp4_views[UpGemm ? 5 : 3];
  } else {
    w_base[0] = args.w0;
    w_base[1] = UpGemm ? args.w1 : args.w0;
    s_base[0] = args.s0;
    s_base[1] = UpGemm ? args.s1 : args.s0;
  }
  // B column c of the CTA -> (matrix, weight row).
  auto b_source = [&](int column, int& matrix, int& row) {
    if constexpr (UpGemm) {
      matrix = column >= 16 * S::WN;
      row = n0 + column - matrix * 16 * S::WN;
    } else {
      matrix = 0;
      row = n0 + column;
    }
  };

  // ---- per-thread copy plans, fixed over the K stages
  // B: 16-byte chunks c = tid + 512 i (column c / kChunks, part c % kChunks):
  // global source at stage 0 and the E4M3 destination in a B stage (FP4 part
  // p = K block p -> E4M3 chunks 2p, 2p + 1 = dst ^ 16; FP8 part p -> chunk p).
  const uint8_t* b_src[kLoads];
  unsigned b_dst[kLoads];
#pragma unroll
  for (int i = 0; i < kLoads; ++i) {
    const int c = tid + S::kThreads * i;
    const int column = c / kChunks, part = c % kChunks;
    int matrix, row;
    b_source(column, matrix, row);
    b_src[i] = w_base[matrix] + static_cast<std::size_t>(row) * kRowBytes + part * 16;
    b_dst[i] = static_cast<unsigned>(column * 128 + (((Fp4 ? 2 * part : part) ^ (column & 7)) << 4));
  }
  const uint8_t* bs_src = nullptr;  // the column's 4 scale bytes of a stage (tid < BN)
  if (tid < BN) {
    int matrix, row;
    b_source(tid, matrix, row);
    bs_src = s_base[matrix] + static_cast<std::size_t>(Fp4 ? row : row / 32) * kScaleRow;
  }
  __syncthreads();  // rows_s
  // A: chunks c = tid + 512 i (row c / 8, part tid % 8; rows 64 apart), and
  // the row's 4 scales of a stage (tid < BM).
  constexpr int kAIters = (BM * 8 + S::kThreads - 1) / S::kThreads;
  const uint8_t* a_src[kAIters];
  int a_bytes[kAIters];
#pragma unroll
  for (int i = 0; i < kAIters; ++i) {
    const int c = tid + S::kThreads * i;
    const int row = c < BM * 8 ? rows_s[c >> 3] : -1;
    a_src[i] = row >= 0 ? args.a + static_cast<std::size_t>(row) * K + (tid & 7) * 16 : args.a;
    a_bytes[i] = row >= 0 ? 16 : 0;
  }
  const unsigned a_dst = static_cast<unsigned>((tid >> 3) * 128 + (((tid & 7) ^ ((tid >> 3) & 7)) << 4));
  const bool a_scale_thread = tid < BM;
  const int a_scale_row = a_scale_thread ? rows_s[tid] : -1;
  const float* as_src =
      a_scale_row >= 0 ? args.a_scale + static_cast<std::size_t>(a_scale_row) * (K / 32) : args.a_scale;
  const int as_bytes = a_scale_row >= 0 ? 16 : 0;

  const unsigned smem_u = smem_address(smem);
  auto issue_a = [&](int stage, int ring) {
    const unsigned base = smem_u + static_cast<unsigned>(ring * S::kAStage);
#pragma unroll
    for (int i = 0; i < kAIters; ++i)
      if (tid + S::kThreads * i < BM * 8)
        cp_async16(base + a_dst + i * (S::kThreads / 8) * 128, a_src[i] + stage * 128, a_bytes[i]);
    if (a_scale_thread) cp_async16(base + BM * 128 + tid * 16, as_src + stage * 4, as_bytes);
  };

  struct BRegs {
    uint4 v[kLoads];
    unsigned scale;
  };
  auto load_b = [&](int stage, BRegs& r) {
#pragma unroll
    for (int i = 0; i < kLoads; ++i) r.v[i] = load_stream(b_src[i] + stage * (kChunks * 16));
    r.scale = tid < BN ? load_stream32(bs_src + stage * 4) : 0U;
  };
  // The FP4 -> E4M3 tables pinned in registers (not rematerialized per use).
  unsigned table_lo, table_hi;
  asm volatile("mov.b32 %0, 0x3c383000;" : "=r"(table_lo));
  asm volatile("mov.b32 %0, 0x4c484440;" : "=r"(table_hi));
  auto widen = [&](unsigned w, unsigned& lo, unsigned& hi) {
    const unsigned magnitude = w & 0x77777777U;
    const unsigned negative = (w >> 1) & 0x44444444U;
    lo = __byte_perm(table_lo, table_hi, magnitude) | __byte_perm(0U, 0x80808080U, negative);
    hi = __byte_perm(table_lo, table_hi, magnitude >> 16) | __byte_perm(0U, 0x80808080U, negative >> 16);
  };
  // Half h of every chunk into B buffer `buffer` (FP4: E4M3 chunk 2p + h; FP8:
  // the chunks i with i % 2 == h).
  auto store_b_half = [&](const BRegs& r, int buffer, int h) {
    uint8_t* b_stage = smem + S::kBOffset + buffer * S::kBStage;
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      if constexpr (Fp4) {
        uint4 out;
        widen(h ? r.v[i].z : r.v[i].x, out.x, out.y);
        widen(h ? r.v[i].w : r.v[i].y, out.z, out.w);
        *reinterpret_cast<uint4*>(b_stage + (b_dst[i] ^ static_cast<unsigned>(h << 4))) = out;
      } else {
        if (i % 2 == h || (kLoads == 1 && h == 0)) *reinterpret_cast<uint4*>(b_stage + b_dst[i]) = r.v[i];
      }
    }
  };
  auto store_b_scales = [&](const BRegs& r, int buffer) {
    if (tid < BN) {
      float* scales = reinterpret_cast<float*>(smem + S::kBOffset + buffer * S::kBStage + BN * 128);
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) scales[kb * BN + tid] = e8m0_to_float((r.scale >> (8 * kb)) & 255U);
    }
  };

  float acc[MT][4][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0F;

  // ---- prologue: B(0) straight into buffer 0, B(1) / B(2) in the two register
  // sets; A(0), A(1) in flight.
  BRegs set0, set1;
  load_b(0, set0);
  store_b_half(set0, 0, 0);
  store_b_half(set0, 0, 1);
  store_b_scales(set0, 0);
  load_b(1, set0);
  load_b(2, set1);
  issue_a(0, 0);
  cp_async_commit();
  issue_a(1, 1);
  cp_async_commit();

  // ---- fragment addressing (byte offsets inside a stage)
  const int a_row0 = wm * MT * 16;
  const unsigned a_frag = static_cast<unsigned>((a_row0 + (lane & 7) + 8 * ((lane >> 3) & 1)) * 128);
  const int a_hi = lane >> 4, lo7 = lane & 7;
  const int b_matrix = lane >> 3;
  const unsigned b_frag0 = static_cast<unsigned>((b_column<S>(wn, b_matrix >> 1) + lo7) * 128);
  const unsigned b_frag1 = static_cast<unsigned>((b_column<S>(wn, 2 + (b_matrix >> 1)) + lo7) * 128);
  const int b_hi = b_matrix & 1;
  const float* sa_thread = reinterpret_cast<const float*>(smem + BM * 128) + (a_row0 + g) * 4;
  const float* sb_thread =
      reinterpret_cast<const float*>(smem + S::kBOffset + BN * 128) + b_column<S>(wn, 0) + 2 * q;

  // One K stage: the MMAs of `stage` interleaved with storing B(stage + 1)
  // from `regs`, which then load B(stage + 3).
  auto step = [&](int stage, int ring, BRegs& regs) {
    cp_async_wait<S::kRing - 2>();
    __syncthreads();  // A(stage), B(stage) visible; the buffers of stage - 1 are free
    if (stage + 2 < S::kStages) issue_a(stage + 2, ring == 0 ? 2 : ring - 1);
    cp_async_commit();
    const unsigned a_address = smem_u + static_cast<unsigned>(ring * S::kAStage);
    const unsigned b_address = smem_u + static_cast<unsigned>(S::kBOffset + (stage & 1) * S::kBStage);
    const float* sa = sa_thread + ring * (S::kAStage / 4);
    const float* sb = sb_thread + (stage & 1) * (S::kBStage / 4);
    const int next = (stage + 1) & 1;
    const bool store_next = stage + 1 < S::kStages;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      unsigned b[4][2];
      const unsigned b_chunk = static_cast<unsigned>(((2 * kb + b_hi) ^ lo7) << 4);
      {
        unsigned r[4];
        ldsm_x4(r, b_address + b_frag0 + b_chunk);
        b[0][0] = r[0];
        b[0][1] = r[1];
        b[1][0] = r[2];
        b[1][1] = r[3];
        ldsm_x4(r, b_address + b_frag1 + b_chunk);
        b[2][0] = r[0];
        b[2][1] = r[1];
        b[3][0] = r[2];
        b[3][1] = r[3];
      }
      float2 sbv[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        sbv[j] = *reinterpret_cast<const float2*>(sb + kb * BN + (b_column<S>(0, j) - b_column<S>(0, 0)));
      const unsigned a_chunk = static_cast<unsigned>(((2 * kb + a_hi) ^ lo7) << 4);
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        unsigned a[4];
        ldsm_x4(a, a_address + a_frag + i * 16 * 128 + a_chunk);
        const float sa0 = sa[i * 64 + kb];
        const float sa1 = sa[i * 64 + 32 + kb];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float d[4];
          mma_e4m3(d, a, b[j][0], b[j][1]);
          acc[i][j][0] = __fmaf_rn(__fmul_rn(d[0], sa0), sbv[j].x, acc[i][j][0]);
          acc[i][j][1] = __fmaf_rn(__fmul_rn(d[1], sa0), sbv[j].y, acc[i][j][1]);
          acc[i][j][2] = __fmaf_rn(__fmul_rn(d[2], sa1), sbv[j].x, acc[i][j][2]);
          acc[i][j][3] = __fmaf_rn(__fmul_rn(d[3], sa1), sbv[j].y, acc[i][j][3]);
        }
      }
      if (store_next) {
        if (kb == 0) store_b_half(regs, next, 0);
        if (kb == 1) store_b_half(regs, next, 1);
        if (kb == 2) store_b_scales(regs, next);
      }
      if (kb == 3 && stage + 3 < S::kStages) load_b(stage + 3, regs);
    }
  };
  static_assert(S::kStages % 2 == 0 && S::kRing == 3);
  int ring = 0;
  for (int stage = 0; stage < S::kStages; stage += 2) {
    step(stage, ring, set0);
    ring = ring == 2 ? 0 : ring + 1;
    step(stage + 1, ring, set1);
    ring = ring == 2 ? 0 : ring + 1;
  }
  cp_async_wait<0>();
  __syncthreads();  // A / B buffers are free for the epilogue staging

  if constexpr (UpGemm) {
    // ---- gate (tiles 0, 1) / up (tiles 2, 3) -> (weighted) SwiGLU -> BF16 h tile
    uint8_t* h_tile = smem;
#pragma unroll
    for (int i = 0; i < MT; ++i) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int r = a_row0 + 16 * i + g + 8 * half;
        const int p = p0 + r;
        if (p >= p1) continue;
        const float weight = args.pair_weight != nullptr ? args.pair_weight[p] : 1.0F;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          float h[2];
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            const float gate = bf16_round(acc[i][jj][2 * half + c]);
            const float up = bf16_round(acc[i][jj + 2][2 * half + c]);
            h[c] = args.pair_weight != nullptr ? weighted_swiglu(gate, up, weight) : plain_swiglu(gate, up);
          }
          const int column = 16 * wn + 8 * jj + 2 * q;  // within the CTA's gate columns
          const unsigned packed = bf16_pair(h[0], h[1]);
          *reinterpret_cast<unsigned*>(h_tile + r * S::kStagePitch + column * 2) = packed;
          const std::size_t o = static_cast<std::size_t>(p) * kInter + n0 + column;  // debug: absolute pair
          if (args.debug_gate != nullptr)
            *reinterpret_cast<unsigned*>(args.debug_gate + o) =
                bf16_pair(acc[i][jj][2 * half], acc[i][jj][2 * half + 1]);
          if (args.debug_up != nullptr)
            *reinterpret_cast<unsigned*>(args.debug_up + o) =
                bf16_pair(acc[i][jj + 2][2 * half], acc[i][jj + 2][2 * half + 1]);
          if (args.debug_h != nullptr) *reinterpret_cast<unsigned*>(args.debug_h + o) = packed;
        }
      }
    }
    __syncthreads();
    if (args.h_bf16 != nullptr) {  // column split: BF16 SwiGLU rows, quantized after the gather
      const int rows = p1 - p0;
      constexpr int kChunks = S::kOutColumns / 8;  // 16-byte chunks per row
      for (int c = tid; c < rows * kChunks; c += S::kThreads) {
        const int r = c / kChunks, part = c % kChunks;
        *reinterpret_cast<uint4*>(args.h_bf16 + static_cast<std::size_t>(h0 + r) * args.h_stride + n0 + part * 8) =
            *reinterpret_cast<const uint4*>(h_tile + r * S::kStagePitch + part * 16);
      }
      return;
    }
    // ---- act_quant of the 32-wide blocks: 8 lanes per block, 4 blocks per warp
    constexpr int kBlocks = S::kOutColumns / 32;
    const int tasks = (p1 - p0) * kBlocks;
    for (int base_task = warp * 4; base_task < BM * kBlocks; base_task += S::kWarps * 4) {
      const int task = base_task + (lane >> 3);
      const int r = task / kBlocks, b = task % kBlocks, quarter = lane & 7;
      uint2 raw = make_uint2(0U, 0U);
      if (task < tasks)
        raw = *reinterpret_cast<const uint2*>(h_tile + r * S::kStagePitch + (32 * b + 4 * quarter) * 2);
      const float v[4]{bf16_bits_to_float(raw.x & 0xffffU), bf16_bits_to_float(raw.x >> 16),
                       bf16_bits_to_float(raw.y & 0xffffU), bf16_bits_to_float(raw.y >> 16)};
      unsigned byte;
      float scale_float;
      const unsigned word = act_quant4(v, byte, scale_float);
      if (task < tasks) {
        const std::size_t row = static_cast<std::size_t>(h0 + r);
        const std::size_t h_row = args.h_row_bytes != 0 ? static_cast<std::size_t>(args.h_row_bytes) : kInter;
        const std::size_t scale_row =
            args.h_scale_row != 0 ? static_cast<std::size_t>(args.h_scale_row) : kInter / 32;
        *reinterpret_cast<unsigned*>(args.h + row * h_row + n0 + 32 * b + 4 * quarter) = word;
        if (quarter == 0) args.h_scale[row * scale_row + n0 / 32 + b] = scale_float;
      }
    }
  } else {
    // ---- BF16 down outputs, staged for 16-byte row stores
    uint8_t* tile = smem;
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int r = a_row0 + 16 * i + g + 8 * half;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          *reinterpret_cast<unsigned*>(tile + r * S::kStagePitch + (b_column<S>(wn, j) + 2 * q) * 2) =
              bf16_pair(acc[i][j][2 * half], acc[i][j][2 * half + 1]);
      }
    __syncthreads();
    const int rows = p1 - p0;
    constexpr int kChunks = BN / 8;  // 16-byte chunks per row
    for (int c = tid; c < rows * kChunks; c += S::kThreads) {
      const int r = c / kChunks, part = c % kChunks;
      const uint4 v = *reinterpret_cast<const uint4*>(tile + r * S::kStagePitch + part * 16);
      const int pair = p0 + r;
      const int row = args.out_ring != 0 ? pair % args.out_ring : pair;
      const std::size_t stride = args.out_stride != 0 ? static_cast<std::size_t>(args.out_stride) : kHidden;
      *reinterpret_cast<uint4*>(args.out + static_cast<std::size_t>(row) * stride + n0 + part * 8) = v;
    }
  }
}

// ------------------------------------------------------------------ small-M rows path
// Layers whose owned Experts hold <= 16 pairs each (verify spans, tiny prefill
// turns) and shared Experts of <= 16 rows run these kernels instead of the
// grouped GEMM. Schedule of the decode twins (fp4_gemv_m1.cu warp_columns,
// fp8_gemv_m1.cu): one warp owns 8 output columns over the whole K, streams its
// 8 weight rows into registers two 8-block steps ahead and transposes them
// through a private 2-slot shared buffer. The piece's r <= R pairs sit in MMA A
// rows 0..r-1 (row g: a0 / a2, row g + 8: a1 / a3; rows beyond r are zero), the
// rows the twins leave zero. An MMA output element depends only on its own A
// row and B column (slot invariance probed on GB10), so every element sees the
// twin's products in the same k slots and the same chain
// acc = FFMA(FMUL(C, sa), sb, acc), K blocks ascending, then BF16 RN. A rows
// are staged CTA-wide one step at a time (3-step cp.async ring). Up: 8 warps =
// 32 gate + 32 up columns, then the grouped epilogue's arithmetic (BF16 gate /
// up, (weighted) SwiGLU, BF16, act_quant of the 32-wide block). Down: 4 warps
// = 32 output columns, BF16 into the ring slot (routed) or the row (shared).
constexpr int kRowsStepKb = 8;  // K blocks per step
constexpr int kRowsRing = 3;    // A steps in flight
constexpr int kSmallPairs = 16;  // most pairs of one Expert (piece) on this path

template <int K, bool Fp4, bool Up, int R>
struct RowsShape {
  static_assert(R == 8 || R == 16);
  static constexpr int kWarps = Up ? 8 : 4;
  static constexpr int kThreads = kWarps * 32;
  static constexpr int kSteps = K / (32 * kRowsStepKb);
  static constexpr int kTiles = (Up ? kInter : kHidden) / 32;  // CTAs per piece
  static constexpr int kARow = 32 * kRowsStepKb + 16;          // bytes per A row and step (+16 pad)
  static constexpr int kASlot = R * kARow;
  static constexpr int kSStride = 12;                          // floats per A scale row (8 used)
  static constexpr int kSSlot = R * kSStride * 4;
  static constexpr int kWRow = (Fp4 ? 16 : 32) * kRowsStepKb + 16;  // weight bytes per row and step (+16)
  static constexpr int kWSlot = 8 * kWRow;
  static constexpr int kWarpBytes = 2 * kWSlot + (Fp4 ? 64 * 4 : 0);  // FP4: + converted weight scales
  static constexpr int kSOffset = kRowsRing * kASlot;
  static constexpr int kWOffset = kSOffset + kRowsRing * kSSlot;
  static constexpr int kBScaleOffset = kWOffset + kWarps * kWarpBytes;  // FP8: [Up ? 2 : 1][K / 32] floats
  static constexpr int kRowsOffset = kBScaleOffset + (Fp4 ? 0 : (Up ? 2 : 1) * (K / 32) * 4);
  static constexpr int kSmemBytes = kRowsOffset + R * 4;
  static_assert(!Up || 2 * R * 32 * 4 <= kSOffset, "gate / up staging over the A ring");
  static_assert(K % (32 * kRowsStepKb) == 0 && kSteps >= 2 && kSOffset % 16 == 0 && kWOffset % 16 == 0);
  static_assert(kSmemBytes <= 101376, "shared memory");
};

template <int K, bool Fp4, bool Up, int R>
__global__ void __launch_bounds__(RowsShape<K, Fp4, Up, R>::kThreads)
    rows_gemm_kernel(const __grid_constant__ GemmArgs args, const __grid_constant__ Wave wave) {
  using S = RowsShape<K, Fp4, Up, R>;
  extern __shared__ __align__(1024) uint8_t smem[];  // as ffn_gemm_kernel (one declaration per TU)
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int group = lane >> 2, quad = lane & 3;
  const int tiles = args.n_columns != 0 ? args.n_columns / 32 : S::kTiles;  // CTAs per piece
  const int piece = static_cast<int>(blockIdx.x) / tiles;
  const int col0 = (static_cast<int>(blockIdx.x) % tiles) * 32;
  const int p0 = wave.pair_begin[piece];
  const int rows = wave.pair_end[piece] - p0;  // 1..R
  const int h0 = wave.h_begin[piece];
  int32_t* a_rows = reinterpret_cast<int32_t*>(smem + S::kRowsOffset);
  if (tid < R)
    a_rows[tid] = tid < rows ? (args.a_row != nullptr ? args.a_row[p0 + tid] : args.a_local ? h0 + tid : p0 + tid)
                             : -1;
  // This warp's 8 columns of one matrix (up: warps 0-3 gate, 4-7 up).
  const int matrix = Up ? warp >> 2 : 0;
  const int column0 = col0 + 8 * (Up ? (warp & 3) : warp);
  const uint8_t* weights;
  const uint8_t* weight_scales;
  if constexpr (Fp4) {
    const uint8_t* block = wave.block[piece];
    weights = block + args.fp4_views[Up ? (matrix != 0 ? 4 : 0) : 2];
    weight_scales = block + args.fp4_views[Up ? (matrix != 0 ? 5 : 1) : 3];
  } else {
    weights = matrix != 0 ? args.w1 : args.w0;
    weight_scales = matrix != 0 ? args.s1 : args.s0;
  }
  float* b_scale = reinterpret_cast<float*>(smem + S::kBScaleOffset);  // FP8: the CTA's 32-column group(s)
  if constexpr (!Fp4) {
    for (int i = tid; i < (Up ? 2 : 1) * (K / 32); i += S::kThreads) {
      const int m = i / (K / 32), kb = i % (K / 32);
      b_scale[i] = e8m0_to_float(__ldg((m != 0 ? args.s1 : args.s0) + static_cast<std::size_t>(col0 / 32) * (K / 32) + kb));
    }
  }
  __syncthreads();  // a_rows, FP8 weight scales

  // ---- A: the piece's rows, one step (8 K blocks: 256 B + 8 scales) per ring slot
  auto issue_a = [&](int step) {
    uint8_t* a_slot = smem + (step % kRowsRing) * S::kASlot;
    float* s_slot = reinterpret_cast<float*>(smem + S::kSOffset + (step % kRowsRing) * S::kSSlot);
    constexpr int kAChunks = R * 16, kSChunks = R * 2;
    for (int c = tid; c < kAChunks + kSChunks; c += S::kThreads) {
      if (c < kAChunks) {
        const int r = c >> 4, part = c & 15, row = a_rows[r];
        const uint8_t* source = row >= 0 ? args.a + static_cast<std::size_t>(row) * K + step * 256 + part * 16 : args.a;
        cp_async16(smem_address(a_slot + r * S::kARow + part * 16), source, row >= 0 ? 16 : 0);
      } else {
        const int r = (c - kAChunks) >> 1, half = (c - kAChunks) & 1, row = a_rows[r];
        const float* source =
            row >= 0 ? args.a_scale + static_cast<std::size_t>(row) * (K / 32) + step * 8 + half * 4 : args.a_scale;
        cp_async16(smem_address(s_slot + r * S::kSStride + half * 4), source, row >= 0 ? 16 : 0);
      }
    }
  };

  // ---- weights: the twins' per-warp streaming (two steps ahead in registers)
  uint8_t* warp_buffer = smem + S::kWOffset + warp * S::kWarpBytes;
  struct Step {
    uint4 v[Fp4 ? 2 : 4];
    unsigned s[2];
  };
  auto load_w = [&](int step) {
    Step x{};
    if constexpr (Fp4) {  // 16 B chunk lane % 8 of rows lane / 8 and 4 + lane / 8; scales (row, kb lane % 8)
      const uint8_t* b = weights + static_cast<std::size_t>(column0 + (lane >> 3)) * (K / 2) + (lane & 7) * 16 + step * 128;
      x.v[0] = load_stream(b);
      x.v[1] = load_stream(b + 4 * (K / 2));
      const uint8_t* s = weight_scales + static_cast<std::size_t>(column0 + (lane >> 3)) * (K / 32) + (lane & 7) + step * 8;
      x.s[0] = __ldg(s);
      x.s[1] = __ldg(s + 4 * (K / 32));
    } else {  // 8 rows x 256 B: chunk lane + 32 i = (row c / 16, part c % 16)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int c = lane + 32 * i;
        x.v[i] = load_stream(weights + static_cast<std::size_t>(column0 + (c >> 4)) * K + step * 256 + (c & 15) * 16);
      }
    }
    return x;
  };
  auto store_w = [&](const Step& x, int step) {
    uint8_t* slot = warp_buffer + (step & 1) * S::kWSlot;
    if constexpr (Fp4) {
      const int copy_row = lane >> 3, chunk = lane & 7;
      *reinterpret_cast<uint4*>(slot + copy_row * S::kWRow + chunk * 16) = x.v[0];
      *reinterpret_cast<uint4*>(slot + (copy_row + 4) * S::kWRow + chunk * 16) = x.v[1];
      // Scale of (row v / 8, kb v % 8) for v = lane (+32) -> layout quad, kb, row parity.
      float* scratch = reinterpret_cast<float*>(warp_buffer + 2 * S::kWSlot);
      scratch[(copy_row >> 1) * 16 + chunk * 2 + (copy_row & 1)] = e8m0_to_float(x.s[0]);
      scratch[((copy_row + 4) >> 1) * 16 + chunk * 2 + (copy_row & 1)] = e8m0_to_float(x.s[1]);
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int c = lane + 32 * i;
        *reinterpret_cast<uint4*>(slot + (c >> 4) * S::kWRow + (c & 15) * 16) = x.v[i];
      }
    }
  };

  issue_a(0);
  cp_async_commit();
  issue_a(1);
  cp_async_commit();
  Step current = load_w(0), ahead = load_w(1);
  float acc[4]{};  // row g: columns 2q, 2q + 1; row g + 8: the same
  const int b_read = group * S::kWRow + 4 * (quad >> 1);  // FP4 fragment unit pair
  const unsigned halves = (quad & 1) != 0 ? 0x7632U : 0x5410U;
  for (int step = 0; step < S::kSteps; ++step) {
    cp_async_wait<1>();  // A step `step` (this thread's copies)
    __syncthreads();     // ... every thread's; A slot (step - 1) % 3 and weight slot step & 1 are free
    if (step + 2 < S::kSteps) issue_a(step + 2);
    cp_async_commit();
    store_w(current, step);
    current = ahead;
    if (step + 2 < S::kSteps) ahead = load_w(step + 2);
    __syncwarp();  // the step's weights (and FP4 scales) are visible to the warp
    const uint8_t* a_slot = smem + (step % kRowsRing) * S::kASlot;
    const float* s_slot = reinterpret_cast<const float*>(smem + S::kSOffset + (step % kRowsRing) * S::kSSlot);
    const uint8_t* w_slot = warp_buffer + (step & 1) * S::kWSlot;
    const auto* a_low = reinterpret_cast<const unsigned*>(a_slot + group * S::kARow);
    const float* sa_low = s_slot + group * S::kSStride;
    float scale_b0[kRowsStepKb]{}, scale_b1[kRowsStepKb]{};
    if constexpr (Fp4) {
      const float* scratch = reinterpret_cast<const float*>(warp_buffer + 2 * S::kWSlot);
      float4 sb[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) sb[i] = reinterpret_cast<const float4*>(scratch)[quad * 4 + i];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        scale_b0[2 * i] = sb[i].x;
        scale_b0[2 * i + 1] = sb[i].z;
        scale_b1[2 * i] = sb[i].y;
        scale_b1[2 * i + 1] = sb[i].w;
      }
    } else {
#pragma unroll
      for (int kb = 0; kb < kRowsStepKb; ++kb)
        scale_b0[kb] = scale_b1[kb] = b_scale[matrix * (K / 32) + step * kRowsStepKb + kb];
    }
#pragma unroll
    for (int kb = 0; kb < kRowsStepKb; ++kb) {
      unsigned a[4]{a_low[kb * 8 + quad], 0U, a_low[kb * 8 + 4 + quad], 0U};
      if constexpr (R == 16) {
        const auto* a_high = reinterpret_cast<const unsigned*>(a_slot + (group + 8) * S::kARow);
        a[1] = a_high[kb * 8 + quad];
        a[3] = a_high[kb * 8 + 4 + quad];
      }
      unsigned b0, b1;
      if constexpr (Fp4) {
        const unsigned first = *reinterpret_cast<const unsigned*>(w_slot + b_read + kb * 16);
        const unsigned second = *reinterpret_cast<const unsigned*>(w_slot + b_read + kb * 16 + 8);
        fp4x8_to_e4m3(__byte_perm(first, second, halves), b0, b1);
      } else {
        const auto* b_row = reinterpret_cast<const unsigned*>(w_slot + group * S::kWRow);
        b0 = b_row[kb * 8 + quad];
        b1 = b_row[kb * 8 + 4 + quad];
      }
      float d[4];
      mma_e4m3(d, a, b0, b1);
      const float sa = sa_low[kb];
      acc[0] = __fmaf_rn(__fmul_rn(d[0], sa), scale_b0[kb], acc[0]);
      acc[1] = __fmaf_rn(__fmul_rn(d[1], sa), scale_b1[kb], acc[1]);
      if constexpr (R == 16) {
        const float sa_high = s_slot[(group + 8) * S::kSStride + kb];
        acc[2] = __fmaf_rn(__fmul_rn(d[2], sa_high), scale_b0[kb], acc[2]);
        acc[3] = __fmaf_rn(__fmul_rn(d[3], sa_high), scale_b1[kb], acc[3]);
      }
    }
  }
  cp_async_wait<0>();
  __syncthreads();  // every warp is done with the A ring (the up epilogue stages over it)

  if constexpr (Up) {
    // ---- BF16 gate / up [2][R][32] -> (weighted) SwiGLU -> BF16 -> act_quant per row
    float* stage = reinterpret_cast<float*>(smem);
    const int column = 8 * (warp & 3) + 2 * quad;
    if (group < rows) {
      stage[(matrix * R + group) * 32 + column] = bf16_round(acc[0]);
      stage[(matrix * R + group) * 32 + column + 1] = bf16_round(acc[1]);
    }
    if constexpr (R == 16) {
      if (group + 8 < rows) {
        stage[(matrix * R + group + 8) * 32 + column] = bf16_round(acc[2]);
        stage[(matrix * R + group + 8) * 32 + column + 1] = bf16_round(acc[3]);
      }
    }
    __syncthreads();
    if (tid < R * 8) {  // whole warps: 8 lanes = one row's 32-wide block (act_quant4 shuffles inside them)
      const int r = tid >> 3, quarter = tid & 7;
      const bool valid = r < rows;
      const int p = p0 + r;
      const float weight = valid && args.pair_weight != nullptr ? args.pair_weight[p] : 1.0F;
      float gate[4]{}, up[4]{}, v[4]{};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        gate[c] = stage[r * 32 + 4 * quarter + c];
        up[c] = stage[(R + r) * 32 + 4 * quarter + c];
        v[c] = bf16_round(args.pair_weight != nullptr ? weighted_swiglu(gate[c], up[c], weight)
                                                      : plain_swiglu(gate[c], up[c]));
      }
      if (args.h_bf16 != nullptr) {  // column split: BF16 SwiGLU rows, quantized after the gather
        if (valid) {
          uint16_t* out = args.h_bf16 + static_cast<std::size_t>(h0 + r) * args.h_stride + col0 + 4 * quarter;
          *reinterpret_cast<unsigned*>(out) = bf16_pair(v[0], v[1]);
          *reinterpret_cast<unsigned*>(out + 2) = bf16_pair(v[2], v[3]);
        }
        return;
      }
      unsigned byte;
      float scale_float;
      const unsigned word = act_quant4(v, byte, scale_float);
      if (valid) {
        const std::size_t h_row = static_cast<std::size_t>(h0 + r);
        const std::size_t row_bytes = args.h_row_bytes != 0 ? static_cast<std::size_t>(args.h_row_bytes) : kInter;
        const std::size_t scale_row =
            args.h_scale_row != 0 ? static_cast<std::size_t>(args.h_scale_row) : kInter / 32;
        *reinterpret_cast<unsigned*>(args.h + h_row * row_bytes + col0 + 4 * quarter) = word;
        if (quarter == 0) args.h_scale[h_row * scale_row + col0 / 32] = scale_float;
        const std::size_t o = static_cast<std::size_t>(p) * kInter + col0 + 4 * quarter;  // debug: absolute pair
        auto bits = [](float a, float b) { return (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xffff0000U); };
        if (args.debug_gate != nullptr) {
          *reinterpret_cast<unsigned*>(args.debug_gate + o) = bits(gate[0], gate[1]);
          *reinterpret_cast<unsigned*>(args.debug_gate + o + 2) = bits(gate[2], gate[3]);
        }
        if (args.debug_up != nullptr) {
          *reinterpret_cast<unsigned*>(args.debug_up + o) = bits(up[0], up[1]);
          *reinterpret_cast<unsigned*>(args.debug_up + o + 2) = bits(up[2], up[3]);
        }
        if (args.debug_h != nullptr) {
          *reinterpret_cast<unsigned*>(args.debug_h + o) = bits(v[0], v[1]);
          *reinterpret_cast<unsigned*>(args.debug_h + o + 2) = bits(v[2], v[3]);
        }
      }
    }
  } else {
    // ---- BF16 outputs of rows g and g + 8, columns 2q, 2q + 1
    const int column = column0 + 2 * quad;
    const std::size_t stride = args.out_stride != 0 ? static_cast<std::size_t>(args.out_stride) : kHidden;
    auto out_row = [&](int r) {
      const int p = p0 + r;
      return static_cast<std::size_t>(args.out_ring != 0 ? p % args.out_ring : p);
    };
    if (group < rows)
      *reinterpret_cast<unsigned*>(args.out + out_row(group) * stride + column) = bf16_pair(acc[0], acc[1]);
    if constexpr (R == 16) {
      if (group + 8 < rows)
        *reinterpret_cast<unsigned*>(args.out + out_row(group + 8) * stride + column) = bf16_pair(acc[2], acc[3]);
    }
  }
}

// ------------------------------------------------------------------ combine / finish
// Pairs [pair0, pair_end) = the next owned Experts in ascending id whose pair
// outputs are all in the ring (slot = pair % ring). Per row (its first pair in
// the range leads): y = (first owned route ? +0 : y) + the range's BF16 pair
// outputs in ascending Expert id -- the decode's order however the Experts
// arrived and were launched.
__global__ void __launch_bounds__(320) combine_kernel(const int32_t* __restrict__ pair_row,
                                                      const int32_t* __restrict__ pair_rank,
                                                      const int32_t* __restrict__ row_pair,
                                                      const int32_t* __restrict__ row_count,
                                                      const uint16_t* __restrict__ pair_out, int ring,
                                                      int pair0, int pair_end, float* __restrict__ y) {
  const int p = pair0 + static_cast<int>(blockIdx.x);
  const int row = pair_row[p], rank = pair_rank[p];
  if (rank > 0 && row_pair[row * kTopK + rank - 1] >= pair0) return;
  const int column = 16 * static_cast<int>(threadIdx.x);
  float* target = y + static_cast<std::size_t>(row) * kHidden + column;
  float acc[16];
  if (rank == 0) {
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0F;
  } else {
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
      const float4 v = *reinterpret_cast<const float4*>(target + i);
      acc[i] = v.x;
      acc[i + 1] = v.y;
      acc[i + 2] = v.z;
      acc[i + 3] = v.w;
    }
  }
  const int count = row_count[row];
  for (int j = rank; j < count; ++j) {
    const int pair = row_pair[row * kTopK + j];
    if (pair >= pair_end) break;
    const uint16_t* source = pair_out + static_cast<std::size_t>(pair % ring) * kHidden + column;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 v = *reinterpret_cast<const uint4*>(source + 8 * h);
      const unsigned words[4]{v.x, v.y, v.z, v.w};
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        acc[8 * h + 2 * w] = __fadd_rn(acc[8 * h + 2 * w], bf16_bits_to_float(words[w] & 0xffffU));
        acc[8 * h + 2 * w + 1] = __fadd_rn(acc[8 * h + 2 * w + 1], bf16_bits_to_float(words[w] >> 16));
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 16; i += 4)
    *reinterpret_cast<float4*>(target + i) = make_float4(acc[i], acc[i + 1], acc[i + 2], acc[i + 3]);
}

// Rows without an owned route: the decode's memset (+0).
__global__ void __launch_bounds__(320) zero_rows_kernel(const int32_t* __restrict__ row_count,
                                                        float* __restrict__ y) {
  const int row = static_cast<int>(blockIdx.x);
  if (row_count[row] != 0) return;
  float4* target = reinterpret_cast<float4*>(y + static_cast<std::size_t>(row) * kHidden) + 4 * threadIdx.x;
#pragma unroll
  for (int i = 0; i < 4; ++i) target[i] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
}

// ---- column split ----------------------------------------------------------
// The routed groups of a column split: group g holds the pairs of Experts in
// [g 384 / world, (g + 1) 384 / world); pairs are numbered by (Expert, row),
// so group g's pairs are [first[g], first[g + 1]) (first[0] = 0, first[world]
// = the layer's pairs). Group g's sums of this rank's columns live in y slot
// (rank + g) % world ([world][rows][part]); slot rank (group 0) ends as the
// folded result, the other slots receive the peers' parts at the gather.
struct ColsplitGroups {
  int first[5];
  int world, rank, rows, part;  // part: output columns per rank (5120 / world)
};

__device__ __forceinline__ float* group_slot(float* y, const ColsplitGroups& g, int group) {
  return y + static_cast<std::size_t>((g.rank + group) % g.world) * g.rows * g.part;
}

// starts[g]: the row's first pair index (in its ascending list) of group g;
// starts[world] = count.
__device__ __forceinline__ void row_group_starts(const int32_t* __restrict__ row_pair, int row, int count,
                                                 const ColsplitGroups& g, int* starts) {
  for (int k = 0; k < g.world; ++k) {
    int below = 0;
    for (int j = 0; j < count; ++j) below += row_pair[row * kTopK + j] < g.first[k] ? 1 : 0;
    starts[k] = below;
  }
  starts[g.world] = count;
}

// Rank-major gathered SwiGLU parts -> full rows: row[pair][i] is rank
// up_rank_of(i)'s column i - up_begin of that pair (stride up_stride per part
// row; 8-column words never straddle a rank's 128-row tiles), BF16 bits
// copied unchanged.
__global__ void __launch_bounds__(288) colsplit_rows_kernel(const uint4* __restrict__ parts, int pairs, int world,
                                                            uint4* __restrict__ rows) {
  namespace n = mirage::backends::deepseek_v41_ffn::colsplit_n;
  const int pair = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
  const std::size_t i = static_cast<std::size_t>(t) * 8;
  const auto r = n::up_rank_of(static_cast<std::uint32_t>(world), i);
  const std::size_t at = (static_cast<std::size_t>(r) * pairs + pair) * n::up_stride(static_cast<std::uint32_t>(world)) +
                         (i - n::up_begin(static_cast<std::uint32_t>(world), r));
  rows[static_cast<std::size_t>(pair) * 288 + t] = parts[at / 8];
}

// The EP combine with the owners' group sums kept apart: per row (its first
// pair in [pair0, pair_end) leads), over this rank's part columns, G_g = (+0
// at the row's first pair of group g, else G_g) + its pair outputs in group g,
// each in ascending Expert id: the decode owner subsets' own orders, whatever
// the waves' slicing.
__global__ void __launch_bounds__(320) colsplit_combine_kernel(const int32_t* __restrict__ pair_row,
                                                               const int32_t* __restrict__ pair_rank,
                                                               const int32_t* __restrict__ row_pair,
                                                               const int32_t* __restrict__ row_count,
                                                               const uint16_t* __restrict__ pair_out, int ring,
                                                               int pair0, int pair_end, ColsplitGroups groups,
                                                               float* __restrict__ y) {
  const int p = pair0 + static_cast<int>(blockIdx.x);
  const int row = pair_row[p], rank = pair_rank[p];
  if (rank > 0 && row_pair[row * kTopK + rank - 1] >= pair0) return;
  const int column = 8 * static_cast<int>(threadIdx.x);
  if (column >= groups.part) return;
  const int count = row_count[row];
  int starts[5];
  row_group_starts(row_pair, row, count, groups, starts);
  int group = 0;
  while (rank >= starts[group + 1]) ++group;
  float* target = group_slot(y, groups, group) + static_cast<std::size_t>(row) * groups.part + column;
  float acc[8];
  if (rank == starts[group]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0F;
  } else {
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
      const float4 v = *reinterpret_cast<const float4*>(target + i);
      acc[i] = v.x;
      acc[i + 1] = v.y;
      acc[i + 2] = v.z;
      acc[i + 3] = v.w;
    }
  }
  for (int j = rank; j < count; ++j) {
    const int pair = row_pair[row * kTopK + j];
    if (pair >= pair_end) break;
    while (j >= starts[group + 1]) {  // group complete: the next one starts at +0
#pragma unroll
      for (int i = 0; i < 8; i += 4)
        *reinterpret_cast<float4*>(target + i) = make_float4(acc[i], acc[i + 1], acc[i + 2], acc[i + 3]);
      ++group;
      target = group_slot(y, groups, group) + static_cast<std::size_t>(row) * groups.part + column;
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.0F;
    }
    const uint4 v =
        *reinterpret_cast<const uint4*>(pair_out + static_cast<std::size_t>(pair % ring) * groups.part + column);
    const unsigned words[4]{v.x, v.y, v.z, v.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      acc[2 * w] = __fadd_rn(acc[2 * w], bf16_bits_to_float(words[w] & 0xffffU));
      acc[2 * w + 1] = __fadd_rn(acc[2 * w + 1], bf16_bits_to_float(words[w] >> 16));
    }
  }
#pragma unroll
  for (int i = 0; i < 8; i += 4)
    *reinterpret_cast<float4*>(target + i) = make_float4(acc[i], acc[i + 1], acc[i + 2], acc[i + 3]);
}

// A row without a pair in group g never writes G_g: the decode owner's
// memset (+0) of that subset.
__global__ void __launch_bounds__(320) colsplit_zero_kernel(const int32_t* __restrict__ row_pair,
                                                            const int32_t* __restrict__ row_count,
                                                            ColsplitGroups groups, float* __restrict__ y) {
  const int row = static_cast<int>(blockIdx.x);
  const int column = 8 * static_cast<int>(threadIdx.x);
  if (column >= groups.part) return;
  const int count = row_count[row];
  int starts[5];
  row_group_starts(row_pair, row, count, groups, starts);
  const float4 zero = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  for (int g = 0; g < groups.world; ++g) {
    if (starts[g] != starts[g + 1]) continue;
    float* at = group_slot(y, groups, g) + static_cast<std::size_t>(row) * groups.part + column;
    *reinterpret_cast<float4*>(at) = zero;
    *reinterpret_cast<float4*>(at + 4) = zero;
  }
}

// Slot rank = fl(..fl(G_0 + G_1) .. + G_{world-1}) over this rank's part: the
// official reduction of the owners' partials (world 2: the EP2 FP32
// all-reduce y_A + y_B, one round-to-nearest add).
__global__ void __launch_bounds__(256) colsplit_fold_kernel(float* __restrict__ y, ColsplitGroups groups,
                                                            long long count) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float* own = group_slot(y, groups, 0);
  float sum = own[i];
  for (int g = 1; g < groups.world; ++g) sum = __fadd_rn(sum, group_slot(y, groups, g)[i]);
  own[i] = sum;
}

// MXFP4 colsplit4: act_quant (act_quant4, the up epilogue's 1x32 quant) of
// every pair's full 2304-element SwiGLU row read from the gathered rank-major
// parts [4][pairs][640] (a 32-wide block never straddles ranks: their columns
// are whole 128-row tiles): h E4M3 [pairs][2304] and h_scale [pairs][72].
__global__ void __launch_bounds__(256) mx_colsplit_quant_kernel(const uint16_t* __restrict__ parts, int pairs,
                                                                uint8_t* __restrict__ h, float* __restrict__ h_scale) {
  namespace n = mirage::backends::deepseek_v41_ffn::colsplit_n;
  const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool active = index < static_cast<long long>(pairs) * (kInter / 4);
  const int pair = active ? static_cast<int>(index / (kInter / 4)) : 0;
  const int quad = active ? static_cast<int>(index % (kInter / 4)) : 0;
  const std::size_t column = static_cast<std::size_t>(quad) * 4;
  const auto r = n::up_rank_of(4, column);
  uint2 raw = make_uint2(0U, 0U);
  if (active)
    raw = *reinterpret_cast<const uint2*>(parts + (static_cast<std::size_t>(r) * pairs + pair) * n::up_stride(4) +
                                          (column - n::up_begin(4, r)));
  const float v[4]{bf16_bits_to_float(raw.x & 0xffffU), bf16_bits_to_float(raw.x >> 16),
                   bf16_bits_to_float(raw.y & 0xffffU), bf16_bits_to_float(raw.y >> 16)};
  unsigned byte;
  float scale_float;
  const unsigned word = act_quant4(v, byte, scale_float);  // whole warp (shuffles)
  if (!active) return;
  *reinterpret_cast<unsigned*>(h + static_cast<std::size_t>(pair) * kInter + column) = word;
  if ((quad & 7) == 0) h_scale[static_cast<std::size_t>(pair) * (kInter / 32) + quad / 8] = scale_float;
}

// P1 E4M3 parts (mirage_v41_prefill_ffn_parts_fp8): each rank quantizes its
// own SwiGLU columns in the up epilogue (a 32-wide block never straddles
// ranks, so act_quant4 sees the same 32 BF16 values as
// mx_colsplit_quant_kernel) into its slot of [4][pairs][kMxPart]: E4M3 [640]
// then the float scales [20] (ranks 2 / 3: 512 and 16). After the gather the
// full h rows are rebuilt byte for byte.
constexpr int kMxPart = 640 + 20 * 4;  // 720
static_assert(kMxPart % 16 == 0);
__global__ void __launch_bounds__(256) mx_parts_unpack_kernel(const uint8_t* __restrict__ parts, int pairs,
                                                              uint8_t* __restrict__ h, float* __restrict__ h_scale) {
  namespace n = mirage::backends::deepseek_v41_ffn::colsplit_n;
  const int pair = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
  if (t < 144) {  // 16-byte E4M3 chunks of the 2304 columns (128-column tiles never straddle ranks)
    const std::size_t column = static_cast<std::size_t>(t) * 16;
    const auto r = n::up_rank_of(4, column);
    const auto* src = parts + (static_cast<std::size_t>(r) * pairs + pair) * kMxPart + (column - n::up_begin(4, r));
    *reinterpret_cast<uint4*>(h + static_cast<std::size_t>(pair) * kInter + column) =
        *reinterpret_cast<const uint4*>(src);
  } else if (t < 216) {  // the 72 block scales
    const std::size_t block = static_cast<std::size_t>(t - 144), column = block * 32;
    const auto r = n::up_rank_of(4, column);
    const auto* scales =
        reinterpret_cast<const float*>(parts + (static_cast<std::size_t>(r) * pairs + pair) * kMxPart + 640);
    h_scale[static_cast<std::size_t>(pair) * (kInter / 32) + block] = scales[(column - n::up_begin(4, r)) / 32];
  }
}
// Parts of skipped Experts' pairs: act_quant of a +0 block (E4M3 +0, the
// clamped amax's scale), as the BF16 path's +0 parts quantize after the gather.
__global__ void __launch_bounds__(256) mx_parts_zero_kernel(uint8_t* __restrict__ mine, int width) {
  const int pair = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
  const float zero[4]{0.0F, 0.0F, 0.0F, 0.0F};
  unsigned byte;
  float scale_float;
  const unsigned word = act_quant4(zero, byte, scale_float);  // whole warp (shuffles)
  uint8_t* row = mine + static_cast<std::size_t>(pair) * kMxPart;
  for (int c = t; c < width / 4; c += 256) reinterpret_cast<unsigned*>(row)[c] = word;
  for (int b = t; b < width / 32; b += 256) reinterpret_cast<float*>(row + 640)[b] = scale_float;
}

// branch = bf16(y + shared) (deepseek_v41_combine / ffn_finish); with hc the
// ffn_finish hc_post of all four copies of the thread's columns (in place ok).
// part_rows 0: y is [rows][5120]; else the column split's gathered rank-major
// parts [world][part_rows][part] (part = 5120 / world columns). row_ids null:
// compact row i is super-chunk row i (the span's Window path).
__global__ void __launch_bounds__(256) finish_kernel(const float* __restrict__ y,
                                                     const uint16_t* __restrict__ shared,
                                                     const int32_t* __restrict__ row_ids,
                                                     MirageV41PrefillHc hc, uint16_t* branch_out, int part_rows,
                                                     int part) {
  const int compact = static_cast<int>(blockIdx.y);
  const int column = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x) * 2;
  if (column >= kHidden) return;
  const std::size_t row = row_ids != nullptr ? static_cast<std::size_t>(row_ids[compact]) : static_cast<std::size_t>(compact);
  const float* routed_at =
      part_rows == 0 ? y + static_cast<std::size_t>(compact) * kHidden + column
                     : y + static_cast<std::size_t>(column / part) * part_rows * part +
                           static_cast<std::size_t>(compact) * part + column % part;
  const float2 routed = *reinterpret_cast<const float2*>(routed_at);
  const unsigned shared_pair =
      *reinterpret_cast<const unsigned*>(shared + static_cast<std::size_t>(compact) * kHidden + column);
  const float branch[2]{bf16_round(__fadd_rn(routed.x, bf16_bits_to_float(shared_pair & 0xffffU))),
                        bf16_round(__fadd_rn(routed.y, bf16_bits_to_float(shared_pair >> 16)))};
  if (hc.output == nullptr) {
    *reinterpret_cast<unsigned*>(branch_out + row * kHidden + column) = bf16_pair(branch[0], branch[1]);
    return;
  }
  const uint16_t* residual = static_cast<const uint16_t*>(hc.residual) + row * 4 * kHidden;
  const float* post = hc.post + row * 4;
  const float* comb = hc.comb + row * 16;
  float res[4][2];
#pragma unroll
  for (int source = 0; source < 4; ++source) {
    const unsigned pair = *reinterpret_cast<const unsigned*>(residual + source * kHidden + column);
    res[source][0] = bf16_bits_to_float(pair & 0xffffU);
    res[source][1] = bf16_bits_to_float(pair >> 16);
  }
  unsigned out[4];
#pragma unroll
  for (int destination = 0; destination < 4; ++destination) {
    float value[2];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      float residual_sum = 0.0F;
#pragma unroll
      for (int source = 0; source < 4; ++source)
        residual_sum = __fadd_rn(residual_sum, __fmul_rn(comb[source * 4 + destination], res[source][c]));
      value[c] = __fadd_rn(__fmul_rn(post[destination], branch[c]), residual_sum);
    }
    out[destination] = bf16_pair(value[0], value[1]);
  }
  uint16_t* output = static_cast<uint16_t*>(hc.output) + row * 4 * kHidden;
#pragma unroll
  for (int destination = 0; destination < 4; ++destination)
    *reinterpret_cast<unsigned*>(output + destination * kHidden + column) = out[destination];
}

// ---- P1 shared split (MXFP4 colsplit4, mirage_v41_prefill_ffn_branch_gather) ----
// Rank r computes the shared Expert's SwiGLU columns [576 r, +576) (18 whole
// act_quant blocks: E4M3 + the GEMM-side float scales, exactly the replicated
// epilogue's) into its slot of the rank-major staging [4][n][kSharedPart];
// after the in-place gather mx_shared_unpack_kernel rebuilds the full h rows.
constexpr int kSharedCols = kInter / 4;                       // 576
constexpr int kSharedPart = kSharedCols + kSharedCols / 32 * 4 + 8;  // 576 B E4M3 + 18 floats, 16-aligned: 656
static_assert(kSharedPart % 16 == 0 && kSharedCols % 64 == 0);
__global__ void __launch_bounds__(256) mx_shared_unpack_kernel(const uint8_t* __restrict__ parts, int n,
                                                               uint8_t* __restrict__ h, float* __restrict__ h_scale) {
  const int row = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
  // 4 x 36 uint4 of E4M3 (t < 144), then 4 x 18 scales (144 <= t < 216).
  if (t < 144) {
    const int r = t / 36, chunk = t % 36;
    const auto* src = reinterpret_cast<const uint4*>(parts + (static_cast<std::size_t>(r) * n + row) * kSharedPart);
    reinterpret_cast<uint4*>(h + static_cast<std::size_t>(row) * kInter + r * kSharedCols)[chunk] = src[chunk];
  } else if (t < 216) {
    const int r = (t - 144) / 18, b = (t - 144) % 18;
    const auto* src = reinterpret_cast<const float*>(parts + (static_cast<std::size_t>(r) * n + row) * kSharedPart +
                                                     kSharedCols);
    h_scale[static_cast<std::size_t>(row) * (kInter / 32) + r * 18 + b] = src[b];
  }
}

// branch = bf16(y + shared) (finish_kernel's arithmetic) of this rank's part
// columns, in place over its shared part (slot rank of the [4][rows][part]
// BF16 staging), from y's folded slot (count = rows * part).
__global__ void __launch_bounds__(256) branch_part_kernel(const float* __restrict__ y, uint16_t* __restrict__ part,
                                                          long long pairs) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= pairs) return;
  const float2 routed = reinterpret_cast<const float2*>(y)[i];
  const unsigned shared_pair = reinterpret_cast<const unsigned*>(part)[i];
  const float branch[2]{bf16_round(__fadd_rn(routed.x, bf16_bits_to_float(shared_pair & 0xffffU))),
                        bf16_round(__fadd_rn(routed.y, bf16_bits_to_float(shared_pair >> 16)))};
  reinterpret_cast<unsigned*>(part)[i] = bf16_pair(branch[0], branch[1]);
}

// finish_kernel over gathered branch parts [world][rows][part] (BF16, the
// rounded branch values): the same hc_post (or the branch rows).
__global__ void __launch_bounds__(256) finish_branch_kernel(const uint16_t* __restrict__ parts,
                                                            const int32_t* __restrict__ row_ids,
                                                            MirageV41PrefillHc hc, uint16_t* branch_out, int rows,
                                                            int part) {
  const int compact = static_cast<int>(blockIdx.y);
  const int column = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x) * 2;
  if (column >= kHidden) return;
  const std::size_t row = row_ids != nullptr ? static_cast<std::size_t>(row_ids[compact]) : static_cast<std::size_t>(compact);
  const unsigned pair = *reinterpret_cast<const unsigned*>(
      parts + static_cast<std::size_t>(column / part) * rows * part + static_cast<std::size_t>(compact) * part +
      column % part);
  if (hc.output == nullptr) {
    *reinterpret_cast<unsigned*>(branch_out + row * kHidden + column) = pair;
    return;
  }
  const float branch[2]{bf16_bits_to_float(pair & 0xffffU), bf16_bits_to_float(pair >> 16)};
  const uint16_t* residual = static_cast<const uint16_t*>(hc.residual) + row * 4 * kHidden;
  const float* post = hc.post + row * 4;
  const float* comb = hc.comb + row * 16;
  float res[4][2];
#pragma unroll
  for (int source = 0; source < 4; ++source) {
    const unsigned value = *reinterpret_cast<const unsigned*>(residual + source * kHidden + column);
    res[source][0] = bf16_bits_to_float(value & 0xffffU);
    res[source][1] = bf16_bits_to_float(value >> 16);
  }
  unsigned out[4];
#pragma unroll
  for (int destination = 0; destination < 4; ++destination) {
    float value[2];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      float residual_sum = 0.0F;
#pragma unroll
      for (int source = 0; source < 4; ++source)
        residual_sum = __fadd_rn(residual_sum, __fmul_rn(comb[source * 4 + destination], res[source][c]));
      value[c] = __fadd_rn(__fmul_rn(post[destination], branch[c]), residual_sum);
    }
    out[destination] = bf16_pair(value[0], value[1]);
  }
  uint16_t* output = static_cast<uint16_t*>(hc.output) + row * 4 * kHidden;
#pragma unroll
  for (int destination = 0; destination < 4; ++destination)
    *reinterpret_cast<unsigned*>(output + destination * kHidden + column) = out[destination];
}

// ------------------------------------------------------------------ host side
constexpr std::size_t align256(std::size_t value) { return (value + 255) & ~std::size_t{255}; }
constexpr std::size_t colsplit_n_up_stride(int world) {
  return mirage::backends::deepseek_v41_ffn::colsplit_n::up_stride(static_cast<std::uint32_t>(world));
}

struct Layout {
  std::size_t row_ids, route_ids, route_weights, x_fp8, x_scale, counts, offsets, status, row_count,
      row_pair, pair_row, pair_weight, pair_rank, h, h_scale, pair_out, shared, y,
      x_bf16, nv_gate, nv_up, nv_hidden, nv_scratch, mx_parts, total;
  std::size_t logits;  // aliases pair_out (only used during route)
};

// Per super-chunk row: routes, E4M3 x + FP32 scales, pair bookkeeping (6
// pairs), shared Expert output (BF16) and y (FP32); per ring pair: h (E4M3 +
// FP32 scales, launch-local) and the BF16 down output (slot pair % ring). Nothing survives a layer.
Layout layout(V41ExpertBackend backend, int max_rows, int max_wave_pairs, int world = 2) {
  const std::size_t rows = static_cast<std::size_t>(max_rows);
  const std::size_t pairs = rows * kTopK;
  const std::size_t wave = static_cast<std::size_t>(max_wave_pairs);
  Layout l{};
  std::size_t at = 0;
  auto take = [&](std::size_t bytes) {
    const std::size_t here = at;
    at += align256(bytes);
    return here;
  };
  l.row_ids = take(rows * 4);
  l.route_ids = take(rows * kTopK * 4);
  l.route_weights = take(rows * kTopK * 4);
  l.x_fp8 = take(rows * kHidden);
  l.x_scale = take(rows * (kHidden / 32) * 4);
  l.counts = take(kMaxOwned * 4);
  l.offsets = take((kMaxOwned + 1) * 4);
  l.status = take(4);
  l.row_count = take(rows * 4);
  l.row_pair = take(rows * kTopK * 4);
  l.pair_row = take(pairs * 4);
  l.pair_weight = take(pairs * 4);
  l.pair_rank = take(pairs * 4);
  // h / h_scale also hold the shared Expert's intermediate, <= wave rows at a time.
  l.h = take(wave * kInter);
  l.h_scale = take(wave * (kInter / 32) * 4);
  l.pair_out = take(std::max(wave * kHidden * 2, rows * kExperts * 4));
  l.logits = l.pair_out;
  l.shared = take(rows * kHidden * 2);
  l.y = take(rows * kHidden * 4);
  if (backend == V41ExpertBackend::nvfp4_v1) {
#ifdef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
    // NVFP4 consumes the original BF16 activation.  The legacy path only
    // needs its quantized E4M3 copy above, so retain this extra view only for
    // the explicitly selected native backend.
    l.x_bf16 = take(rows * kHidden * 2);
    l.nv_gate = take(wave * kInter * 2);
    l.nv_up = take(wave * kInter * 2);
    // The rank-major SwiGLU parts of a wave: world x up_stride BF16 per pair
    // (world 2: 2 x 1152 = 2304; world 4: 4 x 640 = 2560).
    l.nv_hidden = take(wave * std::max<std::size_t>(kInter, static_cast<std::size_t>(world) *
                                                             colsplit_n_up_stride(world)) * 2);
    l.nv_scratch = take(std::max(nvfp4_projection_workspace_bytes(512, kInter, kHidden),
                                 nvfp4_projection_workspace_bytes(512, kHidden, kInter)));
#else
    return {};
#endif
  }
  // MXFP4 colsplit4: a wave's gathered BF16 SwiGLU parts [4][pairs][640].
  if (backend == V41ExpertBackend::mxfp4_v1 && world == 4) l.mx_parts = take(wave * 4 * 640 * 2);
  l.total = at;
  return l;
}

template <int BM, bool Fp4, bool UpGemm>
cudaError_t opt_in_gemm() {
  return cudaFuncSetAttribute(ffn_gemm_kernel<BM, Fp4, UpGemm>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              GemmShape<BM, Fp4, UpGemm>::kSmemBytes);
}

// bm: pairs per CTA (64 or 128).
template <bool Fp4, bool UpGemm>
cudaError_t launch_gemm(int bm, const GemmArgs& args, const Wave& wave, int tiles, cudaStream_t stream) {
  if (tiles <= 0) return cudaSuccess;
  switch (bm) {
#define MIRAGE_V41_GEMM_CASE(M)                                                                     \
  case M: {                                                                                         \
    using S = GemmShape<M, Fp4, UpGemm>;                                                            \
    const unsigned n_tiles = args.n_columns != 0 ? static_cast<unsigned>(args.n_columns / S::kOutColumns)  \
                                                 : static_cast<unsigned>(S::kNTiles);              \
    ffn_gemm_kernel<M, Fp4, UpGemm><<<dim3(n_tiles, static_cast<unsigned>(tiles)), S::kThreads,     \
                                      S::kSmemBytes, stream>>>(args, wave);                         \
    return cudaGetLastError();                                                                      \
  }
    MIRAGE_V41_GEMM_CASE(64)
    MIRAGE_V41_GEMM_CASE(128)
#undef MIRAGE_V41_GEMM_CASE
    default:
      return cudaErrorInvalidValue;
  }
}

template <bool Fp4, bool Up, int R>
cudaError_t opt_in_rows() {
  constexpr int K = Up ? kHidden : kInter;
  return cudaFuncSetAttribute(rows_gemm_kernel<K, Fp4, Up, R>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              RowsShape<K, Fp4, Up, R>::kSmemBytes);
}

// Rows kernels over every piece of `wave` (each piece <= rows pairs).
template <bool Fp4, bool Up>
cudaError_t launch_rows(int rows, const GemmArgs& args, const Wave& wave, cudaStream_t stream) {
  if (wave.experts <= 0) return cudaSuccess;
  constexpr int K = Up ? kHidden : kInter;
  if (rows <= 8) {
    using S = RowsShape<K, Fp4, Up, 8>;
    const int tiles = args.n_columns != 0 ? args.n_columns / 32 : S::kTiles;
    rows_gemm_kernel<K, Fp4, Up, 8><<<static_cast<unsigned>(wave.experts * tiles), S::kThreads, S::kSmemBytes,
                                      stream>>>(args, wave);
  } else if (rows <= 16) {
    using S = RowsShape<K, Fp4, Up, 16>;
    const int tiles = args.n_columns != 0 ? args.n_columns / 32 : S::kTiles;
    rows_gemm_kernel<K, Fp4, Up, 16><<<static_cast<unsigned>(wave.experts * tiles), S::kThreads, S::kSmemBytes,
                                       stream>>>(args, wave);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

// The shared Expert's n-tile group: a third (up) / a quarter (down) of the
// n-tiles, so a group's weight slices (~8 MB of FP8) stay in L2 while every
// m-tile passes, and each activation row is read 3-4 times.
template <bool UpGemm>
int shared_n_group(int bm) {
  const int tiles = bm == 128 ? GemmShape<128, false, UpGemm>::kNTiles : GemmShape<64, false, UpGemm>::kNTiles;
  const int groups = UpGemm ? 3 : 4;
  return tiles % groups == 0 ? tiles / groups : 0;
}

// Pairs per CTA from the average pairs per Expert of a wave (GB10: 64 wins
// while the wave streams weights, <= 2K rows; 128 from ~8K rows).
int choose_bm(int pairs, int experts, int forced) {
  if (forced != 0) return forced;
  const int average = experts > 0 ? pairs / experts : 0;
  return average >= 64 ? 128 : 64;
}


}  // namespace v41_prefill

// ------------------------------------------------------------------ context
struct MirageV41PrefillFfn {
  int max_rows{}, max_wave_pairs{}, wave_target{}, owner{};
  // Local Experts [first, first + owned): an EP2 owner's 192 from owner * 192,
  // or all 384 from 0 with the column split.
  int first{}, owned{v41_prefill::kOwned};
  V41ExpertBackend backend{V41ExpertBackend::mxfp4_v1};
  int layer_target{};  // this layer's auto-launch threshold
  uint8_t* workspace{};
  v41_prefill::Layout at{};
  // Mapped pinned block (v41_prefill::kHost*): counts, status, span route ids, flag.
  uint32_t* host{};
  uint32_t* host_device{};
  uint32_t sequence{};  // route() calls; the flag the publish kernel writes
  cudaEvent_t counted{};
  // Side stream: a combine overlaps the next launch's up GEMM; the
  // replicated shared Expert runs there from partial() on (it overlaps the
  // caller's all-reduce of y); finish() joins it.
  cudaStream_t side{};
  cudaEvent_t down_done{}, combine_done{}, side_done{};
  // predict(): its own stream (never behind the caller's queued GEMMs).
  cudaStream_t predict{};
  // Current layer.
  bool routed{}, partial_done{};
  bool pending{}, pending_empty{};  // route enqueued, not yet consumed (poll / route())
  int rows{};
  const MirageV41PrefillFfnWeights* weights{};
  uint32_t counts[v41_prefill::kMaxOwned]{};
  int offsets[v41_prefill::kMaxOwned + 1]{};
  // Arrival bookkeeping. Experts arrive in any order; their not yet launched
  // pairs [launch_begin, offsets[e + 1]) wait in the queue. Pair outputs live
  // in a ring of max_wave_pairs slots (slot = pair % max_wave_pairs): a pair can
  // be launched only inside the window [combined, combined + max_wave_pairs),
  // `combined` = the first pair not yet added to y (all lower Experts done).
  bool arrived[v41_prefill::kMaxOwned]{};
  const void* block[v41_prefill::kMaxOwned]{};
  int launch_begin[v41_prefill::kMaxOwned]{};  // first pair of e not yet launched
  int queued_pairs{};                           // arrived, not yet launched
  int combined{};                               // pairs [0, combined) are in y
  int frontier{};                               // the owned Expert holding pair `combined`
  int waves{};
  // Column split (mirage_v41_prefill_ffn_create_colsplit): this rank's rows of
  // a world-way split, the all-gather between each wave's up and down
  // projections, the layer's deterministic waves (they replace the EP2 queue
  // above) and the routed groups' first pairs (group g feeds G_g).
  bool colsplit{};
  int split_rank{};
  int split_world{2};  // 2 (colsplit2) or 4 (colsplit4)
  void* split_opaque{};
  int (*split_gather)(void*, void*, size_t, cudaStream_t){};
  int (*split_side_gather)(void*, void* const*, const size_t*, size_t, cudaStream_t){};
  v41_prefill::ColsplitWaves split_waves{};
  int group_first[5]{};  // first pair of routed group g (Experts from g 384 / world); [world] = all pairs
  bool span_m1_y{};  // M1 wrote fl(A+B) into y_A; skip zero/sum in partial()
  // Per-token fences for span M1 AG pipeline (opt-in MIRAGE_V41_PREFILL_SPAN_AG_PIPELINE=1).
  cudaEvent_t span_up_done[v41_prefill::kSpanRows]{};
  cudaEvent_t span_ag_done[v41_prefill::kSpanRows]{};
  bool nv_stage_w2{};
  std::uint64_t nv_staged_w2_calls{};
  // Test hooks (null in serving): debug copies of the up GEMM's BF16 values.
  uint16_t* debug_gate{};
  uint16_t* debug_up{};
  uint16_t* debug_h{};
  int forced_bm{};  // bench hook: pairs per GEMM tile (0: automatic)
  // Small-M path (test / bench hook small_path(): off keeps the grouped GEMM,
  // the general planning kernels and the side-stream combines).
  bool small_enabled{true};
  int small_rows{};   // this layer's rows kernels: 0 (grouped GEMM), 8 or 16 pairs per Expert at most
  bool one_stream{};  // tiny layer: folded planning, combines on the caller's stream
  // P1 (mirage_v41_prefill_ffn_branch_gather): MXFP4 colsplit4 layers of more
  // than kSmallPairs rows split the shared Expert by columns and gather BF16
  // branch parts instead of the FP32 y parts; branch_layer: this layer does.
  bool branch_gather{};
  bool branch_layer{};
  // P1 (mirage_v41_prefill_ffn_parts_fp8): the MXFP4 colsplit4 waves gather
  // E4M3 + scale parts instead of BF16 SwiGLU parts.
  bool parts_fp8{};

  template <class T>
  T* ptr(std::size_t offset) const {
    return reinterpret_cast<T*>(workspace + offset);
  }
};

namespace v41_prefill {

constexpr std::size_t nv_projection_span = 6'635'528;
constexpr std::size_t nv_weight_offset = 0;
constexpr std::size_t nv_scale_offset = 5'898'240;
constexpr std::size_t nv_weight_scale_2_offset = 6'635'520;
constexpr std::size_t nv_input_scale_offset = 6'635'524;

cudaError_t launch_nv_wave(MirageV41PrefillFfn* f, Wave& wave, cudaStream_t stream) {
#ifndef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
  (void)f;
  (void)wave;
  (void)stream;
  return cudaErrorNotSupported;
#else
  if (f == nullptr || f->backend != V41ExpertBackend::nvfp4_v1) return cudaErrorInvalidValue;
  // The previous wave's side-stream combine still owns its ring slots.
  // Native dispatch must honor the same reuse fence as the legacy path.
  if (!f->one_stream) {
    const auto status = cudaStreamWaitEvent(stream, f->combine_done, 0);
    if (status != cudaSuccess) return status;
  }
  const auto* x = reinterpret_cast<const __nv_bfloat16*>(f->workspace + f->at.x_bf16);
  auto* gate = reinterpret_cast<__nv_bfloat16*>(f->workspace + f->at.nv_gate);
  auto* up = reinterpret_cast<__nv_bfloat16*>(f->workspace + f->at.nv_up);
  auto* hidden = reinterpret_cast<__nv_bfloat16*>(f->workspace + f->at.nv_hidden);
  auto* scratch = f->workspace + f->at.nv_scratch;
  for (int expert_index = 0; expert_index < wave.experts; ++expert_index) {
    const int begin = wave.pair_begin[expert_index];
    const int end = wave.pair_end[expert_index];
    const int local_begin = wave.h_begin[expert_index];
    const auto* block = static_cast<const std::uint8_t*>(wave.block[expert_index]);
    if (block == nullptr) return cudaErrorInvalidValue;
    const Nvfp4ProjectionView w1{
        block + nv_projection_span * 0 + nv_weight_offset,
        block + nv_projection_span * 0 + nv_scale_offset,
        reinterpret_cast<const float*>(block + nv_projection_span * 0 + nv_weight_scale_2_offset),
        reinterpret_cast<const float*>(block + nv_projection_span * 0 + nv_input_scale_offset),
        kInter, kHidden};
    const Nvfp4ProjectionView w2{
        block + nv_projection_span * 1 + nv_weight_offset,
        block + nv_projection_span * 1 + nv_scale_offset,
        reinterpret_cast<const float*>(block + nv_projection_span * 1 + nv_weight_scale_2_offset),
        reinterpret_cast<const float*>(block + nv_projection_span * 1 + nv_input_scale_offset),
        kHidden, kInter};
    const Nvfp4ProjectionView w3{
        block + nv_projection_span * 2 + nv_weight_offset,
        block + nv_projection_span * 2 + nv_scale_offset,
        reinterpret_cast<const float*>(block + nv_projection_span * 2 + nv_weight_scale_2_offset),
        reinterpret_cast<const float*>(block + nv_projection_span * 2 + nv_input_scale_offset),
        kInter, kHidden};
    for (int pair = begin; pair < end;) {
      // One expert/scales per batch; neither the 512-row projection scratch
      // nor the contiguous output-ring remainder may be crossed.
      const int rows = std::min({512, end - pair, f->max_wave_pairs - pair % f->max_wave_pairs});
      const int local = local_begin + pair - begin;
      const auto* row = f->ptr<int32_t>(f->at.pair_row) + pair;
      auto* gate_row = gate + static_cast<std::size_t>(local) * kInter;
      auto* up_row = up + static_cast<std::size_t>(local) * kInter;
      auto* hidden_row = hidden + static_cast<std::size_t>(local) * kInter;
      if (cudaError_t status = mirage::backends::deepseek_v41_ffn::nvfp4_project_gathered(x, f->rows, row, rows, w1,
                                              gate_row, scratch,
                                              nvfp4_projection_workspace_bytes(512, kInter, kHidden), stream);
          status != cudaSuccess)
        return status;
      if (cudaError_t status = mirage::backends::deepseek_v41_ffn::nvfp4_project_gathered(x, f->rows, row, rows, w3,
                                              up_row, scratch,
                                              nvfp4_projection_workspace_bytes(512, kInter, kHidden), stream);
          status != cudaSuccess)
        return status;
      if (cudaError_t status = mirage::backends::deepseek_v41_ffn::nvfp4_row_weighted_swiglu(
              gate_row, up_row, f->ptr<float>(f->at.pair_weight) + pair, hidden_row, rows, kInter, stream);
          status != cudaSuccess) return status;
      auto* out = f->ptr<__nv_bfloat16>(f->at.pair_out) +
                  static_cast<std::size_t>(pair % f->max_wave_pairs) * kHidden;
      auto down_view = w2;
      const bool packed_w2 = reinterpret_cast<std::uintptr_t>(w2.weight) % 16 != 0 ||
                             reinterpret_cast<std::uintptr_t>(w2.block_scale) % 16 != 0;
      if (f->nv_stage_w2 && rows > 16 && packed_w2 &&
          f->at.nv_hidden - f->at.nv_gate >= nv_projection_span) {
        // SwiGLU consumed this chunk's gate/up on the same stream. Other
        // chunks/experts have not computed their gate/up yet; hidden, projection
        // scratch and the side-stream output ring are separate live regions.
        auto* staged = f->workspace + f->at.nv_gate;
        if (cudaError_t status = cudaMemcpyAsync(staged, block + nv_projection_span,
                nv_projection_span, cudaMemcpyDefault, stream); status != cudaSuccess)
          return status;
        down_view = {staged + nv_weight_offset, staged + nv_scale_offset,
            reinterpret_cast<const float*>(staged + nv_weight_scale_2_offset),
            reinterpret_cast<const float*>(staged + nv_input_scale_offset), kHidden, kInter};
        ++f->nv_staged_w2_calls;
      }
      if (cudaError_t status = nvfp4_project(hidden_row, rows, down_view, out, scratch,
                                              nvfp4_projection_workspace_bytes(512, kHidden, kInter), stream);
          status != cudaSuccess)
        return status;
      pair += rows;
    }
  }
  ++f->waves;
  return cudaSuccess;
#endif
}


cudaError_t prepare_kernels() {
  cudaError_t status = cudaSuccess;
  for (cudaError_t s :
       {opt_in_gemm<64, true, true>(), opt_in_gemm<128, true, true>(), opt_in_gemm<64, true, false>(),
        opt_in_gemm<128, true, false>(), opt_in_gemm<64, false, true>(), opt_in_gemm<128, false, true>(),
        opt_in_gemm<64, false, false>(), opt_in_gemm<128, false, false>(), mirage_v41_router_gemvx_prepare(),
        opt_in_rows<true, true, 8>(), opt_in_rows<true, true, 16>(), opt_in_rows<true, false, 8>(),
        opt_in_rows<true, false, 16>(), opt_in_rows<false, true, 8>(), opt_in_rows<false, true, 16>(),
        opt_in_rows<false, false, 8>(), opt_in_rows<false, false, 16>()})
    if (s != cudaSuccess) status = s;
  return status;
}

// Shared Expert (FP8, replicated) over the compact rows, in chunks of at most
// max_wave_pairs rows: up (+ SwiGLU + act_quant) into the wave h buffers, down
// into ffn->shared.
cudaError_t launch_shared(MirageV41PrefillFfn* f, cudaStream_t stream) {
  if (f->small_enabled && f->rows <= kSmallPairs) {  // the FP8 twin's schedule over <= 16 rows
    Wave wave{};
    wave.experts = 1;
    wave.pair_begin[0] = 0;
    wave.pair_end[0] = f->rows;
    wave.h_begin[0] = 0;
    GemmArgs up{};
    up.a = f->ptr<uint8_t>(f->at.x_fp8);
    up.a_scale = f->ptr<float>(f->at.x_scale);
    up.w0 = static_cast<const uint8_t*>(f->weights->shared_w1);
    up.s0 = static_cast<const uint8_t*>(f->weights->shared_w1_scale);
    up.w1 = static_cast<const uint8_t*>(f->weights->shared_w3);
    up.s1 = static_cast<const uint8_t*>(f->weights->shared_w3_scale);
    up.h = f->ptr<uint8_t>(f->at.h);
    up.h_scale = f->ptr<float>(f->at.h_scale);
    cudaError_t status = launch_rows<false, true>(f->rows, up, wave, stream);
    if (status != cudaSuccess) return status;
    GemmArgs down{};
    down.a = f->ptr<uint8_t>(f->at.h);
    down.a_scale = f->ptr<float>(f->at.h_scale);
    down.a_local = 1;
    down.w0 = static_cast<const uint8_t*>(f->weights->shared_w2);
    down.s0 = static_cast<const uint8_t*>(f->weights->shared_w2_scale);
    down.out = f->ptr<uint16_t>(f->at.shared);
    return launch_rows<false, false>(f->rows, down, wave, stream);
  }
  for (int first = 0; first < f->rows; first += f->max_wave_pairs) {
    const int rows = std::min(f->max_wave_pairs, f->rows - first);
    const int bm = f->forced_bm != 0 ? f->forced_bm : rows >= 512 ? 128 : 64;
    const int tiles = (rows + bm - 1) / bm;
    Wave wave{};
    wave.experts = 1;
    wave.pair_begin[0] = first;
    wave.pair_end[0] = first + rows;
    wave.h_begin[0] = 0;
    wave.tile_begin[0] = 0;
    wave.tile_begin[1] = tiles;
    GemmArgs up{};
    up.a = f->ptr<uint8_t>(f->at.x_fp8);
    up.a_scale = f->ptr<float>(f->at.x_scale);
    // a row = compact row (the pair); h row = compact row - first
    up.w0 = static_cast<const uint8_t*>(f->weights->shared_w1);
    up.s0 = static_cast<const uint8_t*>(f->weights->shared_w1_scale);
    up.w1 = static_cast<const uint8_t*>(f->weights->shared_w3);
    up.s1 = static_cast<const uint8_t*>(f->weights->shared_w3_scale);
    up.h = f->ptr<uint8_t>(f->at.h);
    up.h_scale = f->ptr<float>(f->at.h_scale);
    up.n_group = shared_n_group<true>(bm);
    cudaError_t status = launch_gemm<false, true>(bm, up, wave, tiles, stream);
    if (status != cudaSuccess) return status;
    GemmArgs down{};
    down.a = f->ptr<uint8_t>(f->at.h);
    down.a_scale = f->ptr<float>(f->at.h_scale);
    down.a_local = 1;  // a row = h row; shared row = compact row (out_ring 0)
    down.w0 = static_cast<const uint8_t*>(f->weights->shared_w2);
    down.s0 = static_cast<const uint8_t*>(f->weights->shared_w2_scale);
    down.out = f->ptr<uint16_t>(f->at.shared);
    down.n_group = shared_n_group<false>(bm);
    status = launch_gemm<false, false>(bm, down, wave, tiles, stream);
    if (status != cudaSuccess) return status;
  }
  return cudaSuccess;
}

// The full MXFP4 block's views (the EP2 owners' blocks).
void full_fp4_views(GemmArgs& args) {
  const uint32_t views[6]{kW1, kS1, kW2, kS2, kW3, kS3};
  std::copy(std::begin(views), std::end(views), args.fp4_views);
}

// One grouped launch over the pieces of `wave` (up + down into the ring).
cudaError_t launch_wave(MirageV41PrefillFfn* f, Wave& wave, int pairs, cudaStream_t stream) {
  if (f->backend == V41ExpertBackend::nvfp4_v1)
    return launch_nv_wave(f, wave, stream);
  if (f->small_rows != 0) {  // every piece <= small_rows pairs: the twins' schedule
    GemmArgs up{};
    up.a = f->ptr<uint8_t>(f->at.x_fp8);
    up.a_scale = f->ptr<float>(f->at.x_scale);
    up.a_row = f->ptr<int32_t>(f->at.pair_row);
    up.pair_weight = f->ptr<float>(f->at.pair_weight);
    up.h = f->ptr<uint8_t>(f->at.h);
    up.h_scale = f->ptr<float>(f->at.h_scale);
    up.debug_gate = f->debug_gate;
    up.debug_up = f->debug_up;
    up.debug_h = f->debug_h;
    full_fp4_views(up);
    cudaError_t status = launch_rows<true, true>(f->small_rows, up, wave, stream);
    if (status != cudaSuccess) return status;
    GemmArgs down{};
    down.a = f->ptr<uint8_t>(f->at.h);
    down.a_scale = f->ptr<float>(f->at.h_scale);
    down.a_local = 1;
    down.out_ring = f->max_wave_pairs;
    down.out = f->ptr<uint16_t>(f->at.pair_out);
    full_fp4_views(down);
    if (!f->one_stream && (status = cudaStreamWaitEvent(stream, f->combine_done, 0)) != cudaSuccess) return status;
    status = launch_rows<true, false>(f->small_rows, down, wave, stream);
    if (status == cudaSuccess) ++f->waves;
    return status;
  }
  const int bm = choose_bm(pairs, wave.experts, f->forced_bm);
  int tiles = 0;
  for (int i = 0; i < wave.experts; ++i) {
    wave.tile_begin[i] = tiles;
    tiles += (wave.pair_end[i] - wave.pair_begin[i] + bm - 1) / bm;
  }
  wave.tile_begin[wave.experts] = tiles;
  GemmArgs up{};
  up.a = f->ptr<uint8_t>(f->at.x_fp8);
  up.a_scale = f->ptr<float>(f->at.x_scale);
  up.a_row = f->ptr<int32_t>(f->at.pair_row);
  up.pair_weight = f->ptr<float>(f->at.pair_weight);
  up.h = f->ptr<uint8_t>(f->at.h);
  up.h_scale = f->ptr<float>(f->at.h_scale);
  up.debug_gate = f->debug_gate;
  up.debug_up = f->debug_up;
  up.debug_h = f->debug_h;
  full_fp4_views(up);
  cudaError_t status = launch_gemm<true, true>(bm, up, wave, tiles, stream);
  if (status != cudaSuccess) return status;
  GemmArgs down{};
  down.a = f->ptr<uint8_t>(f->at.h);
  down.a_scale = f->ptr<float>(f->at.h_scale);
  down.a_local = 1;
  down.out_ring = f->max_wave_pairs;
  down.out = f->ptr<uint16_t>(f->at.pair_out);
  full_fp4_views(down);
  // Ring slots of pairs combined just before may still be read by the side stream.
  if ((status = cudaStreamWaitEvent(stream, f->combine_done, 0)) != cudaSuccess) return status;
  status = launch_gemm<true, false>(bm, down, wave, tiles, stream);
  if (status == cudaSuccess) ++f->waves;
  return status;
}

// Adds to y every pair of the ascending run of fully launched owned Experts
// that starts at the frontier (one combine on the side stream).
cudaError_t advance(MirageV41PrefillFfn* f, cudaStream_t stream) {
  const int first = f->combined;
  const int owned = f->owned;
  while (f->frontier < owned &&
         (f->counts[f->frontier] == 0 || (f->arrived[f->frontier] &&
                                          f->launch_begin[f->frontier] == f->offsets[f->frontier + 1]))) {
    ++f->frontier;
  }
  int last = f->frontier < owned ? f->offsets[f->frontier] : f->offsets[owned];
  // A frontier Expert larger than the ring is combined in launched pieces.
  if (f->frontier < owned && f->arrived[f->frontier]) last = f->launch_begin[f->frontier];
  if (last == first) return cudaSuccess;
  cudaError_t status;
  // Tiny layers combine on the caller's stream (no cross-stream hop per launch).
  const cudaStream_t combine_stream = f->one_stream ? stream : f->side;
  if (!f->one_stream && ((status = cudaEventRecord(f->down_done, stream)) != cudaSuccess ||
                         (status = cudaStreamWaitEvent(f->side, f->down_done, 0)) != cudaSuccess))
    return status;
  combine_kernel<<<static_cast<unsigned>(last - first), 320, 0, combine_stream>>>(
      f->ptr<int32_t>(f->at.pair_row), f->ptr<int32_t>(f->at.pair_rank), f->ptr<int32_t>(f->at.row_pair),
      f->ptr<int32_t>(f->at.row_count), f->ptr<uint16_t>(f->at.pair_out), f->max_wave_pairs, first, last,
      f->ptr<float>(f->at.y));
  if ((status = cudaGetLastError()) == cudaSuccess) status = cudaEventRecord(f->combine_done, combine_stream);
  f->combined = last;
  return status;
}

// Launches every queued pair that fits the ring window, in launches of at most
// max_wave_pairs pairs (ascending Expert order inside, which keeps the frontier
// moving), combining the completed ascending prefix after each launch. Pairs
// beyond the window stay queued until the frontier reaches them.
cudaError_t launch_queued(MirageV41PrefillFfn* f, cudaStream_t stream) {
  for (;;) {
    Wave wave{};
    int pairs = 0, zeroed = 0;
    const int window = f->combined + f->max_wave_pairs;
    for (int e = 0; e < f->owned && pairs < f->max_wave_pairs; ++e) {
      if (!f->arrived[e]) continue;
      const int begin = f->launch_begin[e], end = std::min(f->offsets[e + 1], window);
      if (begin >= end) continue;
      if (f->block[e] == nullptr) {  // skipped: +0 into its ring slots, no GEMM
        // Ring slots of pairs combined just before may still be read by the side stream.
        if (zeroed == 0)
          if (cudaError_t status = cudaStreamWaitEvent(stream, f->combine_done, 0); status != cudaSuccess)
            return status;
        zero_pairs_kernel<<<static_cast<unsigned>(end - begin), 320, 0, stream>>>(f->ptr<uint16_t>(f->at.pair_out),
                                                                                f->max_wave_pairs, begin);
        if (cudaError_t status = cudaGetLastError(); status != cudaSuccess) return status;
        zeroed += end - begin;
        f->launch_begin[e] = end;
        f->queued_pairs -= end - begin;
        continue;
      }
      const int take = std::min(end - begin, f->max_wave_pairs - pairs);
      wave.block[wave.experts] = static_cast<const uint8_t*>(f->block[e]);
      wave.pair_begin[wave.experts] = begin;
      wave.pair_end[wave.experts] = begin + take;
      wave.h_begin[wave.experts] = pairs;
      ++wave.experts;
      pairs += take;
      f->launch_begin[e] = begin + take;
      f->queued_pairs -= take;
    }
    if (pairs == 0 && zeroed == 0) return cudaSuccess;
    if (pairs > 0)
      if (cudaError_t status = launch_wave(f, wave, pairs, stream); status != cudaSuccess) return status;
    if (cudaError_t status = advance(f, stream); status != cudaSuccess) return status;
  }
}

void reset_layer(MirageV41PrefillFfn* f) {
  f->routed = false;
  f->partial_done = false;
  f->pending = false;
  f->pending_empty = false;
  f->small_rows = 0;
  f->one_stream = false;
  f->branch_layer = false;
  f->rows = 0;
  f->weights = nullptr;
  std::fill(std::begin(f->arrived), std::end(f->arrived), false);
  f->queued_pairs = 0;
  f->combined = 0;
  f->frontier = 0;
  f->waves = 0;
  f->split_waves.reset(f->offsets, 0, 1);
  std::fill(std::begin(f->group_first), std::end(f->group_first), 0);
  f->span_m1_y = false;
}

// ---- column split (host) -----------------------------------------------------
namespace cn = mirage::backends::deepseek_v41_ffn::colsplit_n;
static_assert(cn::up_stride(2) * 2 == kInter && cn::down_rows(2) == kHalf);

std::uint32_t world_of(const MirageV41PrefillFfn* f) { return static_cast<std::uint32_t>(f->split_world); }
std::uint32_t rank_of(const MirageV41PrefillFfn* f) { return static_cast<std::uint32_t>(f->split_rank); }
// This rank's W1/W3 rows (SwiGLU columns) and W2 rows (output columns).
int up_width(const MirageV41PrefillFfn* f) { return static_cast<int>(cn::up_rows(world_of(f), rank_of(f))); }
int up_stride_of(const MirageV41PrefillFfn* f) { return static_cast<int>(cn::up_stride(world_of(f))); }
int part_of(const MirageV41PrefillFfn* f) { return static_cast<int>(cn::down_rows(world_of(f))); }

#ifdef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
// This rank's projection `projection` whose span starts at `base` (a block's
// projection offset, or a staged copy of that span): N = the rank's rows, the
// full layout's K (colsplit_n views, offsets relative to the span).
Nvfp4ProjectionView colsplit_view(const MirageV41PrefillFfn* f, const std::uint8_t* base, int projection) {
  const auto w = world_of(f), r = rank_of(f);
  const auto p = static_cast<std::size_t>(projection);
  const std::size_t span = cn::projection_offset(p, w, r);
  return {base, base + (cn::scale_offset(p, w, r) - span),
          reinterpret_cast<const float*>(base + (cn::weight_scale_2_offset(p, w, r) - span)),
          reinterpret_cast<const float*>(base + (cn::input_scale_offset(p, w, r) - span)),
          static_cast<int>(cn::projection_rows(p, w, r)), static_cast<int>(cn::projection_k(p))};
}
// A block's projection span.
const std::uint8_t* colsplit_span(const MirageV41PrefillFfn* f, const std::uint8_t* block, int projection) {
  return block + cn::projection_offset(static_cast<std::size_t>(projection), world_of(f), rank_of(f));
}
#endif

ColsplitGroups colsplit_groups(const MirageV41PrefillFfn* f) {
  ColsplitGroups g{};
  for (int k = 0; k <= f->split_world; ++k) g.first[k] = f->group_first[k];
  g.world = f->split_world;
  g.rank = f->split_rank;
  g.rows = f->rows;
  g.part = part_of(f);
  return g;
}

// Group g's sums (slot (rank + g) % world); group 0's slot ends as the fold.
float* colsplit_y(MirageV41PrefillFfn* f, int group) {
  const int slot = (f->split_rank + group) % f->split_world;
  return f->ptr<float>(f->at.y) + static_cast<std::size_t>(slot) * f->rows * part_of(f);
}

// P1 shared split on the caller's stream (its gathers keep the collective
// order of the waves): per chunk of <= max_wave_pairs rows, this rank's 576
// SwiGLU columns (up GEMM, the replicated epilogue's act_quant) into its slot
// of the staging (mx_parts: free after the last wave's quant), the in-place
// gather, the full h rows, and this rank's 1,280 output columns of the down
// GEMM into its slot of the [4][rows][1280] staging (f->at.shared).
cudaError_t launch_shared_split(MirageV41PrefillFfn* f, cudaStream_t stream) {
  const int rank = f->split_rank, part = part_of(f);
  auto* staging = f->ptr<uint8_t>(f->at.mx_parts);
  auto* shared_slot = f->ptr<uint16_t>(f->at.shared) + static_cast<std::size_t>(rank) * f->rows * part;
  for (int first = 0; first < f->rows; first += f->max_wave_pairs) {
    const int rows = std::min(f->max_wave_pairs, f->rows - first);
    const int bm = f->forced_bm != 0 ? f->forced_bm : rows >= 512 ? 128 : 64;
    const int tiles = (rows + bm - 1) / bm;
    Wave wave{};
    wave.experts = 1;
    wave.pair_begin[0] = first;
    wave.pair_end[0] = first + rows;
    wave.h_begin[0] = 0;
    wave.tile_begin[0] = 0;
    wave.tile_begin[1] = tiles;
    GemmArgs up{};
    up.a = f->ptr<uint8_t>(f->at.x_fp8);
    up.a_scale = f->ptr<float>(f->at.x_scale);
    // W1 / W3 rows [576 rank, +576): 18 scale rows of 32 x 32 blocks each.
    const std::size_t w_rows = static_cast<std::size_t>(rank) * kSharedCols;
    up.w0 = static_cast<const uint8_t*>(f->weights->shared_w1) + w_rows * kHidden;
    up.s0 = static_cast<const uint8_t*>(f->weights->shared_w1_scale) + w_rows / 32 * (kHidden / 32);
    up.w1 = static_cast<const uint8_t*>(f->weights->shared_w3) + w_rows * kHidden;
    up.s1 = static_cast<const uint8_t*>(f->weights->shared_w3_scale) + w_rows / 32 * (kHidden / 32);
    up.n_columns = kSharedCols;
    uint8_t* mine = staging + static_cast<std::size_t>(rank) * rows * kSharedPart;
    up.h = mine;
    up.h_scale = reinterpret_cast<float*>(mine + kSharedCols);
    up.h_row_bytes = kSharedPart;
    up.h_scale_row = kSharedPart / 4;
    cudaError_t status = launch_gemm<false, true>(bm, up, wave, tiles, stream);
    if (status != cudaSuccess) return status;
    if (f->split_gather(f->split_opaque, staging, static_cast<size_t>(rows) * kSharedPart / 4, stream) == 0)
      return cudaErrorLaunchFailure;
    mx_shared_unpack_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(staging, rows, f->ptr<uint8_t>(f->at.h),
                                                                            f->ptr<float>(f->at.h_scale));
    if ((status = cudaGetLastError()) != cudaSuccess) return status;
    GemmArgs down{};
    down.a = f->ptr<uint8_t>(f->at.h);
    down.a_scale = f->ptr<float>(f->at.h_scale);
    down.a_local = 1;  // a row = h row; shared row = compact row (out_ring 0)
    // W2 rows [1280 rank, +1280) (40 scale rows of [N / 32][K / 32]).
    const std::size_t d_rows = static_cast<std::size_t>(rank) * part;
    down.w0 = static_cast<const uint8_t*>(f->weights->shared_w2) + d_rows * kInter;
    down.s0 = static_cast<const uint8_t*>(f->weights->shared_w2_scale) + d_rows / 32 * (kInter / 32);
    down.out = shared_slot;
    down.out_stride = part;
    down.n_columns = part;
    if ((status = launch_gemm<false, false>(bm, down, wave, tiles, stream)) != cudaSuccess) return status;
  }
  return cudaSuccess;
}

// Adds pairs [combined, last) (all launched) to y_A / y_B: on the side stream
// behind the caller's last down GEMM, or on the caller's stream for tiny layers.
cudaError_t colsplit_combine(MirageV41PrefillFfn* f, int last, cudaStream_t stream) {
  const int first = f->combined;
  if (last == first) return cudaSuccess;
  cudaError_t status;
  const cudaStream_t combine_stream = f->one_stream ? stream : f->side;
  if (!f->one_stream && ((status = cudaEventRecord(f->down_done, stream)) != cudaSuccess ||
                         (status = cudaStreamWaitEvent(f->side, f->down_done, 0)) != cudaSuccess))
    return status;
  colsplit_combine_kernel<<<static_cast<unsigned>(last - first), 320, 0, combine_stream>>>(
      f->ptr<int32_t>(f->at.pair_row), f->ptr<int32_t>(f->at.pair_rank), f->ptr<int32_t>(f->at.row_pair),
      f->ptr<int32_t>(f->at.row_count), f->ptr<uint16_t>(f->at.pair_out), f->max_wave_pairs, first, last,
      colsplit_groups(f), f->ptr<float>(f->at.y));
  if ((status = cudaGetLastError()) == cudaSuccess) status = cudaEventRecord(f->combine_done, combine_stream);
  f->combined = last;
  return status;
}

#ifdef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
// One deterministic wave [p0, p1) (prefill_colsplit_waves_v41.hpp), in the EP2
// wave's piece and 512-row chunking (one Expert per projection call, never
// across the ring's end). Phase 1, per chunk: this rank's W1 / W3 rows of the
// gathered BF16 rows (n = up_width: 1152 at world 2, 640 / 512 at world 4;
// gate | up in nv_gate) and the row-weighted SwiGLU of those columns into the
// rank-major parts [world][pairs][up_stride] (nv_hidden). One in-place
// all-gather of those parts, the full rows [pairs][2304] (nv_up), then phase
// 2: this rank's W2 rows (n = 5120 / world) of the full rows into the ring of
// part rows (slot = pair % max_wave_pairs); MIRAGE_V41_NVFP4_STAGE_W2 copies
// the W2 span to nv_gate (dead in phase 2) for the aligned large-M path. A
// skipped Expert (block null) writes +0 parts in both phases. Ends with the
// combine of the wave's pairs.
cudaError_t launch_colsplit_wave(MirageV41PrefillFfn* f, int wave, cudaStream_t stream) {
  const auto& waves = f->split_waves;
  const int p0 = waves.begin(wave), p1 = waves.end(wave), pairs = p1 - p0;
  const int ring = f->max_wave_pairs;
  const auto* x = f->ptr<const __nv_bfloat16>(f->at.x_bf16);
  const int width = up_width(f), stride = up_stride_of(f), part = part_of(f);
  auto* gate = f->ptr<__nv_bfloat16>(f->at.nv_gate);
  auto* up = gate + static_cast<std::size_t>(ring) * width;
  auto* halves = f->ptr<__nv_bfloat16>(f->at.nv_hidden);
  auto* mine = halves + static_cast<std::size_t>(f->split_rank) * pairs * stride;
  auto* full = f->ptr<__nv_bfloat16>(f->at.nv_up);
  auto* scratch = f->workspace + f->at.nv_scratch;
  const auto up_bytes = nvfp4_projection_workspace_bytes(512, width, kHidden);
  // layout() reserves this final region for the larger full-EP2 projection.
  // Keep the allocation fixed; the paired experiment must fit its actual bound.
  const auto reserved_scratch_bytes = f->at.total - f->at.nv_scratch;
  static const bool paired_quantization = [] {
    const char* value = std::getenv("MIRAGE_V41_NVFP4_PAIRED_GATHERED_QUANT");
    return value != nullptr && std::strcmp(value, "1") == 0;
  }();
  const auto down_bytes = nvfp4_projection_workspace_bytes(512, part, kInter);
  const int first_expert = waves.first_expert(wave), last_expert = waves.last_expert(wave);
  const auto piece = [&](int e, int& begin, int& end) {
    begin = std::max(p0, f->offsets[e]);
    end = std::min(p1, f->offsets[e + 1]);
    return begin < end;
  };
  for (int e = first_expert; e <= last_expert; ++e) {
    int begin, end;
    if (!piece(e, begin, end)) continue;
    const auto* block = static_cast<const std::uint8_t*>(f->block[e]);
    for (int pair = begin; pair < end;) {
      const int rows = std::min({512, end - pair, ring - pair % ring});
      const int local = pair - p0;
      cudaError_t status;
      if (block == nullptr) {
        status = cudaMemsetAsync(mine + static_cast<std::size_t>(local) * stride, 0,
                                 static_cast<std::size_t>(rows) * stride * sizeof(__nv_bfloat16), stream);
      } else {
        const auto* row = f->ptr<int32_t>(f->at.pair_row) + pair;
        auto* gate_row = gate + static_cast<std::size_t>(local) * width;
        auto* up_row = up + static_cast<std::size_t>(local) * width;
        const auto w1 = colsplit_view(f, colsplit_span(f, block, 0), 0);
        const auto w3 = colsplit_view(f, colsplit_span(f, block, 2), 2);
        const auto paired_bytes = paired_quantization
            ? mirage::backends::deepseek_v41_ffn::nvfp4_projection_gathered_pair_workspace_bytes(rows, width, kHidden)
            : 0;
        status = cudaErrorNotSupported;
        if (paired_bytes != 0 && paired_bytes <= reserved_scratch_bytes)
          status = mirage::backends::deepseek_v41_ffn::nvfp4_project_gathered_pair(
              x, f->rows, row, rows, w1, gate_row, w3, up_row, scratch, reserved_scratch_bytes, stream);
        if (status == cudaErrorNotSupported) {
          status = mirage::backends::deepseek_v41_ffn::nvfp4_project_gathered(
              x, f->rows, row, rows, w1, gate_row, scratch, up_bytes, stream);
          if (status == cudaSuccess)
            status = mirage::backends::deepseek_v41_ffn::nvfp4_project_gathered(
                x, f->rows, row, rows, w3, up_row, scratch, up_bytes, stream);
        }
        if (status == cudaSuccess)
          status = mirage::backends::deepseek_v41_ffn::nvfp4_row_weighted_swiglu(
              gate_row, up_row, f->ptr<float>(f->at.pair_weight) + pair,
              mine + static_cast<std::size_t>(local) * stride, rows, width, stream, stride);
      }
      if (status != cudaSuccess) return status;
      pair += rows;
    }
  }
  // Every rank's SwiGLU parts of every pair: FP32 words, this rank's part at
  // halves + rank * pairs * up_stride BF16 (mine).
  if (f->split_gather(f->split_opaque, halves, static_cast<size_t>(pairs) * stride / 2, stream) == 0)
    return cudaErrorLaunchFailure;
  colsplit_rows_kernel<<<static_cast<unsigned>(pairs), 288, 0, stream>>>(reinterpret_cast<const uint4*>(halves),
                                                                         pairs, f->split_world,
                                                                         reinterpret_cast<uint4*>(full));
  if (cudaError_t status = cudaGetLastError(); status != cudaSuccess) return status;
  // The previous wave's side-stream combine still reads its ring slots.
  if (!f->one_stream)
    if (cudaError_t status = cudaStreamWaitEvent(stream, f->combine_done, 0); status != cudaSuccess) return status;
  auto* ring_out = f->ptr<__nv_bfloat16>(f->at.pair_out);
  for (int e = first_expert; e <= last_expert; ++e) {
    int begin, end;
    if (!piece(e, begin, end)) continue;
    const auto* block = static_cast<const std::uint8_t*>(f->block[e]);
    for (int pair = begin; pair < end;) {
      const int rows = std::min({512, end - pair, ring - pair % ring});
      const int local = pair - p0;
      auto* out = ring_out + static_cast<std::size_t>(pair % ring) * part;
      cudaError_t status;
      if (block == nullptr) {
        status = cudaMemsetAsync(out, 0, static_cast<std::size_t>(rows) * part * sizeof(__nv_bfloat16), stream);
      } else {
        auto down_view = colsplit_view(f, colsplit_span(f, block, 1), 1);
        const bool packed_w2 = reinterpret_cast<std::uintptr_t>(down_view.weight) % 16 != 0 ||
                               reinterpret_cast<std::uintptr_t>(down_view.block_scale) % 16 != 0;
        const std::size_t w2_span = cn::projection_span(1, world_of(f), rank_of(f));
        status = cudaSuccess;
        if (f->nv_stage_w2 && rows > 16 && packed_w2 && f->at.nv_up - f->at.nv_gate >= w2_span) {
          // nv_gate's gate/up parts are dead once the gather ran; the full
          // rows (nv_up) stay untouched.
          auto* staged = f->workspace + f->at.nv_gate;
          status = cudaMemcpyAsync(staged, colsplit_span(f, block, 1), w2_span, cudaMemcpyDefault, stream);
          down_view = colsplit_view(f, staged, 1);
          ++f->nv_staged_w2_calls;
        }
        if (status == cudaSuccess)
          status = nvfp4_project(full + static_cast<std::size_t>(local) * kInter, rows, down_view, out, scratch,
                                 down_bytes, stream);
      }
      if (status != cudaSuccess) return status;
      pair += rows;
    }
  }
  ++f->waves;
  return colsplit_combine(f, p1, stream);
}

// Decode-structured small-span path: one token's top-6 through
// nvfp4_colsplit_m1_up → AG → nvfp4_colsplit_m1_down (batch_grouped),
// writing this rank's folded part into slot rank (group 0). Same bits as
// OwnerStore colsplit M1; opt out with MIRAGE_V41_PREFILL_SPAN_M1=0.
std::size_t colsplit_span_m1_workspace_bytes(int rows, std::uint32_t world) {
  // Staging for each token, then fused up/down MMA in the same region across
  // phases. Keep the conservative bound for every span implementation.
  const std::size_t staging_bytes =
      nvfp4_colsplit_m1_workspace_bytes(world) +
      (rows > 1 ? static_cast<std::size_t>(rows - 1) * nvfp4_colsplit_m1_staging_stride(world) : 0);
  const std::size_t span_mma = rows > 1 ? static_cast<std::size_t>(rows) * 5'563'648 + 256 : 0;
  return staging_bytes + span_mma + 256;
}

bool colsplit_span_m1_enabled(const MirageV41PrefillFfn* f) {
  // rows 2..4: serve-session SPECULATE hits V6 route_poll invalid argument on
  // both ranks (VBENCH gate still bit-exact for those widths). Keep M1 for
  // decode rows=1 and Phase A/B gate widths w>=5. Opt out: SPAN_M1=0.
  if (!f->colsplit || f->backend != V41ExpertBackend::nvfp4_v1 || !f->small_enabled ||
      f->rows <= 0 || f->rows > kSpanRows)
    return false;
  // D2: kSpanRows is 16, the nvfp4 span kernels (nvfp4_projection.cu) take <= 8
  // tokens: wider spans run the normal waves.
  if (f->rows > kNvfp4SpanMaxRows) return false;
  if (f->rows >= 2 && f->rows <= 4) return false;
  // Small rings may not fit span scratch in the aliased wave buffers. Use
  // the normal wave path before any span work is queued in that case.
  if (f->at.nv_scratch - f->at.nv_gate < colsplit_span_m1_workspace_bytes(f->rows, world_of(f))) return false;
  const char* env = std::getenv("MIRAGE_V41_PREFILL_SPAN_M1");
  return env == nullptr || std::strcmp(env, "0") != 0;
}

cudaError_t launch_colsplit_span_m1(MirageV41PrefillFfn* f, cudaStream_t stream) {
  if (f->combined == f->offsets[f->owned] && f->split_waves.next() == f->split_waves.waves())
    return cudaSuccess;
  const int rows = f->rows;
  const auto* x = f->ptr<const __nv_bfloat16>(f->at.x_bf16);
  const auto* route_weights = f->ptr<const float>(f->at.route_weights);
  const auto* host_ids = reinterpret_cast<const int32_t*>(f->host + kHostRoutes);
  void* workspace = f->workspace + f->at.nv_gate;
  const std::size_t workspace_bytes = f->at.nv_scratch - f->at.nv_gate;
  if (workspace_bytes < colsplit_span_m1_workspace_bytes(rows, world_of(f))) return cudaErrorInvalidValue;
  // Every group slot starts at +0; m1_down writes only this rank's folded
  // part into slot rank (group 0).
  if (cudaError_t status =
          cudaMemsetAsync(f->ptr<float>(f->at.y), 0, static_cast<std::size_t>(rows) * kHidden * sizeof(float), stream);
      status != cudaSuccess)
    return status;
  std::array<Nvfp4ColsplitBatchM1, kSpanRows> batches{};
  std::array<void*, kSpanRows> staging_rows{};
  std::array<std::size_t, kSpanRows> staging_words{};
  float* y_a = colsplit_y(f, 0);
  const std::size_t part = static_cast<std::size_t>(part_of(f));
  // Opt-in: gather(i) on side overlaps up(i+1). Default off (VBENCH12 regress).
  const char* pipe_env = std::getenv("MIRAGE_V41_PREFILL_SPAN_AG_PIPELINE");
  const bool pipeline = rows > 1 && !f->one_stream && f->side != nullptr &&
                        f->span_up_done[0] != nullptr && pipe_env != nullptr &&
                        std::strcmp(pipe_env, "1") == 0;
  // M>1 overlap probe (MIRAGE_V41_PREFILL_SPAN_MX_STATS=1): accumulate one span.
  static int mx_layers = 0, mx_identical_groups = 0, mx_identical_extra = 0;
  static int mx_unique = 0, mx_multi = 0, mx_multi_slots = 0, mx_route_slots = 0;
  static bool mx_stats_on = false, mx_stats_done = false;
  if (!mx_stats_done && rows > 1) {
    static const char* env = std::getenv("MIRAGE_V41_PREFILL_SPAN_MX_STATS");
    mx_stats_on = env != nullptr && std::strcmp(env, "0") != 0;
  }
  const bool mx_stats = mx_stats_on && !mx_stats_done;
  std::array<std::array<int, kTopK>, kSpanRows> row_experts{};
  for (int row = 0; row < rows; ++row) {
    std::array<int, kTopK> order{};
    for (int i = 0; i < kTopK; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      const int ea = host_ids[row * kTopK + a], eb = host_ids[row * kTopK + b];
      return ea != eb ? ea < eb : a < b;
    });
    auto& batch = batches[row];
    batch.count = static_cast<unsigned>(kTopK);
    batch.rank = rank_of(f);
    batch.world = world_of(f);
    std::array<unsigned, kTopK> sorted{};
    for (int i = 0; i < kTopK; ++i) {
      const int slot = order[i];
      const int expert = host_ids[row * kTopK + slot];
      if (expert < 0 || expert >= f->owned || !f->arrived[expert] || f->block[expert] == nullptr)
        return cudaErrorInvalidValue;
      batch.blocks[i] = f->block[expert];
      batch.ordinals[i] = static_cast<unsigned>(slot);
      sorted[i] = static_cast<unsigned>(expert);
      row_experts[row][i] = expert;
    }
    mirage::backends::deepseek_v41_ffn::nvfp4_colsplit_set_groups(batch, sorted.data());
    auto* staging = nvfp4_colsplit_m1_staging(workspace, batch.world, static_cast<unsigned>(row));
    staging_rows[row] = staging;
    staging_words[row] = mirage::backends::deepseek_v41_ffn::nvfp4_colsplit_staging_rank_elements(batch) / 2;
    if (staging == nullptr) return cudaErrorInvalidValue;
  }
  if (mx_stats) {
    std::array<bool, kSpanRows> grouped{};
    for (int a = 0; a < rows; ++a) {
      if (grouped[a]) continue;
      int size = 1;
      for (int b = a + 1; b < rows; ++b) {
        if (grouped[b]) continue;
        if (std::memcmp(batches[a].blocks, batches[b].blocks, sizeof(batches[a].blocks)) == 0 &&
            std::memcmp(batches[a].ordinals, batches[b].ordinals, sizeof(batches[a].ordinals)) == 0 &&
            std::memcmp(batches[a].group_end, batches[b].group_end, sizeof(batches[a].group_end)) == 0) {
          grouped[b] = true;
          ++size;
        }
      }
      if (size > 1) {
        ++mx_identical_groups;
        mx_identical_extra += size - 1;
      }
    }
    std::array<int, 384> hit{};
    for (int row = 0; row < rows; ++row)
      for (int i = 0; i < kTopK; ++i) {
        const int e = row_experts[row][i];
        if (e < 0 || e >= 384) continue;
        if (hit[e] == 0) ++mx_unique;
        ++hit[e];
      }
    for (int e = 0; e < 384; ++e)
      if (hit[e] > 1) {
        ++mx_multi;
        mx_multi_slots += hit[e];
      }
    mx_route_slots += rows * kTopK;
    ++mx_layers;
    // One full verify span is 40 FFN layers.
    if (mx_layers >= 40) {
      mx_stats_done = true;
      std::fprintf(stderr,
                   "v41_span_mx_stats layers=%d rows=%d identical_groups=%d identical_extra_tokens=%d "
                   "unique_expert_refs=%d multi_experts=%d multi_slots=%d route_slots=%d "
                   "weight_reuse_frac=%.3f\n",
                   mx_layers, rows, mx_identical_groups, mx_identical_extra, mx_unique, mx_multi,
                   mx_multi_slots, mx_route_slots,
                   mx_route_slots ? 1.0 - double(mx_unique) / double(mx_route_slots) : 0.0);
    }
  }
  // Expert-grouped up (default on): unique experts share one W load via
  // nvfp4_colsplit_span_up_mx. Opt out: MIRAGE_V41_PREFILL_SPAN_MX=0.
  // VBENCHA32: w=5 verify 103.6 vs A28 112.2; bit-exact.
  static const bool span_mx = [] {
    const char* env = std::getenv("MIRAGE_V41_PREFILL_SPAN_MX");
    return env == nullptr || std::strcmp(env, "0") != 0;
  }();
  const bool use_mx = span_mx && rows > 1;
  const bool use_pipeline = pipeline && !use_mx;
  std::array<int, kSpanRows * kTopK> expert_ids{};
  if (use_mx) {
    // Fused unique-expert up: one grid, shared W per expert (replaces serial
    // project_gathered SPAN_MX). Host only builds the expert hit list.
    for (int row = 0; row < rows; ++row)
      for (int r = 0; r < kTopK; ++r) expert_ids[row * kTopK + r] = row_experts[row][r];
    if (nvfp4_colsplit_span_up_mx(x, kHidden, route_weights, kTopK, batches.data(), rows,
                                  expert_ids.data(), kTopK, workspace, workspace_bytes, stream,
                                  staging_rows.data()) != cudaSuccess)
      return cudaErrorLaunchFailure;
  } else if (rows > 1 && !use_pipeline) {
    // Fused tokens×routes up (VBENCH21). Opt out: MIRAGE_V41_PREFILL_SPAN_UP=0.
    static const bool span_up = [] {
      const char* env = std::getenv("MIRAGE_V41_PREFILL_SPAN_UP");
      return env == nullptr || std::strcmp(env, "0") != 0;
    }();
    if (span_up) {
      if (nvfp4_colsplit_span_up(x, kHidden, route_weights, kTopK, batches.data(), rows, workspace,
                                 workspace_bytes, stream, staging_rows.data()) != cudaSuccess)
        return cudaErrorLaunchFailure;
    } else {
      for (int row = 0; row < rows; ++row)
        if (nvfp4_colsplit_m1_up(x + static_cast<std::size_t>(row) * kHidden,
                                 route_weights + static_cast<std::size_t>(row) * kTopK, batches[row],
                                 workspace, workspace_bytes, stream, staging_rows[row]) != cudaSuccess)
          return cudaErrorLaunchFailure;
    }
  } else {
    for (int row = 0; row < rows; ++row) {
      auto& batch = batches[row];
      auto* staging = staging_rows[row];
      if (nvfp4_colsplit_m1_up(x + static_cast<std::size_t>(row) * kHidden,
                               route_weights + static_cast<std::size_t>(row) * kTopK, batch, workspace,
                               workspace_bytes, stream, staging) != cudaSuccess)
        return cudaErrorLaunchFailure;
      if (use_pipeline) {
        if (cudaError_t status = cudaEventRecord(f->span_up_done[row], stream); status != cudaSuccess)
          return status;
        if (cudaError_t status = cudaStreamWaitEvent(f->side, f->span_up_done[row], 0); status != cudaSuccess)
          return status;
        if (f->split_gather(f->split_opaque, staging, staging_words[row], f->side) == 0)
          return cudaErrorLaunchFailure;
        if (cudaError_t status = cudaEventRecord(f->span_ag_done[row], f->side); status != cudaSuccess)
          return status;
      }
    }
  }
  if (!use_pipeline) {
    // One AllGather of all token rank-halves (pack → AG → unpack). Opt-in:
    // MIRAGE_V41_PREFILL_SPAN_AG_FUSED=1 (VBENCH25: PASS but w=5 125.7 vs V24
    // 124.3 — pack/unpack outweighs fewer NCCL round-trips).
    static const bool fused_ag = [] {
      const char* env = std::getenv("MIRAGE_V41_PREFILL_SPAN_AG_FUSED");
      return env != nullptr && std::strcmp(env, "1") == 0;
    }();
    if (rows > 1 && fused_ag) {
      // Pack every token's rank part (staging_words FP32 words each) rank-major.
      const std::size_t stride = nvfp4_colsplit_m1_staging_stride(world_of(f));
      const std::size_t half_bytes = staging_words[0] * sizeof(float);
      const std::size_t half_bf16 = half_bytes / sizeof(__nv_bfloat16);
      auto* pack = static_cast<unsigned char*>(staging_rows[0]) + static_cast<std::size_t>(rows) * stride;
      if (static_cast<std::size_t>(pack - static_cast<unsigned char*>(workspace)) +
              static_cast<std::size_t>(rows) * stride + 256 >
          workspace_bytes)
        return cudaErrorInvalidValue;
      auto* mine = pack + static_cast<std::size_t>(f->split_rank) * rows * half_bytes;
      for (int t = 0; t < rows; ++t) {
        const auto* src =
            static_cast<const __nv_bfloat16*>(staging_rows[t]) + static_cast<std::size_t>(f->split_rank) * half_bf16;
        if (cudaMemcpyAsync(mine + static_cast<std::size_t>(t) * half_bytes, src, half_bytes,
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
          return cudaErrorLaunchFailure;
      }
      if (f->split_gather(f->split_opaque, pack, static_cast<size_t>(rows) * staging_words[0], stream) == 0)
        return cudaErrorLaunchFailure;
      for (int t = 0; t < rows; ++t) {
        for (int r = 0; r < f->split_world; ++r) {
          auto* dst =
              static_cast<__nv_bfloat16*>(staging_rows[t]) + static_cast<std::size_t>(r) * half_bf16;
          const auto* src = reinterpret_cast<const __nv_bfloat16*>(
              pack + static_cast<std::size_t>(r) * rows * half_bytes + static_cast<std::size_t>(t) * half_bytes);
          if (cudaMemcpyAsync(dst, src, half_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
            return cudaErrorLaunchFailure;
        }
      }
    } else if (rows > 1 && f->split_side_gather != nullptr) {
      // Prefer one NCCL group on the side communicator (SHARED_SPLIT); else serial.
      if (f->split_side_gather(f->split_opaque, staging_rows.data(), staging_words.data(),
                               static_cast<std::size_t>(rows), stream) == 0)
        return cudaErrorLaunchFailure;
    } else {
      for (int row = 0; row < rows; ++row)
        if (f->split_gather(f->split_opaque, staging_rows[row], staging_words[row], stream) == 0)
          return cudaErrorLaunchFailure;
    }
  }
  // Expert-grouped down (mirror SPAN_MX up): default with use_mx. Opt out:
  // MIRAGE_V41_PREFILL_SPAN_DOWN_MX=0. Legacy tokens×routes SPAN_DOWN stays
  // opt-in (VBENCH22 / VBENCHESPANDOWN: <3 ms on MX stack).
  static const bool span_down_mx = [] {
    const char* env = std::getenv("MIRAGE_V41_PREFILL_SPAN_DOWN_MX");
    return env == nullptr || std::strcmp(env, "0") != 0;
  }();
  static const bool span_down = [] {
    const char* env = std::getenv("MIRAGE_V41_PREFILL_SPAN_DOWN");
    return env != nullptr && std::strcmp(env, "1") == 0;
  }();
  if (use_mx && span_down_mx) {
    float* partial0 = y_a - static_cast<std::size_t>(f->split_rank) * part;
    if (nvfp4_colsplit_span_down_mx(batches.data(), rows, partial0, static_cast<int>(part), expert_ids.data(), kTopK,
                                    workspace, workspace_bytes, stream, staging_rows.data()) !=
        cudaSuccess)
      return cudaErrorLaunchFailure;
  } else if (rows > 1 && !use_pipeline && span_down) {
    // m1_down writes partial[rank * part + i]; aim token 0 at slot rank's row 0, stride part.
    float* partial0 = y_a - static_cast<std::size_t>(f->split_rank) * part;
    if (nvfp4_colsplit_span_down(batches.data(), rows, partial0, static_cast<int>(part), workspace, workspace_bytes,
                                 stream, staging_rows.data()) != cudaSuccess)
      return cudaErrorLaunchFailure;
  } else {
    for (int row = 0; row < rows; ++row) {
      if (use_pipeline)
        if (cudaError_t status = cudaStreamWaitEvent(stream, f->span_ag_done[row], 0);
            status != cudaSuccess)
          return status;
      // m1_down writes partial[rank * part + i]; aim that at slot rank's [row * part + i].
      float* partial =
          y_a + static_cast<std::size_t>(row) * part - static_cast<std::size_t>(f->split_rank) * part;
      if (nvfp4_colsplit_m1_down(batches[row], partial, nullptr, workspace, workspace_bytes, stream,
                                 staging_rows[row]) != cudaSuccess)
        return cudaErrorLaunchFailure;
    }
  }
  // Drain the deterministic wave cursor without launching large-M waves so
  // partial()'s completeness check matches the wave path.
  while (f->split_waves.take(f->arrived) >= 0) {
  }
  f->combined = f->offsets[f->owned];
  f->waves += rows > 0 ? 1 : 0;
  f->span_m1_y = true;
  return cudaEventRecord(f->combine_done, stream);
}

#endif

// ---- MXFP4 colsplit4 (the served TP4 experts, mxfp4_colsplit.hpp) ----------
// One deterministic wave [p0, p1): phase 1 runs the EP2 path's own FP4 up
// GEMMs (grouped, or the rows kernels for small layers) over this rank's
// W1/W3 rows (n = 640 / 512) of its colsplit4 blocks, writing the BF16
// weighted SwiGLU into the rank-major parts [4][pairs][640] (mx_parts); one
// in-place all-gather of the parts; mx_colsplit_quant_kernel quantizes every
// pair's full row (h, h_scale: exactly the EP2 epilogue's act_quant); phase 2
// runs the FP4 down GEMMs over this rank's 1280 W2 rows into the ring of
// part rows; the combine keeps the four group sums. A skipped Expert (block
// null) writes +0 parts in both phases.
cudaError_t launch_mx_colsplit_wave(MirageV41PrefillFfn* f, int wave_index, cudaStream_t stream) {
  namespace mx = mirage::backends::deepseek_v41_ffn::mxfp4_colsplit4;
  const auto& waves = f->split_waves;
  const int p0 = waves.begin(wave_index), p1 = waves.end(wave_index), pairs = p1 - p0;
  const int ring = f->max_wave_pairs;
  const auto rank = rank_of(f);
  const int width = up_width(f), part = part_of(f);
  constexpr int kStride = 640;
  auto* parts = f->ptr<uint16_t>(f->at.mx_parts);
  auto* mine = parts + static_cast<std::size_t>(rank) * pairs * kStride;
  const bool fp8 = f->parts_fp8;
  auto* parts8 = f->ptr<uint8_t>(f->at.mx_parts);
  auto* mine8 = parts8 + static_cast<std::size_t>(rank) * pairs * kMxPart;
  auto* ring_out = f->ptr<uint16_t>(f->at.pair_out);
  GemmArgs up{}, down{};
  for (int v = 0; v < 6; ++v) up.fp4_views[v] = down.fp4_views[v] = static_cast<uint32_t>(mx::view_offset(v, rank));
  up.a = f->ptr<uint8_t>(f->at.x_fp8);
  up.a_scale = f->ptr<float>(f->at.x_scale);
  up.a_row = f->ptr<int32_t>(f->at.pair_row);
  up.pair_weight = f->ptr<float>(f->at.pair_weight);
  up.n_columns = width;
  if (fp8) {
    up.h = mine8;
    up.h_scale = reinterpret_cast<float*>(mine8 + 640);
    up.h_row_bytes = kMxPart;
    up.h_scale_row = kMxPart / 4;
  } else {
    up.h_bf16 = mine;
    up.h_stride = kStride;
  }
  down.a = f->ptr<uint8_t>(f->at.h);
  down.a_scale = f->ptr<float>(f->at.h_scale);
  down.a_local = 1;
  down.out_ring = ring;
  down.out = ring_out;
  down.out_stride = part;
  down.n_columns = part;
  // The wave's pieces in GEMM launches of <= kMaxWaveExperts Experts; h rows
  // (and part rows) are wave-local: pair - p0.
  std::vector<Wave> launches;
  std::vector<int> launch_pairs;
  const auto zero_rows = [&](int begin, int end, bool second) -> cudaError_t {
    if (!second && fp8) {
      mx_parts_zero_kernel<<<static_cast<unsigned>(end - begin), 256, 0, stream>>>(
          mine8 + static_cast<std::size_t>(begin - p0) * kMxPart, width);
      return cudaGetLastError();
    }
    if (!second)
      return cudaMemsetAsync(mine + static_cast<std::size_t>(begin - p0) * kStride, 0,
                             static_cast<std::size_t>(end - begin) * kStride * 2, stream);
    for (int pair = begin; pair < end;) {
      const int rows = std::min(end - pair, ring - pair % ring);
      if (cudaError_t status = cudaMemsetAsync(ring_out + static_cast<std::size_t>(pair % ring) * part, 0,
                                               static_cast<std::size_t>(rows) * part * 2, stream);
          status != cudaSuccess)
        return status;
      pair += rows;
    }
    return cudaSuccess;
  };
  std::vector<std::pair<int, int>> skipped;
  for (int e = waves.first_expert(wave_index), last = waves.last_expert(wave_index); e <= last; ++e) {
    const int begin = std::max(p0, f->offsets[e]), end = std::min(p1, f->offsets[e + 1]);
    if (begin >= end) continue;
    if (f->block[e] == nullptr) {
      skipped.emplace_back(begin, end);
      continue;
    }
    if (launches.empty() || launches.back().experts == kMaxWaveExperts) {
      launches.emplace_back();
      launch_pairs.push_back(0);
    }
    Wave& w = launches.back();
    w.block[w.experts] = static_cast<const uint8_t*>(f->block[e]);
    w.pair_begin[w.experts] = begin;
    w.pair_end[w.experts] = end;
    w.h_begin[w.experts] = begin - p0;
    ++w.experts;
    launch_pairs.back() += end - begin;
  }
  const auto run = [&](bool up_phase) -> cudaError_t {
    for (std::size_t i = 0; i < launches.size(); ++i) {
      Wave& w = launches[i];
      cudaError_t status;
      if (f->small_rows != 0) {
        status = up_phase ? launch_rows<true, true>(f->small_rows, up, w, stream)
                          : launch_rows<true, false>(f->small_rows, down, w, stream);
      } else {
        const int bm = choose_bm(launch_pairs[i], w.experts, f->forced_bm);
        int tiles = 0;
        for (int k = 0; k < w.experts; ++k) {
          w.tile_begin[k] = tiles;
          tiles += (w.pair_end[k] - w.pair_begin[k] + bm - 1) / bm;
        }
        w.tile_begin[w.experts] = tiles;
        status = up_phase ? launch_gemm<true, true>(bm, up, w, tiles, stream)
                          : launch_gemm<true, false>(bm, down, w, tiles, stream);
      }
      if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
  };
  for (const auto& [begin, end] : skipped)
    if (cudaError_t status = zero_rows(begin, end, false); status != cudaSuccess) return status;
  if (cudaError_t status = run(true); status != cudaSuccess) return status;
  // Every rank's SwiGLU parts of every pair: FP32 words, this rank's at mine.
  if (fp8) {
    if (f->split_gather(f->split_opaque, parts8, static_cast<size_t>(pairs) * kMxPart / 4, stream) == 0)
      return cudaErrorLaunchFailure;
    mx_parts_unpack_kernel<<<static_cast<unsigned>(pairs), 256, 0, stream>>>(parts8, pairs, f->ptr<uint8_t>(f->at.h),
                                                                            f->ptr<float>(f->at.h_scale));
  } else {
    if (f->split_gather(f->split_opaque, parts, static_cast<size_t>(pairs) * kStride / 2, stream) == 0)
      return cudaErrorLaunchFailure;
    const long long quads = static_cast<long long>(pairs) * (kInter / 4);
    mx_colsplit_quant_kernel<<<static_cast<unsigned>((quads + 255) / 256), 256, 0, stream>>>(
        parts, pairs, f->ptr<uint8_t>(f->at.h), f->ptr<float>(f->at.h_scale));
  }
  if (cudaError_t status = cudaGetLastError(); status != cudaSuccess) return status;
  // The previous wave's side-stream combine still reads its ring slots.
  if (!f->one_stream)
    if (cudaError_t status = cudaStreamWaitEvent(stream, f->combine_done, 0); status != cudaSuccess) return status;
  for (const auto& [begin, end] : skipped)
    if (cudaError_t status = zero_rows(begin, end, true); status != cudaSuccess) return status;
  if (cudaError_t status = run(false); status != cudaSuccess) return status;
  ++f->waves;
  return colsplit_combine(f, p1, stream);
}

// Every launchable wave, in order (a wave whose Experts are not all here yet
// stops the run; a later call resumes there). Small spans take the M1 path
// once every positive-count Expert has arrived (skipped Experts keep waves).
cudaError_t launch_colsplit_ready(MirageV41PrefillFfn* f, cudaStream_t stream) {
  if (f->backend == V41ExpertBackend::mxfp4_v1) {
    for (int wave; (wave = f->split_waves.take(f->arrived)) >= 0;)
      if (cudaError_t status = launch_mx_colsplit_wave(f, wave, stream); status != cudaSuccess) return status;
    return cudaSuccess;
  }
#ifdef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
  if (colsplit_span_m1_enabled(f)) {
    bool ready = true, any_null = false;
    for (int e = 0; e < f->owned; ++e) {
      if (f->counts[e] == 0) continue;
      if (!f->arrived[e]) {
        ready = false;
        break;
      }
      if (f->block[e] == nullptr) any_null = true;
    }
    if (!ready) return cudaSuccess;
    if (!any_null) return launch_colsplit_span_m1(f, stream);
  }
  for (int wave; (wave = f->split_waves.take(f->arrived)) >= 0;)
    if (cudaError_t status = launch_colsplit_wave(f, wave, stream); status != cudaSuccess) return status;
  return cudaSuccess;
#else
  return cudaErrorNotSupported;
#endif
}

}  // namespace v41_prefill

// ------------------------------------------------------------------ C entries
extern "C" size_t mirage_v41_prefill_ffn_workspace_bytes_for(V41ExpertBackend backend,
                                                               int max_rows, int max_wave_pairs) {
  if (max_rows <= 0 || max_rows > v41_prefill::kMaxRows || max_wave_pairs < 1024 ||
      max_wave_pairs > v41_prefill::kMaxRows * v41_prefill::kTopK)
    return 0;
  if (backend != V41ExpertBackend::mxfp4_v1 && backend != V41ExpertBackend::nvfp4_v1)
    return 0;
  return v41_prefill::layout(backend, max_rows, max_wave_pairs).total;
}

namespace v41_prefill {
// The Expert package a column split serves, from its world and block bytes:
// colsplit2 (NVFP4, world 2), colsplit4 NVFP4 or colsplit4 MXFP4 (world 4).
bool colsplit_backend(int world, std::size_t block_bytes, V41ExpertBackend* backend) {
  namespace cn = mirage::backends::deepseek_v41_ffn::colsplit_n;
  namespace mx = mirage::backends::deepseek_v41_ffn::mxfp4_colsplit4;
  if (world == 4 && block_bytes == mx::slot_bytes) {
    *backend = V41ExpertBackend::mxfp4_v1;
    return true;
  }
  if ((world == 2 || world == 4) && block_bytes == cn::slot_bytes(static_cast<std::uint32_t>(world))) {
    *backend = V41ExpertBackend::nvfp4_v1;
#ifdef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
    return true;
#else
    return false;
#endif
  }
  return false;
}
}  // namespace v41_prefill

extern "C" size_t mirage_v41_prefill_ffn_workspace_bytes_colsplit(int world, size_t block_bytes, int max_rows,
                                                                  int max_wave_pairs) {
  V41ExpertBackend backend{};
  if (!v41_prefill::colsplit_backend(world, block_bytes, &backend)) return 0;
  if (mirage_v41_prefill_ffn_workspace_bytes_for(backend, max_rows, max_wave_pairs) == 0) return 0;
  return v41_prefill::layout(backend, max_rows, max_wave_pairs, world).total;
}

extern "C" size_t mirage_v41_prefill_ffn_workspace_bytes(int max_rows, int max_wave_pairs) {
  return mirage_v41_prefill_ffn_workspace_bytes_for(V41ExpertBackend::mxfp4_v1, max_rows, max_wave_pairs);
}

extern "C" cudaError_t mirage_v41_prefill_ffn_create_for(V41ExpertBackend backend, int max_rows,
                                                          int max_wave_pairs, int wave_target_pairs,
                                                          int owner, void* workspace, size_t workspace_bytes,
                                                          MirageV41PrefillFfn** out) {
  if (out == nullptr) return cudaErrorInvalidValue;
  *out = nullptr;
  const std::size_t need = mirage_v41_prefill_ffn_workspace_bytes_for(backend, max_rows, max_wave_pairs);
  if (need == 0 || workspace == nullptr || workspace_bytes < need || (owner != 0 && owner != 1) ||
      reinterpret_cast<std::uintptr_t>(workspace) % 256 != 0 || wave_target_pairs < 0)
    return cudaErrorInvalidValue;
  if (const cudaError_t status = v41_prefill::prepare_kernels(); status != cudaSuccess) return status;
  auto* f = new (std::nothrow) MirageV41PrefillFfn{};
  if (f == nullptr) return cudaErrorMemoryAllocation;
  f->max_rows = max_rows;
  f->max_wave_pairs = max_wave_pairs;
  f->wave_target = wave_target_pairs;
  f->owner = owner;
  f->first = owner * v41_prefill::kOwned;
  f->owned = v41_prefill::kOwned;
  f->backend = backend;
  const char* stage_w2 = std::getenv("MIRAGE_V41_NVFP4_STAGE_W2");
  f->nv_stage_w2 = backend == V41ExpertBackend::nvfp4_v1 && stage_w2 != nullptr &&
                   std::strcmp(stage_w2, "1") == 0;
  f->workspace = static_cast<uint8_t*>(workspace);
  f->at = v41_prefill::layout(backend, max_rows, max_wave_pairs);
  // Mapped: route()'s publish kernel writes counts / status / span ids and the
  // sequence flag straight into it (route_poll() reads them without a sync).
  cudaError_t status = cudaHostAlloc(reinterpret_cast<void**>(&f->host), v41_prefill::kHostWords * sizeof(uint32_t),
                                     cudaHostAllocMapped);
  if (status == cudaSuccess) {
    std::memset(f->host, 0, v41_prefill::kHostWords * sizeof(uint32_t));
    status = cudaHostGetDevicePointer(reinterpret_cast<void**>(&f->host_device), f->host, 0);
  }
  if (status == cudaSuccess) status = cudaEventCreateWithFlags(&f->counted, cudaEventDisableTiming);
  int least = 0, greatest = 0;
  if (status == cudaSuccess) status = cudaDeviceGetStreamPriorityRange(&least, &greatest);
  if (status == cudaSuccess) status = cudaStreamCreateWithPriority(&f->side, cudaStreamNonBlocking, greatest);
  if (status == cudaSuccess) status = cudaStreamCreateWithPriority(&f->predict, cudaStreamNonBlocking, greatest);
  for (cudaEvent_t* event : {&f->down_done, &f->combine_done, &f->side_done})
    if (status == cudaSuccess) status = cudaEventCreateWithFlags(event, cudaEventDisableTiming);
  if (status != cudaSuccess) {
    mirage_v41_prefill_ffn_destroy(f);
    return status;
  }
  *out = f;
  return cudaSuccess;
}

extern "C" cudaError_t mirage_v41_prefill_ffn_create(int max_rows, int max_wave_pairs, int wave_target_pairs,
                                                     int owner, void* workspace, size_t workspace_bytes,
                                                     MirageV41PrefillFfn** out) {
  return mirage_v41_prefill_ffn_create_for(V41ExpertBackend::mxfp4_v1, max_rows, max_wave_pairs,
                                           wave_target_pairs, owner, workspace, workspace_bytes, out);
}

// The NVFP4 context with all 384 Experts local. Its buffers are the NVFP4
// layout's: gate | up halves in nv_gate, the rank-major SwiGLU halves in
// nv_hidden, the gathered full rows in nv_up, half rows in the pair ring and
// y_A / y_B (then the gathered y) in y.
extern "C" cudaError_t mirage_v41_prefill_ffn_create_colsplit(int max_rows, int max_wave_pairs,
                                                              int wave_target_pairs,
                                                              const MirageV41PrefillColsplit* split,
                                                              void* workspace, size_t workspace_bytes,
                                                              MirageV41PrefillFfn** out) {
  if (out == nullptr) return cudaErrorInvalidValue;
  *out = nullptr;
  const int world = split == nullptr ? 0 : split->world;
  V41ExpertBackend backend{};
  if (split == nullptr || (world != 2 && world != 4) || split->rank < 0 || split->rank >= world ||
      split->all_gather == nullptr || !v41_prefill::colsplit_backend(world, split->block_bytes, &backend) ||
      workspace_bytes < mirage_v41_prefill_ffn_workspace_bytes_colsplit(world, split->block_bytes, max_rows,
                                                                         max_wave_pairs))
    return cudaErrorInvalidValue;
  MirageV41PrefillFfn* f{};
  if (cudaError_t status = mirage_v41_prefill_ffn_create_for(backend, max_rows, max_wave_pairs,
                                                             wave_target_pairs, 0, workspace, workspace_bytes, &f);
      status != cudaSuccess)
    return status;
  f->colsplit = true;
  f->first = 0;
  f->owned = v41_prefill::kMaxOwned;
  f->split_world = world;
  f->at = v41_prefill::layout(backend, max_rows, max_wave_pairs, world);
  f->split_rank = split->rank;
  f->split_opaque = split->opaque;
  f->split_gather = split->all_gather;
  f->split_side_gather = split->side_gather;
  cudaError_t status = cudaSuccess;
  for (int i = 0; i < v41_prefill::kSpanRows && status == cudaSuccess; ++i) {
    status = cudaEventCreateWithFlags(&f->span_up_done[i], cudaEventDisableTiming);
    if (status == cudaSuccess)
      status = cudaEventCreateWithFlags(&f->span_ag_done[i], cudaEventDisableTiming);
  }
  if (status != cudaSuccess) {
    mirage_v41_prefill_ffn_destroy(f);
    return status;
  }
  *out = f;
  return cudaSuccess;
}

extern "C" int mirage_v41_prefill_ffn_owned(const MirageV41PrefillFfn* ffn) {
  return ffn == nullptr ? 0 : ffn->owned;
}

extern "C" int mirage_v41_prefill_ffn_colsplit(const MirageV41PrefillFfn* ffn) {
  return ffn != nullptr && ffn->colsplit ? 1 : 0;
}

extern "C" void mirage_v41_prefill_ffn_destroy(MirageV41PrefillFfn* ffn) {
  if (ffn == nullptr) return;
  for (cudaEvent_t event : {ffn->counted, ffn->down_done, ffn->combine_done, ffn->side_done})
    if (event != nullptr) cudaEventDestroy(event);
  for (int i = 0; i < v41_prefill::kSpanRows; ++i) {
    if (ffn->span_up_done[i] != nullptr) cudaEventDestroy(ffn->span_up_done[i]);
    if (ffn->span_ag_done[i] != nullptr) cudaEventDestroy(ffn->span_ag_done[i]);
  }
  if (ffn->side != nullptr) cudaStreamDestroy(ffn->side);
  if (ffn->predict != nullptr) cudaStreamDestroy(ffn->predict);
  if (ffn->host != nullptr) cudaFreeHost(ffn->host);
  delete ffn;
}

extern "C" cudaError_t mirage_v41_prefill_router_rows(const void* x, const void* weight, const float* bias,
                                                      int rows, float* logits, int32_t* route_ids,
                                                      float* route_weights, cudaStream_t stream) {
  if (rows <= 0) return rows == 0 ? cudaSuccess : cudaErrorInvalidValue;
  if (x == nullptr || weight == nullptr || bias == nullptr || logits == nullptr || route_ids == nullptr ||
      route_weights == nullptr)
    return cudaErrorInvalidValue;
  cudaError_t status = mirage_v41_router_gemvx_fast(x, v41_prefill::kHidden, weight, v41_prefill::kHidden, logits,
                                                    v41_prefill::kExperts, rows, v41_prefill::kExperts,
                                                    v41_prefill::kHidden, 32, 0, stream);
  if (status != cudaSuccess) return status;
  // The selection kernel only rewrites each Expert's own logit slot with its
  // score / selection score after reading it, so both scratch views alias it.
  mirage_v41_prefill_router_top6<<<static_cast<unsigned>(rows), 384, 0, stream>>>(logits, bias, logits, logits,
                                                                                  route_ids, route_weights);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_v41_prefill_act_quant_rows(const void* x, int rows, int columns, uint8_t* fp8,
                                                         float* scale, uint8_t* scale_bytes,
                                                         cudaStream_t stream) {
  if (rows <= 0) return rows == 0 ? cudaSuccess : cudaErrorInvalidValue;
  if (x == nullptr || fp8 == nullptr || scale == nullptr || columns <= 0 || columns % 32 != 0)
    return cudaErrorInvalidValue;
  const long long threads = static_cast<long long>(rows) * (columns / 4);
  v41_prefill::act_quant_kernel<<<static_cast<unsigned>((threads + 255) / 256), 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x), nullptr, rows, columns, fp8, scale, scale_bytes);
  return cudaGetLastError();
}

namespace v41_prefill {
// Enqueues a layer's routing (Router or given routes, act_quant, route check,
// pair placement) and its publication into the mapped host block; no host sync.
cudaError_t enqueue_route(MirageV41PrefillFfn* f, const MirageV41PrefillFfnWeights* weights, const void* x,
                          const MirageV41RowInterval* rows, int intervals, const int32_t* given_ids,
                          const float* given_weights, cudaStream_t stream) {
  if (f == nullptr || weights == nullptr || x == nullptr || intervals < 0 ||
      intervals > kMaxIntervals || (intervals > 0 && rows == nullptr) ||
      (given_ids == nullptr && (weights->router_weight == nullptr || weights->router_bias == nullptr)) ||
      weights->shared_w1 == nullptr || weights->shared_w1_scale == nullptr ||
      weights->shared_w3 == nullptr || weights->shared_w3_scale == nullptr || weights->shared_w2 == nullptr ||
      weights->shared_w2_scale == nullptr)
    return cudaErrorInvalidValue;
  reset_layer(f);
  // Side-stream work of an earlier layer (combines, shared Expert) reads and
  // writes this workspace: order the new layer after it even if that layer
  // never reached finish().
  if (const cudaError_t status = cudaStreamWaitEvent(stream, f->combine_done, 0); status != cudaSuccess)
    return status;
  if (const cudaError_t status = cudaStreamWaitEvent(stream, f->side_done, 0); status != cudaSuccess)
    return status;
  Intervals list{};
  int total = 0;
  for (int i = 0; i < intervals; ++i) {
    if (rows[i].begin < 0 || rows[i].end <= rows[i].begin ||
        (i > 0 && rows[i].begin < rows[i - 1].end))
      return cudaErrorInvalidValue;
    list.begin[i] = rows[i].begin;
    list.offset[i] = total;
    total += rows[i].end - rows[i].begin;
    if (total > f->max_rows) return cudaErrorInvalidValue;
  }
  list.offset[intervals] = total;
  list.count = intervals;
  f->rows = total;
  f->weights = weights;
  std::memset(f->counts, 0, sizeof(f->counts));
  if (f->backend == V41ExpertBackend::nvfp4_v1) {
#ifdef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
    // Keep the source BF16 rows for the native projection path.  The legacy
    // path intentionally retains only its E4M3 activation view.
    for (int i = 0; i < intervals; ++i) {
      const auto bytes = static_cast<std::size_t>(rows[i].end - rows[i].begin) * kHidden * sizeof(__nv_bfloat16);
      if (const cudaError_t copy = cudaMemcpyAsync(
              f->ptr<__nv_bfloat16>(f->at.x_bf16) + static_cast<std::size_t>(list.offset[i]) * kHidden,
              static_cast<const __nv_bfloat16*>(x) + static_cast<std::size_t>(rows[i].begin) * kHidden,
              bytes, cudaMemcpyDeviceToDevice, stream);
          copy != cudaSuccess)
        return copy;
    }
#else
    return cudaErrorNotSupported;
#endif
  }
  if (total == 0) {  // nothing to publish: consumed at once
    f->pending = true;
    f->pending_empty = true;
    return cudaSuccess;
  }
  auto* row_ids = f->ptr<int32_t>(f->at.row_ids);
  auto* route_ids = f->ptr<int32_t>(f->at.route_ids);
  auto* route_weights = f->ptr<float>(f->at.route_weights);
  auto* logits = f->ptr<float>(f->at.logits);
  if (f->small_enabled && total <= kSmallRows) {
    // Tiny layer: Router, ONE planning CTA (it also publishes), act_quant.
    f->one_stream = true;
    cudaError_t status = cudaSuccess;
    if (given_ids == nullptr) {
      const auto* xb = static_cast<const uint8_t*>(x);
      for (int i = 0; i < intervals && status == cudaSuccess; ++i)
        status = mirage_v41_router_gemvx_fast(xb + static_cast<std::size_t>(rows[i].begin) * kHidden * 2, kHidden,
                                              weights->router_weight, kHidden,
                                              logits + static_cast<std::size_t>(list.offset[i]) * kExperts, kExperts,
                                              rows[i].end - rows[i].begin, kExperts, kHidden, 32, 0, stream);
      if (status != cudaSuccess) return status;
      mirage_v41_prefill_router_top6<<<static_cast<unsigned>(total), 384, 0, stream>>>(
          logits, weights->router_bias, logits, logits, route_ids, route_weights);
      if ((status = cudaGetLastError()) != cudaSuccess) return status;
    }
    ++f->sequence;
    // The column split zeroes its y_A / y_B rows in partial() (no row lacks a
    // local route there).
    plan_small_kernel<<<1, 256, 0, stream>>>(
        list, given_ids != nullptr ? given_ids : route_ids, given_ids != nullptr ? given_weights : route_weights,
        total, f->first, f->owned, row_ids, route_ids, route_weights, f->ptr<uint32_t>(f->at.counts),
        f->ptr<int32_t>(f->at.offsets), f->ptr<uint32_t>(f->at.status), f->ptr<int32_t>(f->at.row_count),
        f->ptr<int32_t>(f->at.pair_row), f->ptr<float>(f->at.pair_weight), f->ptr<int32_t>(f->at.pair_rank),
        f->ptr<int32_t>(f->at.row_pair), f->colsplit ? nullptr : f->ptr<float>(f->at.y), f->host_device,
        f->sequence);
    if ((status = cudaGetLastError()) != cudaSuccess) return status;
    const long long quads = static_cast<long long>(total) * (kHidden / 4);
    act_quant_kernel<<<static_cast<unsigned>((quads + 255) / 256), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), row_ids, total, kHidden, f->ptr<uint8_t>(f->at.x_fp8),
        f->ptr<float>(f->at.x_scale), nullptr);
    if ((status = cudaGetLastError()) != cudaSuccess || (status = cudaEventRecord(f->counted, stream)) != cudaSuccess)
      return status;
    f->pending = true;
    return cudaSuccess;
  }
  expand_rows_kernel<<<(total + 255) / 256, 256, 0, stream>>>(list, row_ids);
  cudaError_t status = cudaGetLastError();
  if (given_ids != nullptr) {
    if (status == cudaSuccess)
      status = cudaMemcpyAsync(route_ids, given_ids, static_cast<std::size_t>(total) * kTopK * 4,
                               cudaMemcpyDeviceToDevice, stream);
    if (status == cudaSuccess)
      status = cudaMemcpyAsync(route_weights, given_weights, static_cast<std::size_t>(total) * kTopK * 4,
                               cudaMemcpyDeviceToDevice, stream);
    if (status != cudaSuccess) return status;
  } else {
    // Router: per interval (contiguous x rows), then the selection over all rows.
    const auto* xb = static_cast<const uint8_t*>(x);
    for (int i = 0; i < intervals && status == cudaSuccess; ++i)
      status = mirage_v41_router_gemvx_fast(xb + static_cast<std::size_t>(rows[i].begin) * kHidden * 2, kHidden,
                                            weights->router_weight, kHidden,
                                            logits + static_cast<std::size_t>(list.offset[i]) * kExperts, kExperts,
                                            rows[i].end - rows[i].begin, kExperts, kHidden, 32, 0, stream);
    if (status != cudaSuccess) return status;
    mirage_v41_prefill_router_top6<<<static_cast<unsigned>(total), 384, 0, stream>>>(
        logits, weights->router_bias, logits, logits, route_ids, route_weights);
  }
  const long long quads = static_cast<long long>(total) * (kHidden / 4);
  act_quant_kernel<<<static_cast<unsigned>((quads + 255) / 256), 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x), row_ids, total, kHidden, f->ptr<uint8_t>(f->at.x_fp8),
      f->ptr<float>(f->at.x_scale), nullptr);
  // Route check, counts, pair placement.
  auto* device_counts = f->ptr<uint32_t>(f->at.counts);
  auto* status_word = f->ptr<uint32_t>(f->at.status);
  if ((status = cudaGetLastError()) != cudaSuccess ||
      (status = cudaMemsetAsync(device_counts, 0, static_cast<std::size_t>(f->owned) * 4, stream)) != cudaSuccess ||
      (status = cudaMemsetAsync(status_word, 0, 4, stream)) != cudaSuccess)
    return status;
  validate_rows_kernel<<<(total + 255) / 256, 256, 0, stream>>>(route_ids, total, f->first, f->owned,
                                                                device_counts, f->ptr<int32_t>(f->at.row_count),
                                                                status_word);
  scan_counts_kernel<<<1, 256, 0, stream>>>(device_counts, f->owned, f->ptr<int32_t>(f->at.offsets));
  place_pairs_kernel<<<static_cast<unsigned>(f->owned), 256, 0, stream>>>(
      route_ids, route_weights, total, f->first, f->ptr<int32_t>(f->at.offsets), f->ptr<int32_t>(f->at.row_count),
      f->ptr<int32_t>(f->at.pair_row), f->ptr<float>(f->at.pair_weight), f->ptr<int32_t>(f->at.pair_rank),
      f->ptr<int32_t>(f->at.row_pair));
  if ((status = cudaGetLastError()) != cudaSuccess) return status;
  ++f->sequence;
  publish_route_kernel<<<1, 256, 0, stream>>>(device_counts, f->owned, status_word, route_ids,
                                              total <= kSpanRows ? total * kTopK : 0, f->host_device, f->sequence);
  if ((status = cudaGetLastError()) != cudaSuccess || (status = cudaEventRecord(f->counted, stream)) != cudaSuccess)
    return status;
  f->pending = true;
  return cudaSuccess;
}

// The published routing of the pending layer -> host counts / offsets (and the
// span's route ids); the layer is routed afterwards.
cudaError_t consume_route(MirageV41PrefillFfn* f, uint32_t* counts, int32_t* ids) {
  f->pending = false;
  if (!f->pending_empty && f->host[kHostStatus] != 0) return cudaErrorInvalidValue;  // decode route check failed
  int sum = 0;
  for (int e = 0; e < f->owned; ++e) {
    f->counts[e] = f->pending_empty ? 0U : f->host[e];
    counts[e] = f->counts[e];
    f->offsets[e] = sum;
    sum += static_cast<int>(f->counts[e]);
  }
  f->offsets[f->owned] = sum;
  // Rows kernels when every owned Expert holds <= 16 pairs (8-row variant up
  // to 8): a function of this layer's counts only, so every launch of the layer
  // (any arrival order, any slicing) takes the same path.
  uint32_t most = 0U;
  for (int e = 0; e < f->owned; ++e) most = std::max(most, f->counts[e]);
  f->small_rows = !f->small_enabled || most > static_cast<uint32_t>(kSmallPairs) ? 0 : most <= 8U ? 8 : 16;
  // P1 shared split: a function of the layer's rows only (rank-uniform).
  f->branch_layer = f->branch_gather && f->colsplit && f->rows > kSmallPairs && !f->one_stream;
  if (ids != nullptr && f->rows > 0)
    std::memcpy(ids, f->host + kHostRoutes, static_cast<std::size_t>(f->rows) * kTopK * sizeof(int32_t));
  // Automatic (0): about four launches per layer, at least 2048 pairs each.
  f->layer_target = f->wave_target != 0 ? f->wave_target
                                        : std::min(f->max_wave_pairs, std::max(2048, (sum + 3) / 4));
  if (f->colsplit) {
    // The layer's waves and the routed group boundaries: functions of the
    // counts and the shared configuration only, the same on every rank.
    f->split_waves.reset(f->offsets, f->owned, ColsplitWaves::wave_pairs(sum, f->max_wave_pairs, f->wave_target));
    const int group_experts =
        static_cast<int>(mirage::backends::deepseek_v41_ffn::colsplit_n::group_experts(
            static_cast<std::uint32_t>(f->split_world)));
    for (int g = 0; g <= f->split_world; ++g) f->group_first[g] = f->offsets[g * group_experts];
  }
  f->routed = true;
  return cudaSuccess;
}

// The flag word, acquire (orders the reads of the published words after it).
bool published(MirageV41PrefillFfn* f) {
  return std::atomic_ref<uint32_t>(f->host[kHostFlag]).load(std::memory_order_acquire) == f->sequence;
}

// Blocking route(): enqueue, wait for the publication's event, consume.
cudaError_t route_blocking(MirageV41PrefillFfn* f, const MirageV41PrefillFfnWeights* weights, const void* x,
                           const MirageV41RowInterval* rows, int intervals, const int32_t* given_ids,
                           const float* given_weights, uint32_t* counts, cudaStream_t stream) {
  if (counts == nullptr) return cudaErrorInvalidValue;
  if (cudaError_t status = enqueue_route(f, weights, x, rows, intervals, given_ids, given_weights, stream);
      status != cudaSuccess)
    return status;
  if (!f->pending_empty) {
    if (cudaError_t status = cudaEventSynchronize(f->counted); status != cudaSuccess) return status;
    if (!published(f)) return cudaErrorUnknown;  // the publish kernel completed: cannot happen
  }
  return consume_route(f, counts, nullptr);
}
}  // namespace v41_prefill

extern "C" cudaError_t mirage_v41_prefill_ffn_route(MirageV41PrefillFfn* f, const MirageV41PrefillFfnWeights* weights,
                                                    const void* x, const MirageV41RowInterval* rows, int intervals,
                                                    uint32_t* counts, cudaStream_t stream) {
  return v41_prefill::route_blocking(f, weights, x, rows, intervals, nullptr, nullptr, counts, stream);
}

extern "C" cudaError_t mirage_v41_prefill_ffn_route_with(MirageV41PrefillFfn* f,
                                                         const MirageV41PrefillFfnWeights* weights, const void* x,
                                                         const MirageV41RowInterval* rows, int intervals,
                                                         const int32_t* route_ids, const float* route_weights,
                                                         uint32_t* counts, cudaStream_t stream) {
  if (route_ids == nullptr || route_weights == nullptr) return cudaErrorInvalidValue;
  return v41_prefill::route_blocking(f, weights, x, rows, intervals, route_ids, route_weights, counts, stream);
}

extern "C" cudaError_t mirage_v41_prefill_ffn_route_async(MirageV41PrefillFfn* f,
                                                          const MirageV41PrefillFfnWeights* weights, const void* x,
                                                          const MirageV41RowInterval* rows, int intervals,
                                                          cudaStream_t stream) {
  return v41_prefill::enqueue_route(f, weights, x, rows, intervals, nullptr, nullptr, stream);
}

extern "C" cudaError_t mirage_v41_prefill_ffn_route_with_async(MirageV41PrefillFfn* f,
                                                               const MirageV41PrefillFfnWeights* weights,
                                                               const void* x, const MirageV41RowInterval* rows,
                                                               int intervals, const int32_t* route_ids,
                                                               const float* route_weights, cudaStream_t stream) {
  if (route_ids == nullptr || route_weights == nullptr) return cudaErrorInvalidValue;
  return v41_prefill::enqueue_route(f, weights, x, rows, intervals, route_ids, route_weights, stream);
}

extern "C" cudaError_t mirage_v41_prefill_ffn_route_poll(MirageV41PrefillFfn* f, uint32_t* counts, int32_t* ids,
                                                         int* ready) {
  using namespace v41_prefill;
  if (f == nullptr || counts == nullptr || ready == nullptr || !f->pending ||
      (ids != nullptr && f->rows > kSpanRows))
    return cudaErrorInvalidValue;
  *ready = 0;
  if (!f->pending_empty && !published(f)) {
    // Not yet: surface a failed launch instead of an endless poll.
    const cudaError_t query = cudaEventQuery(f->counted);
    if (query == cudaErrorNotReady) return cudaSuccess;
    if (query != cudaSuccess) return query;
    if (!published(f)) return cudaErrorUnknown;  // the publish kernel completed: cannot happen
  }
  *ready = 1;
  return consume_route(f, counts, ids);
}

extern "C" cudaError_t mirage_v41_prefill_ffn_expert(MirageV41PrefillFfn* f, uint32_t expert, const void* block,
                                                     cudaStream_t stream) {
  using namespace v41_prefill;
  if (f == nullptr || !f->routed || reinterpret_cast<std::uintptr_t>(block) % 4096 != 0)
    return cudaErrorInvalidValue;  // block == nullptr: skip the Expert (its pairs add +0)
  const int local = static_cast<int>(expert) - f->first;
  if (local < 0 || local >= f->owned || f->counts[local] == 0 || f->arrived[local]) return cudaErrorInvalidValue;
  f->arrived[local] = true;
  f->block[local] = block;
  // Column split: every wave this arrival completes launches now, in order.
  // Small-span M1 needs every routed Expert before the first collective.
  if (f->colsplit) {
#ifdef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
    if (colsplit_span_m1_enabled(f)) return cudaSuccess;
#endif
    return launch_colsplit_ready(f, stream);
  }
  f->launch_begin[local] = f->offsets[local];
  f->queued_pairs += static_cast<int>(f->counts[local]);
  return f->queued_pairs >= f->layer_target ? launch_queued(f, stream) : cudaSuccess;
}

extern "C" cudaError_t mirage_v41_prefill_ffn_launch(MirageV41PrefillFfn* f, cudaStream_t stream) {
  if (f == nullptr || !f->routed) return cudaErrorInvalidValue;
  return f->colsplit ? v41_prefill::launch_colsplit_ready(f, stream) : v41_prefill::launch_queued(f, stream);
}

extern "C" cudaError_t mirage_v41_prefill_ffn_predict(MirageV41PrefillFfn* f, const MirageV41PrefillFfnWeights* next,
                                                      const void* x, const MirageV41RowInterval* rows, int intervals,
                                                      uint32_t* counts) {
  using namespace v41_prefill;
  if (f == nullptr || !f->routed || f->partial_done || next == nullptr || next->router_weight == nullptr ||
      next->router_bias == nullptr || x == nullptr || counts == nullptr || intervals < 0 ||
      intervals > kMaxIntervals || (intervals > 0 && rows == nullptr))
    return cudaErrorInvalidValue;
  int offset[kMaxIntervals + 1]{};
  int total = 0;
  for (int i = 0; i < intervals; ++i) {
    if (rows[i].begin < 0 || rows[i].end <= rows[i].begin || (i > 0 && rows[i].begin < rows[i - 1].end))
      return cudaErrorInvalidValue;
    offset[i] = total;
    total += rows[i].end - rows[i].begin;
    if (total > f->max_rows) return cudaErrorInvalidValue;
  }
  std::memset(counts, 0, static_cast<std::size_t>(f->owned) * sizeof(uint32_t));
  if (total == 0 || f->rows == 0) return cudaSuccess;
  // Scratch: the shared Expert's output rows, unused from route() (which has
  // synchronized on everything before it) until partial() starts the shared
  // Expert. max_rows x 10 KB >> total x (1,536 B logits + 48 B routes) + 768 B.
  uint8_t* scratch = f->ptr<uint8_t>(f->at.shared);
  auto* logits = reinterpret_cast<float*>(scratch);
  scratch += align256(static_cast<std::size_t>(total) * kExperts * 4);
  auto* route_ids = reinterpret_cast<int32_t*>(scratch);
  scratch += align256(static_cast<std::size_t>(total) * kTopK * 4);
  auto* route_weights = reinterpret_cast<float*>(scratch);
  scratch += align256(static_cast<std::size_t>(total) * kTopK * 4);
  auto* device_counts = reinterpret_cast<uint32_t*>(scratch);
  cudaStream_t s = f->predict;
  // route()'s completion (it synchronized on `counted`): x is the input it read.
  cudaError_t status = cudaStreamWaitEvent(s, f->counted, 0);
  const auto* xb = static_cast<const uint8_t*>(x);
  for (int i = 0; i < intervals && status == cudaSuccess; ++i)
    status = mirage_v41_router_gemvx_fast(xb + static_cast<std::size_t>(rows[i].begin) * kHidden * 2, kHidden,
                                          next->router_weight, kHidden,
                                          logits + static_cast<std::size_t>(offset[i]) * kExperts, kExperts,
                                          rows[i].end - rows[i].begin, kExperts, kHidden, 32, 0, s);
  if (status == cudaSuccess) {
    mirage_v41_prefill_router_top6<<<static_cast<unsigned>(total), 384, 0, s>>>(logits, next->router_bias, logits,
                                                                                logits, route_ids, route_weights);
    status = cudaGetLastError();
  }
  const std::size_t count_bytes = static_cast<std::size_t>(f->owned) * 4;
  if (status == cudaSuccess) status = cudaMemsetAsync(device_counts, 0, count_bytes, s);
  if (status == cudaSuccess) {
    predict_counts_kernel<<<(total * kTopK + 255) / 256, 256, 0, s>>>(route_ids, total * kTopK, f->first, f->owned,
                                                                      device_counts);
    status = cudaGetLastError();
  }
  if (status == cudaSuccess)
    status = cudaMemcpyAsync(f->host, device_counts, count_bytes, cudaMemcpyDeviceToHost, s);
  // Always drain: partial()'s shared Expert reuses the scratch.
  const cudaError_t drained = cudaStreamSynchronize(s);
  if (status == cudaSuccess) status = drained;
  if (status != cudaSuccess) return status;
  std::memcpy(counts, f->host, count_bytes);
  return cudaSuccess;
}

extern "C" cudaError_t mirage_v41_prefill_ffn_partial(MirageV41PrefillFfn* f, float** y, size_t* count,
                                                      cudaStream_t stream) {
  using namespace v41_prefill;
  if (f == nullptr || !f->routed || y == nullptr || count == nullptr) return cudaErrorInvalidValue;
  if (f->colsplit) {
    // The remaining waves, in order; one whose Experts never all arrived is
    // an Expert with rows that never arrived.
    if (cudaError_t status = launch_colsplit_ready(f, stream); status != cudaSuccess) return status;
    if (f->split_waves.next() != f->split_waves.waves()) return cudaErrorInvalidValue;
  } else {
    // Every queued pair fits once the frontier reaches it: drain in window steps.
    while (f->queued_pairs > 0) {
      const int before = f->queued_pairs;
      if (cudaError_t status = launch_queued(f, stream); status != cudaSuccess) return status;
      if (f->queued_pairs == before) return cudaErrorInvalidValue;  // stuck: the frontier Expert never arrived
    }
    if (f->combined != f->offsets[f->owned]) return cudaErrorInvalidValue;  // an Expert with rows never arrived
  }
  if (f->rows > 0) {
    cudaError_t status = cudaSuccess;
    if (f->colsplit) {  // rows without a pair in group g: G_g = +0
      if (!f->span_m1_y) {
        colsplit_zero_kernel<<<static_cast<unsigned>(f->rows), 320, 0, stream>>>(
            f->ptr<int32_t>(f->at.row_pair), f->ptr<int32_t>(f->at.row_count), colsplit_groups(f),
            f->ptr<float>(f->at.y));
        status = cudaGetLastError();
      }
    } else if (!f->one_stream) {  // tiny layers: plan_small_kernel wrote these rows' +0
      zero_rows_kernel<<<static_cast<unsigned>(f->rows), 320, 0, stream>>>(f->ptr<int32_t>(f->at.row_count),
                                                                          f->ptr<float>(f->at.y));
      status = cudaGetLastError();
    }
    // The shared Expert reuses the wave h buffers: after the last down GEMM
    // (the side stream is behind it already when there were waves). Tiny
    // layers (one_stream, including verify spans) keep shared on the caller
    // stream so finish() does not pay a cross-stream wait for side_done.
    const cudaStream_t shared_stream =
        (f->one_stream || f->side == nullptr || f->branch_layer) ? stream : f->side;
    if (shared_stream != stream) {
      if (status == cudaSuccess) status = cudaEventRecord(f->down_done, stream);
      if (status == cudaSuccess) status = cudaStreamWaitEvent(shared_stream, f->down_done, 0);
    }
    if (status == cudaSuccess) status = f->branch_layer ? launch_shared_split(f, stream) : launch_shared(f, shared_stream);
    if (status == cudaSuccess) status = cudaEventRecord(f->side_done, shared_stream);
    // y is complete in `stream` order once the last combine has run.
    if (status == cudaSuccess && !f->one_stream)
      status = cudaStreamWaitEvent(stream, f->combine_done, 0);
    if (status != cudaSuccess) return status;
  }
#ifdef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
  if (f->backend == V41ExpertBackend::nvfp4_v1 && f->rows > 0) {
    // Projection failures are carried as NaNs on device. Every nonempty
    // NVFP4 prefill must reject them before publishing the partial; unlike
    // decode, this context has no deferred sticky finite check.
    auto* flag = f->ptr<int>(f->at.status);
    cudaError_t status = cudaMemsetAsync(flag, 0, sizeof(int), stream);
    if (status == cudaSuccess)
      status = mirage::backends::deepseek_v41_ffn::nvfp4_check_finite(
          f->ptr<float>(f->at.y), f->rows * kHidden, flag, stream);
    int invalid = 0;
    if (status == cudaSuccess)
      status = cudaMemcpyAsync(&invalid, flag, sizeof(int), cudaMemcpyDeviceToHost, stream);
    if (status == cudaSuccess) status = cudaStreamSynchronize(stream);
    if (status != cudaSuccess) return status;
    if (invalid) return cudaErrorInvalidValue;
  }
#endif
  if (f->colsplit && f->rows > 0) {
    // The fold of the group sums on this rank's part (the official
    // reduction), then every part on every rank: rank-major
    // [world][rows][part], read so by finish(). Span M1 already wrote the fold
    // into slot rank (the other slots are +0); zero/fold would wipe rows
    // whose routes all sit in other groups.
    if (!f->span_m1_y) {
      const long long count = static_cast<long long>(f->rows) * part_of(f);
      colsplit_fold_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
          f->ptr<float>(f->at.y), colsplit_groups(f), count);
      if (cudaError_t status = cudaGetLastError(); status != cudaSuccess) return status;
    }
    if (f->branch_layer) {
      // P1: this rank's branch part in place over its shared part, then the
      // BF16 parts of every rank (half the bytes of the FP32 y parts). y
      // itself stays this rank's: partial() publishes no y.
      const long long pairs = static_cast<long long>(f->rows) * part_of(f) / 2;
      auto* shared_slot = f->ptr<uint16_t>(f->at.shared) + static_cast<std::size_t>(f->split_rank) * f->rows * part_of(f);
      branch_part_kernel<<<static_cast<unsigned>((pairs + 255) / 256), 256, 0, stream>>>(colsplit_y(f, 0), shared_slot,
                                                                                        pairs);
      if (cudaError_t status = cudaGetLastError(); status != cudaSuccess) return status;
      if (f->split_gather(f->split_opaque, f->ptr<uint16_t>(f->at.shared),
                          static_cast<size_t>(f->rows) * static_cast<size_t>(part_of(f)) / 2, stream) == 0)
        return cudaErrorLaunchFailure;
      *y = nullptr;
      *count = 0;
      f->partial_done = true;
      return cudaSuccess;
    }
    if (f->split_gather(f->split_opaque, f->ptr<float>(f->at.y),
                        static_cast<size_t>(f->rows) * static_cast<size_t>(part_of(f)), stream) == 0)
      return cudaErrorLaunchFailure;
  }
  *y = f->ptr<float>(f->at.y);
  *count = static_cast<size_t>(f->rows) * kHidden;
  f->partial_done = true;
  return cudaSuccess;
}

extern "C" cudaError_t mirage_v41_prefill_ffn_finish(MirageV41PrefillFfn* f, const MirageV41PrefillHc* hc,
                                                     void* branch, cudaStream_t stream) {
  using namespace v41_prefill;
  if (f == nullptr || !f->partial_done || (hc == nullptr && branch == nullptr) ||
      (hc != nullptr && (hc->residual == nullptr || hc->post == nullptr || hc->comb == nullptr ||
                         hc->output == nullptr)))
    return cudaErrorInvalidValue;
  if (f->rows > 0) {
    // one_stream: shared already ran on `stream` in partial(); skip the wait.
    if (!f->one_stream) {
      if (cudaError_t status = cudaStreamWaitEvent(stream, f->side_done, 0); status != cudaSuccess)
        return status;
    }
    MirageV41PrefillHc view{};
    if (hc != nullptr) view = *hc;
    if (f->branch_layer)
      finish_branch_kernel<<<dim3(kHidden / 2 / 256, static_cast<unsigned>(f->rows)), 256, 0, stream>>>(
          f->ptr<uint16_t>(f->at.shared), f->ptr<int32_t>(f->at.row_ids), view, static_cast<uint16_t*>(branch),
          f->rows, part_of(f));
    else
      finish_kernel<<<dim3(kHidden / 2 / 256, static_cast<unsigned>(f->rows)), 256, 0, stream>>>(
          f->ptr<float>(f->at.y), f->ptr<uint16_t>(f->at.shared), f->ptr<int32_t>(f->at.row_ids), view,
          static_cast<uint16_t*>(branch), f->colsplit ? f->rows : 0, f->colsplit ? kHidden / f->split_world : 0);
    if (cudaError_t status = cudaGetLastError(); status != cudaSuccess) return status;
  }
  reset_layer(f);
  return cudaSuccess;
}

// The same finish over rows computed elsewhere (M10: the verify span's layer
// through the TP4 decode Window): partial FP32 [rows][5120] (the folded routed
// sum of every rank's columns) and shared BF16 [rows][5120], compact row i =
// super-chunk row i. Touches no context state.
extern "C" cudaError_t mirage_v41_prefill_ffn_finish_rows(const float* partial, const void* shared, int rows,
                                                          const MirageV41PrefillHc* hc, cudaStream_t stream) {
  using namespace v41_prefill;
  if (rows <= 0) return rows == 0 ? cudaSuccess : cudaErrorInvalidValue;
  if (partial == nullptr || shared == nullptr || hc == nullptr || hc->residual == nullptr || hc->post == nullptr ||
      hc->comb == nullptr || hc->output == nullptr)
    return cudaErrorInvalidValue;
  finish_kernel<<<dim3(kHidden / 2 / 256, static_cast<unsigned>(rows)), 256, 0, stream>>>(
      partial, static_cast<const uint16_t*>(shared), nullptr, *hc, nullptr, 0, 0);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_v41_prefill_ffn_debug(const MirageV41PrefillFfn* f, MirageV41PrefillFfnDebug* out) {
  if (f == nullptr || out == nullptr) return cudaErrorInvalidValue;
  out->rows = f->rows;
  out->row_ids = f->ptr<int32_t>(f->at.row_ids);
  out->route_ids = f->ptr<int32_t>(f->at.route_ids);
  out->route_weights = f->ptr<float>(f->at.route_weights);
  out->x_fp8 = f->ptr<uint8_t>(f->at.x_fp8);
  out->x_scale = f->ptr<float>(f->at.x_scale);
  out->shared = f->ptr<uint16_t>(f->at.shared);
  out->y = f->ptr<float>(f->at.y);
  out->pair_row = f->ptr<int32_t>(f->at.pair_row);
  out->row_pair = f->ptr<int32_t>(f->at.row_pair);
  out->row_count = f->ptr<int32_t>(f->at.row_count);
  out->h = f->ptr<uint8_t>(f->at.h);
  out->h_scale = f->ptr<float>(f->at.h_scale);
  out->pair_out = f->ptr<uint16_t>(f->at.pair_out);
  out->total_pairs = f->offsets[f->owned];
  out->waves = f->waves;
  out->small_rows = f->small_rows;
  out->one_stream = f->one_stream ? 1 : 0;
  return cudaSuccess;
}

extern "C" cudaError_t mirage_v41_prefill_ffn_debug_staged_w2(
    const MirageV41PrefillFfn* f, std::uint64_t* calls) {
  if (f == nullptr || calls == nullptr) return cudaErrorInvalidValue;
  *calls = f->nv_staged_w2_calls;
  return cudaSuccess;
}

extern "C" cudaError_t mirage_v41_prefill_ffn_debug_capture(MirageV41PrefillFfn* f, uint16_t* gate, uint16_t* up,
                                                            uint16_t* h) {
  if (f == nullptr) return cudaErrorInvalidValue;
  f->debug_gate = gate;
  f->debug_up = up;
  f->debug_h = h;
  return cudaSuccess;
}

extern "C" cudaError_t mirage_v41_prefill_ffn_small_path(MirageV41PrefillFfn* f, int enabled) {
  if (f == nullptr || (enabled != 0 && enabled != 1) || f->pending || f->routed) return cudaErrorInvalidValue;
  f->small_enabled = enabled != 0;
  return cudaSuccess;
}

extern "C" cudaError_t mirage_v41_prefill_ffn_branch_gather(MirageV41PrefillFfn* f, int enabled) {
  if (f == nullptr || (enabled != 0 && enabled != 1) || f->pending || f->routed) return cudaErrorInvalidValue;
  if (enabled != 0 && !(f->colsplit && f->split_world == 4 && f->backend == V41ExpertBackend::mxfp4_v1))
    return cudaErrorInvalidValue;
  f->branch_gather = enabled != 0;
  return cudaSuccess;
}

extern "C" cudaError_t mirage_v41_prefill_ffn_parts_fp8(MirageV41PrefillFfn* f, int enabled) {
  if (f == nullptr || (enabled != 0 && enabled != 1) || f->pending || f->routed) return cudaErrorInvalidValue;
  if (enabled != 0 && !(f->colsplit && f->split_world == 4 && f->backend == V41ExpertBackend::mxfp4_v1))
    return cudaErrorInvalidValue;
  f->parts_fp8 = enabled != 0;
  return cudaSuccess;
}

extern "C" cudaError_t mirage_v41_prefill_ffn_tile_rows(MirageV41PrefillFfn* f, int rows) {
  if (f == nullptr || (rows != 0 && rows != 64 && rows != 128)) return cudaErrorInvalidValue;
  f->forced_bm = rows;
  return cudaSuccess;
}

namespace v41_prefill {
__global__ void swiglu_probe_kernel(const uint16_t* __restrict__ gate, const uint16_t* __restrict__ up,
                                    const float* __restrict__ weight, uint16_t* __restrict__ out,
                                    long long count) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float g = bf16_bits_to_float(gate[i]), u = bf16_bits_to_float(up[i]);
  const float h = weight != nullptr ? weighted_swiglu(g, u, weight[i]) : plain_swiglu(g, u);
  out[i] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
}
}  // namespace v41_prefill

extern "C" cudaError_t mirage_v41_prefill_swiglu_probe(const uint16_t* gate, const uint16_t* up, const float* weight,
                                                       uint16_t* out, long long count, cudaStream_t stream) {
  if (count <= 0) return count == 0 ? cudaSuccess : cudaErrorInvalidValue;
  if (gate == nullptr || up == nullptr || out == nullptr) return cudaErrorInvalidValue;
  v41_prefill::swiglu_probe_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(gate, up, weight,
                                                                                                  out, count);
  return cudaGetLastError();
}
