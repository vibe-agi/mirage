// TP4 colsplit4 decode of the official MXFP4 routed experts (contract:
// mxfp4_colsplit_v41.cuh). The FP4 GEMV twin's device code is reused verbatim
// from cuda/fp4_gemv_m1.cu, whose cubin is SHA-pinned and therefore not
// refactored: it is included here with its extern "C" entry points renamed, so
// this translation unit (linked into the Plugin library) never collides with
// the executables that compile fp4_gemv_m1.cu themselves.
#define mirage_v41_fp4_gemv_m1_k5120 mirage_v41_colsplit4_fp4_gemv_m1_k5120
#define mirage_v41_fp4_gemv_m1_k2304 mirage_v41_colsplit4_fp4_gemv_m1_k2304
#define mirage_v41_fp4_down_combine_k2304 mirage_v41_colsplit4_fp4_down_combine_k2304
#define mirage_v41_fp4_gemv_m1_batched mirage_v41_colsplit4_fp4_gemv_m1_batched
#define mirage_v41_fp4_gemv_m1 mirage_v41_colsplit4_fp4_gemv_m1
#define mirage_v41_fp4_down_combine mirage_v41_colsplit4_fp4_down_combine
#include "fp4_gemv_m1.cu"
#undef mirage_v41_fp4_gemv_m1_k5120
#undef mirage_v41_fp4_gemv_m1_k2304
#undef mirage_v41_fp4_down_combine_k2304
#undef mirage_v41_fp4_gemv_m1_batched
#undef mirage_v41_fp4_gemv_m1
#undef mirage_v41_fp4_down_combine

#include "mxfp4_colsplit_v41.cuh"
#include "mirage/backends/deepseek_v41_ffn/decode_twins_v41.h"
#include "mirage/backends/deepseek_v41_ffn/mxfp4_colsplit.hpp"
#include "pdl_launch_v41.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <utility>

extern "C" cudaError_t mirage_deepseek_v41_fp8_gemv_m1(const void* a, const void* b, void* c,
                                                       const void* scales_a, const void* scales_b,
                                                       int n, int k, cudaStream_t stream);

namespace mirage::backends::deepseek_v41_ffn::mxfp4_colsplit4 {
namespace {

// A1e: the multi-row Window's kernels (rows_* and fp8_rows_gemv) start with
// MIRAGE_V41_PDL_ENTRY and are programmatic dependent launches: each waits for
// its predecessor before touching memory, so the bytes are those of ordinary
// launches; only the kernel boundaries overlap. MIRAGE_V41_WINDOW_PDL=0 (or
// MIRAGE_V41_PDL=0): ordinary launches.
bool window_pdl_enabled() noexcept {
  static const bool enabled = [] {
    const char* value = std::getenv("MIRAGE_V41_WINDOW_PDL");
    return mirage_v41_pdl_enabled() && !(value != nullptr && value[0] == '0');
  }();
  return enabled;
}
template <class... Params, class... Args>
cudaError_t pdl_launch(void (*kernel)(Params...), dim3 grid, dim3 block, std::size_t shared_bytes,
                       cudaStream_t stream, Args&&... args) {
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = shared_bytes;
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = window_pdl_enabled() ? 1U : 0U;
  return cudaLaunchKernelEx(&config, kernel, std::forward<Args>(args)...);
}

namespace n = colsplit_n;
constexpr std::size_t kStride = 640;  // staging row stride (the widest rank's W1/W3 rows)
constexpr std::size_t kSharedUp = 576, kSharedDown = 1280;
// Per-token workspace (256-aligned offsets; later phases reuse dead regions):
//   up:   x E4M3 [5120] + scales [160]; gate / up BF16 [6][640] each; shared
//         gate / up BF16 [576]; staging BF16 [4][7][640]
//   down: h E4M3 [7][2304] + scales [7][72] over gate / up; the rebuilt BF16
//         rows [7][2304], then the output pack [4][1920] FP32 over them
constexpr std::size_t kX = 0, kXs = 5120, kGate = 5376, kUp = kGate + 6 * kStride * 2,
                      kSharedGate = kUp + 6 * kStride * 2, kSharedUpRow = kSharedGate + kSharedUp * 2,
                      kStaging = kSharedUpRow + kSharedUp * 2, kRows = kStaging + 4 * 7 * kStride * 2,
                      kPack = kRows, kH = kGate, kHs = kH + 7 * 2304, kEnd = kRows + 7 * 2304 * 2;
static_assert(kSharedUpRow + kSharedUp * 2 <= kStaging && kStaging % 256 == 0 && kRows % 256 == 0);
static_assert(kHs + 7 * 72 <= kStaging && 4 * 1920 * 4 <= 7 * 2304 * 2 && kEnd == token_workspace_bytes);

unsigned rows_of(bool shared) { return shared ? 7U : 6U; }

// glue.cu deepseek_v41_weighted_swiglu / deepseek_v41_swiglu, same source
// expressions (this TU is built -O3 without fast math, as the glue cubin).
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

// Route z's weighted SwiGLU of this rank's columns into its staging row.
__global__ void route_swiglu(Token token, const float* route_weights, const __nv_bfloat16* gate,
                             const __nv_bfloat16* up, __nv_bfloat16* staging, unsigned rows) {
  const int route = static_cast<int>(blockIdx.y), i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int width = static_cast<int>(n::up_rows(4, token.rank));
  if (i >= width) return;
  const float value = weighted_swiglu(__bfloat162float(gate[route * kStride + i]),
                                      __bfloat162float(up[route * kStride + i]), route_weights[token.ordinals[route]]);
  staging[(static_cast<std::size_t>(token.rank) * rows + route) * kStride + i] = __float2bfloat16_rn(value);
}
__global__ void shared_swiglu(unsigned rank, const __nv_bfloat16* gate, const __nv_bfloat16* up,
                              __nv_bfloat16* staging) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= static_cast<int>(kSharedUp)) return;
  staging[(static_cast<std::size_t>(rank) * 7 + 6) * kStride + i] =
      __float2bfloat16_rn(plain_swiglu(__bfloat162float(gate[i]), __bfloat162float(up[i])));
}
// Full 2304-element rows from every rank's staging parts (row 6: the shared
// Expert's 576-column quarters).
__global__ void rebuild_rows(const __nv_bfloat16* staging, unsigned rows, __nv_bfloat16* out) {
  const int row = static_cast<int>(blockIdx.y), i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= 2304) return;
  std::size_t at;
  if (row == 6) {
    at = (static_cast<std::size_t>(i / kSharedUp) * rows + 6) * kStride + i % kSharedUp;
  } else {
    const auto r = n::up_rank_of(4, static_cast<std::size_t>(i));
    at = (static_cast<std::size_t>(r) * rows + row) * kStride + (static_cast<std::size_t>(i) - n::up_begin(4, r));
  }
  out[static_cast<std::size_t>(row) * 2304 + i] = staging[at];
}

// The routes' down GEMVs over this rank's 1280 W2 rows (CTA x = 8 columns,
// warp r = route r, exactly mirage_v41_fp4_down_combine_k2304's per-route
// chain), then per column the group sums from +0 (memset + add_bf16_to_fp32
// per route in order) and their fold.
struct DownArgs {
  const std::uint8_t* a[6];
  const std::uint8_t* sa[6];
  const std::uint8_t* b[6];
  const std::uint8_t* sb[6];
  unsigned group_end[4];
  float* out;
  int* nonfinite;
  int count;
};
__global__ void __launch_bounds__(MIRAGE_V41_FP4_COMBINE_THREADS) down_fold(DownArgs p) {
  constexpr int K = 2304;
  __shared__ __align__(16) std::uint8_t activation[6][act_smem_bytes<K>];
  __shared__ __align__(16) std::uint8_t smem[6][kWarpSmem];
  __shared__ __nv_bfloat16 result[6][8];
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int column0 = static_cast<int>(blockIdx.x) * 8;
  for (int route = 0; route < p.count; ++route)
    stage_activation<K>(p.a[route], p.sa[route], activation[route], static_cast<int>(threadIdx.x),
                        MIRAGE_V41_FP4_COMBINE_THREADS);
  __syncthreads();
  if (warp < p.count) {
    const WarpTask task{p.b[warp] + static_cast<std::size_t>(column0) * (K / 2),
                        p.sb[warp] + static_cast<std::size_t>(column0) * (K / 32)};
    float acc0, acc1;
    warp_columns<K>(task, activation[warp], smem[warp], lane, acc0, acc1);
    if (lane < 4)
      reinterpret_cast<__nv_bfloat162*>(result[warp])[lane] =
          __halves2bfloat162(__float2bfloat16_rn(acc0), __float2bfloat16_rn(acc1));
  }
  __syncthreads();
  if (threadIdx.x < 8) {
    const int column = static_cast<int>(threadIdx.x);
    float y = 0.0F;
    bool bad = false;
    unsigned begin = 0;
    for (unsigned g = 0; g < 4; ++g) {
      float sum = 0.0F;
      for (unsigned route = begin; route < p.group_end[g]; ++route)
        sum = __fadd_rn(sum, __bfloat162float(result[route][column]));
      begin = p.group_end[g];
      bad = bad || !isfinite(sum);
      y = g == 0 ? sum : __fadd_rn(y, sum);
    }
    if (bad && p.nonfinite != nullptr) atomicExch(p.nonfinite, 1);
    p.out[column0 + column] = y;
  }
}

__global__ void unpack_kernel(const float* pack, float* partial, __nv_bfloat16* shared) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= 5120) return;
  const int r = i / 1280, c = i % 1280;
  const float* part = pack + static_cast<std::size_t>(r) * (shared != nullptr ? 1920 : 1280);
  partial[i] = part[c];
  if (shared != nullptr) shared[i] = reinterpret_cast<const __nv_bfloat16*>(part + 1280)[c];
}

bool valid(const Token& token, const void* workspace) {
  if (workspace == nullptr || reinterpret_cast<std::uintptr_t>(workspace) % 256 != 0 || token.rank >= 4 ||
      token.count < 1 || token.count > 6 || token.group_end[3] != token.count)
    return false;
  for (unsigned g = 1; g < 4; ++g)
    if (token.group_end[g] < token.group_end[g - 1]) return false;
  for (unsigned r = 0; r < token.count; ++r)
    if (token.blocks[r] == nullptr || reinterpret_cast<std::uintptr_t>(token.blocks[r]) % alignment != 0 ||
        token.ordinals[r] >= 6)
      return false;
  return true;
}

cudaError_t shared_up(unsigned rank, const SharedWeights& shared, std::uint8_t* base, cudaStream_t stream) noexcept;
cudaError_t shared_up_gemvs(unsigned rank, const SharedWeights& shared, std::uint8_t* base, cudaStream_t stream) noexcept;
cudaError_t shared_down(unsigned rank, const SharedWeights& shared, std::uint8_t* base, void* token_workspace,
                        cudaStream_t stream) noexcept;

}  // namespace

void* staging(void* token_workspace) noexcept { return static_cast<std::uint8_t*>(token_workspace) + kStaging; }
std::size_t staging_words(bool shared) noexcept { return rows_of(shared) * kStride / 2; }
float* pack(void* token_workspace) noexcept {
  return reinterpret_cast<float*>(static_cast<std::uint8_t*>(token_workspace) + kPack);
}
std::size_t output_words(bool shared) noexcept { return shared ? 1920 : 1280; }

cudaError_t up(const __nv_bfloat16* hidden, const float* route_weights, const Token& token,
               const SharedWeights* shared, void* token_workspace, cudaStream_t stream) noexcept {
  if (hidden == nullptr || route_weights == nullptr || !valid(token, token_workspace)) return cudaErrorInvalidValue;
  auto* base = static_cast<std::uint8_t*>(token_workspace);
  const unsigned rows = rows_of(shared != nullptr);
  const auto width = static_cast<int>(n::up_rows(4, token.rank));
  cudaError_t status = mirage_v41_act_quant(hidden, base + kX, base + kXs, 1, 5120, stream);
  if (status != cudaSuccess) return status;
  MirageV41Fp4Batch batch{};
  batch.count = static_cast<int>(2 * token.count);
  for (unsigned r = 0; r < token.count; ++r)
    for (unsigned half = 0; half < 2; ++half) {
      const auto* block = static_cast<const std::uint8_t*>(token.blocks[r]);
      const unsigned m = 2 * r + half;
      batch.a[m] = base + kX;
      batch.sa[m] = base + kXs;
      batch.b[m] = block + view_offset(half != 0 ? 4 : 0, token.rank);
      batch.sb[m] = block + view_offset(half != 0 ? 5 : 1, token.rank);
      batch.c[m] = reinterpret_cast<std::uint16_t*>(base + (half != 0 ? kUp : kGate) + r * kStride * 2);
    }
  if ((status = mirage_v41_colsplit4_fp4_gemv_m1_batched(&batch, width, 5120, stream)) != cudaSuccess)
    return status;
  route_swiglu<<<dim3(static_cast<unsigned>((width + 255) / 256), token.count), 256, 0, stream>>>(
      token, route_weights, reinterpret_cast<const __nv_bfloat16*>(base + kGate),
      reinterpret_cast<const __nv_bfloat16*>(base + kUp), reinterpret_cast<__nv_bfloat16*>(base + kStaging), rows);
  if ((status = cudaGetLastError()) != cudaSuccess || shared == nullptr) return status;
  return shared_up(token.rank, *shared, base, stream);
}

namespace {
// The shared Expert's W1/W3 quarter of this rank and its SwiGLU staging row
// (phase 1; identical for the host-routed and device-routed token).
// The shared Expert's W1 / W3 quarter of this rank (two FP8 GEMVs).
cudaError_t shared_up_gemvs(unsigned rank, const SharedWeights& shared, std::uint8_t* base, cudaStream_t stream) noexcept {
  const std::size_t first = kSharedUp * rank;
  cudaError_t status;
  if ((status = mirage_deepseek_v41_fp8_gemv_m1(base + kX, static_cast<const std::uint8_t*>(shared.w1) + first * 5120,
                                                base + kSharedGate, base + kXs,
                                                static_cast<const std::uint8_t*>(shared.w1_scale) + first / 32 * 160,
                                                static_cast<int>(kSharedUp), 5120, stream)) != cudaSuccess)
    return status;
  return mirage_deepseek_v41_fp8_gemv_m1(base + kX, static_cast<const std::uint8_t*>(shared.w3) + first * 5120,
                                         base + kSharedUpRow, base + kXs,
                                         static_cast<const std::uint8_t*>(shared.w3_scale) + first / 32 * 160,
                                         static_cast<int>(kSharedUp), 5120, stream);
}
cudaError_t shared_up(unsigned rank, const SharedWeights& shared, std::uint8_t* base, cudaStream_t stream) noexcept {
  const cudaError_t status = shared_up_gemvs(rank, shared, base, stream);
  if (status != cudaSuccess) return status;
  shared_swiglu<<<static_cast<unsigned>((kSharedUp + 255) / 256), 256, 0, stream>>>(
      rank, reinterpret_cast<const __nv_bfloat16*>(base + kSharedGate),
      reinterpret_cast<const __nv_bfloat16*>(base + kSharedUpRow), reinterpret_cast<__nv_bfloat16*>(base + kStaging));
  return cudaGetLastError();
}
// The shared Expert's W2 quarter into the output pack (phase 2).
cudaError_t shared_down(unsigned rank, const SharedWeights& shared, std::uint8_t* base, void* token_workspace,
                        cudaStream_t stream) noexcept {
  const std::size_t first = kSharedDown * rank;
  auto* out = pack(token_workspace) + rank * output_words(true) + 1280;
  return mirage_deepseek_v41_fp8_gemv_m1(base + kH + 6 * 2304, static_cast<const std::uint8_t*>(shared.w2) + first * 2304,
                                         out, base + kHs + 6 * 72,
                                         static_cast<const std::uint8_t*>(shared.w2_scale) + first / 32 * 72,
                                         static_cast<int>(kSharedDown), 2304, stream);
}
}  // namespace

cudaError_t down(const Token& token, const SharedWeights* shared, void* token_workspace, float* routed,
                 int* nonfinite, cudaStream_t stream) noexcept {
  if (routed == nullptr || !valid(token, token_workspace)) return cudaErrorInvalidValue;
  auto* base = static_cast<std::uint8_t*>(token_workspace);
  const unsigned rows = rows_of(shared != nullptr);
  rebuild_rows<<<dim3(9, rows), 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(base + kStaging), rows,
                                                   reinterpret_cast<__nv_bfloat16*>(base + kRows));
  cudaError_t status = cudaGetLastError();
  if (status == cudaSuccess)
    status = mirage_v41_act_quant(base + kRows, base + kH, base + kHs, static_cast<int>(rows), 2304, stream);
  if (status != cudaSuccess) return status;
  DownArgs args{};
  args.count = static_cast<int>(token.count);
  for (unsigned g = 0; g < 4; ++g) args.group_end[g] = token.group_end[g];
  for (unsigned r = 0; r < token.count; ++r) {
    const auto* block = static_cast<const std::uint8_t*>(token.blocks[r]);
    args.a[r] = base + kH + r * 2304;
    args.sa[r] = base + kHs + r * 72;
    args.b[r] = block + view_offset(2, token.rank);
    args.sb[r] = block + view_offset(3, token.rank);
  }
  args.out = routed;
  args.nonfinite = nonfinite;
  down_fold<<<static_cast<unsigned>(down_rows / 8), MIRAGE_V41_FP4_COMBINE_THREADS, 0, stream>>>(args);
  if ((status = cudaGetLastError()) != cudaSuccess || shared == nullptr) return status;
  return shared_down(token.rank, *shared, base, token_workspace, stream);
}

cudaError_t unpack(const float* packed, float* partial, __nv_bfloat16* shared_output, cudaStream_t stream) noexcept {
  if (packed == nullptr || partial == nullptr) return cudaErrorInvalidValue;
  unpack_kernel<<<20, 256, 0, stream>>>(packed, partial, shared_output);
  return cudaGetLastError();
}

// ---- Device-routed decode -----------------------------------------------------
// The route built on the device by every CTA that needs it: the host-routed
// Token's blocks / ordinals / group_end in (expert id, ordinal) order. The six
// ids are 24 B (L1-broadcast), the sort a handful of instructions; no
// separate preparation launch. An id outside [0, 384) or repeated within the
// token sets status bit 1 and the CTA returns before touching any weights
// (uniform across the CTA: no divergence at its barriers).
namespace {

struct Route {
  const std::uint8_t* blocks[6];
  unsigned ordinals[6];
  unsigned group_end[4];
};

__device__ __forceinline__ bool resolve_route(const std::int32_t* ids_in, const void* const* table, unsigned* status,
                                              Route& route) {
  int ids[6];
  bool ok = true;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    ids[i] = ids_in[i];
    ok = ok && ids[i] >= 0 && ids[i] < 384;
  }
  // Rank by counting (ids are unique within a valid token, so the ranks are
  // a permutation): the same ascending-id order as the host path's sort, with
  // every index a compile-time constant (registers, no local memory).
  int rank_of[6];
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    int rank = 0;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      rank += (ids[j] < ids[i]) ? 1 : 0;
      ok = ok && (i == j || ids[j] != ids[i]);
    }
    rank_of[i] = rank;
  }
  if (!ok) {
    if (threadIdx.x == 0) atomicOr(status, status_invalid_route);
    return false;
  }
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    int id = 0;
    unsigned ordinal = 0;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      id = rank_of[i] == k ? ids[i] : id;
      ordinal = rank_of[i] == k ? static_cast<unsigned>(i) : ordinal;
    }
    route.blocks[k] = static_cast<const std::uint8_t*>(table[id]);
    route.ordinals[k] = ordinal;
  }
  // group_end[g] = the routes with expert id below (g + 1) * 96
  // (colsplit_n::route_group_ends on the sorted ids).
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    unsigned end = 0;
#pragma unroll
    for (int i = 0; i < 6; ++i) end += ids[i] < (g + 1) * 96 ? 1U : 0U;
    route.group_end[g] = end;
  }
  return true;
}

// warp_columns (fp4_gemv_m1.cu) with `Ahead` steps of weights in flight per
// lane instead of two: the same loads, smem slots, conversions and the same
// kb-ordered FMA chain per column (bit-identical results), only issued
// earlier. steps % Ahead == 0 keeps the slot parity (step & 1) exact.
template <int K, int Ahead>
__device__ __forceinline__ void warp_columns_ring(const WarpTask& task, const std::uint8_t* activation,
                                                  std::uint8_t* smem, int lane, float& acc0, float& acc1) {
  constexpr int steps = K / (32 * kKbPerStep);
  constexpr int row_bytes = K / 2, scale_row = K / 32;
  static_assert(K % (32 * kKbPerStep) == 0 && steps >= Ahead && Ahead >= 2 && steps % Ahead == 0);
  float* scratch = reinterpret_cast<float*>(smem + 2 * kSlotBytes);
  const int group = lane >> 2, quad = lane & 3;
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
  const int scale_low = (copy_row >> 1) * 16 + chunk * 2 + (copy_row & 1);
  const int scale_high = ((copy_row + 4) >> 1) * 16 + chunk * 2 + (copy_row & 1);
  const int b_read = group * kRowStride + 4 * (quad >> 1);
  const unsigned halves = (quad & 1) ? 0x7632U : 0x5410U;
  const bool token_lane = lane < 4;
  const auto* act_words = reinterpret_cast<const uint4*>(activation + quad * act_quad_stride<K>);
  const auto* act_scales = reinterpret_cast<const float4*>(activation + 4 * act_quad_stride<K>);
  Step ring[Ahead];
#pragma unroll
  for (int i = 0; i < Ahead; ++i) ring[i] = load(i);
  acc0 = 0.0F;
  acc1 = 0.0F;
  for (int base = 0; base < steps; base += Ahead) {
#pragma unroll
    for (int i = 0; i < Ahead; ++i) {
      const int step = base + i;
      __syncwarp();  // every lane is done with slot step%2 (step - 2) and scratch
      std::uint8_t* slot = smem + (step & 1) * kSlotBytes;
      *reinterpret_cast<uint4*>(slot + b_dst) = ring[i].low;
      *reinterpret_cast<uint4*>(slot + b_dst + 4 * kRowStride) = ring[i].high;
      scratch[scale_low] = e8m0(ring[i].scale_low);
      scratch[scale_high] = e8m0(ring[i].scale_high);
      if (step + Ahead < steps) ring[i] = load(step + Ahead);
      __syncwarp();  // the step's weights and converted scales are visible
      float4 sb[4], sa[2];
      uint4 frag[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        sb[j] = reinterpret_cast<const float4*>(scratch)[quad * 4 + j];
        frag[j] = token_lane ? act_words[step * 4 + j] : make_uint4(0U, 0U, 0U, 0U);
      }
      sa[0] = act_scales[step * 2];
      sa[1] = act_scales[step * 2 + 1];
      const float scale_a[8]{sa[0].x, sa[0].y, sa[0].z, sa[0].w, sa[1].x, sa[1].y, sa[1].z, sa[1].w};
      const float scale_b0[8]{sb[0].x, sb[0].z, sb[1].x, sb[1].z, sb[2].x, sb[2].z, sb[3].x, sb[3].z};
      const float scale_b1[8]{sb[0].y, sb[0].w, sb[1].y, sb[1].w, sb[2].y, sb[2].w, sb[3].y, sb[3].w};
      const unsigned frag_a0[8]{frag[0].x, frag[0].z, frag[1].x, frag[1].z, frag[2].x, frag[2].z, frag[3].x, frag[3].z};
      const unsigned frag_a2[8]{frag[0].y, frag[0].w, frag[1].y, frag[1].w, frag[2].y, frag[2].w, frag[3].y, frag[3].w};
#pragma unroll
      for (int kb = 0; kb < kKbPerStep; ++kb) {
        const unsigned first = *reinterpret_cast<const unsigned*>(slot + b_read + kb * 16);
        const unsigned second = *reinterpret_cast<const unsigned*>(slot + b_read + kb * 16 + 8);
        unsigned b0, b1;
        fp4x8_to_e4m3(__byte_perm(first, second, halves), b0, b1);
        float d0, d1;
        mma_row0(d0, d1, frag_a0[kb], frag_a2[kb], b0, b1);
        acc0 = __fmaf_rn(__fmul_rn(d0, scale_a[kb]), scale_b0[kb], acc0);
        acc1 = __fmaf_rn(__fmul_rn(d1, scale_a[kb]), scale_b1[kb], acc1);
      }
    }
  }
}

// The per-column chain of warp_columns, issued `Ahead` steps deep (2 = the
// twin's own schedule).
template <int K, int Ahead>
__device__ __forceinline__ void warp_columns_deep(const WarpTask& task, const std::uint8_t* activation,
                                                  std::uint8_t* smem, int lane, float& acc0, float& acc1) {
  if constexpr (Ahead == 2) warp_columns<K>(task, activation, smem, lane, acc0, acc1);
  else warp_columns_ring<K, Ahead>(task, activation, smem, lane, acc0, acc1);
}

// gemv_batch<5120> (fp4_gemv_m1.cu) with the twelve matrices m = 2 r + half
// (route r's W1 / W3 quarter) resolved from the route: the same grid,
// CTA -> (matrix, columns) map, staging and per-column chain.
struct RoutedUpArgs {
  const std::uint8_t* a;     // x E4M3 [5120]
  const std::uint8_t* sa;    // UE8M0 [160]
  const std::int32_t* ids;   // the Router's six ids
  const void* const* table;  // this rank's block of every expert
  unsigned* status;
  std::uint16_t* gate;       // BF16 [6][kStride]
  std::uint16_t* up;
  std::size_t w1, w1_scale, w3, w3_scale;  // view offsets of this rank
};
template <int Ahead>
__global__ void __launch_bounds__(MIRAGE_V41_FP4_GEMV_THREADS) routed_up_gemv(RoutedUpArgs p, int n) {
  constexpr int K = 5120;
  __shared__ __align__(16) std::uint8_t activation[act_smem_bytes<K>];
  __shared__ __align__(16) std::uint8_t smem[kGemvWarps][kWarpSmem];
  Route route;
  if (!resolve_route(p.ids, p.table, p.status, route)) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int groups = n / 8;
  const int matrix = static_cast<int>(blockIdx.x) * kGemvWarps / groups;
  if (matrix >= 12) return;
  stage_activation<K>(p.a, p.sa, activation, static_cast<int>(threadIdx.x), MIRAGE_V41_FP4_GEMV_THREADS);
  __syncthreads();
  const int column0 = ((static_cast<int>(blockIdx.x) * kGemvWarps + warp) % groups) * 8;
  const int r = matrix >> 1, half = matrix & 1;
  const std::uint8_t* block = route.blocks[r];
  const WarpTask task{block + (half ? p.w3 : p.w1) + static_cast<std::size_t>(column0) * (K / 2),
                      block + (half ? p.w3_scale : p.w1_scale) + static_cast<std::size_t>(column0) * (K / 32)};
  float acc0, acc1;
  warp_columns_deep<K, Ahead>(task, activation, smem[warp], lane, acc0, acc1);
  if (lane < 4)
    reinterpret_cast<__nv_bfloat162*>((half ? p.up : p.gate) + r * kStride + column0)[lane] =
        __halves2bfloat162(__float2bfloat16_rn(acc0), __float2bfloat16_rn(acc1));
}

// Route z's weighted SwiGLU of this rank's columns into its staging row
// (blockIdx.y < 6) and, when the shared Expert is fused, its plain SwiGLU row
// (blockIdx.y == 6): one launch for the seven rows.
__global__ void swiglu_routed(const std::int32_t* ids, const void* const* table, unsigned* status, unsigned rank,
                              const float* route_weights, const __nv_bfloat16* gate, const __nv_bfloat16* up,
                              const __nv_bfloat16* shared_gate, const __nv_bfloat16* shared_up, __nv_bfloat16* staging,
                              unsigned rows) {
  const int row = static_cast<int>(blockIdx.y), i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row == 6) {
    if (i >= static_cast<int>(kSharedUp)) return;
    staging[(static_cast<std::size_t>(rank) * 7 + 6) * kStride + i] =
        __float2bfloat16_rn(plain_swiglu(__bfloat162float(shared_gate[i]), __bfloat162float(shared_up[i])));
    return;
  }
  Route route;
  if (!resolve_route(ids, table, status, route)) return;
  const int width = static_cast<int>(n::up_rows(4, rank));
  if (i >= width) return;
  const float value = weighted_swiglu(__bfloat162float(gate[row * kStride + i]), __bfloat162float(up[row * kStride + i]),
                                      route_weights[route.ordinals[row]]);
  staging[(static_cast<std::size_t>(rank) * rows + row) * kStride + i] = __float2bfloat16_rn(value);
}

// down_fold with the six W2 quarters and the group ends from the route; a
// nonfinite group sum sets status bit 2 instead of the instance flag.
struct RoutedDownArgs {
  const std::uint8_t* a;    // h E4M3 [7][2304]
  const std::uint8_t* sa;   // UE8M0 [7][72]
  const std::int32_t* ids;
  const void* const* table;
  unsigned* status;
  std::size_t w2, w2_scale;  // view offsets of this rank
  float* out;
};
template <int Ahead>
__global__ void __launch_bounds__(MIRAGE_V41_FP4_COMBINE_THREADS) down_fold_routed(RoutedDownArgs p) {
  constexpr int K = 2304;
  __shared__ __align__(16) std::uint8_t activation[6][act_smem_bytes<K>];
  __shared__ __align__(16) std::uint8_t smem[6][kWarpSmem];
  __shared__ __nv_bfloat16 result[6][8];
  Route route;
  if (!resolve_route(p.ids, p.table, p.status, route)) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int column0 = static_cast<int>(blockIdx.x) * 8;
  for (int r = 0; r < 6; ++r)
    stage_activation<K>(p.a + r * 2304, p.sa + r * 72, activation[r], static_cast<int>(threadIdx.x),
                        MIRAGE_V41_FP4_COMBINE_THREADS);
  __syncthreads();
  if (warp < 6) {
    const std::uint8_t* block = route.blocks[warp];
    const WarpTask task{block + p.w2 + static_cast<std::size_t>(column0) * (K / 2),
                        block + p.w2_scale + static_cast<std::size_t>(column0) * (K / 32)};
    float acc0, acc1;
    warp_columns_deep<K, Ahead>(task, activation[warp], smem[warp], lane, acc0, acc1);
    if (lane < 4)
      reinterpret_cast<__nv_bfloat162*>(result[warp])[lane] =
          __halves2bfloat162(__float2bfloat16_rn(acc0), __float2bfloat16_rn(acc1));
  }
  __syncthreads();
  if (threadIdx.x < 8) {
    const int column = static_cast<int>(threadIdx.x);
    float y = 0.0F;
    bool bad = false;
    unsigned begin = 0;
    for (unsigned g = 0; g < 4; ++g) {
      float sum = 0.0F;
      for (unsigned r = begin; r < route.group_end[g]; ++r) sum = __fadd_rn(sum, __bfloat162float(result[r][column]));
      begin = route.group_end[g];
      bad = bad || !isfinite(sum);
      y = g == 0 ? sum : __fadd_rn(y, sum);
    }
    if (bad) atomicOr(p.status, status_nonfinite);
    p.out[column0 + column] = y;
  }
}

// MIRAGE_V41_ROUTED_PREFETCH="<up>,<down>": steps of weights in flight per lane
// in the routed GEMVs (up: 2 = fp4_gemv_m1.cu's schedule, 4, 5, 10; down: 2 =
// the original, 3, 9). Read once; the default is 4,3 (exp13 microbench).
struct RoutedPrefetch {
  int up{4}, down{3};
};
RoutedPrefetch routed_prefetch() noexcept {
  static const RoutedPrefetch value = [] {
    RoutedPrefetch result;
    if (const char* text = std::getenv("MIRAGE_V41_ROUTED_PREFETCH")) {
      int up = 0, down = 0;
      if (std::sscanf(text, "%d,%d", &up, &down) == 2) {
        if (up == 2 || up == 4 || up == 5 || up == 10) result.up = up;
        if (down == 2 || down == 3 || down == 9) result.down = down;
      }
    }
    return result;
  }();
  return value;
}

bool valid_routed(const RoutedIds& route, void* token_workspace) noexcept {
  return route.ids != nullptr && route.blocks != nullptr && route.status != nullptr && token_workspace != nullptr &&
         reinterpret_cast<std::uintptr_t>(token_workspace) % 256 == 0;
}

}  // namespace

cudaError_t up_routed(const __nv_bfloat16* hidden, const float* route_weights, unsigned rank,
                      const SharedWeights* shared, void* token_workspace, const RoutedIds& route,
                      cudaStream_t stream, cudaEvent_t* phases) noexcept {
  const auto phase = [&](int k) { return phases == nullptr || cudaEventRecord(phases[k], stream) == cudaSuccess; };
  if (hidden == nullptr || route_weights == nullptr || rank >= 4 || !valid_routed(route, token_workspace))
    return cudaErrorInvalidValue;
  auto* base = static_cast<std::uint8_t*>(token_workspace);
  const unsigned rows = rows_of(shared != nullptr);
  const auto width = static_cast<int>(n::up_rows(4, rank));
  cudaError_t status = mirage_v41_act_quant(hidden, base + kX, base + kXs, 1, 5120, stream);
  if (status != cudaSuccess) return status;
  // The shared Expert's GEMVs first: the fused SwiGLU below covers its row.
  if (shared != nullptr && (status = shared_up_gemvs(rank, *shared, base, stream)) != cudaSuccess) return status;
  if (!phase(0)) return cudaErrorUnknown;
  const RoutedUpArgs args{base + kX, base + kXs, route.ids, route.blocks, route.status,
                          reinterpret_cast<std::uint16_t*>(base + kGate), reinterpret_cast<std::uint16_t*>(base + kUp),
                          view_offset(0, rank), view_offset(1, rank), view_offset(4, rank), view_offset(5, rank)};
  const auto grid = static_cast<unsigned>(12 * (width / 32));
  switch (routed_prefetch().up) {
    case 2: routed_up_gemv<2><<<grid, MIRAGE_V41_FP4_GEMV_THREADS, 0, stream>>>(args, width); break;
    case 5: routed_up_gemv<5><<<grid, MIRAGE_V41_FP4_GEMV_THREADS, 0, stream>>>(args, width); break;
    case 10: routed_up_gemv<10><<<grid, MIRAGE_V41_FP4_GEMV_THREADS, 0, stream>>>(args, width); break;
    default: routed_up_gemv<4><<<grid, MIRAGE_V41_FP4_GEMV_THREADS, 0, stream>>>(args, width); break;
  }
  if ((status = cudaGetLastError()) != cudaSuccess) return status;
  if (!phase(1)) return cudaErrorUnknown;
  const unsigned columns = static_cast<unsigned>((std::max<int>(width, static_cast<int>(kSharedUp)) + 255) / 256);
  swiglu_routed<<<dim3(columns, rows), 256, 0, stream>>>(
      route.ids, route.blocks, route.status, rank, route_weights, reinterpret_cast<const __nv_bfloat16*>(base + kGate),
      reinterpret_cast<const __nv_bfloat16*>(base + kUp), reinterpret_cast<const __nv_bfloat16*>(base + kSharedGate),
      reinterpret_cast<const __nv_bfloat16*>(base + kSharedUpRow), reinterpret_cast<__nv_bfloat16*>(base + kStaging), rows);
  if ((status = cudaGetLastError()) != cudaSuccess) return status;
  if (!phase(2)) return cudaErrorUnknown;
  return cudaSuccess;
}

cudaError_t down_routed(unsigned rank, const SharedWeights* shared, void* token_workspace, float* routed,
                        const RoutedIds& route, cudaStream_t stream, cudaEvent_t* phases) noexcept {
  const auto phase = [&](int k) { return phases == nullptr || cudaEventRecord(phases[k], stream) == cudaSuccess; };
  if (routed == nullptr || rank >= 4 || !valid_routed(route, token_workspace)) return cudaErrorInvalidValue;
  auto* base = static_cast<std::uint8_t*>(token_workspace);
  const unsigned rows = rows_of(shared != nullptr);
  rebuild_rows<<<dim3(9, rows), 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(base + kStaging), rows,
                                                   reinterpret_cast<__nv_bfloat16*>(base + kRows));
  cudaError_t status = cudaGetLastError();
  if (status == cudaSuccess)
    status = mirage_v41_act_quant(base + kRows, base + kH, base + kHs, static_cast<int>(rows), 2304, stream);
  if (status != cudaSuccess) return status;
  if (!phase(0)) return cudaErrorUnknown;
  const RoutedDownArgs args{base + kH, base + kHs, route.ids, route.blocks, route.status, view_offset(2, rank),
                            view_offset(3, rank), routed};
  constexpr auto grid = static_cast<unsigned>(down_rows / 8);
  switch (routed_prefetch().down) {
    case 2: down_fold_routed<2><<<grid, MIRAGE_V41_FP4_COMBINE_THREADS, 0, stream>>>(args); break;
    case 9: down_fold_routed<9><<<grid, MIRAGE_V41_FP4_COMBINE_THREADS, 0, stream>>>(args); break;
    default: down_fold_routed<3><<<grid, MIRAGE_V41_FP4_COMBINE_THREADS, 0, stream>>>(args); break;
  }
  if ((status = cudaGetLastError()) != cudaSuccess) return status;
  if (!phase(1)) return cudaErrorUnknown;
  if (shared == nullptr) return status;
  return shared_down(rank, *shared, base, token_workspace, stream);
}

// ---- Multi-row device-routed decode (contract: mxfp4_colsplit_v41.cuh) ------------
namespace {

constexpr unsigned kMaxK = 6, kMaxEntries = max_rows * kMaxK;
// The rows GEMVs' mma.sync.m16n8k32 carries kMmaRows = 16 rows per warp: lane
// group g (lane >> 2) holds row g in a0 / a2 -> d0 / d1 and row g + kRowSet in
// a1 / a3 -> d2 / d3. Kernels run the second row set only when rows > kRowSet
// (kHi instantiations); a span may never rely on a row the MMA cannot carry
// (D2: rows 8..15 were silently never computed before the second set was fed).
constexpr unsigned kRowSet = 8, kMmaRows = 2 * kRowSet;
static_assert(max_rows <= kMmaRows, "the rows GEMVs carry at most kMmaRows rows per warp");
// The twin's staged activation image of one row (stage_activation's layout:
// E4M3 words in fragment order, then the FP32 scales), here in global memory.
constexpr std::size_t kImage5120 = act_smem_bytes<5120>, kImage2304 = act_smem_bytes<2304>;
static_assert(kImage5120 == 5824 && kImage2304 == 2656 && act_quad_stride<5120> % 16 == 0 &&
              act_quad_stride<2304> % 16 == 0);

// The device plan: written by rows_prepare, read by every later kernel.
struct RowEntry {
  const std::uint8_t* block;    // this rank's block of the expert
  unsigned mask;                // bit i: row i routes to it
  std::uint8_t slot[max_rows];  // its slot in row i's (expert id, ordinal) order
};
struct RowInfo {
  std::uint8_t group_end[4];    // routes with expert id below (g + 1) * expert_count / 4
  std::uint8_t ordinal[kMaxK];  // top-k index (route weight) of slot s
  std::uint8_t pad[6];
};
struct RowPlan {
  unsigned count;  // experts in the union (ascending id); 0 = invalid step
  unsigned pad[3];
  RowInfo row[max_rows];
  RowEntry entry[kMaxEntries];
};
// RowEntry: block pointer + mask + slot[max_rows], padded to 8 (24 B at 8 rows, 32 B
// at 16); the plan is laid out from these sizes (rows_layout: plan at offset 0).
static_assert(sizeof(RowEntry) == (12 + max_rows + 7) / 8 * 8 && sizeof(RowInfo) == 16 &&
              sizeof(RowPlan) == 16 + max_rows * 16 + kMaxEntries * sizeof(RowEntry) && max_rows <= 32);

// Byte offsets of a w-row step's regions (all 256-aligned; later phases reuse
// dead regions):
//   phase 1: x E4M3 [w][5120] + scales [w][160]; their images [w][5824];
//            gate / up BF16 [w][k][640]; shared gate / up BF16 [w][count]
//            (count = shared_up_count(low, rank) <= 1152); staging BF16
//            [4][w (k + L)][640] (L = shared_lines(low), sized for L = 2)
//   phase 2: the rebuilt BF16 rows [n][2304] over phase 1's regions; h E4M3
//            [n][2304] + scales [n][72] over the staging; the h images
//            [n][2656] (the w shared rows first, then [w][k] routed) after
//            them; the down outputs BF16 [w][k][1280] over the rebuilt rows;
//            the pack FP32 [4][w][1920] over the routed h images.
struct RowsLayout {
  std::size_t plan, x, xs, x_images, gate, up, shared_gate, shared_up, staging, rows, h, hs, h_images, down_out,
      pack, end;
  unsigned n;
};
constexpr std::size_t align256(std::size_t value) noexcept { return (value + 255) / 256 * 256; }
constexpr bool rows_supported(unsigned rows, unsigned k) noexcept {
  return rows >= 1 && rows <= max_rows && (k == 3 || k == 6);
}
constexpr std::size_t kSharedUpMax = 1152;  // shared_up_count's largest value (low = 0)
constexpr RowsLayout rows_layout(unsigned rows, unsigned k) noexcept {
  RowsLayout l{};
  const std::size_t w = rows, n = w * (k + 1), staging_lines = w * (k + 2);
  l.n = static_cast<unsigned>(n);
  l.plan = 0;
  std::size_t at = align256(sizeof(RowPlan));
  const std::size_t phase1 = at;
  l.x = at;
  at += w * 5120;
  l.xs = at;
  at = align256(at + w * 160);
  l.x_images = at;
  at = align256(at + w * kImage5120);
  l.gate = at;
  at += w * k * kStride * 2;
  l.up = at;
  at += w * k * kStride * 2;
  l.shared_gate = at;
  at += w * kSharedUpMax * 2;
  l.shared_up = at;
  at = align256(at + w * kSharedUpMax * 2);
  l.rows = phase1;
  l.down_out = phase1;
  const std::size_t rows_end = align256(phase1 + n * 2304 * 2);
  if (rows_end > at) at = rows_end;
  l.staging = at;
  at = align256(at + 4 * staging_lines * kStride * 2);
  l.h = l.staging;
  l.hs = l.h + n * 2304;
  l.h_images = align256(l.hs + n * 72);
  const std::size_t images_end = align256(l.h_images + n * kImage2304);
  l.pack = align256(l.h_images + w * kImage2304);
  const std::size_t pack_end = align256(l.pack + 4 * w * 1920 * 4);
  l.end = pack_end > images_end ? pack_end : images_end;
  if (at > l.end) l.end = at;
  return l;
}
// Every supported (w, k) fits the Plugin's w * 91,392 B and the overlays hold.
constexpr bool rows_layout_sound() noexcept {
  for (unsigned k : {3U, 6U})
    for (unsigned w = 1; w <= max_rows; ++w) {
      const RowsLayout l = rows_layout(w, k);
      const std::size_t n = w * (k + 1);
      if (l.end > w * (token_workspace_bytes + 256)) return false;
      if (l.down_out + w * k * 1280 * 2 > l.staging) return false;        // down outputs under the staging
      if (l.pack < align256(l.hs + n * 72)) return false;                 // the pack after h / hs
      if (l.pack < l.h_images + w * kImage2304) return false;             // and after the shared h images
      if (l.staging < align256(l.rows + n * 2304 * 2)) return false;      // h / hs after the rebuilt rows
      if (l.shared_up + w * kSharedUpMax * 2 > l.staging) return false;   // phase 1 before the staging
      if (l.staging + 4 * w * (k + 2) * kStride * 2 > l.end) return false;  // the staging at L = 2
    }
  return true;
}
static_assert(rows_layout_sound());

// One CTA of kPrepareThreads (one thread per (row, slot) pair, >= kMaxEntries;
// 64 at 8 rows, 96 at 16: D2): every row's route in (expert id, ordinal) order,
// its group ends and ordinals; then the union of the rows' ids (ascending) with
// each expert's row mask and per-row slot. Any id outside [0, expert_count)
// or repeated within a row empties the plan and sets status bit 1.
constexpr unsigned kPrepareThreads = (kMaxEntries + 31) / 32 * 32;
static_assert(kPrepareThreads >= kMaxEntries && kPrepareThreads >= max_rows && kPrepareThreads <= 1024);
__global__ void rows_prepare(const std::int32_t* ids, const void* const* table, unsigned* status, unsigned rows,
                             unsigned k, unsigned expert_count, RowPlan* plan) {
  MIRAGE_V41_PDL_ENTRY();
  __shared__ int sorted[kMaxEntries];
  __shared__ unsigned char first[kMaxEntries];
  __shared__ unsigned masks[kMaxEntries];
  __shared__ unsigned bad;
  const unsigned tid = threadIdx.x;
  if (tid == 0) bad = 0;
  if (tid < kMaxEntries) masks[tid] = 0;
  __syncthreads();
  const unsigned pairs = rows * k;
  if (tid < rows) {
    int id[kMaxK];
    unsigned rank_of[kMaxK];
    bool ok = true;
#pragma unroll
    for (unsigned j = 0; j < kMaxK; ++j) id[j] = j < k ? ids[tid * k + j] : 0x7fffffff;  // sentinels rank last
#pragma unroll
    for (unsigned i = 0; i < kMaxK; ++i) {
      unsigned r = 0;
#pragma unroll
      for (unsigned j = 0; j < kMaxK; ++j) {
        r += id[j] < id[i] ? 1U : 0U;
        ok = ok && (i == j || i >= k || j >= k || id[j] != id[i]);
      }
      ok = ok && (i >= k || (id[i] >= 0 && id[i] < static_cast<int>(expert_count)));
      rank_of[i] = r;
    }
    if (!ok) atomicOr(&bad, 1U);
    const int group = static_cast<int>(expert_count / 4);
#pragma unroll
    for (unsigned s = 0; s < kMaxK; ++s) {
      int value = 0;
      unsigned ordinal = 0;
#pragma unroll
      for (unsigned i = 0; i < kMaxK; ++i) {
        value = rank_of[i] == s ? id[i] : value;
        ordinal = rank_of[i] == s ? i : ordinal;
      }
      if (s < k) {
        sorted[tid * k + s] = value;
        plan->row[tid].ordinal[s] = static_cast<std::uint8_t>(ordinal);
      }
    }
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      unsigned end = 0;
#pragma unroll
      for (unsigned i = 0; i < kMaxK; ++i) end += (i < k && id[i] < (g + 1) * group) ? 1U : 0U;
      plan->row[tid].group_end[g] = static_cast<std::uint8_t>(end);
    }
  }
  __syncthreads();
  if (bad != 0) {
    if (tid == 0) {
      atomicOr(status, status_invalid_route);
      plan->count = 0;
    }
    return;
  }
  // Pair p = (row, slot): the first occurrence of its id, then its rank among
  // the distinct ids (the union index u of every pair with that id).
  const int mine = tid < pairs ? sorted[tid] : 0;
  if (tid < pairs) {
    bool is_first = true;
    for (unsigned q = 0; q < tid; ++q) is_first = is_first && sorted[q] != mine;
    first[tid] = is_first ? 1 : 0;
  }
  __syncthreads();
  unsigned u = 0;
  if (tid < pairs) {
    for (unsigned q = 0; q < pairs; ++q) u += (first[q] != 0 && sorted[q] < mine) ? 1U : 0U;
    const unsigned row = tid / k, slot = tid % k;
    if (first[tid] != 0) plan->entry[u].block = static_cast<const std::uint8_t*>(table[mine]);
    plan->entry[u].slot[row] = static_cast<std::uint8_t>(slot);
    atomicOr(&masks[u], 1U << row);
  }
  __syncthreads();
  if (tid < pairs && first[tid] != 0) plan->entry[u].mask = masks[u];
  if (tid == 0) {
    unsigned count = 0;
    for (unsigned q = 0; q < pairs; ++q) count += first[q];
    plan->count = count;
  }
}

// stage_activation's permutation of one E4M3 row and its scales into a global
// image (exactly the staged bytes the twin reads). h_order: image j < rows is
// row j's shared slot k, image rows + i k + s is (row i, slot s).
template <int K>
__global__ void rows_images(const std::uint8_t* a, const std::uint8_t* sa, std::uint8_t* images, unsigned rows,
                            unsigned k, bool h_order) {
  MIRAGE_V41_PDL_ENTRY();
  const unsigned image = blockIdx.y;
  unsigned source = image;
  if (h_order)
    source = image < rows ? image * (k + 1) + k : ((image - rows) / k) * (k + 1) + (image - rows) % k;
  const auto* words = reinterpret_cast<const unsigned*>(a + static_cast<std::size_t>(source) * K);
  const std::uint8_t* scales = sa + static_cast<std::size_t>(source) * (K / 32);
  auto* out = images + static_cast<std::size_t>(image) * act_smem_bytes<K>;
  const int thread = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (thread < K / 4) {
    const int kb = thread >> 3, within = thread & 7;
    reinterpret_cast<unsigned*>(out)[(within & 3) * (act_quad_stride<K> / 4) + kb * 2 + (within >> 2)] =
        __ldg(words + thread);
  }
  if (thread < K / 32) reinterpret_cast<float*>(out + 4 * act_quad_stride<K>)[thread] = e8m0(__ldg(scales + thread));
}

// mma_row0 with the second row set fed: a1 / a3 = row (g + kRowSet)'s fragments,
// d2 / d3 its products. Rows are independent in the MMA, so d0 / d1 equal
// mma_row0's for the same a0 / a2 and B.
__device__ __forceinline__ void mma_rows16(float& d0, float& d1, float& d2, float& d3, unsigned a0, unsigned a1,
                                           unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.0F));
}

// warp_columns_ring with lane group g's A fragments read from ITS row's image
// (global, L1-resident: every CTA of the launch reads the same w images)
// instead of the CTA-staged token in group 0: per (row, column) the same
// loads, conversions and kb-ordered FMA chain. Inactive groups feed zeros.
// kHi (D2, rows > kRowSet): row g + kRowSet rides the same MMA from image_hi
// (a1 / a3 -> acc2 / acc3 with its own activation scales); kHi = false is
// the original code (image_hi / active_hi / acc2 / acc3 unused).
template <int K, int Ahead, bool kHi>
__device__ __forceinline__ void warp_columns_rows(const WarpTask& task, const std::uint8_t* image, bool active,
                                                  const std::uint8_t* image_hi, bool active_hi, std::uint8_t* smem,
                                                  int lane, float& acc0, float& acc1, float& acc2, float& acc3) {
  constexpr int steps = K / (32 * kKbPerStep);
  constexpr int row_bytes = K / 2, scale_row = K / 32;
  static_assert(K % (32 * kKbPerStep) == 0 && steps >= Ahead && Ahead >= 2 && steps % Ahead == 0);
  float* scratch = reinterpret_cast<float*>(smem + 2 * kSlotBytes);
  const int group = lane >> 2, quad = lane & 3;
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
  const int scale_low = (copy_row >> 1) * 16 + chunk * 2 + (copy_row & 1);
  const int scale_high = ((copy_row + 4) >> 1) * 16 + chunk * 2 + (copy_row & 1);
  const int b_read = group * kRowStride + 4 * (quad >> 1);
  const unsigned halves = (quad & 1) ? 0x7632U : 0x5410U;
  const auto* act_words = reinterpret_cast<const uint4*>(image + quad * act_quad_stride<K>);
  const auto* act_scales = reinterpret_cast<const float4*>(image + 4 * act_quad_stride<K>);
  [[maybe_unused]] const auto* act_words_hi = reinterpret_cast<const uint4*>(image_hi + quad * act_quad_stride<K>);
  [[maybe_unused]] const auto* act_scales_hi = reinterpret_cast<const float4*>(image_hi + 4 * act_quad_stride<K>);
  Step ring[Ahead];
#pragma unroll
  for (int i = 0; i < Ahead; ++i) ring[i] = load(i);
  acc0 = 0.0F;
  acc1 = 0.0F;
  if constexpr (kHi) {
    acc2 = 0.0F;
    acc3 = 0.0F;
  }
  for (int base = 0; base < steps; base += Ahead) {
#pragma unroll
    for (int i = 0; i < Ahead; ++i) {
      const int step = base + i;
      __syncwarp();
      std::uint8_t* slot = smem + (step & 1) * kSlotBytes;
      *reinterpret_cast<uint4*>(slot + b_dst) = ring[i].low;
      *reinterpret_cast<uint4*>(slot + b_dst + 4 * kRowStride) = ring[i].high;
      scratch[scale_low] = e8m0(ring[i].scale_low);
      scratch[scale_high] = e8m0(ring[i].scale_high);
      if (step + Ahead < steps) ring[i] = load(step + Ahead);
      __syncwarp();
      float4 sb[4], sa[2];
      uint4 frag[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        sb[j] = reinterpret_cast<const float4*>(scratch)[quad * 4 + j];
        frag[j] = active ? __ldg(act_words + step * 4 + j) : make_uint4(0U, 0U, 0U, 0U);
      }
      sa[0] = active ? __ldg(act_scales + step * 2) : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
      sa[1] = active ? __ldg(act_scales + step * 2 + 1) : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
      const float scale_a[8]{sa[0].x, sa[0].y, sa[0].z, sa[0].w, sa[1].x, sa[1].y, sa[1].z, sa[1].w};
      const float scale_b0[8]{sb[0].x, sb[0].z, sb[1].x, sb[1].z, sb[2].x, sb[2].z, sb[3].x, sb[3].z};
      const float scale_b1[8]{sb[0].y, sb[0].w, sb[1].y, sb[1].w, sb[2].y, sb[2].w, sb[3].y, sb[3].w};
      const unsigned frag_a0[8]{frag[0].x, frag[0].z, frag[1].x, frag[1].z, frag[2].x, frag[2].z, frag[3].x, frag[3].z};
      const unsigned frag_a2[8]{frag[0].y, frag[0].w, frag[1].y, frag[1].w, frag[2].y, frag[2].w, frag[3].y, frag[3].w};
      if constexpr (kHi) {
        // D2: row g + kRowSet's fragments and scales (zeros when inactive, as row g's).
        float4 sa_hi[2];
        uint4 frag_hi[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          frag_hi[j] = active_hi ? __ldg(act_words_hi + step * 4 + j) : make_uint4(0U, 0U, 0U, 0U);
        sa_hi[0] = active_hi ? __ldg(act_scales_hi + step * 2) : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        sa_hi[1] = active_hi ? __ldg(act_scales_hi + step * 2 + 1) : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        const float scale_a_hi[8]{sa_hi[0].x, sa_hi[0].y, sa_hi[0].z, sa_hi[0].w,
                                  sa_hi[1].x, sa_hi[1].y, sa_hi[1].z, sa_hi[1].w};
        const unsigned frag_a1[8]{frag_hi[0].x, frag_hi[0].z, frag_hi[1].x, frag_hi[1].z,
                                  frag_hi[2].x, frag_hi[2].z, frag_hi[3].x, frag_hi[3].z};
        const unsigned frag_a3[8]{frag_hi[0].y, frag_hi[0].w, frag_hi[1].y, frag_hi[1].w,
                                  frag_hi[2].y, frag_hi[2].w, frag_hi[3].y, frag_hi[3].w};
#pragma unroll
        for (int kb = 0; kb < kKbPerStep; ++kb) {
          const unsigned first = *reinterpret_cast<const unsigned*>(slot + b_read + kb * 16);
          const unsigned second = *reinterpret_cast<const unsigned*>(slot + b_read + kb * 16 + 8);
          unsigned b0, b1;
          fp4x8_to_e4m3(__byte_perm(first, second, halves), b0, b1);
          float d0, d1, d2, d3;
          mma_rows16(d0, d1, d2, d3, frag_a0[kb], frag_a1[kb], frag_a2[kb], frag_a3[kb], b0, b1);
          acc0 = __fmaf_rn(__fmul_rn(d0, scale_a[kb]), scale_b0[kb], acc0);
          acc1 = __fmaf_rn(__fmul_rn(d1, scale_a[kb]), scale_b1[kb], acc1);
          acc2 = __fmaf_rn(__fmul_rn(d2, scale_a_hi[kb]), scale_b0[kb], acc2);
          acc3 = __fmaf_rn(__fmul_rn(d3, scale_a_hi[kb]), scale_b1[kb], acc3);
        }
      } else {
#pragma unroll
        for (int kb = 0; kb < kKbPerStep; ++kb) {
          const unsigned first = *reinterpret_cast<const unsigned*>(slot + b_read + kb * 16);
          const unsigned second = *reinterpret_cast<const unsigned*>(slot + b_read + kb * 16 + 8);
          unsigned b0, b1;
          fp4x8_to_e4m3(__byte_perm(first, second, halves), b0, b1);
          float d0, d1;
          mma_row0(d0, d1, frag_a0[kb], frag_a2[kb], b0, b1);
          acc0 = __fmaf_rn(__fmul_rn(d0, scale_a[kb]), scale_b0[kb], acc0);
          acc1 = __fmaf_rn(__fmul_rn(d1, scale_a[kb]), scale_b1[kb], acc1);
        }
      }
    }
  }
}

// The union's GEMVs: CTA -> (matrix, 32 columns) as gemv_batch, matrix m =
// (union entry m / 2, W1 / W3 half) for the up projection, m = union entry for
// the down projection. Lane group g computes row g (its own image); the lanes
// of rows routing to the entry store their 8 columns into the row's slot.
struct RowsGemvArgs {
  const RowPlan* plan;
  const std::uint8_t* images;  // x images [rows] (up) / h images (down)
  unsigned rows, k;
  std::uint16_t* gate;  // up: gate [rows][k][kStride]; down: down outputs [rows][k][1280]
  std::uint16_t* up;    // up: up [rows][k][kStride]
  std::size_t w1, w1_scale, w3, w3_scale;  // view offsets of this rank (down: w1 = W2, w1_scale = its scales)
};
// kHi (D2): rows > kRowSet; lane group g also computes row g + kRowSet.
template <int Ahead, bool kHi>
__global__ void __launch_bounds__(MIRAGE_V41_FP4_GEMV_THREADS) rows_up_gemv(RowsGemvArgs p, int n) {
  MIRAGE_V41_PDL_ENTRY();
  constexpr int K = 5120;
  __shared__ __align__(16) std::uint8_t smem[kGemvWarps][kWarpSmem];
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int groups = n / 8;
  const int matrix = static_cast<int>(blockIdx.x) * kGemvWarps / groups;
  const auto u = static_cast<unsigned>(matrix >> 1);
  if (u >= p.plan->count) return;  // uniform across the CTA (count 0: invalid step)
  const RowEntry* entry = &p.plan->entry[u];
  const int half = matrix & 1;
  const int column0 = ((static_cast<int>(blockIdx.x) * kGemvWarps + warp) % groups) * 8;
  const int g = lane >> 2, quad = lane & 3;
  const bool active = ((entry->mask >> g) & 1U) != 0U;
  const int g_hi = g + static_cast<int>(kRowSet);
  const bool active_hi = kHi && ((entry->mask >> g_hi) & 1U) != 0U;
  const std::uint8_t* block = entry->block;
  const WarpTask task{block + (half ? p.w3 : p.w1) + static_cast<std::size_t>(column0) * (K / 2),
                      block + (half ? p.w3_scale : p.w1_scale) + static_cast<std::size_t>(column0) * (K / 32)};
  float acc0, acc1, acc2 = 0.0F, acc3 = 0.0F;  // inactive groups point at image 0 (valid) and load nothing
  warp_columns_rows<K, Ahead, kHi>(task, p.images + static_cast<std::size_t>(active ? g : 0) * kImage5120, active,
                                   p.images + static_cast<std::size_t>(active_hi ? g_hi : 0) * kImage5120, active_hi,
                                   smem[warp], lane, acc0, acc1, acc2, acc3);
  if (active) {
    const unsigned slot = entry->slot[g];
    reinterpret_cast<__nv_bfloat162*>((half ? p.up : p.gate) +
                                      (static_cast<std::size_t>(g) * p.k + slot) * kStride + column0)[quad] =
        __halves2bfloat162(__float2bfloat16_rn(acc0), __float2bfloat16_rn(acc1));
  }
  if constexpr (kHi) {
    if (active_hi) {
      const unsigned slot = entry->slot[g_hi];
      reinterpret_cast<__nv_bfloat162*>((half ? p.up : p.gate) +
                                        (static_cast<std::size_t>(g_hi) * p.k + slot) * kStride + column0)[quad] =
          __halves2bfloat162(__float2bfloat16_rn(acc2), __float2bfloat16_rn(acc3));
    }
  }
}
template <int Ahead, bool kHi>
__global__ void __launch_bounds__(MIRAGE_V41_FP4_GEMV_THREADS) rows_down_gemv(RowsGemvArgs p) {
  MIRAGE_V41_PDL_ENTRY();
  constexpr int K = 2304, groups = static_cast<int>(down_rows / 8);
  __shared__ __align__(16) std::uint8_t smem[kGemvWarps][kWarpSmem];
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const auto u = static_cast<unsigned>(static_cast<int>(blockIdx.x) * kGemvWarps / groups);
  if (u >= p.plan->count) return;
  const RowEntry* entry = &p.plan->entry[u];
  const int column0 = ((static_cast<int>(blockIdx.x) * kGemvWarps + warp) % groups) * 8;
  const int g = lane >> 2, quad = lane & 3;
  const bool active = ((entry->mask >> g) & 1U) != 0U;
  const unsigned slot = active ? entry->slot[g] : 0U;
  const int g_hi = g + static_cast<int>(kRowSet);
  const bool active_hi = kHi && ((entry->mask >> g_hi) & 1U) != 0U;
  const unsigned slot_hi = active_hi ? entry->slot[g_hi] : 0U;
  const std::uint8_t* block = entry->block;
  const WarpTask task{block + p.w1 + static_cast<std::size_t>(column0) * (K / 2),
                      block + p.w1_scale + static_cast<std::size_t>(column0) * (K / 32)};
  const std::size_t image = active ? p.rows + static_cast<std::size_t>(g) * p.k + slot : 0;
  const std::size_t image_hi = active_hi ? p.rows + static_cast<std::size_t>(g_hi) * p.k + slot_hi : 0;
  float acc0, acc1, acc2 = 0.0F, acc3 = 0.0F;
  warp_columns_rows<K, Ahead, kHi>(task, p.images + image * kImage2304, active, p.images + image_hi * kImage2304,
                                   active_hi, smem[warp], lane, acc0, acc1, acc2, acc3);
  if (active)
    reinterpret_cast<__nv_bfloat162*>(p.gate + (static_cast<std::size_t>(g) * p.k + slot) * down_rows + column0)[quad] =
        __halves2bfloat162(__float2bfloat16_rn(acc0), __float2bfloat16_rn(acc1));
  if constexpr (kHi) {
    if (active_hi)
      reinterpret_cast<__nv_bfloat162*>(p.gate + (static_cast<std::size_t>(g_hi) * p.k + slot_hi) * down_rows +
                                        column0)[quad] =
          __halves2bfloat162(__float2bfloat16_rn(acc2), __float2bfloat16_rn(acc3));
  }
}

// Per (row, slot) the weighted SwiGLU of this rank's columns into the row's
// staging slot; slot k: the shared Expert's plain SwiGLU (this rank's
// shared_up_count(low, rank) columns, over L = shared_lines(low) lines) and,
// in row 0, the rank's tag `low` in the last column of its shared lines.
__global__ void rows_swiglu(const RowPlan* plan, unsigned rank, unsigned rows, unsigned k, unsigned low,
                            const float* route_weights, const __nv_bfloat16* gate, const __nv_bfloat16* up,
                            const __nv_bfloat16* shared_gate, const __nv_bfloat16* shared_up, __nv_bfloat16* staging) {
  MIRAGE_V41_PDL_ENTRY();
  const unsigned line = blockIdx.y, row = line / (k + 1), slot = line % (k + 1);
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const unsigned lines = shared_lines(low);
  const std::size_t part = static_cast<std::size_t>(rows) * (k + lines);
  __nv_bfloat16* out = staging + (static_cast<std::size_t>(rank) * part + row * (k + lines) + slot) * kStride;
  if (slot == k) {
    const int count = static_cast<int>(shared_up_count(low, rank));
    if (row == 0 && i == static_cast<int>(lines * kStride) - 1) {
      out[i] = __ushort_as_bfloat16(static_cast<unsigned short>(low));
      return;
    }
    if (i >= count) return;
    const std::size_t at = static_cast<std::size_t>(row) * count + static_cast<std::size_t>(i);
    out[i] = __float2bfloat16_rn(plain_swiglu(__bfloat162float(shared_gate[at]), __bfloat162float(shared_up[at])));
    return;
  }
  if (plan->count == 0 || i >= static_cast<int>(n::up_rows(4, rank))) return;
  const unsigned ordinal = plan->row[row].ordinal[slot];
  const std::size_t at = (static_cast<std::size_t>(row) * k + slot) * kStride + static_cast<std::size_t>(i);
  out[i] = __float2bfloat16_rn(weighted_swiglu(__bfloat162float(gate[at]), __bfloat162float(up[at]),
                                               route_weights[static_cast<std::size_t>(row) * k + ordinal]));
}
// Full 2304-element rows from every rank's staging parts (rebuild_rows over
// the n = rows (k + 1) rebuilt lines; the shared row's columns rank-major
// under the split `low`). The first thread also checks every rank's tag: a
// rank that staged under another split sets status bit 1.
__global__ void rows_rebuild(const __nv_bfloat16* staging, unsigned rows, unsigned k, unsigned low, unsigned* status,
                             __nv_bfloat16* out) {
  MIRAGE_V41_PDL_ENTRY();
  const unsigned line = blockIdx.y, row = line / (k + 1), slot = line % (k + 1);
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const unsigned lines = shared_lines(low);
  const std::size_t part = static_cast<std::size_t>(rows) * (k + lines);
  if (line == 0 && i == 0) {
    bool same = true;
    for (unsigned r = 0; r < 4; ++r)
      same = same && __bfloat16_as_ushort(staging[(r * part + k) * kStride + lines * kStride - 1]) == low;
    if (!same) atomicOr(status, status_invalid_route);
  }
  if (i >= 2304) return;
  std::size_t at;
  if (slot == k) {
    const unsigned c = static_cast<unsigned>(i);
    const unsigned r = c < 2 * low ? c / low : 2 + (c - 2 * low) / (1152 - low);
    at = (r * part + row * (k + lines) + k) * kStride + (c - shared_up_begin(low, r));
  } else {
    const auto r = n::up_rank_of(4, static_cast<std::size_t>(i));
    at = (r * part + row * (k + lines) + slot) * kStride + (static_cast<std::size_t>(i) - n::up_begin(4, r));
  }
  out[static_cast<std::size_t>(line) * 2304 + i] = staging[at];
}
// Per (row, column): the group sums from +0 over the row's slots in
// (expert, ordinal) order and their R4 fold (down_fold's epilogue per row).
__global__ void rows_fold(const RowPlan* plan, const __nv_bfloat16* down_out, unsigned rows, unsigned k,
                          unsigned* status, float* out) {
  MIRAGE_V41_PDL_ENTRY();
  if (plan->count == 0) return;
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * down_rows) return;
  const unsigned row = i / down_rows, column = i % down_rows;
  const RowInfo* info = &plan->row[row];
  float y = 0.0F;
  bool bad = false;
  unsigned begin = 0;
  for (unsigned g = 0; g < 4; ++g) {
    const unsigned end = info->group_end[g];
    float sum = 0.0F;
    for (unsigned s = begin; s < end; ++s)
      sum = __fadd_rn(sum, __bfloat162float(down_out[(static_cast<std::size_t>(row) * k + s) * down_rows + column]));
    begin = end;
    bad = bad || !isfinite(sum);
    y = g == 0 ? sum : __fadd_rn(y, sum);
  }
  if (bad) atomicOr(status, status_nonfinite);
  out[static_cast<std::size_t>(row) * 1920 + column] = y;
}
__global__ void rows_unpack_kernel(const float* pack, unsigned rows, float* partial, __nv_bfloat16* shared) {
  MIRAGE_V41_PDL_ENTRY();
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * 5120) return;
  const unsigned row = i / 5120, c = i % 5120, r = c / 1280, cc = c % 1280;
  const float* part = pack + (static_cast<std::size_t>(r) * rows + row) * 1920;
  partial[i] = part[cc];
  shared[i] = reinterpret_cast<const __nv_bfloat16*>(part + 1280)[cc];
}

// The shared Expert's FP8 GEMV at w rows: fp8_gemv_m1.cu's kernel (Split 1,
// Stages 3, Chunk 256: the shared_up / shared_down schedule) with lane group
// g's A fragments read from row g's image instead of the CTA-staged row in
// group 0, the same instructions (the helpers below are its, verbatim PTX).
namespace fp8 {
__device__ __forceinline__ float ue8m0_to_float(unsigned bits) {
  const unsigned value = bits == 0U ? 0x00400000U : bits == 0xffU ? 0x7fff0000U : bits << 23;
  return __uint_as_float(value);
}
__device__ __forceinline__ float mul_rn(float a, float b) {
  float d;
  asm("mul.rn.f32 %0, %1, %2;\n" : "=f"(d) : "f"(a), "f"(b));
  return d;
}
__device__ __forceinline__ float fma_rn(float a, float b, float c) {
  float d;
  asm("fma.rn.f32 %0, %1, %2, %3;\n" : "=f"(d) : "f"(a), "f"(b), "f"(c));
  return d;
}
__device__ __forceinline__ unsigned bf16_rn(float value) {
  unsigned short bits;
  asm("cvt.rn.bf16.f32 %0, %1;\n" : "=h"(bits) : "f"(value));
  return bits;
}
__device__ __forceinline__ void copy16(void* shared, const void* global) {
  const auto address = static_cast<unsigned>(__cvta_generic_to_shared(shared));
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" ::"r"(address), "l"(global) : "memory");
}
__device__ __forceinline__ void copy4(void* shared, const void* global) {
  const auto address = static_cast<unsigned>(__cvta_generic_to_shared(shared));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(address), "l"(global) : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int Pending>
__device__ __forceinline__ void wait_pending() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(Pending) : "memory");
}
__device__ __forceinline__ void mma_rows(float& d0, float& d1, unsigned a0, unsigned a2, unsigned b0, unsigned b1) {
  [[maybe_unused]] float d2, d3;
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(0U), "r"(a2), "r"(0U), "r"(b0), "r"(b1), "f"(0.0F));
}
// mma_rows with the second row set fed (a1 / a3 = row g + kRowSet, d2 / d3 its
// products); d0 / d1 equal mma_rows' for the same a0 / a2 and B (independent rows).
__device__ __forceinline__ void mma_rows16(float& d0, float& d1, float& d2, float& d3, unsigned a0, unsigned a1,
                                           unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.0F));
}
constexpr int kWarps = 4, kThreads = kWarps * 32, kStages = 3, kChunk = 256;
}  // namespace fp8
// Up to two matrices per launch (blockIdx.y selects b / scales_b / c of
// matrix y: the shared W1 and W3 in one grid); each CTA's work is unchanged.
struct Fp8RowsMatrices {
  const std::uint8_t* b[2];
  const std::uint8_t* scales_b[2];
  std::uint16_t* c[2];
};
// kHi (D2): rows > kRowSet; lane group g also computes row g + kRowSet from its own image.
template <int K, bool kHi>
__global__ void __launch_bounds__(fp8::kThreads) fp8_rows_gemv(const std::uint8_t* __restrict__ images, unsigned rows,
                                                             Fp8RowsMatrices m, unsigned c_stride) {
  MIRAGE_V41_PDL_ENTRY();
  using namespace fp8;
  const std::uint8_t* __restrict__ b = m.b[blockIdx.y];
  const std::uint8_t* __restrict__ scales_b = m.scales_b[blockIdx.y];
  std::uint16_t* __restrict__ c = m.c[blockIdx.y];
  constexpr int blocks = K / 32, stage_blocks = kChunk / 32, steps = blocks / stage_blocks;
  constexpr int row_bytes = kChunk + 16, slot_bytes = 8 * row_bytes, row_chunks = kChunk / 16;
  constexpr int slot_chunks = 8 * row_chunks;
  static_assert(K % 128 == 0 && blocks % stage_blocks == 0 && slot_chunks % 32 == 0 && steps >= kStages - 1 &&
                blocks / 4 <= kThreads);
  __shared__ __align__(16) std::uint8_t ring[kWarps][kStages][slot_bytes];
  __shared__ __align__(16) std::uint8_t sb_bytes[blocks];
  __shared__ float sb_shared[blocks];
  const int thread = static_cast<int>(threadIdx.x);
  const int warp = thread >> 5, lane = thread & 31;
  const int group = lane >> 2, quad = lane & 3;
  const int cta_column0 = static_cast<int>(blockIdx.x) * kWarps * 8;
  const int column0 = cta_column0 + warp * 8;
  const std::uint8_t* weight_rows = b + static_cast<std::size_t>(column0) * K;
  std::uint8_t* slots = &ring[warp][0][0];
  auto issue = [&](int step) {
    std::uint8_t* slot = slots + (step % kStages) * slot_bytes;
    const std::uint8_t* source = weight_rows + step * kChunk;
#pragma unroll
    for (int i = 0; i < slot_chunks / 32; ++i) {
      const int chunk = lane + 32 * i;
      const int row = chunk / row_chunks, part = chunk % row_chunks;
      copy16(slot + row * row_bytes + part * 16, source + static_cast<std::size_t>(row) * K + part * 16);
    }
  };
  issue(0);
  if (thread < blocks / 4)
    copy4(sb_bytes + thread * 4, scales_b + static_cast<std::size_t>(cta_column0 / 32) * blocks + thread * 4);
  commit();
#pragma unroll
  for (int step = 1; step < kStages - 1; ++step) {
    issue(step);
    commit();
  }
  wait_pending<kStages - 2>();
  __syncthreads();
  for (int i = thread; i < blocks; i += kThreads) sb_shared[i] = ue8m0_to_float(sb_bytes[i]);
  __syncthreads();
  const bool active = group < static_cast<int>(rows);
  const std::uint8_t* image = images + static_cast<std::size_t>(group) * act_smem_bytes<K>;
  const auto* a_words = reinterpret_cast<const uint2*>(image + quad * act_quad_stride<K>);  // [kb] = {a0, a2}
  const auto* a_scales = reinterpret_cast<const float*>(image + 4 * act_quad_stride<K>);
  const int group_hi = group + static_cast<int>(kRowSet);
  const bool active_hi = kHi && group_hi < static_cast<int>(rows);
  const std::uint8_t* image_hi = images + static_cast<std::size_t>(active_hi ? group_hi : 0) * act_smem_bytes<K>;
  [[maybe_unused]] const auto* a_words_hi = reinterpret_cast<const uint2*>(image_hi + quad * act_quad_stride<K>);
  [[maybe_unused]] const auto* a_scales_hi = reinterpret_cast<const float*>(image_hi + 4 * act_quad_stride<K>);
  float accum0 = 0.0F, accum1 = 0.0F, accum2 = 0.0F, accum3 = 0.0F;
  for (int step = 0; step < steps; ++step) {
    __syncwarp();
    if (step + kStages - 1 < steps) issue(step + kStages - 1);
    commit();
    wait_pending<kStages - 1>();
    __syncwarp();
    const auto* row = reinterpret_cast<const unsigned*>(slots + (step % kStages) * slot_bytes + group * row_bytes);
#pragma unroll
    for (int i = 0; i < stage_blocks; ++i) {
      const int kb = step * stage_blocks + i;
      const uint2 a = active ? __ldg(a_words + kb) : make_uint2(0U, 0U);
      const float sa = active ? __ldg(a_scales + kb) : 0.0F;
      const float sb = sb_shared[kb];
      if constexpr (kHi) {
        const uint2 a_hi = active_hi ? __ldg(a_words_hi + kb) : make_uint2(0U, 0U);
        const float sa_hi = active_hi ? __ldg(a_scales_hi + kb) : 0.0F;
        float d0, d1, d2, d3;
        fp8::mma_rows16(d0, d1, d2, d3, a.x, a_hi.x, a.y, a_hi.y, row[i * 8 + quad], row[i * 8 + 4 + quad]);
        accum0 = fma_rn(sb, mul_rn(sa, d0), accum0);
        accum1 = fma_rn(sb, mul_rn(sa, d1), accum1);
        accum2 = fma_rn(sb, mul_rn(sa_hi, d2), accum2);
        accum3 = fma_rn(sb, mul_rn(sa_hi, d3), accum3);
      } else {
        float d0, d1;
        mma_rows(d0, d1, a.x, a.y, row[i * 8 + quad], row[i * 8 + 4 + quad]);
        accum0 = fma_rn(sb, mul_rn(sa, d0), accum0);
        accum1 = fma_rn(sb, mul_rn(sa, d1), accum1);
      }
    }
  }
  if (active)
    reinterpret_cast<unsigned*>(c + static_cast<std::size_t>(group) * c_stride + column0)[quad] =
        bf16_rn(accum0) | bf16_rn(accum1) << 16;
  if constexpr (kHi) {
    if (active_hi)
      reinterpret_cast<unsigned*>(c + static_cast<std::size_t>(group_hi) * c_stride + column0)[quad] =
          bf16_rn(accum2) | bf16_rn(accum3) << 16;
  }
}

// D2: the second row set only when rows > kRowSet; rows <= kRowSet run the kHi =
// false instantiations, textually the pre-D2 kernels.
template <int Ahead>
void launch_rows_up(bool hi, unsigned grid, const RowsGemvArgs& args, int width, cudaStream_t stream) {
  if (hi) pdl_launch(rows_up_gemv<Ahead, true>, dim3(grid), dim3(MIRAGE_V41_FP4_GEMV_THREADS), 0, stream, args, width);
  else pdl_launch(rows_up_gemv<Ahead, false>, dim3(grid), dim3(MIRAGE_V41_FP4_GEMV_THREADS), 0, stream, args, width);
}
template <int Ahead>
void launch_rows_down(bool hi, unsigned grid, const RowsGemvArgs& args, cudaStream_t stream) {
  if (hi) pdl_launch(rows_down_gemv<Ahead, true>, dim3(grid), dim3(MIRAGE_V41_FP4_GEMV_THREADS), 0, stream, args);
  else pdl_launch(rows_down_gemv<Ahead, false>, dim3(grid), dim3(MIRAGE_V41_FP4_GEMV_THREADS), 0, stream, args);
}
template <int K>
void launch_fp8_rows(bool hi, dim3 grid, const std::uint8_t* images, unsigned rows, const Fp8RowsMatrices& m,
                     unsigned c_stride, cudaStream_t stream) {
  if (hi) pdl_launch(fp8_rows_gemv<K, true>, dim3(grid), dim3(fp8::kThreads), 0, stream, images, rows, m, c_stride);
  else pdl_launch(fp8_rows_gemv<K, false>, dim3(grid), dim3(fp8::kThreads), 0, stream, images, rows, m, c_stride);
}

bool valid_rows(const RowsRoute& route, unsigned rank, unsigned rows, const SharedWeights& quarter,
                const void* workspace) noexcept {
  return route.ids != nullptr && route.blocks != nullptr && route.status != nullptr && rank < 4 &&
         rows_supported(rows, route.k) && (route.expert_count == 384 || route.expert_count == 128) &&
         quarter.w1 != nullptr && quarter.w1_scale != nullptr && quarter.w2 != nullptr && quarter.w2_scale != nullptr &&
         quarter.w3 != nullptr && quarter.w3_scale != nullptr && workspace != nullptr &&
         reinterpret_cast<std::uintptr_t>(workspace) % 256 == 0;
}

}  // namespace

std::size_t rows_workspace_bytes(unsigned rows, unsigned k) noexcept {
  return rows_supported(rows, k) ? rows_layout(rows, k).end : 0;
}
void* rows_staging(void* workspace, unsigned rows, unsigned k) noexcept {
  return static_cast<std::uint8_t*>(workspace) + rows_layout(rows, k).staging;
}
std::size_t rows_staging_words(unsigned rows, unsigned k, unsigned low) noexcept {
  return static_cast<std::size_t>(rows) * (k + shared_lines(low)) * kStride / 2;
}
float* rows_pack(void* workspace, unsigned rows, unsigned k) noexcept {
  return reinterpret_cast<float*>(static_cast<std::uint8_t*>(workspace) + rows_layout(rows, k).pack);
}
std::size_t rows_output_words(unsigned rows) noexcept { return static_cast<std::size_t>(rows) * 1920; }
const unsigned* rows_union_count(const void* workspace) noexcept {
  // The plan sits at offset 0 of every layout and no later region overlays it.
  static_assert(rows_layout(4, 6).plan == 0 && offsetof(RowPlan, count) == 0);
  return reinterpret_cast<const unsigned*>(static_cast<const std::uint8_t*>(workspace) + rows_layout(4, 6).plan);
}

cudaError_t rows_up(const __nv_bfloat16* hidden, const float* route_weights, unsigned rank, unsigned rows,
                    const SharedWeights& quarter, unsigned low, void* workspace, const RowsRoute& route,
                    cudaStream_t stream, cudaEvent_t* phases) noexcept {
  const auto phase = [&](int k) { return phases == nullptr || cudaEventRecord(phases[k], stream) == cudaSuccess; };
  if (hidden == nullptr || route_weights == nullptr || !shared_split_valid(low) ||
      !valid_rows(route, rank, rows, quarter, workspace))
    return cudaErrorInvalidValue;
  const RowsLayout l = rows_layout(rows, route.k);
  const unsigned k = route.k;
  auto* base = static_cast<std::uint8_t*>(workspace);
  auto* plan = reinterpret_cast<RowPlan*>(base + l.plan);
  const auto width = static_cast<int>(n::up_rows(4, rank));
  cudaError_t status = mirage_v41_act_quant(hidden, base + l.x, base + l.xs, static_cast<int>(rows), 5120, stream);
  if (status != cudaSuccess) return status;
  pdl_launch(rows_prepare, dim3(1), dim3(kPrepareThreads), 0, stream, route.ids, route.blocks, route.status, rows, k,
             route.expert_count, plan);
  if ((status = cudaGetLastError()) != cudaSuccess) return status;
  pdl_launch(rows_images<5120>, dim3(dim3(5, rows)), dim3(256), 0, stream, base + l.x, base + l.xs, base + l.x_images,
             rows, k, false);
  if ((status = cudaGetLastError()) != cudaSuccess) return status;
  if (!phase(0)) return cudaErrorUnknown;
  // This rank's shared W1 / W3 rows (gate / up [rows][count]) in one grid.
  const unsigned count = shared_up_count(low, rank);
  if (count != 0) {
    const Fp8RowsMatrices shared{
        {static_cast<const std::uint8_t*>(quarter.w1), static_cast<const std::uint8_t*>(quarter.w3)},
        {static_cast<const std::uint8_t*>(quarter.w1_scale), static_cast<const std::uint8_t*>(quarter.w3_scale)},
        {reinterpret_cast<std::uint16_t*>(base + l.shared_gate), reinterpret_cast<std::uint16_t*>(base + l.shared_up)}};
    launch_fp8_rows<5120>(rows > kRowSet, dim3(count / 32, 2), base + l.x_images, rows, shared, count, stream);
    if ((status = cudaGetLastError()) != cudaSuccess) return status;
  }
  if (!phase(1)) return cudaErrorUnknown;
  const RowsGemvArgs args{plan, base + l.x_images, rows, k, reinterpret_cast<std::uint16_t*>(base + l.gate),
                          reinterpret_cast<std::uint16_t*>(base + l.up), view_offset(0, rank), view_offset(1, rank),
                          view_offset(4, rank), view_offset(5, rank)};
  const auto grid = static_cast<unsigned>(2 * rows * k * (width / 32));
  const bool hi = rows > kRowSet;
  switch (routed_prefetch().up) {
    case 2: launch_rows_up<2>(hi, grid, args, width, stream); break;
    case 5: launch_rows_up<5>(hi, grid, args, width, stream); break;
    case 10: launch_rows_up<10>(hi, grid, args, width, stream); break;
    default: launch_rows_up<4>(hi, grid, args, width, stream); break;
  }
  if ((status = cudaGetLastError()) != cudaSuccess) return status;
  if (!phase(2)) return cudaErrorUnknown;
  // Columns up to the tag (the last column of the shared lines).
  const int span = std::max<int>(width, static_cast<int>(shared_lines(low) * kStride));
  const unsigned columns = static_cast<unsigned>((span + 255) / 256);
  pdl_launch(rows_swiglu, dim3(dim3(columns, l.n)), dim3(256), 0, stream, plan, rank, rows, k, low, route_weights,
             reinterpret_cast<const __nv_bfloat16*>(base + l.gate),
             reinterpret_cast<const __nv_bfloat16*>(base + l.up),
             reinterpret_cast<const __nv_bfloat16*>(base + l.shared_gate),
             reinterpret_cast<const __nv_bfloat16*>(base + l.shared_up),
             reinterpret_cast<__nv_bfloat16*>(base + l.staging));
  if ((status = cudaGetLastError()) != cudaSuccess) return status;
  if (!phase(3)) return cudaErrorUnknown;
  return cudaSuccess;
}

cudaError_t rows_down(unsigned rank, unsigned rows, const SharedWeights& quarter, unsigned low, void* workspace,
                      const RowsRoute& route, cudaStream_t stream, cudaEvent_t* phases) noexcept {
  const auto phase = [&](int k) { return phases == nullptr || cudaEventRecord(phases[k], stream) == cudaSuccess; };
  if (!shared_split_valid(low) || !valid_rows(route, rank, rows, quarter, workspace)) return cudaErrorInvalidValue;
  const RowsLayout l = rows_layout(rows, route.k);
  const unsigned k = route.k;
  auto* base = static_cast<std::uint8_t*>(workspace);
  auto* plan = reinterpret_cast<RowPlan*>(base + l.plan);
  pdl_launch(rows_rebuild, dim3(dim3(9, l.n)), dim3(256), 0, stream,
             reinterpret_cast<const __nv_bfloat16*>(base + l.staging), rows, k, low, route.status,
             reinterpret_cast<__nv_bfloat16*>(base + l.rows));
  cudaError_t status = cudaGetLastError();
  if (status == cudaSuccess)
    status = mirage_v41_act_quant(base + l.rows, base + l.h, base + l.hs, static_cast<int>(l.n), 2304, stream);
  if (status != cudaSuccess) return status;
  pdl_launch(rows_images<2304>, dim3(dim3(3, l.n)), dim3(256), 0, stream, base + l.h, base + l.hs, base + l.h_images,
             rows, k, true);
  if ((status = cudaGetLastError()) != cudaSuccess) return status;
  if (!phase(0)) return cudaErrorUnknown;
  const RowsGemvArgs args{plan, base + l.h_images, rows, k, reinterpret_cast<std::uint16_t*>(base + l.down_out),
                          nullptr, view_offset(2, rank), view_offset(3, rank), 0, 0};
  const auto grid = static_cast<unsigned>(rows * k * (down_rows / 32));
  const bool hi = rows > kRowSet;
  switch (routed_prefetch().down) {
    case 9: launch_rows_down<9>(hi, grid, args, stream); break;
    default: launch_rows_down<3>(hi, grid, args, stream); break;
  }
  if ((status = cudaGetLastError()) != cudaSuccess) return status;
  if (!phase(1)) return cudaErrorUnknown;
  float* part = rows_pack(workspace, rows, k) + static_cast<std::size_t>(rank) * rows_output_words(rows);
  pdl_launch(rows_fold, dim3(static_cast<unsigned>((rows * down_rows + 255) / 256)), dim3(256), 0, stream, plan,
             reinterpret_cast<const __nv_bfloat16*>(base + l.down_out), rows, k, route.status, part);
  if ((status = cudaGetLastError()) != cudaSuccess) return status;
  if (!phase(2)) return cudaErrorUnknown;
  const Fp8RowsMatrices down{{static_cast<const std::uint8_t*>(quarter.w2), nullptr},
                             {static_cast<const std::uint8_t*>(quarter.w2_scale), nullptr},
                             {reinterpret_cast<std::uint16_t*>(part + 1280), nullptr}};
  launch_fp8_rows<2304>(rows > kRowSet, dim3(static_cast<unsigned>(kSharedDown / 32), 1), base + l.h_images, rows,
                        down, static_cast<unsigned>(1920 * 2), stream);
  if ((status = cudaGetLastError()) != cudaSuccess) return status;
  if (!phase(3)) return cudaErrorUnknown;
  return cudaSuccess;
}

cudaError_t rows_unpack(const float* packed, unsigned rows, float* partial, __nv_bfloat16* shared_output,
                        cudaStream_t stream) noexcept {
  if (packed == nullptr || partial == nullptr || shared_output == nullptr || rows < 1 || rows > max_rows)
    return cudaErrorInvalidValue;
  pdl_launch(rows_unpack_kernel, dim3(static_cast<unsigned>((rows * 5120 + 255) / 256)), dim3(256), 0, stream, packed,
             rows, partial, shared_output);
  return cudaGetLastError();
}

}  // namespace mirage::backends::deepseek_v41_ffn::mxfp4_colsplit4
