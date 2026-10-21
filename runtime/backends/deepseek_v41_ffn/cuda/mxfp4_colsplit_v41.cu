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

#include <cstdio>
#include <cstdlib>

extern "C" cudaError_t mirage_deepseek_v41_fp8_gemv_m1(const void* a, const void* b, void* c,
                                                       const void* scales_a, const void* scales_b,
                                                       int n, int k, cudaStream_t stream);

namespace mirage::backends::deepseek_v41_ffn::mxfp4_colsplit4 {
namespace {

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
cudaError_t shared_up(unsigned rank, const SharedWeights& shared, std::uint8_t* base, cudaStream_t stream) noexcept {
  const std::size_t first = kSharedUp * rank;
  cudaError_t status;
  if ((status = mirage_deepseek_v41_fp8_gemv_m1(base + kX, static_cast<const std::uint8_t*>(shared.w1) + first * 5120,
                                                base + kSharedGate, base + kXs,
                                                static_cast<const std::uint8_t*>(shared.w1_scale) + first / 32 * 160,
                                                static_cast<int>(kSharedUp), 5120, stream)) != cudaSuccess ||
      (status = mirage_deepseek_v41_fp8_gemv_m1(base + kX, static_cast<const std::uint8_t*>(shared.w3) + first * 5120,
                                                base + kSharedUpRow, base + kXs,
                                                static_cast<const std::uint8_t*>(shared.w3_scale) + first / 32 * 160,
                                                static_cast<int>(kSharedUp), 5120, stream)) != cudaSuccess)
    return status;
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
// Token built on the device: the host-routed Token's blocks / ordinals /
// group_end in (expert id, ordinal) order, plus `valid`. Every kernel of the
// token returns at once (whole CTA) when the route was rejected.
namespace {

struct DeviceRoute {
  const std::uint8_t* blocks[6];
  unsigned ordinals[6];
  unsigned group_end[4];
  unsigned valid;
  unsigned rank;
};
static_assert(sizeof(DeviceRoute) <= 256 && route_offset % 256 == 0 && route_offset + 256 <= 91'392);

DeviceRoute* route_at(void* token_workspace) noexcept {
  return reinterpret_cast<DeviceRoute*>(static_cast<std::uint8_t*>(token_workspace) + route_offset);
}

// Thread 0: validate the six ids, order them, resolve the blocks from the
// table of this rank's 384 blocks (expert id order), the four group ends.
__global__ void prepare_route_kernel(const std::int32_t* route_ids, const void* const* blocks, unsigned rank,
                                     DeviceRoute* route, unsigned* status) {
  if (threadIdx.x != 0) return;
  int ids[6];
  bool ok = true;
  for (int i = 0; i < 6; ++i) {
    ids[i] = route_ids[i];
    ok = ok && ids[i] >= 0 && ids[i] < 384;
    for (int j = 0; j < i; ++j) ok = ok && ids[j] != ids[i];
  }
  route->rank = rank;
  if (!ok) {
    for (int i = 0; i < 6; ++i) {
      route->blocks[i] = nullptr;
      route->ordinals[i] = 0;
    }
    for (int g = 0; g < 4; ++g) route->group_end[g] = 6;
    route->valid = 0;
    atomicOr(status, status_invalid_route);
    return;
  }
  // Ascending expert id (unique, so the ordinal tie-break never applies);
  // the host path's std::sort of the same keys yields the same order.
  unsigned order[6] = {0, 1, 2, 3, 4, 5};
  for (int i = 1; i < 6; ++i) {
    const unsigned key = order[i];
    int j = i - 1;
    while (j >= 0 && ids[order[j]] > ids[key]) {
      order[j + 1] = order[j];
      --j;
    }
    order[j + 1] = key;
  }
  std::uint32_t sorted[6];
  for (int i = 0; i < 6; ++i) {
    route->blocks[i] = static_cast<const std::uint8_t*>(blocks[ids[order[i]]]);
    route->ordinals[i] = order[i];
    sorted[i] = static_cast<std::uint32_t>(ids[order[i]]);
  }
  n::route_group_ends(sorted, 6U, 4U, route->group_end);
  route->valid = 1;
}

// gemv_batch<5120> (fp4_gemv_m1.cu) with the twelve matrices m = 2 r + half
// (route r's W1 / W3 quarter) resolved from the DeviceRoute: the same grid,
// CTA -> (matrix, columns) map, staging and per-column chain.
struct RoutedUpArgs {
  const std::uint8_t* a;     // x E4M3 [5120]
  const std::uint8_t* sa;    // UE8M0 [160]
  const DeviceRoute* route;
  std::uint16_t* gate;       // BF16 [6][kStride]
  std::uint16_t* up;
  std::size_t w1, w1_scale, w3, w3_scale;  // view offsets of this rank
};
__global__ void __launch_bounds__(MIRAGE_V41_FP4_GEMV_THREADS) routed_up_gemv(RoutedUpArgs p, int n) {
  constexpr int K = 5120;
  __shared__ __align__(16) std::uint8_t activation[act_smem_bytes<K>];
  __shared__ __align__(16) std::uint8_t smem[kGemvWarps][kWarpSmem];
  if (p.route->valid == 0U) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int groups = n / 8;
  const int matrix = static_cast<int>(blockIdx.x) * kGemvWarps / groups;
  if (matrix >= 12) return;
  stage_activation<K>(p.a, p.sa, activation, static_cast<int>(threadIdx.x), MIRAGE_V41_FP4_GEMV_THREADS);
  __syncthreads();
  const int column0 = ((static_cast<int>(blockIdx.x) * kGemvWarps + warp) % groups) * 8;
  const int r = matrix >> 1, half = matrix & 1;
  const std::uint8_t* block = p.route->blocks[r];
  const WarpTask task{block + (half ? p.w3 : p.w1) + static_cast<std::size_t>(column0) * (K / 2),
                      block + (half ? p.w3_scale : p.w1_scale) + static_cast<std::size_t>(column0) * (K / 32)};
  float acc0, acc1;
  warp_columns<K>(task, activation, smem[warp], lane, acc0, acc1);
  if (lane < 4)
    reinterpret_cast<__nv_bfloat162*>((half ? p.up : p.gate) + r * kStride + column0)[lane] =
        __halves2bfloat162(__float2bfloat16_rn(acc0), __float2bfloat16_rn(acc1));
}

__global__ void route_swiglu_routed(const DeviceRoute* route, unsigned rank, const float* route_weights,
                                    const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* staging,
                                    unsigned rows) {
  if (route->valid == 0U) return;
  const int r = static_cast<int>(blockIdx.y), i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int width = static_cast<int>(n::up_rows(4, rank));
  if (i >= width) return;
  const float value = weighted_swiglu(__bfloat162float(gate[r * kStride + i]), __bfloat162float(up[r * kStride + i]),
                                      route_weights[route->ordinals[r]]);
  staging[(static_cast<std::size_t>(rank) * rows + r) * kStride + i] = __float2bfloat16_rn(value);
}

// down_fold with the six W2 quarters and the group ends from the DeviceRoute;
// a nonfinite group sum sets status bit 2 instead of the instance flag.
struct RoutedDownArgs {
  const std::uint8_t* a;    // h E4M3 [7][2304]
  const std::uint8_t* sa;   // UE8M0 [7][72]
  const DeviceRoute* route;
  std::size_t w2, w2_scale;  // view offsets of this rank
  float* out;
  unsigned* status;
};
__global__ void __launch_bounds__(MIRAGE_V41_FP4_COMBINE_THREADS) down_fold_routed(RoutedDownArgs p) {
  constexpr int K = 2304;
  __shared__ __align__(16) std::uint8_t activation[6][act_smem_bytes<K>];
  __shared__ __align__(16) std::uint8_t smem[6][kWarpSmem];
  __shared__ __nv_bfloat16 result[6][8];
  if (p.route->valid == 0U) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int column0 = static_cast<int>(blockIdx.x) * 8;
  for (int route = 0; route < 6; ++route)
    stage_activation<K>(p.a + route * 2304, p.sa + route * 72, activation[route], static_cast<int>(threadIdx.x),
                        MIRAGE_V41_FP4_COMBINE_THREADS);
  __syncthreads();
  if (warp < 6) {
    const std::uint8_t* block = p.route->blocks[warp];
    const WarpTask task{block + p.w2 + static_cast<std::size_t>(column0) * (K / 2),
                        block + p.w2_scale + static_cast<std::size_t>(column0) * (K / 32)};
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
      for (unsigned route = begin; route < p.route->group_end[g]; ++route)
        sum = __fadd_rn(sum, __bfloat162float(result[route][column]));
      begin = p.route->group_end[g];
      bad = bad || !isfinite(sum);
      y = g == 0 ? sum : __fadd_rn(y, sum);
    }
    if (bad) atomicOr(p.status, status_nonfinite);
    p.out[column0 + column] = y;
  }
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

template <int Ahead>
__global__ void __launch_bounds__(MIRAGE_V41_FP4_GEMV_THREADS) routed_up_gemv_ring(RoutedUpArgs p, int n) {
  constexpr int K = 5120;
  __shared__ __align__(16) std::uint8_t activation[act_smem_bytes<K>];
  __shared__ __align__(16) std::uint8_t smem[kGemvWarps][kWarpSmem];
  if (p.route->valid == 0U) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int groups = n / 8;
  const int matrix = static_cast<int>(blockIdx.x) * kGemvWarps / groups;
  if (matrix >= 12) return;
  stage_activation<K>(p.a, p.sa, activation, static_cast<int>(threadIdx.x), MIRAGE_V41_FP4_GEMV_THREADS);
  __syncthreads();
  const int column0 = ((static_cast<int>(blockIdx.x) * kGemvWarps + warp) % groups) * 8;
  const int r = matrix >> 1, half = matrix & 1;
  const std::uint8_t* block = p.route->blocks[r];
  const WarpTask task{block + (half ? p.w3 : p.w1) + static_cast<std::size_t>(column0) * (K / 2),
                      block + (half ? p.w3_scale : p.w1_scale) + static_cast<std::size_t>(column0) * (K / 32)};
  float acc0, acc1;
  warp_columns_ring<K, Ahead>(task, activation, smem[warp], lane, acc0, acc1);
  if (lane < 4)
    reinterpret_cast<__nv_bfloat162*>((half ? p.up : p.gate) + r * kStride + column0)[lane] =
        __halves2bfloat162(__float2bfloat16_rn(acc0), __float2bfloat16_rn(acc1));
}

template <int Ahead>
__global__ void __launch_bounds__(MIRAGE_V41_FP4_COMBINE_THREADS) down_fold_routed_ring(RoutedDownArgs p) {
  constexpr int K = 2304;
  __shared__ __align__(16) std::uint8_t activation[6][act_smem_bytes<K>];
  __shared__ __align__(16) std::uint8_t smem[6][kWarpSmem];
  __shared__ __nv_bfloat16 result[6][8];
  if (p.route->valid == 0U) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int column0 = static_cast<int>(blockIdx.x) * 8;
  for (int route = 0; route < 6; ++route)
    stage_activation<K>(p.a + route * 2304, p.sa + route * 72, activation[route], static_cast<int>(threadIdx.x),
                        MIRAGE_V41_FP4_COMBINE_THREADS);
  __syncthreads();
  if (warp < 6) {
    const std::uint8_t* block = p.route->blocks[warp];
    const WarpTask task{block + p.w2 + static_cast<std::size_t>(column0) * (K / 2),
                        block + p.w2_scale + static_cast<std::size_t>(column0) * (K / 32)};
    float acc0, acc1;
    warp_columns_ring<K, Ahead>(task, activation[warp], smem[warp], lane, acc0, acc1);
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
      for (unsigned route = begin; route < p.route->group_end[g]; ++route)
        sum = __fadd_rn(sum, __bfloat162float(result[route][column]));
      begin = p.route->group_end[g];
      bad = bad || !isfinite(sum);
      y = g == 0 ? sum : __fadd_rn(y, sum);
    }
    if (bad) atomicOr(p.status, status_nonfinite);
    p.out[column0 + column] = y;
  }
}

// MIRAGE_V41_ROUTED_PREFETCH="<up>,<down>": steps of weights in flight per lane
// in the routed GEMVs (up: 2 = fp4_gemv_m1.cu's schedule, 4, 5, 10; down: 2 =
// the original, 3, 9). Read once; the default is the original schedule.
struct RoutedPrefetch {
  int up{2}, down{2};
};
RoutedPrefetch routed_prefetch() noexcept {
  static const RoutedPrefetch value = [] {
    RoutedPrefetch result;
    if (const char* text = std::getenv("MIRAGE_V41_ROUTED_PREFETCH")) {
      int up = 0, down = 0;
      if (std::sscanf(text, "%d,%d", &up, &down) == 2) {
        if (up == 4 || up == 5 || up == 10) result.up = up;
        if (down == 3 || down == 9) result.down = down;
      }
    }
    return result;
  }();
  return value;
}

}  // namespace

cudaError_t prepare_route(const std::int32_t* route_ids, const void* const* blocks, unsigned rank,
                          void* token_workspace, unsigned* status, cudaStream_t stream) noexcept {
  if (route_ids == nullptr || blocks == nullptr || rank >= 4 || token_workspace == nullptr || status == nullptr ||
      reinterpret_cast<std::uintptr_t>(token_workspace) % 256 != 0)
    return cudaErrorInvalidValue;
  prepare_route_kernel<<<1, 32, 0, stream>>>(route_ids, blocks, rank, route_at(token_workspace), status);
  return cudaGetLastError();
}

cudaError_t up_routed(const __nv_bfloat16* hidden, const float* route_weights, unsigned rank,
                      const SharedWeights* shared, void* token_workspace, cudaStream_t stream,
                      cudaEvent_t* phases) noexcept {
  const auto phase = [&](int k) { return phases == nullptr || cudaEventRecord(phases[k], stream) == cudaSuccess; };
  if (hidden == nullptr || route_weights == nullptr || rank >= 4 || token_workspace == nullptr ||
      reinterpret_cast<std::uintptr_t>(token_workspace) % 256 != 0)
    return cudaErrorInvalidValue;
  auto* base = static_cast<std::uint8_t*>(token_workspace);
  const DeviceRoute* route = route_at(token_workspace);
  const unsigned rows = rows_of(shared != nullptr);
  const auto width = static_cast<int>(n::up_rows(4, rank));
  cudaError_t status = mirage_v41_act_quant(hidden, base + kX, base + kXs, 1, 5120, stream);
  if (status != cudaSuccess) return status;
  if (!phase(0)) return cudaErrorUnknown;
  const RoutedUpArgs args{base + kX, base + kXs, route, reinterpret_cast<std::uint16_t*>(base + kGate),
                          reinterpret_cast<std::uint16_t*>(base + kUp), view_offset(0, rank), view_offset(1, rank),
                          view_offset(4, rank), view_offset(5, rank)};
  const auto grid = static_cast<unsigned>(12 * (width / 32));
  switch (routed_prefetch().up) {
    case 4: routed_up_gemv_ring<4><<<grid, MIRAGE_V41_FP4_GEMV_THREADS, 0, stream>>>(args, width); break;
    case 5: routed_up_gemv_ring<5><<<grid, MIRAGE_V41_FP4_GEMV_THREADS, 0, stream>>>(args, width); break;
    case 10: routed_up_gemv_ring<10><<<grid, MIRAGE_V41_FP4_GEMV_THREADS, 0, stream>>>(args, width); break;
    default: routed_up_gemv<<<grid, MIRAGE_V41_FP4_GEMV_THREADS, 0, stream>>>(args, width); break;
  }
  if ((status = cudaGetLastError()) != cudaSuccess) return status;
  if (!phase(1)) return cudaErrorUnknown;
  route_swiglu_routed<<<dim3(static_cast<unsigned>((width + 255) / 256), 6), 256, 0, stream>>>(
      route, rank, route_weights, reinterpret_cast<const __nv_bfloat16*>(base + kGate),
      reinterpret_cast<const __nv_bfloat16*>(base + kUp), reinterpret_cast<__nv_bfloat16*>(base + kStaging), rows);
  if ((status = cudaGetLastError()) != cudaSuccess) return status;
  if (!phase(2)) return cudaErrorUnknown;
  if (shared == nullptr) return status;
  return shared_up(rank, *shared, base, stream);
}

cudaError_t down_routed(unsigned rank, const SharedWeights* shared, void* token_workspace, float* routed,
                        unsigned* status_word, cudaStream_t stream, cudaEvent_t* phases) noexcept {
  const auto phase = [&](int k) { return phases == nullptr || cudaEventRecord(phases[k], stream) == cudaSuccess; };
  if (routed == nullptr || rank >= 4 || token_workspace == nullptr || status_word == nullptr ||
      reinterpret_cast<std::uintptr_t>(token_workspace) % 256 != 0)
    return cudaErrorInvalidValue;
  auto* base = static_cast<std::uint8_t*>(token_workspace);
  const unsigned rows = rows_of(shared != nullptr);
  rebuild_rows<<<dim3(9, rows), 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(base + kStaging), rows,
                                                   reinterpret_cast<__nv_bfloat16*>(base + kRows));
  cudaError_t status = cudaGetLastError();
  if (status == cudaSuccess)
    status = mirage_v41_act_quant(base + kRows, base + kH, base + kHs, static_cast<int>(rows), 2304, stream);
  if (status != cudaSuccess) return status;
  if (!phase(0)) return cudaErrorUnknown;
  const RoutedDownArgs args{base + kH, base + kHs, route_at(token_workspace), view_offset(2, rank),
                            view_offset(3, rank), routed, status_word};
  switch (routed_prefetch().down) {
    case 3: down_fold_routed_ring<3><<<static_cast<unsigned>(down_rows / 8), MIRAGE_V41_FP4_COMBINE_THREADS, 0, stream>>>(args); break;
    case 9: down_fold_routed_ring<9><<<static_cast<unsigned>(down_rows / 8), MIRAGE_V41_FP4_COMBINE_THREADS, 0, stream>>>(args); break;
    default: down_fold_routed<<<static_cast<unsigned>(down_rows / 8), MIRAGE_V41_FP4_COMBINE_THREADS, 0, stream>>>(args); break;
  }
  if ((status = cudaGetLastError()) != cudaSuccess) return status;
  if (!phase(1)) return cudaErrorUnknown;
  if (shared == nullptr) return status;
  return shared_down(rank, *shared, base, token_workspace, stream);
}

}  // namespace mirage::backends::deepseek_v41_ffn::mxfp4_colsplit4
