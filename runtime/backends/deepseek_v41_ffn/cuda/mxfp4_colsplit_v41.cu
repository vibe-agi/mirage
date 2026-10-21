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
  const std::size_t first = kSharedUp * token.rank;
  if ((status = mirage_deepseek_v41_fp8_gemv_m1(base + kX, static_cast<const std::uint8_t*>(shared->w1) + first * 5120,
                                                base + kSharedGate, base + kXs,
                                                static_cast<const std::uint8_t*>(shared->w1_scale) + first / 32 * 160,
                                                static_cast<int>(kSharedUp), 5120, stream)) != cudaSuccess ||
      (status = mirage_deepseek_v41_fp8_gemv_m1(base + kX, static_cast<const std::uint8_t*>(shared->w3) + first * 5120,
                                                base + kSharedUpRow, base + kXs,
                                                static_cast<const std::uint8_t*>(shared->w3_scale) + first / 32 * 160,
                                                static_cast<int>(kSharedUp), 5120, stream)) != cudaSuccess)
    return status;
  shared_swiglu<<<static_cast<unsigned>((kSharedUp + 255) / 256), 256, 0, stream>>>(
      token.rank, reinterpret_cast<const __nv_bfloat16*>(base + kSharedGate),
      reinterpret_cast<const __nv_bfloat16*>(base + kSharedUpRow), reinterpret_cast<__nv_bfloat16*>(base + kStaging));
  return cudaGetLastError();
}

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
  const std::size_t first = kSharedDown * token.rank;
  auto* out = pack(token_workspace) + token.rank * output_words(true) + 1280;
  return mirage_deepseek_v41_fp8_gemv_m1(base + kH + 6 * 2304, static_cast<const std::uint8_t*>(shared->w2) + first * 2304,
                                         out, base + kHs + 6 * 72,
                                         static_cast<const std::uint8_t*>(shared->w2_scale) + first / 32 * 72,
                                         static_cast<int>(kSharedDown), 2304, stream);
}

cudaError_t unpack(const float* packed, float* partial, __nv_bfloat16* shared_output, cudaStream_t stream) noexcept {
  if (packed == nullptr || partial == nullptr) return cudaErrorInvalidValue;
  unpack_kernel<<<20, 256, 0, stream>>>(packed, partial, shared_output);
  return cudaGetLastError();
}

}  // namespace mirage::backends::deepseek_v41_ffn::mxfp4_colsplit4
