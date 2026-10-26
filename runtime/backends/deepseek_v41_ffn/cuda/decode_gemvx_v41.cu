// M = 1 decode twins of the two widest cuBLAS GEMVs of the rank-local V4.1 decode on the
// checkpoint's own weight storage (V3, S5 storage pair, 2026-10-01; cuda/decode_gemvx_v41.cuh has
// the order and the schedule):
//   * LM head: cublasGemmEx(T, N, 64640, 1, 5120, W FP32, x FP32, COMPUTE_32F_PEDANTIC) runs
//     gemvx<float, ..., 6> with block (16, 4) on GB10, Tx = 16 chains, V = 1; the twin reads the
//     BF16 lm_head rows (the FP32 weights are their exact widening) and the BF16 final norm.
//   * wo_a: cublasGemmStridedBatchedEx(T, N, 1024, 1, 4096, W BF16, x BF16, batch 4, COMPUTE_32F)
//     runs gemvx<bf16, ..., 7> with block (32, 4), Tx = 32, V = 1; the twin reads the E4M3 weights
//     and UE8M0 32 x 32 block scales and widens each element as the package's BF16 fold did.
// Both use the shared-memory staged schedule (gemv_staged). tests/v41_gemvx_storage_twins_test.cu
// compares both with those cuBLAS calls bit for bit.
#include "mirage/backends/deepseek_v41_ffn/decode_gemvx_v41.h"

#include "decode_gemvx_v41.cuh"
#include "pdl_launch_v41.hpp"

namespace {

namespace g = mirage_v41_gemvx;
constexpr int lm_head_kc = 256, lm_head_stages = 3;  // sweep on GB10: 3.27 ms (202 GB/s)
constexpr int wo_a_kc = 512, wo_a_stages = 3;        // sweep on GB10: 82.7 us (203 GB/s)

}  // namespace

// Launch-configuration state of the two instantiations (external linkage: deterministic names). The
// Plugin launches both under its submission lock.
namespace mirage_v41_gemvx_state {
int lm_head_configured = 0;
int wo_a_configured = 0;
}  // namespace mirage_v41_gemvx_state

extern "C" cudaError_t mirage_v41_lm_head_bf16(const void* x_bf16, const void* w_bf16, float* logits,
                                               int rows, int k, cudaStream_t stream) {
  if (x_bf16 == nullptr || w_bf16 == nullptr || logits == nullptr || rows <= 0 || rows % 32 != 0 || k <= 0 ||
      k % lm_head_kc != 0 || k > 5120)
    return cudaErrorInvalidValue;
  return g::launch_staged<16, false, lm_head_kc, lm_head_stages, false>(
      mirage_v41_gemvx_state::lm_head_configured, dim3(static_cast<unsigned>(rows / 32), 1, 1), stream, mirage_v41_pdl_enabled(),
      static_cast<const __nv_bfloat16*>(x_bf16), 0LL, w_bf16, 0LL, nullptr, logits, 0LL, rows, k);
}

extern "C" cudaError_t mirage_v41_wo_a_fp8(const void* x_bf16, const void* w_fp8, const void* scale_e8m0,
                                           void* y_bf16, cudaStream_t stream) {
  return mirage_v41_wo_a_fp8_groups(x_bf16, w_fp8, scale_e8m0, y_bf16, 4, stream);
}

extern "C" cudaError_t mirage_v41_wo_a_fp8_groups(const void* x_bf16, const void* w_fp8,
                                                  const void* scale_e8m0, void* y_bf16, int groups,
                                                  cudaStream_t stream) {
  constexpr int rows = 1024, k = 4096;
  if (x_bf16 == nullptr || w_fp8 == nullptr || scale_e8m0 == nullptr || y_bf16 == nullptr ||
      (groups != 4 && groups != 2))
    return cudaErrorInvalidValue;
  return g::launch_staged<32, true, wo_a_kc, wo_a_stages, true>(
      mirage_v41_gemvx_state::wo_a_configured, dim3(rows / 32, groups, 1), stream, mirage_v41_pdl_enabled(), static_cast<const __nv_bfloat16*>(x_bf16),
      static_cast<long long>(k), w_fp8, static_cast<long long>(rows) * k,
      static_cast<const std::uint8_t*>(scale_e8m0), y_bf16, static_cast<long long>(rows), rows, k);
}

namespace mirage_v41_gemvx_state {
int wo_a_rows_configured[9] = {};
}  // namespace mirage_v41_gemvx_state

extern "C" cudaError_t mirage_v41_wo_a_fp8_rows(const void* x_bf16, const void* w_fp8, const void* scale_e8m0,
                                                void* y_bf16, int tokens, cudaStream_t stream) {
  return mirage_v41_wo_a_fp8_rows_groups(x_bf16, w_fp8, scale_e8m0, y_bf16, tokens, 4, stream);
}

extern "C" cudaError_t mirage_v41_wo_a_fp8_rows_groups(const void* x_bf16, const void* w_fp8,
                                                       const void* scale_e8m0, void* y_bf16, int tokens,
                                                       int groups, cudaStream_t stream) {
  constexpr int rows = 1024, k = 4096;
  if (tokens == 1) return mirage_v41_wo_a_fp8_groups(x_bf16, w_fp8, scale_e8m0, y_bf16, groups, stream);
  if (x_bf16 == nullptr || w_fp8 == nullptr || scale_e8m0 == nullptr || y_bf16 == nullptr || tokens < 2 ||
      tokens > 8 || (groups != 4 && groups != 2))
    return cudaErrorInvalidValue;
  const auto* x = static_cast<const __nv_bfloat16*>(x_bf16);
  auto* y = static_cast<__nv_bfloat16*>(y_bf16);
  auto& configured = mirage_v41_gemvx_state::wo_a_rows_configured[tokens];
  const bool pdl = mirage_v41_pdl_enabled();
  const long long w_stride = static_cast<long long>(rows) * k;
  switch (tokens) {
#define MIRAGE_V41_WO_A_ROWS(T)                                                                                      \
  case T:                                                                                                          \
    return g::launch_staged_fp8_rows<32, wo_a_kc, wo_a_stages, T>(configured, rows, tokens, groups, stream, pdl, x, \
                                                                  w_fp8, w_stride,                                 \
                                                                  static_cast<const std::uint8_t*>(scale_e8m0), y,  \
                                                                  k);
    MIRAGE_V41_WO_A_ROWS(2)
    MIRAGE_V41_WO_A_ROWS(3)
    MIRAGE_V41_WO_A_ROWS(4)
    MIRAGE_V41_WO_A_ROWS(5)
    MIRAGE_V41_WO_A_ROWS(6)
    MIRAGE_V41_WO_A_ROWS(7)
    MIRAGE_V41_WO_A_ROWS(8)
#undef MIRAGE_V41_WO_A_ROWS
    default:
      return cudaErrorInvalidValue;
  }
}

// T token rows over one weight read (speculative verify, design §8.1 (B)); tokens == 1 is the
// production kernel above.
namespace mirage_v41_gemvx_state {
int lm_head_rows_configured[9] = {};
}  // namespace mirage_v41_gemvx_state

extern "C" cudaError_t mirage_v41_lm_head_bf16_rows(const void* x_bf16, long long x_ld, const void* w_bf16,
                                                    float* logits, long long logits_ld, int rows, int tokens, int k,
                                                    cudaStream_t stream) {
  if (tokens == 1)
    return x_ld < 0 ? cudaErrorInvalidValue : mirage_v41_lm_head_bf16(x_bf16, w_bf16, logits, rows, k, stream);
  if (x_bf16 == nullptr || w_bf16 == nullptr || logits == nullptr || rows <= 0 || rows % 32 != 0 || k <= 0 ||
      k % lm_head_kc != 0 || k > 5120 || tokens < 2 || tokens > 8 || x_ld < k || x_ld % 2 != 0 || logits_ld < rows ||
      reinterpret_cast<std::uintptr_t>(x_bf16) % 4 != 0)
    return cudaErrorInvalidValue;
  const auto* x = static_cast<const __nv_bfloat16*>(x_bf16);
  auto& configured = mirage_v41_gemvx_state::lm_head_rows_configured[tokens];
  const bool pdl = mirage_v41_pdl_enabled();
  switch (tokens) {
#define MIRAGE_V41_LM_HEAD_ROWS(T)                                                                                  \
  case T:                                                                                                         \
    return g::launch_staged_rows<16, lm_head_kc, lm_head_stages, T>(configured, rows, stream, pdl, x, x_ld, w_bf16, \
                                                                    logits, logits_ld, k);
    MIRAGE_V41_LM_HEAD_ROWS(2)
    MIRAGE_V41_LM_HEAD_ROWS(3)
    MIRAGE_V41_LM_HEAD_ROWS(4)
    MIRAGE_V41_LM_HEAD_ROWS(5)
    MIRAGE_V41_LM_HEAD_ROWS(6)
    MIRAGE_V41_LM_HEAD_ROWS(7)
    MIRAGE_V41_LM_HEAD_ROWS(8)
#undef MIRAGE_V41_LM_HEAD_ROWS
    default:
      return cudaErrorInvalidValue;
  }
}

// D4 (H8): the drafter's FP8 LM head, 1..8 token rows over one weight read (FP32 logits).
namespace mirage_v41_gemvx_state {
int lm_head_fp8_rows_configured[9] = {};
}  // namespace mirage_v41_gemvx_state

extern "C" cudaError_t mirage_v41_lm_head_fp8_rows(const void* x_bf16, long long x_ld, const void* w_fp8,
                                                   const void* scale_e8m0, float* logits, long long logits_ld,
                                                   int rows, int tokens, int k, cudaStream_t stream) {
  if (x_bf16 == nullptr || w_fp8 == nullptr || scale_e8m0 == nullptr || logits == nullptr || rows <= 0 ||
      rows % 32 != 0 || k <= 0 || k % wo_a_kc != 0 || k > 8192 || tokens < 1 || tokens > 8 || x_ld < k ||
      x_ld % 4 != 0 || logits_ld < rows || reinterpret_cast<std::uintptr_t>(x_bf16) % 8 != 0)
    return cudaErrorInvalidValue;
  const auto* x = static_cast<const __nv_bfloat16*>(x_bf16);
  const auto* s = static_cast<const std::uint8_t*>(scale_e8m0);
  auto& configured = mirage_v41_gemvx_state::lm_head_fp8_rows_configured[tokens];
  const bool pdl = mirage_v41_pdl_enabled();
  switch (tokens) {
#define MIRAGE_V41_LM_HEAD_FP8_ROWS(T)                                                                          \
  case T:                                                                                                     \
    return g::launch_staged_fp8_rows_f32<32, wo_a_kc, wo_a_stages, T>(configured, rows, stream, pdl, x, x_ld,  \
                                                                      w_fp8, s, logits, logits_ld, k);
    MIRAGE_V41_LM_HEAD_FP8_ROWS(1)
    MIRAGE_V41_LM_HEAD_FP8_ROWS(2)
    MIRAGE_V41_LM_HEAD_FP8_ROWS(3)
    MIRAGE_V41_LM_HEAD_FP8_ROWS(4)
    MIRAGE_V41_LM_HEAD_FP8_ROWS(5)
    MIRAGE_V41_LM_HEAD_FP8_ROWS(6)
    MIRAGE_V41_LM_HEAD_FP8_ROWS(7)
    MIRAGE_V41_LM_HEAD_FP8_ROWS(8)
#undef MIRAGE_V41_LM_HEAD_FP8_ROWS
    default:
      return cudaErrorInvalidValue;
  }
}
