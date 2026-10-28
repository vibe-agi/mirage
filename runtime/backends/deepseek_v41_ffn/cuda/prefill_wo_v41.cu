// WO-A / WO-B of the V4.1 attention side for M rows of one TP rank; each row
// equals the C1 decode (src/plugin.cpp):
//   wo_a_bf16 = BF16_RN(float(E4M3 wo_a) * 2^(s - 127)) per 32 x 32 block, the
//             BF16 the package stored before the S5 storage pair (the decode's
//             mirage_v41_wo_a_fp8 widens every element the same way); the gemvx
//             tile dequantizes the E4M3 blocks while staging (gemvx_fp8), so
//             wo_a is read once as E4M3 and never widened in memory. P2: the
//             tile stages its UE8M0 scales in shared memory once per CTA
//             (4,096 rows: 7.29 -> 5.58 ms, same bits; opt-out
//             MIRAGE_V41_PREFILL_WO_A_SMEM_SCALES=0)
//   o_lora  = cublasGemmStridedBatchedEx(T, N, 1024, 1, 4096, wo_a[g], o[g]) per
//             local group g (G = 4 at world 2, 2 at world 4; bf16 out,
//             COMPUTE_32F): the decode's batch-G call
//             runs gemvx Tx 32, which the twin matches bit for bit; a batch-1
//             call of the same shape takes another order and does not, so the
//             decode must keep the grouped call
//   o_fp8   = quant_o_lora cubin (act_quant 1 x 32, UE8M0; world 4: its
//             source twin at 2,048 columns, the cubin bakes the 4,096-column row)
//   partial = wo_b cubin chain (fp8_gemm twin, K = 1024 G = this rank's slice)
//   out     = reduced bf16 [rows][5120]. World 2 default: in-place BF16
//             all-reduce on partial then D2D copy to out (C1 / sum_bf16_pair /
//             NCCL BF16 sum; two ranks make that one rounding of the exact sum).
//             Opt out to the official widen→FP32 AR→narrow path:
//             MIRAGE_V41_PREFILL_WO_B_FP32=1. World 4 always takes the FP32 path
//             (the R4 FP32 fold of four partials is not their BF16 fold).
#include "prefill_common_v41.cuh"
#include "prefill_internal_v41.hpp"
#include "mirage/backends/deepseek_v41_ffn/decode_twins_v41.h"
#include "pdl_launch_v41.hpp"
#include "prefill_wo_a_rows_v41.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

// Decode twin (cuda/decode_gemvx_v41.cu); linked via mirage_deepseek_v41_ffn_plugin.
extern "C" cudaError_t mirage_v41_wo_a_fp8(const void* x_bf16, const void* w_fp8, const void* scale_e8m0,
                                           void* y_bf16, cudaStream_t stream);
extern "C" cudaError_t mirage_v41_wo_a_fp8_rows(const void* x_bf16, const void* w_fp8, const void* scale_e8m0,
                                                void* y_bf16, int tokens, cudaStream_t stream);
extern "C" cudaError_t mirage_v41_wo_a_fp8_groups(const void* x_bf16, const void* w_fp8, const void* scale_e8m0,
                                                  void* y_bf16, int groups, cudaStream_t stream);
extern "C" cudaError_t mirage_v41_wo_a_fp8_rows_groups(const void* x_bf16, const void* w_fp8,
                                                       const void* scale_e8m0, void* y_bf16, int tokens, int groups,
                                                       cudaStream_t stream);

namespace mirage_v41_prefill {
namespace {

__global__ void widen(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, long long count) {
  MIRAGE_V41_PDL_ENTRY();
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) out[i] = __bfloat162float(in[i]);
}
__global__ void narrow(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, long long count) {
  MIRAGE_V41_PDL_ENTRY();
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) out[i] = __float2bfloat16_rn(in[i]);
}

// P1: the R4 FP32 fold of four gathered BF16 partials, then BF16 RN. Per
// element exactly widen (exact) -> acc = x0, acc = __fadd_rn(acc, x_r) for r =
// 1..3 (r4_fold.hpp r4_element_fp32) -> __float2bfloat16_rn (narrow above).
// parts: rank-major [4][count]; 8 elements per thread.
__global__ void fold_bf16_partials(const uint4* __restrict__ parts, uint4* __restrict__ out, long long vectors) {
  MIRAGE_V41_PDL_ENTRY();
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= vectors) return;
  uint4 v[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) v[r] = parts[r * vectors + i];
  const auto* p0 = reinterpret_cast<const __nv_bfloat16*>(&v[0]);
  const auto* p1 = reinterpret_cast<const __nv_bfloat16*>(&v[1]);
  const auto* p2 = reinterpret_cast<const __nv_bfloat16*>(&v[2]);
  const auto* p3 = reinterpret_cast<const __nv_bfloat16*>(&v[3]);
  uint4 result;
  auto* o = reinterpret_cast<__nv_bfloat16*>(&result);
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    float acc = __bfloat162float(p0[e]);
    acc = __fadd_rn(acc, __bfloat162float(p1[e]));
    acc = __fadd_rn(acc, __bfloat162float(p2[e]));
    acc = __fadd_rn(acc, __bfloat162float(p3[e]));
    o[e] = __float2bfloat16_rn(acc);
  }
  out[i] = result;
}

// MIRAGE_V41_PREFILL_WO_B_GATHER: unset or 1 = the BF16 partial gather, 0 =
// the FP32 R4 all-reduce (read per call so a gate can compare both paths).
bool wo_b_gather_enabled() {
  const char* value = std::getenv("MIRAGE_V41_PREFILL_WO_B_GATHER");
  return value == nullptr || value[0] != '0';
}

// Per-instantiation launch state of wo_a_rows_staged (rows 2..16); one rank's
// prefill launches are serialized on its stream thread.
int wo_a_staged_configured[kSpanTwinMaxRows + 1] = {};
int wo_a_balanced_configured[kSpanTwinMaxRows + 1] = {};

// A1c: MIRAGE_V41_PREFILL_WO_A_BALANCED (unset or 1 = on; 0 = the 32-row CTAs).
bool wo_a_balanced_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("MIRAGE_V41_PREFILL_WO_A_BALANCED");
    return value == nullptr || value[0] != '0';
  }();
  return enabled;
}

// wo_a_rows_balanced at 1..16 rows: 44-row CTAs (24 per group of 1,024 rows: one wave on the 48
// SMs at TP4), KC 512 x 3 stages up to 8 rows, KC 256 x 4 stages above (<= 96 KB of stages).
cudaError_t wo_a_rows_balanced(const __nv_bfloat16* x, const void* w_fp8, const std::uint8_t* scale,
                               __nv_bfloat16* y, int rows, int groups, cudaStream_t stream) {
  constexpr int outputs = 1024, k = 4096, r = 44;
  auto& configured = wo_a_balanced_configured[rows];
  const bool pdl = mirage_v41_pdl_enabled();
  const long long w_stride = static_cast<long long>(outputs) * k;
  namespace g = mirage_v41_gemvx;
  switch (rows) {
#define MIRAGE_V41_WO_A_BALANCED(T, KC, S)                                                                         \
  case T:                                                                                                         \
    return g::launch_wo_a_rows_balanced<KC, S, T, r>(configured, outputs, rows, groups, stream, pdl, x, w_fp8,    \
                                                     w_stride, scale, y, k);
    MIRAGE_V41_WO_A_BALANCED(1, 512, 3)
    MIRAGE_V41_WO_A_BALANCED(2, 512, 3)
    MIRAGE_V41_WO_A_BALANCED(3, 512, 3)
    MIRAGE_V41_WO_A_BALANCED(4, 512, 3)
    MIRAGE_V41_WO_A_BALANCED(5, 512, 3)
    MIRAGE_V41_WO_A_BALANCED(6, 512, 3)
    MIRAGE_V41_WO_A_BALANCED(7, 512, 3)
    MIRAGE_V41_WO_A_BALANCED(8, 512, 3)
    MIRAGE_V41_WO_A_BALANCED(9, 256, 4)
    MIRAGE_V41_WO_A_BALANCED(10, 256, 4)
    MIRAGE_V41_WO_A_BALANCED(11, 256, 4)
    MIRAGE_V41_WO_A_BALANCED(12, 256, 4)
    MIRAGE_V41_WO_A_BALANCED(13, 256, 4)
    MIRAGE_V41_WO_A_BALANCED(14, 256, 4)
    MIRAGE_V41_WO_A_BALANCED(15, 256, 4)
    MIRAGE_V41_WO_A_BALANCED(16, 256, 4)
#undef MIRAGE_V41_WO_A_BALANCED
    default:
      return cudaErrorInvalidValue;
  }
}

}  // namespace

cudaError_t wo_a_rows_staged(const void* x_bf16, const void* w_fp8, const void* scale_e8m0, void* y_bf16, int rows,
                             int groups, cudaStream_t stream) {
  static const bool enabled = [] {
    const char* value = std::getenv("MIRAGE_V41_PREFILL_WO_A_STAGED");
    return value == nullptr || value[0] != '0';
  }();
  constexpr int outputs = 1024, k = 4096, kc = 512, stages = 3;
  // Rows 1..16 with the balanced CTAs (A1c), else 2..16 with the 32-row CTAs.
  const bool balanced = wo_a_balanced_enabled();
  if (!enabled || x_bf16 == nullptr || w_fp8 == nullptr || scale_e8m0 == nullptr || y_bf16 == nullptr ||
      rows < (balanced ? 1 : 2) || rows > span_twin_rows() || (groups != 4 && groups != 2) ||
      reinterpret_cast<std::uintptr_t>(x_bf16) % 16 != 0 || reinterpret_cast<std::uintptr_t>(w_fp8) % 16 != 0)
    return cudaErrorInvalidValue;
  const auto* x = static_cast<const __nv_bfloat16*>(x_bf16);
  const auto* scale = static_cast<const std::uint8_t*>(scale_e8m0);
  auto* y = static_cast<__nv_bfloat16*>(y_bf16);
  if (balanced) return wo_a_rows_balanced(x, w_fp8, scale, y, rows, groups, stream);
  auto& configured = wo_a_staged_configured[rows];
  const bool pdl = mirage_v41_pdl_enabled();
  const long long w_stride = static_cast<long long>(outputs) * k;
  namespace g = mirage_v41_gemvx;
  switch (rows) {
#define MIRAGE_V41_WO_A_STAGED(T)                                                                              \
  case T:                                                                                                    \
    return g::launch_wo_a_rows_staged<kc, stages, T>(configured, outputs, rows, groups, stream, pdl, x, w_fp8, \
                                                     w_stride, scale, y, k);
    MIRAGE_V41_WO_A_STAGED(2)
    MIRAGE_V41_WO_A_STAGED(3)
    MIRAGE_V41_WO_A_STAGED(4)
    MIRAGE_V41_WO_A_STAGED(5)
    MIRAGE_V41_WO_A_STAGED(6)
    MIRAGE_V41_WO_A_STAGED(7)
    MIRAGE_V41_WO_A_STAGED(8)
    // A1b: 9..16 rows (MIRAGE_V41_PREFILL_ROWS16), 99 KB of stages at 16.
    MIRAGE_V41_WO_A_STAGED(9)
    MIRAGE_V41_WO_A_STAGED(10)
    MIRAGE_V41_WO_A_STAGED(11)
    MIRAGE_V41_WO_A_STAGED(12)
    MIRAGE_V41_WO_A_STAGED(13)
    MIRAGE_V41_WO_A_STAGED(14)
    MIRAGE_V41_WO_A_STAGED(15)
    MIRAGE_V41_WO_A_STAGED(16)
#undef MIRAGE_V41_WO_A_STAGED
    default:
      return cudaErrorInvalidValue;
  }
}

cudaError_t bf16_to_fp32(const void* in, float* out, long long count, cudaStream_t stream) {
  if (count <= 0) return cudaSuccess;
  pdl_launch(widen, dim3(static_cast<unsigned>((count + 255) / 256)), dim3(256), 0, stream,
             static_cast<const __nv_bfloat16*>(in), out, count);
  return cudaGetLastError();
}
cudaError_t fp32_to_bf16(const float* in, void* out, long long count, cudaStream_t stream) {
  if (count <= 0) return cudaSuccess;
  pdl_launch(narrow, dim3(static_cast<unsigned>((count + 255) / 256)), dim3(256), 0, stream, in,
             static_cast<__nv_bfloat16*>(out), count);
  return cudaGetLastError();
}

cudaError_t wo(const MirageV41Prefill& k, const WoArgs& a, cudaStream_t stream) {
  if (!mirage::backends::deepseek_v41_ffn::valid_attention_profile(a.attention_profile))
    return cudaErrorInvalidValue;
  if (a.rows <= 0) return cudaSuccess;
  // o is mutable workspace (the expired Q allocation). Both chunk boundaries
  // and each physical row preserve group-32 boundaries. Temporary scales need
  // rows*512 bytes of o_fp8's rows*4096 (world 4: rows*256 of rows*2048);
  // act_o_lora overwrites them after WO-A. The heads: 512 G / 2 * 16 / 512 = 8 G.
  if (a.groups != 4 && a.groups != 2) return cudaErrorInvalidValue;
  cudaError_t status = mirage_v41_attention_input_quant_heads(
      a.o, a.o_fp8, a.rows, a.groups * 8, static_cast<std::uint32_t>(a.attention_profile), stream);
  if (status != cudaSuccess) return status;
  mark_stage("wo_o_quant", stream);
  const auto* o = static_cast<const __nv_bfloat16*>(a.o);
  const auto* wo_a = static_cast<const std::uint8_t*>(a.wo_a);
  const auto* wo_a_scale = static_cast<const std::uint8_t*>(a.wo_a_scale);
  auto* o_lora = static_cast<__nv_bfloat16*>(a.o_lora);
  // Small M: staged FP8 twin (shared weight load across tokens) instead of four
  // TMA gemvx_fp8 tiles. rows==1: mirage_v41_wo_a_fp8; rows 2..8: *_rows on the
  // chunk-major o store (no pack). Opt out: MIRAGE_V41_PREFILL_WO_A_FP8=0.
  const int o_rows = a.groups * 1024;  // o_lora width = wo_b's K slice
  bool wo_a_done = false;
  if (a.rows >= 1 && a.rows <= span_twin_rows()) {
    const char* disable = std::getenv("MIRAGE_V41_PREFILL_WO_A_FP8");
    if (disable == nullptr || disable[0] != '0') {
      // Rows 2..8: the x-staged copy (M10-3), else the decode's rows kernel (same bits).
      // A1c: one row too on the balanced staged CTAs (same bits as the single-token twin).
      status = wo_a_rows_staged(o, wo_a, wo_a_scale, o_lora, a.rows, a.groups, stream);
      if (status == cudaErrorInvalidValue && a.rows == 1)
        status = mirage_v41_wo_a_fp8_groups(o, wo_a, wo_a_scale, o_lora, a.groups, stream);
      if (status == cudaErrorInvalidValue && a.rows > 1)
        status = mirage_v41_wo_a_fp8_rows_groups(o, wo_a, wo_a_scale, o_lora, a.rows, a.groups, stream);
      if (status == cudaSuccess)
        wo_a_done = true;
      else if (status != cudaErrorInvalidValue)
        return status;
    }
  }
  if (!wo_a_done) {
    for (int g = 0; g < a.groups; ++g) {  // group g: W rows 1024 g .. (scale rows 32 g ..)
      const __nv_bfloat16* x = o + (static_cast<std::size_t>(g / 2) * a.rows * 8192) + (g % 2) * 4096;
      status = gemvx_fp8(x, 8192, wo_a + static_cast<std::size_t>(g) * 1024 * 4096,
                         wo_a_scale + static_cast<std::size_t>(g) * 32 * 128, 128, o_lora + g * 1024, o_rows,
                         a.rows, 1024, 4096, stream);
      if (status != cudaSuccess) return status;
    }
  }
  mark_stage("wo_a", stream);
  status = a.groups == 4
               ? act_quant(k.act_o_lora, a.o_lora, a.o_fp8, a.o_scale, 128, a.rows, stream)
               : mirage_v41_act_quant(a.o_lora, a.o_fp8, a.o_scale, a.rows, o_rows, stream);
  if (status == cudaSuccess) mark_stage("wo_lora_quant", stream);
  // P1 (world 4, prefill spans): every rank's partial is BF16 out of the wo_b
  // chain, so the ring carries those BF16 partials (half the bytes of the FP32
  // R4 all-reduce of their widened copies) and fold_bf16_partials does the
  // widen + R4 + narrow: the same bytes as the FP32 path below. Per chunk of
  // <= kWoGatherChunkRows rows: wo_b straight into this rank's slot of the
  // rank-major staging, the in-place all-gather, the fold into out (one chunk
  // = the whole span unless the caller's collective bounds the gather).
  // A1e: verify spans of <= 8 rows too (MIRAGE_V41_SPAN_WO_B_GATHER, unset or 1
  // = on, read per call): on the RDMA byte gather one gather of the BF16
  // partials costs about half an FP32 all-reduce, and the fold is that
  // all-reduce's R4 order (same bits).
  const char* span_gather = std::getenv("MIRAGE_V41_SPAN_WO_B_GATHER");
  const int min_rows = span_gather == nullptr || span_gather[0] != '0' ? 1 : kWoGatherMinRows;
  if (status == cudaSuccess && a.groups == 2 && a.rows >= min_rows && a.all_gather != nullptr &&
      a.all_reduce != nullptr && a.gather_staging != nullptr && a.out != a.partial && wo_b_gather_enabled()) {
    // P1a deferred tail: one chunk of all rows, the GEMM only (the gather and
    // the fold run on the tail's stream, wo_gather_fold).
    const int chunk =
        a.defer_gather ? a.rows : a.gather_chunk_rows > 0 ? std::min(a.rows, a.gather_chunk_rows) : a.rows;
    if (static_cast<std::size_t>(chunk) * 4 * 5120 * sizeof(__nv_bfloat16) > a.gather_staging_bytes ||
        reinterpret_cast<std::uintptr_t>(a.gather_staging) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(a.out) % 16 != 0 || a.rank < 0 || a.rank >= 4)
      return cudaErrorInvalidValue;
    auto* staging = static_cast<__nv_bfloat16*>(a.gather_staging);
    for (int c = 0; c < a.rows; c += chunk) {
      const int n = std::min(chunk, a.rows - c);
      const std::size_t count = static_cast<std::size_t>(n) * 5120;
      if ((status = fp8_gemm_rows(static_cast<const std::uint8_t*>(a.o_fp8) + static_cast<std::size_t>(c) * o_rows,
                                  static_cast<const std::uint8_t*>(a.o_scale) + static_cast<std::size_t>(c) * (o_rows / 32),
                                  a.wo_b, a.wo_b_scale, staging + static_cast<std::size_t>(a.rank) * count, 5120, 5120,
                                  0, n, 5120, o_rows, a.gemm_scratch, stream)) != cudaSuccess)
        return status;
      if (a.defer_gather) {
        mark_stage("wo_b", stream);
        return cudaSuccess;
      }
      if (!a.all_gather(a.collective, staging, count * sizeof(__nv_bfloat16), stream)) return cudaErrorLaunchFailure;
      const long long vectors = static_cast<long long>(count / 8);
      pdl_launch(fold_bf16_partials, dim3(static_cast<unsigned>((vectors + 255) / 256)), dim3(256), 0, stream,
                 reinterpret_cast<const uint4*>(staging),
                 reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(a.out) + static_cast<std::size_t>(c) * 5120),
                 vectors);
      if ((status = cudaGetLastError()) != cudaSuccess) return status;
    }
    mark_stage("wo_b", stream);
    mark_stage("wo_reduce", stream);
    return cudaSuccess;
  }
  if (a.defer_gather) return status != cudaSuccess ? status : cudaErrorInvalidValue;  // P1a needs the gather path
  if (status != cudaSuccess ||
      (status = fp8_gemm_rows(a.o_fp8, a.o_scale, a.wo_b, a.wo_b_scale, a.partial, 5120, 5120, 0, a.rows, 5120, o_rows,
                              a.gemm_scratch, stream)) != cudaSuccess)
    return status;
  mark_stage("wo_b", stream);
  const long long count = static_cast<long long>(a.rows) * 5120;
  const char* force_fp32 = std::getenv("MIRAGE_V41_PREFILL_WO_B_FP32");
  const bool use_fp32 =
      a.groups != 4 || (force_fp32 != nullptr && force_fp32[0] == '1' && force_fp32[1] == '\0');
  if (!use_fp32) {
    // dtype 0 = BF16 (attention_reduce → all_reduce_bf16); in place on partial.
    if (a.all_reduce != nullptr &&
        !a.all_reduce(a.collective, a.partial, static_cast<std::size_t>(count), 0, stream))
      return cudaErrorLaunchFailure;
    if (a.out == a.partial) return cudaSuccess;
    return cudaMemcpyAsync(a.out, a.partial, static_cast<std::size_t>(count) * sizeof(__nv_bfloat16),
                           cudaMemcpyDeviceToDevice, stream);
  }
  if ((status = bf16_to_fp32(a.partial, a.partial32, count, stream)) != cudaSuccess) return status;
  if (a.all_reduce != nullptr &&
      !a.all_reduce(a.collective, a.partial32, static_cast<std::size_t>(count), 1, stream))
    return cudaErrorLaunchFailure;
  status = fp32_to_bf16(a.partial32, a.out, count, stream);
  if (status == cudaSuccess) mark_stage("wo_reduce", stream);
  return status;
}

bool wo_gather_path(int rows) {
  const char* span_gather = std::getenv("MIRAGE_V41_SPAN_WO_B_GATHER");
  const int min_rows = span_gather == nullptr || span_gather[0] != '0' ? 1 : kWoGatherMinRows;
  return rows >= min_rows && wo_b_gather_enabled();
}

// P1a: the deferred tail's half of wo()'s gather path (after wo() with
// defer_gather): the in-place all-gather of the rank-major [4][rows][5120]
// BF16 staging and the R4 fold into out, on `stream` -- the calls wo() makes
// for its one chunk, with the same arguments.
cudaError_t wo_gather_fold(const WoArgs& a, cudaStream_t stream) {
  if (a.rows <= 0 || a.all_gather == nullptr || a.gather_staging == nullptr || a.out == nullptr ||
      static_cast<std::size_t>(a.rows) * 4 * 5120 * sizeof(__nv_bfloat16) > a.gather_staging_bytes)
    return cudaErrorInvalidValue;
  const std::size_t count = static_cast<std::size_t>(a.rows) * 5120;
  auto* staging = static_cast<__nv_bfloat16*>(a.gather_staging);
  if (!a.all_gather(a.collective, staging, count * sizeof(__nv_bfloat16), stream)) return cudaErrorLaunchFailure;
  const long long vectors = static_cast<long long>(count / 8);
  pdl_launch(fold_bf16_partials, dim3(static_cast<unsigned>((vectors + 255) / 256)), dim3(256), 0, stream,
             reinterpret_cast<const uint4*>(staging), reinterpret_cast<uint4*>(a.out), vectors);
  const cudaError_t status = cudaGetLastError();
  if (status == cudaSuccess) mark_stage("wo_reduce", stream);
  return status;
}

}  // namespace mirage_v41_prefill
