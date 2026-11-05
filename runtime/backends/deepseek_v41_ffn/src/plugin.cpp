#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"
#include "mirage/backends/deepseek_v41_ffn/engram_rows.hpp"
#include "mirage/backends/deepseek_v41_ffn/decode_layer_v41.h"
#include "mirage/backends/deepseek_v41_ffn/decode_gemvx_v41.h"
#include "mirage/backends/deepseek_v41_ffn/decode_twins_v41.h"
#include "mirage/backends/deepseek_v41_ffn/dspark_v41.h"
#include "mirage/backends/deepseek_v41_ffn/dspark_glue_v41.h"
#include "mirage/backends/deepseek_v41_ffn/sparse_attention_v41.h"
#include "mirage/backends/deepseek_v41_ffn/tp_world_v41.h"
#include "mirage/backends/deepseek_v41_ffn/main_hidden_v41.h"
#include "mirage/backends/deepseek_v41_ffn/mhc_split_v41.h"
#include "mirage/backends/deepseek_v4_ffn/sampler.hpp"  // V2 coupled drafts: the M7b TP exchange

#include "deepseek_v41_ffn_fp4_gemv.hpp"
#include "fp4_gemv_m1.cuh"
#include "pdl_launch_v41.hpp"
#include "prefill_internal_v41.hpp"  // fp8_gemv_rows: the DSpark drafter's few-row FP8 GEMMs
#include "deepseek_v41_ffn_gemm_down.hpp"
#include "deepseek_v41_ffn_gemm_up.hpp"
#include "deepseek_v41_ffn_glue.hpp"
#include "deepseek_v41_ffn_glue_c16.hpp"
#include "deepseek_v41_ffn_engram_quant.hpp"
#include "deepseek_v41_ffn_engram_wkv.hpp"
#include "deepseek_v41_ffn_engram_hash.hpp"
#include "deepseek_v41_ffn_csa2.hpp"
#include "deepseek_v41_ffn_kv.hpp"
#include "deepseek_v41_ffn_mhc.hpp"
#include "deepseek_v41_ffn_q_a.hpp"
#include "deepseek_v41_ffn_q_b.hpp"
#include "deepseek_v41_ffn_quant_hidden.hpp"
#include "deepseek_v41_ffn_quant_compressed_kv_inplace.hpp"
#include "deepseek_v41_ffn_quant_index_k_inplace.hpp"
#include "deepseek_v41_ffn_quant_kv_inplace.hpp"
#include "deepseek_v41_ffn_quant_o_lora.hpp"
#include "deepseek_v41_ffn_quant_q_lora.hpp"
#include "deepseek_v41_ffn_quant_swiglu.hpp"
#include "deepseek_v41_ffn_reindex.hpp"
#include "deepseek_v41_ffn_router_top6.hpp"
#include "deepseek_v41_ffn_shared_down.hpp"
#include "deepseek_v41_ffn_shared_up.hpp"
#include "deepseek_v41_ffn_tp2_local.hpp"
#include "deepseek_v41_ffn_wo_b.hpp"
#include "deepseek_v41_ffn_index_q.hpp"

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <array>
#include <atomic>
#include <algorithm>
#include <chrono>
#include <charconv>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

// Bit-exact M=1 twin of the fp8_gemm_kernel__kernel cubins (cuda/fp8_gemv_m1.cu).
extern "C" cudaError_t mirage_deepseek_v41_fp8_gemv_m1(
    const void*, const void*, void*, const void*, const void*, int, int,
    cudaStream_t);

namespace mirage::backends::deepseek_v41_ffn {
namespace {
namespace e = embedded;

// Programmatic dependent launch (cuda/pdl_v41.cuh, cuda/pdl_launch_v41.hpp):
// every kernel of the source-built glue, parallel Router, rank-local TP2 and
// FP4 twin cubins starts with MIRAGE_V41_PDL_ENTRY (it waits for the previous
// kernel at entry), so launch_kernel launches it with programmatic stream
// serialization; kernels of every other module (the admitted AOT cubins, the
// unchanged C16 / reindex / Engram-hash cubins) keep ordinary launches. The
// set is process-wide: an instance registers those modules once it is fully
// created and removes every module of its own before unloading it.
class PdlModules final {
 public:
  void add(CUmodule module) noexcept {
    if (module == nullptr) return;
    for (auto& slot : slots_) {
      CUmodule empty = nullptr;
      if (slot.compare_exchange_strong(empty, module, std::memory_order_acq_rel)) return;
    }  // full: that module's kernels keep ordinary launches
  }
  void remove(CUmodule module) noexcept {
    if (module == nullptr) return;
    for (auto& slot : slots_) {
      CUmodule expected = module;
      slot.compare_exchange_strong(expected, nullptr, std::memory_order_acq_rel);
    }
  }
  [[nodiscard]] bool contains(CUmodule module) const noexcept {
    if (module == nullptr) return false;
    for (const auto& slot : slots_)
      if (slot.load(std::memory_order_acquire) == module) return true;
    return false;
  }

 private:
  std::array<std::atomic<CUmodule>, 64> slots_{};
};

PdlModules& pdl_modules() noexcept {
  static PdlModules modules;
  return modules;
}

// MIRAGE_V41_DECODE_TWINS=0 keeps the admitted act_quant cubins and cuBLAS's
// mHC projection; otherwise their bit-identical, PDL-launched twins
// (cuda/decode_twins_v41.cu, tests/v41_decode_twins_test.cu) run instead.
bool decode_twins_enabled() noexcept {
  static const bool enabled = [] {
    const char* value = std::getenv("MIRAGE_V41_DECODE_TWINS");
    return !(value != nullptr && std::strcmp(value, "0") == 0);
  }();
  return enabled;
}

// cuLaunchKernel, with programmatic stream serialization for a PDL module's kernel.
CUresult launch_kernel(CUfunction function, unsigned grid_x, unsigned grid_y, unsigned grid_z,
                       unsigned block_x, unsigned block_y, unsigned block_z,
                       unsigned shared_bytes, CUstream stream, void** parameters,
                       void** extra) noexcept {
  CUmodule module{};
  if (cuFuncGetModule(&module, function) == CUDA_SUCCESS && pdl_modules().contains(module))
    return mirage_v41_pdl_launch_driver(function, grid_x, grid_y, grid_z, block_x, block_y,
                                        block_z, shared_bytes, stream, parameters, extra);
  return cuLaunchKernel(function, grid_x, grid_y, grid_z, block_x, block_y, block_z,
                        shared_bytes, stream, parameters, extra);
}

constexpr char router_id[] = "deepseek_v41.router_sqrtsoftplus_top6.v1";
constexpr char routed_id[] = "deepseek_v41.fp4_routed_expert.v1";
constexpr char shared_id[] = "deepseek_v41.fp8_shared_expert.v1";
constexpr char combine_id[] = "deepseek_v41.layer0_ffn_combine.v1";
constexpr char engram_id[] = "deepseek_v41.engram_bounded24.v1";
constexpr char streamed_engram_id[] = "deepseek_v41.engram_streamed.v1";
constexpr char engram_hash_id[] = "deepseek_v41.ngram_hash.v1";
constexpr char embedding_id[] = "deepseek_v41.embedding_expand.v1";
#ifdef MIRAGE_V41_AOT_SOURCE_MODE
constexpr const char* engram_update_cache_entry = embedded::engram_update_cache_entry;
constexpr const char* engram_hash_entry = embedded::engram_hash_ngrams_entry;
#else
constexpr char engram_update_cache_entry[] =
    "_ZN59_GLOBAL__N__4d43f497_30_official_engram_hash_native_cu_main12update_cacheEPKlPKhPKiPlii";
constexpr char engram_hash_entry[] =
    "_ZN59_GLOBAL__N__4d43f497_30_official_engram_hash_native_cu_main11hash_ngramsEPKlS1_S1_S1_liiPl";
#endif
constexpr char attention_id[] = "deepseek_v41.attention.window.tp2_h16x2.v1";
constexpr char full_attention_id[] =
    "deepseek_v41.attention.full_ratio2.tp2_h16x2.v1";
constexpr char reuse_attention_id[] =
    "deepseek_v41.attention.reuse_ratio2.tp2_h16x2.v1";
constexpr char reindex_attention_id[] =
    "deepseek_v41.attention.reindex_ratio1_513_position512.tp2_h16x2.v1";
constexpr char generic_full_attention_id[] =
    "deepseek_v41.attention.full.tp2_h16x2.v1";
constexpr char generic_reuse_attention_id[] =
    "deepseek_v41.attention.reuse.tp2_h16x2.v1";
constexpr char generic_reindex_attention_id[] =
    "deepseek_v41.attention.reindex.tp2_h16x2.v1";
// Rank-local TP2 Plan (design D1): one rank's column/row halves; the official
// collectives run through the ActivationInput hooks.
constexpr char tp2_embedding_id[] = "deepseek_v41.embedding.tp2_local.v1";
constexpr char tp2_engram_id[] = "deepseek_v41.engram_streamed.tp2_local.v1";
// S5 storage pair (V3 v3k, plan v2f): the rank-local LM head reads the checkpoint's BF16 rows and
// the rank-local attention the checkpoint's E4M3 wo_a with its UE8M0 32 x 32 block scales (operand
// after wo_a); cuda/decode_gemvx_v41.cu replays the cuBLAS gemvx order on that storage.
constexpr char tp2_lm_head_id[] = "deepseek_v41.lm_head.tp2_local.v2";
constexpr char tp2_window_attention_id[] =
    "deepseek_v41.attention.window.tp2_local_h16x2.v2";
// S5 (Plan v2d, docs/plans/deepseek-v41-long-context.md section 10): the index
// sources take the whole Indexer wq_b (+ scale) and weights_proj (index heads
// 0..31, official order) on both ranks, for the prefill query split; the
// decode reads this rank's half of them.
constexpr char tp2_full_attention_id[] =
    "deepseek_v41.attention.full.tp2_local_h16x2_index32.v2";
constexpr char tp2_reuse_attention_id[] =
    "deepseek_v41.attention.reuse.tp2_local_h16x2.v2";
constexpr char tp2_reindex_attention_id[] =
    "deepseek_v41.attention.reindex.tp2_local_h16x2_index32.v2";
// Rank-local TP4 (docs/plans/deepseek-v41-tp4-dspark.md section 3): the same
// operations on one rank's quarter shards (16 heads = one h16 group, 2 o-groups,
// wo_b K = 2,048, 8 local index heads, vocab quarters); the index sources keep
// the whole Indexer projections (S5).
constexpr char tp4_embedding_id[] = "deepseek_v41.embedding.tp4_local.v1";
constexpr char tp4_engram_id[] = "deepseek_v41.engram_streamed.tp4_local.v1";
constexpr char tp4_lm_head_id[] = "deepseek_v41.lm_head.tp4_local.v2";
constexpr char tp4_window_attention_id[] =
    "deepseek_v41.attention.window.tp4_local_h16x1.v2";
constexpr char tp4_full_attention_id[] =
    "deepseek_v41.attention.full.tp4_local_h16x1_index32.v2";
constexpr char tp4_reuse_attention_id[] =
    "deepseek_v41.attention.reuse.tp4_local_h16x1.v2";
constexpr char tp4_reindex_attention_id[] =
    "deepseek_v41.attention.reindex.tp4_local_h16x1_index32.v2";
constexpr char ffn_prepare_id[] = "deepseek_v41.ffn_prepare.v1";
constexpr char ffn_finish_id[] = "deepseek_v41.ffn_finish.v1";
constexpr char final_norm_id[] = "deepseek_v41.final_norm.v1";
constexpr char lm_head_id[] = "deepseek_v41.lm_head.v1";
constexpr char greedy_id[] = "deepseek_v41.greedy_argmax.v1";
// M6 (docs/plans/deepseek-v41-dspark-drafter.md §1): the DSpark target row
// main_hidden = cat(mean_hc(h_37), mean_hc(h_38), mean_hc(h_39)) from the hc
// stream at the three target layers' attention inputs. Replicated at TP4
// (the hc stream is), so it is a plain resident op like final_norm: no split
// view, no collective, no workspace (main_hidden_v41.h).
constexpr char tp4_main_hidden_id[] = "deepseek_v41.main_hidden.tp4_local.v1";
constexpr char quantization_id[] = "fp4-e2m1-ue8m0-group32-v1";
constexpr std::size_t hidden = 5120;
constexpr std::size_t intermediate = 2304;
constexpr std::size_t experts = 384;
constexpr std::size_t top_k = 6;
constexpr std::size_t block_bytes = 18'800'640;
constexpr std::size_t shared_workspace = 32'000;
constexpr std::size_t small_attention_workspace = 5U * 1024U * 1024U;
// Rank-local attention (Plan v2b): the C1 buffers plus V4's decode-layer
// helper workspace (decode_layer_v41.h, sized for 2^20 positions).
constexpr std::size_t local_attention_workspace = 8U * 1024U * 1024U;
constexpr std::size_t attention_trace_topk = 640;
constexpr std::size_t engram_workspace = 128U * 1024U;
constexpr std::size_t small_engram_hash_workspace = 1024;
constexpr std::size_t small_ffn_prepare_workspace = 5U * 1024U * 1024U;
// One rank-1 FP32 accumulator preserves the official TP2 reduction order.
constexpr std::size_t expert_workspace = 52'480;
constexpr std::size_t small_blas_workspace = 4U * 1024U * 1024U;
// The mHC twin's scratch: 24 x 18 FP32 partials, then the counter at 2,048 - 256.
constexpr std::size_t mhc_partial_bytes = 24U * 18U * 4U;
constexpr std::size_t mhc_counter_offset = 1792U;
constexpr std::size_t mhc_scratch_bytes = 2048U;
static_assert(mhc_partial_bytes <= mhc_counter_offset);
constexpr std::size_t c16_blas_workspace = 32U * 1024U * 1024U;
// The world-4 head: torch's cuBLAS workspace (32 MiB: on GB10 cuBLAS then
// selects the gemv variant torch's F.linear runs, gemv algo 13 option 75; a
// 4 MiB workspace selects option 11, whose bits differ) plus one token's FP32
// input row. Must equal the Plan's TP4_LM_HEAD_WORKSPACE_BYTES.
constexpr std::size_t tp4_lm_head_blas_workspace = 32U * 1024U * 1024U;
// The cuBLAS workspace plus the rows' FP32 inputs: capacity 1 (the target's
// decode) and 5 (the DSpark drafter's block, M3c-M11; since M12 the drafter runs
// deepseek_v41.dspark_lm_head.tp4_local_bf16.v1, no workspace, and this capacity-5
// path is kept for the pre-M12 package). Must equal the Plans' lm_head workspace bytes. The
// batched call's [world, rows, part] FP32 gather staging reuses the cuBLAS
// region after the GEMM has run (stream order), so it adds no bytes.
constexpr std::size_t tp4_lm_head_workspace_for(const std::int64_t rows) noexcept {
  return tp4_lm_head_blas_workspace + static_cast<std::size_t>(rows) * 5120U * 4U;
}
static_assert(4U * 5U * 32'320U * 4U <= tp4_lm_head_blas_workspace,
              "the drafter head's gather staging must fit the cuBLAS region");
constexpr std::size_t engram_rows = 24;
constexpr std::size_t max_tokens = 16;
constexpr std::size_t prefill16_topk_bytes =
    max_tokens * prefill16_max_topk * sizeof(std::int32_t);
constexpr std::size_t prefill16_kv_bytes =
    prefill16_max_kv_rows * 512U * sizeof(std::uint16_t);
static_assert(prefill16_topk_bytes % 256U == 0);
static_assert(prefill16_topk_bytes + prefill16_kv_bytes <=
              max_tokens * 4U * hidden * sizeof(float));
constexpr std::size_t engram_weight_row_bytes = 256;
constexpr std::size_t engram_scale_row_bytes = 8;
constexpr std::size_t engram_weight_bytes = engram_rows * engram_weight_row_bytes;
constexpr std::size_t engram_scale_bytes = engram_rows * engram_scale_row_bytes;
constexpr std::size_t engram_hash_bytes = engram_rows * sizeof(std::int64_t);
constexpr std::size_t engram_host_bytes =
    max_tokens * (engram_weight_bytes + engram_scale_bytes +
                  engram_hash_bytes + sizeof(std::int64_t));
constexpr std::array<std::uint64_t, 2> engram_table_rows{384'006'168, 384'016'682};

bool same(const char* left, const char* right) noexcept;

// Capacities: 1 (decode), 2 (joint rows), 16 (C16 prefill) for the target's
// Plans; 5 = the DSpark drafter's block rows (its reused glue nodes: mHC,
// norms, ffn_finish, the TP4 head; docs/plans/deepseek-v41-dspark-drafter.md
// REUSED_KERNEL_NEEDS). No target Plan carries capacity 5. A drafter launch
// carries E, the window rows (1..128), in ResidentLaunchV1::tokens; the glue
// nodes run their 5 buffer rows regardless (rows_from_capacity below).
constexpr std::int64_t dspark_block_rows = 5;
constexpr std::size_t dspark_window_rows = 128;
constexpr bool dspark_glue_node(const ResidentNodeDescriptorV1& node) noexcept {
  return node.inputs != nullptr && node.input_count != 0 &&
         node.inputs[0].shape[0] == dspark_block_rows;
}
constexpr bool supported_capacity(const std::int64_t tokens) noexcept {
  return tokens == 1 || tokens == 2 || tokens == dspark_block_rows || tokens == 16;
}
constexpr std::size_t blas_workspace_for(const std::int64_t tokens) noexcept {
  return tokens == 16 ? c16_blas_workspace
                      : tokens == 1 || tokens == 2 || tokens == dspark_block_rows
                            ? small_blas_workspace : 0;
}
constexpr std::size_t engram_hash_workspace_for(
    const std::int64_t tokens) noexcept {
  return tokens == 16 ? 6'400U
                      : tokens == 1 || tokens == 2
                            ? small_engram_hash_workspace
                            : 0;
}
constexpr std::size_t ffn_prepare_workspace_for(
    const std::int64_t tokens) noexcept {
  return tokens == 16 ? 34'866'688U
                      : tokens == 1 || tokens == 2 || tokens == dspark_block_rows
                            ? small_ffn_prepare_workspace
                            : 0;
}
std::size_t attention_workspace_for(
    const std::int64_t tokens, const char* kernel) noexcept {
  if (tokens == 1 || tokens == 2) return small_attention_workspace;
  if (tokens != 16) return 0;
  if (same(kernel, attention_id)) return 38'206'720U;
  if (same(kernel, generic_full_attention_id)) return 38'625'792U;
  if (same(kernel, generic_reindex_attention_id)) return 38'916'608U;
  if (same(kernel, generic_reuse_attention_id)) return 38'240'512U;
  return 0;
}
constexpr std::size_t router_workspace_for(const std::int64_t tokens) noexcept {
  return blas_workspace_for(tokens) + static_cast<std::size_t>(tokens) * 4'608U;
}
constexpr std::size_t lm_head_workspace_for(
    const std::int64_t tokens) noexcept {
  return tokens == 16 ? 33'882'112U
                      : tokens == 1 || tokens == 2
                            ? small_blas_workspace
                            : 0;
}

constexpr std::array<std::size_t, 6> block_offsets{
    0, 5'898'240, 6'266'880, 12'165'120, 12'533'760, 18'432'000};
constexpr std::array<std::size_t, 6> block_lengths{
    5'898'240, 368'640, 5'898'240, 368'640, 5'898'240, 368'640};

bool same(const char* left, const char* right) noexcept {
  return left != nullptr && right != nullptr && std::strcmp(left, right) == 0;
}

int attention_layer(const ResidentNodeDescriptorV1& node) noexcept {
  if (node.operation_id == nullptr) return -1;
  const std::string_view value(node.operation_id);
  constexpr std::string_view prefix = "layer.";
  constexpr std::string_view suffix = ".attention";
  if (!value.starts_with(prefix) || !value.ends_with(suffix)) return -1;
  const auto digits = value.substr(prefix.size(),
                                   value.size() - prefix.size() - suffix.size());
  int result{-1};
  const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), result);
  return parsed.ec == std::errc{} && parsed.ptr == digits.data() + digits.size() &&
                 result >= 0 && result < 40
             ? result
             : -1;
}

int ffn_layer(const ResidentNodeDescriptorV1& node,
              const std::string_view suffix) noexcept {
  if (node.operation_id == nullptr) return -1;
  const std::string_view value(node.operation_id);
  constexpr std::string_view prefix = "layer.";
  if (!value.starts_with(prefix) || !value.ends_with(suffix)) return -1;
  const auto digits = value.substr(prefix.size(),
                                   value.size() - prefix.size() - suffix.size());
  int result{-1};
  const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), result);
  // Layers 0..39 are the target's; 40..42 the DSpark drafter's blocks (their
  // mHC/norm/ffn_finish glue nodes reuse these kernels). Every per-layer trace
  // or lookahead table below is additionally bounded by its own row count.
  constexpr int layers_with_dspark = 40 + 3;
  return parsed.ec == std::errc{} && parsed.ptr == digits.data() + digits.size() &&
                 result >= 0 && result < layers_with_dspark
             ? result
             : -1;
}

bool generic_attention(const char* kernel) noexcept {
  return same(kernel, generic_full_attention_id) ||
         same(kernel, generic_reuse_attention_id) ||
         same(kernel, generic_reindex_attention_id);
}
// Rank-local kernels: which operation and for which tensor-parallel world.
enum class LocalKind : unsigned { none, embedding, engram, lm_head, window, full, reuse, reindex };
struct LocalKernel final {
  LocalKind kind{LocalKind::none};
  std::uint32_t world{};
};
LocalKernel local_kernel(const char* kernel) noexcept {
  struct Entry {
    const char* id;
    LocalKernel value;
  };
  static constexpr Entry entries[]{
      {tp2_embedding_id, {LocalKind::embedding, 2}},
      {tp2_engram_id, {LocalKind::engram, 2}},
      {tp2_lm_head_id, {LocalKind::lm_head, 2}},
      {tp2_window_attention_id, {LocalKind::window, 2}},
      {tp2_full_attention_id, {LocalKind::full, 2}},
      {tp2_reuse_attention_id, {LocalKind::reuse, 2}},
      {tp2_reindex_attention_id, {LocalKind::reindex, 2}},
      {tp4_embedding_id, {LocalKind::embedding, 4}},
      {tp4_engram_id, {LocalKind::engram, 4}},
      {tp4_lm_head_id, {LocalKind::lm_head, 4}},
      {tp4_window_attention_id, {LocalKind::window, 4}},
      {tp4_full_attention_id, {LocalKind::full, 4}},
      {tp4_reuse_attention_id, {LocalKind::reuse, 4}},
      {tp4_reindex_attention_id, {LocalKind::reindex, 4}}};
  for (const auto& entry : entries)
    if (same(kernel, entry.id)) return entry.value;
  return {};
}
LocalKind local_kind(const char* kernel) noexcept { return local_kernel(kernel).kind; }
bool local_attention(const char* kernel) noexcept {
  const auto kind = local_kind(kernel);
  return kind == LocalKind::window || kind == LocalKind::full || kind == LocalKind::reuse ||
         kind == LocalKind::reindex;
}
bool tp_local(const char* kernel) noexcept { return local_kind(kernel) != LocalKind::none; }
bool ends_with(const char* text, std::string_view suffix) noexcept {
  return text != nullptr && std::string_view(text).ends_with(suffix);
}
bool reject(const char** reason, const char* value) noexcept {
  if (reason != nullptr) *reason = value;
  return false;
}
bool tail(const std::int64_t* shape, const std::int64_t* strides,
          std::size_t rank) noexcept {
  for (std::size_t index = rank; index < 4; ++index) {
    if (shape[index] != 0 || strides[index] != 0) return false;
  }
  return true;
}
template <class T>
bool matrix(const T& view, ScalarType dtype, std::size_t bytes,
            std::int64_t rows, std::int64_t columns) noexcept {
  return view.dtype == dtype && view.bytes == bytes && view.rank == 2 &&
         view.shape[0] == rows && view.shape[1] == columns &&
         view.element_strides[0] == columns && view.element_strides[1] == 1 &&
         tail(view.shape, view.element_strides, 2);
}
template <class T>
bool vector(const T& view, ScalarType dtype, std::size_t bytes,
            std::int64_t count) noexcept {
  return view.dtype == dtype && view.bytes == bytes && view.rank == 1 &&
         view.shape[0] == count && view.element_strides[0] == 1 &&
         tail(view.shape, view.element_strides, 1);
}
template <class T>
bool tensor3(const T& view, ScalarType dtype, std::size_t bytes,
             std::int64_t first, std::int64_t second,
             std::int64_t third) noexcept {
  return view.dtype == dtype && view.bytes == bytes && view.rank == 3 &&
         view.shape[0] == first && view.shape[1] == second &&
         view.shape[2] == third &&
         view.element_strides[0] == second * third &&
         view.element_strides[1] == third && view.element_strides[2] == 1 &&
         tail(view.shape, view.element_strides, 3);
}
bool aligned_operand(const ResidentOperandDescriptorV1& view) noexcept {
  return view.view_id != nullptr && *view.view_id != '\0' &&
         view.offset % 4096 == 0 &&
         view.offset <= std::numeric_limits<std::size_t>::max() - view.bytes;
}

int engram_table_index(const ResidentNodeDescriptorV1& node) noexcept {
  if (same(node.operation_id, "layer.1.engram")) return 0;
  if (same(node.operation_id, "layer.14.engram")) return 1;
  return -1;
}

enum class ResidentOperation : unsigned {
  embedding,
  engram,
  streamed_engram,
  engram_hash,
  attention,
  ffn_prepare,
  router,
  shared,
  combine,
  ffn_finish,
  final_norm,
  lm_head,
  greedy,
  main_hidden,
  unsupported
};
ResidentOperation operation(const ResidentNodeDescriptorV1& node) noexcept {
  const auto local = local_kind(node.kernel_id);
  if (same(node.kernel_id, embedding_id) || local == LocalKind::embedding)
    return ResidentOperation::embedding;
  if (same(node.kernel_id, engram_id)) return ResidentOperation::engram;
  if (same(node.kernel_id, streamed_engram_id) || local == LocalKind::engram)
    return ResidentOperation::streamed_engram;
  if (same(node.kernel_id, engram_hash_id)) return ResidentOperation::engram_hash;
  if (same(node.kernel_id, attention_id) ||
      same(node.kernel_id, full_attention_id) ||
      same(node.kernel_id, reuse_attention_id) ||
      same(node.kernel_id, reindex_attention_id) ||
      generic_attention(node.kernel_id) || local_attention(node.kernel_id))
    return ResidentOperation::attention;
  if (same(node.kernel_id, ffn_prepare_id)) return ResidentOperation::ffn_prepare;
  if (same(node.kernel_id, router_id)) return ResidentOperation::router;
  if (same(node.kernel_id, shared_id)) return ResidentOperation::shared;
  if (same(node.kernel_id, combine_id)) return ResidentOperation::combine;
  if (same(node.kernel_id, ffn_finish_id)) return ResidentOperation::ffn_finish;
  if (same(node.kernel_id, final_norm_id)) return ResidentOperation::final_norm;
  if (same(node.kernel_id, lm_head_id) || local == LocalKind::lm_head)
    return ResidentOperation::lm_head;
  if (same(node.kernel_id, greedy_id)) return ResidentOperation::greedy;
  if (same(node.kernel_id, tp4_main_hidden_id)) return ResidentOperation::main_hidden;
  return ResidentOperation::unsupported;
}

// Resident operand positions of ONE TP rank's attention halves in the
// rank-local Plan (the central Plan's rank0/rank1 pairs replaced in place by
// this rank's view; the index sources' Indexer wq_b / scale / weights_proj are
// whole, S5): the replicated operands 0-6, then this order.
struct AttentionOperands final {
  std::size_t wq_b{}, wq_b_scale{}, wkv{}, wkv_scale{}, kv_norm{}, sink{}, wo_a{}, wo_a_scale{},
      wo_b{}, wo_b_scale{};
  std::size_t compressor_norm{}, compressor_wkv{}, compressor_wgate{};
  std::size_t index_wq_b{}, index_wq_b_scale{}, weights_proj{};
  std::size_t indexer_wk{}, indexer_k_norm{}, rope{};
};

AttentionOperands attention_operands(bool full, bool ratio1_full, bool reindex) noexcept {
  AttentionOperands x{};
  std::size_t next = 7;
  x.wq_b = next++;
  x.wq_b_scale = next++;
  x.wkv = next++;
  x.wkv_scale = next++;
  x.kv_norm = next++;
  x.sink = next++;
  x.wo_a = next++;
  x.wo_a_scale = next++;
  x.wo_b = next++;
  x.wo_b_scale = next++;
  if (full) {
    x.compressor_norm = next++;
    x.compressor_wkv = next++;
    if (!ratio1_full) x.compressor_wgate = next++;
  }
  if (full || reindex) {
    x.index_wq_b = next++;
    x.index_wq_b_scale = next++;
    x.weights_proj = next++;
  }
  if (full) {
    x.indexer_wk = next++;
    x.indexer_k_norm = next++;
  }
  x.rope = next;
  return x;
}

// One TP rank's shard geometry of the attention side (official world_size =
// world): 64 / world heads of 512 (wq_b rows, attn_sink), 8 / world o-groups of
// 1,024 (wo_a rows, wo_b's K slice), 32 / world index heads (the decode's share
// of the whole Indexer projections), 129,280 / world vocabulary rows.
struct TpShard final {
  std::uint32_t world{};
  std::int64_t heads{}, groups{}, index_heads{};
  [[nodiscard]] std::int64_t q_rows() const noexcept { return heads * 512; }
  [[nodiscard]] std::int64_t o_rows() const noexcept { return groups * 1024; }
};
constexpr TpShard tp_shard(std::uint32_t world) noexcept {
  return {world, 64 / world, 8 / world, 32 / world};
}

// One rank's operands of a rank-local attention node (rope table rows
// `rope_positions`); operands 0-6 are checked with the central ones.
bool local_attention_operands(const ResidentOperandDescriptorV1* value, bool full,
                              bool ratio1_full, bool reuse, bool reindex,
                              std::int64_t rope_positions, const TpShard& shard) noexcept {
  const auto at = attention_operands(full, ratio1_full, reindex);
  const auto rope = [&](std::size_t index) {
    return tensor3(value[index], ScalarType::fp32,
                   static_cast<std::size_t>(rope_positions) * 32 * 2 * 4,
                   rope_positions, 32, 2);
  };
  const std::int64_t q_rows = shard.q_rows(), o_rows = shard.o_rows();
  const auto sz = [](std::int64_t value) { return static_cast<std::size_t>(value); };
  bool ok = matrix(value[at.wq_b], ScalarType::fp8_e4m3, sz(q_rows * 1280), q_rows, 1280) &&
            matrix(value[at.wq_b_scale], ScalarType::uint8, sz(q_rows / 32 * 40), q_rows / 32,
                   40) &&
            matrix(value[at.wkv], ScalarType::fp8_e4m3, 512 * hidden, 512, hidden) &&
            matrix(value[at.wkv_scale], ScalarType::uint8, 16 * 160, 16, 160) &&
            vector(value[at.kv_norm], ScalarType::bf16, 512 * 2, 512) &&
            vector(value[at.sink], ScalarType::fp32, sz(shard.heads * 4), shard.heads) &&
            matrix(value[at.wo_a], ScalarType::fp8_e4m3, sz(o_rows * 4096), o_rows, 4096) &&
            matrix(value[at.wo_a_scale], ScalarType::uint8, sz(o_rows / 32 * 128), o_rows / 32,
                   128) &&
            matrix(value[at.wo_b], ScalarType::fp8_e4m3, sz(hidden * o_rows),
                   static_cast<std::int64_t>(hidden), o_rows) &&
            matrix(value[at.wo_b_scale], ScalarType::uint8, sz(160 * o_rows / 32), 160,
                   o_rows / 32);
  if (full) {
    ok = ok && vector(value[at.compressor_norm], ScalarType::bf16, 512 * 2, 512) &&
         (ratio1_full
              ? matrix(value[at.compressor_wkv], ScalarType::bf16, 512 * hidden * 2, 512,
                       hidden)
              : matrix(value[at.compressor_wkv], ScalarType::fp32, 512 * hidden * 4, 512,
                       hidden) &&
                    matrix(value[at.compressor_wgate], ScalarType::fp32,
                           512 * hidden * 4, 512, hidden)) &&
         matrix(value[at.indexer_wk], ScalarType::bf16, 128 * 512 * 2, 128, 512) &&
         vector(value[at.indexer_k_norm], ScalarType::bf16, 128 * 2, 128);
  }
  if (full || reindex) {  // S5: every rank's index heads (the decode reads its share)
    ok = ok && matrix(value[at.index_wq_b], ScalarType::fp8_e4m3, 4096 * 1280, 4096, 1280) &&
         matrix(value[at.index_wq_b_scale], ScalarType::uint8, 128 * 40, 128, 40) &&
         matrix(value[at.weights_proj], ScalarType::bf16, 32 * hidden * 2, 32, hidden);
  }
  if (full || reindex || reuse) ok = ok && rope(at.rope);
  return ok;
}

// The rank r of a view ID ending in ".rank<r>" (r one decimal digit), or -1.
int view_rank(const char* view) noexcept {
  if (view == nullptr) return -1;
  const std::string_view value(view);
  constexpr std::string_view marker = ".rank";
  if (value.size() < marker.size() + 1) return -1;
  const char digit = value.back();
  if (digit < '0' || digit > '9' ||
      value.substr(value.size() - marker.size() - 1, marker.size()) != marker)
    return -1;
  return digit - '0';
}

// Split views of a rank-local node end in ".rank<r>"; replicated ones carry
// no rank suffix. `expected`: the node kind's number of split views; every
// one must be this rank's.
bool rank_views(const ResidentNodeDescriptorV1& node, std::uint32_t rank,
                std::size_t expected) noexcept {
  std::size_t split = 0;
  for (std::size_t index = 0; index < node.resident_operand_count; ++index) {
    const int view = view_rank(node.resident_operands[index].view_id);
    if (view < 0) continue;
    if (static_cast<std::uint32_t>(view) != rank) return false;
    ++split;
  }
  return split == expected;
}

// DSpark drafter nodes (module M3b): ids, workspace and validate_dspark.
#include "plugin_dspark_nodes_v41.inc"

bool validate_resident(const ResidentNodeDescriptorV1* node,
                       const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  // The drafter's own contracts (row counts from the buffer shapes, not the
  // token capacity below).
  if (node != nullptr && dspark_kind(node->kernel_id) != DsparkKind::none)
    return validate_dspark(node, reason);
  if (node == nullptr || node->operation_id == nullptr ||
      *node->operation_id == '\0' || !same(node->target_sm, "sm_121") ||
      node->workspace_alignment != 256 ||
      operation(*node) == ResidentOperation::unsupported ||
      node->inputs == nullptr || node->input_count == 0 ||
      (node->outputs == nullptr && node->output_count != 0)) {
    return reject(reason, "DeepSeek layer0 resident identity differs");
  }
  const auto op = operation(*node);
  const std::int64_t capacity = node->inputs[0].shape[0];
  if (!supported_capacity(capacity)) {
    return reject(reason, "DeepSeek resident token capacity differs");
  }
  const LocalKernel local_id = local_kernel(node->kernel_id);
  const bool local = local_id.kind != LocalKind::none;
  const TpShard shard = tp_shard(local ? local_id.world : 2);
  // Rank-local kernels run one row, except the TP4 head over the drafter's
  // block rows (one batched FP32 GEMM; drafts are not bit-gated).
  const bool dspark_head = local_id.kind == LocalKind::lm_head && local_id.world == 4 &&
                           capacity == dspark_block_rows;
  if (local && capacity != 1 && !dspark_head) {
    return reject(reason, "DeepSeek rank-local TP kernels admit only C1");
  }
  // ParallelEmbedding / ParallelHead: a rank-local Plan holds one vocab part.
  const std::int64_t vocab_rows =
      local ? static_cast<std::int64_t>(tp_vocab_part(local_id.world)) : 129280;
  if (op == ResidentOperation::embedding) {
    if (node->workspace_bytes != 0 || node->input_count != 1 ||
        node->output_count != 2 || node->mutable_state_count != 0 ||
        node->resident_operand_count != 1 || node->resident_operands == nullptr ||
        !vector(node->inputs[0], ScalarType::int64, capacity * 8, capacity) ||
        !tensor3(node->outputs[0], ScalarType::bf16,
                 capacity * 4 * hidden * 2, capacity, 4, hidden) ||
        !matrix(node->outputs[1], ScalarType::fp32,
                capacity * 4 * 4, capacity, 4) ||
        !matrix(node->resident_operands[0], ScalarType::bf16,
                static_cast<std::size_t>(vocab_rows) * hidden * 2, vocab_rows,
                hidden)) {
      return reject(reason, "DeepSeek embedding contract differs");
    }
  } else if (op == ResidentOperation::engram_hash) {
    const auto& cache = node->mutable_state_count == 1 &&
                                node->mutable_state != nullptr
                            ? node->mutable_state[0]
                            : RuntimeTensorDescriptorV1{};
    if (!same(node->operation_id, "engram.hash") ||
        node->workspace_bytes != engram_hash_workspace_for(capacity) ||
        node->input_count != 1 ||
        (node->output_count != 1 && node->output_count != 2) ||
        node->mutable_state_count != 1 || node->resident_operand_count != 4 ||
        node->mutable_state == nullptr || node->resident_operands == nullptr ||
        !vector(node->inputs[0], ScalarType::int64, capacity * 8, capacity) ||
        !matrix(node->outputs[0], ScalarType::int64,
                capacity * 24 * 8, capacity, 24) ||
        (node->output_count == 2 &&
         !matrix(node->outputs[1], ScalarType::int64,
                 capacity * 24 * 8, capacity, 24)) ||
        cache.dtype != ScalarType::int64 || cache.rank != 1 || cache.bytes < 8 ||
        cache.shape[0] <= 0 ||
        static_cast<std::uint64_t>(cache.shape[0]) >
            std::numeric_limits<std::size_t>::max() / 8 ||
        cache.bytes != static_cast<std::size_t>(cache.shape[0]) * 8 ||
        cache.element_strides[0] != 1 ||
        !tail(cache.shape, cache.element_strides, 1) ||
        !vector(node->resident_operands[0], ScalarType::int32,
                129280 * 4, 129280) ||
        !tensor3(node->resident_operands[1], ScalarType::int64,
                 2 * 3 * 8 * 8, 2, 3, 8) ||
        !matrix(node->resident_operands[2], ScalarType::int64,
                2 * 24 * 8, 2, 24) ||
        !matrix(node->resident_operands[3], ScalarType::int64,
                2 * 4 * 8, 2, 4)) {
      return reject(reason, "DeepSeek Engram hash contract differs");
    }
  } else if (op == ResidentOperation::streamed_engram) {
    if (engram_table_index(*node) < 0 ||
        node->workspace_bytes != static_cast<std::size_t>(capacity) * engram_workspace ||
        node->input_count != 2 ||
        node->output_count != 1 || node->mutable_state_count != 0 ||
        node->resident_operand_count != 4 || node->resident_operands == nullptr ||
        !tensor3(node->inputs[0], ScalarType::bf16,
                 capacity * 4 * hidden * 2, capacity, 4, hidden) ||
        !matrix(node->inputs[1], ScalarType::int64,
                capacity * 24 * 8, capacity, 24) ||
        !tensor3(node->outputs[0], ScalarType::bf16,
                 capacity * 4 * hidden * 2, capacity, 4, hidden) ||
        !matrix(node->resident_operands[0], ScalarType::fp8_e4m3,
                25600 * 6144, 25600, 6144) ||
        !matrix(node->resident_operands[1], ScalarType::uint8, 800 * 192,
                800, 192) ||
        !matrix(node->resident_operands[2], ScalarType::bf16, 4 * hidden * 2,
                4, hidden) ||
        !matrix(node->resident_operands[3], ScalarType::bf16, 4 * hidden * 2,
                4, hidden)) {
      return reject(reason, "DeepSeek streamed Engram contract differs");
    }
  } else if (op == ResidentOperation::engram) {
    if (node->workspace_bytes != static_cast<std::size_t>(capacity) * engram_workspace ||
        node->input_count != 1 ||
        node->output_count != 1 || node->mutable_state_count != 0 ||
        node->resident_operand_count != 6 || node->resident_operands == nullptr ||
        !tensor3(node->inputs[0], ScalarType::bf16,
                 capacity * 4 * hidden * 2, capacity, 4, hidden) ||
        !tensor3(node->outputs[0], ScalarType::bf16,
                 capacity * 4 * hidden * 2, capacity, 4, hidden) ||
        !matrix(node->resident_operands[0], ScalarType::uint8, 24 * 256,
                24, 256) ||
        !matrix(node->resident_operands[1], ScalarType::uint8, 24 * 8,
                24, 8) ||
        !matrix(node->resident_operands[2], ScalarType::fp8_e4m3,
                25600 * 6144, 25600, 6144) ||
        !matrix(node->resident_operands[3], ScalarType::uint8, 800 * 192,
                800, 192) ||
        !matrix(node->resident_operands[4], ScalarType::bf16, 4 * hidden * 2,
                4, hidden) ||
        !matrix(node->resident_operands[5], ScalarType::bf16, 4 * hidden * 2,
                4, hidden)) {
      return reject(reason, "DeepSeek bounded Engram contract differs");
    }
  } else if (op == ResidentOperation::attention) {
    // A rank-local kernel is its generic (window) kernel on one rank's halves.
    const bool generic_full = same(node->kernel_id, generic_full_attention_id) ||
                              local_id.kind == LocalKind::full;
    const bool generic_reuse = same(node->kernel_id, generic_reuse_attention_id) ||
                               local_id.kind == LocalKind::reuse;
    const bool generic_reindex = same(node->kernel_id, generic_reindex_attention_id) ||
                                 local_id.kind == LocalKind::reindex;
    const bool generic = generic_full || generic_reuse || generic_reindex;
    const bool full = generic_full || same(node->kernel_id, full_attention_id);
    const bool reuse = generic_reuse || same(node->kernel_id, reuse_attention_id);
    const bool reindex = generic_reindex || same(node->kernel_id, reindex_attention_id);
    if (capacity != 1 && !generic && !same(node->kernel_id, attention_id)) {
      return reject(reason, "DeepSeek legacy attention proof admits only C1");
    }
    const int layer = attention_layer(*node);
    const bool ratio1 = generic && layer >= 20;
    const bool ratio1_full = generic_full && ratio1;
    const bool expected_generic_layer =
        !generic ||
        (generic_full && (layer == 2 || layer == 8 || layer == 14 || layer == 20)) ||
        (generic_reindex &&
         (layer == 24 || layer == 28 || layer == 32 || layer == 36)) ||
        (generic_reuse && layer >= 3 && layer < 40 && layer != 8 &&
         layer != 14 && layer != 20 && layer != 24 && layer != 28 &&
         layer != 32 && layer != 36);
    const std::size_t state_count =
        full ? (ratio1_full ? 5U : 6U) : reuse ? 3U : reindex ? 5U : 1U;
    const std::size_t operand_count =
        local ? (full ? (ratio1_full ? 25U : 26U) : reuse ? 18U : reindex ? 21U : 17U)
              : full ? (ratio1_full ? 33U : 34U) : reuse ? 23U : reindex ? 29U : 22U;
    if (node->workspace_bytes != (local ? local_attention_workspace
                                        : attention_workspace_for(capacity, node->kernel_id)) ||
        node->input_count != 2 ||
        node->output_count != 2 || !expected_generic_layer || layer < 0 ||
        node->mutable_state_count != state_count || node->mutable_state == nullptr ||
        node->resident_operand_count != operand_count ||
        node->resident_operands == nullptr ||
        !tensor3(node->inputs[0], ScalarType::bf16,
                 capacity * 4 * hidden * 2, capacity, 4, hidden) ||
        !matrix(node->inputs[1], ScalarType::fp32,
                capacity * 4 * 4, capacity, 4) ||
        !tensor3(node->outputs[0], ScalarType::bf16,
                 capacity * 4 * hidden * 2, capacity, 4, hidden) ||
        !matrix(node->outputs[1], ScalarType::fp32,
                capacity * 4 * 4, capacity, 4) ||
        !matrix(node->mutable_state[0], ScalarType::bf16, 128 * 512 * 2,
                128, 512)) {
      return reject(reason, "DeepSeek layer0 attention ports differ");
    }
    std::int64_t state_rows = 0;
    std::int64_t rope_positions = 0;
    if (full || reuse || reindex) {
      state_rows = node->mutable_state[1].shape[0];
      if (generic) {
        if (state_rows < (ratio1 ? 128 : 64) ||
            state_rows > (ratio1 ? 1'048'576 : 524'288)) {
          return reject(reason, "DeepSeek sparse attention capacity differs");
        }
        rope_positions = state_rows * (ratio1 ? 1 : 2);
      } else {
        state_rows = reindex ? 513 : 64;
        rope_positions = reindex ? 513 : 2;
      }
      if (!matrix(node->mutable_state[1], ScalarType::bf16,
                  static_cast<std::size_t>(state_rows) * 512 * 2,
                  state_rows, 512)) {
        return reject(reason, "DeepSeek sparse KV state differs");
      }
    }
    const auto topk_state = [&](std::size_t index) {
      const std::size_t width = generic || reindex ? 512U : 1U;
      return matrix(node->mutable_state[index], ScalarType::int32,
                    static_cast<std::size_t>(capacity) * width * 4,
                    capacity, static_cast<std::int64_t>(width));
    };
    // Layer 20's candidates: rank-local, int32 [1, 2049] (2,048 block ids and
    // their count, decode_layer_v41.h); central, a uint8 position mask.
    const auto candidate_state = [&](std::size_t index) {
      return local ? matrix(node->mutable_state[index], ScalarType::int32,
                            MIRAGE_V41_CANDIDATE_STATE_BYTES, 1,
                            MIRAGE_V41_CANDIDATE_STATE_BYTES / 4)
                   : matrix(node->mutable_state[index], ScalarType::uint8,
                            static_cast<std::size_t>(capacity) * state_rows, capacity,
                            state_rows);
    };
    if ((full && ratio1_full &&
         (!matrix(node->mutable_state[2], ScalarType::bf16,
                  static_cast<std::size_t>(state_rows) * 128 * 2,
                  state_rows, 128) || !topk_state(3) || !candidate_state(4))) ||
        (full && !ratio1_full &&
         (!matrix(node->mutable_state[2], ScalarType::bf16,
                  static_cast<std::size_t>(state_rows) * 128 * 2,
                  state_rows, 128) ||
          !matrix(node->mutable_state[3], ScalarType::fp32, 2 * 512 * 4, 2, 512) ||
          !matrix(node->mutable_state[4], ScalarType::fp32, 2 * 512 * 4, 2, 512) ||
          !topk_state(5))) ||
        (reuse && !topk_state(2)) ||
        (reindex &&
         (!topk_state(2) ||
          !matrix(node->mutable_state[3], ScalarType::bf16,
                  static_cast<std::size_t>(state_rows) * 128 * 2,
                  state_rows, 128) || !candidate_state(4)))) {
      return reject(reason, "DeepSeek sparse attention state differs");
    }
    const auto* value = node->resident_operands;
    if (local) {
      if (!matrix(value[0], ScalarType::fp32, 24 * 20480 * 4, 24, 20480) ||
          !vector(value[1], ScalarType::fp32, 3 * 4, 3) ||
          !vector(value[2], ScalarType::fp32, 24 * 4, 24) ||
          !vector(value[3], ScalarType::bf16, hidden * 2, hidden) ||
          !matrix(value[4], ScalarType::fp8_e4m3, 1280 * hidden, 1280, hidden) ||
          !matrix(value[5], ScalarType::uint8, 40 * 160, 40, 160) ||
          !vector(value[6], ScalarType::bf16, 1280 * 2, 1280) ||
          !local_attention_operands(value, full, ratio1_full, reuse, reindex,
                                    rope_positions, shard)) {
        return reject(reason, node->operation_id);
      }
    } else {
    const std::array base_operands{
        matrix(value[0], ScalarType::fp32, 24 * 20480 * 4, 24, 20480),
        vector(value[1], ScalarType::fp32, 3 * 4, 3),
        vector(value[2], ScalarType::fp32, 24 * 4, 24),
        vector(value[3], ScalarType::bf16, hidden * 2, hidden),
        matrix(value[4], ScalarType::fp8_e4m3, 1280 * hidden, 1280, hidden),
        matrix(value[5], ScalarType::uint8, 40 * 160, 40, 160),
        vector(value[6], ScalarType::bf16, 1280 * 2, 1280),
        matrix(value[7], ScalarType::fp8_e4m3, 16384 * 1280, 16384, 1280),
        matrix(value[8], ScalarType::uint8, 512 * 40, 512, 40),
        matrix(value[9], ScalarType::fp8_e4m3, 16384 * 1280, 16384, 1280),
        matrix(value[10], ScalarType::uint8, 512 * 40, 512, 40),
        matrix(value[11], ScalarType::fp8_e4m3, 512 * hidden, 512, hidden),
        matrix(value[12], ScalarType::uint8, 16 * 160, 16, 160),
        vector(value[13], ScalarType::bf16, 512 * 2, 512),
        vector(value[14], ScalarType::fp32, 32 * 4, 32),
        vector(value[15], ScalarType::fp32, 32 * 4, 32),
        matrix(value[16], ScalarType::bf16, 4096 * 4096 * 2, 4096, 4096),
        matrix(value[17], ScalarType::bf16, 4096 * 4096 * 2, 4096, 4096),
        matrix(value[18], ScalarType::fp8_e4m3, hidden * 4096, hidden, 4096),
        matrix(value[19], ScalarType::uint8, 160 * 128, 160, 128),
        matrix(value[20], ScalarType::fp8_e4m3, hidden * 4096, hidden, 4096),
        matrix(value[21], ScalarType::uint8, 160 * 128, 160, 128)};
    for (std::size_t index = 0; index < base_operands.size(); ++index) {
      if (!base_operands[index]) return reject(reason, value[index].view_id);
    }
    if ((full && !ratio1_full &&
         (!vector(value[22], ScalarType::bf16, 512 * 2, 512) ||
          !matrix(value[23], ScalarType::fp32, 512 * hidden * 4, 512, hidden) ||
          !matrix(value[24], ScalarType::fp32, 512 * hidden * 4, 512, hidden) ||
          !matrix(value[25], ScalarType::fp8_e4m3, 2048 * 1280, 2048, 1280) ||
          !matrix(value[26], ScalarType::uint8, 64 * 40, 64, 40) ||
          !matrix(value[27], ScalarType::fp8_e4m3, 2048 * 1280, 2048, 1280) ||
          !matrix(value[28], ScalarType::uint8, 64 * 40, 64, 40) ||
          !matrix(value[29], ScalarType::bf16, 16 * hidden * 2, 16, hidden) ||
          !matrix(value[30], ScalarType::bf16, 16 * hidden * 2, 16, hidden) ||
          !matrix(value[31], ScalarType::bf16, 128 * 512 * 2, 128, 512) ||
          !vector(value[32], ScalarType::bf16, 128 * 2, 128) ||
          !tensor3(value[33], ScalarType::fp32,
                   static_cast<std::size_t>(rope_positions) * 32 * 2 * 4,
                   rope_positions, 32, 2))) ||
        (ratio1_full &&
         (!vector(value[22], ScalarType::bf16, 512 * 2, 512) ||
          !matrix(value[23], ScalarType::bf16, 512 * hidden * 2, 512, hidden) ||
          !matrix(value[24], ScalarType::fp8_e4m3, 2048 * 1280, 2048, 1280) ||
          !matrix(value[25], ScalarType::uint8, 64 * 40, 64, 40) ||
          !matrix(value[26], ScalarType::fp8_e4m3, 2048 * 1280, 2048, 1280) ||
          !matrix(value[27], ScalarType::uint8, 64 * 40, 64, 40) ||
          !matrix(value[28], ScalarType::bf16, 16 * hidden * 2, 16, hidden) ||
          !matrix(value[29], ScalarType::bf16, 16 * hidden * 2, 16, hidden) ||
          !matrix(value[30], ScalarType::bf16, 128 * 512 * 2, 128, 512) ||
          !vector(value[31], ScalarType::bf16, 128 * 2, 128) ||
          !tensor3(value[32], ScalarType::fp32,
                   static_cast<std::size_t>(rope_positions) * 32 * 2 * 4,
                   rope_positions, 32, 2))) ||
        (reuse &&
         !tensor3(value[22], ScalarType::fp32,
                  static_cast<std::size_t>(rope_positions) * 32 * 2 * 4,
                  rope_positions, 32, 2)) ||
        (reindex &&
         (!matrix(value[22], ScalarType::fp8_e4m3, 2048 * 1280,
                  2048, 1280) ||
          !matrix(value[23], ScalarType::uint8, 64 * 40, 64, 40) ||
          !matrix(value[24], ScalarType::fp8_e4m3, 2048 * 1280,
                  2048, 1280) ||
          !matrix(value[25], ScalarType::uint8, 64 * 40, 64, 40) ||
          !matrix(value[26], ScalarType::bf16, 16 * hidden * 2, 16, hidden) ||
          !matrix(value[27], ScalarType::bf16, 16 * hidden * 2, 16, hidden) ||
          !tensor3(value[28], ScalarType::fp32,
                   static_cast<std::size_t>(rope_positions) * 32 * 2 * 4,
                   rope_positions, 32, 2)))) {
      return reject(reason, node->operation_id);
    }
    }
  } else if (op == ResidentOperation::ffn_prepare) {
    if (node->workspace_bytes != ffn_prepare_workspace_for(capacity) ||
        node->input_count != 2 ||
        node->output_count != 4 || node->mutable_state_count != 0 ||
        node->resident_operand_count != 4 || node->resident_operands == nullptr ||
        !tensor3(node->inputs[0], ScalarType::bf16,
                 capacity * 4 * hidden * 2, capacity, 4, hidden) ||
        !matrix(node->inputs[1], ScalarType::fp32,
                capacity * 4 * 4, capacity, 4) ||
        !matrix(node->outputs[0], ScalarType::bf16,
                capacity * hidden * 2, capacity, hidden) ||
        !matrix(node->outputs[1], ScalarType::fp32,
                capacity * 4 * 4, capacity, 4) ||
        !matrix(node->outputs[2], ScalarType::fp32,
                capacity * 4 * 4, capacity, 4) ||
        !tensor3(node->outputs[3], ScalarType::fp32,
                 capacity * 4 * 4 * 4, capacity, 4, 4) ||
        !matrix(node->resident_operands[0], ScalarType::fp32,
                24 * 20480 * 4, 24, 20480) ||
        !vector(node->resident_operands[1], ScalarType::fp32, 3 * 4, 3) ||
        !vector(node->resident_operands[2], ScalarType::fp32, 24 * 4, 24) ||
        !vector(node->resident_operands[3], ScalarType::bf16, hidden * 2, hidden)) {
      return reject(reason, "DeepSeek layer0 FFN prepare contract differs");
    }
  } else if (op == ResidentOperation::router) {
    if (node->workspace_bytes != router_workspace_for(capacity) ||
        node->input_count != 1 ||
        node->output_count != 2 || node->mutable_state_count != 0 ||
        node->resident_operand_count != 2 ||
        node->resident_operands == nullptr ||
        !matrix(node->inputs[0], ScalarType::bf16,
                capacity * hidden * 2, capacity, hidden) ||
        !matrix(node->outputs[0], ScalarType::int32,
                capacity * top_k * 4, capacity, top_k) ||
        !matrix(node->outputs[1], ScalarType::fp32,
                capacity * top_k * 4, capacity, top_k) ||
        !matrix(node->resident_operands[0], ScalarType::bf16,
                experts * hidden * 2, experts, hidden) ||
        !vector(node->resident_operands[1], ScalarType::fp32, experts * 4,
                experts)) {
      return reject(reason, "DeepSeek layer0 Router contract differs");
    }
  } else if (op == ResidentOperation::shared) {
    if (node->workspace_bytes != static_cast<std::size_t>(capacity) * shared_workspace ||
        node->input_count != 1 ||
        node->output_count != 1 || node->mutable_state_count != 0 ||
        node->resident_operand_count != 6 ||
        node->resident_operands == nullptr ||
        !matrix(node->inputs[0], ScalarType::bf16,
                capacity * hidden * 2, capacity, hidden) ||
        !matrix(node->outputs[0], ScalarType::bf16,
                capacity * hidden * 2, capacity, hidden)) {
      return reject(reason, "DeepSeek layer0 shared ports differ");
    }
    constexpr std::array<std::int64_t, 6> rows{
        intermediate, 72, hidden, 160, intermediate, 72};
    constexpr std::array<std::int64_t, 6> columns{
        hidden, 160, intermediate, 72, hidden, 160};
    constexpr std::array<ScalarType, 6> dtypes{
        ScalarType::fp8_e4m3, ScalarType::uint8, ScalarType::fp8_e4m3,
        ScalarType::uint8, ScalarType::fp8_e4m3, ScalarType::uint8};
    for (std::size_t index = 0; index < 6; ++index) {
      if (!matrix(node->resident_operands[index], dtypes[index],
                  static_cast<std::size_t>(rows[index] * columns[index]),
                  rows[index], columns[index])) {
        return reject(reason, "DeepSeek layer0 shared operand differs");
      }
    }
  } else if (op == ResidentOperation::combine) {
    if (node->workspace_bytes != 0 || node->input_count != 2 ||
        node->output_count != 1 || node->mutable_state_count != 0 ||
        node->resident_operand_count != 0 ||
        !matrix(node->inputs[0], ScalarType::fp32,
                capacity * hidden * 4, capacity, hidden) ||
        !matrix(node->inputs[1], ScalarType::bf16,
                capacity * hidden * 2, capacity, hidden) ||
        !matrix(node->outputs[0], ScalarType::bf16,
                capacity * hidden * 2, capacity, hidden)) {
      return reject(reason, "DeepSeek layer0 combine contract differs");
    }
  } else if (op == ResidentOperation::ffn_finish) {
    if (node->workspace_bytes != 0 || node->input_count != 5 ||
        node->output_count != 1 || node->mutable_state_count != 0 ||
        node->resident_operand_count != 0 ||
        !tensor3(node->inputs[0], ScalarType::bf16,
                 capacity * 4 * hidden * 2, capacity, 4, hidden) ||
        !matrix(node->inputs[1], ScalarType::fp32,
                capacity * hidden * 4, capacity, hidden) ||
        !matrix(node->inputs[2], ScalarType::bf16,
                capacity * hidden * 2, capacity, hidden) ||
        !matrix(node->inputs[3], ScalarType::fp32,
                capacity * 4 * 4, capacity, 4) ||
        !tensor3(node->inputs[4], ScalarType::fp32,
                 capacity * 4 * 4 * 4, capacity, 4, 4) ||
        !tensor3(node->outputs[0], ScalarType::bf16,
                 capacity * 4 * hidden * 2, capacity, 4, hidden)) {
      return reject(reason, "DeepSeek layer0 FFN finish contract differs");
    }
  } else if (op == ResidentOperation::final_norm) {
    if (node->workspace_bytes != 0 || node->input_count != 2 ||
        node->output_count != 1 || node->mutable_state_count != 0 ||
        node->resident_operand_count != 1 || node->resident_operands == nullptr ||
        !tensor3(node->inputs[0], ScalarType::bf16,
                 capacity * 4 * hidden * 2, capacity, 4, hidden) ||
        !matrix(node->inputs[1], ScalarType::fp32,
                capacity * 4 * 4, capacity, 4) ||
        !matrix(node->outputs[0], ScalarType::bf16,
                capacity * hidden * 2, capacity, hidden) ||
        !vector(node->resident_operands[0], ScalarType::bf16,
                hidden * 2, hidden)) {
      return reject(reason, "DeepSeek final norm contract differs");
    }
  } else if (op == ResidentOperation::lm_head) {
    // Central: the ParallelHead's FP32 weights through cuBLAS. Rank-local (S5
    // storage pair): this rank's BF16 checkpoint rows through the gemvx twin,
    // which needs no workspace.
    // World 4: the official ParallelHead's FP32 quarter through the official
    // cuBLAS call (no gemvx twin reproduces cuBLAS's 32,320-row order).
    const bool head_fp32 = !local || local_id.world == 4;
    const auto weight_type = head_fp32 ? ScalarType::fp32 : ScalarType::bf16;
    const std::size_t weight_width = head_fp32 ? 4U : 2U;
    const std::size_t head_workspace =
        !local ? lm_head_workspace_for(capacity)
               : local_id.world == 4 ? tp4_lm_head_workspace_for(capacity) : 0U;
    if (node->workspace_bytes != head_workspace ||
        node->input_count != 1 ||
        node->output_count != 1 || node->mutable_state_count != 0 ||
        node->resident_operand_count != 1 || node->resident_operands == nullptr ||
        !matrix(node->inputs[0], ScalarType::bf16,
                capacity * hidden * 2, capacity, hidden) ||
        !matrix(node->outputs[0], ScalarType::fp32,
                capacity * 129280 * 4, capacity, 129280) ||
        !matrix(node->resident_operands[0], weight_type,
                static_cast<std::size_t>(vocab_rows) * hidden * weight_width, vocab_rows,
                hidden)) {
      return reject(reason, "DeepSeek LM head contract differs");
    }
  } else if (op == ResidentOperation::greedy) {
    if (node->workspace_bytes != 0 || node->input_count != 1 ||
        node->output_count != 1 || node->mutable_state_count != 0 ||
        node->resident_operand_count != 0 ||
        !matrix(node->inputs[0], ScalarType::fp32,
                capacity * 129280 * 4, capacity, 129280) ||
        !vector(node->outputs[0], ScalarType::int64,
                capacity * 8, capacity)) {
      return reject(reason, "DeepSeek greedy contract differs");
    }
  } else if (op == ResidentOperation::main_hidden) {
    // Inputs: the hc stream ([capacity, 4, hidden] BF16) at the attention
    // input of layers 37, 38, 39 in that order; output: [capacity, 3 hidden].
    constexpr std::size_t thirds = MIRAGE_V41_MAIN_HIDDEN_THIRDS;
    if (node->workspace_bytes != 0 || node->input_count != thirds ||
        node->output_count != 1 || node->mutable_state_count != 0 ||
        node->resident_operand_count != 0 ||
        !matrix(node->outputs[0], ScalarType::bf16,
                capacity * thirds * hidden * 2, capacity, thirds * hidden)) {
      return reject(reason, "DeepSeek main_hidden contract differs");
    }
    for (std::size_t index = 0; index < thirds; ++index) {
      if (!tensor3(node->inputs[index], ScalarType::bf16,
                   capacity * 4 * hidden * 2, capacity, 4, hidden)) {
        return reject(reason, "DeepSeek main_hidden contract differs");
      }
    }
  }
  for (std::size_t index = 0; index < node->resident_operand_count; ++index) {
    if (!aligned_operand(node->resident_operands[index])) {
      return reject(reason, "DeepSeek layer0 resident extent differs");
    }
  }
  return true;
}

struct CurrentContext final {
  CUcontext expected{};
  bool pushed{};
  explicit CurrentContext(void* opaque) noexcept
      : expected(static_cast<CUcontext>(opaque)) {
    CUcontext current{};
    pushed = cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != expected;
    if (pushed && cuCtxPushCurrent(expected) != CUDA_SUCCESS) std::terminate();
  }
  ~CurrentContext() noexcept {
    CUcontext popped{};
    if (pushed &&
        (cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != expected)) {
      std::terminate();
    }
  }
};

// Any diagnostic trace requested (per-layer traces are gated by the count).
bool traced(const ActivationInput& activation) noexcept {
  return activation.engram_hash_trace != nullptr ||
         activation.engram_gate_trace[0] != nullptr ||
         activation.engram_gate_trace[1] != nullptr ||
         activation.engram_kv_trace[0] != nullptr ||
         activation.engram_kv_trace[1] != nullptr || activation.layer_trace_count != 0;
}

bool current_sm121(void* expected) noexcept {
  CUcontext current{};
  CUdevice device{};
  int major{}, minor{};
  return cuInit(0) == CUDA_SUCCESS &&
         cuCtxGetCurrent(&current) == CUDA_SUCCESS && current == expected &&
         cuCtxGetDevice(&device) == CUDA_SUCCESS &&
         cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                              device) == CUDA_SUCCESS &&
         cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                              device) == CUDA_SUCCESS &&
         major == 12 && minor == 1;
}

bool load_function(CUmodule& module, CUfunction& function,
                   const unsigned char* image, const char* name,
                   unsigned shared_bytes = 0) noexcept {
  if (cuModuleLoadData(&module, image) != CUDA_SUCCESS || module == nullptr ||
      cuModuleGetFunction(&function, module, name) != CUDA_SUCCESS ||
      function == nullptr || cuFuncLoad(function) != CUDA_SUCCESS) {
    return false;
  }
  return shared_bytes == 0 ||
         cuFuncSetAttribute(function,
                            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            static_cast<int>(shared_bytes)) == CUDA_SUCCESS;
}

bool regular_fd_range(int fd, std::uint64_t offset,
                      std::uint64_t bytes) noexcept {
  struct stat value {};
  if (offset > UINT64_MAX - bytes) return false;
  return fd >= 0 && fstat(fd, &value) == 0 && S_ISREG(value.st_mode) &&
         value.st_size >= 0 &&
         static_cast<std::uint64_t>(value.st_size) >= offset + bytes;
}

bool pread_exact(int fd, void* target, std::size_t bytes,
                 std::uint64_t offset) noexcept {
  auto* output = static_cast<unsigned char*>(target);
  std::size_t done = 0;
  while (done != bytes) {
    const auto result = pread(fd, output + done, bytes - done,
                              static_cast<off_t>(offset + done));
    if (result > 0) {
      done += static_cast<std::size_t>(result);
    } else if (result < 0 && errno == EINTR) {
      continue;
    } else {
      return false;
    }
  }
  return true;
}

// ---- decode lookahead Router (v7g; MIRAGE_V41_LOOKAHEAD=1 at activation) ----
// Speculative only: after a one-token Router launch of layer L, L's Router
// input is copied (10 KB, on the launch stream) and, on a side stream behind an
// event, the Routers of layers L+1 and L+2 rank that copy (cuBLAS GEMV with a
// plugin-owned workspace, then the same top-6 kernel) into pinned mapped host
// ids. The real Router's GEMV, kernel, outputs and workspace are untouched.
constexpr std::size_t lookahead_layers = 40;
constexpr std::size_t lookahead_depths = 2;
constexpr std::size_t lookahead_depth_floats = 3 * experts + 8;  // logits, scores, selection, weights

bool lookahead_requested() noexcept {
  const char* value = std::getenv("MIRAGE_V41_LOOKAHEAD");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

// MIRAGE_V41_LOOKAHEAD_OWNED=1 (TP2 only): each rank scores only its own 192
// Experts (half the GEMV bytes) and ranks them under a bias masked to -inf for
// the other half: exactly this rank's owned top 6, which is all it prefetches.
bool lookahead_owned_requested() noexcept {
  const char* value = std::getenv("MIRAGE_V41_LOOKAHEAD_OWNED");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

// MIRAGE_V41_LOOKAHEAD_DEPTHS=12 (default), 1 or 2: which of L+1 / L+2 to
// score (bit d-1 of the mask); one depth halves the lookahead GEMV bytes.
// Anything else: 0 (create rejects the activation).
std::uint32_t lookahead_depth_mask() noexcept {
  const char* value = std::getenv("MIRAGE_V41_LOOKAHEAD_DEPTHS");
  if (value == nullptr || *value == '\0' || std::strcmp(value, "12") == 0) return 3U;
  if (std::strcmp(value, "1") == 0) return 1U;
  if (std::strcmp(value, "2") == 0) return 2U;
  return 0U;
}

struct Lookahead final {
  struct Stamp {
    std::uint64_t session{};
    std::uint64_t position{};
    std::uint32_t mask{};  // bit d-1: depth d computed
    bool valid{};
  };
  CUstream side{};
  bool owned{};               // owned-half scoring (TP2 rank `rank`)
  std::uint32_t depth_mask{3};  // bit d-1: score depth d
  std::uint32_t rank{};
  std::array<bool, lookahead_layers> present{}, masked_ready{};
  std::array<CUevent, lookahead_layers> router_done{};
  std::array<CUevent, lookahead_layers> done{};
  CUdeviceptr scratch{};  // inputs [40][5120] BF16, [40][2] depth blocks, BLAS workspace, masked biases [40][384]
  void* ids_host{};       // int32 [40][2][6], device-mapped
  CUdeviceptr ids_device{};
  std::array<CUdeviceptr, lookahead_layers> weight{}, bias{};
  std::array<Stamp, lookahead_layers> stamps{};

  static constexpr std::size_t input_bytes = lookahead_layers * hidden * 2;
  static constexpr std::size_t depth_bytes =
      lookahead_layers * lookahead_depths * lookahead_depth_floats * sizeof(float);
  static constexpr std::size_t workspace_bytes = small_blas_workspace;
  [[nodiscard]] CUdeviceptr input(std::size_t layer) const noexcept {
    return scratch + layer * hidden * 2;
  }
  [[nodiscard]] CUdeviceptr depth(std::size_t layer, std::size_t index) const noexcept {
    return scratch + input_bytes +
           (layer * lookahead_depths + index) * lookahead_depth_floats * sizeof(float);
  }
  [[nodiscard]] CUdeviceptr workspace() const noexcept { return scratch + input_bytes + depth_bytes; }
  static constexpr std::size_t masked_bytes = lookahead_layers * experts * sizeof(float);
  [[nodiscard]] CUdeviceptr masked_bias(std::size_t layer) const noexcept {
    return scratch + input_bytes + depth_bytes + workspace_bytes + layer * experts * sizeof(float);
  }
  [[nodiscard]] CUdeviceptr ids(std::size_t layer, std::size_t index) const noexcept {
    return ids_device + (layer * lookahead_depths + index) * 6 * sizeof(std::int32_t);
  }
};

// Created with the context current; false leaves partial resources for release.
bool create_lookahead(Lookahead& value) noexcept {
  if (cuStreamCreate(&value.side, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) return false;
  for (std::size_t layer = 0; layer < lookahead_layers; ++layer) {
    if (cuEventCreate(&value.router_done[layer], CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS ||
        cuEventCreate(&value.done[layer], CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
      return false;
    }
  }
  const auto bytes = Lookahead::input_bytes + Lookahead::depth_bytes + Lookahead::workspace_bytes +
                     Lookahead::masked_bytes;
  constexpr std::size_t id_bytes = lookahead_layers * lookahead_depths * 6 * sizeof(std::int32_t);
  return cuMemAlloc(&value.scratch, bytes) == CUDA_SUCCESS &&
         cuMemsetD8(value.scratch, 0, bytes) == CUDA_SUCCESS &&
         cuMemHostAlloc(&value.ids_host, id_bytes, CU_MEMHOSTALLOC_DEVICEMAP) == CUDA_SUCCESS &&
         cuMemHostGetDevicePointer(&value.ids_device, value.ids_host, 0) == CUDA_SUCCESS;
}

// With the context current. Drains the side stream first.
void release_lookahead(Lookahead& value) noexcept {
  if (value.side != nullptr && cuStreamSynchronize(value.side) != CUDA_SUCCESS) std::terminate();
  for (auto* events : {&value.router_done, &value.done}) {
    for (auto& event : *events) {
      if (event != nullptr && cuEventDestroy(event) != CUDA_SUCCESS) std::terminate();
      event = nullptr;
    }
  }
  if (value.side != nullptr && cuStreamDestroy(value.side) != CUDA_SUCCESS) std::terminate();
  if (value.scratch != 0 && cuMemFree(value.scratch) != CUDA_SUCCESS) std::terminate();
  if (value.ids_host != nullptr && cuMemFreeHost(value.ids_host) != CUDA_SUCCESS) std::terminate();
  value = Lookahead{};
}

struct ResidentInstance;

// activation input (the Plugin's opaque) -> its instance with a lookahead.
struct LookaheadRegistry final {
  std::mutex mutex;
  std::array<std::pair<const void*, ResidentInstance*>, 4> entries{};
};

LookaheadRegistry& lookahead_registry() noexcept {
  static LookaheadRegistry registry;
  return registry;
}

struct ResidentInstance final {
  ActivationInput activation;
  const void* activation_key{};  // the opaque activation input (lookahead registry key)
  std::unique_ptr<Lookahead> lookahead;
  std::size_t token_capacity{};
  std::array<CUmodule, 24> modules{};
  CUfunction embedding{}, greedy{}, router{}, swiglu{}, combine{}, quant_hidden{}, quant_swiglu{};
  // Rank-local TP2 halves (cuda/tp2_local.cu); rank: activation's TP rank;
  // the Plan's positions and V4's decode-layer workspace (rank-local attention).
  CUfunction tp2_embedding{};
  bool tp2{};
  std::uint32_t rank{};
  // Rank-local TP at world 2 or 4 (the attention side, embedding, Engram and LM
  // head; tp2 above is the FFN's pair cut): from the activation.
  bool local{activation.tensor_parallel_world == 2 || activation.tensor_parallel_world == 4};
  std::uint32_t world{activation.tensor_parallel_world};
  std::uint64_t max_positions{};
  unsigned long long decode_workspace_bytes{};
  CUfunction engram_dequant{}, engram_quant{}, engram_wkv{}, engram_gate{};
  CUfunction engram_update_cache{}, engram_hash{};
  CUfunction shared_up{}, shared_down{};
  CUfunction bf16_to_fp32{}, scale_mhc{}, hc_pre{}, rmsnorm{}, sum_bf16_pair{};
  CUfunction hc_post{}, ffn_finish{}, quant_q_lora{}, quant_o_lora{};
  CUfunction quant_kv_inplace{}, q_a{}, q_b{}, kv{}, wo_b{}, csa2{}, mhc{};
  CUfunction rope{}, base_rope{}, compressor_pool_norm{}, full_topk{};
  CUfunction prefill2_topk{};
  CUfunction c16_scale_mhc{}, c16_rmsnorm{}, c16_causal_topk{};
  CUfunction c16_candidate_mask{};
  CUfunction quant_compressed_kv_inplace{}, quant_index_k_inplace{};
  CUfunction index_q{}, scale_index_weights{}, reduce_index_scores{};
  CUfunction index_rope{}, reindex_topk{};
  // MIRAGE_V41_AOT_FP8_GEMM keeps every fp8_gemm launch on the admitted cubin.
  bool aot_fp8_gemm{std::getenv("MIRAGE_V41_AOT_FP8_GEMM") != nullptr};
  // DSpark drafter (plugin_dspark_launch_v41.inc): its few-row (2..8) FP8 GEMMs on
  // the decode M = 1 twin's schedule (cuda/prefill_gemv_rows_v41.cu, bit-equal to
  // the admitted cubin row by row) instead of the cubin's N / 128 CTAs.
  // MIRAGE_V41_DSPARK_GEMV_ROWS=0 keeps the cubin (and the 5 x M = 1 wo_b loop).
  bool dspark_gemv_rows{[] {
    const char* value = std::getenv("MIRAGE_V41_DSPARK_GEMV_ROWS");
    return value == nullptr || value[0] != '0';
  }()};
  // DSpark drafter head (launch_lm_head_local, 5 rows): each rank keeps its own vocab
  // quarter of every row (all its Markov steps read); MIRAGE_V41_DSPARK_HEAD_GATHER=1
  // all-gathers the full rows as before M11.
  bool dspark_head_gather{[] {
    const char* value = std::getenv("MIRAGE_V41_DSPARK_HEAD_GATHER");
    return value != nullptr && value[0] == '1';
  }()};
  // DSpark drafter embedding: MIRAGE_V41_DSPARK_EMBED_HOST_CHECK=1 reads the anchor to
  // the host (one stream drain per draft step) as before M11.
  // DSpark drafter mHC projections (ffn_prepare at capacity 5, dspark attention):
  // MIRAGE_V41_DSPARK_MHC_ROWS=1 runs them row by row on the decode's one-row twin
  // (launch_dspark_mhc_dot_rows; alters drafts at near ties, opt-in).
  bool dspark_mhc_rows{[] {
    const char* value = std::getenv("MIRAGE_V41_DSPARK_MHC_ROWS");
    return value != nullptr && value[0] == '1';
  }()};
  // MIRAGE_V41_DSPARK_MHC_SN=1 serves the same 5-row cublasGemmEx call by its bit-identical
  // twin mirage_v41_mhc_dot_sn (48 CTAs, one PDL launch; launch_dspark_mhc_dot_sn) instead
  // of cuBLAS's 3-CTA gemmSN_TN kernel. Precedence: MHC_ROWS, when also set, wins (it
  // chooses the n = 1 order; SN only re-implements the cuBLAS n = 5 order it replaces).
  bool dspark_mhc_sn{[] {
    const char* value = std::getenv("MIRAGE_V41_DSPARK_MHC_SN");
    return value != nullptr && value[0] == '1';
  }()};
  bool dspark_embed_host_check{[] {
    const char* value = std::getenv("MIRAGE_V41_DSPARK_EMBED_HOST_CHECK");
    return value != nullptr && value[0] == '1';
  }()};
  // A one-token shared Expert on TP2 computes this rank's column halves and
  // side-gathers the rest (ActivationInput::side_gather_fp32 present; needs
  // the M=1 twins, which accept those halves).
  bool shared_split{};
  // The mHC twin's 24 x 18 partials and its counter (zeroed; each launch
  // leaves it zeroed), when the decode twins are on.
  CUdeviceptr mhc_scratch{};
  // The n = 5 mHC twin's partials and its three counters (MIRAGE_V41_MHC_SN_SCRATCH_BYTES,
  // zeroed; each launch leaves the counters zeroed), when MIRAGE_V41_DSPARK_MHC_SN=1 and the
  // Plan has DSpark nodes (the drafter's). Its own buffer: mhc_scratch is 2,048 bytes.
  CUdeviceptr mhc_sn_scratch{};
  // V2 coupled drafts (plugin_dspark_nodes_v41.inc DsparkCoupledLayout): allocated by
  // create for an instance with markov.i nodes when MIRAGE_V41_DSPARK_COUPLED=1; 0
  // otherwise (a sampled Markov step is then refused).
  CUdeviceptr dspark_coupled{};
  DsparkCoupledLayout dspark_coupled_layout{};
  void* engram_host{};
  CUdeviceptr engram_rows_device{};
  std::array<std::array<std::int64_t, max_tokens * engram_rows>, 2>
      cached_engram_rows{};
  std::array<std::size_t, 2> cached_engram_tokens{};
  std::array<bool, 2> cached_engram_valid{};
  cublasHandle_t blas{};
  std::mutex submission;
  ResidentInstance(const ActivationInput& value, const std::size_t capacity)
      : activation(value), token_capacity(capacity),
        tp2(value.tensor_parallel_world == 2), rank(value.tensor_parallel_rank) {
    // [M4] world 4 too: the TP4 quarter split (shared op below).
    shared_split = (tp2 || value.tensor_parallel_world == 4) &&
                   value.side_gather_fp32 != nullptr && !aot_fp8_gemm && decode_twins_enabled();
  }
  ~ResidentInstance() noexcept {
    const CurrentContext context(activation.expected_context);
    if (lookahead) {
      // Every destruction path (also a failed create) leaves the registry first.
      auto& registry = lookahead_registry();
      {
        const std::lock_guard lock(registry.mutex);
        for (auto& entry : registry.entries) {
          if (entry.second == this) entry = {};
        }
      }
      release_lookahead(*lookahead);
      lookahead.reset();
    }
    if (mhc_scratch != 0 && cuMemFree(mhc_scratch) != CUDA_SUCCESS) std::terminate();
    if (mhc_sn_scratch != 0 && cuMemFree(mhc_sn_scratch) != CUDA_SUCCESS) std::terminate();
    if (dspark_coupled != 0 && cuMemFree(dspark_coupled) != CUDA_SUCCESS) std::terminate();
    if (engram_rows_device != 0 && cuMemFree(engram_rows_device) != CUDA_SUCCESS)
      std::terminate();
    if (engram_host != nullptr && cuMemFreeHost(engram_host) != CUDA_SUCCESS)
      std::terminate();
    if (blas != nullptr && cublasDestroy(blas) != CUBLAS_STATUS_SUCCESS)
      std::terminate();
    for (std::size_t index = modules.size(); index-- > 0;) {
      pdl_modules().remove(modules[index]);
      if (modules[index] != nullptr &&
          cuModuleUnload(modules[index]) != CUDA_SUCCESS) std::terminate();
    }
  }
};

bool prepare_blas(ResidentInstance& instance) noexcept {
  if (cublasCreate(&instance.blas) != CUBLAS_STATUS_SUCCESS ||
      cublasSetMathMode(instance.blas, CUBLAS_PEDANTIC_MATH) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasSetAtomicsMode(instance.blas, CUBLAS_ATOMICS_NOT_ALLOWED) !=
          CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  CUstream stream{};
  CUdeviceptr memory{};
  constexpr std::size_t weight_bytes = experts * hidden * 2;
  const std::size_t input_bytes = instance.token_capacity * hidden * 2;
  const std::size_t output_bytes = instance.token_capacity * experts * 4;
  const std::size_t workspace_bytes = blas_workspace_for(
      static_cast<std::int64_t>(instance.token_capacity));
  const std::size_t total = workspace_bytes + weight_bytes + input_bytes + output_bytes;
  bool ok = cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS &&
            cuMemAlloc(&memory, total) == CUDA_SUCCESS &&
            cuMemsetD8Async(memory + workspace_bytes, 0,
                            weight_bytes + input_bytes + output_bytes,
                            stream) == CUDA_SUCCESS;
  if (ok) {
    const float alpha = 1.0F, beta = 0.0F;
    ok = cublasSetStream(instance.blas,
                         reinterpret_cast<cudaStream_t>(stream)) ==
             CUBLAS_STATUS_SUCCESS &&
         cublasSetWorkspace(instance.blas, reinterpret_cast<void*>(memory),
                            workspace_bytes) == CUBLAS_STATUS_SUCCESS &&
         cublasGemmEx(
             instance.blas, CUBLAS_OP_T, CUBLAS_OP_N, experts,
             static_cast<int>(instance.token_capacity), hidden,
             &alpha, reinterpret_cast<void*>(memory + workspace_bytes),
             CUDA_R_16BF, hidden,
             reinterpret_cast<void*>(memory + workspace_bytes + weight_bytes),
             CUDA_R_16BF, hidden, &beta,
             reinterpret_cast<void*>(memory + workspace_bytes + weight_bytes +
                                     input_bytes),
             CUDA_R_32F, experts, CUBLAS_COMPUTE_32F_PEDANTIC,
             CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS &&
         cuStreamSynchronize(stream) == CUDA_SUCCESS;
  }
  if (instance.blas != nullptr) {
    ok = cublasSetStream(instance.blas, nullptr) == CUBLAS_STATUS_SUCCESS && ok;
    ok = cublasSetWorkspace(instance.blas, nullptr, 0) == CUBLAS_STATUS_SUCCESS && ok;
  }
  if (memory != 0 && cuMemFree(memory) != CUDA_SUCCESS) ok = false;
  if (stream != nullptr && cuStreamDestroy(stream) != CUDA_SUCCESS) ok = false;
  return ok;
}

void* create_resident(const void* opaque,
                      const ResidentNodeDescriptorV1* const* nodes,
                      std::size_t count, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  const auto* activation = static_cast<const ActivationInput*>(opaque);
  if (activation == nullptr || activation->expected_context == nullptr ||
      !valid_attention_profile(activation->attention_profile) ||
      !activation->context_owner || nodes == nullptr || count == 0 ||
      (activation->layer_attention_kv_trace != nullptr &&
       (activation->layer_attention_kv_trace_rows < 641 ||
        activation->layer_attention_kv_trace_rows > prefill16_max_kv_rows)) ||
      !current_sm121(activation->expected_context)) {
    reject(reason, "DeepSeek layer0 activation requires owned current sm_121 context");
    return nullptr;
  }
  // Rank-local TP (world 2 or 4): every rank runs its own process; every
  // collective is a hook; one token per launch; no central diagnostic traces.
  const auto world = activation->tensor_parallel_world;
  const bool local = world == 2 || world == 4;
  if ((world != 1 && !local) ||
      (local && (activation->tensor_parallel_rank >= world ||
                 activation->all_reduce_bf16 == nullptr ||
                 activation->all_reduce_fp32 == nullptr ||
                 activation->all_gather_fp32 == nullptr || traced(*activation)))) {
    reject(reason, "DeepSeek TP activation differs (world, rank, collectives or traces)");
    return nullptr;
  }
  bool need_embedding{}, need_engram{}, need_streamed_engram{}, need_engram_hash{};
  std::uint64_t max_positions{};
  bool need_attention{}, need_sparse_attention{}, need_full_attention{};
  bool need_reindex{}, need_index_score{};
  bool need_ffn_prepare{}, need_router{}, need_shared{};
  std::array<bool, lookahead_layers> present_routers{};
  bool need_combine{}, need_ffn_finish{}, need_final_norm{}, need_lm_head{}, need_greedy{};
  bool need_dspark{}, need_dspark_markov{};
  std::size_t token_capacity{};
  std::array<bool, 2> needed_engram_tables{};
  for (std::size_t index = 0; index < count; ++index) {
    if (!validate_resident(nodes[index], reason)) return nullptr;
    // DSpark drafter nodes (rank-local TP4 Plan): their rows come from the buffer
    // shapes; they load the attention-side kernels below.
    if (const auto dspark = dspark_kind(nodes[index]->kernel_id); dspark != DsparkKind::none) {
      if (world != 4 ||
          !rank_views(*nodes[index], activation->tensor_parallel_rank,
                      dspark_split_views(dspark))) {
        reject(reason, "DeepSeek dspark node needs this rank's TP4 activation and views");
        return nullptr;
      }
      need_dspark = true;
      need_dspark_markov = need_dspark_markov || dspark == DsparkKind::markov;
      continue;
    }
    const auto capacity = static_cast<std::size_t>(nodes[index]->inputs[0].shape[0]);
    if (token_capacity != 0 && capacity != token_capacity) {
      return reject(reason, "DeepSeek resident capacities differ"), nullptr;
    }
    token_capacity = capacity;
    const auto op = operation(*nodes[index]);
    const char* kernel = nodes[index]->kernel_id;
    const LocalKernel local_id = local_kernel(kernel);
    if (local_id.kind != LocalKind::none) {
      // Attention: wq_b (+ scale), sink, wo_a (+ scale), wo_b (+ scale); the
      // index sources' Indexer projections are whole (S5), not split.
      const std::size_t split = local_attention(kernel) ? 7U
                                : local_id.kind == LocalKind::engram ? 0U
                                                                     : 1U;
      if (!local || local_id.world != world ||
          !rank_views(*nodes[index], activation->tensor_parallel_rank, split)) {
        reject(reason, "DeepSeek rank-local node needs this rank's TP activation and views");
        return nullptr;
      }
    }
    // TP execution runs the rank-local Plan: every split operation is its
    // tp<world>_local kernel (this rank's shards).
    if (local && local_id.kind == LocalKind::none &&
        (op == ResidentOperation::embedding || op == ResidentOperation::engram ||
         op == ResidentOperation::streamed_engram || op == ResidentOperation::attention ||
         op == ResidentOperation::lm_head)) {
      reject(reason, "DeepSeek TP execution requires the rank-local Plan");
      return nullptr;
    }
    if (op == ResidentOperation::main_hidden && (!local || world != 4)) {
      reject(reason, "DeepSeek main_hidden export belongs to the TP4 rank Plan");
      return nullptr;
    }
    // The Plan's positions: a sparse layer's compressed rows times its ratio.
    if (local && local_attention(kernel) && local_id.kind != LocalKind::window) {
      const auto rows = static_cast<std::uint64_t>(nodes[index]->mutable_state[1].shape[0]);
      const auto positions = rows * (attention_layer(*nodes[index]) >= 20 ? 1U : 2U);
      if (max_positions != 0 && positions != max_positions) {
        reject(reason, "DeepSeek rank-local attention positions differ");
        return nullptr;
      }
      max_positions = positions;
    }
    need_embedding |= op == ResidentOperation::embedding;
    need_engram |= op == ResidentOperation::engram ||
                   op == ResidentOperation::streamed_engram;
    need_streamed_engram |= op == ResidentOperation::streamed_engram;
    need_engram_hash |= op == ResidentOperation::engram_hash;
    if (op == ResidentOperation::streamed_engram) {
      needed_engram_tables[static_cast<std::size_t>(
          engram_table_index(*nodes[index]))] = true;
    }
    need_attention |= op == ResidentOperation::attention;
    const bool full_kind = same(kernel, generic_full_attention_id) ||
                           local_id.kind == LocalKind::full;
    need_full_attention |= same(kernel, full_attention_id) || full_kind;
    need_reindex |= same(kernel, reindex_attention_id) ||
                    same(kernel, generic_reindex_attention_id) ||
                    local_id.kind == LocalKind::reindex;
    need_index_score |= need_reindex ||
        (full_kind && attention_layer(*nodes[index]) >= 20);
    need_sparse_attention |= same(kernel, full_attention_id) ||
                             same(kernel, reuse_attention_id) ||
                             same(kernel, reindex_attention_id) ||
                             generic_attention(kernel) ||
                             (local_attention(kernel) && local_id.kind != LocalKind::window);
    need_ffn_prepare |= op == ResidentOperation::ffn_prepare;
    need_router |= op == ResidentOperation::router;
    if(op==ResidentOperation::router) {
      const int layer=ffn_layer(*nodes[index],".router");
      // Legacy diagnostic nodes need not carry global operation IDs. Such
      // nodes cannot originate or receive a lookahead prediction.
      if(layer>=0 && static_cast<std::size_t>(layer)<lookahead_layers)
        present_routers[static_cast<std::size_t>(layer)]=true;
    }
    need_shared |= op == ResidentOperation::shared;
    need_combine |= op == ResidentOperation::combine;
    need_ffn_finish |= op == ResidentOperation::ffn_finish;
    need_final_norm |= op == ResidentOperation::final_norm;
    need_lm_head |= op == ResidentOperation::lm_head;
    need_greedy |= op == ResidentOperation::greedy;
  }
  // A drafter-only Plan sizes cuBLAS as a C1 node (its attention workspace
  // starts with the same 4 MiB); the attention-side kernels serve both.
  if (need_dspark && token_capacity == 0) token_capacity = 1;
  const bool need_attention_kernels = need_attention || need_dspark;
  // TP: rank 0 reads every Engram row (both tables stay on its host, P1) and
  // the BF16 all-reduce hands them to the other ranks, which bind no row store.
  const bool reads_engram = !local || activation->tensor_parallel_rank == 0;
  for (std::size_t index = 0; index < needed_engram_tables.size(); ++index) {
    if (!needed_engram_tables[index] || !reads_engram) continue;
    const auto& table = activation->engram_tables[index];
    if (!table.owner || table.rows != engram_table_rows[index] ||
        !regular_fd_range(table.weight_fd, table.weight_offset,
                          table.rows * engram_weight_row_bytes) ||
        !regular_fd_range(table.scale_fd, table.scale_offset,
                          table.rows * engram_scale_row_bytes)) {
      reject(reason, "DeepSeek Engram row-store FD contract differs");
      return nullptr;
    }
  }
  if (local && activation->tensor_parallel_rank == 0 &&
      (need_streamed_engram || need_engram_hash) && !activation->engram_rows) {
    reject(reason, "DeepSeek TP rank 0 requires the Engram row service");
    return nullptr;
  }
  try {
    auto instance = std::make_unique<ResidentInstance>(*activation,
                                                       token_capacity);
    if ((need_streamed_engram || need_engram_hash) &&
        cuMemHostAlloc(&instance->engram_host, engram_host_bytes,
                       CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS) {
      return reject(reason, "DeepSeek Engram host staging allocation failed"), nullptr;
    }
    if (need_streamed_engram && reads_engram &&
        cuMemAlloc(&instance->engram_rows_device,
                   2 * max_tokens *
                       (engram_weight_bytes + engram_scale_bytes)) != CUDA_SUCCESS) {
      return reject(reason, "DeepSeek Engram device staging allocation failed"), nullptr;
    }
    if (local &&
        (cuModuleLoadData(&instance->modules[23], e::tp2_local_cubin) != CUDA_SUCCESS ||
         instance->modules[23] == nullptr ||
         cuModuleGetFunction(&instance->tp2_embedding, instance->modules[23],
                             "deepseek_v41_tp2_embedding") != CUDA_SUCCESS ||
         cuFuncLoad(instance->tp2_embedding) != CUDA_SUCCESS ||
         mirage_v41_sparse_attention_prepare() != cudaSuccess)) {
      return reject(reason, "DeepSeek TP local-half kernels preload failed"), nullptr;
    }
    if (world == 4 && need_attention_kernels && instance->aot_fp8_gemm) {
      return reject(reason, "DeepSeek TP4 wo_b (K 2048) has no admitted cubin: "
                            "unset MIRAGE_V41_AOT_FP8_GEMM"), nullptr;
    }
    if (local && need_attention) {
      if (max_positions == 0 ||
          max_positions > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        return reject(reason, "DeepSeek rank-local Plan has no sparse attention layer"), nullptr;
      }
      instance->max_positions = max_positions;
      instance->decode_workspace_bytes =
          mirage_v41_decode_layer_workspace_bytes(static_cast<long long>(max_positions));
    }
    if (decode_twins_enabled() &&
        (cuMemAlloc(&instance->mhc_scratch, mhc_scratch_bytes) != CUDA_SUCCESS ||
         cuMemsetD8(instance->mhc_scratch, 0, mhc_scratch_bytes) != CUDA_SUCCESS)) {
      return reject(reason, "DeepSeek mHC twin scratch allocation failed"), nullptr;
    }
    // Only the drafter's Plan runs the 5-row mHC (dspark attention, ffn_prepare at capacity 5).
    if (instance->dspark_mhc_sn && need_dspark &&
        (cuMemAlloc(&instance->mhc_sn_scratch, MIRAGE_V41_MHC_SN_SCRATCH_BYTES) != CUDA_SUCCESS ||
         cuMemsetD8(instance->mhc_sn_scratch, 0, MIRAGE_V41_MHC_SN_SCRATCH_BYTES) != CUDA_SUCCESS)) {
      return reject(reason, "DeepSeek mHC n = 5 twin scratch allocation failed"), nullptr;
    }
    if (need_dspark_markov && dspark_coupled_enabled()) {
      instance->dspark_coupled_layout = dspark_coupled_layout();
      if (instance->dspark_coupled_layout.block_bytes == 0 ||
          cuMemAlloc(&instance->dspark_coupled, instance->dspark_coupled_layout.total) != CUDA_SUCCESS ||
          cuMemsetD8(instance->dspark_coupled, 0, instance->dspark_coupled_layout.total) != CUDA_SUCCESS)
        return reject(reason, "DeepSeek DSpark coupled-draft scratch allocation failed"), nullptr;
    }
    if (cuModuleLoadData(&instance->modules[0], e::glue_cubin) != CUDA_SUCCESS)
      return reject(reason, "DeepSeek glue cubin load failed"), nullptr;
    const auto get = [&](CUfunction& function, const char* name) {
      return cuModuleGetFunction(&function, instance->modules[0], name) == CUDA_SUCCESS &&
             cuFuncLoad(function) == CUDA_SUCCESS;
    };
    const bool need_mhc = need_attention_kernels || need_ffn_prepare || need_final_norm;
    if ((need_embedding &&
         !get(instance->embedding, "deepseek_v41_embedding_expand")) ||
        (need_greedy &&
         !get(instance->greedy, "deepseek_v41_greedy_argmax")) ||
        (need_engram &&
         (!get(instance->engram_dequant, "deepseek_v41_engram_dequantize_rows") ||
          !get(instance->engram_gate, "deepseek_v41_engram_gate"))) ||
        // Parallel Router (bit-identical to glue.cu's deepseek_v41_router_top6)
        // from its own source-built cubin; the admitted glue cubin is unchanged.
        (need_router &&
         (cuModuleLoadData(&instance->modules[22], e::router_top6_cubin) !=
              CUDA_SUCCESS ||
          instance->modules[22] == nullptr ||
          cuModuleGetFunction(&instance->router, instance->modules[22],
                              "deepseek_v41_router_top6_parallel") != CUDA_SUCCESS ||
          cuFuncLoad(instance->router) != CUDA_SUCCESS)) ||
        (need_shared && !get(instance->swiglu, "deepseek_v41_swiglu")) ||
        (need_combine && !get(instance->combine, "deepseek_v41_combine")) ||
        ((need_mhc || need_lm_head) &&
         !get(instance->bf16_to_fp32, "deepseek_v41_bf16_to_fp32")) ||
        (need_mhc &&
         (!get(instance->scale_mhc, "deepseek_v41_scale_mhc") ||
          !get(instance->hc_pre, "deepseek_v41_hc_pre") ||
          !get(instance->rmsnorm, "deepseek_v41_rmsnorm"))) ||
        (need_attention_kernels &&
         (!get(instance->sum_bf16_pair, "deepseek_v41_sum_bf16_pair") ||
          !get(instance->hc_post, "deepseek_v41_hc_post") ||
          !get(instance->base_rope, "deepseek_v41_base_rope") ||
          !get(instance->full_topk, "deepseek_v41_full_topk") ||
          !get(instance->prefill2_topk, "deepseek_v41_prefill2_topk"))) ||
        (need_sparse_attention &&
         !get(instance->rope, "deepseek_v41_rope")) ||
        ((need_full_attention || need_reindex) &&
         !get(instance->index_rope, "deepseek_v41_index_rope")) ||
        (need_full_attention &&
         (!get(instance->compressor_pool_norm,
               "deepseek_v41_compressor_pool_norm"))) ||
        (need_ffn_finish &&
         !get(instance->ffn_finish, "deepseek_v41_ffn_finish"))) {
      return reject(reason, "DeepSeek glue function preload failed"), nullptr;
    }
    if (token_capacity == 16 &&
        (cuModuleLoadData(&instance->modules[21], e::glue_c16_cubin) !=
             CUDA_SUCCESS ||
         instance->modules[21] == nullptr ||
         cuModuleGetFunction(&instance->c16_scale_mhc, instance->modules[21],
                             "deepseek_v41_c16_scale_mhc") != CUDA_SUCCESS ||
         cuModuleGetFunction(&instance->c16_rmsnorm, instance->modules[21],
                             "deepseek_v41_c16_rmsnorm") != CUDA_SUCCESS ||
         cuModuleGetFunction(&instance->c16_causal_topk,
                             instance->modules[21],
                             "deepseek_v41_c16_causal_topk") != CUDA_SUCCESS ||
         cuModuleGetFunction(&instance->c16_candidate_mask,
                             instance->modules[21],
                             "deepseek_v41_c16_candidate_mask") != CUDA_SUCCESS ||
         cuFuncLoad(instance->c16_scale_mhc) != CUDA_SUCCESS ||
         cuFuncLoad(instance->c16_rmsnorm) != CUDA_SUCCESS ||
         cuFuncLoad(instance->c16_causal_topk) != CUDA_SUCCESS ||
         cuFuncLoad(instance->c16_candidate_mask) != CUDA_SUCCESS)) {
      return reject(reason, "DeepSeek C16 glue preload failed"), nullptr;
    }
    if (((need_shared || need_attention_kernels) &&
         !load_function(instance->modules[1], instance->quant_hidden,
                        e::quant_hidden_cubin, "act_quant_kernel__kernel", 2048)) ||
        (need_shared &&
         (!load_function(instance->modules[2], instance->quant_swiglu,
                         e::quant_swiglu_cubin, "act_quant_kernel__kernel", 2048) ||
          !load_function(instance->modules[3], instance->shared_up,
                         e::shared_up_cubin, "fp8_gemm_kernel__kernel", 10240) ||
          !load_function(instance->modules[4], instance->shared_down,
                         e::shared_down_cubin, "fp8_gemm_kernel__kernel", 10240)))) {
      return reject(reason, "DeepSeek shared function preload failed"), nullptr;
    }
    if (need_attention_kernels &&
        (!load_function(instance->modules[5], instance->quant_q_lora,
                        e::quant_q_lora_cubin, "act_quant_kernel__kernel", 2048) ||
         !load_function(instance->modules[6], instance->quant_o_lora,
                        e::quant_o_lora_cubin, "act_quant_kernel__kernel", 2048) ||
         !load_function(instance->modules[7], instance->quant_kv_inplace,
                        e::quant_kv_inplace_cubin, "act_quant_kernel__kernel", 2048) ||
         !load_function(instance->modules[8], instance->q_a,
                        e::q_a_cubin, "fp8_gemm_kernel__kernel", 10240) ||
         !load_function(instance->modules[9], instance->q_b,
                        e::q_b_cubin, "fp8_gemm_kernel__kernel", 10240) ||
         !load_function(instance->modules[10], instance->kv,
                        e::kv_cubin, "fp8_gemm_kernel__kernel", 10240) ||
         !load_function(instance->modules[11], instance->wo_b,
                        e::wo_b_cubin, "fp8_gemm_kernel__kernel", 10240) ||
         !load_function(instance->modules[12], instance->csa2,
                        e::csa2_cubin, "sparse_attn_kernel__kernel", 86016))) {
      return reject(reason, "DeepSeek attention function preload failed"), nullptr;
    }
    if (need_full_attention &&
        !load_function(instance->modules[14],
                       instance->quant_compressed_kv_inplace,
                       e::quant_compressed_kv_inplace_cubin,
                       "fp4_quant_kernel__kernel", 2048)) {
      return reject(reason, "DeepSeek full-attention quant preload failed"), nullptr;
    }
    if ((need_full_attention || need_reindex) &&
        !load_function(instance->modules[15], instance->quant_index_k_inplace,
                       e::quant_index_k_inplace_cubin,
                       "fp4_quant_kernel__kernel", 2048)) {
      return reject(reason, "DeepSeek index quant preload failed"), nullptr;
    }
    if (need_index_score &&
        !load_function(instance->modules[16], instance->index_q,
                       e::index_q_cubin, "fp8_gemm_kernel__kernel", 10240)) {
      return reject(reason, "DeepSeek Reindex query preload failed"), nullptr;
    }
    if (need_index_score) {
      if (cuModuleLoadData(&instance->modules[17], e::reindex_cubin) !=
              CUDA_SUCCESS ||
          instance->modules[17] == nullptr ||
          cuModuleGetFunction(&instance->scale_index_weights,
                              instance->modules[17],
                              "deepseek_v41_scale_index_weights") != CUDA_SUCCESS ||
          cuModuleGetFunction(&instance->reduce_index_scores,
                              instance->modules[17],
                              "deepseek_v41_reduce_index_scores") != CUDA_SUCCESS ||
          cuModuleGetFunction(&instance->reindex_topk,
                              instance->modules[17],
                              "deepseek_v41_reindex_topk_513") != CUDA_SUCCESS ||
          cuFuncLoad(instance->scale_index_weights) != CUDA_SUCCESS ||
          cuFuncLoad(instance->reduce_index_scores) != CUDA_SUCCESS ||
          cuFuncLoad(instance->reindex_topk) != CUDA_SUCCESS) {
        return reject(reason, "DeepSeek Reindex helper preload failed"), nullptr;
      }
    }
    if (need_mhc &&
        !load_function(instance->modules[13], instance->mhc,
                       e::mhc_cubin, "hc_split_sinkhorn_kernel__kernel")) {
      return reject(reason, "DeepSeek mHC function preload failed"), nullptr;
    }
    if ((need_router || need_attention_kernels || need_ffn_prepare || need_lm_head) &&
        !prepare_blas(*instance)) {
      return reject(reason, "DeepSeek BLAS warmup failed"), nullptr;
    }
    if (need_engram &&
        (!load_function(instance->modules[18], instance->engram_quant,
                        e::engram_quant_cubin, "act_quant_kernel__kernel", 2048) ||
         !load_function(instance->modules[19], instance->engram_wkv,
                        e::engram_wkv_cubin, "fp8_gemm_kernel__kernel", 10240))) {
      return reject(reason, "DeepSeek Engram function preload failed"), nullptr;
    }
    if (need_engram_hash &&
        (cuModuleLoadData(&instance->modules[20], e::engram_hash_cubin) !=
             CUDA_SUCCESS ||
         instance->modules[20] == nullptr ||
         cuModuleGetFunction(&instance->engram_update_cache,
                             instance->modules[20],
                             engram_update_cache_entry) !=
             CUDA_SUCCESS ||
         cuModuleGetFunction(&instance->engram_hash, instance->modules[20],
                             engram_hash_entry) != CUDA_SUCCESS ||
         cuFuncLoad(instance->engram_update_cache) != CUDA_SUCCESS ||
         cuFuncLoad(instance->engram_hash) != CUDA_SUCCESS)) {
      return reject(reason, "DeepSeek Engram hash preload failed"), nullptr;
    }
    instance->activation_key = opaque;
    if (need_router && activation->use_lookahead(lookahead_requested())) {
      instance->lookahead = std::make_unique<Lookahead>();
      instance->lookahead->present=present_routers;
      // EP2 owned halves (TP2 only; FFN, module M4).
      instance->lookahead->owned = world == 2 && lookahead_owned_requested();
      instance->lookahead->depth_mask = lookahead_depth_mask();
      if (instance->lookahead->depth_mask == 0) {
        return reject(reason, "MIRAGE_V41_LOOKAHEAD_DEPTHS must be 12, 1 or 2"), nullptr;
      }
      instance->lookahead->rank = activation->tensor_parallel_rank;
      if (!create_lookahead(*instance->lookahead)) {
        return reject(reason, "DeepSeek lookahead Router resources failed"), nullptr;
      }
      auto& registry = lookahead_registry();
      const std::lock_guard lock(registry.mutex);
      auto* vacant = std::find_if(registry.entries.begin(), registry.entries.end(),
                                  [](const auto& entry) { return entry.first == nullptr; });
      if (vacant == registry.entries.end()) {
        return reject(reason, "DeepSeek lookahead Router registry is full"), nullptr;
      }
      *vacant = {opaque, instance.get()};
    }
    // Programmatic dependent launches for the glue, parallel Router and
    // rank-local TP kernels (PdlModules; absent modules are null).
    pdl_modules().add(instance->modules[0]);
    pdl_modules().add(instance->modules[22]);
    pdl_modules().add(instance->modules[23]);
    return instance.release();
  } catch (...) {
    reject(reason, "DeepSeek layer0 resident activation exception");
    return nullptr;
  }
}

void destroy_resident(void* opaque) noexcept {
  delete static_cast<ResidentInstance*>(opaque);
}

// Enqueues the lookahead after layer `layer`'s real Router (submission lock
// held). Failures only leave this layer's stamp invalid; the real Router's
// result is never affected.
void launch_lookahead(ResidentInstance& instance, const ResidentLaunchV1& request,
                      const int layer, CUstream stream) noexcept {
  auto& look = *instance.lookahead;
  const auto index = static_cast<std::size_t>(layer);
  if(index>=lookahead_layers || !look.present[index]) return;
  look.weight[index] = reinterpret_cast<std::uintptr_t>(request.resident_operands[0]);
  look.bias[index] = reinterpret_cast<std::uintptr_t>(request.resident_operands[1]);
  auto& stamp = look.stamps[index];
  stamp = {};
  // Owned mode: this layer's bias once, with the other rank's half at -inf (on
  // the launch stream, so before any side-stream use behind router_done).
  if (look.owned && !look.masked_ready[index]) {
    constexpr unsigned negative_infinity = 0xff800000U;
    const std::size_t other = look.rank == 0 ? ep2_experts_per_rank : 0;
    if (cuMemcpyDtoDAsync(look.masked_bias(index), look.bias[index], experts * sizeof(float), stream) !=
            CUDA_SUCCESS ||
        cuMemsetD32Async(look.masked_bias(index) + other * sizeof(float), negative_infinity,
                         ep2_experts_per_rank, stream) != CUDA_SUCCESS) {
      return;
    }
    look.masked_ready[index] = true;
  }
  // Write-after-read: the previous token's side-stream GEMV of this layer read
  // look.input(L); the copy below must not overtake it. (Long complete in
  // practice; a never-recorded event makes the wait a no-op.)
  if (cuStreamWaitEvent(stream, look.done[index], 0) != CUDA_SUCCESS) return;
  if (cuMemcpyDtoDAsync(look.input(index), reinterpret_cast<std::uintptr_t>(request.inputs[0]),
                        hidden * 2, stream) != CUDA_SUCCESS ||
      cuEventRecord(look.router_done[index], stream) != CUDA_SUCCESS ||
      cuStreamWaitEvent(look.side, look.router_done[index], 0) != CUDA_SUCCESS) {
    return;
  }
  std::uint32_t mask = 0;
  bool configured =
      cublasSetStream(instance.blas, reinterpret_cast<cudaStream_t>(look.side)) ==
          CUBLAS_STATUS_SUCCESS &&
      cublasSetWorkspace(instance.blas, reinterpret_cast<void*>(look.workspace()),
                         Lookahead::workspace_bytes) == CUBLAS_STATUS_SUCCESS;
  for (std::size_t depth = 0; configured && depth < lookahead_depths; ++depth) {
    const auto target = index + depth + 1;
    if ((look.depth_mask & (1U << depth)) == 0) continue;
    if (target >= lookahead_layers || !look.present[target] || look.weight[target] == 0) continue;
    if (look.owned && !look.masked_ready[target]) continue;
    const float alpha = 1.0F, beta = 0.0F;
    CUdeviceptr logits = look.depth(index, depth);
    CUdeviceptr scores = logits + experts * sizeof(float);
    CUdeviceptr selection = scores + experts * sizeof(float);
    CUdeviceptr weights = selection + experts * sizeof(float);
    CUdeviceptr bias = look.owned ? look.masked_bias(target) : look.bias[target];
    CUdeviceptr ids = look.ids(index, depth);
    // Owned mode: only this rank's contiguous 192 rows (its logits slice); the
    // other half of the logits is never written and its selection is -inf.
    const std::size_t first = look.owned ? look.rank * ep2_experts_per_rank : 0;
    const int rows = look.owned ? static_cast<int>(ep2_experts_per_rank) : static_cast<int>(experts);
    if (cublasGemmEx(instance.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, 1, hidden, &alpha,
                     reinterpret_cast<void*>(look.weight[target] + first * hidden * 2), CUDA_R_16BF,
                     hidden, reinterpret_cast<void*>(look.input(index)), CUDA_R_16BF, hidden, &beta,
                     reinterpret_cast<void*>(logits + first * sizeof(float)), CUDA_R_32F, experts,
                     CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
      break;
    }
    std::array<void*, 6> arguments{&logits, &bias, &scores, &selection, &ids, &weights};
    if (launch_kernel(instance.router, 1, 1, 1, 384, 1, 1, 0, look.side, arguments.data(),
                      nullptr) != CUDA_SUCCESS) {
      break;
    }
    mask |= 1U << depth;
  }
  // Leave cuBLAS exactly as the real Router call does.
  configured = cublasSetStream(instance.blas, nullptr) == CUBLAS_STATUS_SUCCESS && configured;
  configured = cublasSetWorkspace(instance.blas, nullptr, 0) == CUBLAS_STATUS_SUCCESS && configured;
  if (!configured || cuEventRecord(look.done[index], look.side) != CUDA_SUCCESS) return;
  stamp = {request.session_id, request.position, mask, mask != 0};
}

bool launch_shape(const ResidentLaunchV1& launch) noexcept {
  // The drafter's glue (capacity 5): tokens is E, the window rows, not a row
  // count (the node runs its 5 buffer rows); every other node runs tokens rows.
  const bool rows = dspark_glue_node(*launch.descriptor)
                        ? launch.tokens >= 1 && launch.tokens <= dspark_window_rows
                        : supported_capacity(static_cast<std::int64_t>(launch.tokens)) &&
                              launch.tokens <=
                                  static_cast<std::size_t>(launch.descriptor->inputs[0].shape[0]);
  return rows &&
         launch.inputs != nullptr &&
         launch.outputs != nullptr &&
         reinterpret_cast<std::uintptr_t>(launch.stream) > 2 &&
         (launch.descriptor->workspace_bytes == 0 ||
          (launch.workspace != nullptr &&
           reinterpret_cast<std::uintptr_t>(launch.workspace) % 256 == 0)) &&
         (launch.descriptor->resident_operand_count == 0 ||
          launch.resident_operands != nullptr) &&
         (launch.descriptor->mutable_state_count == 0 ||
          launch.mutable_state != nullptr);
}

bool launch_quant(CUfunction function, CUdeviceptr input, CUdeviceptr output,
                  CUdeviceptr scale, unsigned groups, CUstream stream,
                  int rows = 1) noexcept {
  std::array<void*, 4> arguments{&scale, &input, &output, &rows};
  return launch_kernel(function, (rows + 31) / 32, groups, 1, 128, 1, 1,
                        2048, stream,
                        arguments.data(), nullptr) == CUDA_SUCCESS;
}

// launch_quant for the admitted act_quant_kernel cubins only (not the FP4
// quant ones): input == output is the in-place form (quant_kv_inplace).
bool launch_act_quant(CUfunction admitted, CUdeviceptr input, CUdeviceptr output,
                      CUdeviceptr scale, unsigned groups, CUstream stream,
                      int rows = 1) noexcept {
  if (decode_twins_enabled()) {
    const int columns = static_cast<int>(groups * 32U);
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const cudaError_t status =
        input == output
            ? mirage_v41_act_quant_inplace(reinterpret_cast<void*>(input),
                                           reinterpret_cast<void*>(scale), rows, columns,
                                           cuda_stream)
            : mirage_v41_act_quant(reinterpret_cast<const void*>(input),
                                   reinterpret_cast<void*>(output),
                                   reinterpret_cast<void*>(scale), rows, columns,
                                   cuda_stream);
    if (status == cudaSuccess) return true;
    if (status != cudaErrorInvalidValue) return false;
  }
  return launch_quant(admitted, input, output, scale, groups, stream, rows);
}

bool launch_gemm(CUfunction function, CUdeviceptr input, CUdeviceptr weight,
                 CUdeviceptr output, CUdeviceptr input_scale,
                 CUdeviceptr weight_scale, unsigned tiles,
                 unsigned shared_bytes, CUstream stream,
                 int tokens = 1) noexcept {
  std::array<void*, 6> arguments{&input, &weight, &output, &input_scale,
                                 &weight_scale, &tokens};
  return launch_kernel(function, tiles, 1, 1, 128, 1, 1, shared_bytes,
                        stream, arguments.data(), nullptr) == CUDA_SUCCESS;
}

// fp8_gemm_kernel__kernel over tiles x 128 columns and K = k. A single token
// runs the bit-exact M=1 twin (cuda/fp8_gemv_m1.cu, zero-tolerance tested
// against these cubins) unless MIRAGE_V41_AOT_FP8_GEMM is set; tokens > 1 and
// any shape or alignment the twin declines (cudaErrorInvalidValue before any
// launch) keep the admitted cubin.
bool launch_fp8_gemm(const ResidentInstance& instance, CUfunction function,
                     CUdeviceptr input, CUdeviceptr weight, CUdeviceptr output,
                     CUdeviceptr input_scale, CUdeviceptr weight_scale,
                     unsigned tiles, std::size_t k, CUstream stream,
                     int tokens = 1) noexcept {
  if (tokens == 1 && !instance.aot_fp8_gemm) {
    const cudaError_t status = mirage_deepseek_v41_fp8_gemv_m1(
        reinterpret_cast<const void*>(input), reinterpret_cast<const void*>(weight),
        reinterpret_cast<void*>(output), reinterpret_cast<const void*>(input_scale),
        reinterpret_cast<const void*>(weight_scale), static_cast<int>(tiles * 128),
        static_cast<int>(k), reinterpret_cast<cudaStream_t>(stream));
    if (status == cudaSuccess) return true;
    if (status != cudaErrorInvalidValue) return false;
  }
  return launch_gemm(function, input, weight, output, input_scale, weight_scale,
                     tiles, 10240, stream, tokens);
}

struct WorkspaceCursor final {
  std::uintptr_t next;
  std::uintptr_t end;

  CUdeviceptr take(std::size_t bytes) noexcept {
    next = (next + 255U) & ~std::uintptr_t{255U};
    if (bytes > end - next) return 0;
    const auto result = next;
    next += bytes;
    return result;
  }
};

bool configure_blas(ResidentInstance& instance, CUstream stream,
                    void* workspace) noexcept {
  const auto workspace_bytes = blas_workspace_for(
      static_cast<std::int64_t>(instance.token_capacity));
  return cublasSetStream(instance.blas, reinterpret_cast<cudaStream_t>(stream)) ==
             CUBLAS_STATUS_SUCCESS &&
         cublasSetWorkspace(instance.blas, workspace, workspace_bytes) ==
             CUBLAS_STATUS_SUCCESS;
}

bool release_blas(ResidentInstance& instance) noexcept {
  return cublasSetStream(instance.blas, nullptr) == CUBLAS_STATUS_SUCCESS &&
         cublasSetWorkspace(instance.blas, nullptr, 0) == CUBLAS_STATUS_SUCCESS;
}

// M11 (opt-in, MIRAGE_V41_DSPARK_MHC_ROWS=1): the DSpark drafter's 5-row mHC projection
// row by row on the decode's one-row twin (mirage_v41_mhc_dot = cuBLAS's n = 1 order),
// instead of one cublasGemmEx at n = 5 (gemmSN_TN, 3 CTAs over 2 MB of fn: ~157 us
// L2-cold). Every drafter row then carries the target decode's mHC bits; the n = 5
// cuBLAS order differs in the last bits (104 of 120 values on random data), so the
// drafts may change at near ties: gate by the replay's acceptance before the default.
bool dspark_mhc_rows_on(const ResidentInstance& instance) noexcept {
  return instance.dspark_mhc_rows && instance.mhc_scratch != 0;
}
bool launch_dspark_mhc_dot_rows(const ResidentInstance& instance, CUdeviceptr function_weight,
                                CUdeviceptr flat, CUdeviceptr mixes, int rows, CUstream stream) noexcept {
  for (int row = 0; row < rows; ++row) {
    if (mirage_v41_mhc_dot(reinterpret_cast<const float*>(function_weight),
                           reinterpret_cast<const float*>(flat) + static_cast<std::size_t>(row) * 20480,
                           reinterpret_cast<float*>(instance.mhc_scratch),
                           reinterpret_cast<float*>(mixes) + static_cast<std::size_t>(row) * 24,
                           reinterpret_cast<unsigned*>(instance.mhc_scratch + mhc_counter_offset),
                           reinterpret_cast<cudaStream_t>(stream)) != cudaSuccess)
      return false;
  }
  return true;
}

// MIRAGE_V41_DSPARK_MHC_SN=1: the same cublasGemmEx(T, N, 24, 5, 20480) call served by its
// twin mirage_v41_mhc_dot_sn (cuda/decode_twins_v41.cu: cuBLAS 13.0.2.14's gemmSN_TN order,
// bit for bit, 48 CTAs instead of 3; gate tests/v41_mhc_sn_test.cu). Drafts are unchanged.
bool dspark_mhc_sn_on(const ResidentInstance& instance) noexcept {
  return instance.dspark_mhc_sn && instance.mhc_sn_scratch != 0;
}
bool launch_dspark_mhc_dot_sn(const ResidentInstance& instance, CUdeviceptr function_weight,
                              CUdeviceptr flat, CUdeviceptr mixes, int rows, CUstream stream) noexcept {
  return mirage_v41_mhc_dot_sn(
             reinterpret_cast<const float*>(function_weight), reinterpret_cast<const float*>(flat), rows,
             reinterpret_cast<float*>(instance.mhc_sn_scratch), reinterpret_cast<float*>(mixes),
             reinterpret_cast<unsigned*>(instance.mhc_sn_scratch + MIRAGE_V41_MHC_SN_COUNTER_OFFSET),
             reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess;
}

// The Sinkhorn split over `rows` rows: the admitted cubin, or its PDL twin
// (MIRAGE_V41_MHC_SPLIT_TWIN=1; cuda/mhc_split_v41.cu: the same instructions, same bits).
bool launch_mhc_split(const ResidentInstance& instance, CUdeviceptr comb, CUdeviceptr base,
                      CUdeviceptr scale, CUdeviceptr mixes, CUdeviceptr post, CUdeviceptr pre,
                      int rows, CUstream stream) noexcept {
  if (mirage_v41_mhc_split_twin_enabled())
    return mirage_v41_mhc_split(reinterpret_cast<float*>(comb), reinterpret_cast<const float*>(base),
                                reinterpret_cast<const float*>(scale), reinterpret_cast<const float*>(mixes),
                                reinterpret_cast<float*>(post), reinterpret_cast<float*>(pre), rows,
                                reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess;
  std::array<void*, 7> split_arguments{&comb, &base, &scale, &mixes, &post, &pre, &rows};
  return launch_kernel(instance.mhc, static_cast<unsigned>(rows), 1, 1, 64, 1, 1, 96, stream,
                       split_arguments.data(), nullptr) == CUDA_SUCCESS;
}

bool launch_mhc(ResidentInstance& instance, CUdeviceptr hidden,
                CUdeviceptr function_weight, CUdeviceptr scale,
                CUdeviceptr base, CUdeviceptr flat, CUdeviceptr mixes,
                CUdeviceptr pre, CUdeviceptr post, CUdeviceptr comb,
                CUstream stream, void* raw_trace = nullptr,
                void* scaled_trace = nullptr, int tokens = 1) noexcept {
  if (!supported_capacity(tokens)) return false;
  int convert_elements = tokens * 20480;
  std::array<void*, 3> convert_arguments{&hidden, &flat, &convert_elements};
  if (launch_kernel(instance.bf16_to_fp32,
                     (convert_elements + 255) / 256, 1, 1, 256, 1, 1, 0,
                     stream, convert_arguments.data(), nullptr) != CUDA_SUCCESS) {
    return false;
  }
  const float alpha = 1.0F, beta = 0.0F;
  if (tokens == 1 && instance.mhc_scratch != 0) {
    if (mirage_v41_mhc_dot(reinterpret_cast<const float*>(function_weight),
                           reinterpret_cast<const float*>(flat),
                           reinterpret_cast<float*>(instance.mhc_scratch),
                           reinterpret_cast<float*>(mixes),
                           reinterpret_cast<unsigned*>(instance.mhc_scratch + mhc_counter_offset),
                           reinterpret_cast<cudaStream_t>(stream)) != cudaSuccess)
      return false;
  } else if (tokens == dspark_block_rows && dspark_mhc_rows_on(instance)) {
    // Only the DSpark drafter's Plans carry capacity 5 (its reused ffn_prepare).
    if (!launch_dspark_mhc_dot_rows(instance, function_weight, flat, mixes, tokens, stream)) return false;
  } else if (tokens == dspark_block_rows && dspark_mhc_sn_on(instance)) {
    if (!launch_dspark_mhc_dot_sn(instance, function_weight, flat, mixes, tokens, stream)) return false;
  } else if (cublasGemmEx(instance.blas, CUBLAS_OP_T, CUBLAS_OP_N, 24, tokens, 20480,
                   &alpha, reinterpret_cast<const void*>(function_weight),
                   CUDA_R_32F, 20480,
                   reinterpret_cast<const void*>(flat), CUDA_R_32F, 20480,
                   &beta, reinterpret_cast<void*>(mixes), CUDA_R_32F, 24,
                   CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT) !=
      CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  int flat_elements = 20480;
  if (raw_trace != nullptr &&
      cuMemcpyDtoHAsync(raw_trace, mixes, tokens * 24 * sizeof(float), stream) !=
          CUDA_SUCCESS) {
    return false;
  }
  std::array<void*, 3> scale_arguments{&flat, &mixes, &flat_elements};
  const CUfunction scale_function =
      tokens == 16 ? instance.c16_scale_mhc : instance.scale_mhc;
  const unsigned int scale_width = tokens == 16 ? 32U :
                                   tokens == 2 ? 256U : 512U;
  const unsigned int scale_height = tokens == 16 ? 16U :
                                    tokens == 2 ? 2U : 1U;
  if (launch_kernel(scale_function, tokens, 1, 1,
                     scale_width, scale_height,
                     1, 0, stream,
                     scale_arguments.data(), nullptr) != CUDA_SUCCESS) {
    return false;
  }
  if (scaled_trace != nullptr &&
      cuMemcpyDtoHAsync(scaled_trace, mixes, tokens * 24 * sizeof(float),
                        stream) !=
          CUDA_SUCCESS) {
    return false;
  }
  return launch_mhc_split(instance, comb, base, scale, mixes, post, pre, tokens, stream);
}

bool launch_hc_pre(CUfunction function, CUdeviceptr hidden, CUdeviceptr pre,
                   CUdeviceptr output, CUstream stream,
                   int tokens = 1) noexcept {
  std::array<void*, 3> arguments{&hidden, &pre, &output};
  return launch_kernel(function, 20, tokens, 1, 256, 1, 1, 0, stream,
                        arguments.data(), nullptr) == CUDA_SUCCESS;
}

bool launch_rmsnorm(ResidentInstance& instance, CUdeviceptr input,
                    CUdeviceptr weight,
                    CUdeviceptr output, int elements,
                    CUstream stream, int tokens = 1) noexcept {
  std::array<void*, 4> arguments{&input, &weight, &output, &elements};
  unsigned int width = 512;
  unsigned int height = 1;
  unsigned int grid = static_cast<unsigned int>(tokens);
  CUfunction function = instance.rmsnorm;
  if (tokens == 16 || tokens == 8) {
    if (tokens == 8 && elements != 128) return false;
    function = instance.c16_rmsnorm;
    width = 32;
    height = elements == 128 ? 8U : 16U;
    grid = (static_cast<unsigned int>(tokens) + height - 1U) / height;
  } else if (tokens == 2) {
    width = 1;
    const auto vectors = static_cast<unsigned int>(elements / 4);
    while (width < 256U && width * 2U <= vectors) width *= 2U;
    height = 2;
    grid = 1;
  }
  return launch_kernel(function, grid, 1, 1, width, height, 1, 0, stream,
                        arguments.data(), nullptr) == CUDA_SUCCESS;
}

bool launch_bf16_gemv(ResidentInstance& instance, CUdeviceptr input,
                      CUdeviceptr weight, CUdeviceptr output, int rows,
                      int columns, int tokens = 1) noexcept {
  const float alpha = 1.0F, beta = 0.0F;
  const auto compute = tokens == 1 ? CUBLAS_COMPUTE_32F_PEDANTIC
                                   : CUBLAS_COMPUTE_32F;
  const auto algorithm = tokens == 1 ? CUBLAS_GEMM_DEFAULT
                                     : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  return cublasGemmEx(instance.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, tokens,
                      columns, &alpha,
                      reinterpret_cast<const void*>(weight), CUDA_R_16BF,
                      columns, reinterpret_cast<const void*>(input),
                      CUDA_R_16BF, columns, &beta,
                      reinterpret_cast<void*>(output), CUDA_R_16BF, rows,
                      compute, algorithm) == CUBLAS_STATUS_SUCCESS;
}

bool launch_bf16_grouped_gemv(ResidentInstance& instance, CUdeviceptr input,
                              CUdeviceptr weight, CUdeviceptr output,
                              int groups, int rows, int columns,
                              int tokens = 1) noexcept {
  const float alpha = 1.0F, beta = 0.0F;
  const int input_leading = tokens == 1 ? columns : groups * columns;
  const int output_leading = tokens == 1 ? rows : groups * rows;
  return cublasGemmStridedBatchedEx(
             instance.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, tokens, columns,
             &alpha, reinterpret_cast<const void*>(weight), CUDA_R_16BF,
             columns, static_cast<long long>(rows) * columns,
             reinterpret_cast<const void*>(input), CUDA_R_16BF,
             input_leading,
             columns, &beta, reinterpret_cast<void*>(output), CUDA_R_16BF,
             output_leading, rows, groups, CUBLAS_COMPUTE_32F,
             CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
}

bool launch_fp32_gemv(ResidentInstance& instance, CUdeviceptr input,
                      CUdeviceptr weight, CUdeviceptr output, int rows,
                      int columns, int tokens = 1) noexcept {
  const float alpha = 1.0F, beta = 0.0F;
  return cublasGemmEx(instance.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, tokens,
                      columns, &alpha,
                      reinterpret_cast<const void*>(weight), CUDA_R_32F,
                      columns, reinterpret_cast<const void*>(input),
                      CUDA_R_32F, columns, &beta,
                      reinterpret_cast<void*>(output), CUDA_R_32F, rows,
                      CUBLAS_COMPUTE_32F_PEDANTIC,
                      CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
}

bool launch_rope(CUfunction function, CUdeviceptr values, CUdeviceptr frequencies,
                 int position, int heads, bool inverse,
                 CUstream stream) noexcept {
  int direction = inverse ? 1 : 0;
  std::array<void*, 5> arguments{
      &values, &frequencies, &position, &heads, &direction};
  return launch_kernel(function, (heads * 32 + 255) / 256, 1, 1,
                        256, 1, 1, 0, stream, arguments.data(), nullptr) ==
         CUDA_SUCCESS;
}

bool launch_base_rope(CUfunction function, CUdeviceptr values, int position,
                      int heads, bool inverse, CUstream stream) noexcept {
  int direction = inverse ? 1 : 0;
  std::array<void*, 4> arguments{&values, &position, &heads, &direction};
  return launch_kernel(function, (heads + 7) / 8, 1, 1, 256, 1, 1, 0,
                        stream, arguments.data(), nullptr) == CUDA_SUCCESS;
}

bool launch_compressor_pool(CUfunction function, CUdeviceptr kv,
                            CUdeviceptr score, CUdeviceptr weight,
                            CUdeviceptr output, CUstream stream) noexcept {
  std::array<void*, 4> arguments{&kv, &score, &weight, &output};
  return launch_kernel(function, 1, 1, 1, 256, 1, 1, 0, stream,
                        arguments.data(), nullptr) == CUDA_SUCCESS;
}

bool launch_full_topk(CUfunction function, int position, int compressed_count,
                      CUdeviceptr output, CUstream stream) noexcept {
  std::array<void*, 3> arguments{&position, &compressed_count, &output};
  const int count = (position == 0 ? 1 : 128) + compressed_count;
  return launch_kernel(function, (count + 255) / 256, 1, 1, 256, 1, 1, 0, stream,
                        arguments.data(), nullptr) == CUDA_SUCCESS;
}

bool launch_c16_topk(CUfunction function, int query_start, int window_count,
                     int compressed_count, int ratio, CUdeviceptr output,
                     CUstream stream) noexcept {
  std::array<void*, 5> arguments{&query_start, &window_count,
                                 &compressed_count, &ratio, &output};
  return launch_kernel(function, 16, 1, 1, 256, 1, 1, 0, stream,
                        arguments.data(), nullptr) == CUDA_SUCCESS;
}

bool launch_c16_candidate_mask(CUfunction function, int query_start, int ratio,
                               int state_rows, CUdeviceptr output,
                               CUstream stream) noexcept {
  std::array<void*, 4> arguments{&query_start, &ratio, &state_rows, &output};
  return state_rows > 0 &&
         launch_kernel(function,
                        (static_cast<unsigned int>(state_rows) + 255U) / 256U,
                        16, 1, 256, 1, 1, 0, stream,
                        arguments.data(), nullptr) == CUDA_SUCCESS;
}

bool launch_index_logits(ResidentInstance& instance, CUdeviceptr index_k,
                         CUdeviceptr query, CUdeviceptr output, int rows,
                         int output_stride) noexcept {
  const float alpha = 1.0F, beta = 0.0F;
  return cublasGemmEx(instance.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, 16, 128,
                      &alpha, reinterpret_cast<const void*>(index_k),
                      CUDA_R_16BF, 128,
                      reinterpret_cast<const void*>(query), CUDA_R_16BF, 128,
                      &beta, reinterpret_cast<void*>(output), CUDA_R_16BF,
                      output_stride,
                      CUBLAS_COMPUTE_32F_PEDANTIC,
                      CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
}

bool launch_index_rope(CUfunction function, CUdeviceptr values,
                       CUdeviceptr frequencies, int position,
                       int heads, CUstream stream) noexcept {
  std::array<void*, 4> arguments{&values, &frequencies, &position, &heads};
  return launch_kernel(function, (heads * 32 + 255) / 256, 1, 1,
                        256, 1, 1, 0, stream,
                        arguments.data(), nullptr) == CUDA_SUCCESS;
}

bool launch_csa2(CUfunction function, CUdeviceptr query, CUdeviceptr kv,
                 CUdeviceptr sink, CUdeviceptr topk, CUdeviceptr output,
                 int kv_tokens, int topk_count, CUstream stream,
                 int queries = 1) noexcept {
  int batch = 1;
  std::array<void*, 9> arguments{&sink, &kv, &output, &query, &topk,
                                 &batch, &queries, &kv_tokens, &topk_count};
  return launch_kernel(function, queries, 1, 1, 256, 1, 1, 86016, stream,
                        arguments.data(), nullptr) == CUDA_SUCCESS;
}

bool launch_engram_math(ResidentInstance& instance, CUdeviceptr input,
                        CUdeviceptr output, CUdeviceptr row_weight,
                        CUdeviceptr row_scale, CUdeviceptr wkv_weight,
                        CUdeviceptr wkv_scale, CUdeviceptr q, CUdeviceptr k,
                        void* workspace, CUstream stream,
                        void* gate_trace = nullptr,
                        void* kv_trace = nullptr,
                        int tokens = 1) noexcept {
  if (tokens != 1 && tokens != 16 &&
      (gate_trace != nullptr || kv_trace != nullptr)) return false;
  const auto base = reinterpret_cast<std::uintptr_t>(workspace);
  WorkspaceCursor cursor{base, base + tokens * engram_workspace};
  CUdeviceptr embed = cursor.take(tokens * 6144 * 2);
  CUdeviceptr input_fp8 = cursor.take(tokens * 6144);
  CUdeviceptr input_scale = cursor.take(tokens * 192);
  CUdeviceptr kv = cursor.take(tokens * 25600 * 2);
  CUdeviceptr gates = cursor.take(tokens * 4 * sizeof(float));
  if (embed == 0 || input_fp8 == 0 || input_scale == 0 || kv == 0 ||
      gates == 0) return false;
  // TP (official ParallelEngramEmbedding): rank 0 holds every row (P1), every
  // other rank contributes the masked +0 rows, and the BF16 all-reduce (world 2:
  // a + b; world 4: the R4 fold, exact with one non-zero) returns value + 0
  // (-0 -> +0) on every rank before the replicated gate math.
  std::array<void*, 3> dequant_arguments{&row_weight, &row_scale, &embed};
  if (instance.local && instance.rank != 0) {
    if (cuMemsetD16Async(embed, 0, static_cast<std::size_t>(tokens) * 6144, stream) !=
        CUDA_SUCCESS) return false;
  } else if (launch_kernel(instance.engram_dequant, 24, tokens, 1, 256, 1, 1, 0,
                            stream, dequant_arguments.data(), nullptr) != CUDA_SUCCESS) {
    return false;
  }
  if (instance.local &&
      !instance.activation.all_reduce_bf16(instance.activation.tensor_parallel_opaque,
                                           reinterpret_cast<const void*>(embed),
                                           reinterpret_cast<void*>(embed),
                                           static_cast<std::size_t>(tokens) * 6144,
                                           stream)) {
    return false;
  }
  if (!launch_quant(instance.engram_quant, embed, input_fp8, input_scale, 192,
                    stream, tokens) ||
      !launch_fp8_gemm(instance, instance.engram_wkv, input_fp8, wkv_weight, kv,
                       input_scale, wkv_scale, 200, 6144, stream, tokens)) {
    return false;
  }
  std::array<void*, 6> gate_arguments{&input, &kv, &q, &k, &gates, &output};
  if (launch_kernel(instance.engram_gate, 4 * tokens, 1, 1,
                     tokens == 16 ? 32U : 128U, 1, 1, 0,
                     stream, gate_arguments.data(), nullptr) != CUDA_SUCCESS) {
    return false;
  }
  return (gate_trace == nullptr ||
          cuMemcpyDtoHAsync(gate_trace, gates,
                            tokens * 4 * sizeof(float), stream) ==
              CUDA_SUCCESS) &&
         (kv_trace == nullptr ||
          cuMemcpyDtoHAsync(kv_trace, kv,
                            tokens * 25'600 * sizeof(std::uint16_t), stream) ==
              CUDA_SUCCESS);
}

// ---- Rank-local TP2 decode (design D1; one token per launch) ---------------
// Each function is the central C1 path restricted to this rank's halves plus
// the official collective, so both ranks reproduce the central arithmetic.
// `local` distinguishes the rank-local Plan (one half per split tensor) from a
// central Plan executed rank-locally (each rank reads its own half).

constexpr auto tp2_invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
constexpr auto tp2_failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
constexpr auto tp2_success = static_cast<std::int32_t>(KernelStatusV1::success);

// Rank 0: this step's tokens into the Engram row service (engram.hash node).
// The look-back is always the session's own: the compressed ids of the (up
// to) three previous positions in state.engram.token_cache (the active slot's
// after a slot switch, the kept history's after a rollback). The service then
// appends when its sequence agrees and restarts otherwise; an empty context
// would let it reuse the tokens it retained, which may belong to another slot,
// session or the history before a rollback.
bool submit_engram_rows(ResidentInstance& instance, std::uint64_t position,
                        std::span<const std::int64_t> tokens, CUdeviceptr token_cache,
                        CUstream stream) noexcept {
  try {
    auto& rows = *instance.activation.engram_rows;
    std::array<std::int32_t, max_tokens> ids{};
    if (tokens.size() > ids.size()) return false;
    for (std::size_t index = 0; index < tokens.size(); ++index)
      ids[index] = static_cast<std::int32_t>(tokens[index]);
    const std::span<const std::int32_t> step(ids.data(), tokens.size());
    if (position == 0) return rows.submit(0, {}, step);
    const auto back = std::min<std::uint64_t>(position, 3);
    std::array<std::int64_t, 3> context{};
    return cuMemcpyDtoHAsync(context.data(),
                             token_cache + (position - back) * sizeof(std::int64_t),
                             back * sizeof(std::int64_t), stream) == CUDA_SUCCESS &&
           cuStreamSynchronize(stream) == CUDA_SUCCESS &&
           rows.submit_compressed(position, std::span(context.data(), back), step);
  } catch (...) {
    return false;
  }
}

// Rank 0: one Engram node's rows from the row service (blocks only while they
// are still being read) into the staging the direct reads used to fill, then
// the admitted dequant / all-reduce / gate math. Rank 1 adds its +0 share in
// launch_engram_math without a row store.
bool fill_engram_rows(ResidentInstance& instance, const ResidentLaunchV1& request,
                      int table_index, CUstream stream) noexcept {
  auto* const host = static_cast<unsigned char*>(instance.engram_host);
  auto* const scales = host + max_tokens * engram_weight_bytes;
  const auto table = static_cast<std::size_t>(table_index);
  const CUdeviceptr rows =
      instance.engram_rows_device + table * max_tokens * (engram_weight_bytes + engram_scale_bytes);
  const auto operand = [&](std::size_t index) {
    return reinterpret_cast<CUdeviceptr>(request.resident_operands[index]);
  };
  try {
    if (!instance.activation.engram_rows->fill(table, request.position, request.tokens,
                                               reinterpret_cast<std::byte*>(host),
                                               reinterpret_cast<std::byte*>(scales)))
      return false;
  } catch (...) {
    return false;
  }
  // The host staging is reused by the next node: complete before returning.
  return cuMemcpyHtoDAsync(rows, host, request.tokens * engram_weight_bytes, stream) ==
             CUDA_SUCCESS &&
         cuMemcpyHtoDAsync(rows + max_tokens * engram_weight_bytes, scales,
                           request.tokens * engram_scale_bytes, stream) == CUDA_SUCCESS &&
         launch_engram_math(instance, reinterpret_cast<CUdeviceptr>(request.inputs[0]),
                            reinterpret_cast<CUdeviceptr>(request.outputs[0]), rows,
                            rows + max_tokens * engram_weight_bytes, operand(0), operand(1),
                            operand(2), operand(3), request.workspace, stream, nullptr,
                            nullptr, static_cast<int>(request.tokens)) &&
         cuStreamSynchronize(stream) == CUDA_SUCCESS;
}

// ParallelEmbedding: this rank's vocab rows [part * rank, part * (rank + 1))
// (other tokens +0), then the BF16 all-reduce of the four HC copies (value + 0
// + ..., as the official sum; at world 4 the R4 fold, exact with one non-zero).
std::int32_t launch_embedding_local(ResidentInstance& instance,
                                  const ResidentLaunchV1& request,
                                  CUstream stream) noexcept {
  const std::lock_guard lock(instance.submission);
  std::int64_t token{};
  CUdeviceptr input = reinterpret_cast<CUdeviceptr>(request.inputs[0]);
  if (cuMemcpyDtoHAsync(&token, input, sizeof(token), stream) != CUDA_SUCCESS ||
      cuStreamSynchronize(stream) != CUDA_SUCCESS || token < 0 || token >= 129280) {
    return tp2_invalid;
  }
  const auto part = tp_vocab_part(instance.world);
  long long begin = static_cast<long long>(instance.rank * part);
  long long count = static_cast<long long>(part);
  CUdeviceptr weight = reinterpret_cast<CUdeviceptr>(request.resident_operands[0]);
  CUdeviceptr hidden_output = reinterpret_cast<CUdeviceptr>(request.outputs[0]);
  CUdeviceptr pre_output = reinterpret_cast<CUdeviceptr>(request.outputs[1]);
  std::array<void*, 6> arguments{&input, &weight, &begin, &count, &hidden_output,
                                 &pre_output};
  const auto& activation = instance.activation;
  return launch_kernel(instance.tp2_embedding, 80, 1, 1, 256, 1, 1, 0, stream,
                        arguments.data(), nullptr) == CUDA_SUCCESS &&
                 activation.all_reduce_bf16(activation.tensor_parallel_opaque,
                                            reinterpret_cast<const void*>(hidden_output),
                                            reinterpret_cast<void*>(hidden_output),
                                            4 * hidden, stream)
             ? tp2_success
             : tp2_failure;
}

// ParallelHead: FP32 logits of this rank's vocab part written in place at
// rank * part of the [1, 129280] output (part = 64,640 / 32,320 at world 2 /
// 4), then the FP32 all-gather. Each row equals the rank's ParallelHead
// cuBLAS call (cublasGemmEx(T, N, part, 1, 5120, FP32 W, FP32 x,
// COMPUTE_32F_PEDANTIC); rows are independent): the gemvx twin on the
// checkpoint's BF16 rows (their FP32 widening) and the BF16 final norm (at
// part 32,320 the gemvx order is gated by v41_gemvx_storage_twins_test).
std::int32_t launch_lm_head_local(ResidentInstance& instance, const ResidentLaunchV1& request,
                                CUstream stream) noexcept {
  const std::lock_guard lock(instance.submission);
  const auto part = tp_vocab_part(instance.world);
  const std::size_t begin = instance.rank * part;
  auto* logits = static_cast<float*>(request.outputs[0]);
  bool launched{};
  if (instance.world == 4) {
    // torch's F.linear(x.float(), W) on the FP32 quarter: cublasGemmEx(T, N,
    // 32320, rows, 5120) with a 32 MiB workspace. rows = 1 (the target's
    // decode): the one-row call in place at logits + begin, row-invariant by
    // construction. rows = 5 (the DSpark drafter's block, M3c; tokens is E,
    // the node's capacity is its row count): one batched GEMM into this rank's
    // chunk of a temporary [world][rows][part] layout inside the logits buffer
    // (column j of the column-major result = row j, ldc = part), the in-place
    // all-gather of the chunks, one copy of the gathered block into the cuBLAS
    // region (free once the GEMM has run), then one 2D copy per rank into the
    // logits rows (drafts are not bit-gated; the one-row path is unchanged).
    const std::size_t rows = dspark_glue_node(*request.descriptor)
                                 ? static_cast<std::size_t>(dspark_block_rows)
                                 : request.tokens;
    if (rows != 1 && rows != static_cast<std::size_t>(dspark_block_rows)) return tp2_invalid;
    // D2 shared head: the target's decode row on the in-house BF16 kernel (the
    // span head runs it too: span rows == decode rows by construction), then the
    // all-gather below. The drafter's 5-row head keeps cuBLAS (drafts are not gated).
    if (const auto* shared = instance.activation.shared_head.get();
        rows == 1 && !dspark_glue_node(*request.descriptor) && shared != nullptr && shared->bf16_quarter != nullptr) {
      launched = mirage_v41_lm_head_bf16(request.inputs[0], shared->bf16_quarter, logits + begin,
                                         static_cast<int>(part), static_cast<int>(hidden),
                                         reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess;
      const auto& gather = instance.activation;
      return launched && gather.all_gather_fp32(gather.tensor_parallel_opaque, logits + begin, logits, part, stream)
                 ? tp2_success
                 : tp2_failure;
    }
    const float alpha = 1.0F, beta = 0.0F;
    auto* workspace = static_cast<std::byte*>(request.workspace);
    CUdeviceptr input = reinterpret_cast<CUdeviceptr>(request.inputs[0]);
    CUdeviceptr input_fp32 = reinterpret_cast<CUdeviceptr>(workspace + tp4_lm_head_blas_workspace);
    auto* staging = reinterpret_cast<float*>(workspace);  // the cuBLAS region, after the GEMM
    // M11: the drafter's consumers of these logits (its five markov.i steps,
    // mirage_v41_dspark_markov_local) read only this rank's vocab quarter of each row,
    // logits[i][begin, begin + part): the batched GEMM writes its column j straight into
    // row j's quarter (ldc = the row length) and the other quarters are left unwritten,
    // with no all-gather or copies. Same GEMM call and bits as the chunk layout below
    // (only ldc differs); MIRAGE_V41_DSPARK_HEAD_GATHER=1 restores the full rows.
    const bool quarter_rows = rows != 1 && !instance.dspark_head_gather;
    float* chunk = rows == 1 || quarter_rows ? logits + begin : logits + instance.rank * rows * part;
    const int chunk_ld = quarter_rows ? 129280 : static_cast<int>(part);
    int elements = static_cast<int>(hidden * rows);
    std::array<void*, 3> convert_arguments{&input, &input_fp32, &elements};
    launched =
        cublasSetStream(instance.blas, reinterpret_cast<cudaStream_t>(stream)) == CUBLAS_STATUS_SUCCESS &&
        cublasSetWorkspace(instance.blas, workspace, tp4_lm_head_blas_workspace) == CUBLAS_STATUS_SUCCESS &&
        launch_kernel(instance.bf16_to_fp32, (elements + 255) / 256, 1, 1, 256, 1, 1, 0, stream,
                      convert_arguments.data(), nullptr) == CUDA_SUCCESS &&
        cublasGemmEx(instance.blas, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(part),
                     static_cast<int>(rows), static_cast<int>(hidden), &alpha,
                     request.resident_operands[0], CUDA_R_32F, static_cast<int>(hidden),
                     reinterpret_cast<void*>(input_fp32), CUDA_R_32F, static_cast<int>(hidden), &beta,
                     chunk, CUDA_R_32F, chunk_ld, CUBLAS_COMPUTE_32F_PEDANTIC,
                     CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
    launched = release_blas(instance) && launched;
    if (quarter_rows) return launched ? tp2_success : tp2_failure;
    if (rows != 1) {
      const auto& activation = instance.activation;
      const std::size_t gathered_bytes = instance.world * rows * part * sizeof(float);
      launched = launched &&
                 activation.all_gather_fp32(activation.tensor_parallel_opaque, chunk, logits,
                                            rows * part, stream) &&
                 cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(staging),
                                   reinterpret_cast<CUdeviceptr>(logits), gathered_bytes,
                                   stream) == CUDA_SUCCESS;
      for (std::uint32_t source = 0; launched && source < instance.world; ++source) {
        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.srcDevice = reinterpret_cast<CUdeviceptr>(staging + source * rows * part);
        copy.srcPitch = part * sizeof(float);
        copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.dstDevice = reinterpret_cast<CUdeviceptr>(logits + source * part);
        copy.dstPitch = 129280U * sizeof(float);
        copy.WidthInBytes = part * sizeof(float);
        copy.Height = rows;
        launched = cuMemcpy2DAsync(&copy, stream) == CUDA_SUCCESS;
      }
      return launched ? tp2_success : tp2_failure;
    }
  } else {
    launched =
        mirage_v41_lm_head_bf16(request.inputs[0], request.resident_operands[0], logits + begin,
                                static_cast<int>(part), static_cast<int>(hidden),
                                reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess;
  }
  const auto& activation = instance.activation;
  return launched &&
                 activation.all_gather_fp32(activation.tensor_parallel_opaque,
                                            logits + begin, logits, part, stream)
             ? tp2_success
             : tp2_failure;
}

// One rank's attention: replicated mHC, projections, KV, compressor rows and
// index keys as the central C1 path; this rank's 64 / world heads (32 / 16),
// 8 / world wo_a groups (4 / 2) and wo_b K slice (4,096 / 2,048). The Indexer,
// top-k, attention list and sparse attention of every position are V4's
// decode-layer helper (decode_layer_v41.h) around the official BF16 all-reduce
// of this rank's Indexer partial scores (32 / world index heads); then the
// all-reduce of the wo_b partials (world 2: BF16, the exact two-rank sum;
// world 4: FP32 R4, then BF16, as RowParallelLinear).
std::int32_t launch_attention_local(ResidentInstance& instance,
                                  const ResidentLaunchV1& request,
                                  CUstream stream) noexcept {
  const auto* descriptor = request.descriptor;
  const char* kernel = descriptor->kernel_id;
  const LocalKernel local_id = local_kernel(kernel);
  if (local_id.world != instance.world) return tp2_invalid;
  const TpShard shard = tp_shard(instance.world);
  const int heads = static_cast<int>(shard.heads);
  const int index_heads = static_cast<int>(shard.index_heads);
  const bool full = local_id.kind == LocalKind::full;
  const bool reuse = local_id.kind == LocalKind::reuse;
  const bool reindex = local_id.kind == LocalKind::reindex;
  const bool sparse = full || reuse || reindex;
  // Index sources (layers 2/8/14/20 and 24/28/32/36).
  const bool index_source = full || reindex;
  if (!sparse && local_id.kind != LocalKind::window) return tp2_invalid;
  const int layer = attention_layer(*descriptor);
  const bool ratio1 = sparse && layer >= 20;
  const bool ratio1_full = full && ratio1;
  const std::uint64_t position = request.position;
  if (layer < 0 || position >= instance.max_positions ||
      position > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
    return tp2_invalid;
  const int pos = static_cast<int>(position);
  // An index source scores only when it selects: c = min((p + 1) / ratio, rows)
  // > 512 visible compressed rows (below, top-k takes every row).
  const bool scoring = index_source &&
                       std::min<std::uint64_t>((position + 1) / (ratio1 ? 1U : 2U),
                                               instance.max_positions / (ratio1 ? 1U : 2U)) >
                           512;
  const auto at = attention_operands(full, ratio1_full, reindex);
  const auto operand = [&](std::size_t index) {
    return reinterpret_cast<CUdeviceptr>(request.resident_operands[index]);
  };
  const auto state = [&](std::size_t index) {
    return reinterpret_cast<CUdeviceptr>(request.mutable_state[index]);
  };
  const auto& activation = instance.activation;
  const std::lock_guard lock(instance.submission);
  if (!configure_blas(instance, stream, request.workspace)) return tp2_failure;
  const auto base = reinterpret_cast<std::uintptr_t>(request.workspace);
  WorkspaceCursor cursor{
      base + blas_workspace_for(static_cast<std::int64_t>(instance.token_capacity)),
      base + descriptor->workspace_bytes};
  const CUdeviceptr flat = cursor.take(20480 * 4);
  const CUdeviceptr mixes = cursor.take(24 * 4);
  const CUdeviceptr post = cursor.take(4 * 4);
  const CUdeviceptr comb = cursor.take(4 * 4 * 4);
  const CUdeviceptr attention_input = cursor.take(hidden * 2);
  const CUdeviceptr attention_norm = cursor.take(hidden * 2);
  const CUdeviceptr input_fp8 = cursor.take(hidden);
  const CUdeviceptr input_scale = cursor.take(160);
  const CUdeviceptr q_a = cursor.take(1280 * 2);
  const CUdeviceptr q_norm = cursor.take(1280 * 2);
  const CUdeviceptr q_fp8 = cursor.take(1280);
  const CUdeviceptr q_scale = cursor.take(40);
  const CUdeviceptr q = cursor.take(16384 * 2);
  const CUdeviceptr attended = cursor.take(16384 * 2);
  const CUdeviceptr o_lora = cursor.take(4096 * 2);
  const CUdeviceptr o_fp8 = cursor.take(4096);
  const CUdeviceptr o_scale = cursor.take(128);
  const CUdeviceptr partial = cursor.take(hidden * 2);
  // World 4: the widened wo_b partial for the FP32 all-reduce.
  const CUdeviceptr partial32 = instance.world == 4 ? cursor.take(hidden * 4) : 0;
  const CUdeviceptr kv_scale = cursor.take(16);
  const CUdeviceptr compressor_input = full ? cursor.take(hidden * 4) : 0;
  const CUdeviceptr compressed_scale = full ? cursor.take(32) : 0;
  const CUdeviceptr index_scale = full ? cursor.take(4) : 0;
  const CUdeviceptr index_query = scoring ? cursor.take(2048 * 2) : 0;
  const CUdeviceptr index_query_scale = scoring ? cursor.take(16 * 4) : 0;
  const CUdeviceptr index_weights = scoring ? cursor.take(16 * 2) : 0;
  const CUdeviceptr decode_workspace = cursor.take(instance.decode_workspace_bytes);
  bool ok = flat != 0 && mixes != 0 && post != 0 && comb != 0 && attention_input != 0 &&
            attention_norm != 0 && input_fp8 != 0 && input_scale != 0 && q_a != 0 &&
            q_norm != 0 && q_fp8 != 0 && q_scale != 0 && q != 0 && attended != 0 &&
            o_lora != 0 && o_fp8 != 0 && o_scale != 0 && partial != 0 && kv_scale != 0 &&
            (instance.world != 4 || partial32 != 0) &&
            (!full || (compressor_input != 0 && compressed_scale != 0 && index_scale != 0)) &&
            (!scoring || (index_query != 0 && index_query_scale != 0 && index_weights != 0)) &&
            decode_workspace != 0;
  const CUdeviceptr hidden_input = reinterpret_cast<CUdeviceptr>(request.inputs[0]);
  const CUdeviceptr previous_pre = reinterpret_cast<CUdeviceptr>(request.inputs[1]);
  const CUdeviceptr attention_hidden = reinterpret_cast<CUdeviceptr>(request.outputs[0]);
  const CUdeviceptr attention_pre = reinterpret_cast<CUdeviceptr>(request.outputs[1]);
  const CUdeviceptr window_state = state(0);
  const CUdeviceptr kv_slot = window_state + position % 128 * 512 * 2;
  ok = ok &&
       launch_mhc(instance, hidden_input, operand(0), operand(1), operand(2), flat, mixes,
                  attention_pre, post, comb, stream) &&
       launch_hc_pre(instance.hc_pre, hidden_input, previous_pre, attention_input, stream) &&
       launch_rmsnorm(instance, attention_input, operand(3), attention_norm, hidden, stream) &&
       launch_act_quant(instance.quant_hidden, attention_norm, input_fp8, input_scale, 160,
                    stream) &&
       launch_fp8_gemm(instance, instance.q_a, input_fp8, operand(4), q_a, input_scale,
                       operand(5), 10, hidden, stream) &&
       launch_rmsnorm(instance, q_a, operand(6), q_norm, 1280, stream) &&
       launch_act_quant(instance.quant_q_lora, q_norm, q_fp8, q_scale, 40, stream) &&
       launch_fp8_gemm(instance, instance.q_b, q_fp8, operand(at.wq_b), q, q_scale,
                       operand(at.wq_b_scale), static_cast<unsigned>(heads * 4), 1280, stream) &&
       launch_fp8_gemm(instance, instance.kv, input_fp8, operand(at.wkv), kv_slot,
                       input_scale, operand(at.wkv_scale), 4, hidden, stream) &&
       launch_rmsnorm(instance, kv_slot, operand(at.kv_norm), kv_slot, 512, stream) &&
       (sparse ? launch_rope(instance.rope, q, operand(at.rope), pos, heads, false, stream)
               : launch_base_rope(instance.base_rope, q, pos, heads, false, stream)) &&
       (sparse ? launch_rope(instance.rope, kv_slot, operand(at.rope), pos, 1, false, stream)
               : launch_base_rope(instance.base_rope, kv_slot, pos, 1, false, stream)) &&
       launch_act_quant(instance.quant_kv_inplace, kv_slot, kv_slot, kv_scale, 16, stream);
  // A scoring index source: this rank's 32 / world index heads (after the
  // index RoPE and the FP4 simulation) and the raw weights_proj output (2^-6 is
  // applied by the helper). The Plan holds every rank's heads (S5): rank r's
  // share (H = 32 / world heads) is the contiguous slice of wq_b rows
  // [128 H r, 128 H (r + 1)), scale rows [4 H r, 4 H (r + 1)) and weights_proj
  // rows [H r, H (r + 1)).
  if (ok && scoring) {
    const CUdeviceptr share = instance.rank;
    const auto h = static_cast<CUdeviceptr>(index_heads);
    ok = launch_fp8_gemm(instance, instance.index_q, q_fp8,
                         operand(at.index_wq_b) + share * h * 128 * 1280, index_query, q_scale,
                         operand(at.index_wq_b_scale) + share * h * 4 * 40,
                         static_cast<unsigned>(index_heads), 1280, stream) &&
         launch_index_rope(instance.index_rope, index_query, operand(at.rope), pos, index_heads,
                           stream) &&
         launch_quant(instance.quant_index_k_inplace, index_query, index_query,
                      index_query_scale, 4, stream, index_heads) &&
         launch_bf16_gemv(instance, attention_norm,
                          operand(at.weights_proj) + share * h * hidden * 2, index_weights,
                          index_heads, hidden);
  }
  // kv sources: the compressed KV row and index-K row of a completed group
  // (ratio 1: every position; ratio 2: odd positions, from the tails).
  if (ok && ratio1_full) {
    const CUdeviceptr compressed_state = state(1);
    const CUdeviceptr index_state = state(2);
    const CUdeviceptr compressed_row = compressed_state + position * 512 * 2;
    const CUdeviceptr index_row = index_state + position * 128 * 2;
    ok = ok &&
         launch_bf16_gemv(instance, attention_norm, operand(at.compressor_wkv),
                          compressed_row, 512, hidden) &&
         launch_rmsnorm(instance, compressed_row, operand(at.compressor_norm),
                        compressed_row, 512, stream) &&
         launch_bf16_gemv(instance, compressed_row, operand(at.indexer_wk), index_row,
                          128, 512) &&
         launch_rmsnorm(instance, index_row, operand(at.indexer_k_norm), index_row, 128,
                        stream) &&
         launch_index_rope(instance.index_rope, index_row, operand(at.rope), pos, 1,
                           stream) &&
         launch_quant(instance.quant_index_k_inplace, index_row, index_row, index_scale,
                      4, stream) &&
         launch_rope(instance.rope, compressed_row, operand(at.rope), pos, 1, false,
                     stream) &&
         launch_quant(instance.quant_compressed_kv_inplace, compressed_row,
                      compressed_row, compressed_scale, 32, stream);
  } else if (ok && full) {
    const CUdeviceptr compressed_state = state(1);
    const CUdeviceptr index_state = state(2);
    const CUdeviceptr compressor_kv = state(3);
    const CUdeviceptr compressor_score = state(4);
    CUdeviceptr compressor_source = attention_norm;
    CUdeviceptr compressor_target = compressor_input;
    int elements = static_cast<int>(hidden);
    const int tail_slot = pos % 2;
    std::array<void*, 3> convert_arguments{&compressor_source, &compressor_target,
                                           &elements};
    ok = launch_kernel(instance.bf16_to_fp32, 20, 1, 1, 256, 1, 1, 0, stream,
                        convert_arguments.data(), nullptr) == CUDA_SUCCESS &&
         launch_fp32_gemv(instance, compressor_input, operand(at.compressor_wkv),
                          compressor_kv + static_cast<CUdeviceptr>(tail_slot) * 512 * 4,
                          512, hidden) &&
         launch_fp32_gemv(instance, compressor_input, operand(at.compressor_wgate),
                          compressor_score +
                              static_cast<CUdeviceptr>(tail_slot) * 512 * 4,
                          512, hidden);
    if (ok && pos % 2 == 1) {
      const int rope_position = pos - 1;
      const CUdeviceptr compressed_row =
          compressed_state + static_cast<CUdeviceptr>(pos / 2) * 512 * 2;
      const CUdeviceptr index_row =
          index_state + static_cast<CUdeviceptr>(pos / 2) * 128 * 2;
      ok = launch_compressor_pool(instance.compressor_pool_norm, compressor_kv,
                                  compressor_score, operand(at.compressor_norm),
                                  compressed_row, stream) &&
           launch_bf16_gemv(instance, compressed_row, operand(at.indexer_wk), index_row,
                            128, 512) &&
           launch_rmsnorm(instance, index_row, operand(at.indexer_k_norm), index_row,
                          128, stream) &&
           launch_index_rope(instance.index_rope, index_row, operand(at.rope),
                             rope_position, 1, stream) &&
           launch_quant(instance.quant_index_k_inplace, index_row, index_row,
                        index_scale, 4, stream) &&
           launch_rope(instance.rope, compressed_row, operand(at.rope), rope_position,
                       1, false, stream) &&
           launch_quant(instance.quant_compressed_kv_inplace, compressed_row,
                        compressed_row, compressed_scale, 32, stream);
    }
  }
  // One layer's official decode step: this rank's Indexer partial scores, the
  // BF16 all-reduce (count 0 while every compressed row is selected), then
  // candidates (layer 20), top-k, the attention list and the CSA2 twin.
  if (ok) {
    MirageV41DecodeLayer step{};
    step.world = static_cast<int>(instance.world);
    step.layer = layer;
    step.position = static_cast<long long>(position);
    step.max_positions = static_cast<long long>(instance.max_positions);
    step.window_kv = reinterpret_cast<const void*>(window_state);
    step.compressed_kv = sparse ? reinterpret_cast<const void*>(state(1)) : nullptr;
    step.index_k = full ? reinterpret_cast<const void*>(state(2))
                 : reindex ? reinterpret_cast<const void*>(state(3))
                           : nullptr;
    step.index_q = scoring ? reinterpret_cast<const void*>(index_query) : nullptr;
    step.index_weights = scoring ? reinterpret_cast<const void*>(index_weights) : nullptr;
    step.topk = full ? reinterpret_cast<void*>(state(ratio1_full ? 3 : 5))
              : sparse ? reinterpret_cast<void*>(state(2))
                       : nullptr;
    step.candidates = ratio1_full || reindex ? reinterpret_cast<void*>(state(4)) : nullptr;
    step.q = reinterpret_cast<const void*>(q);
    step.sink = reinterpret_cast<const void*>(operand(at.sink));
    step.out = reinterpret_cast<void*>(attended);
    step.workspace = reinterpret_cast<void*>(decode_workspace);
    step.workspace_bytes = instance.decode_workspace_bytes;
    void* scores{};
    long long count{};
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    ok = mirage_v41_decode_layer_scores(&step, &scores, &count, cuda_stream) == cudaSuccess &&
         (count == 0 ||
          activation.all_reduce_bf16(activation.tensor_parallel_opaque, scores, scores,
                                     static_cast<std::size_t>(count), stream)) &&
         mirage_v41_decode_layer_attend(&step, cuda_stream) == cudaSuccess;
  }
  const auto o_rows = static_cast<std::size_t>(shard.o_rows());  // wo_b's K slice
  const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  ok = ok &&
       (sparse ? launch_rope(instance.rope, attended, operand(at.rope), pos, heads, true, stream)
               : launch_base_rope(instance.base_rope, attended, pos, heads, true, stream)) &&
       // o_fp8 reserves 4096 bytes; these heads * 16 temporary scales expire at WO-A.
       mirage_v41_attention_input_quant_heads(reinterpret_cast<void*>(attended),
           reinterpret_cast<void*>(o_fp8), 1, heads,
           static_cast<std::uint32_t>(activation.attention_profile), cuda_stream) == cudaSuccess &&
       mirage_v41_wo_a_fp8_groups(reinterpret_cast<const void*>(attended),
                                  reinterpret_cast<const void*>(operand(at.wo_a)),
                                  reinterpret_cast<const void*>(operand(at.wo_a_scale)),
                                  reinterpret_cast<void*>(o_lora), static_cast<int>(shard.groups),
                                  cuda_stream) == cudaSuccess &&
       launch_act_quant(instance.quant_o_lora, o_lora, o_fp8, o_scale,
                        static_cast<unsigned>(o_rows / 32), stream) &&
       // The admitted wo_b cubin bakes K = 4,096: world 4 (K = 2,048) runs the
       // M = 1 twin only (no cubin of that shape is admitted; aot/tp4_shapes.md).
       (instance.world == 2
            ? launch_fp8_gemm(instance, instance.wo_b, o_fp8, operand(at.wo_b), partial, o_scale,
                              operand(at.wo_b_scale), 40, o_rows, stream)
            : !instance.aot_fp8_gemm &&
                  mirage_deepseek_v41_fp8_gemv_m1(
                      reinterpret_cast<const void*>(o_fp8),
                      reinterpret_cast<const void*>(operand(at.wo_b)),
                      reinterpret_cast<void*>(partial), reinterpret_cast<const void*>(o_scale),
                      reinterpret_cast<const void*>(operand(at.wo_b_scale)),
                      static_cast<int>(hidden), static_cast<int>(o_rows), cuda_stream) ==
                      cudaSuccess);
  // wo_b is row-split: the official FP32 all-reduce of the BF16 partials, then
  // BF16. Two ranks make that one rounding of the exact sum (24 >= 2 * 8 + 2
  // bits), i.e. exactly NCCL's BF16 sum and the central sum_bf16_pair; four
  // ranks do not (three FP32 roundings), so world 4 widens, runs the FP32 R4
  // all-reduce and narrows.
  CUdeviceptr attention_output = attention_input;
  // MIRAGE_V41_COLLECTIVE_TIMING=1: GPU time of the one-token wo_b all-reduce,
  // including any wait for the peer, read at the next call (the runtime has
  // drained the stream at a routed node by then); no synchronization added.
  struct WoBTiming {
    bool on{[] {
      const char* value = std::getenv("MIRAGE_V41_COLLECTIVE_TIMING");
      return value != nullptr && value[0] == '1' && value[1] == '\0';
    }()};
    CUevent begin{}, end{};
    bool pending{};
    double total_ms{};
    unsigned long long samples{};
  };
  static thread_local WoBTiming wob;
  const bool wob_timed = wob.on && request.tokens == 1 &&
      (wob.begin != nullptr || (cuEventCreate(&wob.begin, CU_EVENT_DEFAULT) == CUDA_SUCCESS &&
                                cuEventCreate(&wob.end, CU_EVENT_DEFAULT) == CUDA_SUCCESS));
  if (wob_timed) {
    float ms{};
    if (wob.pending && cuEventQuery(wob.end) == CUDA_SUCCESS &&
        cuEventElapsedTime(&ms, wob.begin, wob.end) == CUDA_SUCCESS) {
      wob.total_ms += ms;
      if (++wob.samples % 2560 == 0)
        std::fprintf(stderr, "[v41-collective-timing] wo_b_bf16_allreduce samples=%llu mean_ms=%.6f\n",
                     wob.samples, wob.total_ms / static_cast<double>(wob.samples));
    }
    wob.pending = false;
    static_cast<void>(cuEventRecord(wob.begin, reinterpret_cast<CUstream>(stream)));
  }
  if (instance.world == 2) {
    ok = ok && activation.all_reduce_bf16(activation.tensor_parallel_opaque,
                                          reinterpret_cast<const void*>(partial),
                                          reinterpret_cast<void*>(attention_output), hidden,
                                          stream);
  } else {
    auto* partial_fp32 = reinterpret_cast<float*>(partial32);
    ok = ok &&
         mirage_v41_bf16_widen(reinterpret_cast<const void*>(partial), partial_fp32,
                               static_cast<long long>(hidden), cuda_stream) == cudaSuccess &&
         activation.all_reduce_fp32(activation.tensor_parallel_opaque, partial_fp32, partial_fp32,
                                    hidden, stream) &&
         mirage_v41_fp32_narrow(partial_fp32, reinterpret_cast<void*>(attention_output),
                                static_cast<long long>(hidden), cuda_stream) == cudaSuccess;
  }
  if (wob_timed)
    wob.pending = cuEventRecord(wob.end, reinterpret_cast<CUstream>(stream)) == CUDA_SUCCESS;
  if (ok) {
    CUdeviceptr residual_argument = hidden_input;
    CUdeviceptr post_argument = post;
    CUdeviceptr comb_argument = comb;
    CUdeviceptr output_argument = attention_hidden;
    std::array<void*, 5> post_arguments{&attention_output, &residual_argument,
                                        &post_argument, &comb_argument, &output_argument};
    ok = launch_kernel(instance.hc_post, 80, 1, 1, 256, 1, 1, 0, stream,
                        post_arguments.data(), nullptr) == CUDA_SUCCESS;
  }
  ok = release_blas(instance) && ok;
  return ok ? tp2_success : tp2_failure;
}

// DSpark drafter nodes (module M3b): launch_dspark.
#include "plugin_dspark_launch_v41.inc"

std::int32_t launch_resident(void* opaque,
                             const ResidentLaunchV1* request) noexcept {
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto incompatible =
      static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  auto* instance = static_cast<ResidentInstance*>(opaque);
  if (instance == nullptr || request == nullptr || request->descriptor == nullptr)
    return invalid;
  if (!validate_resident(request->descriptor, nullptr)) return incompatible;
  // The drafter's nodes: tokens is E (window rows), not a token capacity.
  const auto dspark = dspark_kind(request->descriptor->kernel_id);
  if (dspark == DsparkKind::none && !launch_shape(*request)) return invalid;
  CUcontext current{};
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      current != instance->activation.expected_context) return failure;
  const auto stream = static_cast<CUstream>(request->stream);
  if (dspark != DsparkKind::none) return launch_dspark(*instance, *request, dspark, stream);
  const auto op = operation(*request->descriptor);
  // The drafter's glue nodes (capacity 5) run their 5 buffer rows; tokens is E.
  const bool drafter_glue = dspark_glue_node(*request->descriptor);
  const int tokens = drafter_glue ? static_cast<int>(dspark_block_rows)
                                  : static_cast<int>(request->tokens);
  if (instance->local) {
    // Rank-local execution: one token per launch (the drafter's 5-row glue
    // apart); the ops without a split (Engram hash, FFN, final norm, greedy)
    // run replicated below.
    if (tokens != 1 && !drafter_glue) return invalid;
    if (op == ResidentOperation::embedding)
      return launch_embedding_local(*instance, *request, stream);
    if (op == ResidentOperation::attention)
      return launch_attention_local(*instance, *request, stream);
    if (op == ResidentOperation::lm_head)
      return launch_lm_head_local(*instance, *request, stream);
  }
  if (op == ResidentOperation::embedding) {
    const std::lock_guard lock(instance->submission);
    std::array<std::int64_t, max_tokens> token_ids{};
    if (cuMemcpyDtoHAsync(token_ids.data(),
                         reinterpret_cast<CUdeviceptr>(request->inputs[0]),
                         request->tokens * sizeof(token_ids[0]), stream) !=
            CUDA_SUCCESS ||
        cuStreamSynchronize(stream) != CUDA_SUCCESS ||
        std::any_of(token_ids.begin(), token_ids.begin() + tokens,
                    [](const auto token) { return token < 0 || token >= 129280; })) {
      return invalid;
    }
    CUdeviceptr input = reinterpret_cast<CUdeviceptr>(request->inputs[0]);
    CUdeviceptr weight =
        reinterpret_cast<CUdeviceptr>(request->resident_operands[0]);
    CUdeviceptr hidden_output =
        reinterpret_cast<CUdeviceptr>(request->outputs[0]);
    CUdeviceptr pre_output =
        reinterpret_cast<CUdeviceptr>(request->outputs[1]);
    std::array<void*, 4> arguments{
        &input, &weight, &hidden_output, &pre_output};
    return launch_kernel(instance->embedding, 80, tokens, 1, 256, 1, 1, 0,
                          stream, arguments.data(), nullptr) == CUDA_SUCCESS
               ? static_cast<std::int32_t>(KernelStatusV1::success)
               : failure;
  }
  if (op == ResidentOperation::engram_hash) {
    if (request->position > static_cast<std::uint64_t>(
                                std::numeric_limits<int>::max()) ||
        request->position + request->tokens > static_cast<std::uint64_t>(
                                                  request->descriptor
                                                      ->mutable_state[0]
                                                      .shape[0])) {
      return invalid;
    }
    const std::lock_guard lock(instance->submission);
    auto* const host = static_cast<unsigned char*>(instance->engram_host);
    auto* const token_ids = reinterpret_cast<std::int64_t*>(
        host + max_tokens *
                   (engram_weight_bytes + engram_scale_bytes +
                    engram_hash_bytes));
    CUdeviceptr input = reinterpret_cast<CUdeviceptr>(request->inputs[0]);
    if (cuMemcpyDtoHAsync(token_ids, input,
                         request->tokens * sizeof(*token_ids), stream) !=
            CUDA_SUCCESS ||
        cuStreamSynchronize(stream) != CUDA_SUCCESS ||
        std::any_of(token_ids, token_ids + tokens, [](const auto token) {
          return token < 0 || token >= 129280;
        })) {
      return invalid;
    }
    const auto operand = [&](std::size_t index) {
      return reinterpret_cast<CUdeviceptr>(request->resident_operands[index]);
    };
    CUdeviceptr cache =
        reinterpret_cast<CUdeviceptr>(request->mutable_state[0]);
    const auto base = reinterpret_cast<CUdeviceptr>(request->workspace);
    CUdeviceptr mask = base;
    CUdeviceptr hashes = base + 256;
    int start = static_cast<int>(request->position), count = tokens;
    std::int64_t pad = 2;
    CUdeviceptr token_map = operand(0), primes = operand(1), offsets = operand(2),
                multipliers = operand(3);
    std::array<void*, 6> update_arguments{
        &input, &mask, &token_map, &cache, &start, &count};
    std::array<void*, 8> hash_arguments{
        &cache, &primes, &offsets, &multipliers, &pad, &start, &count, &hashes};
    if (cuMemsetD8Async(mask, 1, request->tokens, stream) != CUDA_SUCCESS ||
        launch_kernel(instance->engram_update_cache, 1, 1, 1, 32, 1, 1, 0,
                       stream, update_arguments.data(), nullptr) != CUDA_SUCCESS) {
      return failure;
    }
    if (instance->local) {
      // No GPU hash in TP: rank 0's Engram row service hashes on the CPU and
      // starts this step's row reads now (they overlap layer 0); every rank
      // keep state.engram.token_cache (above), the look-back store.
      return instance->rank != 0 ||
                     submit_engram_rows(*instance, request->position,
                                        {token_ids, request->tokens}, cache, stream)
                 ? static_cast<std::int32_t>(KernelStatusV1::success)
                 : failure;
    }
    if (launch_kernel(instance->engram_hash, tokens, 2, 1, 32, 1, 1, 0,
                       stream, hash_arguments.data(), nullptr) != CUDA_SUCCESS) {
      return failure;
    }
    if (instance->activation.engram_hash_trace != nullptr &&
        cuMemcpyDtoHAsync(instance->activation.engram_hash_trace, hashes,
                         request->tokens * 2 * engram_hash_bytes, stream) !=
            CUDA_SUCCESS) return failure;
    for (int token = 0; token < tokens; ++token) {
      if (cuMemcpyDtoDAsync(
              reinterpret_cast<CUdeviceptr>(request->outputs[0]) +
                  token * engram_hash_bytes,
              hashes + (token * 2) * engram_hash_bytes,
              engram_hash_bytes, stream) != CUDA_SUCCESS ||
          (request->descriptor->output_count == 2 &&
           cuMemcpyDtoDAsync(
               reinterpret_cast<CUdeviceptr>(request->outputs[1]) +
                   token * engram_hash_bytes,
               hashes + (token * 2 + 1) * engram_hash_bytes,
               engram_hash_bytes, stream) != CUDA_SUCCESS)) {
        return failure;
      }
    }
    return static_cast<std::int32_t>(KernelStatusV1::success);
  }
  if (op == ResidentOperation::streamed_engram) {
    const int table_index = engram_table_index(*request->descriptor);
    if (table_index < 0) return invalid;
    const auto operand_at = [&](std::size_t index) {
      return reinterpret_cast<CUdeviceptr>(request->resident_operands[index]);
    };
    if (instance->local && instance->rank != 0) {
      // No row store on this rank: its +0 share enters the all-reduce.
      const std::lock_guard lock(instance->submission);
      return launch_engram_math(
                 *instance, reinterpret_cast<CUdeviceptr>(request->inputs[0]),
                 reinterpret_cast<CUdeviceptr>(request->outputs[0]), 0, 0,
                 operand_at(0), operand_at(1), operand_at(2), operand_at(3),
                 request->workspace, stream, nullptr, nullptr, tokens)
                 ? static_cast<std::int32_t>(KernelStatusV1::success)
                 : failure;
    }
    if (instance->local) {
      const std::lock_guard lock(instance->submission);
      return fill_engram_rows(*instance, *request, table_index, stream)
                 ? static_cast<std::int32_t>(KernelStatusV1::success)
                 : failure;
    }
    const auto& table = instance->activation.engram_tables[
        static_cast<std::size_t>(table_index)];
    const std::lock_guard lock(instance->submission);
    auto* const host = static_cast<unsigned char*>(instance->engram_host);
    auto* const hashes = reinterpret_cast<std::int64_t*>(
        host + max_tokens * (engram_weight_bytes + engram_scale_bytes));
    const auto device_hashes =
        reinterpret_cast<CUdeviceptr>(request->inputs[1]);
    const auto active_hash_bytes = request->tokens * engram_hash_bytes;
    if (cuMemcpyDtoHAsync(hashes, device_hashes, active_hash_bytes, stream) !=
            CUDA_SUCCESS ||
        cuStreamSynchronize(stream) != CUDA_SUCCESS) {
      return failure;
    }
    const auto active_rows = request->tokens * engram_rows;
    for (std::size_t index = 0; index < active_rows; ++index) {
      if (hashes[index] < 0 ||
          static_cast<std::uint64_t>(hashes[index]) >= table.rows) {
        return invalid;
      }
    }
    const auto cache_index = static_cast<std::size_t>(table_index);
    const bool cache_hit = instance->cached_engram_valid[cache_index] &&
                           instance->cached_engram_tokens[cache_index] ==
                               request->tokens &&
                           std::equal(hashes, hashes + active_rows,
                                      instance->cached_engram_rows[cache_index].begin());
    if (cache_hit && table.stats) {
      table.stats->demand_hits.fetch_add(
          1, std::memory_order_relaxed);
    }
    if (!cache_hit) {
      for (std::size_t index = 0; index < active_rows; ++index) {
        const auto row = static_cast<std::uint64_t>(hashes[index]);
        if (!pread_exact(table.weight_fd,
                         host + index * engram_weight_row_bytes,
                         engram_weight_row_bytes,
                         table.weight_offset + row * engram_weight_row_bytes) ||
            !pread_exact(table.scale_fd,
                         host + max_tokens * engram_weight_bytes +
                             index * engram_scale_row_bytes,
                         engram_scale_row_bytes,
                         table.scale_offset + row * engram_scale_row_bytes)) {
          return failure;
        }
        if (table.stats) {
          table.stats->read_calls.fetch_add(
              2, std::memory_order_relaxed);
          table.stats->read_bytes.fetch_add(
              engram_weight_row_bytes + engram_scale_row_bytes,
              std::memory_order_relaxed);
        }
      }
      const auto table_bytes =
          max_tokens * (engram_weight_bytes + engram_scale_bytes);
      const auto cached_rows = instance->engram_rows_device +
                               cache_index * table_bytes;
      if (cuMemcpyHtoDAsync(cached_rows, host,
                            request->tokens * engram_weight_bytes,
                            stream) != CUDA_SUCCESS ||
          cuMemcpyHtoDAsync(cached_rows + max_tokens * engram_weight_bytes,
                            host + max_tokens * engram_weight_bytes,
                            request->tokens * engram_scale_bytes,
                            stream) != CUDA_SUCCESS) {
        return failure;
      }
    }
    const auto operand = [&](std::size_t index) {
      return reinterpret_cast<CUdeviceptr>(request->resident_operands[index]);
    };
    const auto table_bytes =
        max_tokens * (engram_weight_bytes + engram_scale_bytes);
    const CUdeviceptr cached_rows =
        instance->engram_rows_device + cache_index * table_bytes;
    const bool ok = launch_engram_math(
        *instance, reinterpret_cast<CUdeviceptr>(request->inputs[0]),
        reinterpret_cast<CUdeviceptr>(request->outputs[0]),
        cached_rows, cached_rows + max_tokens * engram_weight_bytes, operand(0),
        operand(1), operand(2), operand(3), request->workspace, stream,
        (tokens == 1 || tokens == 16)
            ? instance->activation.engram_gate_trace[cache_index]
            : nullptr,
        (tokens == 1 || tokens == 16)
            ? instance->activation.engram_kv_trace[cache_index]
            : nullptr,
        tokens);
    // ponytail: one synchronized slot per immutable table is sufficient for the
    // one-session gate; add per-session slots only when concurrency requires it.
    if (!ok || cuStreamSynchronize(stream) != CUDA_SUCCESS) return failure;
    if (!cache_hit) {
      std::copy(hashes, hashes + active_rows,
                instance->cached_engram_rows[cache_index].begin());
      instance->cached_engram_tokens[cache_index] = request->tokens;
      instance->cached_engram_valid[cache_index] = true;
    }
    return static_cast<std::int32_t>(KernelStatusV1::success);
  }
  if (op == ResidentOperation::engram) {
    if (request->position != 0) return invalid;
    const std::lock_guard lock(instance->submission);
    const auto operand = [&](std::size_t index) {
      return reinterpret_cast<CUdeviceptr>(request->resident_operands[index]);
    };
    return launch_engram_math(
               *instance, reinterpret_cast<CUdeviceptr>(request->inputs[0]),
               reinterpret_cast<CUdeviceptr>(request->outputs[0]), operand(0),
               operand(1), operand(2), operand(3), operand(4), operand(5),
               request->workspace, stream, nullptr, nullptr, tokens)
               ? static_cast<std::int32_t>(KernelStatusV1::success)
               : failure;
  }
  if (op == ResidentOperation::attention) {
    const bool generic_full =
        same(request->descriptor->kernel_id, generic_full_attention_id);
    const bool generic_reuse =
        same(request->descriptor->kernel_id, generic_reuse_attention_id);
    const bool generic_reindex =
        same(request->descriptor->kernel_id, generic_reindex_attention_id);
    const bool generic = generic_full || generic_reuse || generic_reindex;
    const bool full = generic_full ||
                      same(request->descriptor->kernel_id, full_attention_id);
    const bool reuse = generic_reuse ||
                       same(request->descriptor->kernel_id, reuse_attention_id);
    const bool reindex = generic_reindex ||
                         same(request->descriptor->kernel_id,
                              reindex_attention_id);
    const int layer = attention_layer(*request->descriptor);
    const bool ratio1 = generic && layer >= 20;
    const bool ratio1_full = generic_full && ratio1;
    const bool sparse = full || reuse || reindex;
    const auto prefill_window = prefill16_window(request->position);
    if ((tokens == 2 && request->position != 0) ||
        (tokens == 16 && prefill_window.rows == 0) ||
        request->position > static_cast<std::uint64_t>(
                                std::numeric_limits<int>::max()) ||
        (generic && ratio1 && request->position > 512) ||
        (generic && sparse && !ratio1 && request->position > 1023) ||
        (!generic && (full || reuse) && request->position > 1) ||
        (!generic && reindex && request->position != 0))
      return invalid;
    const std::uint64_t model_position =
        reindex && !generic ? 512 : request->position;
    const bool c16 = tokens == 16;
    const bool first_ratio1_boundary =
        generic && ratio1 && tokens == 1 && request->position == 512;
    const bool needs_score_buffers =
        reindex || (ratio1_full && first_ratio1_boundary);
    if (c16 && instance->activation.layer_attention_kv_trace != nullptr &&
        static_cast<std::size_t>(prefill_window.rows) +
                (sparse ? (request->position + 16) / (ratio1 ? 1 : 2) : 0) >
            instance->activation.layer_attention_kv_trace_rows)
      return invalid;
    const bool trace_c2 =
        tokens == 2 && layer >= 0 && static_cast<std::size_t>(layer) <
                          instance->activation.layer_trace_count;
    const std::lock_guard lock(instance->submission);
    auto* const workspace = request->workspace;
    if (!configure_blas(*instance, stream, workspace)) return failure;
    const auto base = reinterpret_cast<std::uintptr_t>(workspace);
    WorkspaceCursor cursor{
        base + blas_workspace_for(
                   static_cast<std::int64_t>(instance->token_capacity)),
        base + request->descriptor->workspace_bytes};
    const CUdeviceptr flat = cursor.take(tokens * 20480 * 4);
    const CUdeviceptr mixes = cursor.take(tokens * 24 * 4);
    const CUdeviceptr post = cursor.take(tokens * 4 * 4);
    const CUdeviceptr comb = cursor.take(tokens * 4 * 4 * 4);
    const CUdeviceptr attention_input = cursor.take(tokens * hidden * 2);
    const CUdeviceptr attention_norm = cursor.take(tokens * hidden * 2);
    const CUdeviceptr input_fp8 = cursor.take(tokens * hidden);
    const CUdeviceptr input_scale = cursor.take(tokens * 160);
    const CUdeviceptr q_a = cursor.take(tokens * 1280 * 2);
    const CUdeviceptr q_norm = cursor.take(tokens * 1280 * 2);
    const CUdeviceptr q_fp8 = cursor.take(tokens * 1280);
    const CUdeviceptr q_scale = cursor.take(tokens * 40);
    std::array<CUdeviceptr, 2> q{cursor.take(tokens * 16384 * 2),
                                 cursor.take(tokens * 16384 * 2)};
    std::array<CUdeviceptr, 2> attended{
        cursor.take(tokens * 16384 * 2), cursor.take(tokens * 16384 * 2)};
    std::array<CUdeviceptr, 2> o_lora{
        cursor.take(tokens * 4096 * 2), cursor.take(tokens * 4096 * 2)};
    std::array<CUdeviceptr, 2> o_fp8{cursor.take(tokens * 4096),
                                     cursor.take(tokens * 4096)};
    std::array<CUdeviceptr, 2> o_scale{cursor.take(tokens * 128),
                                      cursor.take(tokens * 128)};
    std::array<CUdeviceptr, 2> partial{
        cursor.take(tokens * hidden * 2), cursor.take(tokens * hidden * 2)};
    const CUdeviceptr kv_scale = cursor.take(tokens * 16);
    const std::size_t prefill2_width =
        2U + (sparse ? (ratio1 ? 2U : 1U) : 0U);
    // All C16 history/top-k storage reuses the expired MHC `flat` allocation.
    // Its first write follows launch_mhc's final read on the same stream.
    // The measured Plan budget remains an upper bound, including at ring wrap.
    const CUdeviceptr topk = c16
        ? flat
        : cursor.take((tokens == 2 ? 2U * prefill2_width
                                     : sparse ? 640U : 129U) *
                      sizeof(std::int32_t));
    CUdeviceptr compressor_input = full ? cursor.take(tokens * hidden * 4) : 0;
    const CUdeviceptr compressor_kv_batch =
        (tokens == 2 || tokens == 16) && full && !ratio1
            ? cursor.take(tokens * 512 * 4)
            : 0;
    const CUdeviceptr compressor_score_batch =
        (tokens == 2 || tokens == 16) && full && !ratio1
            ? cursor.take(tokens * 512 * 4)
            : 0;
    const CUdeviceptr compressed_scale = full ? cursor.take(tokens * 32) : 0;
    const CUdeviceptr index_scale = full ? cursor.take(tokens * 4) : 0;
    std::array<CUdeviceptr, 2> index_query{
        needs_score_buffers ? cursor.take(tokens * 2048 * 2) : 0,
        needs_score_buffers ? cursor.take(tokens * 2048 * 2) : 0};
    std::array<CUdeviceptr, 2> index_query_scale{
        needs_score_buffers ? cursor.take(tokens * 16 * 4) : 0,
        needs_score_buffers ? cursor.take(tokens * 16 * 4) : 0};
    std::array<CUdeviceptr, 2> index_weights{
        needs_score_buffers ? cursor.take(tokens * 16 * 2) : 0,
        needs_score_buffers ? cursor.take(tokens * 16 * 2) : 0};
    std::array<CUdeviceptr, 2> index_logits{
        needs_score_buffers ? cursor.take(tokens * 16 * 513 * 2) : 0,
        needs_score_buffers ? cursor.take(tokens * 16 * 513 * 2) : 0};
    const CUdeviceptr index_score =
        needs_score_buffers ? cursor.take(tokens * 513 * 2) : 0;
    const CUdeviceptr combined_kv = c16 ? flat + prefill16_topk_bytes
        : !sparse ? 0
        : cursor.take((tokens == 2 ? prefill2_width
                                  : (reindex || first_ratio1_boundary)
                                        ? 641U : 640U) * 512 * 2);
    bool ok = topk != 0 && (!sparse || combined_kv != 0);
    const auto operand = [&](std::size_t index) {
      return reinterpret_cast<CUdeviceptr>(request->resident_operands[index]);
    };
    const auto score_index_513 = [&](std::size_t query_base,
                                     std::size_t weights_base,
                                     std::size_t rope_index,
                                     CUdeviceptr index_k) {
      bool scored = index_k != 0 && index_score != 0;
      for (std::size_t rank = 0; rank < 2; ++rank)
        scored = scored && index_query[rank] != 0 &&
                 index_query_scale[rank] != 0 &&
                 index_weights[rank] != 0 && index_logits[rank] != 0;
      for (std::size_t rank = 0; scored && rank < 2; ++rank) {
        scored = launch_fp8_gemm(*instance, instance->index_q, q_fp8,
                                 operand(query_base + rank * 2),
                                 index_query[rank], q_scale,
                                 operand(query_base + rank * 2 + 1),
                                 16, 1280, stream) &&
                 launch_index_rope(instance->index_rope, index_query[rank],
                                   operand(rope_index),
                                   static_cast<int>(model_position), 16,
                                   stream) &&
                 launch_quant(instance->quant_index_k_inplace,
                              index_query[rank], index_query[rank],
                              index_query_scale[rank], 4, stream, 16) &&
                 launch_bf16_gemv(*instance, attention_norm,
                                   operand(weights_base + rank),
                                   index_weights[rank], 16, hidden);
        std::array<void*, 1> scale_arguments{&index_weights[rank]};
        scored = scored &&
                 launch_kernel(instance->scale_index_weights, 1, 1, 1,
                                32, 1, 1, 0, stream,
                                scale_arguments.data(), nullptr) == CUDA_SUCCESS;
      }
      // The Oracle's full 513-column GEMM is bit-identical when split 512+1.
      // Keep the output stride 513 here; a later Plan can reuse the same
      // scoring loop with bounded logits storage and a wider score buffer.
      for (int start = 0; scored && start < 513; start += 512) {
        int width = std::min(512, 513 - start);
        for (std::size_t rank = 0; scored && rank < 2; ++rank)
          scored = launch_index_logits(
              *instance, index_k + static_cast<CUdeviceptr>(start) * 128 * 2,
              index_query[rank], index_logits[rank], width, 513);
        CUdeviceptr score_argument = index_score +
                                     static_cast<CUdeviceptr>(start) * 2;
        int stride = 513;
        std::array<void*, 7> reduce_arguments{
            &index_logits[0], &index_logits[1], &index_weights[0],
            &index_weights[1], &score_argument, &width, &stride};
        scored = scored &&
                 launch_kernel(instance->reduce_index_scores,
                                (width + 255) / 256, 1, 1, 256, 1, 1,
                                0, stream, reduce_arguments.data(), nullptr) ==
                     CUDA_SUCCESS;
      }
      return scored;
    };
    const CUdeviceptr hidden_input =
        reinterpret_cast<CUdeviceptr>(request->inputs[0]);
    const CUdeviceptr previous_pre =
        reinterpret_cast<CUdeviceptr>(request->inputs[1]);
    const CUdeviceptr attention_pre =
        reinterpret_cast<CUdeviceptr>(request->outputs[1]);
    const CUdeviceptr window_state =
        reinterpret_cast<CUdeviceptr>(request->mutable_state[0]);
    const CUdeviceptr kv_slot =
        tokens == 1 ? window_state + model_position % 128 * 512 * 2
        : c16 ? combined_kv + prefill_window.history_rows * 512 * 2
                       : window_state;
    const CUdeviceptr attention_hidden =
        reinterpret_cast<CUdeviceptr>(request->outputs[0]);
    const auto trace_mhc = [layer, tokens](void* base) -> void* {
      return base == nullptr || layer < 0 ||
                     (tokens != 1 && tokens != 2 && tokens != 16)
                 ? nullptr
                 : static_cast<std::byte*>(base) +
                       static_cast<std::size_t>(layer) * tokens * 24 *
                           sizeof(float);
    };
    ok = ok && launch_mhc(*instance, hidden_input, operand(0), operand(1),
                          operand(2), flat, mixes, attention_pre, post, comb,
                          stream,
                          trace_mhc(instance->activation.layer_attention_raw_mixes_trace),
                          trace_mhc(instance->activation.layer_attention_mixes_trace),
                          tokens);
    if (ok && c16 && prefill_window.history_rows != 0) {
      const int first_slot = prefill_window.history_start % 128;
      const int first_rows = std::min(prefill_window.history_rows, 128 - first_slot);
      ok = cuMemcpyDtoDAsync(combined_kv, window_state + first_slot * 512 * 2,
                             first_rows * 512 * 2, stream) == CUDA_SUCCESS;
      if (ok && first_rows < prefill_window.history_rows)
        ok = cuMemcpyDtoDAsync(combined_kv + first_rows * 512 * 2, window_state,
                               (prefill_window.history_rows - first_rows) * 512 * 2,
                               stream) == CUDA_SUCCESS;
    }
    ok = ok && launch_hc_pre(instance->hc_pre, hidden_input, previous_pre,
                       attention_input, stream, tokens) &&
         launch_rmsnorm(*instance, attention_input, operand(3),
                        attention_norm, hidden, stream, tokens) &&
         launch_act_quant(instance->quant_hidden, attention_norm, input_fp8,
                      input_scale, 160, stream, tokens) &&
         launch_fp8_gemm(*instance, instance->q_a, input_fp8, operand(4), q_a,
                         input_scale, operand(5), 10, hidden, stream, tokens) &&
         launch_rmsnorm(*instance, q_a, operand(6), q_norm, 1280,
                        stream, tokens) &&
         launch_act_quant(instance->quant_q_lora, q_norm, q_fp8, q_scale, 40,
                      stream, tokens) &&
         launch_fp8_gemm(*instance, instance->q_b, q_fp8, operand(7), q[0],
                         q_scale, operand(8), 128, 1280, stream, tokens) &&
         launch_fp8_gemm(*instance, instance->q_b, q_fp8, operand(9), q[1],
                         q_scale, operand(10), 128, 1280, stream, tokens) &&
         launch_fp8_gemm(*instance, instance->kv, input_fp8, operand(11),
                         kv_slot, input_scale, operand(12), 4, hidden, stream,
                         tokens) &&
         launch_rmsnorm(*instance, kv_slot, operand(13), kv_slot,
                        512, stream, tokens);
    if (ok) {
      for (std::size_t rank = 0; ok && rank < 2; ++rank) {
        for (int token = 0; ok && token < tokens; ++token) {
          if (sparse) {
            const std::size_t rope_operand =
                full ? (ratio1_full ? 32U : 33U) : reindex ? 28U : 22U;
            ok = launch_rope(instance->rope,
                             q[rank] + token * 16384 * 2,
                             operand(rope_operand),
                             static_cast<int>(model_position) + token, 32,
                             false, stream);
          } else {
            ok = launch_base_rope(instance->base_rope,
                                  q[rank] + token * 16384 * 2,
                                  static_cast<int>(model_position) + token,
                                  32, false, stream);
          }
        }
      }
      for (int token = 0; ok && token < tokens; ++token) {
        if (sparse) {
          const std::size_t rope_operand =
              full ? (ratio1_full ? 32U : 33U) : reindex ? 28U : 22U;
          ok = launch_rope(instance->rope, kv_slot + token * 512 * 2,
                           operand(rope_operand),
                           static_cast<int>(model_position) + token, 1, false,
                           stream);
        } else {
          ok = launch_base_rope(instance->base_rope,
                                kv_slot + token * 512 * 2,
                                static_cast<int>(model_position) + token, 1,
                                false, stream);
        }
      }
    }
    ok = ok && launch_act_quant(instance->quant_kv_inplace, kv_slot, kv_slot,
                            kv_scale, 16, stream, tokens);
    if (ok && c16) {
      // Aligned C16 never straddles a 128-row ring's physical end. Readers
      // use the staged chronological union, so committing these slots is safe.
      ok = cuMemcpyDtoDAsync(window_state + (request->position % 128) * 512 * 2,
                             kv_slot, 16 * 512 * 2, stream) == CUDA_SUCCESS;
    }
    CUdeviceptr attention_kv = kv_slot;
    int kv_tokens = 1, topk_count = 1;
    if (ok && tokens == 16) {
      const int query_start = static_cast<int>(request->position);
      const int window_tokens = prefill_window.rows;
      const int compressed_count =
          sparse ? (query_start + tokens) / (ratio1 ? 1 : 2) : 0;
      const int appended_compressed =
          sparse ? (ratio1 ? tokens : tokens / 2) : 0;
      const int compressed_start =
          sparse ? (ratio1 ? query_start : query_start / 2) : 0;
      const int ratio = sparse ? (ratio1 ? 1 : 2) : 0;
      const int width = prefill_window.indices + compressed_count;
      if (sparse) {
        const CUdeviceptr compressed_state =
            reinterpret_cast<CUdeviceptr>(request->mutable_state[1]);
        const CUdeviceptr index_topk = reinterpret_cast<CUdeviceptr>(
            request->mutable_state[full ? (ratio1_full ? 3 : 5) : 2]);
        if (full && ratio1_full) {
          const CUdeviceptr index_state =
              reinterpret_cast<CUdeviceptr>(request->mutable_state[2]);
          const CUdeviceptr candidates =
              reinterpret_cast<CUdeviceptr>(request->mutable_state[4]);
          const auto state_rows = static_cast<int>(
              request->descriptor->mutable_state[1].shape[0]);
          const CUdeviceptr compressed_batch =
              compressed_state + compressed_start * 512 * 2;
          const CUdeviceptr index_batch =
              index_state + compressed_start * 128 * 2;
          ok = launch_bf16_gemv(*instance, attention_norm, operand(23),
                                compressed_batch, 512, hidden, tokens) &&
               launch_rmsnorm(*instance, compressed_batch, operand(22),
                              compressed_batch, 512, stream, tokens) &&
               launch_bf16_gemv(*instance, compressed_batch, operand(30),
                                index_batch, 128, 512, tokens) &&
               launch_rmsnorm(*instance, index_batch, operand(31),
                              index_batch, 128, stream, tokens);
          for (int token = 0; ok && token < tokens; ++token) {
            ok = launch_index_rope(instance->index_rope,
                                   index_batch + token * 128 * 2,
                                   operand(32), query_start + token, 1,
                                   stream) &&
                 launch_rope(instance->rope,
                             compressed_batch + token * 512 * 2,
                             operand(32), query_start + token, 1, false,
                             stream);
          }
          ok = ok &&
               launch_quant(instance->quant_index_k_inplace, index_batch,
                            index_batch, index_scale, 4, stream, tokens) &&
               launch_quant(instance->quant_compressed_kv_inplace,
                            compressed_batch, compressed_batch,
                            compressed_scale, 32, stream, tokens) &&
               launch_c16_candidate_mask(instance->c16_candidate_mask,
                                         query_start, ratio, state_rows,
                                         candidates, stream);
        } else if (full) {
          const CUdeviceptr index_state =
              reinterpret_cast<CUdeviceptr>(request->mutable_state[2]);
          const CUdeviceptr compressed_batch =
              compressed_state + compressed_start * 512 * 2;
          const CUdeviceptr index_batch =
              index_state + compressed_start * 128 * 2;
          int elements = tokens * static_cast<int>(hidden);
          CUdeviceptr source = attention_norm;
          std::array<void*, 3> convert_arguments{
              &source, &compressor_input, &elements};
          ok = compressor_kv_batch != 0 && compressor_score_batch != 0 &&
               launch_kernel(instance->bf16_to_fp32,
                              (elements + 255) / 256, 1, 1, 256, 1, 1, 0,
                              stream, convert_arguments.data(), nullptr) ==
                   CUDA_SUCCESS &&
               launch_fp32_gemv(*instance, compressor_input, operand(23),
                                compressor_kv_batch, 512, hidden, tokens) &&
               launch_fp32_gemv(*instance, compressor_input, operand(24),
                                compressor_score_batch, 512, hidden, tokens);
          for (int pair = 0; ok && pair < appended_compressed; ++pair) {
            ok = launch_compressor_pool(
                instance->compressor_pool_norm,
                compressor_kv_batch + pair * 2 * 512 * sizeof(float),
                compressor_score_batch + pair * 2 * 512 * sizeof(float),
                operand(22), compressed_batch + pair * 512 * 2, stream);
          }
          ok = ok &&
               launch_bf16_gemv(*instance, compressed_batch, operand(31),
                                index_batch, 128, 512,
                                appended_compressed) &&
               launch_rmsnorm(*instance, index_batch, operand(32),
                              index_batch, 128, stream,
                              appended_compressed);
          for (int row = 0; ok && row < appended_compressed; ++row) {
            const int position = query_start + row * 2;
            ok = launch_index_rope(instance->index_rope,
                                   index_batch + row * 128 * 2,
                                   operand(33), position, 1, stream) &&
                 launch_rope(instance->rope,
                             compressed_batch + row * 512 * 2,
                             operand(33), position, 1, false, stream);
          }
          ok = ok &&
               launch_quant(instance->quant_index_k_inplace, index_batch,
                            index_batch, index_scale, 4, stream,
                            appended_compressed) &&
               launch_quant(instance->quant_compressed_kv_inplace,
                            compressed_batch, compressed_batch,
                            compressed_scale, 32, stream,
                            appended_compressed);
        }
        ok = ok && launch_c16_topk(instance->c16_causal_topk,
                                   query_start, window_tokens,
                                   compressed_count, ratio, topk, stream);
        if (ok && (full || reindex)) {
          for (int token = 0; ok && token < tokens; ++token) {
            ok = cuMemsetD32Async(index_topk + token * 512 * 4, ~0U, 512,
                                  stream) == CUDA_SUCCESS &&
                 cuMemcpyDtoDAsync(
                     index_topk + token * 512 * 4,
                     topk + (token * width + prefill_window.indices) *
                                sizeof(std::int32_t),
                     static_cast<std::size_t>(compressed_count) *
                         sizeof(std::int32_t),
                     stream) == CUDA_SUCCESS;
          }
        }
        ok = ok && cuMemcpyDtoDAsync(combined_kv +
                                   static_cast<CUdeviceptr>(window_tokens) *
                                       512 * 2,
                               compressed_state,
                               static_cast<std::size_t>(compressed_count) *
                                   512 * 2,
                               stream) == CUDA_SUCCESS;
        attention_kv = combined_kv;
      } else {
        ok = launch_c16_topk(instance->c16_causal_topk, query_start,
                             window_tokens, 0, 0, topk, stream);
        attention_kv = combined_kv;
      }
      kv_tokens = window_tokens + compressed_count;
      topk_count = width;
    } else if (ok && tokens == 2) {
      int compressed_count = sparse ? (ratio1 ? 2 : 1) : 0;
      const int width = 2 + compressed_count;
      if (sparse) {
        const CUdeviceptr compressed_state =
            reinterpret_cast<CUdeviceptr>(request->mutable_state[1]);
        const CUdeviceptr index_topk = reinterpret_cast<CUdeviceptr>(
            request->mutable_state[full ? (ratio1_full ? 3 : 5) : 2]);
        if (full && ratio1_full) {
          const CUdeviceptr index_state =
              reinterpret_cast<CUdeviceptr>(request->mutable_state[2]);
          const CUdeviceptr candidates =
              reinterpret_cast<CUdeviceptr>(request->mutable_state[4]);
          const auto state_rows = static_cast<std::size_t>(
              request->descriptor->mutable_state[1].shape[0]);
          ok = launch_bf16_gemv(*instance, attention_norm, operand(23),
                                 compressed_state, 512, hidden, tokens);
          if (ok && trace_c2 &&
              instance->activation
                      .layer_attention_compressor_pre_norm_trace != nullptr) {
            ok = cuMemcpyDtoHAsync(
                     static_cast<std::byte*>(
                         instance->activation
                             .layer_attention_compressor_pre_norm_trace) +
                         static_cast<std::size_t>(layer) * tokens * 512 *
                             sizeof(std::uint16_t),
                     compressed_state,
                     tokens * 512 * sizeof(std::uint16_t), stream) ==
                 CUDA_SUCCESS;
          }
          ok = ok && launch_rmsnorm(*instance, compressed_state,
                                    operand(22), compressed_state, 512,
                                    stream, tokens);
          if (ok && trace_c2 &&
              instance->activation.layer_attention_compressor_norm_trace !=
                  nullptr) {
            ok = cuMemcpyDtoHAsync(
                     static_cast<std::byte*>(
                         instance->activation
                             .layer_attention_compressor_norm_trace) +
                         static_cast<std::size_t>(layer) * tokens * 512 *
                             sizeof(std::uint16_t),
                     compressed_state,
                     tokens * 512 * sizeof(std::uint16_t), stream) ==
                 CUDA_SUCCESS;
          }
          ok = ok &&
               launch_bf16_gemv(*instance, compressed_state, operand(30),
                                 index_state, 128, 512, tokens) &&
               launch_rmsnorm(*instance, index_state, operand(31),
                              index_state, 128, stream, tokens);
          for (int token = 0; ok && token < tokens; ++token) {
            ok = launch_index_rope(
                     instance->index_rope,
                     index_state + token * 128 * 2, operand(32), token, 1,
                     stream) &&
                 launch_rope(instance->rope,
                             compressed_state + token * 512 * 2,
                             operand(32), token, 1, false, stream);
          }
          ok = ok &&
               launch_quant(instance->quant_index_k_inplace, index_state,
                            index_state, index_scale, 4, stream, tokens) &&
               launch_quant(instance->quant_compressed_kv_inplace,
                            compressed_state, compressed_state,
                            compressed_scale, 32, stream, tokens) &&
               cuMemsetD8Async(candidates, 0, 2 * state_rows, stream) ==
                   CUDA_SUCCESS &&
               cuMemsetD8Async(candidates, 1, 2, stream) == CUDA_SUCCESS &&
               cuMemsetD8Async(candidates + state_rows, 1, 2, stream) ==
                   CUDA_SUCCESS;
        } else if (full) {
          const CUdeviceptr index_state =
              reinterpret_cast<CUdeviceptr>(request->mutable_state[2]);
          int elements = tokens * static_cast<int>(hidden);
          CUdeviceptr source = attention_norm;
          std::array<void*, 3> convert_arguments{
              &source, &compressor_input, &elements};
          ok = compressor_kv_batch != 0 && compressor_score_batch != 0 &&
               launch_kernel(instance->bf16_to_fp32,
                              (elements + 255) / 256, 1, 1, 256, 1, 1, 0,
                              stream, convert_arguments.data(), nullptr) ==
                   CUDA_SUCCESS &&
               launch_fp32_gemv(*instance, compressor_input, operand(23),
                                 compressor_kv_batch, 512, hidden, tokens) &&
               launch_fp32_gemv(*instance, compressor_input, operand(24),
                                 compressor_score_batch, 512, hidden, tokens) &&
               launch_compressor_pool(instance->compressor_pool_norm,
                                      compressor_kv_batch,
                                      compressor_score_batch, operand(22),
                                      compressed_state, stream) &&
               launch_bf16_gemv(*instance, compressed_state, operand(31),
                                 index_state, 128, 512) &&
               launch_rmsnorm(*instance, index_state, operand(32),
                              index_state, 128, stream) &&
               launch_index_rope(instance->index_rope, index_state,
                                 operand(33), 0, 1, stream) &&
               launch_quant(instance->quant_index_k_inplace, index_state,
                            index_state, index_scale, 4, stream) &&
               launch_rope(instance->rope, compressed_state, operand(33),
                           0, 1, false, stream) &&
               launch_quant(instance->quant_compressed_kv_inplace,
                            compressed_state, compressed_state,
                            compressed_scale, 32, stream);
        }
        CUdeviceptr topk_argument = topk;
        std::array<void*, 2> topk_arguments{&compressed_count, &topk_argument};
        ok = ok &&
             launch_kernel(instance->prefill2_topk, 2, 1, 1, 32, 1, 1, 0,
                            stream, topk_arguments.data(), nullptr) ==
                 CUDA_SUCCESS;
        if (ok && (full || reindex)) {
          for (int token = 0; ok && token < tokens; ++token) {
            ok = cuMemsetD32Async(index_topk + token * 512 * 4, ~0U, 512,
                                  stream) == CUDA_SUCCESS &&
                 cuMemcpyDtoDAsync(
                     index_topk + token * 512 * 4,
                     topk + (token * width + 2) * sizeof(std::int32_t),
                     static_cast<std::size_t>(compressed_count) *
                         sizeof(std::int32_t),
                     stream) == CUDA_SUCCESS;
          }
        }
        ok = ok &&
             cuMemcpyDtoDAsync(combined_kv, window_state,
                               2 * 512 * 2, stream) == CUDA_SUCCESS &&
             cuMemcpyDtoDAsync(combined_kv + 2 * 512 * 2,
                               compressed_state,
                               static_cast<std::size_t>(compressed_count) *
                                   512 * 2,
                               stream) == CUDA_SUCCESS;
        attention_kv = combined_kv;
      } else {
        CUdeviceptr topk_argument = topk;
        std::array<void*, 2> topk_arguments{&compressed_count, &topk_argument};
        ok = launch_kernel(instance->prefill2_topk, 2, 1, 1, 32, 1, 1, 0,
                            stream, topk_arguments.data(), nullptr) ==
             CUDA_SUCCESS;
        attention_kv = window_state;
      }
      kv_tokens = width;
      topk_count = width;
    } else if (ok && sparse) {
      const CUdeviceptr compressed_state =
          reinterpret_cast<CUdeviceptr>(request->mutable_state[1]);
      const CUdeviceptr index_topk = reinterpret_cast<CUdeviceptr>(
          request->mutable_state[full ? (ratio1_full ? 3 : 5) : 2]);
      if (generic && ratio1) {
        const int position = static_cast<int>(request->position);
        const int window_tokens = position == 0 ? 1 : 128;
        const int compressed_count = position + 1;
        if (ratio1_full) {
          const CUdeviceptr index_state =
              reinterpret_cast<CUdeviceptr>(request->mutable_state[2]);
          const CUdeviceptr candidates =
              reinterpret_cast<CUdeviceptr>(request->mutable_state[4]);
          const CUdeviceptr compressed_row =
              compressed_state + request->position * 512 * 2;
          const CUdeviceptr index_row =
              index_state + request->position * 128 * 2;
          ok = candidates != 0 &&
               launch_bf16_gemv(*instance, attention_norm, operand(23),
                                 compressed_row, 512, hidden) &&
               launch_rmsnorm(*instance, compressed_row, operand(22),
                              compressed_row, 512, stream) &&
               launch_bf16_gemv(*instance, compressed_row, operand(30),
                                 index_row, 128, 512) &&
               launch_rmsnorm(*instance, index_row, operand(31),
                              index_row, 128, stream) &&
               launch_index_rope(instance->index_rope, index_row,
                                 operand(32), position, 1, stream) &&
               launch_quant(instance->quant_index_k_inplace, index_row,
                            index_row, index_scale, 4, stream) &&
               launch_rope(instance->rope, compressed_row, operand(32),
                           position, 1, false, stream) &&
               launch_quant(instance->quant_compressed_kv_inplace,
                            compressed_row, compressed_row,
                            compressed_scale, 32, stream) &&
               cuMemsetD8Async(candidates, 1, compressed_count, stream) ==
                   CUDA_SUCCESS;
        }
        if (first_ratio1_boundary && (ratio1_full || generic_reindex)) {
          const CUdeviceptr index_k = reinterpret_cast<CUdeviceptr>(
              request->mutable_state[ratio1_full ? 2 : 3]);
          ok = ok && score_index_513(ratio1_full ? 24 : 22,
                                     ratio1_full ? 28 : 26,
                                     ratio1_full ? 32 : 28, index_k);
          CUdeviceptr score_argument = index_score;
          CUdeviceptr topk_argument = topk;
          std::array<void*, 2> topk_arguments{&score_argument, &topk_argument};
          ok = ok &&
               launch_kernel(instance->reindex_topk, 1, 1, 1, 1, 1, 1,
                              0, stream, topk_arguments.data(), nullptr) ==
                   CUDA_SUCCESS &&
               cuMemcpyDtoDAsync(index_topk,
                                 topk + 128 * sizeof(std::int32_t),
                                 512 * sizeof(std::int32_t), stream) ==
                   CUDA_SUCCESS;
        } else {
          ok = ok && launch_full_topk(
                         instance->full_topk, position,
                         first_ratio1_boundary ? 0 : compressed_count,
                         topk, stream);
          if (ok && first_ratio1_boundary) {
            ok = cuMemcpyDtoDAsync(topk + 128 * sizeof(std::int32_t),
                                   index_topk, 512 * sizeof(std::int32_t),
                                   stream) == CUDA_SUCCESS;
          } else if (ok && (ratio1_full || generic_reindex)) {
            ok = cuMemsetD32Async(index_topk, ~0U, 512, stream) ==
                     CUDA_SUCCESS &&
                 cuMemcpyDtoDAsync(
                     index_topk,
                     topk + static_cast<CUdeviceptr>(window_tokens) *
                                sizeof(std::int32_t),
                     static_cast<std::size_t>(compressed_count) *
                         sizeof(std::int32_t), stream) == CUDA_SUCCESS;
          }
        }
        const CUdeviceptr window_source =
            position == 0 ? kv_slot : window_state;
        ok = ok &&
             cuMemcpyDtoDAsync(
                 combined_kv, window_source,
                 static_cast<std::size_t>(window_tokens) * 512 * 2,
                 stream) == CUDA_SUCCESS &&
             cuMemcpyDtoDAsync(
                 combined_kv + static_cast<CUdeviceptr>(window_tokens) *
                                   512 * 2,
                 compressed_state,
                 static_cast<std::size_t>(compressed_count) * 512 * 2,
                 stream) == CUDA_SUCCESS;
        attention_kv = combined_kv;
        kv_tokens = window_tokens + compressed_count;
        topk_count = first_ratio1_boundary ? window_tokens + 512 : kv_tokens;
      } else if (reindex) {
        const CUdeviceptr index_k =
            reinterpret_cast<CUdeviceptr>(request->mutable_state[3]);
        const CUdeviceptr candidates =
            reinterpret_cast<CUdeviceptr>(request->mutable_state[4]);
        ok = candidates != 0 && score_index_513(22, 26, 28, index_k);
        CUdeviceptr score_argument = index_score;
        CUdeviceptr topk_argument = topk;
        std::array<void*, 2> topk_arguments{&score_argument, &topk_argument};
        ok = ok &&
             launch_kernel(instance->reindex_topk, 1, 1, 1, 1, 1, 1,
                            0, stream, topk_arguments.data(), nullptr) ==
                 CUDA_SUCCESS &&
             cuMemcpyDtoDAsync(index_topk,
                               topk + 128 * sizeof(std::int32_t),
                               512 * sizeof(std::int32_t), stream) ==
                 CUDA_SUCCESS &&
             cuMemcpyDtoDAsync(combined_kv, window_state, 128 * 512 * 2,
                               stream) == CUDA_SUCCESS &&
             cuMemcpyDtoDAsync(combined_kv + 128 * 512 * 2,
                               compressed_state, 513 * 512 * 2, stream) ==
                 CUDA_SUCCESS;
        attention_kv = combined_kv;
        kv_tokens = 641;
        topk_count = 640;
      } else {
        const int position = static_cast<int>(request->position);
        const int window_tokens = position == 0 ? 1 : 128;
        const int compressed_count = (position + 1) / 2;
        if (full) {
          const CUdeviceptr index_state =
              reinterpret_cast<CUdeviceptr>(request->mutable_state[2]);
          const CUdeviceptr compressor_kv =
              reinterpret_cast<CUdeviceptr>(request->mutable_state[3]);
          const CUdeviceptr compressor_score =
              reinterpret_cast<CUdeviceptr>(request->mutable_state[4]);
          CUdeviceptr compressor_source = attention_norm;
          int elements = hidden;
          const int tail_slot = position % 2;
          std::array<void*, 3> convert_arguments{
              &compressor_source, &compressor_input, &elements};
          ok = launch_kernel(instance->bf16_to_fp32, 20, 1, 1, 256, 1, 1,
                              0, stream, convert_arguments.data(), nullptr) ==
                   CUDA_SUCCESS &&
               launch_fp32_gemv(*instance, compressor_input, operand(23),
                                compressor_kv + tail_slot * 512 * 4,
                                512, hidden) &&
               launch_fp32_gemv(*instance, compressor_input, operand(24),
                                compressor_score + tail_slot * 512 * 4,
                                512, hidden);
          if (ok && position % 2 == 1) {
            const int compressed_position = position / 2;
            const int rope_position = position - 1;
            const CUdeviceptr compressed_row =
                compressed_state + compressed_position * 512 * 2;
            const CUdeviceptr index_row =
                index_state + compressed_position * 128 * 2;
            ok = launch_compressor_pool(instance->compressor_pool_norm,
                                        compressor_kv, compressor_score,
                                        operand(22), compressed_row, stream) &&
                 launch_bf16_gemv(*instance, compressed_row, operand(31),
                                   index_row, 128, 512) &&
                 launch_rmsnorm(*instance, index_row, operand(32),
                                index_row, 128, stream) &&
                 launch_index_rope(instance->index_rope, index_row,
                                   operand(33), rope_position, 1, stream) &&
                 launch_quant(instance->quant_index_k_inplace, index_row,
                              index_row, index_scale, 4, stream) &&
                 launch_rope(instance->rope, compressed_row, operand(33),
                             rope_position, 1, false, stream) &&
                 launch_quant(instance->quant_compressed_kv_inplace,
                              compressed_row, compressed_row,
                              compressed_scale, 32, stream);
          }
        }
        ok = ok && launch_full_topk(instance->full_topk, position,
                                    compressed_count, topk, stream);
        if (ok && full) {
          ok = cuMemsetD32Async(index_topk, ~0U, 512, stream) == CUDA_SUCCESS;
          if (ok && compressed_count != 0) {
            ok = cuMemcpyDtoDAsync(
                     index_topk,
                     topk + static_cast<CUdeviceptr>(window_tokens) *
                                sizeof(std::int32_t),
                     static_cast<std::size_t>(compressed_count) *
                         sizeof(std::int32_t),
                     stream) == CUDA_SUCCESS;
          }
        }
        if (ok && position != 0) {
          ok = cuMemcpyDtoDAsync(combined_kv, window_state,
                                 128 * 512 * 2, stream) == CUDA_SUCCESS;
          if (ok && compressed_count != 0) {
            ok = cuMemcpyDtoDAsync(
                     combined_kv + 128 * 512 * 2, compressed_state,
                     static_cast<std::size_t>(compressed_count) * 512 * 2,
                     stream) == CUDA_SUCCESS;
          }
          attention_kv = combined_kv;
          kv_tokens = 128 + compressed_count;
          topk_count = kv_tokens;
        }
      }
    } else if (ok) {
      ok = launch_full_topk(instance->full_topk,
                            static_cast<int>(request->position), 0, topk,
                            stream);
      if (ok && request->position != 0) {
        attention_kv = window_state;
        kv_tokens = 128;
        topk_count = 128;
      }
    }
    const bool trace_attention =
        tokens == 1 && layer >= 0 && static_cast<std::size_t>(layer) <
                          instance->activation.layer_trace_count;
    if (ok && trace_attention &&
        instance->activation.layer_attention_kv_trace != nullptr) {
      ok = cuMemcpyDtoHAsync(
               static_cast<std::byte*>(
                   instance->activation.layer_attention_kv_trace) +
                   static_cast<std::size_t>(layer) *
                       instance->activation.layer_attention_kv_trace_rows *
                       512 * sizeof(std::uint16_t),
               attention_kv,
               static_cast<std::size_t>(kv_tokens) * 512 *
                   sizeof(std::uint16_t),
               stream) == CUDA_SUCCESS;
    }
    if (ok && trace_attention &&
        instance->activation.layer_attention_topk_trace != nullptr) {
      ok = cuMemcpyDtoHAsync(
               static_cast<std::byte*>(
                   instance->activation.layer_attention_topk_trace) +
                   static_cast<std::size_t>(layer) * attention_trace_topk *
                       sizeof(std::int32_t),
               topk,
               static_cast<std::size_t>(topk_count) * sizeof(std::int32_t),
               stream) == CUDA_SUCCESS;
    }
    for (std::size_t rank = 0; ok && rank < 2; ++rank) {
      for (int token = 0; ok && token < tokens; ++token) {
        for (std::size_t chunk = 0; ok && chunk < 2; ++chunk) {
          ok = launch_csa2(
              instance->csa2,
              q[rank] +
                  (static_cast<std::size_t>(token) * 32 + chunk * 16) *
                      512 * 2,
              attention_kv, operand(14 + rank) + chunk * 16 * 4,
              topk + static_cast<std::size_t>(token) * topk_count *
                         sizeof(std::int32_t),
              attended[rank] +
                  (static_cast<std::size_t>(token) * 32 + chunk * 16) *
                      512 * 2,
              kv_tokens, topk_count, stream);
        }
      }
      if (ok && trace_attention &&
          instance->activation.layer_attention_q_trace[rank] != nullptr) {
        ok = cuMemcpyDtoHAsync(
                 static_cast<std::byte*>(
                     instance->activation.layer_attention_q_trace[rank]) +
                     static_cast<std::size_t>(layer) * 16'384 *
                         sizeof(std::uint16_t),
                 q[rank], 16'384 * sizeof(std::uint16_t), stream) ==
             CUDA_SUCCESS;
      }
      if (ok && trace_attention &&
          instance->activation.layer_attention_sparse_trace[rank] != nullptr) {
        ok = cuMemcpyDtoHAsync(
                 static_cast<std::byte*>(
                     instance->activation.layer_attention_sparse_trace[rank]) +
                     static_cast<std::size_t>(layer) * 16'384 *
                         sizeof(std::uint16_t),
                 attended[rank], 16'384 * sizeof(std::uint16_t), stream) ==
             CUDA_SUCCESS;
      }
      for (int token = 0; ok && token < tokens; ++token) {
        if (sparse) {
          ok = launch_rope(
              instance->rope, attended[rank] + token * 16384 * 2,
              operand(full ? (ratio1_full ? 32U : 33U)
                           : reindex ? 28U : 22U),
              static_cast<int>(model_position) + token, 32, true, stream);
        } else {
          ok = launch_base_rope(instance->base_rope,
                                attended[rank] + token * 16384 * 2,
                                static_cast<int>(model_position) + token, 32,
                                true, stream);
        }
      }
      // Each rank owns tokens*16384 attended BF16 values and tokens*4096
      // o_fp8 bytes. All inverse RoPE writes above finish before this Q/DQ;
      // its tokens*512 scale bytes expire before quant_o_lora below.
      ok = ok && mirage_v41_attention_input_quant(reinterpret_cast<void*>(attended[rank]),
                     reinterpret_cast<void*>(o_fp8[rank]), tokens,
                     static_cast<std::uint32_t>(instance->activation.attention_profile),
                     reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess &&
                 launch_bf16_grouped_gemv(
                     *instance, attended[rank], operand(16 + rank),
                     o_lora[rank], 4, 1024, 4096, tokens);
      if (ok && trace_attention &&
          instance->activation.layer_attention_o_lora_trace[rank] != nullptr) {
        ok = cuMemcpyDtoHAsync(
                 static_cast<std::byte*>(
                     instance->activation.layer_attention_o_lora_trace[rank]) +
                     static_cast<std::size_t>(layer) * 4096 *
                         sizeof(std::uint16_t),
                 o_lora[rank], 4096 * sizeof(std::uint16_t), stream) ==
             CUDA_SUCCESS;
      }
      ok = ok && launch_act_quant(instance->quant_o_lora, o_lora[rank],
                              o_fp8[rank], o_scale[rank], 128, stream,
                              tokens) &&
           launch_fp8_gemm(*instance, instance->wo_b, o_fp8[rank],
                           operand(18 + rank * 2), partial[rank], o_scale[rank],
                           operand(19 + rank * 2), 40, 4096, stream, tokens);
    }
    CUdeviceptr attention_output = attention_input;
    if (ok) {
      std::array<void*, 3> sum_arguments{
          &partial[0], &partial[1], &attention_output};
      ok = launch_kernel(instance->sum_bf16_pair, 20, tokens, 1, 256, 1, 1, 0,
                          stream, sum_arguments.data(), nullptr) == CUDA_SUCCESS;
    }
    if (ok) {
      CUdeviceptr residual_argument = hidden_input;
      CUdeviceptr post_argument = post;
      CUdeviceptr comb_argument = comb;
      CUdeviceptr output_argument = attention_hidden;
      std::array<void*, 5> post_arguments{&attention_output, &residual_argument,
                                          &post_argument, &comb_argument,
                                          &output_argument};
      ok = launch_kernel(instance->hc_post, 80, tokens, 1, 256, 1, 1, 0,
                          stream, post_arguments.data(), nullptr) == CUDA_SUCCESS;
    }
    if (ok && (tokens == 2 || tokens == 16) &&
        instance->activation.layer_input_trace != nullptr && layer >= 0 &&
        static_cast<std::size_t>(layer) <
            instance->activation.layer_trace_count) {
      ok = cuMemcpyDtoHAsync(
               static_cast<std::byte*>(instance->activation.layer_input_trace) +
                   static_cast<std::size_t>(layer) * tokens * 4 * hidden *
                       sizeof(std::uint16_t),
               hidden_input, tokens * 4 * hidden * sizeof(std::uint16_t),
               stream) == CUDA_SUCCESS;
    }
    if (ok && (tokens == 2 || tokens == 16) &&
        instance->activation.layer_attention_trace != nullptr && layer >= 0 &&
        static_cast<std::size_t>(layer) <
            instance->activation.layer_trace_count) {
      ok = cuMemcpyDtoHAsync(
               static_cast<std::byte*>(
                   instance->activation.layer_attention_trace) +
                   static_cast<std::size_t>(layer) * tokens * 4 * hidden *
                       sizeof(std::uint16_t),
               attention_hidden, tokens * 4 * hidden * sizeof(std::uint16_t),
               stream) == CUDA_SUCCESS;
    }
    if (ok && (tokens == 2 || tokens == 16) &&
        instance->activation.layer_attention_output_trace != nullptr &&
        layer >= 0 && static_cast<std::size_t>(layer) <
                          instance->activation.layer_trace_count) {
      ok = cuMemcpyDtoHAsync(
               static_cast<std::byte*>(
                   instance->activation.layer_attention_output_trace) +
                   static_cast<std::size_t>(layer) * tokens * hidden *
                       sizeof(std::uint16_t),
               attention_output, tokens * hidden * sizeof(std::uint16_t),
               stream) == CUDA_SUCCESS;
    }
    if (ok && (tokens == 2 || tokens == 16) &&
        instance->activation.layer_attention_pre_trace != nullptr &&
        layer >= 0 && static_cast<std::size_t>(layer) <
                          instance->activation.layer_trace_count) {
      ok = cuMemcpyDtoHAsync(
               static_cast<std::byte*>(
                   instance->activation.layer_attention_pre_trace) +
                   static_cast<std::size_t>(layer) * tokens * 4 * sizeof(float),
               attention_pre, tokens * 4 * sizeof(float), stream) ==
           CUDA_SUCCESS;
    }
    if (ok && (trace_c2 || (tokens == 16 && layer >= 0 &&
                            static_cast<std::size_t>(layer) <
                                instance->activation.layer_trace_count)) &&
        instance->activation.layer_attention_norm_trace != nullptr) {
      ok = cuMemcpyDtoHAsync(
               static_cast<std::byte*>(
                   instance->activation.layer_attention_norm_trace) +
                   static_cast<std::size_t>(layer) * tokens * hidden *
                       sizeof(std::uint16_t),
               attention_norm, tokens * hidden * sizeof(std::uint16_t),
               stream) == CUDA_SUCCESS;
    }
    if (ok && trace_c2 &&
        instance->activation.layer_attention_q_trace[0] != nullptr) {
      ok = cuMemcpyDtoHAsync(
               static_cast<std::byte*>(
                   instance->activation.layer_attention_q_trace[0]) +
                   static_cast<std::size_t>(layer) * tokens * 16'384 *
                       sizeof(std::uint16_t),
               q[0], tokens * 16'384 * sizeof(std::uint16_t), stream) ==
           CUDA_SUCCESS;
    }
    if (ok && trace_c2 &&
        instance->activation.layer_attention_sparse_trace[0] != nullptr) {
      ok = cuMemcpyDtoHAsync(
               static_cast<std::byte*>(
                   instance->activation.layer_attention_sparse_trace[0]) +
                   static_cast<std::size_t>(layer) * tokens * 16'384 *
                       sizeof(std::uint16_t),
               attended[0], tokens * 16'384 * sizeof(std::uint16_t), stream) ==
           CUDA_SUCCESS;
    }
    if (ok && (trace_c2 || (tokens == 16 && layer >= 0 &&
                            static_cast<std::size_t>(layer) <
                                instance->activation.layer_trace_count)) &&
        instance->activation.layer_attention_kv_trace != nullptr) {
      ok = cuMemcpyDtoHAsync(
               static_cast<std::byte*>(
                   instance->activation.layer_attention_kv_trace) +
                   static_cast<std::size_t>(layer) *
                       instance->activation.layer_attention_kv_trace_rows *
                       512 * sizeof(std::uint16_t),
               attention_kv,
               static_cast<std::size_t>(kv_tokens) * 512 *
                   sizeof(std::uint16_t),
               stream) == CUDA_SUCCESS;
    }
    for (int token = 0;
         ok && (trace_c2 || (c16 && layer >= 0 &&
                            static_cast<std::size_t>(layer) <
                                instance->activation.layer_trace_count)) &&
         instance->activation.layer_attention_topk_trace != nullptr &&
         token < tokens;
         ++token) {
      ok = cuMemcpyDtoHAsync(
               static_cast<std::byte*>(
                   instance->activation.layer_attention_topk_trace) +
                   (static_cast<std::size_t>(layer) * tokens + token) *
                       attention_trace_topk * sizeof(std::int32_t),
               topk + static_cast<std::size_t>(token) * topk_count *
                          sizeof(std::int32_t),
               static_cast<std::size_t>(topk_count) * sizeof(std::int32_t),
               stream) == CUDA_SUCCESS;
    }
    if (ok && trace_c2 &&
        instance->activation.layer_attention_o_lora_trace[0] != nullptr) {
      ok = cuMemcpyDtoHAsync(
               static_cast<std::byte*>(
                   instance->activation.layer_attention_o_lora_trace[0]) +
                   static_cast<std::size_t>(layer) * tokens * 4096 *
                       sizeof(std::uint16_t),
               o_lora[0], tokens * 4096 * sizeof(std::uint16_t), stream) ==
           CUDA_SUCCESS;
    }
    if (ok && trace_c2 &&
        instance->activation.layer_attention_partial_trace[0] != nullptr) {
      ok = cuMemcpyDtoHAsync(
               static_cast<std::byte*>(
                   instance->activation.layer_attention_partial_trace[0]) +
                   static_cast<std::size_t>(layer) * tokens * hidden *
                       sizeof(std::uint16_t),
               partial[0], tokens * hidden * sizeof(std::uint16_t), stream) ==
           CUDA_SUCCESS;
    }
    if (ok && trace_attention) {
      const auto trace_layer = static_cast<std::size_t>(layer);
      if (instance->activation.layer_input_trace != nullptr) {
        ok = cuMemcpyDtoHAsync(
                 static_cast<std::byte*>(instance->activation.layer_input_trace) +
                     trace_layer * 4 * hidden * sizeof(std::uint16_t),
                 hidden_input, 4 * hidden * sizeof(std::uint16_t), stream) ==
             CUDA_SUCCESS;
      }
      if (ok && instance->activation.layer_attention_trace != nullptr) {
        ok = cuMemcpyDtoHAsync(
                 static_cast<std::byte*>(instance->activation.layer_attention_trace) +
                     trace_layer * 4 * hidden * sizeof(std::uint16_t),
                 attention_hidden, 4 * hidden * sizeof(std::uint16_t), stream) ==
             CUDA_SUCCESS;
      }
      if (ok && instance->activation.layer_attention_output_trace != nullptr) {
        ok = cuMemcpyDtoHAsync(
                 static_cast<std::byte*>(
                     instance->activation.layer_attention_output_trace) +
                     trace_layer * hidden * sizeof(std::uint16_t),
                 attention_output, hidden * sizeof(std::uint16_t), stream) ==
             CUDA_SUCCESS;
      }
      if (ok && instance->activation.layer_attention_norm_trace != nullptr) {
        ok = cuMemcpyDtoHAsync(
                 static_cast<std::byte*>(
                     instance->activation.layer_attention_norm_trace) +
                     trace_layer * hidden * sizeof(std::uint16_t),
                 attention_norm, hidden * sizeof(std::uint16_t), stream) ==
             CUDA_SUCCESS;
      }
      for (std::size_t rank = 0; ok && rank < 2; ++rank) {
        if (instance->activation.layer_attention_partial_trace[rank] != nullptr) {
          ok = cuMemcpyDtoHAsync(
                   static_cast<std::byte*>(
                       instance->activation.layer_attention_partial_trace[rank]) +
                       trace_layer * hidden * sizeof(std::uint16_t),
                   partial[rank], hidden * sizeof(std::uint16_t), stream) ==
               CUDA_SUCCESS;
        }
      }
      if (ok && instance->activation.layer_attention_pre_trace != nullptr) {
        ok = cuMemcpyDtoHAsync(
                 static_cast<std::byte*>(instance->activation.layer_attention_pre_trace) +
                     trace_layer * 4 * sizeof(float),
                 attention_pre, 4 * sizeof(float), stream) == CUDA_SUCCESS;
      }
    }
    ok = release_blas(*instance) && ok;
    return ok ? 0 : failure;
  }
  if (op == ResidentOperation::ffn_prepare) {
    const std::lock_guard lock(instance->submission);
    auto* const workspace = request->workspace;
    if (!configure_blas(*instance, stream, workspace)) return failure;
    const auto base = reinterpret_cast<std::uintptr_t>(workspace);
    WorkspaceCursor cursor{base + blas_workspace_for(
                                      static_cast<std::int64_t>(
                                          instance->token_capacity)),
                           base + request->descriptor->workspace_bytes};
    const CUdeviceptr flat = cursor.take(tokens * 20480 * 4);
    const CUdeviceptr mixes = cursor.take(tokens * 24 * 4);
    const auto operand = [&](std::size_t index) {
      return reinterpret_cast<CUdeviceptr>(request->resident_operands[index]);
    };
    const CUdeviceptr residual =
        reinterpret_cast<CUdeviceptr>(request->inputs[0]);
    const CUdeviceptr attention_pre =
        reinterpret_cast<CUdeviceptr>(request->inputs[1]);
    const CUdeviceptr ffn_input =
        reinterpret_cast<CUdeviceptr>(request->outputs[0]);
    const CUdeviceptr next_pre =
        reinterpret_cast<CUdeviceptr>(request->outputs[1]);
    const CUdeviceptr post = reinterpret_cast<CUdeviceptr>(request->outputs[2]);
    const CUdeviceptr comb = reinterpret_cast<CUdeviceptr>(request->outputs[3]);
    const int layer = ffn_layer(*request->descriptor, ".ffn_prepare");
    const bool trace = (tokens == 1 || tokens == 16) && layer >= 0 &&
                       static_cast<std::size_t>(layer) <
                                         instance->activation.layer_trace_count;
    const auto trace_at = [layer](void* base, std::size_t bytes) -> void* {
      return base == nullptr
                 ? nullptr
                 : static_cast<std::byte*>(base) +
                       static_cast<std::size_t>(layer) * bytes;
    };
    bool ok = mixes != 0 &&
              launch_mhc(*instance, residual, operand(0), operand(1),
                         operand(2), flat, mixes, next_pre, post, comb, stream,
                         trace ? trace_at(instance->activation.layer_ffn_raw_mixes_trace,
                                          tokens * 24 * sizeof(float))
                               : nullptr,
                         trace ? trace_at(instance->activation.layer_ffn_mixes_trace,
                                          tokens * 24 * sizeof(float))
                               : nullptr,
                         tokens) &&
              launch_hc_pre(instance->hc_pre, residual, attention_pre,
                            ffn_input, stream, tokens);
    if (ok && trace &&
        instance->activation.layer_ffn_pre_norm_trace != nullptr) {
      ok = cuMemcpyDtoHAsync(
               trace_at(instance->activation.layer_ffn_pre_norm_trace,
                        tokens * hidden * sizeof(std::uint16_t)),
               ffn_input, tokens * hidden * sizeof(std::uint16_t), stream) ==
           CUDA_SUCCESS;
    }
    ok = ok && launch_rmsnorm(*instance, ffn_input, operand(3),
                              ffn_input, hidden, stream, tokens);
    if (ok && tokens == 1 &&
        instance->activation.layer_pre_mix_trace != nullptr && layer >= 0 &&
        static_cast<std::size_t>(layer) < instance->activation.layer_trace_count) {
      ok = cuMemcpyDtoHAsync(
               static_cast<std::byte*>(instance->activation.layer_pre_mix_trace) +
                   static_cast<std::size_t>(layer) * 4 * sizeof(float),
               next_pre, 4 * sizeof(float), stream) == CUDA_SUCCESS;
    }
    if (ok && (tokens == 1 || tokens == 16) &&
        instance->activation.layer_ffn_input_trace != nullptr && layer >= 0 &&
        static_cast<std::size_t>(layer) < instance->activation.layer_trace_count) {
      ok = cuMemcpyDtoHAsync(
               static_cast<std::byte*>(instance->activation.layer_ffn_input_trace) +
                   static_cast<std::size_t>(layer) * tokens * hidden *
                       sizeof(std::uint16_t),
               ffn_input, tokens * hidden * sizeof(std::uint16_t), stream) ==
           CUDA_SUCCESS;
    }
    if (ok && trace && instance->activation.layer_ffn_post_trace != nullptr) {
      ok = cuMemcpyDtoHAsync(
               trace_at(instance->activation.layer_ffn_post_trace,
                        tokens * 4 * sizeof(float)),
               post, tokens * 4 * sizeof(float), stream) == CUDA_SUCCESS;
    }
    if (ok && trace && instance->activation.layer_ffn_comb_trace != nullptr) {
      ok = cuMemcpyDtoHAsync(
               trace_at(instance->activation.layer_ffn_comb_trace,
                        tokens * 16 * sizeof(float)),
               comb, tokens * 16 * sizeof(float), stream) == CUDA_SUCCESS;
    }
    ok = release_blas(*instance) && ok;
    return ok ? 0 : failure;
  }
  if (op == ResidentOperation::final_norm) {
    CUdeviceptr hidden_input =
        reinterpret_cast<CUdeviceptr>(request->inputs[0]);
    CUdeviceptr pre_mix =
        reinterpret_cast<CUdeviceptr>(request->inputs[1]);
    CUdeviceptr output = reinterpret_cast<CUdeviceptr>(request->outputs[0]);
    CUdeviceptr weight =
        reinterpret_cast<CUdeviceptr>(request->resident_operands[0]);
    return launch_hc_pre(instance->hc_pre, hidden_input, pre_mix, output,
                         stream, tokens) &&
                   launch_rmsnorm(*instance, output, weight, output,
                                  hidden, stream, tokens)
               ? static_cast<std::int32_t>(KernelStatusV1::success)
               : failure;
  }
  if (op == ResidentOperation::lm_head) {
    const std::lock_guard lock(instance->submission);
    const float alpha = 1.0F, beta = 0.0F;
    const std::size_t input_bytes =
        request->tokens * hidden * sizeof(float);
    const std::size_t workspace_bytes = blas_workspace_for(
        static_cast<std::int64_t>(instance->token_capacity));
    CUdeviceptr input = reinterpret_cast<CUdeviceptr>(request->inputs[0]);
    CUdeviceptr input_fp32 = instance->token_capacity == 16
        ? reinterpret_cast<CUdeviceptr>(request->workspace) + workspace_bytes
        : reinterpret_cast<CUdeviceptr>(request->workspace) +
              workspace_bytes - input_bytes;
    int elements = tokens * static_cast<int>(hidden);
    std::array<void*, 3> convert_arguments{&input, &input_fp32, &elements};
    const bool configured =
        cublasSetStream(instance->blas, reinterpret_cast<cudaStream_t>(stream)) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasSetWorkspace(instance->blas, request->workspace,
                           instance->token_capacity == 16
                               ? workspace_bytes
                               : workspace_bytes - input_bytes) ==
            CUBLAS_STATUS_SUCCESS;
    const bool converted = configured &&
        launch_kernel(instance->bf16_to_fp32,
                       (elements + 255) / 256, 1, 1, 256, 1, 1, 0,
                       stream, convert_arguments.data(), nullptr) == CUDA_SUCCESS;
    const bool launched = converted &&
        cublasGemmEx(
            instance->blas, CUBLAS_OP_T, CUBLAS_OP_N, 129280, tokens, hidden,
            &alpha, request->resident_operands[0], CUDA_R_32F, hidden,
            reinterpret_cast<void*>(input_fp32), CUDA_R_32F, hidden, &beta,
            request->outputs[0], CUDA_R_32F, 129280,
            CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT) ==
            CUBLAS_STATUS_SUCCESS;
    const bool released = release_blas(*instance);
    return launched && released
               ? static_cast<std::int32_t>(KernelStatusV1::success)
               : failure;
  }
  if (op == ResidentOperation::greedy) {
    CUdeviceptr logits = reinterpret_cast<CUdeviceptr>(request->inputs[0]);
    CUdeviceptr output = reinterpret_cast<CUdeviceptr>(request->outputs[0]);
    std::array<void*, 2> arguments{&logits, &output};
    return launch_kernel(instance->greedy, tokens, 1, 1, 256, 1, 1, 0,
                          stream, arguments.data(), nullptr) == CUDA_SUCCESS
               ? static_cast<std::int32_t>(KernelStatusV1::success)
               : failure;
  }
  if (op == ResidentOperation::main_hidden) {
    // One launch per target layer into its third of the row(s); the inputs
    // are the Plan's [capacity, 4, hidden] buffers (copies contiguous), the
    // output the [capacity, 3 hidden] export the serve reads as output 3.
    constexpr long long hc_row_bytes = static_cast<long long>(4 * hidden * 2);
    constexpr long long out_row_bytes = static_cast<long long>(MIRAGE_V41_MAIN_HIDDEN_WIDTH) * 2;
    for (int third = 0; third < MIRAGE_V41_MAIN_HIDDEN_THIRDS; ++third) {
      if (mirage_v41_main_hidden_mean(request->inputs[static_cast<std::size_t>(third)], hc_row_bytes,
                                      tokens, request->outputs[0], out_row_bytes, third,
                                      stream) != cudaSuccess) {
        return failure;
      }
    }
    return static_cast<std::int32_t>(KernelStatusV1::success);
  }
  if (op == ResidentOperation::router) {
    const std::lock_guard lock(instance->submission);
    const float alpha = 1.0F, beta = 0.0F;
    auto* workspace = request->workspace;
    auto* input = request->inputs[0];
    auto* weight = request->resident_operands[0];
    const auto workspace_bytes = blas_workspace_for(
        static_cast<std::int64_t>(instance->token_capacity));
    auto* logits = static_cast<std::byte*>(workspace) + workspace_bytes;
    auto* scores = static_cast<std::byte*>(logits) + tokens * experts * 4;
    auto* selection = static_cast<std::byte*>(scores) + tokens * experts * 4;
    bool ok = cublasSetStream(instance->blas,
                              reinterpret_cast<cudaStream_t>(stream)) ==
                  CUBLAS_STATUS_SUCCESS &&
              cublasSetWorkspace(instance->blas, workspace, workspace_bytes) ==
                  CUBLAS_STATUS_SUCCESS &&
              cublasGemmEx(instance->blas, CUBLAS_OP_T, CUBLAS_OP_N, experts,
                           tokens, hidden, &alpha, weight, CUDA_R_16BF, hidden, input,
                           CUDA_R_16BF, hidden, &beta, logits, CUDA_R_32F,
                           experts, CUBLAS_COMPUTE_32F_PEDANTIC,
                           CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
    ok = cublasSetStream(instance->blas, nullptr) == CUBLAS_STATUS_SUCCESS && ok;
    ok = cublasSetWorkspace(instance->blas, nullptr, 0) == CUBLAS_STATUS_SUCCESS && ok;
    if (!ok) return failure;
    CUdeviceptr logits_address = reinterpret_cast<std::uintptr_t>(logits);
    CUdeviceptr bias = reinterpret_cast<std::uintptr_t>(request->resident_operands[1]);
    CUdeviceptr scores_address = reinterpret_cast<std::uintptr_t>(scores);
    CUdeviceptr selection_address = reinterpret_cast<std::uintptr_t>(selection);
    CUdeviceptr ids = reinterpret_cast<std::uintptr_t>(request->outputs[0]);
    CUdeviceptr weights = reinterpret_cast<std::uintptr_t>(request->outputs[1]);
    std::array<void*, 6> arguments{&logits_address, &bias, &scores_address,
                                   &selection_address, &ids, &weights};
    if (launch_kernel(instance->router, tokens, 1, 1, 384, 1, 1, 0, stream,
                      arguments.data(), nullptr) != CUDA_SUCCESS) {
      return failure;
    }
    // Speculative lookahead (decode only), after the real Router in stream order.
    if (instance->lookahead && tokens == 1) {
      const int layer = ffn_layer(*request->descriptor, ".router");
      if (layer >= 0) launch_lookahead(*instance, *request, layer, stream);
    }
    return 0;
  }
  if (op == ResidentOperation::combine) {
    CUdeviceptr routed = reinterpret_cast<std::uintptr_t>(request->inputs[0]);
    CUdeviceptr shared = reinterpret_cast<std::uintptr_t>(request->inputs[1]);
    CUdeviceptr output = reinterpret_cast<std::uintptr_t>(request->outputs[0]);
    std::array<void*, 3> arguments{&routed, &shared, &output};
    return launch_kernel(instance->combine, 20, tokens, 1, 256, 1, 1, 0,
                          stream, arguments.data(), nullptr) == CUDA_SUCCESS
               ? 0
               : failure;
  }
  if (op == ResidentOperation::ffn_finish) {
    CUdeviceptr residual = reinterpret_cast<std::uintptr_t>(request->inputs[0]);
    CUdeviceptr routed = reinterpret_cast<std::uintptr_t>(request->inputs[1]);
    CUdeviceptr shared = reinterpret_cast<std::uintptr_t>(request->inputs[2]);
    CUdeviceptr post = reinterpret_cast<std::uintptr_t>(request->inputs[3]);
    CUdeviceptr comb = reinterpret_cast<std::uintptr_t>(request->inputs[4]);
    CUdeviceptr output = reinterpret_cast<std::uintptr_t>(request->outputs[0]);
    std::array<void*, 6> arguments{
        &routed, &shared, &residual, &post, &comb, &output};
    bool ok = launch_kernel(instance->ffn_finish, 80, tokens, 1, 256, 1, 1, 0,
                             stream, arguments.data(), nullptr) == CUDA_SUCCESS;
    const int layer = ffn_layer(*request->descriptor, ".ffn_finish");
    if (ok && (tokens == 1 || tokens == 16) &&
        instance->activation.layer_routed_trace != nullptr && layer >= 0 &&
        static_cast<std::size_t>(layer) < instance->activation.layer_trace_count) {
      ok = cuMemcpyDtoHAsync(
               static_cast<std::byte*>(instance->activation.layer_routed_trace) +
                   static_cast<std::size_t>(layer) * tokens * hidden * sizeof(float),
               routed, tokens * hidden * sizeof(float), stream) == CUDA_SUCCESS;
    }
    if (ok && (tokens == 1 || tokens == 16) &&
        instance->activation.layer_shared_trace != nullptr && layer >= 0 &&
        static_cast<std::size_t>(layer) < instance->activation.layer_trace_count) {
      ok = cuMemcpyDtoHAsync(
               static_cast<std::byte*>(instance->activation.layer_shared_trace) +
                   static_cast<std::size_t>(layer) * tokens * hidden *
                       sizeof(std::uint16_t),
               shared, tokens * hidden * sizeof(std::uint16_t), stream) ==
           CUDA_SUCCESS;
    }
    if (ok && (tokens == 1 || tokens == 2 || tokens == 16) &&
        instance->activation.layer_hidden_trace != nullptr && layer >= 0 &&
        static_cast<std::size_t>(layer) < instance->activation.layer_trace_count) {
      ok = cuMemcpyDtoHAsync(
               static_cast<std::byte*>(instance->activation.layer_hidden_trace) +
                   static_cast<std::size_t>(layer) * tokens * 4 * hidden *
                       sizeof(std::uint16_t),
               output, tokens * 4 * hidden * sizeof(std::uint16_t), stream) ==
           CUDA_SUCCESS;
    }
    return ok ? 0 : failure;
  }
  const auto base = reinterpret_cast<std::uintptr_t>(request->workspace);
  WorkspaceCursor cursor{base,
                         base + request->descriptor->workspace_bytes};
  CUdeviceptr input_fp8 = cursor.take(tokens * hidden);
  CUdeviceptr input_scale = cursor.take(tokens * 160);
  CUdeviceptr gate = cursor.take(tokens * intermediate * 2);
  CUdeviceptr up = cursor.take(tokens * intermediate * 2);
  CUdeviceptr swiglu = cursor.take(tokens * intermediate * 2);
  CUdeviceptr swiglu_fp8 = cursor.take(tokens * intermediate);
  CUdeviceptr swiglu_scale = cursor.take(tokens * 72);
  CUdeviceptr input = reinterpret_cast<std::uintptr_t>(request->inputs[0]);
  CUdeviceptr output = reinterpret_cast<std::uintptr_t>(request->outputs[0]);
  if (tokens == 1 && instance->shared_split &&
      instance->activation.tensor_parallel_world == 4) {
    // [M4] TP4 column split (plan §3.1): rank r computes gate/up rows
    // [576 r, +576) and down rows [1280 r, +1280) with the M=1 FP8 twin
    // (whole 32-row weight blocks: every output column runs the replicated
    // launch's arithmetic). The BF16 SwiGLU quarters are side-gathered before
    // the act_quant, so every rank quantizes the full 2304-element row exactly
    // as the replicated node; then the BF16 output quarters are gathered.
    // (A colsplit4 routed launch with RoutedColsplitShared computes the same
    // bits with both gathers fused into the routed ones.)
    constexpr std::size_t up_part = intermediate / 4, down_part = hidden / 4;
    const std::size_t r = instance->rank;
    const auto operand = [&](std::size_t index) {
      return reinterpret_cast<std::uintptr_t>(request->resident_operands[index]);
    };
    const std::size_t up_first = r * up_part, down_first = r * down_part;
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const auto gemv = [&](CUdeviceptr a, CUdeviceptr weight, CUdeviceptr c, CUdeviceptr sa,
                          CUdeviceptr sb, std::size_t n, std::size_t k) {
      return mirage_deepseek_v41_fp8_gemv_m1(
                 reinterpret_cast<const void*>(a), reinterpret_cast<const void*>(weight),
                 reinterpret_cast<void*>(c), reinterpret_cast<const void*>(sa),
                 reinterpret_cast<const void*>(sb), static_cast<int>(n), static_cast<int>(k),
                 cuda_stream) == cudaSuccess;
    };
    if (!launch_act_quant(instance->quant_hidden, input, input_fp8, input_scale, 160,
                          stream, tokens) ||
        !gemv(input_fp8, operand(0) + up_first * hidden, gate + up_first * 2, input_scale,
              operand(1) + (up_first / 32) * (hidden / 32), up_part, hidden) ||
        !gemv(input_fp8, operand(4) + up_first * hidden, up + up_first * 2, input_scale,
              operand(5) + (up_first / 32) * (hidden / 32), up_part, hidden))
      return failure;
    std::array<void*, 3> swiglu_arguments{&gate, &up, &swiglu};
    void* const activations[] = {reinterpret_cast<void*>(swiglu)};
    const std::size_t activation_counts[] = {up_part / 2};
    if (launch_kernel(instance->swiglu, 9, tokens, 1, 256, 1, 1, 0, stream,
                      swiglu_arguments.data(), nullptr) != CUDA_SUCCESS ||
        !instance->activation.side_gather_fp32(instance->activation.tensor_parallel_opaque,
                                               activations, activation_counts, 1, stream) ||
        !launch_act_quant(instance->quant_swiglu, swiglu, swiglu_fp8, swiglu_scale, 72, stream,
                          tokens) ||
        !gemv(swiglu_fp8, operand(2) + down_first * intermediate, output + down_first * 2,
              swiglu_scale, operand(3) + (down_first / 32) * (intermediate / 32), down_part,
              intermediate))
      return failure;
    void* const outputs[] = {reinterpret_cast<void*>(output)};
    const std::size_t output_counts[] = {down_part / 2};
    return instance->activation.side_gather_fp32(instance->activation.tensor_parallel_opaque,
                                                 outputs, output_counts, 1, stream)
               ? 0
               : failure;
  }
  if (tokens == 1 && instance->shared_split) {
    // Rank r computes gate/up columns [1152 r, 1152 r + 1152) and down columns
    // [2560 r, 2560 r + 2560): every output column runs the same arithmetic
    // as the full launch (fp8_gemv_m1.cu), SwiGLU and the per-32 act quant
    // are elementwise per column block, so the gathered result is the
    // replicated one bit for bit. Halves of 1152 FP8 bytes + 36 scale bytes,
    // then 2560 BF16 outputs, are exchanged on the side communicator.
    constexpr std::size_t up_half = intermediate / 2, down_half = hidden / 2;
    const std::size_t r = instance->rank;
    const auto operand = [&](std::size_t index) {
      return reinterpret_cast<std::uintptr_t>(request->resident_operands[index]);
    };
    const std::size_t up_rows = r * up_half, down_rows = r * down_half;
    const std::size_t up_scale = (up_rows / 32) * (hidden / 32);
    const std::size_t down_scale = (down_rows / 32) * (intermediate / 32);
    if (!launch_act_quant(instance->quant_hidden, input, input_fp8, input_scale, 160,
                          stream, tokens) ||
        !launch_fp8_gemm(*instance, instance->shared_up, input_fp8,
                         operand(0) + up_rows * hidden, gate + up_rows * 2, input_scale,
                         operand(1) + up_scale, up_half / 128, hidden, stream, tokens) ||
        !launch_fp8_gemm(*instance, instance->shared_up, input_fp8,
                         operand(4) + up_rows * hidden, up + up_rows * 2, input_scale,
                         operand(5) + up_scale, up_half / 128, hidden, stream, tokens))
      return failure;
    std::array<void*, 3> swiglu_arguments{&gate, &up, &swiglu};
    if (launch_kernel(instance->swiglu, 9, tokens, 1, 256, 1, 1, 0, stream,
                      swiglu_arguments.data(), nullptr) != CUDA_SUCCESS ||
        mirage_v41_act_quant(reinterpret_cast<const void*>(swiglu + up_rows * 2),
                             reinterpret_cast<void*>(swiglu_fp8 + up_rows),
                             reinterpret_cast<void*>(swiglu_scale + up_rows / 32), 1,
                             static_cast<int>(up_half),
                             reinterpret_cast<cudaStream_t>(stream)) != cudaSuccess)
      return failure;
    void* const activations[] = {reinterpret_cast<void*>(swiglu_fp8),
                                 reinterpret_cast<void*>(swiglu_scale)};
    const std::size_t activation_counts[] = {up_half / 4, up_half / 32 / 4};
    if (!instance->activation.side_gather_fp32(instance->activation.tensor_parallel_opaque,
                                               activations, activation_counts, 2, stream) ||
        !launch_fp8_gemm(*instance, instance->shared_down, swiglu_fp8,
                         operand(2) + down_rows * intermediate, output + down_rows * 2,
                         swiglu_scale, operand(3) + down_scale, down_half / 128,
                         intermediate, stream, tokens))
      return failure;
    void* const outputs[] = {reinterpret_cast<void*>(output)};
    const std::size_t output_counts[] = {down_half / 2};
    return instance->activation.side_gather_fp32(instance->activation.tensor_parallel_opaque,
                                                 outputs, output_counts, 1, stream)
               ? 0
               : failure;
  }
  if (!launch_act_quant(instance->quant_hidden, input, input_fp8, input_scale, 160,
                    stream, tokens) ||
      !launch_fp8_gemm(*instance, instance->shared_up, input_fp8,
                       reinterpret_cast<std::uintptr_t>(request->resident_operands[0]),
                       gate, input_scale,
                       reinterpret_cast<std::uintptr_t>(request->resident_operands[1]),
                       18, hidden, stream, tokens) ||
      !launch_fp8_gemm(*instance, instance->shared_up, input_fp8,
                       reinterpret_cast<std::uintptr_t>(request->resident_operands[4]),
                       up, input_scale,
                       reinterpret_cast<std::uintptr_t>(request->resident_operands[5]),
                       18, hidden, stream, tokens)) return failure;
  std::array<void*, 3> swiglu_arguments{&gate, &up, &swiglu};
  if (launch_kernel(instance->swiglu, 9, tokens, 1, 256, 1, 1, 0, stream,
                     swiglu_arguments.data(), nullptr) != CUDA_SUCCESS ||
      !launch_act_quant(instance->quant_swiglu, swiglu, swiglu_fp8,
                    swiglu_scale, 72, stream, tokens) ||
      !launch_fp8_gemm(*instance, instance->shared_down, swiglu_fp8,
                       reinterpret_cast<std::uintptr_t>(request->resident_operands[2]),
                       output, swiglu_scale,
                       reinterpret_cast<std::uintptr_t>(request->resident_operands[3]),
                       40, intermediate, stream, tokens)) return failure;
  return 0;
}

bool validate_package(const PackageKernelDescriptor* package,
                      const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (package == nullptr) return reject(reason, "DeepSeek FP4 Package is absent");
  if (!same(package->kernel_id, routed_id))
    return reject(reason, "DeepSeek FP4 Package kernel differs");
  if (!same(package->target_sm, "sm_121"))
    return reject(reason, "DeepSeek FP4 Package target differs");
  if (!same(package->quantization_id, quantization_id))
    return reject(reason, "DeepSeek FP4 Package quantization differs");
  if (package->slot_bytes != block_bytes || package->block_alignment != 4096)
    return reject(reason, "DeepSeek FP4 Package block geometry differs");
  if (package->workspace_bytes_per_token != expert_workspace ||
      !supported_capacity(
          static_cast<std::int64_t>(package->workspace_max_tokens)))
    return reject(reason, "DeepSeek FP4 Package workspace differs");
  if (package->view_count != 6 || package->views == nullptr)
    return reject(reason, "DeepSeek FP4 Package view table differs");
  constexpr std::array<const char*, 6> roles{
      "w1_weight_fp4", "w1_scale_e8m0", "w2_weight_fp4",
      "w2_scale_e8m0", "w3_weight_fp4", "w3_scale_e8m0"};
  constexpr std::array<std::int64_t, 6> rows{
      intermediate, intermediate, hidden, hidden, intermediate, intermediate};
  constexpr std::array<std::int64_t, 6> columns{
      hidden, 160, intermediate, 72, hidden, 160};
  for (std::size_t index = 0; index < 6; ++index) {
    const auto& view = package->views[index];
    const auto dtype = index % 2 == 0 ? ScalarType::nvfp4_packed
                                      : ScalarType::uint8;
    if (!same(view.role, roles[index]) || view.offset != block_offsets[index] ||
        view.bytes != block_lengths[index] ||
        !matrix(view, dtype, block_lengths[index], rows[index], columns[index])) {
      return reject(reason, "DeepSeek FP4 Block view differs");
    }
  }
  return true;
}

bool validate_routed_node(void*, const ResidentNodeDescriptorV1* node,
                          const RoutedDomainDescriptorV1* domain,
                          const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  const std::int64_t capacity =
      node != nullptr && node->input_count >= 1 && node->inputs != nullptr
          ? node->inputs[0].shape[0]
          : 0;
  if (node == nullptr || domain == nullptr || !same(node->kernel_id, routed_id) ||
      !same(node->target_sm, "sm_121") || !supported_capacity(capacity) ||
      node->workspace_bytes != static_cast<std::size_t>(capacity) * expert_workspace ||
      node->workspace_alignment != 256 || node->input_count != 3 ||
      node->inputs == nullptr || node->output_count != 1 || node->outputs == nullptr ||
      node->mutable_state_count != 0 || node->resident_operand_count != 0 ||
      domain->expert_id_start != 0 ||
      domain->expert_count != experts || domain->top_k != top_k ||
      !matrix(node->inputs[0], ScalarType::bf16, capacity * hidden * 2,
              capacity, hidden) ||
      !matrix(node->inputs[1], ScalarType::int32, capacity * top_k * 4,
              capacity, top_k) ||
      !matrix(node->inputs[2], ScalarType::fp32, capacity * top_k * 4,
              capacity, top_k) ||
      !matrix(node->outputs[0], ScalarType::fp32, capacity * hidden * 4,
              capacity, hidden)) {
    return reject(reason, "DeepSeek routed node/domain differs");
  }
  return true;
}

struct RoutedInstance final {
  ActivationInput activation;
  std::size_t capacity{};
  std::array<CUmodule, 6> modules{};
  CUfunction quant_hidden{}, up{}, quant_swiglu{}, down{};
  CUfunction weighted_swiglu{}, add{}, add_fp32{};
  CUfunction group_pack{}, group_weighted_swiglu{}, group_add{};
  // Single-token FP4 twin (cuda/fp4_gemv_m1.cu, bit-exact with gemm_up /
  // gemm_down); MIRAGE_V41_AOT_FP4_GEMM keeps every launch on the AOT cubins.
  bool fp4_twin{};
  CUfunction fp4_gemv_k5120{}, fp4_down_combine{};
  RoutedInstance(const ActivationInput& value, std::size_t tokens)
      : activation(value), capacity(tokens) {}
  ~RoutedInstance() noexcept {
    const CurrentContext context(activation.expected_context);
    for (std::size_t index = modules.size(); index-- > 0;) {
      pdl_modules().remove(modules[index]);
      if (modules[index] != nullptr &&
          cuModuleUnload(modules[index]) != CUDA_SUCCESS) std::terminate();
    }
  }
};

void* create_routed(const void* opaque, const PackageKernelDescriptor* package,
                    const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  const auto* activation = static_cast<const ActivationInput*>(opaque);
  if (activation == nullptr || activation->expected_context == nullptr ||
      !valid_attention_profile(activation->attention_profile) ||
      !activation->context_owner || !validate_package(package, reason) ||
      !current_sm121(activation->expected_context)) return nullptr;
  try {
    auto instance =
        std::make_unique<RoutedInstance>(*activation,
                                         package->workspace_max_tokens);
    if (!load_function(instance->modules[0], instance->quant_hidden,
                       e::quant_hidden_cubin, "act_quant_kernel__kernel", 2048) ||
        !load_function(instance->modules[1], instance->up, e::gemm_up_cubin,
                       "fp4_gemm_kernel__kernel", 14336) ||
        !load_function(instance->modules[2], instance->quant_swiglu,
                       e::quant_swiglu_cubin, "act_quant_kernel__kernel", 2048) ||
        !load_function(instance->modules[3], instance->down, e::gemm_down_cubin,
                       "fp4_gemm_kernel__kernel", 14336) ||
        cuModuleLoadData(&instance->modules[4], e::glue_cubin) != CUDA_SUCCESS ||
        cuModuleGetFunction(&instance->weighted_swiglu, instance->modules[4],
                            "deepseek_v41_weighted_swiglu") != CUDA_SUCCESS ||
        cuModuleGetFunction(&instance->add, instance->modules[4],
                            "deepseek_v41_add_bf16_to_fp32") != CUDA_SUCCESS ||
        cuModuleGetFunction(&instance->add_fp32, instance->modules[4],
                            "deepseek_v41_add_fp32") != CUDA_SUCCESS ||
        cuModuleGetFunction(&instance->group_pack, instance->modules[4],
                            "deepseek_v41_group_pack_fp8") != CUDA_SUCCESS ||
        cuModuleGetFunction(&instance->group_weighted_swiglu,
                            instance->modules[4],
                            "deepseek_v41_group_weighted_swiglu") != CUDA_SUCCESS ||
        cuModuleGetFunction(&instance->group_add, instance->modules[4],
                            "deepseek_v41_group_add_bf16_to_fp32") !=
            CUDA_SUCCESS ||
        cuFuncLoad(instance->weighted_swiglu) != CUDA_SUCCESS ||
        cuFuncLoad(instance->add) != CUDA_SUCCESS ||
        cuFuncLoad(instance->add_fp32) != CUDA_SUCCESS ||
        cuFuncLoad(instance->group_pack) != CUDA_SUCCESS ||
        cuFuncLoad(instance->group_weighted_swiglu) != CUDA_SUCCESS ||
        cuFuncLoad(instance->group_add) != CUDA_SUCCESS) {
      return reject(reason, "DeepSeek routed function preload failed"), nullptr;
    }
    instance->fp4_twin = std::getenv("MIRAGE_V41_AOT_FP4_GEMM") == nullptr;
    if (instance->fp4_twin &&
        (!load_function(instance->modules[5], instance->fp4_gemv_k5120,
                        e::fp4_gemv_cubin, "mirage_v41_fp4_gemv_m1_k5120") ||
         cuModuleGetFunction(&instance->fp4_down_combine, instance->modules[5],
                             "mirage_v41_fp4_down_combine_k2304") !=
             CUDA_SUCCESS ||
         cuFuncLoad(instance->fp4_down_combine) != CUDA_SUCCESS)) {
      return reject(reason, "DeepSeek routed FP4 twin preload failed"), nullptr;
    }
    // Programmatic dependent launches for the glue and FP4 twin kernels
    // (PdlModules; the twin module is null under MIRAGE_V41_AOT_FP4_GEMM).
    pdl_modules().add(instance->modules[4]);
    pdl_modules().add(instance->modules[5]);
    return instance.release();
  } catch (...) {
    reject(reason, "DeepSeek routed activation exception");
    return nullptr;
  }
}

void destroy_routed(void* opaque) noexcept {
  delete static_cast<RoutedInstance*>(opaque);
}

// Single-token routed stage on the FP4 twin, output bit-identical to the AOT
// per-route loops of launch_routed and launch_owner_subset
// (tests/v41_fp4_gemv_test.cu runs both sequences and both Plugin entries):
//   quant_hidden; ONE launch for all gate/up GEMVs (2 per route);
//   weighted_swiglu per route (admitted glue kernel, in place over its gate
//   row); ONE quant_swiglu over all SwiGLU rows; ONE launch for all down
//   GEMVs that also performs, per output column, the FP32 accumulation of the
//   AOT loop: +0, then add_bf16_to_fp32 of every route in ascending expert id
//   into rank 0 or rank 1, then rank0 + rank1 (add_fp32). With no rank-1
//   route that last add is rank0 + (+0) = rank0 bit for bit: rank0 starts at
//   +0 and FADD without FTZ yields -0 only from -0 + -0, so it is never -0,
//   and x + (+0) returns x for every other x (NaN results are FADD outputs).
// Token 0's 52,480 B workspace slice plus the not yet written FP32 output
// (up rows 4-5, consumed before the combine writes it) hold the temporaries:
//   [0, 27648)      gate rows 0-5, then SwiGLU rows 0-5 (quant input)
//   [27648, 46080)  up rows 0-3, then SwiGLU FP8 rows 0-5 + scales at 41472
//   [46080, 51360)  hidden FP8 + scales
constexpr std::size_t twin_up_low = 27'648, twin_input = 46'080,
                      twin_input_scale = 51'200, twin_swiglu_scale = 41'472;
static_assert(twin_input_scale + 160 <= expert_workspace &&
              twin_up_low + 4 * intermediate * sizeof(std::uint16_t) <= twin_input &&
              twin_up_low + top_k * intermediate <= twin_swiglu_scale &&
              twin_swiglu_scale + top_k * 72 <= twin_input &&
              2 * intermediate * sizeof(std::uint16_t) <= hidden * sizeof(float));

// One route of the token, in the order the AOT loop visits them (ascending
// expert id): its 18.8 MB block, weighted_swiglu slot and accumulator.
struct TwinRoute {
  const std::uint8_t* block;
  int slot;
  bool rank1;
};

// 1 <= count <= 6 routes of one token; `output` is its FP32 [5120] result.
bool launch_twin_token(RoutedInstance& instance, CUdeviceptr input,
                       CUdeviceptr route_weights, CUdeviceptr output,
                       std::uintptr_t base,
                       const std::array<TwinRoute, top_k>& routes,
                       std::size_t count, CUstream stream) noexcept {
  if (count == 0 || count > top_k) return false;
  CUdeviceptr gate = base, input_fp8 = base + twin_input,
              input_scale = base + twin_input_scale,
              swiglu_fp8 = base + twin_up_low,
              swiglu_scale = base + twin_swiglu_scale;
  constexpr std::size_t row = intermediate * sizeof(std::uint16_t);
  if (!launch_act_quant(instance.quant_hidden, input, input_fp8, input_scale, 160,
                    stream)) return false;
  MirageV41Fp4Batch up{};
  MirageV41Fp4DownCombine down{};
  std::array<CUdeviceptr, top_k> up_rows{};
  up.count = static_cast<int>(2 * count);
  down.count = static_cast<int>(count);
  down.out = reinterpret_cast<float*>(output);
  for (std::size_t index = 0; index < count; ++index) {
    const auto* block = routes[index].block;
    up_rows[index] = index < 4 ? base + twin_up_low + index * row
                               : output + (index - 4) * row;
    for (std::size_t half = 0; half < 2; ++half) {
      const auto matrix = 2 * index + half;
      up.a[matrix] = reinterpret_cast<const std::uint8_t*>(input_fp8);
      up.sa[matrix] = reinterpret_cast<const std::uint8_t*>(input_scale);
      up.b[matrix] = block + block_offsets[half != 0 ? 4 : 0];
      up.sb[matrix] = block + block_offsets[half != 0 ? 5 : 1];
      up.c[matrix] = reinterpret_cast<std::uint16_t*>(
          half != 0 ? up_rows[index] : gate + index * row);
    }
    down.a[index] = reinterpret_cast<const std::uint8_t*>(
        swiglu_fp8 + index * intermediate);
    down.sa[index] = reinterpret_cast<const std::uint8_t*>(
        swiglu_scale + index * 72);
    down.b[index] = block + block_offsets[2];
    down.sb[index] = block + block_offsets[3];
    if (routes[index].rank1) down.rank1_mask |= 1U << index;
  }
  int columns = static_cast<int>(intermediate);
  std::array<void*, 2> up_arguments{&up, &columns};
  if (launch_kernel(instance.fp4_gemv_k5120,
                     static_cast<unsigned>(2 * count * intermediate / 32), 1, 1,
                     MIRAGE_V41_FP4_GEMV_THREADS, 1, 1, 0, stream,
                     up_arguments.data(), nullptr) != CUDA_SUCCESS) {
    return false;
  }
  for (std::size_t index = 0; index < count; ++index) {
    CUdeviceptr row_gate = gate + index * row, row_up = up_rows[index];
    int slot = routes[index].slot;
    std::array<void*, 5> activation_arguments{
        &row_gate, &row_up, &route_weights, &slot, &row_gate};
    if (launch_kernel(instance.weighted_swiglu, 9, 1, 1, 256, 1, 1, 0, stream,
                       activation_arguments.data(), nullptr) != CUDA_SUCCESS) {
      return false;
    }
  }
  std::array<void*, 1> down_arguments{&down};
  return launch_act_quant(instance.quant_swiglu, gate, swiglu_fp8, swiglu_scale,
                      72, stream, static_cast<int>(count)) &&
         launch_kernel(instance.fp4_down_combine, MIRAGE_V41_FP4_COMBINE_GRID,
                        1, 1, MIRAGE_V41_FP4_COMBINE_THREADS, 1, 1, 0, stream,
                        down_arguments.data(), nullptr) == CUDA_SUCCESS;
}

bool launch_routed_twin(RoutedInstance& instance,
                        const RoutedExpertLaunchV1& request,
                        CUstream stream) noexcept {
  std::array<std::size_t, top_k> order{0, 1, 2, 3, 4, 5};
  std::sort(order.begin(), order.end(), [&](std::size_t left,
                                             std::size_t right) {
    return request.routes[left].expert_id < request.routes[right].expert_id;
  });
  std::array<TwinRoute, top_k> routes{};
  for (std::size_t index = 0; index < top_k; ++index) {
    const auto& route = request.routes[order[index]];
    routes[index] = {static_cast<const std::uint8_t*>(route.device_block),
                     static_cast<int>(order[index]), route.expert_id >= 192};
  }
  return launch_twin_token(
      instance, reinterpret_cast<std::uintptr_t>(request.inputs[0]),
      reinterpret_cast<std::uintptr_t>(request.inputs[2]),
      reinterpret_cast<std::uintptr_t>(request.outputs[0]),
      reinterpret_cast<std::uintptr_t>(request.workspace), routes, top_k,
      stream);
}

std::int32_t launch_routed(void* opaque,
                           const RoutedExpertLaunchV1* request) noexcept {
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto incompatible =
      static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  auto* instance = static_cast<RoutedInstance*>(opaque);
  if (instance == nullptr || request == nullptr || request->descriptor == nullptr ||
      request->domain == nullptr || request->routes == nullptr ||
      request->inputs == nullptr || request->outputs == nullptr ||
      request->workspace == nullptr ||
      reinterpret_cast<std::uintptr_t>(request->workspace) % 256 != 0 ||
      reinterpret_cast<std::uintptr_t>(request->stream) <= 2) return invalid;
  if (!validate_routed_node(instance, request->descriptor, request->domain,
                            nullptr)) return incompatible;
  if (!supported_capacity(static_cast<std::int64_t>(request->tokens)) ||
      request->tokens > static_cast<std::size_t>(
                            request->descriptor->inputs[0].shape[0]) ||
      request->route_count != request->tokens * top_k ||
      request->workspace_bytes != request->descriptor->workspace_bytes) {
    return invalid;
  }
  for (std::size_t token = 0; token < request->tokens; ++token) {
    for (std::size_t slot = 0; slot < top_k; ++slot) {
      const auto route = token * top_k + slot;
      const auto& binding = request->routes[route];
      if (binding.layer_id != request->domain->layer_id ||
          binding.expert_id >= experts ||
          binding.expected_generation == 0 || binding.device_block == nullptr ||
          binding.block_bytes != block_bytes ||
          reinterpret_cast<std::uintptr_t>(binding.device_block) % 4096 != 0) {
        return invalid;
      }
      for (std::size_t prior = 0; prior < slot; ++prior) {
        const auto& previous = request->routes[token * top_k + prior];
        if (binding.expert_id == previous.expert_id ||
            binding.page_index == previous.page_index) return invalid;
      }
    }
  }
  CUcontext current{};
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      current != instance->activation.expected_context) return failure;
  const auto stream = static_cast<CUstream>(request->stream);
  const int trace_layer = ffn_layer(*request->descriptor, ".experts");
  if ((request->tokens == 1 || request->tokens == 16) &&
      instance->activation.layer_route_ids_trace != nullptr && trace_layer >= 0 &&
      static_cast<std::size_t>(trace_layer) <
          instance->activation.layer_trace_count &&
      cuMemcpyDtoHAsync(
          static_cast<std::byte*>(instance->activation.layer_route_ids_trace) +
              static_cast<std::size_t>(trace_layer) * request->tokens * top_k *
                  sizeof(std::int32_t),
          reinterpret_cast<CUdeviceptr>(request->inputs[1]),
          request->tokens * top_k * sizeof(std::int32_t), stream) != CUDA_SUCCESS) {
    return failure;
  }
  if (request->tokens == 1 &&
      instance->activation.layer_route_weights_trace != nullptr &&
      trace_layer >= 0 && static_cast<std::size_t>(trace_layer) <
                              instance->activation.layer_trace_count &&
      cuMemcpyDtoHAsync(
          static_cast<std::byte*>(instance->activation.layer_route_weights_trace) +
              static_cast<std::size_t>(trace_layer) * top_k * sizeof(float),
          reinterpret_cast<CUdeviceptr>(request->inputs[2]),
          top_k * sizeof(float), stream) != CUDA_SUCCESS) {
    return failure;
  }
  const auto expert_trace = [&](const void* target) {
    return target != nullptr && trace_layer >= 0 &&
           static_cast<std::size_t>(trace_layer) <
               instance->activation.layer_trace_count;
  };
  if (request->tokens == 1 && instance->fp4_twin &&
      !expert_trace(instance->activation.layer_expert_gate_trace) &&
      !expert_trace(instance->activation.layer_expert_up_trace) &&
      !expert_trace(instance->activation.layer_expert_activation_trace) &&
      !expert_trace(instance->activation.layer_expert_trace)) {
    return launch_routed_twin(*instance, *request, stream) ? 0 : failure;
  }
  for (std::size_t token = 0; token < request->tokens; ++token) {
    const auto base = reinterpret_cast<std::uintptr_t>(request->workspace) +
                      token * expert_workspace;
    CUdeviceptr input_fp8 = base;
    CUdeviceptr input_scale = base + 5120;
    CUdeviceptr gate = base + 5376;
    CUdeviceptr up = base + 9984;
    CUdeviceptr swiglu = base + 14592;
    CUdeviceptr swiglu_fp8 = base + 19200;
    CUdeviceptr swiglu_scale = base + 21504;
    CUdeviceptr expert_output = base + 21760;
    CUdeviceptr rank1 = base + 32000;
    CUdeviceptr input = reinterpret_cast<std::uintptr_t>(request->inputs[0]) +
                        token * hidden * 2;
    CUdeviceptr route_weights =
        reinterpret_cast<std::uintptr_t>(request->inputs[2]) +
        token * top_k * sizeof(float);
    CUdeviceptr output = reinterpret_cast<std::uintptr_t>(request->outputs[0]) +
                         token * hidden * 4;
    if (cuMemsetD8Async(output, 0, hidden * 4, stream) != CUDA_SUCCESS ||
        cuMemsetD8Async(rank1, 0, hidden * 4, stream) != CUDA_SUCCESS ||
        !launch_act_quant(instance->quant_hidden, input, input_fp8, input_scale,
                      160, stream)) return failure;
    std::array<std::size_t, top_k> order{0, 1, 2, 3, 4, 5};
    std::sort(order.begin(), order.end(), [&](std::size_t left,
                                               std::size_t right) {
      return request->routes[token * top_k + left].expert_id <
             request->routes[token * top_k + right].expert_id;
    });
    for (const auto slot : order) {
      const auto route = token * top_k + slot;
      const auto block = reinterpret_cast<std::uintptr_t>(
          request->routes[route].device_block);
      if (!launch_gemm(instance->up, input_fp8, block + block_offsets[0], gate,
                       input_scale, block + block_offsets[1], 18, 14336,
                       stream) ||
          !launch_gemm(instance->up, input_fp8, block + block_offsets[4], up,
                       input_scale, block + block_offsets[5], 18, 14336,
                       stream)) {
        return failure;
      }
      const auto trace_expert = [&](void* target, CUdeviceptr source) {
        return request->tokens != 1 || target == nullptr || trace_layer < 0 ||
             static_cast<std::size_t>(trace_layer) >=
                 instance->activation.layer_trace_count ||
             cuMemcpyDtoHAsync(
                 static_cast<std::byte*>(target) +
                     (static_cast<std::size_t>(trace_layer) * top_k + slot) *
                         intermediate * sizeof(std::uint16_t),
                 source, intermediate * sizeof(std::uint16_t), stream) ==
                 CUDA_SUCCESS;
      };
      if (!trace_expert(instance->activation.layer_expert_gate_trace, gate) ||
          !trace_expert(instance->activation.layer_expert_up_trace, up)) {
        return failure;
      }
      int local_slot = static_cast<int>(slot);
      std::array<void*, 5> activation_arguments{
          &gate, &up, &route_weights, &local_slot, &swiglu};
      if (launch_kernel(instance->weighted_swiglu, 9, 1, 1, 256, 1, 1,
                         0, stream, activation_arguments.data(), nullptr) !=
              CUDA_SUCCESS ||
          !trace_expert(instance->activation.layer_expert_activation_trace,
                        swiglu) ||
          !launch_act_quant(instance->quant_swiglu, swiglu, swiglu_fp8,
                        swiglu_scale, 72, stream) ||
          !launch_gemm(instance->down, swiglu_fp8, block + block_offsets[2],
                       expert_output, swiglu_scale, block + block_offsets[3],
                       40, 14336, stream)) return failure;
      if (request->tokens == 1 &&
          instance->activation.layer_expert_trace != nullptr &&
          trace_layer >= 0 &&
          static_cast<std::size_t>(trace_layer) <
              instance->activation.layer_trace_count &&
          cuMemcpyDtoHAsync(
              static_cast<std::byte*>(instance->activation.layer_expert_trace) +
                  (static_cast<std::size_t>(trace_layer) * top_k + slot) *
                      hidden * sizeof(std::uint16_t),
              expert_output, hidden * sizeof(std::uint16_t), stream) !=
              CUDA_SUCCESS) {
        return failure;
      }
      CUdeviceptr accumulator =
          request->routes[route].expert_id < 192 ? output : rank1;
      std::array<void*, 2> add_arguments{&expert_output, &accumulator};
      if (launch_kernel(instance->add, 20, 1, 1, 256, 1, 1, 0, stream,
                         add_arguments.data(), nullptr) != CUDA_SUCCESS) {
        return failure;
      }
    }
    std::array<void*, 2> reduce_arguments{&rank1, &output};
    if (launch_kernel(instance->add_fp32, 20, 1, 1, 256, 1, 1, 0, stream,
                       reduce_arguments.data(), nullptr) != CUDA_SUCCESS) {
      return failure;
    }
  }
  return 0;
}

bool valid_device_range(const void* pointer, std::size_t bytes,
                        std::size_t alignment) noexcept {
  const auto address = reinterpret_cast<std::uintptr_t>(pointer);
  return address != 0 && bytes != 0 && alignment != 0 &&
         address % alignment == 0 &&
         address <= std::numeric_limits<std::uintptr_t>::max() - bytes;
}

bool ranges_overlap(const void* left, std::size_t left_bytes,
                    const void* right, std::size_t right_bytes) noexcept {
  const auto a = reinterpret_cast<std::uintptr_t>(left);
  const auto b = reinterpret_cast<std::uintptr_t>(right);
  return a < b + right_bytes && b < a + left_bytes;
}

KernelStatusV1 launch_grouped_owner_subset(
    RoutedInstance& instance, const RoutedOwnerSubsetLaunch& request,
    CUstream stream) noexcept {
  if (request.route_count == 0) return KernelStatusV1::success;
  const auto begin = reinterpret_cast<std::uintptr_t>(request.workspace);
  WorkspaceCursor cursor{begin, begin + request.workspace_bytes};
  auto all_fp8 = cursor.take(max_tokens * hidden);
  auto all_scale = cursor.take(max_tokens * 160);
  auto packed_fp8 = cursor.take(max_tokens * hidden);
  auto packed_scale = cursor.take(max_tokens * 160);
  auto gate = cursor.take(max_tokens * intermediate * 2);
  auto up = cursor.take(max_tokens * intermediate * 2);
  auto swiglu = cursor.take(max_tokens * intermediate * 2);
  auto swiglu_fp8 = cursor.take(max_tokens * intermediate);
  auto swiglu_scale = cursor.take(max_tokens * 72);
  auto down = cursor.take(max_tokens * hidden * 2);
  if (all_fp8 == 0 || all_scale == 0 || packed_fp8 == 0 ||
      packed_scale == 0 || gate == 0 || up == 0 || swiglu == 0 ||
      swiglu_fp8 == 0 || swiglu_scale == 0 || down == 0) {
    return KernelStatusV1::invalid_launch;
  }
  auto hidden_input = reinterpret_cast<CUdeviceptr>(request.hidden);
  auto route_weights = reinterpret_cast<CUdeviceptr>(request.route_weights);
  auto partial = reinterpret_cast<CUdeviceptr>(request.partial);
  if (!launch_act_quant(instance.quant_hidden, hidden_input, all_fp8, all_scale,
                    160, stream, static_cast<int>(request.tokens))) {
    return KernelStatusV1::launch_failure;
  }

  std::array<std::size_t, max_tokens * top_k> sorted{};
  for (std::size_t index = 0; index < request.route_count; ++index)
    sorted[index] = index;
  std::sort(sorted.begin(), sorted.begin() + request.route_count,
            [&](std::size_t left, std::size_t right) {
              const auto a = request.routes[left].expert_id;
              const auto b = request.routes[right].expert_id;
              return a == b ? request.ordinals[left] < request.ordinals[right]
                            : a < b;
            });
  for (std::size_t first_route = 0; first_route < request.route_count;) {
    std::size_t last_route = first_route + 1;
    const auto expert = request.routes[sorted[first_route]].expert_id;
    while (last_route < request.route_count &&
           request.routes[sorted[last_route]].expert_id == expert)
      ++last_route;
    const auto count = last_route - first_route;
    if (count > max_tokens) return KernelStatusV1::invalid_launch;
    const int rows = static_cast<int>(count);
    std::uint64_t first{}, second{};
    for (std::size_t row = 0; row < count; ++row) {
      const auto ordinal = request.ordinals[sorted[first_route + row]];
      (row < 8 ? first : second) |=
          static_cast<std::uint64_t>(ordinal) << ((row & 7) * 8);
    }
    std::array<void*, 6> pack_args{&all_fp8, &all_scale, &packed_fp8,
                                   &packed_scale, &first, &second};
    const auto block = reinterpret_cast<std::uintptr_t>(
        request.routes[sorted[first_route]].device_block);
    if (launch_kernel(instance.group_pack, 20, rows, 1, 256, 1, 1, 0,
                       stream, pack_args.data(), nullptr) != CUDA_SUCCESS ||
        !launch_gemm(instance.up, packed_fp8, block + block_offsets[0], gate,
                     packed_scale, block + block_offsets[1], 18, 14336,
                     stream, rows) ||
        !launch_gemm(instance.up, packed_fp8, block + block_offsets[4], up,
                     packed_scale, block + block_offsets[5], 18, 14336,
                     stream, rows)) {
      return KernelStatusV1::launch_failure;
    }
    std::array<void*, 6> weighted_args{&gate, &up, &route_weights,
                                       &swiglu, &first, &second};
    if (launch_kernel(instance.group_weighted_swiglu, 9, rows, 1,
                       256, 1, 1, 0, stream, weighted_args.data(), nullptr) !=
            CUDA_SUCCESS ||
        !launch_act_quant(instance.quant_swiglu, swiglu, swiglu_fp8,
                      swiglu_scale, 72, stream, rows) ||
        !launch_gemm(instance.down, swiglu_fp8, block + block_offsets[2],
                     down, swiglu_scale, block + block_offsets[3], 40,
                     14336, stream, rows)) {
      return KernelStatusV1::launch_failure;
    }
    std::array<void*, 4> add_args{&down, &partial, &first, &second};
    if (launch_kernel(instance.group_add, 20, rows, 1, 256, 1, 1, 0,
                       stream, add_args.data(), nullptr) != CUDA_SUCCESS) {
      return KernelStatusV1::launch_failure;
    }
    first_route = last_route;
  }
  return KernelStatusV1::success;
}

KernelStatusV1 launch_owner_subset(
    RoutedInstance& instance, const RoutedOwnerSubsetLaunch& request) noexcept {
  if (request.descriptor == nullptr || request.domain == nullptr ||
      request.tokens == 0 || request.tokens > instance.capacity ||
      !supported_capacity(static_cast<std::int64_t>(request.tokens)) ||
      request.owner > 1 || request.route_count > request.tokens * top_k ||
      (request.route_count != 0 &&
       (request.routes == nullptr || request.ordinals == nullptr ||
        request.expected_expert_ids == nullptr)) ||
      request.workspace_bytes != request.descriptor->workspace_bytes ||
      reinterpret_cast<std::uintptr_t>(request.stream) <= 2) {
    return KernelStatusV1::invalid_launch;
  }
  if (!validate_routed_node(&instance, request.descriptor, request.domain,
                            nullptr)) {
    return KernelStatusV1::incompatible_descriptor;
  }
  if (request.descriptor->inputs[0].shape[0] !=
      static_cast<std::int64_t>(instance.capacity)) {
    return KernelStatusV1::incompatible_descriptor;
  }

  const auto hidden_bytes = request.tokens * hidden * sizeof(std::uint16_t);
  const auto weights_bytes = request.tokens * top_k * sizeof(float);
  const auto partial_bytes = request.tokens * hidden * sizeof(float);
  const std::array<const void*, 4> fixed{
      request.hidden, request.route_weights, request.partial, request.workspace};
  const std::array<std::size_t, 4> fixed_bytes{
      hidden_bytes, weights_bytes, partial_bytes, request.workspace_bytes};
  const std::array<std::size_t, 4> fixed_alignment{16, 16, 16, 256};
  for (std::size_t index = 0; index < fixed.size(); ++index) {
    if (!valid_device_range(fixed[index], fixed_bytes[index],
                            fixed_alignment[index])) {
      return KernelStatusV1::invalid_launch;
    }
    for (std::size_t prior = 0; prior < index; ++prior) {
      if (ranges_overlap(fixed[index], fixed_bytes[index], fixed[prior],
                         fixed_bytes[prior])) {
        return KernelStatusV1::invalid_launch;
      }
    }
  }

  const auto owner_begin = request.owner * 192U;
  const auto owner_end = owner_begin + 192U;
  for (std::size_t index = 0; index < request.route_count; ++index) {
    const auto ordinal = request.ordinals[index];
    const auto& binding = request.routes[index];
    if (ordinal >= request.tokens * top_k ||
        (index != 0 && ordinal <= request.ordinals[index - 1]) ||
        request.expected_expert_ids[index] != binding.expert_id ||
        binding.layer_id != request.domain->layer_id ||
        binding.expert_id < owner_begin || binding.expert_id >= owner_end ||
        binding.expected_generation == 0 || binding.device_block == nullptr ||
        binding.block_bytes != block_bytes ||
        !valid_device_range(binding.device_block, binding.block_bytes, 4096)) {
      return KernelStatusV1::invalid_launch;
    }
    for (std::size_t prior = 0; prior < index; ++prior) {
      const auto& previous = request.routes[prior];
      if (request.ordinals[prior] / top_k == ordinal / top_k &&
          previous.expert_id == binding.expert_id) {
        return KernelStatusV1::invalid_launch;
      }
      if (previous.expert_id == binding.expert_id) {
        if (previous.layer_id != binding.layer_id ||
            previous.page_index != binding.page_index ||
            previous.expected_generation != binding.expected_generation ||
            previous.device_block != binding.device_block ||
            previous.block_bytes != binding.block_bytes) {
          return KernelStatusV1::invalid_launch;
        }
      } else if (previous.page_index == binding.page_index ||
                 ranges_overlap(previous.device_block, previous.block_bytes,
                                binding.device_block, binding.block_bytes)) {
        return KernelStatusV1::invalid_launch;
      }
    }
    for (std::size_t fixed_index = 0; fixed_index < fixed.size(); ++fixed_index) {
      if (ranges_overlap(binding.device_block, binding.block_bytes,
                         fixed[fixed_index], fixed_bytes[fixed_index])) {
        return KernelStatusV1::invalid_launch;
      }
    }
  }

  CUcontext current{};
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      current != instance.activation.expected_context) {
    return KernelStatusV1::launch_failure;
  }
  const auto stream = static_cast<CUstream>(request.stream);
  if (cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(request.partial), 0,
                      partial_bytes, stream) != CUDA_SUCCESS) {
    return KernelStatusV1::launch_failure;
  }
  if (request.tokens == max_tokens)
    return launch_grouped_owner_subset(instance, request, stream);
  // One token: the same routes, slots and accumulation order on the FP4 twin
  // (MIRAGE_V41_AOT_FP4_GEMM keeps the loop below). No route leaves the
  // zeroed partial, like the loop.
  if (request.tokens == 1 && instance.fp4_twin) {
    if (request.route_count == 0) return KernelStatusV1::success;
    std::array<std::size_t, top_k> selected{};
    for (std::size_t index = 0; index < request.route_count; ++index)
      selected[index] = index;
    // Same insertion sort as the loop; expert ids are distinct per token.
    for (std::size_t index = 1; index < request.route_count; ++index) {
      const auto value = selected[index];
      std::size_t position = index;
      while (position != 0 &&
             request.routes[value].expert_id <
                 request.routes[selected[position - 1]].expert_id) {
        selected[position] = selected[position - 1];
        --position;
      }
      selected[position] = value;
    }
    std::array<TwinRoute, top_k> routes{};
    for (std::size_t order = 0; order < request.route_count; ++order) {
      const auto index = selected[order];
      routes[order] = {
          static_cast<const std::uint8_t*>(request.routes[index].device_block),
          static_cast<int>(request.ordinals[index] % top_k), false};
    }
    return launch_twin_token(
               instance, reinterpret_cast<std::uintptr_t>(request.hidden),
               reinterpret_cast<std::uintptr_t>(request.route_weights),
               reinterpret_cast<std::uintptr_t>(request.partial),
               reinterpret_cast<std::uintptr_t>(request.workspace), routes,
               request.route_count, stream)
               ? KernelStatusV1::success
               : KernelStatusV1::launch_failure;
  }

  for (std::size_t token = 0; token < request.tokens; ++token) {
    std::array<std::size_t, top_k> selected{};
    std::size_t selected_count{};
    for (std::size_t index = 0; index < request.route_count; ++index) {
      if (request.ordinals[index] / top_k == token) {
        selected[selected_count++] = index;
      }
    }
    if (selected_count == 0) continue;
    for (std::size_t index = 1; index < selected_count; ++index) {
      const auto value = selected[index];
      std::size_t position = index;
      while (position != 0 &&
             request.routes[value].expert_id <
                 request.routes[selected[position - 1]].expert_id) {
        selected[position] = selected[position - 1];
        --position;
      }
      selected[position] = value;
    }

    const auto base = reinterpret_cast<std::uintptr_t>(request.workspace) +
                      token * expert_workspace;
    CUdeviceptr input_fp8 = base;
    CUdeviceptr input_scale = base + 5120;
    CUdeviceptr gate = base + 5376;
    CUdeviceptr up = base + 9984;
    CUdeviceptr swiglu = base + 14592;
    CUdeviceptr swiglu_fp8 = base + 19200;
    CUdeviceptr swiglu_scale = base + 21504;
    CUdeviceptr expert_output = base + 21760;
    CUdeviceptr input = reinterpret_cast<std::uintptr_t>(request.hidden) +
                        token * hidden * sizeof(std::uint16_t);
    CUdeviceptr route_weights =
        reinterpret_cast<std::uintptr_t>(request.route_weights) +
        token * top_k * sizeof(float);
    CUdeviceptr partial = reinterpret_cast<std::uintptr_t>(request.partial) +
                          token * hidden * sizeof(float);
    if (!launch_act_quant(instance.quant_hidden, input, input_fp8, input_scale, 160,
                      stream)) {
      return KernelStatusV1::launch_failure;
    }
    for (std::size_t order = 0; order < selected_count; ++order) {
      const auto index = selected[order];
      const auto block = reinterpret_cast<std::uintptr_t>(
          request.routes[index].device_block);
      if (!launch_gemm(instance.up, input_fp8, block + block_offsets[0], gate,
                       input_scale, block + block_offsets[1], 18, 14336,
                       stream) ||
          !launch_gemm(instance.up, input_fp8, block + block_offsets[4], up,
                       input_scale, block + block_offsets[5], 18, 14336,
                       stream)) {
        return KernelStatusV1::launch_failure;
      }
      int slot = static_cast<int>(request.ordinals[index] % top_k);
      std::array<void*, 5> activation_arguments{
          &gate, &up, &route_weights, &slot, &swiglu};
      if (launch_kernel(instance.weighted_swiglu, 9, 1, 1, 256, 1, 1, 0,
                         stream, activation_arguments.data(), nullptr) !=
              CUDA_SUCCESS ||
          !launch_act_quant(instance.quant_swiglu, swiglu, swiglu_fp8,
                        swiglu_scale, 72, stream) ||
          !launch_gemm(instance.down, swiglu_fp8, block + block_offsets[2],
                       expert_output, swiglu_scale, block + block_offsets[3],
                       40, 14336, stream)) {
        return KernelStatusV1::launch_failure;
      }
      std::array<void*, 2> add_arguments{&expert_output, &partial};
      if (launch_kernel(instance.add, 20, 1, 1, 256, 1, 1, 0, stream,
                         add_arguments.data(), nullptr) != CUDA_SUCCESS) {
        return KernelStatusV1::launch_failure;
      }
    }
  }
  return KernelStatusV1::success;
}

KernelStatusV1 add_owner_partial(
    RoutedInstance& instance, const RoutedOwnerAddLaunch& request) noexcept {
  if (request.tokens == 0 || request.tokens > instance.capacity ||
      !supported_capacity(static_cast<std::int64_t>(request.tokens)) ||
      reinterpret_cast<std::uintptr_t>(request.stream) <= 2) {
    return KernelStatusV1::invalid_launch;
  }
  const auto bytes = request.tokens * hidden * sizeof(float);
  if (!valid_device_range(request.rank1, bytes, 16) ||
      !valid_device_range(request.rank0, bytes, 16) ||
      ranges_overlap(request.rank1, bytes, request.rank0, bytes)) {
    return KernelStatusV1::invalid_launch;
  }
  CUcontext current{};
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      current != instance.activation.expected_context) {
    return KernelStatusV1::launch_failure;
  }
  const auto stream = static_cast<CUstream>(request.stream);
  for (std::size_t token = 0; token < request.tokens; ++token) {
    CUdeviceptr rank1 = reinterpret_cast<std::uintptr_t>(request.rank1) +
                        token * hidden * sizeof(float);
    CUdeviceptr rank0 = reinterpret_cast<std::uintptr_t>(request.rank0) +
                        token * hidden * sizeof(float);
    std::array<void*, 2> arguments{&rank1, &rank0};
    if (launch_kernel(instance.add_fp32, 20, 1, 1, 256, 1, 1, 0, stream,
                       arguments.data(), nullptr) != CUDA_SUCCESS) {
      return KernelStatusV1::launch_failure;
    }
  }
  return KernelStatusV1::success;
}

}  // namespace

const ResidentKernelPluginV1& resident_plugin() noexcept {
  static constexpr const char* ids[]{embedding_id, engram_id, streamed_engram_id,
                                     engram_hash_id, attention_id,
                                     full_attention_id, reuse_attention_id,
                                     reindex_attention_id,
                                     generic_full_attention_id,
                                     generic_reuse_attention_id,
                                     generic_reindex_attention_id,
                                     ffn_prepare_id, router_id, shared_id,
                                     combine_id, ffn_finish_id, final_norm_id,
                                     lm_head_id, greedy_id,
                                     tp2_embedding_id, tp2_engram_id,
                                     tp2_window_attention_id,
                                     tp2_full_attention_id,
                                     tp2_reuse_attention_id,
                                     tp2_reindex_attention_id, tp2_lm_head_id,
                                     tp4_embedding_id, tp4_engram_id,
                                     tp4_window_attention_id, tp4_full_attention_id,
                                     tp4_reuse_attention_id, tp4_reindex_attention_id,
                                     tp4_lm_head_id, tp4_main_hidden_id,
                                     dspark_window_append_id, dspark_attention_id,
                                     dspark_embedding_id, dspark_main_proj_id, dspark_router_id,
                                     dspark_markov_id, dspark_confidence_id, dspark_lm_head_id,
                                     dspark_lm_head_fp8_id};  // D4 (H8)
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1, "mirage.deepseek_v41.layer0_ffn.resident.v1",
      ids, std::size(ids), &validate_resident, &create_resident,
      &destroy_resident, &launch_resident, false};
  return plugin;
}

const RoutedExpertKernelPluginV1& routed_plugin() noexcept {
  static constexpr const char* ids[]{routed_id};
  static const RoutedExpertKernelPluginV1 plugin{
      kernel_plugin_abi_v1, "mirage.deepseek_v41.layer0_ffn.routed.v1",
      ids, std::size(ids), &validate_package, &create_routed, &destroy_routed,
      &validate_routed_node, &launch_routed, {}};
  return plugin;
}

KernelStatusV1 launch_routed_owner_subset(
    void* opaque, const RoutedOwnerSubsetLaunch& request) noexcept {
  auto* instance = static_cast<RoutedInstance*>(opaque);
  return instance == nullptr ? KernelStatusV1::invalid_launch
                             : launch_owner_subset(*instance, request);
}

KernelStatusV1 add_routed_owner_partial(
    void* opaque, const RoutedOwnerAddLaunch& request) noexcept {
  auto* instance = static_cast<RoutedInstance*>(opaque);
  return instance == nullptr ? KernelStatusV1::invalid_launch
                             : add_owner_partial(*instance, request);
}

bool lookahead_ids(const ActivationInput* activation, const std::uint64_t session_id,
                   const std::uint64_t position, const std::uint32_t layer, std::int32_t* out,
                   const std::uint32_t wait_us) noexcept {
  if (activation == nullptr || out == nullptr || layer >= lookahead_layers) return false;
  ResidentInstance* instance = nullptr;
  {
    auto& registry = lookahead_registry();
    std::unique_lock lock(registry.mutex, std::defer_lock);
    if (wait_us == 0) {
      if (!lock.try_lock()) return false;
    } else {
      lock.lock();
    }
    for (const auto& entry : registry.entries) {
      if (entry.first == activation) instance = entry.second;
    }
  }
  // Used after the registry lock: safe because a resident instance is destroyed
  // only after dispatch (the only caller) has stopped, at runtime shutdown.
  if (instance == nullptr || !instance->lookahead) return false;
  const auto& look = *instance->lookahead;
  if(!look.present[layer]) return false;
  Lookahead::Stamp stamp;
  {
    std::unique_lock lock(instance->submission, std::defer_lock);
    if (wait_us == 0) {
      if (!lock.try_lock()) return false;
    } else {
      lock.lock();
    }
    stamp = look.stamps[layer];
  }
  if (!stamp.valid || stamp.session != session_id || stamp.position != position) return false;
  const CurrentContext context(instance->activation.expected_context);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(wait_us);
  for (;;) {
    const auto status = cuEventQuery(look.done[layer]);
    if (status == CUDA_SUCCESS) break;
    if (status != CUDA_ERROR_NOT_READY || std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
  }
  const auto* ids = static_cast<const volatile std::int32_t*>(look.ids_host) +
                    static_cast<std::size_t>(layer) * lookahead_depths * 6;
  for (std::size_t depth = 0; depth < lookahead_depths; ++depth) {
    for (std::size_t slot = 0; slot < 6; ++slot) {
      out[depth * 6 + slot] = (stamp.mask & (1U << depth)) != 0 ? ids[depth * 6 + slot] : -1;
    }
  }
  return true;
}

}  // namespace mirage::backends::deepseek_v41_ffn
