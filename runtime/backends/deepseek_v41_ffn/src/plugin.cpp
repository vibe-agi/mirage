#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"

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
#include "deepseek_v41_ffn_shared_down.hpp"
#include "deepseek_v41_ffn_shared_up.hpp"
#include "deepseek_v41_ffn_wo_b.hpp"
#include "deepseek_v41_ffn_index_q.hpp"

#include <cublas_v2.h>
#include <cuda.h>

#include <array>
#include <algorithm>
#include <charconv>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

namespace mirage::backends::deepseek_v41_ffn {
namespace {
namespace e = embedded;

constexpr char router_id[] = "deepseek_v41.router_sqrtsoftplus_top6.v1";
constexpr char routed_id[] = "deepseek_v41.fp4_routed_expert.v1";
constexpr char shared_id[] = "deepseek_v41.fp8_shared_expert.v1";
constexpr char combine_id[] = "deepseek_v41.layer0_ffn_combine.v1";
constexpr char engram_id[] = "deepseek_v41.engram_bounded24.v1";
constexpr char streamed_engram_id[] = "deepseek_v41.engram_streamed.v1";
constexpr char engram_hash_id[] = "deepseek_v41.ngram_hash.v1";
constexpr char embedding_id[] = "deepseek_v41.embedding_expand.v1";
constexpr char engram_update_cache_entry[] =
    "_ZN59_GLOBAL__N__4d43f497_30_official_engram_hash_native_cu_main12update_cacheEPKlPKhPKiPlii";
constexpr char engram_hash_entry[] =
    "_ZN59_GLOBAL__N__4d43f497_30_official_engram_hash_native_cu_main11hash_ngramsEPKlS1_S1_S1_liiPl";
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
constexpr char ffn_prepare_id[] = "deepseek_v41.ffn_prepare.v1";
constexpr char ffn_finish_id[] = "deepseek_v41.ffn_finish.v1";
constexpr char final_norm_id[] = "deepseek_v41.final_norm.v1";
constexpr char lm_head_id[] = "deepseek_v41.lm_head.v1";
constexpr char greedy_id[] = "deepseek_v41.greedy_argmax.v1";
constexpr char quantization_id[] = "fp4-e2m1-ue8m0-group32-v1";
constexpr std::size_t hidden = 5120;
constexpr std::size_t intermediate = 2304;
constexpr std::size_t experts = 384;
constexpr std::size_t top_k = 6;
constexpr std::size_t block_bytes = 18'800'640;
constexpr std::size_t shared_workspace = 32'000;
constexpr std::size_t small_attention_workspace = 5U * 1024U * 1024U;
constexpr std::size_t attention_trace_topk = 640;
constexpr std::size_t engram_workspace = 128U * 1024U;
constexpr std::size_t small_engram_hash_workspace = 1024;
constexpr std::size_t small_ffn_prepare_workspace = 5U * 1024U * 1024U;
// One rank-1 FP32 accumulator preserves the official TP2 reduction order.
constexpr std::size_t expert_workspace = 52'480;
constexpr std::size_t small_blas_workspace = 4U * 1024U * 1024U;
constexpr std::size_t c16_blas_workspace = 32U * 1024U * 1024U;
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

constexpr bool supported_capacity(const std::int64_t tokens) noexcept {
  return tokens == 1 || tokens == 2 || tokens == 16;
}
constexpr std::size_t blas_workspace_for(const std::int64_t tokens) noexcept {
  return tokens == 16 ? c16_blas_workspace
                      : tokens == 1 || tokens == 2 ? small_blas_workspace : 0;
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
                      : tokens == 1 || tokens == 2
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
  return parsed.ec == std::errc{} && parsed.ptr == digits.data() + digits.size() &&
                 result >= 0 && result < 40
             ? result
             : -1;
}

bool generic_attention(const char* kernel) noexcept {
  return same(kernel, generic_full_attention_id) ||
         same(kernel, generic_reuse_attention_id) ||
         same(kernel, generic_reindex_attention_id);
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
  unsupported
};
ResidentOperation operation(const ResidentNodeDescriptorV1& node) noexcept {
  if (same(node.kernel_id, embedding_id)) return ResidentOperation::embedding;
  if (same(node.kernel_id, engram_id)) return ResidentOperation::engram;
  if (same(node.kernel_id, streamed_engram_id))
    return ResidentOperation::streamed_engram;
  if (same(node.kernel_id, engram_hash_id)) return ResidentOperation::engram_hash;
  if (same(node.kernel_id, attention_id) ||
      same(node.kernel_id, full_attention_id) ||
      same(node.kernel_id, reuse_attention_id) ||
      same(node.kernel_id, reindex_attention_id) ||
      generic_attention(node.kernel_id))
    return ResidentOperation::attention;
  if (same(node.kernel_id, ffn_prepare_id)) return ResidentOperation::ffn_prepare;
  if (same(node.kernel_id, router_id)) return ResidentOperation::router;
  if (same(node.kernel_id, shared_id)) return ResidentOperation::shared;
  if (same(node.kernel_id, combine_id)) return ResidentOperation::combine;
  if (same(node.kernel_id, ffn_finish_id)) return ResidentOperation::ffn_finish;
  if (same(node.kernel_id, final_norm_id)) return ResidentOperation::final_norm;
  if (same(node.kernel_id, lm_head_id)) return ResidentOperation::lm_head;
  if (same(node.kernel_id, greedy_id)) return ResidentOperation::greedy;
  return ResidentOperation::unsupported;
}

bool validate_resident(const ResidentNodeDescriptorV1* node,
                       const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (node == nullptr || node->operation_id == nullptr ||
      *node->operation_id == '\0' || !same(node->target_sm, "sm_121") ||
      node->workspace_alignment != 256 ||
      operation(*node) == ResidentOperation::unsupported ||
      node->inputs == nullptr || node->outputs == nullptr) {
    return reject(reason, "DeepSeek layer0 resident identity differs");
  }
  const auto op = operation(*node);
  const std::int64_t capacity = node->inputs[0].shape[0];
  if (!supported_capacity(capacity)) {
    return reject(reason, "DeepSeek resident token capacity differs");
  }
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
                129280 * hidden * 2ULL, 129280, hidden)) {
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
    const bool generic_full = same(node->kernel_id, generic_full_attention_id);
    const bool generic_reuse = same(node->kernel_id, generic_reuse_attention_id);
    const bool generic_reindex = same(node->kernel_id, generic_reindex_attention_id);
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
        full ? (ratio1_full ? 33U : 34U) : reuse ? 23U : reindex ? 29U : 22U;
    if (node->workspace_bytes !=
            attention_workspace_for(capacity, node->kernel_id) ||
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
    if ((full && ratio1_full &&
         (!matrix(node->mutable_state[2], ScalarType::bf16,
                  static_cast<std::size_t>(state_rows) * 128 * 2,
                  state_rows, 128) || !topk_state(3) ||
          !matrix(node->mutable_state[4], ScalarType::uint8,
                  static_cast<std::size_t>(capacity) * state_rows,
                  capacity, state_rows))) ||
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
                  state_rows, 128) ||
          !matrix(node->mutable_state[4], ScalarType::uint8,
                  static_cast<std::size_t>(capacity) * state_rows,
                  capacity, state_rows)))) {
      return reject(reason, "DeepSeek sparse attention state differs");
    }
    const auto* value = node->resident_operands;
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
    if (node->workspace_bytes != lm_head_workspace_for(capacity) ||
        node->input_count != 1 ||
        node->output_count != 1 || node->mutable_state_count != 0 ||
        node->resident_operand_count != 1 || node->resident_operands == nullptr ||
        !matrix(node->inputs[0], ScalarType::bf16,
                capacity * hidden * 2, capacity, hidden) ||
        !matrix(node->outputs[0], ScalarType::fp32,
                capacity * 129280 * 4, capacity, 129280) ||
        !matrix(node->resident_operands[0], ScalarType::fp32,
                129280 * hidden * 4ULL, 129280, hidden)) {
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

struct ResidentInstance final {
  ActivationInput activation;
  std::size_t token_capacity{};
  std::array<CUmodule, 22> modules{};
  CUfunction embedding{}, greedy{}, router{}, swiglu{}, combine{}, quant_hidden{}, quant_swiglu{};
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
  void* engram_host{};
  CUdeviceptr engram_rows_device{};
  std::array<std::array<std::int64_t, max_tokens * engram_rows>, 2>
      cached_engram_rows{};
  std::array<std::size_t, 2> cached_engram_tokens{};
  std::array<bool, 2> cached_engram_valid{};
  cublasHandle_t blas{};
  std::mutex submission;
  ResidentInstance(const ActivationInput& value, const std::size_t capacity)
      : activation(value), token_capacity(capacity) {}
  ~ResidentInstance() noexcept {
    const CurrentContext context(activation.expected_context);
    if (engram_rows_device != 0 && cuMemFree(engram_rows_device) != CUDA_SUCCESS)
      std::terminate();
    if (engram_host != nullptr && cuMemFreeHost(engram_host) != CUDA_SUCCESS)
      std::terminate();
    if (blas != nullptr && cublasDestroy(blas) != CUBLAS_STATUS_SUCCESS)
      std::terminate();
    for (std::size_t index = modules.size(); index-- > 0;) {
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
      !activation->context_owner || nodes == nullptr || count == 0 ||
      (activation->layer_attention_kv_trace != nullptr &&
       (activation->layer_attention_kv_trace_rows < 641 ||
        activation->layer_attention_kv_trace_rows > prefill16_max_kv_rows)) ||
      !current_sm121(activation->expected_context)) {
    reject(reason, "DeepSeek layer0 activation requires owned current sm_121 context");
    return nullptr;
  }
  bool need_embedding{}, need_engram{}, need_streamed_engram{}, need_engram_hash{};
  bool need_attention{}, need_sparse_attention{}, need_full_attention{};
  bool need_reindex{}, need_index_score{};
  bool need_ffn_prepare{}, need_router{}, need_shared{};
  bool need_combine{}, need_ffn_finish{}, need_final_norm{}, need_lm_head{}, need_greedy{};
  std::size_t token_capacity{};
  std::array<bool, 2> needed_engram_tables{};
  for (std::size_t index = 0; index < count; ++index) {
    if (!validate_resident(nodes[index], reason)) return nullptr;
    const auto capacity = static_cast<std::size_t>(nodes[index]->inputs[0].shape[0]);
    if (token_capacity != 0 && capacity != token_capacity) {
      return reject(reason, "DeepSeek resident capacities differ"), nullptr;
    }
    token_capacity = capacity;
    const auto op = operation(*nodes[index]);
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
    need_full_attention |= same(nodes[index]->kernel_id, full_attention_id) ||
                           same(nodes[index]->kernel_id, generic_full_attention_id);
    need_reindex |= same(nodes[index]->kernel_id, reindex_attention_id) ||
                    same(nodes[index]->kernel_id, generic_reindex_attention_id);
    need_index_score |= need_reindex ||
        (same(nodes[index]->kernel_id, generic_full_attention_id) &&
         attention_layer(*nodes[index]) >= 20);
    need_sparse_attention |= same(nodes[index]->kernel_id, full_attention_id) ||
                             same(nodes[index]->kernel_id, reuse_attention_id) ||
                             same(nodes[index]->kernel_id, reindex_attention_id) ||
                             generic_attention(nodes[index]->kernel_id);
    need_ffn_prepare |= op == ResidentOperation::ffn_prepare;
    need_router |= op == ResidentOperation::router;
    need_shared |= op == ResidentOperation::shared;
    need_combine |= op == ResidentOperation::combine;
    need_ffn_finish |= op == ResidentOperation::ffn_finish;
    need_final_norm |= op == ResidentOperation::final_norm;
    need_lm_head |= op == ResidentOperation::lm_head;
    need_greedy |= op == ResidentOperation::greedy;
  }
  for (std::size_t index = 0; index < needed_engram_tables.size(); ++index) {
    if (!needed_engram_tables[index]) continue;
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
  try {
    auto instance = std::make_unique<ResidentInstance>(*activation,
                                                       token_capacity);
    if ((need_streamed_engram || need_engram_hash) &&
        cuMemHostAlloc(&instance->engram_host, engram_host_bytes,
                       CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS) {
      return reject(reason, "DeepSeek Engram host staging allocation failed"), nullptr;
    }
    if (need_streamed_engram &&
        cuMemAlloc(&instance->engram_rows_device,
                   2 * max_tokens *
                       (engram_weight_bytes + engram_scale_bytes)) != CUDA_SUCCESS) {
      return reject(reason, "DeepSeek Engram device staging allocation failed"), nullptr;
    }
    if (cuModuleLoadData(&instance->modules[0], e::glue_cubin) != CUDA_SUCCESS)
      return reject(reason, "DeepSeek glue cubin load failed"), nullptr;
    const auto get = [&](CUfunction& function, const char* name) {
      return cuModuleGetFunction(&function, instance->modules[0], name) == CUDA_SUCCESS &&
             cuFuncLoad(function) == CUDA_SUCCESS;
    };
    const bool need_mhc = need_attention || need_ffn_prepare || need_final_norm;
    if ((need_embedding &&
         !get(instance->embedding, "deepseek_v41_embedding_expand")) ||
        (need_greedy &&
         !get(instance->greedy, "deepseek_v41_greedy_argmax")) ||
        (need_engram &&
         (!get(instance->engram_dequant, "deepseek_v41_engram_dequantize_rows") ||
          !get(instance->engram_gate, "deepseek_v41_engram_gate"))) ||
        (need_router && !get(instance->router, "deepseek_v41_router_top6")) ||
        (need_shared && !get(instance->swiglu, "deepseek_v41_swiglu")) ||
        (need_combine && !get(instance->combine, "deepseek_v41_combine")) ||
        ((need_mhc || need_lm_head) &&
         !get(instance->bf16_to_fp32, "deepseek_v41_bf16_to_fp32")) ||
        (need_mhc &&
         (!get(instance->scale_mhc, "deepseek_v41_scale_mhc") ||
          !get(instance->hc_pre, "deepseek_v41_hc_pre") ||
          !get(instance->rmsnorm, "deepseek_v41_rmsnorm"))) ||
        (need_attention &&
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
    if (((need_shared || need_attention) &&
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
    if (need_attention &&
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
    if ((need_router || need_attention || need_ffn_prepare || need_lm_head) &&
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
    return instance.release();
  } catch (...) {
    reject(reason, "DeepSeek layer0 resident activation exception");
    return nullptr;
  }
}

void destroy_resident(void* opaque) noexcept {
  delete static_cast<ResidentInstance*>(opaque);
}

bool launch_shape(const ResidentLaunchV1& launch) noexcept {
  return supported_capacity(static_cast<std::int64_t>(launch.tokens)) &&
         launch.tokens <=
             static_cast<std::size_t>(launch.descriptor->inputs[0].shape[0]) &&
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
  return cuLaunchKernel(function, (rows + 31) / 32, groups, 1, 128, 1, 1,
                        2048, stream,
                        arguments.data(), nullptr) == CUDA_SUCCESS;
}

bool launch_gemm(CUfunction function, CUdeviceptr input, CUdeviceptr weight,
                 CUdeviceptr output, CUdeviceptr input_scale,
                 CUdeviceptr weight_scale, unsigned tiles,
                 unsigned shared_bytes, CUstream stream,
                 int tokens = 1) noexcept {
  std::array<void*, 6> arguments{&input, &weight, &output, &input_scale,
                                 &weight_scale, &tokens};
  return cuLaunchKernel(function, tiles, 1, 1, 128, 1, 1, shared_bytes,
                        stream, arguments.data(), nullptr) == CUDA_SUCCESS;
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

bool launch_mhc(ResidentInstance& instance, CUdeviceptr hidden,
                CUdeviceptr function_weight, CUdeviceptr scale,
                CUdeviceptr base, CUdeviceptr flat, CUdeviceptr mixes,
                CUdeviceptr pre, CUdeviceptr post, CUdeviceptr comb,
                CUstream stream, void* raw_trace = nullptr,
                void* scaled_trace = nullptr, int tokens = 1) noexcept {
  if (!supported_capacity(tokens)) return false;
  int convert_elements = tokens * 20480;
  std::array<void*, 3> convert_arguments{&hidden, &flat, &convert_elements};
  if (cuLaunchKernel(instance.bf16_to_fp32,
                     (convert_elements + 255) / 256, 1, 1, 256, 1, 1, 0,
                     stream, convert_arguments.data(), nullptr) != CUDA_SUCCESS) {
    return false;
  }
  const float alpha = 1.0F, beta = 0.0F;
  if (cublasGemmEx(instance.blas, CUBLAS_OP_T, CUBLAS_OP_N, 24, tokens, 20480,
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
  if (cuLaunchKernel(scale_function, tokens, 1, 1,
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
  std::array<void*, 7> split_arguments{&comb, &base, &scale, &mixes,
                                       &post, &pre, &tokens};
  return cuLaunchKernel(instance.mhc, tokens, 1, 1, 64, 1, 1, 96, stream,
                        split_arguments.data(), nullptr) == CUDA_SUCCESS;
}

bool launch_hc_pre(CUfunction function, CUdeviceptr hidden, CUdeviceptr pre,
                   CUdeviceptr output, CUstream stream,
                   int tokens = 1) noexcept {
  std::array<void*, 3> arguments{&hidden, &pre, &output};
  return cuLaunchKernel(function, 20, tokens, 1, 256, 1, 1, 0, stream,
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
  return cuLaunchKernel(function, grid, 1, 1, width, height, 1, 0, stream,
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
  return cuLaunchKernel(function, (heads * 32 + 255) / 256, 1, 1,
                        256, 1, 1, 0, stream, arguments.data(), nullptr) ==
         CUDA_SUCCESS;
}

bool launch_base_rope(CUfunction function, CUdeviceptr values, int position,
                      int heads, bool inverse, CUstream stream) noexcept {
  int direction = inverse ? 1 : 0;
  std::array<void*, 4> arguments{&values, &position, &heads, &direction};
  return cuLaunchKernel(function, (heads + 7) / 8, 1, 1, 256, 1, 1, 0,
                        stream, arguments.data(), nullptr) == CUDA_SUCCESS;
}

bool launch_compressor_pool(CUfunction function, CUdeviceptr kv,
                            CUdeviceptr score, CUdeviceptr weight,
                            CUdeviceptr output, CUstream stream) noexcept {
  std::array<void*, 4> arguments{&kv, &score, &weight, &output};
  return cuLaunchKernel(function, 1, 1, 1, 256, 1, 1, 0, stream,
                        arguments.data(), nullptr) == CUDA_SUCCESS;
}

bool launch_full_topk(CUfunction function, int position, int compressed_count,
                      CUdeviceptr output, CUstream stream) noexcept {
  std::array<void*, 3> arguments{&position, &compressed_count, &output};
  const int count = (position == 0 ? 1 : 128) + compressed_count;
  return cuLaunchKernel(function, (count + 255) / 256, 1, 1, 256, 1, 1, 0, stream,
                        arguments.data(), nullptr) == CUDA_SUCCESS;
}

bool launch_c16_topk(CUfunction function, int query_start, int window_count,
                     int compressed_count, int ratio, CUdeviceptr output,
                     CUstream stream) noexcept {
  std::array<void*, 5> arguments{&query_start, &window_count,
                                 &compressed_count, &ratio, &output};
  return cuLaunchKernel(function, 16, 1, 1, 256, 1, 1, 0, stream,
                        arguments.data(), nullptr) == CUDA_SUCCESS;
}

bool launch_c16_candidate_mask(CUfunction function, int query_start, int ratio,
                               int state_rows, CUdeviceptr output,
                               CUstream stream) noexcept {
  std::array<void*, 4> arguments{&query_start, &ratio, &state_rows, &output};
  return state_rows > 0 &&
         cuLaunchKernel(function,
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
  return cuLaunchKernel(function, (heads * 32 + 255) / 256, 1, 1,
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
  return cuLaunchKernel(function, queries, 1, 1, 256, 1, 1, 86016, stream,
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
  std::array<void*, 3> dequant_arguments{&row_weight, &row_scale, &embed};
  if (cuLaunchKernel(instance.engram_dequant, 24, tokens, 1, 256, 1, 1, 0,
                     stream, dequant_arguments.data(), nullptr) != CUDA_SUCCESS ||
      !launch_quant(instance.engram_quant, embed, input_fp8, input_scale, 192,
                    stream, tokens) ||
      !launch_gemm(instance.engram_wkv, input_fp8, wkv_weight, kv, input_scale,
                   wkv_scale, 200, 10240, stream, tokens)) {
    return false;
  }
  std::array<void*, 6> gate_arguments{&input, &kv, &q, &k, &gates, &output};
  if (cuLaunchKernel(instance.engram_gate, 4 * tokens, 1, 1,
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
  if (!launch_shape(*request)) return invalid;
  CUcontext current{};
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      current != instance->activation.expected_context) return failure;
  const auto stream = static_cast<CUstream>(request->stream);
  const auto op = operation(*request->descriptor);
  const int tokens = static_cast<int>(request->tokens);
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
    return cuLaunchKernel(instance->embedding, 80, tokens, 1, 256, 1, 1, 0,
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
        cuLaunchKernel(instance->engram_update_cache, 1, 1, 1, 32, 1, 1, 0,
                       stream, update_arguments.data(), nullptr) != CUDA_SUCCESS ||
        cuLaunchKernel(instance->engram_hash, tokens, 2, 1, 32, 1, 1, 0,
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
        scored = launch_gemm(instance->index_q, q_fp8,
                             operand(query_base + rank * 2),
                             index_query[rank], q_scale,
                             operand(query_base + rank * 2 + 1),
                             16, 10240, stream) &&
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
                 cuLaunchKernel(instance->scale_index_weights, 1, 1, 1,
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
                 cuLaunchKernel(instance->reduce_index_scores,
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
         launch_quant(instance->quant_hidden, attention_norm, input_fp8,
                      input_scale, 160, stream, tokens) &&
         launch_gemm(instance->q_a, input_fp8, operand(4), q_a, input_scale,
                     operand(5), 10, 10240, stream, tokens) &&
         launch_rmsnorm(*instance, q_a, operand(6), q_norm, 1280,
                        stream, tokens) &&
         launch_quant(instance->quant_q_lora, q_norm, q_fp8, q_scale, 40,
                      stream, tokens) &&
         launch_gemm(instance->q_b, q_fp8, operand(7), q[0], q_scale,
                     operand(8), 128, 10240, stream, tokens) &&
         launch_gemm(instance->q_b, q_fp8, operand(9), q[1], q_scale,
                     operand(10), 128, 10240, stream, tokens) &&
         launch_gemm(instance->kv, input_fp8, operand(11), kv_slot,
                     input_scale, operand(12), 4, 10240, stream, tokens) &&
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
    ok = ok && launch_quant(instance->quant_kv_inplace, kv_slot, kv_slot,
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
               cuLaunchKernel(instance->bf16_to_fp32,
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
               cuLaunchKernel(instance->bf16_to_fp32,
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
             cuLaunchKernel(instance->prefill2_topk, 2, 1, 1, 32, 1, 1, 0,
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
        ok = cuLaunchKernel(instance->prefill2_topk, 2, 1, 1, 32, 1, 1, 0,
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
               cuLaunchKernel(instance->reindex_topk, 1, 1, 1, 1, 1, 1,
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
             cuLaunchKernel(instance->reindex_topk, 1, 1, 1, 1, 1, 1,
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
          ok = cuLaunchKernel(instance->bf16_to_fp32, 20, 1, 1, 256, 1, 1,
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
      ok = ok && launch_bf16_grouped_gemv(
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
      ok = ok && launch_quant(instance->quant_o_lora, o_lora[rank],
                              o_fp8[rank], o_scale[rank], 128, stream,
                              tokens) &&
           launch_gemm(instance->wo_b, o_fp8[rank], operand(18 + rank * 2),
                       partial[rank], o_scale[rank], operand(19 + rank * 2),
                       40, 10240, stream, tokens);
    }
    CUdeviceptr attention_output = attention_input;
    if (ok) {
      std::array<void*, 3> sum_arguments{
          &partial[0], &partial[1], &attention_output};
      ok = cuLaunchKernel(instance->sum_bf16_pair, 20, tokens, 1, 256, 1, 1, 0,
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
      ok = cuLaunchKernel(instance->hc_post, 80, tokens, 1, 256, 1, 1, 0,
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
        cuLaunchKernel(instance->bf16_to_fp32,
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
    return cuLaunchKernel(instance->greedy, tokens, 1, 1, 256, 1, 1, 0,
                          stream, arguments.data(), nullptr) == CUDA_SUCCESS
               ? static_cast<std::int32_t>(KernelStatusV1::success)
               : failure;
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
    return cuLaunchKernel(instance->router, tokens, 1, 1, 32, 1, 1, 0, stream,
                          arguments.data(), nullptr) == CUDA_SUCCESS
               ? 0
               : failure;
  }
  if (op == ResidentOperation::combine) {
    CUdeviceptr routed = reinterpret_cast<std::uintptr_t>(request->inputs[0]);
    CUdeviceptr shared = reinterpret_cast<std::uintptr_t>(request->inputs[1]);
    CUdeviceptr output = reinterpret_cast<std::uintptr_t>(request->outputs[0]);
    std::array<void*, 3> arguments{&routed, &shared, &output};
    return cuLaunchKernel(instance->combine, 20, tokens, 1, 256, 1, 1, 0,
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
    bool ok = cuLaunchKernel(instance->ffn_finish, 80, tokens, 1, 256, 1, 1, 0,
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
  if (!launch_quant(instance->quant_hidden, input, input_fp8, input_scale, 160,
                    stream, tokens) ||
      !launch_gemm(instance->shared_up, input_fp8,
                   reinterpret_cast<std::uintptr_t>(request->resident_operands[0]),
                   gate, input_scale,
                   reinterpret_cast<std::uintptr_t>(request->resident_operands[1]),
                   18, 10240, stream, tokens) ||
      !launch_gemm(instance->shared_up, input_fp8,
                   reinterpret_cast<std::uintptr_t>(request->resident_operands[4]),
                   up, input_scale,
                   reinterpret_cast<std::uintptr_t>(request->resident_operands[5]),
                   18, 10240, stream, tokens)) return failure;
  std::array<void*, 3> swiglu_arguments{&gate, &up, &swiglu};
  if (cuLaunchKernel(instance->swiglu, 9, tokens, 1, 256, 1, 1, 0, stream,
                     swiglu_arguments.data(), nullptr) != CUDA_SUCCESS ||
      !launch_quant(instance->quant_swiglu, swiglu, swiglu_fp8,
                    swiglu_scale, 72, stream, tokens) ||
      !launch_gemm(instance->shared_down, swiglu_fp8,
                   reinterpret_cast<std::uintptr_t>(request->resident_operands[2]),
                   output, swiglu_scale,
                   reinterpret_cast<std::uintptr_t>(request->resident_operands[3]),
                   40, 10240, stream, tokens)) return failure;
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
  std::array<CUmodule, 5> modules{};
  CUfunction quant_hidden{}, up{}, quant_swiglu{}, down{};
  CUfunction weighted_swiglu{}, add{}, add_fp32{};
  CUfunction group_pack{}, group_weighted_swiglu{}, group_add{};
  RoutedInstance(const ActivationInput& value, std::size_t tokens)
      : activation(value), capacity(tokens) {}
  ~RoutedInstance() noexcept {
    const CurrentContext context(activation.expected_context);
    for (std::size_t index = modules.size(); index-- > 0;) {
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
    return instance.release();
  } catch (...) {
    reject(reason, "DeepSeek routed activation exception");
    return nullptr;
  }
}

void destroy_routed(void* opaque) noexcept {
  delete static_cast<RoutedInstance*>(opaque);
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
        !launch_quant(instance->quant_hidden, input, input_fp8, input_scale,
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
      if (cuLaunchKernel(instance->weighted_swiglu, 9, 1, 1, 256, 1, 1,
                         0, stream, activation_arguments.data(), nullptr) !=
              CUDA_SUCCESS ||
          !trace_expert(instance->activation.layer_expert_activation_trace,
                        swiglu) ||
          !launch_quant(instance->quant_swiglu, swiglu, swiglu_fp8,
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
      if (cuLaunchKernel(instance->add, 20, 1, 1, 256, 1, 1, 0, stream,
                         add_arguments.data(), nullptr) != CUDA_SUCCESS) {
        return failure;
      }
    }
    std::array<void*, 2> reduce_arguments{&rank1, &output};
    if (cuLaunchKernel(instance->add_fp32, 20, 1, 1, 256, 1, 1, 0, stream,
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
  if (!launch_quant(instance.quant_hidden, hidden_input, all_fp8, all_scale,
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
    if (cuLaunchKernel(instance.group_pack, 20, rows, 1, 256, 1, 1, 0,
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
    if (cuLaunchKernel(instance.group_weighted_swiglu, 9, rows, 1,
                       256, 1, 1, 0, stream, weighted_args.data(), nullptr) !=
            CUDA_SUCCESS ||
        !launch_quant(instance.quant_swiglu, swiglu, swiglu_fp8,
                      swiglu_scale, 72, stream, rows) ||
        !launch_gemm(instance.down, swiglu_fp8, block + block_offsets[2],
                     down, swiglu_scale, block + block_offsets[3], 40,
                     14336, stream, rows)) {
      return KernelStatusV1::launch_failure;
    }
    std::array<void*, 4> add_args{&down, &partial, &first, &second};
    if (cuLaunchKernel(instance.group_add, 20, rows, 1, 256, 1, 1, 0,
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
    if (!launch_quant(instance.quant_hidden, input, input_fp8, input_scale, 160,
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
      if (cuLaunchKernel(instance.weighted_swiglu, 9, 1, 1, 256, 1, 1, 0,
                         stream, activation_arguments.data(), nullptr) !=
              CUDA_SUCCESS ||
          !launch_quant(instance.quant_swiglu, swiglu, swiglu_fp8,
                        swiglu_scale, 72, stream) ||
          !launch_gemm(instance.down, swiglu_fp8, block + block_offsets[2],
                       expert_output, swiglu_scale, block + block_offsets[3],
                       40, 14336, stream)) {
        return KernelStatusV1::launch_failure;
      }
      std::array<void*, 2> add_arguments{&expert_output, &partial};
      if (cuLaunchKernel(instance.add, 20, 1, 1, 256, 1, 1, 0, stream,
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
    if (cuLaunchKernel(instance.add_fp32, 20, 1, 1, 256, 1, 1, 0, stream,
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
                                     lm_head_id, greedy_id};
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

}  // namespace mirage::backends::deepseek_v41_ffn
