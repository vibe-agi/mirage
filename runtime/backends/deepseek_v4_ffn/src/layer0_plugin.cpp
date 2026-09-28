#include "mirage/backends/deepseek_v4_ffn/plugin.hpp"

#include "deepseek_v4_quant_hidden.hpp"
#include "deepseek_v4_attention_quant_q.hpp"
#include "deepseek_v4_attention_quant_kv.hpp"
#include "deepseek_v4_attention_quant_wo.hpp"
#include "deepseek_v4_attention_wq_a.hpp"
#include "deepseek_v4_attention_wq_b.hpp"
#include "deepseek_v4_index_wq_b.hpp"
#include "deepseek_v4_attention_wkv.hpp"
#include "deepseek_v4_attention_wo_b.hpp"
#include "deepseek_v4_attention_sparse.hpp"
#include "deepseek_v4_attention_sparse_tp2.hpp"
#include "deepseek_v4_attention_glue.hpp"
#include "deepseek_v4_layer0_glue.hpp"
#include "deepseek_v4_ratio4_quant_index.hpp"
#include "deepseek_v4_hc_sinkhorn.hpp"
#include "deepseek_v4_hc_glue.hpp"
#include "deepseek_v4_woa.hpp"
#include "deepseek_v4_woa_entry.hpp"
#include "deepseek_v4_woa_quant.hpp"
#include "deepseek_v4_woa_quant_entry.hpp"
#include "deepseek_v4_wob.hpp"
#include "deepseek_v4_wob_entry.hpp"
#include "deepseek_v4_wob_quant.hpp"
#include "deepseek_v4_wob_quant_entry.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cublas_v2.h>

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <string_view>

extern "C" cudaError_t mirage_deepseek_v4_graph_set_position(
    void*, const void*, cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_graph_rope(
    void*, const void*, const void*, int, int, int, cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_graph_index_rope(
    void*, const void*, const void*, int, int, cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_graph_commit_kv(
    void*, const void*, const void*, const void*, cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_graph_indices(
    void*, const void*, int, int, cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_graph_ratio4_store(
    const void*, const void*, const void*, void*, void*, const void*, int,
    cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_graph_ratio128_store(
    const void*, const void*, const void*, void*, void*, const void*,
    cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_graph_ratio4_commit(
    void*, void*, void*, void*, void*, void*, const void*, const void*,
    const void*, const void*, cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_graph_ratio128_pool(
    const void*, const void*, const void*, void*, const void*, cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_graph_ratio128_commit(
    void*, const void*, const void*, const void*, cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_graph_ratio4_scored_indices(
    const void*, const void*, void*, const void*, cudaStream_t);

namespace mirage::backends::deepseek_v4_ffn {
namespace {
namespace e = embedded;
constexpr char prepare_id[] = "deepseek_v4.window_prepare_c1.v1";
constexpr char ratio4_prepare_id[] = "deepseek_v4.ratio4_prepare_c1.v1";
constexpr char ratio128_prepare_id[] = "deepseek_v4.ratio128_prepare_c1.v1";
constexpr char woa_prepare_id[] = "deepseek_v4.window_prepare_c1_fp8_woa_tp2.v1";
constexpr char woa_ratio4_id[] = "deepseek_v4.ratio4_prepare_c1_fp8_woa_tp2.v1";
constexpr char woa_ratio128_id[] = "deepseek_v4.ratio128_prepare_c1_fp8_woa_tp2.v1";
constexpr char wo_prepare_id[] = "deepseek_v4.window_prepare_c1_fp8_wo_tp2.v1";
constexpr char wo_ratio4_id[] = "deepseek_v4.ratio4_prepare_c1_fp8_wo_tp2.v1";
constexpr char wo_ratio128_id[] = "deepseek_v4.ratio128_prepare_c1_fp8_wo_tp2.v1";
constexpr char finish_id[] = "deepseek_v4.window_finish_c1.v1";
constexpr char embedding_id[] = "deepseek_v4.embedding_expand.v1";
constexpr char final_norm_id[] = "deepseek_v4.final_norm.v1";
constexpr char lm_head_id[] = "deepseek_v4.lm_head.v1";
constexpr char greedy_id[] = "deepseek_v4.greedy_argmax.v1";
constexpr const char* ids[]{prepare_id, ratio4_prepare_id,
                            ratio128_prepare_id, finish_id, embedding_id,
                            final_norm_id, lm_head_id, greedy_id,
                            woa_prepare_id, woa_ratio4_id, woa_ratio128_id,
                            wo_prepare_id, wo_ratio4_id, wo_ratio128_id};
constexpr std::size_t hidden = 4096, heads = 64, head_dim = 512;
constexpr std::size_t vocab = 129280;
constexpr std::size_t blas_bytes = 4 * 1024 * 1024;
constexpr std::size_t align256(std::size_t value) noexcept {
  return (value + 255) & ~std::size_t{255};
}
constexpr std::size_t flat_at = blas_bytes;
constexpr std::size_t mixes_at = align256(flat_at + 4 * hidden * 4);
constexpr std::size_t rsqrt_at = align256(mixes_at + 24 * 4);
constexpr std::size_t pre_at = align256(rsqrt_at + 4);
constexpr std::size_t pre_hidden_at = align256(pre_at + 4 * 4);
constexpr std::size_t attention_input_at = align256(pre_hidden_at + hidden * 2);
constexpr std::size_t hidden_fp8_at = align256(attention_input_at + hidden * 2);
constexpr std::size_t hidden_scale_at = align256(hidden_fp8_at + hidden);
constexpr std::size_t q_a_at = align256(hidden_scale_at + 32);
constexpr std::size_t q_fp8_at = align256(q_a_at + 1024 * 2);
constexpr std::size_t q_scale_at = align256(q_fp8_at + 1024);
constexpr std::size_t q_heads_at = align256(q_scale_at + 8);
constexpr std::size_t q_head_scale_at = align256(q_heads_at + heads * head_dim * 2);
constexpr std::size_t kv_at = align256(q_head_scale_at + heads * 2);
constexpr std::size_t kv_nope_at = align256(kv_at + head_dim * 2);
constexpr std::size_t kv_scale_at = align256(kv_nope_at + 448 * 2);
constexpr std::size_t indices_at = align256(kv_scale_at + 7);
constexpr std::size_t sparse_at = align256(indices_at + 128 * sizeof(std::int32_t));
constexpr std::size_t wo_input_at = align256(sparse_at + heads * head_dim * 2);
constexpr std::size_t wo_fp8_at = align256(wo_input_at + 8192 * 2);
constexpr std::size_t wo_scale_at = align256(wo_fp8_at + 8192);
constexpr std::size_t attention_output_at = align256(wo_scale_at + 64);
constexpr std::size_t workspace_bytes = align256(attention_output_at + hidden * 2);
constexpr std::size_t ratio_input_at = workspace_bytes;
constexpr std::size_t ratio_main_kv_at = align256(ratio_input_at + hidden * 4);
constexpr std::size_t ratio_main_score_at = align256(ratio_main_kv_at + 1024 * 4);
constexpr std::size_t ratio_index_kv_at = align256(ratio_main_score_at + 1024 * 4);
constexpr std::size_t ratio_index_score_at = align256(ratio_index_kv_at + 256 * 4);
constexpr std::size_t ratio_combined_kv_at =
    align256(ratio_index_score_at + 256 * 4);
constexpr std::size_t ratio_indices_at =
    align256(ratio_combined_kv_at + 1152 * head_dim * 2);
constexpr std::size_t ratio_index_scale_at =
    align256(ratio_indices_at + 640 * sizeof(std::int32_t));
constexpr std::size_t index_query_at = align256(ratio_index_scale_at + 4);
constexpr std::size_t index_query_scale_at =
    align256(index_query_at + heads * 128 * 2);
constexpr std::size_t index_weights_at =
    align256(index_query_scale_at + heads * 4);
constexpr std::size_t index_logits_at =
    align256(index_weights_at + heads * 2);
constexpr std::size_t ratio128_workspace_bytes =
    align256(ratio_index_scale_at + 4);
constexpr std::size_t ratio4_workspace_bytes =
    align256(index_logits_at + heads * 512 * 2);
static_assert(workspace_bytes == 4'451'840);
static_assert(ratio128_workspace_bytes == 5'660'928);
static_assert(ratio4_workspace_bytes == 5'743'360);

bool reject(const char** reason, const char* text) noexcept {
  if (reason) *reason = text;
  return false;
}
bool same(const char* a, const char* b) noexcept {
  return a && b && std::strcmp(a, b) == 0;
}
bool tail(const std::int64_t* shape, const std::int64_t* strides,
          std::size_t start) noexcept {
  for (std::size_t i = start; i < 4; ++i)
    if (shape[i] || strides[i]) return false;
  return true;
}
std::size_t width(ScalarType type) noexcept {
  switch (type) {
    case ScalarType::fp32: return 4;
    case ScalarType::bf16: return 2;
    case ScalarType::int32: return 4;
    case ScalarType::int64: return 8;
    case ScalarType::fp8_e4m3:
    case ScalarType::uint8: return 1;
    default: return 0;
  }
}
template <class View>
bool tensor(const View& value, ScalarType dtype,
            std::initializer_list<std::int64_t> expected) noexcept {
  const auto scalar = width(dtype);
  if (!scalar || value.dtype != dtype || value.rank != expected.size()) return false;
  std::size_t bytes = scalar, stride = 1, axis = expected.size();
  for (auto it = expected.end(); it != expected.begin();) {
    --it;
    --axis;
    if (*it <= 0 || value.shape[axis] != *it ||
        value.element_strides[axis] != static_cast<std::int64_t>(stride) ||
        stride > std::numeric_limits<std::size_t>::max() /
                     static_cast<std::size_t>(*it)) return false;
    stride *= static_cast<std::size_t>(*it);
  }
  bytes *= stride;
  return value.bytes == bytes && tail(value.shape, value.element_strides,
                                      expected.size());
}
bool operand(const ResidentOperandDescriptorV1& value, const char* suffix,
             ScalarType dtype,
             std::initializer_list<std::int64_t> shape) noexcept {
  const std::string_view name(value.view_id ? value.view_id : "");
  return name.ends_with(suffix) && value.offset % 256 == 0 &&
         value.offset <= std::numeric_limits<std::size_t>::max() - value.bytes &&
         tensor(value, dtype, shape);
}
bool projection_operand(const ResidentOperandDescriptorV1& value,
                        const char* narrow_name, const char* wide_name,
                        std::initializer_list<std::int64_t> shape) noexcept {
  return operand(value, narrow_name, ScalarType::bf16, shape) ||
         operand(value, wide_name, ScalarType::fp32, shape);
}
bool packed_wo_scale(const ResidentOperandDescriptorV1& value, const char* suffix,
                     std::int64_t groups, std::int64_t rows) noexcept {
  const std::string_view name(value.view_id ? value.view_id : "");
  return name.ends_with(suffix) && value.offset % 256 == 0 &&
      value.offset <= std::numeric_limits<std::size_t>::max() - value.bytes &&
      value.bytes == 262144 && value.dtype == ScalarType::int32 && value.rank == 3 &&
      value.shape[0] == groups && value.shape[1] == rows && value.shape[2] == 8 &&
      value.element_strides[0] == rows * 8 && value.element_strides[1] == 1 &&
      value.element_strides[2] == rows && tail(value.shape, value.element_strides, 3);
}
int layer(const char* operation, std::string_view suffix) noexcept {
  if (!operation) return -1;
  const std::string_view value(operation);
  constexpr std::string_view prefix = "layer.";
  if (!value.starts_with(prefix) || !value.ends_with(suffix)) return -1;
  const auto digits = value.substr(
      prefix.size(), value.size() - prefix.size() - suffix.size());
  int result{-1};
  const auto parsed = std::from_chars(
      digits.data(), digits.data() + digits.size(), result);
  return parsed.ec == std::errc{} &&
                 parsed.ptr == digits.data() + digits.size() &&
                 result >= 0 && result < 43 ? result : -1;
}
bool prepare(const ResidentNodeDescriptorV1& node) noexcept {
  return layer(node.operation_id, ".prepare") >= 0 &&
         (same(node.kernel_id, prepare_id) || same(node.kernel_id, woa_prepare_id) ||
          same(node.kernel_id, wo_prepare_id));
}
bool ratio4_prepare(const ResidentNodeDescriptorV1& node) noexcept {
  return layer(node.operation_id, ".prepare") >= 0 &&
         (same(node.kernel_id, ratio4_prepare_id) || same(node.kernel_id, woa_ratio4_id) ||
          same(node.kernel_id, wo_ratio4_id));
}
bool ratio128_prepare(const ResidentNodeDescriptorV1& node) noexcept {
  return layer(node.operation_id, ".prepare") >= 0 &&
         (same(node.kernel_id, ratio128_prepare_id) || same(node.kernel_id, woa_ratio128_id) ||
          same(node.kernel_id, wo_ratio128_id));
}
bool serving_wob(const ResidentNodeDescriptorV1& node) noexcept {
  return same(node.kernel_id, wo_prepare_id) || same(node.kernel_id, wo_ratio4_id) ||
         same(node.kernel_id, wo_ratio128_id);
}
bool serving_woa(const ResidentNodeDescriptorV1& node) noexcept {
  return same(node.kernel_id, woa_prepare_id) || same(node.kernel_id, woa_ratio4_id) ||
         same(node.kernel_id, woa_ratio128_id) || serving_wob(node);
}
bool finish(const ResidentNodeDescriptorV1& node) noexcept {
  return layer(node.operation_id, ".finish") >= 0 &&
         same(node.kernel_id, finish_id);
}
bool embedding(const ResidentNodeDescriptorV1& node) noexcept {
  return same(node.operation_id, "embedding") &&
         same(node.kernel_id, embedding_id);
}
bool final_norm(const ResidentNodeDescriptorV1& node) noexcept {
  return same(node.operation_id, "final_norm") &&
         same(node.kernel_id, final_norm_id);
}
bool lm_head(const ResidentNodeDescriptorV1& node) noexcept {
  return same(node.operation_id, "lm_head") && same(node.kernel_id, lm_head_id);
}
bool greedy(const ResidentNodeDescriptorV1& node) noexcept {
  return same(node.operation_id, "greedy") && same(node.kernel_id, greedy_id);
}
bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  if (reason) *reason = nullptr;
  if (!node || !same(node->target_sm, "sm_121") ||
      node->workspace_alignment != 256 || !node->inputs || !node->outputs)
    return reject(reason, "V4 layer-0 Plan header differs");
  if (embedding(*node)) {
    return node->workspace_bytes == 0 && node->input_count == 1 &&
                   node->output_count == 1 && node->mutable_state_count == 0 &&
                   node->resident_operand_count == 1 && node->resident_operands &&
                   tensor(node->inputs[0], ScalarType::int64, {1}) &&
                   tensor(node->outputs[0], ScalarType::bf16, {1, 4, 4096}) &&
                   operand(node->resident_operands[0], "embed.weight",
                           ScalarType::bf16, {129280, 4096})
               ? true : reject(reason, "V4 embedding ports differ");
  }
  if (final_norm(*node)) {
    const auto* v = node->resident_operands;
    return node->workspace_bytes == workspace_bytes && node->input_count == 1 &&
                   node->output_count == 1 && node->mutable_state_count == 0 &&
                   node->resident_operand_count == 4 && v &&
                   tensor(node->inputs[0], ScalarType::bf16, {1, 4, 4096}) &&
                   tensor(node->outputs[0], ScalarType::bf16, {1, 4096}) &&
                   operand(v[0], "hc_head_fn", ScalarType::fp32, {4, 16384}) &&
                   operand(v[1], "hc_head_scale", ScalarType::fp32, {1}) &&
                   operand(v[2], "hc_head_base", ScalarType::fp32, {4}) &&
                   operand(v[3], "norm.weight", ScalarType::bf16, {4096})
               ? true : reject(reason, "V4 final norm ports differ");
  }
  if (lm_head(*node)) {
    return node->workspace_bytes == workspace_bytes && node->input_count == 1 &&
                   node->output_count == 1 && node->mutable_state_count == 0 &&
                   node->resident_operand_count == 1 && node->resident_operands &&
                   tensor(node->inputs[0], ScalarType::bf16, {1, 4096}) &&
                   tensor(node->outputs[0], ScalarType::fp32, {1, 129280}) &&
                   projection_operand(node->resident_operands[0], "head.weight",
                                      "head.weight_fp32", {129280, 4096})
               ? true : reject(reason, "V4 LM head ports differ");
  }
  if (greedy(*node)) {
    return node->workspace_bytes == 0 && node->input_count == 1 &&
                   node->output_count == 1 && node->mutable_state_count == 0 &&
                   node->resident_operand_count == 0 &&
                   tensor(node->inputs[0], ScalarType::fp32, {1, 129280}) &&
                   tensor(node->outputs[0], ScalarType::int64, {1})
               ? true : reject(reason, "V4 greedy ports differ");
  }
  if (finish(*node)) {
    return node->workspace_bytes == 0 && node->input_count == 4 &&
                   node->output_count == 1 && node->mutable_state_count == 0 &&
                   node->resident_operand_count == 0 &&
                   tensor(node->inputs[0], ScalarType::bf16, {1, 4096}) &&
                   tensor(node->inputs[1], ScalarType::bf16, {1, 4, 4096}) &&
                   tensor(node->inputs[2], ScalarType::fp32, {1, 4}) &&
                   tensor(node->inputs[3], ScalarType::fp32, {1, 4, 4}) &&
                   tensor(node->outputs[0], ScalarType::bf16, {1, 4, 4096})
               ? true : reject(reason, "V4 layer-0 finish ports differ");
  }
  const bool ratio4 = ratio4_prepare(*node);
  const bool ratio128 = ratio128_prepare(*node);
  const bool compressed = ratio4 || ratio128;
  const bool fp8_woa = serving_woa(*node);
  const std::size_t legacy_operands = ratio4 ? 32U : ratio128 ? 25U : 20U;
  if ((!prepare(*node) && !compressed) ||
      node->workspace_bytes != (ratio4 ? ratio4_workspace_bytes :
                                ratio128 ? ratio128_workspace_bytes :
                                           workspace_bytes) ||
      node->input_count != 1 || node->output_count != 4 ||
      node->mutable_state_count != (ratio4 ? 7U : ratio128 ? 4U : 1U) ||
      !node->mutable_state ||
      node->resident_operand_count != legacy_operands + (fp8_woa ? 2U : 0U) ||
      !node->resident_operands ||
      !tensor(node->inputs[0], ScalarType::bf16, {1, 4, 4096}) ||
      !tensor(node->outputs[0], ScalarType::bf16, {1, 4096}) ||
      !tensor(node->outputs[1], ScalarType::bf16, {1, 4, 4096}) ||
      !tensor(node->outputs[2], ScalarType::fp32, {1, 4}) ||
      !tensor(node->outputs[3], ScalarType::fp32, {1, 4, 4}) ||
      !tensor(node->mutable_state[0], ScalarType::bf16, {128, 512}) ||
      (ratio4 &&
       (!tensor(node->mutable_state[1], ScalarType::fp32, {8, 1024}) ||
        !tensor(node->mutable_state[2], ScalarType::fp32, {8, 1024}) ||
        !tensor(node->mutable_state[3], ScalarType::fp32, {8, 256}) ||
        !tensor(node->mutable_state[4], ScalarType::fp32, {8, 256}) ||
        !tensor(node->mutable_state[5], ScalarType::bf16, {4, 512}) ||
        !tensor(node->mutable_state[6], ScalarType::bf16, {4, 128}))) ||
      (ratio128 &&
       (!tensor(node->mutable_state[1], ScalarType::fp32, {128, 512}) ||
        !tensor(node->mutable_state[2], ScalarType::fp32, {128, 512}) ||
        !tensor(node->mutable_state[3], ScalarType::bf16, {1, 512}))))
    return reject(reason, "V4 layer-0 prepare ports/workspace differ");
  const auto* v = node->resident_operands;
  const bool ok =
      operand(v[0], "hc_attn_fn", ScalarType::fp32, {24, 16384}) &&
      operand(v[1], "hc_attn_scale", ScalarType::fp32, {3}) &&
      operand(v[2], "hc_attn_base", ScalarType::fp32, {24}) &&
      operand(v[3], "attn_norm.weight", ScalarType::bf16, {4096}) &&
      operand(v[4], "attn.wq_a.weight", ScalarType::fp8_e4m3, {1024, 4096}) &&
      operand(v[5], "attn.wq_a.scale", ScalarType::uint8, {8, 32}) &&
      operand(v[6], "attn.q_norm.weight", ScalarType::bf16, {1024}) &&
      operand(v[7], "attn.wq_b.weight", ScalarType::fp8_e4m3, {32768, 1024}) &&
      operand(v[8], "attn.wq_b.scale", ScalarType::uint8, {256, 8}) &&
      operand(v[9], "attn.wkv.weight", ScalarType::fp8_e4m3, {512, 4096}) &&
      operand(v[10], "attn.wkv.scale", ScalarType::uint8, {4, 32}) &&
      operand(v[11], "attn.kv_norm.weight", ScalarType::bf16, {512}) &&
      operand(v[12], "attn.attn_sink", ScalarType::fp32, {64}) &&
      (fp8_woa ? operand(v[13], "attn.wo_a.weight", ScalarType::fp8_e4m3, {8, 1024, 4096})
               : operand(v[13], "attn.wo_a.weight_bf16", ScalarType::bf16, {8192, 4096})) &&
      (serving_wob(*node) ?
       (operand(v[14], "attn.wo_b.weight_tp2", ScalarType::fp8_e4m3, {2,4096,4096}) &&
        packed_wo_scale(v[15], "attn.wo_b.scale_deepgemm_tp2", 2, 4096)) :
       (operand(v[14], "attn.wo_b.weight", ScalarType::fp8_e4m3, {4096,8192}) &&
        operand(v[15], "attn.wo_b.scale", ScalarType::uint8, {32,64}))) &&
      operand(v[16], "hc_ffn_fn", ScalarType::fp32, {24, 16384}) &&
      operand(v[17], "hc_ffn_scale", ScalarType::fp32, {3}) &&
      operand(v[18], "hc_ffn_base", ScalarType::fp32, {24}) &&
      operand(v[19], "ffn_norm.weight", ScalarType::bf16, {4096}) &&
      (!ratio4 ||
       (operand(v[20], "compressor.ape", ScalarType::fp32, {4, 1024}) &&
        operand(v[21], "compressor.norm.weight", ScalarType::bf16, {512}) &&
        projection_operand(v[22], "compressor.wkv.weight", "compressor.wkv.weight_fp32",
                {1024, 4096}) &&
        projection_operand(v[23], "compressor.wgate.weight", "compressor.wgate.weight_fp32",
                {1024, 4096}) &&
        operand(v[24], "indexer.compressor.ape", ScalarType::fp32, {4, 256}) &&
        operand(v[25], "indexer.compressor.norm.weight", ScalarType::bf16,
                {128}) &&
        projection_operand(v[26], "indexer.compressor.wkv.weight", "indexer.compressor.wkv.weight_fp32",
                {256, 4096}) &&
        projection_operand(v[27], "indexer.compressor.wgate.weight", "indexer.compressor.wgate.weight_fp32",
                {256, 4096}) &&
        operand(v[28], "ratio4_rope_frequencies_p16", ScalarType::fp32,
                {16, 32, 2}) &&
        operand(v[29], "indexer.wq_b.weight", ScalarType::fp8_e4m3,
                {8192, 1024}) &&
        operand(v[30], "indexer.wq_b.scale", ScalarType::uint8, {64, 8}) &&
        operand(v[31], "indexer.weights_proj.weight", ScalarType::bf16,
                {64, 4096}))) &&
      (!ratio128 ||
       (operand(v[20], "compressor.ape", ScalarType::fp32, {128, 512}) &&
        operand(v[21], "compressor.norm.weight", ScalarType::bf16, {512}) &&
        projection_operand(v[22], "compressor.wkv.weight", "compressor.wkv.weight_fp32",
                {512, 4096}) &&
        projection_operand(v[23], "compressor.wgate.weight", "compressor.wgate.weight_fp32",
                {512, 4096}) &&
        operand(v[24], "ratio128_rope_frequencies_p128", ScalarType::fp32,
                {128, 32, 2})));
  bool woa_ok = true;
  if (fp8_woa) {
    woa_ok = packed_wo_scale(v[legacy_operands], "attn.wo_a.scale_deepgemm", 8, 1024) &&
        operand(v[legacy_operands + 1], ratio4 ? "ratio4_cos_sin_p128" :
                ratio128 ? "ratio128_cos_sin_p128" : "window_cos_sin_p128",
                ScalarType::fp32, {128, 64});
  }
  return (ok && woa_ok) || reject(reason, "V4 layer-0 Resident operands differ");
}

bool current_sm121(void* expected) noexcept {
  CUcontext context{};
  CUdevice device{};
  int major{}, minor{}, sms{};
  return expected && cuInit(0) == CUDA_SUCCESS &&
         cuCtxGetCurrent(&context) == CUDA_SUCCESS && context == expected &&
         cuCtxGetDevice(&device) == CUDA_SUCCESS &&
         cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                              device) == CUDA_SUCCESS &&
         cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                              device) == CUDA_SUCCESS &&
         cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                              device) == CUDA_SUCCESS &&
         major == 12 && minor == 1 && sms == 48;
}
struct CurrentContext {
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
    if (pushed && (cuCtxPopCurrent(&popped) != CUDA_SUCCESS ||
                   popped != expected)) std::terminate();
  }
};
bool load(CUmodule& module, CUfunction& function, const void* image,
          const char* symbol, int shared = 0) noexcept {
  if (cuModuleLoadData(&module, image) != CUDA_SUCCESS || !module ||
      cuModuleGetFunction(&function, module, symbol) != CUDA_SUCCESS)
    return false;
  return (!shared || cuFuncSetAttribute(function,
              CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
              shared) == CUDA_SUCCESS) &&
         cuFuncLoad(function) == CUDA_SUCCESS;
}
struct Instance {
  ActivationInput activation;
  std::array<CUmodule, 20> modules{};
  CUfunction quant_hidden{}, quant_q{}, quant_kv{}, quant_wo{};
  CUfunction wq_a{}, wq_b{}, wkv{}, wo_b{}, sparse{}, sparse_tp2{};
  CUfunction woa{}, woa_quant{};
  CUfunction wob{}, wob_quant{};
  CUfunction weighted_norm{}, head_norm{}, rope{}, window_indices{};
  CUfunction ratio4_convert{}, ratio4_store{}, ratio128_store{}, table_rope{};
  CUfunction index_rope{}, ratio4_pool{}, ratio128_pool{}, hadamard{};
  CUfunction ratio4_indices{};
  CUfunction ratio4_scored_indices{}, index_wq_b{};
  CUfunction quant_index{};
  CUfunction sinkhorn{}, convert{}, scale_mixes{}, hc_pre{}, hc_post{}, rmsnorm{};
  CUfunction embedding{}, head_coeff{}, greedy{};
  cublasHandle_t blas{};
  CUstream compressor_stream{};
  CUevent compressor_ready{}, compressor_done{};
  std::mutex submission;
  explicit Instance(const ActivationInput& value) : activation(value) {}
  ~Instance() noexcept {
    const CurrentContext context(activation.expected_context);
    if (blas && cublasDestroy(blas) != CUBLAS_STATUS_SUCCESS) std::terminate();
    if (compressor_stream && cuStreamDestroy(compressor_stream) != CUDA_SUCCESS)
      std::terminate();
    for (auto event : {compressor_ready, compressor_done})
      if (event && cuEventDestroy(event) != CUDA_SUCCESS) std::terminate();
    for (std::size_t i = modules.size(); i-- > 0;)
      if (modules[i] && cuModuleUnload(modules[i]) != CUDA_SUCCESS)
        std::terminate();
  }
};
void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes,
             std::size_t count, const char** reason) noexcept {
  if (reason) *reason = nullptr;
  const auto* activation = static_cast<const ActivationInput*>(opaque);
  const bool standalone = activation &&
                          activation->tensor_parallel_world == 1 &&
                          activation->tensor_parallel_rank == 0 &&
                          !activation->tensor_parallel_opaque &&
                          !activation->all_reduce_fp32 &&
                          !activation->all_reduce_bf16;
  const bool tensor_parallel = activation &&
                               activation->tensor_parallel_world == 2 &&
                               activation->tensor_parallel_rank < 2 &&
                               activation->tensor_parallel_opaque &&
                               activation->all_reduce_fp32 &&
                               activation->all_reduce_bf16;
  if (!activation || !activation->context_owner ||
      !current_sm121(activation->expected_context) || !nodes ||
      count == 0 || count > 90 || (!standalone && !tensor_parallel)) {
    reject(reason, "V4 window-layer activation differs");
    return nullptr;
  }
  std::array<bool, 90> seen{};
  for (std::size_t i = 0; i < count; ++i) {
    if (!validate(nodes[i], reason)) return nullptr;
    if (serving_woa(*nodes[i]) && !tensor_parallel)
      return reject(reason, "serving WO-A requires TP2"), nullptr;
    const bool prepare_node = prepare(*nodes[i]) || ratio4_prepare(*nodes[i]) ||
                              ratio128_prepare(*nodes[i]);
    const auto index = embedding(*nodes[i]) ? 86 : final_norm(*nodes[i]) ? 87 :
                       lm_head(*nodes[i]) ? 88 : greedy(*nodes[i]) ? 89 :
                       2 * layer(nodes[i]->operation_id,
                                 prepare_node ? ".prepare" : ".finish") +
                           static_cast<int>(!prepare_node);
    if (seen[index])
      return reject(reason, "V4 window-layer node duplicated"), nullptr;
    seen[index] = true;
  }
  try {
    auto x = std::make_unique<Instance>(*activation);
    bool ok =
      load(x->modules[0], x->quant_hidden, e::quant_hidden_cubin,
           "act_quant_kernel__kernel", 8192) &&
      load(x->modules[1], x->quant_q, e::attention_quant_q_cubin,
           "act_quant_kernel__kernel", 8192) &&
      load(x->modules[2], x->quant_kv, e::attention_quant_kv_cubin,
           "act_quant_kernel__kernel", 4096) &&
      load(x->modules[3], x->quant_wo, e::attention_quant_wo_cubin,
           "act_quant_kernel__kernel", 8192) &&
      load(x->modules[4], x->wq_a, e::attention_wq_a_cubin,
           "fp8_gemm_kernel__kernel", 20608) &&
      load(x->modules[5], x->wq_b, e::attention_wq_b_cubin,
           "fp8_gemm_kernel__kernel", 20608) &&
      load(x->modules[6], x->wkv, e::attention_wkv_cubin,
           "fp8_gemm_kernel__kernel", 20608) &&
      load(x->modules[7], x->wo_b, e::attention_wo_b_cubin,
           "fp8_gemm_kernel__kernel", 20608) &&
      load(x->modules[8], x->sparse, e::attention_sparse_cubin,
           "sparse_attn_kernel__kernel", 87024) &&
      cuModuleLoadData(&x->modules[9], e::attention_glue_cubin) == CUDA_SUCCESS &&
      cuModuleGetFunction(&x->weighted_norm, x->modules[9],
                          "deepseek_v4_weighted_rmsnorm") == CUDA_SUCCESS &&
      cuModuleGetFunction(&x->head_norm, x->modules[9],
                          "deepseek_v4_head_rmsnorm") == CUDA_SUCCESS &&
      cuModuleGetFunction(&x->rope, x->modules[9],
                          "deepseek_v4_base_rope") == CUDA_SUCCESS &&
      load(x->modules[12], x->window_indices, e::layer0_glue_cubin,
           "deepseek_v4_window_indices") &&
      cuModuleGetFunction(&x->ratio4_convert, x->modules[12],
                          "deepseek_v4_bf16_to_fp32_4096") == CUDA_SUCCESS &&
      cuModuleGetFunction(&x->ratio4_store, x->modules[12],
                          "deepseek_v4_ratio4_store_tail") == CUDA_SUCCESS &&
      cuModuleGetFunction(&x->ratio128_store, x->modules[12],
                          "deepseek_v4_ratio128_store_tail") == CUDA_SUCCESS &&
      cuModuleGetFunction(&x->table_rope, x->modules[12],
                          "deepseek_v4_table_rope") == CUDA_SUCCESS &&
      cuModuleGetFunction(&x->index_rope, x->modules[12],
                          "deepseek_v4_index_table_rope") == CUDA_SUCCESS &&
      cuModuleGetFunction(&x->ratio4_pool, x->modules[12],
                          "deepseek_v4_ratio4_pool_norm") == CUDA_SUCCESS &&
      cuModuleGetFunction(&x->ratio128_pool, x->modules[12],
                          "deepseek_v4_ratio128_pool_norm") == CUDA_SUCCESS &&
      cuModuleGetFunction(&x->hadamard, x->modules[12],
                          "deepseek_v4_hadamard128") == CUDA_SUCCESS &&
      cuModuleGetFunction(&x->ratio4_indices, x->modules[12],
                          "deepseek_v4_ratio4_indices") == CUDA_SUCCESS &&
      cuModuleGetFunction(&x->ratio4_scored_indices, x->modules[12],
                          "deepseek_v4_ratio4_scored_indices") == CUDA_SUCCESS &&
      cuModuleGetFunction(&x->embedding, x->modules[12],
                          "deepseek_v4_embedding_expand") == CUDA_SUCCESS &&
      cuModuleGetFunction(&x->head_coeff, x->modules[12],
                          "deepseek_v4_hc_head_coeff") == CUDA_SUCCESS &&
      cuModuleGetFunction(&x->greedy, x->modules[12],
                          "deepseek_v4_greedy_argmax") == CUDA_SUCCESS &&
      load(x->modules[13], x->quant_index, e::ratio4_quant_index_cubin,
           "fp4_quant_kernel__kernel", 2048) &&
      load(x->modules[14], x->index_wq_b, e::index_wq_b_cubin,
           "fp8_gemm_kernel__kernel", 20608) &&
      load(x->modules[15], x->woa, e::woa_cubin, e::woa_entry, 95616) &&
      load(x->modules[16], x->woa_quant, e::woa_quant_cubin, e::woa_quant_entry, 16) &&
      load(x->modules[17], x->wob, e::wob_cubin, e::wob_entry, 98816) &&
      load(x->modules[18], x->wob_quant, e::wob_quant_cubin, e::wob_quant_entry, 0) &&
      load(x->modules[19], x->sparse_tp2, e::attention_sparse_tp2_cubin,
           "sparse_attn_kernel__kernel", 51696) &&
      load(x->modules[10], x->sinkhorn, e::hc_sinkhorn_cubin,
           "hc_split_sinkhorn_kernel__kernel", 96) &&
      cuModuleLoadData(&x->modules[11], e::hc_glue_cubin) == CUDA_SUCCESS &&
      cuModuleGetFunction(&x->convert, x->modules[11],
                          "deepseek_v4_hc_bf16_to_fp32") == CUDA_SUCCESS &&
      cuModuleGetFunction(&x->scale_mixes, x->modules[11],
                          "deepseek_v4_hc_scale_mixes") == CUDA_SUCCESS &&
      cuModuleGetFunction(&x->hc_pre, x->modules[11],
                          "deepseek_v4_hc_pre") == CUDA_SUCCESS &&
      cuModuleGetFunction(&x->hc_post, x->modules[11],
                          "deepseek_v4_hc_post") == CUDA_SUCCESS &&
      cuModuleGetFunction(&x->rmsnorm, x->modules[11],
                          "deepseek_v4_hc_rmsnorm4096") == CUDA_SUCCESS;
    for (auto function : {x->weighted_norm, x->head_norm, x->rope,
                          x->ratio4_convert, x->ratio4_store,
                          x->ratio128_store, x->table_rope,
                          x->index_rope, x->ratio4_pool, x->ratio128_pool,
                          x->hadamard,
                          x->ratio4_indices,
                          x->ratio4_scored_indices,
                          x->embedding, x->head_coeff, x->greedy,
                          x->convert, x->scale_mixes, x->hc_pre,
                          x->hc_post, x->rmsnorm})
      ok = function && cuFuncLoad(function) == CUDA_SUCCESS && ok;
    ok = cublasCreate(&x->blas) == CUBLAS_STATUS_SUCCESS &&
         cublasSetMathMode(x->blas, CUBLAS_PEDANTIC_MATH) ==
             CUBLAS_STATUS_SUCCESS && ok;
    if (std::getenv("MIRAGE_V4_ATTENTION_OVERLAP"))
      ok = cuStreamCreate(&x->compressor_stream, CU_STREAM_NON_BLOCKING) ==
               CUDA_SUCCESS &&
           cuEventCreate(&x->compressor_ready, CU_EVENT_DISABLE_TIMING) ==
               CUDA_SUCCESS &&
           cuEventCreate(&x->compressor_done, CU_EVENT_DISABLE_TIMING) ==
               CUDA_SUCCESS && ok;
    if (!ok) return reject(reason, "V4 layer-0 native preload failed"), nullptr;
    return x.release();
  } catch (...) {
    return reject(reason, "V4 layer-0 activation exception"), nullptr;
  }
}
void destroy(void* opaque) noexcept { delete static_cast<Instance*>(opaque); }

struct Workspace {
  CUdeviceptr base, flat, mixes, rsqrt, pre, pre_hidden, attention_input;
  CUdeviceptr hidden_fp8, hidden_scale, q_a, q_fp8, q_scale, q_heads;
  CUdeviceptr q_head_scale, kv, kv_nope, kv_scale, indices, sparse;
  CUdeviceptr wo_input, wo_fp8, wo_scale, attention_output;
  CUdeviceptr ratio_input, ratio_main_kv, ratio_main_score;
  CUdeviceptr ratio_index_kv, ratio_index_score, ratio_combined_kv;
  CUdeviceptr ratio_indices, ratio_index_scale;
  CUdeviceptr index_query, index_query_scale, index_weights, index_logits;
  explicit Workspace(void* raw) noexcept
      : base(reinterpret_cast<CUdeviceptr>(raw)), flat(base + flat_at),
        mixes(base + mixes_at), rsqrt(base + rsqrt_at), pre(base + pre_at),
        pre_hidden(base + pre_hidden_at), attention_input(base + attention_input_at),
        hidden_fp8(base + hidden_fp8_at), hidden_scale(base + hidden_scale_at),
        q_a(base + q_a_at), q_fp8(base + q_fp8_at), q_scale(base + q_scale_at),
        q_heads(base + q_heads_at), q_head_scale(base + q_head_scale_at),
        kv(base + kv_at), kv_nope(base + kv_nope_at), kv_scale(base + kv_scale_at),
        indices(base + indices_at), sparse(base + sparse_at),
        wo_input(base + wo_input_at), wo_fp8(base + wo_fp8_at),
        wo_scale(base + wo_scale_at), attention_output(base + attention_output_at),
        ratio_input(base + ratio_input_at), ratio_main_kv(base + ratio_main_kv_at),
        ratio_main_score(base + ratio_main_score_at),
        ratio_index_kv(base + ratio_index_kv_at),
        ratio_index_score(base + ratio_index_score_at),
        ratio_combined_kv(base + ratio_combined_kv_at),
        ratio_indices(base + ratio_indices_at),
        ratio_index_scale(base + ratio_index_scale_at),
        index_query(base + index_query_at),
        index_query_scale(base + index_query_scale_at),
        index_weights(base + index_weights_at),
        index_logits(base + index_logits_at) {}
};
bool range(const void* pointer, std::size_t bytes, std::size_t alignment) noexcept {
  const auto address = reinterpret_cast<std::uintptr_t>(pointer);
  return address && bytes && address % alignment == 0 &&
         address <= std::numeric_limits<std::uintptr_t>::max() - bytes;
}
bool overlap(const void* a, std::size_t a_bytes,
             const void* b, std::size_t b_bytes) noexcept {
  const auto x = reinterpret_cast<std::uintptr_t>(a),
             y = reinterpret_cast<std::uintptr_t>(b);
  return x < y + b_bytes && y < x + a_bytes;
}
bool hc_coeff(Instance& x, Workspace& w, CUdeviceptr state,
              CUdeviceptr fn, CUdeviceptr scale, CUdeviceptr base,
              CUdeviceptr post, CUdeviceptr comb, CUstream stream) noexcept {
  std::array<void*, 2> convert_args{&state, &w.flat};
  if (cuLaunchKernel(x.convert, 64, 1, 1, 256, 1, 1, 0,
                     stream, convert_args.data(), nullptr) != CUDA_SUCCESS)
    return false;
  constexpr float alpha = 1.0F, beta = 0.0F;
  if (cublasSgemm(x.blas, CUBLAS_OP_T, CUBLAS_OP_N, 24, 1, 4 * hidden,
                  &alpha, reinterpret_cast<const float*>(fn), 4 * hidden,
                  reinterpret_cast<const float*>(w.flat), 4 * hidden,
                  &beta, reinterpret_cast<float*>(w.mixes), 24) !=
      CUBLAS_STATUS_SUCCESS) return false;
  std::array<void*, 3> scale_args{&w.flat, &w.mixes, &w.rsqrt};
  if (cuLaunchKernel(x.scale_mixes, 1, 1, 1, 256, 1, 1, 0,
                     stream, scale_args.data(), nullptr) != CUDA_SUCCESS)
    return false;
  int rows = 1;
  std::array<void*, 7> sinkhorn_args{&comb, &base, &scale, &w.mixes,
                                     &post, &w.pre, &rows};
  return cuLaunchKernel(x.sinkhorn, 1, 1, 1, 64, 1, 1, 96,
                        stream, sinkhorn_args.data(), nullptr) == CUDA_SUCCESS;
}
bool hc_pre_norm(Instance& x, Workspace& w, CUdeviceptr state,
                 CUdeviceptr gamma, CUdeviceptr output,
                 CUstream stream) noexcept {
  std::array<void*, 3> pre_args{&state, &w.pre, &w.pre_hidden};
  std::array<void*, 3> norm_args{&w.pre_hidden, &gamma, &output};
  return cuLaunchKernel(x.hc_pre, 16, 1, 1, 256, 1, 1, 0,
                        stream, pre_args.data(), nullptr) == CUDA_SUCCESS &&
         cuLaunchKernel(x.rmsnorm, 1, 1, 1, 256, 1, 1, 0,
                        stream, norm_args.data(), nullptr) == CUDA_SUCCESS;
}
bool projection_fp32(Instance& x, const void* input, const void* weight,
                     void* output, int rows, ScalarType dtype) noexcept {
  constexpr float alpha = 1.0F, beta = 0.0F;
  if (dtype == ScalarType::bf16)
    return cublasGemmEx(x.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, 1, hidden,
        &alpha, weight, CUDA_R_16BF, hidden, input, CUDA_R_16BF, hidden,
        &beta, output, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F_PEDANTIC,
        CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
  return dtype == ScalarType::fp32 &&
         cublasSgemv(x.blas, CUBLAS_OP_T, hidden, rows, &alpha,
             static_cast<const float*>(weight), hidden,
             static_cast<const float*>(input), 1, &beta,
             static_cast<float*>(output), 1) == CUBLAS_STATUS_SUCCESS;
}
template<std::size_t Rank>
bool woa_tma(CUtensorMap& map, CUdeviceptr pointer, CUtensorMapDataType dtype,
             std::array<cuuint64_t, Rank> dims,
             std::array<cuuint64_t, Rank - 1> strides,
             std::array<cuuint32_t, Rank> tile, CUtensorMapSwizzle swizzle) noexcept {
  std::array<cuuint32_t, Rank> elements{};
  elements.fill(1);
  return cuTensorMapEncodeTiled(&map, dtype, Rank, reinterpret_cast<void*>(pointer),
      dims.data(), strides.data(), tile.data(), elements.data(), CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
bool launch_woa(Instance& x, Workspace& w, CUdeviceptr weight, CUdeviceptr scale,
                CUdeviceptr rotary, int rank, int position,
                const void* device_position, CUstream stream) noexcept {
  // Reuse the dead HC scratch, not a new allocation. HC-FFN only reuses it after
  // WO-B. The 512-byte scale is the full four-row TMA footprint, NOT 500 bytes.
  static_assert(16384 + 512 + 256 <= mixes_at - flat_at);
  CUdeviceptr input = w.sparse + rank * 32768, aq = w.flat, as = w.flat + 16384;
  CUdeviceptr pos = w.flat + 16896, out = w.wo_input + rank * 8192, null{};
  weight += rank * 16777216;
  scale += rank * 131072;
  std::uint32_t tokens=1, o_token=16384, o_head=512, cache_pos=64,
      x_group=4096, x_token=4096, s_group=32, s_k=4;
  std::array<void*,15> quant_args{&input,&pos,&rotary,&aq,&as,&tokens,
      &o_token,&o_head,&cache_pos,&x_group,&x_token,&s_group,&s_k,&null,&null};
  CUlaunchAttribute pdl{};
  pdl.id=CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
  pdl.value.programmaticStreamSerializationAllowed=1;
  CUlaunchConfig config{};
  config.gridDimX=4; config.gridDimY=32; config.gridDimZ=1;
  config.blockDimX=128; config.blockDimY=1; config.blockDimZ=1;
  config.sharedMemBytes=16; config.hStream=stream; config.attrs=&pdl; config.numAttrs=1;
  const bool positioned = device_position
      ? mirage_deepseek_v4_graph_set_position(
            reinterpret_cast<void*>(pos), device_position,
            reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess
      : cuMemsetD32Async(pos, static_cast<unsigned>(position), 1, stream) == CUDA_SUCCESS &&
            cuMemsetD32Async(pos + 4, 0, 1, stream) == CUDA_SUCCESS;
  if (!positioned ||
      cuMemsetD8Async(w.wo_input, 0, 16384, stream) != CUDA_SUCCESS ||
      cuLaunchKernelEx(&config, x.woa_quant, quant_args.data(), nullptr) != CUDA_SUCCESS)
    return false;
  std::array<CUtensorMap,5> maps{};
  if (!woa_tma<3>(maps[0], weight, CU_TENSOR_MAP_DATA_TYPE_UINT8,
          {4096,1024,4}, {4096,4194304}, {128,128,1}, CU_TENSOR_MAP_SWIZZLE_128B) ||
      !woa_tma<3>(maps[1], aq, CU_TENSOR_MAP_DATA_TYPE_UINT8,
          {4096,1,4}, {4096,4096}, {128,16,1}, CU_TENSOR_MAP_SWIZZLE_128B) ||
      !woa_tma<2>(maps[2], scale, CU_TENSOR_MAP_DATA_TYPE_INT32,
          {1024,32}, {4096}, {128,1}, CU_TENSOR_MAP_SWIZZLE_NONE) ||
      !woa_tma<2>(maps[3], as, CU_TENSOR_MAP_DATA_TYPE_INT32,
          {4,32}, {16}, {16,1}, CU_TENSOR_MAP_SWIZZLE_NONE) ||
      // Upstream's unused output map; gmem epilogue stores use scalar strides.
      !woa_tma<3>(maps[4], out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
          {1,1024,4}, {8192,2048}, {16,128,1}, CU_TENSOR_MAP_SWIZZLE_NONE)) return false;
  std::uint32_t m=1024, n=1, k=4096, stride_m=1, stride_n=4096, stride_batch=1024;
  std::array<void*,18> args{&out,&null,&null,&null,&null,&null,&null,
      &m,&n,&k,&stride_m,&stride_n,&stride_batch,&maps[0],&maps[1],&maps[2],&maps[3],&maps[4]};
  config.gridDimX=48; config.gridDimY=1; config.blockDimX=384; config.sharedMemBytes=95616;
  return cuLaunchKernelEx(&config, x.woa, args.data(), nullptr) == CUDA_SUCCESS;
}
bool launch_wob(Instance& x, Workspace& w, CUdeviceptr weight, CUdeviceptr scale,
                int rank, CUstream stream) noexcept {
  // WO-A has retired this scratch. Native quant writes all 128 scale bytes,
  // including the three padded TMA rows; 116 logical bytes are insufficient.
  static_assert(4096 + 128 <= mixes_at - flat_at);
  CUdeviceptr input = w.wo_input + rank * 8192, aq = w.flat, as = w.flat + 4096;
  CUdeviceptr out = w.attention_output, null{};
  weight += rank * 16777216;
  scale += rank * 131072;
  std::array<CUtensorMap,5> maps{};
  if (!woa_tma<2>(maps[0], weight, CU_TENSOR_MAP_DATA_TYPE_UINT8,
          {4096,4096}, {4096}, {64,128}, CU_TENSOR_MAP_SWIZZLE_64B) ||
      !woa_tma<2>(maps[1], aq, CU_TENSOR_MAP_DATA_TYPE_UINT8,
          {4096,1}, {4096}, {64,16}, CU_TENSOR_MAP_SWIZZLE_64B) ||
      !woa_tma<2>(maps[2], scale, CU_TENSOR_MAP_DATA_TYPE_INT32,
          {4096,8}, {16384}, {128,1}, CU_TENSOR_MAP_SWIZZLE_NONE) ||
      !woa_tma<2>(maps[3], as, CU_TENSOR_MAP_DATA_TYPE_INT32,
          {4,8}, {16}, {16,1}, CU_TENSOR_MAP_SWIZZLE_NONE) ||
      !woa_tma<2>(maps[4], out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
          {4096,4096}, {8192}, {16,128}, CU_TENSOR_MAP_SWIZZLE_NONE)) return false;
  std::array<void*,3> quant_args{&input,&aq,&as};
  if (cuLaunchKernel(x.wob_quant,8,1,1,128,1,1,0,stream,quant_args.data(),nullptr) != CUDA_SUCCESS)
    return false;
  std::uint32_t m=4096, n=1, k=4096, stride_m=1, stride_n=4096, stride_batch=0;
  std::array<void*,18> args{&out,&null,&null,&null,&null,&null,&null,
      &m,&n,&k,&stride_m,&stride_n,&stride_batch,&maps[0],&maps[1],&maps[2],&maps[3],&maps[4]};
  CUlaunchAttribute pdl{};
  pdl.id=CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
  pdl.value.programmaticStreamSerializationAllowed=1;
  CUlaunchConfig config{};
  config.gridDimX=48; config.gridDimY=1; config.gridDimZ=1;
  config.blockDimX=384; config.blockDimY=1; config.blockDimZ=1;
  config.sharedMemBytes=98816; config.hStream=stream; config.attrs=&pdl; config.numAttrs=1;
  return cuLaunchKernelEx(&config,x.wob,args.data(),nullptr) == CUDA_SUCCESS;
}
bool ratio4_tail(Instance& x, Workspace& w, CUdeviceptr input,
                 const ResidentNodeDescriptorV1& node,
                 const void* const* operands, void* const* states,
                 int position, const void* device_position,
                 CUstream stream) noexcept {
  if (position < 0 || position >= 16) return false;
  std::array<void*, 2> convert_args{&input, &w.ratio_input};
  const bool need_wide = node.resident_operands[22].dtype == ScalarType::fp32 ||
                        node.resident_operands[23].dtype == ScalarType::fp32 ||
                        node.resident_operands[26].dtype == ScalarType::fp32 ||
                        node.resident_operands[27].dtype == ScalarType::fp32;
  if (need_wide && cuLaunchKernel(x.ratio4_convert, 16, 1, 1, 256, 1, 1, 0,
                     stream, convert_args.data(), nullptr) != CUDA_SUCCESS)
    return false;
  const auto gemv = [&](std::size_t operand_index, CUdeviceptr output,
                        int columns) {
    const auto dtype = node.resident_operands[operand_index].dtype;
    return projection_fp32(x, reinterpret_cast<const void*>(
        dtype == ScalarType::bf16 ? input : w.ratio_input), operands[operand_index],
        reinterpret_cast<void*>(output), columns, dtype);
  };
  bool ok = gemv(22, w.ratio_main_kv, 1024) &&
            gemv(23, w.ratio_main_score, 1024) &&
            gemv(26, w.ratio_index_kv, 256) &&
            gemv(27, w.ratio_index_score, 256);
  CUdeviceptr main_kv_state = reinterpret_cast<CUdeviceptr>(states[1]);
  CUdeviceptr main_score_state = reinterpret_cast<CUdeviceptr>(states[2]);
  CUdeviceptr index_kv_state = reinterpret_cast<CUdeviceptr>(states[3]);
  CUdeviceptr index_score_state = reinterpret_cast<CUdeviceptr>(states[4]);
  CUdeviceptr main_ape = reinterpret_cast<CUdeviceptr>(operands[20]);
  CUdeviceptr index_ape = reinterpret_cast<CUdeviceptr>(operands[24]);
  if (device_position) {
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    ok = ok && mirage_deepseek_v4_graph_ratio4_store(
                   reinterpret_cast<const void*>(w.ratio_main_kv),
                   reinterpret_cast<const void*>(w.ratio_main_score),
                   reinterpret_cast<const void*>(main_ape),
                   reinterpret_cast<void*>(main_kv_state),
                   reinterpret_cast<void*>(main_score_state), device_position,
                   1024, cuda_stream) == cudaSuccess &&
         mirage_deepseek_v4_graph_ratio4_store(
             reinterpret_cast<const void*>(w.ratio_index_kv),
             reinterpret_cast<const void*>(w.ratio_index_score),
             reinterpret_cast<const void*>(index_ape),
             reinterpret_cast<void*>(index_kv_state),
             reinterpret_cast<void*>(index_score_state), device_position, 256,
             cuda_stream) == cudaSuccess;
    CUdeviceptr main_norm = reinterpret_cast<CUdeviceptr>(operands[21]);
    CUdeviceptr index_norm = reinterpret_cast<CUdeviceptr>(operands[25]);
    int main_output_dimension = 512, index_output_dimension = 128;
    std::array<void*, 5> main_pool{&main_kv_state, &main_score_state,
                                   &main_norm, &w.kv,
                                   &main_output_dimension};
    std::array<void*, 5> index_pool{&index_kv_state, &index_score_state,
                                    &index_norm, &w.index_query,
                                    &index_output_dimension};
    CUdeviceptr frequencies = reinterpret_cast<CUdeviceptr>(operands[28]);
    int rows = 1;
    std::array<void*, 4> main_quant{&w.kv_scale, &w.kv, &w.kv_nope, &rows};
    std::array<void*, 4> index_quant{&w.ratio_index_scale, &w.index_query,
                                     &w.index_query, &rows};
    std::array<void*, 1> hadamard_args{&w.index_query};
    ok = ok && cuLaunchKernel(x.ratio4_pool, 1, 1, 1, 256, 1, 1, 0,
                              stream, main_pool.data(), nullptr) == CUDA_SUCCESS &&
         cuLaunchKernel(x.ratio4_pool, 1, 1, 1, 256, 1, 1, 0,
                        stream, index_pool.data(), nullptr) == CUDA_SUCCESS &&
         mirage_deepseek_v4_graph_rope(
             reinterpret_cast<void*>(w.kv),
             reinterpret_cast<const void*>(frequencies), device_position,
             1, 0, 4, cuda_stream) == cudaSuccess &&
         cuLaunchKernel(x.quant_kv, 1, 7, 1, 128, 1, 1, 4096,
                        stream, main_quant.data(), nullptr) == CUDA_SUCCESS &&
         mirage_deepseek_v4_graph_index_rope(
             reinterpret_cast<void*>(w.index_query),
             reinterpret_cast<const void*>(frequencies), device_position,
             1, 4, cuda_stream) == cudaSuccess &&
         cuLaunchKernel(x.hadamard, 1, 1, 1, 128, 1, 1, 0,
                        stream, hadamard_args.data(), nullptr) == CUDA_SUCCESS &&
         cuLaunchKernel(x.quant_index, 1, 4, 1, 128, 1, 1, 2048,
                        stream, index_quant.data(), nullptr) == CUDA_SUCCESS &&
         mirage_deepseek_v4_graph_ratio4_commit(
             reinterpret_cast<void*>(main_kv_state),
             reinterpret_cast<void*>(main_score_state),
             reinterpret_cast<void*>(index_kv_state),
             reinterpret_cast<void*>(index_score_state), states[5], states[6],
             reinterpret_cast<const void*>(w.kv),
             reinterpret_cast<const void*>(w.kv_nope),
             reinterpret_cast<const void*>(w.index_query), device_position,
             cuda_stream) == cudaSuccess;
    return ok;
  }
  if (position == 0) {
    ok = ok && cuMemsetD32Async(main_score_state, 0xff800000U,
                                8 * 1024, stream) == CUDA_SUCCESS &&
         cuMemsetD32Async(index_score_state, 0xff800000U,
                          8 * 256, stream) == CUDA_SUCCESS;
  }
  int main_dimension = 1024;
  std::array<void*, 7> main_args{
      &w.ratio_main_kv, &w.ratio_main_score, &main_ape,
      &main_kv_state, &main_score_state, &position, &main_dimension};
  int index_dimension = 256;
  std::array<void*, 7> index_args{
      &w.ratio_index_kv, &w.ratio_index_score, &index_ape,
      &index_kv_state, &index_score_state, &position, &index_dimension};
  ok = ok && cuLaunchKernel(x.ratio4_store, 4, 1, 1, 256, 1, 1, 0,
                            stream, main_args.data(), nullptr) == CUDA_SUCCESS &&
       cuLaunchKernel(x.ratio4_store, 1, 1, 1, 256, 1, 1, 0,
                      stream, index_args.data(), nullptr) == CUDA_SUCCESS;
  if (!ok || position % 4 != 3) return ok;

  const auto compressed_row = static_cast<std::size_t>(position / 4);
  CUdeviceptr compressed = reinterpret_cast<CUdeviceptr>(states[5]) +
                           compressed_row * 512 * 2;
  CUdeviceptr index_cache = reinterpret_cast<CUdeviceptr>(states[6]) +
                            compressed_row * 128 * 2;
  CUdeviceptr main_norm = reinterpret_cast<CUdeviceptr>(operands[21]);
  int main_output_dimension = 512;
  std::array<void*, 5> main_pool{
      &main_kv_state, &main_score_state, &main_norm, &compressed,
      &main_output_dimension};
  CUdeviceptr index_norm = reinterpret_cast<CUdeviceptr>(operands[25]);
  int index_output_dimension = 128;
  std::array<void*, 5> index_pool{
      &index_kv_state, &index_score_state, &index_norm, &index_cache,
      &index_output_dimension};
  ok = cuLaunchKernel(x.ratio4_pool, 1, 1, 1, 256, 1, 1, 0,
                      stream, main_pool.data(), nullptr) == CUDA_SUCCESS &&
       cuLaunchKernel(x.ratio4_pool, 1, 1, 1, 256, 1, 1, 0,
                      stream, index_pool.data(), nullptr) == CUDA_SUCCESS &&
       cuMemcpyDtoDAsync(main_kv_state, main_kv_state + 4 * 1024 * 4,
                         4 * 1024 * 4, stream) == CUDA_SUCCESS &&
       cuMemcpyDtoDAsync(main_score_state, main_score_state + 4 * 1024 * 4,
                         4 * 1024 * 4, stream) == CUDA_SUCCESS &&
       cuMemcpyDtoDAsync(index_kv_state, index_kv_state + 4 * 256 * 4,
                         4 * 256 * 4, stream) == CUDA_SUCCESS &&
       cuMemcpyDtoDAsync(index_score_state, index_score_state + 4 * 256 * 4,
                         4 * 256 * 4, stream) == CUDA_SUCCESS;
  int rope_position = position + 1 - 4, one_head = 1, inverse = 0;
  CUdeviceptr frequencies = reinterpret_cast<CUdeviceptr>(operands[28]);
  std::array<void*, 5> main_rope{
      &compressed, &frequencies, &rope_position, &one_head, &inverse};
  std::array<void*, 3> index_rope{
      &index_cache, &frequencies, &rope_position};
  int rows = 1;
  std::array<void*, 4> main_quant{
      &w.kv_scale, &compressed, &w.kv_nope, &rows};
  std::array<void*, 4> index_quant{
      &w.ratio_index_scale, &index_cache, &index_cache, &rows};
  std::array<void*, 1> hadamard_args{&index_cache};
  return ok &&
         cuLaunchKernel(x.table_rope, 1, 1, 1, 256, 1, 1, 0,
                        stream, main_rope.data(), nullptr) == CUDA_SUCCESS &&
         cuLaunchKernel(x.quant_kv, 1, 7, 1, 128, 1, 1, 4096,
                        stream, main_quant.data(), nullptr) == CUDA_SUCCESS &&
         cuMemcpyDtoDAsync(compressed, w.kv_nope, 448 * 2,
                           stream) == CUDA_SUCCESS &&
         cuLaunchKernel(x.index_rope, 1, 1, 1, 32, 1, 1, 0,
                        stream, index_rope.data(), nullptr) == CUDA_SUCCESS &&
         cuLaunchKernel(x.hadamard, 1, 1, 1, 128, 1, 1, 0,
                        stream, hadamard_args.data(), nullptr) == CUDA_SUCCESS &&
         cuLaunchKernel(x.quant_index, 1, 4, 1, 128, 1, 1, 2048,
                        stream, index_quant.data(), nullptr) == CUDA_SUCCESS;
}
bool ratio128_tail(Instance& x, Workspace& w, CUdeviceptr input,
                   const ResidentNodeDescriptorV1& node,
                   const void* const* operands, void* const* states,
                   int position, const void* device_position,
                   CUstream stream) noexcept {
  if (position < 0 || position >= 128) return false;
  std::array<void*, 2> convert_args{&input, &w.ratio_input};
  const bool need_wide = node.resident_operands[22].dtype == ScalarType::fp32 ||
                        node.resident_operands[23].dtype == ScalarType::fp32;
  if (need_wide && cuLaunchKernel(x.ratio4_convert, 16, 1, 1, 256, 1, 1, 0,
                     stream, convert_args.data(), nullptr) != CUDA_SUCCESS)
    return false;
  const auto gemv = [&](std::size_t operand_index, CUdeviceptr output) {
    const auto dtype = node.resident_operands[operand_index].dtype;
    return projection_fp32(x, reinterpret_cast<const void*>(
        dtype == ScalarType::bf16 ? input : w.ratio_input), operands[operand_index],
        reinterpret_cast<void*>(output), 512, dtype);
  };
  CUdeviceptr kv_state = reinterpret_cast<CUdeviceptr>(states[1]);
  CUdeviceptr score_state = reinterpret_cast<CUdeviceptr>(states[2]);
  bool ok = gemv(22, w.ratio_main_kv) && gemv(23, w.ratio_main_score);
  CUdeviceptr ape = reinterpret_cast<CUdeviceptr>(operands[20]);
  if (device_position) {
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    CUdeviceptr norm = reinterpret_cast<CUdeviceptr>(operands[21]);
    CUdeviceptr frequencies = reinterpret_cast<CUdeviceptr>(operands[24]);
    int rope_position = 0, one_head = 1, inverse = 0, rows = 1;
    std::array<void*, 5> rope{
        &w.kv, &frequencies, &rope_position, &one_head, &inverse};
    std::array<void*, 4> quant{&w.kv_scale, &w.kv, &w.kv_nope, &rows};
    return ok && mirage_deepseek_v4_graph_ratio128_store(
                     reinterpret_cast<const void*>(w.ratio_main_kv),
                     reinterpret_cast<const void*>(w.ratio_main_score),
                     reinterpret_cast<const void*>(ape),
                     reinterpret_cast<void*>(kv_state),
                     reinterpret_cast<void*>(score_state), device_position,
                     cuda_stream) == cudaSuccess &&
           mirage_deepseek_v4_graph_ratio128_pool(
               reinterpret_cast<const void*>(kv_state),
               reinterpret_cast<const void*>(score_state),
               reinterpret_cast<const void*>(norm),
               reinterpret_cast<void*>(w.kv), device_position,
               cuda_stream) == cudaSuccess &&
           cuLaunchKernel(x.table_rope, 1, 1, 1, 256, 1, 1, 0,
                          stream, rope.data(), nullptr) == CUDA_SUCCESS &&
           cuLaunchKernel(x.quant_kv, 1, 7, 1, 128, 1, 1, 4096,
                          stream, quant.data(), nullptr) == CUDA_SUCCESS &&
           mirage_deepseek_v4_graph_ratio128_commit(
               states[3], reinterpret_cast<const void*>(w.kv),
               reinterpret_cast<const void*>(w.kv_nope), device_position,
               cuda_stream) == cudaSuccess;
  }
  if (position == 0)
    ok = ok && cuMemsetD32Async(score_state, 0xff800000U,
                                128 * 512, stream) == CUDA_SUCCESS;
  std::array<void*, 6> arguments{
      &w.ratio_main_kv, &w.ratio_main_score, &ape, &kv_state, &score_state,
      &position};
  ok = ok && cuLaunchKernel(x.ratio128_store, 2, 1, 1, 256, 1, 1, 0,
                            stream, arguments.data(), nullptr) == CUDA_SUCCESS;
  if (!ok || position != 127) return ok;
  CUdeviceptr compressed = reinterpret_cast<CUdeviceptr>(states[3]);
  CUdeviceptr norm = reinterpret_cast<CUdeviceptr>(operands[21]);
  std::array<void*, 4> pool{&kv_state, &score_state, &norm, &compressed};
  int rope_position = 0, one_head = 1, inverse = 0, rows = 1;
  CUdeviceptr frequencies = reinterpret_cast<CUdeviceptr>(operands[24]);
  std::array<void*, 5> rope{
      &compressed, &frequencies, &rope_position, &one_head, &inverse};
  std::array<void*, 4> quant{&w.kv_scale, &compressed, &w.kv_nope, &rows};
  return cuLaunchKernel(x.ratio128_pool, 1, 1, 1, 256, 1, 1, 0,
                        stream, pool.data(), nullptr) == CUDA_SUCCESS &&
         cuLaunchKernel(x.table_rope, 1, 1, 1, 256, 1, 1, 0,
                        stream, rope.data(), nullptr) == CUDA_SUCCESS &&
         cuLaunchKernel(x.quant_kv, 1, 7, 1, 128, 1, 1, 4096,
                        stream, quant.data(), nullptr) == CUDA_SUCCESS &&
         cuMemcpyDtoDAsync(compressed, w.kv_nope, 448 * 2,
                           stream) == CUDA_SUCCESS;
}
bool bf16_gemv(Instance& x, CUdeviceptr input, CUdeviceptr weight,
               CUdeviceptr output, int rows, int columns) noexcept {
  constexpr float alpha = 1.0F, beta = 0.0F;
  return cublasGemmEx(
             x.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, 1, columns, &alpha,
             reinterpret_cast<const void*>(weight), CUDA_R_16BF, columns,
             reinterpret_cast<const void*>(input), CUDA_R_16BF, columns,
             &beta, reinterpret_cast<void*>(output), CUDA_R_16BF, rows,
             CUBLAS_COMPUTE_32F_PEDANTIC,
             CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
}
bool score_ratio4_indices(Instance& x, Workspace& w,
                          const void* const* operands, void* const* states,
                          CUdeviceptr attention_input, int position,
                          const void* device_position,
                          CUstream stream) noexcept {
  int compressed_count = device_position ? 4 : (position + 1) / 4;
  if (!device_position && compressed_count == 0) {
    std::array<void*, 3> arguments{
        &w.ratio_indices, &position, &compressed_count};
    return cuLaunchKernel(x.ratio4_indices, 1, 1, 1, 128, 1, 1, 0,
                          stream, arguments.data(), nullptr) == CUDA_SUCCESS;
  }
  const auto op = [&](std::size_t index) {
    return reinterpret_cast<CUdeviceptr>(operands[index]);
  };
  int rows = 1;
  CUdeviceptr query_weight = op(29), query_scale = op(30);
  std::array<void*, 6> query_arguments{
      &w.q_fp8, &query_weight, &w.index_query,
      &w.q_scale, &query_scale, &rows};
  CUdeviceptr frequencies = op(28);
  std::array<void*, 3> rope_arguments{&w.index_query, &frequencies, &position};
  std::array<void*, 1> hadamard_arguments{&w.index_query};
  int query_rows = 64;
  std::array<void*, 4> quant_arguments{
      &w.index_query_scale, &w.index_query, &w.index_query, &query_rows};
  const auto index_cache = reinterpret_cast<CUdeviceptr>(states[6]);
  constexpr float alpha = 1.0F, beta = 0.0F;
  bool ok = cuLaunchKernel(x.index_wq_b, 64, 1, 1, 128, 1, 1, 20608,
                           stream, query_arguments.data(), nullptr) ==
                CUDA_SUCCESS &&
            (device_position
                 ? mirage_deepseek_v4_graph_index_rope(
                       reinterpret_cast<void*>(w.index_query),
                       reinterpret_cast<const void*>(frequencies),
                       device_position, 64, 1,
                       reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess
                 : cuLaunchKernel(x.index_rope, 64, 1, 1, 32, 1, 1, 0,
                                  stream, rope_arguments.data(), nullptr) ==
                       CUDA_SUCCESS) &&
            cuLaunchKernel(x.hadamard, 64, 1, 1, 128, 1, 1, 0,
                           stream, hadamard_arguments.data(), nullptr) ==
                CUDA_SUCCESS &&
            cuLaunchKernel(x.quant_index, 2, 4, 1, 128, 1, 1, 2048,
                           stream, quant_arguments.data(), nullptr) ==
                CUDA_SUCCESS &&
            bf16_gemv(x, attention_input, op(31), w.index_weights,
                      64, hidden) &&
            cublasGemmEx(
                x.blas, CUBLAS_OP_T, CUBLAS_OP_N, compressed_count, 64,
                128, &alpha,
                reinterpret_cast<const void*>(index_cache), CUDA_R_16BF,
                128, reinterpret_cast<const void*>(w.index_query),
                CUDA_R_16BF, 128, &beta,
                reinterpret_cast<void*>(w.index_logits), CUDA_R_16BF,
                compressed_count, CUBLAS_COMPUTE_32F_PEDANTIC,
                CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
  std::array<void*, 5> score_arguments{
      &w.index_logits, &w.index_weights, &w.ratio_indices,
      &position, &compressed_count};
  return ok && (device_position
      ? mirage_deepseek_v4_graph_ratio4_scored_indices(
            reinterpret_cast<const void*>(w.index_logits),
            reinterpret_cast<const void*>(w.index_weights),
            reinterpret_cast<void*>(w.ratio_indices), device_position,
            reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess
      : cuLaunchKernel(x.ratio4_scored_indices, 1, 1, 1, 512, 1, 1, 0,
                       stream, score_arguments.data(), nullptr) == CUDA_SUCCESS);
}
std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto failed = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  auto* x = static_cast<Instance*>(opaque);
  if (!x || !request || !validate(request->descriptor, nullptr) ||
      !current_sm121(x->activation.expected_context) || request->tokens != 1 ||
      request->position >= 128 || !request->inputs || !request->outputs ||
      reinterpret_cast<std::uintptr_t>(request->stream) <= 2)
    return invalid;
  if (request->device_position) {
    const auto cursor = reinterpret_cast<std::uintptr_t>(request->device_position);
    if (cursor % alignof(std::uint64_t) ||
        cursor > std::numeric_limits<std::uintptr_t>::max() -
                     sizeof(std::uint64_t))
      return invalid;
  }
  const auto& node = *request->descriptor;
  const bool ratio4 = ratio4_prepare(node);
  const bool ratio128 = ratio128_prepare(node);
  const bool compressed = ratio4 || ratio128;
  if ((ratio4 && request->position >= 16) ||
      (ratio128 && request->position >= 128)) return invalid;
  const auto stream = static_cast<CUstream>(request->stream);
  if (embedding(node)) {
    if (!request->resident_operands ||
        !range(request->inputs[0], sizeof(std::int64_t), alignof(std::int64_t)) ||
        !range(request->outputs[0], 4 * hidden * 2, 16) ||
        !range(request->resident_operands[0], vocab * hidden * 2, 16) ||
        overlap(request->inputs[0], sizeof(std::int64_t),
                request->outputs[0], 4 * hidden * 2)) return invalid;
    CUdeviceptr token = reinterpret_cast<CUdeviceptr>(request->inputs[0]);
    CUdeviceptr weight = reinterpret_cast<CUdeviceptr>(
        request->resident_operands[0]);
    CUdeviceptr output = reinterpret_cast<CUdeviceptr>(request->outputs[0]);
    std::array<void*, 3> args{&token, &weight, &output};
    return cuLaunchKernel(x->embedding, 64, 1, 1, 256, 1, 1, 0,
                          stream, args.data(), nullptr) == CUDA_SUCCESS
               ? static_cast<std::int32_t>(KernelStatusV1::success) : failed;
  }
  if (final_norm(node)) {
    if (!request->resident_operands ||
        !range(request->inputs[0], 4 * hidden * 2, 16) ||
        !range(request->outputs[0], hidden * 2, 16) ||
        !range(request->workspace, node.workspace_bytes, 256) ||
        overlap(request->inputs[0], 4 * hidden * 2,
                request->outputs[0], hidden * 2)) return invalid;
    const std::lock_guard lock(x->submission);
    if (cublasSetStream(x->blas, reinterpret_cast<cudaStream_t>(stream)) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasSetWorkspace(x->blas, request->workspace, blas_bytes) !=
            CUBLAS_STATUS_SUCCESS) return failed;
    Workspace w(request->workspace);
    CUdeviceptr input = reinterpret_cast<CUdeviceptr>(request->inputs[0]);
    CUdeviceptr fn = reinterpret_cast<CUdeviceptr>(request->resident_operands[0]);
    CUdeviceptr scale = reinterpret_cast<CUdeviceptr>(request->resident_operands[1]);
    CUdeviceptr base = reinterpret_cast<CUdeviceptr>(request->resident_operands[2]);
    CUdeviceptr gamma = reinterpret_cast<CUdeviceptr>(request->resident_operands[3]);
    CUdeviceptr output = reinterpret_cast<CUdeviceptr>(request->outputs[0]);
    std::array<void*, 2> convert_args{&input, &w.flat};
    constexpr float alpha = 1.0F, beta = 0.0F;
    bool ok = cuLaunchKernel(x->convert, 64, 1, 1, 256, 1, 1, 0,
                             stream, convert_args.data(), nullptr) == CUDA_SUCCESS &&
              cublasSgemv(x->blas, CUBLAS_OP_T, 4 * hidden, 4, &alpha,
                          reinterpret_cast<const float*>(fn), 4 * hidden,
                          reinterpret_cast<const float*>(w.flat), 1, &beta,
                          reinterpret_cast<float*>(w.mixes), 1) ==
                  CUBLAS_STATUS_SUCCESS;
    std::array<void*, 5> coeff_args{&w.flat, &w.mixes, &scale, &base, &w.pre};
    std::array<void*, 3> reduce_args{&input, &w.pre, &w.pre_hidden};
    std::array<void*, 3> norm_args{&w.pre_hidden, &gamma, &output};
    ok = ok && cuLaunchKernel(x->head_coeff, 1, 1, 1, 256, 1, 1, 0,
                              stream, coeff_args.data(), nullptr) == CUDA_SUCCESS &&
         cuLaunchKernel(x->hc_pre, 16, 1, 1, 256, 1, 1, 0,
                        stream, reduce_args.data(), nullptr) == CUDA_SUCCESS &&
         cuLaunchKernel(x->rmsnorm, 1, 1, 1, 256, 1, 1, 0,
                        stream, norm_args.data(), nullptr) == CUDA_SUCCESS;
    const bool released = cublasSetWorkspace(x->blas, nullptr, 0) ==
                              CUBLAS_STATUS_SUCCESS &&
                          cublasSetStream(x->blas, nullptr) ==
                              CUBLAS_STATUS_SUCCESS;
    return ok && released ? static_cast<std::int32_t>(KernelStatusV1::success)
                          : failed;
  }
  if (lm_head(node)) {
    if (!request->resident_operands ||
        !range(request->inputs[0], hidden * 2, 16) ||
        !range(request->outputs[0], vocab * sizeof(float), 16) ||
        !range(request->workspace, node.workspace_bytes, 256) ||
        !range(request->resident_operands[0], node.resident_operands[0].bytes, 16))
      return invalid;
    const std::lock_guard lock(x->submission);
    if (cublasSetStream(x->blas, reinterpret_cast<cudaStream_t>(stream)) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasSetWorkspace(x->blas, request->workspace, blas_bytes) !=
            CUBLAS_STATUS_SUCCESS) return failed;
    Workspace w(request->workspace);
    CUdeviceptr input = reinterpret_cast<CUdeviceptr>(request->inputs[0]);
    CUdeviceptr logits = reinterpret_cast<CUdeviceptr>(request->outputs[0]);
    std::array<void*, 2> convert_args{&input, &w.flat};
    const auto dtype = node.resident_operands[0].dtype;
    const auto world = static_cast<int>(x->activation.tensor_parallel_world);
    const auto rank = static_cast<int>(x->activation.tensor_parallel_rank);
    const int local_vocab = vocab / world;
    const auto weight = static_cast<const std::byte*>(request->resident_operands[0]) +
                        static_cast<std::size_t>(rank) * local_vocab * hidden * width(dtype);
    auto* output = static_cast<float*>(request->outputs[0]) +
                   static_cast<std::size_t>(rank) * local_vocab;
    bool ok = (dtype == ScalarType::bf16 ||
               cuLaunchKernel(x->ratio4_convert, 16, 1, 1, 256, 1, 1, 0,
                              stream, convert_args.data(), nullptr) == CUDA_SUCCESS) &&
              (world == 1 ||
               cuMemsetD8Async(logits, 0, vocab * sizeof(float), stream) ==
                   CUDA_SUCCESS) &&
              projection_fp32(*x, reinterpret_cast<const void*>(
                                  dtype == ScalarType::bf16 ? input : w.flat),
                              weight, output, local_vocab, dtype) &&
              (world == 1 || x->activation.all_reduce_fp32(
                                 x->activation.tensor_parallel_opaque,
                                 request->outputs[0], request->outputs[0], vocab,
                                 request->stream));
    const bool released = cublasSetWorkspace(x->blas, nullptr, 0) ==
                              CUBLAS_STATUS_SUCCESS &&
                          cublasSetStream(x->blas, nullptr) ==
                              CUBLAS_STATUS_SUCCESS;
    return ok && released ? static_cast<std::int32_t>(KernelStatusV1::success)
                          : failed;
  }
  if (greedy(node)) {
    if (!range(request->inputs[0], vocab * sizeof(float), 16) ||
        !range(request->outputs[0], sizeof(std::int64_t), alignof(std::int64_t)))
      return invalid;
    CUdeviceptr logits = reinterpret_cast<CUdeviceptr>(request->inputs[0]);
    CUdeviceptr output = reinterpret_cast<CUdeviceptr>(request->outputs[0]);
    std::array<void*, 2> args{&logits, &output};
    return cuLaunchKernel(x->greedy, 1, 1, 1, 256, 1, 1, 0,
                          stream, args.data(), nullptr) == CUDA_SUCCESS
               ? static_cast<std::int32_t>(KernelStatusV1::success) : failed;
  }
  if (finish(node)) {
    const std::array<std::pair<const void*, std::size_t>, 5> spans{{
        {request->inputs[0], hidden * 2}, {request->inputs[1], 4 * hidden * 2},
        {request->inputs[2], 4 * 4}, {request->inputs[3], 16 * 4},
        {request->outputs[0], 4 * hidden * 2}}};
    for (std::size_t i = 0; i < spans.size(); ++i) {
      if (!range(spans[i].first, spans[i].second, 16)) return invalid;
      for (std::size_t j = 0; j < i; ++j)
        if (overlap(spans[i].first, spans[i].second,
                    spans[j].first, spans[j].second)) return invalid;
    }
    CUdeviceptr branch = reinterpret_cast<CUdeviceptr>(request->inputs[0]);
    CUdeviceptr residual = reinterpret_cast<CUdeviceptr>(request->inputs[1]);
    CUdeviceptr post = reinterpret_cast<CUdeviceptr>(request->inputs[2]);
    CUdeviceptr comb = reinterpret_cast<CUdeviceptr>(request->inputs[3]);
    CUdeviceptr output = reinterpret_cast<CUdeviceptr>(request->outputs[0]);
    std::array<void*, 5> args{&branch, &residual, &post, &comb, &output};
    bool ok = cuLaunchKernel(x->hc_post, 64, 1, 1, 256, 1, 1, 0,
                             stream, args.data(), nullptr) == CUDA_SUCCESS;
    const int layer_id = layer(node.operation_id, ".finish");
    if (ok && layer_id < 3 &&
        x->activation.prefix_layer_output_traces[layer_id])
      ok = cuMemcpyDtoDAsync(
               reinterpret_cast<CUdeviceptr>(
                   x->activation.prefix_layer_output_traces[layer_id]),
               output, 4 * hidden * 2, stream) == CUDA_SUCCESS;
    return ok ? static_cast<std::int32_t>(KernelStatusV1::success) : failed;
  }
  if (!request->mutable_state || !request->resident_operands ||
      !range(request->inputs[0], 4 * hidden * 2, 16) ||
      !range(request->outputs[0], hidden * 2, 16) ||
      !range(request->outputs[1], 4 * hidden * 2, 16) ||
      !range(request->outputs[2], 4 * 4, 16) ||
      !range(request->outputs[3], 16 * 4, 16) ||
      !range(request->mutable_state[0], 128 * head_dim * 2, 16) ||
      !range(request->workspace, node.workspace_bytes, 256) ||
      (ratio4 &&
       (!range(request->mutable_state[1], 8 * 1024 * 4, 16) ||
        !range(request->mutable_state[2], 8 * 1024 * 4, 16) ||
        !range(request->mutable_state[3], 8 * 256 * 4, 16) ||
        !range(request->mutable_state[4], 8 * 256 * 4, 16) ||
        !range(request->mutable_state[5], 4 * 512 * 2, 16) ||
        !range(request->mutable_state[6], 4 * 128 * 2, 16))) ||
      (ratio128 &&
       (!range(request->mutable_state[1], 128 * 512 * 4, 16) ||
        !range(request->mutable_state[2], 128 * 512 * 4, 16) ||
        !range(request->mutable_state[3], 512 * 2, 16)))) return invalid;
  if (serving_woa(node)) {
    const std::size_t extra = ratio4 ? 32 : ratio128 ? 25 : 20;
    if (x->activation.tensor_parallel_world != 2 ||
        !range(request->resident_operands[13], 33554432, 16) ||
        !range(request->resident_operands[extra], 262144, 16) ||
        !range(request->resident_operands[extra + 1], 32768, 16)) return invalid;
  }
  if (serving_wob(node) &&
      (!range(request->resident_operands[14], 33554432, 16) ||
       !range(request->resident_operands[15], 262144, 16))) return invalid;
  const std::lock_guard lock(x->submission);
  if (cublasSetStream(x->blas, reinterpret_cast<cudaStream_t>(stream)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasSetWorkspace(x->blas, request->workspace, blas_bytes) !=
          CUBLAS_STATUS_SUCCESS) return failed;
  Workspace w(request->workspace);
  const auto op = [&](std::size_t index) {
    return reinterpret_cast<CUdeviceptr>(request->resident_operands[index]);
  };
  CUdeviceptr input = reinterpret_cast<CUdeviceptr>(request->inputs[0]);
  CUdeviceptr ffn_input = reinterpret_cast<CUdeviceptr>(request->outputs[0]);
  CUdeviceptr residual = reinterpret_cast<CUdeviceptr>(request->outputs[1]);
  CUdeviceptr post = reinterpret_cast<CUdeviceptr>(request->outputs[2]);
  CUdeviceptr comb = reinterpret_cast<CUdeviceptr>(request->outputs[3]);
  CUdeviceptr kv_state = reinterpret_cast<CUdeviceptr>(request->mutable_state[0]);
  bool ok = hc_coeff(*x, w, input, op(0), op(1), op(2), post, comb, stream) &&
            hc_pre_norm(*x, w, input, op(3), w.attention_input, stream);
  int rows = 1;
  std::array<void*, 4> q_hidden{&w.hidden_scale, &w.attention_input,
                                &w.hidden_fp8, &rows};
  ok = ok && cuLaunchKernel(x->quant_hidden, 1, 32, 1, 128, 1, 1, 8192,
                            stream, q_hidden.data(), nullptr) == CUDA_SUCCESS;
  // Q and compressor/KV consume the same input with disjoint scratch. The
  // compressor and KV retain their order because they reuse kv/kv_scale.
  const bool overlap_compressor = x->compressor_stream;
  const auto compressor_stream = overlap_compressor ? x->compressor_stream : stream;
  if (overlap_compressor) {
    ok = ok && cuEventRecord(x->compressor_ready, stream) == CUDA_SUCCESS &&
         cuStreamWaitEvent(compressor_stream, x->compressor_ready, 0) == CUDA_SUCCESS &&
         cublasSetStream(x->blas, reinterpret_cast<cudaStream_t>(compressor_stream)) ==
             CUBLAS_STATUS_SUCCESS &&
         cublasSetWorkspace(x->blas, request->workspace, blas_bytes) ==
             CUBLAS_STATUS_SUCCESS;
  }
  if (ratio4)
    ok = ok && ratio4_tail(*x, w, w.attention_input, node,
                           request->resident_operands, request->mutable_state,
                           static_cast<int>(request->position),
                           request->device_position, compressor_stream);
  if (ratio128)
    ok = ok && ratio128_tail(*x, w, w.attention_input, node,
                             request->resident_operands,
                             request->mutable_state,
                             static_cast<int>(request->position),
                             request->device_position, compressor_stream);
  if (ok && ratio4) {
    const std::array<std::pair<void*, std::size_t>, 6> traces{{
        {x->activation.compressor_kv_state_trace, 8 * 1024 * 4},
        {x->activation.compressor_score_state_trace, 8 * 1024 * 4},
        {x->activation.indexer_kv_state_trace, 8 * 256 * 4},
        {x->activation.indexer_score_state_trace, 8 * 256 * 4},
        {x->activation.compressed_kv_trace, 4 * 512 * 2},
        {x->activation.indexer_kv_trace, 4 * 128 * 2},
    }};
    for (std::size_t index = 0; index < traces.size(); ++index) {
      if (!traces[index].first) continue;
      ok = cuMemcpyDtoDAsync(
               reinterpret_cast<CUdeviceptr>(traces[index].first),
               reinterpret_cast<CUdeviceptr>(request->mutable_state[index + 1]),
               traces[index].second, compressor_stream) == CUDA_SUCCESS;
      if (!ok) break;
    }
  }
  if (ok && ratio128) {
    const std::array<std::pair<void*, std::size_t>, 3> traces{{
        {x->activation.compressor_kv_state_trace, 128 * 512 * 4},
        {x->activation.compressor_score_state_trace, 128 * 512 * 4},
        {x->activation.compressed_kv_trace, 512 * 2},
    }};
    for (std::size_t index = 0; index < traces.size(); ++index) {
      if (!traces[index].first) continue;
      ok = cuMemcpyDtoDAsync(
               reinterpret_cast<CUdeviceptr>(traces[index].first),
               reinterpret_cast<CUdeviceptr>(request->mutable_state[index + 1]),
               traces[index].second, compressor_stream) == CUDA_SUCCESS;
      if (!ok) break;
    }
  }
  // Driver launch arguments must point at CUdeviceptr values, not host operand slots.
  CUdeviceptr wqa_weight = op(4), wqa_scale = op(5), q_gamma = op(6);
  std::array<void*, 6> wqa{&w.hidden_fp8, &wqa_weight, &w.q_a,
                           &w.hidden_scale, &wqa_scale, &rows};
  ok = ok && cuLaunchKernel(x->wq_a, 8, 1, 1, 128, 1, 1, 20608,
                            stream, wqa.data(), nullptr) == CUDA_SUCCESS;
  int q_elements = 1024;
  std::array<void*, 4> qnorm{&w.q_a, &q_gamma, &w.q_a, &q_elements};
  ok = ok && cuLaunchKernel(x->weighted_norm, 1, 1, 1, 256, 1, 1, 0,
                            stream, qnorm.data(), nullptr) == CUDA_SUCCESS;
  std::array<void*, 4> qq{&w.q_scale, &w.q_a, &w.q_fp8, &rows};
  ok = ok && cuLaunchKernel(x->quant_q, 1, 8, 1, 128, 1, 1, 8192,
                            stream, qq.data(), nullptr) == CUDA_SUCCESS;
  const auto world = static_cast<int>(x->activation.tensor_parallel_world);
  const auto rank = static_cast<int>(x->activation.tensor_parallel_rank);
  const bool local_attention = serving_wob(node);
  const int local_heads = heads / world;
  const auto q_offset = static_cast<std::size_t>(rank) * local_heads * head_dim;
  CUdeviceptr wqb_weight = op(7) + q_offset * 1024;
  CUdeviceptr wqb_scale = op(8) +
                          static_cast<std::size_t>(rank) * (256 / world) * 8;
  CUdeviceptr q_heads = w.q_heads + q_offset * 2;
  std::array<void*, 6> wqb{&w.q_fp8, &wqb_weight, &q_heads,
                           &w.q_scale, &wqb_scale, &rows};
  ok = ok &&
       (world == 1 || local_attention ||
        cuMemsetD8Async(w.q_heads, 0, heads * head_dim * 2, stream) ==
            CUDA_SUCCESS) &&
       cuLaunchKernel(x->wq_b, 256 / world, 1, 1, 128, 1, 1, 20608,
                      stream, wqb.data(), nullptr) == CUDA_SUCCESS &&
       (world == 1 || local_attention || x->activation.all_reduce_bf16(
                          x->activation.tensor_parallel_opaque,
                          reinterpret_cast<const void*>(w.q_heads),
                          reinterpret_cast<void*>(w.q_heads), heads * head_dim,
                          stream));
  CUdeviceptr attention_q = local_attention ? q_heads : w.q_heads;
  CUdeviceptr head_scale = w.q_head_scale + (local_attention ? rank * local_heads * 2 : 0);
  int q_heads_count = local_attention ? local_heads : heads;
  std::array<void*, 3> headnorm{&attention_q, &attention_q, &head_scale};
  ok = ok && cuLaunchKernel(x->head_norm, q_heads_count, 1, 1, 256, 1, 1, 0,
                            stream, headnorm.data(), nullptr) == CUDA_SUCCESS;
  int position = static_cast<int>(request->position);
  int kv_heads_count = 1, inverse = 0;
  std::array<void*, 4> qrope{&attention_q, &position, &q_heads_count, &inverse};
  CUdeviceptr rope_table = ratio4 ? op(28) : ratio128 ? op(24) : 0;
  std::array<void*, 5> qrope_table{
      &attention_q, &rope_table, &position, &q_heads_count, &inverse};
  ok = ok && (request->device_position
      ? mirage_deepseek_v4_graph_rope(
            reinterpret_cast<void*>(attention_q),
            compressed ? reinterpret_cast<const void*>(rope_table) : nullptr,
            request->device_position, q_heads_count, 0, 1,
            reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess
      : cuLaunchKernel(compressed ? x->table_rope : x->rope,
                       q_heads_count / 8, 1, 1, 256, 1, 1, 0, stream,
                       compressed ? qrope_table.data() : qrope.data(),
                       nullptr) == CUDA_SUCCESS);
  if (ok && x->activation.layer_sparse_q_trace)
    ok = cuMemcpyDtoDAsync(
             reinterpret_cast<CUdeviceptr>(x->activation.layer_sparse_q_trace) +
                 (local_attention ? q_offset * 2 : 0),
             attention_q, q_heads_count * head_dim * 2, stream) == CUDA_SUCCESS;
  CUdeviceptr wkv_weight = op(9), wkv_scale = op(10);
  std::array<void*, 6> wkv{&w.hidden_fp8, &wkv_weight, &w.kv,
                           &w.hidden_scale, &wkv_scale, &rows};
  ok = ok && cuLaunchKernel(x->wkv, 4, 1, 1, 128, 1, 1, 20608,
                            compressor_stream, wkv.data(), nullptr) == CUDA_SUCCESS;
  CUdeviceptr kv_gamma = op(11);
  int kv_elements = 512;
  std::array<void*, 4> kvnorm{&w.kv, &kv_gamma, &w.kv, &kv_elements};
  ok = ok && cuLaunchKernel(x->weighted_norm, 1, 1, 1, 256, 1, 1, 0,
                            compressor_stream, kvnorm.data(), nullptr) == CUDA_SUCCESS;
  std::array<void*, 4> kvrope{&w.kv, &position, &kv_heads_count, &inverse};
  std::array<void*, 5> kvrope_table{
      &w.kv, &rope_table, &position, &kv_heads_count, &inverse};
  ok = ok && (request->device_position
      ? mirage_deepseek_v4_graph_rope(
            reinterpret_cast<void*>(w.kv),
            compressed ? reinterpret_cast<const void*>(rope_table) : nullptr,
            request->device_position, 1, 0, 1,
            reinterpret_cast<cudaStream_t>(compressor_stream)) == cudaSuccess
      : cuLaunchKernel(compressed ? x->table_rope : x->rope,
                       1, 1, 1, 256, 1, 1, 0, compressor_stream,
                       compressed ? kvrope_table.data() : kvrope.data(),
                       nullptr) == CUDA_SUCCESS);
  std::array<void*, 4> qkv{&w.kv_scale, &w.kv, &w.kv_nope, &rows};
  CUdeviceptr kv_row = kv_state + (request->position % 128) * head_dim * 2;
  ok = ok && cuLaunchKernel(x->quant_kv, 1, 7, 1, 128, 1, 1, 4096,
                            compressor_stream, qkv.data(), nullptr) == CUDA_SUCCESS &&
       (request->device_position
            ? mirage_deepseek_v4_graph_commit_kv(
                  reinterpret_cast<void*>(kv_state),
                  reinterpret_cast<const void*>(w.kv),
                  reinterpret_cast<const void*>(w.kv_nope),
                  request->device_position,
                  reinterpret_cast<cudaStream_t>(compressor_stream)) == cudaSuccess
            : cuMemcpyDtoDAsync(kv_row, w.kv, head_dim * 2, compressor_stream) ==
                      CUDA_SUCCESS &&
                  cuMemcpyDtoDAsync(kv_row, w.kv_nope, 448 * 2, compressor_stream) ==
                      CUDA_SUCCESS);
  if (overlap_compressor) {
    // Join even a partially failed branch before returning its scratch/state.
    const bool joined = cuEventRecord(x->compressor_done, compressor_stream) == CUDA_SUCCESS &&
                        cuStreamWaitEvent(stream, x->compressor_done, 0) == CUDA_SUCCESS;
    const bool restored = cublasSetStream(x->blas, reinterpret_cast<cudaStream_t>(stream)) ==
                              CUBLAS_STATUS_SUCCESS &&
                          cublasSetWorkspace(x->blas, request->workspace, blas_bytes) ==
                              CUBLAS_STATUS_SUCCESS;
    ok = ok && joined && restored;
  }
  int keys = 1, topk = 1;
  CUdeviceptr attention_kv = kv_state;
  CUdeviceptr attention_indices = w.indices;
  if (request->device_position) {
    if (ratio4) {
      ok = ok && score_ratio4_indices(
                     *x, w, request->resident_operands,
                     request->mutable_state, w.attention_input, position,
                     request->device_position, stream);
      const auto compressed_state = reinterpret_cast<CUdeviceptr>(
          request->mutable_state[5]);
      ok = ok && cuMemcpyDtoDAsync(w.ratio_combined_kv, kv_state,
                                   128 * head_dim * 2, stream) == CUDA_SUCCESS &&
           cuMemcpyDtoDAsync(w.ratio_combined_kv + 128 * head_dim * 2,
                             compressed_state, 4 * head_dim * 2,
                             stream) == CUDA_SUCCESS;
      attention_kv = w.ratio_combined_kv;
      attention_indices = w.ratio_indices;
      keys = 1152;
      topk = 132;
    } else if (ratio128) {
      ok = ok && mirage_deepseek_v4_graph_indices(
                     reinterpret_cast<void*>(w.ratio_indices),
                     request->device_position, 128, 1,
                     reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess;
      const auto compressed_state = reinterpret_cast<CUdeviceptr>(
          request->mutable_state[3]);
      ok = ok && cuMemcpyDtoDAsync(w.ratio_combined_kv, kv_state,
                                   128 * head_dim * 2, stream) == CUDA_SUCCESS &&
           cuMemcpyDtoDAsync(w.ratio_combined_kv + 128 * head_dim * 2,
                             compressed_state, head_dim * 2,
                             stream) == CUDA_SUCCESS;
      attention_kv = w.ratio_combined_kv;
      attention_indices = w.ratio_indices;
      keys = 160;
      topk = 129;
    } else {
      ok = ok && mirage_deepseek_v4_graph_indices(
                     reinterpret_cast<void*>(w.indices),
                     request->device_position, 1, 0,
                     reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess;
      keys = topk = 128;
    }
  } else if (position == 0) {
    ok = ok && cuMemsetD32Async(w.indices, 0, 1, stream) == CUDA_SUCCESS;
  } else {
    if (ratio4) {
      int compressed_count = (position + 1) / 4;
      ok = ok && score_ratio4_indices(
                     *x, w, request->resident_operands,
                     request->mutable_state, w.attention_input,
                     position, nullptr, stream);
      const auto compressed = reinterpret_cast<CUdeviceptr>(
          request->mutable_state[5]);
      ok = ok && cuMemsetD8Async(w.ratio_combined_kv, 0,
                                 1152 * head_dim * 2, stream) == CUDA_SUCCESS &&
           cuMemcpyDtoDAsync(w.ratio_combined_kv, kv_state,
                             128 * head_dim * 2, stream) == CUDA_SUCCESS &&
           cuMemcpyDtoDAsync(w.ratio_combined_kv + 128 * head_dim * 2,
                             compressed,
                             static_cast<std::size_t>(compressed_count) *
                                 head_dim * 2,
                             stream) == CUDA_SUCCESS;
      attention_kv = w.ratio_combined_kv;
      keys = 1152;
      topk = 128 + compressed_count;
      attention_indices = w.ratio_indices;
    } else if (ratio128) {
      int compressed_count = (position + 1) / 128;
      std::array<void*, 3> index_args{
          &w.ratio_indices, &position, &compressed_count};
      ok = ok && cuLaunchKernel(x->ratio4_indices, 1, 1, 1, 128, 1, 1, 0,
                                stream, index_args.data(), nullptr) == CUDA_SUCCESS;
      const auto compressed_state = reinterpret_cast<CUdeviceptr>(
          request->mutable_state[3]);
      ok = ok && cuMemsetD8Async(w.ratio_combined_kv, 0,
                                 160 * head_dim * 2, stream) == CUDA_SUCCESS &&
           cuMemcpyDtoDAsync(w.ratio_combined_kv, kv_state,
                             128 * head_dim * 2, stream) == CUDA_SUCCESS &&
           cuMemcpyDtoDAsync(w.ratio_combined_kv + 128 * head_dim * 2,
                             compressed_state, head_dim * 2,
                             stream) == CUDA_SUCCESS;
      attention_kv = w.ratio_combined_kv;
      keys = 160;
      topk = 128 + compressed_count;
      attention_indices = w.ratio_indices;
    } else {
      std::array<void*, 2> index_args{&w.indices, &position};
      ok = ok && cuLaunchKernel(x->window_indices, 1, 1, 1, 128, 1, 1, 0,
                                stream, index_args.data(), nullptr) == CUDA_SUCCESS;
      keys = topk = 128;
    }
  }
  CUdeviceptr sink = op(12) + (local_attention ? rank * local_heads * sizeof(float) : 0);
  int batch = 1, positions = 1;
  if (ok && x->activation.layer_sparse_kv_trace)
    ok = cuMemcpyDtoDAsync(
             reinterpret_cast<CUdeviceptr>(x->activation.layer_sparse_kv_trace),
             attention_kv, static_cast<std::size_t>(keys) * head_dim * 2,
             stream) == CUDA_SUCCESS;
  if (ok && x->activation.layer_sparse_indices_trace)
    ok = cuMemcpyDtoDAsync(
             reinterpret_cast<CUdeviceptr>(
                 x->activation.layer_sparse_indices_trace),
             attention_indices,
             static_cast<std::size_t>(topk) * sizeof(std::int32_t),
             stream) == CUDA_SUCCESS;
  CUdeviceptr sparse_output = w.sparse + (local_attention ? q_offset * 2 : 0);
  std::array<void*, 9> sparse{&sink, &attention_kv, &sparse_output, &attention_q,
                              &attention_indices, &batch, &positions, &keys,
                              &topk};
  ok = ok && cuLaunchKernel(local_attention ? x->sparse_tp2 : x->sparse,
                            1, 1, 1, local_attention ? 128 : 256, 1, 1,
                            local_attention ? 51696 : 87024,
                            stream, sparse.data(), nullptr) == CUDA_SUCCESS;
  if (ok && x->activation.layer_sparse_output_trace)
    ok = cuMemcpyDtoDAsync(
             reinterpret_cast<CUdeviceptr>(
                 x->activation.layer_sparse_output_trace) + (local_attention ? q_offset * 2 : 0),
             sparse_output, q_heads_count * head_dim * 2, stream) == CUDA_SUCCESS;
  if (serving_woa(node)) {
    const std::size_t extra = ratio4 ? 32 : ratio128 ? 25 : 20;
    ok = ok && launch_woa(*x, w, op(13), op(extra), op(extra + 1), rank,
                          position, request->device_position, stream);
  } else {
    inverse = 1;
    std::array<void*, 4> inverse_rope{&w.sparse, &position, &q_heads_count, &inverse};
    std::array<void*, 5> inverse_rope_table{
        &w.sparse, &rope_table, &position, &q_heads_count, &inverse};
    ok = ok && (request->device_position
        ? mirage_deepseek_v4_graph_rope(
              reinterpret_cast<void*>(w.sparse),
              compressed ? reinterpret_cast<const void*>(rope_table) : nullptr,
              request->device_position, q_heads_count, 1, 1,
              reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess
        : cuLaunchKernel(compressed ? x->table_rope : x->rope,
                         8, 1, 1, 256, 1, 1, 0, stream,
                         compressed ? inverse_rope_table.data()
                                    : inverse_rope.data(),
                         nullptr) == CUDA_SUCCESS);
    constexpr float alpha = 1.0F, beta = 0.0F;
    const int local_groups = 8 / world;
    const auto group_offset = static_cast<std::size_t>(rank) * local_groups;
    const auto woa_weight = op(13) + group_offset * 1024 * 4096 * 2;
    const auto woa_input = w.sparse + group_offset * 4096 * 2;
    const auto woa_output = w.wo_input + group_offset * 1024 * 2;
    ok = ok && (world == 1 ||
                cuMemsetD8Async(w.wo_input, 0, 8 * 1024 * 2, stream) == CUDA_SUCCESS);
    ok = ok && cublasGemmStridedBatchedEx(
        x->blas, CUBLAS_OP_T, CUBLAS_OP_N, 1024, 1, 4096,
        &alpha, reinterpret_cast<const void*>(woa_weight), CUDA_R_16BF,
        4096, 1024LL * 4096,
        reinterpret_cast<const void*>(woa_input), CUDA_R_16BF,
        4096, 4096, &beta, reinterpret_cast<void*>(woa_output),
        CUDA_R_16BF, 1024, 1024, local_groups, CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
  }
  if (serving_wob(node)) {
    ok = ok && launch_wob(*x, w, op(14), op(15), rank, stream);
  } else {
    ok = ok && (world == 1 || x->activation.all_reduce_bf16(
                          x->activation.tensor_parallel_opaque,
                          reinterpret_cast<const void*>(w.wo_input),
                          reinterpret_cast<void*>(w.wo_input), 8 * 1024,
                          stream));
    std::array<void*, 4> qwo{&w.wo_scale, &w.wo_input, &w.wo_fp8, &rows};
    ok = ok && cuLaunchKernel(x->quant_wo, 1, 64, 1, 128, 1, 1, 8192,
                              stream, qwo.data(), nullptr) == CUDA_SUCCESS;
    const int local_hidden = hidden / world;
    const auto wob_offset = static_cast<std::size_t>(rank) * local_hidden;
    CUdeviceptr wob_weight = op(14) + wob_offset * 8192;
    CUdeviceptr wob_scale = op(15) +
                          static_cast<std::size_t>(rank) * (32 / world) * 64;
    CUdeviceptr attention_output = w.attention_output + wob_offset * 2;
    std::array<void*, 6> wob{&w.wo_fp8, &wob_weight, &attention_output,
                             &w.wo_scale, &wob_scale, &rows};
    ok = ok &&
         (world == 1 ||
          cuMemsetD8Async(w.attention_output, 0, hidden * 2, stream) ==
              CUDA_SUCCESS) &&
         cuLaunchKernel(x->wo_b, 32 / world, 1, 1, 128, 1, 1, 20608,
                        stream, wob.data(), nullptr) == CUDA_SUCCESS;
  }
  ok = ok && (world == 1 || x->activation.all_reduce_bf16(
                          x->activation.tensor_parallel_opaque,
                          reinterpret_cast<const void*>(w.attention_output),
                          reinterpret_cast<void*>(w.attention_output), hidden,
                          stream));
  if (ok && x->activation.layer_attention_output_trace)
    ok = cuMemcpyDtoDAsync(
             reinterpret_cast<CUdeviceptr>(
                 x->activation.layer_attention_output_trace),
             w.attention_output, hidden * 2, stream) == CUDA_SUCCESS;
  std::array<void*, 5> attn_post{&w.attention_output, &input, &post, &comb,
                                 &residual};
  ok = ok && cuLaunchKernel(x->hc_post, 64, 1, 1, 256, 1, 1, 0,
                            stream, attn_post.data(), nullptr) == CUDA_SUCCESS &&
       hc_coeff(*x, w, residual, op(16), op(17), op(18), post, comb, stream) &&
       hc_pre_norm(*x, w, residual, op(19), ffn_input, stream);
  if (ok && x->activation.layer0_ffn_input_trace)
    ok = cuMemcpyDtoDAsync(
             reinterpret_cast<CUdeviceptr>(x->activation.layer0_ffn_input_trace),
             ffn_input, hidden * 2, stream) == CUDA_SUCCESS;
  if (ok && x->activation.layer0_ffn_residual_trace)
    ok = cuMemcpyDtoDAsync(
             reinterpret_cast<CUdeviceptr>(x->activation.layer0_ffn_residual_trace),
             residual, 4 * hidden * 2, stream) == CUDA_SUCCESS;
  if (ok && x->activation.layer0_ffn_post_trace)
    ok = cuMemcpyDtoDAsync(
             reinterpret_cast<CUdeviceptr>(x->activation.layer0_ffn_post_trace),
             post, 4 * sizeof(float), stream) == CUDA_SUCCESS;
  if (ok && x->activation.layer0_ffn_comb_trace)
    ok = cuMemcpyDtoDAsync(
             reinterpret_cast<CUdeviceptr>(x->activation.layer0_ffn_comb_trace),
             comb, 16 * sizeof(float), stream) == CUDA_SUCCESS;
  const bool released = cublasSetWorkspace(x->blas, nullptr, 0) ==
                            CUBLAS_STATUS_SUCCESS &&
                        cublasSetStream(x->blas, nullptr) == CUBLAS_STATUS_SUCCESS;
  return ok && released ? static_cast<std::int32_t>(KernelStatusV1::success)
                        : failed;
}
}  // namespace

const ResidentKernelPluginV1& layer_shell_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1, "deepseek-v4-layer-shell", ids, std::size(ids),
      validate, create, destroy, launch, true};
  return plugin;
}
}  // namespace mirage::backends::deepseek_v4_ffn
