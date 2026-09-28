#include "mirage/backends/glm_moe_dsa_resident/token_io_plugin.hpp"

#include "cuda_dispatch.hpp"

#include <cstring>
#include <limits>
#include <new>

namespace mirage::backends::glm_moe_dsa_resident {
namespace {
constexpr const char* ids[]{"glm_moe_dsa.embedding.v1", "glm_moe_dsa.greedy_argmax.v1"};
constexpr std::int64_t kMaximumBatch = 5;

bool reject(const char** reason, const char* message) noexcept {
  if (reason != nullptr) *reason = message;
  return false;
}
bool named(const char* value) noexcept { return value != nullptr && value[0] != '\0'; }
bool same(const char* value, const char* expected) noexcept {
  return value != nullptr && std::strcmp(value, expected) == 0;
}
token_io_detail::Operation operation(const ResidentNodeDescriptorV1& node) noexcept {
  if (same(node.kernel_id, ids[0])) return token_io_detail::Operation::embedding;
  if (same(node.kernel_id, ids[1])) return token_io_detail::Operation::greedy_argmax;
  return token_io_detail::Operation::unsupported;
}
bool trailing_zero(const std::int64_t* shape, const std::int64_t* strides,
                   std::size_t rank) noexcept {
  for (std::size_t index = rank; index < 4; ++index) {
    if (shape[index] != 0 || strides[index] != 0) return false;
  }
  return true;
}
bool bf16_bytes(std::int64_t rows, std::int64_t columns, std::size_t& bytes) noexcept {
  constexpr auto max_elements = std::numeric_limits<std::size_t>::max() / 2;
  if (rows <= 0 || columns <= 0 || static_cast<std::uint64_t>(rows) > max_elements ||
      static_cast<std::uint64_t>(columns) > max_elements / static_cast<std::uint64_t>(rows)) {
    return false;
  }
  bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(columns) * 2;
  return true;
}
bool token(const RuntimeTensorDescriptorV1& value) noexcept {
  return named(value.buffer_id) && value.shape[0] > 0 && value.shape[0] <= kMaximumBatch &&
         value.bytes == static_cast<std::size_t>(value.shape[0]) * 8 &&
         value.dtype == ScalarType::int64 && value.rank == 1 &&
         value.element_strides[0] == 1 &&
         trailing_zero(value.shape, value.element_strides, 1);
}
bool row(const RuntimeTensorDescriptorV1& value) noexcept {
  std::size_t bytes = 0;
  return named(value.buffer_id) && value.dtype == ScalarType::bf16 && value.rank == 2 &&
         value.shape[0] > 0 && value.shape[0] <= kMaximumBatch &&
         bf16_bytes(value.shape[0], value.shape[1], bytes) && value.bytes == bytes &&
         value.element_strides[0] == value.shape[1] && value.element_strides[1] == 1 &&
         trailing_zero(value.shape, value.element_strides, 2);
}
bool weight(const ResidentOperandDescriptorV1& value) noexcept {
  std::size_t bytes = 0;
  return named(value.view_id) && value.dtype == ScalarType::bf16 && value.rank == 2 &&
         bf16_bytes(value.shape[0], value.shape[1], bytes) && value.bytes == bytes &&
         value.element_strides[0] == value.shape[1] && value.element_strides[1] == 1 &&
         trailing_zero(value.shape, value.element_strides, 2) && value.offset % 2 == 0 &&
         value.offset <= std::numeric_limits<std::size_t>::max() - bytes;
}

bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (node == nullptr || !named(node->operation_id) || !same(node->target_sm, "sm_121") ||
      node->workspace_bytes != 0 || node->workspace_alignment != 256 ||
      operation(*node) == token_io_detail::Operation::unsupported) {
    return reject(reason, "token I/O kernel/target/workspace descriptor differs");
  }
  if (node->inputs == nullptr || node->input_count != 1 || node->outputs == nullptr ||
      node->output_count != 1 || node->mutable_state_count != 0) {
    return reject(reason, "token I/O requires one input/output and no mutable state");
  }
  if (operation(*node) == token_io_detail::Operation::embedding) {
    if (node->resident_operands == nullptr || node->resident_operand_count != 1 ||
        !token(node->inputs[0]) || !row(node->outputs[0]) ||
        node->inputs[0].shape[0] != node->outputs[0].shape[0] ||
        !weight(node->resident_operands[0]) ||
        node->outputs[0].shape[1] != node->resident_operands[0].shape[1]) {
      return reject(reason, "embedding requires matching I64[M], BF16[V,H], and BF16[M,H]");
    }
  } else if (node->resident_operand_count != 0 || !row(node->inputs[0]) ||
             !token(node->outputs[0]) || node->inputs[0].shape[0] != 1 ||
             node->outputs[0].shape[0] != 1) {
    return reject(reason, "greedy argmax requires BF16[1,V], I64[1], and no Resident operands");
  }
  return true;
}

void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes,
             std::size_t count, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  const auto* input = static_cast<const TokenIoActivationInput*>(opaque);
  if (input == nullptr || input->expected_context == nullptr || input->context_owner.use_count() == 0 ||
      nodes == nullptr || count == 0) {
    reject(reason, "token I/O activation requires an owned context and selected nodes");
    return nullptr;
  }
  for (std::size_t index = 0; index < count; ++index) {
    if (!validate(nodes[index], reason)) return nullptr;
  }
  if (token_io_detail::current_context() != input->expected_context) {
    reject(reason, "token I/O activation CUDA context differs");
    return nullptr;
  }
  if (token_io_detail::prepare() != KernelStatusV1::success) {
    reject(reason, "token I/O native kernel preparation failed");
    return nullptr;
  }
  try {
    return new TokenIoActivationInput(*input);
  } catch (const std::bad_alloc&) {
    reject(reason, "token I/O activation allocation failed");
    return nullptr;
  }
}
void destroy(void* instance) noexcept { delete static_cast<TokenIoActivationInput*>(instance); }

bool range(const void* pointer, std::size_t bytes, std::size_t alignment) noexcept {
  const auto begin = reinterpret_cast<std::uintptr_t>(pointer);
  return pointer != nullptr && begin % alignment == 0 &&
         begin <= std::numeric_limits<std::uintptr_t>::max() - bytes;
}
// Only called after both complete ranges have passed overflow validation.
bool overlap(const void* first, std::size_t first_bytes,
             const void* second, std::size_t second_bytes) noexcept {
  const auto left = reinterpret_cast<std::uintptr_t>(first);
  const auto right = reinterpret_cast<std::uintptr_t>(second);
  return left < right + second_bytes && right < left + first_bytes;
}

std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  const auto* instance = static_cast<const TokenIoActivationInput*>(opaque);
  if (instance == nullptr || request == nullptr || request->descriptor == nullptr) {
    return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  }
  const auto& node = *request->descriptor;
  if (!validate(&node, nullptr)) {
    return static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  }
  const auto kind = operation(node);
  const bool embedding = kind == token_io_detail::Operation::embedding;
  const auto capacity = static_cast<std::size_t>(node.inputs[0].shape[0]);
  if (request->tokens == 0 || request->tokens > capacity ||
      (!embedding && request->tokens != 1) || request->stream == nullptr ||
      request->inputs == nullptr || request->outputs == nullptr ||
      (embedding && request->resident_operands == nullptr)) {
    return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  }
  const auto* input = request->inputs[0];
  const auto* output = request->outputs[0];
  if (!range(input, node.inputs[0].bytes, embedding ? 8 : 2) ||
      !range(output, node.outputs[0].bytes, embedding ? 2 : 8) ||
      overlap(input, node.inputs[0].bytes, output, node.outputs[0].bytes)) {
    return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  }
  if (embedding) {
    const auto* weight_pointer = request->resident_operands[0];
    const auto bytes = node.resident_operands[0].bytes;
    if (!range(weight_pointer, bytes, 2) ||
        overlap(weight_pointer, bytes, output, node.outputs[0].bytes)) {
      return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
    }
  }
  // Input/weight are read-only and may share storage. Workspace and mutable
  // pointer arrays are unused, even when Runtime supplies its shared arrays.
  if (token_io_detail::current_context() != instance->expected_context) {
    return static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  }
  return static_cast<std::int32_t>(token_io_detail::launch(kind, *request));
}
}  // namespace

const ResidentKernelPluginV1& token_io_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1, "mirage.glm_moe_dsa.token_io.aot.v1", ids, 2,
      &validate, &create, &destroy, &launch};
  return plugin;
}

}  // namespace mirage::backends::glm_moe_dsa_resident
