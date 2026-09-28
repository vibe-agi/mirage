#include "mirage/backends/glm_moe_dsa_resident/norm_plugin.hpp"

#include "cuda_dispatch.hpp"

#include <cstdint>
#include <cstring>
#include <limits>
#include <new>

namespace mirage::backends::glm_moe_dsa_resident {
namespace {

constexpr std::size_t kBytes = 6144 * 2;
constexpr std::int64_t kMaximumBatch = 5;
constexpr const char* kKernelIds[]{
    "glm_moe_dsa.initialize_residual_rmsnorm.v1",
    "glm_moe_dsa.input_residual_rmsnorm.v1",
    "glm_moe_dsa.post_attention_residual_rmsnorm.v1",
    "glm_moe_dsa.final_rmsnorm.v1"};

bool reject(const char** reason, const char* message) noexcept {
  if (reason != nullptr) *reason = message;
  return false;
}

bool named(const char* value) noexcept { return value != nullptr && value[0] != '\0'; }
bool same(const char* value, const char* expected) noexcept {
  return value != nullptr && std::strcmp(value, expected) == 0;
}

norm_detail::Operation operation(const ResidentNodeDescriptorV1& node) noexcept {
  for (std::size_t index = 0; index < 4; ++index) {
    if (same(node.kernel_id, kKernelIds[index])) {
      return static_cast<norm_detail::Operation>(index);
    }
  }
  return norm_detail::Operation::unsupported;
}

bool tensor(const RuntimeTensorDescriptorV1& value) noexcept {
  return named(value.buffer_id) && value.shape[0] > 0 && value.shape[0] <= kMaximumBatch &&
         value.bytes == static_cast<std::size_t>(value.shape[0]) * kBytes &&
         value.dtype == ScalarType::bf16 && value.rank == 2 &&
         value.shape[1] == 6144 &&
         value.shape[2] == 0 && value.shape[3] == 0 &&
         value.element_strides[0] == 6144 && value.element_strides[1] == 1 &&
         value.element_strides[2] == 0 && value.element_strides[3] == 0;
}

bool weight(const ResidentOperandDescriptorV1& value) noexcept {
  return named(value.view_id) && value.bytes == kBytes &&
         value.dtype == ScalarType::bf16 && value.rank == 1 &&
         value.shape[0] == 6144 && value.element_strides[0] == 1 &&
         value.shape[1] == 0 && value.shape[2] == 0 && value.shape[3] == 0 &&
         value.element_strides[1] == 0 && value.element_strides[2] == 0 &&
         value.element_strides[3] == 0 && value.offset % 16 == 0 &&
         value.offset <= std::numeric_limits<std::size_t>::max() - kBytes;
}

bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (node == nullptr || !named(node->operation_id) ||
      !same(node->target_sm, "sm_121") || node->workspace_bytes != 0 ||
      node->workspace_alignment != 256 ||
      operation(*node) == norm_detail::Operation::unsupported) {
    return reject(reason, "RMSNorm kernel/target/workspace descriptor differs");
  }
  const bool final = operation(*node) == norm_detail::Operation::final;
  if (node->inputs == nullptr || node->input_count != (final ? 2U : 1U) ||
      node->outputs == nullptr || node->output_count != 1 ||
      node->resident_operands == nullptr || node->resident_operand_count != 1 ||
      !tensor(node->inputs[0]) || !tensor(node->outputs[0]) ||
      node->inputs[0].shape[0] != node->outputs[0].shape[0] ||
      !weight(node->resident_operands[0]) ||
      (final && (!tensor(node->inputs[1]) ||
                 node->inputs[1].shape[0] != node->inputs[0].shape[0] ||
                 node->mutable_state_count != 0)) ||
      (!final && (node->mutable_state == nullptr || node->mutable_state_count != 1 ||
                  !tensor(node->mutable_state[0]) ||
                  node->mutable_state[0].shape[0] != node->inputs[0].shape[0]))) {
    return reject(reason, "RMSNorm requires matching BF16 M=1..5/H=6144 Plan bindings");
  }
  return true;
}

void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes,
             const std::size_t count,
             const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  const auto* input = static_cast<const NormActivationInput*>(opaque);
  if (input == nullptr || input->expected_context == nullptr ||
      input->context_owner.use_count() == 0 || nodes == nullptr || count == 0) {
    reject(reason, "RMSNorm activation requires an owned context and selected nodes");
    return nullptr;
  }
  for (std::size_t index = 0; index < count; ++index) {
    if (!validate(nodes[index], reason)) return nullptr;
  }
  if (norm_detail::current_context() != input->expected_context) {
    reject(reason, "RMSNorm activation CUDA context differs");
    return nullptr;
  }
  if (norm_detail::prepare() != KernelStatusV1::success) {
    reject(reason, "RMSNorm native kernel preparation failed");
    return nullptr;
  }
  try {
    return new NormActivationInput(*input);
  } catch (const std::bad_alloc&) {
    reject(reason, "RMSNorm activation allocation failed");
    return nullptr;
  }
}

void destroy(void* instance) noexcept { delete static_cast<NormActivationInput*>(instance); }

std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  const auto* instance = static_cast<const NormActivationInput*>(opaque);
  if (instance == nullptr || request == nullptr || request->descriptor == nullptr) {
    return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  }
  if (!validate(request->descriptor, nullptr)) {
    return static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  }
  const auto kind = operation(*request->descriptor);
  const auto capacity = static_cast<std::size_t>(request->descriptor->inputs[0].shape[0]);
  if (request->tokens == 0 || request->tokens > capacity || request->stream == nullptr ||
      request->inputs == nullptr || request->outputs == nullptr ||
      request->resident_operands == nullptr ||
      (kind != norm_detail::Operation::final && request->mutable_state == nullptr)) {
    return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  }
  // The fixed vec8 kernels require disjoint, 16-byte-aligned full ranges.
  const void* pointers[]{request->inputs[0], request->outputs[0],
      kind == norm_detail::Operation::final ? request->inputs[1] : request->mutable_state[0],
      request->resident_operands[0]};
  const std::size_t bytes[]{request->descriptor->inputs[0].bytes,
      request->descriptor->outputs[0].bytes,
      kind == norm_detail::Operation::final ? request->descriptor->inputs[1].bytes
                                            : request->descriptor->mutable_state[0].bytes,
      kBytes};
  for (std::size_t index = 0; index < 4; ++index) {
    const auto* pointer = pointers[index];
    const auto begin = reinterpret_cast<std::uintptr_t>(pointer);
    if (pointer == nullptr || begin % 16 != 0 ||
        begin > std::numeric_limits<std::uintptr_t>::max() - bytes[index]) {
      return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
    }
  }
  for (std::size_t left = 0; left < 4; ++left) {
    for (std::size_t right = left + 1; right < 4; ++right) {
      const auto first = reinterpret_cast<std::uintptr_t>(pointers[left]);
      const auto second = reinterpret_cast<std::uintptr_t>(pointers[right]);
      if (first < second + bytes[right] && second < first + bytes[left]) {
        return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
      }
    }
  }
  if (norm_detail::current_context() != instance->expected_context) {
    return static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  }
  return static_cast<std::int32_t>(norm_detail::launch(kind, *request));
}

}  // namespace

const ResidentKernelPluginV1& norm_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1, "mirage.glm_moe_dsa.resident_norm.aot.v1",
      kKernelIds, 4, &validate, &create, &destroy, &launch};
  return plugin;
}

}  // namespace mirage::backends::glm_moe_dsa_resident
