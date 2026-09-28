#include "mirage/backends/deepgemm_aot/routed/routed_contract.hpp"

#include <cstdint>
#include <cstring>
#include <limits>

namespace mirage::backends::deepgemm_aot::routed {
namespace {

using plugins::glm_moe_dsa::decode_workspace_bytes;
using plugins::glm_moe_dsa::expert_block_alignment;
using plugins::glm_moe_dsa::expert_block_bytes;
using plugins::glm_moe_dsa::hidden_size;
using plugins::glm_moe_dsa::routed_expert_count;
using plugins::glm_moe_dsa::routed_expert_kernel_id;
using plugins::glm_moe_dsa::routed_expert_target_sm;
using plugins::glm_moe_dsa::routed_top_k;

void clear_reason(const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
}

bool reject(const char** reason, const char* value) noexcept {
  if (reason != nullptr) *reason = value;
  return false;
}

bool same(const char* value, const char* expected) noexcept {
  return value != nullptr && std::strcmp(value, expected) == 0;
}

bool aligned(const void* pointer, const std::size_t alignment) noexcept {
  return pointer != nullptr && alignment != 0 &&
         reinterpret_cast<std::uintptr_t>(pointer) % alignment == 0;
}

// Checked half-open ranges, as in the Resident/Driver operand validators.
// An unrepresentable end is invalid even when the start addresses differ.
bool overlap(const void* lhs, const std::size_t lhs_bytes, const void* rhs,
             const std::size_t rhs_bytes) noexcept {
  const auto lhs_begin = reinterpret_cast<std::uintptr_t>(lhs);
  const auto rhs_begin = reinterpret_cast<std::uintptr_t>(rhs);
  if (lhs_bytes > std::numeric_limits<std::uintptr_t>::max() - lhs_begin ||
      rhs_bytes > std::numeric_limits<std::uintptr_t>::max() - rhs_begin) {
    return true;
  }
  return lhs_begin < rhs_begin + rhs_bytes &&
         rhs_begin < lhs_begin + lhs_bytes;
}

bool fixed_tensor(const RuntimeTensorDescriptorV1& tensor,
                  const ScalarType dtype, const std::int64_t columns,
                  const std::size_t element_bytes) noexcept {
  if (tensor.buffer_id == nullptr || tensor.dtype != dtype || tensor.rank != 2 ||
      tensor.shape[0] != 1 || tensor.shape[1] != columns ||
      tensor.element_strides[0] != columns || tensor.element_strides[1] != 1) {
    return false;
  }
  return columns > 0 &&
         static_cast<std::uint64_t>(columns) <=
             std::numeric_limits<std::size_t>::max() / element_bytes &&
         tensor.bytes == static_cast<std::size_t>(columns) * element_bytes;
}

bool fixed_node(const ResidentNodeDescriptorV1& node) noexcept {
  return same(node.kernel_id, routed_expert_kernel_id) &&
         same(node.target_sm, routed_expert_target_sm) &&
         node.workspace_bytes == decode_workspace_bytes &&
         node.workspace_alignment == 256 && node.inputs != nullptr &&
         node.input_count == 3 && node.outputs != nullptr &&
         node.output_count == 1 && node.mutable_state_count == 0 &&
         node.resident_operand_count == 0 &&
         fixed_tensor(node.inputs[0], ScalarType::bf16,
                      static_cast<std::int64_t>(hidden_size), 2) &&
         fixed_tensor(node.inputs[1], ScalarType::int32,
                      static_cast<std::int64_t>(routed_top_k), 4) &&
         fixed_tensor(node.inputs[2], ScalarType::fp32,
                      static_cast<std::int64_t>(routed_top_k), 4) &&
         fixed_tensor(node.outputs[0], ScalarType::bf16,
                      static_cast<std::int64_t>(hidden_size), 2);
}

bool valid_binding(const RoutedExpertBindingV1& binding,
                   const RoutedDomainDescriptorV1& domain,
                   const char** reason) noexcept {
  const auto first = static_cast<std::uint64_t>(domain.expert_id_start);
  const auto after = first + domain.expert_count;
  if (binding.layer_id != domain.layer_id || binding.expert_id < first ||
      binding.expert_id >= after || binding.device_block == nullptr ||
      binding.block_bytes != expert_block_bytes) {
    return reject(reason, "AOT routed Expert Block binding differs");
  }
  if (!aligned(binding.device_block, expert_block_alignment)) {
    return reject(reason, "AOT routed Expert Block alignment differs");
  }
  return true;
}

}  // namespace

bool validate_node_contract(const ResidentNodeDescriptorV1& descriptor,
                            const RoutedDomainDescriptorV1& domain,
                            const char** reason) noexcept {
  clear_reason(reason);
  if (!fixed_node(descriptor)) {
    return reject(reason, "fixed routed descriptor differs");
  }
  if (domain.expert_id_start != 0 ||
      domain.expert_count != routed_expert_count ||
      domain.top_k != routed_top_k) {
    return reject(reason, "fixed routed domain differs");
  }
  return true;
}

bool validate_launch_contract(const RoutedExpertLaunchV1& launch,
                              const char** reason) noexcept {
  clear_reason(reason);
  constexpr auto layout = RoutedM1WorkspaceLayout::frozen();
  static_assert(layout.valid());
  static_assert(layout.bytes <= decode_workspace_bytes);

  if (launch.descriptor == nullptr || launch.domain == nullptr) {
    return reject(reason, "missing fixed routed descriptor/domain");
  }
  const auto& domain = *launch.domain;
  if (!validate_node_contract(*launch.descriptor, domain, reason)) {
    return false;
  }
  if (launch.tokens != 1) {
    return reject(reason, "AOT routed backend supports exactly one token");
  }
  if (launch.routes == nullptr || launch.route_count != routed_top_k) {
    return reject(reason, "AOT routed backend requires eight route bindings");
  }
  if (launch.inputs == nullptr || launch.outputs == nullptr ||
      !aligned(launch.inputs[0], 2) || !aligned(launch.inputs[1], 4) ||
      !aligned(launch.inputs[2], 4) || !aligned(launch.outputs[0], 2)) {
    return reject(reason, "AOT routed input/output pointers differ");
  }
  if (launch.workspace_bytes < layout.bytes) {
    return reject(reason, "AOT routed workspace is too small");
  }
  if (!aligned(launch.workspace, layout.alignment)) {
    return reject(reason, "AOT routed workspace alignment differs");
  }
  if (launch.stream == nullptr) {
    return reject(reason, "AOT routed launch requires an explicit stream");
  }

  const auto overlaps_writable = [&](const void* pointer,
                                     const std::size_t bytes) noexcept {
    return overlap(pointer, bytes, launch.outputs[0],
                   launch.descriptor->outputs[0].bytes) ||
           overlap(pointer, bytes, launch.workspace, launch.workspace_bytes);
  };
  // Reserve the complete caller-declared workspace, not only the AOT prefix.
  if (overlap(launch.outputs[0], launch.descriptor->outputs[0].bytes,
              launch.workspace, launch.workspace_bytes)) {
    return reject(reason, "AOT routed writable ranges overlap or overflow");
  }
  for (std::size_t index = 0; index < launch.descriptor->input_count; ++index) {
    if (overlaps_writable(launch.inputs[index],
                         launch.descriptor->inputs[index].bytes)) {
      return reject(reason, "AOT routed input ranges overlap or overflow");
    }
  }
  for (std::size_t index = 0; index < launch.route_count; ++index) {
    const auto& binding = launch.routes[index];
    if (!valid_binding(binding, domain, reason)) return false;
    if (overlaps_writable(binding.device_block, binding.block_bytes)) {
      return reject(reason, "AOT routed Expert Block ranges overlap or overflow");
    }
  }
  return true;
}

bool validate_subset_launch_contract(const RoutedM1SubsetLaunch& launch,
                                     const char** reason) noexcept {
  clear_reason(reason);
  constexpr auto layout = RoutedM1WorkspaceLayout::frozen();
  static_assert(layout.valid());
  if (launch.descriptor == nullptr || launch.domain == nullptr) {
    return reject(reason, "missing fixed routed subset descriptor/domain");
  }
  if (!validate_node_contract(*launch.descriptor, *launch.domain, reason)) {
    return false;
  }
  if (launch.route_count > routed_top_k) {
    return reject(reason, "AOT routed subset exceeds Top-K");
  }
  if (launch.route_count == 0) return true;
  if (launch.bindings == nullptr || launch.route_ordinals == nullptr) {
    return reject(reason, "missing AOT routed subset bindings/ordinals");
  }
  if (!aligned(launch.hidden_bf16, 16) ||
      launch.hidden_bf16_bytes < launch.descriptor->inputs[0].bytes) {
    return reject(reason, "AOT routed subset hidden capacity/alignment differs");
  }
  if (!aligned(launch.workspace, layout.alignment) ||
      launch.workspace_bytes < layout.bytes) {
    return reject(reason, "AOT routed subset workspace capacity/alignment differs");
  }
  if (launch.stream == nullptr) {
    return reject(reason, "AOT routed subset requires an explicit stream");
  }
  // Validate full caller capacities, not just the bytes consumed by kernels.
  if (overlap(launch.hidden_bf16, launch.hidden_bf16_bytes,
              launch.workspace, launch.workspace_bytes)) {
    return reject(reason, "AOT routed subset hidden/workspace overlap or overflow");
  }
  for (std::size_t index = 0; index < launch.route_count; ++index) {
    const auto& binding = launch.bindings[index];
    if (launch.route_ordinals[index] >= routed_top_k) {
      return reject(reason, "AOT routed subset ordinal is outside Top-K");
    }
    if (!valid_binding(binding, *launch.domain, reason)) return false;
    if (overlap(binding.device_block, binding.block_bytes,
                launch.workspace, launch.workspace_bytes)) {
      return reject(reason, "AOT routed subset Expert Block overlap or overflow");
    }
    for (std::size_t prior = 0; prior < index; ++prior) {
      if (launch.route_ordinals[prior] == launch.route_ordinals[index] ||
          launch.bindings[prior].expert_id == binding.expert_id) {
        return reject(reason, "AOT routed subset duplicates an ordinal or Expert");
      }
    }
  }
  return true;
}

}  // namespace mirage::backends::deepgemm_aot::routed
