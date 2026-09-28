#include "mirage/plugins/glm_moe_dsa/routed_expert.hpp"

#include <cstring>
#include <iterator>
#include <limits>

namespace mirage::plugins::glm_moe_dsa {
namespace {

constexpr std::size_t kW13WeightOffset = 0;
constexpr std::size_t kW13WeightBytes = 25'165'824;
constexpr std::size_t kW13ScaleOffset = 25'165'824;
constexpr std::size_t kW13ScaleBytes = 196'608;
constexpr std::size_t kW2WeightOffset = 25'362'432;
constexpr std::size_t kW2WeightBytes = 12'582'912;
constexpr std::size_t kW2ScaleOffset = 37'945'344;
constexpr std::size_t kW2ScaleBytes = 98'304;

struct ExpectedView {
  const char* role;
  std::size_t offset;
  std::size_t bytes;
  ScalarType dtype;
  std::int64_t rows;
  std::int64_t columns;
  std::int64_t row_stride;
  std::int64_t column_stride;
};

constexpr ExpectedView kExpectedViews[] = {
    {"w13_weight", kW13WeightOffset, kW13WeightBytes,
     ScalarType::fp8_e4m3, 4'096, 6'144, 6'144, 1},
    {"w13_weight_scale_inv", kW13ScaleOffset, kW13ScaleBytes,
     ScalarType::int32, 4'096, 12, 1, 4'096},
    {"w2_weight", kW2WeightOffset, kW2WeightBytes,
     ScalarType::fp8_e4m3, 6'144, 2'048, 2'048, 1},
    {"w2_weight_scale_inv", kW2ScaleOffset, kW2ScaleBytes,
     ScalarType::int32, 6'144, 4, 1, 6'144},
};

void clear_reason(const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
}

void reject(const char** reason, const char* value) noexcept {
  if (reason != nullptr) *reason = value;
}

bool same(const char* value, const char* expected) noexcept {
  return value != nullptr && std::strcmp(value, expected) == 0;
}

bool checked_route_count(const std::size_t tokens, const std::size_t top_k,
                         std::size_t& result) noexcept {
  if (tokens == 0 || top_k == 0 ||
      tokens > std::numeric_limits<std::size_t>::max() / top_k) {
    return false;
  }
  result = tokens * top_k;
  return true;
}

bool aligned_pointer(const void* pointer,
                     const std::size_t alignment) noexcept {
  return pointer != nullptr && alignment != 0 &&
         reinterpret_cast<std::uintptr_t>(pointer) % alignment == 0;
}

bool valid_runtime_tensor(const RuntimeTensorDescriptorV1& tensor,
                          const ScalarType dtype, const std::int64_t columns,
                          const std::size_t element_bytes) noexcept {
  if (tensor.buffer_id == nullptr || tensor.dtype != dtype || tensor.rank != 2 ||
      tensor.shape[0] <= 0 || tensor.shape[1] != columns ||
      tensor.element_strides[0] != columns ||
      tensor.element_strides[1] != 1) {
    return false;
  }
  const auto rows = static_cast<std::uint64_t>(tensor.shape[0]);
  const auto width = static_cast<std::uint64_t>(columns);
  if (width != 0 && rows > std::numeric_limits<std::uint64_t>::max() / width) {
    return false;
  }
  const auto elements = rows * width;
  return elements <= std::numeric_limits<std::size_t>::max() / element_bytes &&
         tensor.bytes == static_cast<std::size_t>(elements) * element_bytes;
}

}  // namespace

bool RoutedExpertBackendV1::validate_node(
    const ResidentNodeDescriptorV1&, const RoutedDomainDescriptorV1&,
    const char** reason) const noexcept {
  clear_reason(reason);
  return true;
}

bool RoutedExpertPluginV1::validate_package(
    const PackageKernelDescriptor* descriptor, const char** reason) noexcept {
  clear_reason(reason);
  if (descriptor == nullptr) {
    reject(reason, "missing Expert Package descriptor");
    return false;
  }
  if (!same(descriptor->kernel_id, routed_expert_kernel_id) ||
      !same(descriptor->target_sm, routed_expert_target_sm) ||
      !same(descriptor->quantization_id,
            routed_expert_quantization_id)) {
    reject(reason, "Expert Package identity differs");
    return false;
  }
  if (descriptor->slot_bytes != expert_block_bytes ||
      descriptor->block_alignment != expert_block_alignment ||
      descriptor->workspace_bytes_per_token !=
          package_workspace_bytes_per_token ||
      descriptor->workspace_max_tokens == 0 ||
      descriptor->workspace_max_tokens >
          std::numeric_limits<std::size_t>::max() /
              package_workspace_bytes_per_token ||
      descriptor->view_count != std::size(kExpectedViews) ||
      descriptor->views == nullptr) {
    reject(reason, "Expert Package size/alignment/workspace/views differ");
    return false;
  }
  for (std::size_t index = 0; index < std::size(kExpectedViews); ++index) {
    const auto& actual = descriptor->views[index];
    const auto& expected = kExpectedViews[index];
    if (!same(actual.role, expected.role) || actual.offset != expected.offset ||
        actual.bytes != expected.bytes || actual.dtype != expected.dtype ||
        actual.rank != 2 || actual.shape[0] != expected.rows ||
        actual.shape[1] != expected.columns ||
        actual.element_strides[0] != expected.row_stride ||
        actual.element_strides[1] != expected.column_stride) {
      reject(reason, "Expert Package operand view differs");
      return false;
    }
    if (actual.offset > descriptor->slot_bytes ||
        actual.bytes > descriptor->slot_bytes - actual.offset) {
      reject(reason, "Expert Package operand exceeds its Block");
      return false;
    }
  }
  return true;
}

bool RoutedExpertPluginV1::validate_node(
    const ResidentNodeDescriptorV1* descriptor,
    const RoutedDomainDescriptorV1* domain, const char** reason) noexcept {
  clear_reason(reason);
  if (descriptor == nullptr || domain == nullptr) {
    reject(reason, "missing routed node/domain descriptor");
    return false;
  }
  if (!same(descriptor->kernel_id, routed_expert_kernel_id) ||
      !same(descriptor->target_sm, routed_expert_target_sm)) {
    reject(reason, "routed node identity differs");
    return false;
  }
  if (domain->expert_id_start != 0 ||
      domain->expert_count != routed_expert_count ||
      domain->top_k != routed_top_k) {
    reject(reason, "routed domain topology differs");
    return false;
  }
  if (descriptor->workspace_bytes != decode_workspace_bytes ||
      descriptor->workspace_alignment != 256) {
    reject(reason, "routed node workspace differs");
    return false;
  }
  if (descriptor->inputs == nullptr || descriptor->input_count != 3 ||
      descriptor->outputs == nullptr || descriptor->output_count != 1 ||
      descriptor->mutable_state_count != 0 ||
      descriptor->resident_operand_count != 0) {
    reject(reason, "routed node arity/state differs");
    return false;
  }
  if (!valid_runtime_tensor(descriptor->inputs[0], ScalarType::bf16,
                            hidden_size, 2) ||
      !valid_runtime_tensor(descriptor->inputs[1], ScalarType::int32,
                            routed_top_k, 4) ||
      !valid_runtime_tensor(descriptor->inputs[2], ScalarType::fp32,
                            routed_top_k, 4) ||
      !valid_runtime_tensor(descriptor->outputs[0], ScalarType::bf16,
                            hidden_size, 2)) {
    reject(reason, "routed node tensor contract differs");
    return false;
  }
  const auto rows = descriptor->inputs[0].shape[0];
  if (descriptor->inputs[1].shape[0] != rows ||
      descriptor->inputs[2].shape[0] != rows ||
      descriptor->outputs[0].shape[0] != rows) {
    reject(reason, "routed node token dimensions differ");
    return false;
  }
  return true;
}

KernelStatusV1 RoutedExpertPluginV1::launch(
    RoutedExpertBackendV1& backend,
    const RoutedExpertLaunchV1* launch) noexcept {
  if (launch == nullptr || launch->descriptor == nullptr ||
      launch->domain == nullptr || launch->routes == nullptr ||
      launch->inputs == nullptr || launch->outputs == nullptr ||
      !aligned_pointer(launch->inputs[0], 2) ||
      !aligned_pointer(launch->inputs[1], 4) ||
      !aligned_pointer(launch->inputs[2], 4) ||
      !aligned_pointer(launch->outputs[0], 2) || launch->workspace == nullptr ||
      launch->route_count == 0) {
    return KernelStatusV1::invalid_launch;
  }
  const char* reason = nullptr;
  if (!validate_node(launch->descriptor, launch->domain, &reason) ||
      !backend.validate_node(*launch->descriptor, *launch->domain, &reason)) {
    return KernelStatusV1::incompatible_descriptor;
  }
  if (launch->tokens == 0 ||
      launch->tokens >
          static_cast<std::size_t>(launch->descriptor->inputs[0].shape[0]) ||
      launch->workspace_bytes < launch->descriptor->workspace_bytes ||
      !aligned_pointer(launch->workspace,
                       launch->descriptor->workspace_alignment)) {
    return KernelStatusV1::invalid_launch;
  }
  std::size_t expected_routes = 0;
  if (!checked_route_count(launch->tokens, launch->domain->top_k,
                           expected_routes) ||
      launch->route_count != expected_routes) {
    return KernelStatusV1::invalid_launch;
  }
  const auto first_expert =
      static_cast<std::uint64_t>(launch->domain->expert_id_start);
  const auto after_expert = first_expert + launch->domain->expert_count;
  for (std::size_t index = 0; index < launch->route_count; ++index) {
    const auto& route = launch->routes[index];
    if (route.layer_id != launch->domain->layer_id ||
        route.expert_id < first_expert || route.expert_id >= after_expert ||
        route.device_block == nullptr ||
        route.block_bytes != expert_block_bytes ||
        !aligned_pointer(route.device_block, expert_block_alignment)) {
      return KernelStatusV1::invalid_launch;
    }
    const auto row_begin =
        (index / launch->domain->top_k) * launch->domain->top_k;
    for (std::size_t prior = row_begin; prior < index; ++prior) {
      if (launch->routes[prior].expert_id == route.expert_id) {
        return KernelStatusV1::invalid_launch;
      }
    }
  }
  return backend.launch(*launch);
}

}  // namespace mirage::plugins::glm_moe_dsa
