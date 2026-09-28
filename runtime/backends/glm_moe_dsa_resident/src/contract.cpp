#include "mirage/backends/glm_moe_dsa_resident/contract.hpp"

#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>

namespace mirage::backends::glm_moe_dsa_resident {
namespace {

constexpr std::size_t kBf16Bytes = 2;
constexpr std::size_t kFp32Bytes = 4;
constexpr std::size_t kInt32Bytes = 4;
constexpr std::size_t kGateWeightBytes =
    routed_expert_count * hidden_size * kBf16Bytes;
constexpr std::size_t kGateUpWeightBytes =
    2 * expert_intermediate_size * hidden_size;
constexpr std::size_t kGateUpScaleBytes =
    2 * expert_intermediate_size * 12 * kInt32Bytes;
constexpr std::size_t kDownWeightBytes =
    hidden_size * expert_intermediate_size;
constexpr std::size_t kDownScaleBytes = hidden_size * 4 * kInt32Bytes;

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

bool named(const char* value) noexcept {
  return value != nullptr && value[0] != '\0';
}

bool power_of_two(const std::size_t value) noexcept {
  return value != 0 && (value & (value - 1)) == 0;
}

bool aligned(const void* pointer, const std::size_t alignment) noexcept {
  return pointer != nullptr && power_of_two(alignment) &&
         reinterpret_cast<std::uintptr_t>(pointer) % alignment == 0;
}

bool contiguous_tensor(const RuntimeTensorDescriptorV1& tensor,
                       const ScalarType dtype, const std::int64_t rows,
                       const std::int64_t columns,
                       const std::size_t element_bytes) noexcept {
  if (!named(tensor.buffer_id) || tensor.dtype != dtype || tensor.rank != 2 ||
      tensor.shape[0] != rows || tensor.shape[1] != columns ||
      tensor.element_strides[0] != columns ||
      tensor.element_strides[1] != 1 || rows <= 0 || columns <= 0) {
    return false;
  }
  const auto elements = static_cast<std::uint64_t>(rows) *
                        static_cast<std::uint64_t>(columns);
  return elements <= std::numeric_limits<std::size_t>::max() / element_bytes &&
         tensor.bytes == static_cast<std::size_t>(elements) * element_bytes;
}

bool operand(const ResidentOperandDescriptorV1& view, const ScalarType dtype,
             const std::int64_t rows, const std::int64_t columns,
             const std::int64_t row_stride,
             const std::int64_t column_stride, const std::size_t bytes,
             const std::size_t alignment) noexcept {
  return named(view.view_id) && view.dtype == dtype && view.rank == 2 &&
         view.shape[0] == rows && view.shape[1] == columns &&
         view.element_strides[0] == row_stride &&
         view.element_strides[1] == column_stride && view.bytes == bytes &&
         view.offset % alignment == 0;
}

bool common_node(const ResidentNodeDescriptorV1& node) noexcept {
  return named(node.operation_id) && same(node.target_sm, target_sm) &&
         node.workspace_alignment == 256 && node.mutable_state_count == 0;
}

bool gate_node(const ResidentNodeDescriptorV1& node) noexcept {
  return common_node(node) && same(node.kernel_id, router_gate_kernel_id) &&
         node.workspace_bytes == 0 && node.inputs != nullptr &&
         node.input_count == 1 && node.outputs != nullptr &&
         node.output_count == 1 && node.resident_operands != nullptr &&
         node.resident_operand_count == 1 &&
         contiguous_tensor(node.inputs[0], ScalarType::bf16, 1, hidden_size,
                           kBf16Bytes) &&
         contiguous_tensor(node.outputs[0], ScalarType::fp32, 1,
                           routed_expert_count, kFp32Bytes) &&
         operand(node.resident_operands[0], ScalarType::bf16,
                 routed_expert_count, hidden_size, hidden_size, 1,
                 kGateWeightBytes, 16);
}

bool topk_node(const ResidentNodeDescriptorV1& node) noexcept {
  return common_node(node) && same(node.kernel_id, router_topk_kernel_id) &&
         node.workspace_bytes == 0 && node.inputs != nullptr &&
         node.input_count == 1 && node.outputs != nullptr &&
         node.output_count == 2 && node.resident_operands != nullptr &&
         node.resident_operand_count == 1 &&
         contiguous_tensor(node.inputs[0], ScalarType::fp32, 1,
                           routed_expert_count, kFp32Bytes) &&
         contiguous_tensor(node.outputs[0], ScalarType::int32, 1,
                           routed_top_k, kInt32Bytes) &&
         contiguous_tensor(node.outputs[1], ScalarType::fp32, 1, routed_top_k,
                           kFp32Bytes) &&
         named(node.resident_operands[0].view_id) &&
         node.resident_operands[0].dtype == ScalarType::fp32 &&
         node.resident_operands[0].rank == 1 &&
         node.resident_operands[0].shape[0] == routed_expert_count &&
         node.resident_operands[0].element_strides[0] == 1 &&
         node.resident_operands[0].bytes == routed_expert_count * kFp32Bytes &&
         node.resident_operands[0].offset % kFp32Bytes == 0;
}

bool shared_node(const ResidentNodeDescriptorV1& node) noexcept {
  constexpr auto layout = SharedExpertWorkspaceLayout::frozen();
  static_assert(layout.valid());
  return common_node(node) && same(node.kernel_id, shared_expert_kernel_id) &&
         node.workspace_bytes == layout.bytes &&
         node.workspace_alignment == layout.alignment &&
         node.inputs != nullptr && node.input_count == 2 &&
         node.outputs != nullptr && node.output_count == 1 &&
         node.resident_operands != nullptr &&
         node.resident_operand_count == 4 &&
         contiguous_tensor(node.inputs[0], ScalarType::bf16, 1, hidden_size,
                           kBf16Bytes) &&
         contiguous_tensor(node.inputs[1], ScalarType::bf16, 1, hidden_size,
                           kBf16Bytes) &&
         contiguous_tensor(node.outputs[0], ScalarType::bf16, 1, hidden_size,
                           kBf16Bytes) &&
         operand(node.resident_operands[0], ScalarType::fp8_e4m3,
                 2 * expert_intermediate_size, hidden_size, hidden_size, 1,
                 kGateUpWeightBytes, 16) &&
         operand(node.resident_operands[1], ScalarType::int32,
                 2 * expert_intermediate_size, 12, 1,
                 2 * expert_intermediate_size, kGateUpScaleBytes, 16) &&
         operand(node.resident_operands[2], ScalarType::fp8_e4m3, hidden_size,
                 expert_intermediate_size, expert_intermediate_size, 1,
                 kDownWeightBytes, 16) &&
         operand(node.resident_operands[3], ScalarType::int32, hidden_size, 4,
                 1, hidden_size, kDownScaleBytes, 16);
}

bool range(const void* pointer, const std::size_t bytes, std::uintptr_t& begin,
           std::uintptr_t& end) noexcept {
  if (pointer == nullptr || bytes == 0) return false;
  begin = reinterpret_cast<std::uintptr_t>(pointer);
  if (begin > std::numeric_limits<std::uintptr_t>::max() - bytes) return false;
  end = begin + bytes;
  return true;
}

bool overlap(const void* lhs, const std::size_t lhs_bytes, const void* rhs,
             const std::size_t rhs_bytes) noexcept {
  std::uintptr_t lhs_begin = 0;
  std::uintptr_t lhs_end = 0;
  std::uintptr_t rhs_begin = 0;
  std::uintptr_t rhs_end = 0;
  if (!range(lhs, lhs_bytes, lhs_begin, lhs_end) ||
      !range(rhs, rhs_bytes, rhs_begin, rhs_end)) {
    return true;
  }
  return lhs_begin < rhs_end && rhs_begin < lhs_end;
}

bool router_pointer_contract(const ResidentLaunchV1& launch,
                             const ResidentOperation operation,
                             const char** reason) noexcept {
  if (launch.tokens != 1 || launch.stream == nullptr ||
      launch.inputs == nullptr || launch.outputs == nullptr ||
      launch.resident_operands == nullptr) {
    return reject(reason, "Router launch pointers/tokens/stream differ");
  }
  if (operation == ResidentOperation::router_gate) {
    const auto* input = launch.inputs[0];
    auto* output = launch.outputs[0];
    const auto* weight = launch.resident_operands[0];
    if (!aligned(input, 16) || !aligned(output, 4) || !aligned(weight, 16) ||
        overlap(input, hidden_size * kBf16Bytes, output,
                routed_expert_count * kFp32Bytes) ||
        overlap(weight, kGateWeightBytes, output,
                routed_expert_count * kFp32Bytes)) {
      return reject(reason, "Router Gate pointers alias or are misaligned");
    }
    return true;
  }
  const auto* logits = launch.inputs[0];
  auto* ids = launch.outputs[0];
  auto* weights = launch.outputs[1];
  const auto* bias = launch.resident_operands[0];
  if (!aligned(logits, 4) || !aligned(ids, 4) || !aligned(weights, 4) ||
      !aligned(bias, 4) ||
      overlap(logits, routed_expert_count * kFp32Bytes, ids,
              routed_top_k * kInt32Bytes) ||
      overlap(logits, routed_expert_count * kFp32Bytes, weights,
              routed_top_k * kFp32Bytes) ||
      overlap(bias, routed_expert_count * kFp32Bytes, ids,
              routed_top_k * kInt32Bytes) ||
      overlap(bias, routed_expert_count * kFp32Bytes, weights,
              routed_top_k * kFp32Bytes) ||
      overlap(ids, routed_top_k * kInt32Bytes, weights,
              routed_top_k * kFp32Bytes)) {
    return reject(reason, "Router Top-K pointers alias or are misaligned");
  }
  return true;
}

}  // namespace

ResidentOperation operation_of(
    const ResidentNodeDescriptorV1& descriptor) noexcept {
  if (same(descriptor.kernel_id, router_gate_kernel_id)) {
    return ResidentOperation::router_gate;
  }
  if (same(descriptor.kernel_id, router_topk_kernel_id)) {
    return ResidentOperation::router_topk;
  }
  if (same(descriptor.kernel_id, shared_expert_kernel_id)) {
    return ResidentOperation::shared_expert;
  }
  return ResidentOperation::unsupported;
}

bool validate_router_node(const ResidentNodeDescriptorV1& descriptor,
                          const char** reason) noexcept {
  clear_reason(reason);
  const auto operation = operation_of(descriptor);
  if (operation == ResidentOperation::router_gate && gate_node(descriptor)) {
    return true;
  }
  if (operation == ResidentOperation::router_topk && topk_node(descriptor)) {
    return true;
  }
  return reject(reason, "Resident Router descriptor differs");
}

bool validate_router_launch(const ResidentLaunchV1& launch,
                            const char** reason) noexcept {
  clear_reason(reason);
  if (launch.descriptor == nullptr ||
      !validate_router_node(*launch.descriptor, reason)) {
    return false;
  }
  return router_pointer_contract(launch, operation_of(*launch.descriptor),
                                 reason);
}

bool validate_shared_expert_node(const ResidentNodeDescriptorV1& descriptor,
                                 const char** reason) noexcept {
  clear_reason(reason);
  if (!shared_node(descriptor)) {
    return reject(reason, "Resident shared-Expert descriptor differs");
  }
  return true;
}

bool validate_shared_expert_launch(const ResidentLaunchV1& launch,
                                   const char** reason) noexcept {
  clear_reason(reason);
  constexpr auto layout = SharedExpertWorkspaceLayout::frozen();
  if (launch.descriptor == nullptr ||
      !validate_shared_expert_node(*launch.descriptor, reason)) {
    return false;
  }
  if (launch.tokens != 1 || launch.stream == nullptr ||
      launch.inputs == nullptr || launch.outputs == nullptr ||
      launch.resident_operands == nullptr ||
      !aligned(launch.workspace, layout.alignment)) {
    return reject(reason, "shared-Expert launch pointers/tokens/stream differ");
  }
  if (!aligned(launch.inputs[0], 16) || !aligned(launch.inputs[1], 2) ||
      !aligned(launch.outputs[0], 16) ||
      !aligned(launch.resident_operands[0], 16) ||
      !aligned(launch.resident_operands[1], 16) ||
      !aligned(launch.resident_operands[2], 16) ||
      !aligned(launch.resident_operands[3], 16)) {
    return reject(reason, "shared-Expert operand alignment differs");
  }
  const void* buffers[]{launch.inputs[0],
                        launch.inputs[1],
                        launch.outputs[0],
                        launch.workspace,
                        launch.resident_operands[0],
                        launch.resident_operands[1],
                        launch.resident_operands[2],
                        launch.resident_operands[3]};
  constexpr std::size_t bytes[]{hidden_size * kBf16Bytes,
                                hidden_size * kBf16Bytes,
                                hidden_size * kBf16Bytes,
                                layout.bytes,
                                kGateUpWeightBytes,
                                kGateUpScaleBytes,
                                kDownWeightBytes,
                                kDownScaleBytes};
  for (std::size_t lhs = 0; lhs < std::size(buffers); ++lhs) {
    for (std::size_t rhs = lhs + 1; rhs < std::size(buffers); ++rhs) {
      if (overlap(buffers[lhs], bytes[lhs], buffers[rhs], bytes[rhs])) {
        return reject(reason, "shared-Expert buffers alias");
      }
    }
  }
  return true;
}

}  // namespace mirage::backends::glm_moe_dsa_resident
