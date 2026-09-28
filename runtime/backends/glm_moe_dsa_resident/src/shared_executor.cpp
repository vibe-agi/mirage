#include "mirage/backends/glm_moe_dsa_resident/shared_executor.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace mirage::backends::glm_moe_dsa_resident {
namespace {

constexpr std::size_t kHiddenBf16Bytes = hidden_size * 2;
constexpr std::size_t kGateUpBf16Bytes = 2 * expert_intermediate_size * 2;
constexpr std::size_t kGateUpWeightBytes =
    2 * expert_intermediate_size * hidden_size;
constexpr std::size_t kGateUpScaleBytes =
    2 * expert_intermediate_size * 12 * sizeof(std::int32_t);
constexpr std::size_t kDownWeightBytes =
    hidden_size * expert_intermediate_size;
constexpr std::size_t kDownScaleBytes = hidden_size * 4 * sizeof(std::int32_t);

std::uintptr_t at(const std::uintptr_t base,
                  const WorkspaceRegion region) noexcept {
  return base + region.offset;
}

bool succeeded(const KernelStatusV1 status) noexcept {
  return status == KernelStatusV1::success;
}

}  // namespace

KernelStatusV1 launch_shared_expert_m1(
    SharedExpertPrimitives& primitives,
    const ResidentLaunchV1& launch, const SharedExpertOutputObserver observer,
    const void* observer_state) noexcept {
  if (!validate_shared_expert_launch(launch, nullptr)) {
    return KernelStatusV1::invalid_launch;
  }
  constexpr auto layout = SharedExpertWorkspaceLayout::frozen();
  const auto workspace = reinterpret_cast<std::uintptr_t>(launch.workspace);
  if (workspace > std::numeric_limits<std::uintptr_t>::max() - layout.bytes) {
    return KernelStatusV1::invalid_launch;
  }

  auto status = primitives.quantize_hidden(
      {reinterpret_cast<std::uintptr_t>(launch.inputs[0]), kHiddenBf16Bytes,
       at(workspace, layout.input_fp8), layout.input_fp8.bytes,
       at(workspace, layout.input_scale_i32), layout.input_scale_i32.bytes,
       launch.stream});
  if (!succeeded(status)) return status;

  status = primitives.project(
      {SharedProjection::w13,
       at(workspace, layout.input_fp8),
       layout.input_fp8.bytes,
       at(workspace, layout.input_scale_i32),
       layout.input_scale_i32.bytes,
       reinterpret_cast<std::uintptr_t>(launch.resident_operands[0]),
       kGateUpWeightBytes,
       reinterpret_cast<std::uintptr_t>(launch.resident_operands[1]),
       kGateUpScaleBytes,
       at(workspace, layout.gate_up_bf16),
       kGateUpBf16Bytes,
       launch.stream});
  if (!succeeded(status)) return status;

  status = primitives.swiglu_quantize(
      {at(workspace, layout.gate_up_bf16), kGateUpBf16Bytes,
       at(workspace, layout.activation_fp8), layout.activation_fp8.bytes,
       at(workspace, layout.activation_scale_i32),
       layout.activation_scale_i32.bytes, launch.stream});
  if (!succeeded(status)) return status;

  status = primitives.project(
      {SharedProjection::w2,
       at(workspace, layout.activation_fp8),
       layout.activation_fp8.bytes,
       at(workspace, layout.activation_scale_i32),
       layout.activation_scale_i32.bytes,
       reinterpret_cast<std::uintptr_t>(launch.resident_operands[2]),
       kDownWeightBytes,
       reinterpret_cast<std::uintptr_t>(launch.resident_operands[3]),
       kDownScaleBytes,
       reinterpret_cast<std::uintptr_t>(launch.outputs[0]),
       kHiddenBf16Bytes,
       launch.stream});
  if (!succeeded(status)) return status;

  if (observer != nullptr &&
      !observer(observer_state, launch.outputs[0], kHiddenBf16Bytes, launch.stream)) {
    return KernelStatusV1::launch_failure;
  }

  return primitives.add_routed(
      {reinterpret_cast<std::uintptr_t>(launch.outputs[0]),
       reinterpret_cast<std::uintptr_t>(launch.inputs[1]),
       reinterpret_cast<std::uintptr_t>(launch.outputs[0]), kHiddenBf16Bytes,
       launch.stream});
}

}  // namespace mirage::backends::glm_moe_dsa_resident
