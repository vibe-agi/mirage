#include "mirage/backends/deepgemm_aot/routed/routed_executor.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace mirage::backends::deepgemm_aot::routed {
namespace {

constexpr std::size_t kHiddenBf16Bytes = 6'144 * 2;
constexpr std::size_t kRouteWeightsBytes = 8 * sizeof(float);
constexpr std::size_t kExpertBlockBytes = 38'043'648;

std::uintptr_t offset(const std::uintptr_t base,
                      const WorkspaceRegion region) noexcept {
  return base + region.offset;
}

bool succeeded(const KernelStatusV1 status) noexcept {
  return status == KernelStatusV1::success;
}

KernelStatusV1 quantize_hidden(RoutedM1PrimitiveLauncher& primitives,
                               const void* input,
                               const std::uintptr_t workspace,
                               void* stream) noexcept {
  constexpr auto layout = RoutedM1WorkspaceLayout::frozen();
  return primitives.quantize_hidden(GlueQuantizeLaunch{
      reinterpret_cast<std::uintptr_t>(input),
      kHiddenBf16Bytes,
      offset(workspace, layout.input_fp8),
      layout.input_fp8.bytes,
      offset(workspace, layout.input_scale_i32),
      layout.input_scale_i32.bytes,
      stream,
  });
}

// Both complete and owner-subset execution use this identical serial body.
// All writable regions except this route's output are shared scratch.
KernelStatusV1 launch_expert(RoutedM1PrimitiveLauncher& primitives,
                             const std::uintptr_t block,
                             const std::uintptr_t workspace,
                             const std::size_t route_ordinal,
                             void* stream) noexcept {
  constexpr auto layout = RoutedM1WorkspaceLayout::frozen();
  auto status = primitives.project(M1ProjectionDispatch{
      ProjectionKind::w13,
      block,
      kExpertBlockBytes,
      offset(workspace, layout.input_fp8),
      layout.input_fp8.bytes,
      offset(workspace, layout.input_scale_i32),
      layout.input_scale_i32.bytes,
      offset(workspace, layout.gate_up_bf16),
      layout.gate_up_bf16.bytes,
      stream,
  });
  if (!succeeded(status)) return status;
  status = primitives.swiglu_quantize(GlueQuantizeLaunch{
      offset(workspace, layout.gate_up_bf16),
      layout.gate_up_bf16.bytes,
      offset(workspace, layout.activation_fp8),
      layout.activation_fp8.bytes,
      offset(workspace, layout.activation_scale_i32),
      layout.activation_scale_i32.bytes,
      stream,
  });
  if (!succeeded(status)) return status;
  return primitives.project(M1ProjectionDispatch{
      ProjectionKind::w2,
      block,
      kExpertBlockBytes,
      offset(workspace, layout.activation_fp8),
      layout.activation_fp8.bytes,
      offset(workspace, layout.activation_scale_i32),
      layout.activation_scale_i32.bytes,
      offset(workspace, layout.route_outputs_bf16) +
          route_ordinal * kHiddenBf16Bytes,
      kHiddenBf16Bytes,
      stream,
  });
}

}  // namespace

KernelStatusV1 launch_routed_m1(RoutedM1PrimitiveLauncher& primitives,
                                const RoutedExpertLaunchV1& launch) noexcept {
  if (!validate_launch_contract(launch, nullptr)) {
    return KernelStatusV1::invalid_launch;
  }
  constexpr auto layout = RoutedM1WorkspaceLayout::frozen();
  const auto workspace = reinterpret_cast<std::uintptr_t>(launch.workspace);
  if (workspace > std::numeric_limits<std::uintptr_t>::max() - layout.bytes) {
    return KernelStatusV1::invalid_launch;
  }
  auto status = quantize_hidden(primitives, launch.inputs[0], workspace,
                                launch.stream);
  if (!succeeded(status)) return status;

  for (std::size_t route = 0; route < launch.route_count; ++route) {
    status = launch_expert(
        primitives,
        reinterpret_cast<std::uintptr_t>(launch.routes[route].device_block),
        workspace, route, launch.stream);
    if (!succeeded(status)) return status;
  }

  const GlueReductionLaunch reduction{
      offset(workspace, layout.route_outputs_bf16),
      layout.route_outputs_bf16.bytes,
      reinterpret_cast<std::uintptr_t>(launch.inputs[2]),
      kRouteWeightsBytes,
      reinterpret_cast<std::uintptr_t>(launch.outputs[0]),
      kHiddenBf16Bytes,
      launch.stream,
  };
  return primitives.weighted_reduce(reduction);
}

KernelStatusV1 launch_routed_m1_subset(
    RoutedM1PrimitiveLauncher& primitives,
    const RoutedM1SubsetLaunch& launch) noexcept {
  if (!validate_subset_launch_contract(launch, nullptr)) {
    return KernelStatusV1::invalid_launch;
  }
  if (launch.route_count == 0) return KernelStatusV1::success;
  const auto workspace = reinterpret_cast<std::uintptr_t>(launch.workspace);
  auto status = quantize_hidden(primitives, launch.hidden_bf16, workspace,
                                launch.stream);
  if (!succeeded(status)) return status;
  for (std::size_t route = 0; route < launch.route_count; ++route) {
    status = launch_expert(
        primitives,
        reinterpret_cast<std::uintptr_t>(launch.bindings[route].device_block),
        workspace, launch.route_ordinals[route], launch.stream);
    if (!succeeded(status)) return status;
  }
  return KernelStatusV1::success;
}

}  // namespace mirage::backends::deepgemm_aot::routed
