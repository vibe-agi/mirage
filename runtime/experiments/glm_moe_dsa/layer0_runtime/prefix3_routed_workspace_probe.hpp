#pragma once
// Experiment-private, after-routed workspace observation; not a numerical gate.
// Native validation/create/launch/destroy stay with the original Plugin. The
// caller passes its actual launch status here, after the delegate returns, and
// keeps the workspace and pinned host span alive until the same stream drains.
// This helper never synchronizes, allocates, reads host output, or publishes a
// result. A nonzero return rejects the capture, including a partially enqueued
// one; the caller must still drain before reading failure bytes or retiring it.
#include "mirage/kernel_plugin.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>

namespace mirage::experiments::prefix3_routed_workspace_probe {
using CopyAsync = bool (*)(void*, const void*, std::size_t, void*) noexcept;
// Frozen RoutedM1WorkspaceLayout: keep all input scale TMA padding (192/64
// bytes), but omit its single undefined [16640,16896) alignment gap. The prefix
// contains hidden FP8/scales plus ONLY the last route's gate_up/FP8/scales.
// All eight w2 outputs survive in route-major order after the final reduction.
inline constexpr std::size_t prefix_bytes = 16'640;
inline constexpr std::size_t source_route_outputs_offset = 16'896;
inline constexpr std::size_t route_outputs_offset = prefix_bytes;
inline constexpr std::size_t route_output_bytes = 12'288;
inline constexpr std::size_t route_outputs_bytes = 8 * route_output_bytes;
inline constexpr std::size_t source_bytes = source_route_outputs_offset + route_outputs_bytes;
inline constexpr std::size_t snapshot_bytes = prefix_bytes + route_outputs_bytes;
static_assert(source_bytes == 115'200 && snapshot_bytes == 114'944);

[[nodiscard]] inline std::int32_t capture_after_launch(
    const RoutedExpertLaunchV1* request, std::int32_t launch_status,
    std::span<std::byte> pinned, CopyAsync copy) noexcept {
  if (launch_status != static_cast<std::int32_t>(KernelStatusV1::success))
    return launch_status;
  if (request == nullptr || request->descriptor == nullptr ||
      request->workspace == nullptr || request->stream == nullptr || copy == nullptr ||
      pinned.data() == nullptr || pinned.size() != snapshot_bytes ||
      request->tokens != 1 || request->workspace_bytes < source_bytes ||
      request->descriptor->workspace_bytes < source_bytes ||
      request->workspace_bytes < request->descriptor->workspace_bytes ||
      request->descriptor->workspace_alignment != 256 ||
      reinterpret_cast<std::uintptr_t>(request->workspace) % 256 != 0) {
    return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  }
  const auto source = reinterpret_cast<std::uintptr_t>(request->workspace);
  const auto destination = reinterpret_cast<std::uintptr_t>(pinned.data());
  constexpr auto maximum = std::numeric_limits<std::uintptr_t>::max();
  if (request->workspace_bytes > maximum - source ||
      pinned.size() > maximum - destination ||
      (source < destination + pinned.size() &&
       destination < source + request->workspace_bytes)) {
    return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  }
  const auto& descriptor = *request->descriptor;
  if (descriptor.operation_id == nullptr || descriptor.kernel_id == nullptr ||
      descriptor.target_sm == nullptr ||
      std::strcmp(descriptor.operation_id, "layer.3.routed_expert") != 0 ||
      std::strcmp(descriptor.kernel_id, "glm_moe_dsa.fp8_routed_expert.v1") != 0 ||
      std::strcmp(descriptor.target_sm, "sm_121") != 0) {
    return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  }
  const auto* workspace = static_cast<const std::byte*>(request->workspace);
  if (!copy(pinned.data(), workspace, prefix_bytes, request->stream) ||
      !copy(pinned.data() + route_outputs_offset, workspace + source_route_outputs_offset,
            route_outputs_bytes,
            request->stream)) {
    return static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  }
  return static_cast<std::int32_t>(KernelStatusV1::success);
}

// SharedExpertWorkspaceLayout declares 16896 bytes but writes only this same
// five-region prefix. Shared w2 writes the public output, not scratch; the
// existing pre-add shared callback remains its independent observation. The
// trailing 256 bytes are undefined and must not be compared. ResidentLaunchV1
// has no per-launch capacity field: its immutable descriptor supplies it.
inline constexpr std::size_t shared_source_bytes = 16'896;
inline constexpr std::size_t shared_snapshot_bytes = 16'640;

[[nodiscard]] inline std::int32_t capture_after_shared_launch(
    const ResidentLaunchV1* request, std::int32_t launch_status, std::span<std::byte> pinned,
    CopyAsync copy) noexcept {
  if (launch_status != static_cast<std::int32_t>(KernelStatusV1::success))
    return launch_status;
  if (request == nullptr || request->descriptor == nullptr ||
      request->workspace == nullptr || request->stream == nullptr || copy == nullptr ||
      pinned.data() == nullptr || pinned.size() != shared_snapshot_bytes ||
      request->tokens != 1 || request->descriptor->workspace_bytes != shared_source_bytes ||
      request->descriptor->workspace_alignment != 256 ||
      reinterpret_cast<std::uintptr_t>(request->workspace) % 256 != 0) {
    return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  }
  const auto source = reinterpret_cast<std::uintptr_t>(request->workspace);
  const auto destination = reinterpret_cast<std::uintptr_t>(pinned.data());
  constexpr auto maximum = std::numeric_limits<std::uintptr_t>::max();
  if (shared_source_bytes > maximum - source ||
      pinned.size() > maximum - destination ||
      (source < destination + pinned.size() && destination < source + shared_source_bytes)) {
    return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  }
  const auto& descriptor = *request->descriptor;
  if (descriptor.operation_id == nullptr || descriptor.kernel_id == nullptr ||
      descriptor.target_sm == nullptr ||
      std::strcmp(descriptor.operation_id, "layer.3.shared_expert") != 0 ||
      std::strcmp(descriptor.kernel_id, "glm_moe_dsa.fp8_shared_expert.v1") != 0 ||
      std::strcmp(descriptor.target_sm, "sm_121") != 0) {
    return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  }
  return static_cast<std::int32_t>(
      copy(pinned.data(), request->workspace, shared_snapshot_bytes, request->stream)
          ? KernelStatusV1::success : KernelStatusV1::launch_failure);
}
}  // namespace mirage::experiments::prefix3_routed_workspace_probe
