#pragma once

#include "mirage/kernel_plugin.hpp"
#include "mirage/plugins/glm_moe_dsa/routed_expert.hpp"

#include <cstddef>

namespace mirage::backends::deepgemm_aot::routed {

struct WorkspaceRegion final {
  std::size_t offset{};
  std::size_t bytes{};
  std::size_t alignment{};
};

// One-token routed-MLP workspace consumed by the AOT data plane. The public
// node retains its larger v1 declaration; this private fixed prefix leaves the
// remainder available to future production kernels without changing the ABI.
struct RoutedM1WorkspaceLayout final {
  WorkspaceRegion input_fp8;
  WorkspaceRegion input_scale_i32;
  WorkspaceRegion gate_up_bf16;
  WorkspaceRegion activation_fp8;
  WorkspaceRegion activation_scale_i32;
  WorkspaceRegion route_outputs_bf16;
  std::size_t bytes{};
  std::size_t alignment{};

  [[nodiscard]] static constexpr RoutedM1WorkspaceLayout frozen() noexcept {
    return {
        {0, 6'144, 16},
        {6'144, 192, 16},
        {6'336, 8'192, 16},
        {14'528, 2'048, 16},
        {16'576, 64, 16},
        {16'896, 98'304, 16},
        115'200,
        256,
    };
  }

  [[nodiscard]] constexpr bool valid() const noexcept {
    const WorkspaceRegion regions[]{input_fp8,
                                    input_scale_i32,
                                    gate_up_bf16,
                                    activation_fp8,
                                    activation_scale_i32,
                                    route_outputs_bf16};
    std::size_t previous_end = 0;
    for (const auto& region : regions) {
      if (region.bytes == 0 || region.alignment == 0 ||
          region.offset % region.alignment != 0 ||
          region.offset < previous_end || region.offset > bytes ||
          region.bytes > bytes - region.offset) {
        return false;
      }
      previous_end = region.offset + region.bytes;
    }
    return alignment == 256 && bytes % alignment == 0 &&
           previous_end == bytes;
  }
};

// Backend-private M=1 subset, not a partial RoutedExpertLaunchV1. The owner
// has already verified each local Lease; device addresses never cross nodes.
// Original route ordinals select rows in workspace.route_outputs_bf16. Only
// selected rows are written, and no route weight or reduction is applied.
// All declared capacities (including unused tails) remain reserved until the
// caller observes stream completion. Scratch is shared serially within a call.
struct RoutedM1SubsetLaunch final {
  const ResidentNodeDescriptorV1* descriptor{};
  const RoutedDomainDescriptorV1* domain{};
  const RoutedExpertBindingV1* bindings{};
  const std::uint32_t* route_ordinals{};
  std::size_t route_count{};
  const void* hidden_bf16{};
  std::size_t hidden_bf16_bytes{};
  void* workspace{};
  std::size_t workspace_bytes{};
  void* stream{};
};

// The public Plugin validates first. This independent defensive check prevents
// a direct harness/future wrapper from bypassing the fixed M=1/top-8 and
// caller-owned-workspace contract.
[[nodiscard]] bool validate_node_contract(
    const ResidentNodeDescriptorV1& descriptor,
    const RoutedDomainDescriptorV1& domain, const char** reason) noexcept;

[[nodiscard]] bool validate_launch_contract(
    const RoutedExpertLaunchV1& launch, const char** reason) noexcept;

// A valid fixed descriptor/domain is required even for an empty subset. Zero
// routes need no buffers, bindings or stream and cause no primitive submission.
[[nodiscard]] bool validate_subset_launch_contract(
    const RoutedM1SubsetLaunch& launch, const char** reason) noexcept;

}  // namespace mirage::backends::deepgemm_aot::routed
