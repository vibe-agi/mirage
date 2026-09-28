#pragma once

#include "mirage/kernel_plugin.hpp"

#include <cstddef>
#include <cstdint>

namespace mirage::backends::glm_moe_dsa_resident {

inline constexpr char router_gate_kernel_id[] =
    "glm_moe_dsa.router_gate_fp32.v1";
inline constexpr char router_topk_kernel_id[] =
    "glm_moe_dsa.router_sigmoid_noaux_topk.v1";
inline constexpr char shared_expert_kernel_id[] =
    "glm_moe_dsa.fp8_shared_expert.v1";
inline constexpr char target_sm[] = "sm_121";

inline constexpr std::size_t hidden_size = 6'144;
inline constexpr std::size_t routed_expert_count = 256;
inline constexpr std::size_t routed_top_k = 8;
inline constexpr std::size_t expert_intermediate_size = 2'048;
inline constexpr float routed_scaling_factor = 2.5F;

enum class ResidentOperation : std::uint8_t {
  unsupported,
  router_gate,
  router_topk,
  shared_expert,
};

struct WorkspaceRegion final {
  std::size_t offset{};
  std::size_t bytes{};
  std::size_t alignment{};
};

// This is the minimum scratch needed to reuse the frozen normal-NT w13/w2
// operand layout for one resident shared Expert. Scale buffers include all
// four TMA rows (192/64 bytes), not only the logical 48/16-byte packed views.
// The Plan must reserve exactly this caller-owned, non-overlapping scratch.
struct SharedExpertWorkspaceLayout final {
  WorkspaceRegion input_fp8;
  WorkspaceRegion input_scale_i32;
  WorkspaceRegion gate_up_bf16;
  WorkspaceRegion activation_fp8;
  WorkspaceRegion activation_scale_i32;
  std::size_t bytes{};
  std::size_t alignment{};

  [[nodiscard]] static constexpr SharedExpertWorkspaceLayout frozen() noexcept {
    return {
        {0, 6'144, 16},
        {6'144, 192, 16},
        {6'336, 8'192, 16},
        {14'528, 2'048, 16},
        {16'576, 64, 16},
        16'896,
        256,
    };
  }

  [[nodiscard]] constexpr bool valid() const noexcept {
    const WorkspaceRegion regions[]{input_fp8, input_scale_i32, gate_up_bf16,
                                    activation_fp8,
                                    activation_scale_i32};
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
           previous_end <= bytes;
  }
};

[[nodiscard]] ResidentOperation operation_of(
    const ResidentNodeDescriptorV1& descriptor) noexcept;

// Plugin-visible validation. It accepts only the two implemented Router
// operations. Shared Expert has a separate contract so an orchestration test
// cannot accidentally advertise an unavailable CUDA data plane.
[[nodiscard]] bool validate_router_node(
    const ResidentNodeDescriptorV1& descriptor,
    const char** reason) noexcept;

[[nodiscard]] bool validate_router_launch(const ResidentLaunchV1& launch,
                                          const char** reason) noexcept;

[[nodiscard]] bool validate_shared_expert_node(
    const ResidentNodeDescriptorV1& descriptor,
    const char** reason) noexcept;

[[nodiscard]] bool validate_shared_expert_launch(
    const ResidentLaunchV1& launch, const char** reason) noexcept;

}  // namespace mirage::backends::glm_moe_dsa_resident
