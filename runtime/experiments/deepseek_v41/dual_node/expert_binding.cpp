#include "expert_binding.hpp"

#include <stdexcept>

namespace mirage::experiments::deepseek_v41::dual_node {
namespace {
constexpr std::size_t kProjectionSpan = 6'635'528;
constexpr std::size_t kWeightBytes = 5'898'240;
constexpr std::size_t kScaleBytes = 737'280;
}

mirage::PackageKernelDescriptor nvfp4_package_descriptor(
    const Nvfp4KernelLayout& layout) {
  if (layout.slot_bytes != 19'910'656 || layout.alignment != 4096 ||
      (layout.workspace_max_tokens != 1 && layout.workspace_max_tokens != 2 &&
       layout.workspace_max_tokens != 16) ||
      layout.scratch_bytes != 11'149'568 || layout.projection_offsets !=
          std::array<std::size_t, 3>{0, 6'635'528, 13'271'056} ||
      layout.projection_weight_bytes !=
          std::array<std::size_t, 3>{5'898'240, 5'898'240, 5'898'240} ||
      layout.projection_scale_bytes !=
          std::array<std::size_t, 3>{737'280, 737'280, 737'280})
    throw std::invalid_argument("NVFP4 layout does not satisfy native admission");
  static constexpr const char* roles[] = {
      "w1_weight_fp4", "w1_scale_e4m3", "w1_weight_scale_2", "w1_input_scale",
      "w2_weight_fp4", "w2_scale_e4m3", "w2_weight_scale_2", "w2_input_scale",
      "w3_weight_fp4", "w3_scale_e4m3", "w3_weight_scale_2", "w3_input_scale"};
  static mirage::TensorViewDescriptor views[12]{};
  for (std::size_t i = 0; i < 12; ++i) {
    const auto projection = i / 4;
    const auto kind = i % 4;
    const bool w2 = projection == 1;
    const auto base = projection * kProjectionSpan;
    const auto offset = base + (kind == 0 ? 0 : kind == 1 ? kWeightBytes :
                                       kind == 2 ? 6'635'520 : 6'635'524);
    auto& view = views[i];
    view = {roles[i], offset, kind == 0 ? kWeightBytes : kind == 1 ? kScaleBytes : 4,
            kind == 0 ? mirage::ScalarType::nvfp4_packed :
                kind == 1 ? mirage::ScalarType::uint8 : mirage::ScalarType::fp32,
            kind < 2 ? 2U : 1U,
            {kind < 2 ? (w2 ? 5120 : 2304) : 1,
             kind == 0 ? (w2 ? 1152 : 5120) : kind == 1 ? (w2 ? 144 : 320) : 0,
             0, 0},
            {kind == 0 ? (w2 ? 1152 : 5120) : kind == 1 ? (w2 ? 144 : 320) : 1,
             kind < 2 ? 1 : 0, 0, 0}};
  }
  static mirage::PackageKernelDescriptor descriptor{};
  descriptor = {"deepseek_v41.nvfp4_routed_expert.v1", "sm_121",
                "nvfp4-e2m1-e4m3-group16-w4a4-v1", layout.slot_bytes,
                layout.scratch_bytes, views, 12, layout.alignment,
                layout.workspace_max_tokens};
  return descriptor;
}
}  // namespace mirage::experiments::deepseek_v41::dual_node
