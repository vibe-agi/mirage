#pragma once

#include "glm_pilot_kernels.cuh"
#include "mirage/kernel_plugin.hpp"

#include <cstring>

namespace mirage::experiments::glm5_next {

inline constexpr char expert_kernel_id[] =
    "glm5-next-fp8-block128-swiglu-w8a8-pilot-v1";

inline bool validate_expert_descriptor(const PackageKernelDescriptor* descriptor,
                                       const char** reason) {
  if (descriptor == nullptr || descriptor->kernel_id == nullptr ||
      std::strcmp(descriptor->kernel_id, expert_kernel_id) != 0) {
    if (reason != nullptr) *reason = "kernel ID differs";
    return false;
  }
  if (descriptor->target_sm == nullptr ||
      std::strcmp(descriptor->target_sm, "sm_121") != 0) {
    if (reason != nullptr) *reason = "target SM differs";
    return false;
  }
  if (descriptor->quantization_id == nullptr ||
      std::strcmp(descriptor->quantization_id,
                  "fp8-e4m3-block128-dynamic-w8a8") != 0) {
    if (reason != nullptr) *reason = "quantization contract differs";
    return false;
  }
  if (descriptor->slot_bytes != expert_stored_bytes ||
      descriptor->workspace_bytes_per_token != w8a8_workspace_bytes ||
      descriptor->view_count != 4 || descriptor->views == nullptr) {
    if (reason != nullptr) *reason = "slot/workspace/view count differs";
    return false;
  }
  constexpr std::size_t offsets[] = {
      w13_offset,
      w2_offset,
      w13_scale_offset,
      w2_scale_offset,
  };
  constexpr std::size_t bytes[] = {
      w2_offset - w13_offset,
      w13_scale_offset - w2_offset,
      w2_scale_offset - w13_scale_offset,
      expert_useful_bytes - w2_scale_offset,
  };
  constexpr const char* roles[] = {
      "w13_weight",
      "w2_weight",
      "w13_weight_scale_inv",
      "w2_weight_scale_inv",
  };
  constexpr ScalarType dtypes[] = {
      ScalarType::fp8_e4m3,
      ScalarType::fp8_e4m3,
      ScalarType::fp32,
      ScalarType::fp32,
  };
  constexpr std::int64_t shapes[][2] = {
      {static_cast<std::int64_t>(2 * intermediate),
       static_cast<std::int64_t>(hidden)},
      {static_cast<std::int64_t>(hidden),
       static_cast<std::int64_t>(intermediate)},
      {32, 32},
      {32, 16},
  };
  for (std::size_t index = 0; index < 4; ++index) {
    const auto& view = descriptor->views[index];
    if (view.role == nullptr || std::strcmp(view.role, roles[index]) != 0 ||
        view.offset != offsets[index] || view.bytes != bytes[index] ||
        view.dtype != dtypes[index] || view.rank != 2 ||
        view.shape[0] != shapes[index][0] ||
        view.shape[1] != shapes[index][1]) {
      if (reason != nullptr) *reason = "operand view differs";
      return false;
    }
  }
  return true;
}

inline std::int32_t launch_expert_plugin(const ExpertLaunch* launch) {
  if (launch == nullptr || launch->page_table == nullptr ||
      launch->input == nullptr || launch->output == nullptr ||
      launch->workspace == nullptr || launch->tokens != 1) {
    return 1;
  }
  const auto* pages =
      static_cast<const DevicePageEntry*>(launch->page_table);
  launch_expert_w8a8(
      pages + launch->page_index, launch->expected_generation,
      static_cast<const float*>(launch->input), launch->workspace,
      static_cast<float*>(launch->output),
      static_cast<cudaStream_t>(launch->stream));
  return 0;
}

inline const KernelPluginV1& kernel_plugin() {
  static const KernelPluginV1 plugin{
      kernel_plugin_abi_v1,
      "glm5-next-pilot",
      expert_kernel_id,
      nullptr,
      validate_expert_descriptor,
      nullptr,
      launch_expert_plugin,
      nullptr,
  };
  return plugin;
}

}  // namespace mirage::experiments::glm5_next
