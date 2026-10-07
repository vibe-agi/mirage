#pragma once

#include "mirage/backends/deepseek_v41_ffn/expert_backend.hpp"
#include "mirage/kernel_plugin.hpp"

#include <array>
#include <cstddef>
#include <string_view>

namespace mirage::experiments::deepseek_v41::dual_node {

struct Nvfp4KernelLayout final {
  std::size_t slot_bytes{};
  std::size_t scratch_bytes{};
  std::size_t alignment{};
  std::size_t workspace_max_tokens{16};
  std::array<std::size_t, 3> projection_offsets{};
  std::array<std::size_t, 3> projection_weight_bytes{};
  std::array<std::size_t, 3> projection_scale_bytes{};
};

// The returned descriptor owns no input memory.  The layout and its backing
// strings/views must outlive the descriptor and package activation call.
[[nodiscard]] mirage::PackageKernelDescriptor
nvfp4_package_descriptor(const Nvfp4KernelLayout& layout);

}  // namespace mirage::experiments::deepseek_v41::dual_node
