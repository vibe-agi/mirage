#pragma once

#include "fixed_routed_expert_contract.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace mirage::experiments::glm_moe_dsa {

struct CudaExecutionResult {
  std::vector<std::uint16_t> output_bf16;
  std::string plugin_id;
  std::string cuda_device;
  int compute_capability_major;
  int compute_capability_minor;
  int cuda_driver_version;
  int cuda_runtime_version;
  float launch_milliseconds;
  std::uint64_t free_bytes_before_launch;
  std::uint64_t free_bytes_after_launch;
  std::uint64_t total_device_bytes;
};

// Materializes the already-final CUDA Blocks and all buffers before invoking
// RoutedExpertKernelPluginV1::launch. The launch interval contains no Mirage
// allocation, file I/O, weight transformation, repack, Python, or JIT.
[[nodiscard]] CudaExecutionResult run_fixed_routed_expert_cuda(
    const PackageSelection& selection, const FixedInputPayload& input);

}  // namespace mirage::experiments::glm_moe_dsa
