#pragma once

#include "mirage/kernel_plugin.hpp"

#include <memory>

namespace mirage::backends::glm_moe_dsa_resident {

// Private measured-M1 dense FFN backend, retaining the existing public v1 seam.
// Runtime owns and drains the borrowed stream/storage before instance retirement.
// Candidate five-launch workspace (256-byte alignment), pending native validation:
// hidden FP8 [0,6144), SF [6144,6336), gate/up BF16 [6400,55552),
// activation BF16 [55552,80128), activation FP8 [80128,92416),
// activation SF [92416,92800), total reserved 92928 bytes.
// This layout is not an approved Adapter budget until Main's numerical/memory gate.
struct DenseFfnActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
};

[[nodiscard]] const ResidentKernelPluginV1& dense_ffn_plugin() noexcept;

}  // namespace mirage::backends::glm_moe_dsa_resident
