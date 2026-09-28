#pragma once

#include "mirage/kernel_plugin.hpp"

#include <memory>

namespace mirage::backends::glm_moe_dsa_resident {

struct NormActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
};

// Private BF16 M=1..5/H=6144, epsilon=1e-5, sm_121 implementation. create requires
// this owned CUDA context to be current and prepares every native kernel.
// The immutable instance is shared by nodes/sessions; all mutable state belongs
// to the launch. Runtime drains every stream before destroy/context retirement.
[[nodiscard]] const ResidentKernelPluginV1& norm_plugin() noexcept;

}  // namespace mirage::backends::glm_moe_dsa_resident
