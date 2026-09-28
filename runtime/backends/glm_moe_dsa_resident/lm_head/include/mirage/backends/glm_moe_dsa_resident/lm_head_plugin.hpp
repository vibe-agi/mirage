#pragma once

#include "mirage/kernel_plugin.hpp"

#include <memory>

namespace mirage::backends::glm_moe_dsa_resident {

// Private native backend input, not a new public Plugin ABI. The caller owns
// the CUDA context through the last instance and submitted stream completion.
struct LmHeadActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
};

// Candidate for the measured BF16 [1,6144] x [154880,6144] head. The 32 MiB
// workspace reproduces the original provider's supplied budget; it is not an
// assertion of an algorithm minimum. Native qualification is still required.
[[nodiscard]] const ResidentKernelPluginV1& lm_head_plugin() noexcept;

}  // namespace mirage::backends::glm_moe_dsa_resident
