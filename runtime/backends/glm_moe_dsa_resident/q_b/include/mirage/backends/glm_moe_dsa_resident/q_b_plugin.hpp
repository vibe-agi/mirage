#pragma once

#include "mirage/kernel_plugin.hpp"

#include <memory>

namespace mirage::backends::glm_moe_dsa_resident {

// create requires this owned SM121/48-SM CUDA context to be current and loads
// every AOT function before publication. Each launch supplies its own stream,
// output and complete 64-byte TMA input-scale footprint within workspace.
// Runtime must drain all submitted work before destroying the instance or
// releasing any borrowed buffer, including after partial submission failure.
struct QbActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
};

[[nodiscard]] const ResidentKernelPluginV1& q_b_plugin() noexcept;

}  // namespace mirage::backends::glm_moe_dsa_resident
