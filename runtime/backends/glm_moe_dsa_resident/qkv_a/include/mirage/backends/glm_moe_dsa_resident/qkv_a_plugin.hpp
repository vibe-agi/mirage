#pragma once

#include "mirage/kernel_plugin.hpp"

#include <memory>

namespace mirage::backends::glm_moe_dsa_resident {

// create requires this owned CUDA context to be current and preloads all native
// functions. The instance is immutable; every launch supplies its own buffers
// and stream. The caller must drain submitted work before destroying the instance
// or releasing any launch buffer, including after a partially submitted failure.
struct QkvAActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
};

[[nodiscard]] const ResidentKernelPluginV1& qkv_a_plugin() noexcept;

}  // namespace mirage::backends::glm_moe_dsa_resident
