#pragma once

#include "mirage/kernel_plugin.hpp"

#include <memory>

namespace mirage::backends::glm_moe_dsa_resident {

struct RouterActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
};

// Available only from the CUDA-enabled private target. The descriptor and its
// callbacks are immutable and retain no process-global activation state.
// create copies the context owner and requires expected_context to be current;
// launch rejects a different current context before submitting any work. The
// caller keeps streams/buffers in that context and drains them before destroy.
[[nodiscard]] const ResidentKernelPluginV1& resident_plugin() noexcept;

}  // namespace mirage::backends::glm_moe_dsa_resident
