#pragma once

#include "mirage/kernel_plugin.hpp"

#include <memory>

namespace mirage::backends::glm_moe_dsa_resident {

// Activation-only owner, following the existing Resident Plugin lifecycle.
// Full capacity is 1/2 with 128/2112 RoPE rows; shared remains capacity 1/128 rows.
// Active INT64 device positions are ResidentLaunchV1::position+i; the Plugin
// does not read device values back to CPU. create preloads every selected
// descriptor variant; launch may not load an unselected variant on demand.
// Variant/position numerical qualification remains separate from host admission.
struct QueryRopeActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
};

[[nodiscard]] const ResidentKernelPluginV1& query_rope_plugin() noexcept;

}  // namespace mirage::backends::glm_moe_dsa_resident
