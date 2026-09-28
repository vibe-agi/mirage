#pragma once

#include "mirage/kernel_plugin.hpp"
#include <nlohmann/json_fwd.hpp>

namespace mirage::experiments::full_target_runtime {
// Private F4 probe, not ModelRuntime admission. Caller authenticates the raw
// compiler Plan and its full graph/provenance before invoking this function.
// No Resident index/hash is fabricated: offsets are the Builder's planned
// 4096-byte per-view placement. No create, launch, or weight read occurs.
// Ordinary nodes cross the supplied Registry's real validate callback; routed
// nodes use the production model + AOT static validators without an instance.
// Invalid marshalling input throws; provider rejections remain per-node rows.
[[nodiscard]] nlohmann::json preflight_descriptors(
    const nlohmann::json& plan, const KernelRegistry& registry);
}  // namespace mirage::experiments::full_target_runtime
