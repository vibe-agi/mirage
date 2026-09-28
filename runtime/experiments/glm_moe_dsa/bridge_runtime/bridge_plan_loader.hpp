#pragma once

#include "model_runtime.hpp"

#include <filesystem>
#include <span>
#include <string_view>

namespace mirage::experiments::glm_moe_dsa::bridge_runtime {

struct ResidentBindingV1 {
  std::string_view view_id;
  std::size_t offset;
};

// Offline/activation seam only: load one bounded, content-addressed extraction
// from extract_bridge_plan.py. The caller must authenticate the Resident image
// and derive physical offsets from its verified index. No source Model Plan,
// checkpoint, route override, or native Plugin is parsed/created during run().
// Both expected digests come from the reviewed extraction receipt, never from
// untrusted values inside the artifact. External state fixtures are rejected
// until Main supplies an explicit state-transfer contract.
[[nodiscard]] model_runtime_candidate::ActivatedModel load_bridge_plan(
    const std::filesystem::path& artifact,
    std::string_view expected_artifact_sha256,
    std::string_view expected_source_plan_sha256,
    model_runtime_candidate::ResidentImage resident,
    std::span<const ResidentBindingV1> bindings);

}  // namespace mirage::experiments::glm_moe_dsa::bridge_runtime
