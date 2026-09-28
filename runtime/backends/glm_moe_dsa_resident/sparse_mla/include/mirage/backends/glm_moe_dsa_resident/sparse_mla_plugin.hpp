#pragma once

#include "mirage/kernel_plugin.hpp"
#include <memory>

namespace mirage::backends::glm_moe_dsa_resident {

// Bounded GLM_NSA, 64 heads/TopK=2048/page64 on GB10. Descriptor profiles:
// C1 has two linear physical pages and positions [0,128); C2 has 33 pages and
// positions [0,2112). C2 native numerical/memory acceptance is a separate gate.
// request.position is the first absolute position, with 1 <= tokens <= capacity.
// Each active row has min(position+row+1,2048) unique, ascending causal IDs, then
// -1 padding. Before TopK saturation these cover the entire causal prefix;
// afterwards they must be the authentic selector's TopK subset. No remapping.
// Device IDs are not read back to CPU. Inactive capacity rows are not consumed
// or written; caller buffers still cover the complete descriptor capacity.
// Runtime supplies/drains every borrowed buffer and stream before destruction.
struct SparseMlaActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
};

[[nodiscard]] const ResidentKernelPluginV1& sparse_mla_plugin() noexcept;

}  // namespace mirage::backends::glm_moe_dsa_resident
