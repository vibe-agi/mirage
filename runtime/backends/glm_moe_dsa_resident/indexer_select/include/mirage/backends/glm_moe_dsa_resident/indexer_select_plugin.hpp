#pragma once

#include "mirage/kernel_plugin.hpp"

#include <memory>

namespace mirage::backends::glm_moe_dsa_resident {

// Private backend input only. Immutable native modules are loaded
// and their entry ABIs checked before create publishes an instance.
struct IndexerSelectActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
};

// Existing v1 sparse_indexer_topk node: C1 has 128 positions / two physical
// pages; C2 has 2112 positions / 33 pages and admits T=1/2 active query rows.
// The caller
// supplies the current full-indexer query and complete causal cache through
// position; context length is position+1, not the M1 query count. Original
// scheduler -> logits -> TopK; C2 also applies the frozen canonical index
// ordering before attention. No CPU readback or shared-indexer admission.
// Workspace is 4,608/25,344 bytes / 256-byte alignment. Qualification of the composed
// native path (including all intermediate bytes) remains mandatory. This does
// not claim the N>K or nonzero-position acceptance gates.
[[nodiscard]] const ResidentKernelPluginV1& indexer_select_plugin() noexcept;

}  // namespace mirage::backends::glm_moe_dsa_resident
