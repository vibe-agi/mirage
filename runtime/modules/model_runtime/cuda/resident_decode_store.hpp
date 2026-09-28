#pragma once

#include "activated_model.hpp"
#include "runtime_ports.hpp"

#include <cstddef>
#include <memory>
#include <span>

namespace mirage::model_runtime_candidate::cuda {

struct ResidentDecodeStoreContext {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
};

// Activation-time known-payload reservation for this adapter: its owned state,
// status words, temporary descriptors, PackageRuntime validation-receipt
// payloads, fallback ownership and every selected Window's additional budget.
// Checked arithmetic; no CUDA call, allocation or Plan borrow is retained.
// This is not a full allocator/shared_ptr-control-block/CUDA-context UMA ledger.
[[nodiscard]] std::size_t resident_decode_store_allocation_bound(
    const PlanSpec& plan, std::size_t pool_index,
    std::span<const std::size_t> domain_indices,
    std::size_t per_window_additional_bytes);

// Receives the already-admitted real pool and typed Plan at the existing
// ExpertStoreFactory seam. All this pool's routed nodes are validated before
// preparing any Window. Selection is by Plan.routed_domains index; duplicates
// and foreign-pool selections are rejected. Requires one demand slot per Window
// plus plan.max_sessions for normal fallback. No model/geometry specialization.
//
// Caller keeps the owned context current for preparation and dispatch. Each
// session is serialized by ModelRuntime; begin_step follows completion/quiesce
// of its previous step. Only selected T=1 calls take the Window path. Every
// false try leaves the stream unchanged. A first Window dispatch clears that
// session's preallocated device status once on the same stream; later Windows
// and fallback release never clear it. complete_step may observe a step more
// than once, but only after actual stream completion; it rejects sticky failure.
// Caller drains all borrowed streams before releasing the returned store.
[[nodiscard]] std::shared_ptr<ExpertStorePort> make_resident_decode_store(
    std::unique_ptr<PackageRuntime> runtime, const PlanSpec& plan,
    std::size_t pool_index, std::span<const std::size_t> domain_indices,
    std::size_t per_window_additional_bytes, ResidentDecodeStoreContext context);

}  // namespace mirage::model_runtime_candidate::cuda
