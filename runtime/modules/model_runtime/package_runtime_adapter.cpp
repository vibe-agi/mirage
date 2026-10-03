#include "package_runtime_adapter.hpp"
#include "local_routed_dispatch.hpp"

#include <exception>
#ifdef MIRAGE_EXPERIMENT_STORE_AUDIT
#include "experimental/package_runtime_observation.hpp"
#include <limits>
#endif
#include <utility>

namespace mirage::model_runtime_candidate {

ExpertStoreError translate_package_runtime_error(const RuntimeError& error) {
  ExpertStoreErrorCode code = ExpertStoreErrorCode::launch_failure;
  switch (error.code()) {
    case RuntimeErrorCode::invalid_manifest:
    case RuntimeErrorCode::invalid_package:
    case RuntimeErrorCode::stale_binding:
    case RuntimeErrorCode::incompatible_package:
    case RuntimeErrorCode::unsupported_kernel:
    case RuntimeErrorCode::unsupported_io:
      code = ExpertStoreErrorCode::unsupported_contract;
      break;
    case RuntimeErrorCode::resource_exhausted:
      code = ExpertStoreErrorCode::resource_exhausted;
      break;
    case RuntimeErrorCode::unavailable_expert:
      code = ExpertStoreErrorCode::unavailable_expert;
      break;
    case RuntimeErrorCode::io_failure:
      code = ExpertStoreErrorCode::io_failure;
      break;
    case RuntimeErrorCode::kernel_launch_failure:
      code = ExpertStoreErrorCode::launch_failure;
      break;
    case RuntimeErrorCode::stale_completion:
      code = ExpertStoreErrorCode::stale_generation;
      break;
    case RuntimeErrorCode::shutting_down:
      code = ExpertStoreErrorCode::shutting_down;
      break;
  }
  return ExpertStoreError(code, error.what());
}

PackageRuntimeExpertStore::PackageRuntimeExpertStore(
    std::unique_ptr<PackageRuntime> runtime,
    const std::size_t session_capacity)
    : runtime_(std::move(runtime)),
      leases_(session_capacity) {
  if (runtime_ == nullptr || session_capacity == 0) {
    throw ExpertStoreError(ExpertStoreErrorCode::resource_exhausted,
                           "PackageRuntime Expert-store contract is invalid");
  }
  const auto source = runtime_->contract();
  kernel_id_ = source.kernel_id;
  target_sm_ = source.target_sm;
  quantization_id_ = source.quantization_id;
  block_alignment_ = source.block_alignment;
  block_bytes_ = source.block_bytes;
  workspace_bytes_per_token_ = source.workspace_bytes_per_token;
  workspace_max_tokens_ = source.workspace_max_tokens;
  supports_routed_launch_ = source.supports_routed_launch;
  if (kernel_id_.empty() || target_sm_.empty() || quantization_id_.empty() ||
      block_alignment_ == 0 || block_bytes_ == 0 ||
      workspace_max_tokens_ == 0 || !supports_routed_launch_ ||
      runtime_->snapshot().demand_slots < session_capacity) {
    throw ExpertStoreError(ExpertStoreErrorCode::unsupported_contract,
                           "PackageRuntime does not expose a complete routed contract");
  }
#ifdef MIRAGE_EXPERIMENT_STORE_AUDIT
  if (!experiment::observe_store(experiment::StoreObservation::created, this,
          std::numeric_limits<std::size_t>::max(), *runtime_, nullptr)) {
    throw ExpertStoreError(ExpertStoreErrorCode::resource_exhausted,
                           "Private Store observation could not admit activation");
  }
#endif
  // The pool is in service from here: its prewarm (if any) runs
  // asynchronously behind demand reads. Services that need it after NCCL
  // init (design 3.2) activate the Model Package after the communicator.
  try {
    runtime_->start_prewarm();
  } catch (const RuntimeError& error) {
    throw translate_package_runtime_error(error);
  }
}

PackageRuntimeExpertStore::~PackageRuntimeExpertStore() { shutdown(); }

ExpertStoreContract PackageRuntimeExpertStore::contract() const noexcept {
  return ExpertStoreContract{kernel_id_,
                             target_sm_,
                             quantization_id_,
                             block_alignment_,
                             block_bytes_,
                             workspace_bytes_per_token_,
                             workspace_max_tokens_,
                             leases_.size(),
                             supports_routed_launch_};
}

void PackageRuntimeExpertStore::validate_routed_node(
    const ResidentNodeDescriptorV1& node,
    const RoutedDomainDescriptorV1& domain) const {
  try {
    runtime_->validate_routed_node(node, domain);
  } catch (const RuntimeError& error) {
    throw translate_package_runtime_error(error);
  }
}

void PackageRuntimeExpertStore::dispatch_routed(
    const std::size_t session_slot, const RoutedDispatch& request,
    const std::atomic_bool& cancelled) {
  dispatch_local_routed(*this, session_slot, request, cancelled);
}

void PackageRuntimeExpertStore::acquire(
    const std::size_t session_slot, const std::span<const ExpertKey> demand,
    const std::atomic_bool& cancelled) {
  acquire(session_slot, demand, demand.size(), cancelled);
}

void PackageRuntimeExpertStore::acquire(
    const std::size_t session_slot, const std::span<const ExpertKey> demand,
    const std::size_t required, const std::atomic_bool& cancelled) {
  if (session_slot >= leases_.size()) {
    throw ExpertStoreError(ExpertStoreErrorCode::resource_exhausted,
                           "PackageRuntime session slot is out of range");
  }
  if (cancelled.load(std::memory_order_acquire)) {
    throw ExpertStoreError(ExpertStoreErrorCode::cancelled,
                           "Expert acquisition was cancelled");
  }
  if (!leases_[session_slot].empty()) {
    throw ExpertStoreError(ExpertStoreErrorCode::resource_exhausted,
                           "PackageRuntime session already owns a Lease Set");
  }
  try {
    leases_[session_slot] = required >= demand.size()
                                ? runtime_->acquire_set(demand)
                                : runtime_->acquire_set(demand, required);
  } catch (const RuntimeError& error) {
    throw translate_package_runtime_error(error);
  }
#ifdef MIRAGE_EXPERIMENT_STORE_AUDIT
  if (!experiment::observe_store(experiment::StoreObservation::acquired, this,
                                 session_slot, *runtime_, &leases_[session_slot])) {
    // The observation is not allowed to strand a real acquired Lease, even
    // when its bounded sink is full. Never proceed to launch on this path.
    release(session_slot);
    throw ExpertStoreError(ExpertStoreErrorCode::resource_exhausted,
                           "Private Store observation failed after acquisition");
  }
#endif
  // PackageRuntime v1 has no interruptible acquire. Cancellation can therefore
  // be observed before and after the blocking fault, but not while I/O waits.
  if (cancelled.load(std::memory_order_acquire)) {
    release(session_slot);
    throw ExpertStoreError(ExpertStoreErrorCode::cancelled,
                           "Expert acquisition completed after cancellation");
  }
}

std::span<const LeasedExpert> PackageRuntimeExpertStore::experts(
    const std::size_t session_slot) const noexcept {
  return session_slot >= leases_.size() ? std::span<const LeasedExpert>{}
                                        : leases_[session_slot].experts();
}

void PackageRuntimeExpertStore::launch_routed(
    const std::size_t session_slot, const RoutedExpertLaunchV1& launch) {
  if (session_slot >= leases_.size()) {
    throw ExpertStoreError(ExpertStoreErrorCode::resource_exhausted,
                           "PackageRuntime session slot is out of range");
  }
  try {
    leases_[session_slot].launch_routed(launch);
  } catch (const RuntimeError& error) {
    throw translate_package_runtime_error(error);
  }
}

void PackageRuntimeExpertStore::release(
    const std::size_t session_slot) noexcept {
  if (session_slot >= leases_.size() || leases_[session_slot].empty()) return;
  try {
#ifdef MIRAGE_EXPERIMENT_STORE_AUDIT
    // A sticky observation failure rejects this experiment but must never
    // prevent real release. Copy metrics/spans before release clears them.
    static_cast<void>(experiment::observe_store(
        experiment::StoreObservation::before_release, this, session_slot,
        *runtime_, &leases_[session_slot]));
#endif
    leases_[session_slot].release();
#ifdef MIRAGE_EXPERIMENT_STORE_AUDIT
    static_cast<void>(experiment::observe_store(
        experiment::StoreObservation::released, this, session_slot,
        *runtime_, &leases_[session_slot]));
#endif
  } catch (...) {
    // A failed release would permit a pinned page to outlive the ModelSession.
    // Existing ExpertLeaseSet uses the same terminate-on-destructor invariant.
    std::terminate();
  }
}

void PackageRuntimeExpertStore::shutdown() noexcept {
  if (runtime_ != nullptr) runtime_->shutdown();
}

}  // namespace mirage::model_runtime_candidate
