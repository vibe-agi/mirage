#pragma once

// Private acceptance-build seam, not part of Package/Plan/Plugin v1. Only a
// separately compiled adapter object defines MIRAGE_EXPERIMENT_STORE_AUDIT.
// Ordinary Runtime builds neither reference nor call this function.
#include "mirage/package_runtime.hpp"

namespace mirage::model_runtime_candidate::experiment {

enum class StoreObservation : unsigned char {
  created,
  acquired,
  before_release,
  released,
};

// The experiment supplies a noexcept, allocation-free, sticky-failure sink.
// Borrowed Runtime/Lease data must be copied immediately into bounded storage;
// nothing here extends the lifetime of an owner or Lease. A false result after
// acquisition must retire that Lease and prevent launch. A false result during
// release must NOT suppress actual cleanup; the sink rejects final acceptance.
[[nodiscard]] bool observe_store(StoreObservation stage, const void* store,
                                 std::size_t session_slot,
                                 const PackageRuntime& runtime,
                                 const ExpertLeaseSet* lease) noexcept;

}  // namespace mirage::model_runtime_candidate::experiment
