#pragma once

#include "mirage/kernel_plugin.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <nlohmann/json_fwd.hpp>

namespace mirage::experiments::full_target_runtime {

// Private F6 acceptance observation, not Model/Plan/Plugin ABI or telemetry.
// The caller authenticates Plan bytes and supplies a finite generation budget.
// Construct before native owners; finish only after all of them have retired.
// Observed direct calls exclude CUDA/cuBLAS/shared-library internal allocations.
class ResourceAudit final {
 public:
  ResourceAudit(const nlohmann::json& authenticated_plan, std::size_t maximum_forwards);
  ~ResourceAudit();
  ResourceAudit(const ResourceAudit&) = delete;
  ResourceAudit& operator=(const ResourceAudit&) = delete;

  bool begin_forward(std::size_t replay, std::uint64_t position) noexcept;
  bool end_forward() noexcept;
  mirage::RoutedExpertKernelBinding observe(mirage::RoutedExpertKernelBinding binding);
  nlohmann::json finish();

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace mirage::experiments::full_target_runtime
