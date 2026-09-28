#pragma once

#include "mirage/kernel_plugin.hpp"
#include "prefix3_resource_trace_limits.hpp"
#include <nlohmann/json_fwd.hpp>
#include <memory>

namespace mirage::experiments::prefix3_resources {

// Deliberately bounded acceptance executable, not runtime telemetry. Sizes
// come from the admitted PackageRuntime pool, before the first Session step.
// Must outlive every Runtime, Plugin, stream and context it observes.
class Audit final {
 public:
  explicit Audit(TraceSchedule schedule = {1, 2, 1});
  ~Audit();
  Audit(const Audit&) = delete;
  Audit& operator=(const Audit&) = delete;
  bool begin_step(unsigned lifecycle, unsigned replay, unsigned position) noexcept;
  bool end_step() noexcept;
  RoutedExpertKernelBinding observe(RoutedExpertKernelBinding binding);
  // Called after all native owners retire. Detaches before allocating JSON.
  nlohmann::json finish();
 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace mirage::experiments::prefix3_resources
