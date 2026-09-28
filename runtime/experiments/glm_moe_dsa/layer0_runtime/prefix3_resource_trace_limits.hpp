#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace mirage::experiments::prefix3_resources {

struct TraceSchedule {
  std::size_t lifecycles, replays, positions;
};

struct TraceLimits {
  std::size_t steps, stores, launches, lease_entries, reads, closed_fds;
};

inline TraceLimits trace_limits(TraceSchedule schedule, std::size_t arena_slots,
                                std::size_t open_files) {
  if (!schedule.lifecycles || !schedule.replays || !schedule.positions || !arena_slots || !open_files)
    throw std::invalid_argument("trace schedule and actual pool dimensions must be nonzero");
  const auto multiply = [](std::size_t left, std::size_t right) {
    if (left > std::numeric_limits<std::size_t>::max() / right)
      throw std::overflow_error("trace observation count overflows size_t");
    return left * right;
  };
  const auto steps = multiply(multiply(schedule.lifecycles, schedule.replays), schedule.positions);
  const auto step_stores = multiply(steps, 3);
  if (step_stores == std::numeric_limits<std::size_t>::max())
    throw std::overflow_error("trace created Store entry overflows size_t");
  // Four pread calls per possible fault is only this observer's capacity.
  // More real retries must reject the trace, never be truncated or deemed impossible.
  const auto reads = multiply(multiply(steps, arena_slots), 4);
  return {steps, 1 + step_stores, steps, arena_slots, reads, open_files};
}

inline bool matches_step(TraceSchedule schedule, std::size_t completed_steps,
                         unsigned lifecycle, unsigned replay, unsigned position) noexcept {
  if (!schedule.lifecycles || !schedule.replays || !schedule.positions ||
      schedule.lifecycles > std::numeric_limits<std::size_t>::max() / schedule.replays / schedule.positions)
    return false;
  if (lifecycle >= schedule.lifecycles || replay >= schedule.replays || position >= schedule.positions)
    return false;
  const auto completed_replays = completed_steps / schedule.positions;
  return completed_steps % schedule.positions == position &&
         completed_replays % schedule.replays == replay &&
         completed_replays / schedule.replays == lifecycle;
}

}  // namespace mirage::experiments::prefix3_resources
