// Pure host sizing/coordinate contract. No I/O or CUDA execution claim.
#include "prefix3_resource_trace_limits.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace r = mirage::experiments::prefix3_resources;
namespace {
void require(bool condition, const char* message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message);
    std::exit(1);
  }
}

template<class Exception, class Operation>
void rejects(Operation operation, const char* message) {
  try { operation(); }
  catch (const Exception&) { return; }
  catch (...) { require(false, "wrong rejection exception type"); }
  require(false, message);
}

void p0_reset_uses_actual_pool_limits() {
  const auto limits = r::trace_limits({1, 2, 1}, 16, 1);
  require(limits.steps == 2 && limits.stores == 7 && limits.launches == 2 &&
              limits.lease_entries == 16 && limits.reads == 128 && limits.closed_fds == 1,
          "p0/reset literal observation limits differ");
}

void every_zero_schedule_or_pool_dimension_is_rejected() {
  for (const auto schedule : {r::TraceSchedule{0, 2, 65}, r::TraceSchedule{2, 0, 65},
                             r::TraceSchedule{2, 2, 0}}) {
    rejects<std::invalid_argument>([&] { static_cast<void>(r::trace_limits(schedule, 16, 1)); },
                                   "zero schedule dimension accepted");
  }
  rejects<std::invalid_argument>([] { static_cast<void>(r::trace_limits({2, 2, 65}, 0, 1)); },
                                 "zero Arena slots accepted");
  rejects<std::invalid_argument>([] { static_cast<void>(r::trace_limits({2, 2, 65}, 16, 0)); },
                                 "zero open files accepted");
}

void schedule_multiplication_overflow_is_rejected_at_either_product() {
  constexpr auto maximum = std::numeric_limits<std::size_t>::max();
  for (const auto schedule : {r::TraceSchedule{maximum, 2, 1},
                             r::TraceSchedule{2, 1, maximum / 2 + 1}}) {
    rejects<std::overflow_error>([&] { static_cast<void>(r::trace_limits(schedule, 1, 1)); },
                                "overflowing schedule product accepted");
  }
}

void store_count_rejects_both_product_and_root_entry_overflow() {
  constexpr auto maximum = std::numeric_limits<std::size_t>::max();
  rejects<std::overflow_error>([&] { static_cast<void>(r::trace_limits({maximum / 3 + 1, 1, 1}, 1, 1)); },
                              "three-per-step Store count overflow accepted");
  if constexpr (maximum % 3 == 0) {
    rejects<std::overflow_error>([&] { static_cast<void>(r::trace_limits({maximum / 3, 1, 1}, 1, 1)); },
                                "initial created Store entry overflow accepted");
  }
}

void read_budget_rejects_arena_product_and_four_attempt_overflow() {
  constexpr auto maximum = std::numeric_limits<std::size_t>::max();
  rejects<std::overflow_error>([&] { static_cast<void>(r::trace_limits({2, 1, 1}, maximum / 2 + 1, 1)); },
                              "step/Arena read count overflow accepted");
  rejects<std::overflow_error>([&] { static_cast<void>(r::trace_limits({1, 1, 1}, maximum / 4 + 1, 1)); },
                              "four-attempt observation budget overflow accepted");
}

void full_and_unrelated_schedules_preserve_the_actual_pool_dimensions() {
  const auto sequence = r::trace_limits({2, 2, 65}, 16, 1);
  require(sequence.steps == 260 && sequence.stores == 781 && sequence.launches == 260 &&
              sequence.lease_entries == 16 && sequence.reads == 16640 && sequence.closed_fds == 1,
          "complete sequence literal counts differ");
  const auto other = r::trace_limits({3, 2, 5}, 7, 9);
  require(other.steps == 30 && other.stores == 91 && other.launches == 30 &&
              other.lease_entries == 7 && other.reads == 840 && other.closed_fds == 9,
          "observation sizing hardcodes one schedule or pool");
}

void representable_boundary_counts_are_not_rejected_or_clamped() {
  constexpr auto maximum = std::numeric_limits<std::size_t>::max();
  const auto arena = r::trace_limits({1, 1, 1}, maximum / 4, maximum);
  require(arena.steps == 1 && arena.stores == 4 && arena.launches == 1 &&
              arena.lease_entries == maximum / 4 && arena.reads == maximum - 3 && arena.closed_fds == maximum,
          "largest representable single-step counts were clamped");
  const auto schedule = r::trace_limits({maximum / 4, 1, 1}, 1, 1);
  require(schedule.steps == maximum / 4 && schedule.launches == maximum / 4 &&
              schedule.reads == maximum - 3 && schedule.lease_entries == 1 && schedule.closed_fds == 1,
          "largest representable read-budget schedule was rejected or wrapped");
}

void coordinates_follow_the_literal_lexicographic_sequence() {
  constexpr std::array<std::array<unsigned, 3>, 12> expected{{
      {0, 0, 0}, {0, 0, 1}, {0, 0, 2}, {0, 1, 0}, {0, 1, 1}, {0, 1, 2},
      {1, 0, 0}, {1, 0, 1}, {1, 0, 2}, {1, 1, 0}, {1, 1, 1}, {1, 1, 2}}};
  for (std::size_t step = 0; step < expected.size(); ++step) {
    const auto& coordinate = expected[step];
    require(r::matches_step({2, 2, 3}, step, coordinate[0], coordinate[1], coordinate[2]),
            "literal lexicographic coordinate rejected");
  }
  require(r::matches_step({2, 2, 65}, 64, 0, 0, 64) &&
              r::matches_step({2, 2, 65}, 65, 0, 1, 0) &&
              r::matches_step({2, 2, 65}, 130, 1, 0, 0) &&
              r::matches_step({2, 2, 65}, 259, 1, 1, 64),
          "actual sequence boundary coordinate rejected");
}

void zero_finished_stale_future_and_out_of_range_coordinates_are_rejected() {
  static_assert(noexcept(r::matches_step({}, 0, 0, 0, 0)));
  for (const auto schedule : {r::TraceSchedule{0, 2, 3}, r::TraceSchedule{2, 0, 3},
                             r::TraceSchedule{2, 2, 0}})
    require(!r::matches_step(schedule, 0, 0, 0, 0), "zero-dimensional coordinate accepted");
  require(!r::matches_step({2, 2, 3}, 3, 0, 0, 3), "position overflow aliases next replay");
  require(!r::matches_step({2, 2, 3}, 6, 0, 2, 0), "replay overflow aliases next lifecycle");
  require(!r::matches_step({2, 2, 3}, 12, 2, 0, 0), "completed schedule accepts another lifecycle");
  require(!r::matches_step({2, 2, 3}, 12, 0, 0, 0), "completed schedule wraps back to origin");
  require(!r::matches_step({2, 2, 65}, 65, 0, 0, 64), "stale previous position accepted");
  require(!r::matches_step({2, 2, 65}, 64, 0, 1, 0), "future replay accepted early");
  require(!r::matches_step({2, 2, 65}, 130, 0, 1, 0), "previous lifecycle accepted");
  require(!r::matches_step({2, 2, 65}, 260, 1, 1, 64), "last position can be repeated after completion");
}

void extreme_coordinates_do_not_overflow_or_narrow_to_unsigned() {
  constexpr auto maximum = std::numeric_limits<std::size_t>::max();
  for (const auto schedule : {r::TraceSchedule{maximum, 2, 1},
                             r::TraceSchedule{2, 1, maximum / 2 + 1},
                             r::TraceSchedule{1, maximum, 2},
                             r::TraceSchedule{maximum, maximum, maximum}})
    require(!r::matches_step(schedule, 0, 0, 0, 0), "unrepresentable schedule accepted");
  require(r::matches_step({1, 1, maximum}, 0, 0, 0, 0), "representable huge dimension rejected");
  require(!r::matches_step({1, 1, 1}, maximum, 0, 0, 0), "huge completion count wraps to origin");
  if constexpr (maximum > std::numeric_limits<unsigned>::max()) {
    constexpr auto coordinate = std::numeric_limits<unsigned>::max();
    constexpr auto next = static_cast<std::size_t>(coordinate) + 1;
    require(r::matches_step({maximum, 1, 1}, coordinate, coordinate, 0, 0), "large valid lifecycle narrowed");
    require(r::matches_step({1, maximum, 1}, coordinate, 0, coordinate, 0), "large valid replay narrowed");
    require(r::matches_step({1, 1, maximum}, coordinate, 0, 0, coordinate), "large valid position narrowed");
    require(!r::matches_step({maximum, 1, 1}, next, 0, 0, 0), "large lifecycle narrowed into a false match");
    require(!r::matches_step({1, maximum, 1}, next, 0, 0, 0), "large replay narrowed into a false match");
    require(!r::matches_step({1, 1, maximum}, next, 0, 0, 0), "large position narrowed into a false match");
  }
}
}  // namespace

int main() {
  p0_reset_uses_actual_pool_limits();
  every_zero_schedule_or_pool_dimension_is_rejected();
  schedule_multiplication_overflow_is_rejected_at_either_product();
  store_count_rejects_both_product_and_root_entry_overflow();
  read_budget_rejects_arena_product_and_four_attempt_overflow();
  full_and_unrelated_schedules_preserve_the_actual_pool_dimensions();
  representable_boundary_counts_are_not_rejected_or_clamped();
  coordinates_follow_the_literal_lexicographic_sequence();
  zero_finished_stale_future_and_out_of_range_coordinates_are_rejected();
  extreme_coordinates_do_not_overflow_or_narrow_to_unsigned();
  std::puts("PASS: 10 pure trace sizing/coordinate groups; no CUDA proof");
}
