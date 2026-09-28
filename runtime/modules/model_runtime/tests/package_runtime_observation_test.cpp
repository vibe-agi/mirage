// Host-only contract test of the private acceptance-build seam. The included
// ABI-real PackageRuntime fake is an explicitly approved test dependency, not
// a disk/CUDA/official-model numerical reference. The adapter TU is real.
#define main original_adapter_regression_main
#include "package_runtime_adapter_test.cpp"
#undef main

#include "experimental/package_runtime_observation.hpp"

#include <algorithm>
#include <limits>

namespace {
// Literal host fixture metadata for the approved external PackageRuntime fake.
// This is not evidence of filesystem reads, cache behavior, or CUDA activity.
bool fixture_metrics_enabled{};
std::array<mirage::FaultReadMetric, 2> fixture_read_metrics{};
}  // namespace

namespace mirage {
DemandMetrics ExpertLeaseSet::metrics() const noexcept {
  return fixture_metrics_enabled && !empty() ? DemandMetrics{2, 128, 500}
                                              : DemandMetrics{};
}
std::span<const FaultReadMetric> ExpertLeaseSet::read_metrics() const noexcept {
  return fixture_metrics_enabled && !empty()
             ? std::span<const FaultReadMetric>{fixture_read_metrics}
             : std::span<const FaultReadMetric>{};
}
}  // namespace mirage

namespace {

namespace observation = mirage::model_runtime_candidate::experiment;
using Stage = observation::StoreObservation;

struct ObservationRow {
  Stage stage{};
  const void* store{};
  std::size_t slot{};
  bool has_lease{};
  bool empty{};
  std::size_t expert_count{};
  std::array<mirage::LeasedExpert, 8> experts{};
  mirage::RuntimeSnapshot snapshot{};
  std::array<char, 32> io_mode{};
  std::size_t io_mode_bytes{};
  mirage::DemandMetrics metrics{};
  std::size_t read_count{};
  std::array<mirage::FaultReadMetric, 8> reads{};
};

struct ObservationSink {
  bool enabled{};
  bool failed{};
  std::size_t count{};
  std::size_t capacity{16};
  std::optional<Stage> reject;
  std::array<std::size_t, 4> calls{};
  std::atomic_bool* cancel_after_acquired{};
  std::array<ObservationRow, 16> rows{};
};

ObservationSink sink;

void test_real_adapter_emits_the_complete_lease_lifecycle() {
  sink = {};
  sink.enabled = true;
  AdapterFixture fixture;
  const std::array demand{mirage::ExpertKey{3, 5}, mirage::ExpertKey{3, 8}};
  std::atomic_bool cancelled{false};
  fixture.store->acquire(1, demand, cancelled);
  const mirage::RoutedExpertLaunchV1 launch{};
  fixture.store->launch_routed(1, launch);
  fixture.store->release(1);
  require(!sink.failed && sink.count == 4,
          "real adapter omitted created/acquired/before_release/released observations");
  const std::array expected{Stage::created, Stage::acquired,
                            Stage::before_release, Stage::released};
  for (std::size_t i = 0; i < expected.size(); ++i) {
    require(sink.rows[i].stage == expected[i] &&
                sink.rows[i].store == fixture.store.get(),
            "observations do not identify the actual store in lifecycle order");
  }
  require(!sink.rows[0].has_lease && sink.rows[0].expert_count == 0 &&
              sink.rows[0].slot == std::numeric_limits<std::size_t>::max(),
          "creation falsely advertises a Lease");
  for (const std::size_t i : {1U, 2U}) {
    const auto& row = sink.rows[i];
    require(row.slot == 1 && row.has_lease && !row.empty &&
                row.expert_count == 2 && row.experts[0].key == demand[0] &&
                row.experts[1].key == demand[1] &&
                row.experts[0].device_block == fixture.state->blocks.data() &&
                row.experts[1].device_block == fixture.state->blocks.data() + 64,
            "observation did not copy the actual borrowed Lease capabilities");
  }
  require(sink.rows[3].slot == 1 && sink.rows[3].empty &&
              sink.rows[3].expert_count == 0 && fixture.state->releases == 1 &&
              fixture.state->launches == 1 && fixture.store->experts(1).empty(),
          "released observation preceded actual Lease retirement");
  sink.enabled = false;
}

void test_rejected_creation_retires_the_transferred_runtime_owner() {
  sink = {};
  sink.enabled = true;
  sink.reject = Stage::created;
  mirage::KernelRegistry registry;
  auto runtime = mirage::PackageRuntime::activate("unused", registry);
  const std::weak_ptr<mirage::detail::RuntimeState> weak =
      mirage::detail::activated_state;
  require_store_error(
      [&] {
        auto store = std::make_unique<candidate::PackageRuntimeExpertStore>(
            std::move(runtime), 2);
      },
      candidate::ExpertStoreErrorCode::resource_exhausted,
      "rejected observation admitted an activated store");
  require(sink.failed && sink.count == 1 &&
              sink.rows[0].stage == Stage::created && !runtime &&
              mirage::detail::activated_state->shutting_down &&
              mirage::detail::activated_state->acquisitions == 0 &&
              mirage::detail::activated_state->launches == 0,
          "creation rejection did not destroy the transferred Runtime");
  // The old fake deliberately retains this external inspection owner. Removing
  // it must expose any stranded Runtime owner, without counting shutdown calls
  // as destructor calls or invoking a real double-destruction.
  mirage::detail::activated_state.reset();
  require(weak.expired(), "creation rejection leaked a Runtime owner");
  sink.enabled = false;
}

void test_rejected_acquisition_releases_before_throw_and_prevents_launch() {
  sink = {};
  sink.enabled = true;
  sink.reject = Stage::acquired;
  AdapterFixture fixture;
  const std::array demand{mirage::ExpertKey{3, 5}};
  std::atomic_bool cancelled{false};
  require_store_error(
      [&] { fixture.store->acquire(0, demand, cancelled); },
      candidate::ExpertStoreErrorCode::resource_exhausted,
      "rejected acquired observation did not fail closed");
  require(sink.failed && sink.calls == std::array<std::size_t, 4>{1, 1, 1, 1} &&
              fixture.state->acquisitions == 1 && fixture.state->releases == 1 &&
              !fixture.state->lease_active && fixture.store->experts(0).empty(),
          "observation failure stranded a real acquired Lease");
  const mirage::RoutedExpertLaunchV1 launch{};
  require_store_error(
      [&] { fixture.store->launch_routed(0, launch); },
      candidate::ExpertStoreErrorCode::stale_generation,
      "rejected Lease remained launchable");
  require(fixture.state->launches == 0,
          "rejected acquisition reached the external launch dependency");
  const auto calls = sink.calls;
  fixture.store->release(0);
  fixture.store->release(0);
  require(fixture.state->releases == 1 && sink.calls == calls,
          "empty repeated release fabricated lifecycle evidence");
  sink.enabled = false;
}

void test_release_observation_failure_cannot_suppress_real_cleanup() {
  for (const Stage rejected : {Stage::before_release, Stage::released}) {
    sink = {};
    sink.enabled = true;
    sink.reject = rejected;
    AdapterFixture fixture;
    const std::array demand{mirage::ExpertKey{3, 5}};
    std::atomic_bool cancelled{false};
    fixture.store->acquire(0, demand, cancelled);
    require(!sink.failed && fixture.state->lease_active,
            "release-only rejection affected acquisition");
    fixture.store->release(0);
    require(sink.failed && sink.calls == std::array<std::size_t, 4>{1, 1, 1, 1} &&
                fixture.state->releases == 1 && !fixture.state->lease_active &&
                fixture.store->experts(0).empty(),
            "false release observation prevented actual cleanup");
    const auto calls = sink.calls;
    fixture.store->release(0);
    fixture.store->shutdown();
    fixture.store->shutdown();
    fixture.store.reset();
    fixture.store.reset();
    require(sink.failed && sink.calls == calls && fixture.state->releases == 1,
            "repeated shutdown/reset fabricated a release or cleared failure");
    sink.enabled = false;
  }
}

void test_cancellation_after_observation_retires_the_observed_lease() {
  sink = {};
  sink.enabled = true;
  std::atomic_bool cancelled{false};
  sink.cancel_after_acquired = &cancelled;
  AdapterFixture fixture;
  const std::array demand{mirage::ExpertKey{3, 5}};
  require_store_error(
      [&] { fixture.store->acquire(1, demand, cancelled); },
      candidate::ExpertStoreErrorCode::cancelled,
      "post-observation cancellation was not propagated");
  require(cancelled.load() && !sink.failed && sink.count == 4 &&
              sink.calls == std::array<std::size_t, 4>{1, 1, 1, 1} &&
              !sink.rows[1].empty && sink.rows[3].empty &&
              fixture.state->acquisitions == 1 && fixture.state->releases == 1 &&
              fixture.state->launches == 0 && fixture.store->experts(1).empty(),
          "post-observation cancellation stranded or launched an observed Lease");
  sink.enabled = false;
}

void test_bounded_sink_overflow_is_sticky_but_cleanup_is_not_dropped() {
  for (const std::size_t capacity : {1U, 2U, 3U}) {
    sink = {};
    sink.enabled = true;
    sink.capacity = capacity;
    AdapterFixture fixture;
    const std::array demand{mirage::ExpertKey{3, 5}};
    std::atomic_bool cancelled{false};
    if (capacity == 1) {
      require_store_error(
          [&] { fixture.store->acquire(0, demand, cancelled); },
          candidate::ExpertStoreErrorCode::resource_exhausted,
          "acquisition proceeded after the bounded sink overflowed");
    } else {
      fixture.store->acquire(0, demand, cancelled);
      fixture.store->release(0);
    }
    require(sink.failed && sink.count == capacity &&
                sink.calls == std::array<std::size_t, 4>{1, 1, 1, 1} &&
                fixture.state->releases == 1 && fixture.state->launches == 0 &&
                fixture.store->experts(0).empty(),
            "bounded observation overflow dropped cleanup or silently passed");
    // A later allocation cannot make lost evidence complete. Even after the
    // numeric capacity is restored, sticky rejection must remain effective.
    sink.capacity = sink.rows.size();
    require_store_error(
        [&] { fixture.store->acquire(0, demand, cancelled); },
        candidate::ExpertStoreErrorCode::resource_exhausted,
        "restoring capacity cleared sticky observation failure");
    require(sink.failed && sink.count == capacity &&
                fixture.state->releases == 2 && fixture.state->launches == 0 &&
                fixture.store->experts(0).empty(),
            "sticky retry leaked a newly acquired Lease or fabricated records");
    sink.enabled = false;
  }
}

void test_borrowed_lease_and_runtime_data_are_copied_before_retirement() {
  sink = {};
  sink.enabled = true;
  AdapterFixture fixture;
  const std::weak_ptr<mirage::detail::RuntimeState> weak = fixture.state;
  std::array<char, 12> io_mode{'d', 'i', 'r', 'e', 'c', 't', '-', 'p', 'r', 'e', 'a', 'd'};
  fixture.state->snapshot.io_mode = {io_mode.data(), io_mode.size()};
  fixture.state->snapshot.filesystem_bytes = 128;
  fixture_metrics_enabled = true;
  fixture_read_metrics = {{{{3, 5}, 64, 117}, {{3, 8}, 64, 135}}};
  const std::array demand{mirage::ExpertKey{3, 5}, mirage::ExpertKey{3, 8}};
  std::atomic_bool cancelled{false};
  fixture.store->acquire(0, demand, cancelled);
  fixture.store->release(0);
  require(!sink.failed && sink.count == 4 && sink.rows[3].read_count == 0 &&
              sink.rows[3].metrics.filesystem_reads == 0 && sink.rows[3].empty,
          "released observation reused pre-release borrowed metrics");
  fixture.state->experts[0].key = {77, 88};
  fixture.state->snapshot.filesystem_bytes = 0;
  fixture_read_metrics = {};
  std::fill(io_mode.begin(), io_mode.end(), '?');
  fixture.store.reset();
  fixture.state.reset();
  mirage::detail::activated_state.reset();
  require(weak.expired(), "retirement retained the fake Runtime owner");
  for (const std::size_t i : {1U, 2U}) {
    const auto& row = sink.rows[i];
    require(row.expert_count == 2 && row.experts[0].key == mirage::ExpertKey{3, 5} &&
                row.experts[1].key == mirage::ExpertKey{3, 8} &&
                row.read_count == 2 && row.reads[0].key == mirage::ExpertKey{3, 5} &&
                row.reads[0].bytes == 64 && row.reads[0].latency_ns == 117 &&
                row.reads[1].key == mirage::ExpertKey{3, 8} &&
                row.reads[1].bytes == 64 && row.reads[1].latency_ns == 135 &&
                row.metrics.filesystem_reads == 2 && row.metrics.useful_bytes == 128 &&
                row.metrics.io_elapsed_ns == 500 && row.snapshot.filesystem_bytes == 128 &&
                row.snapshot.io_mode.empty() &&
                std::string_view(row.io_mode.data(), row.io_mode_bytes) == "direct-pread",
            "borrowed capability/read/Runtime data changed after release and owner destruction");
  }
  fixture_metrics_enabled = false;
  sink.enabled = false;
}

void test_failed_or_duplicate_acquisition_never_fabricates_lease_observations() {
  sink = {};
  sink.enabled = true;
  AdapterFixture fixture;
  const std::array demand{mirage::ExpertKey{3, 5}};
  std::atomic_bool cancelled{false};
  require_store_error(
      [&] { fixture.store->acquire(2, demand, cancelled); },
      candidate::ExpertStoreErrorCode::resource_exhausted,
      "invalid session slot was admitted");
  cancelled.store(true);
  require_store_error(
      [&] { fixture.store->acquire(1, demand, cancelled); },
      candidate::ExpertStoreErrorCode::cancelled,
      "pre-cancelled session acquired a Lease");
  require(sink.count == 1 && fixture.state->acquisitions == 0,
          "local admission rejection reached acquire or fabricated an event");
  cancelled.store(false);
  fixture.state->acquire_error = mirage::RuntimeErrorCode::io_failure;
  require_store_error(
      [&] { fixture.store->acquire(1, demand, cancelled); },
      candidate::ExpertStoreErrorCode::io_failure,
      "real dependency failure lost its error code");
  require(sink.count == 1 && fixture.state->releases == 0 &&
              fixture.store->experts(1).empty(),
          "failed acquire fabricated acquired/released observations");
  fixture.store->acquire(1, demand, cancelled);
  require_store_error(
      [&] { fixture.store->acquire(1, demand, cancelled); },
      candidate::ExpertStoreErrorCode::resource_exhausted,
      "a second Lease was acquired for the same active session slot");
  fixture.store->release(0);
  fixture.store->release(2);
  require(sink.count == 2 && fixture.state->releases == 0 &&
              fixture.state->acquisitions == 2,
          "duplicate acquire or empty-slot release fabricated events");
  fixture.store->release(1);
  require(!sink.failed && sink.count == 4 &&
              sink.calls == std::array<std::size_t, 4>{1, 1, 1, 1} &&
              fixture.state->releases == 1,
          "actual successful Lease did not close after independent failures");
  sink.enabled = false;
}

void test_delegate_launch_failure_remains_an_error_until_caller_releases() {
  sink = {};
  sink.enabled = true;
  AdapterFixture fixture;
  const std::array demand{mirage::ExpertKey{3, 5}};
  std::atomic_bool cancelled{false};
  fixture.store->acquire(0, demand, cancelled);
  fixture.state->launch_error = mirage::RuntimeErrorCode::kernel_launch_failure;
  const mirage::RoutedExpertLaunchV1 launch{};
  require_store_error(
      [&] { fixture.store->launch_routed(0, launch); },
      candidate::ExpertStoreErrorCode::launch_failure,
      "observation obscured the external launch failure");
  require(!sink.failed && sink.count == 2 && fixture.state->launches == 1 &&
              fixture.state->lease_active && fixture.state->releases == 0,
          "launch error fabricated completion or release evidence");
  // This host adapter test proves the caller's explicit cleanup delegation,
  // not ModelRuntime/CUDA stream quiescence or a numerical launch result.
  fixture.store->release(0);
  require(sink.count == 4 && sink.rows[3].empty &&
              fixture.state->releases == 1 && !fixture.state->lease_active,
          "caller cleanup after launch failure did not release the real Lease");
  sink.enabled = false;
}

void test_sequential_slot_reuse_keeps_distinct_completed_lease_records() {
  sink = {};
  sink.enabled = true;
  AdapterFixture fixture;
  std::atomic_bool cancelled{false};
  const std::array first{mirage::ExpertKey{3, 5}};
  const std::array second{mirage::ExpertKey{7, 9}};
  fixture.store->acquire(0, first, cancelled);
  fixture.store->release(0);
  fixture.store->release(0);
  fixture.store->acquire(1, second, cancelled);
  fixture.store->release(1);
  require(!sink.failed && sink.count == 7 &&
              sink.calls == std::array<std::size_t, 4>{1, 2, 2, 2} &&
              sink.rows[1].slot == 0 && sink.rows[1].experts[0].key == first[0] &&
              sink.rows[2].slot == 0 && !sink.rows[2].empty &&
              sink.rows[3].slot == 0 && sink.rows[3].empty &&
              sink.rows[4].slot == 1 && sink.rows[4].experts[0].key == second[0] &&
              sink.rows[5].slot == 1 && !sink.rows[5].empty &&
              sink.rows[6].slot == 1 && sink.rows[6].empty &&
              fixture.state->acquisitions == 2 && fixture.state->releases == 2,
          "sequential slots overwrote borrowed capabilities or lost release pairing");
  for (const auto& row : std::span(sink.rows).first(sink.count))
    require(row.store == fixture.store.get(), "slot reuse changed the observed owner identity");
  fixture.store.reset();
  fixture.store.reset();
  require(sink.count == 7 && fixture.state->releases == 2,
          "owner reset fabricated another Lease retirement");
  sink.enabled = false;
}

}  // namespace

namespace mirage::model_runtime_candidate::experiment {

bool observe_store(const StoreObservation stage, const void* store,
                   const std::size_t session_slot, const PackageRuntime& runtime,
                   const ExpertLeaseSet* lease) noexcept {
  if (!sink.enabled) return true;
  const auto index = static_cast<std::size_t>(stage);
  if (index >= sink.calls.size() ||
      sink.calls[index] == std::numeric_limits<std::size_t>::max()) {
    sink.failed = true;
    return false;
  }
  ++sink.calls[index];
  if (sink.failed || sink.capacity > sink.rows.size() ||
      sink.count >= sink.capacity) {
    sink.failed = true;
    return false;
  }
  auto& row = sink.rows[sink.count++];
  row.stage = stage;
  row.store = store;
  row.slot = session_slot;
  row.has_lease = lease != nullptr;
  row.empty = lease == nullptr || lease->empty();
  RuntimeSnapshot snapshot{};
  try {
    snapshot = runtime.snapshot();
  } catch (...) {
    sink.failed = true;
    return false;
  }
  if (snapshot.io_mode.size() > row.io_mode.size()) {
    sink.failed = true;
    return false;
  }
  row.snapshot = snapshot;
  row.snapshot.io_mode = {};  // Do not retain Runtime's borrowed string_view.
  row.io_mode_bytes = snapshot.io_mode.size();
  std::copy(snapshot.io_mode.begin(), snapshot.io_mode.end(), row.io_mode.begin());
  const auto experts = lease == nullptr ? std::span<const LeasedExpert>{}
                                        : lease->experts();
  if (experts.size() > row.experts.size()) {
    sink.failed = true;
    return false;
  }
  row.expert_count = experts.size();
  std::copy(experts.begin(), experts.end(), row.experts.begin());
  row.metrics = lease == nullptr ? DemandMetrics{} : lease->metrics();
  const auto reads = lease == nullptr ? std::span<const FaultReadMetric>{}
                                      : lease->read_metrics();
  if (reads.size() > row.reads.size()) {
    sink.failed = true;
    return false;
  }
  row.read_count = reads.size();
  std::copy(reads.begin(), reads.end(), row.reads.begin());
  if (stage == StoreObservation::acquired && sink.cancel_after_acquired != nullptr)
    sink.cancel_after_acquired->store(true, std::memory_order_release);
  if (sink.reject == stage) {
    sink.failed = true;
    return false;
  }
  return true;
}

}  // namespace mirage::model_runtime_candidate::experiment

int main() {
  try {
    require(original_adapter_regression_main() == EXIT_SUCCESS,
            "unchanged adapter regression failed");
    test_real_adapter_emits_the_complete_lease_lifecycle();
    test_rejected_creation_retires_the_transferred_runtime_owner();
    test_rejected_acquisition_releases_before_throw_and_prevents_launch();
    test_release_observation_failure_cannot_suppress_real_cleanup();
    test_cancellation_after_observation_retires_the_observed_lease();
    test_bounded_sink_overflow_is_sticky_but_cleanup_is_not_dropped();
    test_borrowed_lease_and_runtime_data_are_copied_before_retirement();
    test_failed_or_duplicate_acquisition_never_fabricates_lease_observations();
    test_delegate_launch_failure_remains_an_error_until_caller_releases();
    test_sequential_slot_reuse_keeps_distinct_completed_lease_records();
    std::cout << "mirage_package_runtime_observation_test: PASS (10 groups + original regression)\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "mirage_package_runtime_observation_test: FAIL: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
