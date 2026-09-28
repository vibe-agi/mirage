// Private E2b qualification, not a production fault hook or a new Oracle.
// Link this TU and unchanged owner_executor.cpp with the native Package/AOT
// libraries and --wrap=cuLaunchKernelEx --wrap=cuStreamSynchronize. Main must
// verify the actual ELF relocations; no CUDA fixture belongs in this target.
//
// A successful real w13/w2 enqueue is followed by a preallocated Driver event.
// Only an observed NOT_READY event permits one injected API return error.
// This is NOT an asynchronous device-fatal error/recovery test. The original
// D2/full-Target numerical qualification and whole-process resource gates stay
// independent. Run under Main's external watchdog; an uncertain CUDA drain or
// timed-out observation handshake deliberately cannot unwind into Arena reuse.
#include "owner_executor.hpp"
#include "subset_fixture.hpp"
#include "mirage/backends/deepgemm_aot/routed/routed_backend.hpp"
#include "mirage/package_runtime.hpp"

#include <cuda.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

extern "C" {
CUresult CUDAAPI __real_cuLaunchKernelEx(const CUlaunchConfig*, CUfunction, void**, void**);
CUresult CUDAAPI __real_cuStreamSynchronize(CUstream);
}

namespace owner_gpu_failure_probe {
namespace d = mirage::experiments::glm_moe_dsa::dual_node;
namespace r = mirage::backends::deepgemm_aot::routed;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using d::fixture::require;
constexpr std::uint32_t layer = 3;
constexpr std::size_t hidden_bytes = 12'288, maximum_routes = 8, maximum_attempts = 32;
constexpr std::size_t block_bytes = 38'043'648;
constexpr std::byte sentinel{0xa5};
constexpr int unobserved = -1;
constexpr CUresult injected_status = CUDA_ERROR_UNKNOWN;
using Rows = std::array<std::byte, maximum_routes * hidden_bytes>;

void cuda(CUresult status, const char* why) { require(status == CUDA_SUCCESS, why); }
bool idle(const mirage::RuntimeSnapshot& s) noexcept {
  return s.pinned_pages == 0 && s.loading_pages == 0;
}

struct Config {
  const char* activation;
  const char* bundle;
  const char* capture;
  std::uint32_t owner_index{}, owner_count{};
  std::size_t attempts{};
  std::chrono::milliseconds observation_timeout{};
};
std::uint32_t number(const char* text, std::uint32_t low, std::uint32_t high) {
  const std::string_view value(text);
  std::uint32_t result{};
  const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
  require(parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size() &&
              result >= low && result <= high,
          "invalid bounded probe argument");
  return result;
}
Config arguments(int argc, char** argv) {
  require(argc == 7 || argc == 8,
          "usage: owner_gpu_failure_probe POOL_ACTIVATION AOT_ROUTED QUALIFIED_SEQUENCE "
          "OWNER_INDEX OWNER_COUNT ATTEMPTS [OBSERVATION_TIMEOUT_MS]");
  Config c{argv[1], argv[2], argv[3], number(argv[4], 0, 255), number(argv[5], 1, 256),
           number(argv[6], 1, maximum_attempts),
           std::chrono::milliseconds(argc == 8 ? number(argv[7], 100, 10'000) : 5'000)};
  require(c.owner_index < c.owner_count, "Owner index is outside placement");
  return c;
}

struct Context final {
  CUdevice device{};
  CUcontext value{};
  Context() {
    cuda(cuInit(0), "probe cuInit failed");
    cuda(cuDeviceGet(&device, 0), "probe device query failed");
    cuda(cuDevicePrimaryCtxRetain(&value, device), "probe primary context retain failed");
    if (cuCtxPushCurrent(value) != CUDA_SUCCESS) {
      if (cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) std::terminate();
      throw std::runtime_error("probe primary context push failed");
    }
  }
  ~Context() {
    CUcontext popped{};
    if (cuCtxSynchronize() != CUDA_SUCCESS || cuCtxPopCurrent(&popped) != CUDA_SUCCESS ||
        popped != value || cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS)
      std::terminate();
  }
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;
};

struct Event final {
  CUevent value{};
  Event() {
    cuda(cuEventCreate(&value, CU_EVENT_DISABLE_TIMING), "probe event allocation failed");
    CUstream startup{};
    try {
      // Prepare the event's record/query path before any Owner execution.
      cuda(cuStreamCreate(&startup, CU_STREAM_NON_BLOCKING), "probe preparation stream failed");
      cuda(cuEventRecord(value, startup), "probe preparation event record failed");
      cuda(cuStreamSynchronize(startup), "probe preparation completion failed");
      cuda(cuEventQuery(value), "probe preparation event query failed");
      cuda(cuStreamDestroy(startup), "probe preparation stream retirement failed");
      startup = nullptr;
    } catch (...) {
      if (startup && (cuStreamSynchronize(startup) != CUDA_SUCCESS ||
                      cuStreamDestroy(startup) != CUDA_SUCCESS)) std::terminate();
      if (cuEventDestroy(value) != CUDA_SUCCESS) std::terminate();
      throw;
    }
  }
  ~Event() { if (cuEventDestroy(value) != CUDA_SUCCESS) std::terminate(); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
};

struct Sample {
  mirage::RuntimeSnapshot snapshot{};
  std::uint32_t sequence{};
  bool valid{};
};

// Only this pre-created thread samples the Runtime during acquire. In
// particular, no launch/ready callback calls or reenters PackageRuntime.
// One fixed mailbox, one producer, one consumer; release/acquire publishes the
// non-atomic row. The next request cannot overwrite it until the caller copied
// the previous response. No allocation or CUDA call occurs on this thread.
class SnapshotObserver final {
 public:
  SnapshotObserver(const mirage::PackageRuntime& pool, std::chrono::milliseconds timeout)
      : pool_(pool), timeout_(timeout), worker_([this] { observe(); }) {
    const auto deadline = Clock::now() + timeout_;
    while (!ready_.load(std::memory_order_acquire)) {
      if (Clock::now() >= deadline) std::terminate();
      std::this_thread::yield();
    }
  }
  ~SnapshotObserver() {
    // All requests are acknowledged before sample() returns, including a
    // failed snapshot. Stop/join before the borrowed pool can be destroyed.
    if (requested_.load() != completed_.load()) std::terminate();
    stopped_.store(true, std::memory_order_release);
    worker_.join();
  }
  SnapshotObserver(const SnapshotObserver&) = delete;
  SnapshotObserver& operator=(const SnapshotObserver&) = delete;

  Sample sample() noexcept {
    const auto next = requested_.load(std::memory_order_relaxed) + 1;
    if (next > 2 * maximum_attempts) std::terminate();
    requested_.store(next, std::memory_order_release);
    const auto deadline = Clock::now() + timeout_;
    while (completed_.load(std::memory_order_acquire) != next) {
      // Returning on timeout could destroy the pool while observation still
      // uses it, or let a failed proof fall through into Lease rollback.
      if (Clock::now() >= deadline) std::terminate();
      std::this_thread::yield();
    }
    return row_;
  }

 private:
  void observe() noexcept {
    ready_.store(true, std::memory_order_release);
    std::uint32_t previous{};
    while (!stopped_.load(std::memory_order_acquire)) {
      const auto request = requested_.load(std::memory_order_acquire);
      if (request == previous) { std::this_thread::yield(); continue; }
      if (request != previous + 1) std::terminate();
      row_ = {};
      row_.sequence = request;
      try {
        row_.snapshot = pool_.snapshot();
        row_.snapshot.io_mode = {}; // Never retain a Runtime-owned view.
        row_.valid = true;
      } catch (...) { row_.valid = false; }
      previous = request;
      completed_.store(request, std::memory_order_release);
    }
  }
  const mirage::PackageRuntime& pool_;
  const std::chrono::milliseconds timeout_;
  std::atomic<std::uint32_t> requested_{}, completed_{};
  std::atomic_bool ready_{false}, stopped_{false};
  Sample row_{};
  std::thread worker_;
};

struct Injection {
  SnapshotObserver* observer{};
  CUevent event{};
  CUstream stream{};
  std::array<std::uintptr_t, 2> functions{};
  std::array<int, 2> projection_status{unobserved, unobserved};
  std::size_t projection_calls{}, failure_stream_sync_calls{};
  int event_record_status{unobserved}, event_at_injection{unobserved};
  int real_sync_status{unobserved}, event_after_sync{unobserved};
  bool armed{}, injected{}, stream_mismatch{}, drain_observed{};
  Sample before_sync{}, after_sync{};
  std::uint64_t order{}, injection_order{}, before_sync_order{}, sync_return_order{};
  std::uint64_t completed_event_order{}, after_sync_order{}, exception_order{};
};
// The wrappers and Owner execute on one host thread. The observer never reads
// this pointer or these records; it communicates only through its mailbox.
Injection* active{};
struct Armed final {
  explicit Armed(Injection& injection) {
    require(active == nullptr, "nested probe injection");
    active = &injection;
    injection.armed = true;
  }
  ~Armed() { active->armed = false; active = nullptr; }
  Armed(const Armed&) = delete;
  Armed& operator=(const Armed&) = delete;
};

struct Attempt {
  Injection injection{};
  mirage::RuntimeSnapshot before{}, after{};
  d::OwnerExecutionEvidence evidence{}, eviction_evidence{}, replay_evidence{};
  std::array<char, 256> error{}, recovery_error{};
  std::size_t reused_slots{};
  bool returned{}, expected_exception{}, sentinel_unchanged{}, baseline_equal{};
  bool failure_gate{}, eviction_equal{}, replay_equal{}, recovery_idle{};
};

void copy_error(std::array<char, 256>& out, const char* text) noexcept {
  std::size_t i{};
  while (i + 1 < out.size() && text[i]) { out[i] = text[i]; ++i; }
  out[i] = '\0';
}
bool successful(const d::OwnerExecutionEvidence& evidence, std::size_t count) noexcept {
  return evidence.count == count && evidence.launched && evidence.completed && evidence.retired;
}
bool valid_capabilities(const d::OwnerExecutionEvidence& evidence,
                        std::span<const d::Route> routes) noexcept {
  if (!evidence.count || evidence.count > routes.size()) return false;
  for (std::size_t i = 0; i < evidence.count; ++i) {
    const auto& entry = evidence.leases[i];
    if (entry.layer != layer || !entry.generation || !entry.device_block ||
        entry.block_bytes != block_bytes ||
        std::find(routes.begin(), routes.end(), entry.route) == routes.end()) return false;
    for (std::size_t j = 0; j < i; ++j)
      if (evidence.leases[j].page == entry.page ||
          evidence.leases[j].device_block == entry.device_block) return false;
  }
  return true;
}
bool failure_gate(const Attempt& a, std::span<const d::Route> routes) noexcept {
  const auto& t = a.injection;
  const auto& before = t.before_sync.snapshot;
  const auto& after = t.after_sync.snapshot;
  return t.injected && t.projection_calls == 2 && !t.stream_mismatch &&
      t.projection_status[0] == CUDA_SUCCESS && t.projection_status[1] == CUDA_SUCCESS &&
      t.event_record_status == CUDA_SUCCESS && t.event_at_injection == CUDA_ERROR_NOT_READY &&
      t.drain_observed && t.real_sync_status == CUDA_SUCCESS && t.event_after_sync == CUDA_SUCCESS &&
      t.before_sync.valid && t.after_sync.valid &&
      t.after_sync.sequence == t.before_sync.sequence + 1 &&
      before.pinned_pages == a.evidence.count && before.pinned_pages != 0 &&
      after.pinned_pages == before.pinned_pages && after.loading_pages == before.loading_pages &&
      after.acquisitions == before.acquisitions && after.faults == before.faults &&
      t.injection_order < t.before_sync_order && t.before_sync_order < t.sync_return_order &&
      t.sync_return_order < t.completed_event_order && t.completed_event_order < t.after_sync_order &&
      t.after_sync_order < t.exception_order && !a.returned && a.expected_exception &&
      a.sentinel_unchanged && valid_capabilities(a.evidence, routes) &&
      a.evidence.launched && !a.evidence.completed && a.evidence.retired && idle(a.before) && idle(a.after) &&
      a.after.acquisitions == a.before.acquisitions &&
      a.after.faults == a.before.faults + routes.size();
}

Json snapshot_json(const mirage::RuntimeSnapshot& s) {
  return {{"ready_pages", s.ready_pages}, {"pinned_pages", s.pinned_pages},
      {"loading_pages", s.loading_pages}, {"acquisitions", s.acquisitions},
      {"faults", s.faults}, {"filesystem_reads", s.filesystem_reads},
      {"filesystem_bytes", s.filesystem_bytes}};
}
Json routes_json(std::span<const d::Route> routes) {
  Json result = Json::array();
  for (const auto& r : routes) result.push_back({{"ordinal", r.ordinal}, {"expert_id", r.expert_id}});
  return result;
}
Json evidence_json(const d::OwnerExecutionEvidence& evidence) {
  Json leases = Json::array();
  for (std::size_t i = 0; i < evidence.count && i < evidence.leases.size(); ++i) {
    const auto& e = evidence.leases[i];
    leases.push_back({{"ordinal", e.route.ordinal}, {"expert_id", e.route.expert_id},
        {"layer", e.layer}, {"page", e.page}, {"generation", e.generation},
        {"device_block", e.device_block}, {"block_bytes", e.block_bytes}});
  }
  return {{"announced_leases", leases}, {"attempted_subset", evidence.launched},
      {"completed", evidence.completed}, {"retired", evidence.retired}};
}
Json attempt_json(const Attempt& a, std::size_t index) {
  const auto& t = a.injection;
  return {{"attempt", index}, {"injected", t.injected},
      {"real_projection_status", t.projection_status}, {"projection_functions", t.functions},
      {"projection_calls_until_disarm", t.projection_calls},
      {"stream", reinterpret_cast<std::uintptr_t>(t.stream)}, {"stream_mismatch", t.stream_mismatch},
      {"event_record_status", t.event_record_status}, {"event_at_injection", t.event_at_injection},
      {"injected_api_status", t.injected ? static_cast<int>(injected_status) : unobserved},
      {"failure_stream_sync_calls", t.failure_stream_sync_calls},
      {"real_sync_status", t.real_sync_status}, {"event_after_sync", t.event_after_sync},
      {"before_sync_sample_valid", t.before_sync.valid}, {"after_sync_sample_valid", t.after_sync.valid},
      {"sample_sequences", {t.before_sync.sequence, t.after_sync.sequence}},
      {"before_sync", snapshot_json(t.before_sync.snapshot)},
      {"after_sync_before_release", snapshot_json(t.after_sync.snapshot)},
      {"order", {{"injected", t.injection_order}, {"before_sync_sample", t.before_sync_order},
          {"real_sync_returned", t.sync_return_order}, {"completed_event_query", t.completed_event_order},
          {"after_sync_sample", t.after_sync_order}, {"exception_caught", t.exception_order}}},
      {"before_execute", snapshot_json(a.before)}, {"after_execute", snapshot_json(a.after)},
      {"returned", a.returned}, {"expected_exception", a.expected_exception},
      {"error", a.error.data()}, {"recovery_error", a.recovery_error.data()},
      {"sentinel_unchanged", a.sentinel_unchanged},
      {"uninjected_baseline_equal", a.baseline_equal}, {"failure_gate_passed", a.failure_gate},
      {"failed_execution", evidence_json(a.evidence)},
      {"eviction_execution", evidence_json(a.eviction_evidence)}, {"reused_slots", a.reused_slots},
      {"eviction_baseline_equal", a.eviction_equal}, {"replay_baseline_equal", a.replay_equal},
      {"replay_execution", evidence_json(a.replay_evidence)}, {"recovery_idle", a.recovery_idle}};
}
std::string hex(std::span<const std::byte> bytes) {
  constexpr char digits[] = "0123456789abcdef";
  std::string result(bytes.size() * 2, '0');
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    const auto value = std::to_integer<unsigned>(bytes[i]);
    result[2 * i] = digits[value >> 4]; result[2 * i + 1] = digits[value & 15];
  }
  return result;
}

Json run(const Config& config) {
  const auto raw = d::fixture::read_sequence(config.capture);
  const auto hidden = d::fixture::role(raw, "ffn_input");
  const auto id_bytes = d::fixture::role(raw, "route_ids");
  require(hidden.size() == hidden_bytes && id_bytes.size() == 8 * sizeof(std::int32_t),
          "pinned subset fixture shape differs");
  std::array<std::int32_t, 8> ids{};
  std::memcpy(ids.data(), id_bytes.data(), id_bytes.size());
  std::array<d::Route, 2> selected{};
  std::size_t selected_count{};
  for (std::size_t i = 0; i < ids.size(); ++i) {
    require(ids[i] >= 0 && ids[i] < 256 &&
                std::find(ids.begin(), ids.begin() + i, ids[i]) == ids.begin() + i,
            "pinned Target Router IDs differ from the fixed domain");
    const auto id = static_cast<std::uint32_t>(ids[i]);
    if (id % config.owner_count == config.owner_index && selected_count < selected.size())
      selected[selected_count++] = {static_cast<std::uint32_t>(i), id};
  }
  require(selected_count == selected.size(), "probe requires two actual routes for this Owner");

  // Fixed storage is ready before the first execution. Same-path baselines
  // detect corruption/reuse regressions; they are explicitly not new reference
  // tensors and are never written into the pinned fixture or Package.
  Rows baseline{}, eviction_baseline{}, candidate{}, scratch{};
  std::array<d::Route, maximum_routes> eviction{};
  std::array<Attempt, maximum_attempts> attempts{};
  mirage::RuntimeSnapshot initial{}, final_snapshot{};
  d::OwnerExecutionEvidence baseline_evidence{};
  std::array<std::byte, 16> uuid{};
  std::size_t used{}, slots{}, qualifying_attempt{};
  const char* failure = "pending attempt budget exhausted; no late-GPU qualification";
  bool passed{};

  {
    auto context = std::make_shared<Context>();
    mirage::KernelRegistry registry;
    registry.register_routed_expert_plugin(r::routed_m1_plugin(),
        std::make_shared<const r::RoutedM1ActivationInput>(
            r::RoutedM1ActivationInput{config.bundle, context->value, context}));
    auto pool = mirage::PackageRuntime::activate(config.activation, registry);
    auto* const borrowed_pool = pool.get();
    initial = pool->snapshot();
    slots = initial.arena_slots;
    require(slots >= selected.size() && slots <= maximum_routes,
            "probe requires an independently budgeted two-to-eight-slot activation");
    require(initial.io_mode == "io-uring-direct" && initial.fixed_files && !initial.fixed_buffers,
            "probe requires the existing E2b io-uring-direct/fixed-files configuration");
    require(idle(initial) && !initial.activation_prewarm_reads && !initial.acquisitions &&
                !initial.ready_pages && !initial.filesystem_reads,
            "probe requires unused activation without prewarm");
    std::size_t eviction_count{};
    for (std::uint32_t id = 0; id < 256 && eviction_count < slots; ++id) {
      if (id % config.owner_count != config.owner_index ||
          std::any_of(selected.begin(), selected.end(), [id](const auto& route) { return route.expert_id == id; }))
        continue;
      eviction[eviction_count] = {static_cast<std::uint32_t>(eviction_count), id};
      ++eviction_count;
    }
    require(eviction_count == slots, "placement has too few disjoint eviction Experts");
    const auto eviction_routes = std::span(eviction).first(slots);
    const auto selected_bytes = selected.size() * hidden_bytes;
    const auto eviction_bytes = slots * hidden_bytes;
    const std::array<std::uint32_t, 1> layers{layer};
    // This constructor performs actual unchanged Owner/descriptor admission.
    // No source-level assumption that two slots are sufficient counts as a pass.
    auto owner = std::make_unique<d::OwnerExecutor>(std::move(pool), config.bundle,
                                                   layers, config.owner_index, config.owner_count);
    uuid = owner->device_uuid();
    Event event;
    {
      SnapshotObserver observer(*borrowed_pool, config.observation_timeout);
      const std::atomic_bool cancelled{false};
      static_cast<void>(owner->execute(layer, selected, hidden,
          std::span(baseline).first(selected_bytes), cancelled));
      baseline_evidence = owner->last_execution();
      require(successful(baseline_evidence, selected.size()) &&
                  valid_capabilities(baseline_evidence, selected) && idle(borrowed_pool->snapshot()),
              "same-path baseline failed its actual Lease/completion checks");
      // A complete disjoint Arena-sized Demand must evict all selected keys.
      // Success also establishes that these test-chosen keys are actually in
      // the existing bound Package; no catalog rewrite or synthetic weights.
      static_cast<void>(owner->execute(layer, eviction_routes, hidden,
          std::span(eviction_baseline).first(eviction_bytes), cancelled));
      require(successful(owner->last_execution(), slots) &&
                  valid_capabilities(owner->last_execution(), eviction_routes) && idle(borrowed_pool->snapshot()),
              "disjoint eviction baseline is not executable in the admitted Package");

      for (std::size_t index = 0; index < config.attempts; ++index) {
        auto& a = attempts[used++];
        a.before = borrowed_pool->snapshot();
        a.injection.observer = &observer; a.injection.event = event.value;
        candidate.fill(sentinel);
        {
          Armed armed(a.injection);
          try {
            static_cast<void>(owner->execute(layer, selected, hidden,
                std::span(candidate).first(selected_bytes), cancelled));
            a.returned = true;
          } catch (const std::exception& error) {
            a.injection.exception_order = ++a.injection.order;
            a.expected_exception = std::string_view(error.what()) == "Owner ready subset launch failed";
            copy_error(a.error, error.what());
          } catch (...) {
            a.injection.exception_order = ++a.injection.order;
            copy_error(a.error, "non-standard Owner exception");
          }
        }
        // These reads are after execute/unwinding, never inside its callback.
        a.evidence = owner->last_execution();
        a.after = borrowed_pool->snapshot();
        a.sentinel_unchanged = std::all_of(candidate.begin(), candidate.begin() + selected_bytes,
            [](auto byte) { return byte == sentinel; });
        a.baseline_equal = a.returned && std::equal(candidate.begin(), candidate.begin() + selected_bytes, baseline.begin());
        a.failure_gate = failure_gate(a, selected);
        const auto& t = a.injection;
        const bool completed_too_soon = !t.injected && t.projection_calls == 2 && !t.stream_mismatch &&
            t.projection_status[0] == CUDA_SUCCESS && t.projection_status[1] == CUDA_SUCCESS &&
            t.event_record_status == CUDA_SUCCESS && t.event_at_injection == CUDA_SUCCESS &&
            a.returned && a.baseline_equal && successful(a.evidence, selected.size()) &&
            valid_capabilities(a.evidence, selected) && idle(a.before) && idle(a.after) &&
            a.after.faults == a.before.faults + selected.size();
        if (!a.failure_gate && !completed_too_soon) {
          failure = "actual launch, pending-event, drain, pin, exception or output gate failed";
          break; // Do not attempt reuse after a failed safety assertion.
        }

        try {
          static_cast<void>(owner->execute(layer, eviction_routes, hidden,
              std::span(scratch).first(eviction_bytes), cancelled));
        } catch (const std::exception& error) {
          a.eviction_evidence = owner->last_execution();
          copy_error(a.recovery_error, error.what());
          failure = "disjoint post-failure execution threw; no slot-reuse qualification";
          break;
        }
        a.eviction_evidence = owner->last_execution();
        a.eviction_equal = std::equal(scratch.begin(), scratch.begin() + eviction_bytes, eviction_baseline.begin());
        if (successful(a.eviction_evidence, slots) && valid_capabilities(a.eviction_evidence, eviction_routes)) {
          for (std::size_t i = 0; i < a.evidence.count; ++i) {
            const auto& old = a.evidence.leases[i];
            const auto reused = std::find_if(a.eviction_evidence.leases.begin(),
                a.eviction_evidence.leases.begin() + slots, [&](const auto& now) {
                  return now.device_block == old.device_block && now.page != old.page &&
                         now.generation > old.generation && now.block_bytes == old.block_bytes;
                });
            if (reused != a.eviction_evidence.leases.begin() + slots) ++a.reused_slots;
          }
        }
        a.recovery_idle = idle(borrowed_pool->snapshot());
        if (!a.eviction_equal || a.reused_slots != a.evidence.count || !a.recovery_idle) {
          failure = "disjoint post-failure execution did not prove actual slot reuse and later generation";
          break;
        }
        if (a.failure_gate) {
          try {
            static_cast<void>(owner->execute(layer, selected, hidden,
                std::span(scratch).first(selected_bytes), cancelled));
          } catch (const std::exception& error) {
            a.replay_evidence = owner->last_execution();
            copy_error(a.recovery_error, error.what());
            failure = "post-failure same-path replay threw";
            break;
          }
          a.replay_evidence = owner->last_execution();
          a.replay_equal = std::equal(scratch.begin(), scratch.begin() + selected_bytes, baseline.begin());
          a.recovery_idle = a.recovery_idle && idle(borrowed_pool->snapshot());
          passed = a.replay_equal && a.recovery_idle && successful(a.replay_evidence, selected.size()) &&
                   valid_capabilities(a.replay_evidence, selected);
          failure = passed ? "" : "post-failure same-path replay failed";
          qualifying_attempt = index + 1;
          break;
        }
        // Already-completed attempts are preserved as non-qualifying. The
        // disjoint Demand above makes the next bounded attempt cold again.
      }
      final_snapshot = borrowed_pool->snapshot();
    } // Independent observer has stopped/joined before pool destruction.
    owner->shutdown();
    owner.reset(); // Real Owner drains and destroys its actual Package/resources.
  } // Event/Registry/context destruction must also return before emitting JSON.

  Json rows = Json::array();
  for (std::size_t i = 0; i < used; ++i) rows.push_back(attempt_json(attempts[i], i + 1));
  return {{"kind", "private-owner-real-cuda-late-api-failure"}, {"schema_version", 1},
      {"gate_passed", passed}, {"failure", failure}, {"layer", layer}, {"position", 0},
      {"owner_index", config.owner_index}, {"owner_count", config.owner_count},
      {"gpu_uuid_hex", hex(uuid)}, {"arena_slots", slots}, {"arena_slot_bytes", initial.arena_slot_bytes},
      {"catalog_experts", initial.expert_pages}, {"io_mode", "io-uring-direct"},
      {"fixed_files", initial.fixed_files}, {"fixed_buffers", initial.fixed_buffers},
      {"attempt_budget", config.attempts}, {"attempts_used", used}, {"qualifying_attempt", qualifying_attempt},
      {"observation_timeout_ms", config.observation_timeout.count()},
      {"source_sequence_sha256", d::fixture::sequence_sha}, {"actual_route_ids", ids},
      {"selected_actual_routes", routes_json(selected)}, {"eviction_test_routes", routes_json(std::span(eviction).first(slots))},
      {"input_sha256", mirage::detail::sha256_hex(hidden)},
      {"same_path_baseline_sha256", mirage::detail::sha256_hex(std::span(baseline).first(selected.size() * hidden_bytes))},
      {"same_path_eviction_baseline_sha256", mirage::detail::sha256_hex(std::span(eviction_baseline).first(slots * hidden_bytes))},
      {"baseline_execution", evidence_json(baseline_evidence)}, {"attempts", rows},
      {"final_snapshot_before_owner_destruction", snapshot_json(final_snapshot)},
      {"observer_joined", true}, {"owner_destructor_returned", true}, {"probe_event_and_context_destroyed", true},
      {"new_official_oracle", false}, {"full_target_executed", false}, {"two_node_protocol_tested", false},
      {"asynchronous_device_fatal_recovery_tested", false}, {"whole_process_resource_audit", false},
      {"pending_io_proven_by_loading_pages", false},
      {"scope", "one injected API-return error after real first-Expert w13/w2 enqueue; real CUDA completion before Lease rollback; bounded slot reuse and same-path replay"}};
}
} // namespace owner_gpu_failure_probe

extern "C" CUresult CUDAAPI __wrap_cuLaunchKernelEx(
    const CUlaunchConfig* config, CUfunction function, void** arguments, void** extra) {
  const auto result = __real_cuLaunchKernelEx(config, function, arguments, extra);
  auto* const t = owner_gpu_failure_probe::active;
  if (!t || !t->armed) return result;
  const auto call = t->projection_calls++;
  if (call >= t->projection_status.size()) std::terminate();
  t->projection_status[call] = static_cast<int>(result);
  t->functions[call] = reinterpret_cast<std::uintptr_t>(function);
  if (call == 0) t->stream = config ? config->hStream : nullptr;
  else t->stream_mismatch = !config || config->hStream != t->stream;
  if (call != 1) return result;
  t->armed = false; // At most the first Expert's two projections per attempt.
  if (!t->stream || t->stream_mismatch || t->projection_status[0] != CUDA_SUCCESS || result != CUDA_SUCCESS)
    return result;
  // Owner's unchanged private subset calls w13 then w2 through this symbol;
  // quantize/SwiGLU use cuLaunchKernel instead. Do not change arguments/math.
  t->event_record_status = static_cast<int>(cuEventRecord(t->event, t->stream));
  if (t->event_record_status != CUDA_SUCCESS) return result;
  t->event_at_injection = static_cast<int>(cuEventQuery(t->event));
  if (t->event_at_injection != CUDA_ERROR_NOT_READY) return result;
  t->injected = true;
  t->injection_order = ++t->order;
  return owner_gpu_failure_probe::injected_status;
}

extern "C" CUresult CUDAAPI __wrap_cuStreamSynchronize(CUstream stream) {
  auto* const t = owner_gpu_failure_probe::active;
  if (!t || !t->injected || stream != t->stream) return __real_cuStreamSynchronize(stream);
  ++t->failure_stream_sync_calls;
  if (t->drain_observed) return __real_cuStreamSynchronize(stream);
  t->drain_observed = true;
  t->before_sync = t->observer->sample();
  t->before_sync_order = ++t->order;
  const auto result = __real_cuStreamSynchronize(stream);
  t->real_sync_status = static_cast<int>(result);
  t->sync_return_order = ++t->order;
  t->event_after_sync = static_cast<int>(cuEventQuery(t->event));
  t->completed_event_order = ++t->order;
  t->after_sync = t->observer->sample();
  t->after_sync_order = ++t->order;
  return result; // Never manufacture successful CUDA completion.
}

int main(int argc, char** argv) {
  try {
    const auto result = owner_gpu_failure_probe::run(owner_gpu_failure_probe::arguments(argc, argv));
    std::cout << result.dump(2) << '\n';
    if (!std::cout.good()) return 1;
    return result.at("gate_passed").get<bool>() ? 0 : 2;
  } catch (const std::exception& error) {
    std::cerr << "Owner GPU failure probe: " << error.what() << '\n';
    return 1;
  }
}
