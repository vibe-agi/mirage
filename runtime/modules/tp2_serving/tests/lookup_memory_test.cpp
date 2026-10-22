// Isolated host allocation gate. Fixture storage and hooks exist before the
// measured window; only real lookup/slot operations allocate counted memory.
#include "session_replica.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <string_view>
#include <vector>

namespace {
bool tracking = false;
std::size_t live_bytes = 0, peak_bytes = 0;
struct alignas(std::max_align_t) Allocation {
  std::size_t bytes;
  bool counted;
};
}  // namespace

// Keep the hidden malloc prefix behind a call boundary. When delete is inlined
// into STL callers, GCC models new's result as only the requested object and
// diagnoses the prefix access/free against that smaller object.
[[gnu::noinline]] void* operator new(std::size_t size) {
  if (size > std::numeric_limits<std::size_t>::max() - sizeof(Allocation))
    throw std::bad_alloc();
  auto* header = static_cast<Allocation*>(std::malloc(sizeof(Allocation) + size));
  if (!header) throw std::bad_alloc();
  *header = Allocation{size, tracking};
  if (tracking) {
    live_bytes += size;
    peak_bytes = std::max(peak_bytes, live_bytes);
  }
  return header + 1;
}
[[gnu::noinline]] void operator delete(void* pointer) noexcept {
  if (!pointer) return;
  auto* header = static_cast<Allocation*>(pointer) - 1;
  if (header->counted) live_bytes -= header->bytes;
  std::free(header);
}
void operator delete(void* pointer, std::size_t) noexcept { ::operator delete(pointer); }
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete[](void* pointer) noexcept { ::operator delete(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { ::operator delete(pointer); }

namespace {
namespace ts = mirage::tp2_serving;

namespace {
// Bounded state a live SessionReplica keeps per slot (see the release checks).
constexpr std::size_t replica_state_bound = 4096;
ts::SpeculationConfig speculation(bool enabled) {
  ts::SpeculationConfig config;
  config.enabled = enabled;
  config.draft = {2, 5, 3};
  return config;
}
}  // namespace
constexpr std::size_t slack = 64 * 1024;
int failures = 0;
void expect(bool condition, const char* message) {
  if (!condition) { ++failures; std::printf("FAIL %s\n", message); }
}
struct Window {
  Window() { live_bytes = peak_bytes = 0; tracking = true; }
  ~Window() { tracking = false; }
};
struct Measurement { std::size_t warm{}, final{}, peak{}; };
void print(const char* name, Measurement bytes) {
  std::printf("%s: warm=%zu final=%zu peak=%zu bytes\n", name, bytes.warm, bytes.final, bytes.peak);
}

// Overflow must fail before allocating or changing the measurement counters.
void oversized_allocations_fail_without_accounting() {
  Window window;
  // Force a runtime request so compiler allocation-size diagnostics do not
  // reject the intentional failure case before our boundary can handle it.
  volatile std::size_t size = std::numeric_limits<std::size_t>::max();
  for (const bool array : {false, true}) {
    void* pointer = nullptr;
    bool rejected = false;
    try {
      pointer = array ? ::operator new[](size) : ::operator new(size);
    } catch (const std::bad_alloc&) {
      rejected = true;
    }
    if (array) ::operator delete[](pointer);
    else ::operator delete(pointer);
    expect(rejected, "oversized allocation throws bad_alloc");
    expect(live_bytes == 0 && peak_bytes == 0, "failed allocation leaves counters unchanged");
  }
}

// A real lookup can outlive the window that counted its allocations. Release
// must use each allocation's recorded status, even after tracking is disabled.
void lookup_destruction_after_window_releases_allocations() {
  std::array<std::int64_t, 128> history{};
  for (std::size_t i = 0; i < history.size(); ++i) history[i] = static_cast<std::int64_t>(i);
  std::optional<ts::PromptLookup> lookup;
  {
    Window window;
    lookup.emplace();
    lookup->append(history);
    expect(live_bytes > 0, "lookup allocations are tracked inside window");
  }
  expect(live_bytes > 0, "ending window preserves live lookup accounting");
  lookup.reset();
  expect(live_bytes == 0, "lookup destruction outside window releases tracked allocations");
}

// Missing tail removal leaks repeated positions; missing empty-key removal
// leaks changing suffixes, even though neither affects the visible drafts.
void rollback_memory(bool changing) {
  std::vector<std::int64_t> history(10000), suffix(1000);
  for (std::size_t i = 0; i < history.size(); ++i) history[i] = static_cast<std::int64_t>(i % 31);
  Measurement bytes;
  bool plateau = true;
  {
    Window window;
    ts::PromptLookup lookup;
    lookup.append(history);
    for (std::size_t round = 0; round <= 1000; ++round) {
      for (std::size_t i = 0; i < suffix.size(); ++i)
        suffix[i] = changing ? static_cast<std::int64_t>(100 + round * 1000 + i) : history[9000 + i];
      lookup.truncate(9000);
      lookup.append(suffix);
      if (round == 0) bytes.warm = live_bytes;
      if (!changing && round > 0)
        plateau = plateau && live_bytes <= bytes.warm + slack;
    }
    bytes.final = live_bytes;
    bytes.peak = peak_bytes;
  }
  expect(live_bytes == 0, "lookup destruction releases tracked allocations");
  print(changing ? "changing_suffix_memory_is_bounded" : "rollback_replay_memory_plateaus", bytes);
  if (changing) expect(bytes.final <= 2 * bytes.warm + slack, "changing_suffix_memory_is_bounded");
  else expect(plateau, "rollback_replay_memory_plateaus");
}

// Logical erasure alone must not retain the buckets, token buffer or large
// per-key vectors from a much longer history. Both unique and repeated keys.
void shortened_history_releases_capacity(bool unique) {
  std::vector<std::int64_t> history(100000);
  for (std::size_t i = 0; i < history.size(); ++i)
    history[i] = static_cast<std::int64_t>(unique ? i : i % 7);
  Measurement bytes;
  std::size_t empty = 0;
  {
    Window window;
    ts::PromptLookup lookup;
    lookup.append(std::span(history).first(100));
    bytes.warm = live_bytes;
    lookup.append(std::span(history).subspan(100));
    lookup.truncate(100);
    bytes.final = live_bytes;
    bytes.peak = peak_bytes;
    expect(bytes.final <= 4 * bytes.warm + slack, "shortened history releases excess capacity");
    lookup.truncate(0);
    empty = live_bytes;
    expect(empty <= 1024, "truncate(0) releases old history and index capacity");
    lookup.append(history);
    lookup.reset();
    expect(live_bytes <= 1024, "reset releases old history and index capacity");
  }
  print(unique ? "shortened_unique_history" : "shortened_repeated_history", bytes);
  std::printf("truncate(0): final=%zu bytes\n", empty);
  expect(live_bytes == 0, "shortened lookup destruction releases allocations");
}

// Fixed storage stands in for device state, without allocating in the measured
// region. Checkpoints are exact at every position; the sequential token is +1.
enum class Kind { periodic, turn, shared_prefix };
struct State {
  std::array<std::uint64_t, 2> positions{};
  std::size_t slot{};
  std::size_t pending{};
  std::size_t slot_count() const { return 2; }
  std::uint64_t capacity(std::size_t) const { return 1000000; }
  std::size_t active() const { return slot; }
  bool lost(std::size_t) const { return false; }
  void select(std::size_t target) { slot = target; }
  void reset(std::size_t target, bool) { positions[target] = 0; slot = target; }
  std::uint64_t best(std::size_t source, std::uint64_t at) const { return std::min(at, positions[source]); }
  void restore(std::uint64_t at) { positions[slot] = at; }
  std::optional<Kind> wanted(std::uint64_t) const { return std::nullopt; }
  std::uint64_t next_boundary(std::uint64_t, std::uint64_t to) const { return to; }
  void checkpoint(Kind) {}
  std::size_t checkpoint_limit(std::size_t) const { return 8; }
  void hint(std::size_t, std::uint64_t, Kind) {}
  void fork(std::size_t target, std::size_t, std::uint64_t at) { positions[target] = at; slot = target; }
};
ts::ReplicaHooks hooks(State& state, bool capable) {
  ts::ReplicaHooks result;
  result.position = [&] { return state.positions[state.slot]; };
  result.poisoned = [] { return false; };
  result.step = [&](std::int64_t token, bool want) { ++state.positions[state.slot]; return want ? token + 1 : -1; };
  result.chunk = [&](std::span<const std::int64_t> input) { state.positions[state.slot] += input.size(); };
  result.max_run_tokens = 200000;
  result.prefill = [&](std::span<const std::int64_t> input,
                       std::span<const std::pair<std::uint64_t, std::int64_t>>) {
    state.positions[state.slot] += input.size();
  };
  if (capable) {
    result.max_verify_rows = 4;
    result.verify = [&](std::span<const std::int64_t> input, const std::optional<ts::SamplingWords>&) {
      state.pending = input.size();
      state.positions[state.slot] += input.size();
      std::vector<std::int64_t> drawn;
      for (auto token : input) drawn.push_back(token + 1);
      return drawn;
    };
    result.commit = [&](std::size_t kept) {
      state.positions[state.slot] -= state.pending - kept;
      state.pending = 0;
    };
  }
  return result;
}

Measurement disabled_run(std::size_t length, bool capable, bool requested) {
  std::vector<std::int64_t> input(length);
  for (std::size_t i = 0; i < length; ++i) input[i] = static_cast<std::int64_t>(i);
  State state;
  ts::SessionReplica<State> replica(state, nullptr, hooks(state, capable));
  Measurement bytes;
  {
    Window window;
    ts::ReplicaSlotModel<State> main(replica, 0, nullptr, speculation(requested));
    ts::ReplicaSlotModel<State> side(replica, 1, nullptr, speculation(requested));
    expect(main.run(input, true) == static_cast<std::int64_t>(length), "disabled output equals sequential step");
    bytes.warm = live_bytes;
    expect(side.fork_from(main, length - 10) == length - 10, "disabled fork preserves checkpoint position");
    const std::int64_t feed = 10;
    expect(side.run(std::span(&feed, 1), true) == 11, "disabled fork output equals sequential step");
    expect(main.truncate(length - 20) == length - 20, "disabled truncate restores checkpoint");
    // A pending verify may be served through another wrapper of the same slot.
    // Disabling this wrapper's drafter must preserve that replica behavior.
    if (capable) {
      const std::array<std::int64_t, 3> inputs{1, 2, 3};
      expect(replica.verify(0, inputs, std::nullopt) == 2, "verify sequential first output");
      const std::int64_t next = 2;
      expect(main.run(std::span(&next, 1), true) == 3, "disabled wrapper serves accepted pending token");
      replica.resolve();
    }
    bytes.final = live_bytes;
    bytes.peak = peak_bytes;
  }
  // The replica (alive here) owns per-slot DSpark/carry state it allocates on
  // first use (drafts_, ahead_, activity_: a few hundred bytes per slot); the
  // wrappers' own allocations must all be gone.
  if (live_bytes > replica_state_bound) std::fprintf(stderr, "live_bytes=%zu\n", static_cast<std::size_t>(live_bytes));
  expect(live_bytes <= replica_state_bound, "disabled slot destruction releases allocations");
  return bytes;
}
void disabled_speculation_does_not_retain_lookup_history() {
  // Explicitly disabled on a capable replica and requested on an incapable one.
  for (const bool capable : {false, true}) {
    const auto small = disabled_run(10000, capable, !capable);
    const auto large = disabled_run(100000, capable, !capable);
    print(capable ? "disabled_10K" : "incapable_10K", small);
    print(capable ? "disabled_100K" : "incapable_100K", large);
    expect(large.warm <= small.warm + slack && large.final <= small.final + slack,
           "disabled_speculation_does_not_retain_lookup_history");
  }
}

// Guard fork independently of normal run: its source really has a lookup.
Measurement disabled_fork(std::size_t length) {
  std::vector<std::int64_t> input(length);
  for (std::size_t i = 0; i < length; ++i) input[i] = static_cast<std::int64_t>(i);
  State state;
  ts::SessionReplica<State> replica(state, nullptr, hooks(state, true));
  ts::ReplicaSlotModel<State> source(replica, 0, nullptr, speculation(true));
  source.run(input, false);  // fixture source history is outside the window
  Measurement bytes;
  {
    Window window;
    ts::ReplicaSlotModel<State> target(replica, 1);
    expect(target.fork_from(source, length) == length, "disabled target forks enabled source state");
    bytes.final = live_bytes;
    bytes.peak = peak_bytes;
  }
  expect(live_bytes == 0, "disabled fork target releases allocations");
  return bytes;
}
void disabled_fork_and_pending_do_not_retain_history() {
  const auto small = disabled_fork(10000), large = disabled_fork(100000);
  print("disabled_enabled_source_fork_10K", small);
  print("disabled_enabled_source_fork_100K", large);
  expect(large.final <= small.final + slack, "disabled fork does not copy enabled source lookup");
  State state;
  ts::SessionReplica<State> replica(state, nullptr, hooks(state, true));
  Measurement bytes;
  {
    Window window;
    ts::ReplicaSlotModel<State> target(replica, 0);
    const std::array<std::int64_t, 3> inputs{1, 2, 3};
    const std::int64_t feed = 2;
    for (int round = 0; round < 100000; ++round) {
      expect(replica.verify(0, inputs, std::nullopt) == 2, "pending first output equals sequential");
      expect(target.run(std::span(&feed, 1), true) == 3, "pending output equals sequential");
      replica.resolve();
      if (round == 9999) bytes.warm = live_bytes;
    }
    bytes.final = live_bytes;
    bytes.peak = peak_bytes;
  }
  print("disabled_pending_10K_to_100K", bytes);
  expect(bytes.final <= bytes.warm + slack, "disabled pending consumption does not grow lookup history");
  if (live_bytes > replica_state_bound) std::fprintf(stderr, "live_bytes=%zu\n", static_cast<std::size_t>(live_bytes));
  expect(live_bytes <= replica_state_bound, "disabled pending target releases allocations");
}

void benchmark() {
  for (const std::size_t length : {10000U, 100000U}) {
    std::vector<std::int64_t> history(length);
    for (std::size_t i = 0; i < history.size(); ++i) history[i] = static_cast<std::int64_t>(i % 31);
    ts::PromptLookup lookup;
    const auto start = std::chrono::steady_clock::now();
    lookup.append(history);
    const auto appended = std::chrono::steady_clock::now();
    for (int i = 0; i < 1000; ++i) {
      lookup.truncate(length - 1000);
      lookup.append(std::span(history).subspan(length - 1000));
    }
    const auto end = std::chrono::steady_clock::now();
    std::printf("%zuK history: append=%.3f ms; 1000 truncate/replay(1K)=%.3f ms\n", length / 1000,
                std::chrono::duration<double, std::milli>(appended - start).count(),
                std::chrono::duration<double, std::milli>(end - appended).count());
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--benchmark") { benchmark(); return 0; }
  oversized_allocations_fail_without_accounting();
  lookup_destruction_after_window_releases_allocations();
  rollback_memory(false);
  rollback_memory(true);
  shortened_history_releases_capacity(false);
  shortened_history_releases_capacity(true);
  disabled_speculation_does_not_retain_lookup_history();
  disabled_fork_and_pending_do_not_retain_history();
  std::printf("%s: %d failures\n", failures ? "FAIL" : "PASS", failures);
  return failures ? 1 : 0;
}
