// Host test of the TP2 session replica: a leader and a follower replica run
// on two threads over the in-process control link, each with its own toy
// model and state store. Every leader call must be replayed exactly by the
// follower (positions, tokens, checkpoints, chunks, layer-major prefill
// payloads, sampling words), including multi-frame commands; and Memory Rule
// H4 (memory_guard.hpp) refuses and cancels requests through the service.
// Fail-stop: a failed rank's process exits within its grace (fail_stop.hpp),
// and peer_closed() sees the peer's close of an idle TCP link.
#include "fail_stop.hpp"
#include "session_replica.hpp"
#include "../../../experiments/deepseek_v41/serve/resident_gate.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

// Track allocation requests only inside the bounded reassembly window. Frames
// are preallocated, so an aggregate insertion past the cap is directly visible.
namespace assembly_allocations {
thread_local bool tracking{};
thread_local std::size_t largest{};
}
[[gnu::noinline]] void* operator new(std::size_t size) {
  if (assembly_allocations::tracking)
    assembly_allocations::largest = std::max(assembly_allocations::largest, size);
  if (void* result = std::malloc(size ? size : 1)) return result;
  throw std::bad_alloc();
}
[[gnu::noinline]] void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { ::operator delete(pointer); }
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete[](void* pointer) noexcept { ::operator delete(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { ::operator delete(pointer); }

namespace tp2 = mirage::tp2_serving;
namespace service = mirage::model_service;

namespace {

int failures = 0;
void check(bool condition, const std::string& what) {
  if (condition) return;
  ++failures;
  std::fprintf(stderr, "FAILED: %s\n", what.c_str());
}

enum class Kind : std::uint8_t { periodic = 0, turn = 1, shared_prefix = 2 };

// One rank's "device": the token at every position of the active slot.
struct ToyModel {
  std::vector<std::int64_t> tokens;
  bool poisoned{};
  std::uint64_t forwards{}, chunk_calls{}, prefill_calls{}, prefill_tokens{};
  std::vector<std::pair<std::uint64_t, std::int64_t>> prefill_checkpoints;

  [[nodiscard]] std::uint64_t position() const { return tokens.size(); }
  [[nodiscard]] std::int64_t next() const {
    std::uint64_t hash = 1469598103934665603ULL;
    for (const auto token : tokens) hash = (hash ^ static_cast<std::uint64_t>(token)) * 1099511628211ULL;
    return static_cast<std::int64_t>(hash % 50000);
  }
  std::int64_t step(std::int64_t token, bool want) {
    tokens.push_back(token);
    ++forwards;
    return want ? next() : -1;
  }
};

// The subset of deepseek_v4_state::SessionStates the replica uses, with a
// periodic checkpoint every 5 positions and hints.
struct ToyStates {
  ToyModel& model;
  std::vector<std::uint64_t> capacities{100000, 40};
  std::size_t active_slot{};
  std::vector<std::vector<std::int64_t>> parked{{}, {}};
  std::vector<std::map<std::uint64_t, std::vector<std::int64_t>>> saved{{}, {}};
  std::vector<std::map<std::uint64_t, Kind>> hints{{}, {}};
  std::uint64_t taken{};
  std::vector<std::uint64_t> generations{1, 1};
  std::uint64_t mutations{};
  std::size_t main_checkpoint_limit{8}, side_checkpoint_limit{8};

  [[nodiscard]] std::size_t slot_count() const { return capacities.size(); }
  [[nodiscard]] std::uint64_t capacity(std::size_t slot) const { return capacities.at(slot); }
  [[nodiscard]] std::size_t active() const { return active_slot; }
  [[nodiscard]] bool exact_rollback() const { return true; }
  [[nodiscard]] bool lost(std::size_t) const { return false; }
  [[nodiscard]] std::size_t checkpoint_bytes() const { return 1; }
  [[nodiscard]] std::size_t checkpoint_limit(std::size_t slot) const {
    return slot == 0 ? main_checkpoint_limit : side_checkpoint_limit;
  }
  [[nodiscard]] std::uint64_t interval() const { return 5; }
  [[nodiscard]] std::size_t aux_bytes() const { return 1; }
  [[nodiscard]] std::size_t scratch_bytes() const { return 1; }

  void select(std::size_t slot) {
    ++mutations;
    if (slot == active_slot) return;
    parked.at(active_slot) = model.tokens;
    model.tokens = parked.at(slot);
    active_slot = slot;
  }
  void reset(std::size_t slot, bool full) {
    ++generations.at(slot);
    if (full) model.poisoned = false;
    select(slot);
    model.tokens.clear();
    saved.at(slot).clear();
    hints.at(slot).clear();
  }
  [[nodiscard]] std::uint64_t best(std::size_t slot, std::uint64_t position) const {
    std::uint64_t result = 0;
    for (const auto& [at, tokens] : saved.at(slot))
      if (at <= position) result = at;
    return result;
  }
  void restore(std::uint64_t position) {
    if (position == 0) {
      reset(active_slot, false);
      return;
    }
    model.tokens = saved.at(active_slot).at(position);
    for (auto item = saved.at(active_slot).begin(); item != saved.at(active_slot).end();)
      item = item->first > position ? saved.at(active_slot).erase(item) : std::next(item);
  }
  [[nodiscard]] std::optional<Kind> wanted(std::uint64_t position) const {
    if (position == 0 || saved.at(active_slot).count(position)) return std::nullopt;
    if (const auto hint = hints.at(active_slot).find(position); hint != hints.at(active_slot).end())
      return hint->second;
    if (position % 5 == 0) return Kind::periodic;
    return std::nullopt;
  }
  [[nodiscard]] std::uint64_t next_boundary(std::uint64_t from, std::uint64_t to) const {
    auto result = to;
    for (const auto& [at, kind] : hints.at(active_slot))
      if (at > from && at < result) result = at;
    const auto periodic = (from / 5 + 1) * 5;
    if (periodic > from && periodic < result) result = periodic;
    return result;
  }
  void checkpoint(Kind) {
    saved.at(active_slot)[model.position()] = model.tokens;
    ++taken;
  }
  void hint(std::size_t slot, std::uint64_t position, Kind kind) { hints.at(slot)[position] = kind; }
  // The target becomes active holding the source's checkpoint at `position`
  // (0: emptied); the source parks.
  void fork(std::size_t target, std::size_t source, std::uint64_t position) {
    ++mutations;
    ++generations.at(target);
    const auto& origin = source == active_slot ? model.tokens : parked.at(source);
    const auto state = position == 0 ? std::vector<std::int64_t>{} : saved.at(source).at(position);
    if (active_slot != target) parked.at(active_slot) = model.tokens;
    static_cast<void>(origin);
    active_slot = target;
    model.tokens = state;
    saved.at(target).clear();
    hints.at(target).clear();
    if (position != 0) saved.at(target)[position] = state;
    ++forks;
  }
  std::uint64_t forks{};
};

using Replica = tp2::SessionReplica<ToyStates>;

tp2::ReplicaHooks hooks(ToyModel& model, ToyStates& states, bool layer_major) {
  tp2::ReplicaHooks value;
  value.label = "toy";
  value.position = [&model] { return model.position(); };
  value.poisoned = [&model] { return model.poisoned; };
  value.step = [&model](std::int64_t token, bool want) { return model.step(token, want); };
  value.chunk = [&model](std::span<const std::int64_t> tokens) {
    model.tokens.insert(model.tokens.end(), tokens.begin(), tokens.end());
    ++model.chunk_calls;
  };
  value.max_run_tokens = layer_major ? 50000 : 7;
  value.draw = [&model](const tp2::SamplingWords& words, std::uint64_t position) {
    return static_cast<std::int64_t>((static_cast<std::uint64_t>(model.next()) + position +
                                      static_cast<std::uint64_t>(words[0] + words[1] + words[2])) %
                                     50000);
  };
  value.encode = [](const service::SamplingParams& params) -> std::optional<tp2::SamplingWords> {
    if (params.greedy()) return std::nullopt;
    return tp2::SamplingWords{static_cast<std::int64_t>(params.temperature * 1000),
                              static_cast<std::int64_t>(params.top_k),
                              static_cast<std::int64_t>(params.seed)};
  };
  if (layer_major)
    value.prefill = [&model, &states](std::span<const std::int64_t> tokens,
                                      std::span<const std::pair<std::uint64_t, std::int64_t>> checkpoints) {
      if (checkpoints.size() > states.checkpoint_limit(states.active()))
        throw std::runtime_error("open checkpoints exceed the slot's limit");
      model.tokens.insert(model.tokens.end(), tokens.begin(), tokens.end());
      // The real hook captures each checkpoint when its layers pass it.
      for (const auto& [at, kind] : checkpoints) {
        states.saved.at(states.active_slot)[at] =
            std::vector<std::int64_t>(model.tokens.begin(), model.tokens.begin() + static_cast<std::ptrdiff_t>(at));
        ++states.taken;
      }
      ++model.prefill_calls;
      model.prefill_tokens += tokens.size();
      model.prefill_checkpoints.insert(model.prefill_checkpoints.end(), checkpoints.begin(),
                                       checkpoints.end());
    };
  value.extension = [&model](const tp2::Command& command) {
    model.forwards += command.values.size();
  };
  return value;
}

std::vector<std::int64_t> sequence(std::size_t count, std::int64_t seed) {
  std::vector<std::int64_t> result(count);
  for (std::size_t index = 0; index < count; ++index)
    result[index] = static_cast<std::int64_t>((index * 7919 + static_cast<std::size_t>(seed)) % 50000);
  return result;
}

void run_scenario(bool layer_major) {
  const std::string mode = layer_major ? "layer-major" : "chunked";
  tp2::LoopbackLink link;
  ToyModel leader_model, follower_model;
  ToyStates leader_states{leader_model}, follower_states{follower_model};
  Replica leader(leader_states, &link.end(0), hooks(leader_model, leader_states, layer_major));
  Replica follower(follower_states, nullptr, hooks(follower_model, follower_states, layer_major));
  // The startup line declares the side slots' Rule-H term (per_slot_bytes =
  // prefix backup + its checkpoints).
  std::ostringstream description;
  leader.describe(description);
  check(description.str() ==
            "toy session slots=2 main_positions=100000 side_slots=1 side_positions=40 per_slot_bytes=9 "
            "aux_prefix_bytes=1 swap_scratch_bytes=1 rollback=exact checkpoint_bytes=1 checkpoints=8+8 interval=5\n",
        "describe: " + description.str());
  std::uint64_t follower_steps = 0;
  std::string follower_error;
  std::thread thread([&] {
    try {
      follower_steps = follower.follow(link.end(1));
    } catch (const std::exception& error) {
      follower_error = error.what();
    }
  });
  std::vector<std::int64_t> tokens;
  try {
    const auto run = [&](std::size_t slot, std::span<const std::int64_t> input, bool want,
                         std::optional<tp2::SamplingWords> sampling = std::nullopt) {
      for (std::size_t offset = 0; offset < input.size();) {
        const auto count = std::min(input.size() - offset, leader.max_run_tokens());
        const bool last = offset + count == input.size();
        const auto token = leader.run(slot, input.subspan(offset, count), want && last, sampling);
        if (want && last) tokens.push_back(token);
        offset += count;
      }
    };
    // The pre-serving warm-up: prefill, greedy and sampled steps, then a
    // reset that zeroes everything; rank 1 replays it like any request.
    const auto warm_prompt = sequence(3, 13);
    tp2::warm_up(leader, warm_prompt);
    check(leader.steps() == 3 && leader_model.forwards == 2 && leader_model.tokens.empty() &&
              leader_states.active() == 0 && leader_states.saved.at(0).empty() &&
              (layer_major ? leader_model.prefill_calls == 1 : leader_model.chunk_calls == 1),
          mode + " warm-up runs a prefill and two steps, then empties the slot");
    const auto prompt = sequence(23, 1);
    leader_states.hint(0, 12, Kind::turn);
    run(0, prompt, true);
    for (int step = 0; step < 4; ++step) {
      const std::int64_t token = tokens.back();
      run(0, std::span(&token, 1), true);
    }
    const tp2::SamplingWords words{700, 40, 1234};
    const std::int64_t sampled_input = tokens.back();
    run(0, std::span(&sampled_input, 1), true, words);
    // Rollback into the history, then replay and continue.
    const auto restored = leader.truncate(0, 17);
    check(restored == 15, mode + " truncate restores the checkpoint at 15");
    const std::vector<std::int64_t> history(leader_model.tokens.begin(), leader_model.tokens.end());
    const auto replay = sequence(9, 3);
    run(0, replay, true);
    // The auxiliary slot, then back to the main slot.
    run(1, sequence(11, 5), true);
    run(0, sequence(3, 7), true);
    // A fork: the side slot starts from the main slot's checkpoint at or
    // below 23 (periodic every 5: 20), rank 1 replays it.
    const auto from = leader.fork(1, 0, 23);
    check(from == 20 && leader_states.active() == 1 && leader_model.tokens.size() == 20 &&
              leader_states.saved.at(1).size() == 1 && leader_states.forks == 1,
          mode + " fork restores the source's checkpoint at or below the position");
    run(1, sequence(5, 3), true);
    check(leader.fork(1, 0, 3) == 0 && leader_model.tokens.empty(), mode + " fork below every checkpoint empties");
    run(1, sequence(4, 5), true);
    // A model-defined command.
    const auto model_values = sequence(40000, 9);
    leader.send_model(0, model_values);
    leader_model.forwards += model_values.size();
    // A model command between two token steps (e.g. the per-request
    // statistics): the next step is not greedy-checked on either rank.
    leader.send_model(tp2::session_stats_end, {});
    const std::int64_t after_model = tokens.back();
    run(0, std::span(&after_model, 1), true);
    // A very long prompt after a reset (multi-frame layer-major payload).
    leader.reset(0);
    run(0, sequence(layer_major ? 21000 : 300, 11), true);
    leader.close();
  } catch (const std::exception& error) {
    check(false, mode + " leader: " + error.what());
    link.abort();
  }
  thread.join();
  check(follower_error.empty(), mode + " follower: " + follower_error);
  check(follower_steps == leader.steps(), mode + " step counts agree");
  check(leader_model.tokens == follower_model.tokens, mode + " histories agree");
  check(leader_states.saved == follower_states.saved, mode + " checkpoints agree");
  check(leader_states.parked == follower_states.parked, mode + " parked slots agree");
  check(leader_model.forwards == follower_model.forwards, mode + " forward counts agree");
  check(leader_model.chunk_calls == follower_model.chunk_calls, mode + " chunk counts agree");
  check(leader_model.prefill_calls == follower_model.prefill_calls &&
            leader_model.prefill_tokens == follower_model.prefill_tokens &&
            leader_model.prefill_checkpoints == follower_model.prefill_checkpoints,
        mode + " layer-major prefill payloads agree");
  check(layer_major ? leader_model.prefill_calls >= 4 && leader_model.chunk_calls == 0
                    : leader_model.chunk_calls >= 4 && leader_model.prefill_calls == 0,
        mode + " takes its prefill path");
  if (layer_major) {
    bool turn_hint = false, ordered = true;
    for (std::size_t index = 0; index < leader_model.prefill_checkpoints.size(); ++index) {
      const auto& [at, kind] = leader_model.prefill_checkpoints[index];
      turn_hint |= at == 12 && kind == static_cast<std::int64_t>(Kind::turn);
      ordered &= at % 5 == 0 || kind != static_cast<std::int64_t>(Kind::periodic);
    }
    check(turn_hint && ordered, "layer-major checkpoints include the turn hint and periodic points");
  }
  check(tokens.size() >= 8, mode + " produced tokens");
}

void long_commands() {
  tp2::LoopbackLink link;
  const auto values = tp2::session_max_values * 2 + 5;
  std::vector<std::int64_t> sent(values);
  for (std::size_t index = 0; index < values; ++index) sent[index] = static_cast<std::int64_t>(index * 3);
  tp2::send_long(link.end(0), tp2::session_model, 6, 42, sent);
  tp2::send_long(link.end(0), tp2::session_run, 1, 43, std::span(sent).first(3));
  const auto first = tp2::receive_long(link.end(1));
  check(first.opcode == tp2::session_model && first.flags == 6 && first.position == 42 &&
            first.values == sent,
        "multi-frame command reassembles");
  const auto second = tp2::receive_long(link.end(1));
  check(second.opcode == tp2::session_run && second.flags == 1 && second.position == 43 &&
            second.values.size() == 3,
        "single-frame command passes through");
}

// Memory Rule H4: the guard's thresholds, then the whole protocol-v2 path
// (serve_leader -> SessionEngine -> ReplicaSlotModel) with a fake MemAvailable:
// the serving thread (admission) sees 10 GiB for the first request and 7 GiB
// afterwards, the watchdog sees 5 GiB only while r1 is admitted (default
// limits: 8 / 6 / 4 GiB). Request r1 is admitted and then
// cancelled by the watchdog; r2 is refused before it touches its slot.
void memory_guard() {
  constexpr std::uint64_t gib = 1ULL << 30;
  {
    const tp2::MemoryGuard::Limits defaults;
    check(defaults.refuse == 8 * gib && defaults.cancel == 6 * gib && defaults.abort == 4 * gib,
          "H4 defaults are the Rule H floor 8 GiB, cancel 6, abort 4");
    std::atomic<std::uint64_t> value{10 * gib};
    tp2::MemoryGuard guard({8 * gib, 6 * gib, 0}, "test", std::cerr, [&] { return value.load(); },
                           std::chrono::milliseconds(1));
    bool refused = false;
    guard.admit();
    value = 7 * gib;
    try {
      guard.admit();
    } catch (const service::RequestRejected&) {
      refused = true;
    }
    check(refused, "H4 refuses below 8 GiB");
    std::atomic_bool cancel{false};
    guard.watch(&cancel);
    value = 7 * gib;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    check(!cancel.load(), "H4 keeps a request between 6 and 8 GiB");
    value = 5 * gib;
    for (int wait = 0; wait < 1000 && !cancel.load(); ++wait)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    check(cancel.load(), "H4 cancels the running request below 6 GiB");
    guard.watch(nullptr);
  }
  const auto serving = std::this_thread::get_id();
  std::atomic<int> admissions{0};
  std::atomic_bool admitted_request{false};
  tp2::MemoryGuard guard(
      {8 * gib, 6 * gib, 0}, "test", std::cerr,
      [&]() -> std::uint64_t {
        if (std::this_thread::get_id() != serving) return (admitted_request ? 5 : 10) * gib;
        return admissions.fetch_add(1) == 0 ? 10 * gib : 7 * gib;
      },
      std::chrono::milliseconds(1));
  tp2::MemoryGuard worker_guard({}, "worker", std::cerr, [] { return 10 * gib; });
  tp2::LoopbackLink link;
  ToyModel leader_model, follower_model;
  ToyStates leader_states{leader_model}, follower_states{follower_model};
  Replica leader(leader_states, &link.end(0), hooks(leader_model, leader_states, true));
  Replica follower(follower_states, nullptr, hooks(follower_model, follower_states, true));
  std::string follower_error;
  std::thread thread([&] {
    try {
      follower.follow(link.end(1), &worker_guard);
    } catch (const std::exception& error) {
      follower_error = error.what();
      link.abort();
    }
  });
  std::istringstream input(
      R"({"schema_version":2,"op":"generate","request_id":"r1","slot":0,"keep":0,)"
      R"("keep_digest":"cbf29ce484222325","append":[1,2,3],"eos_ids":[99999],"max_new_tokens":90000})"
      "\n"
      R"({"schema_version":2,"op":"generate","request_id":"r2","slot":1,"keep":0,)"
      R"("keep_digest":"cbf29ce484222325","append":[4,5],"eos_ids":[99999],"max_new_tokens":4})"
      "\n");
  std::ostringstream output, log;
  try {
    // Vocabulary 100,000: the toy emits ids below 50,000, so EOS 99,999 never ends r1.
    tp2::serve_leader(leader, "toy", 100000, {}, input, output, log, &guard,
                      [&](std::string_view) { admitted_request = true; },
                      [&](std::string_view) {
                        admitted_request = false;
                        return std::string("{}");
                      });
    leader.close();
  } catch (const std::exception& error) {
    check(false, std::string("H4 serve: ") + error.what());
    link.abort();
  }
  thread.join();
  check(follower_error.empty(), "H4 follower: " + follower_error);
  // One event per line (keys sorted): r1's done line, r2's error line.
  const auto has_line = [&](std::initializer_list<const char*> parts) {
    std::istringstream lines(output.str());
    for (std::string line; std::getline(lines, line);) {
      bool all = true;
      for (const char* part : parts) all &= line.find(part) != std::string::npos;
      if (all) return true;
    }
    return false;
  };
  check(has_line({R"("event":"done")", R"("request_id":"r1")", R"("stop_reason":"cancelled")"}),
        "H4 cancels r1 through the service");
  check(has_line({R"("event":"error")", R"("request_id":"r2")", "Memory Rule H4"}),
        "H4 refuses r2 through the service");
  if (failures != 0) std::fprintf(stderr, "service events:\n%s\nlog:\n%s\n", output.str().substr(0, 1500).c_str(), log.str().c_str());
  check(leader_model.tokens == follower_model.tokens, "H4 ranks stay in lockstep");
}

// Worker-only admission regression: real replicas, control link and stdio service.
void worker_memory_admission() {
  constexpr std::uint64_t gib = 1ULL << 30;
  for (const auto available : {7 * gib, 5 * gib}) {
    std::ostringstream head_log, worker_log;
    tp2::MemoryGuard head_guard({}, "head", head_log, [] { return 10 * gib; });
    tp2::MemoryGuard worker_guard({}, "worker", worker_log, [=] { return available; });
    tp2::LoopbackLink link;
    ToyModel head_model, worker_model;
    ToyStates head_states{head_model}, worker_states{worker_model};
    Replica head(head_states, &link.end(0), hooks(head_model, head_states, true));
    Replica worker(worker_states, nullptr, hooks(worker_model, worker_states, true));
    std::string worker_error;
    std::uint64_t worker_steps{};
    std::thread thread([&] {
      try { worker_steps = worker.follow(link.end(1), &worker_guard); }
      catch (const std::exception& error) { worker_error = error.what(); link.abort(); }
    });
    std::istringstream input(R"({"schema_version":2,"op":"generate","request_id":"worker-low","slot":0,"keep":0,"keep_digest":"cbf29ce484222325","append":[1,2,3],"eos_ids":[99999],"max_new_tokens":200})" "\n");
    std::ostringstream output, log;
    try {
      tp2::serve_leader(head, "toy", 100000, {}, input, output, log, &head_guard);
      head.close();
    } catch (...) { link.abort(); thread.join(); throw; }
    thread.join();
    const bool rejected = output.str().find("\"event\":\"error\"") != std::string::npos;
    const auto forward_steps = head.steps() + worker_steps;
    const bool histories_unchanged = head_model.tokens.empty() && worker_model.tokens.empty();
    std::cerr << "worker-only " << available / gib << " GiB: rejected=" << rejected
              << " forward_steps=" << forward_steps << " histories_unchanged=" << histories_unchanged << '\n';
    assert(worker_error.empty());
    assert(rejected && forward_steps == 0 && histories_unchanged);
  }
}

// Real H4 local/peer refusal through SessionEngine and protocol v2 must be
// retryable without reset, preserving the established history and digest.
void memory_admission_retry() {
  constexpr std::uint64_t gib = 1ULL << 30;
  for (const bool local : {false, true}) {
    std::atomic<std::uint64_t> head_available{10 * gib}, worker_available{10 * gib};
    std::ostringstream head_log, worker_log;
    tp2::MemoryGuard head_guard({}, "head", head_log, [&] { return head_available.load(); });
    tp2::MemoryGuard worker_guard({}, "worker", worker_log, [&] { return worker_available.load(); });
    tp2::LoopbackLink link;
    ToyModel head_model, worker_model;
    ToyStates head_states{head_model}, worker_states{worker_model};
    Replica head(head_states, &link.end(0), hooks(head_model, head_states, true));
    Replica worker(worker_states, nullptr, hooks(worker_model, worker_states, true));
    std::exception_ptr error;
    std::thread thread([&] {
      try { worker.follow(link.end(1), &worker_guard); }
      catch (...) { error = std::current_exception(); link.abort(); }
    });
    try {
      tp2::ReplicaSlotModel<ToyStates> slot(head, 0, &head_guard);
      service::SessionEngine engine({&slot}, 100000);
      std::atomic_bool cancel{false};
      service::GenerateCommand first{"initial", 0, 0, service::history_digest_seed, {1, 2, 3}, {99999}, 1};
      engine.generate(first, {}, cancel);
      const auto before = head_model.tokens;
      const auto kept_digest = engine.digest(0);
      const auto steps = head.steps();
      auto next = first;
      next.keep = 3;
      next.keep_digest = kept_digest;
      next.append = {4};
      (local ? head_available : worker_available) = 7 * gib;
      bool refused = false;
      try { engine.generate(next, {}, cancel); }
      catch (const service::RequestRejected&) { refused = true; }
      static_cast<void>(head.peer_memory());
      assert(refused && head.steps() == steps && head_model.tokens == before && worker_model.tokens == before &&
             engine.digest(0) == kept_digest);
      head_available = worker_available = 10 * gib;
      // Same engine through stdio: refuse once again, then clear pressure and
      // retry with precisely the digest established before either refusal.
      std::ostringstream hex;
      hex << std::hex << kept_digest;
      const auto line = [&](const char* id) {
        return std::string(R"({"schema_version":2,"op":"generate","request_id":")") + id +
          R"(","slot":0,"keep":3,"keep_digest":")" + hex.str() +
          R"(","append":[4],"eos_ids":[99999],"max_new_tokens":1})" "\n";
      };
      service::SessionBackendInfo info{"toy", 100000, {100000}, true, 1};
      int requests = 0;
      info.watch_request = [&](std::atomic_bool* flag) {
        if (!flag) return;
        (local ? head_available : worker_available) = requests++ == 0 ? 7 * gib : 10 * gib;
        assert(head_model.tokens == before && engine.digest(0) == kept_digest);
      };
      std::istringstream input(line("refused") + line("retry"));
      std::ostringstream output;
      service::serve_session_stdio(engine, info, input, output);
      const auto text = output.str();
      check(text.find("Memory Rule H4") != std::string::npos, "actual guard refused before model work");
      check(text.find(R"("event":"done","forward_steps":1)") != std::string::npos &&
                text.find(R"("request_id":"retry","reused":3)") != std::string::npos,
            "actual local/peer admission retry succeeds through stdio");
      static_cast<void>(head.peer_memory());
      check(head_model.tokens == std::vector<std::int64_t>({1, 2, 3, 4}) &&
                worker_model.tokens == head_model.tokens && engine.history(0).size() == 4,
            "actual guard retry preserves both ranks and committed history");
      head.close();
    } catch (...) { link.abort(); thread.join(); throw; }
    thread.join();
    if (error) std::rethrow_exception(error);
  }
}

// Memory changes happen in the Worker model hook, making the run boundary
// deterministic without replacing replica, service, link, or guard behavior.
void worker_memory_cancellation() {
  constexpr std::uint64_t gib = 1ULL << 30;
  for (const bool layer_major : {false, true})
  for (const int mode : {0, 1, 2, 3}) {
    std::atomic<std::uint64_t> available{mode == 3 ? 8 * gib : 10 * gib};
    std::ostringstream head_log, worker_log;
    tp2::MemoryGuard head_guard({}, "head", head_log, [] { return 10 * gib; });
    tp2::MemoryGuard worker_guard({}, "worker", worker_log, [&] { return available.load(); });
    tp2::LoopbackLink link;
    ToyModel head_model, worker_model;
    ToyStates head_states{head_model}, worker_states{worker_model};
    auto wh = hooks(worker_model, worker_states, layer_major);
    auto hh = hooks(head_model, head_states, layer_major);
    wh.max_run_tokens = hh.max_run_tokens = 7;
    std::atomic_bool recovering{false};
    const auto step = wh.step;
    wh.step = [&](std::int64_t token, bool want) {
      const auto result = step(token, want);
      if (!recovering && worker_model.forwards >= 5) available = (mode == 3 ? 6 : 5) * gib;
      return result;
    };
    const auto chunk = wh.chunk;
    wh.chunk = [&](std::span<const std::int64_t> tokens) {
      chunk(tokens);
      if (!recovering && (mode == 1 || mode == 2)) available = 5 * gib;
    };
    if (wh.prefill) {
      const auto prefill = wh.prefill;
      wh.prefill = [&, prefill](auto tokens, auto checkpoints) {
        prefill(tokens, checkpoints);
        if (!recovering && (mode == 1 || mode == 2)) available = 5 * gib;
      };
    }
    Replica head(head_states, &link.end(0), std::move(hh));
    Replica worker(worker_states, nullptr, std::move(wh));
    std::string worker_error;
    std::uint64_t worker_steps{};
    std::thread thread([&] {
      try { worker_steps = worker.follow(link.end(1), &worker_guard); }
      catch (const std::exception& error) { worker_error = error.what(); link.abort(); }
    });
    tp2::ReplicaSlotModel<ToyStates> slot(head, 0, &head_guard);
    service::SessionEngine engine({&slot}, 100000);
    std::atomic_bool cancel{false};
    head_guard.watch(&cancel);
    service::GenerateCommand command{"memory", 0, 0, service::history_digest_seed,
                                     sequence(mode == 2 ? 20 : 3, 1), {99999}, 200};
    try {
      const auto result = engine.generate(command, {}, cancel);
      // Barrier before inspecting the Worker model even on the old implementation.
      static_cast<void>(head.peer_memory());
      auto worker_digest = service::history_digest_seed;
      for (const auto token : worker_model.tokens) worker_digest = service::history_digest_push(worker_digest, token);
      const auto leader_digest = engine.digest(0);
      std::cerr << "worker drop mode=" << mode << " completion_tokens=" << result.completion_tokens
                << " cancelled=" << (result.stop == service::SessionStopReason::cancelled) << '\n';
      if (mode == 3) {
        assert(result.stop == service::SessionStopReason::max_new_tokens && result.completion_tokens == 200);
      } else {
        assert(result.stop == service::SessionStopReason::cancelled && result.completion_tokens < 200 &&
               leader_digest == worker_digest);
        if (mode == 1 || mode == 2) assert(result.completion_tokens == 0);
        if (mode == 2) assert(result.position == 7);
      }
      assert(head_model.tokens == worker_model.tokens);
      recovering = true; // Worker is waiting for its next command after the barrier.
      available = 10 * gib;
      head_guard.watch(nullptr);
      cancel = false;
      head_guard.watch(&cancel);
      command.max_new_tokens = 2;
      const auto recovered = engine.generate(command, {}, cancel);
      assert(recovered.stop == service::SessionStopReason::max_new_tokens && recovered.completion_tokens == 2);
      head.close();
    } catch (...) { head_guard.watch(nullptr); link.abort(); thread.join(); throw; }
    head_guard.watch(nullptr);
    thread.join();
    assert(worker_error.empty() && head.steps() == worker_steps && head_model.tokens == worker_model.tokens);
  }
}

void missing_worker_guard() {
  tp2::LoopbackLink link;
  ToyModel model;
  ToyStates states{model};
  Replica worker(states, nullptr, hooks(model, states, false));
  link.end(0).send(tp2::session_health, 0, 0, {});
  bool failed = false;
  try { worker.follow(link.end(1)); }
  catch (const std::runtime_error& error) {
    failed = std::string(error.what()).find("requires a Worker memory guard") != std::string::npos;
  }
  assert(failed && model.tokens.empty() && worker.steps() == 0);
}

void malformed_health_request() {
  for (const unsigned mode : {0, 1, 2, 3, 4}) {
    tp2::LoopbackLink link;
    ToyModel model;
    ToyStates states{model};
    Replica worker(states, nullptr, hooks(model, states, false));
    std::ostringstream log;
    tp2::MemoryGuard guard({}, "worker", log, [=] {
      return mode == 4 ? std::numeric_limits<std::uint64_t>::max() : 10ULL << 30;
    });
    const std::vector<std::int64_t> payload = mode == 2 ? std::vector<std::int64_t>{1} : std::vector<std::int64_t>{};
    link.end(0).send(tp2::session_health, mode == 0 ? 1 : mode == 1 ? tp2::session_continued : 0,
                     mode == 3 ? 1 : 0, payload);
    bool failed = false;
    try { worker.follow(link.end(1), &guard); }
    catch (const std::runtime_error&) { failed = true; }
    assert(failed && worker.steps() == 0 && model.tokens.empty());
  }
}

void single_rank_memory() {
  constexpr std::uint64_t gib = 1ULL << 30;
  std::atomic<std::uint64_t> available{7 * gib};
  std::ostringstream log;
  tp2::MemoryGuard guard({}, "single", log, [&] { return available.load(); }, std::chrono::milliseconds(1));
  ToyModel model;
  ToyStates states{model};
  Replica replica(states, nullptr, hooks(model, states, false));
  tp2::ReplicaSlotModel<ToyStates> slot(replica, 0, &guard);
  service::SessionEngine engine({&slot}, 100000);
  service::GenerateCommand command{"single", 0, 0, service::history_digest_seed, {1, 2, 3}, {99999}, 2};
  std::atomic_bool cancel{false};
  guard.watch(&cancel);
  bool rejected = false;
  try { static_cast<void>(engine.generate(command, {}, cancel)); }
  catch (const service::RequestRejected&) { rejected = true; }
  assert(rejected && replica.steps() == 0 && engine.history(0).empty() && !replica.peer_memory());
  available = 8 * gib;
  assert(!guard.sample().refuse);
  const auto result = engine.generate(command, {}, cancel);
  assert(result.stop == service::SessionStopReason::max_new_tokens);
  available = 6 * gib;
  assert(!guard.sample().cancel);
  // Remote observation affects only the currently watched request.
  guard.observe_peer({5 * gib, true, true});
  assert(cancel);
  guard.watch(nullptr);
  std::atomic_bool next{false};
  guard.observe_peer({5 * gib, true, true});
  guard.watch(&next);
  assert(!next);
  guard.watch(nullptr);
}

// Each host retains its independent fatal floor, even without an active request.
void memory_abort() {
  std::array<int, 2> ready{};
  assert(::pipe(ready.data()) == 0);
  const pid_t child = ::fork();
  assert(child >= 0);
  if (child == 0) {
    ::close(ready[0]);
    std::atomic<std::uint64_t> available{4ULL << 30};
    tp2::MemoryGuard guard({}, "memory abort test", std::cerr, [&] { return available.load(); },
                           std::chrono::milliseconds(1));
    std::this_thread::sleep_for(std::chrono::milliseconds(20)); // exactly 4 GiB survives
    const char survived = 1;
    assert(::write(ready[1], &survived, 1) == 1);
    available = 3ULL << 30;
    ::sleep(5);
    std::_Exit(10);
  }
  ::close(ready[1]);
  char survived{};
  assert(::read(ready[0], &survived, 1) == 1 && survived == 1);
  ::close(ready[0]);
  int status{};
  assert(::waitpid(child, &status, 0) == child);
  assert(WIFEXITED(status) && WEXITSTATUS(status) == 3);
}

// Fail-stop: a child arms a FailStop (200 ms grace) and then idles as a rank
// waiting for work would; it must exit with fail_stop_exit_status after the
// grace. Runs first: fork() while this process has no other thread.
void fail_stop() {
  const auto started = std::chrono::steady_clock::now();
  const pid_t child = ::fork();
  if (child == 0) {
    tp2::FailStop stop("fail-stop test", std::cerr, std::chrono::milliseconds(200));
    stop.fail("first reason");
    stop.fail("second reason (not reported)");
    if (!stop.failed()) std::_Exit(10);
    for (;;) std::this_thread::sleep_for(std::chrono::seconds(1));
  }
  check(child > 0, "fork for the fail-stop test");
  if (child <= 0) return;
  int status = 0;
  pid_t reaped = 0;
  while ((reaped = ::waitpid(child, &status, WNOHANG)) == 0 &&
         std::chrono::steady_clock::now() - started < std::chrono::seconds(10))
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  if (reaped == 0) {
    ::kill(child, SIGKILL);
    ::waitpid(child, &status, 0);
  }
  const auto elapsed = std::chrono::steady_clock::now() - started;
  check(reaped == child && WIFEXITED(status) &&
            WEXITSTATUS(status) == tp2::fail_stop_exit_status,
        "fail-stop exits with its status");
  check(elapsed >= std::chrono::milliseconds(200) && elapsed < std::chrono::seconds(5),
        "fail-stop exits after its grace");
}

// peer_closed() on a TCP pair (the collective's bootstrap transport): an idle
// open link and readable data are not a closure; the peer's close is.
void peer_close_probe() {
  const int listener = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  socklen_t length = sizeof(address);
  const bool listening =
      listener >= 0 &&
      ::bind(listener, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0 &&
      ::listen(listener, 1) == 0 &&
      ::getsockname(listener, reinterpret_cast<sockaddr*>(&address), &length) == 0;
  const int client = listening ? ::socket(AF_INET, SOCK_STREAM, 0) : -1;
  const bool connected =
      client >= 0 &&
      ::connect(client, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0;
  const int server = connected ? ::accept(listener, nullptr, nullptr) : -1;
  if (listener >= 0) ::close(listener);
  check(server >= 0, "TCP pair for the close probe");
  if (server < 0) {
    if (client >= 0) ::close(client);
    return;
  }
  check(!tp2::peer_closed(server), "an idle open link is not closed");
  const char byte = 7;
  check(::send(client, &byte, 1, 0) == 1, "close probe: data sent");
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  check(!tp2::peer_closed(server), "readable data is not a closure");
  char received{};
  check(::recv(server, &received, 1, 0) == 1 && received == byte, "close probe: data received");
  ::close(client);
  bool closed = false;
  for (int wait = 0; wait < 200 && !closed; ++wait) {
    closed = tp2::peer_closed(server);
    if (!closed) std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  check(closed, "the peer's close is seen");
  check(tp2::peer_closed(-1), "a released descriptor counts as closed");
  ::close(server);
}

}  // namespace

// ---- speculative verify (speculation.hpp, design §8.1) ----------------------
// A toy model whose next token repeats the history with period 7 after a
// pseudo-random head (prompt lookup then drafts, and the drafts are often
// right), with an optional seeded "sampler"; verify pushes the rows
// provisionally and reports J valid rows (a rotating truncation exercises
// miss-aware invalid rows); commit keeps rows 0 .. e-1. The token streams of the
// slot model with speculation on must equal the plain one exactly, greedy and
// sampled, across requests, rollbacks and forks, and rank 1 must replay it all.
struct CopyModel {
  std::vector<std::int64_t> tokens;
  std::uint64_t forwards{}, verify_calls{}, joint_calls{};
  std::size_t pending{};  // provisional rows of the last verify
  std::size_t widest{};   // D2: the largest verify (rows) the mock ran
  // G1: this rank's hook order: D draft step, V verify, J joint verify, W word
  // (the collective order every rank must share).
  std::string order;
  std::vector<std::pair<std::size_t, std::size_t>> joint_rows;  // J1: (slot, rows) of the last joint verify
  bool truncating{};
  [[nodiscard]] std::uint64_t position() const { return tokens.size(); }
  [[nodiscard]] std::int64_t next() const {
    if (tokens.size() >= 7 && tokens.size() % 11 != 0) return tokens[tokens.size() - 7];
    std::uint64_t hash = 1469598103934665603ULL;
    for (const auto token : tokens) hash = (hash ^ static_cast<std::uint64_t>(token)) * 1099511628211ULL;
    return static_cast<std::int64_t>(hash % 50);
  }
  [[nodiscard]] std::int64_t draw(const tp2::SamplingWords& words) const {
    // Deterministic in (logits = next(), position, words): a toy Philox stand-in.
    const auto mix = static_cast<std::uint64_t>(next()) * 31 + position() * 7 +
                     static_cast<std::uint64_t>(words[0] + words[1] + words[2]);
    return mix % 3 == 0 ? static_cast<std::int64_t>(mix % 50) : next();
  }
};

struct CopyStates {
  CopyModel& model;
  std::size_t active_slot{};
  std::vector<std::vector<std::int64_t>> parked{{}, {}};
  std::vector<std::map<std::uint64_t, std::vector<std::int64_t>>> saved{{}, {}};
  std::vector<std::uint64_t> generations{1, 1};  // resident bank snapshots
  // J1: more banks (before the replica is built); two by default.
  void resize(std::size_t slots) {
    parked.resize(slots);
    saved.resize(slots);
    generations.resize(slots, 1);
  }
  [[nodiscard]] std::size_t slot_count() const { return parked.size(); }
  [[nodiscard]] std::uint64_t capacity(std::size_t) const { return 4000; }
  [[nodiscard]] std::size_t active() const { return active_slot; }
  [[nodiscard]] bool exact_rollback() const { return true; }
  [[nodiscard]] bool lost(std::size_t) const { return false; }
  [[nodiscard]] std::size_t checkpoint_bytes() const { return 1; }
  [[nodiscard]] std::size_t checkpoint_limit(std::size_t) const { return 64; }
  // D2: the wide modes set 39 (= 3 x 13, so the rollback targets below keep
  // their checkpoints) so a 16-row span fits between two periodic checkpoints.
  std::uint64_t period{13};
  [[nodiscard]] std::uint64_t interval() const { return period; }
  [[nodiscard]] std::size_t aux_bytes() const { return 1; }
  [[nodiscard]] std::size_t scratch_bytes() const { return 1; }
  void select(std::size_t slot) {
    if (slot == active_slot) return;
    parked.at(active_slot) = model.tokens;
    model.tokens = parked.at(slot);
    active_slot = slot;
  }
  void reset(std::size_t slot, bool) {
    ++generations.at(slot);
    select(slot);
    model.tokens.clear();
    saved.at(slot).clear();
  }
  [[nodiscard]] std::uint64_t best(std::size_t slot, std::uint64_t position) const {
    std::uint64_t result = 0;
    for (const auto& [at, tokens] : saved.at(slot))
      if (at <= position) result = at;
    return result;
  }
  // The slot's history as the bank sees it (active: the model's).
  [[nodiscard]] const std::vector<std::int64_t>& history(std::size_t slot) const {
    return slot == active_slot ? model.tokens : parked.at(slot);
  }
  void restore(std::uint64_t position) {
    if (position == 0) {
      reset(active_slot, false);
      return;
    }
    model.tokens = saved.at(active_slot).at(position);
    for (auto item = saved.at(active_slot).begin(); item != saved.at(active_slot).end();)
      item = item->first > position ? saved.at(active_slot).erase(item) : std::next(item);
  }
  [[nodiscard]] std::optional<Kind> wanted(std::uint64_t position) const {
    if (position == 0 || saved.at(active_slot).count(position)) return std::nullopt;
    return position % period == 0 ? std::optional<Kind>(Kind::periodic) : std::nullopt;
  }
  [[nodiscard]] std::uint64_t next_boundary(std::uint64_t from, std::uint64_t to) const {
    const auto periodic = (from / period + 1) * period;
    return periodic > from && periodic < to ? periodic : to;
  }
  void checkpoint(Kind) { saved.at(active_slot)[model.position()] = model.tokens; }
  void hint(std::size_t, std::uint64_t, Kind) {}
  void fork(std::size_t target, std::size_t source, std::uint64_t position) {
    const auto state = position == 0 ? std::vector<std::int64_t>{} : saved.at(source).at(position);
    if (active_slot != target) parked.at(active_slot) = model.tokens;
    active_slot = target;
    ++generations.at(target);
    model.tokens = state;
    saved.at(target).clear();
    if (position != 0) saved.at(target)[position] = state;
  }
};

// A mock DSpark drafter for one rank (ReplicaHooks::draft*): its "window"
// per slot maps committed positions to the rows' main_hidden stand-in (the
// token fed there, read from the rank's model history, which the replica
// guarantees holds exactly the committed rows when draft() runs). Drafts are
// the CopyModel's own sequential predictions (an oracle) with deterministic
// corruptions: a wrong second draft at some anchors (a rejection the accept
// rule must catch), a negative third draft at others (the Markov kernel's
// invalid token: the k rule must cut there) and a low confidence at others
// (the k rule must stop short). `corrupt` makes this rank's drafts differ from
// the other rank's (the follower mismatch must fail closed).
struct CopyStates;
const std::vector<std::int64_t>& slot_history(const CopyStates& states, std::size_t slot);
struct MockDrafter {
  explicit MockDrafter(CopyModel& m) : model(m) {}
  CopyModel& model;
  // J1: the bank, so a draft step may name a slot that is not active (the
  // joint commit's passengers); without it the active slot's history.
  const CopyStates* states{};
  std::size_t window{16};
  std::size_t count{5};  // drafts per step (D2 wide modes: 15, the 16-row span)
  std::array<std::map<std::uint64_t, std::int64_t>, 3> rings;
  bool corrupt{};
  std::uint64_t draft_calls{}, window_calls{}, truncates{}, forks{}, clears{}, saves{}, restores{};
  std::uint64_t last_anchor{};
  // V2 coupled drafts: draft steps that received sampling words (the drafts are
  // then the oracle's own draws with them, CopyModel::draw at each position)
  // and the words of the last one.
  std::uint64_t coupled_calls{};
  std::optional<tp2::SamplingWords> last_words;
  // M14: the entries a draft step over [first, first + rows) may overwrite or
  // evict (positions [first - window, first + rows)), until draft_restore.
  struct Saved {
    std::size_t slot{};
    std::uint64_t lo{}, hi{};
    std::map<std::uint64_t, std::int64_t> entries;
  };
  std::optional<Saved> saved;

  tp2::ReplicaDraft draft(const tp2::ReplicaDraftRequest& request) {
    // The rows are committed history, or (an early draft step, M14) the
    // accepted rows of the pending verify: the anchor then lies below the
    // provisional position.
    const auto& history = states ? slot_history(*states, request.slot) : model.tokens;
    if (request.rows == 0 || request.anchor + 1 > history.size() ||
        (request.anchor + 1 != history.size() && model.pending == 0) || request.slot >= rings.size())
      throw std::runtime_error("mock drafter: the committed rows are not the model's history");
    ++draft_calls;
    model.order += 'D';
    last_anchor = request.anchor;
    auto& ring = rings[request.slot];
    const auto rows = std::min<std::size_t>(request.rows, window);
    for (std::uint64_t q = request.anchor + 1 - rows; q <= request.anchor; ++q) ring[q] = history[q];
    for (auto item = ring.begin(); item != ring.end();)
      item = item->first + window <= request.anchor ? ring.erase(item) : std::next(item);
    tp2::ReplicaDraft reply;
    if (request.sampling && !request.want) throw std::runtime_error("mock drafter: sampling words without a token");
    if (!request.want) { ++window_calls; return reply; }
    if (request.sampling) {
      ++coupled_calls;
      last_words = request.sampling;
    }
    CopyModel oracle;
    oracle.tokens.assign(history.begin(), history.begin() + static_cast<std::ptrdiff_t>(request.anchor + 1));
    oracle.tokens.push_back(request.token);
    reply.count = count;
    for (std::size_t i = 0; i < count; ++i) {
      // Coupled: the target's own rule at the draft's position (anchor + 2 + i).
      reply.drafts[i] = request.sampling ? oracle.draw(*request.sampling) : oracle.next();
      reply.confidence[i] = 4.0F;
      oracle.tokens.push_back(reply.drafts[i]);
    }
    if (request.anchor % 7 == 3) reply.drafts[1] = (reply.drafts[1] + 1) % 50;
    if (request.anchor % 11 == 5) reply.drafts[2] = -1;
    if (request.anchor % 5 == 0) reply.confidence[3] = -3.0F;
    if (corrupt) reply.drafts[0] = (reply.drafts[0] + 1) % 50;
    return reply;
  }
  void truncate(std::size_t slot, std::uint64_t position) {
    ++truncates;
    auto& ring = rings.at(slot);
    for (auto item = ring.begin(); item != ring.end();)
      item = item->first >= position ? ring.erase(item) : std::next(item);
  }
  void fork(std::size_t from, std::size_t to, std::uint64_t position) {
    ++forks;
    rings.at(to) = rings.at(from);
    truncate(to, position);
  }
  void clear(std::size_t slot) { ++clears; rings.at(slot).clear(); }
  void save(std::size_t slot, std::uint64_t first, std::size_t rows) {
    ++saves;
    Saved value{slot, first >= window ? first - window : 0, first + rows, {}};
    for (const auto& [position, token] : rings.at(slot))
      if (position >= value.lo && position < value.hi) value.entries.emplace(position, token);
    saved = std::move(value);
  }
  void restore(std::size_t slot) {
    if (!saved || saved->slot != slot) throw std::runtime_error("mock drafter: no saved rows for this slot");
    ++restores;
    auto& ring = rings.at(slot);
    for (auto item = ring.begin(); item != ring.end();)
      item = item->first >= saved->lo && item->first < saved->hi ? ring.erase(item) : std::next(item);
    ring.insert(saved->entries.begin(), saved->entries.end());
    saved.reset();
  }
  // Every window entry is a committed row of `history` within its last
  // `window` positions (a truncate or fork may leave the window incomplete:
  // rows evicted from the ring are not recomputed, the plan's "drafts degrade
  // for <= W tokens"); `complete`: the window holds all of the last ones.
  [[nodiscard]] bool matches(std::size_t slot, const std::vector<std::int64_t>& history, bool complete) const {
    const auto& ring = rings.at(slot);
    if (complete && ring.size() != std::min<std::size_t>(window, history.size())) return false;
    for (const auto& [position, token] : ring)
      if (position + window < history.size() || position >= history.size() || history[position] != token) return false;
    return true;
  }
};

const std::vector<std::int64_t>& slot_history(const CopyStates& states, std::size_t slot) {
  return states.history(slot);
}

// `states` (optional): a resident bank (state snapshots) with layer-major
// prefill instead of chunks; `drafter` (optional, needs `states`): the DSpark
// drafter hooks; `joint` (J1, needs both): the joint verify hooks (one
// forward over several slots' rows, each slot's tokens in its own history).
// `ahead` (M14): the early draft steps (ReplicaHooks::draft_ahead).
// `coupled` (V2): ReplicaHooks::draft_coupled.
// G1: the go word's broadcast as a rendezvous: rank 0's begin(word) waits until
// every follower joined (its word_begin(0)), then publishes one generation; a
// follower's ready() returns that generation's word once (nullopt before it
// landed, a failure if it skipped one). Per follower: `corrupt_k` lowers a go
// word's k, `stale` moves it to another cycle (both must fail closed).
struct WordChannel {
  explicit WordChannel(std::size_t world) : corrupt_k(world), stale(world), world_(world), target_(world), pending_(world) {}
  std::vector<bool> corrupt_k, stale;
  // Live timing (the 3-concurrent fail-stop, 2026-10-26): a word becomes
  // visible to the followers `late` after rank 0 published it, so rank 0's
  // next frames (a switch's SELECT, TRUNCATE, RUN, JOINT_VERIFY ...) reach the
  // followers first and wait in their held frames.
  std::chrono::microseconds late{0};
  void begin(std::size_t rank, std::int64_t word) {
    std::unique_lock lock(mutex_);
    if (rank == 0) {
      if (!ready_.wait_for(lock, std::chrono::seconds(20), [&] { return aborted_ || joined_ + 1 == world_; }))
        throw std::runtime_error("mock word: the followers never joined");
      if (aborted_) throw std::runtime_error("mock word: aborted");
      word_ = word;
      ++generation_;
      published_ = std::chrono::steady_clock::now();
      joined_ = 0;
    } else {
      if (pending_[rank]) throw std::runtime_error("mock word: a follower joined twice");
      pending_[rank] = true;
      target_[rank] = generation_ + 1;
      ++joined_;
    }
    ready_.notify_all();
  }
  std::optional<std::int64_t> ready(std::size_t rank) {
    std::lock_guard lock(mutex_);
    if (aborted_) throw std::runtime_error("mock word: aborted");
    if (!pending_[rank] || generation_ < target_[rank]) return std::nullopt;
    if (generation_ == target_[rank] && std::chrono::steady_clock::now() - published_ < late) return std::nullopt;
    if (generation_ != target_[rank]) throw std::runtime_error("mock word: a follower skipped a generation");
    pending_[rank] = false;
    auto word = word_;
    const auto k = static_cast<std::uint64_t>(word) & 0xff;
    if (corrupt_k[rank] && k >= 2) word -= 1;             // k - 1: the frame will not match the run
    if (stale[rank]) word += static_cast<std::int64_t>(1) << 24;  // another cycle's sequence
    return word;
  }
  void abort() {
    { std::lock_guard lock(mutex_); aborted_ = true; }
    ready_.notify_all();
  }
 private:
  std::size_t world_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::uint64_t generation_{};
  std::size_t joined_{};
  std::int64_t word_{};
  std::chrono::steady_clock::time_point published_{};
  std::vector<std::uint64_t> target_;
  std::vector<bool> pending_;
  bool aborted_{};
};

tp2::ReplicaHooks copy_hooks(CopyModel& model, bool speculative, CopyStates* states = nullptr,
                             MockDrafter* drafter = nullptr, bool ahead = false, bool coupled = false,
                             bool joint = false, WordChannel* word = nullptr, std::size_t rank = 0) {
  tp2::ReplicaHooks value;
  // G1: the go word (needs the early draft steps and the drafter).
  if (word && drafter && speculative && ahead) {
    value.go_word = true;
    value.word_begin = [word, rank, &model](std::int64_t w) {
      model.order += 'W';
      word->begin(rank, w);
    };
    value.word_ready = [word, rank] { return word->ready(rank); };
  }
  value.label = "copy";
  value.position = [&model] { return model.position(); };
  value.poisoned = [] { return false; };
  value.step = [&model](std::int64_t token, bool want) {
    model.tokens.push_back(token);
    ++model.forwards;
    return want ? model.next() : -1;
  };
  value.chunk = [&model](std::span<const std::int64_t> tokens) {
    model.tokens.insert(model.tokens.end(), tokens.begin(), tokens.end());
  };
  value.max_run_tokens = 9;
  if (states) {
    value.state_snapshot = [&model, states](std::size_t slot) {
      return tp2::ReplicaStateSnapshot{states->generations.at(slot), states->history(slot).size(),
                                       states->capacity(slot)};
    };
    value.chunk = {};
    value.prefill = [&model, states](std::span<const std::int64_t> tokens,
                                     std::span<const std::pair<std::uint64_t, std::int64_t>> checkpoints) {
      model.tokens.insert(model.tokens.end(), tokens.begin(), tokens.end());
      ++model.forwards;
      for (const auto& [at, kind] : checkpoints)
        states->saved.at(states->active_slot)[at] =
            std::vector<std::int64_t>(model.tokens.begin(), model.tokens.begin() + static_cast<std::ptrdiff_t>(at));
    };
  }
  if (drafter && speculative) {  // as configure_speculation: no drafter hooks without the verify path
    value.draft = [drafter](const tp2::ReplicaDraftRequest& request) { return drafter->draft(request); };
    value.draft_truncate = [drafter](std::size_t slot, std::uint64_t at) { drafter->truncate(slot, at); };
    value.draft_fork = [drafter](std::size_t from, std::size_t to, std::uint64_t at) { drafter->fork(from, to, at); };
    value.draft_clear = [drafter](std::size_t slot) { drafter->clear(slot); };
    value.draft_save = [drafter](std::size_t slot, std::uint64_t first, std::size_t rows) {
      drafter->save(slot, first, rows);
    };
    value.draft_restore = [drafter](std::size_t slot) { drafter->restore(slot); };
    value.draft_ahead = ahead;
    value.draft_coupled = coupled;
  }
  value.draw = [&model](const tp2::SamplingWords& words, std::uint64_t) { return model.draw(words); };
  value.encode = [](const service::SamplingParams& params) -> std::optional<tp2::SamplingWords> {
    if (params.greedy()) return std::nullopt;
    return tp2::SamplingWords{static_cast<std::int64_t>(params.temperature * 1000), 0,
                              static_cast<std::int64_t>(params.seed)};
  };
  if (speculative) {
    value.max_verify_rows = drafter ? 8 : 4;  // the TP4 serve's cap: DSpark's k <= 5 fits
    value.verify = [&model](std::span<const std::int64_t> inputs, const std::optional<tp2::SamplingWords>& words) {
      std::vector<std::int64_t> drawn;
      model.pending = inputs.size();
      model.widest = std::max(model.widest, inputs.size());
      model.order += 'V';
      for (const auto token : inputs) {
        model.tokens.push_back(token);
        drawn.push_back(words ? model.draw(*words) : model.next());
      }
      ++model.forwards;
      // Miss-aware truncation stand-in: every third verify keeps only its first row valid.
      if (model.truncating && ++model.verify_calls % 3 == 0) drawn.resize(1);
      return drawn;
    };
    value.commit = [&model](std::size_t accepted) {
      // The verify pushed `rows` provisional tokens: keep the first `accepted` of them.
      model.tokens.resize(model.tokens.size() - model.pending + accepted);
      model.pending = 0;
    };
  }
  if (speculative && states && drafter && joint) {
    // J1: each bank's rows appended to its own history at its position, drawn
    // as the verify mock draws (row j sees rows <= j of its bank only); the
    // active slot is restored.
    value.joint_verify = [&model, states](std::span<const tp2::ReplicaJointVerifyBank> banks) {
      if (!model.joint_rows.empty() || model.pending != 0)
        throw std::runtime_error("mock joint verify: rows still provisional");
      const auto incoming = states->active_slot;
      std::vector<std::vector<std::int64_t>> result;
      for (const auto& bank : banks) {
        states->select(bank.slot);
        if (model.position() != bank.position) throw std::runtime_error("mock joint verify: bank position differs");
        std::vector<std::int64_t> drawn;
        for (const auto token : bank.inputs) {
          model.tokens.push_back(token);
          drawn.push_back(bank.sampling ? model.draw(*bank.sampling) : model.next());
        }
        if (model.truncating && ++model.verify_calls % 3 == 0) drawn.resize(1);
        model.joint_rows.emplace_back(bank.slot, bank.inputs.size());
        result.push_back(std::move(drawn));
      }
      states->select(incoming);
      ++model.forwards;
      ++model.joint_calls;
      model.order += 'J';
      return result;
    };
    value.joint_commit = [&model, states](std::span<const std::size_t> kept) {
      if (kept.size() != model.joint_rows.size()) throw std::runtime_error("mock joint commit: bank count differs");
      const auto incoming = states->active_slot;
      for (std::size_t b = 0; b < kept.size(); ++b) {
        const auto [slot, rows] = model.joint_rows[b];
        if (kept[b] == 0 || kept[b] > rows) throw std::runtime_error("mock joint commit: kept rows differ");
        states->select(slot);
        model.tokens.resize(model.tokens.size() - rows + kept[b]);
      }
      states->select(incoming);
      model.joint_rows.clear();
    };
  }
  return value;
}

void pending_verify_memory() {
  constexpr std::uint64_t gib = 1ULL << 30;
  std::atomic<std::uint64_t> head_available{10 * gib}, worker_available{10 * gib};
  std::ostringstream head_log, worker_log;
  tp2::MemoryGuard head_guard({}, "head", head_log, [&] { return head_available.load(); });
  tp2::MemoryGuard worker_guard({}, "worker", worker_log, [&] { return worker_available.load(); });
  tp2::LoopbackLink link;
  CopyModel head_model, worker_model;
  CopyStates head_states{head_model}, worker_states{worker_model};
  tp2::SessionReplica<CopyStates> head(head_states, &link.end(0), copy_hooks(head_model, true));
  tp2::SessionReplica<CopyStates> worker(worker_states, nullptr, copy_hooks(worker_model, true));
  std::exception_ptr error;
  std::uint64_t proof{};
  std::thread thread([&] {
    try { proof = worker.follow(link.end(1), &worker_guard); }
    catch (...) { error = std::current_exception(); link.abort(); }
  });
  try {
    const std::array<std::int64_t, 3> inputs{1, 2, 3};
    const auto next = head.verify(0, inputs, std::nullopt);
    assert(head.peer_memory()->available == 10 * gib);
    const auto before = head_model.tokens;
    const auto steps = head.steps();
    tp2::ReplicaSlotModel<CopyStates> slot(head, 0, &head_guard);
    for (const bool local : {false, true}) {
      (local ? head_available : worker_available) = 7 * gib;
      bool refused = false;
      try { slot.set_sampling({}); }
      catch (const service::RequestRejected&) { refused = true; }
      static_cast<void>(head.peer_memory());
      assert(refused && head_model.pending == 3 && worker_model.pending == 3 &&
             head.steps() == steps && head_model.tokens == before && worker_model.tokens == before);
      head_available = worker_available = 10 * gib;
    }
    // Querying a pending verify never commits it; an admitted request does.
    slot.set_sampling({});
    static_cast<void>(head.peer_memory());
    assert(head_model.pending == 0 && worker_model.pending == 0 && head_model.tokens.size() == 1);
    static_cast<void>(slot.run(std::span(&next, 1), true)); // preserves the greedy-token proof
    head.close();
  } catch (...) { link.abort(); thread.join(); throw; }
  thread.join();
  if (error) std::rethrow_exception(error);
  assert(head.steps() == proof && head_model.tokens == worker_model.tokens);
}

void pending_verify_cancellation() {
  constexpr std::uint64_t gib = 1ULL << 30;
  std::atomic<std::uint64_t> available{10 * gib};
  std::ostringstream head_log, worker_log;
  tp2::MemoryGuard head_guard({}, "head", head_log, [] { return 10 * gib; });
  tp2::MemoryGuard worker_guard({}, "worker", worker_log, [&] { return available.load(); });
  tp2::LoopbackLink link;
  CopyModel head_model, worker_model;
  CopyStates head_states{head_model}, worker_states{worker_model};
  auto wh = copy_hooks(worker_model, true);
  const auto verify = wh.verify;
  wh.verify = [&](auto inputs, const auto& sampling) {
    auto result = verify(inputs, sampling);
    available = 5 * gib;
    return result;
  };
  tp2::SessionReplica<CopyStates> head(head_states, &link.end(0), copy_hooks(head_model, true));
  tp2::SessionReplica<CopyStates> worker(worker_states, nullptr, std::move(wh));
  std::exception_ptr error;
  std::uint64_t proof{};
  std::thread thread([&] {
    try { proof = worker.follow(link.end(1), &worker_guard); }
    catch (...) { error = std::current_exception(); link.abort(); }
  });
  tp2::SpeculationConfig spec;
  spec.enabled = true;
  tp2::ReplicaSlotModel<CopyStates> slot(head, 0, &head_guard, spec);
  service::SessionEngine engine({&slot}, 100000);
  std::atomic_bool cancel{false};
  head_guard.watch(&cancel);
  try {
    service::GenerateCommand command{"verify-memory", 0, 0, service::history_digest_seed,
                                     sequence(30, 5), {99999}, 200};
    const auto result = engine.generate(command, {}, cancel);
    assert(head.verifies() > 0 && head_model.pending > 0);
    assert(result.stop == service::SessionStopReason::cancelled && result.completion_tokens < 200);
    static_cast<void>(head.peer_memory());
    assert(head_model.pending == worker_model.pending && head_model.tokens == worker_model.tokens);
    // The usual resolve boundary (stats/new admitted request/close) commits only
    // served rows. Cancellation and the health query leave provisional rows alone.
    head.resolve();
    static_cast<void>(head.peer_memory());
    auto digest = service::history_digest_seed;
    for (auto token : worker_model.tokens) digest = service::history_digest_push(digest, token);
    assert(digest == result.digest && head_model.tokens == worker_model.tokens);
    assert(std::equal(engine.history(0).begin(), engine.history(0).end(), head_model.tokens.begin(), head_model.tokens.end()));
    available = 10 * gib;
    cancel = false;
    command.append = {1, 2, 3};
    command.max_new_tokens = 1;
    assert(engine.generate(command, {}, cancel).stop == service::SessionStopReason::max_new_tokens);
    head.close();
  } catch (...) { head_guard.watch(nullptr); link.abort(); thread.join(); throw; }
  head_guard.watch(nullptr);
  thread.join();
  if (error) std::rethrow_exception(error);
  assert(head.steps() == proof && head_model.tokens == worker_model.tokens);
}

// The stdio boundary must preserve a populated slot and a pending verify on
// refusal, including when request_begin would normally send a stats command.
void stdio_pending_refusal() {
  constexpr std::uint64_t gib = 1ULL << 30;
  std::atomic<std::uint64_t> available{10 * gib};
  std::ostringstream head_log, worker_log;
  tp2::MemoryGuard head_guard({}, "head", head_log, [] { return 10 * gib; });
  tp2::MemoryGuard worker_guard({}, "worker", worker_log, [&] { return available.load(); });
  tp2::LoopbackLink link;
  CopyModel hm, wm;
  CopyStates hs{hm}, ws{wm};
  auto hh = copy_hooks(hm, true), wh = copy_hooks(wm, true);
  wh.extension = [](const tp2::Command&) {};
  const auto verify = wh.verify;
  wh.verify = [&](auto inputs, const auto& sampling) {
    auto result = verify(inputs, sampling);
    available = 5 * gib;
    return result;
  };
  tp2::SessionReplica<CopyStates> head(hs, &link.end(0), std::move(hh));
  tp2::SessionReplica<CopyStates> worker(ws, nullptr, std::move(wh));
  std::exception_ptr error;
  std::uint64_t proof{};
  std::thread thread([&] {
    try { proof = worker.follow(link.end(1), &worker_guard); }
    catch (...) { error = std::current_exception(); link.abort(); }
  });
  tp2::SpeculationConfig spec;
  spec.enabled = true;
  tp2::ReplicaSlotModel<CopyStates> slot(head, 0, &head_guard, spec);
  service::SessionEngine engine({&slot}, 100000);
  service::SessionBackendInfo info{"copy", 100000, {4000}, true, 9};
  info.watch_request = [&](std::atomic_bool* cancel) { head_guard.watch(cancel); };
  unsigned begins{};
  info.request_begin = [&](std::string_view) { ++begins; head.run_model(tp2::session_stats_begin, {}, [] {}); };
  const auto request = [](const char* id, const std::vector<std::int64_t>& prompt, unsigned count) {
    std::ostringstream line;
    line << R"({"schema_version":2,"op":"generate","request_id":")" << id
         << R"(","slot":0,"keep":0,"keep_digest":"cbf29ce484222325","append":[)";
    for (std::size_t i = 0; i < prompt.size(); ++i) line << (i ? "," : "") << prompt[i];
    line << R"(],"eos_ids":[99999],"max_new_tokens":)" << count << "}\n";
    return line.str();
  };
  const auto serve = [&](const std::string& request) {
    std::istringstream input(request);
    std::ostringstream output;
    service::serve_session_stdio(engine, info, input, output);
    return output.str();
  };
  try {
    assert(serve(request("first", sequence(30, 5), 200)).find(R"("stop_reason":"cancelled")") != std::string::npos);
    static_cast<void>(head.peer_memory());
    assert(begins == 1 && hm.pending > 0 && !engine.history(0).empty());
    const auto tokens = hm.tokens;
    const auto history = std::vector<std::int64_t>(engine.history(0).begin(), engine.history(0).end());
    const auto digest = engine.digest(0), steps = head.steps(), pending = hm.pending;
    assert(serve(request("refused", {1, 2, 3}, 2)).find(R"("event":"error")") != std::string::npos);
    static_cast<void>(head.peer_memory());
    const bool histories_unchanged = hm.tokens == tokens && wm.tokens == tokens &&
        std::equal(engine.history(0).begin(), engine.history(0).end(), history.begin(), history.end());
    assert(histories_unchanged && engine.digest(0) == digest && head.steps() == steps &&
           hm.pending == pending && wm.pending == pending && begins == 1);
    available = 10 * gib;
    assert(serve(request("recovered", {1, 2, 3}, 1)).find(R"("stop_reason":"max_new_tokens")") != std::string::npos);
    assert(begins == 2);
    head.close();
  } catch (...) { head_guard.watch(nullptr); link.abort(); thread.join(); throw; }
  head_guard.watch(nullptr);
  thread.join();
  if (error) std::rethrow_exception(error);
  assert(head.steps() == proof && hm.tokens == wm.tokens);
}

struct Stream {
  std::vector<std::int64_t> tokens;
  std::vector<std::int64_t> history;
  std::uint64_t steps{}, follower_steps{}, forwards{};
  std::uint64_t verifies{}, rows{}, usable{}, kept{}, draft_hits{};
  std::uint64_t dspark_verifies{}, dspark_kept{}, draft_calls{}, window_calls{};
  std::uint64_t drafter_truncates{}, drafter_forks{}, drafter_clears{};
  std::uint64_t early_drafts{}, redrafts{}, saves{}, restores{};
  std::uint64_t coupled_calls{}, replica_coupled{};  // V2: the leader drafter's / replica's counts
  std::array<std::uint64_t, tp2::DsparkSchedule::max_k + 1> k_hist{};
  std::array<std::map<std::uint64_t, std::int64_t>, 3> rings;  // the leader drafter's final windows
  // V4b: rank 0's Engram warm calls, the DSpark verifies whose inputs were a
  // prefix of the last warm at their position, and those that were not.
  std::uint64_t warms{}, warm_hits{}, warm_misses{};
  std::size_t widest{};  // D2: the largest verify (rows)
  // G1: rank 0's go / no-go words, the first follower's verifies run from a
  // word and frames held while waiting; every rank's hook order equals rank 0's.
  std::uint64_t go_words{}, nogo_words{}, word_runs{}, held_frames{};
  bool order_equal{true};
  std::string error, dspark_report;
};

// resident: a resident bank with layer-major prefill (the TP4 serve's shape);
// dspark: the DSpark drafter on both ranks (implies resident; with
// `speculative` the slot models verify its drafts); corrupt_follower: the
// follower's drafter disagrees with the leader's.
struct CopyMode {
  bool resident{};
  bool dspark{};
  bool corrupt_follower{};
  // The drafter present and negotiated but the prompt-lookup drafter selected
  // (MIRAGE_V41_DRAFTER=lookup with MIRAGE_V41_DSPARK=1): no draft steps, no
  // flags, the drafter's state operations still paired.
  bool lookup_drafter{};
  // M14: the early draft steps on every rank (MIRAGE_V41_FOLLOWER_AHEAD=1).
  bool ahead{};
  // Following ranks (1: TP2; 3: the TP4 group).
  std::size_t followers{1};
  // One follower's verify keeps all its rows while the others truncate
  // (`truncating`): its acceptance bound differs from rank 0's.
  bool diverge_follower{};
  // V2: coupled drafts on every rank (MIRAGE_V41_DSPARK_COUPLED=1).
  bool coupled{};
  // V4b: rank 0's warm hook (records the candidate inputs) / deferred early steps.
  bool warm{};
  bool defer{};
  // D2: 16-row verify spans (resident_protocol::max_verify_rows) with 15
  // drafts per step on every rank; narrow_follower: the last follower keeps
  // the 8-row cap (an older binary) and must fail closed on the first wider VERIFY.
  bool wide{};
  bool narrow_follower{};
  // G1: the go word on every rank; word_missing: the last follower has no word
  // hooks (the hello must differ); word_corrupt / word_stale: the last
  // follower's words are tampered with (it must fail closed).
  bool word{};
  bool word_missing{};
  bool word_corrupt{};
  bool word_stale{};
  bool word_late{};  // the word lands 3 ms after rank 0 issued it
};

// D2: the hooks and drafter of one rank at 16-row spans (the resident frame's
// committed bound, max_run_tokens, must cover the span).
void widen(tp2::ReplicaHooks& hooks, MockDrafter& drafter, CopyStates& states, std::size_t verify_rows) {
  if (hooks.verify) hooks.max_verify_rows = verify_rows;  // a plain (non-speculative) run keeps its cap off
  hooks.max_run_tokens = std::max<std::size_t>(hooks.max_run_tokens, tp2::resident_protocol::max_verify_rows);
  drafter.count = tp2::resident_protocol::max_verify_rows - 1;
  states.period = 39;
}

// One following rank of copy_session / interleaved_session.
struct CopyFollower {
  CopyModel model;
  CopyStates states{model};
  MockDrafter drafter{model};
  std::optional<tp2::SessionReplica<CopyStates>> replica;
  std::string error;
  std::uint64_t steps{};
};

// One sequence of requests through the slot models (the engine's call pattern:
// set_sampling, run(prompt), run(feed) per token, truncate, fork) on a leader
// with a following rank.
Stream copy_session(bool speculative, bool sampled, bool truncating, CopyMode mode = {}) {
  Stream result;
  tp2::LoopbackLink link(static_cast<std::uint32_t>(mode.followers + 1));
  CopyModel leader_model;
  leader_model.truncating = truncating;
  CopyStates leader_states{leader_model};
  MockDrafter leader_drafter{leader_model};
  const bool resident = mode.resident || mode.dspark;
  std::optional<WordChannel> channel;
  if (mode.word) {
    channel.emplace(mode.followers + 1);
    channel->corrupt_k[mode.followers] = mode.word_corrupt;
    channel->stale[mode.followers] = mode.word_stale;
    if (mode.word_late) channel->late = std::chrono::milliseconds(3);
  }
  auto leader_hooks = copy_hooks(leader_model, speculative, resident ? &leader_states : nullptr,
                                 mode.dspark ? &leader_drafter : nullptr, mode.ahead, mode.coupled, false,
                                 channel ? &*channel : nullptr, 0);
  if (mode.wide) widen(leader_hooks, leader_drafter, leader_states, tp2::resident_protocol::max_verify_rows);
  std::map<std::uint64_t, std::vector<std::int64_t>> warmed;  // V4b: the last warm per position
  if (mode.warm) {
    leader_hooks.warm = [&](std::uint64_t position, std::span<const std::int64_t> tokens) {
      // After a verify the model sits at its provisional end (>= position).
      check(position <= leader_model.position() && tokens.size() >= 2 && tokens.size() <= leader_hooks.max_verify_rows,
            "warm: a bounded candidate list at or below the model position");
      warmed[position].assign(tokens.begin(), tokens.end());
      ++result.warms;
    };
    auto verify = leader_hooks.verify;
    leader_hooks.verify = [&, verify](std::span<const std::int64_t> inputs, const std::optional<tp2::SamplingWords>& words) {
      if (const auto found = warmed.find(leader_model.position()); found != warmed.end()) {
        const auto& candidate = found->second;
        if (inputs.size() <= candidate.size() && std::equal(inputs.begin(), inputs.end(), candidate.begin()))
          ++result.warm_hits;
        else
          ++result.warm_misses;
      }
      return verify(inputs, words);
    };
  }
  tp2::SessionReplica<CopyStates> leader(leader_states, &link.end(0), leader_hooks);
  std::vector<std::unique_ptr<CopyFollower>> followers;
  for (std::size_t index = 0; index < mode.followers; ++index) {
    auto& rank = *followers.emplace_back(std::make_unique<CopyFollower>());
    rank.model.truncating = truncating && !(mode.diverge_follower && index + 1 == mode.followers);
    rank.drafter.corrupt = mode.corrupt_follower && index + 1 == mode.followers;
    const bool missing = mode.word_missing && index + 1 == mode.followers;
    auto rank_hooks = copy_hooks(rank.model, speculative, resident ? &rank.states : nullptr,
                                 mode.dspark ? &rank.drafter : nullptr, mode.ahead, mode.coupled, false,
                                 channel && !missing ? &*channel : nullptr, index + 1);
    if (mode.wide)
      widen(rank_hooks, rank.drafter, rank.states,
            mode.narrow_follower && index + 1 == mode.followers ? 8 : tp2::resident_protocol::max_verify_rows);
    rank.replica.emplace(rank.states, nullptr, std::move(rank_hooks));
  }
  // The followers' threads; their errors are merged after the join.
  std::vector<std::thread> threads;
  for (std::size_t index = 0; index < followers.size(); ++index)
    threads.emplace_back([&, index] {
      auto& rank = *followers[index];
      try {
        rank.steps = rank.replica->follow(link.end(static_cast<std::uint32_t>(index + 1)));
      } catch (const std::exception& error) {
        rank.error = "follower " + std::to_string(index + 1) + ": " + error.what();
        link.abort();
        if (channel) channel->abort();
      }
    });
  try {
    if (resident) leader.negotiate();
    tp2::SpeculationConfig config;
    config.enabled = speculative;
    config.dspark.measure = false;  // the mock's wall times are noise: keep the seeds (deterministic k)
    if (mode.dspark) {
      config.drafter = tp2::DrafterKind::dspark;
      check(leader.dspark_available() == speculative && !leader.dspark_enabled(),
            "dspark negotiated with the verify path, off until enabled");
      if (speculative && !mode.lookup_drafter) leader.enable_dspark(config.dspark);
      else config.drafter = tp2::DrafterKind::lookup;
    }
    leader.set_defer_draft(mode.defer);
    tp2::ReplicaSlotModel<CopyStates> main_slot(leader, 0, nullptr, config), side_slot(leader, 1, nullptr, config);
    service::SamplingParams params;
    if (sampled) {
      params.temperature = 1.0F;
      params.seed = 77;
    }
    const auto generate = [&](tp2::ReplicaSlotModel<CopyStates>& slot, std::span<const std::int64_t> prompt,
                              std::size_t count) {
      slot.set_sampling(params);
      std::int64_t next = -1;
      for (std::size_t offset = 0; offset < prompt.size();) {
        const auto chunk = std::min<std::size_t>(9, prompt.size() - offset);
        const bool last = offset + chunk == prompt.size();
        next = slot.run(prompt.subspan(offset, chunk), last);
        offset += chunk;
      }
      for (std::size_t index = 0; index < count; ++index) {
        result.tokens.push_back(next);
        if (index + 1 == count) break;  // the engine stops before feeding the last token
        const std::int64_t feed = next;
        next = slot.run(std::span<const std::int64_t>(&feed, 1), true);
      }
    };
    // The drafter's window must follow the target's state operations exactly
    // (docs/plans/deepseek-v41-dspark-drafter.md §5.3): checked after each.
    const auto windows_follow = [&](const char* what, bool complete) {
      if (!leader.dspark_enabled()) return;
      leader.resolve();  // a pending verify's rows are not committed history yet
      for (std::size_t slot = 0; slot < 2; ++slot)
        check(leader_drafter.matches(slot, leader_states.history(slot), complete && slot == leader_states.active()),
              std::string("dspark window of slot ") + std::to_string(slot) + " follows the target after " + what);
    };
    generate(main_slot, sequence(30, 5), 60);
    windows_follow("a request", true);
    generate(main_slot, sequence(3, 9), 17);              // a continuation
    const auto restored = main_slot.truncate(40);         // rollback, then replay to 41
    windows_follow("a rollback", false);
    if (leader.dspark_available()) {
      check(restored == 39 && leader_drafter.truncates != 0, "dspark truncate paired with the rollback");
      for (const auto& [position, token] : leader_drafter.rings[0])
        check(position < restored, "dspark truncate removed the rolled-back rows");
    }
    const auto replay = sequence(1, 4);
    generate(main_slot, replay, 25);
    windows_follow("a replay", true);
    // A prompt-only run (no token wanted): the PREFILL pieces update the window.
    main_slot.set_sampling(params);
    static_cast<void>(main_slot.run(sequence(9, 11), false));
    if (leader.dspark_enabled())
      check(leader_drafter.matches(0, leader_states.history(0), true) && leader_drafter.window_calls > 0,
            "dspark window complete after prefill-only pieces");
    static_cast<void>(side_slot.fork_from(main_slot, 39));  // a fork, then the side slot generates
    windows_follow("a fork", false);
    if (leader.dspark_available()) check(leader_drafter.forks == 1, "dspark fork paired with the fork");
    generate(side_slot, sequence(4, 2), 33);
    windows_follow("the forked slot's request", true);
    generate(main_slot, sequence(2, 8), 9);                // back to the main slot
    windows_follow("a slot switch", true);
    check(main_slot.truncate(0) == 0, "slot truncate(0) empties checkpoint and lookup history");
    windows_follow("an emptying rollback", true);
    if (leader.dspark_enabled()) check(leader_drafter.rings[0].empty(), "dspark window emptied with the slot");
    generate(main_slot, sequence(30, 6), 40);
    check(side_slot.fork_from(main_slot, 0) == 0, "slot fork at zero empties prior lookup history");
    windows_follow("an emptying fork", true);
    generate(side_slot, sequence(30, 7), 40);
    windows_follow("the last request", true);
    side_slot.reset();
    windows_follow("a reset", true);
    if (leader.dspark_available()) check(leader_drafter.clears != 0 && leader_drafter.rings[1].empty(), "dspark clear paired with the reset");
    if (mode.dspark) {
      std::ostringstream report;
      leader.describe_dspark(report);
      result.dspark_report = report.str();
    }
    leader.close();
  } catch (const std::exception& error) {
    result.error = std::string("leader: ") + error.what();
    link.abort();
    if (channel) channel->abort();
  }
  for (auto& thread : threads) thread.join();
  for (const auto& rank : followers)
    if (!rank->error.empty()) result.error = rank->error + (result.error.empty() ? "" : "; " + result.error);
  result.follower_steps = followers.front()->steps;
  result.go_words = leader.go_words();
  result.nogo_words = leader.nogo_words();
  result.word_runs = followers.front()->replica->word_runs();
  for (const auto& rank : followers) result.held_frames = std::max(result.held_frames, rank->replica->held_frames());
  for (const auto& rank : followers)
    if (rank->model.order != leader_model.order) result.order_equal = false;
  result.history = leader_model.tokens;
  result.steps = leader.steps();
  result.forwards = leader_model.forwards;
  result.widest = leader_model.widest;
  result.verifies = leader.verifies();
  result.rows = leader.verify_rows();
  result.usable = leader.usable_rows();
  result.kept = leader.kept_rows();
  result.draft_hits = leader.draft_hits();
  result.dspark_verifies = leader.dspark_verifies();
  result.dspark_kept = leader.dspark_kept();
  result.k_hist = leader.dspark_k_histogram();
  result.draft_calls = leader_drafter.draft_calls;
  result.window_calls = leader_drafter.window_calls;
  result.drafter_truncates = leader_drafter.truncates;
  result.drafter_forks = leader_drafter.forks;
  result.drafter_clears = leader_drafter.clears;
  result.early_drafts = leader.early_drafts();
  result.redrafts = leader.redrafts();
  result.saves = leader_drafter.saves;
  result.restores = leader_drafter.restores;
  result.rings = leader_drafter.rings;
  result.coupled_calls = leader_drafter.coupled_calls;
  result.replica_coupled = leader.coupled_drafts();
  for (const auto& rank : followers) {
    if (result.error.empty() && mode.dspark &&
        (rank->drafter.coupled_calls != leader_drafter.coupled_calls ||
         rank->drafter.last_words != leader_drafter.last_words ||
         rank->replica->coupled_drafts() != leader.coupled_drafts()))
      result.error = "the ranks' coupled draft steps or their sampling words differ";
  }
  for (const auto& rank : followers) {
    if (result.error.empty() && (leader_model.tokens != rank->model.tokens || result.steps != rank->steps))
      result.error = "the ranks' histories or step counts differ";
    const auto& follower = *rank->replica;
    if (result.error.empty() && mode.dspark &&
        (leader_drafter.rings != rank->drafter.rings || leader_drafter.draft_calls != rank->drafter.draft_calls ||
         follower.dspark_verifies() != leader.dspark_verifies() || follower.dspark_kept() != leader.dspark_kept() ||
         follower.early_drafts() != leader.early_drafts() || follower.redrafts() != leader.redrafts() ||
         rank->drafter.restores != leader_drafter.restores))
      result.error = "the ranks' drafter windows or draft counts differ";
  }
  return result;
}

void speculation_scenarios() {
  for (const bool sampled : {false, true})
    for (const bool truncating : {false, true}) {
      const std::string mode = std::string(sampled ? "sampled" : "greedy") + (truncating ? " truncating" : "");
      const auto plain = copy_session(false, sampled, truncating);
      const auto fast = copy_session(true, sampled, truncating);
      check(plain.error.empty(), "speculation off " + mode + ": " + plain.error);
      check(fast.error.empty(), "speculation on " + mode + ": " + fast.error);
      check(fast.tokens == plain.tokens, "speculation " + mode + ": the token streams are identical");
      check(fast.history == plain.history, "speculation " + mode + ": the final histories are identical");
      // Counters: verifies <= usable <= rows, kept <= usable, draft_hits <= verifies; the
      // truncating model drops rows (usable < rows), the exact one never does.
      check(plain.verifies == 0 && fast.verifies > 0, "speculation " + mode + ": verifies only when on");
      check(fast.verifies <= fast.usable && fast.usable <= fast.rows && fast.kept <= fast.usable &&
                fast.draft_hits <= fast.verifies && fast.draft_hits > 0,
            "speculation " + mode + ": counters are consistent");
      check(truncating ? fast.usable < fast.rows : fast.usable == fast.rows,
            "speculation " + mode + ": usable rows reflect the truncation");
      check(fast.forwards < plain.forwards, "speculation " + mode + ": fewer forwards (" +
                                                std::to_string(fast.forwards) + " vs " +
                                                std::to_string(plain.forwards) + ")");
      std::printf("speculation %s: %zu tokens, forwards %llu -> %llu, verifies=%llu rows=%llu usable=%llu "
                  "kept=%llu draft_hits=%llu\n",
                  mode.c_str(), fast.tokens.size(), static_cast<unsigned long long>(plain.forwards),
                  static_cast<unsigned long long>(fast.forwards), static_cast<unsigned long long>(fast.verifies),
                  static_cast<unsigned long long>(fast.rows), static_cast<unsigned long long>(fast.usable),
                  static_cast<unsigned long long>(fast.kept), static_cast<unsigned long long>(fast.draft_hits));
    }
}

// Explicit resident-bank fixture: snapshots report all parked histories.
void bank_size(ToyStates& states, std::size_t count) {
  states.capacities.assign(count, 100000);
  states.parked.resize(count); states.saved.resize(count); states.hints.resize(count);
  states.generations.assign(count, (1ULL << 63) + 7);
}

tp2::ReplicaHooks bank_hooks(ToyModel& model, ToyStates& states, bool prefill = true) {
  auto result = hooks(model, states, prefill);
  result.max_run_tokens = 64;
  result.state_snapshot = [&model, &states](std::size_t slot) {
    return tp2::ReplicaStateSnapshot{states.generations.at(slot),
        slot == states.active() ? model.position() : states.parked.at(slot).size(), states.capacity(slot)};
  };
  return result;
}

void checkpoint_budget_prefill() {
  for (const bool resident : {false, true}) {
    ToyModel hm, wm;
    ToyStates hs{hm}, ws{wm};
    hs.main_checkpoint_limit = ws.main_checkpoint_limit = 4;
    hs.side_checkpoint_limit = ws.side_checkpoint_limit = resident ? 1 : 2;
    tp2::LoopbackLink link;
    Replica head(hs, &link.end(0), resident ? bank_hooks(hm, hs) : hooks(hm, hs, true));
    Replica worker(ws, nullptr, resident ? bank_hooks(wm, ws) : hooks(wm, ws, true));
    std::exception_ptr error;
    std::thread thread([&] {
      try { worker.follow(link.end(1)); }
      catch (...) { error = std::current_exception(); link.abort(); }
    });
    try {
      if (resident) head.negotiate();
      for (std::size_t slot = 0; slot < 2; ++slot) {
        hs.hint(slot, 1, Kind::shared_prefix);
        hs.hint(slot, 2, Kind::turn);
        const auto tokens = sequence(39, 17);
        ToyModel oracle;
        oracle.tokens = tokens;
        check(head.run(slot, tokens, true, {}) == oracle.next(), "budgeted prefill exact output");
        check(hs.saved.at(slot).at(1).size() == 1 && hs.saved.at(slot).at(2).size() == 2 &&
                  hs.saved.at(slot).at(35).size() == 35, "budgeted prefill preserves hinted and periodic captures");
        check(head.truncate(slot, 35) == 35, "budgeted prefill remains restorable");
        check(head.run(slot, std::span(tokens).subspan(35), true, {}) == oracle.next(),
              "budgeted prefill rollback replay is exact");
      }
      head.close();
    } catch (...) { link.abort(); thread.join(); throw; }
    thread.join();
    if (error) std::rethrow_exception(error);
    check(hm.tokens == wm.tokens && hs.saved == ws.saved && hs.parked == ws.parked &&
              hm.prefill_checkpoints == wm.prefill_checkpoints,
          "budgeted prefill agrees on both ranks and slots");
  }
}

void resident_bank_roundtrip() {
  for (auto count : {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U}) for (bool sampled : {false, true}) for (bool prefill : {false, true}) {
    ToyModel hm, wm; ToyStates hs{hm}, ws{wm}; bank_size(hs, count); bank_size(ws, count);
    tp2::LoopbackLink link;
    Replica head(hs, &link.end(0), bank_hooks(hm, hs, prefill));
    Replica worker(ws, nullptr, bank_hooks(wm, ws, prefill));
    bool unnegotiated = false;
    try { head.reset(0); } catch (const std::runtime_error&) { unnegotiated = true; }
    assert(unnegotiated && hs.mutations == 0 && hm.forwards == 0);
    std::exception_ptr error; std::uint64_t proof{};
    std::thread thread([&] { try { proof = worker.follow(link.end(1)); }
      catch (...) { error = std::current_exception(); link.abort(); } });
    try {
      head.negotiate();
      std::vector<ToyModel> isolated(count);
      const std::optional<tp2::SamplingWords> words = sampled
          ? std::optional<tp2::SamplingWords>({1000, 2, 77}) : std::nullopt;
      for (unsigned round = 0; round < 6; ++round) for (unsigned slot = 0; slot < count; ++slot) {
        const auto tokens = sequence(round == 0 ? 19 : 1, slot + round + 1);
        auto& model = isolated[slot]; model.tokens.insert(model.tokens.end(), tokens.begin(), tokens.end());
        const std::int64_t expected = sampled ? (model.next() + model.position() + 1079) % 50000 : model.next();
        assert(head.run(slot, tokens, true, words) == expected);
        assert(hm.tokens == model.tokens);
      }
      if (count > 1) {
        assert(head.fork(count-1, 0, 10) == 10);
        assert(head.truncate(count-1, 0) == 0);
      }
      head.reset(0);
      head.run_model(tp2::session_stats_begin, {}, [] {});
      head.close();
    } catch (...) { link.abort(); thread.join(); throw; }
    thread.join(); if (error) std::rethrow_exception(error);
    assert(proof == head.steps() && hm.tokens == wm.tokens && hs.generations == ws.generations);
    for (unsigned slot = 0; slot < count; ++slot) assert(hs.parked[slot] == ws.parked[slot]);
  }
}

void eight_bank_codec_envelopes() {
  for(const auto max_run:{1U,32768U}) {
    ToyModel model; ToyStates states{model}; bank_size(states,8);
    tp2::resident_protocol::Bank bank;
    bank.max_run_tokens=max_run; bank.features=7;
    for(std::size_t slot=0;slot<8;++slot)
      bank.states.push_back({{states.generations[slot],0,states.capacity(slot)},-1});
    namespace rp=tp2::resident_protocol;
    assert(rp::hello(bank).size()==36);
    bank.active=7;
    tp2::Command command=max_run==1
        ? tp2::Command{tp2::session_run,tp2::session_want_greedy|tp2::session_sample,0,{7,1000,2,77}}
        : tp2::Command{tp2::session_prefill,0,0,{max_run}};
    if(max_run>1) {
      for(unsigned at=1;at<=max_run;++at) command.values.insert(command.values.end(),{at,0});
      const auto tokens=sequence(max_run,5);
      command.values.insert(command.values.end(),tokens.begin(),tokens.end());
    }
    auto outer=rp::encode(bank,command);
    assert(outer.values.size()==51+command.values.size() && outer.values.size()<=rp::bound(max_run));
    auto decoded=rp::decode(bank,outer);
    assert(decoded.opcode==command.opcode && decoded.values==command.values);
    for(bool extra:{false,true}) {
      auto bad=outer;
      if(extra) bad.values.push_back(0); else bad.values.pop_back();
      bool rejected=false; try { static_cast<void>(rp::decode(bank,bad)); }
      catch(const std::runtime_error&) { rejected=true; }
      assert(rejected);
    }
  }
}

void resident_gate_all_supported_counts() {
  for(const auto count:{0U,1U,9U}) {
    ToyModel model; ToyStates states{model}; bank_size(states,count);
    auto h=bank_hooks(model,states); h.max_run_tokens=256;
    Replica replica(states,nullptr,std::move(h));
    std::ostringstream evidence; bool rejected=false;
    try { mirage::experiments::deepseek_v41::serve::run_resident_gate(replica,50001,nullptr,evidence); }
    catch(const std::runtime_error&) { rejected=true; }
    assert(rejected && evidence.str().empty() && states.mutations==0);
  }
  for(const auto count:{2U,3U,4U,5U,6U,7U,8U}) {
    ToyModel model; ToyStates states{model}; bank_size(states,count);
    auto h=bank_hooks(model,states); h.max_run_tokens=256;
    Replica replica(states,nullptr,std::move(h)); replica.negotiate();
    std::ostringstream evidence;
    mirage::experiments::deepseek_v41::serve::run_resident_gate(replica,50001,nullptr,evidence);
    assert(evidence.str().find("v41_resident_gate_result=PASS")!=std::string::npos);
    assert(evidence.str().find("phase=alternating slot="+std::to_string(count-1))!=std::string::npos);
    replica.close();
  }
}

void resident_multiframe_prefill() {
  ToyModel hm, wm; ToyStates hs{hm}, ws{wm}; bank_size(hs, 8); bank_size(ws, 8);
  // Keep this transport test's payload multi-frame despite budgeted splitting.
  hs.side_checkpoint_limit = ws.side_checkpoint_limit = 5000;
  tp2::LoopbackLink link; auto hh = bank_hooks(hm, hs), wh = bank_hooks(wm, ws);
  hh.max_run_tokens = wh.max_run_tokens = 32768;
  Replica head(hs, &link.end(0), hh), worker(ws, nullptr, wh);
  std::exception_ptr error;
  std::thread thread([&] { try { worker.follow(link.end(1)); }
    catch (...) { error = std::current_exception(); link.abort(); } });
  try {
    head.negotiate(); head.run(7, sequence(20001, 5), true, {}); head.close();
  } catch (...) { link.abort(); thread.join(); throw; }
  thread.join(); if (error) std::rethrow_exception(error);
  assert(hm.tokens == wm.tokens && hm.prefill_tokens == 20000 && hm.prefill_checkpoints == wm.prefill_checkpoints);
}

void bounded_reassembly_allocation() {
  struct Frames final : tp2::ControlLink {
    std::vector<tp2::Command> frames;
    std::size_t read{};
    void send(std::uint32_t, std::uint32_t, std::uint64_t, std::span<const std::int64_t>) override { assert(false); }
    void reply(std::uint32_t, std::uint32_t, std::uint64_t, std::span<const std::int64_t>) override { assert(false); }
    tp2::Command receive_reply() override { throw std::runtime_error("unused"); }
    tp2::Command receive() override { return std::move(frames.at(read++)); }
  };
  constexpr auto cap = 2 * tp2::session_max_values;
  for (const bool overflow : {false, true}) {
    Frames link;
    link.frames.push_back({tp2::session_bank_command, tp2::session_continued, 0,
                           std::vector<std::int64_t>(tp2::session_max_values, 7)});
    link.frames.push_back({tp2::session_bank_command, overflow ? tp2::session_continued : 0U, 0,
                           std::vector<std::int64_t>(tp2::session_max_values, 7)});
    if (overflow) link.frames.push_back({tp2::session_bank_command, 0, 0, {7}});
    bool rejected = false;
    assembly_allocations::largest = 0; assembly_allocations::tracking = true;
    try { assert(tp2::receive_long(link, cap).values.size() == cap); }
    catch (const std::runtime_error&) { rejected = true; }
    assembly_allocations::tracking = false;
    assert(rejected == overflow && assembly_allocations::largest <= cap * sizeof(std::int64_t));
    assert(link.read == (overflow ? 3U : 2U));
  }
  // Uneven valid fragments must cap backing capacity too: unconstrained
  // vector growth for 100 + 100 + 50 words allocates 400, above cap 256.
  constexpr std::size_t uneven_cap = 256;
  for (const std::size_t final_words : {50U, 56U, 57U}) {
    Frames link;
    link.frames.push_back({tp2::session_bank_command, tp2::session_continued, 0,
                           std::vector<std::int64_t>(100, 7)});
    link.frames.push_back({tp2::session_bank_command, tp2::session_continued, 0,
                           std::vector<std::int64_t>(100, 7)});
    link.frames.push_back({tp2::session_bank_command, 0, 0,
                           std::vector<std::int64_t>(final_words, 7)});
    bool rejected = false;
    std::size_t capacity = 0;
    assembly_allocations::largest = 0; assembly_allocations::tracking = true;
    try {
      const auto command = tp2::receive_long(link, uneven_cap);
      assert(command.values.size() == 200 + final_words);
      capacity = command.values.capacity();
    } catch (const std::runtime_error&) { rejected = true; }
    assembly_allocations::tracking = false;
    assert(rejected == (final_words > 56) && link.read == 3);
    assert(capacity <= uneven_cap && assembly_allocations::largest <= uneven_cap * sizeof(std::int64_t));
  }
  // Small single-frame commands must not reserve the negotiated maximum.
  Frames small;
  small.frames.push_back({tp2::session_bank_command, 0, 0, {7}});
  assembly_allocations::largest = 0; assembly_allocations::tracking = true;
  const auto command = tp2::receive_long(small, cap);
  assembly_allocations::tracking = false;
  assert(command.values.size() == 1 && assembly_allocations::largest == 0);
}

void bounded_reassembly() {
  for (bool empty : {false, true}) {
    tp2::LoopbackLink link;
    const std::array<std::int64_t, 3> words{1, 2, 3};
    link.end(0).send(tp2::session_model, tp2::session_continued, 0,
                     empty ? std::span<const std::int64_t>{} : std::span<const std::int64_t>(words));
    if (!empty) link.end(0).send(tp2::session_model, 0, 0, words);
    bool failed = false;
    try { static_cast<void>(tp2::receive_long(link.end(1), 4)); }
    catch (const std::runtime_error&) { failed = true; link.abort(); }
    assert(failed);
    try { static_cast<void>(link.end(0).receive_reply()); assert(false); }
    catch (const std::runtime_error&) {}
  }
}

namespace rp = tp2::resident_protocol;
rp::Bank bank_context(const ToyStates& states, bool prefill = true) {
  rp::Bank result;
  result.max_run_tokens = 64; result.features = (prefill ? rp::prefill : 0) | rp::chunk | rp::sampling;
  for (std::size_t slot = 0; slot < states.slot_count(); ++slot)
    result.states.push_back({{states.generations[slot], 0, states.capacity(slot)}, -1});
  return result;
}

// T3.2: speculate feature bit on the hello; a smuggled VERIFY opcode on a RUN
// envelope still fail-closes (payload shape / re-encode mismatch).
void resident_speculate_feature_wire() {
  ToyModel model;
  ToyStates states{model};
  bank_size(states, 2);
  auto bank = bank_context(states);
  bank.features |= rp::speculate;
  const auto words = rp::hello(bank);
  assert(words.size() >= 4 && rp::bits(words[3]) == bank.features);
  assert((bank.features & rp::speculate) != 0);
  auto command = rp::encode(bank, {tp2::session_run, tp2::session_want_greedy, 0, {7}});
  bool verify_rejected = false;
  try {
    command.values[2] = tp2::session_verify;
    static_cast<void>(rp::decode(bank, command));
  } catch (const std::runtime_error&) {
    verify_rejected = true;
  }
  assert(verify_rejected);
  std::cout << "resident speculate feature wire\n";
}

// Resident hello accepts verify hooks when the speculate feature is complete.
void resident_speculate_negotiate() {
  ToyModel hm, wm;
  ToyStates hs{hm}, ws{wm};
  bank_size(hs, 2);
  bank_size(ws, 2);
  tp2::LoopbackLink link;
  auto hh = bank_hooks(hm, hs), wh = bank_hooks(wm, ws);
  for (auto* hooks : {&hh, &wh}) {
    hooks->max_verify_rows = 4;
    hooks->verify = [](std::span<const std::int64_t>, const std::optional<tp2::SamplingWords>&) {
      return std::vector<std::int64_t>{1, 2};
    };
    hooks->commit = [](std::size_t) {};
  }
  Replica head(hs, &link.end(0), std::move(hh)), worker(ws, nullptr, std::move(wh));
  std::exception_ptr error;
  std::thread thread([&] {
    try {
      worker.follow(link.end(1));
    } catch (...) {
      error = std::current_exception();
      link.abort();
    }
  });
  try {
    head.negotiate();
    assert(head.can_speculate());
    head.close();
  } catch (...) {
    link.abort();
    thread.join();
    throw;
  }
  thread.join();
  if (error) std::rethrow_exception(error);
  std::cout << "resident speculate negotiate\n";
}

// VERIFY advances by w with provisional_rows; COMMIT rewinds to p0+e.
void resident_speculate_verify_commit_transition() {
  ToyModel model;
  ToyStates states{model};
  bank_size(states, 2);
  auto bank = bank_context(states);
  bank.features |= rp::speculate;
  bool no_feature = false;
  try {
    auto plain = bank_context(states);
    static_cast<void>(rp::transition(plain, {tp2::session_verify, 0, 0, {2, 1, 2}}));
  } catch (const std::runtime_error&) {
    no_feature = true;
  }
  assert(no_feature);
  const tp2::Command verify{tp2::session_verify, 0, 0, {3, 10, 11, 12}};
  const auto after_verify = rp::transition(bank, verify).post;
  assert(after_verify.states[0].snapshot.position == 3 && after_verify.provisional_rows == 3);
  static_cast<void>(rp::encode(bank, verify));  // round-trip envelope
  const tp2::Command commit{tp2::session_commit, 0, 3, {2, 20, 21}};
  const auto after_commit = rp::transition(after_verify, commit).post;
  assert(after_commit.states[0].snapshot.position == 2 && after_commit.provisional_rows == 0);
  bool nested = false;
  try {
    static_cast<void>(rp::transition(after_verify, verify));
  } catch (const std::runtime_error&) {
    nested = true;
  }
  assert(nested);
  // D2: a VERIFY of resident_protocol::max_verify_rows (16) rows and the
  // COMMIT keeping all of them; one row more is refused.
  {
    constexpr auto rows = rp::max_verify_rows;
    std::vector<std::int64_t> wide{static_cast<std::int64_t>(rows)};
    for (std::size_t i = 0; i < rows; ++i) wide.push_back(static_cast<std::int64_t>(100 + i));
    const tp2::Command verify16{tp2::session_verify, 0, 0, wide};
    const auto after16 = rp::transition(bank, verify16).post;
    assert(after16.states[0].snapshot.position == rows && after16.provisional_rows == rows);
    static_cast<void>(rp::encode(bank, verify16));
    std::vector<std::int64_t> keep{static_cast<std::int64_t>(rows)};
    for (std::size_t i = 0; i < rows; ++i) keep.push_back(static_cast<std::int64_t>(200 + i));
    const auto kept16 = rp::transition(after16, {tp2::session_commit, 0, rows, keep}).post;
    assert(kept16.states[0].snapshot.position == rows && kept16.provisional_rows == 0);
    wide[0] = static_cast<std::int64_t>(rows + 1);
    wide.push_back(999);
    bool too_wide = false;
    try {
      static_cast<void>(rp::transition(bank, {tp2::session_verify, 0, 0, wide}));
    } catch (const std::runtime_error&) {
      too_wide = true;
    }
    assert(too_wide);
  }
  std::cout << "resident speculate verify/commit transition\n";
}

void resident_hello_rejections() {
  for (const std::string fault : {"version", "count", "capacity", "generation", "features", "max_run",
                                 "position", "active", "speculation", "zero_generation", "invalid_count", "max_run_overflow",
                                 "legacy_leader", "legacy_follower"}) {
    ToyModel hm, wm; ToyStates hs{hm}, ws{wm}; bank_size(hs, 2); bank_size(ws, 2);
    tp2::LoopbackLink link;
    auto hh = bank_hooks(hm, hs), wh = bank_hooks(wm, ws);
    if (fault == "count") bank_size(ws, 4);
    if (fault == "invalid_count") bank_size(ws, 9);
    if (fault == "zero_generation") ws.generations[1] = 0;
    if (fault == "max_run_overflow") wh.max_run_tokens = 32769;
    if (fault == "capacity") ws.capacities[1]--;
    if (fault == "generation") ws.generations[0]++;
    if (fault == "features") wh.draw = {};
    if (fault == "max_run") wh.max_run_tokens--;
    if (fault == "position") wm.tokens.push_back(7);
    if (fault == "active") ws.active_slot = 1;
    if (fault == "speculation") wh.max_verify_rows = 2;
    if (fault == "legacy_follower") wh.state_snapshot = {};
    Replica head(hs, &link.end(0), std::move(hh)), worker(ws, nullptr, std::move(wh));
    bool rejected = false;
    std::thread thread([&] { try { worker.follow(link.end(1)); }
      catch (const std::runtime_error&) { rejected = true; link.abort(); } });
    try {
      if (fault == "legacy_leader") link.end(0).send(tp2::session_run, 0, 0, std::array<std::int64_t, 1>{7});
      else if (fault == "version") {
        auto hello = rp::hello(bank_context(hs)); hello[0]++;
        link.end(0).send(tp2::session_bank_hello, 0, 0, hello);
      } else head.negotiate();
    } catch (const std::runtime_error&) { link.abort(); }
    thread.join();
    assert(rejected && wm.forwards == 0 && wm.chunk_calls == 0 && wm.prefill_calls == 0 && ws.mutations == 0);
    std::cout << "resident hello rejected " << fault << '\n';
  }
}

void resident_command_rejections() {
  for (const std::string fault : {"stale_sequence", "skipped_sequence", "active", "generation", "inactive_generation",
        "capacity", "drawn", "committed", "post_position", "post_generation", "post_active", "state_count",
        "payload_count", "negative_count", "overflow_count", "flags", "outer_flags", "outer_position",
        "verify", "commit", "model", "run_size", "chunk_size", "prefill_count", "prefill_overflow",
        "prefill_checkpoint", "fork_source", "fork_target", "replay"}) {
    ToyModel wm; ToyStates ws{wm}; bank_size(ws, 2); tp2::LoopbackLink link;
    Replica worker(ws, nullptr, bank_hooks(wm, ws));
    auto bank = bank_context(ws);
    auto command = rp::encode(bank, {tp2::session_run, tp2::session_want_greedy, 0, {7}});
    auto& v = command.values;
    if (fault == "stale_sequence") v[1] = 0;
    if (fault == "skipped_sequence") v[1] = 2;
    if (fault == "active") v[4] = 2;
    if (fault == "generation") v[12]++;
    if (fault == "inactive_generation") v[17]++;
    if (fault == "capacity") v[14]--;
    if (fault == "drawn") v[20] = 88;
    if (fault == "committed") v[5] = 2;
    if (fault == "post_position") v[8] = 2;
    if (fault == "post_generation") v[7]++;
    if (fault == "post_active") v[6] = 2;
    if (fault == "state_count") v[9] = 4;
    if (fault == "payload_count") v[10] = 2;
    if (fault == "negative_count") v[10] = -1;
    if (fault == "overflow_count") v[10] = std::numeric_limits<std::int64_t>::max();
    if (fault == "flags") v[3] = 8;
    if (fault == "outer_flags") command.flags = 1;
    if (fault == "outer_position") command.position = 1;
    if (fault == "verify") v[2] = tp2::session_verify;
    if (fault == "commit") v[2] = tp2::session_commit;
    if (fault == "model") { v[2] = tp2::session_model; v[3] = 0; }
    if (fault == "run_size") { v.push_back(8); v[10]++; }
    if (fault == "chunk_size") { v[2] = tp2::session_chunk; v[3] = 0; }
    if (fault.starts_with("prefill")) {
      v.resize(21); v[2] = tp2::session_prefill; v[3] = 0;
      if (fault == "prefill_count") v.insert(v.end(), {-1, 7, 8});
      if (fault == "prefill_overflow") v.insert(v.end(), {std::numeric_limits<std::int64_t>::max(), 7, 8});
      if (fault == "prefill_checkpoint") v.insert(v.end(), {1, 3, 0, 7, 8});
      v[10] = v.size() - 21;
    }
    if (fault.starts_with("fork")) {
      command = rp::encode(bank, {tp2::session_fork, 0, 0, {1, 0, 0}});
      command.values[fault == "fork_source" ? 12 : 17]++;
    }
    if (fault == "replay") command = rp::encode(bank, {tp2::session_health, 0, 0, {}});
    std::ostringstream log;
    tp2::MemoryGuard guard({}, "worker", log, [] { return 10ULL << 30; });
    bool rejected = false;
    std::thread thread([&] { try { worker.follow(link.end(1), &guard); }
      catch (const std::runtime_error&) { rejected = true; link.abort(); } });
    const auto hello = rp::hello(bank);
    link.end(0).send(tp2::session_bank_hello, 0, 0, hello);
    assert(link.end(0).receive_reply().values == hello);
    tp2::send_long(link.end(0), command.opcode, command.flags, command.position, command.values);
    if (fault == "replay") {
      assert(link.end(0).receive_reply().opcode == tp2::session_health_reply);
      tp2::send_long(link.end(0), command.opcode, command.flags, command.position, command.values);
    }
    thread.join();
    assert(rejected && wm.forwards == 0 && wm.chunk_calls == 0 && wm.prefill_calls == 0 &&
           ws.mutations == 0 && ws.taken == 0);
    std::cout << "resident command rejected before hooks: " << fault << '\n';
  }
}

// Cursor mode is explicit and cannot select legacy or speculative replicas.
void cursor_stdio_opt_in() {
  for (bool resident : {false, true}) {
    for (bool speculate : {false, true}) {
      ToyModel model;
      ToyStates states{model};
      bank_size(states, 2);
      auto replica_hooks = resident ? bank_hooks(model, states) : hooks(model, states, false);
      Replica head(states, nullptr, std::move(replica_hooks));
      std::istringstream input;
      std::ostringstream output, log;
      tp2::SpeculationConfig config;
      config.enabled = speculate;
      bool refused = false;
      try {
        tp2::serve_leader(head, "test", 50000, {}, input, output, log, nullptr, {}, {}, config,
                          tp2::SessionStdioMode::cursor_v3);
      } catch (const std::invalid_argument&) {
        refused = true;
      }
      bool joint_refused = false;
      std::ostringstream joint_output;
      try {
        tp2::serve_leader(head, "test", 50000, {}, input, joint_output, log, nullptr, {}, {}, config,
                          tp2::SessionStdioMode::cursor_v4);
      } catch (const std::invalid_argument& error) {
        const std::string reason(error.what());
        joint_refused = reason.find("cursor stdio requires resident state") != std::string::npos ||
                        (resident && reason == "joint hooks unavailable");
      }
      check(joint_refused && joint_output.str().empty(), "cursor_v4 rejects missing resident/joint hooks before output");
      // Speculation is transparent to the cursor engine (W0, 2026-10-22): only
      // resident state is required.
      check(refused == !resident, "cursor requires resident state");
      if (refused)
        check(output.str().empty(), "invalid cursor mode wrote ready");
      else
        check(output.str().find("\"schema_version\":3") != std::string::npos,
              "explicit cursor schema3 missing");
    }
  }
}

// A transient actual-post mismatch must escape the serving boundary before
// it tries recovery or publishes a successful request terminal.
void resident_stdio_fatal_post() {
  for (const bool admission_only : {false, true}) {
    ToyModel model; ToyStates states{model}; bank_size(states, 2);
    auto h = bank_hooks(model, states);
    bool bad_once = false;
    const auto snapshot = h.state_snapshot;
    h.state_snapshot = [&](std::size_t slot) {
      auto value = snapshot(slot);
      if (bad_once) { ++value.position; bad_once = false; }
      return value;
    };
    h.step = [&](std::int64_t token, bool want) {
      const auto result = model.step(token, want); bad_once = true; return result;
    };
    Replica head(states, nullptr, std::move(h)); head.negotiate();
    std::istringstream input(std::string(R"({"schema_version":2,"op":"generate","request_id":"fatal","slot":0,"keep":0,"keep_digest":"cbf29ce484222325","append":[)") +
                             (admission_only ? "50001" : "7") + R"(],"max_new_tokens":1,"eos_ids":[49999]})" + "\n");
    std::ostringstream output, log;
    bool escaped = false;
    try { tp2::serve_leader(head, "test", 50000, {}, input, output, log); }
    catch (const std::runtime_error&) { escaped = true; }
    check(escaped != admission_only && states.mutations == 0,
          "resident stdio post failure escapes without recovery; admission refusal stays local");
    check(output.str().find("\"event\":\"done\"") == std::string::npos &&
              output.str().find("\"event\":\"token\"") == std::string::npos,
          "resident stdio failure publishes no successful terminal or token");
    if (admission_only) check(output.str().find("\"event\":\"error\"") != std::string::npos,
                              "resident admission refusal reported");
  }
}

void resident_model_checks() {
  for (const std::string fault : {"send_model", "post_mutation", "throw"}) {
    ToyModel model; ToyStates states{model}; bank_size(states, 2);
    Replica head(states, nullptr, bank_hooks(model, states)); head.negotiate();
    unsigned called = 0; bool failed = false;
    try {
      if (fault == "send_model") head.send_model(tp2::session_stats_begin, {});
      else head.run_model(tp2::session_stats_end, {}, [&] {
        ++called;
        if (fault == "throw") throw std::runtime_error("callback failure");
        model.tokens.push_back(7);
      });
    } catch (const std::runtime_error&) { failed = true; }
    assert(failed && called == (fault == "send_model" ? 0U : 1U));
  }
}

void resident_output_and_post_checks() {
  for (const std::string boundary : {"select", "health", "close"}) {
    ToyModel hm, wm; ToyStates hs{hm}, ws{wm}; bank_size(hs, 2); bank_size(ws, 2);
    tp2::LoopbackLink link; auto wh = bank_hooks(wm, ws);
    wh.step = [&](std::int64_t token, bool want) { return wm.step(token, want) + 1; };
    Replica head(hs, &link.end(0), bank_hooks(hm, hs)), worker(ws, nullptr, std::move(wh));
    bool rejected = false;
    std::thread thread([&] { try { worker.follow(link.end(1)); }
      catch (const std::runtime_error&) { rejected = true; link.abort(); } });
    try {
      head.negotiate(); head.run(0, std::array<std::int64_t, 1>{7}, true, {});
      if (boundary == "select") head.select(1);
      if (boundary == "health") static_cast<void>(head.peer_memory());
      if (boundary == "close") head.close();
    } catch (const std::runtime_error&) {}
    thread.join(); assert(rejected && wm.forwards == 1 && ws.active() == 0 && ws.mutations == 0);
  }
  // Actual local and follower post-state failure is detected immediately, even
  // with no next command. No successful token callback may escape on rank 0.
  for (bool follower : {false, true}) {
    ToyModel hm, wm; ToyStates hs{hm}, ws{wm}; bank_size(hs, 2); bank_size(ws, 2);
    tp2::LoopbackLink link; auto hh = bank_hooks(hm, hs), wh = bank_hooks(wm, ws);
    auto& bad = follower ? wh : hh;
    bad.step = [](std::int64_t, bool) { return 7; }; // fails to commit the position
    Replica head(hs, &link.end(0), hh), worker(ws, nullptr, wh);
    bool rejected = false; unsigned callbacks = 0;
    head.on_token_step = [&] { ++callbacks; };
    std::thread thread([&] { try { worker.follow(link.end(1)); }
      catch (const std::runtime_error&) { rejected = true; link.abort(); } });
    bool local_rejected = false;
    try { head.negotiate(); head.run(0, std::array<std::int64_t, 1>{7}, true, {}); }
    catch (const std::runtime_error&) { local_rejected = true; link.abort(); }
    if (!follower) link.abort();
    thread.join(); assert(rejected);
    if (!follower) assert(local_rejected && callbacks == 0);
  }
  // Reset generation and committed position overflow fail before dispatch.
  for (bool generation : {false, true}) {
    ToyModel model; ToyStates states{model}; bank_size(states, 2);
    auto bank = bank_context(states);
    bank.states[0].snapshot.generation = std::numeric_limits<std::uint64_t>::max();
    bank.states[0].snapshot.position = bank.states[0].snapshot.max_positions;
    bool rejected = false;
    try { static_cast<void>(rp::encode(bank, generation
        ? tp2::Command{tp2::session_reset, 0, bank.states[0].snapshot.position, {0}}
        : tp2::Command{tp2::session_run, 0, bank.states[0].snapshot.position, {7}})); }
    catch (const std::runtime_error&) { rejected = true; }
    assert(rejected);
  }
  // Sequence UINT64_MAX is lossless; the next operation fails closed.
  ToyModel model; ToyStates states{model}; bank_size(states, 2);
  auto bank = bank_context(states); bank.sequence = std::numeric_limits<std::uint64_t>::max();
  const tp2::Command close{tp2::session_close, 0, 0, {}};
  assert(rp::decode(bank, rp::encode(bank, close)).opcode == tp2::session_close);
  bank = rp::transition(bank, close).post;
  bool rejected = false; try { static_cast<void>(rp::encode(bank, close)); }
  catch (const std::runtime_error&) { rejected = true; }
  assert(rejected);
}

// DSpark drafts under the output-invariance contract: the token streams and
// histories of the resident session with DSpark speculation equal the plain
// ones (legacy and resident), greedy and sampled, with and without unusable
// rows; both ranks run every draft step and agree; the drafter's windows
// follow every state operation; the k rule skips negative and low-confidence
// drafts; the counters are consistent.
void dspark_scenarios() {
  for (const bool sampled : {false, true})
    for (const bool truncating : {false, true}) {
      const std::string mode = std::string(sampled ? "sampled" : "greedy") + (truncating ? " truncating" : "");
      const auto plain = copy_session(false, sampled, truncating);
      const auto resident = copy_session(false, sampled, truncating, {true, false, false});
      const auto fast = copy_session(true, sampled, truncating, {true, true, false});
      check(plain.error.empty(), "dspark off " + mode + ": " + plain.error);
      check(resident.error.empty(), "dspark off resident " + mode + ": " + resident.error);
      check(fast.error.empty(), "dspark on " + mode + ": " + fast.error);
      check(resident.tokens == plain.tokens && resident.history == plain.history,
            "dspark " + mode + ": the resident session streams what the legacy one does");
      check(fast.tokens == plain.tokens, "dspark " + mode + ": the token streams are identical");
      check(fast.history == plain.history, "dspark " + mode + ": the final histories are identical");
      check(resident.verifies == 0 && fast.verifies > 0 && fast.dspark_verifies == fast.verifies,
            "dspark " + mode + ": every verify is a DSpark verify");
      check(fast.dspark_kept == fast.kept && fast.kept >= fast.verifies && fast.kept <= fast.usable,
            "dspark " + mode + ": kept rows are counted per DSpark verify");
      check(fast.k_hist[0] + fast.k_hist[1] + fast.k_hist[2] + fast.k_hist[3] + fast.k_hist[4] + fast.k_hist[5] >=
                    fast.verifies &&
                fast.k_hist[2] > 0 && fast.k_hist[3] > 0 && fast.k_hist[5] > 0,
            "dspark " + mode + ": the k rule chose 2 (negative draft), 3 (low confidence) and 5 (all confident)");
      check(fast.window_calls > 0 && fast.draft_calls > fast.verifies,
            "dspark " + mode + ": draft steps after prefill pieces (window only) and after every commit/step");
      check(fast.forwards < resident.forwards, "dspark " + mode + ": fewer forwards (" +
                                                   std::to_string(fast.forwards) + " vs " +
                                                   std::to_string(resident.forwards) + ")");
      check(fast.dspark_report.find("tokens_per_verify=") != std::string::npos &&
                fast.dspark_report.find("T_ms=[") != std::string::npos,
            "dspark " + mode + ": the report has the counters and the T(k) estimates");
      std::printf("dspark %s: %zu tokens, forwards %llu -> %llu, %s\n", mode.c_str(), fast.tokens.size(),
                  static_cast<unsigned long long>(resident.forwards), static_cast<unsigned long long>(fast.forwards),
                  fast.dspark_report.c_str());
    }
  // The drafter present and negotiated but the lookup drafter selected (A/B):
  // lookup verifies, no draft steps, the state operations still paired, outputs unchanged.
  const auto plain = copy_session(false, false, false);
  const auto lookup = copy_session(true, false, false, {true, true, false, true});
  check(lookup.error.empty() && lookup.tokens == plain.tokens && lookup.history == plain.history,
        "dspark A/B lookup: " + lookup.error);
  check(lookup.verifies > 0 && lookup.dspark_verifies == 0 && lookup.draft_calls == 0 && lookup.window_calls == 0,
        "dspark A/B lookup: lookup verifies only, no draft steps");
  check(lookup.drafter_truncates > 0 && lookup.drafter_forks > 0 && lookup.drafter_clears > 0,
        "dspark A/B lookup: the drafter's state operations stay paired with the target's");
  // Speculation off with the drafter loaded (configure_speculation drops the
  // drafter hooks with the verify path): no verifies, no drafter calls.
  const auto off = copy_session(false, false, false, {true, true, false});
  check(off.error.empty() && off.tokens == plain.tokens && off.verifies == 0 && off.draft_calls == 0 &&
            off.drafter_truncates == 0,
        "dspark off with the drafter loaded: " + off.error);
}

// A follower whose drafter disagrees with rank 0's must fail closed on the
// first DSpark VERIFY (rank-identical drafts are the contract).
void dspark_follower_mismatch() {
  const auto result = copy_session(true, false, false, {true, true, true});
  check(!result.error.empty() && result.error.find("DSpark drafts differ") != std::string::npos,
        "dspark follower mismatch fails closed: " + result.error);
  std::cout << "dspark follower mismatch: " << result.error << '\n';
}

// The dspark feature bit: advertised iff the draft hooks exist; a rank without
// them makes the hello differ (no mixed sessions); enable_dspark needs the bit.
void dspark_negotiation() {
  for (const bool follower_has_drafter : {true, false}) {
    tp2::LoopbackLink link;
    CopyModel lm, fm;
    CopyStates ls{lm}, fs{fm};
    MockDrafter ld{lm}, fd{fm};
    tp2::SessionReplica<CopyStates> leader(ls, &link.end(0), copy_hooks(lm, true, &ls, &ld));
    tp2::SessionReplica<CopyStates> follower(fs, nullptr, copy_hooks(fm, true, &fs, follower_has_drafter ? &fd : nullptr));
    std::string follower_error;
    std::thread thread([&] {
      try { follower.follow(link.end(1)); }
      catch (const std::exception& error) { follower_error = error.what(); link.abort(); }
    });
    std::string leader_error;
    try {
      bool early = false;
      try { leader.enable_dspark({}); } catch (const std::runtime_error&) { early = true; }
      check(early, "enable_dspark before negotiation is refused");
      leader.negotiate();
      check(leader.dspark_available(), "dspark advertised by both ranks");
      leader.enable_dspark({});
      check(leader.dspark_enabled(), "dspark enabled after negotiation");
      leader.close();
    } catch (const std::exception& error) {
      leader_error = error.what();
      link.abort();
    }
    thread.join();
    if (follower_has_drafter) {
      check(leader_error.empty() && follower_error.empty(), "dspark negotiation: " + leader_error + follower_error);
    } else {
      check(!leader_error.empty() && !follower_error.empty(), "a rank without the drafter fails the hello on both sides");
    }
  }
  // Draft hooks without the verify path or without a bank are refused at construction.
  {
    CopyModel m; CopyStates st{m}; MockDrafter d{m};
    bool rejected = false;
    try {
      auto hooks = copy_hooks(m, true, &st, &d);
      hooks.verify = {}; hooks.commit = {}; hooks.max_verify_rows = 0;
      tp2::SessionReplica<CopyStates> r(st, nullptr, std::move(hooks));
    } catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "draft hooks without verify hooks are refused");
    rejected = false;
    try { auto hooks = copy_hooks(m, true, &st, &d); hooks.draft_clear = {}; tp2::SessionReplica<CopyStates> r(st, nullptr, std::move(hooks)); }
    catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "a partial set of draft hooks is refused");
  }
  std::cout << "dspark negotiation\n";
}

// session_draft on the resident wire: admitted on RUN / PREFILL / VERIFY /
// COMMIT of a dspark bank only; refused on other opcodes and on banks without
// the bit (an old hello without bit 32 keeps every frame as before).
void dspark_protocol_flags() {
  ToyModel model;
  ToyStates states{model};
  bank_size(states, 2);
  auto plain = bank_context(states);
  plain.features |= rp::speculate;
  auto dspark = plain;
  dspark.features |= rp::dspark;
  const auto accepted = [](const rp::Bank& bank, const tp2::Command& command) {
    try { static_cast<void>(rp::encode(bank, command)); return true; }
    catch (const std::runtime_error&) { return false; }
  };
  const tp2::Command run{tp2::session_run, tp2::session_want_greedy | tp2::session_draft, 0, {7}};
  const tp2::Command prefill{tp2::session_prefill, tp2::session_draft, 0, {0, 7, 8}};
  const tp2::Command verify{tp2::session_verify, tp2::session_draft, 0, {3, 10, 11, 12}};
  check(accepted(dspark, run) && accepted(dspark, prefill) && accepted(dspark, verify),
        "session_draft admitted on RUN, PREFILL and VERIFY of a dspark bank");
  const auto after_verify = rp::transition(dspark, verify).post;
  check(accepted(after_verify, {tp2::session_commit, tp2::session_draft, 3, {2, 20, 21}}),
        "session_draft admitted on COMMIT of a dspark bank");
  check(!accepted(plain, run) && !accepted(plain, prefill) && !accepted(plain, verify),
        "session_draft refused on a bank without the dspark feature");
  check(!accepted(rp::transition(plain, {tp2::session_verify, 0, 0, {3, 10, 11, 12}}).post,
                  {tp2::session_commit, tp2::session_draft, 3, {2, 20, 21}}),
        "session_draft refused on COMMIT without the dspark feature");
  for (const auto opcode : {tp2::session_select, tp2::session_checkpoint, tp2::session_truncate, tp2::session_health})
    check(!accepted(dspark, {opcode, tp2::session_draft, 0, opcode == tp2::session_health ? std::vector<std::int64_t>{} : std::vector<std::int64_t>{1}}),
          "session_draft refused on other opcodes");
  check(!accepted(dspark, {tp2::session_reset, tp2::session_draft, 0, {0}}), "session_draft refused on RESET");
  auto no_speculate = dspark;
  no_speculate.features &= ~rp::speculate;
  bool rejected = false;
  try { static_cast<void>(rp::hello(no_speculate)); } catch (const std::runtime_error&) { rejected = true; }
  check(rejected, "the dspark feature requires speculate");
  check(rp::bits(rp::hello(dspark)[3]) == dspark.features, "the hello carries the dspark bit");
  std::cout << "dspark protocol flags\n";
}

// The k rule (DsparkSchedule): survival from sigmoid(clamp(c, +-60)), the
// expected tokens per step time against T(k), the 0.1 sanity bound, negative
// drafts, the caps, and the T(k) estimates (seeds, EMA, slope fallback).
void dspark_schedule_rule() {
  tp2::DsparkSchedule schedule;
  const std::array<std::int64_t, 5> drafts{1, 2, 3, 4, 5};
  const std::array<float, 5> high{10.0F, 10.0F, 10.0F, 10.0F, 10.0F};
  const std::array<float, 5> low{-10.0F, -10.0F, -10.0F, -10.0F, -10.0F};
  check(schedule.choose(drafts, high, 5) == 5, "all-confident drafts: k = 5");
  check(schedule.choose(drafts, high, 3) == 3, "the caps bound k");
  check(schedule.choose(drafts, high, 0) == 0 && schedule.choose(drafts, high, 100) == 5, "k_cap 0 and k_max");
  check(schedule.choose(drafts, low, 5) == 0, "no confident draft: k = 0 (the plain step)");
  const std::array<float, 5> mixed{10.0F, 10.0F, -3.0F, 10.0F, 10.0F};
  check(schedule.choose(drafts, mixed, 5) == 2, "a low-confidence draft stops the prefix (survival < 0.1)");
  const std::array<std::int64_t, 5> negative{1, 2, -1, 4, 5};
  check(schedule.choose(negative, high, 5) == 2, "a negative draft cuts the candidates");
  // sigmoid(0) = 0.5: survival 0.5, 0.25, 0.125, 0.0625 -> a_4 < 0.1 so k <= 3;
  // expected 1.875 at k = 3 over T(3) = 77 ms vs 1 / 35 ms: k = 0 wins (0.0286 vs 0.0244);
  // but k = 1: 1.5 / 65 = 0.0231, k = 2: 1.75 / 71 = 0.0246 -> still k = 0.
  const std::array<float, 5> half{0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  check(schedule.choose(drafts, half, 5) == 0, "coin-flip drafts do not pay at the seed step times");
  // Faster verify steps change the choice: T(k) = 36 ms for every k.
  tp2::DsparkSchedule fast;
  for (std::size_t k = 0; k <= 5; ++k)
    for (int i = 0; i < 3; ++i) fast.observe_step(k, 31.0);
  for (int i = 0; i < 3; ++i) fast.observe_draft(5.0);
  check(fast.choose(drafts, half, 5) == 3, "cheap verifies make coin-flip drafts pay up to the sanity bound");
  check(std::abs(fast.time_ms(2) - 36.0) < 1e-9, "T(k) = step EMA + draft EMA");
  // Seeds and the slope fallback for unobserved k.
  tp2::DsparkSchedule partial;
  check(std::abs(partial.time_ms(0) - 35.0) < 1e-9 && std::abs(partial.time_ms(5) - 90.0) < 1e-9, "seeded T(k)");
  partial.observe_step(2, 50.0);
  check(std::abs(partial.time_ms(2) - 55.0) < 1e-9, "observed T(2)");
  check(std::abs(partial.time_ms(3) - (50.0 * 72.0 / 66.0 + 5.0)) < 1e-9, "unobserved T(3) = T(2) x the seed ratio");
  check(std::abs(partial.time_ms(0) - 35.0) < 1e-9, "unobserved T(0) stays the seed (the plain step is another path)");
  partial.observe_step(2, 60.0);
  check(std::abs(partial.time_ms(2) - 56.0) < 1e-9, "EMA alpha 0.1");
  partial.observe_step(2, -1.0);
  partial.observe_step(9, 10.0);
  check(std::abs(partial.time_ms(2) - 56.0) < 1e-9, "invalid observations are ignored");
  check(schedule.accept_probability(1e9F) == 1.0 / (1.0 + std::exp(-60.0)) &&
            schedule.accept_probability(std::numeric_limits<float>::quiet_NaN()) == 0.0,
        "confidence logits are clamped to +-60 and NaN never survives");
  std::ostringstream out;
  partial.describe(out);
  check(out.str().rfind("T_ms=[", 0) == 0, "describe starts with the T(k) list: " + out.str());
  std::cout << "dspark schedule rule\n";
}

// M9c: the T(k) estimate of an unobserved k comes from the nearest observed
// verify k (the span path) by the seeds' ratio, never from the plain step
// T(0): the live curve T_ms = [45.6, ?, 64.6, 68.7, 74.8, 80.3] (T_n = [60, 0,
// 170, 165, 24, 88], draft step 8.6 ms) estimated T(1) as (45.6 - 8.6) x 60/30
// + 8.6 = 82.6 ms (a tie between k = 0 and k = 2 went to k = 0), so k = 1
// never won and was never measured.
void dspark_schedule_unobserved_k() {
  tp2::DsparkSchedule schedule;
  const double draft = 8.6;
  const std::array<double, 6> curve{45.6, 0.0, 64.6, 68.7, 74.8, 80.3};
  const std::array<int, 6> counts{60, 0, 170, 165, 24, 88};
  for (int i = 0; i < 10; ++i) schedule.observe_draft(draft);
  for (std::size_t k = 0; k <= 5; ++k)
    for (int i = 0; i < counts[k]; ++i) schedule.observe_step(k, curve[k] - draft);
  for (std::size_t k = 0; k <= 5; ++k)
    if (counts[k] != 0) check(std::abs(schedule.time_ms(k) - curve[k]) < 1e-9, "observed T(" + std::to_string(k) + ")");
  check(schedule.observations(1) == 0, "k = 1 unobserved");
  const auto expected = (64.6 - draft) * (60.0 / 66.0) + draft;
  check(std::abs(schedule.time_ms(1) - expected) < 1e-9,
        "unobserved T(1) = T(2) x 60/66: " + std::to_string(schedule.time_ms(1)) + " vs " + std::to_string(expected));
  check(schedule.time_ms(1) < schedule.time_ms(2) && schedule.time_ms(1) > schedule.time_ms(0),
        "T(0) < T(1) < T(2)");
  // One confident draft then doubt: k = 1 now pays (before the fix k = 0 won).
  const std::array<std::int64_t, 5> drafts{1, 2, 3, 4, 5};
  const std::array<float, 5> one{3.0F, -4.0F, -4.0F, -4.0F, -4.0F};
  check(schedule.choose(drafts, one, 5) == 1, "a single confident draft verifies at k = 1");
  // Only the plain step observed: verifies keep their seeds.
  tp2::DsparkSchedule plain;
  plain.observe_step(0, 40.0);
  check(std::abs(plain.time_ms(3) - (72.0 + 5.0)) < 1e-9, "no verify observed: T(3) is the seed");
  std::cout << "dspark schedule unobserved k\n";
}

// M9c: two requests interleaved token by token through the real SessionEngine
// (cursor advances in round-robin, optionally the cursor service's run-ahead
// after each yield) on a leader + follower with the mock DSpark drafter on
// both ranks. The drafts are a deterministic function of the slot's history,
// so each slot's verify sequence must not depend on what the other slot does.
struct Interleaved {
  std::array<std::vector<std::int64_t>, 3> tokens, history, model_history;
  std::uint64_t verifies{}, kept{}, dspark_verifies{}, dspark_kept{}, forwards{}, carries{}, settles{};
  std::uint64_t early_drafts{}, redrafts{};
  std::uint64_t deferred{}, deferred_seen{};  // V4b: deferred early steps; outstanding after an advance
  std::uint64_t joint_verifies{}, passenger_rows{};
  std::array<std::uint64_t, tp2::DsparkSchedule::max_k + 1> k_hist{};
  std::array<std::map<std::uint64_t, std::int64_t>, 3> rings;  // the leader drafter's final windows
  bool windows{true};
  std::size_t widest{};  // D2: the largest scalar verify (rows)
  std::uint64_t go_words{}, nogo_words{}, word_runs{}, held_frames{};  // G1
  bool order_equal{true};
  std::string error, report;
};
struct InterleavedMode {
  bool speculative{true};
  bool interleave{true};
  bool run_ahead{false};
  bool sampled{false};
  bool carry{true};
  // Round 1 cancels slot 1 after 9 tokens; round 2 continues both slots with
  // keep = the history (the carried rows of a cancelled request settle).
  bool cancel_continue{false};
  std::size_t concurrent_k{5};
  bool ahead{false};  // M14: the early draft steps on both ranks
  bool joint{false};  // J1: joint verifies of both slots (both ranks hold the hooks)
  bool truncating{false};  // every third verify keeps only its first row valid
  std::size_t followers{1};
  std::size_t slots{2};        // J1: three concurrent requests on three banks
  std::size_t joint_banks{2};  // J1: enable_joint_verify(joint_banks)
  // V4b: rank 0 defers the early draft step past the advance (the cursor
  // service's after_write flush, then run-ahead, as serve_cursor_stdio does).
  bool defer{false};
  bool wide{false};  // D2: 16-row verify spans, 15 drafts per step
  bool word{false};  // G1: the go word on every rank
  bool word_late{false};  // G1: the word lands 3 ms after rank 0 issued it
  // The serve's Memory Rule H4 probe: a guard on every slot model and a HEALTH
  // round trip every `health_every` single-token runs (production: 16), also
  // between a switch's COMMIT and the next request's first frame.
  std::size_t health_every{0};
  std::string trace_dir;  // G1 trace on every rank (empty: off)
};
Interleaved interleaved_session(InterleavedMode mode) {
  Interleaved result;
  tp2::LoopbackLink link(static_cast<std::uint32_t>(mode.followers + 1));
  CopyModel leader_model;
  leader_model.truncating = mode.truncating;
  CopyStates leader_states{leader_model};
  leader_states.resize(mode.slots);
  MockDrafter leader_drafter{leader_model};
  leader_drafter.states = &leader_states;
  std::optional<WordChannel> channel;
  if (mode.word) {
    channel.emplace(mode.followers + 1);
    if (mode.word_late) channel->late = std::chrono::milliseconds(3);
  }
  auto leader_hooks = copy_hooks(leader_model, mode.speculative, &leader_states, &leader_drafter, mode.ahead, false,
                                 mode.joint, channel ? &*channel : nullptr, 0);
  std::ostringstream guard_log;
  std::optional<tp2::MemoryGuard> guard;
  if (!mode.trace_dir.empty()) leader_hooks.trace_path = mode.trace_dir + "/g1-rank0.log";
  if (mode.health_every != 0) {
    leader_hooks.health_observe_every = static_cast<std::uint32_t>(mode.health_every);
    guard.emplace(tp2::MemoryGuard::Limits{}, "head", guard_log, [] { return 64ULL << 30; });
  }
  if (mode.wide) widen(leader_hooks, leader_drafter, leader_states, tp2::resident_protocol::max_verify_rows);
  tp2::SessionReplica<CopyStates> leader(leader_states, &link.end(0), std::move(leader_hooks));
  std::vector<std::unique_ptr<CopyFollower>> followers;
  for (std::size_t index = 0; index < mode.followers; ++index) {
    auto& rank = *followers.emplace_back(std::make_unique<CopyFollower>());
    rank.model.truncating = mode.truncating;
    rank.states.resize(mode.slots);
    rank.drafter.states = &rank.states;
    auto rank_hooks = copy_hooks(rank.model, mode.speculative, &rank.states, &rank.drafter, mode.ahead, false, mode.joint,
                                 channel ? &*channel : nullptr, index + 1);
    if (mode.health_every != 0)
      rank_hooks.memory_snapshot = [] { return tp2::MemoryGuard::Snapshot{64ULL << 30, false, false}; };
    // The G1 trace runs on every rank in one late+health case (the serve's
    // diagnostics path; checked below to name frames, words and go runs).
    if (!mode.trace_dir.empty())
      rank_hooks.trace_path = mode.trace_dir + "/g1-rank" + std::to_string(index + 1) + ".log";
    if (mode.wide) widen(rank_hooks, rank.drafter, rank.states, tp2::resident_protocol::max_verify_rows);
    rank.replica.emplace(rank.states, nullptr, std::move(rank_hooks));
  }
  auto& follower_model = followers[0]->model;
  auto& follower_states = followers[0]->states;
  auto& follower_drafter = followers[0]->drafter;
  auto& follower = *followers[0]->replica;
  std::vector<std::thread> threads;
  for (std::size_t index = 0; index < followers.size(); ++index)
    threads.emplace_back([&, index] {
      auto& rank = *followers[index];
      try {
        rank.steps = rank.replica->follow(link.end(static_cast<std::uint32_t>(index + 1)));
      } catch (const std::exception& error) {
        rank.error = "follower " + std::to_string(index + 1) + ": " + error.what();
        link.abort();
        if (channel) channel->abort();
      }
    });
  try {
    leader.negotiate();
    tp2::SpeculationConfig config;
    config.enabled = mode.speculative;
    config.dspark.measure = false;
    config.dspark.concurrent_k = mode.concurrent_k;
    if (mode.speculative) {
      config.drafter = tp2::DrafterKind::dspark;
      leader.enable_dspark(config.dspark);
      if (mode.joint) leader.enable_joint_verify(mode.joint_banks);
    }
    leader.set_carry(mode.carry);
    leader.set_defer_draft(mode.defer);
    std::vector<std::unique_ptr<tp2::ReplicaSlotModel<CopyStates>>> slot_models;
    std::vector<service::SlotModel*> slot_pointers;
    for (std::size_t slot = 0; slot < mode.slots; ++slot) {
      slot_models.push_back(
          std::make_unique<tp2::ReplicaSlotModel<CopyStates>>(leader, slot, guard ? &*guard : nullptr, config));
      slot_pointers.push_back(slot_models.back().get());
    }
    service::SessionEngine engine(slot_pointers, 50001);
    service::SamplingParams params;
    if (mode.sampled) {
      params.temperature = 1.0F;
      params.seed = 91;
    }
    const std::atomic_bool never{false};
    struct Live {
      service::RequestCursorId id{};
      std::size_t slot{}, emitted{}, cancel_after{};
      bool done{};
    };
    const auto request = [&](std::size_t slot, std::vector<std::int64_t> append, std::size_t max_new) {
      service::GenerateCommand command;
      command.request_id = "r" + std::to_string(slot);
      command.slot = slot;
      command.keep = engine.history(slot).size();
      command.keep_digest = engine.digest(slot);
      command.append = std::move(append);
      command.eos_ids = {50000};
      command.max_new_tokens = max_new;
      command.sampling = params;
      return engine.begin(command);
    };
    const auto drive = [&](std::vector<Live> live) {
      const auto step = [&](Live& cursor) {
        service::GenerateObserver observer;
        observer.token = [&](std::int64_t token) {
          result.tokens[cursor.slot].push_back(token);
          ++cursor.emitted;
          return true;
        };
        if (cursor.cancel_after != 0 && cursor.emitted >= cursor.cancel_after) engine.cancel(cursor.id);
        const auto done = engine.advance(cursor.id, {9, false}, observer, never);
        if (mode.defer) {
          if (leader.draft_deferred()) ++result.deferred_seen;
          leader.flush_deferred();  // SessionBackendInfo::after_write
        }
        if (done) cursor.done = true;
        else if (mode.run_ahead) static_cast<void>(engine.run_ahead(cursor.id));
      };
      if (mode.interleave) {
        while (std::any_of(live.begin(), live.end(), [](const Live& cursor) { return !cursor.done; }))
          for (auto& cursor : live)
            if (!cursor.done) step(cursor);
      } else {
        for (auto& cursor : live)
          while (!cursor.done) step(cursor);
      }
    };
    std::vector<Live> round1(mode.slots);
    round1[0] = {request(0, sequence(30, 5), 70), 0, 0, 0, false};
    round1[1] = {request(1, sequence(30, 7), 60), 1, 0, mode.cancel_continue ? 9U : 0U, false};
    if (mode.slots > 2) round1[2] = {request(2, sequence(30, 11), 50), 2, 0, 0, false};
    drive(round1);
    if (mode.cancel_continue) {
      std::vector<Live> round2(mode.slots);
      round2[0] = {request(0, sequence(3, 9), 25), 0, 0, 0, false};
      round2[1] = {request(1, sequence(4, 2), 30), 1, 0, 0, false};
      if (mode.slots > 2) round2[2] = {request(2, sequence(5, 3), 20), 2, 0, 0, false};
      drive(round2);
    }
    leader.resolve();
    for (std::size_t slot = 0; slot < mode.slots; ++slot) {
      const auto history = engine.history(slot);
      result.history[slot].assign(history.begin(), history.end());
      result.model_history[slot] = leader_states.history(slot);
      if (mode.speculative && !leader_drafter.matches(slot, leader_states.history(slot), false))
        result.windows = false;
    }
    std::ostringstream report;
    if (mode.speculative) leader.describe_dspark(report);
    result.report = report.str();
    leader.close();
  } catch (const std::exception& error) {
    result.error = std::string("leader: ") + error.what();
    link.abort();
    if (channel) channel->abort();
  }
  for (auto& thread : threads) thread.join();
  for (const auto& rank : followers)
    if (!rank->error.empty()) result.error = rank->error + (result.error.empty() ? "" : "; " + result.error);
  result.go_words = leader.go_words();
  result.nogo_words = leader.nogo_words();
  result.word_runs = followers.front()->replica->word_runs();
  for (const auto& rank : followers) result.held_frames = std::max(result.held_frames, rank->replica->held_frames());
  for (const auto& rank : followers)
    if (rank->model.order != leader_model.order) result.order_equal = false;
  for (const auto& rank : followers) {
    if (result.error.empty() && (leader_model.tokens != rank->model.tokens ||
                                 leader_states.parked != rank->states.parked || leader.steps() != rank->steps))
      result.error = "the ranks' histories or step counts differ";
    if (result.error.empty() && mode.speculative &&
        (leader_drafter.rings != rank->drafter.rings || leader_drafter.draft_calls != rank->drafter.draft_calls ||
         leader.redrafts() != rank->replica->redrafts() || leader.joint_verifies() != rank->replica->joint_verifies()))
      result.error = "the ranks' drafter windows, draft or joint counts differ";
  }
  static_cast<void>(follower_model);
  static_cast<void>(follower_states);
  static_cast<void>(follower_drafter);
  static_cast<void>(follower);
  result.joint_verifies = leader.joint_verifies();
  result.passenger_rows = leader.joint_passenger_rows();
  result.early_drafts = leader.early_drafts();
  result.redrafts = leader.redrafts();
  result.deferred = leader.deferred_drafts();
  result.rings = leader_drafter.rings;
  result.verifies = leader.verifies();
  result.kept = leader.kept_rows();
  result.dspark_verifies = leader.dspark_verifies();
  result.dspark_kept = leader.dspark_kept();
  result.k_hist = leader.dspark_k_histogram();
  result.forwards = leader_model.forwards;
  result.widest = leader_model.widest;
  result.carries = leader.carries();
  result.settles = leader.settles();
  return result;
}

void dspark_interleaved() {
  const auto per = [](const Interleaved& run) {
    return run.dspark_verifies ? static_cast<double>(run.dspark_kept) / static_cast<double>(run.dspark_verifies)
                               : 0.0;
  };
  for (const bool sampled : {false, true})
    for (const bool run_ahead : {false, true}) {
      const std::string name = std::string(sampled ? "sampled" : "greedy") + (run_ahead ? " run-ahead" : "");
      InterleavedMode mode;
      mode.sampled = sampled;
      mode.run_ahead = run_ahead;
      auto plain_mode = mode;
      plain_mode.speculative = false;
      auto alone_mode = mode;
      alone_mode.interleave = false;
      auto old_mode = mode;
      old_mode.carry = false;
      const auto plain = interleaved_session(plain_mode);
      const auto alone = interleaved_session(alone_mode);
      const auto mixed = interleaved_session(mode);
      const auto old = interleaved_session(old_mode);
      for (const auto* run : {&plain, &alone, &mixed, &old})
        check(run->error.empty(), "dspark interleaved " + name + ": " + run->error);
      for (const auto* run : {&plain, &alone, &mixed, &old}) {
        check(run->tokens == plain.tokens && run->history == plain.history,
              "dspark interleaved " + name + ": the token streams and histories equal the plain ones");
        check(run->model_history == run->history && run->windows,
              "dspark interleaved " + name + ": the model and the drafter hold exactly the engine's history");
      }
      check(alone.dspark_verifies > 0 && alone.carries == 0, "dspark interleaved " + name + ": the lone run verifies");
      // The acceptance of interleaved requests equals the lone requests' exactly
      // (same verifies, same kept rows, same k choices): switches lose nothing.
      check(mixed.dspark_verifies == alone.dspark_verifies && mixed.dspark_kept == alone.dspark_kept &&
                mixed.k_hist == alone.k_hist && mixed.forwards == alone.forwards,
            "dspark interleaved " + name + ": acceptance equals the single-slot case (verifies " +
                std::to_string(mixed.dspark_verifies) + " vs " + std::to_string(alone.dspark_verifies) + ", kept " +
                std::to_string(mixed.dspark_kept) + " vs " + std::to_string(alone.dspark_kept) + ")");
      check(mixed.carries > 0 && mixed.settles == 0, "dspark interleaved " + name + ": switches carried rows");
      // Without carry (the code before M9c) every switch committed only the
      // served rows: the acceptance collapsed towards one token per verify.
      check(old.dspark_verifies > alone.dspark_verifies && per(old) < per(alone),
            "dspark interleaved " + name + ": without carry the acceptance drops");
      std::printf("dspark interleaved %s: tokens/verify alone %.2f, interleaved %.2f, without carry %.2f; "
                  "forwards plain %llu alone %llu interleaved %llu without carry %llu\n",
                  name.c_str(), per(alone), per(mixed), per(old), static_cast<unsigned long long>(plain.forwards),
                  static_cast<unsigned long long>(alone.forwards), static_cast<unsigned long long>(mixed.forwards),
                  static_cast<unsigned long long>(old.forwards));
    }
  // A cancelled request leaves carried rows: the continuation (keep = the
  // history) settles them (restore + replay), exactly.
  {
    InterleavedMode mode;
    mode.cancel_continue = true;
    auto plain_mode = mode;
    plain_mode.speculative = false;
    const auto plain = interleaved_session(plain_mode);
    const auto mixed = interleaved_session(mode);
    check(plain.error.empty() && mixed.error.empty(), "dspark cancel-continue: " + plain.error + mixed.error);
    check(mixed.tokens == plain.tokens && mixed.history == plain.history && mixed.model_history == mixed.history &&
              plain.model_history == plain.history && mixed.windows,
          "dspark cancel-continue: streams, histories and the drafter window equal the plain run");
    check(mixed.settles > 0, "dspark cancel-continue: the cancelled request's carried rows settled");
    std::printf("dspark cancel-continue: settles %llu carries %llu\n",
                static_cast<unsigned long long>(mixed.settles), static_cast<unsigned long long>(mixed.carries));
  }
  // Run-ahead + cancel + a continuation that keeps the whole history: the
  // run-ahead step computed one feed past the committed history, which the
  // next request must drop (SessionEngine ran_ahead_; before M9c the model
  // stayed one position ahead and the continuation's outputs were wrong).
  for (const bool speculative : {false, true}) {
    InterleavedMode mode;
    mode.cancel_continue = true;
    mode.run_ahead = true;
    mode.speculative = speculative;
    InterleavedMode reference_mode;
    reference_mode.cancel_continue = true;
    reference_mode.speculative = false;
    const auto reference = interleaved_session(reference_mode);
    const auto ahead = interleaved_session(mode);
    const std::string name = speculative ? "dspark" : "plain";
    check(reference.error.empty() && ahead.error.empty(), "run-ahead cancel-continue " + name + ": " + ahead.error);
    check(ahead.tokens == reference.tokens && ahead.history == reference.history &&
              ahead.model_history == ahead.history && ahead.windows,
          "run-ahead cancel-continue " + name + ": streams and state equal the reference");
  }
  // The concurrency cap: 0 = plain steps while the other request interleaves;
  // outputs never change.
  {
    InterleavedMode mode;
    mode.concurrent_k = 0;
    auto plain_mode = mode;
    plain_mode.speculative = false;
    const auto plain = interleaved_session(plain_mode);
    const auto capped = interleaved_session(mode);
    check(plain.error.empty() && capped.error.empty(), "dspark concurrent cap: " + plain.error + capped.error);
    check(capped.tokens == plain.tokens && capped.history == plain.history, "dspark concurrent cap: outputs unchanged");
    check(capped.report.find("concurrent_caps=0 ") == std::string::npos,
          "dspark concurrent cap: the cap engaged: " + capped.report);
    std::printf("dspark concurrent cap 0: verifies %llu, forwards %llu (plain %llu)\n",
                static_cast<unsigned long long>(capped.dspark_verifies),
                static_cast<unsigned long long>(capped.forwards), static_cast<unsigned long long>(plain.forwards));
  }
  std::cout << "dspark interleaved\n";
}

// ---- M14: early draft steps (MIRAGE_V41_FOLLOWER_AHEAD=1) -------------------
// Every rank runs a DSpark verify's draft step right after the verify over
// its accepted bound (no wait for rank 0's COMMIT); a shorter COMMIT restores
// the drafter rows and drafts again. Leader + three followers (the TP4
// group): outputs, histories, step counts, verify/k decisions and the
// drafter windows of every rank equal the flag-off run's exactly.
void dspark_follower_ahead() {
  for (const bool sampled : {false, true})
    for (const bool truncating : {false, true}) {
      const std::string mode = std::string(sampled ? "sampled" : "greedy") + (truncating ? " truncating" : "");
      CopyMode off_mode{true, true, false};
      off_mode.followers = 3;
      auto on_mode = off_mode;
      on_mode.ahead = true;
      const auto off = copy_session(true, sampled, truncating, off_mode);
      const auto on = copy_session(true, sampled, truncating, on_mode);
      check(off.error.empty() && on.error.empty(), "dspark ahead " + mode + ": " + off.error + " | " + on.error);
      check(on.tokens == off.tokens && on.history == off.history && on.steps == off.steps &&
                on.follower_steps == off.follower_steps,
            "dspark ahead " + mode + ": streams, histories and step counts equal the flag-off run");
      check(on.rings == off.rings, "dspark ahead " + mode + ": the drafter windows equal the flag-off run's");
      check(on.verifies == off.verifies && on.dspark_kept == off.dspark_kept && on.k_hist == off.k_hist &&
                on.forwards == off.forwards,
            "dspark ahead " + mode + ": the same verifies, kept rows and k choices");
      check(off.early_drafts == 0 && off.redrafts == 0 && on.early_drafts == on.dspark_verifies &&
                on.dspark_verifies > 0,
            "dspark ahead " + mode + ": every DSpark verify drafted early, none without the flag");
      check(on.redrafts > 0 && on.restores == on.redrafts && on.saves >= on.redrafts &&
                on.draft_calls == off.draft_calls + on.redrafts,
            "dspark ahead " + mode + ": shorter commits (request ends, rollbacks, forks) redrafted after a restore");
      check(on.dspark_report.find(" early_drafts=") != std::string::npos &&
                on.dspark_report.find(" redrafts=") != std::string::npos,
            "dspark ahead " + mode + ": the report counts early drafts and redrafts");
      std::printf("dspark ahead %s: verifies %llu early %llu redrafts %llu draft steps %llu -> %llu\n", mode.c_str(),
                  static_cast<unsigned long long>(on.dspark_verifies), static_cast<unsigned long long>(on.early_drafts),
                  static_cast<unsigned long long>(on.redrafts), static_cast<unsigned long long>(off.draft_calls),
                  static_cast<unsigned long long>(on.draft_calls));
    }
}

// V4b: rank 0's deferred early draft steps and Engram warm-up. The streams,
// histories, step counts, k choices and every rank's drafter windows equal
// the M14 run's; each DSpark verify's inputs are a prefix of the candidates
// rank 0 warmed at that position (the warm is a superset of every k).
void dspark_step_glue() {
  for (const bool sampled : {false, true})
    for (const bool truncating : {false, true}) {
      const std::string mode = std::string(sampled ? "sampled" : "greedy") + (truncating ? " truncating" : "");
      CopyMode base{true, true, false};
      base.followers = 3;
      base.ahead = true;
      for (const bool defer : {false, true}) {
        auto glue = base;
        glue.warm = true;
        glue.defer = defer;
        const auto off = copy_session(true, sampled, truncating, base);
        const auto on = copy_session(true, sampled, truncating, glue);
        const std::string what = "dspark step glue " + mode + (defer ? " defer" : "") + ": ";
        check(off.error.empty() && on.error.empty(), what + off.error + " | " + on.error);
        check(on.tokens == off.tokens && on.history == off.history && on.steps == off.steps &&
                  on.follower_steps == off.follower_steps && on.rings == off.rings,
              what + "streams, histories, step counts and drafter windows equal the M14 run");
        check(on.verifies == off.verifies && on.dspark_kept == off.dspark_kept && on.k_hist == off.k_hist &&
                  on.forwards == off.forwards && on.redrafts == off.redrafts && on.early_drafts == off.early_drafts,
              what + "the same verifies, kept rows, k choices and early steps");
        check(off.warms == 0 && on.warms > 0 && on.warm_misses == 0 && on.warm_hits == on.dspark_verifies,
              what + "every DSpark verify's inputs were warmed (" + std::to_string(on.warm_hits) + "/" +
                  std::to_string(on.dspark_verifies) + ", misses " + std::to_string(on.warm_misses) + ")");
        check(on.dspark_report.find(" chain=") != std::string::npos &&
                  on.dspark_report.find(" chain=0/") == std::string::npos,
              what + "the chain measurement saw predictable verifies: " + on.dspark_report);
        check(on.dspark_report.find(" engram_warms=") != std::string::npos &&
                  (on.dspark_report.find(" deferred_drafts=0 ") == std::string::npos) == defer,
              what + "the report counts warms and deferred steps: " + on.dspark_report);
      }
    }
  // Without draft_ahead nothing is deferred (the COMMIT runs the draft step).
  CopyMode plain_mode{true, true, false};
  plain_mode.followers = 3;
  auto commit = plain_mode;
  commit.defer = true;
  commit.warm = true;
  const auto plain = copy_session(true, false, true, plain_mode);
  const auto glue = copy_session(true, false, true, commit);
  check(plain.error.empty() && glue.error.empty() && glue.tokens == plain.tokens && glue.rings == plain.rings &&
            glue.warm_misses == 0 && glue.warm_hits == glue.dspark_verifies &&
            glue.dspark_report.find(" deferred_drafts=0 ") != std::string::npos,
        "dspark step glue without draft_ahead: unchanged, warmed, nothing deferred: " + glue.error);
  std::cout << "dspark step glue\n";
}

// D2: verify spans of resident_protocol::max_verify_rows (16) rows: the
// drafter offers 15 drafts, the k rule reaches k = 15 and 16-row VERIFY /
// COMMIT frames cross the link (leader + three followers, early draft steps
// on, checkpoints every 39 positions); the outputs equal the plain run's and
// the ranks agree. Fail closed: a follower whose hooks keep the 8-row cap
// refuses the first wider VERIFY on both sides; hooks whose cap exceeds the
// wire bound or the frame's committed bound are refused at construction.
void dspark_wide_spans() {
  for (const bool sampled : {false, true})
    for (const bool truncating : {false, true}) {
      const std::string mode = std::string(sampled ? "sampled" : "greedy") + (truncating ? " truncating" : "");
      const std::string what = "dspark wide " + mode + ": ";
      const auto plain = copy_session(false, sampled, truncating);
      CopyMode wide{true, true, false};
      wide.followers = 3;
      wide.ahead = true;
      wide.wide = true;
      const auto fast = copy_session(true, sampled, truncating, wide);
      check(plain.error.empty() && fast.error.empty(), what + plain.error + " | " + fast.error);
      check(fast.tokens == plain.tokens && fast.history == plain.history,
            what + "the token streams and histories equal the plain run's");
      check(fast.widest == tp2::resident_protocol::max_verify_rows && fast.k_hist[tp2::DsparkSchedule::max_k] > 0 &&
                fast.k_hist[2] > 0 && fast.k_hist[3] > 0,
            what + "16-row verifies ran (k = 15) beside the shorter choices (widest " + std::to_string(fast.widest) +
                ")");
      check(fast.dspark_verifies == fast.verifies && fast.early_drafts == fast.dspark_verifies &&
                fast.forwards < plain.forwards,
            what + "every verify a DSpark verify with an early draft step, fewer forwards");
      std::printf("dspark wide %s: %zu tokens, forwards %llu -> %llu, widest %zu, k_hist[15] %llu\n", mode.c_str(),
                  fast.tokens.size(), static_cast<unsigned long long>(plain.forwards),
                  static_cast<unsigned long long>(fast.forwards), fast.widest,
                  static_cast<unsigned long long>(fast.k_hist[tp2::DsparkSchedule::max_k]));
    }
  CopyMode narrow{true, true, false};
  narrow.followers = 3;
  narrow.ahead = true;
  narrow.wide = true;
  narrow.narrow_follower = true;
  const auto mixed = copy_session(true, false, false, narrow);
  check(!mixed.error.empty() && mixed.error.find("session verify differs") != std::string::npos,
        "dspark wide: a follower capped at 8 rows fails closed on the first wider VERIFY: " + mixed.error);
  {
    CopyModel m;
    CopyStates st{m};
    MockDrafter d{m};
    auto above_wire = copy_hooks(m, true, &st, &d);
    above_wire.max_verify_rows = tp2::resident_protocol::max_verify_rows + 1;
    above_wire.max_run_tokens = 64;
    bool rejected = false;
    try { tp2::SessionReplica<CopyStates> r(st, nullptr, std::move(above_wire)); }
    catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "a verify cap above the wire bound is refused at construction");
    auto above_frame = copy_hooks(m, true, &st, &d);
    above_frame.max_verify_rows = tp2::resident_protocol::max_verify_rows;  // max_run_tokens stays 9
    rejected = false;
    try { tp2::SessionReplica<CopyStates> r(st, nullptr, std::move(above_frame)); }
    catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "a verify cap above the resident frame's committed bound is refused at construction");
  }
  std::cout << "dspark wide spans\n";
}

// D2 under the engine: interleaved requests, run-ahead with cancel +
// continuation, and J1 joint verifies (two banks of at most 8 rows each, k <= 7
// per bank, 16 rows in all) at 16-row spans; the outputs equal the plain run's
// and every rank agrees (interleaved_session checks the followers).
void dspark_wide_interleaved() {
  std::vector<std::pair<std::string, InterleavedMode>> modes;
  InterleavedMode base;
  base.ahead = true;
  base.wide = true;
  base.followers = 3;
  base.concurrent_k = tp2::DsparkSchedule::max_k;
  modes.emplace_back("interleaved", base);
  auto cancel = base;
  cancel.run_ahead = true;
  cancel.cancel_continue = true;
  modes.emplace_back("run-ahead cancel-continue", cancel);
  auto joint = base;
  joint.joint = true;
  modes.emplace_back("joint", joint);
  for (const auto& [name, mode] : modes) {
    auto plain_mode = mode;
    plain_mode.speculative = false;
    const auto plain = interleaved_session(plain_mode);
    const auto wide = interleaved_session(mode);
    const std::string what = "dspark wide " + name + ": ";
    check(plain.error.empty() && wide.error.empty(), what + plain.error + " | " + wide.error);
    check(wide.tokens == plain.tokens && wide.history == plain.history && wide.model_history == wide.history &&
              wide.windows,
          what + "the token streams, histories and drafter windows equal the plain run's");
    check(wide.dspark_verifies > 0 && wide.early_drafts > 0 && wide.forwards < plain.forwards,
          what + "DSpark verifies with early draft steps, fewer forwards");
    if (mode.joint) check(wide.joint_verifies > 0, what + "joint verifies ran");
    else check(wide.widest == tp2::resident_protocol::max_verify_rows, what + "16-row verifies ran (widest " +
                                                                              std::to_string(wide.widest) + ")");
    std::printf("dspark wide %s: verifies %llu joint %llu widest %zu forwards %llu -> %llu\n", name.c_str(),
                static_cast<unsigned long long>(wide.dspark_verifies), static_cast<unsigned long long>(wide.joint_verifies),
                wide.widest, static_cast<unsigned long long>(plain.forwards), static_cast<unsigned long long>(wide.forwards));
  }
}

// V2 coupled drafts (bank feature dspark_coupled): a sampled request's draft
// steps get the request's words on every rank (the same ones: the followers'
// drafts are checked against rank 0's and their counts compared), the mock then
// drafts the target's own draws, so more rows are accepted; the token streams
// never change; greedy requests with the feature on behave exactly as with it off.
void dspark_coupled() {
  for (const bool ahead : {false, true})
    for (const bool truncating : {false, true}) {
      const std::string mode = std::string(ahead ? "ahead" : "commit") + (truncating ? " truncating" : "");
      CopyMode base{true, true, false};
      base.followers = 3;
      base.ahead = ahead;
      auto coupled_mode = base;
      coupled_mode.coupled = true;
      const auto plain = copy_session(false, true, truncating);
      const auto greedy_drafts = copy_session(true, true, truncating, base);
      const auto coupled = copy_session(true, true, truncating, coupled_mode);
      const std::string what = "dspark coupled " + mode + ": ";
      check(plain.error.empty() && greedy_drafts.error.empty() && coupled.error.empty(),
            what + greedy_drafts.error + " | " + coupled.error);
      check(coupled.tokens == plain.tokens && coupled.history == plain.history &&
                greedy_drafts.tokens == plain.tokens,
            what + "sampled token streams equal the plain run's");
      check(greedy_drafts.coupled_calls == 0 && coupled.coupled_calls > 0 &&
                coupled.coupled_calls == coupled.replica_coupled,
            what + "sampling words reach the drafter only with the feature");
      const auto per_verify = [](const Stream& s) {
        return s.dspark_verifies ? static_cast<double>(s.dspark_kept) / static_cast<double>(s.dspark_verifies) : 0.0;
      };
      check(per_verify(coupled) > per_verify(greedy_drafts),
            what + "coupled drafts keep more rows per verify (" + std::to_string(per_verify(coupled)) + " vs " +
                std::to_string(per_verify(greedy_drafts)) + ")");
      const auto greedy_off = copy_session(true, false, truncating, base);
      const auto greedy_on = copy_session(true, false, truncating, coupled_mode);
      check(greedy_off.error.empty() && greedy_on.error.empty() && greedy_on.tokens == greedy_off.tokens &&
                greedy_on.history == greedy_off.history && greedy_on.k_hist == greedy_off.k_hist &&
                greedy_on.dspark_kept == greedy_off.dspark_kept && greedy_on.draft_calls == greedy_off.draft_calls &&
                greedy_on.rings == greedy_off.rings && greedy_on.coupled_calls == 0,
            what + "greedy requests are unchanged by the feature: " + greedy_on.error);
      std::printf("dspark coupled %s: tokens/verify greedy drafts %.3f -> coupled %.3f (%llu coupled draft steps)\n",
                  mode.c_str(), per_verify(greedy_drafts), per_verify(coupled),
                  static_cast<unsigned long long>(coupled.coupled_calls));
    }
  // The hello: a follower without the feature makes it differ on both sides.
  for (const bool follower_coupled : {true, false}) {
    tp2::LoopbackLink link;
    CopyModel lm, fm;
    CopyStates ls{lm}, fs{fm};
    MockDrafter ld{lm}, fd{fm};
    tp2::SessionReplica<CopyStates> leader(ls, &link.end(0), copy_hooks(lm, true, &ls, &ld, false, true));
    tp2::SessionReplica<CopyStates> follower(fs, nullptr, copy_hooks(fm, true, &fs, &fd, false, follower_coupled));
    std::string follower_error, leader_error;
    std::thread thread([&] {
      try { follower.follow(link.end(1)); }
      catch (const std::exception& error) { follower_error = error.what(); link.abort(); }
    });
    try {
      leader.negotiate();
      check(leader.draft_coupled(), "dspark_coupled negotiated by both ranks");
      leader.close();
    } catch (const std::exception& error) {
      leader_error = error.what();
      link.abort();
    }
    thread.join();
    if (follower_coupled) check(leader_error.empty() && follower_error.empty(), "dspark coupled hello: " + leader_error + follower_error);
    else check(!leader_error.empty() && !follower_error.empty(), "a rank without coupled drafts fails the hello on both sides");
  }
  // Coupled drafts need the sampler.
  {
    CopyModel m; CopyStates st{m}; MockDrafter d{m};
    bool rejected = false;
    try {
      auto hooks = copy_hooks(m, true, &st, &d, false, true);
      hooks.draw = {};
      tp2::SessionReplica<CopyStates> r(st, nullptr, std::move(hooks));
    } catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "draft_coupled without draw is refused");
  }
  // The bank feature needs dspark and sampling.
  {
    tp2::resident_protocol::Bank bank;
    bank.features = tp2::resident_protocol::dspark_coupled | tp2::resident_protocol::sampling;
    bool rejected = false;
    try { tp2::resident_protocol::validate_version(bank); } catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "dspark_coupled without dspark is refused");
    bank.features |= tp2::resident_protocol::dspark | tp2::resident_protocol::speculate;
    rejected = false;
    try { tp2::resident_protocol::validate_version(bank); } catch (const std::runtime_error&) { rejected = true; }
    check(!rejected, "dspark_coupled with dspark + sampling is admitted");
    bank.features &= ~tp2::resident_protocol::sampling;
    rejected = false;
    try { tp2::resident_protocol::validate_version(bank); } catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "dspark_coupled without sampling is refused");
  }
  std::cout << "dspark coupled\n";
}

// What rank 0 may do right after a verify that a follower cannot predict.
enum class AfterVerify { close, sampling, truncate, switch_carry, switch_drop, reset, fork };
struct AheadScript {
  std::vector<std::int64_t> tokens;
  std::array<std::vector<std::int64_t>, 2> history;
  std::vector<std::array<std::map<std::uint64_t, std::int64_t>, 3>> rings;  // every rank's
  std::uint64_t steps{}, redrafts_at_op{}, redrafts{};
  std::uint64_t go_words{}, nogo_words{};  // G1
  bool order_equal{true};
  std::string error;
};
// Leader + three followers: a request decodes until its 4th verify (rows > 1
// accepted, only the first served), then `op` happens at once, then the
// session goes on (except close). `ahead`: the early draft steps.
// `defer` (V4b): rank 0 defers the early step; the op itself must run it
// first (no HEALTH probe in between).
// `word` (G1): the go word on every rank; the op forces a no-go word.
AheadScript ahead_script(bool ahead, AfterVerify op, bool defer = false, bool word = false, bool late = false) {
  AheadScript result;
  tp2::LoopbackLink link(4);
  std::optional<WordChannel> channel;
  if (word) channel.emplace(4);
  if (channel && late) channel->late = std::chrono::milliseconds(3);
  std::vector<std::unique_ptr<CopyFollower>> ranks;
  for (std::size_t rank = 0; rank < 4; ++rank) {
    auto& value = *ranks.emplace_back(std::make_unique<CopyFollower>());
    auto hooks = copy_hooks(value.model, true, &value.states, &value.drafter, ahead, false, false,
                            channel ? &*channel : nullptr, rank);
    // HEALTH while the verify (and its early draft step) is pending.
    hooks.memory_snapshot = [rank] { return tp2::MemoryGuard::Snapshot{(64ULL << 30) - rank, false, false}; };
    value.replica.emplace(value.states, rank == 0 ? &link.end(0) : nullptr, std::move(hooks));
  }
  auto& leader = *ranks[0]->replica;
  std::vector<std::thread> threads;
  for (std::size_t rank = 1; rank < 4; ++rank)
    threads.emplace_back([&, rank] {
      try {
        ranks[rank]->steps = ranks[rank]->replica->follow(link.end(static_cast<std::uint32_t>(rank)));
      } catch (const std::exception& error) {
        ranks[rank]->error = "follower " + std::to_string(rank) + ": " + error.what();
        link.abort();
        if (channel) channel->abort();
      }
    });
  try {
    leader.negotiate();
    check(leader.draft_ahead() == ahead, "the bank negotiated draft_ahead as configured");
    check(leader.go_word() == word, "the bank negotiated go_word as configured");
    tp2::SpeculationConfig config;
    config.enabled = true;
    config.drafter = tp2::DrafterKind::dspark;
    config.dspark.measure = false;
    leader.enable_dspark(config.dspark);
    leader.set_carry(op != AfterVerify::switch_drop && op != AfterVerify::fork);  // fork: no carry, an undo
    tp2::ReplicaSlotModel<CopyStates> slot0(leader, 0, nullptr, config), slot1(leader, 1, nullptr, config);
    service::SamplingParams params;
    // Feeds the engine's pattern (prompt in pieces, then each token); stops
    // right after the `stop_after`-th verify of this call when nonzero.
    const auto generate = [&](tp2::ReplicaSlotModel<CopyStates>& slot, std::span<const std::int64_t> prompt,
                              std::size_t count, std::uint64_t stop_after) {
      slot.set_sampling(params);
      std::int64_t next = -1;
      for (std::size_t offset = 0; offset < prompt.size();) {
        const auto chunk = std::min<std::size_t>(9, prompt.size() - offset);
        next = slot.run(prompt.subspan(offset, chunk), offset + chunk == prompt.size());
        offset += chunk;
      }
      const auto verifies = leader.verifies();
      for (std::size_t index = 0; index < count; ++index) {
        result.tokens.push_back(next);
        if (stop_after != 0 && leader.verifies() == verifies + stop_after) return true;
        if (index + 1 == count) break;
        const std::int64_t feed = next;
        next = slot.run(std::span<const std::int64_t>(&feed, 1), true);
      }
      return false;
    };
    leader.set_defer_draft(defer);
    check(generate(slot0, sequence(30, 5), 200, 4), "the script reached its 4th verify");
    if (defer) {
      check(leader.draft_deferred(), "the 4th verify deferred its early draft step");
    } else {
      const auto health = leader.peer_memory();  // the Memory Rule H4 probe of every 16th token
      check(health && health->available == (64ULL << 30) - 3 && !health->refuse && !health->cancel,
            "HEALTH while the verify's early draft step is pending");
    }
    switch (op) {
      case AfterVerify::close: break;
      case AfterVerify::sampling:
        params.temperature = 1.0F;
        params.seed = 3;
        generate(slot0, sequence(2, 8), 20, 0);
        break;
      case AfterVerify::truncate:
        static_cast<void>(slot0.truncate(25));
        generate(slot0, sequence(5, 4), 20, 0);
        break;
      case AfterVerify::switch_carry:
      case AfterVerify::switch_drop:
        generate(slot1, sequence(12, 6), 15, 0);
        generate(slot0, sequence(3, 2), 20, 0);
        break;
      case AfterVerify::reset:
        slot0.reset();
        generate(slot0, sequence(20, 9), 20, 0);
        break;
      case AfterVerify::fork:
        static_cast<void>(slot1.fork_from(slot0, 26));
        generate(slot1, sequence(6, 3), 20, 0);
        break;
    }
    result.redrafts_at_op = leader.redrafts();
    leader.close();
  } catch (const std::exception& error) {
    result.error = std::string("leader: ") + error.what();
    link.abort();
    if (channel) channel->abort();
  }
  for (auto& thread : threads) thread.join();
  for (const auto& rank : ranks)
    if (!rank->error.empty()) result.error += (result.error.empty() ? "" : "; ") + rank->error;
  result.redrafts = leader.redrafts();
  result.steps = leader.steps();
  result.go_words = leader.go_words();
  result.nogo_words = leader.nogo_words();
  for (const auto& rank : ranks)
    if (rank->model.order != ranks[0]->model.order) result.order_equal = false;
  for (std::size_t slot = 0; slot < 2; ++slot) result.history[slot] = ranks[0]->states.history(slot);
  for (const auto& rank : ranks) {
    result.rings.push_back(rank->drafter.rings);
    if (result.error.empty() && rank.get() != ranks[0].get() &&
        (rank->model.tokens != ranks[0]->model.tokens || rank->states.parked != ranks[0]->states.parked ||
         rank->steps != result.steps || rank->replica->redrafts() != result.redrafts))
      result.error = "the ranks' histories, step counts or redrafts differ";
  }
  return result;
}

// G1: the next verify's go word (docs/plans/deepseek-v41-g1-go-word.md). With
// the word on, every follower runs each predicted verify from its own drafts
// before the frame arrives; the outputs, histories, step counts and every
// rank's drafter windows equal the M14 run's, every rank's hook order (draft,
// word, verify, joint) is rank 0's, rank 0's go words equal the followers'
// word runs, and every unpredictable op after a verify, the request ends,
// switches, HEALTH while waiting and joint verifies take the no-go path exactly
// as without the word. Fail closed: a follower without the word hooks (the
// hello), a tampered word (k, cycle), hooks without the early steps.
void dspark_go_word() {
  for (const bool late : {false, true})
  for (const bool sampled : {false, true})
    for (const bool truncating : {false, true}) {
      const std::string mode = std::string(sampled ? "sampled" : "greedy") + (truncating ? " truncating" : "") +
                               (late ? " late" : "");
      const std::string what = "dspark go word " + mode + ": ";
      CopyMode base{true, true, false};
      base.followers = 3;
      base.ahead = true;
      auto word = base;
      word.word = true;
      word.word_late = late;
      const auto off = copy_session(true, sampled, truncating, base);
      const auto on = copy_session(true, sampled, truncating, word);
      check(off.error.empty() && on.error.empty(), what + off.error + " | " + on.error);
      check(on.tokens == off.tokens && on.history == off.history && on.steps == off.steps &&
                on.follower_steps == off.follower_steps && on.rings == off.rings,
            what + "streams, histories, step counts and drafter windows equal the M14 run");
      check(on.verifies == off.verifies && on.dspark_kept == off.dspark_kept && on.k_hist == off.k_hist &&
                on.forwards == off.forwards && on.redrafts == off.redrafts && on.early_drafts == off.early_drafts,
            what + "the same verifies, kept rows, k choices, forwards and early steps");
      check(on.order_equal, what + "every rank issued its draft steps, words and verifies in rank 0's order");
      check(on.go_words > 0 && on.go_words + on.nogo_words == on.dspark_verifies && on.word_runs == on.go_words &&
                off.go_words == 0 && off.word_runs == 0,
            what + "one word per DSpark verify, every go word a follower run (" + std::to_string(on.go_words) + "/" +
                std::to_string(on.dspark_verifies) + ")");
      std::printf("dspark go word %s: verifies %llu go %llu no-go %llu word runs %llu held frames %llu\n", mode.c_str(),
                  static_cast<unsigned long long>(on.dspark_verifies), static_cast<unsigned long long>(on.go_words),
                  static_cast<unsigned long long>(on.nogo_words), static_cast<unsigned long long>(on.word_runs),
                  static_cast<unsigned long long>(on.held_frames));
    }
  // Every unpredictable op right after an armed verify: no-go, then as M14.
  const std::array<std::pair<AfterVerify, const char*>, 7> ops{{{AfterVerify::close, "close"},
                                                                 {AfterVerify::sampling, "sampling change"},
                                                                 {AfterVerify::truncate, "truncate"},
                                                                 {AfterVerify::switch_carry, "switch (carry)"},
                                                                 {AfterVerify::switch_drop, "switch (no carry)"},
                                                                 {AfterVerify::reset, "reset"},
                                                                 {AfterVerify::fork, "fork"}}};
  for (const bool late : {false, true})
  for (const auto& [op, name] : ops) {
    const auto off = ahead_script(true, op);
    const auto on = ahead_script(true, op, false, true, late);
    const std::string what = std::string("dspark go word after ") + name + (late ? " (late word)" : "") + ": ";
    check(off.error.empty() && on.error.empty(), what + off.error + " | " + on.error);
    check(on.tokens == off.tokens && on.history == off.history && on.steps == off.steps && on.rings == off.rings &&
              on.redrafts == off.redrafts && on.redrafts_at_op == off.redrafts_at_op,
          what + "every rank's state equals the M14 run's");
    check(on.order_equal && on.nogo_words >= 1 && on.go_words >= 1,
          what + "the op settled no-go (" + std::to_string(on.nogo_words) + "), earlier cycles went (" +
              std::to_string(on.go_words) + "), one hook order");
  }
  // Under the engine: interleaved requests, run-ahead with cancel + continuation, J1.
  {
    std::vector<std::pair<std::string, InterleavedMode>> modes;
    InterleavedMode base;
    base.ahead = true;
    base.followers = 3;
    modes.emplace_back("interleaved", base);
    auto cancel = base;
    cancel.run_ahead = true;
    cancel.cancel_continue = true;
    modes.emplace_back("run-ahead cancel-continue", cancel);
    auto joint = base;
    joint.joint = true;
    modes.emplace_back("joint", joint);
    // The live fail-stop's shape: three concurrent sessions, J1 joint verifies.
    for (const std::size_t banks : {2U, 3U})
      for (const bool cancel_continue : {false, true})
        for (const bool sampled : {false, true}) {
          auto three = base;
          three.joint = true;
          three.slots = 3;
          three.joint_banks = banks;
          three.cancel_continue = cancel_continue;
          three.sampled = sampled;
          three.run_ahead = cancel_continue;
          modes.emplace_back("3 sessions banks=" + std::to_string(banks) + (cancel_continue ? " cancel-continue" : "") +
                                 (sampled ? " sampled" : ""),
                             three);
        }
    auto three_plain = base;
    three_plain.slots = 3;
    three_plain.cancel_continue = true;
    modes.emplace_back("3 sessions interleaved cancel-continue", three_plain);
    for (std::size_t i = 0, n = modes.size(); i < n; ++i) {
      auto late = modes[i].second;
      late.word_late = true;
      modes.emplace_back(modes[i].first + " late", late);
    }
    // The live 3-concurrent shape again with the serve's HEALTH probe (every
    // 3rd token here, so it lands between a switch's COMMIT and the next
    // frame: carried rows are served without a frame).
    for (std::size_t i = 0, n = modes.size(); i < n; ++i) {
      auto health = modes[i].second;
      health.health_every = 3;
      modes.emplace_back(modes[i].first + " health", health);
    }
    {
      auto traced = base;
      traced.slots = 3;
      traced.joint = true;
      traced.cancel_continue = true;
      traced.sampled = true;
      traced.run_ahead = true;
      traced.word_late = true;
      traced.health_every = 3;
      traced.trace_dir = "/tmp/g1-trace-test";
      std::filesystem::remove_all(traced.trace_dir);
      std::filesystem::create_directories(traced.trace_dir);
      modes.emplace_back("3 sessions traced", traced);
    }
    for (const auto& [name, mode] : modes) {
      auto word_mode = mode;
      word_mode.word = true;
      const auto off = interleaved_session(mode);
      const auto on = interleaved_session(word_mode);
      const std::string what = "dspark go word " + name + ": ";
      check(off.error.empty() && on.error.empty(), what + off.error + " | " + on.error);
      check(on.tokens == off.tokens && on.history == off.history && on.model_history == on.history && on.windows &&
                on.rings == off.rings && on.dspark_verifies == off.dspark_verifies && on.forwards == off.forwards &&
                on.carries == off.carries && on.settles == off.settles && on.redrafts == off.redrafts,
            what + "streams, histories, windows, verifies, forwards, carries and redrafts equal the M14 run");
      check(on.order_equal && on.word_runs == on.go_words, what + "one hook order; every go word ran on the followers");
      std::printf("dspark go word %s: verifies %llu joint %llu go %llu no-go %llu held %llu\n", name.c_str(),
                  static_cast<unsigned long long>(on.dspark_verifies), static_cast<unsigned long long>(on.joint_verifies),
                  static_cast<unsigned long long>(on.go_words), static_cast<unsigned long long>(on.nogo_words),
                  static_cast<unsigned long long>(on.held_frames));
    }
  }
  // The trace named the frames, words, holds and go runs on every rank.
  for (std::size_t rank = 0; rank < 4; ++rank) {
    std::ifstream file("/tmp/g1-trace-test/g1-rank" + std::to_string(rank) + ".log");
    std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    check(!text.empty() && text.find(rank == 0 ? " T send seq=" : " R recv seq=") != std::string::npos &&
              text.find(rank == 0 ? " W word seq=" : " w word seq=") != std::string::npos,
          "the G1 trace of rank " + std::to_string(rank) + " names its frames and words");
    if (rank != 0)
      check(text.find(" H raw ") != std::string::npos && text.find(" A health ") != std::string::npos,
            "the G1 trace of rank " + std::to_string(rank) + " names held frames and HEALTH answered while waiting");
  }
  // Fail closed.
  {
    CopyMode missing{true, true, false};
    missing.followers = 3;
    missing.ahead = true;
    missing.word = true;
    missing.word_missing = true;
    const auto result = copy_session(true, false, false, missing);
    check(!result.error.empty() && result.error.find("hello") != std::string::npos,
          "dspark go word: a follower without the word hooks fails the hello: " + result.error);
    auto corrupt = missing;
    corrupt.word_missing = false;
    corrupt.word_corrupt = true;
    const auto tampered = copy_session(true, false, false, corrupt);
    check(!tampered.error.empty() && tampered.error.find("G1") != std::string::npos,
          "dspark go word: a tampered k fails closed at the frame: " + tampered.error);
    auto stale = missing;
    stale.word_missing = false;
    stale.word_stale = true;
    const auto other = copy_session(true, false, false, stale);
    check(!other.error.empty() && other.error.find("go word differs") != std::string::npos,
          "dspark go word: another cycle's word is refused: " + other.error);
    CopyModel m;
    CopyStates st{m};
    MockDrafter d{m};
    WordChannel channel(2);
    auto no_ahead = copy_hooks(m, true, &st, &d, false, false, false, &channel, 0);
    no_ahead.go_word = true;  // the hooks say go_word without the early steps
    bool rejected = false;
    try { tp2::SessionReplica<CopyStates> r(st, nullptr, std::move(no_ahead)); }
    catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "go_word without draft_ahead is refused at construction");
    auto no_hooks = copy_hooks(m, true, &st, &d, true);
    no_hooks.go_word = true;
    rejected = false;
    try { tp2::SessionReplica<CopyStates> r(st, nullptr, std::move(no_hooks)); }
    catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "go_word without the word hooks is refused at construction");
    rp::Bank bank;
    bank.features = rp::go_word | rp::dspark | rp::speculate;
    rejected = false;
    try { rp::validate_version(bank); } catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "go_word without draft_ahead is refused by the protocol");
    bank.features |= rp::draft_ahead;
    rejected = false;
    try { rp::validate_version(bank); } catch (const std::runtime_error&) { rejected = true; }
    check(!rejected, "go_word with draft_ahead is admitted by the protocol");
  }
  std::cout << "dspark go word\n";
}

// Every unpredictable operation right after a verify: the early step is undone
// (restore + redraft over the kept rows) and every rank's state equals the
// flag-off run's; a switch that carries every accepted row needs no undo.
void dspark_ahead_undo() {
  const std::array<std::pair<AfterVerify, const char*>, 7> ops{{{AfterVerify::close, "close"},
                                                                 {AfterVerify::sampling, "sampling change"},
                                                                 {AfterVerify::truncate, "truncate"},
                                                                 {AfterVerify::switch_carry, "switch (carry)"},
                                                                 {AfterVerify::switch_drop, "switch (no carry)"},
                                                                 {AfterVerify::reset, "reset"},
                                                                 {AfterVerify::fork, "fork"}}};
  for (const auto& [op, name] : ops) {
    const auto off = ahead_script(false, op);
    const auto on = ahead_script(true, op);
    const std::string what = std::string("dspark ahead undo after ") + name + ": ";
    check(off.error.empty() && on.error.empty(), what + off.error + " | " + on.error);
    check(on.tokens == off.tokens && on.history == off.history && on.steps == off.steps,
          what + "streams, histories and step counts equal the flag-off run");
    check(on.rings == off.rings, what + "every rank's drafter windows equal the flag-off run's");
    check(off.redrafts == 0 && (op == AfterVerify::switch_carry || on.redrafts > 0), what + "redrafts only with the flag");
    // The op itself resolves the verify with one served row (a redraft),
    // except a carrying switch, which commits every accepted row.
    check(op == AfterVerify::switch_carry || op == AfterVerify::close || on.redrafts_at_op > 0,
          what + "the op undid the early step");
    // V4b: the op runs the deferred early step first, then undoes it as before.
    const auto deferred = ahead_script(true, op, true);
    check(deferred.error.empty(), what + "deferred: " + deferred.error);
    check(deferred.tokens == on.tokens && deferred.history == on.history && deferred.steps == on.steps &&
              deferred.rings == on.rings && deferred.redrafts == on.redrafts &&
              deferred.redrafts_at_op == on.redrafts_at_op,
          what + "a deferred early step: every rank's state equals the undeferred run's");
  }
  std::cout << "dspark ahead undo\n";
}

// The early steps under the real engine with interleaved requests, the
// cursor service's run-ahead, carries, cancel + continuation and sampling.
void dspark_ahead_interleaved() {
  std::vector<std::pair<std::string, InterleavedMode>> modes;
  InterleavedMode base;
  modes.emplace_back("interleaved", base);
  auto run_ahead = base;
  run_ahead.run_ahead = true;
  modes.emplace_back("run-ahead", run_ahead);
  auto sampled = run_ahead;
  sampled.sampled = true;
  modes.emplace_back("sampled run-ahead", sampled);
  auto drop = base;
  drop.carry = false;
  modes.emplace_back("no carry", drop);
  auto cancel = base;
  cancel.cancel_continue = true;
  modes.emplace_back("cancel-continue", cancel);
  auto cancel_ahead = cancel;
  cancel_ahead.run_ahead = true;
  modes.emplace_back("run-ahead cancel-continue", cancel_ahead);
  for (const auto& [name, mode] : modes) {
    auto on_mode = mode;
    on_mode.ahead = true;
    const auto off = interleaved_session(mode);
    const auto on = interleaved_session(on_mode);
    const std::string what = "dspark ahead " + name + ": ";
    check(off.error.empty() && on.error.empty(), what + off.error + " | " + on.error);
    check(on.tokens == off.tokens && on.history == off.history && on.model_history == on.history && on.windows,
          what + "streams, histories and the drafter window equal the flag-off run");
    check(on.rings == off.rings, what + "the drafter windows equal the flag-off run's");
    check(on.dspark_verifies == off.dspark_verifies && on.dspark_kept == off.dspark_kept && on.k_hist == off.k_hist &&
              on.forwards == off.forwards && on.carries == off.carries && on.settles == off.settles,
          what + "the same verifies, kept rows, k choices, carries and settles");
    check(on.early_drafts == on.dspark_verifies && on.redrafts > 0 && off.early_drafts == 0,
          what + "every DSpark verify drafted early; request ends redrafted");
    // V4b: rank 0 runs each early step after the advance (or at its next
    // replica call); every rank's state and the streams are unchanged.
    auto defer_mode = on_mode;
    defer_mode.defer = true;
    const auto deferred = interleaved_session(defer_mode);
    check(deferred.error.empty(), what + "deferred: " + deferred.error);
    check(deferred.tokens == on.tokens && deferred.history == on.history && deferred.model_history == on.model_history &&
              deferred.windows && deferred.rings == on.rings && deferred.dspark_verifies == on.dspark_verifies &&
              deferred.dspark_kept == on.dspark_kept && deferred.k_hist == on.k_hist && deferred.forwards == on.forwards &&
              deferred.carries == on.carries && deferred.settles == on.settles && deferred.redrafts == on.redrafts &&
              deferred.early_drafts == on.early_drafts,
          what + "deferred early steps change nothing but their time");
    check(deferred.deferred == deferred.dspark_verifies - deferred.joint_verifies && deferred.deferred > 0 &&
              deferred.deferred_seen > 0 && on.deferred == 0,
          what + "every scalar DSpark verify deferred its early step past the advance");
    std::printf("dspark ahead %s: verifies %llu redrafts %llu carries %llu settles %llu\n", name.c_str(),
                static_cast<unsigned long long>(on.dspark_verifies), static_cast<unsigned long long>(on.redrafts),
                static_cast<unsigned long long>(on.carries), static_cast<unsigned long long>(on.settles));
  }
}

// Fail closed: a follower whose drafts differ (VERIFY check), a follower whose
// acceptance bound differs from rank 0's (its early step covered other rows:
// the COMMIT's session_redraft disagrees; the contract is a rank-identical
// bound, the span head's all-gathered usable rows), and a flag set on some
// ranks only (the hello).
void dspark_ahead_fail_closed() {
  CopyMode corrupt{true, true, true};
  corrupt.ahead = true;
  corrupt.followers = 3;
  const auto drafts = copy_session(true, false, false, corrupt);
  check(drafts.error.find("DSpark drafts differ") != std::string::npos,
        "dspark ahead: a follower's differing drafts fail closed: " + drafts.error);
  CopyMode diverge{true, true, false};
  diverge.followers = 3;
  diverge.diverge_follower = true;
  const auto tolerated = copy_session(true, false, true, diverge);
  check(tolerated.error.empty(), "without the flag a larger follower bound is not visible: " + tolerated.error);
  diverge.ahead = true;
  const auto bound = copy_session(true, false, true, diverge);
  check(bound.error.find("session_redraft") != std::string::npos,
        "dspark ahead: a follower's differing acceptance bound fails closed at the COMMIT: " + bound.error);
  std::cout << "dspark ahead bound divergence: " << bound.error << '\n';
  for (const bool leader_ahead : {true, false}) {
    tp2::LoopbackLink link;
    CopyModel lm, fm;
    CopyStates ls{lm}, fs{fm};
    MockDrafter ld{lm}, fd{fm};
    tp2::SessionReplica<CopyStates> leader(ls, &link.end(0), copy_hooks(lm, true, &ls, &ld, leader_ahead));
    tp2::SessionReplica<CopyStates> follower(fs, nullptr, copy_hooks(fm, true, &fs, &fd, !leader_ahead));
    std::string follower_error, leader_error;
    std::thread thread([&] {
      try { follower.follow(link.end(1)); }
      catch (const std::exception& error) { follower_error = error.what(); link.abort(); }
    });
    try {
      leader.negotiate();
      leader.close();
    } catch (const std::exception& error) {
      leader_error = error.what();
      link.abort();
    }
    thread.join();
    check(!leader_error.empty() && !follower_error.empty(),
          "dspark ahead on one rank only fails the hello on both sides");
  }
  // draft_ahead without save/restore is refused at construction.
  {
    CopyModel m; CopyStates st{m}; MockDrafter d{m};
    bool rejected = false;
    try {
      auto hooks = copy_hooks(m, true, &st, &d, true);
      hooks.draft_restore = {};
      tp2::SessionReplica<CopyStates> r(st, nullptr, std::move(hooks));
    } catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "draft_ahead without draft_restore is refused");
  }
  std::cout << "dspark ahead fail closed\n";
}

// session_redraft and the draft_ahead bit on the resident wire.
void dspark_ahead_protocol() {
  ToyModel model;
  ToyStates states{model};
  bank_size(states, 2);
  auto dspark = bank_context(states);
  dspark.features |= rp::speculate | rp::dspark;
  auto ahead = dspark;
  ahead.features |= rp::draft_ahead;
  const auto accepted = [](const rp::Bank& bank, const tp2::Command& command) {
    try { static_cast<void>(rp::encode(bank, command)); return true; }
    catch (const std::runtime_error&) { return false; }
  };
  const tp2::Command verify{tp2::session_verify, tp2::session_draft, 0, {3, 10, 11, 12}};
  const tp2::Command redraft{tp2::session_commit, tp2::session_draft | tp2::session_redraft, 3, {2, 20, 21}};
  check(accepted(rp::transition(ahead, verify).post, redraft), "session_redraft admitted on a drafting COMMIT");
  check(!accepted(rp::transition(dspark, verify).post, redraft), "session_redraft refused without draft_ahead");
  check(!accepted(rp::transition(ahead, verify).post, {tp2::session_commit, tp2::session_redraft, 3, {2, 20, 21}}),
        "session_redraft refused without session_draft");
  check(!accepted(ahead, {tp2::session_run, tp2::session_want_greedy | tp2::session_draft | tp2::session_redraft, 0, {7}}),
        "session_redraft refused on RUN");
  check(!accepted(ahead, {tp2::session_verify, tp2::session_draft | tp2::session_redraft, 0, {3, 10, 11, 12}}),
        "session_redraft refused on VERIFY");
  check(rp::bits(rp::hello(ahead)[3]) == ahead.features, "the hello carries the draft_ahead bit");
  auto no_dspark = ahead;
  no_dspark.features &= ~rp::dspark;
  bool rejected = false;
  try { static_cast<void>(rp::hello(no_dspark)); } catch (const std::runtime_error&) { rejected = true; }
  check(rejected, "draft_ahead requires dspark");
  std::cout << "dspark ahead protocol\n";
}

// ---- J1: joint verifies (MIRAGE_V41_JOINT_VERIFY) --------------------------
// Two requests interleaved through the real SessionEngine; each step that
// needs a forward runs the active slot's rows with the other decoding slot's
// rows in ONE joint verify; the passenger's kept rows are carried. Every
// slot's tokens, history and drafter window equal the plain (no speculation)
// run's exactly, on every rank, and the joint run needs fewer forwards.
void joint_verify_interleaved() {
  for (const bool sampled : {false, true})
    for (const bool run_ahead : {false, true})
      for (const bool truncating : {false, true}) {
        const std::string name = std::string(sampled ? "sampled" : "greedy") + (run_ahead ? " run-ahead" : "") +
                                 (truncating ? " truncating" : "");
        InterleavedMode mode;
        mode.sampled = sampled;
        mode.run_ahead = run_ahead;
        mode.truncating = truncating;
        auto plain_mode = mode;
        plain_mode.speculative = false;
        auto joint_mode = mode;
        joint_mode.joint = true;
        const auto plain = interleaved_session(plain_mode);
        const auto mixed = interleaved_session(mode);
        const auto joint = interleaved_session(joint_mode);
        for (const auto* run : {&plain, &mixed, &joint})
          check(run->error.empty(), "joint verify " + name + ": " + run->error);
        check(joint.tokens == plain.tokens && joint.history == plain.history,
              "joint verify " + name + ": the token streams and histories equal the plain ones");
        check(joint.model_history == joint.history && joint.windows,
              "joint verify " + name + ": the model and the drafter hold exactly the engine's history");
        check(joint.joint_verifies > 0 && joint.passenger_rows > 0,
              "joint verify " + name + ": joint verifies ran and passengers kept rows (" +
                  std::to_string(joint.joint_verifies) + ")");
        check(joint.forwards < mixed.forwards,
              "joint verify " + name + ": fewer forwards than interleaved single verifies (" +
                  std::to_string(joint.forwards) + " vs " + std::to_string(mixed.forwards) + ")");
        check(joint.settles == 0, "joint verify " + name + ": nothing to settle");
        std::printf("joint verify %s: forwards plain %llu interleaved %llu joint %llu, joint verifies %llu, "
                    "passenger rows %llu\n",
                    name.c_str(), static_cast<unsigned long long>(plain.forwards),
                    static_cast<unsigned long long>(mixed.forwards), static_cast<unsigned long long>(joint.forwards),
                    static_cast<unsigned long long>(joint.joint_verifies),
                    static_cast<unsigned long long>(joint.passenger_rows));
      }
  // The TP4 group: three followers, M14's early draft steps on (single verifies
  // still use them; joint verifies draft at their JOINT_COMMIT).
  for (const bool ahead : {false, true}) {
    InterleavedMode mode;
    mode.followers = 3;
    mode.ahead = ahead;
    mode.run_ahead = true;
    auto plain_mode = mode;
    plain_mode.speculative = false;
    auto joint_mode = mode;
    joint_mode.joint = true;
    const auto plain = interleaved_session(plain_mode);
    const auto joint = interleaved_session(joint_mode);
    check(plain.error.empty() && joint.error.empty(), "joint verify world 4: " + plain.error + joint.error);
    check(joint.tokens == plain.tokens && joint.history == plain.history && joint.model_history == joint.history &&
              joint.windows && joint.joint_verifies > 0,
          std::string("joint verify world 4") + (ahead ? " ahead" : "") + ": streams, state and counts equal");
  }
  // Three requests on three banks: joint verifies of two (=2: the third
  // waits for the next step) or of all three (=3: two passengers, k <= 1).
  for (const std::size_t banks : {2U, 3U})
    for (const bool sampled : {false, true})
      for (const bool cancel : {false, true}) {
        InterleavedMode mode;
        mode.slots = 3;
        mode.joint_banks = banks;
        mode.sampled = sampled;
        mode.cancel_continue = cancel;
        mode.run_ahead = true;
        mode.followers = 3;
        auto plain_mode = mode;
        plain_mode.speculative = false;
        auto mixed_mode = mode;
        auto joint_mode = mode;
        joint_mode.joint = true;
        const auto plain = interleaved_session(plain_mode);
        const auto mixed = interleaved_session(mixed_mode);
        const auto joint = interleaved_session(joint_mode);
        const std::string name = "joint verify 3 slots banks=" + std::to_string(banks) + (sampled ? " sampled" : "") +
                                 (cancel ? " cancel-continue" : "");
        check(plain.error.empty() && mixed.error.empty() && joint.error.empty(),
              name + ": " + plain.error + mixed.error + joint.error);
        check(joint.tokens == plain.tokens && joint.history == plain.history && joint.model_history == joint.history &&
                  joint.windows && joint.joint_verifies > 0 && joint.passenger_rows > 0,
              name + ": streams, histories and drafter windows equal the plain run");
        check(joint.forwards < mixed.forwards, name + ": fewer forwards (" + std::to_string(joint.forwards) + " vs " +
                                                   std::to_string(mixed.forwards) + ")");
        std::printf("%s: forwards plain %llu interleaved %llu joint %llu, joint verifies %llu\n", name.c_str(),
                    static_cast<unsigned long long>(plain.forwards), static_cast<unsigned long long>(mixed.forwards),
                    static_cast<unsigned long long>(joint.forwards),
                    static_cast<unsigned long long>(joint.joint_verifies));
      }
  // One request alone: no passenger, no joint verify, the single-slot path.
  {
    InterleavedMode mode;
    mode.joint = true;
    mode.interleave = false;
    auto plain_mode = mode;
    plain_mode.speculative = false;
    plain_mode.joint = false;
    const auto plain = interleaved_session(plain_mode);
    const auto alone = interleaved_session(mode);
    check(plain.error.empty() && alone.error.empty(), "joint verify alone: " + plain.error + alone.error);
    check(alone.tokens == plain.tokens && alone.history == plain.history && alone.joint_verifies == 0 &&
              alone.dspark_verifies > 0,
          "joint verify alone: sequential requests never ride along");
  }
  // A cancelled request with carried passenger rows; continuations keep the
  // whole history (the carried rows settle exactly), with and without run-ahead.
  for (const bool run_ahead : {false, true}) {
    InterleavedMode mode;
    mode.cancel_continue = true;
    mode.run_ahead = run_ahead;
    mode.joint = true;
    auto plain_mode = mode;
    plain_mode.speculative = false;
    plain_mode.joint = false;
    const auto plain = interleaved_session(plain_mode);
    const auto joint = interleaved_session(mode);
    check(plain.error.empty() && joint.error.empty(), "joint verify cancel-continue: " + plain.error + joint.error);
    check(joint.tokens == plain.tokens && joint.history == plain.history && joint.model_history == joint.history &&
              joint.windows && joint.joint_verifies > 0,
          std::string("joint verify cancel-continue") + (run_ahead ? " run-ahead" : "") +
              ": streams and state equal the plain run");
    std::printf("joint verify cancel-continue%s: joint verifies %llu settles %llu\n", run_ahead ? " run-ahead" : "",
                static_cast<unsigned long long>(joint.joint_verifies), static_cast<unsigned long long>(joint.settles));
  }
  std::cout << "joint verify interleaved\n";
}

// The joint_verify feature bit: advertised iff the joint hooks exist (with the
// drafter); a rank without them makes the hello differ; enable_joint_verify
// needs DSpark on and the bit; the hooks come in pairs.
void joint_verify_negotiation() {
  for (const bool follower_joint : {true, false}) {
    tp2::LoopbackLink link;
    CopyModel lm, fm;
    CopyStates ls{lm}, fs{fm};
    MockDrafter ld{lm}, fd{fm};
    tp2::SessionReplica<CopyStates> leader(ls, &link.end(0), copy_hooks(lm, true, &ls, &ld, false, false, true));
    tp2::SessionReplica<CopyStates> follower(fs, nullptr, copy_hooks(fm, true, &fs, &fd, false, false, follower_joint));
    std::string follower_error;
    std::thread thread([&] {
      try { follower.follow(link.end(1)); }
      catch (const std::exception& error) { follower_error = error.what(); link.abort(); }
    });
    std::string leader_error;
    try {
      leader.negotiate();
      check(leader.joint_verify_available(), "joint verify advertised by both ranks");
      bool early = false;
      try { leader.enable_joint_verify(2); } catch (const std::runtime_error&) { early = true; }
      check(early, "enable_joint_verify before enable_dspark is refused");
      leader.enable_dspark({});
      bool wide = false;
      try { leader.enable_joint_verify(3); } catch (const std::runtime_error&) { wide = true; }
      check(wide, "more joint banks than slots is refused");
      leader.enable_joint_verify(2);
      check(leader.joint_verify_banks() == 2, "joint verify enabled");
      leader.close();
    } catch (const std::exception& error) {
      leader_error = error.what();
      link.abort();
    }
    thread.join();
    if (follower_joint)
      check(leader_error.empty() && follower_error.empty(), "joint verify negotiation: " + leader_error + follower_error);
    else
      check(!leader_error.empty() && !follower_error.empty(), "a rank without the joint hooks fails the hello");
  }
  {
    CopyModel m; CopyStates st{m}; MockDrafter d{m};
    bool rejected = false;
    try { auto hooks = copy_hooks(m, true, &st, &d, false, false, true); hooks.joint_commit = {}; tp2::SessionReplica<CopyStates> r(st, nullptr, std::move(hooks)); }
    catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "a joint verify hook without its commit is refused");
    rejected = false;
    try {
      auto hooks = copy_hooks(m, true, &st, &d, false, false, true);
      hooks.draft = {}; hooks.draft_truncate = {}; hooks.draft_fork = {}; hooks.draft_clear = {};
      hooks.draft_save = {}; hooks.draft_restore = {};
      tp2::SessionReplica<CopyStates> r(st, nullptr, std::move(hooks));
    } catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "joint verify hooks without the drafter hooks are refused");
  }
  std::cout << "joint verify negotiation\n";
}

// The JOINT_VERIFY / JOINT_COMMIT transitions: per-bank provisional rows, the
// commit's kept rows and order, and every other opcode refused in between.
void joint_verify_protocol() {
  ToyModel model;
  ToyStates states{model};
  bank_size(states, 3);
  auto bank = bank_context(states);
  bank.features |= rp::speculate | rp::dspark;
  const auto accepted = [](const rp::Bank& b, const tp2::Command& command) {
    try { static_cast<void>(rp::encode(b, command)); return true; }
    catch (const std::runtime_error&) { return false; }
  };
  // [n, per bank: slot, rows, check, last, sample, 3 words, inputs]
  const tp2::Command verify{tp2::session_joint_verify, tp2::session_draft, 0,
                            {2, 0, 3, 0, -1, 0, 0, 0, 0, 10, 11, 12, 1, 2, 0, -1, 0, 0, 0, 0, 20, 21}};
  check(!accepted(bank, verify), "JOINT_VERIFY refused without the joint_verify feature");
  auto joint = bank;
  joint.features |= rp::joint_verify;
  check(rp::bits(rp::hello(joint)[3]) == joint.features, "the hello carries the joint_verify bit");
  auto no_dspark = joint;
  no_dspark.features &= ~rp::dspark;
  bool rejected = false;
  try { static_cast<void>(rp::hello(no_dspark)); } catch (const std::runtime_error&) { rejected = true; }
  check(rejected, "the joint_verify feature requires dspark");
  check(accepted(joint, verify), "JOINT_VERIFY admitted on a joint_verify bank");
  check(!accepted(joint, {tp2::session_joint_verify, 0, 0, verify.values}), "JOINT_VERIFY needs session_draft");
  auto bad = verify.values;
  bad[10] = -1;
  check(!accepted(joint, {tp2::session_joint_verify, tp2::session_draft, 0, bad}), "negative inputs refused");
  bad = verify.values;
  bad[12] = 0;  // the second bank's slot equals the first's
  check(!accepted(joint, {tp2::session_joint_verify, tp2::session_draft, 0, bad}), "duplicate banks refused");
  bad = verify.values;
  bad[3] = 1;  // a check without a drawn token
  check(!accepted(joint, {tp2::session_joint_verify, tp2::session_draft, 0, bad}), "a check of no drawn token refused");
  // D2: up to resident_protocol::max_verify_rows (16) rows in all (the serve
  // caps each bank at max_verify_rows / banks first); one row more is refused.
  const auto two_banks = [](std::size_t rows0, std::size_t rows1) {
    std::vector<std::int64_t> v{2, 0, static_cast<std::int64_t>(rows0), 0, -1, 0, 0, 0, 0};
    for (std::size_t i = 0; i < rows0; ++i) v.push_back(static_cast<std::int64_t>(1 + i));
    v.insert(v.end(), {1, static_cast<std::int64_t>(rows1), 0, -1, 0, 0, 0, 0});
    for (std::size_t i = 0; i < rows1; ++i) v.push_back(static_cast<std::int64_t>(1 + i));
    return v;
  };
  check(accepted(joint, {tp2::session_joint_verify, tp2::session_draft, 0, two_banks(7, 2)}),
        "nine rows in all admitted (D2)");
  check(accepted(joint, {tp2::session_joint_verify, tp2::session_draft, 0, two_banks(14, 2)}),
        "sixteen rows in all admitted (D2)");
  check(!accepted(joint, {tp2::session_joint_verify, tp2::session_draft, 0, two_banks(15, 2)}),
        "more than sixteen rows in all refused");
  {
    const auto post14 = rp::transition(joint, {tp2::session_joint_verify, tp2::session_draft, 0, two_banks(14, 2)}).post;
    std::vector<std::int64_t> commit14{2, 0, 14};
    for (std::size_t i = 0; i < 14; ++i) commit14.push_back(static_cast<std::int64_t>(30 + i));
    commit14.insert(commit14.end(), {1, 2, 40, 41});
    check(post14.states[0].snapshot.position == 14 && post14.states[1].snapshot.position == 2 &&
              accepted(post14, {tp2::session_joint_commit, tp2::session_draft, 14, commit14}),
          "JOINT_COMMIT keeping 14 + 2 rows admitted (D2)");
  }
  const auto post = rp::transition(joint, verify).post;
  check(post.states[0].snapshot.position == 3 && post.states[1].snapshot.position == 2 && post.joint_banks == 2,
        "JOINT_VERIFY advances every bank provisionally");
  check(!accepted(post, {tp2::session_select, 0, 3, {1}}) && !accepted(post, verify),
        "only the JOINT_COMMIT may follow a JOINT_VERIFY");
  const tp2::Command commit{tp2::session_joint_commit, tp2::session_draft, 3, {2, 0, 2, 30, 31, 1, 1, 40}};
  check(accepted(post, commit), "JOINT_COMMIT admitted after its JOINT_VERIFY");
  const auto done = rp::transition(post, commit).post;
  check(done.states[0].snapshot.position == 2 && done.states[1].snapshot.position == 1 && done.joint_banks == 0,
        "JOINT_COMMIT keeps each bank's rows");
  check(!accepted(post, {tp2::session_joint_commit, tp2::session_draft, 3, {2, 1, 1, 40, 0, 2, 30, 31}}),
        "JOINT_COMMIT in another bank order refused");
  check(!accepted(post, {tp2::session_joint_commit, tp2::session_draft, 3, {2, 0, 4, 1, 2, 3, 4, 1, 1, 40}}),
        "JOINT_COMMIT keeping more rows than verified refused");
  check(!accepted(joint, commit), "JOINT_COMMIT without a JOINT_VERIFY refused");
  check(accepted(post, {tp2::session_health, 0, 3, {}}), "health probes are allowed while provisional");
  std::cout << "joint verify protocol\n";
}

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "checkpoint-budget") { checkpoint_budget_prefill(); return failures ? 1 : 0; }
  if (argc > 1 && std::string(argv[1]) == "resident-gate") { resident_gate_all_supported_counts(); return 0; }
  if (argc > 1 && std::string(argv[1]) == "stdio") { stdio_pending_refusal(); return 0; }
  if (argc > 1) { worker_memory_cancellation(); return 0; }
  resident_speculate_feature_wire();
  resident_speculate_verify_commit_transition();
  resident_speculate_negotiate();
  resident_hello_rejections();
  resident_command_rejections();
  resident_output_and_post_checks();
  resident_model_checks();
  cursor_stdio_opt_in();
  resident_stdio_fatal_post();
  resident_bank_roundtrip();
  checkpoint_budget_prefill();
  eight_bank_codec_envelopes();
  resident_gate_all_supported_counts();
  bounded_reassembly();
  bounded_reassembly_allocation();
  resident_multiframe_prefill();
  memory_abort();
  fail_stop();
  peer_close_probe();
  long_commands();
  run_scenario(false);
  run_scenario(true);
  memory_guard();
  missing_worker_guard();
  malformed_health_request();
  single_rank_memory();
  pending_verify_memory();
  pending_verify_cancellation();
  stdio_pending_refusal();
  worker_memory_admission();
  memory_admission_retry();
  worker_memory_cancellation();
  speculation_scenarios();
  dspark_protocol_flags();
  dspark_schedule_rule();
  dspark_negotiation();
  dspark_follower_mismatch();
  dspark_scenarios();
  dspark_schedule_unobserved_k();
  dspark_interleaved();
  dspark_ahead_protocol();
  dspark_ahead_fail_closed();
  dspark_follower_ahead();
  dspark_step_glue();
  dspark_wide_spans();
  dspark_wide_interleaved();
  dspark_go_word();
  dspark_ahead_undo();
  dspark_ahead_interleaved();
  dspark_coupled();
  joint_verify_protocol();
  joint_verify_negotiation();
  joint_verify_interleaved();
  if (failures != 0) return 1;
  std::printf("tp2 session replica test passed\n");
  return 0;
}
