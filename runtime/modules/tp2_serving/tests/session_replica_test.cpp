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

#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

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

  [[nodiscard]] std::size_t slot_count() const { return 2; }
  [[nodiscard]] std::uint64_t capacity(std::size_t slot) const { return capacities.at(slot); }
  [[nodiscard]] std::size_t active() const { return active_slot; }
  [[nodiscard]] bool exact_rollback() const { return true; }
  [[nodiscard]] bool lost(std::size_t) const { return false; }
  [[nodiscard]] std::size_t checkpoint_bytes() const { return 1; }
  [[nodiscard]] std::size_t checkpoint_limit(std::size_t) const { return 8; }
  [[nodiscard]] std::uint64_t interval() const { return 5; }
  [[nodiscard]] std::size_t aux_bytes() const { return 1; }
  [[nodiscard]] std::size_t scratch_bytes() const { return 1; }

  void select(std::size_t slot) {
    if (slot == active_slot) return;
    parked.at(active_slot) = model.tokens;
    model.tokens = parked.at(slot);
    active_slot = slot;
  }
  void reset(std::size_t slot, bool full) {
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
// afterwards, the watchdog always 5 GiB (the default limits: 8 / 6 / 4 GiB). Request r1 is admitted and then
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
  tp2::MemoryGuard guard(
      {8 * gib, 6 * gib, 0}, "test", std::cerr,
      [&]() -> std::uint64_t {
        if (std::this_thread::get_id() != serving) return 5 * gib;
        return admissions.fetch_add(1) == 0 ? 10 * gib : 7 * gib;
      },
      std::chrono::milliseconds(1));
  tp2::LoopbackLink link;
  ToyModel leader_model, follower_model;
  ToyStates leader_states{leader_model}, follower_states{follower_model};
  Replica leader(leader_states, &link.end(0), hooks(leader_model, leader_states, true));
  Replica follower(follower_states, nullptr, hooks(follower_model, follower_states, true));
  std::string follower_error;
  std::thread thread([&] {
    try {
      follower.follow(link.end(1));
    } catch (const std::exception& error) {
      follower_error = error.what();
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
    tp2::serve_leader(leader, "toy", 100000, {}, input, output, log, &guard);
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
  std::uint64_t forwards{}, verify_calls{};
  std::size_t pending{};  // provisional rows of the last verify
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
  [[nodiscard]] std::size_t slot_count() const { return 2; }
  [[nodiscard]] std::uint64_t capacity(std::size_t) const { return 4000; }
  [[nodiscard]] std::size_t active() const { return active_slot; }
  [[nodiscard]] bool exact_rollback() const { return true; }
  [[nodiscard]] bool lost(std::size_t) const { return false; }
  [[nodiscard]] std::size_t checkpoint_bytes() const { return 1; }
  [[nodiscard]] std::size_t checkpoint_limit(std::size_t) const { return 64; }
  [[nodiscard]] std::uint64_t interval() const { return 13; }
  [[nodiscard]] std::size_t aux_bytes() const { return 1; }
  [[nodiscard]] std::size_t scratch_bytes() const { return 1; }
  void select(std::size_t slot) {
    if (slot == active_slot) return;
    parked.at(active_slot) = model.tokens;
    model.tokens = parked.at(slot);
    active_slot = slot;
  }
  void reset(std::size_t slot, bool) {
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
    return position % 13 == 0 ? std::optional<Kind>(Kind::periodic) : std::nullopt;
  }
  [[nodiscard]] std::uint64_t next_boundary(std::uint64_t from, std::uint64_t to) const {
    const auto periodic = (from / 13 + 1) * 13;
    return periodic > from && periodic < to ? periodic : to;
  }
  void checkpoint(Kind) { saved.at(active_slot)[model.position()] = model.tokens; }
  void hint(std::size_t, std::uint64_t, Kind) {}
  void fork(std::size_t target, std::size_t source, std::uint64_t position) {
    const auto state = position == 0 ? std::vector<std::int64_t>{} : saved.at(source).at(position);
    if (active_slot != target) parked.at(active_slot) = model.tokens;
    active_slot = target;
    model.tokens = state;
    saved.at(target).clear();
    if (position != 0) saved.at(target)[position] = state;
  }
};

tp2::ReplicaHooks copy_hooks(CopyModel& model, bool speculative) {
  tp2::ReplicaHooks value;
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
  value.draw = [&model](const tp2::SamplingWords& words, std::uint64_t) { return model.draw(words); };
  value.encode = [](const service::SamplingParams& params) -> std::optional<tp2::SamplingWords> {
    if (params.greedy()) return std::nullopt;
    return tp2::SamplingWords{static_cast<std::int64_t>(params.temperature * 1000), 0,
                              static_cast<std::int64_t>(params.seed)};
  };
  if (speculative) {
    value.max_verify_rows = 4;
    value.verify = [&model](std::span<const std::int64_t> inputs, const std::optional<tp2::SamplingWords>& words) {
      std::vector<std::int64_t> drawn;
      model.pending = inputs.size();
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
  return value;
}

struct Stream {
  std::vector<std::int64_t> tokens;
  std::vector<std::int64_t> history;
  std::uint64_t steps{}, follower_steps{}, forwards{};
  std::uint64_t verifies{}, rows{}, usable{}, kept{}, draft_hits{};
  std::string error;
};

// One sequence of requests through the slot models (the engine's call pattern:
// set_sampling, run(prompt), run(feed) per token, truncate, fork) on a leader
// with a following rank.
Stream copy_session(bool speculative, bool sampled, bool truncating) {
  Stream result;
  tp2::LoopbackLink link;
  CopyModel leader_model, follower_model;
  leader_model.truncating = follower_model.truncating = truncating;
  CopyStates leader_states{leader_model}, follower_states{follower_model};
  tp2::SessionReplica<CopyStates> leader(leader_states, &link.end(0), copy_hooks(leader_model, speculative));
  tp2::SessionReplica<CopyStates> follower(follower_states, nullptr, copy_hooks(follower_model, speculative));
  std::thread thread([&] {
    try {
      result.follower_steps = follower.follow(link.end(1));
    } catch (const std::exception& error) {
      result.error = std::string("follower: ") + error.what();
    }
  });
  try {
    tp2::SpeculationConfig config;
    config.enabled = speculative;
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
    generate(main_slot, sequence(30, 5), 60);
    generate(main_slot, sequence(3, 9), 17);              // a continuation
    static_cast<void>(main_slot.truncate(40));            // rollback, then replay to 41
    const auto replay = sequence(1, 4);
    generate(main_slot, replay, 25);
    static_cast<void>(side_slot.fork_from(main_slot, 39));  // a fork, then the side slot generates
    generate(side_slot, sequence(4, 2), 33);
    generate(main_slot, sequence(2, 8), 9);                // back to the main slot
    check(main_slot.truncate(0) == 0, "slot truncate(0) empties checkpoint and lookup history");
    generate(main_slot, sequence(30, 6), 40);
    check(side_slot.fork_from(main_slot, 0) == 0, "slot fork at zero empties prior lookup history");
    generate(side_slot, sequence(30, 7), 40);
    leader.close();
  } catch (const std::exception& error) {
    result.error = std::string("leader: ") + error.what();
    link.abort();
  }
  thread.join();
  result.history = leader_model.tokens;
  result.steps = leader.steps();
  result.forwards = leader_model.forwards;
  result.verifies = leader.verifies();
  result.rows = leader.verify_rows();
  result.usable = leader.usable_rows();
  result.kept = leader.kept_rows();
  result.draft_hits = leader.draft_hits();
  if (result.error.empty() && (leader_model.tokens != follower_model.tokens || result.steps != result.follower_steps))
    result.error = "the ranks' histories or step counts differ";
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

int main() {
  fail_stop();
  peer_close_probe();
  long_commands();
  run_scenario(false);
  run_scenario(true);
  memory_guard();
  speculation_scenarios();
  if (failures != 0) return 1;
  std::printf("tp2 session replica test passed\n");
  return 0;
}
