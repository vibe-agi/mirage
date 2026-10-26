// No CUDA/model files: exercise the production env/wiring and both replicas.
#include "../speculation_policy.hpp"

#include <array>
#include <cstdio>
#include <exception>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>

namespace tp2 = mirage::tp2_serving;
namespace serve = mirage::experiments::deepseek_v41::serve;

namespace {
int failures{};
void expect(bool ok, const char* what) {
  if (!ok) { ++failures; std::fprintf(stderr, "FAIL %s\n", what); }
}

void resident_hello_cases() {
  namespace rp = tp2::resident_protocol;
  constexpr auto high = std::numeric_limits<std::int64_t>::min();
  rp::Bank legacy;
  legacy.max_run_tokens = 1;
  legacy.states = {{{UINT64_MAX, 0, 1ULL << 63}, -1}};
  expect(rp::hello(legacy) == std::vector<std::int64_t>{1, 1, 1, 0, 1, -1, 0, high},
         "v1 one-slot hello preserves the legacy header and high-bit generation/capacity");

  auto joint = legacy;
  joint.version = 2; joint.features = 31; joint.max_joint_rows = 8; joint.max_run_tokens = 32768;
  joint.states = {{{1ULL << 63, 0, UINT64_MAX}, 42}};
  // Sequence, retained draws and provisional rows are rank-local, not hello fields.
  joint.sequence = 0; joint.provisional_rows = 3;
  expect(rp::hello(joint) == std::vector<std::int64_t>{2, 1, 32768, 31, 8, 1, high, 0, -1},
         "v2 one-slot hello preserves high-bit generation/capacity and omits local metadata");

  legacy.features = 23; legacy.max_run_tokens = 32768; legacy.states.clear();
  joint.max_joint_rows = 2; joint.max_run_tokens = 1; joint.states.clear();
  for (std::size_t i = 0; i < 8; ++i) {
    legacy.states.push_back({{i + 1, 0, 100 * (i + 1)}, -1});
    joint.states.push_back({{(1ULL << 63) + i, 0, UINT64_MAX - i}, -1});
  }
  expect(rp::hello(legacy) == std::vector<std::int64_t>{
      1, 8, 32768, 23,
      1, 1, 0, 100, 2, 2, 0, 200, 3, 3, 0, 300, 4, 4, 0, 400,
      5, 5, 0, 500, 6, 6, 0, 600, 7, 7, 0, 700, 8, 8, 0, 800},
      "v1 eight-slot hello has all four state words in one-based slot order");
  expect(rp::hello(joint) == std::vector<std::int64_t>{
      2, 8, 1, 31, 2,
      1, high, 0, -1, 2, high + 1, 0, -2, 3, high + 2, 0, -3, 4, high + 3, 0, -4,
      5, high + 4, 0, -5, 6, high + 5, 0, -6, 7, high + 6, 0, -7, 8, high + 7, 0, -8},
      "v2 eight-slot hello has the exact extended header and bit-preserving state words");

  const auto invalid = [](const rp::Bank& valid, auto change, const char* what) {
    auto bank = valid;
    change(bank);
    bool rejected = false;
    try { static_cast<void>(rp::hello(bank)); }
    catch (const std::runtime_error& error) {
      rejected = std::string_view(error.what()) == "TP2 resident protocol differs";
    }
    expect(rejected, what);
  };
  invalid(legacy, [](auto& b) { b.states.clear(); }, "hello rejects zero slots");
  invalid(legacy, [](auto& b) { b.states.push_back(b.states.back()); }, "hello rejects nine slots");
  invalid(legacy, [](auto& b) { b.active = 1; }, "hello rejects a nonzero active slot");
  for (const auto tokens : {std::size_t{0}, std::size_t{32769}, std::numeric_limits<std::size_t>::max()})
    invalid(legacy, [tokens](auto& b) { b.max_run_tokens = tokens; }, "hello rejects invalid run bounds");
  for (const auto version : {0, 3})
    invalid(legacy, [version](auto& b) { b.version = version; }, "hello rejects unsupported versions");
  invalid(legacy, [](auto& b) { b.max_joint_rows = 2; }, "v1 hello rejects joint row bounds");
  invalid(legacy, [](auto& b) { b.features |= 8; }, "v1 hello rejects the joint feature");
  for (const auto feature : {64ULL, 1ULL << 63}) {
    invalid(legacy, [feature](auto& b) { b.features |= feature; }, "v1 hello rejects unknown feature bits");
    invalid(joint, [feature](auto& b) { b.features |= feature; }, "v2 hello rejects unknown feature bits");
  }
  // dspark (32, M9b) is known on both versions and requires speculate (16).
  invalid(legacy, [](auto& b) { b.features = 23 | rp::dspark; b.features &= ~rp::speculate; },
          "v1 hello rejects dspark without speculate");
  invalid(joint, [](auto& b) { b.features = (31 | rp::dspark) & ~rp::speculate; },
          "v2 hello rejects dspark without speculate");
  {
    auto dspark = legacy; dspark.features = 23 | rp::dspark;
    expect(rp::bits(rp::hello(dspark)[3]) == (23 | rp::dspark), "v1 hello carries the dspark feature bit");
    auto joint_dspark = joint; joint_dspark.features = 31 | rp::dspark;
    expect(rp::bits(rp::hello(joint_dspark)[3]) == (31 | rp::dspark), "v2 hello carries the dspark feature bit");
  }
  invalid(joint, [](auto& b) { b.features &= ~8ULL; }, "v2 hello requires the joint feature");
  for (const auto rows : {std::size_t{0}, std::size_t{1}, std::size_t{9}})
    invalid(joint, [rows](auto& b) { b.max_joint_rows = rows; }, "v2 hello rejects invalid joint row bounds");
  for (const auto* valid : {&legacy, &joint}) {
    invalid(*valid, [](auto& b) { b.states.back().snapshot.generation = 0; }, "hello rejects a zero generation in the last slot");
    invalid(*valid, [](auto& b) { b.states.back().snapshot.position = 1; }, "hello rejects a nonzero position in the last slot");
    invalid(*valid, [](auto& b) { b.states.back().snapshot.max_positions = 0; }, "hello rejects a zero capacity in the last slot");
  }
}

struct Environment {
  static constexpr std::array names{"MIRAGE_V41_SPECULATE", "MIRAGE_V41_SPEC_ADAPT", "MIRAGE_V41_SPEC_K",
                                    "MIRAGE_V41_SPEC_NMIN", "MIRAGE_V41_SPEC_FAULT", "MIRAGE_V41_SPEC_FAULT_MAX",
                                    "MIRAGE_V41_DSPARK", "MIRAGE_V41_DRAFTER", "MIRAGE_V41_DSPARK_K",
                                    "MIRAGE_V41_DSPARK_CONCURRENT_K", "MIRAGE_V41_SPEC_CARRY",
                                    "MIRAGE_V41_FOLLOWER_AHEAD", "MIRAGE_V41_DSPARK_COUPLED", "MIRAGE_V41_DRAFT_DEFER"};
  std::array<std::optional<std::string>, names.size()> saved;
  Environment() {
    for (std::size_t i = 0; i < names.size(); ++i) {
      if (const char* value = std::getenv(names[i])) saved[i] = value;
      unsetenv(names[i]);
    }
  }
  ~Environment() {
    for (std::size_t i = 0; i < names.size(); ++i) {
      if (saved[i]) setenv(names[i], saved[i]->c_str(), 1);
      else unsetenv(names[i]);
    }
  }
};

void drafter_environment_cases() {
  Environment environment;
  auto config = serve::speculation_from_environment();
  expect(config.drafter == tp2::DrafterKind::lookup && config.dspark.k_max == tp2::DsparkSchedule::max_k,
         "without the DSpark drafter the lookup drafter is the default");
  expect(config.dspark.concurrent_k == tp2::DsparkSchedule::max_k && config.carry,
         "M9c defaults: no concurrent cap, carry on");
  setenv("MIRAGE_V41_DSPARK_CONCURRENT_K", "0", 1);
  setenv("MIRAGE_V41_SPEC_CARRY", "0", 1);
  config = serve::speculation_from_environment();
  expect(config.dspark.concurrent_k == 0 && !config.carry, "DSPARK_CONCURRENT_K=0 and SPEC_CARRY=0");
  for (const char* bad : {"16", "x", "-1"}) {  // 16 > DsparkSchedule::max_k
    setenv("MIRAGE_V41_DSPARK_CONCURRENT_K", bad, 1);
    bool refused = false;
    try { static_cast<void>(serve::speculation_from_environment()); } catch (const std::runtime_error&) { refused = true; }
    expect(refused, "a malformed DSPARK_CONCURRENT_K fails closed");
  }
  unsetenv("MIRAGE_V41_DSPARK_CONCURRENT_K");
  setenv("MIRAGE_V41_SPEC_CARRY", "2", 1);
  bool carry_refused = false;
  try { static_cast<void>(serve::speculation_from_environment()); } catch (const std::runtime_error&) { carry_refused = true; }
  expect(carry_refused, "a malformed SPEC_CARRY fails closed");
  unsetenv("MIRAGE_V41_SPEC_CARRY");
  setenv("MIRAGE_V41_DSPARK", "1", 1);
  config = serve::speculation_from_environment();
  expect(config.drafter == tp2::DrafterKind::dspark && !config.enabled,
         "MIRAGE_V41_DSPARK=1 selects the DSpark drafter but speculation stays off by default");
  setenv("MIRAGE_V41_SPECULATE", "1", 1);
  setenv("MIRAGE_V41_DSPARK_K", "3", 1);
  config = serve::speculation_from_environment();
  expect(config.enabled && config.drafter == tp2::DrafterKind::dspark && config.dspark.k_max == 3,
         "SPECULATE=1 + DSPARK=1 speculate with DSpark drafts under DSPARK_K");
  setenv("MIRAGE_V41_DRAFTER", "lookup", 1);
  config = serve::speculation_from_environment();
  expect(config.enabled && config.drafter == tp2::DrafterKind::lookup, "DRAFTER=lookup keeps the A/B drafter");
  setenv("MIRAGE_V41_DRAFTER", "dspark", 1);
  setenv("MIRAGE_V41_DSPARK", "0", 1);
  bool rejected = false;
  try { static_cast<void>(serve::speculation_from_environment()); } catch (const std::runtime_error&) { rejected = true; }
  expect(rejected, "DRAFTER=dspark without the drafter fails closed");
  unsetenv("MIRAGE_V41_SPECULATE");
  config = serve::speculation_from_environment();
  expect(!config.enabled && config.drafter == tp2::DrafterKind::dspark,
         "DRAFTER=dspark without speculation only records the choice");
  for (const char* bad : {"prompt", "0", "6"}) {
    setenv("MIRAGE_V41_DRAFTER", bad, 1);
    setenv("MIRAGE_V41_DSPARK_K", bad, 1);
    rejected = false;
    try { static_cast<void>(serve::speculation_from_environment()); } catch (const std::runtime_error&) { rejected = true; }
    expect(rejected, "malformed drafter settings fail closed");
  }
}

void environment_cases() {
  Environment environment;
  auto config = serve::speculation_from_environment();
  expect(!config.enabled && !config.adapt.enabled && !config.controller, "defaults keep speculation/adaptation off");
  setenv("MIRAGE_V41_SPECULATE", "1", 1);
  config = serve::speculation_from_environment();
  expect(config.enabled && !config.adapt.enabled && !config.controller, "adapt defaults off even when speculation is enabled");
  unsetenv("MIRAGE_V41_SPECULATE");
  setenv("MIRAGE_V41_SPEC_ADAPT", "1", 1);
  config = serve::speculation_from_environment();
  expect(!config.enabled && !config.controller, "adapt alone does not enable speculation");
  setenv("MIRAGE_V41_SPECULATE", "1", 1);
  setenv("MIRAGE_V41_SPEC_K", "5", 1);
  config = serve::speculation_from_environment();
  expect(config.controller && config.controller->k() == 2 && config.controller->config().k_max == 5,
         "adaptive start is conservative and SPEC_K is its ceiling");
  auto fault = serve::spec_fault_from_environment();
  expect(!fault.locked && !fault.all, "unset fault permits automatic selection");
  setenv("MIRAGE_V41_SPEC_FAULT_MAX", "17", 1);
  fault = serve::spec_fault_from_environment();
  expect(!fault.locked && !fault.all && fault.cap == 17, "automatic fault mode accepts a miss cap");
  setenv("MIRAGE_V41_SPEC_FAULT_MAX", "0", 1);
  fault = serve::spec_fault_from_environment();
  expect(!fault.locked && fault.cap == 0, "zero cap also works with automatic adaptation");
  for (const auto& bad : {std::string("-1"), std::string("1x"),
                          std::to_string(std::numeric_limits<std::size_t>::max()), std::string(30, '9')}) {
    setenv("MIRAGE_V41_SPEC_FAULT_MAX", bad.c_str(), 1);
    bool bad_cap = false;
    try { static_cast<void>(serve::spec_fault_from_environment()); }
    catch (const std::runtime_error&) { bad_cap = true; }
    expect(bad_cap, "invalid or unlimited-sentinel caps fail closed under automatic adaptation");
  }
  setenv("MIRAGE_V41_SPEC_FAULT_MAX", "17", 1);
  setenv("MIRAGE_V41_SPEC_FAULT", "all", 1);
  fault = serve::spec_fault_from_environment();
  expect(fault.locked && fault.all && fault.cap == 17, "explicit all is locked with its cap");
  setenv("MIRAGE_V41_SPEC_FAULT_MAX", "0", 1);
  expect(serve::spec_fault_from_environment().cap == 0, "zero miss cap remains zero");
  setenv("MIRAGE_V41_SPEC_FAULT", "row0", 1);
  bool rejected = false;
  try { static_cast<void>(serve::spec_fault_from_environment()); } catch (const std::runtime_error&) { rejected = true; }
  expect(rejected, "explicit row0 with a miss cap is rejected");
  unsetenv("MIRAGE_V41_SPEC_FAULT_MAX");
  fault = serve::spec_fault_from_environment();
  expect(fault.locked && !fault.all, "explicit row0 is locked");
  unsetenv("MIRAGE_V41_SPEC_FAULT");
  setenv("MIRAGE_V41_SPEC_ADAPT", "0", 1);
  config = serve::speculation_from_environment();
  expect(config.enabled && !config.adapt.enabled && !config.controller, "fixed speculation has no controller");
  setenv("MIRAGE_V41_SPEC_FAULT_MAX", "17", 1);
  rejected = false;
  try { static_cast<void>(serve::spec_fault_from_environment()); } catch (const std::runtime_error&) { rejected = true; }
  expect(rejected, "a cap without all or adaptation is rejected");
  for (const char* bad : {"-1", "2", "1x"}) {
    setenv("MIRAGE_V41_SPEC_ADAPT", bad, 1);
    rejected = false;
    try { static_cast<void>(serve::speculation_from_environment()); } catch (const std::runtime_error&) { rejected = true; }
    expect(rejected, "malformed adapt switch fails closed");
  }
}

// A real state history with a period-seven model. row0 deliberately has just
// one usable row, so first-draft hits are the only way to discover all.
struct States {
  enum class Kind { periodic, turn, shared_prefix };
  std::array<std::vector<std::int64_t>, 2> history;
  std::array<std::uint64_t, 2> generations{1, 1};
  std::size_t slot{};
  std::uint64_t max_positions{4096}, checkpoint_interval{13};
  std::size_t active() const { return slot; }
  std::size_t slot_count() const { return 2; }
  std::uint64_t capacity(std::size_t) const { return max_positions; }
  std::uint64_t position() const { return history[slot].size(); }
  bool lost(std::size_t) const { return false; }
  bool exact_rollback() const { return true; }
  std::size_t checkpoint_limit(std::size_t) const { return 8; }
  void select(std::size_t next) { slot = next; }
  void reset(std::size_t next, bool) { select(next); history[slot].clear(); ++generations[slot]; }
  std::uint64_t best(std::size_t, std::uint64_t at) const { return at; }
  void restore(std::uint64_t at) { history[slot].resize(at); }
  std::optional<Kind> wanted(std::uint64_t) const { return std::nullopt; }
  std::uint64_t next_boundary(std::uint64_t from, std::uint64_t to) const {
    return std::min(to, (from / checkpoint_interval + 1) * checkpoint_interval);
  }
  void checkpoint(Kind) {}
  void hint(std::size_t, std::uint64_t, Kind) {}
  void fork(std::size_t target, std::size_t source, std::uint64_t at) {
    history[target] = {history[source].begin(), history[source].begin() + static_cast<std::ptrdiff_t>(at)};
    slot = target; ++generations[target];
  }
};

using Observation = std::tuple<std::size_t, std::size_t, bool>;
using Decision = std::tuple<std::size_t, double, bool, bool, std::size_t>;
struct Trace {
  std::vector<Observation> observations;
  std::vector<Decision> decisions;
  std::vector<std::optional<tp2::SamplingWords>> sampling;
  bool fault_all{};
  std::size_t setters{}, pending{};
};

tp2::ReplicaHooks hooks(States& states, Trace& trace, const tp2::SpeculationConfig& config, bool resident) {
  tp2::ReplicaHooks result;
  result.label = "adaptive fixture";
  result.position = [&] { return states.position(); };
  result.poisoned = [] { return false; };
  result.step = [&](std::int64_t token, bool want) {
    states.history[states.slot].push_back(token);
    return want ? (token + 1) % 7 : -1;
  };
  result.chunk = [&](std::span<const std::int64_t> tokens) {
    auto& history = states.history[states.slot];
    history.insert(history.end(), tokens.begin(), tokens.end());
  };
  result.max_run_tokens = 8;
  result.encode = [](const mirage::model_service::SamplingParams& params) -> std::optional<tp2::SamplingWords> {
    if (params.greedy()) return std::nullopt;
    return tp2::SamplingWords{1, 0, static_cast<std::int64_t>(params.seed)};
  };
  result.draw = [&](const tp2::SamplingWords& words, std::uint64_t) {
    return (states.history[states.slot].back() + 1 + words[2] % 6) % 7;
  };
  result.max_verify_rows = 8;
  result.verify = [&, controller = config.controller](auto inputs, const auto& words) {
    trace.sampling.push_back(words);
    if (controller) trace.decisions.emplace_back(controller->k(), controller->ema_accept(),
                                                 trace.fault_all, controller->probing(), inputs.size());
    trace.pending = inputs.size();
    std::vector<std::int64_t> drawn;
    for (auto token : inputs) {
      states.history[states.slot].push_back(token);
      drawn.push_back((token + 1 + (words ? (*words)[2] % 6 : 0)) % 7);
    }
    if (!trace.fault_all) drawn.resize(1);
    return drawn;
  };
  result.commit = [&](std::size_t kept) {
    states.history[states.slot].resize(states.position() - trace.pending + kept);
    trace.pending = 0;
  };
  result.on_verify_stats = [&](auto accepted, auto rows, bool hit) { trace.observations.emplace_back(accepted, rows, hit); };
  if (resident) result.state_snapshot = [&](std::size_t slot) {
    return tp2::ReplicaStateSnapshot{states.generations[slot], states.history[slot].size(), states.capacity(slot)};
  };
  return result;
}

void replica_case(bool resident, const char* locked_mode, bool sampled) {
  Environment environment;
  setenv("MIRAGE_V41_SPECULATE", "1", 1);
  setenv("MIRAGE_V41_SPEC_ADAPT", "1", 1);
  setenv("MIRAGE_V41_SPEC_K", "5", 1);
  if (locked_mode) setenv("MIRAGE_V41_SPEC_FAULT", locked_mode, 1);
  const auto fault = serve::spec_fault_from_environment();
  std::array configs{serve::speculation_from_environment(), serve::speculation_from_environment()};
  std::array<States, 2> states;
  std::array<Trace, 2> traces;
  std::array<tp2::ReplicaHooks, 2> ports;
  for (std::size_t i = 0; i < 2; ++i) {
    traces[i].fault_all = fault.all;
    ports[i] = hooks(states[i], traces[i], configs[i], resident);
    serve::configure_speculation(ports[i], configs[i], fault, [&, i](bool all) {
      traces[i].fault_all = all; ++traces[i].setters;
    });
  }
  tp2::LoopbackLink link;
  tp2::SessionReplica<States> leader(states[0], &link.end(0), std::move(ports[0]));
  tp2::SessionReplica<States> follower(states[1], nullptr, std::move(ports[1]));
  std::ostringstream memory_log;
  const auto available = [] { return 16ULL << 30; };
  tp2::MemoryGuard leader_guard({}, "leader", memory_log, available);
  tp2::MemoryGuard follower_guard({}, "follower", memory_log, available);
  std::exception_ptr leader_error, follower_error;
  std::uint64_t follower_steps{};
  bool partial_commit = false;
  std::vector<std::int64_t> expected_history;
  std::thread thread([&] {
    try { follower_steps = follower.follow(link.end(1), &follower_guard); }
    catch (...) { follower_error = std::current_exception(); link.abort(); }
  });
  try {
    leader.negotiate();
    tp2::ReplicaSlotModel<States> slot(leader, 0, &leader_guard, configs[0]);
    mirage::model_service::SamplingParams params;
    if (sampled) { params.temperature = 1.0F; params.seed = 1; }
    slot.set_sampling(params);
    const std::int64_t stride = sampled ? 2 : 1;
    std::array<std::int64_t, 7> seed{};
    for (std::size_t i = 0; i < seed.size(); ++i) seed[i] = static_cast<std::int64_t>(i) * stride % 7;
    slot.run(seed, false); slot.run(seed, false);
    expected_history.insert(expected_history.end(), seed.begin(), seed.end());
    expected_history.insert(expected_history.end(), seed.begin(), seed.end());
    for (std::int64_t i = 0; i < 100; ++i) {
      const auto token = i * stride % 7;
      const auto before = traces[0].observations.size();
      expect(slot.run({&token, 1}, true) == (i + 1) * stride % 7, "adaptive output equals sequential token rule");
      expected_history.push_back(token);
      // End one request after its first returned token, even though the
      // verify accepted more. Feedback must remain the full accepted bound.
      if (!partial_commit && traces[0].observations.size() > before &&
          std::get<0>(traces[0].observations.back()) > 1) {
        const auto kept = leader.kept_rows();
        const auto ema = configs[0].controller->ema_accept();
        slot.set_sampling(params);
        expect(leader.kept_rows() == kept + 1 && states[0].history[0] == expected_history,
               "request stopping commits only its one served row");
        expect(traces[0].observations.size() == before + 1 && configs[0].controller->ema_accept() == ema,
               "partial commit does not replace accepted-bound feedback or observe twice");
        partial_commit = true;
      }
    }
    leader.close();
  } catch (...) { leader_error = std::current_exception(); link.abort(); }
  thread.join();
  if (leader_error) std::rethrow_exception(leader_error);
  if (follower_error) std::rethrow_exception(follower_error);
  expect(states[0].history == states[1].history && leader.steps() == follower_steps, "rank histories and close proofs agree");
  expect(states[0].history[0] == expected_history, "committed history equals the sequential history");
  const auto counters = [](const auto& replica) {
    return std::tuple{replica.verifies(), replica.verify_rows(), replica.kept_rows(), replica.usable_rows(),
                      replica.draft_hits()};
  };
  expect(counters(leader) == counters(follower), "both ranks report identical verify, row, kept, usable and hit counters");
  expect(!traces[0].observations.empty() && traces[0].observations == traces[1].observations,
         "both ranks receive identical feedback exactly once per verify");
  expect(traces[0].decisions == traces[1].decisions, "both ranks choose identical k, EMA and effective fault before every verify");
  expect(traces[0].sampling == traces[1].sampling, "rank verification receives identical sampling words");
  for (const auto& words : traces[0].sampling) expect(words.has_value() == sampled, "verify sampling matches the request");
  expect(traces[0].observations.size() == leader.verifies(), "pending tokens and commit do not observe again");
  expect(configs[0].controller->k() == configs[1].controller->k() &&
         configs[0].controller->ema_accept() == configs[1].controller->ema_accept(), "final controllers agree");
  bool saw_all = false, saw_row0 = false;
  for (const auto& decision : traces[0].decisions) {
    const auto [k, ema, all, probe, rows] = decision;
    static_cast<void>(ema); static_cast<void>(probe);
    expect(rows <= k + 1, "lookup is truncated to the current adaptive depth");
    if (!locked_mode) expect(!all || (k >= 3 && rows >= 4), "automatic all requires actual width of at least three drafts");
    saw_all |= all; saw_row0 |= !all;
  }
  if (locked_mode) {
    expect(traces[0].setters == 0 && traces[1].setters == 0, "explicit fault never calls adaptive setter");
    expect(fault.all ? (saw_all && !saw_row0) : (saw_row0 && !saw_all), "explicit fault stays locked");
  } else expect(saw_all && saw_row0 && configs[0].controller->k() == 5, "cold row0 discovers all and reaches k_max");
  if (!locked_mode || fault.all) expect(partial_commit, "fixture covers stopping during a multi-row accept");
}

void verify_width_cases() {
  struct Case {
    std::size_t inputs, max_rows;
    std::uint64_t begin, capacity;
    std::size_t rows;
    bool all;
  };
  // The gate is deliberately four drafts here: hardcoding the default three,
  // or checking requested width before replica clipping, must fail this gate.
  for (const auto& test : {Case{5, 8, 0, 4096, 5, true}, Case{4, 8, 0, 4096, 4, false},
                           Case{5, 3, 0, 4096, 3, false}, Case{5, 8, 11, 4096, 2, false},
                           Case{5, 8, 0, 2, 2, false}, Case{5, 8, 0, 1, 0, false}}) {
    tp2::SpeculationConfig config;
    config.enabled = config.adapt.enabled = true;
    config.adapt.fault_k_min = 4;
    config.controller = std::make_shared<tp2::AdaptiveSpec>(config.adapt);
    for (int i = 0; i < 4; ++i) config.controller->observe(1, config.controller->k(), true);
    States states;
    states.max_positions = test.capacity;
    states.history[0].resize(test.begin);
    Trace trace;
    auto port = hooks(states, trace, config, false);
    port.max_verify_rows = test.max_rows;
    serve::configure_speculation(port, config, {}, [&](bool all) { trace.fault_all = all; });
    tp2::SessionReplica<States> replica(states, nullptr, std::move(port));
    const std::array<std::int64_t, 5> inputs{0, 1, 2, 3, 4};
    expect(replica.verify(0, std::span(inputs).first(test.inputs), std::nullopt) == 1,
           "width clipping preserves the sequential token");
    if (test.rows) {
      expect(trace.observations == std::vector<Observation>{{test.all ? test.rows : 1, test.rows, true}},
             "feedback uses actual verified width after all clipping");
      expect(trace.decisions.size() == 1 && std::get<2>(trace.decisions.front()) == test.all,
             "automatic all requires the configured minimum actual draft width");
    } else expect(trace.observations.empty() && trace.decisions.empty() && replica.verifies() == 0,
                  "single-row capacity uses a sequential step without adaptive feedback");
    replica.resolve();
    expect(states.position() == test.begin + 1, "unserved verified rows are discarded");
  }
}

void failed_verify_cases() {
  Environment environment;
  setenv("MIRAGE_V41_SPECULATE", "1", 1);
  setenv("MIRAGE_V41_SPEC_ADAPT", "1", 1);
  for (const std::string mode : {"throw", "empty", "oversize"}) {
    const auto config = serve::speculation_from_environment();
    States states;
    Trace trace;
    auto port = hooks(states, trace, config, false);
    std::size_t called{};
    port.verify = [&](auto inputs, const auto&) -> std::vector<std::int64_t> {
      ++called;
      if (mode == "throw") throw std::runtime_error("verify failure");
      return mode == "empty" ? std::vector<std::int64_t>{} : std::vector<std::int64_t>(inputs.size() + 1, 1);
    };
    serve::configure_speculation(port, config, {}, [&](bool all) { trace.fault_all = all; });
    tp2::SessionReplica<States> replica(states, nullptr, std::move(port));
    bool rejected = false;
    try {
      const std::array<std::int64_t, 2> inputs{0, 1};
      replica.verify(0, inputs, std::nullopt);
    } catch (const std::runtime_error&) { rejected = true; }
    expect(rejected && called == 1 && trace.observations.empty() && replica.verifies() == 0 &&
           config.controller->ema_accept() == 1.0, "failed verify is not retried or observed");
  }
  States states;
  Trace trace;
  const tp2::SpeculationConfig off;
  auto port = hooks(states, trace, off, false);
  serve::configure_speculation(port, off, {}, [&](bool) { ++trace.setters; });
  expect(!port.verify && !port.commit && port.max_verify_rows == 0 && trace.setters == 0,
         "disabled speculation removes verify capability without changing fault policy");
}
// V4b: MIRAGE_V41_DRAFT_DEFER (0/1, default 1) -> SpeculationConfig::defer_draft.
void draft_defer_cases() {
  Environment environment;
  expect(serve::speculation_from_environment().defer_draft, "DRAFT_DEFER defaults on");
  setenv("MIRAGE_V41_DRAFT_DEFER", "0", 1);
  expect(!serve::speculation_from_environment().defer_draft, "DRAFT_DEFER=0 turns it off");
  setenv("MIRAGE_V41_DRAFT_DEFER", "1", 1);
  expect(serve::speculation_from_environment().defer_draft, "DRAFT_DEFER=1 keeps it on");
  for (const char* bad : {"2", "x", "-1"}) {
    setenv("MIRAGE_V41_DRAFT_DEFER", bad, 1);
    bool rejected = false;
    try { static_cast<void>(serve::speculation_from_environment()); } catch (const std::runtime_error&) { rejected = true; }
    expect(rejected, "a malformed DRAFT_DEFER fails closed");
  }
}
// M14: MIRAGE_V41_FOLLOWER_AHEAD (0/1, default 0) -> ReplicaHooks::draft_ahead
// through configure_speculation; needs the DSpark drafter (its hooks).
void follower_ahead_cases() {
  Environment environment;
  auto config = serve::speculation_from_environment();
  expect(!config.follower_ahead, "FOLLOWER_AHEAD defaults off");
  setenv("MIRAGE_V41_SPECULATE", "1", 1);
  setenv("MIRAGE_V41_FOLLOWER_AHEAD", "1", 1);
  bool rejected = false;
  try { static_cast<void>(serve::speculation_from_environment()); } catch (const std::runtime_error&) { rejected = true; }
  expect(rejected, "FOLLOWER_AHEAD=1 with speculation needs the DSpark drafter");
  setenv("MIRAGE_V41_DSPARK", "1", 1);
  config = serve::speculation_from_environment();
  expect(config.enabled && config.follower_ahead, "FOLLOWER_AHEAD=1 with DSpark speculation");
  for (const char* bad : {"2", "x", "-1"}) {
    setenv("MIRAGE_V41_FOLLOWER_AHEAD", bad, 1);
    rejected = false;
    try { static_cast<void>(serve::speculation_from_environment()); } catch (const std::runtime_error&) { rejected = true; }
    expect(rejected, "a malformed FOLLOWER_AHEAD fails closed");
  }
  const auto draft_hooks = [](tp2::ReplicaHooks& port) {
    port.draft = [](const tp2::ReplicaDraftRequest&) { return tp2::ReplicaDraft{}; };
    port.draft_truncate = [](std::size_t, std::uint64_t) {};
    port.draft_fork = [](std::size_t, std::size_t, std::uint64_t) {};
    port.draft_clear = [](std::size_t) {};
    port.draft_save = [](std::size_t, std::uint64_t, std::size_t) {};
    port.draft_restore = [](std::size_t) {};
  };
  tp2::SpeculationConfig on;
  on.enabled = true;
  on.follower_ahead = true;
  {
    States states;
    Trace trace;
    auto port = hooks(states, trace, on, true);
    draft_hooks(port);
    serve::configure_speculation(port, on, {}, [](bool) {});
    expect(port.draft_ahead && port.draft_save && port.draft_restore, "configure_speculation sets draft_ahead");
  }
  {
    States states;
    Trace trace;
    auto port = hooks(states, trace, on, true);
    rejected = false;
    try { serve::configure_speculation(port, on, {}, [](bool) {}); } catch (const std::runtime_error&) { rejected = true; }
    expect(rejected, "draft_ahead without the drafter's hooks fails closed");
  }
  {
    States states;
    Trace trace;
    auto off = on;
    off.enabled = false;
    auto port = hooks(states, trace, off, true);
    draft_hooks(port);
    serve::configure_speculation(port, off, {}, [](bool) {});
    expect(!port.draft_ahead && !port.draft_save && !port.draft_restore && !port.draft,
           "speculation off drops the early-draft hooks with the drafter's");
  }
}
// V2: MIRAGE_V41_DSPARK_COUPLED (0/1, default 0) -> ReplicaHooks::draft_coupled
// through configure_speculation; needs DSpark drafts, the drafter's hooks and draw.
void coupled_cases() {
  Environment environment;
  auto config = serve::speculation_from_environment();
  expect(!config.dspark_coupled && !serve::dspark_coupled_from_environment(), "DSPARK_COUPLED defaults off");
  setenv("MIRAGE_V41_SPECULATE", "1", 1);
  setenv("MIRAGE_V41_DSPARK_COUPLED", "1", 1);
  bool rejected = false;
  try { static_cast<void>(serve::speculation_from_environment()); } catch (const std::runtime_error&) { rejected = true; }
  expect(rejected, "DSPARK_COUPLED=1 with speculation needs the DSpark drafter");
  setenv("MIRAGE_V41_DSPARK", "1", 1);
  setenv("MIRAGE_V41_DRAFTER", "lookup", 1);
  rejected = false;
  try { static_cast<void>(serve::speculation_from_environment()); } catch (const std::runtime_error&) { rejected = true; }
  expect(rejected, "DSPARK_COUPLED=1 with the lookup drafter fails closed");
  unsetenv("MIRAGE_V41_DRAFTER");
  config = serve::speculation_from_environment();
  expect(config.enabled && config.dspark_coupled && serve::dspark_coupled_from_environment(),
         "DSPARK_COUPLED=1 with DSpark speculation");
  for (const char* bad : {"2", "x", "-1", "1x"}) {
    setenv("MIRAGE_V41_DSPARK_COUPLED", bad, 1);
    rejected = false;
    try { static_cast<void>(serve::speculation_from_environment()); } catch (const std::runtime_error&) { rejected = true; }
    expect(rejected, "a malformed DSPARK_COUPLED fails closed");
  }
  const auto draft_hooks = [](tp2::ReplicaHooks& port) {
    port.draft = [](const tp2::ReplicaDraftRequest&) { return tp2::ReplicaDraft{}; };
    port.draft_truncate = [](std::size_t, std::uint64_t) {};
    port.draft_fork = [](std::size_t, std::size_t, std::uint64_t) {};
    port.draft_clear = [](std::size_t) {};
  };
  tp2::SpeculationConfig on;
  on.enabled = true;
  on.dspark_coupled = true;
  {
    States states;
    Trace trace;
    auto port = hooks(states, trace, on, true);
    draft_hooks(port);
    serve::configure_speculation(port, on, {}, [](bool) {});
    expect(port.draft_coupled, "configure_speculation sets draft_coupled");
  }
  {
    States states;
    Trace trace;
    auto port = hooks(states, trace, on, true);
    rejected = false;
    try { serve::configure_speculation(port, on, {}, [](bool) {}); } catch (const std::runtime_error&) { rejected = true; }
    expect(rejected, "draft_coupled without the drafter's hooks fails closed");
  }
  {
    States states;
    Trace trace;
    auto port = hooks(states, trace, on, true);
    draft_hooks(port);
    port.draw = {};
    rejected = false;
    try { serve::configure_speculation(port, on, {}, [](bool) {}); } catch (const std::runtime_error&) { rejected = true; }
    expect(rejected, "draft_coupled without the sampler fails closed");
  }
  {
    States states;
    Trace trace;
    auto off = on;
    off.enabled = false;
    auto port = hooks(states, trace, off, true);
    draft_hooks(port);
    serve::configure_speculation(port, off, {}, [](bool) {});
    expect(!port.draft_coupled && !port.draft, "speculation off drops coupled drafts with the drafter's hooks");
  }
}
}  // namespace

int main() {
  try {
    resident_hello_cases();
    environment_cases();
    drafter_environment_cases();
    draft_defer_cases();
    follower_ahead_cases();
    coupled_cases();
    failed_verify_cases();
    verify_width_cases();
    for (bool resident : {false, true})
      for (bool sampled : {false, true})
        for (const char* lock : {static_cast<const char*>(nullptr), "row0", "all"}) replica_case(resident, lock, sampled);
  } catch (const std::exception& error) {
    ++failures; std::fprintf(stderr, "FAIL %s\n", error.what());
  }
  std::printf("%s speculation policy: %d failures\n", failures ? "FAIL" : "PASS", failures);
  return failures ? 1 : 0;
}
