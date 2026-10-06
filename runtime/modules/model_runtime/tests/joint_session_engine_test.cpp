#include "session_backend_service.hpp"

#include <atomic>
#include <iostream>
#include <limits>
#include <functional>
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace mirage::model_service {
struct JointSessionEngineTestAccess {
  static void revision(SessionEngine& engine, RequestCursorId id, std::uint64_t value) {
    engine.cursors_.at(id).revision = value;
  }
  static std::uint64_t revision(const SessionEngine& engine, RequestCursorId id) {
    return engine.cursors_.at(id).revision;
  }
  static GenerateCommand& command(SessionEngine& engine, RequestCursorId id) {
    return engine.cursors_.at(id).command;
  }
  static std::size_t history_capacity(const SessionEngine& engine, std::size_t slot, bool digests) {
    const auto& history = engine.histories_.at(slot);
    return digests ? history.digests.capacity() : history.tokens.capacity();
  }
  static std::size_t active(const SessionEngine& engine) { return engine.cursors_.size(); }
  static RequestCursorId writer(const SessionEngine& engine, std::size_t slot) { return engine.writers_[slot]; }
  static std::size_t readers(const SessionEngine& engine, std::size_t slot) { return engine.readers_[slot]; }
};
}
namespace service = mirage::model_service;
namespace {
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
class FakeExecutor;
class FakeSlot final : public service::SlotModel {
 public:
  std::uint64_t max_positions() const override { return capacity; }
  std::size_t max_run_tokens() const override { return 256; }
  void reset() override { state.clear(); ++generation; ++resets; }
  bool supports_sampling() const override { return sampling_supported; }
  void set_sampling(const service::SamplingParams&) override { ++sampling_calls; }
  bool supports_fork() const override { return true; }
  std::uint64_t fork_from(service::SlotModel&, std::uint64_t) override { reset(); return 0; }
  std::int64_t run(std::span<const std::int64_t> tokens, bool) override {
    ++scalar_calls;
    state.insert(state.end(), tokens.begin(), tokens.end());
    return output;
  }
  std::optional<service::JointStateSnapshot> joint_state() const override {
    return service::JointStateSnapshot{generation, state.size(), capacity, healthy};
  }
  service::JointExecutor* joint_executor() const noexcept override { return executor; }
  service::JointExecutor* executor{};
  std::vector<std::int64_t> state;
  std::uint64_t generation{17}, capacity{100};
  bool healthy{true}, sampling_supported{true};
  std::int64_t output{9};
  std::size_t scalar_calls{}, sampling_calls{}, resets{};
};
class FakeExecutor final : public service::JointExecutor {
 public:
  std::size_t max_rows() const noexcept override { return width; }
  void validate(std::span<const service::JointDecodeRow>) override {
    ++validations;
    if (refuse) throw service::RequestRejected("memory admission refused");
  }
  service::JointDecodeResult run(std::span<const service::JointDecodeRow> rows) override {
    ++calls;
    service::JointDecodeResult result;
    result.count = rows.size();
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto& row = rows[i];
      slots.at(row.slot)->state.push_back(row.token);
      if (partial_failure) throw std::runtime_error("partial lane failure");
      result.rows[i] = {row.slot, row.generation, row.position + 1, slots.at(row.slot)->output};
    }
    auto& last = result.rows[rows.size() - 1];
    if (bad_last) ++last.position;
    if (bad_count) --result.count;
    if (bad_slot) last.slot = result.rows[0].slot;
    if (bad_generation) ++last.generation;
    if (bad_token) last.token = 64;
    if (after_run) after_run();
    return result;
  }
  void poison() noexcept override { ++poisons; }
  std::vector<FakeSlot*> slots;
  std::size_t validations{}, calls{}, poisons{};
  std::size_t width{8};
  bool bad_last{}, bad_count{}, bad_slot{}, bad_generation{}, bad_token{}, refuse{}, partial_failure{};
  std::function<void()> after_run;
};
struct Fixture {
  FakeSlot a, b, c;
  FakeExecutor executor;
  service::SessionEngine engine{{&a, &b, &c}, 64};
  std::atomic_bool cancel{false};
  Fixture() { a.executor = b.executor = c.executor = &executor; executor.slots = {&a, &b, &c}; }
  service::RequestCursorId begin(std::size_t slot, std::vector<std::int64_t> prompt = {3, 4, 5}) {
    service::GenerateCommand command;
    command.slot = slot;
    command.keep_digest = service::history_digest_seed;
    command.append = std::move(prompt);
    command.eos_ids = {1};
    command.max_new_tokens = 3;
    return engine.begin(command);
  }
  service::JointCursorRef prepare(service::RequestCursorId id) {
    engine.advance(id, {256, true}, {}, cancel);
    const auto authority = engine.joint_authority(id);
    require(authority.has_value(), "prepare did not expose authority");
    return {id, *authority};
  }
};
void prepare_stops_before_final_prompt() {
  Fixture f;
  const auto id = f.begin(0);
  require(service::JointSessionEngineTestAccess::revision(f.engine, id) == 1,
          "begin must start revision one");
  const auto ref = f.prepare(id);
  require(ref.expected.revision == 2 && ref.expected.generation == f.a.generation &&
          ref.expected.generation != id, "preparation revision or adapter generation differs");
  require(f.a.state == std::vector<std::int64_t>({3, 4}), "prepare must consume prompt_size-1 inputs");
  require(f.engine.joint_authority(id).has_value(), "prepared cursor must expose authority");
}
void joint_uses_one_executor_call() {
  Fixture f;
  const std::array refs{f.prepare(f.begin(0)), f.prepare(f.begin(1))};
  f.a.scalar_calls = f.b.scalar_calls = 0;
  const std::array<service::GenerateObserver, 2> observers{};
  f.engine.advance_joint(refs, f.executor, observers, f.cancel);
  require(f.executor.calls == 1, "joint advance must make exactly one executor call");
  require(f.a.scalar_calls + f.b.scalar_calls == 0, "joint advance must make zero scalar calls");
}
void last_bad_draw_emits_nothing() {
  Fixture f;
  const std::array refs{f.prepare(f.begin(0)), f.prepare(f.begin(1))};
  f.executor.bad_last = true;
  int callbacks = 0;
  std::array<service::GenerateObserver, 2> observers{};
  for (auto& observer : observers) {
    observer.prefilled = [&](auto, auto) { ++callbacks; };
    observer.token = [&](auto) { ++callbacks; return true; };
  }
  bool failed = false;
  try { f.engine.advance_joint(refs, f.executor, observers, f.cancel); }
  catch (const std::runtime_error&) { failed = true; }
  require(failed, "malformed final draw must fail");
  require(callbacks == 0 && f.executor.poisons == 1, "bad batch must poison before callbacks");
}

using Access = service::JointSessionEngineTestAccess;
std::vector<std::int64_t> history(const Fixture& f, std::size_t slot) {
  const auto tokens = f.engine.history(slot);
  return {tokens.begin(), tokens.end()};
}
void rejected_unchanged(Fixture& f, std::span<const service::JointCursorRef> refs,
                        std::span<const service::GenerateObserver> observers = {}) {
  const std::array<service::GenerateObserver, 2> defaults{};
  if (observers.empty()) observers = defaults;
  const std::array histories{history(f, 0), history(f, 1), history(f, 2)};
  const std::array states{f.a.state, f.b.state, f.c.state};
  const std::array generations{f.a.generation, f.b.generation, f.c.generation};
  const std::array capacities{f.a.capacity, f.b.capacity, f.c.capacity};
  const std::array healthy{f.a.healthy, f.b.healthy, f.c.healthy};
  std::vector<std::optional<service::JointCursorAuthority>> authorities;
  for (const auto& ref : refs) authorities.push_back(f.engine.joint_authority(ref.cursor));
  const auto active = Access::active(f.engine);
  const std::array writers{Access::writer(f.engine, 0), Access::writer(f.engine, 1), Access::writer(f.engine, 2)};
  const std::array readers{Access::readers(f.engine, 0), Access::readers(f.engine, 1), Access::readers(f.engine, 2)};
  const auto calls = f.executor.calls;
  const auto scalar = f.a.scalar_calls + f.b.scalar_calls + f.c.scalar_calls;
  const auto sampling = f.a.sampling_calls + f.b.sampling_calls + f.c.sampling_calls;
  bool refused = false;
  try { f.engine.advance_joint(refs, f.executor, observers, f.cancel); }
  catch (const service::RequestRejected&) { refused = true; }
  require(refused, "joint preflight did not reject");
  require(Access::active(f.engine) == active && f.executor.calls == calls && f.executor.poisons == 0 &&
          scalar == f.a.scalar_calls + f.b.scalar_calls + f.c.scalar_calls &&
          sampling == f.a.sampling_calls + f.b.sampling_calls + f.c.sampling_calls,
          "preflight changed counters or active cursors");
  for (std::size_t slot = 0; slot < 3; ++slot) {
    require(history(f, slot) == histories[slot] && f.executor.slots[slot]->state == states[slot] &&
            Access::writer(f.engine, slot) == writers[slot] && Access::readers(f.engine, slot) == readers[slot] &&
            !f.engine.needs_recovery(slot) && f.executor.slots[slot]->generation == generations[slot] &&
            f.executor.slots[slot]->capacity == capacities[slot] && f.executor.slots[slot]->healthy == healthy[slot],
            "preflight changed history/state/leases/recovery");
  }
  for (std::size_t i = 0; i < refs.size(); ++i)
    require(f.engine.joint_authority(refs[i].cursor) == authorities[i], "preflight changed authority");
}
void final_prompt_and_pending_feed_commit_inputs() {
  Fixture f;
  auto x = f.prepare(f.begin(0, {3, 4, 5}));
  auto y = f.prepare(f.begin(1, {6, 7}));
  int prefilled = 0, tokens = 0;
  std::array<service::GenerateObserver, 2> observers{};
  for (auto& observer : observers) {
    observer.prefilled = [&](auto, auto) { ++prefilled; };
    observer.token = [&](auto) {
      ++tokens;
      require(f.engine.history(0).size() == 3 && f.engine.history(1).size() == 2,
              "all histories must commit before token observers");
      return true;
    };
  }
  const std::array refs{x, y};
  auto result = f.engine.advance_joint(refs, f.executor, observers, f.cancel);
  require(result.count == 2 && result.rows[0].next && result.rows[1].next && prefilled == 2 && tokens == 2,
          "first joint output accounting differs");
  require(result.rows[0].next->position == x.expected.position + 1 &&
          result.rows[1].next->position == y.expected.position + 1 &&
          result.rows[0].next->revision == x.expected.revision + 1 &&
          result.rows[0].next->digest == service::history_digest_push(x.expected.digest, 5) &&
          result.rows[1].next->digest == service::history_digest_push(y.expected.digest, 7),
          "joint input authority commitment differs");
  require(history(f, 0) == std::vector<std::int64_t>({3, 4, 5}) &&
          history(f, 1) == std::vector<std::int64_t>({6, 7}), "sampled output was prematurely committed");
  for (auto& observer : observers) observer.token = [&](auto) { ++tokens; return true; };
  const std::array pending{service::JointCursorRef{x.cursor, *result.rows[0].next},
                           service::JointCursorRef{y.cursor, *result.rows[1].next}};
  auto next = f.engine.advance_joint(pending, f.executor, observers, f.cancel);
  require(prefilled == 2 && tokens == 4 && next.rows[0].next && next.rows[1].next &&
          next.rows[0].next->position == pending[0].expected.position + 1 &&
          next.rows[1].next->position == pending[1].expected.position + 1 &&
          next.rows[0].next->digest == service::history_digest_push(pending[0].expected.digest, 9) &&
          history(f, 0).back() == 9 && history(f, 1).back() == 9,
          "pending feeds or prefilled accounting differ");
  const auto setters = f.b.sampling_calls;
  f.engine.advance(y.cursor, {256}, {}, f.cancel);
  require(f.b.sampling_calls == setters + 1, "joint work did not clear scalar sampler ownership");
}
void stale_last_authority_is_nonmutating() {
  Fixture f;
  auto x = f.prepare(f.begin(0, {3, 4, 5}));
  auto y = f.prepare(f.begin(1, {6, 7, 5}));
  require(x.expected.position == y.expected.position && x.expected.digest != y.expected.digest,
          "test needs identical positions and independent histories");
  auto stale = y; stale.expected.digest = x.expected.digest;
  rejected_unchanged(f, std::array{x, stale});
  ++f.b.generation;
  rejected_unchanged(f, std::array{x, y});
  require(f.engine.joint_authority(y.cursor)->generation == f.b.generation,
          "authority generation must come from adapter");
  f.b.reset();
  require(!f.engine.joint_authority(y.cursor), "reset model/history mismatch remained eligible");
  rejected_unchanged(f, std::array{x, y});
}
void duplicate_slot_or_cursor_is_nonmutating() {
  Fixture f;
  const auto x = f.prepare(f.begin(0));
  const auto y = f.prepare(f.begin(1));
  rejected_unchanged(f, std::array{x, x});
  Access::command(f.engine, y.cursor).slot = 0;
  rejected_unchanged(f, std::array{x, y});
  Access::command(f.engine, y.cursor).slot = 1;
}
void same_executor_is_required() {
  Fixture f;
  const std::array refs{f.prepare(f.begin(0)), f.prepare(f.begin(1))};
  FakeExecutor other;
  f.b.executor = &other;
  rejected_unchanged(f, refs);
}
void capacity_sampling_and_token_reject_before_work() {
  Fixture f;
  auto x = f.prepare(f.begin(0));
  auto y = f.prepare(f.begin(1));
  const std::array refs{x, y};
  f.executor.width = 1; rejected_unchanged(f, refs); f.executor.width = 8;
  f.b.capacity = f.b.state.size(); rejected_unchanged(f, refs); f.b.capacity = 100;
  auto& command = Access::command(f.engine, y.cursor);
  command.sampling.temperature = std::numeric_limits<float>::quiet_NaN(); rejected_unchanged(f, refs);
  command.sampling.temperature = 0; command.sampling.top_p = 0; rejected_unchanged(f, refs);
  command.sampling.top_p = 1; command.append.back() = 64; rejected_unchanged(f, refs); command.append.back() = 5;
  std::array<service::GenerateObserver, 1> short_observers{}; rejected_unchanged(f, refs, short_observers);
  f.executor.refuse = true; rejected_unchanged(f, refs); f.executor.refuse = false;
  require(f.engine.joint_authority(x.cursor) == x.expected && f.engine.joint_authority(y.cursor) == y.expected,
          "preflight invalidated authority");
}
void revision_overflow_precedes_model_work() {
  Fixture f;
  auto x = f.prepare(f.begin(0)); auto y = f.prepare(f.begin(1));
  Access::revision(f.engine, y.cursor, std::numeric_limits<std::uint64_t>::max());
  y.expected = *f.engine.joint_authority(y.cursor);
  rejected_unchanged(f, std::array{x, y});
  const auto calls = f.b.scalar_calls, setters = f.b.sampling_calls;
  bool rejected = false;
  try { f.engine.advance(y.cursor, {256}, {}, f.cancel); }
  catch (const service::RequestRejected&) { rejected = true; }
  require(rejected && f.b.scalar_calls == calls && f.b.sampling_calls == setters &&
          Access::active(f.engine) == 2 && Access::writer(f.engine, 1) == y.cursor,
          "scalar revision overflow performed work or retired cursor");
}
void joint_eos_max_tokens_and_sink_cancel_are_independent() {
  for (int mode = 0; mode < 3; ++mode) {
    Fixture f;
    auto x = f.prepare(f.begin(0)); auto y = f.prepare(f.begin(1));
    std::array<service::GenerateObserver, 2> observers{};
    int a_tokens = 0, b_tokens = 0;
    observers[0].token = [&](auto) { ++a_tokens; return mode != 2; };
    observers[1].token = [&](auto) { ++b_tokens; return true; };
    if (mode == 0) f.a.output = 1;
    if (mode == 1) Access::command(f.engine, x.cursor).max_new_tokens = 1;
    const auto result = f.engine.advance_joint(std::array{x, y}, f.executor, observers, f.cancel);
    require(result.rows[0].terminal && result.rows[1].next && b_tokens == 1 &&
            !f.engine.needs_recovery(0) && !f.engine.needs_recovery(1) && f.executor.poisons == 0 &&
            Access::writer(f.engine, 0) == 0 && Access::writer(f.engine, 1) == y.cursor,
            "one row's terminal stop affected another");
    const auto& done = *result.rows[0].terminal;
    require(done.stop == (mode == 0 ? service::SessionStopReason::eos :
                         mode == 1 ? service::SessionStopReason::max_new_tokens : service::SessionStopReason::cancelled) &&
            done.completion_tokens == (mode == 1 ? 1U : 0U) && a_tokens == (mode == 0 ? 0 : 1),
            "independent stop accounting differs");
  }
  Fixture f;
  auto x = f.prepare(f.begin(0)); auto y = f.prepare(f.begin(1));
  const std::array refs{x, y};
  f.engine.cancel(y.cursor);
  require(!f.engine.joint_authority(y.cursor), "cancel did not invalidate authority");
  rejected_unchanged(f, refs);
  const auto stopped = f.engine.advance(y.cursor, {256}, {}, f.cancel);
  require(stopped && stopped->stop == service::SessionStopReason::cancelled && f.executor.calls == 0,
          "explicit cancellation did not retire normally");
  for (bool during : {false, true}) {
    Fixture g;
    const std::array members{g.prepare(g.begin(0)), g.prepare(g.begin(1))};
    if (during) g.executor.after_run = [&] { g.cancel = true; };
    else g.cancel = true;
    int callbacks = 0;
    std::array<service::GenerateObserver, 2> observers{};
    for (auto& observer : observers) {
      observer.prefilled = [&](auto, auto) { ++callbacks; };
      observer.token = [&](auto) { ++callbacks; return true; };
    }
    const auto result = g.engine.advance_joint(members, g.executor, observers, g.cancel);
    require(result.rows[0].terminal && result.rows[1].terminal && callbacks == 0 &&
            g.executor.calls == (during ? 1U : 0U) && g.executor.validations == (during ? 1U : 0U) &&
            g.executor.poisons == 0 && history(g, 0).size() == (during ? 3U : 2U) &&
            history(g, 1).size() == (during ? 3U : 2U) && Access::active(g.engine) == 0,
            "global cancellation changed batch membership or lost inputs");
  }
}
void partial_executor_failure_poisons_shared_lane() {
  for (int mode = 0; mode < 7; ++mode) {
    Fixture f;
    const std::array refs{f.prepare(f.begin(0)), f.prepare(f.begin(1))};
    const auto nonparticipant = f.prepare(f.begin(2));
    static_cast<void>(nonparticipant);
    const auto before_a = history(f, 0), before_b = history(f, 1);
    f.executor.partial_failure = mode == 0;
    f.executor.bad_count = mode == 1; f.executor.bad_slot = mode == 2;
    f.executor.bad_last = mode == 3; f.executor.bad_generation = mode == 4; f.executor.bad_token = mode == 5;
    int callbacks = 0;
    std::array<service::GenerateObserver, 2> observers{};
    for (auto& observer : observers) observer.token = [&](auto) {
      ++callbacks;
      if (mode == 6) throw std::runtime_error("throwing sink");
      return true;
    };
    bool failed = false;
    try { f.engine.advance_joint(refs, f.executor, observers, f.cancel); }
    catch (const std::runtime_error&) { failed = true; }
    require(failed && f.executor.calls == 1 && f.executor.poisons == 1 &&
            Access::active(f.engine) == 0 && callbacks == (mode == 6 ? 1 : 0),
            "postexecution failure did not atomically reject/poison/retire");
    for (std::size_t slot = 0; slot < 3; ++slot)
      require(f.engine.needs_recovery(slot) && Access::writer(f.engine, slot) == 0 &&
              Access::readers(f.engine, slot) == 0, "shared lane did not invalidate every slot and lease");
    if (mode != 6) require(history(f, 0) == before_a && history(f, 1) == before_b,
                          "malformed results committed host inputs");
  }
}
void nonparticipant_histories_unchanged() {
  Fixture f;
  const auto z = f.prepare(f.begin(2, {12, 13, 14}));
  const auto before = history(f, 2), state = f.c.state;
  const auto setters = f.c.sampling_calls;
  const std::array refs{f.prepare(f.begin(0)), f.prepare(f.begin(1))};
  const std::array<service::GenerateObserver, 2> observers{};
  f.engine.advance_joint(refs, f.executor, observers, f.cancel);
  require(history(f, 2) == before && f.c.state == state && f.c.sampling_calls == setters &&
          f.engine.joint_authority(z.cursor) == z.expected && Access::writer(f.engine, 2) == z.cursor,
          "nonparticipant was changed");
}
void fork_replay_then_final_prompt_joint_ready() {
  Fixture f;
  const auto source = f.begin(0, {3, 4, 5});
  Access::command(f.engine, source).max_new_tokens = 1;
  require(f.engine.advance(source, {256}, {}, f.cancel).has_value(), "source did not finish");
  service::GenerateCommand command;
  command.slot = 1; command.fork_from = 0; command.keep = 3; command.keep_digest = f.engine.digest(0);
  command.append = {6, 7}; command.eos_ids = {1}; command.max_new_tokens = 3;
  const auto fork = f.engine.begin(command);
  require(Access::readers(f.engine, 0) == 1 && !f.engine.joint_authority(fork), "fork source not leased");
  f.engine.advance(fork, {2, true}, {}, f.cancel);
  require(f.b.state.size() == 2 && Access::readers(f.engine, 0) == 0 && !f.engine.joint_authority(fork),
          "incomplete replay became eligible");
  f.engine.advance(fork, {2, true}, {}, f.cancel);
  require(f.b.state.size() == 3 && !f.engine.joint_authority(fork), "replay completion skipped hints/prompt");
  auto y = f.prepare(fork);
  auto x = f.prepare(f.begin(2));
  const std::array<service::GenerateObserver, 2> observers{};
  const auto result = f.engine.advance_joint(std::array{x, y}, f.executor, observers, f.cancel);
  require(result.rows[1].next && history(f, 1) == std::vector<std::int64_t>({3, 4, 5, 6, 7}) &&
          f.b.resets == 1 && Access::readers(f.engine, 0) == 0,
          "fork replay/final prompt joint commitment differs");
}
void consecutive_joint_history_growth_is_amortized() {
  Fixture f;
  f.a.capacity = 97;
  f.b.capacity = 131;
  const auto a = f.begin(0, {3});
  const auto b = f.begin(1, std::vector<std::int64_t>(35, 6));
  Access::command(f.engine, a).max_new_tokens = 97;
  Access::command(f.engine, b).max_new_tokens = 97;
  std::array refs{f.prepare(a), f.prepare(b)};
  std::array<std::array<std::size_t, 2>, 2> capacities{}, copied{}, growths{};
  for (std::size_t slot = 0; slot < 2; ++slot)
    for (std::size_t buffer = 0; buffer < 2; ++buffer)
      capacities[slot][buffer] = Access::history_capacity(f.engine, slot, buffer != 0);
  std::array<std::size_t, 2> emitted{}, prefilled{};
  std::size_t step = 0;
  std::array<service::GenerateObserver, 2> observers{};
  for (std::size_t slot = 0; slot < 2; ++slot) {
    observers[slot].prefilled = [&, slot](auto, auto) { ++prefilled[slot]; };
    observers[slot].token = [&, slot](auto token) {
      require(token == 9 && f.engine.history(0).size() == step &&
              f.engine.history(1).size() == 34 + step,
              "consecutive joint inputs did not all commit before observers");
      ++emitted[slot];
      return true;
    };
  }
  service::JointAdvanceResult last;
  for (step = 1; step <= 97; ++step) {
    const std::array old_sizes{f.engine.history(0).size(), f.engine.history(1).size()};
    last = f.engine.advance_joint(refs, f.executor, observers, f.cancel);
    for (std::size_t slot = 0; slot < 2; ++slot) {
      std::uint64_t digest = service::history_digest_seed;
      for (const auto token : f.engine.history(slot)) digest = service::history_digest_push(digest, token);
      require(f.engine.digest(slot) == digest && f.executor.slots[slot]->state == history(f, slot),
              "consecutive joint output/history digest changed");
      for (std::size_t buffer = 0; buffer < 2; ++buffer) {
        const auto capacity = Access::history_capacity(f.engine, slot, buffer != 0);
        if (capacity != capacities[slot][buffer]) {
          ++growths[slot][buffer];
          copied[slot][buffer] += old_sizes[slot] + buffer;
          require(capacity <= f.executor.slots[slot]->capacity + buffer,
                  "newly grown history storage exceeded slot bound");
          capacities[slot][buffer] = capacity;
        }
      }
      if (step < 97) {
        require(last.rows[slot].next && !last.rows[slot].terminal,
                "consecutive joint cursor stopped before capacity");
        refs[slot].expected = *last.rows[slot].next;
      }
    }
  }
  require(f.executor.calls == 97 && emitted == std::array<std::size_t, 2>{97, 97} &&
          prefilled == std::array<std::size_t, 2>{1, 1} && Access::active(f.engine) == 0,
          "consecutive joint output/cursor accounting differs");
  for (std::size_t slot = 0; slot < 2; ++slot) {
    const auto limit = f.executor.slots[slot]->capacity;
    require(last.rows[slot].terminal && last.rows[slot].terminal->position == limit &&
            last.rows[slot].terminal->stop == service::SessionStopReason::max_new_tokens &&
            last.rows[slot].terminal->digest == f.engine.digest(slot) && !f.engine.needs_recovery(slot),
            "consecutive joint end-of-capacity result differs");
    for (std::size_t buffer = 0; buffer < 2; ++buffer)
      require(growths[slot][buffer] <= 16 && copied[slot][buffer] <= 4 * (limit + buffer),
              "consecutive joint history growth must have bounded amortized copies");
  }
}
}  // namespace
int main() {
  int failures = 0;
  const auto test = [&](const char* name, auto run) {
    try { run(); std::cout << "PASS " << name << '\n'; }
    catch (const std::exception& error) { ++failures; std::cerr << "FAIL " << name << ": " << error.what() << '\n'; }
  };
  test("prepare_stops_before_final_prompt", prepare_stops_before_final_prompt);
  test("joint_uses_one_executor_call", joint_uses_one_executor_call);
  test("last_bad_draw_emits_nothing", last_bad_draw_emits_nothing);
  test("final_prompt_and_pending_feed_commit_inputs", final_prompt_and_pending_feed_commit_inputs);
  test("stale_last_authority_is_nonmutating", stale_last_authority_is_nonmutating);
  test("duplicate_slot_or_cursor_is_nonmutating", duplicate_slot_or_cursor_is_nonmutating);
  test("same_executor_is_required", same_executor_is_required);
  test("capacity_sampling_and_token_reject_before_work", capacity_sampling_and_token_reject_before_work);
  test("revision_overflow_precedes_model_work", revision_overflow_precedes_model_work);
  test("joint_eos_max_tokens_and_sink_cancel_are_independent", joint_eos_max_tokens_and_sink_cancel_are_independent);
  test("partial_executor_failure_poisons_shared_lane", partial_executor_failure_poisons_shared_lane);
  test("nonparticipant_histories_unchanged", nonparticipant_histories_unchanged);
  test("fork_replay_then_final_prompt_joint_ready", fork_replay_then_final_prompt_joint_ready);
  test("consecutive_joint_history_growth_is_amortized", consecutive_joint_history_growth_is_amortized);
  return failures ? 1 : 0;
}
