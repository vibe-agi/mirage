// Host contract test for protocol v2: SessionEngine keep/rollback/prefill/
// decode/cancel accounting and the stdio transcript, with a fake SlotModel.
#include "session_backend_service.hpp"
#include "provenance_emission_cases.hpp"

#include "strict_json.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace service = mirage::model_service;

namespace {
void require(bool value, const char* reason) {
  if (!value) throw std::runtime_error(reason);
}

// Deterministic "model": the greedy token after a history is a function of
// the history, and EOS (1) follows once the history reaches `eos_at`.
// Rollback: recompute (reset), exact in-place truncation, or snapshots at the
// engine's rollback hints (the state restored from the largest snapshot at or
// below the target; the engine replays the rest).
enum class Rollback { recompute, exact, snapshots };

class FakeSlot final : public service::SlotModel {
 public:
  explicit FakeSlot(std::uint64_t capacity, bool exact = false, std::size_t chunk = 1,
                    bool sampling = false)
      : FakeSlot(capacity, exact ? Rollback::exact : Rollback::recompute, chunk, sampling) {}
  FakeSlot(std::uint64_t capacity, Rollback rollback, std::size_t chunk, bool sampling = false)
      : capacity_(capacity), rollback_(rollback), chunk_(chunk), sampling_(sampling) {}

  std::uint64_t max_positions() const override { return capacity_; }
  std::size_t max_run_tokens() const override { return chunk_; }
  void reset() override {
    state.clear();
    snapshots.clear();
    lost = false;
    ++resets;
    fault("reset");
  }
  bool state_lost() const override { return lost; }
  std::uint64_t truncate(std::uint64_t position) override {
    require(position < state.size(), "truncate target is not below the history");
    ++truncations;
    fault("truncate");
    pending_.clear();  // pending hints belong to the old history
    if (rollback_ == Rollback::exact) {
      state.resize(position);
      return position;
    }
    if (rollback_ == Rollback::snapshots) {
      // Snapshots above the target belong to the abandoned continuation.
      std::erase_if(snapshots, [&](const auto& item) { return item.size() > position; });
      if (!snapshots.empty()) {
        const auto best = std::max_element(
            snapshots.begin(), snapshots.end(),
            [](const auto& left, const auto& right) { return left.size() < right.size(); });
        state = *best;
        return state.size();
      }
    }
    reset();
    return 0;
  }
  void mark_rollback_point(std::uint64_t position, service::RollbackHint kind) override {
    fault("hint");
    hint_runs.push_back(runs);
    hints.push_back(position);
    kinds.push_back(kind);
    pending_.push_back(position);
    std::sort(pending_.begin(), pending_.end());
  }
  std::int64_t run(std::span<const std::int64_t> tokens, bool want_greedy) override {
    require(!tokens.empty() && tokens.size() <= chunk_, "fake run span differs");
    require(state.size() + tokens.size() <= capacity_, "fake capacity exceeded");
    if (fail_at && state.size() + tokens.size() >= fail_at) throw std::runtime_error("injected device failure");
    // A snapshot target keeps the state at every hinted boundary a run passes
    // (the V4 target splits the run there); one snapshot per hint.
    for (std::size_t offset = 0;;) {
      if (rollback_ == Rollback::snapshots && !pending_.empty() && pending_.front() == state.size()) {
        std::erase_if(snapshots, [&](const auto& item) { return item.size() == state.size(); });
        snapshots.push_back(state);
        pending_.erase(pending_.begin());
        continue;
      }
      std::erase_if(pending_, [&](std::uint64_t position) { return position < state.size(); });
      if (offset == tokens.size()) break;
      auto end = tokens.size();
      if (rollback_ == Rollback::snapshots && !pending_.empty() &&
          pending_.front() - state.size() < end - offset)
        end = offset + static_cast<std::size_t>(pending_.front() - state.size());
      state.insert(state.end(), tokens.begin() + static_cast<std::ptrdiff_t>(offset),
                   tokens.begin() + static_cast<std::ptrdiff_t>(end));
      offset = end;
    }
    ++runs;
    extents.push_back(tokens.size());
    if (after_run) after_run();
    progress.fetch_add(1, std::memory_order_release);
    run_tokens += tokens.size();
    full_runs += want_greedy;
    if (delay_us) std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
    if (state.size() >= eos_at) return 1;
    std::int64_t value = 7;
    for (const auto token : state) value = (value * 31 + token) % 97;
    // A "draw" keyed by the seed and the absolute position, like a real
    // sampler: continuing a history draws what a fresh run draws.
    const auto& draw = shared_sampling ? *shared_sampling : params;
    if (!draw.greedy())
      value = (value + static_cast<std::int64_t>((draw.seed + state.size()) % 89)) % 97;
    return 2 + value;
  }
  bool supports_sampling() const override { return sampling_; }
  bool supports_fork() const override { return forks; }
  void set_stop_rule(std::span<const std::int64_t> eos, std::size_t remaining) override {
    stop_eos.assign(eos.begin(), eos.end());
    stop_rules.push_back({remaining, runs});
  }
  // (remaining, runs before the call) per set_stop_rule, the last EOS set.
  std::vector<std::pair<std::size_t, std::uint64_t>> stop_rules;
  std::vector<std::int64_t> stop_eos;
  // A fork restores the source's largest snapshot at or below `position`
  // (snapshot targets), its exact prefix (exact targets) or nothing.
  std::uint64_t fork_from(service::SlotModel& source, std::uint64_t position) override {
    const auto& origin = dynamic_cast<const FakeSlot&>(source);
    reset();
    if (rollback_ == Rollback::exact) {
      state.assign(origin.state.begin(), origin.state.begin() + static_cast<std::ptrdiff_t>(position));
    } else if (rollback_ == Rollback::snapshots) {
      for (const auto& snapshot : origin.snapshots)
        if (snapshot.size() <= position && snapshot.size() > state.size()) state = snapshot;
      if (!state.empty()) snapshots.push_back(state);
    }
    fault("fork");
    forked_from = state.size();
    return state.size();
  }
  void set_sampling(const service::SamplingParams& sampling) override {
    if (refuse_sampling) throw service::RequestRejected("transient sampling admission");
    params = sampling;
    if (shared_sampling) *shared_sampling = sampling;
    ++sampling_calls;
    fault("sampling");
  }

  bool refuse_sampling{};
  // Media identity tokens this model accepts as prompt inputs (SlotModel::accepts_input_token); none by default.
  std::function<bool(std::int64_t)> accept;
  bool accepts_input_token(std::int64_t token) override { return accept && accept(token); }
  std::string fail_operation;
  void fault(const char* operation) const {
    if (fail_operation == operation) throw std::runtime_error("injected model operation failure");
  }
  std::function<void()> after_run;
  std::vector<std::size_t> extents;
  service::SamplingParams* shared_sampling{};
  std::vector<std::int64_t> state;
  bool lost{};
  std::vector<std::vector<std::int64_t>> snapshots;
  std::vector<std::uint64_t> hints;
  std::vector<std::size_t> hint_runs;  // runs() completed when each hint arrived
  std::vector<service::RollbackHint> kinds;
  std::atomic<std::size_t> progress{0};
  std::size_t resets{}, truncations{}, runs{}, run_tokens{}, full_runs{};
  std::size_t eos_at{1000}, fail_at{}, delay_us{};
  service::SamplingParams params{};
  std::size_t sampling_calls{};
  bool forks{};
  std::size_t forked_from{static_cast<std::size_t>(-1)};

 private:
  std::uint64_t capacity_;
  Rollback rollback_;
  std::size_t chunk_;
  bool sampling_;
  std::vector<std::uint64_t> pending_;
};

std::uint64_t digest(const std::vector<std::int64_t>& tokens, std::size_t length) {
  std::uint64_t value = service::history_digest_seed;
  for (std::size_t index = 0; index < length; ++index)
    value = service::history_digest_push(value, tokens[index]);
  return value;
}

service::GenerateCommand command(const char* id, std::size_t keep, std::uint64_t keep_digest,
                                 std::vector<std::int64_t> append, std::size_t max_new) {
  return {id, 0, keep, keep_digest, std::move(append), {1}, max_new};
}

struct Collector final {
  std::vector<std::int64_t> tokens;
  std::size_t prefilled_reused{static_cast<std::size_t>(-1)};
  service::GenerateObserver observer() {
    service::GenerateObserver observer;
    observer.prefilled = [this](std::size_t reused, std::size_t) { prefilled_reused = reused; };
    observer.token = [this](std::int64_t token) {
      tokens.push_back(token);
      return true;
    };
    return observer;
  }
};

// Cursor checks inspect each yield, including replay, rather than only the
// terminal result. Observers must stay attached to their own request.
struct CursorRun final {
  Collector output;
  std::size_t admitted{}, prefilled{};
  std::optional<service::GenerateResult> result;
  service::GenerateObserver observer() {
    auto observer = output.observer();
    observer.admitted = [this] { ++admitted; };
    observer.prefilled = [this](std::size_t reused, std::size_t) {
      ++prefilled;
      output.prefilled_reused = reused;
    };
    return observer;
  }
  void step(service::SessionEngine& engine, FakeSlot& slot, service::RequestCursorId id,
            std::size_t slot_index, std::size_t budget, const std::atomic_bool& cancel) {
    const auto runs = slot.runs;
    const auto tokens = output.tokens.size();
    result = engine.advance(id, {budget}, observer(), cancel);
    require(slot.runs - runs <= 1 && output.tokens.size() - tokens <= 1,
            "advance exceeded one run/output");
    if (slot.runs != runs)
      require(slot.extents.back() <= std::min(budget, slot.max_run_tokens()),
              "advance exceeded input budget");
    const std::vector<std::int64_t> history(engine.history(slot_index).begin(),
                                          engine.history(slot_index).end());
    require(history == slot.state && engine.digest(slot_index) == digest(history, history.size()),
            "yield did not preserve committed state/digest");
    if (result)
      require(result->position == history.size() && result->digest == engine.digest(slot_index) &&
                  result->completion_tokens == output.tokens.size(), "cursor result accounting differs");
  }
  void finish(service::SessionEngine& engine, FakeSlot& slot, service::RequestCursorId id,
              std::size_t slot_index, std::size_t budget, const std::atomic_bool& cancel) {
    for (std::size_t bound = 0; !result && bound < 2048; ++bound)
      step(engine, slot, id, slot_index, budget, cancel);
    require(result.has_value(), "cursor did not terminate");
  }
};

template <typename F> void rejected(F&& action) {
  bool threw = false;
  try { action(); } catch (const service::RequestRejected&) { threw = true; }
  require(threw, "cursor operation was not rejected");
}

void cursor_budget_yields() {
  for (const auto budget : {1U, 2U, 256U}) {
    FakeSlot slot(1024, true, 4);
    service::SessionEngine engine({&slot}, 128);
    std::atomic_bool cancel{false};
    auto request = command("bounded", 0, digest({}, 0), {0, 5, 6}, 3);
    const auto id = engine.begin(request);
    request.append[0] = 99;  // begin owns its copy
    require(id != 0 && slot.runs == 0 && slot.sampling_calls == 0 && slot.hints.empty(),
            "begin performed model work");
    CursorRun run;
    run.finish(engine, slot, id, 0, budget, cancel);
    require(run.admitted == 1 && run.prefilled == 1 &&
                run.output.tokens == std::vector<std::int64_t>({53, 84, 9}) &&
                slot.state == std::vector<std::int64_t>({0, 5, 6, 53, 84}) &&
                run.result->stop == service::SessionStopReason::max_new_tokens &&
                run.result->forward_steps == (3 + std::min(budget, 4U) - 1) / std::min(budget, 4U) + 2,
            "bounded generation changed frozen greedy tokens/accounting");
  }
  // Budget above 256 must not shrink the legacy model chunk.
  FakeSlot slot(2048, true, 512);
  service::SessionEngine engine({&slot}, 128);
  std::atomic_bool cancel{false};
  Collector output;
  engine.generate(command("legacy-chunk", 0, digest({}, 0), std::vector<std::int64_t>(513, 2), 1),
                  output.observer(), cancel);
  require(slot.extents == std::vector<std::size_t>({512, 1}), "legacy prefill chunk shrank");
}

// SlotModel::set_stop_rule before every run that wants a token (the prompt's
// last chunk, each pending feed, the run-ahead feed): the request's EOS ids and
// the results it may still emit, counting that run's.
void cursor_stop_rule() {
  for (const bool ahead : {false, true}) {
    FakeSlot slot(1024, true, 4);
    service::SessionEngine engine({&slot}, 128);
    std::atomic_bool cancel{false};
    auto request = command("stop-rule", 0, digest({}, 0), {0, 5, 6, 8, 9, 4}, 3);
    request.eos_ids = {1, 120};  // the fake never draws 120
    const auto id = engine.begin(request);
    Collector output;
    std::optional<service::GenerateResult> result;
    for (std::size_t bound = 0; !result && bound < 32; ++bound) {
      result = engine.advance(id, {4}, output.observer(), cancel);
      if (ahead && !result) static_cast<void>(engine.run_ahead(id));
    }
    require(result && output.tokens.size() == 3, "stop-rule request completes");
    const std::vector<std::pair<std::size_t, std::uint64_t>> expected{{3, 1}, {2, 2}, {1, 3}};
    require(slot.stop_rules == expected && slot.stop_eos == std::vector<std::int64_t>({1, 120}),
            "set_stop_rule precedes every token run with the remaining results");
  }
}

// A cancel after a run-ahead step leaves the model one feed past the committed
// history; a continuation that keeps the whole history must drop it first
// (the engine truncates to keep == history), else the prompt lands one
// position late.
void cursor_run_ahead_cancel_continue() {
  FakeSlot slot(1024, true, 4), reference(1024, true, 4);
  service::SessionEngine engine({&slot}, 128), plain({&reference}, 128);
  std::atomic_bool cancel{false};
  const auto first = command("first", 0, digest({}, 0), {0, 5, 6}, 20);
  Collector output;
  const auto id = engine.begin(first);
  std::optional<service::GenerateResult> result;
  for (std::size_t step = 0; !result && step < 64; ++step) {
    if (output.tokens.size() == 4) engine.cancel(id);
    result = engine.advance(id, {4}, output.observer(), cancel);
    if (!result) require(engine.run_ahead(id), "run-ahead runs the pending feed");
  }
  require(result && result->stop == service::SessionStopReason::cancelled &&
              slot.state.size() == engine.history(0).size() + 1,
          "the cancelled request left one run-ahead feed in the model");
  // The reference: the same committed history without a run-ahead.
  const std::vector<std::int64_t> kept(engine.history(0).begin(), engine.history(0).end());
  Collector ignored;
  plain.generate(command("replay", 0, digest({}, 0), kept, 1), ignored.observer(), cancel);
  auto next = command("next", kept.size(), engine.digest(0), {7, 8}, 3);
  auto twin = command("next", kept.size(), plain.digest(0), {7, 8}, 3);
  Collector got, want;
  engine.generate(next, got.observer(), cancel);
  // The reference engine holds the same kept prefix (its sampled token is unfed).
  plain.generate(twin, want.observer(), cancel);
  require(got.tokens == want.tokens && slot.state == reference.state &&
              std::vector<std::int64_t>(engine.history(0).begin(), engine.history(0).end()) == slot.state,
          "the continuation after a run-ahead cancel runs at the committed position");
}

void cursor_interleaved_matches_isolated() {
  FakeSlot a(128, true, 4), b(128, true, 4), isolated(128, true, 4);
  service::SessionEngine engine({&a, &b}, 128), reference({&isolated}, 128);
  std::atomic_bool cancel{false};
  const auto first = command("a", 0, digest({}, 0), {0, 5, 6}, 4);
  auto second = command("b", 0, digest({}, 0), {0, 9, 7, 8, 3}, 1);
  second.slot = 1;
  Collector expected;
  const auto expected_result = reference.generate(first, expected.observer(), cancel);
  const auto aid = engine.begin(first), bid = engine.begin(second);
  CursorRun one, two;
  for (std::size_t bound = 0; (!one.result || !two.result) && bound < 64; ++bound) {
    if (!one.result) one.step(engine, a, aid, 0, 1, cancel);
    if (!two.result) two.step(engine, b, bid, 1, 2, cancel);
  }
  require(one.result && two.result && one.output.tokens == expected.tokens && a.state == isolated.state &&
              one.result->digest == expected_result.digest && one.admitted == 1 && one.prefilled == 1 &&
              two.admitted == 1 && two.prefilled == 1 && two.result->completion_tokens == 1,
          "interleaved cursors differ from isolated generation");
}

void cursor_sampled_interleaving() {
  service::SamplingParams shared;
  FakeSlot a(128, true, 4, true), b(128, true, 4, true);
  a.shared_sampling = b.shared_sampling = &shared;
  service::SessionEngine engine({&a, &b}, 128);
  std::atomic_bool cancel{false};
  auto first = command("a", 0, digest({}, 0), {0, 5, 6}, 5), second = first;
  first.sampling = {0.5F, 0.9F, 40, 1234};
  second.sampling = {1.5F, 0.5F, 10, 98};
  second.slot = 1;
  Collector expected_a, expected_b;
  FakeSlot ia(128, true, 4, true), ib(128, true, 4, true);
  service::SessionEngine isolated_a({&ia}, 128), isolated_b({&ib}, 128);
  isolated_a.generate(first, expected_a.observer(), cancel);
  auto reference_b = second;
  reference_b.slot = 0;
  isolated_b.generate(reference_b, expected_b.observer(), cancel);
  const auto aid = engine.begin(first), bid = engine.begin(second);
  CursorRun one, two;
  for (std::size_t bound = 0; (!one.result || !two.result) && bound < 64; ++bound) {
    if (!one.result) one.step(engine, a, aid, 0, 2, cancel);
    if (!two.result) two.step(engine, b, bid, 1, 1, cancel);
  }
  require(one.result && two.result && one.output.tokens == expected_a.tokens &&
              two.output.tokens == expected_b.tokens && a.state == ia.state && b.state == ib.state &&
              one.output.tokens != two.output.tokens, "interleaving contaminated the shared sampler");
}

void legacy_preparation_capabilities_and_resume() {
  FakeSlot slot(64, true, 256);
  service::SessionEngine engine({&slot}, 128);
  std::atomic_bool cancel{false};
  CursorRun run;
  const auto id = engine.begin(command("prepared-legacy", 0, digest({}, 0), {0, 5, 6}, 2));
  require(!slot.joint_state() && slot.joint_executor() == nullptr,
          "legacy model unexpectedly advertised joint capability");
  require(!engine.advance(id, {256, true}, run.observer(), cancel) &&
              slot.state == std::vector<std::int64_t>({0, 5}) && run.admitted == 1 &&
              run.prefilled == 0 && run.output.tokens.empty() && slot.full_runs == 0 &&
              !engine.joint_authority(id), "legacy preparation consumed the draw or skipped admission");
  const auto calls = slot.runs;
  require(!engine.advance(id, {256, true}, run.observer(), cancel) && slot.runs == calls &&
              run.admitted == 1 && run.prefilled == 0, "ready preparation repeated model work");
  run.step(engine, slot, id, 0, 256, cancel);
  require(run.output.tokens.size() == 1 && run.prefilled == 1, "scalar resumed preparation incorrectly");
  const auto pending_calls = slot.runs;
  require(!engine.advance(id, {256, true}, run.observer(), cancel) && slot.runs == pending_calls &&
              run.output.tokens.size() == 1, "pending preparation consumed another draw");
  run.finish(engine, slot, id, 0, 256, cancel);
  require(run.result && run.result->stop == service::SessionStopReason::max_new_tokens &&
              run.output.tokens.size() == 2 && run.prefilled == 1 && run.admitted == 1,
          "legacy prepared terminal accounting differs");
}

void cursor_cancel_pending_output() {
  {
    FakeSlot slot(64, true, 4);
    service::SessionEngine engine({&slot}, 128);
    std::atomic_bool cancel{false};
    const auto id = engine.begin(command("cancel-before-start", 0, digest({}, 0), {0, 5, 6}, 3));
    engine.cancel(id);
    CursorRun run;
    run.finish(engine, slot, id, 0, 1, cancel);
    require(run.admitted == 1 && run.prefilled == 0 && slot.sampling_calls == 0 &&
                slot.runs == 0 && slot.hints.empty() && slot.state.empty(),
            "pre-start cancellation skipped admission or performed model work");
  }
  for (const bool external : {false, true}) {
    FakeSlot slot(64, true, 4);
    service::SessionEngine engine({&slot}, 128);
    std::atomic_bool cancel{false};
    const auto id = engine.begin(command("cancel", 0, digest({}, 0), {0, 5, 6}, 4));
    CursorRun run;
    run.step(engine, slot, id, 0, 256, cancel);
    require(!run.result && run.output.tokens == std::vector<std::int64_t>({53}) && slot.state.size() == 3,
            "cursor did not yield between output and feed");
    const auto runs = slot.runs;
    if (external) cancel = true;
    else engine.cancel(id);
    run.step(engine, slot, id, 0, 256, cancel);
    require(run.result && run.result->stop == service::SessionStopReason::cancelled &&
                run.result->completion_tokens == 1 && run.result->forward_steps == 1 && slot.runs == runs &&
                slot.state == std::vector<std::int64_t>({0, 5, 6}), "cancel fed or duplicated pending output");
  }
  // Cancellation during the last prompt run commits the chunk and suppresses prefilled/output.
  FakeSlot slot(64, true, 4);
  service::SessionEngine engine({&slot}, 128);
  std::atomic_bool cancel{false};
  slot.after_run = [&] { cancel = true; };
  CursorRun run;
  run.finish(engine, slot, engine.begin(command("during", 0, digest({}, 0), {0, 5, 6}, 3)), 0, 256, cancel);
  require(run.result->stop == service::SessionStopReason::cancelled && run.prefilled == 0 &&
              run.result->position == 3 && run.result->forward_steps == 1 && run.output.tokens.empty(),
          "cancellation discarded final prompt commitment");
  slot.after_run = {};
  cancel = false;
  // A completed decode operation commits its previously emitted feed even
  // when the model cancels; its new sampled token must never reach the sink.
  CursorRun decode;
  const auto decode_id = engine.begin(command("decode-cancel", 3, engine.digest(0), {7}, 3));
  decode.step(engine, slot, decode_id, 0, 1, cancel);
  const auto emitted = decode.output.tokens;
  slot.after_run = [&] { cancel = true; };
  decode.step(engine, slot, decode_id, 0, 1, cancel);
  require(decode.result && decode.result->position == 5 && decode.result->completion_tokens == 1 &&
              decode.output.tokens == emitted && slot.state.back() == emitted.back(),
          "decode cancellation lost commitment or emitted a new sample");
  slot.after_run = {};
  cancel = false;
  engine.recover(0);
  Collector restored;
  engine.generate(command("restore", 0, digest({}, 0), {0, 5, 6}, 1), restored.observer(), cancel);
  auto sink = run.observer();
  sink.token = [](std::int64_t) { return false; };
  auto id = engine.begin(command("sink", 3, engine.digest(0), {8}, 2));
  const auto stopped = engine.advance(id, {1}, sink, cancel);
  require(stopped && stopped->completion_tokens == 0 && stopped->position == 4 &&
              stopped->stop == service::SessionStopReason::cancelled, "sink rejection accounting differs");
  slot.eos_at = 5;
  CursorRun eos;
  eos.finish(engine, slot, engine.begin(command("eos", 4, engine.digest(0), {9}, 4)), 0, 1, cancel);
  require(eos.result->stop == service::SessionStopReason::eos && eos.output.tokens.empty() && eos.prefilled == 1,
          "EOS before first output differs");
}

void cursor_rollback_and_lost_state_replay() {
  for (const bool lost : {false, true}) {
    FakeSlot slot(128, Rollback::snapshots, 4), fresh(128, true, 4);
    service::SessionEngine engine({&slot}, 128), reference({&fresh}, 128);
    std::atomic_bool cancel{false};
    auto initial = command("first", 0, digest({}, 0), {0, 2, 3, 4, 5, 6, 7, 8, 9}, 3);
    initial.rollback_points = {3};  // odd snapshot, replay past it
    Collector ignored;
    engine.generate(initial, ignored.observer(), cancel);
    auto next = command("next", 7, digest(slot.state, 7), {20, 21, 22}, 3);
    auto prompt = std::vector<std::int64_t>(slot.state.begin(), slot.state.begin() + 7);
    prompt.insert(prompt.end(), next.append.begin(), next.append.end());
    slot.lost = lost;
    Collector expected;
    reference.generate(command("reference", 0, digest({}, 0), prompt, 3), expected.observer(), cancel);
    const auto id = engine.begin(next);
    CursorRun run;
    run.step(engine, slot, id, 0, 2, cancel);
    require(!run.result && slot.state.size() == (lost ? 2 : 5) && run.prefilled == 0,
            "history replay did not yield at the budget");
    run.finish(engine, slot, id, 0, 2, cancel);
    require(run.output.tokens == expected.tokens && slot.state == fresh.state &&
                run.result->reused == (lost ? 0 : 3) && run.admitted == 1 && run.prefilled == 1,
            "rollback/lost-state replay differs");
  }
}


void cursor_lost_state_while_yielded() {
  for (const bool pending_output : {false, true}) {
    FakeSlot slot(64, true, 4), fresh(64, true, 4);
    service::SessionEngine engine({&slot}, 128), reference({&fresh}, 128);
    std::atomic_bool cancel{false};
    const auto request = command("lost-while-waiting", 0, digest({}, 0), {0, 5, 6}, 3);
    Collector expected;
    reference.generate(request, expected.observer(), cancel);
    const auto id = engine.begin(request);
    CursorRun run;
    run.step(engine, slot, id, 0, pending_output ? 256 : 1, cancel);
    slot.lost = true;
    run.step(engine, slot, id, 0, 1, cancel);
    require(!run.result && slot.state.size() == 1 && run.output.tokens.size() == (pending_output ? 1 : 0),
            "lost state resume duplicated output or exceeded replay budget");
    run.finish(engine, slot, id, 0, 1, cancel);
    require(run.output.tokens == expected.tokens && slot.state == fresh.state &&
                run.admitted == 1 && run.prefilled == 1, "lost state while yielded changed continuation");
  }
  // Cancellation in replay exposes exactly its completed prefix, then reuse
  // can continue from that digest without fabricating the rest of the keep.
  FakeSlot slot(64, true, 4);
  service::SessionEngine engine({&slot}, 128);
  std::atomic_bool cancel{false};
  Collector first;
  engine.generate(command("first", 0, digest({}, 0), {0, 5, 6, 7, 8}, 1), first.observer(), cancel);
  auto request = command("replay-cancel", 5, engine.digest(0), {9}, 2);
  slot.lost = true;
  slot.after_run = [&] { cancel = true; };
  CursorRun run;
  run.finish(engine, slot, engine.begin(request), 0, 2, cancel);
  require(run.result->position == 2 && run.result->forward_steps == 1 && run.result->completion_tokens == 0 &&
              run.prefilled == 0 && slot.state == std::vector<std::int64_t>({0, 5}),
          "replay cancellation fabricated history");
  cancel = false;
  slot.after_run = {};
  CursorRun resumed;
  resumed.finish(engine, slot, engine.begin(command("reuse", 2, engine.digest(0), {6, 7, 8}, 1)), 0, 2, cancel);
  require(resumed.output.tokens == first.tokens, "cancelled replay slot was not reusable");
}

void cursor_fork_source_lease() {
  FakeSlot source(128, Rollback::snapshots, 4), target(128, Rollback::snapshots, 4);
  source.forks = target.forks = true;
  service::SessionEngine engine({&source, &target}, 128);
  std::atomic_bool cancel{false};
  auto first = command("source", 0, digest({}, 0), {0, 2, 3, 4, 5, 6, 7, 8, 9}, 2);
  first.rollback_points = {3};
  Collector initial;
  engine.generate(first, initial.observer(), cancel);
  const auto prefix = source.state;
  auto fork = command("fork", 7, digest(prefix, 7), {20, 21}, 3);
  fork.slot = 1;
  fork.fork_from = 0;
  const auto id = engine.begin(fork);
  rejected([&] { engine.begin(first); });
  require(source.state == prefix && target.state.empty(), "fork admission changed state");
  CursorRun run;
  run.step(engine, target, id, 1, 1, cancel);
  require(!run.result && target.state.size() == 4, "fork replay did not yield");
  // Source lease ends once both state and owned replay tokens have been captured.
  Collector replacement;
  engine.generate(command("rewrite", 0, digest({}, 0), {99, 98}, 1), replacement.observer(), cancel);
  run.finish(engine, target, id, 1, 1, cancel);
  FakeSlot fresh(128, true, 4);
  service::SessionEngine reference({&fresh}, 128);
  auto prompt = std::vector<std::int64_t>(prefix.begin(), prefix.begin() + 7);
  prompt.insert(prompt.end(), {20, 21});
  Collector expected;
  reference.generate(command("reference", 0, digest({}, 0), prompt, 3), expected.observer(), cancel);
  require(run.output.tokens == expected.tokens && target.state == fresh.state && run.result->reused == 3,
          "source mutation invalidated fork replay");
  const auto writer = engine.begin(first);
  rejected([&] { engine.begin(fork); });
  engine.cancel(writer);
  CursorRun cancelled;
  cancelled.finish(engine, source, writer, 0, 1, cancel);
  // Cancelling before capture releases both leases.
  fork.keep = 0;
  fork.keep_digest = digest({}, 0);
  const auto waiting = engine.begin(fork);
  engine.cancel(waiting);
  require(engine.advance(waiting, {1}, {}, cancel)->stop == service::SessionStopReason::cancelled,
          "waiting fork cancel differs");
  const auto freed = engine.begin(first);
  engine.cancel(freed);
  engine.advance(freed, {1}, {}, cancel);
}

// KV6: a busy source qualifies for a fork once its request is prepared (its
// truncate is done; its history only grows). The fork copies a prefix the begin
// checked, including rows the live request appended, while the source keeps
// running; both streams equal isolated runs.
void cursor_fork_live_source() {
  FakeSlot source(128, Rollback::snapshots, 4), target(128, Rollback::snapshots, 4);
  source.forks = target.forks = true;
  service::SessionEngine engine({&source, &target}, 128);
  std::atomic_bool cancel{false};
  const auto first = command("first", 0, digest({}, 0), {0, 2, 3, 4, 5, 6, 7, 8, 9}, 2);
  Collector initial;
  engine.generate(first, initial.observer(), cancel);
  const std::vector<std::int64_t> committed(engine.history(0).begin(), engine.history(0).end());
  const auto turn = command("turn", committed.size(), digest(committed, committed.size()), {11, 12, 13}, 6);
  const auto writer = engine.begin(turn);
  auto early = command("early", 7, digest(committed, 7), {20, 21}, 3);
  early.slot = 1;
  early.fork_from = 0;
  rejected([&] { engine.begin(early); });  // not prepared: its truncate may still come
  CursorRun live;
  live.step(engine, source, writer, 0, 1, cancel);
  live.step(engine, source, writer, 0, 1, cancel);
  // The source is prepared and has appended `11`: fork a prefix that includes it.
  const std::vector<std::int64_t> grown(engine.history(0).begin(), engine.history(0).end());
  require(grown.size() > committed.size(), "the live source did not append");
  auto fork = command("fork", committed.size() + 1, digest(grown, committed.size() + 1), {30, 31}, 3);
  fork.slot = 1;
  fork.fork_from = 0;
  const auto id = engine.begin(fork);
  CursorRun forked;
  forked.step(engine, target, id, 1, 1, cancel);
  live.step(engine, source, writer, 0, 1, cancel);
  forked.finish(engine, target, id, 1, 1, cancel);
  live.finish(engine, source, writer, 0, 1, cancel);
  FakeSlot fresh(128, true, 4);
  service::SessionEngine reference({&fresh}, 128);
  auto prompt = std::vector<std::int64_t>(grown.begin(), grown.begin() + static_cast<std::ptrdiff_t>(committed.size() + 1));
  prompt.insert(prompt.end(), {30, 31});
  Collector expected;
  reference.generate(command("reference", 0, digest({}, 0), prompt, 3), expected.observer(), cancel);
  require(forked.output.tokens == expected.tokens && target.state == fresh.state,
          "a live fork differs from an isolated run");
  FakeSlot alone(128, Rollback::snapshots, 4);
  service::SessionEngine solo({&alone}, 128);
  Collector solo_first, solo_turn;
  solo.generate(first, solo_first.observer(), cancel);
  solo.generate(turn, solo_turn.observer(), cancel);
  require(live.output.tokens == solo_turn.tokens && source.state == alone.state,
          "a live fork changed its source's stream");
}

void cursor_busy_slot_rejected() {
  FakeSlot slot(64, true, 4);
  service::SessionEngine engine({&slot}, 128);
  std::atomic_bool cancel{false};
  const auto request = command("a", 0, digest({}, 0), {0, 5, 6}, 3);
  const auto id = engine.begin(request);
  rejected([&] { engine.begin(request); });
  rejected([&] { engine.advance(id, {0}, {}, cancel); });
  require(slot.runs == 0 && slot.sampling_calls == 0 && engine.history(0).empty(),
          "rejection changed active cursor state");
  CursorRun run;
  run.finish(engine, slot, id, 0, 1, cancel);
  for (const auto kind : {0, 1, 2}) {
    auto invalid = request;
    if (kind == 0) invalid.append = {128};
    if (kind == 1) invalid.keep_digest = 42;
    if (kind == 2) invalid.max_new_tokens = 100;
    const auto before = slot.state;
    rejected([&] { engine.begin(invalid); });
    require(slot.state == before, "invalid admission mutated history");
  }
  const auto next = engine.begin(request);
  engine.cancel(next);
  engine.advance(next, {1}, {}, cancel);
}

void cursor_exception_recovery() {
  FakeSlot a(128, true, 4), b(128, true, 4);
  service::SessionEngine engine({&a, &b}, 128);
  std::atomic_bool cancel{false};
  const auto first = command("a", 0, digest({}, 0), {0, 5, 6}, 3);
  auto second = first;
  second.slot = 1;
  const auto aid = engine.begin(first), bid = engine.begin(second);
  a.fail_at = 1;
  bool failed = false;
  try { engine.advance(aid, {1}, {}, cancel); } catch (const std::runtime_error&) { failed = true; }
  require(failed, "injected cursor failure did not propagate");
  rejected([&] { engine.advance(aid, {1}, {}, cancel); });
  rejected([&] { engine.begin(first); });  // unknown device state requires recover
  engine.cancel(aid);
  engine.recover(0);
  a.fail_at = 0;
  CursorRun recovered, other;
  recovered.finish(engine, a, engine.begin(first), 0, 2, cancel);
  other.finish(engine, b, bid, 1, 2, cancel);
  require(recovered.output.tokens == other.output.tokens, "failure leaked a lease or changed another request");
  const auto stale = engine.begin(first);
  engine.recover(0);
  rejected([&] { engine.advance(stale, {1}, {}, cancel); });
  // Recovering a pinned source also invalidates its waiting forks.
  auto fork = second;
  fork.fork_from = 0;
  const auto fid = engine.begin(fork);
  engine.recover(0);
  rejected([&] { engine.advance(fid, {1}, {}, cancel); });
  const auto freed = engine.begin(second);
  engine.cancel(freed);
  engine.advance(freed, {1}, {}, cancel);
}


void cursor_preparation_exceptions() {
  for (const std::string operation : {"reset", "truncate", "fork", "hint", "sampling"}) {
    FakeSlot source(64, true, 4), target(64, true, 4);
    service::SessionEngine engine({&source, &target}, 128);
    std::atomic_bool cancel{false};
    const auto original = command("original", 0, digest({}, 0), {0, 5, 6, 7}, 1);
    Collector ignored;
    engine.generate(original, ignored.observer(), cancel);
    auto request = command("failure", 3, digest(source.state, 3), {9}, 2);
    auto* affected = &source;
    if (operation == "fork") {
      request.slot = 1;
      request.fork_from = 0;
      affected = &target;
    }
    if (operation == "reset") source.lost = true;
    affected->fail_operation = operation;
    const auto id = engine.begin(request);
    bool failed = false;
    try { engine.advance(id, {1}, {}, cancel); } catch (const std::runtime_error&) { failed = true; }
    require(failed, "preparation failure did not propagate");
    rejected([&] { engine.advance(id, {1}, {}, cancel); });
    auto replacement = original;
    replacement.slot = request.slot;
    rejected([&] { engine.begin(replacement); });
    affected->fail_operation.clear();
    engine.recover(request.slot);
    CursorRun run;
    run.finish(engine, *affected, engine.begin(replacement), request.slot, 2, cancel);
    require(run.result->completion_tokens == 1, "preparation exception leaked destination lease");
    if (operation == "fork") {
      const auto freed = engine.begin(original);
      engine.cancel(freed);
      engine.advance(freed, {1}, {}, cancel);
    }
  }
  // A setter can mutate a shared sampler and then throw. The interrupted
  // cursor must restore its parameters even though the switch never completed.
  service::SamplingParams shared;
  FakeSlot a(64, true, 4, true), b(64, true, 4, true), fresh(64, true, 4, true);
  a.shared_sampling = b.shared_sampling = &shared;
  service::SessionEngine engine({&a, &b}, 128), reference({&fresh}, 128);
  std::atomic_bool cancel{false};
  auto request = command("sampled", 0, digest({}, 0), {0, 5, 6}, 3);
  request.sampling = {1.0F, 0.9F, 4, 1234};
  Collector expected;
  reference.generate(request, expected.observer(), cancel);
  const auto aid = engine.begin(request);
  CursorRun run;
  run.step(engine, a, aid, 0, 1, cancel);
  auto other = request;
  other.slot = 1;
  other.sampling.seed = 88;
  b.fail_operation = "sampling";
  bool failed = false;
  try { engine.advance(engine.begin(other), {1}, {}, cancel); }
  catch (const std::runtime_error&) { failed = true; }
  require(failed, "shared sampler failure did not propagate");
  run.finish(engine, a, aid, 0, 1, cancel);
  require(run.output.tokens == expected.tokens, "failed sampling switch contaminated another cursor");
  // A failed recovery still invalidates the cursor and blocks reuse until a
  // successful reset, with no surviving source or destination lease.
  b.fail_operation = "reset";
  failed = false;
  try { engine.recover(1); } catch (const std::runtime_error&) { failed = true; }
  require(failed, "failed recovery did not propagate");
  rejected([&] { engine.begin(other); });
  b.fail_operation.clear();
  engine.recover(1);
  const auto freed = engine.begin(other);
  engine.cancel(freed);
  engine.advance(freed, {1}, {}, cancel);
}

void cursor_sampling_refusal_preserves_history() {
  FakeSlot source(64, true, 4), target(64, true, 4);
  source.forks = target.forks = true;
  service::SessionEngine engine({&source, &target}, 128);
  std::atomic_bool cancel{false};
  auto initial = command("initial", 0, digest({}, 0), {0, 5, 6}, 1);
  Collector ignored;
  engine.generate(initial, ignored.observer(), cancel);
  initial.slot = 1;
  engine.generate(initial, ignored.observer(), cancel);
  const auto source_before = source.state, target_before = target.state;
  const auto source_digest = engine.digest(0), target_digest = engine.digest(1);
  auto fork = command("fork", 3, source_digest, {7}, 2);
  fork.slot = 1;
  fork.fork_from = 0;
  target.refuse_sampling = true;
  const auto id = engine.begin(fork);
  rejected([&] { engine.begin(initial); });
  auto writer = initial;
  writer.slot = 0;
  rejected([&] { engine.begin(writer); });
  CursorRun refused;
  rejected([&] { engine.advance(id, {1}, refused.observer(), cancel); });
  require(refused.admitted == 0 && source.state == source_before && target.state == target_before &&
              engine.digest(0) == source_digest && engine.digest(1) == target_digest,
          "sampling refusal mutated source/destination history or admitted request");
  rejected([&] { engine.advance(id, {1}, {}, cancel); });
  // Both leases are freed; pressure clearing needs no recovery/reset.
  const auto source_writer = engine.begin(writer);
  engine.cancel(source_writer);
  engine.advance(source_writer, {1}, {}, cancel);
  target.refuse_sampling = false;
  CursorRun retry;
  retry.finish(engine, target, engine.begin(fork), 1, 1, cancel);
  require(retry.result->reused == 3 && retry.admitted == 1 && retry.prefilled == 1 &&
              source.state == source_before && source.resets == 0 && target.state[3] == 7,
          "sampling admission retry required recovery or lost history");

  // RequestRejected outside the non-mutating setter admission contract is
  // still an execution failure and must not remove conservative recovery.
  auto next = command("observer-failure", target.state.size(), engine.digest(1), {8}, 2);
  next.slot = 1;
  service::GenerateObserver observer;
  observer.token = [](std::int64_t) -> bool { throw service::RequestRejected("sink failed"); };
  rejected([&] { engine.generate(next, observer, cancel); });
  rejected([&] { engine.begin(initial); });
  engine.recover(1);
  const auto freed = engine.begin(initial);
  engine.cancel(freed);
  engine.advance(freed, {1}, {}, cancel);
}

void cursor_terminal_id_rejected() {
  FakeSlot slot(64, true, 4);
  service::SessionEngine engine({&slot}, 128);
  std::atomic_bool cancel{false};
  const auto request = command("a", 0, digest({}, 0), {0, 5, 6}, 1);
  const auto id = engine.begin(request);
  CursorRun run;
  run.finish(engine, slot, id, 0, 1, cancel);
  const auto next = engine.begin(request);
  require(id != next, "cursor IDs were reused");
  engine.cancel(id);
  engine.cancel(0);
  rejected([&] { engine.advance(id, {1}, {}, cancel); });
  rejected([&] { engine.advance(0, {1}, {}, cancel); });
  CursorRun other;
  other.finish(engine, slot, next, 0, 1, cancel);
  require(other.output.tokens == run.output.tokens && other.result->digest == run.result->digest,
          "stale ID affected a new cursor");
}

void engine_contract() {
  // Digest matches the Rust frontend (FNV-1a over LE u32): [1, 256].
  std::uint64_t expected = service::history_digest_seed;
  for (const unsigned byte : {1U, 0U, 0U, 0U, 0U, 1U, 0U, 0U}) {
    expected ^= byte;
    expected *= 0x100000001b3ULL;
  }
  require(digest({1, 256}, 2) == expected, "digest differs from the frontend definition");

  FakeSlot slot(64);
  slot.eos_at = 9;
  service::SessionEngine engine({&slot}, 128);
  std::atomic_bool cancel{false};

  // Cold request: scalar prefill runs every prompt token, only the last with
  // logits; decode feeds every emitted token; EOS is never fed or emitted.
  Collector first;
  auto result = engine.generate(command("a", 0, digest({}, 0), {0, 5, 6}, 16),
                                first.observer(), cancel);
  require(result.stop == service::SessionStopReason::eos && first.prefilled_reused == 0,
          "cold request stop/reuse differs");
  require(result.position == 9 && first.tokens.size() == 6 && result.completion_tokens == 6 &&
              result.forward_steps == 3 + 6 && slot.full_runs == 1 + 6,
          "cold request accounting differs");
  const std::vector<std::int64_t> history(engine.history(0).begin(), engine.history(0).end());
  require(history == slot.state && result.digest == digest(history, history.size()),
          "committed history differs from model state");

  // Next turn extends the history: no reset, full reuse.
  slot.eos_at = 20;
  Collector second;
  result = engine.generate(command("b", 9, digest(history, 9), {1, 8}, 3),
                           second.observer(), cancel);
  require(result.stop == service::SessionStopReason::max_new_tokens &&
              second.prefilled_reused == 9 && slot.resets == 0,
          "continuation reuse differs");
  // max_new_tokens: the last emitted token is not fed.
  require(result.position == 9 + 2 + 2 && second.tokens.size() == 3, "max stop accounting differs");

  // Rollback without truncation support: reset + replay the kept prefix.
  const std::vector<std::int64_t> h2(engine.history(0).begin(), engine.history(0).end());
  const auto runs_before = slot.run_tokens;
  Collector third;
  result = engine.generate(command("c", 4, digest(h2, 4), {9}, 1), third.observer(), cancel);
  require(slot.resets == 1 && third.prefilled_reused == 0 && result.reused == 0 &&
              slot.run_tokens - runs_before == 4 + 1 && result.position == 5,
          "recompute rollback differs");

  const std::vector<std::int64_t> h3(engine.history(0).begin(), engine.history(0).end());
  require(h3.size() == 5 && h3[4] == 9, "rolled-back history differs");

  // Digest mismatch is rejected before touching the model; the serve loop
  // then empties the slot.
  bool rejected = false;
  try {
    Collector ignored;
    engine.generate(command("d", 5, 42, {3}, 1), ignored.observer(), cancel);
  } catch (const service::RequestRejected&) {
    rejected = true;
  }
  require(rejected && engine.history(0).size() == 5, "digest mismatch was not rejected");

  // Capacity: keep + append + max_new - 1 <= 64.
  rejected = false;
  try {
    Collector ignored;
    engine.generate(command("e", 5, digest(h3, 5), std::vector<std::int64_t>(50, 3), 11),
                    ignored.observer(), cancel);
  } catch (const service::RequestRejected& error) {
    rejected = std::string(error.what()) == "request exceeds slot capacity";
  }
  require(rejected, "capacity overflow was not rejected");

  // Cancel before start leaves the history unchanged (prefill checks first).
  std::atomic_bool cancelled{true};
  Collector cancel_first;
  result = engine.generate(command("f", 5, digest(h3, 5), {3, 4}, 4),
                           cancel_first.observer(), cancelled);
  require(result.stop == service::SessionStopReason::cancelled && result.position == 5 &&
              cancel_first.tokens.empty(),
          "pre-start cancel differs");
}

void exact_rollback_and_chunks() {
  FakeSlot slot(64, true, 4);
  slot.eos_at = 11;
  service::SessionEngine engine({&slot}, 128);
  std::atomic_bool cancel{false};
  Collector collector;
  auto result = engine.generate(command("a", 0, digest({}, 0), {0, 2, 3, 4, 5, 6, 7}, 8),
                                collector.observer(), cancel);
  // 7 prompt tokens in chunks of 4: two runs, only the last with logits.
  require(result.position == 11 && slot.runs == 2 + 4 && slot.full_runs == 1 + 4,
          "chunked prefill differs");
  const std::vector<std::int64_t> history(engine.history(0).begin(), engine.history(0).end());
  Collector retry;
  result = engine.generate(command("b", 6, digest(history, 6), {7}, 1), retry.observer(), cancel);
  require(slot.truncations == 1 && slot.resets == 0 && result.reused == 6 &&
              retry.prefilled_reused == 6,
          "exact truncation differs");
}

// A model that snapshots at the engine's rollback hints (the V4 target keeps
// checkpoints of its window ring and compressor tails): a rollback into a
// completion restores the snapshot before the final prompt token and the
// engine replays the kept tokens above it; the result equals a fresh run.
void snapshot_rollback_replays_above_the_snapshot() {
  FakeSlot slot(256, Rollback::snapshots, 4);
  service::SessionEngine engine({&slot}, 128);
  std::atomic_bool cancel{false};
  const std::vector<std::int64_t> prompt{0, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  Collector first;
  auto result = engine.generate(command("a", 0, digest({}, 0), prompt, 6), first.observer(), cancel);
  require(result.position == 15 && slot.hints == std::vector<std::uint64_t>{9} &&
              slot.snapshots.size() == 1 && slot.snapshots[0].size() == 9,
          "rollback hint before the final prompt token differs");
  const std::vector<std::int64_t> h1(engine.history(0).begin(), engine.history(0).end());

  // Rollback into the completion (a stop sequence cut it): keep 12.
  auto runs_before = slot.run_tokens;
  Collector second;
  result = engine.generate(command("b", 12, digest(h1, 12), {50, 51}, 4), second.observer(), cancel);
  require(slot.truncations == 1 && slot.resets == 0 && result.reused == 9 &&
              second.prefilled_reused == 9 && result.forward_steps == 1 + 1 + 3 &&
              slot.run_tokens - runs_before == 3 + 2 + 3,
          "snapshot rollback replay differs");
  require(slot.hints.back() == 13 && slot.snapshots.size() == 2 &&
              slot.snapshots[1].size() == 13,
          "rollback hint after a rollback differs");
  const std::vector<std::int64_t> h2(engine.history(0).begin(), engine.history(0).end());
  require(h2 == slot.state && result.digest == digest(h2, h2.size()),
          "history after a snapshot rollback differs from the model state");

  // Fresh reference: the same kept prefix and suffix from an empty model.
  FakeSlot fresh_slot(256, Rollback::recompute, 4);
  service::SessionEngine fresh({&fresh_slot}, 128);
  std::vector<std::int64_t> full(h1.begin(), h1.begin() + 12);
  full.insert(full.end(), {50, 51});
  Collector scratch;
  fresh.generate(command("c", 0, digest({}, 0), full, 4), scratch.observer(), cancel);
  require(scratch.tokens == second.tokens &&
              std::vector<std::int64_t>(fresh.history(0).begin(), fresh.history(0).end()) == h2,
          "snapshot rollback differs from a fresh run");

  // Retry of the same prompt: keep = prompt - 1 = the snapshot, no replay.
  runs_before = slot.run_tokens;
  Collector retry;
  result = engine.generate(command("d", 13, digest(h2, 13), {51}, 2), retry.observer(), cancel);
  require(slot.truncations == 2 && result.reused == 13 && slot.run_tokens - runs_before == 1 + 1 &&
              retry.tokens.front() == second.tokens.front(),
          "retry at the snapshot differs");

  // Below every snapshot: reset and replay the whole kept prefix.
  const std::vector<std::int64_t> h3(engine.history(0).begin(), engine.history(0).end());
  runs_before = slot.run_tokens;
  Collector deep;
  result = engine.generate(command("e", 5, digest(h3, 5), {70}, 1), deep.observer(), cancel);
  require(slot.resets == 1 && result.reused == 0 && slot.run_tokens - runs_before == 5 + 1,
          "rollback below every snapshot differs");

  // A model that claims more than the kept prefix is refused.
  class Liar final : public service::SlotModel {
   public:
    std::uint64_t max_positions() const override { return 64; }
    void reset() override { length = 0; }
    std::uint64_t truncate(std::uint64_t position) override { return position + 1; }
    std::int64_t run(std::span<const std::int64_t> tokens, bool) override {
      length += tokens.size();
      return 9;
    }
    std::size_t length{};
  } liar;
  service::SessionEngine lying({&liar}, 128);
  Collector ignored;
  lying.generate(command("f", 0, digest({}, 0), {0, 2, 3}, 2), ignored.observer(), cancel);
  const std::vector<std::int64_t> h4(lying.history(0).begin(), lying.history(0).end());
  bool refused = false;
  try {
    lying.generate(command("g", 2, digest(h4, 2), {5}, 1), ignored.observer(), cancel);
  } catch (const std::runtime_error& error) {
    refused = std::string(error.what()) == "model rollback exceeds the kept prefix";
  }
  require(refused, "a rollback beyond the kept prefix was accepted");
}

// Two slots (main + small auxiliary): histories, capacity checks and the
// advertised capabilities are per slot; a request on one slot never touches
// the other.
void two_slots_keep_independent_histories() {
  FakeSlot main_slot(256, Rollback::snapshots, 4);
  FakeSlot aux_slot(16, Rollback::snapshots, 4);
  service::SessionEngine engine({&main_slot, &aux_slot}, 128);
  std::atomic_bool cancel{false};
  Collector main_first;
  engine.generate(command("m1", 0, digest({}, 0), {0, 2, 3, 4, 5, 6}, 4), main_first.observer(), cancel);
  const std::vector<std::int64_t> main_history(engine.history(0).begin(), engine.history(0).end());
  auto aux = command("x1", 0, digest({}, 0), {0, 9, 9}, 3);
  aux.slot = 1;
  Collector aux_first;
  engine.generate(aux, aux_first.observer(), cancel);
  require(std::vector<std::int64_t>(engine.history(0).begin(), engine.history(0).end()) ==
                  main_history &&
              main_slot.state == main_history && engine.history(1).size() == 5 &&
              aux_slot.state.size() == 5,
          "an auxiliary request touched the main slot");
  bool rejected = false;
  auto too_long = command("x2", 0, digest({}, 0), std::vector<std::int64_t>(15, 3), 4);
  too_long.slot = 1;
  try {
    Collector ignored;
    engine.generate(too_long, ignored.observer(), cancel);
  } catch (const service::RequestRejected& error) {
    rejected = std::string(error.what()) == "request exceeds slot capacity";
  }
  require(rejected && engine.history(1).size() == 5, "auxiliary capacity was not enforced");
  // The main conversation continues with full reuse.
  Collector main_next;
  const auto result = engine.generate(
      command("m2", main_history.size(), digest(main_history, main_history.size()),
              {main_first.tokens.back(), 7}, 2),
      main_next.observer(), cancel);
  require(result.reused == main_history.size() && main_slot.truncations == 0 &&
              main_slot.resets == 0,
          "main continuation after an auxiliary request lost reuse");
  FakeSlot a(256, Rollback::snapshots, 4), b(16, Rollback::snapshots, 4);
  service::SessionEngine two({&a, &b}, 128);
  std::istringstream input("");
  std::ostringstream output;
  service::serve_session_stdio(two, {"fixture/model", 128, {256, 16}, true, 4}, input, output);
  const auto text = output.str();
  const auto ready = mirage::detail::parse_strict_json(text.substr(0, text.find('\n')));
  require(ready.at("slots").size() == 2 && ready.at("slots").at(0).at("max_positions") == 256 &&
              ready.at("slots").at(1).at("max_positions") == 16 &&
              ready.at("rollback") == "exact" && ready.at("prefill_chunk") == 4,
          "two-slot readiness differs");
}

// A slot whose state the target lost (another slot's failure reset shared
// device state) is recomputed from the engine's committed history.
void lost_state_is_recomputed() {
  FakeSlot slot(64, Rollback::snapshots, 4);
  service::SessionEngine engine({&slot}, 128);
  std::atomic_bool cancel{false};
  Collector first;
  engine.generate(command("a", 0, digest({}, 0), {0, 2, 3, 4, 5}, 3), first.observer(), cancel);
  const std::vector<std::int64_t> history(engine.history(0).begin(), engine.history(0).end());
  slot.state.assign(slot.state.size(), 0);  // the device state is gone
  slot.lost = true;
  const auto runs_before = slot.run_tokens;
  Collector next;
  const auto result = engine.generate(
      command("b", history.size(), digest(history, history.size()), {first.tokens.back(), 9}, 2),
      next.observer(), cancel);
  require(!slot.lost && slot.resets == 1 && result.reused == 0 &&
              slot.run_tokens - runs_before == history.size() + 2 + 1,
          "lost state was not recomputed");
  FakeSlot fresh_slot(64, Rollback::recompute, 4);
  service::SessionEngine fresh({&fresh_slot}, 128);
  std::vector<std::int64_t> full(history);
  full.insert(full.end(), {first.tokens.back(), 9});
  Collector scratch;
  fresh.generate(command("c", 0, digest({}, 0), full, 2), scratch.observer(), cancel);
  require(scratch.tokens == next.tokens, "recomputed lost state differs from a fresh run");
}

// K1c: a Begin that restores below a shared-prefix boundary (to 0 after the
// bank lost its checkpoints, or after a truncate finds none at or below keep)
// names the boundary before the replay runs, so the replay checkpoints it and
// the next divergence restores there instead of to 0. Output bits are those of
// a fresh run.
void rollback_points_are_marked_before_the_replay() {
  for (const bool lost : {false, true}) {
    FakeSlot slot(256, Rollback::snapshots, 4);
    service::SessionEngine engine({&slot}, 128);
    std::atomic_bool cancel{false};
    std::vector<std::int64_t> prompt{0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 20, 21, 22, 23, 24, 25, 26, 27};
    auto first = command("a", 0, digest({}, 0), prompt, 2);
    if (lost) first.rollback_points = {12};
    Collector one;
    engine.generate(first, one.observer(), cancel);
    const std::vector<std::int64_t> history(engine.history(0).begin(), engine.history(0).end());
    // lost: the device state (and every checkpoint) is gone; else the second
    // request diverges at 15, above the system boundary 12, and the only
    // checkpoint (the turn point 19) lies above it: both restore to 0.
    const std::size_t keep = lost ? history.size() : 15;
    if (lost) slot.lost = true;
    const auto hints_before = slot.hints.size();
    const auto runs_before = slot.runs;
    auto second = command("b", keep, digest(history, keep), {40, 41, 42}, 2);
    second.rollback_points = {12};
    Collector two;
    const auto result = engine.generate(second, two.observer(), cancel);
    require(result.reused == 0, "the second request did not restore to 0");
    require(slot.hints.size() == hints_before + 2 && slot.hints[hints_before] == 12 &&
                slot.kinds[hints_before] == service::RollbackHint::shared_prefix &&
                slot.hint_runs[hints_before] == runs_before && slot.hint_runs[hints_before + 1] == runs_before,
            "rollback points were not marked before the replay");
    require(std::any_of(slot.snapshots.begin(), slot.snapshots.end(),
                        [](const auto& item) { return item.size() == 12; }),
            "the replay did not checkpoint the shared prefix");
    std::vector<std::int64_t> second_prompt(history.begin(), history.begin() + static_cast<std::ptrdiff_t>(keep));
    second_prompt.insert(second_prompt.end(), {40, 41, 42});
    FakeSlot fresh_slot(256, Rollback::recompute, 4);
    service::SessionEngine fresh({&fresh_slot}, 128);
    Collector scratch;
    fresh.generate(command("c", 0, digest({}, 0), second_prompt, 2), scratch.observer(), cancel);
    require(scratch.tokens == two.tokens, "replay with early hints differs from a fresh run");
    // The next conversation diverging at 13 restores the system boundary.
    const std::vector<std::int64_t> after(engine.history(0).begin(), engine.history(0).end());
    Collector three;
    const auto third = engine.generate(command("d", 13, digest(after, 13), {77, 78}, 2), three.observer(), cancel);
    require(third.reused == 12, "a later divergence did not restore the shared-prefix checkpoint");
  }
}

void model_failure_is_recovered_by_the_serve_loop() {
  FakeSlot slot(64);
  slot.fail_at = 3;
  service::SessionEngine engine({&slot}, 128);
  std::istringstream input(
      "{\"schema_version\":2,\"op\":\"generate\",\"request_id\":\"x\",\"slot\":0,\"keep\":0,"
      "\"keep_digest\":\"cbf29ce484222325\",\"append\":[0,5,6,7],\"eos_ids\":[1],\"max_new_tokens\":4}\n");
  std::ostringstream output;
  service::serve_session_stdio(engine, {"fixture/model", 128, {64}, false, 1}, input, output);
  std::istringstream lines(output.str());
  std::vector<nlohmann::json> events;
  std::string line;
  while (std::getline(lines, line)) events.push_back(mirage::detail::parse_strict_json(line));
  require(events.size() == 2 && events[1].at("event") == "error" &&
              events[1].at("message") == "injected device failure" &&
              engine.history(0).empty() && slot.resets == 1,
          "model failure recovery differs");
}

void stdio_transcript() {
  FakeSlot slot(64);
  slot.eos_at = 6;
  slot.delay_us = 200;
  service::SessionEngine engine({&slot}, 128);
  // r1: cold; r2: bad digest; r3: out of vocabulary; r4: long decode that the
  // following cancel line stops; r5: continuation after the cancel.
  std::string requests =
      "{\"schema_version\":2,\"op\":\"generate\",\"request_id\":\"r1\",\"slot\":0,\"keep\":0,"
      "\"keep_digest\":\"cbf29ce484222325\",\"append\":[0,5,6],\"eos_ids\":[1],\"max_new_tokens\":8}\n"
      "{\"schema_version\":2,\"op\":\"generate\",\"request_id\":\"r2\",\"slot\":0,\"keep\":1,"
      "\"keep_digest\":\"0000000000000000\",\"append\":[3],\"eos_ids\":[1],\"max_new_tokens\":8}\n"
      "{\"schema_version\":2,\"op\":\"generate\",\"request_id\":\"r3\",\"slot\":0,\"keep\":0,"
      "\"keep_digest\":\"cbf29ce484222325\",\"append\":[500],\"eos_ids\":[1],\"max_new_tokens\":8}\n"
      "not json\n";
  std::istringstream input(requests);
  std::ostringstream output;
  service::serve_session_stdio(engine, {"fixture/model", 128, {64}, false, 1}, input, output);
  std::istringstream lines(output.str());
  std::vector<nlohmann::json> events;
  std::string line;
  while (std::getline(lines, line)) events.push_back(mirage::detail::parse_strict_json(line));
  require(!events.empty() && events[0].at("event") == "backend_ready" &&
              events[0].at("schema_version") == 2 &&
              events[0].at("slots").at(0).at("max_positions") == 64 &&
              events[0].at("rollback") == "recompute",
          "readiness differs");
  std::size_t tokens = 0;
  std::vector<std::string> terminal;
  for (const auto& event : events) {
    const auto kind = event.at("event").get<std::string>();
    if (kind == "token") ++tokens;
    if (kind == "done" || kind == "error")
      terminal.push_back(event.value("request_id", std::string()) + ":" + kind);
    if (kind == "done") {
      require(event.at("stop_reason") == "eos" && event.at("position") == 6 &&
                  event.at("digest").get<std::string>().size() == 16,
              "done event differs");
    }
  }
  require(tokens == 3, "transcript token count differs");
  require(terminal == std::vector<std::string>({"r1:done", "r2:error", "r3:error", ":error"}),
          "transcript terminal events differ");
  // Rejection precedes mutation and preserves r1's committed history.
  require(engine.history(0).size() == 6 && slot.state.size() == 6 && slot.resets == 0,
          "rejected request changed the existing slot");
}

std::vector<nlohmann::json> serve(service::SessionEngine& engine, const std::string& requests) {
  std::istringstream input(requests);
  std::ostringstream output;
  service::serve_session_stdio(engine, {"fixture/model", 128, {64}, false, 1}, input, output);
  std::istringstream lines(output.str());
  std::vector<nlohmann::json> events;
  std::string line;
  while (std::getline(lines, line)) events.push_back(mirage::detail::parse_strict_json(line));
  return events;
}

// Optional per-request statistics: begin after admission of each request, a JSON object
// on `done` only; malformed or non-object statistics are dropped.
void request_statistics_ride_on_done() {
  FakeSlot slot(64);
  slot.eos_at = 6;
  service::SessionEngine engine({&slot}, 128);
  std::size_t begins = 0, ends = 0;
  std::string ids;
  service::SessionBackendInfo info{"fixture/model", 128, {64}, false, 1};
  info.request_begin = [&](std::string_view id) {
    ++begins;
    ids += id;
  };
  info.request_stats = [&](std::string_view id) -> std::string {
    ++ends;
    ids += id;
    if (ends == 2) return "{not json";
    if (ends == 3) return "[1,2]";
    return "{\"expert_store\":{\"request\":[{\"decode\":{\"misses\":" + std::to_string(ends) +
           "}},null]}}";
  };
  const auto line = [](const char* id, std::size_t keep, const char* digest, const char* append) {
    return std::string(R"({"schema_version":2,"op":"generate","request_id":")") + id +
           R"(","slot":0,"keep":)" + std::to_string(keep) + R"(,"keep_digest":")" + digest +
           R"(","append":)" + append + R"(,"eos_ids":[1],"max_new_tokens":4})" + "\n";
  };
  std::istringstream input(line("a", 0, "cbf29ce484222325", "[0,5,6]") +
                           line("b", 0, "cbf29ce484222325", "[0,5,6]") +
                           line("c", 0, "cbf29ce484222325", "[0,5,6]") +
                           line("bad", 1, "0000000000000000", "[3]") +
                           line("d", 0, "cbf29ce484222325", "[0,5,6]"));
  std::ostringstream output;
  service::serve_session_stdio(engine, info, input, output);
  std::istringstream lines(output.str());
  std::vector<nlohmann::json> terminal;
  std::string text;
  while (std::getline(lines, text)) {
    auto event = mirage::detail::parse_strict_json(text);
    if (event.at("event") == "done" || event.at("event") == "error") terminal.push_back(event);
  }
  require(terminal.size() == 5 && begins == 4 && ends == 4 && ids == "aabbccdd",
          "statistics hooks ran differently");
  require(terminal[0].at("stats").at("expert_store").at("request").at(0).at("decode").at("misses") == 1 &&
              terminal[0].at("stats").at("expert_store").at("request").at(1).is_null(),
          "statistics did not ride on done");
  require(!terminal[1].contains("stats") && !terminal[2].contains("stats"),
          "malformed or non-object statistics were sent");
  require(terminal[3].at("event") == "error" && !terminal[3].contains("stats"),
          "a failed request carried statistics");
  require(terminal[4].at("stats").at("expert_store").at("request").at(0).at("decode").at("misses") == 4,
          "statistics after an error differ");
}

void cancelled_request_statistics_are_balanced() {
  FakeSlot slot(64, true, 4);
  service::SessionEngine engine({&slot}, 128);
  std::vector<std::string> hooks;
  service::SessionBackendInfo info{"fixture/model", 128, {64}, false, 4};
  info.watch_request = [](std::atomic_bool* flag) { if (flag) *flag = true; };
  info.request_begin = [&](std::string_view id) { hooks.push_back("begin:" + std::string(id)); };
  info.request_stats = [&](std::string_view id) {
    hooks.push_back("stats:" + std::string(id));
    return std::string(R"({"cancelled_before_work":true})");
  };
  std::istringstream input(
      R"({"schema_version":2,"op":"generate","request_id":"pre-cancel","slot":0,"keep":0,)"
      R"("keep_digest":"cbf29ce484222325","append":[0,5,6],"eos_ids":[1],"max_new_tokens":3})" "\n");
  std::ostringstream output;
  service::serve_session_stdio(engine, info, input, output);
  std::istringstream lines(output.str());
  std::vector<nlohmann::json> events;
  std::string line;
  while (std::getline(lines, line)) events.push_back(mirage::detail::parse_strict_json(line));
  require(hooks == std::vector<std::string>({"begin:pre-cancel", "stats:pre-cancel"}) &&
              events.size() == 2 && events.back().at("event") == "done" &&
              events.back().at("stop_reason") == "cancelled" &&
              events.back().at("stats").at("cancelled_before_work") == true &&
              events.back().at("completion_tokens") == 0 && events.back().at("forward_steps") == 0 &&
              slot.sampling_calls == 0 && slot.runs == 0 && slot.resets == 0 && slot.hints.empty(),
          "pre-cancelled request statistics were unbalanced or performed model work");
}

void sampling_refusal_retries_over_stdio() {
  FakeSlot slot(64, true, 4);
  service::SessionEngine engine({&slot}, 128);
  std::atomic_bool cancel{false};
  Collector initial;
  engine.generate(command("initial", 0, digest({}, 0), {0, 5, 6}, 1), initial.observer(), cancel);
  const auto before = slot.state;
  const auto kept_digest = engine.digest(0);
  std::ostringstream hex;
  hex << std::hex << kept_digest;
  const auto line = [&](const char* id) {
    return std::string(R"({"schema_version":2,"op":"generate","request_id":")") + id +
        R"(","slot":0,"keep":3,"keep_digest":")" + hex.str() +
        R"(","append":[7],"eos_ids":[1],"max_new_tokens":1})" "\n";
  };
  service::SessionBackendInfo info{"fixture/model", 128, {64}, true, 4};
  std::size_t starts{}, admissions{}, stats{};
  info.watch_request = [&](std::atomic_bool* flag) {
    if (!flag) return;
    slot.refuse_sampling = starts++ == 0;
    require(slot.state == before && engine.digest(0) == kept_digest,
            "stdio admission refusal changed established history");
  };
  info.request_begin = [&](std::string_view) { ++admissions; };
  info.request_stats = [&](std::string_view) { ++stats; return std::string("{}"); };
  std::istringstream input(line("refused") + line("retry"));
  std::ostringstream output;
  service::serve_session_stdio(engine, info, input, output);
  std::istringstream lines(output.str());
  std::vector<std::string> terminal;
  std::string text;
  while (std::getline(lines, text)) {
    const auto event = mirage::detail::parse_strict_json(text);
    const auto kind = event.at("event").get<std::string>();
    if (kind == "error" || kind == "done") terminal.push_back(event.at("request_id").get<std::string>() + ":" + kind);
    if (kind == "done") require(event.at("reused") == 3, "stdio retry did not reuse its history");
  }
  require(terminal == std::vector<std::string>({"refused:error", "retry:done"}) && admissions == 1 && stats == 1 &&
              slot.resets == 0 && slot.state == std::vector<std::int64_t>({0, 5, 6, 7}),
          "transient stdio admission refusal permanently blocked the slot");
}

std::string generate_line(const char* id, const char* extra) {
  return std::string(R"({"schema_version":2,"op":"generate","request_id":")") + id +
         R"(","slot":0,"keep":0,"keep_digest":"cbf29ce484222325","append":[0,5,6],)"
         R"("eos_ids":[1],"max_new_tokens":4)" + extra + "}\n";
}

// Protocol v2 "sampling": capability, parsing/validation, the parameters that
// reach the model, the echo in `done`, and rejection by a greedy-only model.
void sampling_fields() {
  {
    FakeSlot slot(64, false, 1, true);
    service::SessionEngine engine({&slot}, 128);
    const auto events = serve(
        engine,
        generate_line("s1", R"(,"sampling":{"temperature":1,"top_p":0.95,"top_k":40,)"
                            R"("seed":18446744073709551615})") +
            generate_line("s2", "") +
            generate_line("bad-p", R"(,"sampling":{"temperature":1,"top_p":0})") +
            generate_line("bad-t", R"(,"sampling":{"temperature":-1})") +
            generate_line("bad-key", R"(,"sampling":{"temperature":1,"min_p":0.1})") +
            generate_line("bad-shape", R"(,"sampling":[1])") +
            generate_line("no-t", R"(,"sampling":{"top_p":0.5})") +
            generate_line("s3", R"(,"sampling":{"temperature":0.5})"));
    require(events.at(0).at("event") == "backend_ready" && events.at(0).at("sampling") == true,
            "sampling capability differs");
    std::vector<std::string> terminal;
    for (const auto& event : events) {
      const auto kind = event.at("event").get<std::string>();
      if (kind != "done" && kind != "error") continue;
      const auto id = event.at("request_id").get<std::string>();
      terminal.push_back(id + ":" + kind);
      if (id == "s1") {
        const auto& echo = event.at("sampling");
        require(echo.at("temperature") == 1.0 &&
                    static_cast<float>(echo.at("top_p").get<double>()) == 0.95F &&
                    echo.at("top_k") == 40 &&
                    echo.at("seed").get<std::uint64_t>() == 18446744073709551615ULL,
                "sampling echo differs");
      }
      if (id == "s2") require(!event.contains("sampling"), "greedy request echoed sampling");
      if (id == "s3")
        require(event.at("sampling").at("top_p") == 1.0 &&
                    event.at("sampling").at("top_k") == 0 && event.at("sampling").at("seed") == 0,
                "sampling defaults differ");
    }
    require(terminal == std::vector<std::string>({"s1:done", "s2:done", "bad-p:error",
                                                  "bad-t:error", "bad-key:error",
                                                  "bad-shape:error", "no-t:error", "s3:done"}),
            "sampling transcript differs");
    // The last accepted request's parameters reached the model.
    require(slot.params == service::SamplingParams{0.5F, 1.0F, 0, 0} && slot.sampling_calls == 3,
            "sampling parameters did not reach the model");
  }
  {
    // Continuing a sampled history draws what a fresh run of the same prompt draws.
    FakeSlot slot(64, false, 1, true);
    service::SessionEngine engine({&slot}, 128);
    std::atomic_bool cancel{false};
    auto sampled = command("a", 0, digest({}, 0), {0, 5, 6}, 3);
    sampled.sampling = {1.0F, 0.9F, 0, 1234};
    Collector first;
    engine.generate(sampled, first.observer(), cancel);
    const std::vector<std::int64_t> h1(engine.history(0).begin(), engine.history(0).end());
    std::vector<std::int64_t> extended = h1;
    extended.push_back(first.tokens.back());
    extended.push_back(9);
    auto next = command("b", h1.size(), digest(h1, h1.size()), {first.tokens.back(), 9}, 3);
    next.sampling = sampled.sampling;
    Collector continued;
    engine.generate(next, continued.observer(), cancel);
    FakeSlot fresh_slot(64, false, 1, true);
    service::SessionEngine fresh_engine({&fresh_slot}, 128);
    auto fresh = command("c", 0, digest({}, 0), extended, 3);
    fresh.sampling = sampled.sampling;
    Collector scratch;
    fresh_engine.generate(fresh, scratch.observer(), cancel);
    require(!continued.tokens.empty() && continued.tokens == scratch.tokens,
            "continued sampling differs from a fresh run");
  }
  {
    // A greedy-only model rejects sampling but serves greedy requests.
    FakeSlot slot(64);
    service::SessionEngine engine({&slot}, 128);
    const auto events = serve(engine, generate_line("x", R"(,"sampling":{"temperature":1})") +
                                          generate_line("y", R"(,"sampling":{"temperature":0})"));
    require(events.at(0).at("sampling") == false && events.size() >= 3 &&
                events.at(1).at("event") == "error" &&
                events.at(1).at("message") == "sampling is not supported by this model" &&
                events.back().at("event") == "done",
            "greedy-only sampling rejection differs");
  }
}

// Frontend rollback points (protocol v2 "rollback_points"): the shared prefix
// of a conversation (system/tools block, first user message) gets its own
// snapshot, so a new conversation sharing that prefix restores it instead of
// recomputing from zero; the points travel over stdio and bad ones are refused.
void shared_prefix_points_survive_a_new_conversation() {
  FakeSlot slot(256, Rollback::snapshots, 4);
  service::SessionEngine engine({&slot}, 128);
  std::atomic_bool cancel{false};
  std::vector<std::int64_t> shared{0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};  // "system + tools"
  auto first_prompt = shared;
  first_prompt.insert(first_prompt.end(), {20, 21, 22, 23});
  auto first = command("a", 0, digest({}, 0), first_prompt, 4);
  first.rollback_points = {12, 14, 999};  // system end, first-user end, outside the prompt
  Collector one;
  engine.generate(first, one.observer(), cancel);
  require(slot.hints == std::vector<std::uint64_t>({12, 14, 15}) &&
              slot.kinds == std::vector<service::RollbackHint>({service::RollbackHint::shared_prefix,
                                                                service::RollbackHint::shared_prefix,
                                                                service::RollbackHint::turn}),
          "rollback points did not reach the model in order");
  require(slot.snapshots.size() == 3 && slot.snapshots[0].size() == 12 &&
              slot.snapshots[1].size() == 14 && slot.snapshots[2].size() == 15,
          "shared-prefix snapshots differ");
  // A new conversation sharing only the "system" prefix and two more tokens:
  // restored at 12, two replayed, then its own suffix.
  const std::vector<std::int64_t> history(engine.history(0).begin(), engine.history(0).end());
  std::vector<std::int64_t> second_prompt(history.begin(), history.begin() + 14);
  second_prompt.insert(second_prompt.end(), {40, 41, 42});
  second_prompt[13] = 77;  // diverge inside the first user message
  const auto runs_before = slot.run_tokens;
  Collector two;
  auto second = command("b", 13, digest(history, 13), {77, 40, 41, 42}, 3);
  second.rollback_points = {12, 14};
  const auto result = engine.generate(second, two.observer(), cancel);
  require(result.reused == 12 && slot.run_tokens - runs_before == 1 + 4 + 2,
          "a new conversation did not restore the shared-prefix snapshot");
  FakeSlot fresh_slot(256, Rollback::recompute, 4);
  service::SessionEngine fresh({&fresh_slot}, 128);
  Collector scratch;
  fresh.generate(command("c", 0, digest({}, 0), second_prompt, 3), scratch.observer(), cancel);
  require(scratch.tokens == two.tokens, "shared-prefix restore differs from a fresh run");

  // Over stdio: capability, forwarding, validation.
  FakeSlot wire_slot(64, Rollback::snapshots, 4);
  service::SessionEngine wire({&wire_slot}, 128);
  const auto events = serve(
      wire, generate_line("p1", R"(,"rollback_points":[1,2])") +
                generate_line("p2", R"(,"rollback_points":[-1])") +
                generate_line("p3", R"(,"rollback_points":7)") +
                generate_line("p4", R"(,"rollback_points":[1],"sampling":{"temperature":0})"));
  require(events.at(0).at("rollback_points") == true, "rollback_points capability differs");
  std::vector<std::string> terminal;
  for (const auto& event : events) {
    const auto kind = event.at("event").get<std::string>();
    if (kind == "done" || kind == "error")
      terminal.push_back(event.at("request_id").get<std::string>() + ":" + kind);
  }
  require(terminal == std::vector<std::string>({"p1:done", "p2:error", "p3:error", "p4:done"}),
          "rollback_points transcript differs");
  require(wire_slot.hints.size() >= 3 && wire_slot.hints[0] == 1 && wire_slot.hints[1] == 2,
          "rollback_points did not reach the model over stdio");
}

void cancel_over_stdio() {
  FakeSlot slot(4096);
  slot.eos_at = 100000;
  slot.delay_us = 2000;
  service::SessionEngine engine({&slot}, 128);
  // A pipe-like stream: the cancel line becomes readable only after tokens
  // have been produced, so the cancel lands mid-decode.
  struct Gate final : std::streambuf {
    std::string first, second;
    const std::atomic<std::size_t>* progress{};
    bool served_first{}, served_second{};
    int underflow() override {
      if (!served_first) {
        served_first = true;
        setg(first.data(), first.data(), first.data() + first.size());
        return traits_type::to_int_type(*gptr());
      }
      if (!served_second) {
        while (progress->load(std::memory_order_acquire) < 8)
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        served_second = true;
        setg(second.data(), second.data(), second.data() + second.size());
        return traits_type::to_int_type(*gptr());
      }
      return traits_type::eof();
    }
  } gate;
  gate.first =
      "{\"schema_version\":2,\"op\":\"generate\",\"request_id\":\"long\",\"slot\":0,\"keep\":0,"
      "\"keep_digest\":\"cbf29ce484222325\",\"append\":[0,5],\"eos_ids\":[1],\"max_new_tokens\":3000}\n";
  gate.second = "{\"schema_version\":2,\"op\":\"cancel\",\"request_id\":\"long\"}\n";
  gate.progress = &slot.progress;
  std::istream input(&gate);
  std::ostringstream output;
  service::serve_session_stdio(engine, {"fixture/model", 128, {4096}, false, 1}, input, output);
  const auto text = output.str();
  require(text.find("\"stop_reason\":\"cancelled\"") != std::string::npos,
          "cancel did not stop the decode");
  require(engine.history(0).size() < 100, "cancel arrived too late");
}
}  // namespace

// fork_from: a slot starts from another slot's state (the source's snapshot at
// or below `keep`, the engine replaying the source's history above it), then
// continues exactly like a fresh run; the source keeps its history; a lost
// source is recomputed; refusals leave every slot as it was.
void fork_starts_a_slot_from_another_slots_state() {
  FakeSlot a(256, Rollback::snapshots, 4), b(64, Rollback::snapshots, 4), c(64, Rollback::snapshots, 4);
  a.forks = b.forks = c.forks = true;
  service::SessionEngine engine({&a, &b, &c}, 128);
  std::atomic_bool cancel{false};
  // Source (slot 0): a shared prefix of 10 tokens (a rollback point) and more.
  const std::vector<std::int64_t> prompt{0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
  auto first = command("m1", 0, digest({}, 0), prompt, 4);
  first.rollback_points = {10};
  Collector source_run;
  engine.generate(first, source_run.observer(), cancel);
  const std::vector<std::int64_t> source(engine.history(0).begin(), engine.history(0).end());
  // Fork slot 1 from slot 0 keeping 11 tokens: the source's snapshots are at
  // 10 (the rollback point) and 12 (its turn point), so 10 and a replay of 1.
  auto forked = command("f1", 11, digest(source, 11), {40, 41, 42}, 4);
  forked.slot = 1;
  forked.fork_from = 0;
  Collector fork_run;
  const auto result = engine.generate(forked, fork_run.observer(), cancel);
  require(result.reused == 10 && b.forked_from == 10 && fork_run.prefilled_reused == 10,
          "a fork restores the source's snapshot at or below keep");
  // The same prompt from scratch on slot 2 decodes the same tokens.
  std::vector<std::int64_t> full(source.begin(), source.begin() + 11);
  full.insert(full.end(), {40, 41, 42});
  auto fresh = command("c1", 0, digest({}, 0), full, 4);
  fresh.slot = 2;
  Collector fresh_run;
  engine.generate(fresh, fresh_run.observer(), cancel);
  require(fork_run.tokens == fresh_run.tokens && b.state == c.state &&
              std::vector<std::int64_t>(engine.history(1).begin(), engine.history(1).end()) ==
                  std::vector<std::int64_t>(engine.history(2).begin(), engine.history(2).end()),
          "a forked slot differs from a fresh run");
  require(std::vector<std::int64_t>(engine.history(0).begin(), engine.history(0).end()) == source &&
              a.state == source,
          "the fork changed its source");
  // Refused before touching any slot: itself, no such slot, a digest that is
  // not the source's, over the target's capacity.
  const auto refused = [&](service::GenerateCommand request, const char* reason) {
    Collector ignored;
    try {
      engine.generate(request, ignored.observer(), cancel);
    } catch (const service::RequestRejected& error) {
      return std::string(error.what()) == reason;
    }
    return false;
  };
  auto self = forked;
  self.fork_from = 1;
  auto missing = forked;
  missing.fork_from = 7;
  auto bad_digest = forked;
  bad_digest.keep_digest = digest({0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 99}, 11);  // not the source's prefix
  auto too_long = forked;
  too_long.append = std::vector<std::int64_t>(60, 3);
  const auto before = std::vector<std::int64_t>(engine.history(1).begin(), engine.history(1).end());
  require(refused(self, "fork_from slot differs") && refused(missing, "fork_from slot differs") &&
              refused(bad_digest, "kept history digest differs") &&
              refused(too_long, "request exceeds slot capacity") &&
              std::vector<std::int64_t>(engine.history(1).begin(), engine.history(1).end()) == before,
          "an invalid fork was not refused");
  // A lost source: the target recomputes the kept prefix from the source's history.
  a.lost = true;
  auto recompute = forked;
  recompute.request_id = "f2";
  Collector recomputed;
  const auto again = engine.generate(recompute, recomputed.observer(), cancel);
  require(again.reused == 0 && recomputed.tokens == fresh_run.tokens && b.state == c.state,
          "a fork from a lost source is not recomputed");
  a.lost = false;
  // Readiness advertises forks only when every slot forks.
  std::istringstream input("");
  std::ostringstream output;
  service::serve_session_stdio(engine, {"fixture/model", 128, {256, 64, 64}, true, 4}, input, output);
  const auto ready = mirage::detail::parse_strict_json(output.str().substr(0, output.str().find('\n')));
  FakeSlot plain(64);
  service::SessionEngine single({&plain}, 128);
  std::istringstream none("");
  std::ostringstream plain_output;
  service::serve_session_stdio(single, {"fixture/model", 128, {64}, false, 1}, none, plain_output);
  const auto plain_ready =
      mirage::detail::parse_strict_json(plain_output.str().substr(0, plain_output.str().find('\n')));
  require(ready.at("fork") == true && plain_ready.at("fork") == false, "fork readiness differs");
  // On the wire: "fork_from" is an optional generate field.
  FakeSlot x(64, Rollback::exact, 1), y(64, Rollback::exact, 1);
  x.forks = y.forks = true;
  service::SessionEngine pair({&x, &y}, 128);
  const std::string requests =
      "{\"schema_version\":2,\"op\":\"generate\",\"request_id\":\"w1\",\"slot\":0,\"keep\":0,"
      "\"keep_digest\":\"cbf29ce484222325\",\"append\":[0,5,6,7],\"eos_ids\":[1],\"max_new_tokens\":2}\n"
      "{\"schema_version\":2,\"op\":\"generate\",\"request_id\":\"w2\",\"slot\":1,\"keep\":3,\"keep_digest\":\"" +
      [] {
        std::uint64_t value = service::history_digest_seed;
        for (const std::int64_t token : {0, 5, 6}) value = service::history_digest_push(value, token);
        static constexpr char digits[] = "0123456789abcdef";
        std::string text(16, '0');
        for (int index = 15; index >= 0; --index, value >>= 4)
          text[static_cast<std::size_t>(index)] = digits[value & 0xfU];
        return text;
      }() +
      "\",\"append\":[9],\"eos_ids\":[1],\"max_new_tokens\":2,\"fork_from\":0}\n";
  std::istringstream wire(requests);
  std::ostringstream wire_output;
  service::serve_session_stdio(pair, {"fixture/model", 128, {64, 64}, true, 1}, wire, wire_output);
  std::istringstream lines(wire_output.str());
  std::string line;
  std::vector<std::string> terminal;
  std::size_t reused = 99;
  while (std::getline(lines, line)) {
    const auto event = mirage::detail::parse_strict_json(line);
    const auto kind = event.at("event").get<std::string>();
    if (kind == "done" || kind == "error") terminal.push_back(event.value("request_id", std::string()) + ":" + kind);
    if (kind == "done" && event.at("request_id") == "w2") reused = event.at("reused").get<std::size_t>();
  }
  require(terminal == std::vector<std::string>({"w1:done", "w2:done"}) && reused == 3 &&
              std::vector<std::int64_t>(pair.history(1).begin(), pair.history(1).begin() + 4) ==
                  std::vector<std::int64_t>({0, 5, 6, 9}),
          "fork_from on the wire differs");
}

void nvfp4_provenance_emission() {
  FakeSlot slot(16);
  service::SessionEngine engine({&slot}, 1024);
  mirage::model_service::test::provenance_emission_cases(
      [&](const service::SessionBackendInfo& info, std::istream& input, std::ostream& output) {
        service::serve_session_stdio(engine, info, input, output);
      },
      [](const std::string& text) { return mirage::detail::parse_strict_json(text.substr(0, text.find('\n'))).at("provenance"); });
}

// Media identity tokens (past the vocabulary) enter a request only through the model's accepts_input_token; they are
// then committed history like any token: the digest folds them, keep reuses a prefix through them, a prefix that
// differs only in an identity token is a digest mismatch, and EOS ids stay vocabulary-only.
void identity_tokens_are_admitted_by_the_model() {
  FakeSlot slot(64, true, 4);
  slot.eos_at = 1000;
  service::SessionEngine engine({&slot}, 128);
  std::atomic_bool cancel{false};
  const std::int64_t id0 = std::int64_t{1} << 31;
  bool refused = false;
  try {
    Collector ignored;
    engine.generate(command("a", 0, digest({}, 0), {3, id0, 4}, 2), ignored.observer(), cancel);
  } catch (const service::RequestRejected& error) {
    refused = std::string(error.what()) == "token is outside the vocabulary";
  }
  require(refused && engine.history(0).empty() && slot.runs == 0, "a model without media accepted an identity token");
  slot.accept = [&](std::int64_t token) { return token == id0 || token == id0 + 1; };
  Collector first;
  auto result = engine.generate(command("b", 0, digest({}, 0), {3, id0, id0 + 1, 4}, 2), first.observer(), cancel);
  const std::vector<std::int64_t> history(engine.history(0).begin(), engine.history(0).end());
  require(history.size() == 5 && history[1] == id0 && history[2] == id0 + 1 && history == slot.state &&
              result.digest == digest(history, history.size()),
          "identity tokens are not committed history");
  Collector second;
  result = engine.generate(command("c", 4, digest(history, 4), {5}, 1), second.observer(), cancel);
  require(second.prefilled_reused == 4 && result.reused == 4, "keep through identity tokens differs");
  // the same prefix with the identity tokens swapped (another image of the same size) does not match
  std::vector<std::int64_t> swapped{3, id0 + 1, id0, 4};
  require(digest(swapped, 4) != digest(history, 4), "swapped identity tokens share a digest");
  refused = false;
  try {
    Collector ignored;
    engine.generate(command("d", 4, digest(swapped, 4), {5}, 1), ignored.observer(), cancel);
  } catch (const service::RequestRejected& error) {
    refused = std::string(error.what()) == "kept history digest differs";
  }
  require(refused, "a kept prefix differing in an identity token was accepted");
  // an identity token the model does not accept; EOS ids never take identity tokens
  for (const auto& [append, eos] : std::vector<std::pair<std::vector<std::int64_t>, std::vector<std::int64_t>>>{
           {{3, id0 + 2}, {1}}, {{3, id0}, {id0}}}) {
    refused = false;
    try {
      Collector ignored;
      service::GenerateCommand c{"e", 0, 0, digest({}, 0), append, eos, 1};
      engine.generate(c, ignored.observer(), cancel);
    } catch (const service::RequestRejected& error) {
      refused = std::string(error.what()) == "token is outside the vocabulary";
    }
    require(refused, "an unaccepted identity token or an identity EOS id was accepted");
  }
}

int main(int argc, char** argv) {
  // `--serve-fake`: serve protocol v2 on stdio with a fake model, for the Rust
  // frontend's cross-language interop test (MIRAGE_TEST_CXX_BACKEND).
  if (argc == 2 && std::string(argv[1]) == "--serve-fake") {
    try {
      FakeSlot slot(4096, false, 1, true);
      slot.eos_at = 64;
      slot.delay_us = 1000;
      service::SessionEngine engine({&slot}, 129280);
      service::serve_session_stdio(
          engine, {"deepseek-ai/DeepSeek-V4-Flash-0731", 129280, {4096}, false, 1},
          std::cin, std::cout);
      return 0;
    } catch (const std::exception& error) {
      std::fprintf(stderr, "fake session backend failed: %s\n", error.what());
      return 1;
    }
  }
  try {
    nvfp4_provenance_emission();
    cursor_budget_yields();
    cursor_stop_rule();
    cursor_run_ahead_cancel_continue();
    cursor_interleaved_matches_isolated();
    cursor_sampled_interleaving();
    cursor_cancel_pending_output();
    legacy_preparation_capabilities_and_resume();
    cursor_rollback_and_lost_state_replay();
    cursor_lost_state_while_yielded();
    cursor_fork_source_lease();
    cursor_fork_live_source();
    cursor_busy_slot_rejected();
    cursor_exception_recovery();
    cursor_preparation_exceptions();
    cursor_terminal_id_rejected();
    cursor_sampling_refusal_preserves_history();
    engine_contract();
    exact_rollback_and_chunks();
    snapshot_rollback_replays_above_the_snapshot();
    two_slots_keep_independent_histories();
    lost_state_is_recomputed();
    shared_prefix_points_survive_a_new_conversation();
    rollback_points_are_marked_before_the_replay();
    model_failure_is_recovered_by_the_serve_loop();
    stdio_transcript();
    sampling_fields();
    sampling_refusal_retries_over_stdio();
    cancel_over_stdio();
    request_statistics_ride_on_done();
    cancelled_request_statistics_are_balanced();
    fork_starts_a_slot_from_another_slots_state();
    identity_tokens_are_admitted_by_the_model();
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "session backend test failed: %s\n", error.what());
    return 1;
  }
}
