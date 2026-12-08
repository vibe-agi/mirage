#include <regex>
#include "session_backend_service.hpp"

#include "strict_json.hpp"
#include "session_wire_fields.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <istream>
#include <limits>
#include <memory>
#include <mutex>
#include <ostream>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>

namespace mirage::model_service {
namespace {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

constexpr std::size_t max_request_bytes = 64U << 20;
constexpr std::size_t max_rollback_points = 16;

using namespace wire;
}  // namespace

std::uint64_t history_digest_push(std::uint64_t digest, std::int64_t token) noexcept {
  const auto value = static_cast<std::uint32_t>(token);
  for (unsigned shift = 0; shift < 32; shift += 8) {
    digest ^= (value >> shift) & 0xffU;
    digest *= 0x100000001b3ULL;
  }
  return digest;
}

void SessionEngine::History::truncate(std::size_t length) {
  tokens.resize(length);
  digests.resize(length + 1);
}

void SessionEngine::History::push(std::int64_t token) {
  digests.push_back(history_digest_push(digests.back(), token));
  tokens.push_back(token);
}

void SessionEngine::History::reserve_input(std::uint64_t max_positions) {
  const auto reserve_one = [](auto& values, std::size_t limit) {
    if (values.size() >= limit) throw std::length_error("history storage capacity exhausted");
    const auto needed = values.size() + 1;  // size < limit <= vector.max_size().
    if (values.capacity() >= needed) return;
    // Clamp doubling before arithmetic, including a non-power-of-two limit.
    const auto capacity = values.capacity();
    const auto grown = capacity > limit - capacity ? limit : capacity * 2;
    values.reserve(std::max(needed, grown));
  };
  const auto token_limit = static_cast<std::size_t>(
      std::min(max_positions, static_cast<std::uint64_t>(tokens.max_size())));
  // Avoid max_positions + 1 wrapping; the digest buffer also stores its seed.
  const auto digest_limit = max_positions >= digests.max_size()
      ? digests.max_size() : static_cast<std::size_t>(max_positions) + 1;
  reserve_one(tokens, token_limit);
  reserve_one(digests, digest_limit);
}

SessionEngine::SessionEngine(std::vector<SlotModel*> slots, std::uint64_t vocab_size)
    : slots_(std::move(slots)), histories_(slots_.size()),
      writers_(slots_.size()), readers_(slots_.size()), needs_recovery_(slots_.size()),
      ran_ahead_(slots_.size()),
      vocab_size_(vocab_size) {
  if (slots_.empty() || vocab_size_ == 0 ||
      vocab_size_ > std::numeric_limits<std::uint32_t>::max() ||
      std::any_of(slots_.begin(), slots_.end(), [](const SlotModel* slot) {
        return slot == nullptr || slot->max_positions() < 2 || slot->max_run_tokens() == 0;
      }))
    throw std::invalid_argument("session engine slots differ");
}

std::span<const std::int64_t> SessionEngine::history(std::size_t slot) const {
  return histories_.at(slot).tokens;
}

std::uint64_t SessionEngine::digest(std::size_t slot) const {
  return histories_.at(slot).digests.back();
}

bool SessionEngine::needs_recovery(std::size_t slot) const {
  return needs_recovery_.at(slot);
}

bool SessionEngine::supports_sampling() const {
  return std::all_of(slots_.begin(), slots_.end(),
                     [](const SlotModel* slot) { return slot->supports_sampling(); });
}

bool SessionEngine::supports_fork() const {
  return std::all_of(slots_.begin(), slots_.end(),
                     [](const SlotModel* slot) { return slot->supports_fork(); });
}

void SessionEngine::release_source(Cursor& cursor) noexcept {
  if (cursor.source_leased) {
    --readers_[*cursor.command.fork_from];
    cursor.source_leased = false;
  }
}

void SessionEngine::retire(RequestCursorId id) noexcept {
  const auto found = cursors_.find(id);
  if (found == cursors_.end()) return;
  release_source(found->second);
  writers_[found->second.command.slot] = 0;
  slots_[found->second.command.slot]->end_request();
  if (sampling_cursor_ == id) sampling_cursor_ = 0;
  cursors_.erase(found);
}

void SessionEngine::commit_inputs(Cursor& cursor, std::span<const std::int64_t> tokens) {
  auto& history = histories_[cursor.command.slot];
  ++cursor.result.forward_steps;
  for (const auto token : tokens) history.push(token);
}

GenerateResult SessionEngine::finish(RequestCursorId id, SessionStopReason stop) {
  const auto& cursor = cursors_.at(id);
  const auto& history = histories_[cursor.command.slot];
  // A run-ahead feed this request never consumed (a cancel after the yield):
  // the model holds one position past the committed history.
  if (cursor.fed_ahead) ran_ahead_[cursor.command.slot] = true;
  auto result = cursor.result;
  result.stop = stop;
  result.position = history.tokens.size();
  result.digest = history.digests.back();
  retire(id);
  return result;
}

std::optional<GenerateResult> SessionEngine::emit_output(RequestCursorId id,
                                                        const GenerateObserver& observer,
                                                        const std::atomic_bool& cancel_flag) {
  auto& cursor = cursors_.at(id);
  const auto& command = cursor.command;
  const auto cancelled = [&] {
    return cursor.cancelled || cancel_flag.load(std::memory_order_acquire);
  };
  if (!cursor.prefilled) {
    cursor.prefilled = true;
    if (observer.prefilled) observer.prefilled(cursor.result.reused, histories_[command.slot].tokens.size());
  }
  if (cancelled()) return finish(id, SessionStopReason::cancelled);
  const auto next = cursor.sampled.value();
  if (std::find(command.eos_ids.begin(), command.eos_ids.end(), next) != command.eos_ids.end())
    return finish(id, SessionStopReason::eos);
  if (next < 0 || static_cast<std::uint64_t>(next) >= vocab_size_)
    throw std::runtime_error("model greedy token is outside the vocabulary");
  if (observer.token && !observer.token(next)) return finish(id, SessionStopReason::cancelled);
  ++cursor.result.completion_tokens;
  cursor.pending_feed = next;
  cursor.sampled.reset();
  if (cursor.result.completion_tokens == command.max_new_tokens)
    return finish(id, SessionStopReason::max_new_tokens);
  if (cancelled()) return finish(id, SessionStopReason::cancelled);
  return std::nullopt;
}

void SessionEngine::poison_joint(JointExecutor& executor) noexcept {
  executor.poison();
  sampling_cursor_ = 0;
  for (std::size_t slot = 0; slot < slots_.size(); ++slot) {
    if (slots_[slot]->joint_executor() == &executor) needs_recovery_[slot] = true;
  }
  for (auto it = cursors_.begin(); it != cursors_.end();) {
    const auto id = it->first;
    const auto& cursor = it->second;
    const bool affected = slots_[cursor.command.slot]->joint_executor() == &executor ||
        (cursor.source_leased && slots_[*cursor.command.fork_from]->joint_executor() == &executor);
    ++it;
    if (affected) retire(id);
  }
}

void SessionEngine::recover(std::size_t slot) {
  auto& history = histories_.at(slot);
  // A waiting fork still depends on this source's state. Captured forks own
  // their replay data and no longer hold a source lease.
  for (auto it = cursors_.begin(); it != cursors_.end();) {
    const auto& cursor = it->second;
    const auto id = it->first;
    ++it;
    if (cursor.command.slot == slot ||
        (cursor.source_leased && *cursor.command.fork_from == slot)) retire(id);
  }
  needs_recovery_[slot] = true;
  sampling_cursor_ = 0;
  history.truncate(0);
  ran_ahead_[slot] = false;
  slots_[slot]->reset();
  needs_recovery_[slot] = false;
}

RequestCursorId SessionEngine::begin(const GenerateCommand& command) {
  reject_unless(command.slot < slots_.size(), "slot does not exist");
  auto& model = *slots_[command.slot];
  auto& history = histories_[command.slot];
  const auto fork = command.fork_from;
  reject_unless(!fork || (*fork < slots_.size() && *fork != command.slot), "fork_from slot differs");
  // The kept prefix: of this slot's history, or of the fork source's.
  const auto& kept = fork ? histories_[*fork] : history;
  reject_unless(command.keep <= kept.tokens.size() && kept.digests[command.keep] == command.keep_digest,
                "kept history digest differs");
  reject_unless(!command.append.empty() && command.max_new_tokens != 0 &&
                    !command.eos_ids.empty(),
                "request is empty");
  const auto valid = [this](std::int64_t token) {
    return token >= 0 && static_cast<std::uint64_t>(token) < vocab_size_;
  };
  // A prompt token past the vocabulary is valid only as an input the model accepts (media identity tokens,
  // SlotModel::accepts_input_token; the default accepts none). EOS ids stay vocabulary-only.
  const auto input = [&](std::int64_t token) { return valid(token) || model.accepts_input_token(token); };
  reject_unless(std::all_of(command.append.begin(), command.append.end(), input) &&
                    std::all_of(command.eos_ids.begin(), command.eos_ids.end(), valid),
                "token is outside the vocabulary");
  const auto capacity = model.max_positions();
  reject_unless(command.append.size() <= capacity &&
                    command.keep <= capacity - command.append.size() &&
                    command.max_new_tokens - 1 <=
                        capacity - command.keep - command.append.size(),
                "request exceeds slot capacity");
  reject_unless(command.sampling.greedy() || model.supports_sampling(),
                "sampling is not supported by this model");
  reject_unless(!needs_recovery_[command.slot], "slot requires recovery");
  reject_unless(writers_[command.slot] == 0 && readers_[command.slot] == 0, "slot is busy");
  if (fork) {
    reject_unless(!needs_recovery_[*fork], "fork source requires recovery");
    // KV6: a busy source qualifies once its request is prepared. From then on
    // its history only grows (the truncate to its own kept prefix is done), so
    // the kept prefix checked above stays put until this fork's preparation
    // copies it; the reader lease keeps any new writer off the source.
    const auto writer = writers_[*fork];
    reject_unless(writer == 0 || cursors_.at(writer).prepared, "fork source is busy");
  }
  reject_unless(next_cursor_ != 0, "cursor IDs exhausted");
  Cursor cursor;
  cursor.command = command;
  cursor.result.reused = command.keep;
  cursor.source_leased = fork.has_value();
  const auto id = next_cursor_;
  // Finish all potentially throwing allocations before acquiring leases.
  cursors_.emplace(id, std::move(cursor));
  ++next_cursor_;
  writers_[command.slot] = id;
  if (fork) ++readers_[*fork];
  return id;
}

void SessionEngine::cancel(RequestCursorId id) {
  if (const auto found = cursors_.find(id); found != cursors_.end()) found->second.cancelled = true;
}

std::optional<GenerateResult> SessionEngine::advance(RequestCursorId id, AdvanceBudget budget,
                                                    const GenerateObserver& observer,
                                                    const std::atomic_bool& cancel_flag) {
  const auto found = cursors_.find(id);
  reject_unless(found != cursors_.end(), "cursor does not exist");
  reject_unless(budget.max_input_tokens != 0, "advance budget must be positive");
  auto& cursor = found->second;
  const auto& command = cursor.command;
  const auto slot = command.slot;
  auto& model = *slots_[slot];
  auto& history = histories_[slot];
  const auto cancelled = [&] {
    return cursor.cancelled || cancel_flag.load(std::memory_order_acquire);
  };
  const auto admit = [&] {
    if (!cursor.admitted) {
      cursor.admitted = true;
      if (observer.admitted) observer.admitted();
    }
  };
  const auto finish = [&](SessionStopReason stop) -> std::optional<GenerateResult> {
    return this->finish(id, stop);
  };
  const auto yield = [&]() -> std::optional<GenerateResult> {
    ++cursor.revision;
    return std::nullopt;
  };
  reject_unless(cancelled() || cursor.revision != std::numeric_limits<std::uint64_t>::max(),
                "cursor revision exhausted");
  bool sampling_refused = false;
  try {
    if (cancelled()) {
      // Keep request_begin/request_stats balanced even when cancellation
      // forbids the usual sampling admission and all other model work.
      admit();
      return finish(SessionStopReason::cancelled);
    }
    // Some slots share one sampler. Restore parameters on every cursor switch;
    // uninterrupted legacy generation still admits sampling exactly once.
    if (sampling_cursor_ != id) {
      try {
        model.set_sampling(command.sampling);
      } catch (const RequestRejected&) {
        // Admission guards use this exception only before touching sampling
        // or model state. Preserve committed history for retry after pressure
        // clears; stdio deliberately does not recover RequestRejected.
        sampling_refused = true;
        throw;
      }
      sampling_cursor_ = id;
      if (cancelled()) {
        admit();
        return finish(SessionStopReason::cancelled);
      }
    }
    admit();
    if (cancelled()) return finish(SessionStopReason::cancelled);
    if (!cursor.prepared) {
      const auto fork = command.fork_from;
      if (fork) {
        // The kept prefix the begin checked must still be the source's (KV6:
        // a live source has only appended since; fail closed otherwise).
        const auto& kept = histories_[*fork];
        if (kept.tokens.size() < command.keep || kept.digests[command.keep] != command.keep_digest)
          throw std::runtime_error("fork source history differs from the kept prefix");
        const auto& source_history = histories_[*fork].tokens;
        cursor.replay.assign(source_history.begin(),
                             source_history.begin() + static_cast<std::ptrdiff_t>(command.keep));
        auto& source = *slots_[*fork];
        std::uint64_t restored = 0;
        if (cancelled()) return finish(SessionStopReason::cancelled);
        if (source.state_lost()) model.reset();
        else restored = model.fork_from(source, command.keep);
        history.truncate(0);
        if (restored > command.keep) throw std::runtime_error("model fork exceeds the kept prefix");
        const auto length = static_cast<std::size_t>(restored);
        for (std::size_t index = 0; index < length; ++index) history.push(cursor.replay[index]);
        cursor.replay_offset = length;
        cursor.result.reused = length;
        release_source(cursor);
        ran_ahead_[slot] = false;
      } else if (model.state_lost() || command.keep < history.tokens.size() || ran_ahead_[slot]) {
        // ran_ahead_: keep may equal the history; the model is one position
        // past it (SlotModel::truncate), so the kept prefix is restored too.
        cursor.replay.assign(history.tokens.begin(),
                             history.tokens.begin() + static_cast<std::ptrdiff_t>(command.keep));
        std::uint64_t restored = 0;
        if (cancelled()) return finish(SessionStopReason::cancelled);
        if (model.state_lost()) model.reset();
        else restored = model.truncate(command.keep);
        if (restored > command.keep) {
          history.truncate(0);
          throw std::runtime_error("model rollback exceeds the kept prefix");
        }
        const auto length = static_cast<std::size_t>(restored);
        history.truncate(length);
        cursor.replay_offset = length;
        cursor.result.reused = length;
        ran_ahead_[slot] = false;
      }
      cursor.prepared = true;
      if (cancelled()) return finish(SessionStopReason::cancelled);
    } else if (model.state_lost()) {
      // Another slot can lose shared device state while this cursor waits.
      // Rebuild the committed prefix before resuming its replay/prompt/feed.
      auto replay = history.tokens;
      replay.insert(replay.end(), cursor.replay.begin() +
                                     static_cast<std::ptrdiff_t>(cursor.replay_offset), cursor.replay.end());
      if (cancelled()) return finish(SessionStopReason::cancelled);
      model.reset();
      history.truncate(0);
      ran_ahead_[slot] = false;
      cursor.replay = std::move(replay);
      cursor.replay_offset = 0;
      cursor.result.reused = 0;
      cursor.hints_marked = false;
      if (cancelled()) return finish(SessionStopReason::cancelled);
    }

    // K1c: name the rollback points before the replay of a restored or forked
    // prefix runs, once its truncate/fork/reset (which clear pending hints) is
    // done: the replay [restored, keep) passes the shared-prefix boundaries a
    // restore to 0 (or to a checkpoint below them) lost, and the target
    // checkpoints them on the way exactly as on a first prefill.
    if (!cursor.hints_marked) {
      const auto prompt_end = command.keep + command.append.size();
      for (const auto position : command.rollback_points) {
        if (position >= history.tokens.size() && position < prompt_end) {
          if (cancelled()) return finish(SessionStopReason::cancelled);
          model.mark_rollback_point(position, RollbackHint::shared_prefix);
          if (cancelled()) return finish(SessionStopReason::cancelled);
        }
      }
      if (cancelled()) return finish(SessionStopReason::cancelled);
      model.mark_rollback_point(prompt_end - 1, RollbackHint::turn);
      cursor.hints_marked = true;
      if (cancelled()) return finish(SessionStopReason::cancelled);
    }

    const auto limit = std::min(budget.max_input_tokens, model.max_run_tokens());
    if (limit == 0) throw std::runtime_error("model run extent is zero");
    const auto progress = [&] {
      if (observer.progress && Clock::now() - cursor.reported >= std::chrono::seconds(1)) {
        observer.progress(history.tokens.size());
        cursor.reported = Clock::now();
      }
    };
    if (cursor.replay_offset < cursor.replay.size()) {
      const auto count = std::min(limit, cursor.replay.size() - cursor.replay_offset);
      const auto tokens = std::span<const std::int64_t>(cursor.replay).subspan(cursor.replay_offset, count);
      if (cancelled()) return finish(SessionStopReason::cancelled);
      model.run(tokens, false);
      commit_inputs(cursor, tokens);
      cursor.replay_offset += count;
      if (cancelled()) return finish(SessionStopReason::cancelled);
      progress();
      return yield();
    }
    if (cursor.append_offset < command.append.size()) {
      const auto remaining = command.append.size() - cursor.append_offset;
      if (budget.yield_before_draw && remaining == 1) return yield();
      const auto count = std::min(limit, remaining - (budget.yield_before_draw ? 1 : 0));
      const auto tokens = std::span<const std::int64_t>(command.append).subspan(cursor.append_offset, count);
      const bool last = cursor.append_offset + count == command.append.size();
      if (cancelled()) return finish(SessionStopReason::cancelled);
      if (last) model.set_stop_rule(command.eos_ids, command.max_new_tokens - cursor.result.completion_tokens);
      const auto next = model.run(tokens, last);
      commit_inputs(cursor, tokens);
      cursor.append_offset += count;
      if (last) cursor.sampled = next;
      if (cancelled()) return finish(SessionStopReason::cancelled);
      progress();
      if (!last) return yield();
    } else if (cursor.pending_feed) {
      if (budget.yield_before_draw) return yield();
      const auto feed = *cursor.pending_feed;
      if (cancelled()) return finish(SessionStopReason::cancelled);
      if (!cursor.fed_ahead) {
        model.set_stop_rule(command.eos_ids, command.max_new_tokens - cursor.result.completion_tokens);
        cursor.sampled = model.run(std::span<const std::int64_t>(&feed, 1), true);
      }
      // A run-ahead step commits here, where the yield's snapshot may move.
      commit_inputs(cursor, std::span<const std::int64_t>(&feed, 1));
      cursor.pending_feed.reset();
      cursor.fed_ahead = false;
      if (cancelled()) return finish(SessionStopReason::cancelled);
    }
    if (auto result = emit_output(id, observer, cancel_flag)) return result;
    // D3: the tokens the model already holds (accepted verify rows), each fed and
    // emitted exactly as the pending_feed branch above would in its own advance.
    // Every served token feeds one input: the advance's input budget bounds them too.
    const auto outputs = std::min(budget.max_output_tokens, budget.max_input_tokens);
    for (std::size_t emitted = 1; emitted < outputs; ++emitted) {
      if (!cursor.pending_feed || cursor.fed_ahead || cancelled()) break;
      const auto feed = *cursor.pending_feed;
      if (!model.output_ready(feed)) break;
      model.set_stop_rule(command.eos_ids, command.max_new_tokens - cursor.result.completion_tokens);
      cursor.sampled = model.run(std::span<const std::int64_t>(&feed, 1), true);
      commit_inputs(cursor, std::span<const std::int64_t>(&feed, 1));
      cursor.pending_feed.reset();
      if (cancelled()) return finish(SessionStopReason::cancelled);
      if (auto result = emit_output(id, observer, cancel_flag)) return result;
    }
    return yield();
  } catch (...) {
    // Only the setter's non-mutating admission refusal is retryable without
    // recovery. Model and observer errors may leave partial device work even
    // when they happen to use RequestRejected elsewhere.
    if (!sampling_refused) needs_recovery_[slot] = true;
    // set_sampling may have changed shared parameters before throwing, even
    // though sampling_cursor_ still names the previously running request.
    sampling_cursor_ = 0;
    retire(id);
    throw;
  }
}

bool SessionEngine::run_ahead(RequestCursorId id) {
  const auto found = cursors_.find(id);
  if (found == cursors_.end()) return false;
  auto& cursor = found->second;
  const auto slot = cursor.command.slot;
  auto& model = *slots_[slot];
  if (cursor.cancelled || !cursor.admitted || !cursor.prepared || !cursor.hints_marked || !cursor.prefilled ||
      cursor.sampled || !cursor.pending_feed || cursor.fed_ahead || cursor.source_leased ||
      cursor.replay_offset != cursor.replay.size() || cursor.append_offset != cursor.command.append.size() ||
      needs_recovery_[slot] || model.state_lost() || model.joint_executor() != nullptr ||
      sampling_cursor_ != id)
    return false;
  const auto feed = *cursor.pending_feed;
  try {
    model.set_stop_rule(cursor.command.eos_ids, cursor.command.max_new_tokens - cursor.result.completion_tokens);
    cursor.sampled = model.run(std::span<const std::int64_t>(&feed, 1), true);
    cursor.fed_ahead = true;  // committed by the advance that consumes it
  } catch (...) {
    needs_recovery_[slot] = true;
    sampling_cursor_ = 0;
    retire(id);
    throw;
  }
  return true;
}

std::optional<JointCursorAuthority> SessionEngine::joint_authority(RequestCursorId id) const {
  const auto found = cursors_.find(id);
  if (found == cursors_.end()) return std::nullopt;
  const auto& cursor = found->second;
  const auto slot = cursor.command.slot;
  const auto& model = *slots_[slot];
  if (cursor.cancelled || !cursor.admitted || !cursor.prepared || !cursor.hints_marked ||
      cursor.source_leased || cursor.sampled || cursor.replay_offset != cursor.replay.size() ||
      needs_recovery_[slot] || model.state_lost() || !model.joint_executor()) return std::nullopt;
  const bool final_prompt = cursor.append_offset + 1 == cursor.command.append.size();
  const bool pending = cursor.append_offset == cursor.command.append.size() && cursor.pending_feed;
  if (!final_prompt && !pending) return std::nullopt;
  const auto snapshot = model.joint_state();
  const auto& history = histories_[slot];
  if (!snapshot || !snapshot->healthy || snapshot->position != history.tokens.size() ||
      snapshot->max_positions != model.max_positions()) return std::nullopt;
  return JointCursorAuthority{cursor.revision, snapshot->generation, snapshot->position,
                              history.digests.back()};
}

JointAdvanceResult SessionEngine::advance_joint(std::span<const JointCursorRef> refs,
                                                JointExecutor& executor,
                                                std::span<const GenerateObserver> observers,
                                                const std::atomic_bool& cancel_flag) {
  reject_unless(refs.size() >= 2 && refs.size() <= max_joint_rows &&
                    refs.size() <= executor.max_rows() && observers.size() == refs.size(),
                "joint extent differs");
  std::array<JointDecodeRow, max_joint_rows> inputs{};
  JointAdvanceResult result;
  result.count = refs.size();
  // Validate the complete vector before leases, histories or cursor state change.
  for (std::size_t i = 0; i < refs.size(); ++i) {
    const auto authority = joint_authority(refs[i].cursor);
    reject_unless(authority && *authority == refs[i].expected, "joint authority differs");
    const auto& cursor = cursors_.at(refs[i].cursor);
    const auto slot = cursor.command.slot;
    reject_unless(slots_[slot]->joint_executor() == &executor, "joint executor differs");
    for (std::size_t j = 0; j < i; ++j)
      reject_unless(refs[j].cursor != refs[i].cursor && inputs[j].slot != slot,
                    "joint member is duplicated");
    reject_unless(cursor.revision != std::numeric_limits<std::uint64_t>::max(),
                  "cursor revision exhausted");
    const auto& sampling = cursor.command.sampling;
    reject_unless(std::isfinite(sampling.temperature) && sampling.temperature >= 0.0F &&
                      sampling.temperature <= 1000.0F && std::isfinite(sampling.top_p) &&
                      sampling.top_p > 0.0F && sampling.top_p <= 1.0F &&
                      (sampling.greedy() || slots_[slot]->supports_sampling()),
                  "joint sampling differs");
    const auto snapshot = slots_[slot]->joint_state();
    reject_unless(snapshot && snapshot->healthy && snapshot->generation == authority->generation &&
                      snapshot->position == authority->position &&
                      snapshot->max_positions == slots_[slot]->max_positions() &&
                      snapshot->position < snapshot->max_positions,
                  "joint state or capacity differs");
    const auto token = cursor.pending_feed ? *cursor.pending_feed : cursor.command.append.back();
    reject_unless(token >= 0 && static_cast<std::uint64_t>(token) < vocab_size_,
                  "joint token is outside the vocabulary");
    inputs[i] = {slot, authority->generation, authority->position, token, sampling};
    result.rows[i].cursor = refs[i].cursor;
  }
  const auto cancel_all = [&] {
    for (std::size_t i = 0; i < refs.size(); ++i)
      result.rows[i].terminal = finish(refs[i].cursor, SessionStopReason::cancelled);
  };
  if (cancel_flag.load(std::memory_order_acquire)) {
    cancel_all();
    return result;
  }
  const auto rows = std::span<const JointDecodeRow>(inputs.data(), refs.size());
  executor.validate(rows);  // RequestRejected is a strictly nonmutating admission refusal.
  for (const auto& row : rows) {
    histories_[row.slot].reserve_input(slots_[row.slot]->max_positions());
  }
  if (cancel_flag.load(std::memory_order_acquire)) {
    cancel_all();
    return result;
  }
  try {
    const auto draws = executor.run(rows);
    sampling_cursor_ = 0;
    if (draws.count != refs.size()) throw std::runtime_error("joint result extent differs");
    for (std::size_t i = 0; i < refs.size(); ++i) {
      const auto& draw = draws.rows[i];
      const auto& row = inputs[i];
      if (draw.slot != row.slot || draw.generation != row.generation ||
          draw.position != row.position + 1 || draw.token < 0 ||
          static_cast<std::uint64_t>(draw.token) >= vocab_size_)
        throw std::runtime_error("joint draw differs");
    }
    // Every consumed input is committed before any output observer runs.
    for (std::size_t i = 0; i < refs.size(); ++i) {
      auto& cursor = cursors_.at(refs[i].cursor);
      commit_inputs(cursor, std::span<const std::int64_t>(&inputs[i].token, 1));
      if (cursor.pending_feed) cursor.pending_feed.reset();
      else ++cursor.append_offset;
      cursor.sampled = draws.rows[i].token;
    }
    if (cancel_flag.load(std::memory_order_acquire)) {
      cancel_all();
      return result;
    }
    for (std::size_t i = 0; i < refs.size(); ++i) {
      const auto id = refs[i].cursor;
      if (cancel_flag.load(std::memory_order_acquire))
        result.rows[i].terminal = finish(id, SessionStopReason::cancelled);
      else
        result.rows[i].terminal = emit_output(id, observers[i], cancel_flag);
      if (!result.rows[i].terminal) {
        ++cursors_.at(id).revision;
        result.rows[i].next = joint_authority(id);
      }
    }
    return result;
  } catch (...) {
    poison_joint(executor);
    throw;
  }
}

GenerateResult SessionEngine::generate(const GenerateCommand& command,
                                       const GenerateObserver& observer,
                                       const std::atomic_bool& cancel_flag) {
  const auto id = begin(command);
  try {
    const AdvanceBudget budget{slots_[command.slot]->max_run_tokens()};
    for (;;) {
      if (auto result = advance(id, budget, observer, cancel_flag)) return *result;
    }
  } catch (...) {
    // Also retire if querying the legacy chunk size itself failed.
    retire(id);
    throw;
  }
}

namespace {
struct Pending final {
  GenerateCommand command;
  std::shared_ptr<std::atomic_bool> cancel;
  std::string error;
};

// Shared with the reader thread by ownership, so a fatal error can detach it.
struct Shared final {
  std::mutex mutex;
  std::condition_variable ready;
  std::deque<Pending> queue;
  std::unordered_map<std::string, std::shared_ptr<std::atomic_bool>> flags;
  bool closed{};
};

void read_requests(const std::shared_ptr<Shared>& shared, std::istream& input) {
  std::string line;
  while (std::getline(input, line)) {
    if (line.empty()) continue;
    Pending pending;
    try {
      reject_unless(line.size() <= max_request_bytes, "request extent differs");
      const auto document = detail::parse_strict_json(line);
      reject_unless(document.is_object() && document.contains("schema_version") &&
                        document.at("schema_version") == 2 && document.contains("op") &&
                        document.at("op").is_string() && document.contains("request_id") &&
                        document.at("request_id").is_string(),
                    "request fields differ");
      const auto op = document.at("op").get<std::string>();
      pending.command.request_id = document.at("request_id").get<std::string>();
      const auto& id = pending.command.request_id;
      reject_unless(!id.empty() && id.size() <= 128, "request_id differs");
      if (op == "cancel") {
        reject_unless(document.size() == 3, "cancel fields differ");
        std::lock_guard lock(shared->mutex);
        if (const auto found = shared->flags.find(id); found != shared->flags.end())
          found->second->store(true, std::memory_order_release);
        continue;
      }
      const std::size_t optional = (document.contains("sampling") ? 1U : 0U) +
                                   (document.contains("rollback_points") ? 1U : 0U) +
                                   (document.contains("fork_from") ? 1U : 0U);
      reject_unless(op == "generate" && document.size() == 9 + optional,
                    "generate fields differ");
      pending.command.slot = static_cast<std::size_t>(unsigned_field(document, "slot"));
      pending.command.keep = static_cast<std::size_t>(unsigned_field(document, "keep"));
      pending.command.keep_digest = parse_digest(document.at("keep_digest"));
      pending.command.append = token_array(document, "append");
      pending.command.eos_ids = token_array(document, "eos_ids");
      pending.command.max_new_tokens =
          static_cast<std::size_t>(unsigned_field(document, "max_new_tokens"));
      if (document.contains("sampling"))
        pending.command.sampling = sampling_field(document.at("sampling"));
      if (document.contains("fork_from"))
        pending.command.fork_from = static_cast<std::size_t>(unsigned_field(document, "fork_from"));
      if (document.contains("rollback_points")) {
        const auto& points = document.at("rollback_points");
        reject_unless(points.is_array() && points.size() <= max_rollback_points,
                      "rollback_points differs");
        for (const auto& item : points) {
          reject_unless(item.is_number_unsigned() ||
                            (item.is_number_integer() && item.get<std::int64_t>() >= 0),
                        "rollback_points contains a non-position");
          pending.command.rollback_points.push_back(item.get<std::uint64_t>());
        }
      }
      pending.cancel = std::make_shared<std::atomic_bool>(false);
      std::lock_guard lock(shared->mutex);
      reject_unless(shared->flags.emplace(id, pending.cancel).second,
                    "request_id is already active");
    } catch (const std::exception& error) {
      pending.error = error.what();
      if (pending.error.empty()) pending.error = "invalid request";
    }
    {
      std::lock_guard lock(shared->mutex);
      shared->queue.push_back(std::move(pending));
    }
    shared->ready.notify_one();
  }
  {
    std::lock_guard lock(shared->mutex);
    shared->closed = true;
  }
  shared->ready.notify_one();
}
}  // namespace

void SessionBackendInfo::PairProvenance::validate_release_identity() const {
  const bool digest = release_build_id && release_build_id->size() == 64 &&
      std::all_of(release_build_id->begin(), release_build_id->end(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
      });
  const auto hex = [](const std::optional<std::string>& value) {
    return value && value->size() == 64 && std::all_of(value->begin(), value->end(), [](char c) {
      return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
  };
  const auto name = [](const std::string& s) {
    if (s.empty() || s.size()>256 || !std::regex_match(s,std::regex("[A-Za-z0-9][A-Za-z0-9._/-]*"))) return false;
    std::size_t start=0;
    do { const auto end=s.find('/',start); const auto part=s.substr(start,end-start);
      if (part.empty() || part=="." || part=="..") return false;
      if (end==std::string::npos) return true;
      start=end+1;
    } while(true);
  };
  // Routed-Expert identity: EP2 (kernel v1, full blocks, the probed layout) or
  // the TP2 column split (backends/deepseek_v41_ffn/.../nvfp4_colsplit.hpp:
  // its kernel id and 9,957,376-byte blocks; the layout digest's format only,
  // as read_target_manifest admits it).
  const bool ep2 = kernel_id == "deepseek_v41.nvfp4_routed_expert.v1" && block_bytes == 19'910'656 &&
      layout_sha256 == "297ec0ff95e41a73bf4a86c761747f52881e7165873a6c320753e353fffd2510";
  const bool column_split = kernel_id == "deepseek_v41.nvfp4_routed_expert.colsplit2.v1" &&
      block_bytes == 9'957'376 && hex(layout_sha256);
  const bool native = architecture_profile == "deepseek-v41-flash-1017-mxfp4-sm121a-v1" &&
      model_id == "deepseek-ai/DeepSeek-V4.1-Flash-1017" &&
      source_revision == "1bae0e1088993b9b82de08f59de5be5a34e42170" &&
      kernel_id == "deepseek_v41.fp4_routed_expert.v1" && block_bytes == 18'800'640 &&
      layout_sha256 == "adf2142788fc99e43023cc1f76d5ef1f73bce8b39969d61352f59d29297026ad" &&
      quantization_id == "fp4-e2m1-ue8m0-group32-v1" && workspace_bytes_per_token == 52'480 &&
      build_id == "ce7c85f2696a95e8e4fbdc1361becc4e0d57797c176a4f6651ae58df799b546a";
  const bool nvfp4 = architecture_profile == "deepseek-v41-flash-nvfp4-sm121a-v1" &&
      (ep2 || column_split) && quantization_id == "nvfp4-e2m1-e4m3-group16-w4a4-v1" &&
      workspace_bytes_per_token == 11'149'568;
  const bool selected = kind == "mirage.v41.target" && name(model_id) && name(served_model) &&
      std::regex_match(source_revision,std::regex("[0-9a-f]{40}")) &&
      (native || nvfp4) && target_sm == "sm_121" && code_arch == "sm_121a" &&
      hex(build_id) &&
      std::all_of(package_sha256.begin(),package_sha256.end(),[&](const auto& v){return hex(v);}) &&
      std::all_of(activation_sha256.begin(),activation_sha256.end(),[&](const auto& v){return hex(v);}) &&
      hex(composition_sha256) && hex(source_layout_sha256) &&
      (overlay_sha256.empty() || hex(overlay_sha256));
  const bool legacy = !architecture_profile && !composition_sha256 && !source_layout_sha256;
  if (!((schema_version == 1 && !release_build_id && legacy) || (schema_version == 2 && digest && legacy) ||
        (schema_version == 3 && digest && selected)))
    throw std::runtime_error("target provenance schema/release identity differs");
}

SessionBackendInfo::PipelineProvenance pipeline_provenance_from_json(const nlohmann::json& j) {
  const auto require = [](bool ok) { if (!ok) throw std::runtime_error("pipeline provenance identity differs"); };
  const auto hex = [](const std::string& s) { return s.size()==64 && std::all_of(s.begin(),s.end(),[](char c) {
    return (c>='0' && c<='9') || (c>='a' && c<='f'); }); };
  const auto integer=[&](const Json& value) {
    require(value.is_number_unsigned() || (value.is_number_integer() && value.get<std::int64_t>()>=0));
    const auto n=value.get<std::uint64_t>();require(n<=UINT32_MAX);return static_cast<std::uint32_t>(n);
  };
  require(j.is_object() && j.size()==19);
  SessionBackendInfo::PipelineProvenance p;
  p.schema_version = integer(j.at("schema_version"));
  p.kind = j.at("kind").get<decltype(p.kind)>();
  p.architecture_profile = j.at("architecture_profile").get<decltype(p.architecture_profile)>();
  p.execution_profile = j.at("execution_profile").get<decltype(p.execution_profile)>();
  p.model_id = j.at("model_id").get<decltype(p.model_id)>();
  p.source_revision = j.at("source_revision").get<decltype(p.source_revision)>();
  p.served_model = j.at("served_model").get<decltype(p.served_model)>();
  p.composition_sha256 = j.at("composition_sha256").get<decltype(p.composition_sha256)>();
  p.source_lock_sha256 = j.at("source_lock_sha256").get<decltype(p.source_lock_sha256)>();
  p.source_layout_sha256 = j.at("source_layout_sha256").get<decltype(p.source_layout_sha256)>();
  p.overlay_manifest_sha256 = j.at("overlay_manifest_sha256").get<decltype(p.overlay_manifest_sha256)>();
  p.kernel_layout_sha256 = j.at("kernel_layout_sha256").get<decltype(p.kernel_layout_sha256)>();
  p.target_sha256 = j.at("target_sha256").get<decltype(p.target_sha256)>();
  p.release_build_id = j.at("release_build_id").get<decltype(p.release_build_id)>();
  p.topology_sha256 = j.at("topology_sha256").get<decltype(p.topology_sha256)>();
  p.performance_sha256 = j.at("performance_sha256").get<decltype(p.performance_sha256)>();
  p.transport_sha256 = j.at("transport_sha256").get<decltype(p.transport_sha256)>();
  const auto& policy=j.at("performance_policy"); require(policy.is_object() && policy.size()==8);
  p.performance_policy.joint_decode = integer(policy.at("joint_decode"));
  p.performance_policy.speculation = policy.at("speculation").get<decltype(p.performance_policy.speculation)>();
  p.performance_policy.lookahead = policy.at("lookahead").get<decltype(p.performance_policy.lookahead)>();
  p.performance_policy.prefill_overlap = policy.at("prefill_overlap").get<decltype(p.performance_policy.prefill_overlap)>();
  p.performance_policy.prefill_mode = policy.at("prefill_mode").get<decltype(p.performance_policy.prefill_mode)>();
  p.performance_policy.quantum = integer(policy.at("quantum"));
  p.performance_policy.duty_percent = integer(policy.at("duty_percent"));
  p.performance_policy.paired_gathered_quant = policy.at("paired_gathered_quant").get<decltype(p.performance_policy.paired_gathered_quant)>();
  require(p.schema_version==1 && p.kind=="mirage.v41.pipeline-target" &&
    p.architecture_profile=="deepseek-v41-flash-1017-mxfp4-sm121a-v1" &&
    p.execution_profile=="deepseek-v41-flash-1017-tp2pp2-v1" &&
    p.model_id=="deepseek-ai/DeepSeek-V4.1-Flash-1017" &&
    p.source_revision=="1bae0e1088993b9b82de08f59de5be5a34e42170" &&
    p.kernel_layout_sha256=="adf2142788fc99e43023cc1f76d5ef1f73bce8b39969d61352f59d29297026ad" &&
    !p.served_model.empty() && p.served_model.size()<=256 &&
    std::regex_match(p.served_model,std::regex("[A-Za-z0-9][A-Za-z0-9._/-]*")));
  std::istringstream parts(p.served_model); std::string part;
  while (std::getline(parts,part,'/')) require(!part.empty() && part!="." && part!="..");
  require(p.served_model.back()!='/');
  for (const auto* digest : {&p.composition_sha256,&p.source_lock_sha256,&p.source_layout_sha256,
      &p.overlay_manifest_sha256,&p.target_sha256,&p.release_build_id,&p.topology_sha256,
      &p.performance_sha256,&p.transport_sha256}) require(hex(*digest));
  const auto& policy_value=p.performance_policy;
  require(policy_value.joint_decode==0 && !policy_value.speculation && !policy_value.lookahead &&
      !policy_value.paired_gathered_quant && policy_value.prefill_mode=="fixed" &&
      ((policy_value.quantum==16384 && policy_value.duty_percent==75) ||
       (policy_value.quantum==32768 && policy_value.duty_percent==100)));
  require(j.at("ranks").is_array() && j.at("ranks").size()==4);
  constexpr std::array<const char*,4> nodes{"A","B","D","C"};
  for (std::size_t index=0;index<4;++index) {
    const auto& row=j.at("ranks").at(index); require(row.is_object() && row.size()==11);
    auto& rank=p.ranks[index];
    rank.global_rank = integer(row.at("global_rank"));
    rank.node = row.at("node").get<decltype(rank.node)>();
    rank.stage = integer(row.at("stage"));
    rank.tp_rank = integer(row.at("tp_rank"));
    rank.layer_begin = integer(row.at("layer_begin"));
    rank.layer_end = integer(row.at("layer_end"));
    rank.composition_sha256 = row.at("composition_sha256").get<decltype(rank.composition_sha256)>();
    rank.package_sha256 = row.at("package_sha256").get<decltype(rank.package_sha256)>();
    rank.activation_sha256 = row.at("activation_sha256").get<decltype(rank.activation_sha256)>();
    rank.profile_sha256 = row.at("profile_sha256").get<decltype(rank.profile_sha256)>();
    rank.subset_sha256 = row.at("subset_sha256").get<decltype(rank.subset_sha256)>();
    require(rank.global_rank==index && rank.node==nodes[index] && rank.stage==index/2 && rank.tp_rank==index%2 &&
      rank.layer_begin==(index/2)*20 && rank.layer_end==(index/2+1)*20 && rank.composition_sha256==p.composition_sha256);
    for (const auto* digest : {&rank.package_sha256,&rank.activation_sha256,&rank.profile_sha256,&rank.subset_sha256}) require(hex(*digest));
    for (std::size_t prior=0;prior<index;++prior) require(
      p.ranks[prior].package_sha256!=rank.package_sha256 && p.ranks[prior].activation_sha256!=rank.activation_sha256 &&
      p.ranks[prior].profile_sha256!=rank.profile_sha256 && p.ranks[prior].subset_sha256!=rank.subset_sha256);
  }
  return p;
}

nlohmann::json provenance_json(const SessionBackendInfo::Provenance& value) {
  if (const auto* pair = std::get_if<SessionBackendInfo::PairProvenance>(&value)) {
    const auto& p = *pair;
    p.validate_release_identity();
    Json result = Json{{"schema_version", p.schema_version}, {"kind", p.kind},
                                {"model_id", p.model_id}, {"source_revision", p.source_revision},
                                {"kernel_id", p.kernel_id}, {"target_sm", p.target_sm},
                                {"code_arch", p.code_arch}, {"overlay_sha256", p.overlay_sha256},
                                {"quantization_id", p.quantization_id},
                                {"package_sha256", p.package_sha256}, {"build_id", p.build_id},
                                {"activation_sha256", p.activation_sha256},
                                {"block_bytes", p.block_bytes},
                                {"workspace_bytes_per_token", p.workspace_bytes_per_token},
                                {"layout_sha256", p.layout_sha256}, {"served_model", p.served_model}};
    if (p.release_build_id) result["release_build_id"] = *p.release_build_id;
    if (p.schema_version == 3) {
      result["architecture_profile"] = *p.architecture_profile;
      result["composition_sha256"] = *p.composition_sha256;
      result["source_layout_sha256"] = *p.source_layout_sha256;
      if (p.overlay_sha256.empty()) result["overlay_sha256"] = nullptr;
    }
    return result;
  }
  const auto& p = std::get<SessionBackendInfo::PipelineProvenance>(value);
  Json result;
  result["schema_version"] = p.schema_version;
  result["kind"] = p.kind;
  result["architecture_profile"] = p.architecture_profile;
  result["execution_profile"] = p.execution_profile;
  result["model_id"] = p.model_id;
  result["source_revision"] = p.source_revision;
  result["served_model"] = p.served_model;
  result["composition_sha256"] = p.composition_sha256;
  result["source_lock_sha256"] = p.source_lock_sha256;
  result["source_layout_sha256"] = p.source_layout_sha256;
  result["overlay_manifest_sha256"] = p.overlay_manifest_sha256;
  result["kernel_layout_sha256"] = p.kernel_layout_sha256;
  result["target_sha256"] = p.target_sha256;
  result["release_build_id"] = p.release_build_id;
  result["topology_sha256"] = p.topology_sha256;
  result["performance_sha256"] = p.performance_sha256;
  result["transport_sha256"] = p.transport_sha256;
  result["performance_policy"]["joint_decode"] = p.performance_policy.joint_decode;
  result["performance_policy"]["speculation"] = p.performance_policy.speculation;
  result["performance_policy"]["lookahead"] = p.performance_policy.lookahead;
  result["performance_policy"]["prefill_overlap"] = p.performance_policy.prefill_overlap;
  result["performance_policy"]["prefill_mode"] = p.performance_policy.prefill_mode;
  result["performance_policy"]["quantum"] = p.performance_policy.quantum;
  result["performance_policy"]["duty_percent"] = p.performance_policy.duty_percent;
  result["performance_policy"]["paired_gathered_quant"] = p.performance_policy.paired_gathered_quant;
  result["ranks"] = Json::array();
  for (const auto& rank : p.ranks) {
    Json row;
    row["global_rank"] = rank.global_rank;
    row["node"] = rank.node;
    row["stage"] = rank.stage;
    row["tp_rank"] = rank.tp_rank;
    row["layer_begin"] = rank.layer_begin;
    row["layer_end"] = rank.layer_end;
    row["composition_sha256"] = rank.composition_sha256;
    row["package_sha256"] = rank.package_sha256;
    row["activation_sha256"] = rank.activation_sha256;
    row["profile_sha256"] = rank.profile_sha256;
    row["subset_sha256"] = rank.subset_sha256;
    result["ranks"].push_back(std::move(row));
  }
  static_cast<void>(pipeline_provenance_from_json(result));
  return result;
}

void serve_session_stdio(SessionEngine& engine, const SessionBackendInfo& info,
                         std::istream& input, std::ostream& output) {
  if (info.model_id.empty() || info.model_id.size() > 256 || info.vocab_size == 0 ||
      info.slot_positions.size() != engine.slot_count() || info.prefill_chunk == 0 ||
      std::any_of(info.slot_positions.begin(), info.slot_positions.end(),
                  [](std::uint64_t positions) { return positions < 2; }))
    throw std::invalid_argument("session backend capability differs");
  const auto write = [&output](const Json& event) {
    output << event.dump() << '\n' << std::flush;
    if (!output.good()) throw std::runtime_error("session backend output failed");
  };
  Json slots = Json::array();
  for (const auto positions : info.slot_positions)
    slots.push_back(Json{{"max_positions", positions}});
  auto ready = Json{{"schema_version", 2},
                    {"event", "backend_ready"},
                    {"model", info.model_id},
                    {"vocab_size", info.vocab_size},
                    {"slots", slots},
                    {"rollback", info.exact_rollback ? "exact" : "recompute"},
                    {"prefill_chunk", info.prefill_chunk},
                    {"sampling", engine.supports_sampling()},
                    // The engine forwards generate.rollback_points to the slots.
                    {"rollback_points", true},
                    // generate.fork_from starts a slot from another slot's state.
                    {"fork", engine.supports_fork()}};
  if (info.provenance) ready["provenance"] = provenance_json(*info.provenance);
  write(ready);

  auto shared = std::make_shared<Shared>();
  std::thread reader([shared, &input] { read_requests(shared, input); });
  try {
    for (;;) {
      Pending pending;
      {
        std::unique_lock lock(shared->mutex);
        shared->ready.wait(lock, [&] { return shared->closed || !shared->queue.empty(); });
        if (shared->queue.empty()) break;
        pending = std::move(shared->queue.front());
        shared->queue.pop_front();
      }
      const auto& id = pending.command.request_id;
      const auto event = [&id](const char* kind) {
        return Json{{"schema_version", 2}, {"event", kind}, {"request_id", id}};
      };
      if (!pending.error.empty()) {
        auto error = event("error");
        error["message"] = pending.error;
        write(error);
        continue;
      }
      GenerateObserver observer;
      observer.prefilled = [&](std::size_t reused, std::size_t position) {
        auto line = event("prefilled");
        line["reused"] = reused;
        line["position"] = position;
        write(line);
      };
      observer.progress = [&](std::size_t position) {
        auto line = event("progress");
        line["position"] = position;
        write(line);
      };
      observer.token = [&](std::int64_t token) {
        auto line = event("token");
        line["token_id"] = token;
        write(line);
        return true;
      };
      if (info.watch_request) info.watch_request(pending.cancel.get());
      observer.admitted = [&] { if (info.request_begin) info.request_begin(id); };
      try {
        const auto result = engine.generate(pending.command, observer, *pending.cancel);
        auto done = event("done");
        done["stop_reason"] = stop_name(result.stop);
        done["position"] = result.position;
        done["reused"] = result.reused;
        done["digest"] = digest_hex(result.digest);
        done["completion_tokens"] = result.completion_tokens;
        done["forward_steps"] = result.forward_steps;
        // Echo of the parameters the tokens were drawn with.
        if (!pending.command.sampling.greedy())
          done["sampling"] = sampling_json(pending.command.sampling);
        if (info.request_stats) {
          try {
            auto stats = Json::parse(info.request_stats(id), nullptr, false);
            if (stats.is_object()) done["stats"] = std::move(stats);
          } catch (...) {
            // Statistics never change a request's outcome.
          }
        }
        write(done);
      } catch (const RequestRejected& failure) {
        // Admission failed before any model/history mutation. Preserve the
        // existing slot (including a provisional verify awaiting resolution).
        auto error = event("error");
        error["message"] = failure.what();
        write(error);
      } catch (const std::exception& failure) {
        if (info.fatal_model_errors) throw;
        // Actual model failures leave state unknown: recover an empty slot.
        if (pending.command.slot < engine.slot_count()) engine.recover(pending.command.slot);
        auto error = event("error");
        error["message"] = failure.what();
        write(error);
      }
      if (info.watch_request) info.watch_request(nullptr);
      std::lock_guard lock(shared->mutex);
      shared->flags.erase(id);
    }
  } catch (...) {
    // The reader may be blocked on input; it owns its state and is detached.
    reader.detach();
    throw;
  }
  reader.join();
}

}  // namespace mirage::model_service
