#include "session_backend_service.hpp"

#include "strict_json.hpp"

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
constexpr std::size_t max_request_tokens = 1U << 21;
constexpr std::size_t max_rollback_points = 16;

void reject_unless(bool condition, std::string_view reason) {
  if (!condition) throw RequestRejected(std::string(reason));
}

std::string digest_hex(std::uint64_t digest) {
  static constexpr char digits[] = "0123456789abcdef";
  std::string text(16, '0');
  for (int index = 15; index >= 0; --index) {
    text[static_cast<std::size_t>(index)] = digits[digest & 0xfU];
    digest >>= 4;
  }
  return text;
}

std::uint64_t parse_digest(const Json& value) {
  reject_unless(value.is_string(), "keep_digest differs");
  const auto& text = value.get_ref<const std::string&>();
  reject_unless(text.size() == 16, "keep_digest differs");
  std::uint64_t digest{};
  for (const char c : text) {
    digest <<= 4;
    if (c >= '0' && c <= '9') digest |= static_cast<std::uint64_t>(c - '0');
    else if (c >= 'a' && c <= 'f') digest |= static_cast<std::uint64_t>(c - 'a' + 10);
    else throw RequestRejected("keep_digest differs");
  }
  return digest;
}

std::uint64_t unsigned_field(const Json& document, const char* name) {
  const auto& value = document.at(name);
  reject_unless(value.is_number_unsigned() ||
                    (value.is_number_integer() && value.get<std::int64_t>() >= 0),
                std::string(name) + " differs");
  return value.get<std::uint64_t>();
}

std::vector<std::int64_t> token_array(const Json& document, const char* name) {
  const auto& value = document.at(name);
  reject_unless(value.is_array() && value.size() <= max_request_tokens,
                std::string(name) + " differs");
  std::vector<std::int64_t> tokens;
  tokens.reserve(value.size());
  for (const auto& item : value) {
    reject_unless(item.is_number_unsigned() ||
                      (item.is_number_integer() && item.get<std::int64_t>() >= 0),
                  std::string(name) + " contains a non-token");
    const auto token = item.get<std::uint64_t>();
    reject_unless(token <= static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()),
                  std::string(name) + " contains a non-token");
    tokens.push_back(static_cast<std::int64_t>(token));
  }
  return tokens;
}

double number_field(const Json& value, const char* name) {
  reject_unless(value.is_number(), std::string("sampling.") + name + " differs");
  return value.get<double>();
}

// Optional "sampling": {"temperature": T, "top_p": P, "top_k": K, "seed": S};
// temperature is required, the rest default to 1, 0 and 0.
SamplingParams sampling_field(const Json& value) {
  reject_unless(value.is_object() && value.contains("temperature"), "sampling differs");
  for (const auto& item : value.items())
    reject_unless(item.key() == "temperature" || item.key() == "top_p" ||
                      item.key() == "top_k" || item.key() == "seed",
                  "sampling field differs");
  SamplingParams sampling;
  const double temperature = number_field(value.at("temperature"), "temperature");
  reject_unless(std::isfinite(temperature) && temperature >= 0.0 && temperature <= 1000.0,
                "sampling.temperature must be in [0, 1000]");
  sampling.temperature = static_cast<float>(temperature);
  if (value.contains("top_p")) {
    const double top_p = number_field(value.at("top_p"), "top_p");
    reject_unless(std::isfinite(top_p) && top_p > 0.0 && top_p <= 1.0,
                  "sampling.top_p must be in (0, 1]");
    sampling.top_p = static_cast<float>(top_p);
  }
  if (value.contains("top_k")) {
    const auto top_k = unsigned_field(value, "top_k");
    reject_unless(top_k <= std::numeric_limits<std::uint32_t>::max(), "sampling.top_k differs");
    sampling.top_k = static_cast<std::uint32_t>(top_k);
  }
  if (value.contains("seed")) sampling.seed = unsigned_field(value, "seed");
  return sampling;
}

Json sampling_json(const SamplingParams& sampling) {
  return Json{{"temperature", static_cast<double>(sampling.temperature)},
              {"top_p", static_cast<double>(sampling.top_p)},
              {"top_k", sampling.top_k},
              {"seed", sampling.seed}};
}

const char* stop_name(SessionStopReason stop) {
  switch (stop) {
    case SessionStopReason::eos: return "eos";
    case SessionStopReason::max_new_tokens: return "max_new_tokens";
    case SessionStopReason::cancelled: return "cancelled";
  }
  return "cancelled";
}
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

SessionEngine::SessionEngine(std::vector<SlotModel*> slots, std::uint64_t vocab_size)
    : slots_(std::move(slots)), histories_(slots_.size()),
      writers_(slots_.size()), readers_(slots_.size()), needs_recovery_(slots_.size()),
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
  if (sampling_cursor_ == id) sampling_cursor_ = 0;
  cursors_.erase(found);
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
  reject_unless(std::all_of(command.append.begin(), command.append.end(), valid) &&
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
    reject_unless(writers_[*fork] == 0, "fork source is busy");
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
    auto result = cursor.result;
    result.stop = stop;
    result.position = history.tokens.size();
    result.digest = history.digests.back();
    retire(id);
    return result;
  };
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
      } else if (model.state_lost() || command.keep < history.tokens.size()) {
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
      cursor.replay = std::move(replay);
      cursor.replay_offset = 0;
      cursor.result.reused = 0;
      cursor.hints_marked = false;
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
      ++cursor.result.forward_steps;
      for (const auto token : tokens) history.push(token);
      cursor.replay_offset += count;
      if (cancelled()) return finish(SessionStopReason::cancelled);
      progress();
      return std::nullopt;
    }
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
    if (cursor.append_offset < command.append.size()) {
      const auto count = std::min(limit, command.append.size() - cursor.append_offset);
      const auto tokens = std::span<const std::int64_t>(command.append).subspan(cursor.append_offset, count);
      const bool last = cursor.append_offset + count == command.append.size();
      if (cancelled()) return finish(SessionStopReason::cancelled);
      const auto next = model.run(tokens, last);
      ++cursor.result.forward_steps;
      for (const auto token : tokens) history.push(token);
      cursor.append_offset += count;
      if (last) cursor.sampled = next;
      if (cancelled()) return finish(SessionStopReason::cancelled);
      progress();
      if (!last) return std::nullopt;
    } else if (cursor.pending_feed) {
      const auto feed = *cursor.pending_feed;
      if (cancelled()) return finish(SessionStopReason::cancelled);
      cursor.sampled = model.run(std::span<const std::int64_t>(&feed, 1), true);
      ++cursor.result.forward_steps;
      history.push(feed);
      cursor.pending_feed.reset();
      if (cancelled()) return finish(SessionStopReason::cancelled);
    }
    if (!cursor.prefilled) {
      cursor.prefilled = true;
      if (observer.prefilled) observer.prefilled(cursor.result.reused, history.tokens.size());
    }
    if (cancelled()) return finish(SessionStopReason::cancelled);
    const auto next = cursor.sampled.value();
    if (std::find(command.eos_ids.begin(), command.eos_ids.end(), next) != command.eos_ids.end())
      return finish(SessionStopReason::eos);
    if (next < 0 || static_cast<std::uint64_t>(next) >= vocab_size_)
      throw std::runtime_error("model greedy token is outside the vocabulary");
    if (observer.token && !observer.token(next)) return finish(SessionStopReason::cancelled);
    ++cursor.result.completion_tokens;
    cursor.pending_feed = next;
    cursor.sampled.reset();
    if (cursor.result.completion_tokens == command.max_new_tokens)
      return finish(SessionStopReason::max_new_tokens);
    if (cancelled()) return finish(SessionStopReason::cancelled);
    return std::nullopt;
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
  write(Json{{"schema_version", 2},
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
             {"fork", engine.supports_fork()}});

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
