// S1 (docs/plans/2026-10-27-a4-paged-experts.md "S1: decode prefetch, eviction
// and the two-layer ring"): the decode prefetch policy of a paged TP4 rank
// (a routed-Expert pool admitted with full_expert_residency false; A4).
// Host-only: no CUDA. A fully resident rank never builds a Planner and keeps
// lookahead off, so production's path is unchanged.
//
// While layer L computes, the rank asks its pool for layer L+1's (and L+2's)
// likely Experts as speculative reads (PackageRuntime::speculate: behind every
// demand read, ring slots or free cache slots only, never an eviction, never a
// wait, a guess still queued when its layer is demanded becomes demand, one
// queued after its layer passed is dropped unread). Speculation only decides
// which blocks are already in device memory when a layer's real Router ids
// arrive; the routes, the bytes bound to them and the colsplit4 arithmetic are
// the real Router's, so output bits do not depend on any of this.
//
// Hint sources, in priority order (Planner::plan):
//   1. lookahead L+1: the resident Plugin's lookahead Routers (the Routers of
//      L+1 and L+2 applied to layer L's Router input, plugin.cpp
//      launch_lookahead) - an approximation of the next layers' routes, used
//      only as hints. When L's lookahead is not ready in time, the L+2 guesses
//      made at L-1 stand in for L+1;
//   2. previous L+1: the previous one-row step's routes at L+1 (temporal
//      locality). Under LRU those blocks are nearly always still resident (they
//      are the most recently used), so this source mostly starts no reads; off
//      by default, kept for the window A/B;
//   3. lookahead L+2.
// Duplicates are dropped; the pool skips resident and in-flight keys and starts
// at most `cap` reads per layer.
//
// Agreement (the world-4 verification of the lookahead Routers): when layer L's
// real routes arrive, the Planner scores what each source guessed for L (one
// layer earlier) against them; the paging line prints the recall per source.
#pragma once

#include "mirage/package_runtime.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace mirage::experiments::deepseek_v41::serve::paged_prefetch {

inline constexpr std::uint32_t layers = 40;
inline constexpr std::uint32_t experts = 384;
inline constexpr std::size_t top_k = 6;
// The lookahead Plugin's ids of one layer: [L+1 top-6 by score, L+2 top-6]; -1: not computed.
inline constexpr std::size_t lookahead_ids = 2 * top_k;
// Candidates of one layer: 6 (L+1 lookahead) + 6 (previous) + 6 (L+2 lookahead).
inline constexpr std::size_t max_candidates = 3 * top_k;
inline constexpr std::size_t max_cap = 24;

struct Config final {
  bool lookahead{false};         // MIRAGE_V41_PAGED_LOOKAHEAD (0|1, default 0: window 6 measured -8 % on 2 Sparks)
  bool previous{false};          // MIRAGE_V41_PAGED_PREVIOUS (0|1, default 0)
  std::size_t cap{4};            // MIRAGE_V41_PAGED_PREFETCH_CAP: reads started per layer (0..24, default 4)
  std::size_t k{top_k};          // MIRAGE_V41_PAGED_PREFETCH_K: lookahead ids per depth (1..6, default 6)
  std::uint32_t wait_us{1000};   // MIRAGE_V41_PAGED_LOOKAHEAD_WAIT_US: longest poll per layer (0..10000)
  // Any hint source that can start a read.
  [[nodiscard]] bool active() const noexcept { return cap != 0 && (lookahead || previous); }
  // The lookahead Routers are worth computing (the activation's lookahead_enabled).
  [[nodiscard]] bool lookahead_routers() const noexcept { return cap != 0 && lookahead; }
};

namespace detail {
[[nodiscard]] inline std::uint64_t number(const char* name, const char* text, std::uint64_t fallback,
                                          std::uint64_t minimum, std::uint64_t maximum) {
  if (text == nullptr || *text == '\0') return fallback;
  std::uint64_t value = 0;
  const std::string_view digits(text);
  for (const char c : digits) {
    if (c < '0' || c > '9' || value > maximum) {
      value = maximum + 1;
      break;
    }
    value = value * 10 + static_cast<std::uint64_t>(c - '0');
  }
  if (digits.size() > 6 || value < minimum || value > maximum)
    throw std::invalid_argument(std::string(name) + " must be an integer in [" + std::to_string(minimum) + ", " +
                                std::to_string(maximum) + "]");
  return value;
}
}  // namespace detail

// The paged rank's prefetch policy from these switch values (nullptr or "": the default).
[[nodiscard]] inline Config config_from(const char* lookahead, const char* previous, const char* cap, const char* k,
                                        const char* wait_us) {
  Config config;
  config.lookahead = detail::number("MIRAGE_V41_PAGED_LOOKAHEAD", lookahead, 0, 0, 1) == 1;
  config.previous = detail::number("MIRAGE_V41_PAGED_PREVIOUS", previous, 0, 0, 1) == 1;
  config.cap = static_cast<std::size_t>(detail::number("MIRAGE_V41_PAGED_PREFETCH_CAP", cap, 4, 0, max_cap));
  config.k = static_cast<std::size_t>(detail::number("MIRAGE_V41_PAGED_PREFETCH_K", k, top_k, 1, top_k));
  config.wait_us =
      static_cast<std::uint32_t>(detail::number("MIRAGE_V41_PAGED_LOOKAHEAD_WAIT_US", wait_us, 1000, 0, 10000));
  return config;
}
[[nodiscard]] inline Config config_from_environment() {
  return config_from(std::getenv("MIRAGE_V41_PAGED_LOOKAHEAD"), std::getenv("MIRAGE_V41_PAGED_PREVIOUS"),
                     std::getenv("MIRAGE_V41_PAGED_PREFETCH_CAP"), std::getenv("MIRAGE_V41_PAGED_PREFETCH_K"),
                     std::getenv("MIRAGE_V41_PAGED_LOOKAHEAD_WAIT_US"));
}

// S1 eviction default: a paged pool evicts by decayed LFU with prefill hits
// scored (V10: LFU -7 % decode misses; V7m: prefill LFU 1 -6 % decode and -17 %
// prefill misses), unless the switch is set. A full pool (production) never
// evicts and keeps exactly the switch it was given.
// Window 6 (2026-10-27, 2 Sparks): lookahead + LFU together measured 5.19 vs 5.64 tok/s for the A4 defaults, so
// the defaults stay A4's (LRU, prefill not scored); the switches still select LFU / prefill scoring.
[[nodiscard]] inline const char* eviction_switch(bool /*paged*/, const char* evict) noexcept { return evict; }
[[nodiscard]] inline const char* prefill_lfu_switch(bool /*paged*/, const char* score) noexcept { return score; }

// Since the start; one writer (the planning thread), any reader.
struct Tally final {
  std::atomic<std::uint64_t> scored{};               // layers whose real routes were scored
  std::atomic<std::uint64_t> lookahead_layers{}, lookahead_hits{};  // layers with a lookahead guess; true ids guessed
  std::atomic<std::uint64_t> previous_layers{}, previous_hits{};
  std::atomic<std::uint64_t> union_layers{}, union_hits{};
  std::atomic<std::uint64_t> ready{}, fallback{}, absent{};  // lookahead at plan time: ready, L+2 stand-in, none
  std::atomic<std::uint64_t> planned{}, candidates{};        // layers planned with reads allowed; keys offered
};
struct TallySnapshot final {
  std::uint64_t scored, lookahead_layers, lookahead_hits, previous_layers, previous_hits, union_layers, union_hits,
      ready, fallback, absent, planned, candidates;
};
[[nodiscard]] inline TallySnapshot snapshot(const Tally& t) noexcept {
  const auto r = [](const std::atomic<std::uint64_t>& v) { return v.load(std::memory_order_relaxed); };
  return {r(t.scored),     r(t.lookahead_layers), r(t.lookahead_hits), r(t.previous_layers),
          r(t.previous_hits), r(t.union_layers), r(t.union_hits), r(t.ready),
          r(t.fallback),   r(t.absent),           r(t.planned),        r(t.candidates)};
}

// One rank's decode prefetch state; every call from one thread (the store's
// speculator thread when the lookahead Routers run, else the decode thread).
class Planner final {
 public:
  explicit Planner(Config config) : config_(config) {}

  [[nodiscard]] const Config& config() const noexcept { return config_; }
  [[nodiscard]] const Tally& tally() const noexcept { return tally_; }

  // Layer `layer` of a one-row step (session, position) got its real routes
  // (6 ids). Scores the guesses made for it and remembers the routes.
  // `lookahead`: the Plugin's 12 ids of this layer when ready, else null. With
  // `issue`, returns this layer's candidates in priority order (valid until the
  // next call); otherwise (a layer the speculator skipped) only records.
  [[nodiscard]] std::span<const mirage::ExpertKey> plan(std::uint64_t session, std::uint64_t position,
                                                        std::uint32_t layer, std::span<const std::uint32_t> routes,
                                                        const std::int32_t* lookahead, bool issue) {
    count_ = 0;
    if (layer >= layers || routes.size() != top_k) return {};
    score(session, position, layer, routes);
    auto& memory = previous_[layer];
    std::copy(routes.begin(), routes.end(), memory.ids.begin());
    memory.session = session;
    memory.position = position;
    memory.valid = true;
    // This layer's guesses for L+1 (the lookahead, or the L+2 guess made one
    // layer ago when it is late) and L+2, kept for scoring whether or not
    // reads are issued (copied: the stand-in is overwritten below).
    std::array<std::int32_t, top_k> next{}, after{};
    bool has_next = false, has_after = false;
    const auto some = [](const std::array<std::int32_t, top_k>& ids) {
      return std::any_of(ids.begin(), ids.end(), [](std::int32_t id) { return id >= 0; });
    };
    if (lookahead != nullptr) {
      std::copy(lookahead, lookahead + top_k, next.begin());
      std::copy(lookahead + top_k, lookahead + lookahead_ids, after.begin());
      has_next = some(next);  // a depth the Plugin did not score is all -1
      has_after = some(after);
    } else if (layer + 1 < layers && stand_in_[layer + 1].matches(session, position)) {
      next = stand_in_[layer + 1].ids;
      has_next = true;
    }
    if (issue && config_.lookahead) {
      tally_.ready.fetch_add(lookahead != nullptr ? 1 : 0, std::memory_order_relaxed);
      tally_.fallback.fetch_add(lookahead == nullptr && has_next ? 1 : 0, std::memory_order_relaxed);
      tally_.absent.fetch_add(has_next ? 0 : 1, std::memory_order_relaxed);
    }
    if (layer + 1 < layers) {
      remember(guess_[layer + 1], has_next ? next.data() : nullptr, session, position);
      stand_in_[layer + 1].valid = false;  // consumed, or stale
    }
    if (layer + 2 < layers) remember(stand_in_[layer + 2], has_after ? after.data() : nullptr, session, position);
    if (!issue) return {};
    if (layer + 1 < layers) {
      if (config_.lookahead && has_next) add(layer + 1, next.data(), config_.k);
      const auto& before = previous_[layer + 1];
      if (config_.previous && before.valid && before.session == session && before.position < position)
        add(layer + 1, before.ids.data(), top_k);  // all six: k limits the lookahead's score order only
    }
    if (layer + 2 < layers && config_.lookahead && has_after) add(layer + 2, after.data(), config_.k);
    tally_.planned.fetch_add(1, std::memory_order_relaxed);
    tally_.candidates.fetch_add(count_, std::memory_order_relaxed);
    return {candidates_.data(), count_};
  }

 private:
  struct Guess final {
    std::array<std::int32_t, top_k> ids{};
    std::uint64_t session{}, position{};
    bool valid{};
    [[nodiscard]] bool matches(std::uint64_t s, std::uint64_t p) const noexcept {
      return valid && session == s && position == p;
    }
  };
  struct Routes final {
    std::array<std::uint32_t, top_k> ids{};
    std::uint64_t session{}, position{};
    bool valid{};
  };

  void remember(Guess& guess, const std::int32_t* ids, std::uint64_t session, std::uint64_t position) const noexcept {
    guess.valid = ids != nullptr;
    if (ids == nullptr) return;
    for (std::size_t i = 0; i < top_k; ++i) guess.ids[i] = i < config_.k ? ids[i] : -1;
    guess.session = session;
    guess.position = position;
  }

  void score(std::uint64_t session, std::uint64_t position, std::uint32_t layer,
             std::span<const std::uint32_t> routes) {
    tally_.scored.fetch_add(1, std::memory_order_relaxed);
    const auto truth = [&](std::int64_t id) {
      return id >= 0 && std::find(routes.begin(), routes.end(), static_cast<std::uint32_t>(id)) != routes.end();
    };
    std::array<bool, top_k> found{};
    bool any = false;
    const auto& guess = guess_[layer];
    if (guess.matches(session, position)) {
      any = true;
      std::uint64_t hits = 0;
      for (const auto id : guess.ids)
        for (std::size_t i = 0; i < top_k; ++i)
          if (id >= 0 && routes[i] == static_cast<std::uint32_t>(id) && !found[i]) {
            found[i] = true;
            ++hits;
          }
      tally_.lookahead_layers.fetch_add(1, std::memory_order_relaxed);
      tally_.lookahead_hits.fetch_add(hits, std::memory_order_relaxed);
    }
    const auto& memory = previous_[layer];
    if (memory.valid && memory.session == session && memory.position < position) {
      any = true;
      std::uint64_t hits = 0;
      for (const auto id : memory.ids) {
        if (!truth(id)) continue;
        ++hits;
        for (std::size_t i = 0; i < top_k; ++i)
          if (routes[i] == id) found[i] = true;
      }
      tally_.previous_layers.fetch_add(1, std::memory_order_relaxed);
      tally_.previous_hits.fetch_add(hits, std::memory_order_relaxed);
    }
    if (any) {
      tally_.union_layers.fetch_add(1, std::memory_order_relaxed);
      tally_.union_hits.fetch_add(static_cast<std::uint64_t>(std::count(found.begin(), found.end(), true)),
                                  std::memory_order_relaxed);
    }
  }

  // The first `limit` of `ids` (out-of-range ids skipped), de-duplicated.
  template <typename Id>
  void add(std::uint32_t target, const Id* ids, std::size_t limit) noexcept {
    for (std::size_t i = 0; i < top_k && i < limit; ++i) {
      const auto id = static_cast<std::int64_t>(ids[i]);
      if (id < 0 || id >= static_cast<std::int64_t>(experts)) continue;
      const mirage::ExpertKey key{target, static_cast<std::uint32_t>(id)};
      const auto end = candidates_.begin() + static_cast<std::ptrdiff_t>(count_);
      if (std::find(candidates_.begin(), end, key) != end) continue;
      if (count_ < candidates_.size()) candidates_[count_++] = key;
    }
  }

  Config config_;
  Tally tally_;
  std::array<Routes, layers> previous_{};
  std::array<Guess, layers> guess_{};     // lookahead guess for layer l (made at l - 1)
  std::array<Guess, layers> stand_in_{};  // L+2 guess for layer l (made at l - 2), the late fallback
  std::array<mirage::ExpertKey, max_candidates> candidates_{};
  std::size_t count_{};
};

// One stderr line of the prefetch since the previous one: per-source recall of
// the next layer's real routes (guessed ids / 6 per guessed layer), how often
// the lookahead was ready, and the pool's speculative-read counters.
[[nodiscard]] inline std::string prefetch_line(std::uint32_t rank, const TallySnapshot& now, const TallySnapshot& last,
                                               const mirage::ExpertStoreCounters& pool,
                                               const mirage::ExpertStoreCounters& pool_last) {
  const auto d = [](std::uint64_t a, std::uint64_t b) { return a >= b ? a - b : 0; };
  const auto fixed = [](double value) {
    const auto scaled = static_cast<std::uint64_t>(value * 1000.0 + 0.5);
    const auto fraction = std::to_string(scaled % 1000);
    return std::to_string(scaled / 1000) + "." + std::string(3 - fraction.size(), '0') + fraction;
  };
  const auto recall = [&](std::uint64_t hits, std::uint64_t hits_last, std::uint64_t layers_now,
                          std::uint64_t layers_last) {
    const auto n = d(layers_now, layers_last);
    return n == 0 ? std::string("-") : fixed(static_cast<double>(d(hits, hits_last)) / static_cast<double>(n * top_k));
  };
  return "[v41-paged-prefetch] rank=" + std::to_string(rank) + " layers=" + std::to_string(d(now.scored, last.scored)) +
         " recall lookahead=" + recall(now.lookahead_hits, last.lookahead_hits, now.lookahead_layers, last.lookahead_layers) +
         " previous=" + recall(now.previous_hits, last.previous_hits, now.previous_layers, last.previous_layers) +
         " union=" + recall(now.union_hits, last.union_hits, now.union_layers, last.union_layers) +
         " lookahead ready=" + std::to_string(d(now.ready, last.ready)) +
         " stand_in=" + std::to_string(d(now.fallback, last.fallback)) +
         " absent=" + std::to_string(d(now.absent, last.absent)) +
         " candidates=" + std::to_string(d(now.candidates, last.candidates)) +
         " | spec issued=" + std::to_string(d(pool.spec_issued, pool_last.spec_issued)) +
         " used=" + std::to_string(d(pool.spec_used, pool_last.spec_used)) +
         " promoted=" + std::to_string(d(pool.spec_promoted, pool_last.spec_promoted)) +
         " cancelled=" + std::to_string(d(pool.spec_cancelled, pool_last.spec_cancelled)) +
         " wasted=" + std::to_string(d(pool.spec_wasted, pool_last.spec_wasted)) + " (since the previous line)";
}

}  // namespace mirage::experiments::deepseek_v41::serve::paged_prefetch
