// Output-invariant speculative decoding, host side (V3; design
// docs/plans/deepseek-v41-speculative-decode.md §1-§3): the prompt-lookup drafter
// and the acceptance rule. Header-only, no CUDA.
//
// Drafter (V10 §14): for n = nmax .. nmin, the most recent earlier occurrence of
// the last n tokens of the history; the draft is the up-to-k tokens that followed
// it. The longest matching n wins; within one n the most recent occurrence.
//
// Acceptance: a verify forward runs rows j = 0 .. w-1 at positions p0 + j with
// inputs d_j (d_0 = the real next input, d_1.. the draft). Row j's token t_j is
// drawn from row j's logits at position p0 + j (the sampler is keyed by the
// absolute position, so t_j is the token sequential decoding draws there). Rows
// are accepted while t_j == d_{j+1}; the first mismatch, the first invalid row
// (miss-aware truncation, §3), a stop token or the row budget ends the forward.
// Emitted tokens are t_0 .. t_{e-1}, exactly the sequential ones; rows 0 .. e-1
// stay in the state, the rest are rolled back.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace mirage::tp2_serving {

struct DraftConfig final {
  std::size_t nmin{2}, nmax{5}, k{4};
};

// Incremental prompt-lookup index over a token history that grows by append()
// and shrinks by truncate() (rollback, prefix reuse). Entries are positions of
// n-gram ends; truncation removes the indexed tail and reclaims excess capacity.
// Append indexes only new positions, never rebuilding the retained prefix.
class PromptLookup final {
 public:
  explicit PromptLookup(DraftConfig config = {}) : config_(config) {
    if (config_.nmin < 1 || config_.nmax < config_.nmin || config_.nmax > max_n || config_.k == 0)
      throw std::invalid_argument("prompt lookup: need 1 <= nmin <= nmax <= 8 and k >= 1");
    maps_.resize(config_.nmax + 1);
  }

  [[nodiscard]] const DraftConfig& config() const noexcept { return config_; }
  [[nodiscard]] std::size_t size() const noexcept { return tokens_.size(); }
  [[nodiscard]] std::span<const std::int64_t> tokens() const noexcept { return tokens_; }

  void append(std::int64_t token) {
    index_through(tokens_.size());  // every n-gram ending at the current last token
    tokens_.push_back(token);
  }
  void append(std::span<const std::int64_t> tokens) {
    for (const auto token : tokens) append(token);
  }
  // Keep the first `length` tokens.
  void truncate(std::size_t length) {
    if (length >= tokens_.size()) return;
    if (length == 0) {
      reset();
      return;
    }
    // Ends are ordered within each hash bucket. Remove the tail while its
    // tokens still exist, so each end can find the same key as on append.
    while (indexed_ > length) {
      const std::size_t end = --indexed_;
      for (std::size_t n = config_.nmin; n <= config_.nmax && n <= end + 1; ++n) {
        auto& map = maps_[n];
        const auto gram = std::span<const std::int64_t>(tokens_).subspan(end + 1 - n, n);
        const auto found = map.find(hash(gram));
        auto& ends = found->second;
        ends.pop_back();
        if (ends.empty()) map.erase(found);
        else reclaim_capacity(ends);
      }
    }
    tokens_.resize(length);
    reclaim_capacity(tokens_);
    for (auto& map : maps_) {
      if (map.empty()) Index{}.swap(map);
      else if (map.bucket_count() / 4 > map.size()) map.rehash(map.size());
    }
  }
  void reset() {
    std::vector<std::int64_t>{}.swap(tokens_);
    indexed_ = 0;
    for (auto& map : maps_) Index{}.swap(map);
  }

  // Writes the draft (<= k tokens) to `out` and returns its length (0: none).
  std::size_t draft(std::span<std::int64_t> out) const {
    const std::size_t length = tokens_.size();
    const std::size_t want = std::min(config_.k, out.size());
    if (want == 0) return 0;
    for (std::size_t n = std::min(config_.nmax, length); n >= config_.nmin; --n) {
      const auto suffix = std::span<const std::int64_t>(tokens_).subspan(length - n, n);
      const auto found = maps_[n].find(hash(suffix));
      if (found != maps_[n].end()) {
        const auto& ends = found->second;
        // Most recent valid earlier end (< length - 1: not the suffix itself).
        for (auto entry = ends.rbegin(); entry != ends.rend(); ++entry) {
          const std::size_t end = *entry;
          if (end + 1 >= length || end + 1 < n) continue;
          if (!std::equal(suffix.begin(), suffix.end(), tokens_.begin() + static_cast<std::ptrdiff_t>(end + 1 - n)))
            continue;  // a hash collision
          const std::size_t count = std::min(want, length - 1 - end);
          std::copy_n(tokens_.begin() + static_cast<std::ptrdiff_t>(end + 1), count, out.begin());
          return count;
        }
      }
      if (n == 1) break;
    }
    return 0;
  }

 private:
  using Index = std::unordered_map<std::uint64_t, std::vector<std::size_t>>;
  static constexpr std::size_t max_n = 8;
  template <class T>
  static void reclaim_capacity(std::vector<T>& values) {
    // Geometric slack avoids copying a long retained prefix on every rollback.
    if (values.capacity() / 4 > values.size()) std::vector<T>(values).swap(values);
  }
  static std::uint64_t hash(std::span<const std::int64_t> gram) noexcept {
    std::uint64_t h = 0xcbf29ce484222325ULL ^ gram.size();
    for (const auto token : gram) {
      h ^= static_cast<std::uint64_t>(token) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      h *= 0x100000001b3ULL;
    }
    return h;
  }
  // Index the n-grams ending at every position < `limit` not indexed yet.
  void index_through(std::size_t limit) {
    for (; indexed_ < limit; ++indexed_) {
      const std::size_t end = indexed_;
      for (std::size_t n = config_.nmin; n <= config_.nmax && n <= end + 1; ++n) {
        const auto gram = std::span<const std::int64_t>(tokens_).subspan(end + 1 - n, n);
        maps_[n][hash(gram)].push_back(end);
      }
    }
  }

  DraftConfig config_;
  std::vector<std::int64_t> tokens_;
  std::size_t indexed_{};  // n-grams ending at positions < indexed_ are in the maps
  std::vector<Index> maps_;
};

// The acceptance rule. inputs: d_0 .. d_{w-1}; drawn: t_0 .. t_{w-1}; valid: the
// rows both ranks computed exactly (min over the ranks of the first invalid row;
// >= 1, row 0 is never speculative); stop(t): true if t ends the generation
// (EOS, a stop sequence's last token, the token budget). Returns e >= 1: emit
// t_0 .. t_{e-1}, keep rows 0 .. e-1.
inline std::size_t accepted_rows(std::span<const std::int64_t> inputs, std::span<const std::int64_t> drawn,
                                 std::size_t valid, const std::function<bool(std::int64_t)>& stop = {}) {
  if (inputs.empty() || drawn.size() != inputs.size() || valid == 0 || valid > inputs.size())
    throw std::invalid_argument("speculative acceptance: rows differ");
  std::size_t row = 0;
  for (;; ++row) {
    const bool last = row + 1 == valid;
    if (last || (stop && stop(drawn[row])) || drawn[row] != inputs[row + 1]) return row + 1;
  }
}

}  // namespace mirage::tp2_serving
