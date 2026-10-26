#pragma once

// D1: suffix drafts beside the DSpark drafter (MIRAGE_V41_DSPARK_SUFFIX, default 1;
// 0 = the DSpark drafts unchanged). Agentic coding copies long runs of earlier
// tokens (Edit old_string from a Read, paths, commands, code that is rewritten
// with small changes); a longest-suffix match over the slot's own token history
// (prompt + everything generated in the session) predicts those runs better
// than a 5-token drafter and up to the verify span's rows (16 since D2).
//
// SuffixLayer wraps the replica hooks on EVERY rank (after DrafterBridge::install):
//  * the forward hooks (step / chunk / prefill / verify / commit / joint_verify /
//    joint_commit) and the drafter's state hooks (draft_truncate / fork / clear)
//    keep each slot's token history = the tokens fed at positions 0 .. P-1;
//  * hooks.draft runs the DSpark draft step first (its window update is always
//    needed), then, when a token was drawn, looks up the longest earlier
//    occurrence of the history's suffix (+ the drawn token). Mode extend (1,
//    default): when that occurrence's continuation equals all of DSpark's
//    drafts, its next tokens are appended (up to max_draft_rows - 1 = 15 drafts
//    = the span's 16 rows). Mode replace (2, A/B): the continuation replaces DSpark's drafts
//    when its estimated rate is higher. Suffix positions carry confidence
//    logits from the layer's acceptance table, so the replica's k rule
//    (DsparkSchedule) picks the length with the measured T(k).
//
// Rank identity: every decision is a function of token data only (histories, the
// DSpark drafts — which the replica checks across ranks — and acceptance counts
// learned from committed tokens), never of wall time or DSpark confidences, so
// every rank produces the same drafts and the followers' drafts_match holds.
// Every rank must run the same MIRAGE_V41_DSPARK_SUFFIX value (tp4.sh passes one
// environment to all four); a mismatch fails closed at the first verify
// ("DSpark drafts differ"). Outputs are unchanged by construction: the verify
// keeps a draft row only when it equals the target's own token.

#include "../../../modules/tp2_serving/session_replica.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mirage::experiments::deepseek_v41::serve::dspark {

// One slot's token history with a longest-suffix index: for every n in
// kOrders, the most recent end of each n-gram plus, per position, the previous
// end of the same n-gram (so truncation restores the index exactly).
class SuffixIndex final {
 public:
  static constexpr std::array<std::size_t, 5> kOrders{1, 2, 4, 8, 16};
  static constexpr std::size_t kMaxMatch = 64;
  static constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();

  [[nodiscard]] std::size_t size() const noexcept { return tokens_.size(); }
  [[nodiscard]] std::span<const std::int64_t> tokens() const noexcept { return tokens_; }

  void append(std::int64_t token) {
    if (tokens_.size() >= kNone - 1) throw std::runtime_error("suffix drafter: history too long");
    tokens_.push_back(token);
    const auto end = static_cast<std::uint32_t>(tokens_.size() - 1);
    for (std::size_t o = 0; o < kOrders.size(); ++o) {
      const auto n = kOrders[o];
      auto& prev = prev_[o];
      if (end + 1 < n) {
        prev.push_back(kNone);
        continue;
      }
      const auto key = hash(end + 1 - n, n);
      auto [it, inserted] = last_[o].try_emplace(key, end);
      prev.push_back(inserted ? kNone : it->second);
      it->second = end;
    }
  }
  void append(std::span<const std::int64_t> tokens) {
    for (const auto token : tokens) append(token);
  }
  // Keep the first `length` tokens.
  void truncate(std::size_t length) {
    while (tokens_.size() > length) {
      const auto end = static_cast<std::uint32_t>(tokens_.size() - 1);
      for (std::size_t o = 0; o < kOrders.size(); ++o) {
        const auto n = kOrders[o];
        const auto before = prev_[o].back();
        prev_[o].pop_back();
        if (end + 1 < n) continue;
        const auto found = last_[o].find(hash(end + 1 - n, n));
        if (found == last_[o].end() || found->second != end)
          throw std::runtime_error("suffix drafter: index differs from its history");
        if (before == kNone) last_[o].erase(found);
        else found->second = before;
      }
      tokens_.pop_back();
    }
  }
  void clear() {
    tokens_.clear();
    for (auto& map : last_) map.clear();
    for (auto& prev : prev_) prev.clear();
  }

  // The longest earlier occurrence of the history's suffix: (match length m,
  // the occurrence's end e); m = 0 when there is none. The current suffix's own
  // entry is skipped; collisions are checked token by token.
  [[nodiscard]] std::pair<std::size_t, std::size_t> match() const {
    const auto length = tokens_.size();
    if (length < 2) return {0, 0};
    const auto last = static_cast<std::uint32_t>(length - 1);
    for (std::size_t o = kOrders.size(); o-- > 0;) {
      const auto n = kOrders[o];
      if (length < n + 1) continue;
      // prev_[o][last]: the previous end of the n-gram ending at `last`.
      auto end = prev_[o][last];
      if (end == kNone) continue;
      if (!equal_at(end, last, n)) continue;  // a hash collision: give up this order
      std::size_t m = n;
      while (m < kMaxMatch && end >= m && tokens_[end - m] == tokens_[last - m]) ++m;
      return {m, end};
    }
    return {0, 0};
  }

 private:
  [[nodiscard]] std::uint64_t hash(std::size_t first, std::size_t n) const noexcept {
    std::uint64_t h = 0xcbf29ce484222325ULL ^ n;
    for (std::size_t i = first; i < first + n; ++i) {
      h ^= static_cast<std::uint64_t>(tokens_[i]) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      h *= 0x100000001b3ULL;
    }
    return h;
  }
  [[nodiscard]] bool equal_at(std::size_t a_end, std::size_t b_end, std::size_t n) const noexcept {
    for (std::size_t i = 0; i < n; ++i)
      if (tokens_[a_end - i] != tokens_[b_end - i]) return false;
    return true;
  }

  std::vector<std::int64_t> tokens_;
  std::array<std::unordered_map<std::uint64_t, std::uint32_t>, kOrders.size()> last_{};
  std::array<std::vector<std::uint32_t>, kOrders.size()> prev_{};
};

// off: DSpark drafts unchanged. extend (default): when the suffix candidate
// equals every DSpark draft, its continuation is appended up to k_max (the
// live-trace study: +2.7 % at 7 drafts; DSpark alone already drafts most
// copies). replace: the candidate replaces DSpark's drafts when its estimated
// rate is higher (the study: -3 % overall, +3..9 % on edit turns; A/B only).
enum class SuffixMode { off, extend, replace };

struct SuffixConfig final {
  bool enabled{false};
  SuffixMode mode{SuffixMode::extend};
  std::size_t k_max{tp2_serving::max_draft_rows - 1};  // = max_span_rows - 1 (15)
  // T(k) in ms used for the rank-invariant choice between the two candidates
  // (never measured: wall time differs per rank). k = 0..15: the V3 production
  // curve (k <= 5) and +4.5 ms per row beyond (the measured slope of rows 3..6;
  // rows 9..16 ASSUMED until the D2 probe measures them).
  std::array<double, tp2_serving::max_draft_rows> step_ms{38.7, 46.1, 52.6,  56.8,  62.4,  64.8,  69.3,  73.8,
                                                           78.3, 82.8, 87.3, 91.8, 96.3, 100.8, 105.3, 109.8};
  double min_survival{0.1};
  // D2 T(k) PROBE, never a production setting (MIRAGE_V41_DSPARK_PAD_ROWS, 0 = off):
  // every reply is padded to exactly pad_rows drafts with the drawn token (a
  // valid id, token-only, so every rank pads alike); the padded rows are rejected
  // by the exact verify, outputs stay identical, and with MIRAGE_V41_DSPARK_FIXED_K
  // = pad_rows the serve's T_ms[k] measures the step time at pad_rows + 1 rows.
  std::size_t pad_rows{0};
};

// Acceptance counts per (match-length bucket, agrees-with-DSpark's-first-draft,
// draft position j) and DSpark's per position: learned from committed tokens.
class SuffixStats final {
 public:
  static constexpr std::size_t kBuckets = 8, kPositions = tp2_serving::max_draft_rows;
  static std::size_t bucket(std::size_t m) noexcept {
    if (m <= 2) return m;
    std::size_t b = 3, edge = 4;  // 3-4, 5-8, 9-16, 17-32, 33+
    while (m > edge && b + 1 < kBuckets) {
      ++b;
      edge *= 2;
    }
    return b;
  }
  // Conditional acceptance of position j (1-based) given positions < j accepted.
  [[nodiscard]] double p(std::size_t key, std::size_t j) const noexcept {
    const auto& c = counts_.at(key).at(j - 1);
    return (static_cast<double>(c.accepted) + 1.0) / (static_cast<double>(c.tested) + 2.0);
  }
  void observe(std::size_t key, std::size_t drafted, std::size_t accepted, std::size_t known) noexcept {
    const auto limit = std::min({drafted, known, kPositions});
    for (std::size_t j = 1; j <= limit; ++j) {
      auto& c = counts_.at(key).at(j - 1);
      ++c.tested;
      if (j > accepted) break;
      ++c.accepted;
    }
  }
  static constexpr std::size_t suffix_key(std::size_t bucket, bool agree) noexcept { return bucket * 2 + (agree ? 1 : 0); }
  static constexpr std::size_t dspark_key = kBuckets * 2;

 private:
  struct Count final {
    std::uint64_t tested{}, accepted{};
  };
  std::array<std::array<Count, kPositions>, kBuckets * 2 + 1> counts_{};
};

class SuffixLayer final {
 public:
  explicit SuffixLayer(SuffixConfig config, std::size_t slots, std::function<std::size_t()> active_slot)
      : config_(config), histories_(slots), pending_(slots), active_(std::move(active_slot)) {
    if (config_.k_max == 0 || config_.k_max > tp2_serving::max_draft_rows - 1)
      throw std::invalid_argument("suffix drafter: k_max differs");
    if (!active_) throw std::invalid_argument("suffix drafter: no active-slot source");
  }

  static SuffixConfig config_from_environment() {
    SuffixConfig config;
    const char* text = std::getenv("MIRAGE_V41_DSPARK_SUFFIX");
    const std::string_view value = text ? text : "1";
    if (value != "0" && value != "1" && value != "2")
      throw std::runtime_error("MIRAGE_V41_DSPARK_SUFFIX must be 0 (off), 1 (extend) or 2 (replace)");
    config.enabled = value != "0";
    config.mode = value == "0" ? SuffixMode::off : value == "1" ? SuffixMode::extend : SuffixMode::replace;
    if (const char* pad = std::getenv("MIRAGE_V41_DSPARK_PAD_ROWS"); pad != nullptr && *pad != '\0') {
      std::size_t rows{};
      const std::string_view view(pad);
      const auto [end, error] = std::from_chars(view.data(), view.data() + view.size(), rows);
      if (error != std::errc{} || end != view.data() + view.size() || rows > tp2_serving::max_draft_rows - 1)
        throw std::runtime_error("MIRAGE_V41_DSPARK_PAD_ROWS must be an integer in [0, " +
                                 std::to_string(tp2_serving::max_draft_rows - 1) + "]");
      if (rows != 0 && !config.enabled)
        throw std::runtime_error("MIRAGE_V41_DSPARK_PAD_ROWS needs MIRAGE_V41_DSPARK_SUFFIX=1 or 2 (the layer pads)");
      config.pad_rows = rows;
    }
    return config;
  }

  // ---- history maintenance (every rank, through the wrapped hooks) ----------
  void fed(std::size_t slot, std::uint64_t position, std::span<const std::int64_t> tokens) {
    auto& history = histories_.at(slot);
    if (position > history.size()) {
      // A gap (positions the layer never saw): the history restarts empty; the
      // drafts are a prediction only.
      history.clear();
      pending_.at(slot).clear();
      gaps_ += 1;
      return;
    }
    history.truncate(static_cast<std::size_t>(position));
    history.append(tokens);
  }
  void truncate(std::size_t slot, std::uint64_t position) {
    histories_.at(slot).truncate(static_cast<std::size_t>(position));
    drop_pending(slot, position);
  }
  void fork(std::size_t from, std::size_t to, std::uint64_t position) {
    if (from == to) {
      truncate(to, position);
      return;
    }
    histories_.at(to) = histories_.at(from);
    histories_.at(to).truncate(static_cast<std::size_t>(position));
    pending_.at(to).clear();
  }
  void clear(std::size_t slot) {
    histories_.at(slot).clear();
    pending_.at(slot).clear();
  }

  // ---- the draft (every rank) ------------------------------------------------
  // `dspark`: the DSpark drafter's reply for `request`. Returns the drafts the
  // replica will see (merge_inner's, padded to pad_rows under the D2 T(k) probe).
  tp2_serving::ReplicaDraft merge(const tp2_serving::ReplicaDraftRequest& request, tp2_serving::ReplicaDraft dspark) {
    auto reply = merge_inner(request, dspark);
    if (config_.pad_rows == 0 || !request.want) return reply;
    for (std::size_t j = 0; j < config_.pad_rows; ++j) {
      if (j < reply.count && reply.drafts[j] >= 0) continue;
      reply.drafts[j] = request.token;        // a valid id; rejected by the exact verify
      reply.confidence[j] = 60.0F;            // keep the rule's survival at 1 (FIXED_K pins k anyway)
    }
    reply.count = config_.pad_rows;
    ++padded_;
    return reply;
  }
  tp2_serving::ReplicaDraft merge_inner(const tp2_serving::ReplicaDraftRequest& request,
                                        tp2_serving::ReplicaDraft dspark) {
    if (!request.want) return dspark;
    auto& history = histories_.at(request.slot);
    const auto anchor_length = static_cast<std::size_t>(request.anchor) + 1;  // positions 0 .. anchor
    if (history.size() < anchor_length) {
      // Unknown positions: no suffix drafts (and no learning) until fed again.
      ++short_histories_;
      pending_.at(request.slot).clear();
      return dspark;
    }
    history.truncate(anchor_length);
    drop_pending(request.slot, anchor_length);
    learn(request.slot, request.token);
    // The drafts follow the drawn token: the suffix to match ends with it.
    history.append(request.token);
    const auto [m, end] = history.match();
    std::array<std::int64_t, tp2_serving::max_draft_rows> candidate{};
    std::size_t count = 0;
    if (m != 0) {
      const auto tokens = history.tokens();
      count = std::min(config_.k_max, tokens.size() - 1 - end);
      std::copy_n(tokens.begin() + static_cast<std::ptrdiff_t>(end + 1), count, candidate.begin());
    }
    history.truncate(anchor_length);
    const auto dspark_count = std::min<std::size_t>(dspark.count, config_.k_max);
    std::size_t valid = 0;  // DSpark's drafts before the first invalid one
    while (valid < dspark_count && dspark.drafts[valid] >= 0) ++valid;
    // agree: the candidate equals every valid DSpark draft (and has at least one)
    const bool agree = count != 0 && valid != 0 && count >= valid &&
                       std::equal(dspark.drafts.begin(), dspark.drafts.begin() + static_cast<std::ptrdiff_t>(valid),
                                  candidate.begin());
    const auto key = SuffixStats::suffix_key(SuffixStats::bucket(m), agree);
    Pending next;
    next.anchor = request.anchor;
    next.dspark_count = std::min<std::size_t>(dspark.count, SuffixStats::kPositions);
    std::copy_n(dspark.drafts.begin(), next.dspark_count, next.dspark.begin());
    next.suffix_key = key;
    next.suffix_count = count;
    std::copy_n(candidate.begin(), count, next.suffix.begin());
    auto& queue = pending_.at(request.slot);
    if (queue.size() == kPendingLimit) queue.erase(queue.begin());
    queue.push_back(next);
    if (++drafts_ % 512 == 0) report();
    if (count == 0) return dspark;
    std::array<double, tp2_serving::max_draft_rows> p_suffix{}, p_dspark{};
    for (std::size_t j = 1; j <= count; ++j) p_suffix[j - 1] = stats_.p(key, j);
    const auto logit = [](double p) {
      p = std::clamp(p, 1e-6, 1.0 - 1e-6);
      return static_cast<float>(std::log(p / (1.0 - p)));
    };
    if (config_.mode == SuffixMode::extend) {
      // Token-only decision: extend DSpark's drafts with the agreeing
      // candidate's continuation. Confidences (rank 0's k rule only): the
      // agreeing positions take the larger of DSpark's and the learned one.
      if (!agree || count <= valid) return dspark;
      ++suffix_chosen_;
      tp2_serving::ReplicaDraft reply = dspark;
      reply.count = count;
      for (std::size_t j = 0; j < count; ++j) {
        const auto learned = logit(p_suffix[j]);
        if (j < valid) reply.confidence[j] = std::max(dspark.confidence[j], learned);
        else {
          reply.drafts[j] = candidate[j];
          reply.confidence[j] = learned;
        }
      }
      queue.back().chosen = true;
      return reply;
    }
    // replace: the expected tokens per ms of each candidate under the fixed T
    // table, DSpark's from its learned per-position acceptance.
    for (std::size_t j = 1; j <= valid; ++j) p_dspark[j - 1] = stats_.p(SuffixStats::dspark_key, j);
    const auto suffix_rate = best_rate({p_suffix.data(), count});
    const auto dspark_rate = best_rate({p_dspark.data(), valid});
    if (!(suffix_rate > dspark_rate)) return dspark;
    ++suffix_chosen_;
    tp2_serving::ReplicaDraft reply;
    reply.count = count;
    std::copy_n(candidate.begin(), count, reply.drafts.begin());
    for (std::size_t j = 0; j < count; ++j) reply.confidence[j] = logit(p_suffix[j]);
    queue.back().chosen = true;
    return reply;
  }

  // Wraps the forward and drafter hooks of `hooks` (after DrafterBridge::install).
  void install(tp2_serving::ReplicaHooks& hooks) {
    if (!config_.enabled) return;
    if (!(hooks.draft && hooks.draft_truncate && hooks.draft_fork && hooks.draft_clear && hooks.position))
      throw std::runtime_error("suffix drafter needs the DSpark drafter hooks");
    auto position = hooks.position;
    if (hooks.step) {
      hooks.step = [this, position, inner = std::move(hooks.step)](std::int64_t token, bool want) {
        const auto at = position();
        const auto produced = inner(token, want);
        fed(active_(), at, {&token, 1});
        return produced;
      };
    }
    if (hooks.chunk) {
      hooks.chunk = [this, position, inner = std::move(hooks.chunk)](std::span<const std::int64_t> tokens) {
        const auto at = position();
        inner(tokens);
        fed(active_(), at, tokens);
      };
    }
    if (hooks.prefill) {
      hooks.prefill = [this, position, inner = std::move(hooks.prefill)](
                          std::span<const std::int64_t> tokens,
                          std::span<const std::pair<std::uint64_t, std::int64_t>> checkpoints) {
        const auto at = position();
        inner(tokens, checkpoints);
        fed(active_(), at, tokens);
      };
    }
    if (hooks.verify) {
      hooks.verify = [this, position, inner = std::move(hooks.verify)](
                         std::span<const std::int64_t> inputs, const std::optional<tp2_serving::SamplingWords>& words) {
        const auto at = position();
        auto drawn = inner(inputs, words);
        const auto slot = active_();
        fed(slot, at, inputs);  // provisional rows; commit() keeps the accepted ones
        verify_ = std::pair{slot, at};
        return drawn;
      };
    }
    if (hooks.commit) {
      hooks.commit = [this, inner = std::move(hooks.commit)](std::size_t accepted) {
        inner(accepted);
        if (verify_) truncate(verify_->first, verify_->second + accepted);
        verify_.reset();
      };
    }
    if (hooks.joint_verify) {
      hooks.joint_verify = [this, inner = std::move(hooks.joint_verify)](
                               std::span<const tp2_serving::ReplicaJointVerifyBank> banks) {
        auto drawn = inner(banks);
        joint_.clear();
        for (const auto& bank : banks) {
          fed(bank.slot, bank.position, bank.inputs);
          joint_.emplace_back(bank.slot, bank.position);
        }
        return drawn;
      };
    }
    if (hooks.joint_commit) {
      hooks.joint_commit = [this, inner = std::move(hooks.joint_commit)](std::span<const std::size_t> kept) {
        inner(kept);
        if (kept.size() != joint_.size()) throw std::runtime_error("suffix drafter: joint commit banks differ");
        for (std::size_t b = 0; b < kept.size(); ++b) truncate(joint_[b].first, joint_[b].second + kept[b]);
        joint_.clear();
      };
    }
    hooks.draft = [this, inner = std::move(hooks.draft)](const tp2_serving::ReplicaDraftRequest& request) {
      return merge(request, inner(request));
    };
    hooks.draft_truncate = [this, inner = std::move(hooks.draft_truncate)](std::size_t slot, std::uint64_t at) {
      inner(slot, at);
      truncate(slot, at);
    };
    hooks.draft_fork = [this, inner = std::move(hooks.draft_fork)](std::size_t from, std::size_t to,
                                                                    std::uint64_t at) {
      inner(from, to, at);
      fork(from, to, at);
    };
    hooks.draft_clear = [this, inner = std::move(hooks.draft_clear)](std::size_t slot) {
      inner(slot);
      clear(slot);
    };
  }

  [[nodiscard]] const SuffixConfig& config() const noexcept { return config_; }
  [[nodiscard]] std::size_t history_size(std::size_t slot) const { return histories_.at(slot).size(); }
  [[nodiscard]] double acceptance(std::size_t key, std::size_t j) const noexcept { return stats_.p(key, j); }
  struct Counters final {
    std::uint64_t drafts{}, suffix_chosen{}, short_histories{}, gaps{}, learned{};
  };
  [[nodiscard]] Counters counters() const noexcept {
    return {drafts_, suffix_chosen_, short_histories_, gaps_, learned_};
  }

  void report() const {
    std::fprintf(stderr,
                 "[v41-dspark-suffix] drafts=%llu suffix_chosen=%llu learned=%llu short_histories=%llu gaps=%llu "
                 "dspark_p=[%.3f,%.3f,%.3f,%.3f,%.3f] suffix_p1_by_bucket=[",
                 static_cast<unsigned long long>(drafts_), static_cast<unsigned long long>(suffix_chosen_),
                 static_cast<unsigned long long>(learned_), static_cast<unsigned long long>(short_histories_),
                 static_cast<unsigned long long>(gaps_), stats_.p(SuffixStats::dspark_key, 1),
                 stats_.p(SuffixStats::dspark_key, 2), stats_.p(SuffixStats::dspark_key, 3),
                 stats_.p(SuffixStats::dspark_key, 4), stats_.p(SuffixStats::dspark_key, 5));
    for (std::size_t b = 0; b < SuffixStats::kBuckets; ++b)
      std::fprintf(stderr, "%s%.2f/%.2f", b ? "," : "", stats_.p(SuffixStats::suffix_key(b, false), 1),
                   stats_.p(SuffixStats::suffix_key(b, true), 1));
    std::fputs("]\n", stderr);
  }

  // Expected committed tokens per ms of the best k for conditional acceptance
  // probabilities p (p[j-1] for draft j), the plain step included (k = 0).
  [[nodiscard]] double best_rate(std::span<const double> p) const noexcept {
    double best = 1.0 / config_.step_ms[0], survival = 1.0, expected = 1.0;
    const auto limit = std::min(p.size(), config_.k_max);
    for (std::size_t k = 1; k <= limit; ++k) {
      survival *= p[k - 1];
      if (survival < config_.min_survival) break;
      expected += survival;
      best = std::max(best, expected / config_.step_ms[k]);
    }
    return best;
  }

 private:
  struct Pending final {
    std::uint64_t anchor{};
    std::size_t suffix_key{}, suffix_count{}, dspark_count{};
    std::array<std::int64_t, SuffixStats::kPositions> suffix{}, dspark{};
    bool chosen{};
  };
  static constexpr std::size_t kPendingLimit = 8;
  // A truncation below a pending candidate's anchor changed its premise.
  void drop_pending(std::size_t slot, std::uint64_t length) {
    auto& queue = pending_.at(slot);
    std::erase_if(queue, [length](const Pending& p) { return p.anchor >= length; });
  }
  // Resolves the slot's earlier candidates against the committed tokens: the
  // history (positions < size) and `drawn`, the token drawn at the current
  // anchor (position size). A candidate is learned once its first mismatch or
  // its last draft is known (rank-invariant: committed tokens only).
  void learn(std::size_t slot, std::int64_t drawn) {
    auto& queue = pending_.at(slot);
    const auto& history = histories_.at(slot);
    const auto tokens = history.tokens();
    const auto truth_at = [&](std::size_t position, std::int64_t& truth) {
      if (position < tokens.size()) truth = tokens[position];
      else if (position == tokens.size()) truth = drawn;
      else return false;
      return true;
    };
    // (resolved, accepted) of `count` drafts at positions first, first + 1, ...
    const auto resolve = [&](const std::array<std::int64_t, SuffixStats::kPositions>& drafts, std::size_t count,
                             std::size_t first) -> std::optional<std::size_t> {
      for (std::size_t j = 0; j < count; ++j) {
        std::int64_t truth{};
        if (!truth_at(first + j, truth)) return std::nullopt;
        if (truth != drafts[j]) return j;
      }
      return count;
    };
    std::erase_if(queue, [&](Pending& p) {
      const auto first = static_cast<std::size_t>(p.anchor) + 2;  // drafts[0]'s position
      if (p.suffix_count != 0) {
        if (const auto accepted = resolve(p.suffix, p.suffix_count, first)) {
          stats_.observe(p.suffix_key, p.suffix_count, *accepted, p.suffix_count);
          p.suffix_count = 0;
        }
      }
      if (p.dspark_count != 0) {
        if (const auto accepted = resolve(p.dspark, p.dspark_count, first)) {
          stats_.observe(SuffixStats::dspark_key, p.dspark_count, *accepted, p.dspark_count);
          p.dspark_count = 0;
        }
      }
      const bool done = p.suffix_count == 0 && p.dspark_count == 0;
      if (done) ++learned_;
      return done;
    });
  }

  SuffixConfig config_;
  std::vector<SuffixIndex> histories_;
  std::vector<std::vector<Pending>> pending_;
  std::function<std::size_t()> active_;
  SuffixStats stats_;
  std::optional<std::pair<std::size_t, std::uint64_t>> verify_;
  std::vector<std::pair<std::size_t, std::uint64_t>> joint_;
  std::uint64_t drafts_{}, suffix_chosen_{}, short_histories_{}, gaps_{}, learned_{}, padded_{};
};

}  // namespace mirage::experiments::deepseek_v41::serve::dspark
