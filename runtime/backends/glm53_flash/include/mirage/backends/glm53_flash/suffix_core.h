// Decode #3 (MIRAGE_GLM53_SUFFIX_LOOKUP=1): O(1) 4-gram hash-chain Suffix / Prompt Lookup Matcher for rank 0.
// Maintains a slot's exact consumed token history (synchronized with GlmSlot::hist across prefill, decode, truncate,
// restore, and reset). On a solo decode step anchored at `feed`, probes the 4-gram ending at `feed` in O(1) expected
// time (< 5 us/step) to propose up to `max_drafts` (7 for Block-8 verify) lossless continuation tokens. When a strong
// match (suffix match >= min_match and >= min_drafts valid continuation tokens) is found, rank 0 issues kOpVerifyExt
// (execV_nodraft), keeping draft_ctx(R) synced while skipping draft_forward (~2.5-3.5 ms saved per matched step).
// Mathematically 100% lossless for both greedy and sampled decode: every proposed draft is verified by the frozen
// target model via exact target verify.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace glm53_suffix {

class SuffixIndex {
 public:
  static constexpr std::uint32_t kBuckets = 65536U;
  static constexpr std::uint32_t kMask = kBuckets - 1U;
  static constexpr int kGram = 4;
  static constexpr int kMaxChain = 32;
  static constexpr int kMaxMatchCheck = 32;

  struct Match {
    int draft_len = 0;   // number of continuation tokens written to out_drafts (0 if no strong match)
    int match_len = 0;   // exact suffix match length (>= kGram when found)
    int source_pos = -1; // historical end position of matched suffix
  };

  SuffixIndex() { head_.fill(-1); }

  std::size_t size() const noexcept { return tokens_.size(); }
  bool empty() const noexcept { return tokens_.empty(); }

  void reset() {
    tokens_.clear();
    prev_.clear();
    head_.fill(-1);
  }

  // Append one token (vocab token >= 0, or -1 sentinel for non-vocab / media positions).
  void append(std::int32_t tok) {
    const std::size_t pos = tokens_.size();
    tokens_.push_back(tok);
    prev_.push_back(-1);
    if (pos >= static_cast<std::size_t>(kGram - 1)) {
      const std::int32_t t0 = tokens_[pos - 3];
      const std::int32_t t1 = tokens_[pos - 2];
      const std::int32_t t2 = tokens_[pos - 1];
      const std::int32_t t3 = tok;
      if (t0 >= 0 && t1 >= 0 && t2 >= 0 && t3 >= 0) {
        const std::uint32_t h = hash4(t0, t1, t2, t3);
        prev_[pos] = head_[h];
        head_[h] = static_cast<std::int32_t>(pos);
      }
    }
  }

  // Roll back to `new_len` tokens in exact reverse order so hash chains stay 100% free of stale entries.
  void truncate(std::size_t new_len) {
    if (new_len >= tokens_.size()) return;
    if (new_len == 0) {
      reset();
      return;
    }
    for (std::size_t p = tokens_.size(); p > new_len; --p) {
      const std::size_t pos = p - 1;
      if (pos >= static_cast<std::size_t>(kGram - 1)) {
        const std::int32_t t0 = tokens_[pos - 3];
        const std::int32_t t1 = tokens_[pos - 2];
        const std::int32_t t2 = tokens_[pos - 1];
        const std::int32_t t3 = tokens_[pos];
        if (t0 >= 0 && t1 >= 0 && t2 >= 0 && t3 >= 0) {
          const std::uint32_t h = hash4(t0, t1, t2, t3);
          head_[h] = prev_[pos];
        }
      }
    }
    tokens_.resize(new_len);
    prev_.resize(new_len);
  }

  // Probe the 4-gram ending at `feed` (at virtual position tokens_.size()) against prior history.
  // Writes up to `max_drafts` continuation tokens into `out_drafts` when a match satisfies:
  //   - exact suffix match length >= min_match (at least kGram = 4), AND
  //   - at least `min_drafts` valid (>= 0) continuation tokens exist immediately after the match.
  // Ranks candidates by (longest match_len, then largest draft_len, then most recent source_pos).
  Match lookup(std::int32_t feed, int max_drafts, int min_match, int min_drafts, std::int32_t* out_drafts) const {
    Match best{};
    const std::size_t n = tokens_.size();
    if (feed < 0 || max_drafts <= 0 || out_drafts == nullptr || n < static_cast<std::size_t>(kGram - 1)) return best;
    const int req_match = std::max(kGram, min_match);
    const int req_drafts = std::max(1, std::min(min_drafts, max_drafts));
    const std::int32_t q0 = tokens_[n - 3];
    const std::int32_t q1 = tokens_[n - 2];
    const std::int32_t q2 = tokens_[n - 1];
    if (q0 < 0 || q1 < 0 || q2 < 0) return best;

    const std::uint32_t h = hash4(q0, q1, q2, feed);
    int steps = 0;
    for (std::int32_t pos = head_[h]; pos >= kGram - 1 && steps < kMaxChain; pos = prev_[static_cast<std::size_t>(pos)]) {
      ++steps;
      const std::size_t upos = static_cast<std::size_t>(pos);
      if (upos + 1 >= n) continue;  // need continuation tokens strictly before current tip
      if (tokens_[upos] != feed || tokens_[upos - 1] != q2 || tokens_[upos - 2] != q1 || tokens_[upos - 3] != q0)
        continue;

      // Measure valid continuation length (up to max_drafts, stopping before any -1 sentinel or current tip).
      int avail = 0;
      const int cap = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(max_drafts), n - 1 - upos));
      while (avail < cap && tokens_[upos + 1 + static_cast<std::size_t>(avail)] >= 0) ++avail;
      if (avail < req_drafts) continue;

      // Measure exact backward suffix match length up to kMaxMatchCheck.
      int mlen = kGram;
      const int max_back = static_cast<int>(
          std::min<std::size_t>(static_cast<std::size_t>(kMaxMatchCheck), std::min(upos + 1, n + 1)));
      while (mlen < max_back) {
        const std::int32_t a = tokens_[upos - static_cast<std::size_t>(mlen)];
        const std::int32_t b = tokens_[n - static_cast<std::size_t>(mlen)];
        if (a < 0 || a != b) break;
        ++mlen;
      }
      if (mlen < req_match) continue;

      // Prefer longer match_len; on ties prefer more drafts; on ties keep the earlier (more recent) chain entry.
      if (mlen > best.match_len || (mlen == best.match_len && avail > best.draft_len)) {
        best.match_len = mlen;
        best.draft_len = avail;
        best.source_pos = pos;
        if (mlen >= kMaxMatchCheck && avail == max_drafts) break;  // optimal possible hit
      }
    }

    if (best.draft_len > 0) {
      const std::size_t base = static_cast<std::size_t>(best.source_pos) + 1;
      for (int i = 0; i < best.draft_len; ++i) out_drafts[i] = tokens_[base + static_cast<std::size_t>(i)];
    }
    return best;
  }

  static constexpr std::uint32_t hash4(std::int32_t a, std::int32_t b, std::int32_t c, std::int32_t d) noexcept {
    std::uint64_t x = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) * 0x9e3779b97f4a7c15ULL) ^
                      (static_cast<std::uint64_t>(static_cast<std::uint32_t>(b)) * 0xbf58476d1ce4e5b9ULL);
    x ^= (static_cast<std::uint64_t>(static_cast<std::uint32_t>(c)) * 0x94d049bb133111ebULL);
    x ^= (static_cast<std::uint64_t>(static_cast<std::uint32_t>(d)) * 0xd6e8feb86659fd93ULL);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return static_cast<std::uint32_t>(x) & kMask;
  }

 private:
  std::vector<std::int32_t> tokens_;
  std::vector<std::int32_t> prev_;
  std::array<std::int32_t, kBuckets> head_;
};

}  // namespace glm53_suffix
