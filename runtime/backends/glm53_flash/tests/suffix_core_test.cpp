// CPU unit tests for Decode #3 (suffix_core.h):
//   1. Exact 4-gram lookup, recency preference, longest-match tie-breaking, continuation cap (max_drafts = 7);
//   2. Truncate / reset exact undo (hash chains match a fresh SuffixIndex built on the truncated prefix, no stale links);
//   3. Media sentinel (-1) isolation (never indexed in 4-grams, never emitted in continuation drafts);
//   4. End-to-end lossless equivalence (greedy + deterministic sampled target verify): hybrid Suffix + Drafter
//      produces the EXACT same token stream bit-for-bit as plain 1-token decoding on repetitive code/prompt sequences;
//   5. Lookup latency check on a 32K-token history (< 10 us/step).
#include "mirage/backends/glm53_flash/sample_core.h"
#include "mirage/backends/glm53_flash/suffix_core.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

int checks = 0, failures = 0;
void expect(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    ++failures;
    if (failures <= 30) std::printf("FAIL %s\n", what.c_str());
  }
}

using glm53_suffix::SuffixIndex;

void test_basic_and_ranking() {
  SuffixIndex sx;
  // Build history: [10,11,12,13, 100,101,102,103,104,105,106, 99, 50,10,11,12,13, 200,201,202,203,204,205,206, 88, 50,10,11,12]
  const std::vector<std::int32_t> hist = {
      10, 11, 12, 13, 100, 101, 102, 103, 104, 105, 106, 99,
      50, 10, 11, 12, 13, 200, 201, 202, 203, 204, 205, 206, 88,
      50, 10, 11, 12};
  for (std::int32_t t : hist) sx.append(t);

  std::int32_t drafts[7] = {};
  // Query feed=13: 5-gram (50,10,11,12,13) matches second occurrence (length 5 > length 4) -> 200..206!
  auto m = sx.lookup(13, 7, 4, 4, drafts);
  expect(m.match_len == 5 && m.draft_len == 7 && drafts[0] == 200 && drafts[6] == 206,
         "longest match wins (5-gram -> 200..206)");

  // Now test recency tie-breaker: append [77, 10, 11, 12] -> both occurrences match length 4; second is more recent!
  sx.append(77);
  sx.append(10);
  sx.append(11);
  sx.append(12);
  m = sx.lookup(13, 7, 4, 4, drafts);
  expect(m.match_len == 4 && m.draft_len == 7 && drafts[0] == 200 && drafts[6] == 206,
         "recency tie-breaker picks most recent occurrence (200..206)");

  // Short continuation (< min_drafts = 4) rejected: only 2 valid tokens (301, 302) before media sentinel -1
  SuffixIndex sx2;
  for (std::int32_t t : {30, 31, 32, 33, 301, 302, -1, 30, 31, 32}) sx2.append(t);
  m = sx2.lookup(33, 7, 4, 4, drafts);
  expect(m.draft_len == 0, "short continuation (< 4) falls back to drafter");
  // Allowing min_drafts=2 returns the 2 tokens
  m = sx2.lookup(33, 7, 4, 2, drafts);
  expect(m.draft_len == 2 && drafts[0] == 301 && drafts[1] == 302, "min_drafts=2 returns 301, 302");
}

void test_truncate_and_media() {
  std::mt19937 rng(20261215);
  SuffixIndex live;
  std::vector<std::int32_t> ref;
  for (int step = 0; step < 300; ++step) {
    if (ref.size() > 10 && rng() % 4 == 0) {
      const std::size_t cut = rng() % (ref.size() + 1);
      live.truncate(cut);
      ref.resize(cut);
    } else {
      const int n = 1 + static_cast<int>(rng() % 20);
      for (int i = 0; i < n; ++i) {
        const std::int32_t tok = (rng() % 17 == 0) ? -1 : static_cast<std::int32_t>(rng() % 12);
        live.append(tok);
        ref.push_back(tok);
      }
    }
    expect(live.size() == ref.size(), "size after append/truncate");
    // Rebuild a fresh index from `ref` and verify lookup returns identical results for all candidate feeds.
    SuffixIndex fresh;
    for (std::int32_t t : ref) fresh.append(t);
    for (std::int32_t feed = -1; feed < 12; ++feed) {
      std::int32_t d1[7] = {}, d2[7] = {};
      const auto m1 = live.lookup(feed, 7, 4, 4, d1);
      const auto m2 = fresh.lookup(feed, 7, 4, 4, d2);
      bool same = m1.draft_len == m2.draft_len && m1.match_len == m2.match_len && m1.source_pos == m2.source_pos;
      for (int i = 0; i < m1.draft_len; ++i) same = same && d1[i] == d2[i] && d1[i] >= 0;
      if (!same) {
        expect(false, "truncate mismatch at step " + std::to_string(step) + " feed " + std::to_string(feed));
        return;
      }
    }
  }
  expect(true, "300 randomized append/truncate/media trials match fresh index identically");
}

// Toy deterministic target model (greedy or position-seeded sampled): next token depends on the exact prefix + pos.
std::int32_t toy_target_next(const std::vector<std::int32_t>& prefix, std::size_t pos, bool sampled, std::uint64_t seed) {
  // Strongly prefers copying the 4-gram continuation from earlier in the prompt (like code editing), with occasional
  // edits determined by (pos, seed) so both full accepts AND partial/zero accepts are exercised!
  std::uint64_t h = seed ^ (static_cast<std::uint64_t>(pos) * 0x9e3779b97f4a7c15ULL);
  if (pos >= 4) {
    const std::int32_t a = prefix[pos - 4], b = prefix[pos - 3], c = prefix[pos - 2], d = prefix[pos - 1];
    h ^= (static_cast<std::uint64_t>(a) << 1) ^ (static_cast<std::uint64_t>(b) << 9) ^
         (static_cast<std::uint64_t>(c) << 17) ^ (static_cast<std::uint64_t>(d) << 25);
    if (!sampled || (h & 15U) != 0) {
      for (std::size_t i = pos - 1; i-- > 3;) {
        if (prefix[i] == d && prefix[i - 1] == c && prefix[i - 2] == b && prefix[i - 3] == a && i + 1 < pos) {
          return prefix[i + 1];
        }
      }
    }
  }
  // Fall back into the structured prompt sequence after an occasional sampled edit (models realistic code edits).
  return (static_cast<std::int32_t>(pos % 40) * 3 + 7) % 64;
}

void test_lossless_hybrid_verify() {
  for (bool sampled : {false, true}) {
    const std::uint64_t seed = sampled ? 0xCAFEBABE12345678ULL : 0ULL;
    // Prompt containing repeated structured blocks (realistic code-edit context).
    std::vector<std::int32_t> prompt;
    for (int r = 0; r < 3; ++r)
      for (int i = 0; i < 40; ++i) prompt.push_back((i * 3 + 7) % 64);
    for (int i = 0; i < 4; ++i) prompt.push_back((i * 3 + 7) % 64);  // triggers immediate suffix hit!

    // Reference: 1-token sequential decode
    std::vector<std::int32_t> ref = prompt;
    for (int step = 0; step < 120; ++step)
      ref.push_back(toy_target_next(ref, ref.size(), sampled, seed));

    // Hybrid Suffix + Block-8 exact target verify (mirrors GlmSlot::run() + kOpVerifyExt)
    std::vector<std::int32_t> hyp = prompt;
    SuffixIndex sx;
    for (std::size_t i = 0; i + 1 < hyp.size(); ++i) sx.append(hyp[i]);
    // Current tip `feed` is hyp.back(), not yet in sx (exact GlmSlot::run invariant!)
    int suffix_hits = 0, drafter_steps = 0;
    std::size_t generated = 0;
    while (generated < 120) {
      const std::int32_t feed = hyp.back();
      std::int32_t drafts[7] = {};
      const auto m = sx.lookup(feed, 7, 4, 4, drafts);
      int active_rows = 1;
      int block[8] = {feed, 0, 0, 0, 0, 0, 0, 0};
      if (m.draft_len >= 4) {
        ++suffix_hits;
        active_rows = 1 + m.draft_len;
        for (int i = 0; i < m.draft_len; ++i) block[1 + i] = drafts[i];
      } else {
        ++drafter_steps;
        active_rows = 8;
        for (int i = 1; i < 8; ++i) block[i] = (feed + i) % 64;  // dummy drafter
      }
      // Exact target verify over rows 0 .. active_rows - 1
      std::vector<std::int32_t> row_out(static_cast<std::size_t>(active_rows));
      std::vector<std::int32_t> cur = hyp;
      cur.pop_back();  // prefix before feed
      for (int r = 0; r < active_rows; ++r) {
        cur.push_back(block[r]);
        row_out[static_cast<std::size_t>(r)] = toy_target_next(cur, cur.size(), sampled, seed);
      }
      const int e = glm53_sample::accept(block, active_rows, [&](int r) { return row_out[static_cast<std::size_t>(r)]; });
      // Commit feed + e accepted drafts + bonus token
      sx.append(feed);
      for (int r = 0; r < e && generated < 120; ++r) {
        hyp.push_back(row_out[static_cast<std::size_t>(r)]);
        sx.append(row_out[static_cast<std::size_t>(r)]);
        ++generated;
      }
      if (generated < 120) {
        hyp.push_back(row_out[static_cast<std::size_t>(e)]);
        ++generated;
      }
    }
    expect(hyp == ref, std::string("lossless hybrid verify matches 1-token ref (") + (sampled ? "sampled" : "greedy") + ")");
    expect(suffix_hits > 5, std::string("suffix lookup actually triggered (hits=") + std::to_string(suffix_hits) + ")");
    std::printf("  hybrid verify (%s): suffix_hits=%d drafter_steps=%d -> 100%% exact match\n",
                sampled ? "sampled" : "greedy", suffix_hits, drafter_steps);
  }
}

void test_latency() {
  SuffixIndex sx;
  // Semi-repetitive 32K history (mix of code-like repeats and varied tokens) so lookups traverse real chains and hit.
  std::mt19937 rng(42);
  for (int i = 0; i < 32768; ++i)
    sx.append((i % 64 < 48) ? static_cast<std::int32_t>((i % 48) * 7 + 3) : static_cast<std::int32_t>(rng() % 512));
  std::int32_t drafts[7];
  int hits = 0;
  const auto t0 = std::chrono::steady_clock::now();
  constexpr int kQueries = 10000;
  for (int q = 0; q < kQueries; ++q) {
    const std::int32_t feed = (q & 1) ? static_cast<std::int32_t>((q % 48) * 7 + 3) : static_cast<std::int32_t>(q % 512);
    const auto m = sx.lookup(feed, 7, 4, 4, drafts);
    hits += (m.draft_len > 0);
  }
  const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kQueries;
  std::printf("  32K-history lookup latency: %.3f us/step (hits=%d/%d)\n", us, hits, kQueries);
  expect(us < 10.0, "lookup latency < 10 us/step");
}

}  // namespace

int main() {
  test_basic_and_ranking();
  test_truncate_and_media();
  test_lossless_hybrid_verify();
  test_latency();
  std::printf("suffix_core_test: %s (%d checks, %d failures)\n", failures == 0 ? "PASS" : "FAIL", checks, failures);
  return failures == 0 ? 0 : 1;
}
