// Host-only gate of speculation.hpp: the incremental prompt-lookup index against a
// direct scan (V10 §14 semantics) over random histories with small alphabets,
// appends and truncations; the acceptance rule's cases.
#include "speculation.hpp"

#include <cstdio>
#include <random>
#include <vector>

namespace {

namespace ts = mirage::tp2_serving;
int failures = 0;

void expect(bool condition, const char* what) {
  if (!condition) {
    ++failures;
    std::printf("FAIL %s\n", what);
  }
}

// The definition: n = nmax .. nmin, the most recent earlier end e (< L - 1) whose
// n tokens equal the last n; draft = tokens[e + 1 .. min(e + k, L - 1)].
std::vector<std::int64_t> reference(const std::vector<std::int64_t>& h, const ts::DraftConfig& c) {
  const std::size_t length = h.size();
  for (std::size_t n = std::min(c.nmax, length); n >= c.nmin && n >= 1; --n) {
    for (std::size_t end = length - 1; end-- > 0;) {
      if (end + 1 < n) break;
      bool same = true;
      for (std::size_t i = 0; i < n && same; ++i) same = h[end - i] == h[length - 1 - i];
      if (!same) continue;
      std::vector<std::int64_t> draft;
      for (std::size_t i = end + 1; i < length && draft.size() < c.k; ++i) draft.push_back(h[i]);
      return draft;
    }
    if (n == 1) break;
  }
  return {};
}

void drafter_cases() {
  std::mt19937_64 rng(20261002);
  std::size_t checks = 0, drafted = 0;
  for (const ts::DraftConfig config : {ts::DraftConfig{2, 5, 4}, ts::DraftConfig{1, 3, 2}, ts::DraftConfig{3, 8, 8}}) {
    for (int trial = 0; trial < 40; ++trial) {
      ts::PromptLookup lookup(config);
      std::vector<std::int64_t> history;
      const std::uint64_t alphabet = 2 + rng() % 6;
      for (int step = 0; step < 600; ++step) {
        if (rng() % 50 == 0 && !history.empty()) {  // rollback / prefix reuse
          const std::size_t keep = rng() % 3 == 0 ? 0 : rng() % (history.size() + 1);
          history.resize(keep);
          lookup.truncate(keep);
        } else {
          const auto token = static_cast<std::int64_t>(rng() % alphabet);
          history.push_back(token);
          lookup.append(token);
        }
        if (rng() % 31 == 0) {  // fork a prefix, then accepted pending inputs
          auto fork = lookup;
          auto fork_history = history;
          const auto keep = rng() % (history.size() + 1);
          fork.truncate(keep);
          fork_history.resize(keep);
          for (int accepted = 0; accepted < 4; ++accepted) {
            const auto token = static_cast<std::int64_t>(rng() % alphabet);
            fork.append(token);
            fork_history.push_back(token);
            std::vector<std::int64_t> fork_out(config.k);
            fork_out.resize(fork.draft(fork_out));
            expect(fork_out == reference(fork_history, config), "fork/replayed inputs equal direct scan");
            ++checks;
          }
        }
        std::vector<std::int64_t> out(config.k + 3, -1);
        const auto count = lookup.draft(out);
        out.resize(count);
        const auto want = reference(history, config);
        ++checks;
        drafted += count != 0;
        if (out != want) {
          expect(false, "drafter equals the direct scan");
          return;
        }
      }
    }
  }
  std::printf("ok   drafter: %zu checks, %zu with a draft\n", checks, drafted);
}

void acceptance_cases() {
  const std::vector<std::int64_t> inputs{10, 11, 12, 13, 14};
  // All drafts confirmed: the last row's draw is the bonus token.
  expect(ts::accepted_rows(inputs, std::vector<std::int64_t>{11, 12, 13, 14, 99}, 5) == 5, "all accepted");
  // First mismatch at row 1 (t_1 = 77 != d_2 = 12): emit t_0, t_1.
  expect(ts::accepted_rows(inputs, std::vector<std::int64_t>{11, 77, 13, 14, 99}, 5) == 2, "mismatch at row 1");
  // Row 0 mismatch: plain decode step.
  expect(ts::accepted_rows(inputs, std::vector<std::int64_t>{50, 12, 13, 14, 99}, 5) == 1, "mismatch at row 0");
  // Invalid from row 3 on: rows 0..2 valid, all match: emit 3 (t_2 is the bonus).
  expect(ts::accepted_rows(inputs, std::vector<std::int64_t>{11, 12, 13, 14, 99}, 3) == 3, "invalid rows truncate");
  // A stop token ends the forward even when the draft matches it.
  expect(ts::accepted_rows(inputs, std::vector<std::int64_t>{11, 12, 13, 14, 99}, 5,
                           [](std::int64_t t) { return t == 12; }) == 2,
         "stop token");
  // Single row.
  expect(ts::accepted_rows(std::vector<std::int64_t>{5}, std::vector<std::int64_t>{6}, 1) == 1, "single row");
  bool threw = false;
  try {
    static_cast<void>(ts::accepted_rows(inputs, std::vector<std::int64_t>{1, 2}, 2));
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  expect(threw, "mismatched row counts are rejected");
  std::printf("ok   acceptance cases\n");
}

}  // namespace

int main() {
  drafter_cases();
  acceptance_cases();
  std::printf("%s: %d failures\n", failures == 0 ? "PASS" : "FAIL", failures);
  return failures == 0 ? 0 : 1;
}
