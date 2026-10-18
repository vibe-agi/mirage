// Host-only gate of speculation.hpp: the incremental prompt-lookup index against a
// direct scan (V10 §14 semantics) over random histories with small alphabets,
// appends and truncations; the acceptance rule's cases; AdaptiveSpec (C′).
#include "adaptive_spec.hpp"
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

void adaptive_cases() {
  ts::AdaptiveSpecConfig cfg;
  cfg.enabled = true;
  cfg.k_min = 1;
  cfg.k_max = 5;
  cfg.ema_alpha = 0.5;  // react quickly in the gate
  cfg.promote_accept = 2.5;
  cfg.demote_accept = 1.35;
  cfg.fault_k_min = 3;
  cfg.fault_promote_accept = 2.0;
  cfg.fault_demote_accept = 1.2;
  ts::AdaptiveSpec adapt(cfg);
  expect(adapt.k() == 2 && !adapt.fault_all(), "adapt starts conservative");
  // Chat-like: accept 1 forever → demote toward k_min, stay row0.
  for (int i = 0; i < 20; ++i) adapt.observe(1, 1);
  expect(adapt.k() == 1 && !adapt.fault_all(), "low accept keeps k=1 and row0");
  // Censored row0 results: first-draft matches discover a bounded all-row
  // probe without inventing accepted rows in the measured EMA.
  for (int i = 0; i < 3; ++i) adapt.observe(1, adapt.k(), true);
  expect(!adapt.fault_all(), "discovery requires sustained hits");
  adapt.observe(1, adapt.k(), false);
  for (int i = 0; i < 3; ++i) adapt.observe(1, adapt.k(), true);
  expect(!adapt.fault_all(), "a miss resets the discovery streak");
  adapt.observe(1, adapt.k(), true);
  expect(adapt.k() >= 3 && adapt.fault_all() && adapt.ema_accept() == 1.0,
         "cold row0 hits start a probe with measured EMA unchanged");
  // Rep-like: all rows really usable, with acceptance bounded by current k.
  for (int i = 0; i < 20; ++i) {
    const auto k = adapt.k();
    adapt.observe(k + 1, k, true);
  }
  expect(adapt.k() == 5 && adapt.fault_all(), "high accept reaches k_max and FAULT=all");
  // Collapse → return to row0 and shrink k.
  for (int i = 0; i < 20; ++i) adapt.observe(1, adapt.k());
  expect(!adapt.fault_all() && adapt.k() < 5, "collapse clears FAULT and shrinks k");

  // Feed only acceptance that the current draft width can actually produce.
  // A one-token draft can accept at most two rows; a fixed 2.5 threshold
  // otherwise leaves k=1 permanently stuck even with perfect drafts.
  ts::AdaptiveSpec recovery(cfg);
  recovery.observe(1, recovery.k());
  for (int i = 0; i < 30; ++i) {
    const auto k = recovery.k();
    recovery.observe(k + 1, k);
  }
  expect(recovery.k() == cfg.k_max && recovery.fault_all(), "full acceptance recovers from k=1");

  cfg.ema_alpha = 1.0;
  cfg.demote_accept = 2.1;
  ts::AdaptiveSpec gate(cfg);
  gate.observe(3, 2);
  expect(gate.k() == 3 && gate.fault_all(), "measured acceptance enables all");
  gate.observe(2, 3);
  expect(gate.k() == 2 && !gate.fault_all(), "all stops immediately below its minimum k");

  cfg = {};
  cfg.enabled = true;
  ts::AdaptiveSpec failed_probe(cfg);
  for (int i = 0; i < 4; ++i) failed_probe.observe(1, failed_probe.k(), true);
  expect(failed_probe.fault_all(), "failed-probe fixture enters all");
  for (int i = 0; i < 2; ++i) {
    failed_probe.observe(1, failed_probe.k(), true);
    expect(failed_probe.fault_all() && failed_probe.probing(), "failed probe has three verify opportunities");
  }
  failed_probe.observe(1, failed_probe.k(), true);
  expect(!failed_probe.fault_all() && !failed_probe.probing(),
         "third verify ends probe without measured acceptance even when first draft hits");
  failed_probe.observe(1, failed_probe.k(), true);
  expect(!failed_probe.fault_all(), "failed probe must earn a new discovery streak");
  for (int i = 0; i < 3; ++i) failed_probe.observe(1, failed_probe.k(), true);
  expect(failed_probe.fault_all(), "a fresh hit streak can retry discovery");
  for (int i = 0; i < 20; ++i) {
    const auto k = failed_probe.k();
    failed_probe.observe(k + 1, k, true);
  }
  expect(failed_probe.k() == cfg.k_max && failed_probe.fault_all(), "successful retry grows to k_max");

  for (std::size_t accepted : {1U, 2U}) {
    ts::AdaptiveSpec clipped_probe(cfg);
    for (int i = 0; i < 4; ++i) clipped_probe.observe(1, clipped_probe.k(), true);
    for (int i = 0; i < 2; ++i) {
      clipped_probe.observe(accepted, 1, true);
      expect(clipped_probe.fault_all() && clipped_probe.probing(), "short verifies consume one probe opportunity");
    }
    clipped_probe.observe(accepted, 1, true);
    expect(!clipped_probe.fault_all() && !clipped_probe.probing() && clipped_probe.ema_accept() == 1.0,
           "short drafts expire the probe without manufacturing multi-row utility");
    for (int i = 0; i < 3; ++i) clipped_probe.observe(1, clipped_probe.k(), true);
    expect(!clipped_probe.fault_all(), "expired clipped probe requires a fresh four-hit streak");
    clipped_probe.observe(1, clipped_probe.k(), true);
    expect(clipped_probe.fault_all() && clipped_probe.probing(), "clipped probe can retry after four fresh hits");
  }

  ts::AdaptiveSpec mismatch_probe(cfg);
  for (int i = 0; i < 4; ++i) mismatch_probe.observe(1, mismatch_probe.k(), true);
  for (int i = 0; i < 3; ++i) mismatch_probe.observe(1, 1, false);
  expect(!mismatch_probe.fault_all() && !mismatch_probe.probing(), "short mismatches also expire a probe");
  mismatch_probe.observe(1, mismatch_probe.k(), false);
  expect(mismatch_probe.k() < cfg.fault_k_min, "failed discovery resumes demotion after its bounded probe");

  for (std::size_t cap : {1U, 2U}) {
    cfg.k_max = cap;
    ts::AdaptiveSpec narrow(cfg);
    for (int i = 0; i < 40; ++i) narrow.observe(1, narrow.k(), true);
    expect(narrow.k() <= cap && !narrow.fault_all(), "k_max below three never probes all");
  }
  ts::AdaptiveSpec off;
  for (int i = 0; i < 20; ++i) off.observe(6, 5, true);
  expect(off.k() == 2 && off.ema_accept() == 1 && !off.fault_all(), "disabled controller does not adapt");
  std::printf("ok   adaptive spec cases\n");
}

}  // namespace

int main() {
  drafter_cases();
  acceptance_cases();
  adaptive_cases();
  std::printf("%s: %d failures\n", failures == 0 ? "PASS" : "FAIL", failures);
  return failures == 0 ? 0 : 1;
}
