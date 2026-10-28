// S1: the decode prefetch policy of a paged TP4 rank (paged_prefetch.hpp):
// switches, eviction defaults, the Planner's candidate order, bounds and its
// agreement tallies, and the prefetch line.
#include "paged_prefetch.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace prefetch = mirage::experiments::deepseek_v41::serve::paged_prefetch;
using mirage::ExpertKey;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "FAIL " << what << '\n';
    ++failures;
  }
}
template <typename F>
bool throws(F f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}
std::vector<ExpertKey> keys(std::span<const ExpertKey> span) { return {span.begin(), span.end()}; }
}  // namespace

// The planner's behaviour with the lookahead source on (off by default since window 6).
prefetch::Config lookahead_on() {
  prefetch::Config c{};
  c.lookahead = true;
  return c;
}

int main() {
  // ---- switches ----
  const auto defaults = prefetch::config_from(nullptr, nullptr, nullptr, nullptr, nullptr);
  check(!defaults.lookahead && !defaults.previous && defaults.cap == 4 && defaults.k == 6 && defaults.wait_us == 1000,
        "defaults: lookahead off (window 6), previous off, cap 4, k 6, 1 ms poll");
  check(!defaults.active() && !defaults.lookahead_routers(), "defaults: no prefetch, no lookahead Routers");
  const auto on = prefetch::config_from("1", nullptr, nullptr, nullptr, nullptr);
  check(on.active() && on.lookahead_routers(), "lookahead 1 runs the lookahead Routers");
  const auto empty = prefetch::config_from("", "", "", "", "");
  check(!empty.lookahead && empty.cap == 4, "empty switches are the defaults");
  const auto off = prefetch::config_from("0", "0", nullptr, nullptr, nullptr);
  check(!off.active() && !off.lookahead_routers(), "both sources off: no prefetch, no lookahead Routers");
  const auto capless = prefetch::config_from("1", "1", "0", nullptr, nullptr);
  check(!capless.active() && !capless.lookahead_routers(), "cap 0 disables prefetch and the Routers");
  const auto previous_only = prefetch::config_from("0", "1", "12", "3", "0");
  check(previous_only.active() && !previous_only.lookahead_routers() && previous_only.cap == 12 &&
            previous_only.k == 3 && previous_only.wait_us == 0,
        "previous-only: active without the lookahead Routers");
  check(prefetch::config_from(nullptr, nullptr, "24", "1", "10000").cap == 24, "bounds admit their maxima");
  check(throws([] { (void)prefetch::config_from("2", nullptr, nullptr, nullptr, nullptr); }), "lookahead 2 refused");
  check(throws([] { (void)prefetch::config_from(nullptr, "yes", nullptr, nullptr, nullptr); }), "previous yes refused");
  check(throws([] { (void)prefetch::config_from(nullptr, nullptr, "25", nullptr, nullptr); }), "cap 25 refused");
  check(throws([] { (void)prefetch::config_from(nullptr, nullptr, "-1", nullptr, nullptr); }), "cap -1 refused");
  check(throws([] { (void)prefetch::config_from(nullptr, nullptr, nullptr, "0", nullptr); }), "k 0 refused");
  check(throws([] { (void)prefetch::config_from(nullptr, nullptr, nullptr, "7", nullptr); }), "k 7 refused");
  check(throws([] { (void)prefetch::config_from(nullptr, nullptr, nullptr, nullptr, "10001"); }), "wait 10001 refused");
  check(throws([] { (void)prefetch::config_from(nullptr, nullptr, "99999999999999999999", nullptr, nullptr); }),
        "overflowing cap refused");

  // ---- eviction defaults: paged pools only ----
  check(prefetch::eviction_switch(true, nullptr) == nullptr, "paged pool: unset stays unset (LRU, window 6)");
  check(std::string(prefetch::eviction_switch(true, "lru")) == "lru", "paged pool: an explicit switch wins");
  check(prefetch::eviction_switch(false, nullptr) == nullptr, "full pool: unset stays unset (production)");
  const char* given = "lfu";
  check(prefetch::eviction_switch(false, given) == given, "full pool: the switch passes through");
  check(prefetch::prefill_lfu_switch(true, nullptr) == nullptr, "paged pool: prefill LFU unset stays unset");
  check(std::string(prefetch::prefill_lfu_switch(true, "0")) == "0", "paged pool: explicit prefill LFU wins");
  check(prefetch::prefill_lfu_switch(false, nullptr) == nullptr, "full pool: prefill LFU unset stays unset");

  // ---- Planner: candidate order, de-duplication, bounds ----
  {
    prefetch::Planner planner(prefetch::config_from("1", "1", nullptr, "3", nullptr));  // both sources, k 3
    const std::array<std::uint32_t, 6> first{10, 11, 12, 13, 14, 15};
    // Token 1 (position 100), layer 5: no previous step yet; lookahead L+1 = 20,21,22 (k 3), L+2 = 30,31,32.
    const std::array<std::int32_t, 12> look{20, 21, 22, 23, 24, 25, 30, 31, 32, 33, 34, 35};
    auto got = keys(planner.plan(1, 100, 5, first, look.data(), true));
    check(got == std::vector<ExpertKey>{{6, 20}, {6, 21}, {6, 22}, {7, 30}, {7, 31}, {7, 32}},
          "first step: lookahead L+1 (first k), then L+2");
    // Layer 6 of token 1 records its routes (later the previous-step source of token 2).
    const std::array<std::uint32_t, 6> six{20, 21, 40, 41, 42, 43};
    const std::array<std::int32_t, 12> look6{50, 21, 51, 52, 53, 54, -1, -1, -1, -1, -1, -1};
    got = keys(planner.plan(1, 100, 6, six, look6.data(), true));
    check(got == std::vector<ExpertKey>{{7, 50}, {7, 21}, {7, 51}}, "depth 2 not computed (-1): only L+1");
    // Token 2 (position 101), layer 5: lookahead for 6 = {40, 20, 60}, previous step's layer 6 = six.
    const std::array<std::int32_t, 12> look2{40, 20, 60, 61, 62, 63, 70, 71, 72, 73, 74, 75};
    got = keys(planner.plan(1, 101, 5, first, look2.data(), true));
    check(got == std::vector<ExpertKey>{{6, 40}, {6, 20}, {6, 60}, {6, 21}, {6, 41}, {6, 42}, {6, 43},
                                        {7, 70}, {7, 71}, {7, 72}},
          "lookahead L+1, previous L+1 (all six, de-duplicated), lookahead L+2");
    // Out-of-range and negative ids are skipped.
    const std::array<std::int32_t, 12> bad{384, -1, 383, 999, 0, 1, -5, 384, 2, 3, 4, 5};
    got = keys(planner.plan(1, 101, 6, six, bad.data(), true));
    check(got.size() >= 1 && got[0] == ExpertKey{7, 383}, "ids outside 0..383 skipped");
    // The last layers: 38 has only L+1, 39 nothing ahead.
    got = keys(planner.plan(1, 101, 38, first, look.data(), true));
    for (const auto& key : got) check(key.layer_id == 39, "layer 38 plans layer 39 only");
    check(planner.plan(1, 101, 39, first, look.data(), true).empty(), "layer 39 has nothing ahead");
    check(planner.plan(1, 101, 40, first, look.data(), true).empty(), "layer 40 is outside the model");
    const std::array<std::uint32_t, 5> short_routes{1, 2, 3, 4, 5};
    check(planner.plan(1, 101, 3, short_routes, look.data(), true).empty(), "not six routes: nothing");
    // A record-only call (a layer the speculator skipped) returns nothing.
    check(planner.plan(1, 102, 2, first, look.data(), false).empty(), "record-only call issues nothing");
    check(planner.plan(1, 102, 3, first, nullptr, true).size() <= prefetch::max_candidates, "bounded candidates");
  }

  // ---- stand-in: L+2 guesses made at L-1 replace a late lookahead ----
  {
    prefetch::Planner planner(lookahead_on());  // lookahead only, k 6
    const std::array<std::uint32_t, 6> routes{0, 1, 2, 3, 4, 5};
    const std::array<std::int32_t, 12> look{6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17};
    (void)planner.plan(7, 500, 10, routes, look.data(), true);  // L+2 guess for layer 12: 12..17
    auto got = keys(planner.plan(7, 500, 11, routes, nullptr, true));  // late: the stand-in for 12
    check(got == std::vector<ExpertKey>{{12, 12}, {12, 13}, {12, 14}, {12, 15}, {12, 16}, {12, 17}},
          "late lookahead: the previous layer's L+2 guesses for L+1");
    check(planner.plan(7, 500, 12, routes, nullptr, true).empty(), "the stand-in is used once");
    (void)planner.plan(7, 500, 20, routes, look.data(), true);
    check(planner.plan(7, 501, 21, routes, nullptr, true).empty(), "a stand-in of another position is stale");
    (void)planner.plan(7, 600, 20, routes, look.data(), true);
    check(planner.plan(8, 600, 21, routes, nullptr, true).empty(), "a stand-in of another session is stale");
    const auto t = prefetch::snapshot(planner.tally());
    check(t.ready == 3 && t.fallback == 1 && t.absent == 3, "lookahead ready / stand-in / absent counted");
  }

  // ---- agreement tallies (world-4 verification of the lookahead Routers) ----
  {
    prefetch::Planner planner(lookahead_on());
    const std::array<std::uint32_t, 6> l0{0, 1, 2, 3, 4, 5};
    // At layer 0 the lookahead guesses layer 1 = {10, 11, 12, 90, 91, 92}.
    const std::array<std::int32_t, 12> look0{10, 11, 12, 90, 91, 92, -1, -1, -1, -1, -1, -1};
    (void)planner.plan(1, 10, 0, l0, look0.data(), true);
    // Layer 1's real routes share 3 ids with the guess.
    const std::array<std::uint32_t, 6> l1{10, 11, 12, 13, 14, 15};
    (void)planner.plan(1, 10, 1, l1, nullptr, true);
    auto t = prefetch::snapshot(planner.tally());
    check(t.scored == 2 && t.lookahead_layers == 1 && t.lookahead_hits == 3, "lookahead recall 3 of 6");
    check(t.previous_layers == 0, "no previous step yet");
    // Next token: layer 1 again with the same routes; previous source scores 6 of 6
    // (even with the previous source off: the tally prices it for the A/B).
    (void)planner.plan(1, 11, 0, l0, nullptr, true);  // no lookahead: no guess for layer 1
    (void)planner.plan(1, 11, 1, l1, nullptr, true);
    t = prefetch::snapshot(planner.tally());
    check(t.previous_layers == 2 && t.previous_hits == 6 + 6, "previous recall counted (layers 0 and 1, all six)");
    check(t.lookahead_layers == 1, "no lookahead guess, no lookahead score");
    check(t.union_layers == 3 && t.union_hits == 3 + 6 + 6, "union recall");
    // A guess for another position never scores.
    (void)planner.plan(2, 20, 0, l0, look0.data(), true);
    (void)planner.plan(2, 21, 1, l1, nullptr, true);
    t = prefetch::snapshot(planner.tally());
    check(t.lookahead_layers == 1, "a guess of another step is not scored");
    // The line.
    mirage::ExpertStoreCounters pool{}, last{};
    pool.spec_issued = 40;
    pool.spec_used = 25;
    pool.spec_wasted = 5;
    const auto line = prefetch::prefetch_line(2, t, prefetch::TallySnapshot{}, pool, last);
    check(line.find("[v41-paged-prefetch] rank=2") == 0, "prefetch line tag");
    check(line.find("recall lookahead=0.500") != std::string::npos, "prefetch line lookahead recall");
    check(line.find("previous=1.000") != std::string::npos, "prefetch line previous recall");
    check(line.find("spec issued=40 used=25") != std::string::npos && line.find("wasted=5") != std::string::npos,
          "prefetch line pool counters");
    const auto idle = prefetch::prefetch_line(0, t, t, pool, pool);
    check(idle.find("recall lookahead=- previous=- union=-") != std::string::npos, "no layers: no recall");
  }

  if (failures != 0) {
    std::cerr << failures << " paged prefetch checks failed\n";
    return 1;
  }
  std::cout << "paged prefetch policy: all checks passed\n";
  return 0;
}
