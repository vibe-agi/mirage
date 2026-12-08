// CPU tests of the GLM engine's idle-aware waiting host logic (idle_core.h; coolidle phase A, U5 of
// docs/plans/glm-coolidle.md section 11), no GPU:
//   1. parsing: the defaults (nothing set, or every variable empty), each range's bounds and the values just outside,
//      malformed values (signs, spaces, suffixes, other bases, over 9 digits, other words) throwing and naming the
//      variable, and every variable at once;
//   2. the modes and the refusals: IDLE_PARK=1 refused without the RDMA ring or the heartbeat (engine.cu's "starts with
//      '0'" test, verbatim), FOLLOW_WAIT=nap with NAP_US=0 refused, nothing refused when off or in batch mode;
//   3. the effective grace, min(grace, hb_ms), and the poll_timeout table: before the first input, active, idle, and
//      today's hb_ms everywhere when coolidle is off;
//   4. follower_action for every opcode (only kOpNop idles), and which of rank 0's activations end an idle period;
//   5. the park bounds: PARK_MS capped at progress_timeout / 8 against a reference over every timeout 1 .. 3600 s,
//      rank 0 strict with PARK_MS, a follower with NAP_US (0: not gated), the bulk ring with PARK_MS;
//   6. the CPUs kept for the proxies (n - 2, n - 1) and the CPU list text;
//   7. the coolidle lines, byte for byte, each with its own marker.
// Build (local or build.sh): g++ -O2 -std=c++20 -Ibackend/include backend/tests/idle_core_test.cpp
#include "mirage/backends/glm53_flash/idle_core.h"

#include <climits>
#include <cstdio>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;
int checks = 0;
void expect(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    ++failures;
    if (failures <= 60) std::printf("FAIL %s\n", what.c_str());
  }
}

namespace gi = glm53_idle;

// A fake environment: getenv over a map (unset = absent).
struct Env {
  std::map<std::string, std::string> vars;
  const char* operator()(const char* key) const {
    const auto it = vars.find(key);
    return it == vars.end() ? nullptr : it->second.c_str();
  }
};
Env env(std::map<std::string, std::string> vars) { return Env{std::move(vars)}; }

// The message parse throws for `vars`, or "" when it does not throw.
std::string parse_error(const Env& e) {
  try {
    static_cast<void>(gi::parse(e));
  } catch (const std::runtime_error& ex) {
    return ex.what();
  } catch (...) {
    return "(not a runtime_error)";
  }
  return "";
}
bool contains(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

// ------------------------------------------------------------------------------------------------- 1. parsing
const char* const kAll[] = {gi::kEnvPark,   gi::kEnvGrace,      gi::kEnvNap,    gi::kEnvParkMs,
                            gi::kEnvLinger, gi::kEnvFollowWait, gi::kEnvReserve};

void parse_tests() {
  const gi::Config def;
  expect(!def.park && def.grace_ms == 1000 && def.nap_us == 200 && def.park_ms == 100 && def.linger_us == 2000 &&
             def.follow_wait == gi::FollowWait::event && def.reserve_cpus,
         "defaults: park 0, grace 1000 ms, nap 200 us, park 100 ms, linger 2000 us, event, reserve 1 (section 5)");
  expect(gi::parse(env({})) == def, "nothing set: the defaults");
  {
    std::map<std::string, std::string> empty;
    for (const char* k : kAll) empty[k] = "";
    expect(gi::parse(env(empty)) == def, "every variable empty: unset (the defaults)");
  }
  // unrelated variables (the follow-ups B and C, the engine's own) are not read
  expect(gi::parse(env({{"MIRAGE_GLM53_IDLE_BULK_DECODE", "1"}, {"MIRAGE_GLM53_LONG_WAIT", "1"},
                        {"MIRAGE_GLM53_LONG_WAIT_SPIN_US", "x"}, {"MIRAGE_GLM53_LONG_WAIT_MIN_TOKENS", "-1"},
                        {"MIRAGE_GLM53_RDMA", "0"}, {"MIRAGE_GLM53_SERVE_HEARTBEAT", "0"}})) == def,
         "the follow-ups' names (B, C) and the engine's switches are not parsed here");

  // the flags
  for (const char* k : {gi::kEnvPark, gi::kEnvReserve}) {
    const bool park = std::string(k) == gi::kEnvPark;
    const gi::Config zero = gi::parse(env({{k, "0"}})), one = gi::parse(env({{k, "1"}}));
    expect((park ? zero.park : zero.reserve_cpus) == false && (park ? one.park : one.reserve_cpus) == true,
           std::string(k) + " 0 / 1");
    for (const char* bad : {"2", "01", "10", "true", "yes", "on", "off", " 1", "1 ", "-1", "+1", "1\n", "o"}) {
      const std::string why = parse_error(env({{k, bad}}));
      expect(contains(why, k) && contains(why, "must be 0 or 1"), std::string(k) + " '" + bad + "' throws: " + why);
    }
  }

  // the integers: bounds accepted, just outside refused
  struct Range {
    const char* key;
    int lo, hi;
    int gi::Config::*field;
  };
  const Range ranges[] = {{gi::kEnvGrace, 50, 60000, &gi::Config::grace_ms},
                          {gi::kEnvParkMs, 1, 1000, &gi::Config::park_ms},
                          {gi::kEnvLinger, 0, 100000, &gi::Config::linger_us}};
  for (const Range& r : ranges) {
    for (int v : {r.lo, r.lo + 1, (r.lo + r.hi) / 2, r.hi - 1, r.hi}) {
      gi::Config want;
      want.*r.field = v;
      expect(gi::parse(env({{r.key, std::to_string(v)}})) == want, std::string(r.key) + " " + std::to_string(v));
    }
    for (long long v : {static_cast<long long>(r.hi) + 1, 999999999LL}) {
      const std::string why = parse_error(env({{r.key, std::to_string(v)}}));
      expect(contains(why, r.key) && contains(why, "must be an integer in " + std::to_string(r.lo) + " .. " +
                                                       std::to_string(r.hi)),
             std::string(r.key) + " " + std::to_string(v) + " throws: " + why);
    }
    if (r.lo > 0) {
      const std::string why = parse_error(env({{r.key, std::to_string(r.lo - 1)}}));
      expect(contains(why, r.key), std::string(r.key) + " " + std::to_string(r.lo - 1) + " throws");
    }
    // leading zeros are decimal digits
    {
      gi::Config want;
      want.*r.field = r.hi;
      expect(gi::parse(env({{r.key, "0" + std::to_string(r.hi)}})) == want, std::string(r.key) + " leading zero");
    }
  }
  // NAP_US: 0, or 50 .. 2000
  for (int v : {0, 50, 51, 200, 1999, 2000}) {
    gi::Config want;
    want.nap_us = v;
    expect(gi::parse(env({{gi::kEnvNap, std::to_string(v)}})) == want, "NAP_US " + std::to_string(v));
  }
  for (int v : {1, 2, 49, 2001, 100000}) {
    const std::string why = parse_error(env({{gi::kEnvNap, std::to_string(v)}}));
    expect(contains(why, gi::kEnvNap) && contains(why, "must be 0 or an integer in 50 .. 2000"),
           "NAP_US " + std::to_string(v) + " throws: " + why);
  }
  // malformed integers, for every integer variable
  for (const char* k : {gi::kEnvGrace, gi::kEnvNap, gi::kEnvParkMs, gi::kEnvLinger}) {
    for (const char* bad : {"abc", "1e3", "-5", "+5", " 100", "100 ", "100ms", "0x10", "1.5", "1,000", "100\t",
                            "1000000000", "99999999999999999999", "\xef\xbc\x91", "-", "+", "."}) {
      const std::string why = parse_error(env({{k, bad}}));
      expect(contains(why, k) && contains(why, "must be"), std::string(k) + " '" + bad + "' throws: " + why);
    }
  }
  // a long malformed value is shown cut at 40 characters
  {
    const std::string why = parse_error(env({{gi::kEnvGrace, std::string(100, 'x')}}));
    expect(contains(why, "'" + std::string(40, 'x') + "...'") && !contains(why, std::string(41, 'x')),
           "a long value is shown cut: " + why);
  }
  // FOLLOW_WAIT
  {
    const std::pair<const char*, gi::FollowWait> words[] = {
        {"event", gi::FollowWait::event}, {"nap", gi::FollowWait::nap}, {"spin", gi::FollowWait::spin}};
    for (const auto& [w, mode] : words) {
      expect(gi::parse(env({{gi::kEnvFollowWait, w}})).follow_wait == mode, std::string("FOLLOW_WAIT ") + w);
      expect(std::string(gi::name(mode)) == w, std::string("name(") + w + ")");
    }
    for (const char* bad : {"Event", "NAP", "sleep", "event ", " nap", "0", "1", "block", "events", "spin\n"}) {
      const std::string why = parse_error(env({{gi::kEnvFollowWait, bad}}));
      expect(contains(why, gi::kEnvFollowWait) && contains(why, "must be event, nap or spin"),
             std::string("FOLLOW_WAIT '") + bad + "' throws: " + why);
    }
  }
  // every variable at once
  {
    const gi::Config c = gi::parse(env({{gi::kEnvPark, "1"},
                                        {gi::kEnvGrace, "50"},
                                        {gi::kEnvNap, "100"},
                                        {gi::kEnvParkMs, "1000"},
                                        {gi::kEnvLinger, "0"},
                                        {gi::kEnvFollowWait, "nap"},
                                        {gi::kEnvReserve, "0"}}));
    expect(c.park && c.grace_ms == 50 && c.nap_us == 100 && c.park_ms == 1000 && c.linger_us == 0 &&
               c.follow_wait == gi::FollowWait::nap && !c.reserve_cpus,
           "every variable set");
  }
  // a malformed tunable throws whether or not IDLE_PARK is set (fail closed)
  for (const char* park : {"", "0", "1"}) {
    std::map<std::string, std::string> vars{{gi::kEnvLinger, "lots"}};
    if (*park) vars[gi::kEnvPark] = park;
    expect(contains(parse_error(env(vars)), gi::kEnvLinger), std::string("malformed tunable with IDLE_PARK '") + park +
                                                                 "' throws");
  }
  // the variable names (section 5; glm_service.sh's FAST list prefixes MIRAGE_GLM53_)
  expect(std::string(gi::kEnvPark) == "MIRAGE_GLM53_IDLE_PARK" && std::string(gi::kEnvGrace) == "MIRAGE_GLM53_IDLE_GRACE_MS" &&
             std::string(gi::kEnvNap) == "MIRAGE_GLM53_IDLE_NAP_US" && std::string(gi::kEnvParkMs) == "MIRAGE_GLM53_IDLE_PARK_MS" &&
             std::string(gi::kEnvLinger) == "MIRAGE_GLM53_IDLE_LINGER_US" &&
             std::string(gi::kEnvFollowWait) == "MIRAGE_GLM53_IDLE_FOLLOW_WAIT" &&
             std::string(gi::kEnvReserve) == "MIRAGE_GLM53_IDLE_RESERVE_CPUS",
         "the variable names");
}

// ------------------------------------------------------------------------------------ 2. modes and refusals
void refusal_tests() {
  const gi::Config on = [] {
    gi::Config c;
    c.park = true;
    return c;
  }();
  const gi::Config off;
  expect(gi::mode(off, false) == gi::Mode::off && gi::mode(off, true) == gi::Mode::off, "IDLE_PARK unset: off");
  expect(gi::mode(on, false) == gi::Mode::ignored, "IDLE_PARK=1 in batch mode: ignored");
  expect(gi::mode(on, true) == gi::Mode::on, "IDLE_PARK=1 serving: on");

  expect(gi::refusal(on, true, env({})).empty(), "on, the defaults: runs");
  expect(gi::refusal(on, true, env({{gi::kEnvRdma, "1"}, {gi::kEnvHeartbeat, "1"}})).empty(), "on, RDMA=1 HEARTBEAT=1");
  // engine.cu: `if (!(v && v[0] == '0'))` starts the ring / the heartbeat
  for (const char* v : {"0", "00", "0x", "0 ", "01"}) {
    const std::string r = gi::refusal(on, true, env({{gi::kEnvRdma, v}}));
    expect(r == "MIRAGE_GLM53_IDLE_PARK=1 needs the RDMA ring (MIRAGE_GLM53_RDMA unset or 1)",
           std::string("RDMA '") + v + "' refused: " + r);
    const std::string h = gi::refusal(on, true, env({{gi::kEnvHeartbeat, v}}));
    expect(h == "MIRAGE_GLM53_IDLE_PARK=1 needs the idle heartbeat (MIRAGE_GLM53_SERVE_HEARTBEAT unset or 1)",
           std::string("HEARTBEAT '") + v + "' refused: " + h);
  }
  for (const char* v : {"", "1", "10", "yes", " 0", "x0"}) {
    expect(gi::refusal(on, true, env({{gi::kEnvRdma, v}, {gi::kEnvHeartbeat, v}})).empty(),
           std::string("RDMA / HEARTBEAT '") + v + "': on (not starting with '0')");
  }
  expect(gi::switched_off("0") && gi::switched_off("0abc") && !gi::switched_off(nullptr) && !gi::switched_off("") &&
             !gi::switched_off("1") && !gi::switched_off(" 0"),
         "switched_off is engine.cu's v && v[0] == '0'");
  // off and batch mode are never refused, whatever the other switches
  for (const gi::Config* c : {&off, &on}) {
    for (bool serving : {false, true}) {
      if (c == &on && serving) continue;
      expect(gi::refusal(*c, serving, env({{gi::kEnvRdma, "0"}, {gi::kEnvHeartbeat, "0"}})).empty(),
             std::string(c == &on ? "batch" : "off") + (serving ? " serving" : " batch") + ": never refused");
    }
  }
  // FOLLOW_WAIT=nap with NAP_US=0
  {
    gi::Config c = on;
    c.follow_wait = gi::FollowWait::nap;
    c.nap_us = 0;
    expect(gi::refusal(c, true, env({})) ==
               "MIRAGE_GLM53_IDLE_FOLLOW_WAIT=nap needs MIRAGE_GLM53_IDLE_NAP_US in 50 .. 2000 (the nap), not 0",
           "nap with NAP_US=0 refused: " + gi::refusal(c, true, env({})));
    c.nap_us = 50;
    expect(gi::refusal(c, true, env({})).empty(), "nap with NAP_US=50 runs");
    c.nap_us = 0;
    for (gi::FollowWait w : {gi::FollowWait::event, gi::FollowWait::spin}) {
      c.follow_wait = w;
      expect(gi::refusal(c, true, env({})).empty(), std::string("NAP_US=0 with ") + gi::name(w) + " runs");
    }
    c.follow_wait = gi::FollowWait::nap;
    c.park = false;
    expect(gi::refusal(c, true, env({})).empty(), "nap with NAP_US=0 while off: not refused");
  }
  // the order: the ring, then the heartbeat
  expect(contains(gi::refusal(on, true, env({{gi::kEnvRdma, "0"}, {gi::kEnvHeartbeat, "0"}})), gi::kEnvRdma),
         "both off: the ring's refusal first");
}

// ------------------------------------------------------------------------------- 3. grace and poll timeout
void poll_tests() {
  expect(gi::effective_grace_ms(1000, 30000) == 1000 && gi::effective_grace_ms(60000, 30000) == 30000 &&
             gi::effective_grace_ms(50, 1000) == 50 && gi::effective_grace_ms(1000, 1000) == 1000 &&
             gi::effective_grace_ms(5000, 1000) == 1000,
         "effective grace = min(grace, hb_ms)");
  for (int hb : {1000, 7500, 30000}) {
    for (int grace : {50, 1000, 30000, 60000}) {
      const int eff = grace < hb ? grace : hb;
      const std::string at = " (hb " + std::to_string(hb) + ", grace " + std::to_string(grace) + ")";
      // before the first input: today's cadence, active or idle
      expect(gi::poll_timeout(hb, grace, true, false) == hb, "before the first input, active: hb_ms" + at);
      expect(gi::poll_timeout(hb, grace, false, false) == hb, "before the first input, idle: hb_ms" + at);
      // active after input: the grace
      expect(gi::poll_timeout(hb, grace, true, true) == eff, "active after input: min(grace, hb_ms)" + at);
      // idle: today's cadence (heartbeat kOpNops never chain at the grace)
      expect(gi::poll_timeout(hb, grace, false, true) == hb, "idle: hb_ms" + at);
      // coolidle off (no grace): hb_ms in every state
      for (bool active : {false, true})
        for (bool input : {false, true}) expect(gi::poll_timeout(hb, 0, active, input) == hb, "off: hb_ms" + at);
    }
  }
}

// --------------------------------------------------------------------- 4. follower action, rank 0's exits
void action_tests() {
  for (int op = -3; op <= 40; ++op) {
    const bool idles = gi::follower_action(op) == gi::FollowerAction::idle;
    expect(idles == (op == 9), "follower_action(" + std::to_string(op) + "): only kOpNop idles");
  }
  for (std::int32_t op : {INT_MIN, INT_MAX, 0x7fff, -9})
    expect(gi::follower_action(op) == gi::FollowerAction::activate, "follower_action(" + std::to_string(op) + ")");
  expect(gi::kOpNop == 9 && gi::kInput == 0, "kOpNop 9 (engine.cu), kInput 0 (no op)");
  expect(gi::ends_idle(gi::kInput), "rank 0: input ends an idle period");
  for (int op = 1; op <= 14; ++op)
    expect(gi::ends_idle(op) == (op != 9), "rank 0: op " + std::to_string(op) + (op == 9 ? " stays idle" : " ends idle"));
}

// ------------------------------------------------------------------------------------------- 5. park bounds
void bound_tests() {
  // the reference: rdma_idle_gate.hpp's park_bound in microseconds, written out
  const auto ref = [](long long bound, long long timeout_s) -> long long {
    if (bound <= 0) return 0;
    const long long cap = timeout_s * 1000000 / 8;
    return bound < cap ? bound : cap;
  };
  long long capped = 0;
  for (long long t = 1; t <= 3600; ++t) {
    for (long long b : {1LL, 50LL, 200LL, 2000LL, 100000LL, 124999LL, 125000LL, 125001LL, 1000000LL}) {
      const long long got = gi::park_bound_us(b, t);
      if (got != ref(b, t) || got > b || got > t * 125000) {
        expect(false, "park_bound_us(" + std::to_string(b) + ", " + std::to_string(t) + ") = " + std::to_string(got));
      }
      capped += got < b ? 1 : 0;
    }
  }
  expect(capped > 0, "the cap binds somewhere in 1 .. 3600 s");
  expect(gi::park_bound_us(1000000, 1) == 125000 && gi::park_bound_us(1000000, 8) == 1000000 &&
             gi::park_bound_us(100000, 300) == 100000 && gi::park_bound_us(1000000, 7) == 875000,
         "PARK_MS 1000 capped at timeout / 8 below 8 s");
  expect(gi::park_bound_us(0, 300) == 0 && gi::park_bound_us(-5, 300) == 0, "a bound of 0 or less: 0 (no gate)");

  gi::Config c;
  expect(gi::decode_bound_us(c, 0, 300) == 100000 && gi::decode_strict(0), "rank 0's decode ring: strict, PARK_MS");
  for (int r : {1, 2, 3}) {
    expect(gi::decode_bound_us(c, r, 300) == 200 && !gi::decode_strict(r),
           "follower " + std::to_string(r) + "'s decode ring: not strict, NAP_US");
  }
  c.nap_us = 0;
  expect(gi::decode_bound_us(c, 1, 300) == 0 && gi::decode_bound_us(c, 0, 300) == 100000,
         "NAP_US=0: a follower's decode ring is not gated, rank 0's still is");
  c.park_ms = 1000;
  expect(gi::decode_bound_us(c, 0, 1) == 125000 && gi::bulk_bound_us(c, 1) == 125000 && gi::bulk_bound_us(c, 300) == 1000000,
         "PARK_MS 1000 at a 1 s timeout: 125 ms on rank 0's decode ring and the bulk ring");
  c.nap_us = 2000;
  expect(gi::decode_bound_us(c, 3, 1) == 2000, "NAP_US is never capped (2000 us < 125 ms)");
}

// ------------------------------------------------------------------------------------------------ 6. CPUs
void cpu_tests() {
  const gi::Reserved r20 = gi::reserved_cpus(20);
  expect(r20.any() && r20.first == 18 && r20.second == 19, "20 CPUs: 18 (bulk) and 19 (decode)");
  const gi::Reserved r3 = gi::reserved_cpus(3);
  expect(r3.any() && r3.first == 1 && r3.second == 2, "3 CPUs: 1 and 2 (0 stays the main thread's)");
  for (long n : {2L, 1L, 0L, -1L}) expect(!gi::reserved_cpus(n).any(), "fewer than 3 CPUs: none (" + std::to_string(n) + ")");

  std::vector<int> main18;
  for (int i = 0; i < 18; ++i) main18.push_back(i);
  expect(gi::cpu_list(main18) == "0-17", "cpu_list 0-17");
  expect(gi::cpu_list({}) == "none" && gi::cpu_list({19}) == "19" && gi::cpu_list({0, 2, 3, 4, 7}) == "0,2-4,7" &&
             gi::cpu_list({1, 2}) == "1-2" && gi::cpu_list({0, 5, 6, 9, 10, 11}) == "0,5-6,9-11",
         "cpu_list ranges");
  expect(gi::reserved_text(r20, main18) == "CPUs 18,19 reserved for the proxies (the main thread on 0-17)",
         "reserved_text: " + gi::reserved_text(r20, main18));
  expect(gi::unreserved_text("RESERVE_CPUS=0") == "no CPUs reserved (RESERVE_CPUS=0)", "unreserved_text");
}

// ------------------------------------------------------------------------------------------------ 7. lines
void line_tests() {
  gi::Config c;
  c.park = true;
  const std::string cpus = "CPUs 18,19 reserved for the proxies (the main thread on 0-17)";
  const gi::RingState strict_park{true, true, true, 100000}, nap{true, true, false, 200}, plain{true, false, false, 0},
      none{};
  expect(gi::ring_text(strict_park) == "strict, parks <= 100000 us" && gi::ring_text(nap) == "not strict, parks <= 200 us" &&
             gi::ring_text(plain) == "not gated (today's loop)" && gi::ring_text(none) == "none",
         "ring_text");
  const std::string r0 = gi::startup_line(0, c, 30000, strict_park, strict_park, cpus, "");
  expect(r0 == "[r0] coolidle: idle parking on (IDLE_PARK=1 GRACE_MS=1000 NAP_US=200 PARK_MS=100 LINGER_US=2000 "
               "FOLLOW_WAIT=event RESERVE_CPUS=1); rank 0: grace 1000 ms (min(GRACE_MS, heartbeat 30000 ms)); decode "
               "ring strict, parks <= 100000 us; bulk ring strict, parks <= 100000 us; linger 2000 us; CPUs 18,19 "
               "reserved for the proxies (the main thread on 0-17)",
         "rank 0's start-up line: " + r0);
  const std::string f1 = gi::startup_line(1, c, 0, nap, strict_park, cpus, "");
  expect(f1 == "[r1] coolidle: idle parking on (IDLE_PARK=1 GRACE_MS=1000 NAP_US=200 PARK_MS=100 LINGER_US=2000 "
               "FOLLOW_WAIT=event RESERVE_CPUS=1); follower: waits after a kOpNop: event; decode ring not strict, parks "
               "<= 200 us; bulk ring strict, parks <= 100000 us; linger 2000 us; CPUs 18,19 reserved for the proxies "
               "(the main thread on 0-17)",
         "a follower's start-up line: " + f1);
  {
    gi::Config n = c;
    n.follow_wait = gi::FollowWait::nap;
    n.nap_us = 100;
    n.grace_ms = 60000;
    n.reserve_cpus = false;
    const std::string f = gi::startup_line(2, n, 0, nap, none, gi::unreserved_text("RESERVE_CPUS=0"), "timer slack 1000 ns");
    expect(f == "[r2] coolidle: idle parking on (IDLE_PARK=1 GRACE_MS=60000 NAP_US=100 PARK_MS=100 LINGER_US=2000 "
                "FOLLOW_WAIT=nap RESERVE_CPUS=0); follower: waits after a kOpNop: nap (100 us, timer slack 1000 ns); "
                "decode ring not strict, parks <= 200 us; bulk ring none; linger 2000 us; no CPUs reserved "
                "(RESERVE_CPUS=0)",
           "a nap follower without a bulk ring: " + f);
    const std::string z = gi::startup_line(0, n, 30000, strict_park, none, cpus, "");
    expect(contains(z, "rank 0: grace 30000 ms (min(GRACE_MS, heartbeat 30000 ms))"), "rank 0's grace capped: " + z);
  }
  expect(gi::ignored_line(3) == "[r3] coolidle: MIRAGE_GLM53_IDLE_PARK=1 ignored: idle parking is serving-only (batch mode)",
         "the batch-mode line: " + gi::ignored_line(3));
  const gi::RingCounters d{12, 3, 0, 1}, b{7, 2, 0, 0};
  const std::string en = gi::entry_line(1, 4, 61234.56, 57, 1003.04, d, b);
  expect(en == "[r1] coolidle: idle entry #4 t=61234.6ms nop=#57 active=1003.0ms; decode parks=12 wakes=3 violations=0 "
               "staged_while_idle=1; bulk parks=7 wakes=2 violations=0 staged_while_idle=0",
         "the entry line: " + en);
  const std::string ex0 = gi::exit_line(0, 4, 71234.5, gi::kInput, 58, 10000.0, d, b);
  expect(ex0 == "[r0] coolidle: idle exit #4 t=71234.5ms by=input first=#58 idle=10000.0ms; decode parks=12 wakes=3 "
                "violations=0 staged_while_idle=1; bulk parks=7 wakes=2 violations=0 staged_while_idle=0",
         "rank 0's exit line: " + ex0);
  const std::string ex1 = gi::exit_line(2, 4, 71235.0, 2, 58, 9999.9, d, b);
  expect(contains(ex1, "[r2] coolidle: idle exit #4 t=71235.0ms by=op2 first=#58 idle=9999.9ms; decode parks=12 "),
         "a follower's exit line: " + ex1);
  const gi::RingCounters big{UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX};
  const std::string full = gi::exit_line(INT_MIN, UINT64_MAX, 1e12, INT_MIN, UINT64_MAX, 1e12, big, big);
  expect(contains(full, "staged_while_idle=18446744073709551615; bulk parks=18446744073709551615") &&
             full.size() > 300 && full.substr(full.size() - 20) == "18446744073709551615",
         "the widest exit line is not cut");
  // each kind has its own marker, and no line carries another's
  const std::string marks[] = {"coolidle: idle parking on (", "coolidle: MIRAGE_GLM53_IDLE_PARK=1 ignored",
                               "coolidle: idle entry #", "coolidle: idle exit #"};
  const std::string lines[] = {r0, gi::ignored_line(0), en, ex0};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j)
      expect(contains(lines[i], marks[j]) == (i == j), "marker " + std::to_string(j) + " in line " + std::to_string(i));
}

}  // namespace

int main() {
  parse_tests();
  refusal_tests();
  poll_tests();
  action_tests();
  bound_tests();
  cpu_tests();
  line_tests();
  std::printf("idle_core_test: %d checks, %d failures: %s\n", checks, failures, failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}
