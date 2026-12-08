// Host logic of the GLM engine's idle-aware waiting (coolidle phase A, docs/plans/glm-coolidle.md sections 3.2, 3.3,
// 3.7, 5 and 7): the switches and their start-up checks, rank 0's input poll timeout, a follower's action per command,
// which gate transitions the idle lines report, the park bounds, the CPUs kept for the proxies, and the coolidle log
// lines. engine.cu calls these on every rank; tests/idle_core_test.cpp (U5) checks the same code on a CPU. Host only and
// self-contained: no CUDA, no verbs, no gate. The gate is the tp2_serving module's (rdma_idle_gate.hpp); engine.cu
// static_asserts that its park_bound() and kOpNop agree with this file.
//
// The switches (section 5): each defaults to off, is rank-local and only changes timing, so none is in the serving
// configuration check or in the ring's hello words.
//   MIRAGE_GLM53_IDLE_PARK          0 | 1             (0)     phase A under --serve-session; batch mode ignores it (one line)
//   MIRAGE_GLM53_IDLE_GRACE_MS      50 .. 60000       (1000)  rank 0: input silence before the idle-entry kOpNop;
//                                                             effective min(GRACE_MS, the heartbeat interval)
//   MIRAGE_GLM53_IDLE_NAP_US        0 | 50 .. 2000    (200)   a follower's decode-ring nap (0: that ring keeps today's
//                                                             loop); also the follower main thread's nap (FOLLOW_WAIT=nap)
//   MIRAGE_GLM53_IDLE_PARK_MS       1 .. 1000         (100)   the park bound of rank 0's decode ring and of every bulk
//                                                             ring, capped at the ring's progress_timeout / 8
//   MIRAGE_GLM53_IDLE_LINGER_US     0 .. 100000       (2000)  quiet time before a proxy parks
//   MIRAGE_GLM53_IDLE_FOLLOW_WAIT   event | nap | spin (event) the follower main thread's wait after a kOpNop
//   MIRAGE_GLM53_IDLE_RESERVE_CPUS  0 | 1             (1)     the main thread leaves CPUs n - 1 and n - 2 to the proxies
// A value is decimal digits only (no sign, space or suffix; at most 9 digits) within its range, or one of the exact
// words. An empty value counts as unset (engine.cu's `v && *v` convention; glm_service.sh's FAST list passes only
// non-empty values). Anything else throws at start-up (fail closed), whether or not IDLE_PARK is set; with IDLE_PARK
// unset or 0 the other values are checked and otherwise ignored. The follow-ups' names (IDLE_BULK_DECODE, LONG_WAIT,
// LONG_WAIT_SPIN_US, LONG_WAIT_MIN_TOKENS: phases B and C) are not read here: an engine without them ignores them.
//
// The coolidle lines (stderr, under IDLE_PARK=1 only: with every switch unset the engine prints none). Each kind has
// its own marker:
//   "[rN] coolidle: idle parking on (...)"                  once per rank at serving start: every setting, then this
//                                                           rank's effective ones (startup_line)
//   "[rN] coolidle: MIRAGE_GLM53_IDLE_PARK=1 ignored: ..."  once per rank in batch mode (ignored_line)
//   "[rN] coolidle: idle entry #K ..."                      idle period K begins (entry_line)
//   "[rN] coolidle: idle exit #K ..."                       idle period K ends (exit_line)
// Entry and exit lines carry t= (ms on the serve-cmd lines' clock, Serving::t0) and the cumulative counters of both
// rings (parks, wakes, violations, staged_while_idle; a rank without a bulk ring shows zeros there).
// An idle period is the rank's, not each flip of the gate word:
//   - A follower enters at a kOpNop that finds its gate active and exits at the first other command. These are its
//     gate's own edges, since a follower never activates for a kOpNop.
//   - Rank 0 enters after the idle-entry kOpNop's sync, when the gate was active before that kOpNop. It exits on input,
//     or on any command but a kOpNop. A heartbeat kOpNop while idle activates rank 0's gate for its own stage
//     (Serving::exchange) and sets it idle again after its sync. The rank stays in its idle period, so neither flip is
//     reported, as on the followers.
#pragma once

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace glm53_idle {

// engine.cu's kOpNop, the idle heartbeat (the engine static_asserts the two are equal).
inline constexpr std::int32_t kOpNop = 9;
// Rank 0's exit cause for input (exit_line by=input); the ops start at 1.
inline constexpr std::int32_t kInput = 0;

inline constexpr char kEnvPark[] = "MIRAGE_GLM53_IDLE_PARK";
inline constexpr char kEnvGrace[] = "MIRAGE_GLM53_IDLE_GRACE_MS";
inline constexpr char kEnvNap[] = "MIRAGE_GLM53_IDLE_NAP_US";
inline constexpr char kEnvParkMs[] = "MIRAGE_GLM53_IDLE_PARK_MS";
inline constexpr char kEnvLinger[] = "MIRAGE_GLM53_IDLE_LINGER_US";
inline constexpr char kEnvFollowWait[] = "MIRAGE_GLM53_IDLE_FOLLOW_WAIT";
inline constexpr char kEnvReserve[] = "MIRAGE_GLM53_IDLE_RESERVE_CPUS";
// The engine's own switches the refusals read (engine.cu: the ring starts and the heartbeat runs unless the value
// starts with '0').
inline constexpr char kEnvRdma[] = "MIRAGE_GLM53_RDMA";
inline constexpr char kEnvHeartbeat[] = "MIRAGE_GLM53_SERVE_HEARTBEAT";

inline constexpr int kGraceMinMs = 50, kGraceMaxMs = 60000, kGraceDefaultMs = 1000;
inline constexpr int kNapMinUs = 50, kNapMaxUs = 2000, kNapDefaultUs = 200;  // or 0
inline constexpr int kParkMinMs = 1, kParkMaxMs = 1000, kParkDefaultMs = 100;
inline constexpr int kLingerMinUs = 0, kLingerMaxUs = 100000, kLingerDefaultUs = 2000;

// The follower main thread's wait for the command after a kOpNop (section 3.3): a blocking-sync event
// (cudaEventSynchronize), a query every NAP_US with the NotReady guard, or today's cudaStreamSynchronize.
enum class FollowWait : std::uint8_t { event, nap, spin };
constexpr const char* name(FollowWait w) noexcept {
  switch (w) {
    case FollowWait::event:
      return "event";
    case FollowWait::nap:
      return "nap";
    case FollowWait::spin:
      return "spin";
  }
  return "?";
}

struct Config {
  bool park = false;
  int grace_ms = kGraceDefaultMs;
  int nap_us = kNapDefaultUs;
  int park_ms = kParkDefaultMs;
  int linger_us = kLingerDefaultUs;
  FollowWait follow_wait = FollowWait::event;
  bool reserve_cpus = true;
  friend bool operator==(const Config&, const Config&) = default;
};

namespace detail {

// A value as an error message shows it: quoted, at most 40 characters.
inline std::string shown(const char* v) {
  std::string s(v);
  if (s.size() > 40) s = s.substr(0, 40) + "...";
  return "'" + s + "'";
}
// Decimal digits only, 1 to 9 of them (no sign, space or suffix); -1 for anything else.
inline long long digits(const char* v) {
  long long x = 0;
  int n = 0;
  for (; v[n] != '\0'; ++n) {
    if (n == 9 || v[n] < '0' || v[n] > '9') return -1;
    x = x * 10 + (v[n] - '0');
  }
  return n == 0 ? -1 : x;
}
inline int integer(const char* key, const char* v, int lo, int hi) {
  const long long x = digits(v);
  if (x < lo || x > hi)
    throw std::runtime_error(std::string(key) + " must be an integer in " + std::to_string(lo) + " .. " +
                             std::to_string(hi) + " (got " + shown(v) + ")");
  return static_cast<int>(x);
}
inline bool flag(const char* key, const char* v) {
  const std::string s(v);
  if (s == "0") return false;
  if (s == "1") return true;
  throw std::runtime_error(std::string(key) + " must be 0 or 1 (got " + shown(v) + ")");
}

}  // namespace detail

// The switches from a getenv-like callback (`const char* env(const char* name)`, nullptr when unset). Throws
// std::runtime_error naming the variable for a malformed value.
template <class Env>
Config parse(const Env& env) {
  const auto get = [&env](const char* key) -> const char* {
    const char* v = env(key);
    return v != nullptr && *v != '\0' ? v : nullptr;
  };
  Config c;
  if (const char* v = get(kEnvPark)) c.park = detail::flag(kEnvPark, v);
  if (const char* v = get(kEnvGrace)) c.grace_ms = detail::integer(kEnvGrace, v, kGraceMinMs, kGraceMaxMs);
  if (const char* v = get(kEnvNap)) {
    const long long x = detail::digits(v);
    if (x != 0 && (x < kNapMinUs || x > kNapMaxUs))
      throw std::runtime_error(std::string(kEnvNap) + " must be 0 or an integer in " + std::to_string(kNapMinUs) +
                               " .. " + std::to_string(kNapMaxUs) + " (got " + detail::shown(v) + ")");
    c.nap_us = static_cast<int>(x);
  }
  if (const char* v = get(kEnvParkMs)) c.park_ms = detail::integer(kEnvParkMs, v, kParkMinMs, kParkMaxMs);
  if (const char* v = get(kEnvLinger)) c.linger_us = detail::integer(kEnvLinger, v, kLingerMinUs, kLingerMaxUs);
  if (const char* v = get(kEnvFollowWait)) {
    const std::string s(v);
    if (s == "event") c.follow_wait = FollowWait::event;
    else if (s == "nap") c.follow_wait = FollowWait::nap;
    else if (s == "spin") c.follow_wait = FollowWait::spin;
    else throw std::runtime_error(std::string(kEnvFollowWait) + " must be event, nap or spin (got " + detail::shown(v) + ")");
  }
  if (const char* v = get(kEnvReserve)) c.reserve_cpus = detail::flag(kEnvReserve, v);
  return c;
}

// off: IDLE_PARK unset or 0 (no coolidle code runs, no line). ignored: IDLE_PARK=1 in batch mode (one line, nothing
// else). on: IDLE_PARK=1 under --serve-session.
enum class Mode : std::uint8_t { off, ignored, on };
constexpr Mode mode(const Config& c, bool serving) noexcept {
  return !c.park ? Mode::off : serving ? Mode::on : Mode::ignored;
}

// engine.cu's test for MIRAGE_GLM53_RDMA and MIRAGE_GLM53_SERVE_HEARTBEAT: off iff set and starting with '0'.
constexpr bool switched_off(const char* v) noexcept { return v != nullptr && v[0] == '0'; }

// The start-up refusals (section 5), "" when the configuration may run. Only Mode::on is refused, and every rank
// decides from the same environment, so the ranks refuse alike.
//   - the RDMA ring off: there is no proxy to park, and the gate's activations would cover nothing;
//   - the heartbeat off: an idle follower's armed ring would reach its progress timeout;
//   - FOLLOW_WAIT=nap with NAP_US=0: the nap would be a query spin (section 5 leaves the pair undefined; refused).
template <class Env>
std::string refusal(const Config& c, bool serving, const Env& env) {
  if (mode(c, serving) != Mode::on) return {};
  if (switched_off(env(kEnvRdma)))
    return std::string(kEnvPark) + "=1 needs the RDMA ring (" + kEnvRdma + " unset or 1)";
  if (switched_off(env(kEnvHeartbeat)))
    return std::string(kEnvPark) + "=1 needs the idle heartbeat (" + kEnvHeartbeat + " unset or 1)";
  if (c.follow_wait == FollowWait::nap && c.nap_us == 0)
    return std::string(kEnvFollowWait) + "=nap needs " + kEnvNap + " in " + std::to_string(kNapMinUs) + " .. " +
           std::to_string(kNapMaxUs) + " (the nap), not 0";
  return {};
}

// Rank 0's grace: input silence before the idle-entry kOpNop, at most the heartbeat interval.
constexpr int effective_grace_ms(int grace_ms, int hb_ms) noexcept { return grace_ms < hb_ms ? grace_ms : hb_ms; }

// Rank 0's input poll timeout (FdBuf, section 3.2). grace_ms <= 0 (coolidle off): hb_ms, today's, in every state.
// Otherwise the effective grace while the gate is active and the connection has delivered input, else hb_ms: at
// start-up, on a newly connected silent front and while idle the cadence is today's heartbeat. Only input arms the
// grace, so heartbeat kOpNops never chain.
constexpr int poll_timeout(int hb_ms, int grace_ms, bool gate_active, bool had_input) noexcept {
  return grace_ms > 0 && gate_active && had_input ? effective_grace_ms(grace_ms, hb_ms) : hb_ms;
}

// A follower's action for a received command, after the failure and quit checks, before run_cmd (section 3.3): a
// kOpNop sets the gate idle (and the next exchange waits idle); any other op activates it first, which wakes both
// proxies before the command stages anything.
enum class FollowerAction : std::uint8_t { idle, activate };
constexpr FollowerAction follower_action(std::int32_t op) noexcept {
  return op == kOpNop ? FollowerAction::idle : FollowerAction::activate;
}

// Whether rank 0's activation that found the gate idle ends the idle period (an exit line). cause: kInput or the op of
// the command being exchanged. A heartbeat kOpNop does not: the rank stays idle (see the top of this file).
constexpr bool ends_idle(std::int32_t cause) noexcept { return cause != kOpNop; }

// A ring's park bound in microseconds (section 7): `bound_us` capped at progress_timeout / 8, so a hung peer still
// fails within the timeout plus one park. The arithmetic of rdma_idle_gate.hpp's park_bound(); 0 or less stays 0 (no
// gate).
constexpr std::int64_t park_bound_us(std::int64_t bound_us, std::int64_t timeout_s) noexcept {
  if (bound_us <= 0) return 0;
  const std::int64_t cap = timeout_s * 1000000 / 8;
  return bound_us < cap ? bound_us : cap;
}
// The decode ring's bound (section 3.4): rank 0 PARK_MS, a follower NAP_US (0: no gate, today's loop).
constexpr std::int64_t decode_bound_us(const Config& c, int rank, std::int64_t timeout_s) noexcept {
  return park_bound_us(rank == 0 ? std::int64_t{c.park_ms} * 1000 : std::int64_t{c.nap_us}, timeout_s);
}
// Rank 0's decode ring is strict: it never stages while idle. A follower's stages its post-Nop exchange while idle.
constexpr bool decode_strict(int rank) noexcept { return rank == 0; }
// A bulk ring's bound (section 3.5): PARK_MS on every rank (strict).
constexpr std::int64_t bulk_bound_us(const Config& c, std::int64_t timeout_s) noexcept {
  return park_bound_us(std::int64_t{c.park_ms} * 1000, timeout_s);
}

// The CPUs the main thread leaves to the proxies (section 3.7): n - 2 (the bulk ring's, proxy_cpu(-2)) and n - 1 (the
// decode ring's), n = sysconf(_SC_NPROCESSORS_ONLN), rdma_gather.cu's arithmetic. Fewer than 3 online CPUs: none.
struct Reserved {
  int first = -1, second = -1;
  [[nodiscard]] constexpr bool any() const noexcept { return first >= 0; }
};
constexpr Reserved reserved_cpus(long online) noexcept {
  if (online < 3) return {};
  return {static_cast<int>(online - 2), static_cast<int>(online - 1)};
}

// Ascending CPU numbers as a list with ranges ("0-17", "0,2-4,7"); "none" when empty.
inline std::string cpu_list(const std::vector<int>& cpus) {
  std::string s;
  for (std::size_t i = 0; i < cpus.size();) {
    std::size_t j = i;
    while (j + 1 < cpus.size() && cpus[j + 1] == cpus[j] + 1) ++j;
    if (!s.empty()) s += ",";
    s += std::to_string(cpus[i]);
    if (j > i) s += "-" + std::to_string(cpus[j]);
    i = j + 1;
  }
  return s.empty() ? "none" : s;
}
// The reservation's outcome for the start-up line: the main thread's mask after it, or why nothing was reserved.
inline std::string reserved_text(const Reserved& r, const std::vector<int>& main_cpus) {
  return "CPUs " + std::to_string(r.first) + "," + std::to_string(r.second) +
         " reserved for the proxies (the main thread on " + cpu_list(main_cpus) + ")";
}
inline std::string unreserved_text(const std::string& why) { return "no CPUs reserved (" + why + ")"; }

// ------------------------------------------------------------------------------------------------- the lines
// One ring as the start-up line describes it.
struct RingState {
  bool exists = false;       // the ring runs on this rank
  bool gated = false;        // it runs the gated proxy loop (rdma_idle_gate.hpp idle_gated)
  bool strict = false;       // its canary
  std::int64_t bound_us = 0;  // its park bound (park_bound), when gated
};
inline std::string ring_text(const RingState& r) {
  if (!r.exists) return "none";
  if (!r.gated) return "not gated (today's loop)";
  return std::string(r.strict ? "strict" : "not strict") + ", parks <= " + std::to_string(r.bound_us) + " us";
}
inline std::string settings_text(const Config& c) {
  return std::string("IDLE_PARK=") + (c.park ? "1" : "0") + " GRACE_MS=" + std::to_string(c.grace_ms) +
         " NAP_US=" + std::to_string(c.nap_us) + " PARK_MS=" + std::to_string(c.park_ms) +
         " LINGER_US=" + std::to_string(c.linger_us) + " FOLLOW_WAIT=" + name(c.follow_wait) +
         " RESERVE_CPUS=" + (c.reserve_cpus ? "1" : "0");
}
// The start-up line (section 5: one per rank, with the effective settings). hb_ms: rank 0's heartbeat interval (a
// follower has no grace: 0). cpus: reserved_text / unreserved_text. slack: a follower's timer slack under
// FOLLOW_WAIT=nap ("" otherwise).
inline std::string startup_line(int rank, const Config& c, int hb_ms, const RingState& decode, const RingState& bulk,
                                const std::string& cpus, const std::string& slack) {
  std::string s = "[r" + std::to_string(rank) + "] coolidle: idle parking on (" + settings_text(c) + "); ";
  if (rank == 0)
    s += "rank 0: grace " + std::to_string(effective_grace_ms(c.grace_ms, hb_ms)) + " ms (min(GRACE_MS, heartbeat " +
         std::to_string(hb_ms) + " ms))";
  else
    s += std::string("follower: waits after a kOpNop: ") + name(c.follow_wait) +
         (c.follow_wait == FollowWait::nap ? " (" + std::to_string(c.nap_us) + " us, " + slack + ")" : "");
  return s + "; decode ring " + ring_text(decode) + "; bulk ring " + ring_text(bulk) + "; linger " +
         std::to_string(c.linger_us) + " us; " + cpus;
}
inline std::string ignored_line(int rank) {
  return "[r" + std::to_string(rank) + "] coolidle: " + kEnvPark + "=1 ignored: idle parking is serving-only (batch mode)";
}

// One ring's counters (rdma_idle_gate.hpp RdmaIdleCounters::Snapshot).
struct RingCounters {
  std::uint64_t parks = 0, wakes = 0, violations = 0, staged_while_idle = 0;
};
inline std::string counters_text(const RingCounters& d, const RingCounters& b) {
  char buf[512];
  std::snprintf(buf, sizeof buf,
                "decode parks=%llu wakes=%llu violations=%llu staged_while_idle=%llu; "
                "bulk parks=%llu wakes=%llu violations=%llu staged_while_idle=%llu",
                static_cast<unsigned long long>(d.parks), static_cast<unsigned long long>(d.wakes),
                static_cast<unsigned long long>(d.violations), static_cast<unsigned long long>(d.staged_while_idle),
                static_cast<unsigned long long>(b.parks), static_cast<unsigned long long>(b.wakes),
                static_cast<unsigned long long>(b.violations), static_cast<unsigned long long>(b.staged_while_idle));
  return buf;
}
// Idle period k begins at t_ms, after the kOpNop #nop (the rank's command count), active_ms after the last exit (or
// after Serving::t0).
inline std::string entry_line(int rank, std::uint64_t k, double t_ms, std::uint64_t nop, double active_ms,
                              const RingCounters& decode, const RingCounters& bulk) {
  char buf[512];
  std::snprintf(buf, sizeof buf, "[r%d] coolidle: idle entry #%llu t=%.1fms nop=#%llu active=%.1fms; ", rank,
                static_cast<unsigned long long>(k), t_ms, static_cast<unsigned long long>(nop), active_ms);
  return buf + counters_text(decode, bulk);
}
// Idle period k ends at t_ms, idle_ms after its entry; cause: kInput (rank 0's input) or the op that activated the
// gate; first: the first command of the active period (rank 0: the next one it issues; a follower: the one received).
inline std::string exit_line(int rank, std::uint64_t k, double t_ms, std::int32_t cause, std::uint64_t first,
                             double idle_ms, const RingCounters& decode, const RingCounters& bulk) {
  const std::string by = cause == kInput ? "input" : "op" + std::to_string(cause);
  char buf[512];
  std::snprintf(buf, sizeof buf, "[r%d] coolidle: idle exit #%llu t=%.1fms by=%s first=#%llu idle=%.1fms; ", rank,
                static_cast<unsigned long long>(k), t_ms, by.c_str(), static_cast<unsigned long long>(first), idle_ms);
  return buf + counters_text(decode, bulk);
}

}  // namespace glm53_idle
