// Host-only (coolidle A2; docs/plans/glm-coolidle.md section 11, U1-U3): the RDMA proxies' idle gate
// (rdma_idle_gate.hpp) on the real futex, and its park decisions over a fake clock.
//   - U1 (the gate): the word encoding (activate on idle bumps the epoch and clears idle; activate on active changes
//     nothing and makes no system call, counted through the gate's syscalls() hook; set_idle keeps the epoch; the
//     epoch wraps), EAGAIN on a stale word, an unchanged park returns within its limit plus 50 ms, wake_all wakes
//     every parker without changing the word, and the stress: 100k activate / set_idle cycles against a parker with
//     a 1 s limit, every activation seen within 50 ms.
//   - U2 (ParkPolicy, a fake clock): no park before the linger ends and a park after it, work resets the linger, the
//     clock is read only every 256 quiet iterations, PARK_MS is capped at timeout / 8, NAP_US = 0 means no gate, a
//     wake with no work re-parks after one iteration.
//   - U3 (classify): a strict ring whose doorbell moved under an unchanged word is a violation, a changed epoch
//     resumes, a non-strict ring counts staged_while_idle, and the Nop's doorbell read during the linger is never
//     classified (through the policy's own park step, over a model of the loop's posting).
// Beyond section 11, marked "extra": the park step's per-ring counters, the self-disable after a violation, the
// real wake path through the park step, and set_timer_slack().
#include "rdma_idle_gate.hpp"

#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace tp = mirage::tp2_serving;
using namespace std::chrono_literals;
using Steady = std::chrono::steady_clock;
using G = tp::RdmaIdleGate;
using V = tp::ParkVerdict;
using W = tp::RdmaIdleWait;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
  if (ok) return;
  ++failures;
  std::fprintf(stderr, "FAILED: %s\n", what.c_str());
}

std::string name(W wait) {
  switch (wait) {
    case W::woken:
      return "woken";
    case W::timed_out:
      return "timed_out";
    case W::stale:
      return "stale";
    case W::interrupted:
      return "interrupted";
    case W::failed:
      return "failed";
  }
  return "?";
}

std::int64_t us_since(Steady::time_point t0) {
  return std::chrono::duration_cast<std::chrono::microseconds>(Steady::now() - t0).count();
}

pid_t this_tid() { return static_cast<pid_t>(::syscall(SYS_gettid)); }

// The scheduler state of one of this process's threads (/proc/self/task/<tid>/stat, the field after the command
// name): 'S' while it sleeps, here in its futex wait.
char thread_state(pid_t tid) {
  const std::string path = "/proc/self/task/" + std::to_string(tid) + "/stat";
  std::FILE* file = std::fopen(path.c_str(), "r");
  if (file == nullptr) return '?';
  char text[512];
  const std::size_t n = std::fread(text, 1, sizeof(text) - 1, file);
  std::fclose(file);
  text[n] = '\0';
  const char* end = std::strrchr(text, ')');
  return end != nullptr && end[1] == ' ' ? end[2] : '?';
}

// A fake steady clock (U2): the time is set by the test, and every now() is counted.
struct FakeClock {
  using rep = std::int64_t;
  using period = std::micro;
  using duration = std::chrono::duration<rep, period>;
  using time_point = std::chrono::time_point<FakeClock, duration>;
  static constexpr bool is_steady = true;
  static inline time_point at{};
  static inline std::uint64_t reads = 0;
  static time_point now() noexcept {
    ++reads;
    return at;
  }
  static void set(std::int64_t us) noexcept { at = time_point(duration(us)); }
};
using Policy = tp::ParkPolicy<FakeClock>;

// Injected waits (the park step's futex wait replaced): a wake, and the bound passing.
constexpr auto woke = [](std::uint32_t, std::chrono::microseconds) noexcept { return W::woken; };

// Runs quiet iterations, iteration k ending at fake time k us, until the policy says park (or `cap` iterations).
// Returns the iteration it said so at, or -1. `i` is the running iteration index.
std::int64_t until_park(Policy& policy, std::int64_t& i, std::int64_t cap = 1000000) {
  for (const std::int64_t stop = i + cap; i < stop;) {
    FakeClock::set(++i);
    if (policy.end_iteration()) return i;
  }
  return -1;
}

// ---- U1: the gate --------------------------------------------------------------------------------------------

void u1_word() {
  G gate;
  check(gate.observe() == 0 && !G::idle(0) && G::epoch(0) == 0, "U1 word: a gate starts at 0 (active, epoch 0)");
  const std::uint64_t calls = gate.syscalls();
  check(!gate.activate() && gate.observe() == 0 && gate.syscalls() == calls,
        "U1 word: activate on active changes nothing and makes no system call");
  gate.set_idle();
  check(gate.observe() == 1 && gate.syscalls() == calls, "U1 word: set_idle keeps epoch 0 (word 1), no system call");
  check(gate.activate() && gate.observe() == 2 && gate.syscalls() == calls + 1,
        "U1 word: activate on idle bumps the epoch to 1 and clears idle (word 2), one wake");
  check(!gate.activate() && gate.observe() == 2 && gate.syscalls() == calls + 1,
        "U1 word: activate on active again changes nothing and makes no system call");
  bool ok = true;
  for (std::uint32_t k = 2; k <= 1000; ++k) {
    gate.set_idle();
    const std::uint32_t idle_word = gate.observe();
    ok = ok && G::idle(idle_word) && G::epoch(idle_word) == k - 1;
    gate.set_idle();
    ok = ok && gate.observe() == idle_word;
    ok = ok && gate.activate();
    const std::uint32_t active_word = gate.observe();
    ok = ok && !G::idle(active_word) && G::epoch(active_word) == k;
    ok = ok && !gate.activate() && gate.observe() == active_word;
  }
  check(ok && gate.syscalls() == calls + 1000,
        "U1 word: 1,000 cycles: each activation from idle bumps the epoch by one (one wake), set_idle keeps it, "
        "activate on active is free");
  check(G::activated(1) == 2 && G::activated(7) == 8 && G::activated(0xFFFFFFFFu) == 0,
        "U1 word: activated() is the next epoch, active (epoch 2^31 - 1 wraps to 0)");
  G top(0xFFFFFFFEu);  // the test hook: epoch 2^31 - 1, active
  check(G::epoch(top.observe()) == 0x7FFFFFFFu && !G::idle(top.observe()), "U1 wrap: a gate at epoch 2^31 - 1");
  top.set_idle();
  check(top.observe() == 0xFFFFFFFFu, "U1 wrap: set_idle at epoch 2^31 - 1 keeps the epoch");
  check(top.activate() && top.observe() == 0 && top.syscalls() == 1,
        "U1 wrap: the next activation wraps the epoch to 0, active");
  top.set_idle();
  check(top.activate() && top.observe() == 2, "U1 wrap: and counts on from 0");
}

void u1_stale() {
  G gate;
  gate.set_idle();
  const std::uint32_t old = gate.observe();
  static_cast<void>(gate.activate());
  const std::uint64_t calls = gate.syscalls();
  const auto t0 = Steady::now();
  const W wait = gate.park(old, 1s);
  const std::int64_t us = us_since(t0);
  check(wait == W::stale, "U1 stale: a park on a stale word returns EAGAIN (got " + name(wait) + ")");
  check(us < 50000, "U1 stale: at once (" + std::to_string(us) + " us)");
  check(gate.observe() == 2 && gate.syscalls() == calls + 1, "U1 stale: the word unchanged; one futex call");
}

void u1_unchanged_park() {
  G gate;
  gate.set_idle();
  const std::uint32_t word = gate.observe();
  for (const auto limit : {200us, 1000us, 20000us, 100000us}) {
    const auto t0 = Steady::now();
    const W wait = gate.park(word, limit);
    const auto elapsed = Steady::now() - t0;
    const std::string at = std::to_string(limit.count()) + " us limit: " + name(wait) + " after " +
                           std::to_string(std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count()) +
                           " us";
    check(wait == W::timed_out, "U1 unchanged park: the bound ends it: " + at);
    check(elapsed >= limit && elapsed <= limit + 50ms,
          "U1 unchanged park: returns within its limit plus 50 ms, and not before its limit: " + at);
    check(gate.observe() == word, "U1 unchanged park: the word unchanged");
  }
}

void u1_wake_all() {
  G gate;
  gate.set_idle();
  const std::uint32_t word = gate.observe();
  constexpr int parkers = 4;
  std::array<std::atomic<pid_t>, parkers> tids{};
  std::array<std::atomic<int>, parkers> results{};
  for (auto& result : results) result.store(-1);
  std::vector<std::thread> threads;
  for (int k = 0; k < parkers; ++k)
    threads.emplace_back([&, k] {
      tids[k].store(this_tid(), std::memory_order_release);  // nothing else may block between this and the wait
      results[k].store(static_cast<int>(gate.park(word, 10s)), std::memory_order_release);
    });
  // Every parker asleep in its wait before the single wake_all(): the word does not change, so a parker not yet
  // queued would sleep its whole limit.
  bool asleep = false;
  for (const auto until = Steady::now() + 5s; !asleep && Steady::now() < until;) {
    asleep = true;
    for (auto& tid : tids) {
      const pid_t t = tid.load(std::memory_order_acquire);
      asleep = asleep && t != 0 && thread_state(t) == 'S';
    }
    if (!asleep) std::this_thread::sleep_for(1ms);
  }
  check(asleep, "U1 wake_all: every parker asleep in its futex wait within 5 s");
  const std::uint64_t calls = gate.syscalls();
  const auto t0 = Steady::now();
  gate.wake_all();
  bool back = false;
  while (!back && Steady::now() < t0 + 2s) {
    back = true;
    for (auto& result : results) back = back && result.load(std::memory_order_acquire) >= 0;
    if (!back) std::this_thread::yield();
  }
  const std::int64_t us = us_since(t0);
  for (auto& thread : threads) thread.join();
  int woken = 0;
  for (auto& result : results) woken += result.load() == static_cast<int>(W::woken) ? 1 : 0;
  check(back && woken == parkers, "U1 wake_all wakes every parker: " + std::to_string(woken) + " of " +
                                      std::to_string(parkers) + " woken, all back " + std::to_string(us) +
                                      " us after it");
  check(gate.observe() == word, "U1 wake_all does not change the word");
  check(gate.syscalls() == calls + 1, "U1 wake_all: one futex call");
}

// 100k activate / set_idle cycles against one parker (1 s limit), the owner waiting for the parker to report each
// activation before the next set_idle. Three interleavings, chosen per cycle before its set_idle: free-running (the
// activation races the parker's observe and futex entry), woken (the owner waits until the parker is about to
// wait, plus 0-49 us), and stale (the owner waits until the parker holds the idle word, activates, and the parker
// then parks on the old word: EAGAIN).
void u1_stress() {
  constexpr std::uint32_t cycles = 100000;
  G gate;
  std::atomic<std::uint32_t> seen{0};          // the newest epoch the parker observed
  std::atomic<std::uint32_t> parking_on{~0U};  // the word the parker is about to park on
  std::atomic<std::uint32_t> holding{~0U};     // stale cycles: the idle word the parker holds until it changes
  std::atomic<int> mode{0};
  std::atomic<bool> stop{false};
  std::array<std::uint64_t, 5> waits{};  // per RdmaIdleWait; the parker's, read after the join
  std::thread parker([&] {
    for (;;) {
      const std::uint32_t word = gate.observe();
      seen.store(G::epoch(word), std::memory_order_release);
      if (stop.load(std::memory_order_acquire)) return;
      if (!G::idle(word)) {  // active: spin, as a proxy does
        std::this_thread::yield();
        continue;
      }
      if (mode.load(std::memory_order_acquire) == 2) {
        holding.store(word, std::memory_order_release);
        while (gate.observe() == word && !stop.load(std::memory_order_acquire)) std::this_thread::yield();
      }
      parking_on.store(word, std::memory_order_release);
      ++waits[static_cast<std::size_t>(gate.park(word, 1s))];
    }
  });
  std::mt19937 rng(20261122);
  std::uint64_t misses = 0;
  std::array<std::uint64_t, 3> missed{};  // per interleaving: free-running, woken (the parker in the futex), stale
  std::int64_t max_ns = 0;
  std::uint32_t done = 0;
  std::vector<std::int64_t> latency_ns;
  latency_ns.reserve(cycles);
  // A lost wake costs the parker's 1 s bound; after 20 the run stops, so a broken gate fails fast, not by timeout.
  for (std::uint32_t i = 1; i <= cycles && misses < 20; ++i) {
    const int m = static_cast<int>(rng() % 3);
    mode.store(m, std::memory_order_release);
    gate.set_idle();  // epoch i - 1, idle
    if (m != 0) {  // woken: until the parker is about to wait; stale: until it holds the idle word
      const std::uint32_t idle_word = gate.observe();
      const auto& flag = m == 1 ? parking_on : holding;
      for (const auto until = Steady::now() + 50ms;
           flag.load(std::memory_order_acquire) != idle_word && Steady::now() < until;)
        std::this_thread::yield();
      if (m == 1)
        for (const auto until = Steady::now() + std::chrono::microseconds(rng() % 50); Steady::now() < until;) {
        }
    }
    static_cast<void>(gate.activate());  // epoch i, active: the word stored and the wake issued
    const auto t0 = Steady::now();
    // The clock is read before each look at the parker's report, so a miss proves that 50 ms after the activation
    // the parker had not reported it (the owner's own preemption cannot make one); the latency, read after the
    // report arrived, is an upper bound.
    bool late = false;
    for (;;) {
      const auto before = Steady::now();
      if (seen.load(std::memory_order_acquire) >= i) break;
      late = late || before - t0 > 50ms;
      if (before - t0 > 5s) break;
      std::this_thread::yield();
    }
    misses += late ? 1 : 0;
    missed[static_cast<std::size_t>(m)] += late ? 1 : 0;
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Steady::now() - t0).count();
    max_ns = std::max<std::int64_t>(max_ns, ns);
    latency_ns.push_back(ns);
    done = i;
  }
  stop.store(true, std::memory_order_release);
  gate.wake_all();  // the word is active, so the parker spins or leaves; the wake is a backstop
  parker.join();
  std::uint64_t parks = 0;
  for (const auto n : waits) parks += n;
  const auto count = [&](W wait) { return static_cast<unsigned long long>(waits[static_cast<std::size_t>(wait)]); };
  std::sort(latency_ns.begin(), latency_ns.end());
  const auto pct = [&](double q) {
    return latency_ns.empty() ? 0.0
                              : static_cast<double>(latency_ns[static_cast<std::size_t>(
                                    q * static_cast<double>(latency_ns.size() - 1))]) / 1000.0;
  };
  std::printf("U1 stress: %u cycles, activation-to-seen (upper bound) p50 %.1f / p99 %.1f / p99.9 %.1f / max %.1f us, "
              "%llu parks "
              "(woken %llu, stale %llu, timed_out %llu, interrupted %llu, failed %llu)\n",
              done, pct(0.5), pct(0.99), pct(0.999), static_cast<double>(max_ns) / 1000.0,
              static_cast<unsigned long long>(parks), count(W::woken), count(W::stale), count(W::timed_out),
              count(W::interrupted), count(W::failed));
  // A lost wake keeps the parker asleep until its 1 s bound (timed_out below); a miss without one is the parker
  // waiting that long to run.
  check(misses == 0 && done == cycles, "U1 stress: every activation seen within 50 ms (" + std::to_string(misses) +
                                          " of " + std::to_string(done) + " cycles run not; max " +
                                          std::to_string(max_ns / 1000) + " us; parks that reached the 1 s bound: " +
                                          std::to_string(count(W::timed_out)) + "; missed per interleaving: " +
                                          "free-running " + std::to_string(missed[0]) + ", woken " +
                                          std::to_string(missed[1]) + ", stale " + std::to_string(missed[2]) + ")");
  check(count(W::timed_out) == 0 && count(W::failed) == 0 && count(W::interrupted) == 0,
        "U1 stress: no park ran into its 1 s bound, failed or was interrupted");
  check(count(W::woken) > 0 && count(W::stale) > 0, "U1 stress: both woken and stale (EAGAIN) parks occurred");
  check(gate.observe() == (done << 1), "U1 stress: the final word is the last cycle's epoch, active");
  check(gate.syscalls() == done + 1 + parks, "U1 stress: the futex calls are one wake per activation, the closing "
                                             "wake_all and one wait per park");
}

// ---- U2: ParkPolicy over a fake clock --------------------------------------------------------------------------

// The first park of a ring whose last work was at 0 us, gate idle, one iteration a microsecond: the first idle
// sample (iteration 256) starts the linger, and the park is the first sample at or past the linger after it.
constexpr std::int64_t first_park(std::int64_t last_work, std::int64_t linger_us) {
  return last_work + 256 + (linger_us + 255) / 256 * 256;
}

void u2_linger() {
  G gate;
  gate.set_idle();
  Policy policy(&gate, tp::RdmaIdleRing::decode, true, 2000us, 100ms, 300s);
  FakeClock::reads = 0;
  std::int64_t i = 0;
  const std::int64_t at = until_park(policy, i);
  check(at >= 2000, "U2: no park before the linger (2,000 us since the last work) ends: first at " +
                        std::to_string(at) + " us");
  check(at == first_park(0, 2000), "U2: a park after the linger, at the first sample past it (" +
                                       std::to_string(first_park(0, 2000)) + " us): " + std::to_string(at));
  check(FakeClock::reads == static_cast<std::uint64_t>(first_park(0, 2000) / 256),
        "U2: up to that park the clock was read once a sample: " + std::to_string(FakeClock::reads));
  check(policy.parking() && policy.limit() == 100ms && policy.linger() == 2000us && policy.strict(),
        "U2: the policy's settings");
}

void u2_work_resets() {
  G gate;
  gate.set_idle();
  Policy policy(&gate, tp::RdmaIdleRing::decode, true, 2000us, 100ms, 300s);
  std::int64_t at = -1;
  for (std::int64_t i = 1; i <= 1000000 && at < 0; ++i) {
    FakeClock::set(i);
    if (i == 1500 || i == 1900) policy.work();  // work inside the linger (which started at the sample at 256)
    if (policy.end_iteration()) at = i;
  }
  check(at - 1900 >= 2000, "U2: work resets the linger: no park before 2,000 us after the last work (at " +
                               std::to_string(at) + " us)");
  check(at == first_park(1900, 2000), "U2: work resets the linger: the park at the first sample past it after the "
                                      "work (" + std::to_string(first_park(1900, 2000)) + " us): " +
                                          std::to_string(at));
}

void u2_clock_sampling() {
  {
    G gate;
    gate.set_idle();
    Policy policy(&gate, tp::RdmaIdleRing::decode, true, 100000us, 100ms, 300s);  // a linger this run never reaches
    FakeClock::reads = 0;
    bool exact = true;
    std::uint64_t quiet = 0, samples = 0;
    for (std::int64_t i = 1; i <= 20000; ++i) {
      FakeClock::set(i);
      const std::uint64_t before = FakeClock::reads;
      const bool work = i % 3000 == 0 || i % 7777 == 0;
      if (work) policy.work();
      const bool park = policy.end_iteration();
      quiet = work ? 0 : quiet + 1;
      const bool read = FakeClock::reads != before;
      const bool sample = quiet > 0 && quiet % 256 == 0;
      samples += sample ? 1 : 0;
      exact = exact && !park && read == sample && FakeClock::reads - before <= 1;
    }
    check(exact && samples > 0, "U2: the clock is read exactly once every 256 quiet iterations, counted from the last "
                                "work (" + std::to_string(samples) + " samples in 20,000 iterations)");
  }
  {
    G active;  // the gate stays active: every sample is an acquire load and nothing more
    Policy policy(&active, tp::RdmaIdleRing::decode, true, 0us, 100ms, 300s);
    FakeClock::reads = 0;
    bool never = true;
    for (int i = 0; i < 100000; ++i) {
      const bool park = policy.end_iteration();
      never = never && !park;
    }
    check(never && FakeClock::reads == 0 && active.syscalls() == 0,
          "U2 (I8): while the gate is active nothing parks and no clock is read (100,000 quiet iterations)");
  }
}

void u2_cap() {
  check(tp::park_bound(100ms, 300s) == 100ms, "U2: PARK_MS 100 under the 300 s timeout stays 100 ms");
  check(tp::park_bound(1000ms, 1s) == 125ms, "U2: PARK_MS is capped at timeout / 8: 1,000 ms at 1 s -> 125 ms, not 0");
  check(tp::park_bound(1000ms, 8s) == 1000ms, "U2: PARK_MS 1,000 at 8 s is exactly the cap");
  check(tp::park_bound(1000ms, 7s) == 875ms, "U2: PARK_MS 1,000 at 7 s -> 875 ms");
  check(tp::park_bound(2000us, 1s) == 2000us && tp::park_bound(200us, 1s) == 200us,
        "U2: a nap below the cap is unchanged");
  check(tp::park_bound(0us, 300s) == 0us, "U2: a bound of 0 stays 0 (no gate)");
  G gate;
  const Policy policy(&gate, tp::RdmaIdleRing::bulk, true, 2000us, 1000ms, 1s);
  check(policy.parking() && policy.limit() == 125ms, "U2: the policy parks for the capped bound");
}

void u2_no_gate() {
  check(!tp::idle_gated(nullptr, 200us) && !tp::idle_gated(nullptr, 0us),
        "U2: no gate (every DeepSeek ring): today's loop");
  G gate;
  gate.set_idle();
  check(!tp::idle_gated(&gate, 0us) && tp::idle_gated(&gate, 200us),
        "U2: NAP_US = 0 means no gate; 200 us is gated");
  for (G* g : {&gate, static_cast<G*>(nullptr)}) {
    const std::string which = g == nullptr ? "no gate" : "NAP_US = 0";
    Policy policy(g, tp::RdmaIdleRing::decode, false, 2000us, g == nullptr ? 200us : 0us, 300s);
    FakeClock::reads = 0;
    const std::uint64_t calls = gate.syscalls();
    alignas(8) std::uint64_t bell = 0;
    bool never = true;
    for (std::int64_t i = 1; i <= 100000; ++i) {
      FakeClock::set(i);
      const bool park = policy.end_iteration();
      never = never && !park;
    }
    const tp::ParkStep step = policy.park(&bell, 0);
    check(!policy.parking() && never && !step.parked && FakeClock::reads == 0 && gate.syscalls() == calls &&
              gate.counters(tp::RdmaIdleRing::decode).snapshot().parks == 0,
          "U2: " + which + ": an inert policy never parks, never reads the clock, makes no system call");
  }
}

void u2_rearm() {
  G gate;
  gate.set_idle();
  Policy policy(&gate, tp::RdmaIdleRing::bulk, true, 2000us, 1ms, 300s);
  alignas(8) std::uint64_t bell = 0;
  std::int64_t i = 0;
  check(until_park(policy, i) == first_park(0, 2000), "U2 rearm: the first park after the linger");
  const tp::ParkStep first = policy.park(&bell, 0, woke);
  check(first.parked && first.wait == W::woken && first.verdict == V::resume, "U2 rearm: a park ended by a wake");
  const std::uint64_t reads = FakeClock::reads;
  FakeClock::set(++i);
  check(policy.end_iteration(), "U2: a wake with no work re-parks after one iteration");
  check(FakeClock::reads == reads, "U2: that re-park takes no sample (no clock read)");
  const tp::ParkStep second = policy.park(&bell, 0);  // the real futex, 1 ms
  check(second.parked && second.wait == W::timed_out, "U2 rearm: the re-park waits its bound on the real futex (" +
                                                          name(second.wait) + ")");
  FakeClock::set(++i);
  check(policy.end_iteration(), "U2: after a park that hit its bound with no work, the next iteration re-parks too");
  check(policy.park(&bell, 0, woke).parked, "U2 rearm: third park");
  FakeClock::set(++i);
  policy.work();  // the iteration after this wake found work: no re-park, the linger restarts
  check(!policy.end_iteration(), "U2: a wake whose iteration has work does not re-park");
  const std::int64_t work_at = i;
  check(until_park(policy, i) == first_park(work_at, 2000),
        "U2: after that work the next park comes only after a full linger");
  const auto counters = gate.counters(tp::RdmaIdleRing::bulk).snapshot();
  check(counters.parks == 3 && counters.wakes == 2 && counters.violations == 0 && counters.staged_while_idle == 0,
        "U2 rearm (extra): the bulk ring's counters (3 parks, 2 wakes)");
  check(gate.counters(tp::RdmaIdleRing::decode).snapshot().parks == 0,
        "U2 rearm (extra): the decode ring's counters untouched");
}

// Extra: the idle exit as the policy sees it. A park step that finds the word active (the owner activated after the
// decision to park) does not wait, and the linger restarts at the next idle sample; so it does after a sample that
// finds the word active.
void u2_idle_exit() {
  {
    G gate;
    gate.set_idle();
    Policy policy(&gate, tp::RdmaIdleRing::decode, true, 2000us, 100ms, 300s);
    alignas(8) std::uint64_t bell = 0;
    std::int64_t i = 0;
    check(until_park(policy, i) == first_park(0, 2000), "U2 idle exit (extra): the decision to park");
    static_cast<void>(gate.activate());  // the idle exit lands between the decision and the park step
    const std::uint64_t calls = gate.syscalls();
    const tp::ParkStep step = policy.park(&bell, 0);
    check(!step.parked && gate.syscalls() == calls && gate.counters(tp::RdmaIdleRing::decode).snapshot().parks == 0 &&
              policy.parking(),
          "U2 idle exit (extra): a park step that finds the word active does not wait (no futex call)");
    gate.set_idle();  // idle again at once, with no work in between
    const std::int64_t exit_at = i;
    check(until_park(policy, i) == first_park(exit_at, 2000),
          "U2 idle exit (extra): after it the linger restarts at the next idle sample (park at " + std::to_string(i) +
              " us)");
  }
  {
    G gate;
    gate.set_idle();
    Policy policy(&gate, tp::RdmaIdleRing::decode, true, 2000us, 100ms, 300s);
    std::int64_t i = 0;
    bool quiet = true;
    for (; i < 1100;) {  // the sample at 256 starts the linger; active from 1,000 us to 1,100 us (the sample at 1,024)
      FakeClock::set(++i);
      if (i == 1000) static_cast<void>(gate.activate());
      const bool park = policy.end_iteration();
      quiet = quiet && !park;
    }
    gate.set_idle();
    const std::int64_t at = until_park(policy, i);
    check(quiet && at == 1280 + 2048,
          "U2 idle exit (extra): a sample that finds the word active restarts the linger at the next idle sample "
          "(park at 3,328 us, not 2,304): " + std::to_string(at));
  }
}

// ---- U3: classify ----------------------------------------------------------------------------------------------

void u3_classify() {
  const std::uint32_t w = 7;                      // epoch 3, idle
  const std::uint32_t next = G::activated(w);     // epoch 4, active
  const std::uint32_t next_idle = next | G::idle_bit;  // epoch 4, idle: an activation and a new idle entry
  check(tp::classify(true, 10, w, 11, w) == V::violation,
        "U3: strict ring, doorbell moved, word unchanged: violation");
  check(tp::classify(true, 10, w, 11, next) == V::resume && tp::classify(true, 10, w, 11, next_idle) == V::resume &&
            tp::classify(false, 10, w, 11, next) == V::resume && tp::classify(false, 10, w, 11, next_idle) == V::resume,
        "U3: epoch changed: resume");
  check(tp::classify(false, 10, w, 11, w) == V::staged_while_idle,
        "U3: non-strict ring, doorbell moved, word unchanged: staged_while_idle");
  check(tp::classify(true, 10, w, 10, w) == V::resume && tp::classify(false, 10, w, 10, w) == V::resume &&
            tp::classify(true, 10, w, 10, next) == V::resume,
        "U3 (extra): the doorbell did not move: resume");
}

// The part of a gated proxy iteration the policy sees: post up to the doorbell (each post is work), end the
// iteration and, when the policy says so, run the park step (the real futex).
struct ModelRing {
  Policy& policy;
  std::uint64_t& bell;  // the staging kernel's doorbell store in the real ring
  std::uint64_t posted;
  std::optional<tp::ParkStep> iterate() {
    const std::uint64_t ring = __atomic_load_n(&bell, __ATOMIC_ACQUIRE);
    while (posted < ring) {
      ++posted;
      policy.work();
    }
    if (!policy.end_iteration()) return std::nullopt;
    return policy.park(&bell, posted);
  }
};

void u3_nop_during_linger() {
  for (const bool strict : {true, false}) {
    const std::string kind = strict ? "strict ring" : "non-strict ring";
    G gate;
    gate.set_idle();  // the idle entry, after the Nop's sync
    Policy policy(&gate, tp::RdmaIdleRing::decode, strict, 2000us, 1ms, 300s);
    alignas(8) std::uint64_t bell = 5;
    ModelRing ring{policy, bell, 5};
    std::int64_t i = 0;
    bool lingering = true;
    while (i < 1000) {
      FakeClock::set(++i);
      const bool parked = ring.iterate().has_value();
      lingering = lingering && !parked;
    }
    check(lingering, "U3 " + kind + ": lingering for the first 1,000 us after the idle entry");
    __atomic_store_n(&bell, 6, __ATOMIC_RELEASE);  // the Nop's own doorbell, first read after set_idle
    std::optional<tp::ParkStep> step;
    while (!step && i < 1000000) {
      FakeClock::set(++i);
      step = ring.iterate();
    }
    check(ring.posted == 6 && step && step->parked && step->verdict == V::resume && step->wait == W::timed_out,
          "U3 " + kind + ": the Nop's doorbell read during the linger is posted as work, and the park after the "
                         "linger resumes");
    check(i == first_park(1001, 2000), "U3 " + kind + ": that post restarted the linger (park at " +
                                           std::to_string(i) + " us)");
    auto counters = gate.counters(tp::RdmaIdleRing::decode).snapshot();
    check(counters.parks == 1 && counters.violations == 0 && counters.staged_while_idle == 0 && policy.parking(),
          "U3 " + kind + ": the Nop's doorbell read during the linger is never classified");
    // The wake found no work: the next iteration parks again (step 7).
    FakeClock::set(++i);
    const std::optional<tp::ParkStep> again = ring.iterate();
    check(again && again->parked && again->verdict == V::resume, "U3 " + kind + ": re-park after the workless wake");
    // The same stage landing between the decision to park and the park step's first doorbell read: no park.
    FakeClock::set(++i);
    check(policy.end_iteration(), "U3 " + kind + ": the next re-park decision");
    __atomic_store_n(&bell, 7, __ATOMIC_RELEASE);
    const tp::ParkStep late = policy.park(&bell, ring.posted);
    counters = gate.counters(tp::RdmaIdleRing::decode).snapshot();
    check(!late.parked && counters.parks == 2 && counters.violations == 0 && counters.staged_while_idle == 0,
          "U3 " + kind + ": a doorbell ahead of the posts at the park step: no park, nothing classified");
    FakeClock::set(++i);
    check(!ring.iterate() && ring.posted == 7, "U3 " + kind + ": the next iteration posts it (work)");
  }
}

void u3_park_step() {
  // A wait during which the doorbell moves and the word does not (an illegal stage on a strict ring).
  const auto stage_during = [](std::uint64_t& bell) {
    return [&bell](std::uint32_t, std::chrono::microseconds) noexcept {
      __atomic_store_n(&bell, bell + 1, __ATOMIC_RELEASE);
      return W::timed_out;
    };
  };
  {
    G gate;
    gate.set_idle();
    Policy policy(&gate, tp::RdmaIdleRing::decode, true, 0us, 100ms, 300s);
    alignas(8) std::uint64_t bell = 3;
    std::int64_t i = 0;
    check(until_park(policy, i) == 256, "U3 (extra): with no linger the first idle sample parks");
    const tp::ParkStep step = policy.park(&bell, 3, stage_during(bell));
    const auto counters = gate.counters(tp::RdmaIdleRing::decode).snapshot();
    check(step.parked && step.verdict == V::violation && step.turned_off && counters.violations == 1 &&
              counters.parks == 1 && counters.staged_while_idle == 0,
          "U3: strict ring, doorbell moved during the park, word unchanged: a violation, counted");
    bool never = true;
    for (int k = 0; k < 100000; ++k) {
      const bool park = policy.end_iteration();
      never = never && !park;
    }
    check(!policy.parking() && policy.off_reason() != nullptr && never && !policy.park(&bell, 4).parked,
          "U3 (extra): after a violation the ring's parking is off for good (it spins as today)");
    check(gate.counters(tp::RdmaIdleRing::bulk).snapshot().violations == 0,
          "U3 (extra): the other ring's counters untouched");
  }
  {
    G gate;
    gate.set_idle();
    Policy policy(&gate, tp::RdmaIdleRing::decode, false, 0us, 200us, 300s);
    alignas(8) std::uint64_t bell = 3;
    std::int64_t i = 0;
    static_cast<void>(until_park(policy, i));
    const tp::ParkStep step = policy.park(&bell, 3, stage_during(bell));
    const auto counters = gate.counters(tp::RdmaIdleRing::decode).snapshot();
    check(step.parked && step.verdict == V::staged_while_idle && !step.turned_off && policy.parking() &&
              counters.staged_while_idle == 1 && counters.violations == 0,
          "U3: non-strict ring, doorbell moved during the nap, word unchanged: staged_while_idle, still parking");
  }
  for (const bool strict : {true, false}) {
    G gate;
    gate.set_idle();
    Policy policy(&gate, tp::RdmaIdleRing::bulk, strict, 0us, 100ms, 300s);
    alignas(8) std::uint64_t bell = 3;
    std::int64_t i = 0;
    static_cast<void>(until_park(policy, i));
    const auto legal = [&gate, &bell](std::uint32_t, std::chrono::microseconds) noexcept {
      static_cast<void>(gate.activate());  // the owner activates before any legal stage
      __atomic_store_n(&bell, 4, __ATOMIC_RELEASE);
      return W::woken;
    };
    const tp::ParkStep step = policy.park(&bell, 3, legal);
    const auto counters = gate.counters(tp::RdmaIdleRing::bulk).snapshot();
    check(step.parked && step.verdict == V::resume && !step.turned_off && policy.parking() && counters.wakes == 1 &&
              counters.violations == 0 && counters.staged_while_idle == 0,
          std::string("U3: epoch changed (an activation, then the stage) during the park: resume, ") +
              (strict ? "strict" : "non-strict"));
  }
  {
    // Extra: a failed futex wait turns parking off (fail-safe: the ring spins as today); an interrupted one is a
    // re-check like any other return.
    G gate;
    gate.set_idle();
    Policy failing(&gate, tp::RdmaIdleRing::decode, false, 0us, 200us, 300s);
    Policy interrupted(&gate, tp::RdmaIdleRing::bulk, false, 0us, 200us, 300s);
    alignas(8) std::uint64_t bell = 3;
    std::int64_t i = 0;
    static_cast<void>(until_park(failing, i));
    i = 0;
    static_cast<void>(until_park(interrupted, i));
    const auto fail = [](std::uint32_t, std::chrono::microseconds) noexcept { return W::failed; };
    const auto eintr = [](std::uint32_t, std::chrono::microseconds) noexcept { return W::interrupted; };
    const tp::ParkStep failed_step = failing.park(&bell, 3, fail);
    const auto decode = gate.counters(tp::RdmaIdleRing::decode).snapshot();
    check(failed_step.parked && failed_step.wait == W::failed && failed_step.verdict == V::resume &&
              failed_step.turned_off &&
              !failing.parking() && failing.off_reason() != nullptr && !failing.end_iteration() &&
              decode.parks == 1 && decode.wakes == 0 && decode.violations == 0,
          "U3 (extra): a failed futex wait turns the ring's parking off");
    const tp::ParkStep signalled = interrupted.park(&bell, 3, eintr);
    check(signalled.parked && signalled.wait == W::interrupted && !signalled.turned_off && interrupted.parking() &&
              interrupted.end_iteration(),
          "U3 (extra): an interrupted wait keeps parking on and re-parks after one iteration");
  }
  {
    // Extra: the same on the real futex, another thread acting as the owner (activate, then stage).
    G gate;
    gate.set_idle();
    Policy policy(&gate, tp::RdmaIdleRing::decode, true, 0us, 1000ms, 300s);
    alignas(8) std::uint64_t bell = 3;
    std::int64_t i = 0;
    static_cast<void>(until_park(policy, i));
    std::thread owner([&] {
      std::this_thread::sleep_for(20ms);
      static_cast<void>(gate.activate());
      __atomic_store_n(&bell, 4, __ATOMIC_RELEASE);
    });
    const auto t0 = Steady::now();
    const tp::ParkStep step = policy.park(&bell, 3);
    const std::int64_t us = us_since(t0);
    owner.join();
    const auto counters = gate.counters(tp::RdmaIdleRing::decode).snapshot();
    check(step.parked && (step.wait == W::woken || step.wait == W::stale) && step.verdict == V::resume &&
              policy.parking() && us < 500000 && counters.wakes == (step.wait == W::woken ? 1U : 0U),
          "U3 (extra): on the real futex an activation ends the park and the stage after it resumes (" +
              name(step.wait) + " after " + std::to_string(us) + " us)");
  }
}

// ---- Extra: set_timer_slack ------------------------------------------------------------------------------------

void extra_timer_slack() {
  const auto main_before = tp::timer_slack();
  std::thread thread([] {
    const bool set = tp::set_timer_slack(tp::idle_timer_slack);
    const auto after = tp::timer_slack();
    const bool zero = tp::set_timer_slack(0ns);
    const auto kept = tp::timer_slack();
    check(set && after == 1000ns, "extra: set_timer_slack(1 us) sets the calling thread's slack (" +
                                      std::to_string(after.count()) + " ns)");
    check(!zero && kept == 1000ns, "extra: set_timer_slack(0) is refused (it would reset to the default)");
  });
  thread.join();
  check(tp::timer_slack() == main_before, "extra: other threads keep their slack (" +
                                              std::to_string(main_before.count()) + " ns)");
}
}  // namespace

int main() {
  u1_word();
  u1_stale();
  u1_unchanged_park();
  u1_wake_all();
  u1_stress();
  u2_linger();
  u2_work_resets();
  u2_clock_sampling();
  u2_cap();
  u2_no_gate();
  u2_rearm();
  u2_idle_exit();
  u3_classify();
  u3_nop_during_linger();
  u3_park_step();
  extra_timer_slack();
  if (failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  std::puts("rdma_idle_gate_test: OK");
  return 0;
}
