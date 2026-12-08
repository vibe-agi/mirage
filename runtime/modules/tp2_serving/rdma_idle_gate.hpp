// The idle gate of the RDMA proxies (coolidle phase A; docs/plans/glm-coolidle.md sections 3.1, 3.6, 3.7 and 8):
// one word per rank, written only by its owner (the engine's main thread) and read by the rank's proxy threads,
// which park on it with a private futex once the rank is idle and they have been quiet for a linger. Pure C++20 on
// Linux: no CUDA, no verbs. Opt-in: a ring runs its gated loop only when its RdmaGatherConfig carries a gate and a
// nonzero bound (idle_gated()), which only the GLM engine sets; the *_from_env builders (DeepSeek) never do, so
// DeepSeek's proxies keep today's loop. An ungated ring's ParkPolicy is inert: constructing it stores scalars, and
// it never samples the gate, reads a clock or makes a system call.
//
// The word: bit 0 = idle, bits 1..31 = the epoch. It starts at 0 (active, epoch 0).
//   - activate() (owner): if idle, release-store the next epoch, active ((epoch + 1) << 1; the epoch wraps after
//     2^31 activations), then FUTEX_WAKE_PRIVATE every parker and return true; if active, one relaxed load and
//     nothing else (no store, no system call).
//   - set_idle() (owner): release-store word | 1, the same epoch; no system call.
//   - observe() (proxies): an acquire load.
//   - park(seen, limit) (proxies): FUTEX_WAIT_PRIVATE(word, seen, limit). It sleeps only while the word still
//     equals `seen`, and at most `limit`. Every return (a wake, the bound, a signal, a stale word) means: re-check.
//   - wake_all() (any thread): FUTEX_WAKE_PRIVATE without a change (abort, shutdown).
// No lost wake-up (section 8, I1): the owner changes the word before it wakes, and the kernel compares the word
// with `seen` under its queue lock, so a parker either finds the word changed (EAGAIN) or is queued before the
// wake. Every park is bounded besides (PARK_MS, or NAP_US on a follower's decode ring).
//
// The decisions the proxy loops only execute (section 3.6), with the loop's park state in one ParkPolicy object:
//   1. work() marks an iteration that posted, relayed or drained a completion; end_iteration() runs once at the end
//      of every iteration. Quiet iterations are counted, and every 256th samples the gate: one acquire load, which
//      under load (an active gate) is all a sample costs (I8). Only while the gate is idle does a sample read the
//      clock. The linger is timed from the first idle sample after the last work, so a ring parks LINGER after that
//      sample: later than LINGER after the last work, never earlier. end_iteration() returns true once LINGER has
//      passed.
//   2. park(): read the doorbell, then the word (acquire loads, in that order). An active word: keep spinning.
//   3. The doorbell ahead of what the ring consumed (posted, or core.staged() on the bulk ring): keep spinning; the
//      next iteration posts.
//   4. Park on the observed word for the ring's limit.
//   5. Read the doorbell, then the word, again and classify(): a strict ring whose doorbell moved under an
//      unchanged word is a violation (counted; parking turns off for that ring, which spins as today until exit);
//      a non-strict ring (a follower's decode ring, whose post-Nop stage rings while idle) counts staged_while_idle.
//   6. The loop sets loops |= 1023 after every park (ParkStep::parked), so its wall-clock progress check runs on
//      the wake iteration.
//   7. A wake whose next iteration finds no work parks again after that one full iteration; any work restarts the
//      linger.
// Also here: park_bound() (the PARK_MS cap at progress_timeout / 8), idle_gated() (no gate, or a bound of 0 such as
// NAP_US = 0: today's loop) and set_timer_slack() (1 us on the gated threads, section 3.7).
#pragma once

#include <linux/futex.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <ctime>

namespace mirage::tp2_serving {

// The two rings of a rank. Each has its own counters in the gate, so a log line (and gate C) can name the ring.
enum class RdmaIdleRing : std::uint8_t { decode = 0, bulk = 1 };

// How a park returned. Every value means: re-check.
enum class RdmaIdleWait : std::uint8_t {
  woken,        // FUTEX_WAIT returned 0: an activate() or wake_all() ended the park (or a spurious wake)
  timed_out,    // the bound passed
  stale,        // EAGAIN: the word no longer equalled `seen` when the kernel compared it
  interrupted,  // EINTR: a signal
  failed,       // any other error (no usable futex): the ring turns parking off and spins as today
};

// One ring's counters: relaxed atomics, written by the ring's proxy and read by the owner for the idle entry / exit
// lines (RdmaGather gets no new virtual, so they live in the gate the engine owns).
struct alignas(64) RdmaIdleCounters final {
  std::atomic<std::uint64_t> parks{0};              // futex waits the ring issued (parks and naps; any outcome)
  std::atomic<std::uint64_t> wakes{0};              // ...of which a wake ended (RdmaIdleWait::woken)
  std::atomic<std::uint64_t> violations{0};         // strict canary trips (ParkVerdict::violation)
  std::atomic<std::uint64_t> staged_while_idle{0};  // non-strict: the ring's own stage while idle
  struct Snapshot final {
    std::uint64_t parks{}, wakes{}, violations{}, staged_while_idle{};
  };
  [[nodiscard]] Snapshot snapshot() const noexcept {
    return {parks.load(std::memory_order_relaxed), wakes.load(std::memory_order_relaxed),
            violations.load(std::memory_order_relaxed), staged_while_idle.load(std::memory_order_relaxed)};
  }
};

// The gate. A forward declaration must say `class RdmaIdleGate;`. Lifetime: the owner declares it before the rings,
// so their destructors and abort() can still wake it while they join.
class RdmaIdleGate final {
 public:
  static constexpr std::uint32_t idle_bit = 1;

  RdmaIdleGate() noexcept = default;
  // Test hook (U1, the epoch wrap): a gate whose word starts at `word`. A serving gate starts at 0.
  explicit RdmaIdleGate(std::uint32_t word) noexcept : word_(word) {}
  RdmaIdleGate(const RdmaIdleGate&) = delete;
  RdmaIdleGate& operator=(const RdmaIdleGate&) = delete;

  [[nodiscard]] static constexpr bool idle(std::uint32_t word) noexcept { return (word & idle_bit) != 0; }
  [[nodiscard]] static constexpr std::uint32_t epoch(std::uint32_t word) noexcept { return word >> 1; }
  // The word activate() stores over an idle one: the next epoch, active (0 after epoch 2^31 - 1).
  [[nodiscard]] static constexpr std::uint32_t activated(std::uint32_t word) noexcept {
    return (word & ~idle_bit) + 2U;
  }

  // Owner only. True when the gate was idle (an idle exit: the parkers were woken).
  bool activate() noexcept {
    const std::uint32_t word = word_.load(std::memory_order_relaxed);  // the single writer's own last store
    if (!idle(word)) return false;
    word_.store(activated(word), std::memory_order_release);
    wake();
    return true;
  }
  // Owner only.
  void set_idle() noexcept {
    word_.store(word_.load(std::memory_order_relaxed) | idle_bit, std::memory_order_release);
  }

  [[nodiscard]] std::uint32_t observe() const noexcept { return word_.load(std::memory_order_acquire); }

  // Sleeps while the word equals `seen`, at most `limit` (0 or less: no sleep).
  RdmaIdleWait park(std::uint32_t seen, std::chrono::microseconds limit) noexcept {
    const auto us = limit.count() > 0 ? limit.count() : 0;
    const timespec timeout{static_cast<std::time_t>(us / 1000000), static_cast<long>(us % 1000000) * 1000L};
    syscalls_.fetch_add(1, std::memory_order_relaxed);
    if (::syscall(SYS_futex, raw(), FUTEX_WAIT_PRIVATE, seen, &timeout, nullptr, 0) == 0) return RdmaIdleWait::woken;
    switch (errno) {
      case ETIMEDOUT:
        return RdmaIdleWait::timed_out;
      case EAGAIN:
        return RdmaIdleWait::stale;
      case EINTR:
        return RdmaIdleWait::interrupted;
      default:
        return RdmaIdleWait::failed;
    }
  }

  // Any thread: wakes every parker; the word does not change.
  void wake_all() noexcept { wake(); }

  [[nodiscard]] RdmaIdleCounters& counters(RdmaIdleRing ring) noexcept {
    return counters_[static_cast<std::size_t>(ring)];
  }
  [[nodiscard]] const RdmaIdleCounters& counters(RdmaIdleRing ring) const noexcept {
    return counters_[static_cast<std::size_t>(ring)];
  }

  // Test hook (U1): the futex system calls made through this gate (wakes and waits).
  [[nodiscard]] std::uint64_t syscalls() const noexcept { return syscalls_.load(std::memory_order_relaxed); }

 private:
  static_assert(sizeof(std::atomic<std::uint32_t>) == sizeof(std::uint32_t));
  static_assert(std::atomic<std::uint32_t>::is_always_lock_free);

  // The futex calls of shm_collective.hpp's helpers, private: the word lives in this process only.
  void wake() noexcept {
    syscalls_.fetch_add(1, std::memory_order_relaxed);
    static_cast<void>(::syscall(SYS_futex, raw(), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0));
  }
  [[nodiscard]] std::uint32_t* raw() noexcept { return reinterpret_cast<std::uint32_t*>(&word_); }

  alignas(64) std::atomic<std::uint32_t> word_{0};
  std::atomic<std::uint64_t> syscalls_{0};
  std::array<RdmaIdleCounters, 2> counters_{};
};

// The verdict across one park (step 5): D0 and W were read before it (the doorbell first), D1 and W2 after it.
enum class ParkVerdict : std::uint8_t {
  resume,             // the doorbell did not move, or the word changed (an activation precedes every legal stage)
  staged_while_idle,  // a non-strict ring's own stage while idle (a follower's post-Nop exchange): expected
  violation,          // a strict ring's doorbell moved while the word stayed idle and unchanged
};
[[nodiscard]] constexpr ParkVerdict classify(bool strict, std::uint64_t d0, std::uint32_t w, std::uint64_t d1,
                                             std::uint32_t w2) noexcept {
  if (d1 == d0 || w2 != w) return ParkVerdict::resume;
  return strict ? ParkVerdict::violation : ParkVerdict::staged_while_idle;
}

// A ring's park bound: `bound` (PARK_MS on a host-woken ring, NAP_US on a follower's decode ring), capped at
// progress_timeout / 8, so a hung peer still fails within the timeout plus one park (section 7). A bound of 0 (or
// less) stays 0: no gate.
[[nodiscard]] constexpr std::chrono::microseconds park_bound(std::chrono::microseconds bound,
                                                             std::chrono::seconds progress_timeout) noexcept {
  if (bound.count() <= 0) return std::chrono::microseconds{0};
  const auto cap = std::chrono::duration_cast<std::chrono::microseconds>(progress_timeout) / 8;
  return bound < cap ? bound : cap;
}

// Whether a ring runs its gated loop: it has a gate and a nonzero bound. NAP_US = 0 on a follower's decode ring,
// or no gate at all (every DeepSeek ring), keeps today's loop.
[[nodiscard]] constexpr bool idle_gated(const RdmaIdleGate* gate, std::chrono::microseconds bound) noexcept {
  return gate != nullptr && bound.count() > 0;
}

// What one park() call did.
struct ParkStep final {
  bool parked{false};                        // the futex wait was issued (steps 2-4 passed): set loops |= 1023
  RdmaIdleWait wait{RdmaIdleWait::woken};    // how it returned (when parked)
  ParkVerdict verdict{ParkVerdict::resume};  // classify() across it (when parked)
  bool turned_off{false};                    // this call turned parking off for the ring: log off_reason() once
};

// The park state of one gated proxy loop and the decisions of section 3.6 (see the top of this file). Clock: a
// steady clock type with a static now(); tests pass a fake one.
template <class Clock = std::chrono::steady_clock>
class ParkPolicy final {
 public:
  // Quiet iterations between two gate samples (a power of two).
  static constexpr std::uint32_t sample_period = 256;
  static_assert((sample_period & (sample_period - 1)) == 0);

  // `bound` goes through park_bound(); without a gate or with a bound of 0 the policy is inert (never parks).
  constexpr ParkPolicy(RdmaIdleGate* gate, RdmaIdleRing ring, bool strict, std::chrono::microseconds linger,
                       std::chrono::microseconds bound, std::chrono::seconds progress_timeout) noexcept
      : gate_(gate),
        ring_(ring),
        strict_(strict),
        linger_(linger),
        limit_(park_bound(bound, progress_timeout)),
        off_(!idle_gated(gate, limit_)) {}

  // The iteration posted, relayed or drained a completion.
  void work() noexcept { worked_ = true; }

  // Once at the end of every iteration (after the progress check). True: call park() now.
  [[nodiscard]] bool end_iteration() noexcept {
    if (worked_) {  // any work restarts the linger
      worked_ = false;
      quiet_ = 0;
      timing_ = false;
      rearm_ = false;
      return false;
    }
    if (off_) return false;
    if (rearm_) {  // the iteration after a park found no work: park again
      rearm_ = false;
      return true;
    }
    if ((++quiet_ & (sample_period - 1)) != 0) return false;
    if (!RdmaIdleGate::idle(gate_->observe())) {  // active: no clock read; the linger restarts once idle
      timing_ = false;
      return false;
    }
    const auto now = Clock::now();
    if (!timing_) {
      timing_ = true;
      since_ = now;
    }
    return now - since_ >= linger_;
  }

  // Steps 2-5 on the gate's futex. `consumed`: the sequences the ring has taken from `doorbell` (the decode ring's
  // posted, the bulk ring's core.staged()).
  [[nodiscard]] ParkStep park(const volatile std::uint64_t* doorbell, std::uint64_t consumed) noexcept {
    return park(doorbell, consumed, [this](std::uint32_t seen, std::chrono::microseconds limit) noexcept {
      return gate_->park(seen, limit);
    });
  }

  // The same with the wait injected (tests: a wait during which the doorbell moves or the owner activates).
  // `wait(seen, limit)` returns an RdmaIdleWait.
  template <class Wait>
  [[nodiscard]] ParkStep park(const volatile std::uint64_t* doorbell, std::uint64_t consumed, Wait&& wait) noexcept {
    ParkStep step;
    if (off_) return step;
    const std::uint64_t d0 = __atomic_load_n(doorbell, __ATOMIC_ACQUIRE);
    const std::uint32_t w = gate_->observe();
    if (!RdmaIdleGate::idle(w)) {  // active again: spin; the linger restarts at the next idle sample
      timing_ = false;
      return step;
    }
    if (d0 != consumed) return step;  // the next iteration posts
    step.parked = true;
    step.wait = wait(w, limit_);
    auto& counters = gate_->counters(ring_);
    counters.parks.fetch_add(1, std::memory_order_relaxed);
    if (step.wait == RdmaIdleWait::woken) counters.wakes.fetch_add(1, std::memory_order_relaxed);
    const std::uint64_t d1 = __atomic_load_n(doorbell, __ATOMIC_ACQUIRE);
    const std::uint32_t w2 = gate_->observe();
    step.verdict = classify(strict_, d0, w, d1, w2);
    if (step.verdict == ParkVerdict::violation) {
      counters.violations.fetch_add(1, std::memory_order_relaxed);
      turn_off("a strict ring's doorbell moved while the idle gate did not change (canary)");
      step.turned_off = true;
    } else if (step.verdict == ParkVerdict::staged_while_idle) {
      counters.staged_while_idle.fetch_add(1, std::memory_order_relaxed);
    }
    if (step.wait == RdmaIdleWait::failed && !off_) {
      turn_off("the futex wait failed");
      step.turned_off = true;
    }
    rearm_ = true;
    return step;
  }

  [[nodiscard]] bool parking() const noexcept { return !off_; }  // false: inert, or turned off
  [[nodiscard]] const char* off_reason() const noexcept { return reason_; }  // set when parking turned off
  [[nodiscard]] std::chrono::microseconds limit() const noexcept { return limit_; }
  [[nodiscard]] std::chrono::microseconds linger() const noexcept { return linger_; }
  [[nodiscard]] bool strict() const noexcept { return strict_; }
  [[nodiscard]] RdmaIdleRing ring() const noexcept { return ring_; }

 private:
  void turn_off(const char* reason) noexcept {
    off_ = true;
    reason_ = reason;
  }

  RdmaIdleGate* gate_;
  RdmaIdleRing ring_;
  bool strict_;
  std::chrono::microseconds linger_;
  std::chrono::microseconds limit_;
  bool off_;
  bool worked_{false};
  bool timing_{false};  // the linger runs since since_ (the first idle sample after the last work)
  bool rearm_{false};   // the last call parked: the next quiet iteration parks again
  std::uint32_t quiet_{0};
  typename Clock::time_point since_{};
  const char* reason_{nullptr};
};

// The timer slack of the gated threads: a nap of NAP_US overshoots by about this much instead of the default 50 us.
inline constexpr std::chrono::nanoseconds idle_timer_slack{1000};

// Sets the calling thread's timer slack (prctl PR_SET_TIMERSLACK; other threads keep theirs). The kernel would take
// 0 as "reset to the default", so a slack of 0 or less is refused: false, nothing set.
inline bool set_timer_slack(std::chrono::nanoseconds slack) noexcept {
  if (slack.count() <= 0) return false;
  return ::prctl(PR_SET_TIMERSLACK, static_cast<unsigned long>(slack.count()), 0UL, 0UL, 0UL) == 0;
}

// The calling thread's timer slack (prctl PR_GET_TIMERSLACK).
[[nodiscard]] inline std::chrono::nanoseconds timer_slack() noexcept {
  const int slack = ::prctl(PR_GET_TIMERSLACK, 0UL, 0UL, 0UL, 0UL);
  return std::chrono::nanoseconds(slack < 0 ? 0 : slack);
}

}  // namespace mirage::tp2_serving
