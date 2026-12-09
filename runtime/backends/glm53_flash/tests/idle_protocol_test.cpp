// U4 of docs/plans/glm-coolidle.md section 11 (coolidle phase A): a PROTOCOL MODEL of the TP4 serving loop with
// idle-aware waiting. It is a model of the verbs code (rdma_gather.cu's proxy loops) and of engine.cu's waits, not that
// code: no verbs, no CUDA, no threads, a fake clock. CPU only.
//
// Real code under test (the headers the engine builds with):
//   - rdma_idle_gate.hpp: RdmaIdleGate (one per rank: the word, activate / set_idle / observe, the per-ring counters),
//     ParkPolicy<FakeClock> (one per ring, built with rdma_gather.cu idle_park_policy()'s arguments: work(),
//     end_iteration(), the park step with its futex wait injected), classify() (inside the park step), park_bound()
//     and idle_gated() (rdma_gather.cu idle_ring_gated()).
//   - rdma_gather_plan.hpp: plan_ring() over the four Sparks' RoCE table (rdma_plan_test.cpp's), so the relay map is
//     that of :298-302 (origin 0 via 1 to 2, 1 via 0 to 3, 2 via 3 to 0, 3 via 2 to 1); relayed_origin(),
//     inbound_link().
//   - idle_core.h: parse() and refusal() of the switches (from a fake environment), poll_timeout() (rank 0's FdBuf),
//     follower_action(), ends_idle(), decode_bound_us() / bulk_bound_us() / decode_strict() (what engine.cu's
//     start_rdma / start_bulk put in each ring's configuration), kOpNop.
// Hand-mirrored (line numbers at glm/coolidle; a change there needs a change here):
//   - rdma_gather.cu Ring::proxy_loop<Gated> (:846-1023) and BulkRing::proxy_loop<Gated> (:1326-1427), per iteration:
//     the own posts (:884), the relays, gated on this rank's own staging (:906-937), the CQ drain with work() when
//     k > 0 (:941), the progress check every 1024th iteration (:990-1010; the bulk ring's core.owed() is the same
//     predicate), the gated block (:1012-1022: end_iteration(), park(), loops |= 1023 after a park).
//   - engine.cu Serving::exchange (:2563-2580: rank 0 activates before its H2D copy; a follower waits through
//     idle_wait() after a kOpNop, else cudaStreamSynchronize), idle_heartbeat (:2587-2607: was_idle, the kOpNop, its
//     sync, idle_enter(!was_idle)), idle_follow (:2667-2675), idle_wait (:2678-2697: event, nap or spin),
//     follow (:2906-2924: the ring-failure check, quit, idle_follow, run_cmd), FdBuf::underflow (:2948-2962: the
//     poll with poll_timeout(), activate() on input before the read, input_ after it), hb_ms (:3892).
// Modelled, not mirrored: the network (a write arrives 2-8 us after its post, in order per link and ring; its send
// completion 1-4 us later), each GPU stream (an in-order queue of copies, compute, stages = the doorbell store, and
// collects = a wait for every other origin's flag of that sequence, ended early by the ring's abort word), thread
// wake-ups (a FUTEX_WAKE reaches a parked proxy in 5-40 us; a timed-out wait or a nap returns after its bound plus
// up to 1 us of timer slack plus 2-30 us; a blocking-sync event wakes its waiter in 20-100 us), one proxy iteration
// (0.25-1.4 us, fixed per proxy and run). One device per link; the bulk ring uses the decode ring's single relay (not
// its split relay); rank 0's requests are one frame each (prefill chunks, decode steps, small commands).
//
// Lazy proxies. A proxy is advanced only when something it can observe changes -- its doorbell (a stage), its CQ (an
// arrival), its rank's gate word (activate() / set_idle() by the rank's main thread); each first catches the proxy up
// to that instant -- or when it has work or a timer of its own (a park's end, a progress-timeout watch). Catching up
// replays every iteration in between at its own virtual time (FakeClock returns it), with nothing changed: quiet
// iterations run the real end_iteration() and park step one by one, except that while the word is active (or the ring
// is not gated, or its parking is off) whole blocks of 1024 quiet iterations after a real gate sample are applied at
// once. Their only effects are the counters' phases (unchanged mod 256 and 1024) and the progress checks, which the
// skip evaluates exactly (a block that would arm, disarm or fire is not skipped).
//
// Deferred parks. When an iteration's park step would wait (the policy is parking, the word W is idle and the doorbell
// D0 equals what the ring consumed), the model calls the real park() only once the wait's outcome is known, with a
// doorbell view that returns D0 to the step's first read and the doorbell at the return to its second. The word needs
// no view: an idle word changes only through activate(), and the model resolves every pending park of that rank inside
// that activate() -- nested, the real activate() running inside the innermost injected wait -- so the step reads W
// before its wait and the new word after it, as on the hosts. A park that ends by its bound resolves when it is due;
// the doorbell it then reads is the one at its return, because any later stage would have caught the proxy up first.
// The prediction is checked both ways: a deferred park() must wait, and one called at once must not.
//
// Assertions, every run (section 11):
//   A1 every command reaches every rank: each follower runs rank 0's commands in order (a killed rank 0: a prefix of
//      them, and nothing after its ring failed);
//   A2 no strict violation: the strict rings (rank 0's decode ring and every bulk ring) count none;
//   A3 first-command delay: a follower starts a command at most B after the last rank staged its command gather, B
//      the spin path (pickup, wire, relay pickup and post, wire, pickup, collect, copy, sync); a command after a
//      kOpNop may add 2 x (nap + slack + timer wake) and one wake of the follower's wait (an event wake; a nap of the
//      main thread under FOLLOW_WAIT=nap; nothing under spin). A command one of whose stages was made while that
//      rank's proxy was woken by activate() but not yet running may add one FUTEX_WAKE: the model found that with a
//      LINGER_US shorter than a follower's wait (LINGER_US=0 with FOLLOW_WAIT=nap), the follower's decode proxy parks
//      again between delivering the first command and the follower's activate(), so the next decode stage waits for
//      the wake. The off engine gets no allowance;
//   A4 the progress timeout never fires on healthy runs; after rank 0 dies every follower's decode ring fires. One
//      check interval is 1023 iterations plus one park plus an iteration (the check runs every 1024th iteration and on
//      every park's wake iteration). A ring arms within one interval of the moment its oldest undelivered sequence was
//      both staged here and owed, and fires after the timeout and within the timeout plus one interval of arming; a
//      ring armed before the death fires within the timeout plus one interval of the death (section 11's "timeout +
//      one park", with the up-to-1024 iterations the check needs);
//   A5 no bulk stage while that rank's bulk proxy is parked.
// Extras: E1 staged_while_idle <= the kOpNops a follower received (gate C-counters); E2 at most one park per ring per
// active period (gate C-load); E3 a rank without the switch parks nothing; E4 the on and off runs of one schedule issue
// the same non-Nop commands.
// Runs: the production defaults at the 300 s timeout (one with a gap of 3000-3600 s), random configurations and
// timeouts (4, 8, 30, 300 s: the heartbeat inside each), every fourth also as the off engine, a mismatch between ranks
// (rank 0 or some followers without the switch, design section 5), and a killed rank 0 (inside an idle gap, right
// after a kOpNop, inside a request). Every run's configuration and schedule follow from its seed alone.
// Non-vacuity (totals over a full-size run): parks on every strict ring, follower naps, collisions in both bins and
// found both lingering and napping, commands after a kOpNop whose rank-2 path had both hops napping, bulk stages in the
// first command after an idle entry, a follower stage while idle (the non-strict verdict), a gap of at least 3000 s,
// and the timeout firing on every follower of every kill run. Fault self-tests: one mutation of the modelled code per
// assertion must trip that assertion (and no MODEL check).
//
// Build (build.sh's line, from the build root): g++ -O2 -std=c++20 -Ibackend/include -Irdma
//   backend/tests/idle_protocol_test.cpp -o bin/idle_protocol_test
// Run: bin/idle_protocol_test [--runs N] [--kills N] [--seed S [--trace T0 T1]] (about 20 s at the defaults, 100
// random and 24 kill runs; every failing run prints its seed and configuration; --trace prints the model's steps
// between T0 and T1 seconds of virtual time).
#include "mirage/backends/glm53_flash/idle_core.h"
#include "rdma_gather_plan.hpp"
#include "rdma_idle_gate.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <optional>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace tp = mirage::tp2_serving;
namespace gi = glm53_idle;
using Ns = std::int64_t;
constexpr Ns kUs = 1000, kMs = 1000 * kUs, kSec = 1000 * kMs;
constexpr int kWorld = 4, kDecode = 0, kBulk = 1;
// engine.cu's ops (:2433-2435); kOpNop is idle_core.h's (engine.cu static_asserts the two are equal)
constexpr std::int32_t kOpReset = 1, kOpPrefill = 2, kOpDraft0 = 3, kOpVerify = 4, kOpQuit = 6, kOpSnapshot = 7,
                       kOpNop = gi::kOpNop, kOpSetSampling = 10, kOpJointVerify = 14;

// The virtual clock the real ParkPolicy reads (only at its idle samples): the model sets it before each iteration.
struct FakeClock {
  using rep = std::int64_t;
  using period = std::nano;
  using duration = std::chrono::nanoseconds;
  using time_point = std::chrono::time_point<FakeClock, duration>;
  static constexpr bool is_steady = true;
  static inline Ns at = 0;
  static inline std::uint64_t reads = 0;
  static time_point now() noexcept {
    ++reads;
    return time_point(duration(at));
  }
};
using Policy = tp::ParkPolicy<FakeClock>;

class Rng {  // splitmix64: deterministic per seed on every platform
 public:
  explicit Rng(std::uint64_t seed) : s_(seed) {}
  std::uint64_t next() {
    std::uint64_t z = (s_ += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  Ns in(Ns lo, Ns hi) { return lo + static_cast<Ns>(next() % static_cast<std::uint64_t>(hi - lo + 1)); }
  double unit() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
  bool chance(double p) { return unit() < p; }

 private:
  std::uint64_t s_;
};

// The timing model (see the top of the file).
struct T {
  static constexpr Ns iter_lo = 250, iter_hi = 1400;
  static constexpr Ns wire_lo = 2 * kUs, wire_hi = 8 * kUs, ack_lo = 1 * kUs, ack_hi = 4 * kUs;
  static constexpr Ns futex_lo = 5 * kUs, futex_hi = 40 * kUs;  // FUTEX_WAKE -> the parked proxy runs
  static constexpr Ns timer_lo = 2 * kUs, timer_hi = 30 * kUs;  // a timed-out wait / nap -> the thread runs
  static constexpr Ns slack = 1000;                             // the gated threads' timer slack
  static constexpr Ns event_lo = 20 * kUs, event_hi = 100 * kUs;
  static constexpr Ns spin_lo = 500, spin_hi = 2 * kUs;  // cudaStreamSynchronize sees the drain
  static constexpr Ns copy_lo = 2 * kUs, copy_hi = 6 * kUs, collect_lo = 1 * kUs, collect_hi = 4 * kUs;
  static constexpr Ns parse_lo = 50 * kUs, parse_hi = 300 * kUs, issue_lo = 2 * kUs, issue_hi = 20 * kUs;
  static constexpr Ns attention_lo = 150 * kUs;  // a prefill's layer 0 before its first bulk stage
  static constexpr Ns fifo = 100;                // the in-order rule's 1 ns per queued write, bounded
};
static_assert(T::slack == tp::idle_timer_slack.count(), "the model's slack is rdma_idle_gate.hpp's");
static_assert(T::parse_lo + T::copy_lo >= T::futex_hi, "rank 0's activate() on input wakes its proxies before its stage");
static_assert(T::attention_lo >= T::futex_hi, "a follower's activate() wakes its bulk proxy before the first bulk stage");

// The spin path of A3 (the top of the file): from the last stage of a command gather to the follower's run_cmd.
constexpr Ns kSpinPath = 4 * T::iter_hi + 2 * (T::wire_hi + T::fifo) + T::collect_hi + T::copy_hi + T::spin_hi;

enum class Fault : std::uint8_t {
  none,
  drop_relay,            // A1: rank 1's relay of rank 0's parts to rank 2 sticks at the first non-Nop command
  r0_no_activate,        // A2: rank 0's exchange stages without activate() (heartbeats while idle)
  lost_wake,             // A3: activate()'s FUTEX_WAKE never reaches the parked proxies (they sleep to their bound)
  slow_heartbeat,        // A4 healthy: hb_ms = 1.25 x the progress timeout
  no_forced_check,       // A4 kill: no loops |= 1023 after a park (the wake iteration skips the progress check)
  follower_no_activate,  // A5: a follower runs a command without activate() first
};
const char* name(Fault f) {
  switch (f) {
    case Fault::none: return "none";
    case Fault::drop_relay: return "drop_relay";
    case Fault::r0_no_activate: return "r0_no_activate";
    case Fault::lost_wake: return "lost_wake";
    case Fault::slow_heartbeat: return "slow_heartbeat";
    case Fault::no_forced_check: return "no_forced_check";
    case Fault::follower_no_activate: return "follower_no_activate";
  }
  return "?";
}

struct Spec {
  std::string name;
  std::uint64_t seed = 1;
  std::map<std::string, std::string> env;  // the coolidle switches as every rank's environment
  int timeout_s = 300;                     // MIRAGE_V41_RDMA_GATHER_TIMEOUT_S
  int requests = 20;
  int long_gaps = 0;  // gaps of 200 .. 3600 s this run may draw (each costs about 1 s of CPU per hour)
  bool kill = false;  // rank 0 dies once, at a random point
  Fault fault = Fault::none;
  bool prefill_first = false;  // every request starts with a prefill (fault runs)
  bool idle_gaps = false;      // every gap is longer than the grace (fault runs)
  std::array<bool, kWorld> without{};  // ranks whose environment lacks the switches (a mismatch, design section 5)
};

struct Stats {
  std::uint64_t runs = 0, failed = 0, commands = 0, nops = 0, entries = 0, exits = 0, events = 0;
  std::uint64_t after_nop = 0, two_hop_napping = 0, collisions[2] = {0, 0}, collision_napping = 0,
                collision_spinning = 0;
  std::uint64_t parks[kWorld][2] = {}, bulk_stages = 0, bulk_after_idle = 0, staged_while_idle = 0;
  std::uint64_t kill_runs = 0, fired = 0, owed_before_death = 0, deferred = 0, nested = 0, immediate = 0;
  std::uint64_t max_active_parks = 0;
  Ns max_excess_after_nop = 0, max_delay_active = 0, longest_gap = 0, simulated = 0;
  double max_excess_share = 0;  // the largest (delay - spin path) / allowance after a kOpNop
  std::uint64_t waking_r0 = 0, waking_f = 0, waking_cmds = 0;  // decode stages made while the proxy was waking
  Ns max_delay_waking = 0;
  std::map<std::string, std::uint64_t> tripped;  // assertion -> runs it failed in
};

struct Cqe {
  bool recv = true;          // a write with immediate (a part), or a send completion
  std::int8_t from = 0;      // the sender (a link peer)
  std::int8_t origin = 0;    // recv: whose part
  std::uint64_t seq = 0;
  std::int32_t payload = -1;  // origin 0's part of a command gather: the command (-1: an in-command gather)
};

struct Step {  // compute dt, then a gather on `ring` (-1: none)
  Ns dt;
  int ring;
};
struct Cmd {
  std::int32_t op = kOpNop;
  std::vector<Step> steps;
  bool sync = false;  // rank 0 synchronizes after it (a decode step's token, a prefill chunk's n_pend)
};

// --trace T0 T1 (seconds, with --seed): print the model's steps in that window of virtual time.
Ns g_trace_from = -1, g_trace_to = -1;
bool g_describe = false;  // --seed: print the run's configuration and its own counts

class Model {
 public:
  Model(const Spec& spec, const tp::RdmaPlan& plan, Stats& stats)
      : spec_(spec), plan_(plan), stats_(stats), rt_(spec.seed * 0x9e3779b97f4a7c15ULL + 7), gen_(spec.seed ^ 0x5eedULL) {
    const auto env = [this](const char* k) -> const char* {
      const auto it = spec_.env.find(k);
      return it == spec_.env.end() ? nullptr : it->second.c_str();
    };
    cfg_ = gi::parse(env);
    const std::string why = gi::refusal(cfg_, true, env);
    if (!why.empty()) throw std::runtime_error(spec_.name + ": the engine refuses this configuration: " + why);
    on_ = gi::mode(cfg_, true) == gi::Mode::on;
    for (int r = 0; r < kWorld; ++r) on_rank_[static_cast<std::size_t>(r)] = on_ && !spec_.without[static_cast<std::size_t>(r)];
    timeout_ = spec_.timeout_s * kSec;
    // engine.cu:3892, the idle heartbeat
    hb_ms_ = static_cast<int>(std::min<long>(30000, std::max<long>(1000, std::max<long>(1, spec_.timeout_s) * 1000 / 4)));
    if (spec_.fault == Fault::slow_heartbeat) hb_ms_ = spec_.timeout_s * 1250;
    const std::chrono::seconds to(spec_.timeout_s);
    for (int r = 0; r < kWorld; ++r)
      for (int ring = 0; ring < 2; ++ring) {
        Proxy& p = proxy(r, ring);
        p.rank = r;
        p.ring = ring;
        p.iter = rt_.in(T::iter_lo, T::iter_hi);
        // engine.cu start_rdma / start_bulk: the fields a ring's configuration gets under IDLE_PARK=1 (else defaults)
        tp::RdmaIdleGate* gate = nullptr;
        std::chrono::microseconds bound{0}, linger{2000};
        bool strict = false;
        if (on_rank_[static_cast<std::size_t>(r)]) {
          const std::int64_t b = ring == kDecode ? gi::decode_bound_us(cfg_, r, spec_.timeout_s)
                                                 : gi::bulk_bound_us(cfg_, spec_.timeout_s);
          if (b > 0) {
            gate = &gates_[static_cast<std::size_t>(r)];
            bound = std::chrono::microseconds(b);
            linger = std::chrono::microseconds(cfg_.linger_us);
            strict = ring == kDecode ? gi::decode_strict(r) : true;
          }
        }
        p.gated = tp::idle_gated(gate, tp::park_bound(bound, to));  // rdma_gather.cu idle_ring_gated()
        p.strict = strict;
        p.park.emplace(gate, ring == kDecode ? tp::RdmaIdleRing::decode : tp::RdmaIdleRing::bulk, strict, linger,
                       bound, to);  // rdma_gather.cu idle_park_policy()
        p.limit = std::chrono::duration_cast<std::chrono::nanoseconds>(p.park->limit()).count();
        p.t_next = rt_.in(0, p.iter);
      }
    grace_eff_ = static_cast<Ns>(gi::effective_grace_ms(cfg_.grace_ms, hb_ms_)) * kMs;
  }

  // Runs the schedule; false when an assertion failed (each is counted in stats.tripped).
  bool run() {
    enter_poll();
    for (int f = 1; f < kWorld; ++f) exchange_f(f);
    push(gen_.in(0, 2 * static_cast<Ns>(hb_ms_) * kMs), Ev::input, 0, 0, 0, static_cast<std::uint64_t>(new_request()));
    std::uint64_t events = 0;
    while (!q_.empty() && !all_done()) {
      const Event ev = q_.top();
      q_.pop();
      if (ev.t < now_) model("time went backwards");
      now_ = ev.t;
      if (now_ > limit_) {
        check(false, "A4", "the run did not finish by t = " + secs(limit_) + " (a follower never exited)");
        break;
      }
      dispatch(ev);
      if (++events > 2'000'000'000ULL) {
        model("event budget exhausted");
        break;
      }
    }
    stats_.events += events;
    const std::uint64_t waking_before = stats_.waking_cmds;
    finish();
    if (g_describe) {
      std::string env;
      for (const auto& [k, v] : spec_.env) env += " " + k.substr(std::strlen("MIRAGE_GLM53_")) + "=" + v;
      std::printf("RUN [%s, seed %llu]: timeout %d s,%s%s; %llu commands, %s simulated, %llu command gathers staged "
                  "while a proxy was waking; %s\n",
                  spec_.name.c_str(), static_cast<unsigned long long>(spec_.seed), spec_.timeout_s,
                  env.empty() ? " no switch" : env.c_str(),
                  std::any_of(spec_.without.begin(), spec_.without.end(), [](bool b) { return b; }) ? " (mixed)" : "",
                  static_cast<unsigned long long>(issued_.size()), secs(now_).c_str(),
                  static_cast<unsigned long long>(stats_.waking_cmds - waking_before), failures_ == 0 ? "PASS" : "FAIL");
    }
    return failures_ == 0;
  }

  [[nodiscard]] const std::vector<std::int32_t>& non_nop_ops() const { return non_nop_; }

 private:
  // ------------------------------------------------------------------------------------------------ state
  struct Proxy {
    int rank = 0, ring = 0;
    bool gated = false, strict = false;
    Ns iter = 1000, limit = 0;
    std::optional<Policy> park;
    // rdma_gather.cu proxy_loop's locals (the bulk ring's posted is core.staged())
    std::uint64_t posted = 0, relay_posted = 0, waiting_seq = 0;
    std::array<std::uint64_t, kWorld> got{}, published{};
    Ns waiting_since = 0;
    std::uint32_t loops = 0;
    volatile std::uint64_t doorbell = 0;  // the stage kernel's store into host memory (design F2)
    volatile std::uint64_t view = 0;      // a deferred park step's doorbell (see the top of the file)
    std::deque<Cqe> cq;
    // the model's
    enum class Mode : std::uint8_t { spinning, parked, dead, failed } mode = Mode::spinning;
    Ns t_next = 0;                   // spinning: the next iteration
    Ns t_park = 0, t_ret = 0;        // parked: since, and when the wait returns
    Ns asleep_until = -1;            // Fault::lost_wake: the thread sleeps on although its park was resolved
    Ns woken_until = -1;             // woken by activate(): not running before this (the FUTEX_WAKE latency)
    Ns sched = -1, check_at = -1;    // the queued proxy / check events
    Ns fail_t = -1, t_oldest = 0;    // the failure; when `oldest` last moved
    std::uint64_t d0 = 0, watch_seq = 0, oldest = 1;
    std::uint32_t w = 0, quiet_real = 0;
    bool eager = false;                       // a watch fired: step every iteration until it fires or disarms
    bool relay_stuck = false;                 // Fault::drop_relay
    std::vector<std::int32_t> payload0{-2};   // origin 0's part per sequence (-2: not received)
    std::vector<Ns> staged_at{0};             // this rank's stage time per sequence
    std::vector<std::uint8_t> staged_waking{0};  // ... made while this proxy was woken but not yet running
    std::string why;
  };
  struct Op {
    enum class K : std::uint8_t { busy, stage, collect, mark } k = K::busy;
    int ring = -1;
    Ns dt = 0;
    std::int32_t payload = -1;
    std::uint64_t seq = 0;
  };
  struct Stream {
    std::deque<Op> ops;
    bool busy = false, blocked = false, dead = false;
    std::array<std::uint64_t, 2> enq{};  // stages enqueued per ring (the next stage's sequence - 1)
    std::uint32_t gen = 0;
  };
  struct Host0 {
    enum class St : std::uint8_t { polling, parse, issue, sync, hb_sync, done, dead } st = St::polling;
    bool input = false;  // FdBuf input_: this connection delivered input
    bool drain = false;  // waiting for the stream to drain
    bool hb_was_idle = false;
    std::deque<int> frames;
    std::uint32_t gen = 0;
    int req = -1;
    std::size_t next = 0;
  };
  struct HostF {
    enum class St : std::uint8_t { waiting, done } st = St::waiting;
    bool park_next = false, failed = false;
    gi::FollowWait wait = gi::FollowWait::spin;
    Ns t_query = 0, exit_t = -1;
    std::uint64_t seq = 0, nops = 0;
    std::uint32_t gen = 0;
  };
  enum class Ev : std::uint8_t { arrive, proxy, check, watch, stream, kick, host, input, kill };
  struct Event {
    Ns t;
    std::uint64_t order;
    Ev kind;
    std::int8_t rank, ring;
    std::uint32_t gen;
    std::uint64_t arg;
    Cqe cqe;
  };
  struct Later {
    bool operator()(const Event& a, const Event& b) const { return a.t != b.t ? a.t > b.t : a.order > b.order; }
  };

  const Spec& spec_;
  const tp::RdmaPlan& plan_;
  Stats& stats_;
  Rng rt_, gen_;  // timing draws; schedule draws (independent of timing, so the on and off runs get one schedule)
  gi::Config cfg_{};
  bool on_ = false;                       // the switches' configuration is on (IDLE_PARK=1)
  std::array<bool, kWorld> on_rank_{};    // ... and this rank's environment has it
  Ns timeout_ = 0, grace_eff_ = 0, now_ = 0, limit_ = 60LL * 3600 * kSec;
  int hb_ms_ = 30000;
  std::array<tp::RdmaIdleGate, kWorld> gates_{};
  std::array<Proxy, 2 * kWorld> px_{};
  std::array<Stream, kWorld> st_{};
  Host0 h0_{};
  std::array<HostF, kWorld> hf_{};
  std::priority_queue<Event, std::vector<Event>, Later> q_;
  std::uint64_t order_ = 0;
  std::array<Ns, 2 * kWorld * kWorld> link_last_{};  // per ring and link: the last arrival (in order per queue pair)
  // records
  std::vector<Cmd> cmds_;
  std::vector<std::vector<int>> requests_;
  std::vector<int> issued_;
  std::array<std::vector<int>, kWorld> received_{};
  std::vector<std::uint64_t> cmd_seq_;
  std::vector<std::array<Ns, kWorld>> run_at_;
  std::vector<std::uint8_t> after_nop_;
  std::vector<std::array<std::int8_t, kWorld>> napped_;  // origin 0's part of a command after a kOpNop: parked (1)
  std::vector<std::int32_t> non_nop_;
  std::vector<Ns> collision_off_;  // per request: its offset after the kOpNop (-1: not a collision)
  bool last_was_nop_ = false;
  int responses_ = 0, long_left_ = 0, long_at_ = -1, kill_after_ = -1, kill_mode_ = 0;
  bool hour_ = false;
  int trigger_skip_ = -1, trigger_req_ = -1, kill_trigger_skip_ = -1;
  Ns trigger_off_ = 0, kill_trigger_off_ = 0, kill_t_ = -1;
  bool killed_ = false;
  std::array<bool, kWorld> idle_period_{};
  std::array<std::array<std::uint64_t, 2>, kWorld> parks_at_exit_{};
  int failures_ = 0, printed_ = 0;

  Proxy& proxy(int r, int ring) { return px_[static_cast<std::size_t>(r * 2 + ring)]; }
  static bool tracing(Ns t) { return g_trace_from >= 0 && t >= g_trace_from && t <= g_trace_to; }
  template <class... A>
  void trace(Ns t, const Proxy& p, const char* fmt, A... a) {
    if (!tracing(t)) return;
    std::printf("%14.6f r%d %s: ", static_cast<double>(t) / kSec, p.rank, p.ring == kDecode ? "decode" : "bulk  ");
    std::printf(fmt, a...);
    std::printf("\n");
  }
  template <class... A>
  void htrace(int r, const char* fmt, A... a) {
    if (!tracing(now_)) return;
    std::printf("%14.6f r%d main  : ", static_cast<double>(now_) / kSec, r);
    std::printf(fmt, a...);
    std::printf("\n");
  }
  Ns& link_last(int ring, int from, int to) {
    return link_last_[static_cast<std::size_t>((ring * kWorld + from) * kWorld + to)];
  }
  static std::string secs(Ns t) {
    char b[48];
    std::snprintf(b, sizeof b, "%.6f s", static_cast<double>(t) / kSec);
    return b;
  }
  void check(bool ok, const char* id, const std::string& what) {
    if (ok) return;
    ++failures_;
    ++stats_.tripped[id];
    if (spec_.fault == Fault::none && printed_ < 8) {
      if (printed_++ == 0) {
        std::string env;
        for (const auto& [k, v] : spec_.env) env += " " + k.substr(std::strlen("MIRAGE_GLM53_")) + "=" + v;
        std::printf("FAILING RUN [%s, seed %llu]: timeout %d s,%s%s\n", spec_.name.c_str(),
                    static_cast<unsigned long long>(spec_.seed), spec_.timeout_s, env.empty() ? " no switch" : env.c_str(),
                    std::any_of(spec_.without.begin(), spec_.without.end(), [](bool b) { return b; }) ? " (mixed)" : "");
      }
      std::printf("FAIL %s [%s, seed %llu]: %s\n", id, spec_.name.c_str(), static_cast<unsigned long long>(spec_.seed),
                  what.c_str());
    }
  }
  void model(const std::string& what) {  // the model's own consistency (always printed)
    ++failures_;
    ++stats_.tripped["MODEL"];
    if (printed_ < 8) {
      ++printed_;
      std::printf("MODEL ERROR [%s, seed %llu, t = %s]: %s\n", spec_.name.c_str(),
                  static_cast<unsigned long long>(spec_.seed), secs(now_).c_str(), what.c_str());
    }
  }
  void push(Ns t, Ev kind, int rank, int ring, std::uint32_t gen, std::uint64_t arg = 0, Cqe cqe = {}) {
    if (t < now_) model("an event was scheduled in the past");
    q_.push(Event{t, order_++, kind, static_cast<std::int8_t>(rank), static_cast<std::int8_t>(ring), gen, arg, cqe});
  }
  bool all_done() const {
    if (h0_.st != Host0::St::done && h0_.st != Host0::St::dead) return false;
    for (int f = 1; f < kWorld; ++f)
      if (hf_[static_cast<std::size_t>(f)].st != HostF::St::done) return false;
    return true;
  }
  bool word_idle(int r) const { return tp::RdmaIdleGate::idle(gates_[static_cast<std::size_t>(r)].observe()); }

  void dispatch(const Event& ev) {
    switch (ev.kind) {
      case Ev::arrive: on_arrive(ev); break;
      case Ev::proxy: {
        Proxy& p = proxy(ev.rank, ev.ring);
        if (p.sched != ev.t) break;  // replaced by an earlier one
        p.sched = -1;
        advance(p, now_, true);
        follow_up(p);
        break;
      }
      case Ev::check: {
        Proxy& p = proxy(ev.rank, ev.ring);
        advance(p, now_, true);
        follow_up(p);
        break;
      }
      case Ev::watch: on_watch(ev); break;
      case Ev::stream: on_stream(ev); break;
      case Ev::kick:
        if (ev.gen == st_[static_cast<std::size_t>(ev.rank)].gen) {
          st_[static_cast<std::size_t>(ev.rank)].blocked = false;
          stream_kick(ev.rank);
        }
        break;
      case Ev::host:
        if (ev.rank == 0) on_host0(ev);
        else on_hostf(ev);
        break;
      case Ev::input: on_input(ev); break;
      case Ev::kill: on_kill(); break;
    }
  }

  // ------------------------------------------------------------------------------------------------ proxies
  bool pending(const Proxy& p) const {
    if (!p.cq.empty() || p.doorbell > p.posted) return true;
    const std::uint32_t ro = plan_.relayed_origin(static_cast<std::uint32_t>(p.rank));
    return ro < kWorld && !p.relay_stuck && p.relay_posted < p.got[ro] && p.relay_posted < p.doorbell;
  }
  void wake_at(Proxy& p, Ns t) {
    if (p.sched >= 0 && p.sched <= t) return;
    p.sched = t;
    push(t, Ev::proxy, p.rank, p.ring, 0);
  }
  // Keep a proxy that has work (or a fired watch) stepping; a quiet one waits for the next change.
  void follow_up(Proxy& p) {
    if (p.eager && p.waiting_seq != p.watch_seq) p.eager = false;
    if (p.mode == Proxy::Mode::spinning && (p.eager || pending(p))) wake_at(p, p.t_next);
    else if (p.mode == Proxy::Mode::parked && (p.eager || pending(p))) wake_at(p, p.t_ret);
  }
  static bool due(Ns t, Ns until, bool inclusive) { return inclusive ? t <= until : t < until; }

  // Runs everything of p before `until` (and at it when inclusive).
  void advance(Proxy& p, Ns until, bool inclusive) {
    for (;;) {
      if (p.mode == Proxy::Mode::parked) {
        if (!due(p.t_ret, until, inclusive)) return;
        resolve(p, tp::RdmaIdleWait::timed_out, p.t_ret, nullptr);
        continue;
      }
      if (p.mode != Proxy::Mode::spinning || !due(p.t_next, until, inclusive)) return;
      if (!pending(p) && !p.eager && skip_blocks(p, until)) continue;
      iterate(p);
    }
  }

  // Applies whole blocks of 1024 quiet iterations at once where that is exact (see the top of the file).
  bool skip_blocks(Proxy& p, Ns until) {
    const bool sampled = !p.gated || !p.park->parking() || (!word_idle(p.rank) && p.quiet_real > 256);
    if (!sampled) return false;
    const std::int64_t n = (until - p.t_next) / p.iter;  // iterations strictly inside (t_next, until), about
    std::int64_t blocks = n / 1024 - 1;
    if (blocks <= 0) return false;
    // the progress checks in the skipped blocks: only where they change nothing and fire nothing
    const std::uint64_t ring = p.doorbell;
    const std::uint64_t oldest = oldest_owed(p);
    const std::int64_t i0 = (1024 - static_cast<std::int64_t>((p.loops + 1U) & 1023U)) & 1023;
    if (ring >= oldest) {
      if (p.waiting_seq != oldest) return false;  // the next check arms: run it for real
      // the skipped checks run at first + j * 1024 iterations, j = 0 .. blocks - 1; none may pass last_ok
      const Ns last_ok = p.waiting_since + timeout_;  // a check at or before this does not fire (> timeout fires)
      const Ns first = p.t_next + i0 * p.iter;
      if (first > last_ok) return false;
      blocks = std::min<std::int64_t>(blocks, (last_ok - first) / (1024 * p.iter) + 1);
    } else if (p.waiting_seq != 0) {
      return false;  // the next check disarms: run it for real
    }
    p.t_next += blocks * 1024 * p.iter;
    p.loops += static_cast<std::uint32_t>(blocks * 1024);
    return true;
  }

  std::uint64_t oldest_owed(const Proxy& p) const {
    std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
    for (int o = 0; o < kWorld; ++o)
      if (o != p.rank && p.published[static_cast<std::size_t>(o)] + 1 < oldest)
        oldest = p.published[static_cast<std::size_t>(o)] + 1;
    return oldest;
  }

  void work(Proxy& p) {
    if (p.gated) p.park->work();  // if constexpr (Gated) park.work();
  }

  // One iteration of the proxy loop at p.t_next (rdma_gather.cu:884-1022).
  void iterate(Proxy& p) {
    const Ns t = p.t_next;
    FakeClock::at = t;
    const std::uint64_t ring = p.doorbell;
    bool worked = false;
    while (p.posted < ring) {  // the own posts, to both links
      const std::uint64_t q = p.posted + 1;
      const std::int32_t payload = p.rank == 0 && p.ring == kDecode ? own_payload(q) : -1;
      trace(t, p, "post seq %llu", static_cast<unsigned long long>(q));
      for (const auto& link : plan_.links[static_cast<std::size_t>(p.rank)])
        post(p, static_cast<int>(link.peer), p.rank, q, payload, t);
      p.posted = q;
      work(p);
      worked = true;
    }
    const std::uint32_t ro = plan_.relayed_origin(static_cast<std::uint32_t>(p.rank));
    if (ro < kWorld) {  // the relayed origin's parts, once delivered here and staged here
      const std::uint64_t in = p.got[ro];
      while (p.relay_posted < in && p.relay_posted < ring && !p.relay_stuck) {
        const std::uint64_t q = p.relay_posted + 1;
        const std::int32_t payload = ro == 0 ? p.payload0[q] : -1;
        if (spec_.fault == Fault::drop_relay && p.ring == kDecode && ro == 0 && payload >= 0 &&
            cmds_[static_cast<std::size_t>(payload)].op != kOpNop) {
          p.relay_stuck = true;  // the fault: this relay never goes out, nor any after it
          break;
        }
        trace(t, p, "relay origin %u seq %llu to rank %u", ro, static_cast<unsigned long long>(q), plan_.relay_target[ro]);
        post(p, static_cast<int>(plan_.relay_target[ro]), static_cast<int>(ro), q, payload, t);
        p.relay_posted = q;
        work(p);
        worked = true;
      }
    }
    if (!p.cq.empty()) {  // k > 0
      work(p);
      worked = true;
    }
    while (!p.cq.empty()) {
      const Cqe c = p.cq.front();
      p.cq.pop_front();
      receive(p, c, t);
      if (p.mode == Proxy::Mode::failed) return;
    }
    if ((++p.loops & 1023U) == 0) {
      progress(p, ring, t);
      if (p.mode == Proxy::Mode::failed) return;
    }
    if (p.gated && p.park->end_iteration()) park_step(p, t);
    if (worked) {
      p.quiet_real = 0;
      // the progress check that may arm on this work runs within 1024 iterations or one park: be there
      const Ns h = 1025 * p.iter + p.limit + T::slack + T::timer_hi + 1;
      if (p.check_at < t + h) {
        p.check_at = t + 2 * h;
        push(p.check_at, Ev::check, p.rank, p.ring, 0);
      }
    } else if (p.mode == Proxy::Mode::spinning) {
      ++p.quiet_real;
    }
    if (p.mode == Proxy::Mode::spinning) p.t_next = t + p.iter;
  }

  std::int32_t own_payload(std::uint64_t q) const {
    const auto& v = mine0_;
    return q < v.size() ? v[q] : -1;
  }
  std::vector<std::int32_t> mine0_{-1};  // rank 0's decode stages: the command per sequence (-1: in-command)

  void post(Proxy& p, int to, int origin, std::uint64_t q, std::int32_t payload, Ns t) {
    if (t != now_) model("a post outside an event (a lazy replay did work)");
    Ns& last = link_last(p.ring, p.rank, to);
    const Ns arrive = std::max(t + rt_.in(T::wire_lo, T::wire_hi), last + 1);
    last = arrive;
    push(arrive, Ev::arrive, to, p.ring, 0, 0, Cqe{true, static_cast<std::int8_t>(p.rank), static_cast<std::int8_t>(origin), q, payload});
    push(arrive + rt_.in(T::ack_lo, T::ack_hi), Ev::arrive, p.rank, p.ring, 0, 0,
         Cqe{false, static_cast<std::int8_t>(to), static_cast<std::int8_t>(origin), q, -1});
  }

  void receive(Proxy& p, const Cqe& c, Ns t) {
    if (!c.recv) return;  // a send completion: sent_ (slot reuse) is not modelled beyond the completion itself
    // rdma_gather.cu:953-958: the write must come over the link the plan routes this origin on
    const std::size_t link = plan_.inbound_link(static_cast<std::uint32_t>(p.rank), static_cast<std::uint32_t>(c.origin));
    const auto& links = plan_.links[static_cast<std::size_t>(p.rank)];
    if (link >= links.size() || static_cast<int>(links[link].peer) != c.from) {
      fail(p, t, "a write arrived from an unexpected origin or queue pair");
      return;
    }
    auto& got = p.got[static_cast<std::size_t>(c.origin)];
    if (c.seq != got + 1) model("an origin's parts arrived out of order");
    trace(t, p, "receive origin %d seq %llu from rank %d", c.origin, static_cast<unsigned long long>(c.seq), c.from);
    got = c.seq;
    if (c.origin == 0) {
      if (p.payload0.size() <= c.seq) p.payload0.resize(c.seq + 1, -2);
      p.payload0[c.seq] = c.payload;
    }
    p.published[static_cast<std::size_t>(c.origin)] = got;  // one device a link: the part is the sequence
    const std::uint64_t oldest = oldest_owed(p);
    if (oldest != p.oldest) {
      p.oldest = oldest;
      p.t_oldest = t;
    }
    notify_stream(p.rank);
  }

  void progress(Proxy& p, std::uint64_t ring, Ns t) {  // rdma_gather.cu:990-1010 (:1400-1414: core.owed())
    const std::uint64_t oldest = oldest_owed(p);
    if (ring >= oldest) {
      if (p.waiting_seq != oldest) {
        p.waiting_seq = oldest;
        p.waiting_since = t;
        push(t + timeout_ + 1, Ev::watch, p.rank, p.ring, 0, oldest);
      } else if (t - p.waiting_since > timeout_) {
        fail(p, t, "progress timeout: sequence " + std::to_string(oldest));
      }
    } else {
      p.waiting_seq = 0;
    }
  }

  void fail(Proxy& p, Ns t, const std::string& why) {
    p.mode = Proxy::Mode::failed;
    p.fail_t = t;
    p.why = why;
    notify_stream(p.rank);  // the abort word ends this ring's collect (rdma_gather.cu:204-206)
  }

  void park_step(Proxy& p, Ns t) {  // rdma_gather.cu:1015-1021 / :1419-1425, the futex wait injected
    const std::uint32_t w = gates_[static_cast<std::size_t>(p.rank)].observe();
    const std::uint64_t d0 = p.doorbell;
    const bool waits = p.park->parking() && tp::RdmaIdleGate::idle(w) && d0 == p.posted;
    if (!waits) {
      bool called = false;
      const tp::ParkStep step = p.park->park(&p.doorbell, p.posted, [&called](std::uint32_t, std::chrono::microseconds) noexcept {
        called = true;
        return tp::RdmaIdleWait::failed;
      });
      if (called || step.parked) model("park() waited where the model predicted no wait");
      ++stats_.immediate;
      return;
    }
    trace(t, p, "park on word %u, doorbell %llu, bound %lld us", w, static_cast<unsigned long long>(d0),
          static_cast<long long>(p.limit / kUs));
    p.mode = Proxy::Mode::parked;
    p.t_park = t;
    p.d0 = d0;
    p.w = w;
    p.t_ret = t + p.limit + rt_.in(0, T::slack) + rt_.in(T::timer_lo, T::timer_hi);
    p.quiet_real = 0;
    ++stats_.deferred;
  }

  // The deferred park() call (see the top of the file). `apply` runs inside the injected wait, after which the step
  // reads the doorbell and the word again; resume: the proxy's next iteration.
  void resolve(Proxy& p, tp::RdmaIdleWait outcome, Ns resume, const std::function<void()>* apply) {
    p.view = p.d0;
    bool waited = false;
    const tp::ParkStep step = p.park->park(&p.view, p.posted, [&](std::uint32_t seen, std::chrono::microseconds limit) noexcept {
      waited = true;
      if (seen != p.w || std::chrono::duration_cast<std::chrono::nanoseconds>(limit).count() != p.limit)
        model("a deferred park waited on another word or bound");
      if (apply != nullptr) (*apply)();
      p.view = p.doorbell;
      return outcome;
    });
    if (!waited || !step.parked) model("a deferred park() did not wait");
    trace(outcome == tp::RdmaIdleWait::woken ? now_ : p.t_ret, p, "park returns %s (parked at %.6f), verdict %d, next iteration at %.6f",
          outcome == tp::RdmaIdleWait::woken ? "woken" : "timed out", static_cast<double>(p.t_park) / kSec,
          static_cast<int>(step.verdict), static_cast<double>(resume) / kSec);
    if (spec_.fault != Fault::no_forced_check) p.loops |= 1023U;  // if (step.parked) loops |= 1023U;
    if (step.verdict == tp::ParkVerdict::staged_while_idle) ++stats_.staged_while_idle;
    ++stats_.parks[p.rank][p.ring];
    p.mode = Proxy::Mode::spinning;
    p.t_next = resume;
    p.quiet_real = 0;
  }

  // The rank's main thread: activate() / set_idle() on the real gate, after its proxies caught up.
  bool owner_activate(int r) {
    for (int ring = 0; ring < 2; ++ring) advance(proxy(r, ring), now_, false);
    std::vector<Proxy*> parked;
    for (int ring = 0; ring < 2; ++ring)
      if (proxy(r, ring).mode == Proxy::Mode::parked) parked.push_back(&proxy(r, ring));
    if (!word_idle(r) && !parked.empty()) model("a proxy is parked on an active word");
    bool result = false;
    const bool lost = spec_.fault == Fault::lost_wake;
    htrace(r, "activate() (word %u, %zu proxies parked)", gates_[static_cast<std::size_t>(r)].observe(), parked.size());
    std::function<void(std::size_t)> nest = [&](std::size_t i) {
      if (i == parked.size()) {
        result = gates_[static_cast<std::size_t>(r)].activate();
        return;
      }
      Proxy& p = *parked[i];
      const std::function<void()> inner = [&nest, i] { nest(i + 1); };
      const Ns ret = p.t_ret;
      resolve(p, lost ? tp::RdmaIdleWait::timed_out : tp::RdmaIdleWait::woken,
              lost ? ret : now_ + rt_.in(T::futex_lo, T::futex_hi), &inner);
      if (lost) p.asleep_until = ret;
      else p.woken_until = p.t_next;
    };
    nest(0);
    if (parked.size() > 1) ++stats_.nested;
    for (int ring = 0; ring < 2; ++ring) {
      proxy(r, ring).quiet_real = 0;
      follow_up(proxy(r, ring));
    }
    return result;
  }
  void owner_set_idle(int r) {
    for (int ring = 0; ring < 2; ++ring) advance(proxy(r, ring), now_, false);
    gates_[static_cast<std::size_t>(r)].set_idle();
    htrace(r, "set_idle() (word %u)", gates_[static_cast<std::size_t>(r)].observe());
    for (int ring = 0; ring < 2; ++ring) proxy(r, ring).quiet_real = 0;
  }
  // The idle period's edges (the entry / exit lines' moments) with E2's per-period park count.
  void idle_entry(int r) {
    ++stats_.entries;
    idle_period_[static_cast<std::size_t>(r)] = true;
    for (int ring = 0; ring < 2; ++ring) {
      const std::uint64_t parks =
          gates_[static_cast<std::size_t>(r)].counters(ring == kDecode ? tp::RdmaIdleRing::decode : tp::RdmaIdleRing::bulk).snapshot().parks;
      const std::uint64_t active = parks - parks_at_exit_[static_cast<std::size_t>(r)][static_cast<std::size_t>(ring)];
      stats_.max_active_parks = std::max(stats_.max_active_parks, active);
      check(active <= 1, "E2", "rank " + std::to_string(r) + " ring " + std::to_string(ring) + " parked " +
                                   std::to_string(active) + " times in one active period");
    }
  }
  void idle_exit(int r) {
    ++stats_.exits;
    idle_period_[static_cast<std::size_t>(r)] = false;
    for (int ring = 0; ring < 2; ++ring)
      parks_at_exit_[static_cast<std::size_t>(r)][static_cast<std::size_t>(ring)] =
          gates_[static_cast<std::size_t>(r)].counters(ring == kDecode ? tp::RdmaIdleRing::decode : tp::RdmaIdleRing::bulk).snapshot().parks;
  }

  void on_arrive(const Event& ev) {
    Proxy& p = proxy(ev.rank, ev.ring);
    if (p.mode == Proxy::Mode::dead || p.mode == Proxy::Mode::failed) return;
    advance(p, now_, false);
    if (p.mode == Proxy::Mode::dead || p.mode == Proxy::Mode::failed) return;
    const Cqe& c = ev.cqe;
    if (c.recv && c.origin == 0 && p.ring == kDecode && c.payload >= 0) {
      const auto k = static_cast<std::size_t>(c.payload);
      if (after_nop_[k]) napped_[k][static_cast<std::size_t>(p.rank)] = p.mode == Proxy::Mode::parked ? 1 : 0;
    }
    p.cq.push_back(c);
    follow_up(p);
  }
  void on_watch(const Event& ev) {
    Proxy& p = proxy(ev.rank, ev.ring);
    if (p.mode == Proxy::Mode::dead || p.mode == Proxy::Mode::failed) return;
    advance(p, now_, true);
    if (p.mode == Proxy::Mode::dead || p.mode == Proxy::Mode::failed) return;
    if (p.waiting_seq != 0 && p.waiting_seq == ev.arg) {
      p.eager = true;
      p.watch_seq = ev.arg;
    }
    follow_up(p);
  }

  // ------------------------------------------------------------------------------------------------ streams
  void notify_stream(int r) {
    if (st_[static_cast<std::size_t>(r)].blocked) push(now_, Ev::kick, r, 0, st_[static_cast<std::size_t>(r)].gen);
  }
  bool collect_ready(int r, int ring, std::uint64_t seq) {
    Proxy& p = proxy(r, ring);
    if (p.mode == Proxy::Mode::failed) return true;  // aborted: the collect copies a stale slot
    for (int o = 0; o < kWorld; ++o)
      if (o != r && p.published[static_cast<std::size_t>(o)] < seq) return false;
    return true;
  }
  void stream_kick(int r) {
    Stream& s = st_[static_cast<std::size_t>(r)];
    while (!s.dead && !s.busy && !s.blocked && !s.ops.empty()) {
      Op& op = s.ops.front();
      switch (op.k) {
        case Op::K::busy:
          s.busy = true;
          push(now_ + op.dt, Ev::stream, r, 0, s.gen);
          return;
        case Op::K::stage: {
          const Op o = op;
          s.ops.pop_front();
          stage(r, o.ring, o.payload, o.seq);
          break;
        }
        case Op::K::collect:
          if (!collect_ready(r, op.ring, op.seq)) {
            s.blocked = true;
            return;
          }
          op.k = Op::K::busy;  // the collect kernel's copy-out
          op.dt = rt_.in(T::collect_lo, T::collect_hi);
          break;
        case Op::K::mark:
          s.ops.pop_front();
          on_mark(r);
          break;
      }
    }
    if (!s.dead && !s.busy && !s.blocked && s.ops.empty()) on_drained(r);
  }
  void on_stream(const Event& ev) {
    Stream& s = st_[static_cast<std::size_t>(ev.rank)];
    if (ev.gen != s.gen || s.dead) return;
    s.busy = false;
    s.ops.pop_front();
    stream_kick(ev.rank);
  }
  void stage(int r, int ring, std::int32_t payload, std::uint64_t seq) {
    Proxy& p = proxy(r, ring);
    advance(p, now_, false);
    if (ring == kBulk) {
      ++stats_.bulk_stages;
      check(p.mode != Proxy::Mode::parked && now_ >= p.asleep_until, "A5",
            "rank " + std::to_string(r) + " staged bulk sequence " + std::to_string(seq) +
                " while its bulk proxy was parked (since " + secs(p.t_park) + ")");
    }
    p.doorbell = p.doorbell + 1;
    if (p.doorbell != seq) model("a stage's sequence differs from the doorbell");
    trace(now_, p, "STAGE seq %llu%s (proxy %s)", static_cast<unsigned long long>(seq),
          payload >= 0 ? (" = command " + std::to_string(payload)).c_str() : "",
          p.mode == Proxy::Mode::parked ? "parked" : "spinning");
    p.staged_at.push_back(now_);
    const bool waking = p.mode == Proxy::Mode::spinning && now_ < p.woken_until;
    p.staged_waking.push_back(waking ? 1 : 0);
    if (waking && ring == kDecode) ++(r == 0 ? stats_.waking_r0 : stats_.waking_f);
    if (r == 0 && ring == kDecode) {
      if (mine0_.size() != seq) model("rank 0's payload list is out of step");
      mine0_.push_back(payload);
    }
    if (p.mode == Proxy::Mode::spinning || p.mode == Proxy::Mode::parked) follow_up(p);
  }
  Op busy_op(Ns dt) { return Op{Op::K::busy, -1, dt, -1, 0}; }
  void run_cmd(int r, int k) {  // the command's GPU work on rank r: compute, gathers, in order
    Stream& s = st_[static_cast<std::size_t>(r)];
    bool bulk = false;
    for (const Step& step : cmds_[static_cast<std::size_t>(k)].steps) {
      s.ops.push_back(busy_op(step.dt * rt_.in(80, 120) / 100));
      if (step.ring >= 0) {
        const std::uint64_t seq = ++s.enq[static_cast<std::size_t>(step.ring)];
        s.ops.push_back(Op{Op::K::stage, step.ring, 0, -1, seq});
        s.ops.push_back(Op{Op::K::collect, step.ring, 0, -1, seq});
        bulk = bulk || step.ring == kBulk;
      }
    }
    if (bulk && after_nop_[static_cast<std::size_t>(k)]) ++stats_.bulk_after_idle;
  }
  void on_drained(int r) {
    if (r != 0 || !h0_.drain) return;
    if (h0_.st != Host0::St::sync && h0_.st != Host0::St::hb_sync) return;
    h0_.drain = false;
    push(now_ + rt_.in(T::spin_lo, T::spin_hi), Ev::host, 0, 0, ++h0_.gen);
  }

  // ------------------------------------------------------------------------------------------------ rank 0
  int new_cmd(Cmd c) {
    cmds_.push_back(std::move(c));
    cmd_seq_.push_back(0);
    run_at_.push_back({-1, -1, -1, -1});
    after_nop_.push_back(0);
    napped_.push_back({-1, -1, -1, -1});
    return static_cast<int>(cmds_.size()) - 1;
  }
  int new_request() {  // a frame's commands, from the schedule's draws only
    std::vector<int> rq;
    const auto span = [this](Ns lo, Ns hi) { return gen_.in(lo, hi); };
    if (gen_.chance(0.25)) rq.push_back(new_cmd(Cmd{kOpSetSampling, {{span(5 * kUs, 30 * kUs), -1}}, false}));
    if (gen_.chance(0.1)) rq.push_back(new_cmd(Cmd{kOpReset, {{span(5 * kUs, 20 * kUs), -1}}, false}));
    const int chunks = spec_.prefill_first || gen_.chance(0.75) ? 1 + static_cast<int>(gen_.in(0, 2)) : 0;
    for (int c = 0; c < chunks; ++c) {
      Cmd p{kOpPrefill, {}, true};
      p.steps.push_back({span(T::attention_lo, 1500 * kUs), kBulk});
      const int groups = static_cast<int>(gen_.in(0, 3));
      for (int g = 0; g < groups; ++g) p.steps.push_back({span(50 * kUs, 400 * kUs), kBulk});
      if (gen_.chance(0.5)) p.steps.push_back({span(20 * kUs, 200 * kUs), kDecode});
      p.steps.push_back({span(10 * kUs, 100 * kUs), -1});
      rq.push_back(new_cmd(std::move(p)));
    }
    const int steps = 1 + static_cast<int>(gen_.in(0, 5));
    for (int d = 0; d < steps; ++d) {
      const std::int32_t op = gen_.chance(0.15) ? kOpJointVerify : (d % 2 == 0 ? kOpDraft0 : kOpVerify);
      Cmd c{op, {}, true};
      const int gathers = 1 + static_cast<int>(gen_.in(0, 2));
      for (int g = 0; g < gathers; ++g) c.steps.push_back({span(30 * kUs, 300 * kUs), kDecode});
      c.steps.push_back({span(10 * kUs, 50 * kUs), -1});
      rq.push_back(new_cmd(std::move(c)));
    }
    if (gen_.chance(0.2)) {  // a snapshot after the reply's last token (no sync), then the response needs one more sync
      rq.push_back(new_cmd(Cmd{kOpSnapshot, {{span(20 * kUs, 100 * kUs), -1}}, false}));
      rq.push_back(new_cmd(Cmd{kOpDraft0, {{span(30 * kUs, 300 * kUs), kDecode}, {span(10 * kUs, 50 * kUs), -1}}, true}));
    }
    requests_.push_back(std::move(rq));
    collision_off_.push_back(-1);
    return static_cast<int>(requests_.size()) - 1;
  }
  int quit_request() {
    requests_.push_back({new_cmd(Cmd{kOpQuit, {}, false})});
    collision_off_.push_back(-1);
    return static_cast<int>(requests_.size()) - 1;
  }

  // FdBuf::underflow (engine.cu:2948-2962): poll with idle_core.h's timeout; input activates first, then the read.
  void enter_poll() {
    h0_.st = Host0::St::polling;
    if (!h0_.frames.empty()) {
      poll_input();
      return;
    }
    const int ms = on_rank_[0] ? gi::poll_timeout(hb_ms_, cfg_.grace_ms, !word_idle(0), h0_.input) : hb_ms_;
    push(now_ + static_cast<Ns>(ms) * kMs, Ev::host, 0, 0, ++h0_.gen);
  }
  void on_input(const Event& ev) {
    if (h0_.st == Host0::St::dead || h0_.st == Host0::St::done) return;
    h0_.frames.push_back(static_cast<int>(ev.arg));
    if (h0_.st == Host0::St::polling) {
      ++h0_.gen;
      poll_input();
    }
  }
  void poll_input() {
    htrace(0, "input (frame %d)", h0_.frames.front());
    if (on_rank_[0] && owner_activate(0)) idle_exit(0);  // the early wake (an exit line by=input)
    h0_.req = h0_.frames.front();
    h0_.frames.pop_front();
    if (on_rank_[0]) h0_.input = true;
    h0_.next = 0;
    h0_.st = Host0::St::parse;
    push(now_ + rt_.in(T::parse_lo, T::parse_hi), Ev::host, 0, 0, ++h0_.gen);
  }
  void on_host0(const Event& ev) {
    if (ev.gen != h0_.gen) return;
    switch (h0_.st) {
      case Host0::St::polling: heartbeat(); break;  // poll() returned 0
      case Host0::St::parse:
      case Host0::St::issue:
      case Host0::St::sync: issue_next(); break;
      case Host0::St::hb_sync: heartbeat_done(); break;
      default: break;
    }
  }
  void issue_next() {
    const auto& rq = requests_[static_cast<std::size_t>(h0_.req)];
    if (h0_.next == rq.size()) {
      on_response();
      enter_poll();
      return;
    }
    const int k = rq[h0_.next++];
    issue(k);
    if (cmds_[static_cast<std::size_t>(k)].op == kOpQuit) {
      h0_.st = Host0::St::done;
      return;
    }
    if (cmds_[static_cast<std::size_t>(k)].sync) {
      h0_.st = Host0::St::sync;
      h0_.drain = true;
      return;
    }
    h0_.st = Host0::St::issue;
    push(now_ + rt_.in(T::issue_lo, T::issue_hi), Ev::host, 0, 0, ++h0_.gen);
  }
  // Serving::exchange on rank 0 (engine.cu:2563-2566) and run_cmd's enqueue.
  void issue(int k) {
    const std::int32_t op = cmds_[static_cast<std::size_t>(k)].op;
    htrace(0, "issues command %d (op %d)", k, op);
    if (on_rank_[0] && spec_.fault != Fault::r0_no_activate && owner_activate(0) && gi::ends_idle(op)) idle_exit(0);
    Stream& s = st_[0];
    s.ops.push_back(busy_op(rt_.in(T::copy_lo, T::copy_hi)));  // the H2D copy
    const std::uint64_t seq = ++s.enq[kDecode];
    s.ops.push_back(Op{Op::K::stage, kDecode, 0, k, seq});
    s.ops.push_back(Op{Op::K::collect, kDecode, 0, -1, seq});
    cmd_seq_[static_cast<std::size_t>(k)] = seq;
    after_nop_[static_cast<std::size_t>(k)] = last_was_nop_ ? 1 : 0;
    last_was_nop_ = op == kOpNop;
    issued_.push_back(k);
    ++stats_.commands;
    if (op == kOpNop) {
      ++stats_.nops;
      nop_issued();
    } else {
      non_nop_.push_back(op);
    }
    run_cmd(0, k);
    stream_kick(0);
  }
  // Serving::idle_heartbeat (engine.cu:2587-2607).
  void heartbeat() {
    h0_.hb_was_idle = on_rank_[0] && word_idle(0);
    issue(new_cmd(Cmd{kOpNop, {}, true}));
    h0_.st = Host0::St::hb_sync;
    h0_.drain = true;
  }
  void heartbeat_done() {
    if (on_rank_[0]) {
      owner_set_idle(0);  // idle_enter(!was_idle): the Nop's sync drained the TP group
      if (!h0_.hb_was_idle) idle_entry(0);
    }
    enter_poll();
  }

  // The front's next frame after a response (the schedule's draws only), and the kill.
  void on_response() {
    ++responses_;
    if (spec_.kill && responses_ == kill_after_) arm_kill();
    if (responses_ >= spec_.requests) {
      if (!spec_.kill) push(now_ + gen_.in(0, 3 * grace_eff_ + kSec), Ev::input, 0, 0, 0, static_cast<std::uint64_t>(quit_request()));
      return;
    }
    const int id = new_request();
    const double u = gen_.unit();
    const bool plain = spec_.kill && kill_mode_ == 2 && responses_ == kill_after_;  // the kill lands in this request
    Ns gap;
    if (long_left_ > 0 && responses_ == long_at_) {  // this run's long gap (each costs about 1 s of CPU an hour)
      --long_left_;
      gap = hour_ ? gen_.in(3000 * kSec, 3600 * kSec) : gen_.in(200 * kSec, 700 * kSec);
    } else if (spec_.idle_gaps || plain) gap = grace_eff_ + gen_.in(kMs, 3 * kSec);
    else if (u < 0.12) gap = gen_.in(0, 50 * kUs);                      // back to back (no kOpNop)
    else if (u < 0.27) gap = gen_.in(grace_eff_ / 20, grace_eff_ * 19 / 20);  // inside the grace
    else if (u < 0.45) {                                                // a collision with the idle-entry kOpNop
      trigger_skip_ = 0;
      trigger_req_ = id;
      trigger_off_ = gen_.in(0, 5 * kMs);
      return;
    } else if (u < 0.52) {  // a collision with the heartbeat after it
      trigger_skip_ = 1;
      trigger_req_ = id;
      trigger_off_ = gen_.in(0, 5 * kMs);
      return;
    } else if (u < 0.82) gap = grace_eff_ + gen_.in(kMs, 4 * kSec);
    else gap = gen_.in(4 * kSec, 70 * kSec);
    stats_.longest_gap = std::max(stats_.longest_gap, gap);
    if (plain) push(now_ + gap + gen_.in(0, 20 * kMs), Ev::kill, 0, 0, 0);
    push(now_ + gap, Ev::input, 0, 0, 0, static_cast<std::uint64_t>(id));
  }
  void nop_issued() {
    if (trigger_skip_ == 0) {
      push(now_ + trigger_off_, Ev::input, 0, 0, 0, static_cast<std::uint64_t>(trigger_req_));
      collision_off_[static_cast<std::size_t>(trigger_req_)] = trigger_off_;
      ++stats_.collisions[trigger_off_ < 2 * kMs ? 0 : 1];
      trigger_skip_ = -1;
    } else if (trigger_skip_ > 0) {
      --trigger_skip_;
    }
    if (kill_trigger_skip_ == 0) {
      push(now_ + kill_trigger_off_, Ev::kill, 0, 0, 0);
      kill_trigger_skip_ = -1;
    } else if (kill_trigger_skip_ > 0) {
      --kill_trigger_skip_;
    }
  }
  void arm_kill() {
    if (kill_mode_ == 0) push(now_ + grace_eff_ + gen_.in(0, 3 * static_cast<Ns>(hb_ms_) * kMs), Ev::kill, 0, 0, 0);
    else if (kill_mode_ == 1) {
      kill_trigger_skip_ = static_cast<int>(gen_.in(0, 1));
      kill_trigger_off_ = gen_.in(0, 5 * kMs);
    }
    // mode 2: on_response schedules it inside the next request
  }
  void on_kill() {
    if (killed_ || h0_.st == Host0::St::done) return;
    killed_ = true;
    kill_t_ = now_;
    for (int ring = 0; ring < 2; ++ring) {
      Proxy& p = proxy(0, ring);
      advance(p, now_, false);
      p.mode = Proxy::Mode::dead;
    }
    st_[0].dead = true;
    ++st_[0].gen;
    h0_.st = Host0::St::dead;
    ++h0_.gen;
    limit_ = now_ + 2 * timeout_ + 600 * kSec;
  }

 public:
  void set_kill_plan(int after, int mode) {
    kill_after_ = after;
    kill_mode_ = mode;
  }
  void set_long_gaps(int n, bool hour) {
    long_left_ = n;
    hour_ = hour;
    long_at_ = n > 0 ? static_cast<int>(gen_.in(2, std::max(2, spec_.requests - 2))) : -1;
  }

 private:
  // ------------------------------------------------------------------------------------------------ followers
  // Serving::exchange on a follower (engine.cu:2567-2571): stage, the D2H copy, then the wait.
  void exchange_f(int f) {
    Stream& s = st_[static_cast<std::size_t>(f)];
    HostF& h = hf_[static_cast<std::size_t>(f)];
    const std::uint64_t seq = ++s.enq[kDecode];
    s.ops.push_back(Op{Op::K::stage, kDecode, 0, -1, seq});
    s.ops.push_back(Op{Op::K::collect, kDecode, 0, -1, seq});
    s.ops.push_back(busy_op(rt_.in(T::copy_lo, T::copy_hi)));
    s.ops.push_back(Op{Op::K::mark, -1, 0, -1, 0});
    h.seq = seq;
    h.st = HostF::St::waiting;
    h.wait = on_rank_[static_cast<std::size_t>(f)] && h.park_next ? cfg_.follow_wait : gi::FollowWait::spin;  // idle_wait()
    h.t_query = now_;
    stream_kick(f);
  }
  // Serving::idle_wait (engine.cu:2678-2697): when the waiting thread runs after the D2H copy is done.
  void on_mark(int f) {
    HostF& h = hf_[static_cast<std::size_t>(f)];
    Ns resume = now_;
    switch (h.wait) {
      case gi::FollowWait::spin: resume += rt_.in(T::spin_lo, T::spin_hi); break;
      case gi::FollowWait::event: resume += rt_.in(T::event_lo, T::event_hi); break;
      case gi::FollowWait::nap: {
        const Ns nap = static_cast<Ns>(cfg_.nap_us) * kUs;
        while (h.t_query < now_) h.t_query += nap + rt_.in(0, T::slack) + rt_.in(T::timer_lo, T::timer_hi);
        resume = h.t_query;
        break;
      }
    }
    push(resume, Ev::host, f, 0, ++h.gen);
  }
  // Serving::follow (engine.cu:2906-2924).
  void on_hostf(const Event& ev) {
    const int f = ev.rank;
    HostF& h = hf_[static_cast<std::size_t>(f)];
    if (ev.gen != h.gen || h.st == HostF::St::done) return;
    Proxy& d = proxy(f, kDecode);
    if (d.mode == Proxy::Mode::failed) {  // "tp ring failed, discarding stale command word"
      h.st = HostF::St::done;
      h.failed = true;
      h.exit_t = now_;
      return;
    }
    if (h.seq >= d.payload0.size() || d.payload0[h.seq] < 0) {
      model("rank " + std::to_string(f) + " read no command at sequence " + std::to_string(h.seq));
      h.st = HostF::St::done;
      return;
    }
    const int k = d.payload0[h.seq];
    if (cmd_seq_[static_cast<std::size_t>(k)] != h.seq) model("the command gathers are out of lockstep");
    received_[static_cast<std::size_t>(f)].push_back(k);
    htrace(f, "runs command %d (op %d) from sequence %llu", k, cmds_[static_cast<std::size_t>(k)].op,
           static_cast<unsigned long long>(h.seq));
    run_at_[static_cast<std::size_t>(k)][static_cast<std::size_t>(f)] = now_;
    const std::int32_t op = cmds_[static_cast<std::size_t>(k)].op;
    if (op == kOpQuit) {
      h.st = HostF::St::done;
      h.exit_t = now_;
      return;
    }
    if (op == kOpNop) ++h.nops;
    if (on_rank_[static_cast<std::size_t>(f)]) idle_follow(f, op);
    run_cmd(f, k);
    exchange_f(f);
  }
  // Serving::idle_follow (engine.cu:2667-2675).
  void idle_follow(int f, std::int32_t op) {
    HostF& h = hf_[static_cast<std::size_t>(f)];
    if (gi::follower_action(op) == gi::FollowerAction::idle) {
      const bool report = !word_idle(f);
      owner_set_idle(f);
      if (report) idle_entry(f);
      h.park_next = true;
    } else {
      if (spec_.fault != Fault::follower_no_activate && owner_activate(f)) idle_exit(f);
      h.park_next = false;
    }
  }

  // ------------------------------------------------------------------------------------------------ the verdicts
  void finish() {
    for (int r = 0; r < kWorld; ++r)
      for (int ring = 0; ring < 2; ++ring) advance(proxy(r, ring), now_, true);
    stats_.simulated += now_;
    // A1
    for (int f = 1; f < kWorld; ++f) {
      const auto& got = received_[static_cast<std::size_t>(f)];
      if (!killed_) {
        check(got == issued_, "A1", "rank " + std::to_string(f) + " ran " + std::to_string(got.size()) + " of " +
                                       std::to_string(issued_.size()) + " commands, or another order");
      } else {
        const bool prefix = got.size() <= issued_.size() && std::equal(got.begin(), got.end(), issued_.begin());
        check(prefix, "A1", "rank " + std::to_string(f) + " ran commands rank 0 did not issue in that order");
      }
    }
    // A2 (the follower decode rings are not strict: classify() cannot count a violation there)
    for (int r = 0; r < kWorld; ++r)
      for (int ring = 0; ring < 2; ++ring) {
        const auto c = gates_[static_cast<std::size_t>(r)]
                           .counters(ring == kDecode ? tp::RdmaIdleRing::decode : tp::RdmaIdleRing::bulk)
                           .snapshot();
        check(c.violations == 0, "A2", "rank " + std::to_string(r) + (ring == kDecode ? " decode" : " bulk") +
                                           " ring counted " + std::to_string(c.violations) + " violations");
        // E1 (gate C-counters): a follower's staged_while_idle <= its kOpNops
        if (r != 0 && ring == kDecode)
          check(c.staged_while_idle <= hf_[static_cast<std::size_t>(r)].nops, "E1",
                "rank " + std::to_string(r) + " staged_while_idle " + std::to_string(c.staged_while_idle) + " > " +
                    std::to_string(hf_[static_cast<std::size_t>(r)].nops) + " kOpNops");
        // E3: a rank without the switch parks nothing
        if (!on_rank_[static_cast<std::size_t>(r)])
          check(c.parks == 0 && c.wakes == 0, "E3", "rank " + std::to_string(r) + " parked without the switch");
      }
    // A3
    Ns nap = 0;
    bool any_on = false;
    for (int f = 1; f < kWorld; ++f) {
      nap = std::max(nap, proxy(f, kDecode).limit);
      any_on = any_on || on_rank_[static_cast<std::size_t>(f)];
    }
    Ns wait_extra = 0;
    if (cfg_.follow_wait == gi::FollowWait::event) wait_extra = T::event_hi;
    if (cfg_.follow_wait == gi::FollowWait::nap) wait_extra = static_cast<Ns>(cfg_.nap_us) * kUs + T::slack + T::timer_hi;
    // two napping hops at most, plus this follower's own wait after a kOpNop
    const auto allowance = [&](int f) {
      return (any_on ? 2 * (nap + T::slack + T::timer_hi) : 0) + (on_rank_[static_cast<std::size_t>(f)] ? wait_extra : 0);
    };
    for (std::size_t k = 0; k < cmds_.size(); ++k) {
      if (cmds_[k].op == kOpNop || cmd_seq_[k] == 0) continue;
      Ns ready = -1;
      bool all = true, waking = false;
      for (int r = 0; r < kWorld; ++r) {
        const auto& at = proxy(r, kDecode).staged_at;
        if (cmd_seq_[k] < at.size()) {
          ready = std::max(ready, at[cmd_seq_[k]]);
          waking = waking || proxy(r, kDecode).staged_waking[cmd_seq_[k]] != 0;
        } else {
          all = false;
        }
      }
      if (waking) ++stats_.waking_cmds;
      for (int f = 1; f < kWorld; ++f) {
        const Ns run = run_at_[k][static_cast<std::size_t>(f)];
        if (run < 0) continue;
        if (!all) {
          model("a follower ran a command not every rank staged");
          continue;
        }
        const Ns delay = run - ready;
        const bool after = after_nop_[k] != 0;
        // a stage made while its rank's proxy was still waking from activate() waits at most one FUTEX_WAKE more
        const Ns bound = kSpinPath + (after ? allowance(f) : 0) + (waking ? T::futex_hi : 0);
        if (waking) stats_.max_delay_waking = std::max(stats_.max_delay_waking, delay);
        if (after) {
          ++stats_.after_nop;
          stats_.max_excess_after_nop = std::max(stats_.max_excess_after_nop, delay - kSpinPath);
          if (allowance(f) > 0)
            stats_.max_excess_share = std::max(stats_.max_excess_share, static_cast<double>(delay - kSpinPath) /
                                                                            static_cast<double>(allowance(f)));
        } else if (!waking) {
          stats_.max_delay_active = std::max(stats_.max_delay_active, delay);
        }
        check(delay <= bound, "A3", "rank " + std::to_string(f) + " started command " + std::to_string(k) + " (op " +
                                        std::to_string(cmds_[k].op) + (after ? ", after a kOpNop" : "") + ") " +
                                        std::to_string(delay / 1000) + " us after its last stage (bound " +
                                        std::to_string(bound / 1000) + " us)");
      }
      if (after_nop_[k] && napped_[k][1] == 1 && napped_[k][2] == 1) ++stats_.two_hop_napping;
    }
    for (std::size_t id = 0; id < requests_.size(); ++id) {
      if (collision_off_[id] < 0 || requests_[id].empty()) continue;
      const auto k = static_cast<std::size_t>(requests_[id][0]);
      if (napped_[k][1] == 1 || napped_[k][3] == 1) ++stats_.collision_napping;
      else if (napped_[k][1] == 0 || napped_[k][3] == 0) ++stats_.collision_spinning;
    }
    // A4
    if (!killed_) {
      for (int r = 0; r < kWorld; ++r)
        for (int ring = 0; ring < 2; ++ring) {
          const Proxy& p = proxy(r, ring);
          check(p.mode != Proxy::Mode::failed, "A4", "rank " + std::to_string(r) + " ring " + std::to_string(ring) +
                                                         " failed on a healthy run at " + secs(p.fail_t) + ": " + p.why);
        }
      for (int f = 1; f < kWorld; ++f)
        check(hf_[static_cast<std::size_t>(f)].st == HostF::St::done && !hf_[static_cast<std::size_t>(f)].failed, "A1",
              "rank " + std::to_string(f) + " did not reach the quit");
    } else {
      ++stats_.kill_runs;
      for (int f = 1; f < kWorld; ++f) {
        for (int ring = 0; ring < 2; ++ring) {
          const Proxy& p = proxy(f, ring);
          if (ring == kBulk && p.mode != Proxy::Mode::failed) continue;  // a bulk ring fires only when it was owed
          if (ring == kDecode && p.mode != Proxy::Mode::failed) {
            check(false, "A4", "rank " + std::to_string(f) + "'s decode ring never fired after rank 0 died");
            continue;
          }
          ++stats_.fired;
          // One check interval: the progress check runs every 1024th iteration and on every park's wake iteration
          // (loops |= 1023), so two checks are at most 1023 iterations plus one park plus an iteration apart.
          const std::uint64_t s = p.waiting_seq;
          const Ns staged = s < p.staged_at.size() ? p.staged_at[s] : -1;
          const Ns base = std::max(staged, p.t_oldest);  // staged here and owed: the earliest the check can arm
          const Ns interval = 1024 * p.iter + p.limit + T::slack + T::timer_hi;
          const std::string at = "rank " + std::to_string(f) + " ring " + std::to_string(ring) + " fired at " +
                                 secs(p.fail_t) + ", armed at " + secs(p.waiting_since) + ", owed since " + secs(base) +
                                 " (timeout " + std::to_string(spec_.timeout_s) + " s, check interval " +
                                 std::to_string(interval / 1000) + " us)";
          check(staged >= 0 && p.waiting_since >= base && p.waiting_since - base <= interval, "A4", at + ": armed late");
          check(p.fail_t - p.waiting_since > timeout_ && p.fail_t - p.waiting_since <= timeout_ + interval, "A4",
                at + ": fired outside (timeout, timeout + one check interval] of its arming");
          if (ring == kDecode && p.waiting_since <= kill_t_) {  // armed before the death: section 11's literal bound
            ++stats_.owed_before_death;
            check(p.fail_t <= kill_t_ + timeout_ + interval, "A4", at + ": later than the timeout plus one check "
                                                                     "interval (one park and up to 1024 iterations) "
                                                                     "after the death");
          }
        }
        check(hf_[static_cast<std::size_t>(f)].st == HostF::St::done && hf_[static_cast<std::size_t>(f)].failed, "A4",
              "rank " + std::to_string(f) + "'s main thread did not exit after its ring failed");
      }
    }
  }
};

// The hosts' RoCE tables (rdma_plan_test.cpp four_sparks(): node-0, node-1, node-2, node-3).
std::uint32_t ip(unsigned a, unsigned b, unsigned c, unsigned d) { return (a << 24) | (b << 16) | (c << 8) | d; }
tp::RdmaAddress address(const char* device, std::uint8_t gid, std::uint32_t ipv4) {
  tp::RdmaAddress out;
  out.device = device;
  out.port = 1;
  out.gid_index = gid;
  out.ipv4 = ipv4;
  out.gid = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, static_cast<std::uint8_t>(ipv4 >> 24),
             static_cast<std::uint8_t>(ipv4 >> 16), static_cast<std::uint8_t>(ipv4 >> 8), static_cast<std::uint8_t>(ipv4)};
  return out;
}
std::vector<std::vector<tp::RdmaAddress>> four_sparks() {
  return {
      {address("roceP2p1s0f0", 3, ip(10, 10, 13, 11)), address("roceP2p1s0f1", 5, ip(10, 10, 15, 11)),
       address("rocep1s0f0", 3, ip(10, 10, 12, 11)), address("rocep1s0f1", 5, ip(10, 10, 14, 11))},
      {address("roceP2p1s0f0", 3, ip(10, 10, 13, 21)), address("roceP2p1s0f1", 5, ip(10, 10, 24, 21)),
       address("rocep1s0f0", 3, ip(10, 10, 12, 21)), address("rocep1s0f1", 5, ip(10, 10, 23, 21))},
      {address("roceP2p1s0f0", 5, ip(10, 10, 35, 31)), address("roceP2p1s0f1", 5, ip(10, 10, 24, 31)),
       address("rocep1s0f0", 5, ip(10, 10, 34, 31)), address("rocep1s0f1", 5, ip(10, 10, 23, 31))},
      {address("roceP2p1s0f0", 5, ip(10, 10, 35, 41)), address("roceP2p1s0f1", 5, ip(10, 10, 15, 41)),
       address("rocep1s0f0", 5, ip(10, 10, 34, 41)), address("rocep1s0f1", 5, ip(10, 10, 14, 41))}};
}

// A random configuration of the switches (as every rank's environment) the engine accepts.
std::map<std::string, std::string> random_env(Rng& r) {
  std::map<std::string, std::string> env{{gi::kEnvPark, "1"}};
  const auto pick = [&r](std::initializer_list<const char*> v) { return *(v.begin() + r.in(0, static_cast<Ns>(v.size()) - 1)); };
  if (r.chance(0.7)) env[gi::kEnvGrace] = pick({"50", "100", "250", "1000", "1000", "3000"});
  if (r.chance(0.7)) env[gi::kEnvNap] = pick({"0", "50", "100", "200", "200", "500", "2000"});
  if (r.chance(0.6)) env[gi::kEnvParkMs] = pick({"1", "10", "100", "100", "1000"});
  if (r.chance(0.6)) env[gi::kEnvLinger] = pick({"0", "100", "500", "2000", "2000", "10000"});
  if (r.chance(0.6)) env[gi::kEnvFollowWait] = pick({"event", "event", "nap", "spin"});
  if (r.chance(0.3)) env[gi::kEnvReserve] = pick({"0", "1"});
  if (env.count(gi::kEnvFollowWait) && env[gi::kEnvFollowWait] == std::string("nap") && env.count(gi::kEnvNap) &&
      env[gi::kEnvNap] == std::string("0"))
    env[gi::kEnvNap] = "200";  // refused otherwise (idle_core.h refusal)
  return env;
}

bool run_one(const Spec& spec, const tp::RdmaPlan& plan, Stats& stats, std::vector<std::int32_t>* ops, int kill_after,
             int kill_mode, int long_gaps, bool hour = false) {
  Model m(spec, plan, stats);
  if (spec.kill) m.set_kill_plan(kill_after, kill_mode);
  m.set_long_gaps(long_gaps, hour);
  const bool ok = m.run();
  ++stats.runs;
  if (!ok) ++stats.failed;
  if (ops != nullptr) *ops = m.non_nop_ops();
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  std::uint64_t only = 0;
  int runs = 100, kills = 24;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (std::strcmp(argv[i], "--seed") == 0) {
      only = std::strtoull(argv[i + 1], nullptr, 10);
      g_describe = true;
    }
    else if (std::strcmp(argv[i], "--runs") == 0) runs = std::atoi(argv[i + 1]);
    else if (std::strcmp(argv[i], "--kills") == 0) kills = std::atoi(argv[i + 1]);
    else if (std::strcmp(argv[i], "--trace") == 0 && i + 2 < argc) {
      g_trace_from = static_cast<Ns>(std::atof(argv[i + 1]) * kSec);
      g_trace_to = static_cast<Ns>(std::atof(argv[i + 2]) * kSec);
      ++i;
    }
  }
  const auto t0 = std::chrono::steady_clock::now();
  const tp::RdmaPlan plan = tp::plan_ring(four_sparks(), 1);
  int failures = 0;
  const auto require = [&failures](bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  };
  // the relay map of rdma_gather_plan.hpp:298-302 on the hosts' table (origin 0's diagonal path: 0 -> 1 -> 2)
  require(plan.next == std::vector<std::uint32_t>{1, 2, 3, 0}, "the cycle 0-1-2-3-0");
  require(plan.relay == std::vector<std::uint32_t>{1, 0, 3, 2}, "relay ranks {1, 0, 3, 2}");
  require(plan.relay_target == std::vector<std::uint32_t>{2, 3, 0, 1}, "relay targets {2, 3, 0, 1}");

  Stats total{}, faults{};
  constexpr std::array<int, 4> kTimeouts{4, 8, 30, 300};  // the heartbeat (hb_ms) lies inside each (not at 1 .. 3 s)
  const auto want = [&](std::uint64_t seed) { return only == 0 || only == seed; };
  const auto long_ok = [](const std::map<std::string, std::string>& env) {  // a long gap costs CPU per nap
    const auto nap = env.find(gi::kEnvNap), park = env.find(gi::kEnvParkMs);
    return (nap == env.end() || std::atoi(nap->second.c_str()) == 0 || std::atoi(nap->second.c_str()) >= 200) &&
           (park == env.end() || std::atoi(park->second.c_str()) >= 10);
  };
  // 1. the production defaults (I_CONFIG3C: IDLE_PARK=1, every other coolidle variable unset) at the 300 s timeout:
  //    seed 1 with a gap of 3000 .. 3600 s, seed 2 with one of 200 .. 700 s (over the timeout)
  for (std::uint64_t seed = 1; seed <= 2; ++seed) {
    if (!want(seed)) continue;
    Spec s{"defaults", seed, {{gi::kEnvPark, "1"}}, 300, 30};
    run_one(s, plan, total, nullptr, 0, 0, 1, seed == 1);
  }
  // 2. random configurations and timeouts; every fourth also as the off engine (every switch unset; E3, E4)
  for (int i = 0; i < runs; ++i) {
    const std::uint64_t seed = 100000 + static_cast<std::uint64_t>(i);  // seeds: one range per kind of run
    Rng pick(seed * 7919 + 13);  // the run's configuration from its seed alone (--seed reproduces it)
    Spec s{"random", seed, random_env(pick), kTimeouts[static_cast<std::size_t>(pick.in(0, 3))],
           static_cast<int>(pick.in(12, 30))};
    const int long_gaps = i % 8 == 3 && long_ok(s.env) ? 1 : 0;
    if (!want(seed)) continue;
    std::vector<std::int32_t> on_ops, off_ops;
    run_one(s, plan, total, &on_ops, 0, 0, long_gaps);
    if (i % 4 == 0) {
      Spec off = s;
      off.name = "random-off";
      off.env.clear();
      run_one(off, plan, total, &off_ops, 0, 0, long_gaps);
      require(on_ops == off_ops, "E4: the on and off engines issued different non-Nop commands (seed " +
                                     std::to_string(seed) + ")");
    }
  }
  // 3. a mismatch between ranks (design section 5: "a follower without the switch spins as today; if rank 0 lacks it,
  //    there is no idle-entry Nop, and followers that have it go idle at the next heartbeat")
  for (int i = 0; i < 12; ++i) {
    const std::uint64_t seed = 200000 + static_cast<std::uint64_t>(i);
    Rng pick(seed * 7919 + 13);
    Spec s{"mixed", seed, random_env(pick), kTimeouts[static_cast<std::size_t>(pick.in(0, 3))], static_cast<int>(pick.in(10, 20))};
    if (i % 3 == 0) s.without[0] = true;
    else for (int r = 1; r < kWorld; ++r) s.without[static_cast<std::size_t>(r)] = pick.chance(0.5);
    if (!want(seed)) continue;
    run_one(s, plan, total, nullptr, 0, 0, 0);
  }
  // 4. a killed rank 0 (kill modes: 0 inside an idle gap, 1 right after a kOpNop, 2 inside a request)
  for (int i = 0; i < kills; ++i) {
    const std::uint64_t seed = 300000 + static_cast<std::uint64_t>(i);
    Rng pick(seed * 7919 + 13);
    Spec s{"kill", seed, i % 3 == 0 ? std::map<std::string, std::string>{{gi::kEnvPark, "1"}} : random_env(pick),
           kTimeouts[static_cast<std::size_t>(i % 4)], 12};
    s.kill = true;
    const int after = static_cast<int>(pick.in(1, 10));
    if (!want(seed)) continue;
    run_one(s, plan, total, nullptr, after, i % 3, 0);
  }
  // 5. fault self-tests: each mutation must trip its assertion in at least one of its runs
  struct FaultCase {
    Fault fault;
    const char* assertion;
    bool kill;
    int timeout;
  };
  const FaultCase cases[] = {{Fault::drop_relay, "A1", false, 8},          {Fault::r0_no_activate, "A2", false, 8},
                             {Fault::lost_wake, "A3", false, 30},          {Fault::slow_heartbeat, "A4", false, 4},
                             {Fault::no_forced_check, "A4", true, 4},      {Fault::follower_no_activate, "A5", false, 8}};
  std::vector<std::string> fault_lines;
  if (only == 0)
    for (const auto& fc : cases) {
      Stats st{};
      for (std::uint64_t seed = 1; seed <= 3; ++seed) {
        Spec s{std::string("fault-") + name(fc.fault), 900000 + seed, {{gi::kEnvPark, "1"}}, fc.timeout, 6};
        s.fault = fc.fault;
        s.kill = fc.kill;
        s.prefill_first = true;
        s.idle_gaps = true;
        run_one(s, plan, st, nullptr, 3, 0, 0);
      }
      std::string tripped;
      for (const auto& [id, n] : st.tripped) tripped += " " + id + "x" + std::to_string(n);
      fault_lines.push_back(std::string(name(fc.fault)) + " ->" + (tripped.empty() ? " nothing" : tripped));
      require(st.tripped.count(fc.assertion) != 0 && st.tripped.count("MODEL") == 0,
              std::string("fault ") + name(fc.fault) + " did not trip " + fc.assertion + " (or tripped MODEL):" + tripped);
      faults.runs += st.runs;
    }
  // non-vacuity (over a full-size run only: --seed, or fewer --runs / --kills, cannot promise every count)
  const bool full = only == 0 && runs >= 100 && kills >= 24;
  if (full) {
    for (int r = 0; r < kWorld; ++r) require(total.parks[r][kBulk] > 0, "no bulk-ring park on rank " + std::to_string(r));
    require(total.parks[0][kDecode] > 0, "no park on rank 0's decode ring");
    require(total.parks[1][kDecode] + total.parks[2][kDecode] + total.parks[3][kDecode] > 0, "no follower nap");
    require(total.collisions[0] > 0 && total.collisions[1] > 0, "collisions missing a bin");
    require(total.collision_napping > 0 && total.collision_spinning > 0, "collisions not found both lingering and napping");
    require(total.two_hop_napping > 0, "no command after a kOpNop with both hops of rank 2's path napping");
    require(total.bulk_after_idle > 0, "no bulk stage in a first command after an idle entry");
    require(total.longest_gap >= 3000 * kSec, "no gap of 3000 s or more");
    require(total.kill_runs == static_cast<std::uint64_t>(kills) && total.fired >= 3 * total.kill_runs,
            "a kill run without every follower's timeout");
    require(total.staged_while_idle > 0, "no follower stage while idle (the non-strict verdict never ran)");
  }
  for (const auto& [id, n] : total.tripped) require(false, "assertion " + id + " failed in " + std::to_string(n) + " run(s)");
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("U4 protocol model (a model of the verbs code; idle_protocol_test): %llu runs (%llu kill), %llu fault runs, "
              "%.0f h simulated, %llu events, %.1f s\n",
              static_cast<unsigned long long>(total.runs), static_cast<unsigned long long>(total.kill_runs),
              static_cast<unsigned long long>(faults.runs), static_cast<double>(total.simulated) / (3600.0 * kSec),
              static_cast<unsigned long long>(total.events), wall);
  std::printf("  commands %llu (kOpNop %llu), idle entries %llu, exits %llu; parks r0 decode %llu, follower decode %llu, "
              "bulk %llu/%llu/%llu/%llu; deferred parks %llu (nested wakes %llu), immediate park steps %llu\n",
              static_cast<unsigned long long>(total.commands), static_cast<unsigned long long>(total.nops),
              static_cast<unsigned long long>(total.entries), static_cast<unsigned long long>(total.exits),
              static_cast<unsigned long long>(total.parks[0][kDecode]),
              static_cast<unsigned long long>(total.parks[1][kDecode] + total.parks[2][kDecode] + total.parks[3][kDecode]),
              static_cast<unsigned long long>(total.parks[0][kBulk]), static_cast<unsigned long long>(total.parks[1][kBulk]),
              static_cast<unsigned long long>(total.parks[2][kBulk]), static_cast<unsigned long long>(total.parks[3][kBulk]),
              static_cast<unsigned long long>(total.deferred), static_cast<unsigned long long>(total.nested),
              static_cast<unsigned long long>(total.immediate));
  std::printf("  after a kOpNop %llu follower starts, max %.1f us beyond the %.1f us spin path, at most %.0f %% of the "
              "allowance (two napping hops on rank "
              "2's path: %llu); active max %.1f us; collisions [0,2) ms %llu, [2,5) ms %llu (found lingering %llu, "
              "napping %llu); bulk stages %llu (in first commands %llu); staged_while_idle %llu; longest gap %.0f s; "
              "max parks per active period %llu\n",
              static_cast<unsigned long long>(total.after_nop), static_cast<double>(total.max_excess_after_nop) / 1000.0,
              static_cast<double>(kSpinPath) / 1000.0, 100.0 * total.max_excess_share,
              static_cast<unsigned long long>(total.two_hop_napping), static_cast<double>(total.max_delay_active) / 1000.0,
              static_cast<unsigned long long>(total.collisions[0]), static_cast<unsigned long long>(total.collisions[1]),
              static_cast<unsigned long long>(total.collision_spinning), static_cast<unsigned long long>(total.collision_napping),
              static_cast<unsigned long long>(total.bulk_stages), static_cast<unsigned long long>(total.bulk_after_idle),
              static_cast<unsigned long long>(total.staged_while_idle), static_cast<double>(total.longest_gap) / kSec,
              static_cast<unsigned long long>(total.max_active_parks));
  std::printf("  finding: %llu follower decode stages were made while the follower's proxy was still waking from its "
              "activate(), %llu command gathers among them and rank 0's (whose heartbeat stages do so %llu times); "
              "those commands took up to %.1f us (bound + one FUTEX_WAKE)\n",
              static_cast<unsigned long long>(total.waking_f), static_cast<unsigned long long>(total.waking_cmds),
              static_cast<unsigned long long>(total.waking_r0), static_cast<double>(total.max_delay_waking) / 1000.0);
  std::printf("  kill runs: %llu followers' rings fired (%llu decode rings armed before the death)\n",
              static_cast<unsigned long long>(total.fired), static_cast<unsigned long long>(total.owed_before_death));
  for (const auto& line : fault_lines) std::printf("  fault %s\n", line.c_str());
  if (!full) std::printf("  non-vacuity totals not checked (a reduced run)\n");
  std::printf("idle_protocol_test (U4, a model): %s (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
  return failures == 0 ? 0 : 1;
}
