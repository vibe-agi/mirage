// Module S2: the shared-memory mode of the NCCL-free TP collective
// (MIRAGE_V41_COLLECTIVE=shm; socket_collective.hpp + shm_collective.hpp) at
// world 4, four forked processes per group (real POSIX shared memory between
// processes, real localhost TCP with the production framing for the bootstrap
// and the inter-host rounds), host memory and the host R4 device. Host plans:
// M = 1 (0,1,2,3 on one host), M = 2 (0,1 | 2,3: hierarchical, the leaders
// exchange over TCP), 0 | 1,2,3 and 0,1,2 | 3 (uneven hosts), 0 | 1,2 | 3 (three
// hosts: the middle host gets the other hosts' parts as two runs):
//  - all-reduce FP32 / BF16 equals the r4_fold reference bit for bit (NaN /
//    Inf / -0 / subnormal), in place and out of place, below and across the
//    8 MiB chunk; the spelled-out edge sums;
//  - all-gathers move exact bytes (NaN payloads), in place too; side gathers;
//    broadcast from every root, odd and multi-chunk sizes, one word;
//  - failure: a call-shape disagreement, an aborting rank, a rank process that
//    dies while the others sleep in a shared wait (follower and rank 0) and a
//    rank with another group identity fail every rank within seconds, never
//    with data; a plan that contradicts a follower's link is refused;
//  - segments: mode 0600 while connecting, gone after close, after a death and
//    after a failure; a stale segment of an earlier run is replaced;
//  - host plans: derivation from links, contiguity, encoding;
//  - MIRAGE_V41_COLLECTIVE=shm parsing.
// Needs >= 512 MiB of /dev/shm (four 64 MiB segments per group; Docker's
// default --shm-size is 64 MiB).
// `--bench [iterations]`: per-call latency of all-reduce FP32 and all-gather
// at decode sizes (4 KB .. 256 KB per rank), socket (TCP) vs shm M = 1 vs shm
// M = 2, host memory only (no GPU copies, host fold).
#include "socket_collective.hpp"

#if defined(__SANITIZE_ADDRESS__)
#include <sanitizer/lsan_interface.h>
#endif
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace tp = mirage::tp2_serving;
namespace wire = mirage::expert_transport;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}
// In a rank process: throws, so the rank reports the failure.
void expect(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}

using Collective = tp::HostSocketCollective<wire::PeerConnection>;
constexpr std::uint32_t world = 4;

std::uint16_t base_port() {
  static std::uint16_t next = static_cast<std::uint16_t>(30000 + (::getpid() % 1500) * 16);
  const auto port = next;
  next = static_cast<std::uint16_t>(next + 16);
  return port;
}

tp::EndpointConfig endpoint(const std::string& local, const std::string& peer, std::uint16_t port) {
  tp::EndpointConfig result{{local, peer, port}};
  result.key.fill(std::byte{0x31});
  result.deployment.fill(std::byte{0x42});
  result.connection.fill(std::byte{0x53});
  return result;
}

std::vector<tp::EndpointConfig> links_of(std::uint32_t rank, std::uint16_t base) {
  std::vector<tp::EndpointConfig> endpoints;
  if (rank == 0) {
    for (std::uint32_t f = 1; f < world; ++f)
      endpoints.push_back(endpoint("127.0.0.1", "127.0.0." + std::to_string(f + 1),
                                   static_cast<std::uint16_t>(base + 4 * (f - 1))));
  } else {
    endpoints.push_back(endpoint("127.0.0." + std::to_string(rank + 1), "127.0.0.1",
                                 static_cast<std::uint16_t>(base + 4 * (rank - 1))));
  }
  return tp::star_links(std::move(endpoints), world, rank);
}

// A topology: no plan = socket (TCP only); else the shm host labels.
struct Topology final {
  std::string name;
  std::optional<std::array<std::uint32_t, world>> hosts;
};
const Topology socket_tcp{"socket", std::nullopt};
const Topology m1{"shm 0,1,2,3", std::array<std::uint32_t, world>{0, 0, 0, 0}};
const Topology m2{"shm 0,1|2,3", std::array<std::uint32_t, world>{0, 0, 1, 1}};
const Topology one_three{"shm 0|1,2,3", std::array<std::uint32_t, world>{0, 1, 1, 1}};
const Topology three_one{"shm 0,1,2|3", std::array<std::uint32_t, world>{0, 0, 0, 1}};
const Topology three_hosts{"shm 0|1,2|3", std::array<std::uint32_t, world>{0, 1, 1, 2}};

// Per group: its own identity (segment names), so no two groups share names.
wire::Digest group_identity(std::uint32_t serial) {
  wire::Digest digest{};
  const auto pid = static_cast<std::uint32_t>(::getpid());
  for (std::size_t i = 0; i < digest.size(); ++i)
    digest[i] = static_cast<std::byte>(((i < 4 ? pid >> (8 * i) : serial >> (8 * (i % 4))) + i) & 0xff);
  return digest;
}
std::string segment_path(const wire::Digest& group, std::uint32_t rank) {
  const auto key = endpoint("127.0.0.1", "127.0.0.2", 1).key;
  const auto deployment = endpoint("127.0.0.1", "127.0.0.2", 1).deployment;
  return "/dev/shm" + tp::shm_detail::hex_name(tp::shm_segment_digest(key, deployment, group, world, rank));
}
bool segment_exists(const wire::Digest& group, std::uint32_t rank) {
  struct stat status {};
  return ::stat(segment_path(group, rank).c_str(), &status) == 0;
}

struct RankSetup final {
  wire::Digest group{};
  bool check_follower_link{false};
  bool shm{true};
};

struct Outcome final {
  std::array<std::string, world> errors;  // what each rank reported ("" = passed)
  std::array<int, world> exit_codes{};
  bool timed_out{};
  double seconds{};
  wire::Digest group{};
};

using Body = std::function<void(std::uint32_t, Collective&)>;
using Tweak = std::function<void(std::uint32_t, RankSetup&)>;

// Forks one process per rank (the parent has no threads); each builds its
// collective, connects, runs `body`, finishes with proofs[rank] and reports
// over a pipe. A rank that must die calls _exit itself (exit code != 0).
Outcome run_group(const Topology& topology, const Body& body, bool finish = true,
                  std::array<std::uint64_t, world> proofs = {}, std::chrono::seconds timeout = std::chrono::seconds(90),
                  const Tweak& tweak = {}) {
  static std::uint32_t serial = 0;
  Outcome outcome;
  outcome.group = group_identity(++serial);
  const auto base = base_port();
  std::cout.flush();
  std::cerr.flush();
  std::array<int, world> reads{};
  std::array<pid_t, world> pids{};
  const auto start = std::chrono::steady_clock::now();
  for (std::uint32_t rank = 0; rank < world; ++rank) {
    int fds[2];
    if (::pipe(fds) != 0) throw std::runtime_error("pipe");
    const pid_t pid = ::fork();
    if (pid < 0) throw std::runtime_error("fork");
    if (pid == 0) {
      ::close(fds[0]);
      std::string error;
      try {
        RankSetup setup{outcome.group, false, topology.hosts.has_value()};
        if (tweak) tweak(rank, setup);
        std::optional<tp::ShmCollectiveOptions> shm;
        if (setup.shm) {
          shm = tp::ShmCollectiveOptions{setup.group, std::nullopt, setup.check_follower_link};
          if (rank == 0) shm->plan = tp::shm_plan_from_hosts(*topology.hosts);
        }
        Collective collective(links_of(rank, base), rank, world, &tp::host_reduction_device(),
                              tp::ConnectRetry::until_deadline, std::move(shm));
        collective.connect();
        body(rank, collective);
        if (finish) collective.finish(proofs[rank]);
      } catch (const std::exception& caught) {
        error = caught.what();
        if (error.empty()) error = "(empty error)";
      }
      if (!error.empty() && ::write(fds[1], error.data(), error.size()) < 0) error.clear();  // best effort
      ::close(fds[1]);
      std::cout.flush();
      std::cerr.flush();
#if defined(__SANITIZE_ADDRESS__)
      __lsan_do_leak_check();  // _exit skips LeakSanitizer: check the rank's lifetimes here
#endif
      ::_exit(0);
    }
    ::close(fds[1]);
    reads[rank] = fds[0];
    pids[rank] = pid;
  }
  std::array<bool, world> done{};
  std::size_t remaining = world;
  while (remaining > 0) {
    for (std::uint32_t rank = 0; rank < world; ++rank) {
      if (done[rank]) continue;
      int status = 0;
      if (::waitpid(pids[rank], &status, WNOHANG) == pids[rank]) {
        done[rank] = true;
        --remaining;
        outcome.exit_codes[rank] = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
      }
    }
    if (remaining == 0) break;
    if (std::chrono::steady_clock::now() - start > timeout) {
      outcome.timed_out = true;
      for (std::uint32_t rank = 0; rank < world; ++rank)
        if (!done[rank]) {
          ::kill(pids[rank], SIGKILL);
          int status = 0;
          ::waitpid(pids[rank], &status, 0);
          outcome.exit_codes[rank] = 137;
        }
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  outcome.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  for (std::uint32_t rank = 0; rank < world; ++rank) {
    char buffer[4096];
    for (ssize_t got; (got = ::read(reads[rank], buffer, sizeof(buffer))) > 0;)
      outcome.errors[rank].append(buffer, static_cast<std::size_t>(got));
    ::close(reads[rank]);
  }
  return outcome;
}

bool all_passed(const Outcome& outcome, const std::string& what) {
  bool ok = !outcome.timed_out;
  if (outcome.timed_out) std::cerr << what << ": timed out\n";
  for (std::uint32_t rank = 0; rank < world; ++rank)
    if (!outcome.errors[rank].empty() || outcome.exit_codes[rank] != 0) {
      std::cerr << what << ": rank " << rank << " (exit " << outcome.exit_codes[rank] << "): " << outcome.errors[rank]
                << '\n';
      ok = false;
    }
  return ok;
}

bool no_segments_left(const Outcome& outcome) {
  for (std::uint32_t rank = 0; rank < world; ++rank)
    if (segment_exists(outcome.group, rank)) return false;
  return true;
}

std::uint32_t bits(float value) { return std::bit_cast<std::uint32_t>(value); }

// The socket test's partial generators (same edge cases).
std::vector<float> fp32_partial(std::size_t count, std::uint32_t rank, std::uint32_t seed) {
  std::mt19937 random(seed * 131 + rank);
  std::normal_distribution<float> normal(0.0F, 3.0F);
  std::uniform_int_distribution<int> pick(0, 63);
  const float specials[] = {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                            -0.0F, 0.0F, std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min(),
                            std::numeric_limits<float>::max(), 1.0e-38F, 65504.0F};
  std::vector<float> values(count);
  for (std::size_t i = 0; i < count; ++i) {
    const int choice = pick(random);
    values[i] = choice < 10 ? specials[choice] : normal(random) * std::ldexp(1.0F, pick(random) % 40 - 20);
  }
  return values;
}
std::vector<std::uint16_t> bf16_partial(std::size_t count, std::uint32_t rank, std::uint32_t seed) {
  const auto source = fp32_partial(count, rank, seed + 7);
  std::vector<std::uint16_t> values(count);
  for (std::size_t i = 0; i < count; ++i) values[i] = tp::float_to_bf16_rn(source[i]);
  for (std::size_t i = rank; i < count; i += 97) values[i] = static_cast<std::uint16_t>(0x7f81 + rank);
  for (std::size_t i = 3 + rank; i < count; i += 89) values[i] = 0x8000;
  for (std::size_t i = 5; i < count; i += 211) values[i] = rank % 2 ? 0xff80 : 0x7f80;
  return values;
}
// Independent reference: every rank's partial in the [world][count] layout,
// folded by r4_fold.hpp (the element functions of the CUDA kernel).
template <class T, class Make, class Fold>
std::vector<T> reference(std::size_t count, Make make, Fold fold) {
  std::vector<T> staging(world * count), out(count);
  for (std::uint32_t r = 0; r < world; ++r) {
    const auto part = make(r);
    std::memcpy(staging.data() + r * count, part.data(), count * sizeof(T));
  }
  fold(staging.data(), out.data(), count, world);
  return out;
}

void* stream_placeholder() { return reinterpret_cast<void*>(std::uintptr_t{0x1}); }

// ---- Bits ---------------------------------------------------------------------
void reductions(const Topology& topology) {
  const Body body = [](std::uint32_t rank, Collective& c) {
    void* stream = stream_placeholder();
    for (const std::size_t count : {std::size_t{1}, std::size_t{5120 * 4}, std::size_t{(1U << 21) + 333}}) {
      const auto seed = static_cast<std::uint32_t>(count);
      const auto want32 = reference<float>(count, [&](std::uint32_t r) { return fp32_partial(count, r, seed); },
                                           tp::r4_fold_fp32);
      const auto want16 = reference<std::uint16_t>(
          count + 3, [&](std::uint32_t r) { return bf16_partial(count + 3, r, seed); }, tp::r4_fold_bf16);
      const auto mine32 = fp32_partial(count, rank, seed);
      std::vector<float> out(count, 1.0F);
      expect(c.all_reduce_fp32(mine32.data(), out.data(), count, stream), "fp32 reduce failed");
      auto in_place = mine32;
      expect(Collective::reduce_fp32(&c, in_place.data(), in_place.data(), count, stream), "fp32 in-place reduce failed");
      auto got16 = bf16_partial(count + 3, rank, seed);
      expect(Collective::reduce_bf16(&c, got16.data(), got16.data(), got16.size(), stream), "bf16 reduce failed");
      for (std::size_t i = 0; i < count; ++i) {
        // NaN-ness and every non-NaN bit (the host fold's NaN payload is the
        // platform's; the CUDA fold canonicalizes, r4_fold.hpp).
        expect(std::isnan(want32[i]) ? std::isnan(out[i]) : bits(want32[i]) == bits(out[i]),
               "FP32 R4 differs from the reference at " + std::to_string(i) + " of " + std::to_string(count));
        expect(bits(out[i]) == bits(in_place[i]), "FP32 R4 in place differs from out of place");
      }
      expect(got16 == want16, "BF16 R4 differs from the reference, count " + std::to_string(count + 3));
    }
    // fl(fl(fl(x0 + x1) + x2) + x3), spelled out.
    const float inf = std::numeric_limits<float>::infinity();
    const std::array<std::array<float, world>, 6> cases{{{inf, -inf, 1.0F, 2.0F},
                                                         {-0.0F, -0.0F, -0.0F, -0.0F},
                                                         {-0.0F, 0.0F, -0.0F, -0.0F},
                                                         {1.0e30F, 1.0F, -1.0e30F, 1.0F},
                                                         {1.0F, 1.0e30F, -1.0e30F, 1.0F},
                                                         {std::numeric_limits<float>::max(),
                                                          std::numeric_limits<float>::max(), 1.0F, 0.0F}}};
    const std::array<float, 6> expected{std::numeric_limits<float>::quiet_NaN(), -0.0F, 0.0F, 1.0F, 1.0F, inf};
    for (std::size_t k = 0; k < cases.size(); ++k) {
      float got = 0.0F;
      expect(c.all_reduce_fp32(&cases[k][rank], &got, 1, stream), "edge reduce failed");
      expect(std::isnan(expected[k]) ? std::isnan(got) : bits(got) == bits(expected[k]),
             "R4 edge case " + std::to_string(k));
    }
  };
  const auto outcome = run_group(topology, body);
  check(all_passed(outcome, "reductions " + topology.name),
        topology.name + ": R4 FP32/BF16 bit-equal to the r4_fold reference on every rank");
  check(no_segments_left(outcome), topology.name + ": no segment left after close");
}

void gathers_and_broadcasts(const Topology& topology) {
  const Body body = [](std::uint32_t rank, Collective& c) {
    void* stream = stream_placeholder();
    const std::size_t count = (1U << 21) + 17;  // two rounds per rank
    const auto make = [&](std::uint32_t r) {
      auto part = fp32_partial(count, r, 99);
      for (std::size_t i = r; i < count; i += 1013)  // NaN payloads must move unchanged
        part[i] = std::bit_cast<float>(0x7fc00000U | static_cast<std::uint32_t>(i & 0x3fffff) | 1U);
      return part;
    };
    std::vector<float> want(world * count);
    for (std::uint32_t r = 0; r < world; ++r) std::memcpy(want.data() + r * count, make(r).data(), count * 4);
    const auto mine = make(rank);
    std::vector<float> out(world * count, 0.0F);
    expect(Collective::gather_fp32(&c, mine.data(), out.data(), count, stream), "gather failed");
    expect(std::memcmp(out.data(), want.data(), want.size() * 4) == 0, "all-gather bytes differ");
    std::vector<float> in_place(world * count, 7.0F);
    std::memcpy(in_place.data() + rank * count, mine.data(), count * 4);
    expect(c.all_gather_fp32(in_place.data() + rank * count, in_place.data(), count, stream), "in-place gather failed");
    expect(std::memcmp(in_place.data(), want.data(), want.size() * 4) == 0, "in-place all-gather bytes differ");
    // Small gathers (decode sizes) and side gathers.
    for (const std::size_t small : {std::size_t{1}, std::size_t{3}, std::size_t{1024}, std::size_t{4096}}) {
      std::vector<float> gathered(world * small, 0.0F), part(small);
      for (std::size_t i = 0; i < small; ++i) part[i] = static_cast<float>(rank * 100000 + i);
      expect(c.all_gather_fp32(part.data(), gathered.data(), small, stream), "small gather failed");
      for (std::uint32_t r = 0; r < world; ++r)
        for (std::size_t i = 0; i < small; ++i)
          expect(gathered[r * small + i] == static_cast<float>(r * 100000 + i), "small gather bytes differ");
    }
    const std::array<std::size_t, 2> counts{3, 2048};
    std::vector<float> side_a(world * counts[0], 0.0F), side_b(world * counts[1], 0.0F);
    for (std::size_t i = 0; i < counts[0]; ++i) side_a[rank * counts[0] + i] = static_cast<float>(rank * 10 + i);
    for (std::size_t i = 0; i < counts[1]; ++i) side_b[rank * counts[1] + i] = static_cast<float>(rank) - 0.5F;
    void* outputs[2] = {side_a.data(), side_b.data()};
    expect(Collective::side_gather_fp32(&c, outputs, counts.data(), 2, stream), "side gather failed");
    for (std::uint32_t r = 0; r < world; ++r) {
      for (std::size_t i = 0; i < 3; ++i) expect(side_a[r * 3 + i] == static_cast<float>(r * 10 + i), "side gather a");
      for (std::size_t i = 0; i < 2048; ++i) expect(side_b[r * 2048 + i] == static_cast<float>(r) - 0.5F, "side gather b");
    }
    // Broadcast from every root: odd multi-chunk size and a decode size.
    for (const std::size_t bytes : {(std::size_t{8} << 20) + 3, std::size_t{16384}}) {
      std::vector<std::byte> root_bytes(bytes);
      for (std::size_t i = 0; i < bytes; ++i) root_bytes[i] = static_cast<std::byte>((i * 2654435761U) >> 13);
      for (std::uint32_t root = 0; root < world; ++root) {
        std::vector<std::byte> buffer(bytes, std::byte{0xee});
        if (rank == root) buffer = root_bytes;
        expect(Collective::broadcast(&c, rank == root ? buffer.data() : nullptr, buffer.data(), bytes, root, stream),
               "broadcast failed");
        expect(buffer == root_bytes, "broadcast from root " + std::to_string(root) + " differs");
      }
    }
    for (std::uint32_t root = 0; root < world; ++root) {
      std::uint32_t word = rank == root ? 0xc0ffee + root : 0;
      expect(c.broadcast_bytes(&word, &word, sizeof(word), root, stream) && word == 0xc0ffee + root,
             "word broadcast failed");
    }
  };
  const auto outcome = run_group(topology, body);
  check(all_passed(outcome, "gathers " + topology.name),
        topology.name + ": exact all-gathers, side gathers and broadcasts from every root");
  check(no_segments_left(outcome), topology.name + ": no segment left after close (gathers)");
}

// ---- Failures -------------------------------------------------------------------
// Every surviving rank's call returned false (no exception, no data), and a
// later call fails too.
Body failing_call(std::function<void(std::uint32_t, Collective&)> before, std::uint32_t short_rank = world) {
  return [before = std::move(before), short_rank](std::uint32_t rank, Collective& c) {
    if (before) before(rank, c);
    void* stream = stream_placeholder();
    std::vector<float> data(64, 1.0F);
    expect(!c.all_reduce_fp32(data.data(), data.data(), rank == short_rank ? 63 : 64, stream),
           "a call succeeded although the group failed");
    expect(!c.all_reduce_fp32(data.data(), data.data(), 64, stream), "a call after the failure succeeded");
    c.abort();
  };
}

void failures_of(const Topology& topology) {
  const auto within = std::chrono::seconds(20);
  // A call-shape disagreement (rank 2 reduces fewer elements).
  {
    const auto outcome = run_group(topology, failing_call({}, 2), false, {}, within);
    check(all_passed(outcome, "shape " + topology.name), topology.name + ": a call-shape disagreement fails every rank");
    check(outcome.seconds < 10, topology.name + ": the disagreement fails within seconds (" +
                                    std::to_string(outcome.seconds) + " s)");
    check(no_segments_left(outcome), topology.name + ": no segment left after a failed call");
  }
  // A rank whose call fails locally (abort) fails the others' blocked calls.
  {
    const auto body = [](std::uint32_t rank, Collective& c) {
      if (rank == 3) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        c.abort();
        return;
      }
      failing_call({})(rank, c);
    };
    const auto outcome = run_group(topology, body, false, {}, within);
    check(all_passed(outcome, "abort " + topology.name), topology.name + ": an aborting rank fails every blocked rank");
    check(outcome.seconds < 10, topology.name + ": the abort fails the group within seconds");
  }
  // A rank process dies (no cleanup) while the others sleep in a shared wait;
  // no watchdog: the waits themselves notice. Follower 3, then rank 0.
  for (const std::uint32_t dying : {3U, 0U}) {
    const auto body = [dying](std::uint32_t rank, Collective& c) {
      if (rank == dying) {
        // One good round first (the segment names are gone afterwards), then
        // die in the middle of the group's second call.
        std::vector<float> data(16, 2.0F);
        expect(c.all_reduce_fp32(data.data(), data.data(), 16, stream_placeholder()), "first round failed");
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        ::_exit(3);
      }
      std::vector<float> data(16, 2.0F);
      expect(c.all_reduce_fp32(data.data(), data.data(), 16, stream_placeholder()), "first round failed");
      expect(!c.all_reduce_fp32(data.data(), data.data(), 16, stream_placeholder()),
             "a call succeeded although a rank died");
      c.abort();
    };
    const auto outcome = run_group(topology, body, false, {}, within);
    bool survivors = !outcome.timed_out && outcome.exit_codes[dying] == 3;
    for (std::uint32_t rank = 0; rank < world; ++rank)
      if (rank != dying && (!outcome.errors[rank].empty() || outcome.exit_codes[rank] != 0)) {
        std::cerr << "death of " << dying << ", rank " << rank << ": " << outcome.errors[rank] << '\n';
        survivors = false;
      }
    check(survivors, topology.name + ": the death of rank " + std::to_string(dying) + " fails every other rank");
    check(outcome.seconds < 10, topology.name + ": the death of rank " + std::to_string(dying) +
                                    " fails the group within seconds (" + std::to_string(outcome.seconds) + " s)");
    check(no_segments_left(outcome), topology.name + ": no segment left after the death of rank " +
                                         std::to_string(dying));
  }
  // A rank dies before the first round (its name still exists): a waiting
  // peer unlinks it.
  {
    const auto body = [](std::uint32_t rank, Collective& c) {
      if (rank == 1) ::_exit(3);
      failing_call({})(rank, c);
    };
    const auto outcome = run_group(topology, body, false, {}, within);
    check(!outcome.timed_out && outcome.exit_codes[1] == 3 && outcome.errors[0].empty() && outcome.errors[2].empty() &&
              outcome.errors[3].empty(),
          topology.name + ": a rank that dies before its first round fails the group: " + outcome.errors[0] +
              outcome.errors[2] + outcome.errors[3]);
    check(no_segments_left(outcome), topology.name + ": the dead rank's segment is unlinked by a peer");
  }
}

void identity_and_plan_refusals() {
  const auto within = std::chrono::seconds(30);
  // Rank 2 runs under another group identity: its peers cannot find its
  // segment (nor it theirs); every rank fails at connect or in its first call.
  {
    const auto outcome = run_group(
        m1, failing_call({}), false, {}, within, [](std::uint32_t rank, RankSetup& setup) {
          if (rank == 2) setup.group[0] ^= std::byte{1};
        });
    bool refused = !outcome.timed_out;
    bool named = false;
    for (std::uint32_t rank = 0; rank < world; ++rank) {
      named = named || outcome.errors[rank].find("not on this host") != std::string::npos;
      refused = refused && outcome.exit_codes[rank] == 0;
    }
    check(refused && named, "another group identity is refused (segment not found)");
    check(outcome.seconds < 20, "the identity mismatch fails within seconds");
  }
  // Rank 3 in socket mode, the others in shm mode: the hello differs.
  {
    const auto outcome = run_group(
        m1, failing_call({}), false, {}, within, [](std::uint32_t rank, RankSetup& setup) {
          if (rank == 3) setup.shm = false;
        });
    check(!outcome.timed_out && outcome.errors[3].find("transport differs") != std::string::npos,
          "a rank in socket mode refuses rank 0's shm hello: " + outcome.errors[3]);
  }
  // The follower check: a 0,1|2,3 plan over loopback links (every follower
  // on rank 0's host) is refused by ranks 2 and 3.
  {
    const auto outcome = run_group(
        m2, failing_call({}), false, {}, within,
        [](std::uint32_t, RankSetup& setup) { setup.check_follower_link = true; });
    check(!outcome.timed_out && outcome.errors[2].find("says otherwise") != std::string::npos &&
              outcome.errors[3].find("says otherwise") != std::string::npos && outcome.errors[1].empty(),
          "a plan that contradicts a follower's link is refused: " + outcome.errors[2]);
  }
  // A stale segment of an earlier run under rank 1's name (garbage, another
  // size) is replaced at start; mode 0600 while connecting.
  {
    const auto body = [](std::uint32_t rank, Collective& c) {
      struct stat status {};
      expect(::stat(("/dev/shm" + c.segment_name()).c_str(), &status) == 0 && (status.st_mode & 0777) == 0600,
             "segment mode is not 0600 (rank " + std::to_string(rank) + ")");
      std::vector<float> data(8, static_cast<float>(rank));
      expect(c.all_reduce_fp32(data.data(), data.data(), 8, stream_placeholder()) && data[0] == 6.0F, "reduce");
      expect(::stat(("/dev/shm" + c.segment_name()).c_str(), &status) != 0, "the name survives the first round");
    };
    const auto plant = [](const wire::Digest& group) {
      const auto path = segment_path(group, 1);
      const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
      if (fd >= 0) {
        // warn_unused_result ignores a void cast under _FORTIFY_SOURCE (gcc 13, Release): test the results.
        const bool planted = ::ftruncate(fd, 12345) == 0 && ::write(fd, "stale", 5) == 5;
        ::close(fd);
        return planted;
      }
      return false;
    };
    // run_group's identities follow its serial counter: a no-op group first
    // (connect and close without a call), then plant under serial + 1.
    const auto noop = run_group(m1, [](std::uint32_t, Collective&) {});
    check(all_passed(noop, "no-op group"), "a group without calls connects and closes");
    check(no_segments_left(noop), "a group without calls leaves no segment");
    std::uint32_t serial = 0;
    for (std::uint32_t candidate = 1; candidate < 100000 && serial == 0; ++candidate)
      if (group_identity(candidate) == noop.group) serial = candidate;
    const auto next = group_identity(serial + 1);
    check(serial != 0 && plant(next), "planted a stale segment");
    const auto outcome = run_group(m1, body);
    check(outcome.group == next, "the planted identity is the group's");
    check(all_passed(outcome, "stale"), "a stale segment of an earlier run is replaced; mode 0600; unlinked after the "
                                        "first round");
    check(no_segments_left(outcome), "no segment left after the stale run");
  }
}

// ---- Plans -------------------------------------------------------------------------
void plans() {
  const auto plan = [](std::array<std::uint32_t, world> hosts) { return tp::shm_plan_from_hosts(hosts); };
  const auto p1 = plan({0, 0, 0, 0}), p2 = plan({7, 7, 3, 3}), p3 = plan({0, 1, 1, 1});
  check(p1.single_host() && p1.co_located() && p1.describe() == "0,1,2,3" && p1.leader(0) && !p1.leader(2),
        "M = 1 plan");
  check(!p2.single_host() && p2.describe() == "0,1|2,3" && p2.leader(2) && p2.first(3) == 2 && p2.last(2) == 3 &&
            p2.size(3) == 2 && p2.same_host(2, 3) && !p2.same_host(1, 2),
        "M = 2 plan (labels normalized)");
  check(p3.describe() == "0|1,2,3" && p3.leader(1) && p3.size(0) == 1, "uneven plan");
  check(!plan({0, 1, 2, 3}).co_located(), "four hosts: nothing co-located");
  for (const auto& p : {p1, p2, p3})
    check(tp::ShmHostPlan::decode(p.code()) == p, "plan code round trip " + p.describe());
  check(!tp::ShmHostPlan::decode(0).has_value() && !tp::ShmHostPlan::decode(p2.code() | (std::uint64_t{5} << 20)),
        "garbage plan codes are refused");
  bool refused = false;
  try {
    static_cast<void>(plan({0, 1, 0, 1}));
  } catch (const std::exception& error) {
    refused = std::string(error.what()).find("contiguous") != std::string::npos;
  }
  check(refused, "a placement with non-contiguous hosts is refused");
  // From rank 0's links: loopback followers share rank 0's host; followers on
  // one other machine share its ring address.
  std::vector<tp::EndpointConfig> links{endpoint("127.0.0.1", "127.0.0.2", 19610),
                                        endpoint("10.0.0.1", "10.0.0.2", 19614),
                                        endpoint("10.0.0.1", "10.0.0.2", 19618)};
  check(tp::shm_plan_from_links(links).describe() == "0,1|2,3", "M = 2 plan from the launch recipe's links");
  links[1].endpoint.peer_ip = "127.0.0.3";
  links[2].endpoint.peer_ip = "127.0.0.4";
  check(tp::shm_plan_from_links(links).describe() == "0,1,2,3", "M = 1 plan from loopback links");
  links = {endpoint("10.0.0.1", "10.0.0.2", 1), endpoint("10.0.1.1", "10.0.1.2", 1), endpoint("10.0.2.1", "10.0.2.2", 1)};
  check(!tp::shm_plan_from_links(links).co_located(), "four Sparks: no co-located ranks");
  check(tp::shm_plan_admits_follower(p2, 1, endpoint("127.0.0.2", "127.0.0.1", 1)) &&
            tp::shm_plan_admits_follower(p2, 2, endpoint("10.0.0.2", "10.0.0.1", 1)) &&
            !tp::shm_plan_admits_follower(p2, 2, endpoint("127.0.0.3", "127.0.0.1", 1)) &&
            !tp::shm_plan_admits_follower(p1, 3, endpoint("10.0.0.2", "10.0.0.1", 1)),
        "a follower admits only a plan its own link agrees with");
  check(tp::collective_transport_from_environment("shm") == tp::CollectiveTransport::shm &&
            tp::collective_transport_from_environment("socket") == tp::CollectiveTransport::socket &&
            tp::collective_transport_name(tp::CollectiveTransport::shm) == "shm",
        "MIRAGE_V41_COLLECTIVE=shm");
  bool unknown = false;
  try {
    static_cast<void>(tp::collective_transport_from_environment("ipc"));
  } catch (const std::exception& error) {
    unknown = std::string(error.what()).find("shm") != std::string::npos;
  }
  check(unknown, "an unknown transport is refused (the message lists shm)");
}

// ---- Micro-benchmark -----------------------------------------------------------------
void bench(int iterations) {
  const std::array<std::size_t, 4> sizes{4096, 16384, 65536, 262144};
  std::cout << "per-call latency, host memory only (no GPU copies), " << iterations
            << " calls per size after warm-up; rank 0's median / p90 in microseconds\n";
  std::cout << "topology        op          4 KB            16 KB           64 KB           256 KB\n";
  for (const auto* topology : {&socket_tcp, &m1, &m2}) {
    for (const bool gather : {false, true}) {
      const Body body = [&, gather](std::uint32_t rank, Collective& c) {
        void* stream = stream_placeholder();
        std::ostringstream line;
        for (const auto bytes : sizes) {
          const std::size_t count = bytes / sizeof(float);
          std::vector<float> in(count, static_cast<float>(rank)), out(gather ? world * count : count);
          std::vector<double> micros;
          micros.reserve(static_cast<std::size_t>(iterations));
          for (int i = 0; i < iterations + iterations / 10 + 20; ++i) {
            const auto start = std::chrono::steady_clock::now();
            const bool ok = gather ? c.all_gather_fp32(in.data(), out.data(), count, stream)
                                   : c.all_reduce_fp32(in.data(), out.data(), count, stream);
            const auto end = std::chrono::steady_clock::now();
            expect(ok, "bench call failed");
            if (i >= iterations / 10 + 20) micros.push_back(std::chrono::duration<double, std::micro>(end - start).count());
          }
          std::sort(micros.begin(), micros.end());
          char cell[64];
          std::snprintf(cell, sizeof(cell), "%7.1f / %-7.1f ", micros[micros.size() / 2], micros[micros.size() * 9 / 10]);
          line << cell;
        }
        if (rank == 0) throw std::runtime_error("BENCH " + line.str());
      };
      const auto outcome = run_group(*topology, body, true, {}, std::chrono::seconds(600));
      const auto& report = outcome.errors[0];
      char head[64];
      std::snprintf(head, sizeof(head), "%-15s %-11s ", topology->name.c_str(), gather ? "all-gather" : "all-reduce");
      if (report.rfind("BENCH ", 0) == 0)
        std::cout << head << report.substr(6) << '\n';
      else
        check(false, "bench " + topology->name + ": " + report + outcome.errors[1]);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::string_view(argv[1]) == "--bench") {
    bench(argc >= 3 ? std::atoi(argv[2]) : 2000);
    return failures == 0 ? 0 : 1;
  }
  plans();
  for (const auto* topology : {&m1, &m2, &one_three, &three_one, &three_hosts}) reductions(*topology);
  for (const auto* topology : {&m1, &m2, &one_three, &three_hosts}) gathers_and_broadcasts(*topology);
  for (const auto* topology : {&m1, &m2}) failures_of(*topology);
  identity_and_plan_refusals();
  if (failures != 0) {
    std::cerr << failures << " shm collective check(s) failed\n";
    return 1;
  }
  std::cout << "shm collective (4 processes; plans 0,1,2,3 / 0,1|2,3 / 0|1,2,3 / 0,1,2|3 / 0|1,2|3): R4 FP32/BF16 bit-equal "
               "to the r4_fold reference (edge cases, in place, multi-chunk), exact all-gathers, side gathers, "
               "broadcasts from every root; shape disagreement, abort, rank death (follower and rank 0), identity "
               "and transport mismatch and a contradicting plan fail closed within seconds; segments 0600, stale "
               "replaced, none left after close, failure or death; host plans: passed\n";
  return 0;
}
