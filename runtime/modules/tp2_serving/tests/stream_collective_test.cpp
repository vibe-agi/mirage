// Module S4: the stream-ordered mode of the NCCL-free TP collective
// (MIRAGE_V41_COLLECTIVE=stream; socket_collective.hpp + stream_protocol.hpp)
// at world 4, four forked processes per group: real POSIX shared memory, real
// localhost TCP with the production framing (bootstrap and the inter-host
// proxy rounds), and emulated streams (stream_emulation.hpp: a worker thread
// per stream runs the enqueued waits / writes / publish / consume in order,
// with random jitter, while the caller runs ahead: the host never waits per
// call). Host plans: M = 1 (0,1,2,3), M = 2 (0,1 | 2,3: the leaders' proxies),
// 0 | 1,2,3, 0,1,2 | 3 and 0 | 1,2 | 3.
//  - all-reduce FP32 / BF16 bit-equal to the r4_fold reference (NaN / Inf /
//    -0 / subnormal), in place and out of place, below and across the 1 MiB
//    slot; all-gathers exact (NaN payloads), in place; side gathers;
//    broadcasts from every root; everything enqueued before one sync;
//  - back-pressure: hundreds of rounds enqueued ahead on two streams per rank
//    (the 16-slot ring wraps many times while ranks drift), results exact;
//  - failure (every surviving rank's stream traps or its call fails, within
//    seconds, and NO output is ever written): a call-shape disagreement with
//    each rank as the odd one, an aborting rank, a rank process that dies
//    (follower, rank 0, before its first round), a rank that never arrives
//    (the stall timeout), a rank in shm mode (hello refused);
//  - segments: none left after close, failure or death.
#include "socket_collective.hpp"
#include "stream_emulation.hpp"

#if defined(__SANITIZE_ADDRESS__)
#include <sanitizer/lsan_interface.h>
#endif
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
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
void expect(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}

using Collective = tp::HostSocketCollective<wire::PeerConnection>;
constexpr std::uint32_t world = 4;

std::uint16_t base_port() {
  static std::uint16_t next = static_cast<std::uint16_t>(31000 + (::getpid() % 1400) * 16);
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

struct Topology final {
  std::string name;
  std::array<std::uint32_t, world> hosts;
};
const Topology m1{"stream 0,1,2,3", {0, 0, 0, 0}};
const Topology m2{"stream 0,1|2,3", {0, 0, 1, 1}};
const Topology one_three{"stream 0|1,2,3", {0, 1, 1, 1}};
const Topology three_one{"stream 0,1,2|3", {0, 0, 0, 1}};
const Topology three_hosts{"stream 0|1,2|3", {0, 1, 1, 2}};

wire::Digest group_identity(std::uint32_t serial) {
  wire::Digest digest{};
  const auto pid = static_cast<std::uint32_t>(::getpid());
  for (std::size_t i = 0; i < digest.size(); ++i)
    digest[i] = static_cast<std::byte>(((i < 4 ? pid >> (8 * i) : (serial + 7777) >> (8 * (i % 4))) + i) & 0xff);
  return digest;
}
bool segment_exists(const wire::Digest& group, std::uint32_t rank) {
  const auto key = endpoint("127.0.0.1", "127.0.0.2", 1).key;
  const auto deployment = endpoint("127.0.0.1", "127.0.0.2", 1).deployment;
  struct stat status {};
  const auto path = "/dev/shm" + tp::shm_detail::hex_name(tp::shm_segment_digest(key, deployment, group, world, rank));
  return ::stat(path.c_str(), &status) == 0;
}

struct RankSetup final {
  bool stream{true};
  std::chrono::milliseconds stall{0};
};
struct Outcome final {
  std::array<std::string, world> errors;
  std::array<int, world> exit_codes{};
  bool timed_out{};
  double seconds{};
  wire::Digest group{};
};
using Body = std::function<void(std::uint32_t, Collective&)>;
using Tweak = std::function<void(std::uint32_t, RankSetup&)>;

Outcome run_group(const Topology& topology, const Body& body, bool finish = true,
                  std::chrono::seconds timeout = std::chrono::seconds(120), const Tweak& tweak = {}) {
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
        RankSetup setup;
        if (tweak) tweak(rank, setup);
        tp::ShmCollectiveOptions options{outcome.group, std::nullopt, false};
        if (setup.stream) options.stream = &tp::host_stream_device();
        options.stall = setup.stall;
        if (rank == 0) options.plan = tp::shm_plan_from_hosts(topology.hosts);
        Collective collective(links_of(rank, base), rank, world, &tp::host_reduction_device(),
                              tp::ConnectRetry::until_deadline, std::move(options));
        collective.connect();
        body(rank, collective);
        if (finish) collective.finish(0);
      } catch (const std::exception& caught) {
        error = caught.what();
        if (error.empty()) error = "(empty error)";
      }
      if (!error.empty() && ::write(fds[1], error.data(), error.size()) < 0) error.clear();
      ::close(fds[1]);
      std::cout.flush();
      std::cerr.flush();
#if defined(__SANITIZE_ADDRESS__)
      __lsan_do_leak_check();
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

// ---- Bits ------------------------------------------------------------------------
void reductions(const Topology& topology) {
  const Body body = [](std::uint32_t rank, Collective& c) {
    tp::HostStream stream(rank + 1, 30);
    // Every call of every size is enqueued before the one synchronize.
    const std::array<std::size_t, 3> counts{1, 5120 * 4, (std::size_t{1} << 19) + 333};  // the last spans 3 slots
    std::vector<std::vector<float>> mine32, out32, in_place32, want32;
    std::vector<std::vector<std::uint16_t>> got16, want16;
    for (const auto count : counts) {
      const auto seed = static_cast<std::uint32_t>(count);
      want32.push_back(reference<float>(count, [&](std::uint32_t r) { return fp32_partial(count, r, seed); },
                                        tp::r4_fold_fp32));
      want16.push_back(reference<std::uint16_t>(
          count + 3, [&](std::uint32_t r) { return bf16_partial(count + 3, r, seed); }, tp::r4_fold_bf16));
      mine32.push_back(fp32_partial(count, rank, seed));
      out32.emplace_back(count, 1.0F);
      in_place32.push_back(mine32.back());
      got16.push_back(bf16_partial(count + 3, rank, seed));
    }
    for (std::size_t k = 0; k < counts.size(); ++k) {
      expect(c.all_reduce_fp32(mine32[k].data(), out32[k].data(), counts[k], &stream), "fp32 reduce enqueue failed");
      expect(Collective::reduce_fp32(&c, in_place32[k].data(), in_place32[k].data(), counts[k], &stream),
             "fp32 in-place reduce enqueue failed");
      expect(Collective::reduce_bf16(&c, got16[k].data(), got16[k].data(), got16[k].size(), &stream),
             "bf16 reduce enqueue failed");
    }
    const float inf = std::numeric_limits<float>::infinity();
    const std::array<std::array<float, world>, 6> cases{{{inf, -inf, 1.0F, 2.0F},
                                                         {-0.0F, -0.0F, -0.0F, -0.0F},
                                                         {-0.0F, 0.0F, -0.0F, -0.0F},
                                                         {1.0e30F, 1.0F, -1.0e30F, 1.0F},
                                                         {1.0F, 1.0e30F, -1.0e30F, 1.0F},
                                                         {std::numeric_limits<float>::max(),
                                                          std::numeric_limits<float>::max(), 1.0F, 0.0F}}};
    const std::array<float, 6> expected{std::numeric_limits<float>::quiet_NaN(), -0.0F, 0.0F, 1.0F, 1.0F, inf};
    std::array<float, 6> got{};
    for (std::size_t k = 0; k < cases.size(); ++k)
      expect(c.all_reduce_fp32(&cases[k][rank], &got[k], 1, &stream), "edge reduce enqueue failed");
    expect(stream.synchronize(), "the stream trapped or timed out");
    for (std::size_t k = 0; k < counts.size(); ++k) {
      for (std::size_t i = 0; i < counts[k]; ++i) {
        expect(std::isnan(want32[k][i]) ? std::isnan(out32[k][i]) : bits(want32[k][i]) == bits(out32[k][i]),
               "FP32 R4 differs from the reference at " + std::to_string(i) + " of " + std::to_string(counts[k]));
        expect(bits(out32[k][i]) == bits(in_place32[k][i]), "FP32 R4 in place differs from out of place");
      }
      expect(got16[k] == want16[k], "BF16 R4 differs from the reference, count " + std::to_string(counts[k] + 3));
    }
    for (std::size_t k = 0; k < cases.size(); ++k)
      expect(std::isnan(expected[k]) ? std::isnan(got[k]) : bits(got[k]) == bits(expected[k]),
             "R4 edge case " + std::to_string(k));
  };
  const auto outcome = run_group(topology, body);
  check(all_passed(outcome, "reductions " + topology.name),
        topology.name + ": R4 FP32/BF16 bit-equal to the r4_fold reference on every rank (enqueued ahead)");
  check(no_segments_left(outcome), topology.name + ": no segment left after close");
}

void gathers_and_broadcasts(const Topology& topology) {
  const Body body = [](std::uint32_t rank, Collective& c) {
    tp::HostStream stream(rank + 11, 30);
    const std::size_t count = (std::size_t{1} << 18) + 17;  // two slots per rank
    const auto make = [&](std::uint32_t r) {
      auto part = fp32_partial(count, r, 99);
      for (std::size_t i = r; i < count; i += 1013)
        part[i] = std::bit_cast<float>(0x7fc00000U | static_cast<std::uint32_t>(i & 0x3fffff) | 1U);
      return part;
    };
    std::vector<float> want(world * count);
    for (std::uint32_t r = 0; r < world; ++r) std::memcpy(want.data() + r * count, make(r).data(), count * 4);
    const auto mine = make(rank);
    std::vector<float> out(world * count, 0.0F);
    expect(Collective::gather_fp32(&c, mine.data(), out.data(), count, &stream), "gather failed");
    std::vector<float> in_place(world * count, 7.0F);
    std::memcpy(in_place.data() + rank * count, mine.data(), count * 4);
    expect(c.all_gather_fp32(in_place.data() + rank * count, in_place.data(), count, &stream), "in-place gather failed");
    std::vector<std::vector<float>> small_out, small_in;
    for (const std::size_t small : {std::size_t{1}, std::size_t{3}, std::size_t{1024}, std::size_t{4096}}) {
      small_in.emplace_back(small);
      for (std::size_t i = 0; i < small; ++i) small_in.back()[i] = static_cast<float>(rank * 100000 + i);
      small_out.emplace_back(world * small, 0.0F);
      expect(c.all_gather_fp32(small_in.back().data(), small_out.back().data(), small, &stream), "small gather failed");
    }
    const std::array<std::size_t, 2> counts{3, 2048};
    std::vector<float> side_a(world * counts[0], 0.0F), side_b(world * counts[1], 0.0F);
    for (std::size_t i = 0; i < counts[0]; ++i) side_a[rank * counts[0] + i] = static_cast<float>(rank * 10 + i);
    for (std::size_t i = 0; i < counts[1]; ++i) side_b[rank * counts[1] + i] = static_cast<float>(rank) - 0.5F;
    void* outputs[2] = {side_a.data(), side_b.data()};
    expect(Collective::side_gather_fp32(&c, outputs, counts.data(), 2, &stream), "side gather failed");
    std::vector<std::vector<std::byte>> buffers, roots;
    for (const std::size_t bytes : {(std::size_t{1} << 20) + 3, std::size_t{16384}}) {
      std::vector<std::byte> root_bytes(bytes);
      for (std::size_t i = 0; i < bytes; ++i) root_bytes[i] = static_cast<std::byte>((i * 2654435761U) >> 13);
      for (std::uint32_t root = 0; root < world; ++root) {
        buffers.emplace_back(bytes, std::byte{0xee});
        if (rank == root) buffers.back() = root_bytes;
        roots.push_back(root_bytes);
        expect(Collective::broadcast(&c, rank == root ? buffers.back().data() : nullptr, buffers.back().data(), bytes,
                                     root, &stream),
               "broadcast failed");
      }
    }
    std::array<std::uint32_t, world> words{};
    for (std::uint32_t root = 0; root < world; ++root) {
      words[root] = rank == root ? 0xc0ffee + root : 0;
      expect(c.broadcast_bytes(&words[root], &words[root], sizeof(std::uint32_t), root, &stream), "word broadcast");
    }
    expect(stream.synchronize(), "the stream trapped or timed out");
    expect(std::memcmp(out.data(), want.data(), want.size() * 4) == 0, "all-gather bytes differ");
    expect(std::memcmp(in_place.data(), want.data(), want.size() * 4) == 0, "in-place all-gather bytes differ");
    for (std::size_t k = 0; k < small_out.size(); ++k) {
      const auto small = small_in[k].size();
      for (std::uint32_t r = 0; r < world; ++r)
        for (std::size_t i = 0; i < small; ++i)
          expect(small_out[k][r * small + i] == static_cast<float>(r * 100000 + i), "small gather bytes differ");
    }
    for (std::uint32_t r = 0; r < world; ++r) {
      for (std::size_t i = 0; i < 3; ++i) expect(side_a[r * 3 + i] == static_cast<float>(r * 10 + i), "side gather a");
      for (std::size_t i = 0; i < 2048; ++i) expect(side_b[r * 2048 + i] == static_cast<float>(r) - 0.5F, "side gather b");
    }
    for (std::size_t k = 0; k < buffers.size(); ++k) expect(buffers[k] == roots[k], "broadcast " + std::to_string(k));
    for (std::uint32_t root = 0; root < world; ++root) expect(words[root] == 0xc0ffee + root, "word broadcast differs");
  };
  const auto outcome = run_group(topology, body);
  check(all_passed(outcome, "gathers " + topology.name),
        topology.name + ": exact all-gathers, side gathers and broadcasts from every root (enqueued ahead)");
  check(no_segments_left(outcome), topology.name + ": no segment left after close (gathers)");
}

// Hundreds of rounds ahead, two streams per rank: the ring wraps many times
// while the ranks' streams drift (jitter); every result exact.
void back_pressure(const Topology& topology) {
  const Body body = [](std::uint32_t rank, Collective& c) {
    tp::HostStream a(rank * 7 + 1, 200), b(rank * 7 + 2, 200);
    constexpr std::size_t calls = 400, n = 257;
    std::vector<std::vector<float>> outs(calls, std::vector<float>(n, -1.0F)), ins(calls, std::vector<float>(n));
    for (std::size_t k = 0; k < calls; ++k) {
      for (std::size_t i = 0; i < n; ++i) ins[k][i] = static_cast<float>((k + 1) * 1000 + rank * 10 + i % 7);
      expect(c.all_reduce_fp32(ins[k].data(), outs[k].data(), n, k % 3 == 0 ? &b : &a), "enqueue failed");
    }
    expect(a.synchronize() && b.synchronize(), "a stream trapped or timed out");
    for (std::size_t k = 0; k < calls; ++k)
      for (std::size_t i = 0; i < n; ++i) {
        const float x = static_cast<float>((k + 1) * 1000 + i % 7);
        const float want = ((x + (x + 10.0F)) + (x + 20.0F)) + (x + 30.0F);
        expect(outs[k][i] == want, "round " + std::to_string(k) + " element " + std::to_string(i) + " differs");
      }
  };
  const auto outcome = run_group(topology, body);
  check(all_passed(outcome, "back-pressure " + topology.name),
        topology.name + ": 400 calls enqueued ahead on two streams per rank (ring wrapped 25x), all exact");
}

// ---- Failures ----------------------------------------------------------------------
// A surviving rank: the call is enqueued (or refused), its stream traps (the
// consume kernel refused), the output keeps its sentinel (no data, ever),
// and a later call fails.
void fails_without_data(Collective& c, std::size_t count = 64) {
  tp::HostStream stream(3, 0);
  std::vector<float> data(64, 1.0F), out(64, -7.0F);
  const bool enqueued = c.all_reduce_fp32(data.data(), out.data(), count, &stream);
  const bool synced = stream.synchronize(std::chrono::seconds(15));
  expect(!stream.timed_out(), "the stream hung instead of failing");
  expect(!enqueued || !synced, "a call succeeded although the group failed");
  for (const float value : out) expect(value == -7.0F, "a failed round wrote output");
  tp::HostStream later(4, 0);
  const bool second = c.all_reduce_fp32(data.data(), out.data(), 64, &later);
  expect(!second || !later.synchronize(std::chrono::seconds(15)), "a call after the failure succeeded");
  for (const float value : out) expect(value == -7.0F, "a call after the failure wrote output");
  c.abort();
}

void failures_of(const Topology& topology) {
  const auto within = std::chrono::seconds(40);
  // A call-shape disagreement, each rank as the odd one.
  for (std::uint32_t odd = 0; odd < world; ++odd) {
    const auto outcome = run_group(
        topology, [odd](std::uint32_t rank, Collective& c) { fails_without_data(c, rank == odd ? 63 : 64); }, false,
        within);
    check(all_passed(outcome, "shape " + topology.name + " odd " + std::to_string(odd)),
          topology.name + ": a call-shape disagreement (rank " + std::to_string(odd) + ") fails every rank, no data");
    check(outcome.seconds < 20, topology.name + ": the disagreement fails within seconds (" +
                                    std::to_string(outcome.seconds) + " s)");
    check(no_segments_left(outcome), topology.name + ": no segment left after a failed call");
  }
  // A rank aborts (a local failure) while the others' streams wait for it.
  {
    const auto body = [](std::uint32_t rank, Collective& c) {
      if (rank == 3) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        c.abort();
        return;
      }
      fails_without_data(c);
    };
    const auto outcome = run_group(topology, body, false, within);
    check(all_passed(outcome, "abort " + topology.name), topology.name + ": an aborting rank fails every rank, no data");
    check(outcome.seconds < 20, topology.name + ": the abort fails the group within seconds");
  }
  // A rank process dies after one good round, while the others' streams wait
  // (follower 3, rank 0); and one dies before its first round (follower 1).
  for (const std::uint32_t dying : {3U, 0U, 1U}) {
    const bool early = dying == 1;
    const auto body = [dying, early](std::uint32_t rank, Collective& c) {
      if (!early) {
        tp::HostStream stream(9, 0);
        std::vector<float> data(16, 2.0F);
        expect(c.all_reduce_fp32(data.data(), data.data(), 16, &stream) && stream.synchronize() && data[0] == 8.0F,
               "first round failed");
      }
      if (rank == dying) {
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        ::_exit(3);
      }
      fails_without_data(c);
    };
    const auto outcome = run_group(topology, body, false, within);
    bool survivors = !outcome.timed_out && outcome.exit_codes[dying] == 3;
    for (std::uint32_t rank = 0; rank < world; ++rank)
      if (rank != dying && (!outcome.errors[rank].empty() || outcome.exit_codes[rank] != 0)) {
        std::cerr << "death of " << dying << ", rank " << rank << ": " << outcome.errors[rank] << '\n';
        survivors = false;
      }
    check(survivors, topology.name + ": the death of rank " + std::to_string(dying) +
                         (early ? " before its first round" : "") + " fails every other rank, no data");
    check(outcome.seconds < 20, topology.name + ": the death of rank " + std::to_string(dying) +
                                    " fails the group within seconds (" + std::to_string(outcome.seconds) + " s)");
    check(no_segments_left(outcome), topology.name + ": no segment left after the death of rank " +
                                         std::to_string(dying));
  }
  // A live rank that never arrives: the stall timeout (1.5 s here) fails the
  // others; the late rank then fails too.
  {
    const auto body = [](std::uint32_t rank, Collective& c) {
      if (rank == 2) std::this_thread::sleep_for(std::chrono::seconds(4));
      fails_without_data(c);
    };
    const auto outcome = run_group(topology, body, false, within,
                                   [](std::uint32_t, RankSetup& setup) { setup.stall = std::chrono::milliseconds(1500); });
    check(all_passed(outcome, "stall " + topology.name),
          topology.name + ": a rank that never arrives fails every rank after the stall timeout, no data");
    check(outcome.seconds < 25, topology.name + ": the stall fails the group in time");
  }
}

void refusals() {
  const auto within = std::chrono::seconds(30);
  // Rank 3 in shm mode, the others in stream mode: the hello differs.
  const auto outcome = run_group(
      m1, [](std::uint32_t, Collective& c) { fails_without_data(c); }, false, within,
      [](std::uint32_t rank, RankSetup& setup) { setup.stream = rank != 3; });
  check(!outcome.timed_out && outcome.errors[3].find("transport differs") != std::string::npos,
        "a rank in shm mode refuses rank 0's stream hello: " + outcome.errors[3]);
  check(tp::collective_transport_from_environment("stream") == tp::CollectiveTransport::stream &&
            tp::collective_transport_name(tp::CollectiveTransport::stream) == "stream",
        "MIRAGE_V41_COLLECTIVE=stream");
  bool unknown = false;
  try {
    static_cast<void>(tp::collective_transport_from_environment("streams"));
  } catch (const std::exception& error) {
    unknown = std::string(error.what()).find("stream") != std::string::npos;
  }
  check(unknown, "an unknown transport is refused (the message lists stream)");
  // A group without calls connects and closes.
  const auto noop = run_group(m2, [](std::uint32_t, Collective&) {});
  check(all_passed(noop, "no-op group"), "a stream group without calls connects and closes");
  check(no_segments_left(noop), "a stream group without calls leaves no segment");
}

}  // namespace

int main() {
  refusals();
  for (const auto* topology : {&m1, &m2, &one_three, &three_one, &three_hosts}) reductions(*topology);
  for (const auto* topology : {&m1, &m2, &three_hosts}) gathers_and_broadcasts(*topology);
  for (const auto* topology : {&m1, &m2, &one_three}) back_pressure(*topology);
  for (const auto* topology : {&m1, &m2}) failures_of(*topology);
  if (failures != 0) {
    std::cerr << failures << " stream collective check(s) failed\n";
    return 1;
  }
  std::cout << "stream collective (4 processes, emulated streams; plans 0,1,2,3 / 0,1|2,3 / 0|1,2,3 / 0,1,2|3 / "
               "0|1,2|3): R4 FP32/BF16 bit-equal to the r4_fold reference, exact gathers / side gathers / broadcasts, "
               "all enqueued ahead; 400 calls on two streams through the 16-slot ring; shape disagreement (each rank), "
               "abort, rank death (follower, rank 0, before the first round) and a stalled rank fail every rank "
               "within seconds with no output written; no segment left: passed\n";
  return 0;
}
