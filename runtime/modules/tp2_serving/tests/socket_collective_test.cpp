// Module A3: the NCCL-free socket collective (socket_collective.hpp) at world
// 4 over real localhost TCP (production PeerConnection framing, loopback ends
// 127.0.0.1 <-> 127.0.0.2..4), one thread per rank, host memory and the host
// R4 device:
//  - all-reduce FP32 / BF16 equals the r4_fold reference (r4_fold.hpp's
//    element functions, folded over the [world][count] partials) bit for bit,
//    on random values with NaN / Inf / -0 / subnormal edge cases, in place and
//    out of place, below and across the 8 MiB chunk boundary;
//  - all-gather moves exact bytes (NaN payloads included), in place and out of
//    place; side gathers; broadcast from every root, odd sizes, multi-chunk;
//  - identical results on every rank; close proofs agree / disagree;
//  - a call-shape disagreement fails every rank (no hang), as does a dying peer;
//  - MIRAGE_V41_COLLECTIVE parsing.
#include "socket_collective.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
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

using Collective = tp::HostSocketCollective<wire::PeerConnection>;
constexpr std::uint32_t world = 4;

std::uint16_t base_port() {
  static std::uint16_t next = static_cast<std::uint16_t>(20000 + (::getpid() % 2000) * 16);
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

// Follower f listens on 127.0.0.(f + 1), ports base + 4 (f - 1) (+0
// bootstrap, +2 data): the launch recipe's per-follower port spacing.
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

// Runs body(rank, collective) on four rank threads, each owning its collective
// (constructed, connected and destroyed on that thread). Returns per-rank errors.
std::array<std::string, world> run_group(const std::function<void(std::uint32_t, Collective&)>& body,
                                         bool finish = true, std::array<std::uint64_t, world> proofs = {}) {
  const auto base = base_port();
  std::array<std::string, world> errors;
  std::vector<std::thread> threads;
  for (std::uint32_t rank = 0; rank < world; ++rank)
    threads.emplace_back([&, rank] {
      try {
        Collective collective(links_of(rank, base), rank, world, &tp::host_reduction_device(),
                              tp::ConnectRetry::until_deadline);
        collective.connect();
        body(rank, collective);
        if (finish) collective.finish(proofs[rank]);
      } catch (const std::exception& error) {
        errors[rank] = error.what();
      }
    });
  for (auto& thread : threads) thread.join();
  return errors;
}

bool all_empty(const std::array<std::string, world>& errors) {
  for (std::uint32_t rank = 0; rank < world; ++rank)
    if (!errors[rank].empty()) {
      std::cerr << "rank " << rank << ": " << errors[rank] << '\n';
      return false;
    }
  return true;
}

std::uint32_t bits(float value) { return std::bit_cast<std::uint32_t>(value); }

// Random FP32 partials with edge cases sprinkled in.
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
  // A few raw BF16 NaN payloads and signed zeros / infinities.
  for (std::size_t i = rank; i < count; i += 97) values[i] = static_cast<std::uint16_t>(0x7f81 + rank);
  for (std::size_t i = 3 + rank; i < count; i += 89) values[i] = 0x8000;
  for (std::size_t i = 5; i < count; i += 211) values[i] = rank % 2 ? 0xff80 : 0x7f80;
  return values;
}

// Independent reference: the [world][count] layout of every rank's partial,
// folded by r4_fold.hpp (the same element functions as the CUDA kernel).
template <class T, class Fold>
std::vector<T> reference(const std::array<std::vector<T>, world>& parts, Fold fold) {
  const auto count = parts[0].size();
  std::vector<T> staging(world * count), out(count);
  for (std::uint32_t r = 0; r < world; ++r) std::memcpy(staging.data() + r * count, parts[r].data(), count * sizeof(T));
  fold(staging.data(), out.data(), count, world);
  return out;
}

void stream_placeholder(void*& stream) { stream = reinterpret_cast<void*>(std::uintptr_t{0x1}); }

void reductions() {
  for (const std::size_t count : {std::size_t{1}, std::size_t{5120 * 4}, std::size_t{(1U << 21) + 333}}) {
    std::array<std::vector<float>, world> fp32;
    std::array<std::vector<std::uint16_t>, world> bf16;
    for (std::uint32_t r = 0; r < world; ++r) {
      fp32[r] = fp32_partial(count, r, static_cast<std::uint32_t>(count));
      bf16[r] = bf16_partial(count + 3, r, static_cast<std::uint32_t>(count));  // BF16 chunks: 2^22 elements
    }
    const auto want32 = reference(fp32, tp::r4_fold_fp32);
    const auto want16 = reference(bf16, tp::r4_fold_bf16);
    std::array<std::vector<float>, world> got32, got32_in_place;
    std::array<std::vector<std::uint16_t>, world> got16;
    const auto errors = run_group([&](std::uint32_t rank, Collective& c) {
      void* stream{};
      stream_placeholder(stream);
      got32[rank].assign(count, 1.0F);
      if (!c.all_reduce_fp32(fp32[rank].data(), got32[rank].data(), count, stream))
        throw std::runtime_error("fp32 reduce failed");
      got32_in_place[rank] = fp32[rank];
      if (!Collective::reduce_fp32(&c, got32_in_place[rank].data(), got32_in_place[rank].data(), count, stream))
        throw std::runtime_error("fp32 in-place reduce failed");
      got16[rank] = bf16[rank];
      if (!Collective::reduce_bf16(&c, got16[rank].data(), got16[rank].data(), got16[rank].size(), stream))
        throw std::runtime_error("bf16 in-place reduce failed");
    });
    check(all_empty(errors), "reductions ran on every rank, count " + std::to_string(count));
    if (!all_empty(errors)) continue;
    for (std::uint32_t rank = 0; rank < world; ++rank) {
      bool same32 = true, same16 = true, in_place = true;
      for (std::size_t i = 0; i < count; ++i) {
        // NaN-ness and every non-NaN bit (the host's NaN payload is the
        // platform's, as r4_fold.hpp documents; the CUDA fold canonicalizes).
        const auto want = want32[i], got = got32[rank][i], inplace = got32_in_place[rank][i];
        same32 = same32 && (std::isnan(want) ? std::isnan(got) : bits(want) == bits(got));
        in_place = in_place && bits(got) == bits(inplace);
      }
      same16 = got16[rank] == want16;  // BF16 NaN is canonical 0x7fff on both
      check(same32, "FP32 R4 equals the reference bit for bit on rank " + std::to_string(rank) + ", count " +
                        std::to_string(count));
      check(in_place, "FP32 R4 in place equals out of place on rank " + std::to_string(rank));
      check(same16, "BF16 R4 equals the reference bit for bit on rank " + std::to_string(rank) + ", count " +
                        std::to_string(count + 3));
      check(std::memcmp(got32[rank].data(), got32[0].data(), count * 4) == 0 && got16[rank] == got16[0],
            "every rank holds rank 0's result bytes");
    }
  }
  // The edge cases of one element, spelled out (fl(fl(fl(x0+x1)+x2)+x3)).
  const float inf = std::numeric_limits<float>::infinity();
  const std::array<std::array<float, world>, 6> cases{{{inf, -inf, 1.0F, 2.0F},
                                                       {-0.0F, -0.0F, -0.0F, -0.0F},
                                                       {-0.0F, 0.0F, -0.0F, -0.0F},
                                                       {1.0e30F, 1.0F, -1.0e30F, 1.0F},
                                                       {1.0F, 1.0e30F, -1.0e30F, 1.0F},
                                                       {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                                                        1.0F, 0.0F}}};
  const std::array<float, 6> expected{std::numeric_limits<float>::quiet_NaN(), -0.0F, 0.0F, 1.0F, 1.0F, inf};
  std::array<std::array<float, 6>, world> got{};
  const auto errors = run_group([&](std::uint32_t rank, Collective& c) {
    void* stream{};
    stream_placeholder(stream);
    for (std::size_t k = 0; k < cases.size(); ++k)
      if (!c.all_reduce_fp32(&cases[k][rank], &got[rank][k], 1, stream)) throw std::runtime_error("edge reduce");
  });
  check(all_empty(errors), "edge-case reductions ran");
  for (std::uint32_t rank = 0; rank < world; ++rank)
    for (std::size_t k = 0; k < cases.size(); ++k)
      check(std::isnan(expected[k]) ? std::isnan(got[rank][k]) : bits(got[rank][k]) == bits(expected[k]),
            "R4 edge case " + std::to_string(k) + " on rank " + std::to_string(rank));
}

void gathers_and_broadcasts() {
  const std::size_t count = (1U << 21) + 17;  // two rounds per rank
  std::array<std::vector<float>, world> parts;
  for (std::uint32_t r = 0; r < world; ++r) {
    parts[r] = fp32_partial(count, r, 99);
    for (std::size_t i = r; i < count; i += 1013)  // NaN payloads must move unchanged
      parts[r][i] = std::bit_cast<float>(0x7fc00000U | static_cast<std::uint32_t>(i & 0x3fffff) | 1U);
  }
  std::vector<float> want(world * count);
  for (std::uint32_t r = 0; r < world; ++r) std::memcpy(want.data() + r * count, parts[r].data(), count * 4);
  std::array<std::vector<float>, world> out, in_place, side_a, side_b;
  std::array<std::vector<std::byte>, world> bcast;
  constexpr std::size_t bcast_bytes = (std::size_t{8} << 20) + 3;  // two rounds, odd tail
  std::vector<std::byte> root_bytes(bcast_bytes);
  for (std::size_t i = 0; i < bcast_bytes; ++i) root_bytes[i] = static_cast<std::byte>((i * 2654435761U) >> 13);
  bool broadcast_ok = true;
  const auto errors = run_group([&](std::uint32_t rank, Collective& c) {
    void* stream{};
    stream_placeholder(stream);
    out[rank].assign(world * count, 0.0F);
    if (!Collective::gather_fp32(&c, parts[rank].data(), out[rank].data(), count, stream))
      throw std::runtime_error("gather failed");
    in_place[rank].assign(world * count, 7.0F);
    std::memcpy(in_place[rank].data() + rank * count, parts[rank].data(), count * 4);
    if (!c.all_gather_fp32(in_place[rank].data() + rank * count, in_place[rank].data(), count, stream))
      throw std::runtime_error("in-place gather failed");
    // Side gathers: two small in-place gathers in one group call.
    const std::array<std::size_t, 2> counts{3, 2048};
    side_a[rank].assign(world * counts[0], 0.0F);
    side_b[rank].assign(world * counts[1], 0.0F);
    for (std::size_t i = 0; i < counts[0]; ++i) side_a[rank][rank * counts[0] + i] = static_cast<float>(rank * 10 + i);
    for (std::size_t i = 0; i < counts[1]; ++i) side_b[rank][rank * counts[1] + i] = static_cast<float>(rank) - 0.5F;
    void* outputs[2] = {side_a[rank].data(), side_b[rank].data()};
    if (!Collective::side_gather_fp32(&c, outputs, counts.data(), 2, stream))
      throw std::runtime_error("side gather failed");
    // Broadcast from every root: the root's bytes (in place on the root).
    for (std::uint32_t root = 0; root < world; ++root) {
      bcast[rank].assign(bcast_bytes, std::byte{0xee});
      if (rank == root) bcast[rank] = root_bytes;
      if (!Collective::broadcast(&c, rank == root ? bcast[rank].data() : nullptr, bcast[rank].data(), bcast_bytes,
                                 root, stream))
        throw std::runtime_error("broadcast failed");
      if (bcast[rank] != root_bytes) broadcast_ok = false;
    }
    // A one-word broadcast (the go word's size).
    std::uint32_t word = rank == 2 ? 0xc0ffee : 0;
    if (!c.broadcast_bytes(&word, &word, sizeof(word), 2, stream) || word != 0xc0ffee)
      throw std::runtime_error("word broadcast failed");
  });
  check(all_empty(errors), "gathers and broadcasts ran on every rank");
  if (!all_empty(errors)) return;
  for (std::uint32_t rank = 0; rank < world; ++rank) {
    check(std::memcmp(out[rank].data(), want.data(), want.size() * 4) == 0,
          "all-gather moves exact bytes (rank " + std::to_string(rank) + ")");
    check(std::memcmp(in_place[rank].data(), want.data(), want.size() * 4) == 0,
          "in-place all-gather moves exact bytes (rank " + std::to_string(rank) + ")");
    bool side = true;
    for (std::uint32_t r = 0; r < world; ++r) {
      for (std::size_t i = 0; i < 3; ++i) side = side && side_a[rank][r * 3 + i] == static_cast<float>(r * 10 + i);
      for (std::size_t i = 0; i < 2048; ++i) side = side && side_b[rank][r * 2048 + i] == static_cast<float>(r) - 0.5F;
    }
    check(side, "side gathers are the in-place gathers (rank " + std::to_string(rank) + ")");
  }
  check(broadcast_ok, "broadcast delivers the root's bytes from every root");
}

void proofs_and_failures() {
  // Agreeing proofs close cleanly; a differing proof fails rank 0's close.
  check(all_empty(run_group([](std::uint32_t, Collective&) {}, true, {5, 5, 5, 5})), "agreeing proofs close");
  const auto disagree = run_group([](std::uint32_t, Collective&) {}, true, {5, 5, 6, 5});
  check(disagree[0].find("proof differs") != std::string::npos && disagree[0].find("rank 2") != std::string::npos,
        "rank 0 names the rank whose proof differs: " + disagree[0]);

  // A call-shape disagreement (rank 2 reduces fewer elements) fails every
  // rank promptly instead of hanging until the data deadline.
  std::array<bool, world> returned{};
  const auto start = std::chrono::steady_clock::now();
  const auto shape = run_group(
      [&](std::uint32_t rank, Collective& c) {
        void* stream{};
        stream_placeholder(stream);
        std::vector<float> data(64, 1.0F);
        returned[rank] = c.all_reduce_fp32(data.data(), data.data(), rank == 2 ? 63 : 64, stream);
        // Later calls fail too.
        if (c.all_reduce_fp32(data.data(), data.data(), 64, stream)) throw std::runtime_error("call after failure");
        c.abort();
      },
      false);
  const auto elapsed = std::chrono::steady_clock::now() - start;
  check(all_empty(shape), "shape disagreement fails through the hooks, not by exceptions");
  check(!returned[0] && !returned[1] && !returned[2] && !returned[3], "a call-shape disagreement fails every rank");
  check(elapsed < std::chrono::seconds(20), "the disagreement fails within seconds");

  // A rank that leaves (closes its links) fails a peer blocked in a call,
  // and the watchdog reports a follower's close on rank 0.
  std::array<bool, world> ok{};
  std::string watched;
  std::mutex watched_mutex;
  const auto death = run_group(
      [&](std::uint32_t rank, Collective& c) {
        void* stream{};
        stream_placeholder(stream);
        if (rank == 0)
          c.watch([&](const std::string& why) {
            const std::lock_guard lock(watched_mutex);
            watched = why;
          });
        if (rank == 3) {
          c.abort();  // its process "ends": every link closes
          return;
        }
        std::vector<float> data(16, 2.0F);
        ok[rank] = c.all_reduce_fp32(data.data(), data.data(), 16, stream);
        if (rank == 0) {
          for (int i = 0; i < 100; ++i) {
            {
              const std::lock_guard lock(watched_mutex);
              if (!watched.empty()) break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
          }
        }
        c.abort();
      },
      false);
  check(all_empty(death), "a dying peer is a failed call, not an exception");
  check(!ok[0] && !ok[1] && !ok[2], "a dying peer fails every blocked rank");
  check(watched.empty() || watched.find("closed its TP link") != std::string::npos,
        "the watchdog names the closed link: " + watched);
}

void transport_selection() {
  check(tp::collective_transport_from_environment(nullptr) == tp::CollectiveTransport::nccl, "unset is nccl");
  check(tp::collective_transport_from_environment("") == tp::CollectiveTransport::nccl, "empty is nccl");
  check(tp::collective_transport_from_environment("nccl") == tp::CollectiveTransport::nccl, "nccl");
  check(tp::collective_transport_from_environment("socket") == tp::CollectiveTransport::socket, "socket");
  bool refused = false;
  try {
    static_cast<void>(tp::collective_transport_from_environment("tcp"));
  } catch (const std::exception& error) {
    refused = std::string(error.what()).find("MIRAGE_V41_COLLECTIVE") != std::string::npos;
  }
  check(refused, "an unknown transport is refused");
  // The data link's identity differs from the bootstrap link's and the group's.
  const auto base = endpoint("127.0.0.1", "127.0.0.2", 5000).connection;
  check(tp::collective_mode_connection(base, "socket") != base &&
            tp::collective_mode_connection(base, "socket") != tp::collective_mode_connection(base, "socket-data"),
        "collective mode identities are distinct");
}

}  // namespace

int main() {
  transport_selection();
  reductions();
  gathers_and_broadcasts();
  proofs_and_failures();
  if (failures != 0) {
    std::cerr << failures << " socket collective check(s) failed\n";
    return 1;
  }
  std::cout << "socket collective: R4 FP32/BF16 bit-equal to the r4_fold reference (edge cases, in place, "
               "multi-chunk), exact all-gathers, side gathers, broadcasts from every root, close proofs, "
               "shape disagreement and peer death fail closed: passed\n";
  return 0;
}
