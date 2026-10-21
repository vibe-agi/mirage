// N-rank (world 4) control plane and collectives, host only:
//  - tp_world admits 2 and 4; star_links / star_connection identities;
//  - the production SpmdCollective at world 4 over real localhost TCP links
//    (CPU NCCL interface from tests/fake_nccl): bootstrap identities, close
//    proofs (agreement and the disagreeing rank named), a follower's death
//    failing rank 0's watchdog and, through rank 0's abort, every follower's;
//    R4 chunking against the staging, world 2 keeping the NCCL all-reduce;
//  - HostLoopbackCollective at world 4: R4 FP32/BF16 against a host fold,
//    rank-order all-gather, broadcast, shape disagreement;
//  - SessionStar with three followers over localhost TCP: a resident session
//    (hello to every follower, runs, combined health, close), a hello
//    disagreement, and one follower dying -> every rank fails.
#include "loopback_collective.hpp"
#include "session_replica.hpp"
#include "spmd_collective.hpp"
#include "tp_world.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace mirage::tp2_serving {
struct SessionLinkTestAccess {
  static std::unique_ptr<SessionLink> attach(const EndpointConfig& config, std::uint32_t rank, int fd) {
    return std::unique_ptr<SessionLink>(new SessionLink(config, rank, fd));
  }
};
}  // namespace mirage::tp2_serving

namespace {
namespace tp = mirage::tp2_serving;
namespace wire = mirage::expert_transport;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

std::atomic<int> failures{0};
void check(bool ok, const std::string& what) {
  if (ok) return;
  ++failures;
  std::fprintf(stderr, "FAILED: %s\n", what.c_str());
}
template <class Function>
std::string error_of(Function&& function) {
  try {
    function();
  } catch (const std::exception& error) {
    return error.what();
  }
  return {};
}
bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// ---- tp_world and star identities -------------------------------------------
void world_configuration() {
  ::unsetenv("MIRAGE_V41_TP_WORLD");
  check(tp::configured_tp_world() == 2, "unset world defaults to 2");
  for (const char* admitted : {"2", "4"}) {
    ::setenv("MIRAGE_V41_TP_WORLD", admitted, 1);
    const auto world = tp::configured_tp_world();
    check(error_of([&] { tp::require_admitted_tp_world(world); }).empty(),
          std::string("world ") + admitted + " admitted");
  }
  ::setenv("MIRAGE_V41_TP_WORLD", "6", 1);
  const auto six = tp::configured_tp_world();
  const auto rejected = error_of([&] { tp::require_admitted_tp_world(six); });
  check(contains(rejected, "MIRAGE_V41_TP_WORLD=6") && contains(rejected, "2 or 4"),
        "world 6 is rejected with a clear message: " + rejected);
  for (const char* odd : {"3", "0", "1", "66", "4x"}) {
    ::setenv("MIRAGE_V41_TP_WORLD", odd, 1);
    check(contains(error_of([] { static_cast<void>(tp::configured_tp_world()); }), "even integer"),
          std::string("world ") + odd + " fails even-only validation");
  }
  ::unsetenv("MIRAGE_V41_TP_WORLD");
  check(!tp::admitted_tp_world(8) && !tp::admitted_tp_world(3), "only 2 and 4 are admitted");
}

tp::EndpointConfig endpoint(std::uint16_t port) {
  tp::EndpointConfig result{{"127.0.0.1", "127.0.0.1", port}};
  result.key.fill(std::byte{0x31});
  result.deployment.fill(std::byte{0x42});
  result.connection.fill(std::byte{0x53});
  return result;
}

void star_identities() {
  const auto base = endpoint(5000);
  // World 2: the pair's identity is unchanged on both ranks.
  check(tp::star_links({base}, 2, 0)[0].connection == base.connection &&
            tp::star_links({base}, 2, 1)[0].connection == base.connection,
        "world 2 keeps the pair connection identity");
  // World 4: rank 0's link f - 1 and follower f derive the same, distinct identity.
  const auto leader = tp::star_links({base, endpoint(5002), endpoint(5004)}, 4, 0);
  for (std::uint32_t follower = 1; follower < 4; ++follower) {
    const auto own = tp::star_links({endpoint(static_cast<std::uint16_t>(5000 + 2 * (follower - 1)))}, 4, follower);
    check(own[0].connection == leader[follower - 1].connection,
          "follower " + std::to_string(follower) + " derives rank 0's link identity");
    check(leader[follower - 1].connection != base.connection, "world 4 link identity is derived");
  }
  check(leader[0].connection != leader[1].connection && leader[1].connection != leader[2].connection,
        "every follower link has its own identity");
  check(tp::star_connection(base.connection, 4, 1) != tp::star_connection(base.connection, 2, 1),
        "the identity binds the world");
  check(!error_of([&] { static_cast<void>(tp::star_links({base}, 4, 0)); }).empty() &&
            !error_of([&] { static_cast<void>(tp::star_links({base, base}, 4, 2)); }).empty(),
        "star_links requires world - 1 endpoints on rank 0 and one on a follower");
  // --cluster lists.
  const auto lists = error_of([] {
    static_cast<void>(tp::cluster_endpoints("10.0.0.1,10.0.1.1", "10.0.0.2", "6000,6002", "/nonexistent",
                                            std::string(64, 'a').c_str(), std::string(64, 'b').c_str()));
  });
  check(contains(lists, "lists differ in length"), "cluster lists of unequal length are rejected: " + lists);
}

// ---- localhost TCP pairs ------------------------------------------------------
struct TcpPair {
  int client{-1}, server{-1};
  std::uint16_t port{};
  TcpPair() {
    const int listener = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t size = sizeof(address);
    if (listener < 0 || ::bind(listener, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0 ||
        ::listen(listener, 1) != 0 || ::getsockname(listener, reinterpret_cast<sockaddr*>(&address), &size) != 0)
      throw std::runtime_error("localhost listener failed");
    port = ntohs(address.sin_port);
    client = ::socket(AF_INET, SOCK_STREAM, 0);
    if (client < 0 || ::connect(client, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0)
      throw std::runtime_error("localhost connect failed");
    server = ::accept(listener, nullptr, nullptr);
    ::close(listener);
    if (server < 0 || !wire::prepare_socket(client) || !wire::prepare_socket(server))
      throw std::runtime_error("localhost accept failed");
  }
  ~TcpPair() {
    ::close(client);
    ::close(server);
  }
  TcpPair(const TcpPair&) = delete;
  TcpPair& operator=(const TcpPair&) = delete;
};

// The collective's Peer: production framing on a fixture-owned TCP socket,
// chosen by the link's port (server = the follower's end). close() shuts the
// socket down (what process exit does to the peer).
struct TcpPeer {
  static inline std::mutex mutex;
  static inline std::map<std::uint16_t, TcpPair*> pairs;
  int socket{-1};
  bool closed{};
  TcpPeer(bool server, const wire::PeerEndpoint& at, wire::Deadline, const std::atomic_bool&) {
    const std::lock_guard lock(mutex);
    auto* pair = pairs.at(at.port);
    socket = server ? pair->server : pair->client;
  }
  ~TcpPeer() { close(); }
  TcpPeer(const TcpPeer&) = delete;
  TcpPeer& operator=(const TcpPeer&) = delete;
  [[nodiscard]] int fd() const noexcept { return socket; }
  void close() noexcept {
    if (!closed) ::shutdown(socket, SHUT_RDWR);
    closed = true;
  }
};
using Collective = tp::SpmdCollective<TcpPeer>;

struct Star4 {
  std::vector<std::unique_ptr<TcpPair>> pairs;
  std::vector<tp::EndpointConfig> base;
  Star4() {
    for (int follower = 0; follower < 3; ++follower) {
      pairs.push_back(std::make_unique<TcpPair>());
      base.push_back(endpoint(pairs.back()->port));
      const std::lock_guard lock(TcpPeer::mutex);
      TcpPeer::pairs[pairs.back()->port] = pairs.back().get();
    }
  }
  [[nodiscard]] std::vector<tp::EndpointConfig> links(std::uint32_t rank) const {
    return rank == 0 ? tp::star_links(base, 4, 0) : tp::star_links({base[rank - 1]}, 4, rank);
  }
};

// Runs `body(rank)` on four threads, each with its own collective.
template <class Body>
std::vector<std::string> four_ranks(const Star4& star, bool side, Body&& body) {
  std::vector<std::string> errors(4);
  std::vector<std::thread> threads;
  for (std::uint32_t rank = 0; rank < 4; ++rank)
    threads.emplace_back([&, rank] {
      try {
        Collective collective(star.links(rank), rank, 4, side, &tp::host_reduction_device());
        body(rank, collective);
      } catch (const std::exception& error) {
        errors[rank] = error.what();
      }
    });
  for (auto& thread : threads) thread.join();
  return errors;
}

void spmd_bootstrap_and_proofs() {
  spmd_test_nccl::reset();
  Star4 star;
  std::vector<std::vector<spmd_test_nccl::Gather>> gathers(4);
  std::vector<float> data(3 * (tp::spmd_reduce_chunk_bytes / 4) + 5, 1.0F);
  const auto errors = four_ranks(star, true, [&](std::uint32_t rank, Collective& collective) {
    check(collective.world() == 4 && collective.rank() == rank && collective.side() &&
              collective.staging_bytes() == 4 * tp::spmd_reduce_chunk_bytes,
          "rank " + std::to_string(rank) + " collective shape");
    if (rank == 1) {
      // R4 in place: one all-gather per 8 MiB chunk into the same staging.
      std::vector<float> local(data);
      int stream{};
      spmd_test_nccl::gathers.clear();
      check(collective.all_reduce_fp32(local.data(), local.data(), local.size(), &stream),
            "world 4 FP32 R4 call");
      std::vector<std::uint16_t> bf16(tp::spmd_reduce_chunk_bytes / 2 + 1);
      check(collective.all_reduce_bf16(bf16.data(), bf16.data(), bf16.size(), &stream),
            "world 4 BF16 R4 call");
      // Partially overlapping out-of-place buffers are refused.
      check(!collective.all_reduce_fp32(local.data(), local.data() + 1, 16, &stream),
            "overlapping R4 buffers are refused");
      gathers[rank] = spmd_test_nccl::gathers;
    }
    collective.finish(42);
  });
  for (std::uint32_t rank = 0; rank < 4; ++rank)
    check(errors[rank].empty(), "bootstrap rank " + std::to_string(rank) + ": " + errors[rank]);
  // Every rank initialized both communicators at world 4 with rank 0's identities.
  check(spmd_test_nccl::inits.size() == 8, "eight communicator inits");
  std::map<int, int> ranks;
  for (const auto& init : spmd_test_nccl::inits) {
    check(init.world == 4, "init world 4");
    ++ranks[init.rank];
  }
  check(ranks.size() == 4 && ranks[0] == 2 && ranks[3] == 2, "every rank inits main and side");
  std::map<std::string, int> ids;
  for (const auto& init : spmd_test_nccl::inits) ++ids[std::string(init.id.internal, sizeof(init.id.internal))];
  check(ids.size() == 2 && ids.begin()->second == 4, "two identities (main, side), each shared by all ranks");
  const auto& calls = gathers[1];
  const std::size_t fp32_step = tp::spmd_reduce_chunk_bytes / 4, bf16_step = tp::spmd_reduce_chunk_bytes / 2;
  check(calls.size() == 6, "R4 chunk count: 4 FP32 + 2 BF16 (got " + std::to_string(calls.size()) + ")");
  if (calls.size() == 6) {
    check(calls[0].count == fp32_step && calls[3].count == 5 && calls[0].type == ncclFloat32 &&
              calls[4].count == bf16_step && calls[5].count == 1 && calls[4].type == ncclBfloat16,
          "R4 chunks are 8 MiB per rank");
    check(calls[0].output == calls[3].output && calls[0].output == calls[5].output,
          "every chunk all-gathers into the one staging");
    check(static_cast<const float*>(calls[1].input) == static_cast<const float*>(calls[0].input) + fp32_step,
          "chunk inputs advance by the chunk");
  }
}

void spmd_world2_keeps_all_reduce() {
  spmd_test_nccl::reset();
  TcpPair pair;
  {
    const std::lock_guard lock(TcpPeer::mutex);
    TcpPeer::pairs[pair.port] = &pair;
  }
  std::string follower_error;
  std::thread follower([&] {
    try {
      Collective collective(endpoint(pair.port), 1, false);
      collective.finish(9);
    } catch (const std::exception& error) { follower_error = error.what(); }
  });
  Collective collective(endpoint(pair.port), 0, false);
  std::vector<float> data(64);
  int stream{};
  spmd_test_nccl::gathers.clear();
  check(collective.all_reduce_fp32(data.data(), data.data(), data.size(), &stream) &&
            spmd_test_nccl::gathers.empty() && collective.staging_bytes() == 0,
        "world 2 reduces with the NCCL all-reduce, no staging");
  collective.finish(9);
  follower.join();
  check(follower_error.empty(), "world 2 follower: " + follower_error);
}

void spmd_proof_disagreement() {
  spmd_test_nccl::reset();
  Star4 star;
  const auto errors = four_ranks(star, false, [](std::uint32_t rank, Collective& collective) {
    collective.finish(rank == 2 ? 7 : 42);
  });
  check(contains(errors[0], "rank 2") && contains(errors[0], "proof differs"),
        "rank 0 names the disagreeing rank: " + errors[0]);
  check(contains(errors[2], "leader proof differs"), "rank 2 sees rank 0's proof differ: " + errors[2]);
  check(errors[1].empty() && errors[3].empty(), "agreeing followers close: " + errors[1] + errors[3]);
}

void spmd_wrong_link_identity() {
  spmd_test_nccl::reset();
  Star4 star;
  std::vector<std::string> errors(4);
  std::vector<std::thread> threads;
  for (std::uint32_t rank = 0; rank < 4; ++rank)
    threads.emplace_back([&, rank] {
      try {
        auto links = star.links(rank);
        // Follower 2 uses follower 1's identity on its own link.
        if (rank == 2) links[0].connection = star.links(1)[0].connection;
        Collective collective(links, rank, 4, false, &tp::host_reduction_device());
        collective.finish(1);
      } catch (const std::exception& error) {
        errors[rank] = error.what();
      }
    });
  for (auto& thread : threads) thread.join();
  check(contains(errors[2], "identity differs"), "a frame of another link does not authenticate: " + errors[2]);
  check(!errors[0].empty(), "rank 0 fails with the follower: " + errors[0]);
}

void spmd_follower_death() {
  spmd_test_nccl::reset();
  Star4 star;
  std::array<std::atomic_bool, 4> failed{};
  std::array<std::string, 4> reasons;
  std::atomic<int> constructed{0};
  std::atomic_bool release{false};
  std::vector<std::thread> threads;
  for (std::uint32_t rank = 0; rank < 4; ++rank)
    threads.emplace_back([&, rank] {
      try {
        Collective collective(star.links(rank), rank, 4, false, &tp::host_reduction_device());
        collective.watch([&, rank](const std::string& why) { reasons[rank] = why; failed[rank] = true; }, 5ms);
        ++constructed;
        if (rank == 3) {
          while (constructed.load() < 4) std::this_thread::sleep_for(1ms);
          return;  // rank 3's process ends: its link closes
        }
        const auto until = Clock::now() + 5s;
        while (!failed[rank] && Clock::now() < until) std::this_thread::sleep_for(1ms);
        // The fail-stop path of the owner: abort (rank 0's links close, as its exit would).
        collective.abort();
        while (!release) std::this_thread::sleep_for(1ms);
      } catch (const std::exception& error) {
        reasons[rank] = error.what();
      }
    });
  const auto until = Clock::now() + 10s;
  while (!(failed[0] && failed[1] && failed[2]) && Clock::now() < until) std::this_thread::sleep_for(1ms);
  release = true;
  for (auto& thread : threads) thread.join();
  check(failed[0] && contains(reasons[0], "rank 3 closed"), "rank 0 detects rank 3's death: " + reasons[0]);
  check(failed[1] && failed[2] && contains(reasons[1], "rank 0 closed") && contains(reasons[2], "rank 0 closed"),
        "every follower fails after rank 0: " + reasons[1] + " / " + reasons[2]);
}

// ---- loopback at world 4 ------------------------------------------------------
void loopback_world4() {
  check(contains(error_of([] { tp::HostLoopbackCollective bad(3); }), "world 2 or 4"),
        "loopback rejects world 3");
  tp::HostLoopbackCollective collective(4);
  constexpr std::size_t count = 4099;
  std::vector<std::vector<float>> partials(4, std::vector<float>(count));
  std::vector<std::vector<std::uint16_t>> bf16(4, std::vector<std::uint16_t>(count));
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> value(-1.0F, 1.0F);
  std::uniform_int_distribution<int> exponent(-10, 10);
  for (auto& rank : partials)
    for (auto& x : rank) x = std::ldexp(value(rng), exponent(rng));
  partials[0][0] = 1.0e8F; partials[1][0] = 1.0F; partials[2][0] = -1.0e8F; partials[3][0] = 1.0F;
  partials[0][1] = -0.0F; partials[1][1] = -0.0F; partials[2][1] = -0.0F; partials[3][1] = -0.0F;
  partials[2][2] = std::numeric_limits<float>::infinity();
  for (std::size_t r = 0; r < 4; ++r)
    for (std::size_t i = 0; i < count; ++i) bf16[r][i] = tp::float_to_bf16_rn(partials[r][i]);
  // Host reference fold in rank order.
  std::vector<float> want(count);
  std::vector<std::uint16_t> want16(count);
  for (std::size_t i = 0; i < count; ++i) {
    want[i] = ((partials[0][i] + partials[1][i]) + partials[2][i]) + partials[3][i];
    float acc = tp::bf16_to_float(bf16[0][i]);
    std::uint16_t acc16 = bf16[0][i];
    for (std::size_t r = 1; r < 4; ++r) {
      acc = tp::bf16_to_float(acc16) + tp::bf16_to_float(bf16[r][i]);
      acc16 = tp::float_to_bf16_rn(acc);
    }
    want16[i] = acc16;
  }
  check(want[0] == 1.0F && std::signbit(want[1]), "reference fold is order-sensitive and keeps -0");
  std::vector<std::string> errors(4);
  std::vector<std::thread> threads;
  for (std::uint32_t rank = 0; rank < 4; ++rank)
    threads.emplace_back([&, rank] {
      int stream{};
      auto& handle = collective.handle(rank);
      auto reduced = partials[rank];
      auto reduced16 = bf16[rank];
      std::vector<float> gathered(4 * 3);
      const std::array<float, 3> mine{float(rank), float(rank) + 0.5F, -float(rank)};
      std::vector<std::uint8_t> rows(10, static_cast<std::uint8_t>(rank == 2 ? 0xab : 0));
      const bool ok =
          tp::HostLoopbackCollective::all_reduce_fp32(&handle, reduced.data(), reduced.data(), count, &stream) &&
          tp::HostLoopbackCollective::all_reduce_bf16(&handle, reduced16.data(), reduced16.data(), count, &stream) &&
          tp::HostLoopbackCollective::all_gather_fp32(&handle, mine.data(), gathered.data(), 3, &stream) &&
          tp::HostLoopbackCollective::broadcast(&handle, rank == 2 ? rows.data() : nullptr, rows.data(),
                                                rows.size(), 2, &stream);
      if (!ok) { errors[rank] = "a collective failed"; return; }
      std::size_t bad = 0;
      for (std::size_t i = 0; i < count; ++i) {
        std::uint32_t a, b;
        std::memcpy(&a, &reduced[i], 4);
        std::memcpy(&b, &want[i], 4);
        bad += a != b || reduced16[i] != want16[i];
      }
      for (std::uint32_t r = 0; r < 4; ++r)
        bad += gathered[3 * r] != float(r) || gathered[3 * r + 1] != float(r) + 0.5F;
      for (const auto byte : rows) bad += byte != 0xab;
      if (bad) errors[rank] = std::to_string(bad) + " mismatches";
    });
  for (auto& thread : threads) thread.join();
  for (std::uint32_t rank = 0; rank < 4; ++rank)
    check(errors[rank].empty(), "loopback world 4 rank " + std::to_string(rank) + ": " + errors[rank]);
  check(collective.calls() == 16, "four collectives on each of four ranks");
  // A rank calling a different collective aborts every rank.
  std::vector<bool> results(4);
  threads.clear();
  for (std::uint32_t rank = 0; rank < 4; ++rank)
    threads.emplace_back([&, rank] {
      int stream{};
      std::vector<float> x(8, 1.0F);
      results[rank] = rank == 3 ? tp::HostLoopbackCollective::all_reduce_fp32(&collective.handle(rank), x.data(),
                                                                               x.data(), 7, &stream)
                                : tp::HostLoopbackCollective::all_reduce_fp32(&collective.handle(rank), x.data(),
                                                                               x.data(), 8, &stream);
    });
  for (auto& thread : threads) thread.join();
  check(!results[0] && !results[1] && !results[2] && !results[3], "shape disagreement fails every rank");
}

// ---- SessionStar with three followers over localhost TCP -----------------------
struct BankStates {
  enum class Kind { periodic };
  std::vector<std::uint64_t> positions, generations;
  explicit BankStates(std::size_t count = 2) : positions(count), generations(count, (1ULL << 63) + 7) {}
  std::size_t selected{};
  std::size_t active() const { return selected; }
  std::size_t slot_count() const { return positions.size(); }
  std::uint64_t capacity(std::size_t) const { return 100; }
  bool lost(std::size_t) const { return false; }
  std::uint64_t best(std::size_t, std::uint64_t) const { return 0; }
  std::size_t checkpoint_limit(std::size_t) const { return 0; }
  std::optional<Kind> wanted(std::uint64_t) const { return std::nullopt; }
  std::uint64_t next_boundary(std::uint64_t, std::uint64_t to) const { return to; }
  void checkpoint(Kind) {}
  void select(std::size_t slot) { selected = slot; }
  void reset(std::size_t slot, bool) { selected = slot; positions[slot] = 0; ++generations[slot]; }
  void restore(std::uint64_t) { reset(selected, false); }
  void fork(std::size_t target, std::size_t, std::uint64_t) { reset(target, false); }
};
tp::ReplicaHooks bank_hooks(BankStates& states, std::size_t max_run_tokens = 1,
                            std::function<void()> on_step = {}) {
  tp::ReplicaHooks result;
  result.position = [&] { return states.positions[states.active()]; };
  result.poisoned = [] { return false; };
  result.max_run_tokens = max_run_tokens;
  result.chunk = [&](std::span<const std::int64_t> tokens) { states.positions[states.active()] += tokens.size(); };
  result.state_snapshot = [&](std::size_t slot) {
    return tp::ReplicaStateSnapshot{states.generations[slot], states.positions[slot], states.capacity(slot)};
  };
  result.step = [&states, on_step](std::int64_t token, bool want) {
    if (on_step) on_step();
    ++states.positions[states.active()];
    return want ? token + 1 : -1;
  };
  return result;
}

struct TcpStar {
  std::vector<std::unique_ptr<TcpPair>> pairs;
  std::vector<tp::EndpointConfig> links;  // rank 0's view (derived identities)
  TcpStar() {
    std::vector<tp::EndpointConfig> base;
    for (int follower = 0; follower < 3; ++follower) {
      pairs.push_back(std::make_unique<TcpPair>());
      base.push_back(endpoint(static_cast<std::uint16_t>(pairs.back()->port - 1)));
    }
    links = tp::star_links(base, 4, 0);
  }
  std::unique_ptr<tp::SessionStar> leader() const {
    std::vector<std::unique_ptr<tp::SessionLink>> ends;
    for (std::size_t f = 0; f < 3; ++f) ends.push_back(tp::SessionLinkTestAccess::attach(links[f], 0, pairs[f]->client));
    return std::make_unique<tp::SessionStar>(std::move(ends));
  }
  // Follower f + 1's own link (same derived identity on its side).
  std::unique_ptr<tp::SessionLink> follower(std::size_t f) const {
    auto own = links[f];
    return tp::SessionLinkTestAccess::attach(own, static_cast<std::uint32_t>(f + 1), pairs[f]->server);
  }
};

void star_session() {
  TcpStar star;
  BankStates leader_states(4);
  std::vector<BankStates> states(3, BankStates(4));
  std::ostringstream log;
  const std::array<std::uint64_t, 3> memory{10ULL << 30, 7ULL << 30, 9ULL << 30};
  std::vector<std::unique_ptr<tp::MemoryGuard>> guards;
  for (std::size_t f = 0; f < 3; ++f)
    guards.push_back(std::make_unique<tp::MemoryGuard>(tp::MemoryGuard::Limits{}, "follower", log,
                                                       [value = memory[f]] { return value; }));
  std::vector<std::string> errors(3);
  std::vector<std::uint64_t> proofs(3);
  std::vector<std::thread> followers;
  for (std::size_t f = 0; f < 3; ++f)
    followers.emplace_back([&, f] {
      auto link = star.follower(f);
      try {
        tp::SessionReplica<BankStates> replica(states[f], nullptr, bank_hooks(states[f], 8));
        proofs[f] = replica.follow(*link, guards[f].get());
      } catch (const std::exception& error) {
        errors[f] = error.what();
        link->abort();
      }
    });
  std::uint64_t steps{};
  std::string leader_error;
  try {
    auto link = star.leader();
    check(link->followers() == 3, "star has three followers");
    tp::SessionReplica<BankStates> replica(leader_states, link.get(), bank_hooks(leader_states, 8));
    replica.negotiate();
    for (std::size_t i = 0; i < 8; ++i)
      check(replica.run(i % 4, std::array<std::int64_t, 1>{7}, true, {}) == 8, "star run token");
    const std::array<std::int64_t, 5> chunk{1, 2, 3, 4, 5};
    check(replica.run(1, chunk, true, {}) == 6, "star chunk + step");
    const auto health = replica.peer_memory();
    check(health && health->available == (7ULL << 30) && health->refuse && !health->cancel,
          "health combines to the most constrained follower");
    replica.reset(3);
    replica.close();
    steps = replica.steps();
  } catch (const std::exception& error) {
    leader_error = error.what();
  }
  for (auto& thread : followers) thread.join();
  check(leader_error.empty(), "star leader: " + leader_error);
  for (std::size_t f = 0; f < 3; ++f) {
    check(errors[f].empty(), "star follower " + std::to_string(f + 1) + ": " + errors[f]);
    check(proofs[f] == steps && steps == 10, "star follower close proof equals the leader's steps");
    check(states[f].positions == leader_states.positions && states[f].generations == leader_states.generations,
          "star follower state equals the leader's");
  }
}

void star_hello_disagreement() {
  TcpStar star;
  BankStates leader_states(4);
  std::vector<BankStates> states(3, BankStates(4));
  std::vector<std::string> errors(3);
  std::vector<std::thread> followers;
  for (std::size_t f = 0; f < 3; ++f)
    followers.emplace_back([&, f] {
      auto link = star.follower(f);
      try {
        // Rank 2 advertises a different prefill capacity (a different bank).
        tp::SessionReplica<BankStates> replica(states[f], nullptr, bank_hooks(states[f], f == 1 ? 4 : 8));
        static_cast<void>(replica.follow(*link));
      } catch (const std::exception& error) {
        errors[f] = error.what();
        link->abort();
      }
    });
  std::string leader_error;
  {
    auto link = star.leader();
    try {
      tp::SessionReplica<BankStates> replica(leader_states, link.get(), bank_hooks(leader_states, 8));
      replica.negotiate();
    } catch (const std::exception& error) {
      leader_error = error.what();
      link->abort();  // the leader's fail-stop
    }
  }
  for (auto& thread : followers) thread.join();
  check(contains(errors[1], "resident hello differs"), "rank 2 rejects the hello: " + errors[1]);
  check(!leader_error.empty(), "the leader fails negotiation: " + leader_error);
  check(!errors[0].empty() && !errors[2].empty(), "the other followers fail too: " + errors[0] + " / " + errors[2]);
}

void star_follower_death() {
  TcpStar star;
  BankStates leader_states(4);
  std::vector<BankStates> states(3, BankStates(4));
  std::vector<std::string> errors(3);
  std::atomic<int> steps_of_rank3{0};
  std::vector<std::thread> followers;
  for (std::size_t f = 0; f < 3; ++f)
    followers.emplace_back([&, f] {
      auto link = star.follower(f);
      try {
        std::function<void()> crash;
        if (f == 2) crash = [&] { if (++steps_of_rank3 == 3) throw std::runtime_error("rank 3 forward failed"); };
        tp::SessionReplica<BankStates> replica(states[f], nullptr, bank_hooks(states[f], 8, crash));
        static_cast<void>(replica.follow(*link));
      } catch (const std::exception& error) {
        errors[f] = error.what();
        link->abort();  // the process ends: its link closes
      }
    });
  std::string leader_error;
  bool detected = false;
  {
    auto link = star.leader();
    try {
      tp::SessionReplica<BankStates> replica(leader_states, link.get(), bank_hooks(leader_states, 8));
      replica.negotiate();
      for (int i = 0; i < 3; ++i) static_cast<void>(replica.run(0, std::array<std::int64_t, 1>{7}, true, {}));
      // Idle leader: the fail-stop watch sees the closed link.
      const auto until = Clock::now() + 5s;
      while (!link->peer_closed() && Clock::now() < until) std::this_thread::sleep_for(1ms);
      detected = link->peer_closed();
      static_cast<void>(replica.peer_memory());  // a reply from rank 3 cannot arrive
    } catch (const std::exception& error) {
      leader_error = error.what();
    }
    link->abort();  // fail-stop: every follower's link fails
  }
  for (auto& thread : followers) thread.join();
  check(detected, "the idle leader detects the dead follower's link");
  check(!leader_error.empty(), "the leader fails: " + leader_error);
  check(contains(errors[2], "rank 3 forward failed"), "rank 3 died: " + errors[2]);
  check(!errors[0].empty() && !errors[1].empty(), "ranks 1 and 2 fail-stop: " + errors[0] + " / " + errors[1]);
}

void loopback_link_world4() {
  tp::LoopbackLink link(4);
  BankStates leader_states(2);
  std::vector<BankStates> states(3, BankStates(2));
  std::vector<std::string> errors(3);
  std::vector<std::thread> followers;
  std::ostringstream log;
  tp::MemoryGuard guard({}, "follower", log, [] { return 12ULL << 30; });
  for (std::size_t f = 0; f < 3; ++f)
    followers.emplace_back([&, f] {
      try {
        tp::SessionReplica<BankStates> replica(states[f], nullptr, bank_hooks(states[f]));
        static_cast<void>(replica.follow(link.end(static_cast<std::uint32_t>(f + 1)), &guard));
      } catch (const std::exception& error) { errors[f] = error.what(); link.abort(); }
    });
  try {
    tp::SessionReplica<BankStates> replica(leader_states, &link.end(0), bank_hooks(leader_states));
    replica.negotiate();
    static_cast<void>(replica.run(1, std::array<std::int64_t, 1>{3}, true, {}));
    check(replica.peer_memory()->available == (12ULL << 30), "loopback star health");
    replica.close();
  } catch (const std::exception& error) {
    check(false, std::string("loopback star leader: ") + error.what());
    link.abort();
  }
  for (auto& thread : followers) thread.join();
  for (std::size_t f = 0; f < 3; ++f) {
    check(errors[f].empty(), "loopback star follower: " + errors[f]);
    check(states[f].positions == leader_states.positions, "loopback star states agree");
  }
}
}  // namespace

int main() {
  world_configuration();
  star_identities();
  spmd_bootstrap_and_proofs();
  spmd_world2_keeps_all_reduce();
  spmd_proof_disagreement();
  spmd_wrong_link_identity();
  spmd_follower_death();
  loopback_world4();
  loopback_link_world4();
  star_session();
  star_hello_disagreement();
  star_follower_death();
  if (failures) {
    std::fprintf(stderr, "n-rank test: %d failures\n", failures.load());
    return 1;
  }
  std::printf("n-rank test passed: world 4 bootstrap, proofs, fail-stop, loopback R4, TCP star\n");
  return 0;
}
