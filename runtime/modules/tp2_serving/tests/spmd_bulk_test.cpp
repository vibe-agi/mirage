// P1a host test: SpmdCollective with the RDMA bulk ring
// (MIRAGE_V41_PREFILL_RDMA_GATHER) at world 4 over localhost TCP and the CPU
// NCCL interface (tests/fake_nccl), with recording stand-ins for the decode
// ring and the bulk ring (no verbs): the bootstrap runs both rings' rounds
// (the bulk ring opened on its own plan, after the decode ring started),
// routing by per-rank payload (<= the decode slot: the decode ring; above:
// the bulk ring; nothing to NCCL), R4 chunks above the slot through the bulk
// ring, the hello word refusing a rank whose bulk setting differs, the bulk
// ring refused without the decode ring, and the environment parser. coolidle
// U6: neither builder sets RdmaGatherConfig's idle fields.
#include "rdma_gather.hpp"
#include "spmd_collective.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
namespace tp = mirage::tp2_serving;
namespace wire = mirage::expert_transport;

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

tp::EndpointConfig endpoint(std::uint16_t port) {
  tp::EndpointConfig result{{"127.0.0.1", "127.0.0.1", port}};
  result.key.fill(std::byte{0x31});
  result.deployment.fill(std::byte{0x42});
  result.connection.fill(std::byte{0x53});
  return result;
}

// ---- localhost TCP pairs (n_rank_test.cpp's harness) ----------------------------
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

// ---- recording rings ---------------------------------------------------------------
std::uint32_t ip(unsigned a, unsigned b, unsigned c, unsigned d) { return (a << 24) | (b << 16) | (c << 8) | d; }
tp::RdmaAddress address(const char* device, std::uint8_t gid, std::uint32_t ipv4) {
  tp::RdmaAddress out;
  out.device = device;
  out.port = 1;
  out.gid_index = gid;
  out.ipv4 = ipv4;
  out.gid = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, std::uint8_t(ipv4 >> 24), std::uint8_t(ipv4 >> 16),
             std::uint8_t(ipv4 >> 8), std::uint8_t(ipv4)};
  return out;
}
std::vector<tp::RdmaAddress> sparks(std::uint32_t rank) {
  const std::vector<std::vector<tp::RdmaAddress>> table{
      {address("roceP2p1s0f0", 3, ip(10, 10, 13, 11)), address("roceP2p1s0f1", 5, ip(10, 10, 15, 11)),
       address("rocep1s0f0", 3, ip(10, 10, 12, 11)), address("rocep1s0f1", 5, ip(10, 10, 14, 11))},
      {address("roceP2p1s0f0", 3, ip(10, 10, 13, 21)), address("roceP2p1s0f1", 5, ip(10, 10, 24, 21)),
       address("rocep1s0f0", 3, ip(10, 10, 12, 21)), address("rocep1s0f1", 5, ip(10, 10, 23, 21))},
      {address("roceP2p1s0f0", 5, ip(10, 10, 35, 31)), address("roceP2p1s0f1", 5, ip(10, 10, 24, 31)),
       address("rocep1s0f0", 5, ip(10, 10, 34, 31)), address("rocep1s0f1", 5, ip(10, 10, 23, 31))},
      {address("roceP2p1s0f0", 5, ip(10, 10, 35, 41)), address("roceP2p1s0f1", 5, ip(10, 10, 15, 41)),
       address("rocep1s0f0", 5, ip(10, 10, 34, 41)), address("rocep1s0f1", 5, ip(10, 10, 14, 41))}};
  return table[rank];
}

struct Record {
  std::vector<std::string> events;     // bootstrap steps, in order
  std::vector<std::size_t> gathers;    // bytes of each gather
  std::size_t plan_devices{};
};
class FakeRing final : public tp::RdmaGather {
 public:
  FakeRing(tp::RdmaGatherConfig config, Record& record, std::vector<std::string>* shared, const char* name)
      : config_(config), record_(record), shared_(shared), name_(name) {}
  [[nodiscard]] std::vector<tp::RdmaAddress> addresses() const override { return sparks(config_.rank); }
  [[nodiscard]] std::vector<std::byte> open(const tp::RdmaPlan& plan,
                                            const std::vector<std::vector<tp::RdmaAddress>>& table) override {
    record_.plan_devices = plan.devices_per_link;
    log(std::string("open ") + (table.size() == 4 ? "4" : "?"));
    return {std::byte(config_.rank), std::byte(config_.bulk ? 0xb : 0xd)};
  }
  void connect(const std::vector<std::vector<std::byte>>& infos) override {
    bool ok = infos.size() == 4;
    for (std::uint32_t r = 0; r < infos.size(); ++r)
      ok = ok && infos[r].size() == 2 && infos[r][0] == std::byte(r) && infos[r][1] == std::byte(config_.bulk ? 0xb : 0xd);
    log(ok ? "connect" : "connect: infos differ");
  }
  void start() override { log("start"); }
  [[nodiscard]] bool gather(const void*, void*, std::size_t bytes, void*) noexcept override {
    record_.gathers.push_back(bytes);
    return true;
  }
  void abort(const char*) noexcept override {}
  [[nodiscard]] std::string failure() const override { return {}; }
  [[nodiscard]] const tp::RdmaGatherConfig& config() const noexcept override { return config_; }
  [[nodiscard]] std::size_t max_bytes() const noexcept override {
    return config_.bulk ? std::numeric_limits<std::size_t>::max() : config_.max_bytes;
  }
  [[nodiscard]] std::size_t pinned_bytes() const noexcept override { return config_.bulk ? 2 : 1; }
  [[nodiscard]] std::string describe() const override { return name_; }

 private:
  void log(const std::string& event) {
    record_.events.push_back(event);
    if (shared_) shared_->push_back(std::string(name_) + " " + event);
  }
  tp::RdmaGatherConfig config_;
  Record& record_;
  std::vector<std::string>* shared_;
  const char* name_;
};

tp::RdmaGatherConfig small_config(std::uint32_t rank) {
  tp::RdmaGatherConfig config;
  config.rank = rank;
  config.world = 4;
  config.max_bytes = std::size_t{1} << 20;
  config.devices_per_link = 1;
  return config;
}
tp::RdmaGatherConfig bulk_config(std::uint32_t rank, std::size_t chunk_kb = 2048) {
  tp::RdmaGatherConfig config;
  config.rank = rank;
  config.world = 4;
  config.bulk = true;
  config.max_bytes = chunk_kb << 10;
  config.devices_per_link = 2;
  return config;
}

void bootstrap_and_routing() {
  Star4 star;
  std::vector<Record> small(4), bulk(4);
  std::vector<std::vector<std::string>> order(4);
  std::vector<std::vector<spmd_test_nccl::Gather>> nccl(4);
  std::vector<std::string> errors(4);
  std::vector<std::thread> threads;
  for (std::uint32_t rank = 0; rank < 4; ++rank)
    threads.emplace_back([&, rank] {
      try {
        Collective collective(star.links(rank), rank, 4, false, &tp::host_reduction_device(),
                              tp::spmd_bootstrap_limits, tp::ConnectRetry::none,
                              std::make_unique<FakeRing>(small_config(rank), small[rank], &order[rank], "small"),
                              std::make_unique<FakeRing>(bulk_config(rank), bulk[rank], &order[rank], "bulk"));
        check(collective.rdma_bulk_gather() != nullptr && collective.rdma_bytes() == 3,
              "rank " + std::to_string(rank) + ": both rings, pinned bytes summed");
        spmd_test_nccl::gathers.clear();
        std::vector<float> data(3 * (tp::spmd_reduce_chunk_bytes / 4) + 5, 1.0F);
        int stream{};
        // 4 KiB per rank: the decode ring; 1 MiB exactly: still the decode ring; 1 MiB + 4: bulk; 40 MiB: bulk.
        for (const std::size_t count : {std::size_t{1024}, std::size_t{1} << 18, (std::size_t{1} << 18) + 1,
                                        std::size_t{10} << 20})
          check(collective.all_gather_fp32(data.data(), data.data(), std::min(count, data.size()), &stream),
                "gather call");
        // R4: three 8 MiB chunks (bulk) and one of 5 floats (decode ring).
        check(collective.all_reduce_fp32(data.data(), data.data(), data.size(), &stream), "R4 call");
        nccl[rank] = spmd_test_nccl::gathers;
        collective.finish(7);
      } catch (const std::exception& error) {
        errors[rank] = error.what();
      }
    });
  for (auto& thread : threads) thread.join();
  for (std::uint32_t rank = 0; rank < 4; ++rank) {
    check(errors[rank].empty(), "rank " + std::to_string(rank) + ": " + errors[rank]);
    check(order[rank] == std::vector<std::string>{"small open 4", "small connect", "small start", "bulk open 4",
                                                  "bulk connect", "bulk start"},
          "rank " + std::to_string(rank) + ": the decode ring bootstraps first, then the bulk ring");
    check(small[rank].plan_devices == 1 && bulk[rank].plan_devices == 2, "each ring opens on its own device count");
    check(nccl[rank].empty(), "nothing goes to NCCL with both rings");
    const std::vector<std::size_t> small_bytes{4096, std::size_t{1} << 20, 20};
    const std::size_t big = (std::size_t{10} << 20) * 4;
    const std::size_t data_floats = 3 * (tp::spmd_reduce_chunk_bytes / 4) + 5;
    const std::vector<std::size_t> bulk_bytes{(std::size_t{1} << 20) + 4, std::min(big, data_floats * 4),
                                              tp::spmd_reduce_chunk_bytes, tp::spmd_reduce_chunk_bytes,
                                              tp::spmd_reduce_chunk_bytes};
    check(small[rank].gathers == small_bytes, "rank " + std::to_string(rank) + ": decode-ring calls by size");
    check(bulk[rank].gathers == bulk_bytes, "rank " + std::to_string(rank) + ": bulk-ring calls by size");
  }
}

void disagreement() {
  // Rank 2 runs without the bulk ring: the hello word differs and it refuses.
  Star4 star;
  std::vector<std::string> errors(4);
  std::vector<std::thread> threads;
  std::vector<Record> records(8);
  for (std::uint32_t rank = 0; rank < 4; ++rank)
    threads.emplace_back([&, rank] {
      try {
        Collective collective(star.links(rank), rank, 4, false, &tp::host_reduction_device(),
                              tp::spmd_bootstrap_limits, tp::ConnectRetry::none,
                              std::make_unique<FakeRing>(small_config(rank), records[rank], nullptr, "small"),
                              rank == 2 ? nullptr
                                        : std::make_unique<FakeRing>(bulk_config(rank), records[4 + rank], nullptr,
                                                                     "bulk"));
        collective.finish(1);
      } catch (const std::exception& error) {
        errors[rank] = error.what();
      }
    });
  for (auto& thread : threads) thread.join();
  check(contains(errors[2], "MIRAGE_V41_RDMA_GATHER"), "rank 2 names the RDMA setting: " + errors[2]);
  check(!errors[0].empty(), "rank 0 fails too");
  // Another chunk on one rank: the bulk bits differ as well.
  check(bulk_config(0, 2048).bulk_agreement_bits() != bulk_config(0, 4096).bulk_agreement_bits() &&
            (bulk_config(0).bulk_agreement_bits() >> 56 & 1) == 1 && small_config(0).bulk_agreement_bits() == 0,
        "the bulk bits encode the setting");
  check((small_config(0).agreement_word() >> 56) == 0, "the decode word leaves bits 56..63 free");
}

void bulk_needs_the_ring() {
  Star4 star;
  Record record;
  const auto error = error_of([&] {
    Collective collective(star.links(1), 1, 4, false, &tp::host_reduction_device(), tp::spmd_bootstrap_limits,
                          tp::ConnectRetry::none, nullptr,
                          std::make_unique<FakeRing>(bulk_config(1), record, nullptr, "bulk"));
  });
  check(contains(error, "MIRAGE_V41_PREFILL_RDMA_GATHER") && contains(error, "MIRAGE_V41_RDMA_GATHER=1"),
        "the bulk ring alone is refused: " + error);
}

void environment() {
  ::unsetenv("MIRAGE_V41_PREFILL_RDMA_GATHER");
  check(!tp::rdma_bulk_config_from_env(0, 4).has_value(), "off by default");
  ::setenv("MIRAGE_V41_PREFILL_RDMA_GATHER", "0", 1);
  check(!tp::rdma_bulk_config_from_env(0, 4).has_value(), "0 is off");
  ::setenv("MIRAGE_V41_PREFILL_RDMA_GATHER", "1", 1);
  const auto config = tp::rdma_bulk_config_from_env(3, 4);
  check(config && config->bulk && config->rank == 3 && config->world == 4 && config->max_bytes == (2048U << 10) &&
            config->slots == 8 && config->devices_per_link == 2 && config->split_relay && config->cpu == -2 &&
            config->progress_timeout.count() == 300,
        "defaults: 2 MiB chunks, 8 slots, 2 devices, split relay, the second-to-last CPU, 300 s");
  ::setenv("MIRAGE_V41_PREFILL_RDMA_GATHER_CHUNK_KB", "4096", 1);
  ::setenv("MIRAGE_V41_PREFILL_RDMA_GATHER_SLOTS", "16", 1);
  ::setenv("MIRAGE_V41_PREFILL_RDMA_GATHER_SPLIT", "0", 1);
  ::setenv("MIRAGE_V41_PREFILL_RDMA_GATHER_CPU", "5", 1);
  const auto tuned = tp::rdma_bulk_config_from_env(0, 4);
  check(tuned && tuned->max_bytes == (4096U << 10) && tuned->slots == 16 && !tuned->split_relay && tuned->cpu == 5,
        "settings read");
  ::setenv("MIRAGE_V41_PREFILL_RDMA_GATHER_SLOTS", "3", 1);
  check(!error_of([] { static_cast<void>(tp::rdma_bulk_config_from_env(0, 4)); }).empty(), "3 slots refused");
  ::setenv("MIRAGE_V41_PREFILL_RDMA_GATHER_SLOTS", "8", 1);
  ::setenv("MIRAGE_V41_PREFILL_RDMA_GATHER_CHUNK_KB", "2M", 1);
  check(!error_of([] { static_cast<void>(tp::rdma_bulk_config_from_env(0, 4)); }).empty(), "malformed refused");
  for (const char* name : {"MIRAGE_V41_PREFILL_RDMA_GATHER", "MIRAGE_V41_PREFILL_RDMA_GATHER_CHUNK_KB",
                           "MIRAGE_V41_PREFILL_RDMA_GATHER_SLOTS", "MIRAGE_V41_PREFILL_RDMA_GATHER_SPLIT",
                           "MIRAGE_V41_PREFILL_RDMA_GATHER_CPU"})
    ::unsetenv(name);
}

// coolidle U6 (docs/plans/glm-coolidle.md sections 6 and 11; DeepSeek isolation): RdmaGatherConfig's idle fields
// default to inert values (no gate and no bound, so a ring runs proxy_loop<false>, today's loop), and neither
// builder sets them, with its own variables at their defaults or all tuned. Extra: the same holds with every coolidle
// switch of the design's section 5 set as well, and the fields stay out of the agreement words (rank-local and
// timing-only).
using Env = std::vector<std::pair<const char*, const char*>>;
void set_env(const Env& env) {
  for (const auto& [name, value] : env) ::setenv(name, value, 1);
}
void unset_env(const Env& env) {
  for (const auto& entry : env) ::unsetenv(entry.first);
}
bool idle_fields_default(const tp::RdmaGatherConfig& config) {
  const tp::RdmaGatherConfig fresh{};
  return config.idle_gate == fresh.idle_gate && config.idle_nap == fresh.idle_nap &&
         config.idle_linger == fresh.idle_linger && config.idle_strict == fresh.idle_strict;
}

void idle_fields() {
  const tp::RdmaGatherConfig fresh{};
  check(fresh.idle_gate == nullptr && fresh.idle_nap.count() == 0 && !fresh.idle_strict &&
            fresh.idle_linger == std::chrono::microseconds(2000),
        "the idle defaults: no gate, no bound (today's loop), not strict, a 2,000 us linger");
  const Env coolidle = {{"MIRAGE_GLM53_IDLE_PARK", "1"},
                        {"MIRAGE_GLM53_IDLE_GRACE_MS", "50"},
                        {"MIRAGE_GLM53_IDLE_NAP_US", "100"},
                        {"MIRAGE_GLM53_IDLE_PARK_MS", "100"},
                        {"MIRAGE_GLM53_IDLE_LINGER_US", "2000"},
                        {"MIRAGE_GLM53_IDLE_FOLLOW_WAIT", "nap"},
                        {"MIRAGE_GLM53_IDLE_RESERVE_CPUS", "1"},
                        {"MIRAGE_GLM53_IDLE_BULK_DECODE", "1"},
                        {"MIRAGE_GLM53_LONG_WAIT", "1"},
                        {"MIRAGE_GLM53_LONG_WAIT_SPIN_US", "2000"},
                        {"MIRAGE_GLM53_LONG_WAIT_MIN_TOKENS", "1024"},
                        {"MIRAGE_GLM53_IDLE_CQ_EVENTS", "1"}};
  const Env decode_tuned = {{"MIRAGE_V41_RDMA_GATHER_MAX_KB", "512"}, {"MIRAGE_V41_RDMA_GATHER_SLOTS", "16"},
                            {"MIRAGE_V41_RDMA_GATHER_DEVICES", "1"}, {"MIRAGE_V41_RDMA_GATHER_CPU", "7"},
                            {"MIRAGE_V41_RDMA_GATHER_TIMEOUT_S", "8"}};
  const Env bulk_tuned = {{"MIRAGE_V41_PREFILL_RDMA_GATHER_CHUNK_KB", "4096"},
                          {"MIRAGE_V41_PREFILL_RDMA_GATHER_SLOTS", "16"},
                          {"MIRAGE_V41_PREFILL_RDMA_GATHER_DEVICES", "1"},
                          {"MIRAGE_V41_PREFILL_RDMA_GATHER_SPLIT", "0"},
                          {"MIRAGE_V41_PREFILL_RDMA_GATHER_CPU", "5"},
                          {"MIRAGE_V41_PREFILL_RDMA_GATHER_TIMEOUT_S", "8"}};
  const Env on = {{"MIRAGE_V41_RDMA_GATHER", "1"}, {"MIRAGE_V41_PREFILL_RDMA_GATHER", "1"}};
  for (const bool with_coolidle : {false, true}) {
    const std::string arm = with_coolidle ? " (every coolidle switch set)" : "";
    if (with_coolidle) set_env(coolidle);
    set_env(on);  // the host test has no MIRAGE_HAVE_RDMA_GATHER, so the decode ring is off unless set
    const auto decode = tp::rdma_gather_config_from_env(1, 4);
    check(decode.has_value() && !decode->bulk && decode->max_bytes == (1024U << 10) && idle_fields_default(*decode),
          "the decode builder at its defaults leaves the idle fields at theirs" + arm);
    const auto bulk = tp::rdma_bulk_config_from_env(1, 4);
    check(bulk.has_value() && bulk->bulk && bulk->max_bytes == (2048U << 10) && idle_fields_default(*bulk),
          "the bulk builder at its defaults leaves the idle fields at theirs" + arm);
    set_env(decode_tuned);
    set_env(bulk_tuned);
    const auto decode_set = tp::rdma_gather_config_from_env(1, 4);
    check(decode_set.has_value() && decode_set->max_bytes == (512U << 10) && decode_set->slots == 16 &&
              decode_set->devices_per_link == 1 && decode_set->cpu == 7 && decode_set->progress_timeout.count() == 8 &&
              idle_fields_default(*decode_set),
          "the decode builder with every variable tuned leaves the idle fields at their defaults" + arm);
    const auto bulk_set = tp::rdma_bulk_config_from_env(1, 4);
    check(bulk_set.has_value() && bulk_set->max_bytes == (4096U << 10) && bulk_set->slots == 16 &&
              bulk_set->devices_per_link == 1 && !bulk_set->split_relay && bulk_set->cpu == 5 &&
              bulk_set->progress_timeout.count() == 8 && idle_fields_default(*bulk_set),
          "the bulk builder with every variable tuned leaves the idle fields at their defaults" + arm);
    unset_env(bulk_tuned);
    unset_env(decode_tuned);
    unset_env(on);
    unset_env(coolidle);
  }
  for (const auto& config : {small_config(0), bulk_config(0)}) {
    auto idle = config;
    idle.idle_nap = std::chrono::microseconds(100000);
    idle.idle_linger = std::chrono::microseconds(5000);
    idle.idle_strict = true;
    check(idle.agreement_word() == config.agreement_word() &&
              idle.bulk_agreement_bits() == config.bulk_agreement_bits(),
          std::string("the idle fields are not in the agreement words (") + (config.bulk ? "bulk" : "decode") + ")");
  }
}

}  // namespace

int main() {
  bootstrap_and_routing();
  disagreement();
  bulk_needs_the_ring();
  environment();
  idle_fields();
  if (failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", failures.load());
    return 1;
  }
  std::puts("spmd_bulk_test: OK");
  return 0;
}
