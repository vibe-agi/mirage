// One-hop RDMA gather of decode-size tensors for SpmdCollective (world 4, the
// four-Spark RoCE ring; world 2 one cable). The all-gather that precedes every
// R4 fold (and all_gather_fp32) moves over RDMA writes with immediate instead
// of NCCL: a staging kernel copies this rank's bytes into a slot of registered
// host memory and rings a doorbell; a pinned CPU proxy thread writes the slot
// into every neighbour's receive slot for this rank (and relays one
// neighbour's slot to the rank across the ring, which has no cable); the
// receiving proxy publishes a per-(slot, origin) sequence flag once a slot is
// in; the collecting kernel waits for every origin's flag and copies the slots
// out in rank order. The bytes are NCCL's all-gather's, so the unchanged R4
// fold (r4_fold.hpp) gives the same bits. No NCCL proxy is on the path and the
// kernel pair captures into a CUDA graph like any other.
//
// Adapted from TensorFold's one-hop gather (github.com/bertholomus/TensorFold,
// branch deepseek-v41-tp2, src/tensorfold/cuda/rdma_gather.cu, v5; Copyright
// 2026 TensorFold contributors; Apache License 2.0, MIT for its parts written
// before TensorFold 0.6.0) through sudoingX/dgx-spark-deepseek-v41's
// csrc/exl3_rdma.cu (Apache-2.0): third_party/NOTICE.tensorfold-rdma-gather.
// Ours: the ring relay of the diagonal slots, the host-config topology plan,
// the bootstrap over the collective's authenticated star links, the progress
// timeout, and the byte-granular kernels. Left out on purpose (sudoingX
// measured and dropped them): the NIC-written flag mode, the L2 discard, the
// ring all-gather variant, the napping proxy.
//
// Fail-closed: a failed completion, an unexpected frame, a peer that stops
// delivering for progress_timeout, or abort() set the abort word (every GPU
// wait gives up), and every later gather() returns false like a failed NCCL
// call; failure() names the reason for the watchdog.
//
// This header has no CUDA or verbs dependency: SpmdCollective (header-only,
// also built against the CPU NCCL fixture) holds a unique_ptr<RdmaGather> that
// is null unless MIRAGE_V41_RDMA_GATHER=1 selected the ring; the
// implementation (rdma_gather.cu, library mirage_tp2_rdma_gather) exists only
// in builds with MIRAGE_BUILD_RDMA_GATHER=ON.
#pragma once

#include "rdma_gather_plan.hpp"

#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace mirage::tp2_serving {

struct RdmaGatherConfig final {
  std::uint32_t rank{}, world{};
  // The largest per-rank payload of one gather (one slot); larger calls stay on NCCL.
  std::size_t max_bytes{std::size_t{1} << 20};
  std::size_t slots{8};
  // PCIe functions of a cable used in parallel (1 or 2): with both, the ring
  // beats NCCL at every decode size up to 1 MiB (1.6x there); with one it is
  // bandwidth-bound above ~400 KB (docs/reports/2026-10-26-c1-rdma-gather.md).
  std::size_t devices_per_link{2};
  int cpu{-1};                       // the proxy thread's CPU (-1: the last one)
  // A staged gather whose peers deliver nothing for this long fails (a hung
  // but alive rank; a dead one is caught by the watchdog within its period).
  // The default is the established link's frame deadline (tp2_link.hpp,
  // 300 s): a healthy peer may be inside a long prefill chunk when this rank
  // stages a small collective.
  std::chrono::seconds progress_timeout{300};
  // P1a bulk ring (MIRAGE_V41_PREFILL_RDMA_GATHER): max_bytes is then the
  // chunk (one slot), a gather of any size moves as consecutive chunks with at
  // most slots / 2 staged ahead (rdma_gather_plan.hpp bulk_schedule), and
  // split_relay sends each diagonal half via either neighbour (bulk_routes).
  bool bulk{false};
  bool split_relay{true};
  // The word every rank's hello carries (the ranks must agree on the ring).
  [[nodiscard]] std::uint64_t agreement_word() const noexcept {
    return 1ULL | (static_cast<std::uint64_t>(max_bytes >> 10) << 8) |
           (static_cast<std::uint64_t>(slots) << 40) | (static_cast<std::uint64_t>(devices_per_link) << 48);
  }
  // The bulk ring's share of the hello word: bits 56..63 (bit 56: on; 57..63:
  // a hash of chunk, slots, devices and the split; the decode word uses bits
  // 0..55). Rank 0's word must equal every follower's.
  [[nodiscard]] std::uint64_t bulk_agreement_bits() const noexcept {
    if (!bulk) return 0;
    std::uint64_t h = 1469598103934665603ULL;
    for (const std::uint64_t v : {static_cast<std::uint64_t>(max_bytes >> 10), static_cast<std::uint64_t>(slots),
                                  static_cast<std::uint64_t>(devices_per_link), static_cast<std::uint64_t>(split_relay)})
      h = (h ^ v) * 1099511628211ULL;
    return (1ULL | ((h % 127) << 1)) << 56;
  }
};

namespace rdma_gather_detail {
inline std::uint64_t env_number(const char* name, std::uint64_t fallback, std::uint64_t low, std::uint64_t high) {
  const char* text = std::getenv(name);
  if (!text || !*text) return fallback;
  const std::string_view view(text);
  std::uint64_t value{};
  const auto parsed = std::from_chars(view.data(), view.data() + view.size(), value);
  if (parsed.ec != std::errc{} || parsed.ptr != view.data() + view.size() || value < low || value > high)
    throw std::runtime_error(std::string(name) + " must be " + std::to_string(low) + ".." + std::to_string(high));
  return value;
}
}  // namespace rdma_gather_detail

// MIRAGE_V41_RDMA_GATHER (0/1; default 1 at world 4 in builds linking the ring, else 0); with it
// MIRAGE_V41_RDMA_GATHER_MAX_KB (16..8192, default 1024: with two functions a
// cable the ring wins up to there, docs/reports/2026-10-26-c1-rdma-gather.md;
// 512 is the eager crossover with one), _SLOTS (2..64, default 8), _DEVICES
// (1..2, default 2), _CPU (0..1023; default the last CPU), _TIMEOUT_S
// (1..3600, default 300 = the frame deadline). Every
// rank must set the same values (the hello checks the agreement word; rank 0
// learns of a mismatch when the follower closes its link). nullopt when off; a
// malformed value throws (fail closed).
[[nodiscard]] inline std::optional<RdmaGatherConfig> rdma_gather_config_from_env(std::uint32_t rank,
                                                                                 std::uint32_t world) {
  using rdma_gather_detail::env_number;
  // Default on at world 4 in builds that link the ring (MIRAGE_HAVE_RDMA_GATHER;
  // live A/B 2026-10-26: +11 % tok/s, outputs identical); off otherwise.
  // MIRAGE_V41_RDMA_GATHER=0 on every rank restores NCCL alone.
#ifdef MIRAGE_HAVE_RDMA_GATHER
  const std::uint64_t default_on = world == 4 ? 1 : 0;
#else
  const std::uint64_t default_on = 0;
#endif
  if (env_number("MIRAGE_V41_RDMA_GATHER", default_on, 0, 1) == 0) return std::nullopt;
  RdmaGatherConfig config;
  config.rank = rank;
  config.world = world;
  config.max_bytes = static_cast<std::size_t>(env_number("MIRAGE_V41_RDMA_GATHER_MAX_KB", 1024, 16, 8192)) << 10;
  config.slots = static_cast<std::size_t>(env_number("MIRAGE_V41_RDMA_GATHER_SLOTS", 8, 2, 64));
  config.devices_per_link = static_cast<std::size_t>(env_number("MIRAGE_V41_RDMA_GATHER_DEVICES", 2, 1, 2));
  config.cpu = static_cast<int>(env_number("MIRAGE_V41_RDMA_GATHER_CPU", 0xffff, 0, 1023));
  if (config.cpu == 0xffff) config.cpu = -1;
  config.progress_timeout = std::chrono::seconds(env_number("MIRAGE_V41_RDMA_GATHER_TIMEOUT_S", 300, 1, 3600));
  return config;
}

// P1a: MIRAGE_V41_PREFILL_RDMA_GATHER (0/1, default 0): a second ring, the
// bulk ring, carries every gather whose per-rank payload exceeds the decode
// ring's slot (prefill's WO-B partial, S5 list, FFN wave-part and branch
// gathers; R4 reductions above MAX_KB, e.g. the embedding's) instead of NCCL,
// as chunks pipelined through its slots. Same bytes as NCCL's all-gather
// (bit-exact by construction). Needs the decode ring
// (MIRAGE_V41_RDMA_GATHER=1) for its bootstrap. With it
// MIRAGE_V41_PREFILL_RDMA_GATHER_CHUNK_KB (64..16384, default 2048: one slot),
// _SLOTS (4..64, default 8; slots / 2 chunks in flight), _DEVICES (1..2,
// default 2), _SPLIT (0/1, default 1: the split relay), _CPU (proxy core;
// default the second-to-last), _TIMEOUT_S (1..3600, default 300). Pinned host
// bytes: slots x chunk x (1 + world) (80 MiB at the defaults). Every rank must
// set the same values (bits 56..63 of the hello word).
[[nodiscard]] inline std::optional<RdmaGatherConfig> rdma_bulk_config_from_env(std::uint32_t rank,
                                                                               std::uint32_t world) {
  using rdma_gather_detail::env_number;
  if (env_number("MIRAGE_V41_PREFILL_RDMA_GATHER", 0, 0, 1) == 0) return std::nullopt;
  RdmaGatherConfig config;
  config.rank = rank;
  config.world = world;
  config.bulk = true;
  config.max_bytes = static_cast<std::size_t>(env_number("MIRAGE_V41_PREFILL_RDMA_GATHER_CHUNK_KB", 2048, 64, 16384))
                     << 10;
  config.slots = static_cast<std::size_t>(env_number("MIRAGE_V41_PREFILL_RDMA_GATHER_SLOTS", 8, 4, 64));
  config.devices_per_link =
      static_cast<std::size_t>(env_number("MIRAGE_V41_PREFILL_RDMA_GATHER_DEVICES", 2, 1, 2));
  config.split_relay = env_number("MIRAGE_V41_PREFILL_RDMA_GATHER_SPLIT", 1, 0, 1) != 0;
  config.cpu = static_cast<int>(env_number("MIRAGE_V41_PREFILL_RDMA_GATHER_CPU", 0xffff, 0, 1023));
  if (config.cpu == 0xffff) config.cpu = -2;  // the second-to-last CPU (the decode proxy has the last)
  config.progress_timeout =
      std::chrono::seconds(env_number("MIRAGE_V41_PREFILL_RDMA_GATHER_TIMEOUT_S", 300, 1, 3600));
  return config;
}

class RdmaGather {
 public:
  virtual ~RdmaGather() = default;
  // Bootstrap, on the owner thread and in this order: addresses() (this
  // host's IPv4 RoCE v2 GIDs), open(plan, every rank's addresses) (rings,
  // queue pairs; returns this rank's connection info), connect(every rank's
  // info) (queue pairs to RTS), start() (the proxy thread) after every rank
  // connected. Each throws on failure.
  [[nodiscard]] virtual std::vector<RdmaAddress> addresses() const = 0;
  [[nodiscard]] virtual std::vector<std::byte> open(const RdmaPlan& plan,
                                                    const std::vector<std::vector<RdmaAddress>>& addresses) = 0;
  virtual void connect(const std::vector<std::vector<std::byte>>& infos) = 0;
  virtual void start() = 0;
  // Asynchronous on `stream`: output + o * bytes receives rank o's `bytes`
  // input bytes for o = 0 .. world - 1 (in place when input == output + rank *
  // bytes; otherwise the buffers must not overlap). bytes <= max_bytes() (the
  // decode ring: one slot; the bulk ring: any size, in chunks of config().max_bytes).
  // Every rank calls the ring's gathers in the same order with the same
  // bytes, as NCCL requires; calls on different streams are serialized in
  // call order. False (nothing enqueued) on a bad call or after a failure.
  [[nodiscard]] virtual bool gather(const void* input, void* output, std::size_t bytes, void* stream) noexcept = 0;
  // Any thread: every GPU wait gives up and gather() fails from now on.
  virtual void abort(const char* why) noexcept = 0;
  [[nodiscard]] virtual std::string failure() const = 0;   // empty while healthy
  [[nodiscard]] virtual const RdmaGatherConfig& config() const noexcept = 0;
  [[nodiscard]] virtual std::size_t max_bytes() const noexcept = 0;
  [[nodiscard]] virtual std::size_t pinned_bytes() const noexcept = 0;   // registered host memory
  [[nodiscard]] virtual std::string describe() const = 0;                // one line for the start-up log
};

// rdma_gather.cu (library mirage_tp2_rdma_gather). Allocates and registers
// the rings (Rule H: at construction, nothing later) and enumerates devices.
// config.bulk selects the bulk ring (rdma_bulk_config_from_env).
[[nodiscard]] std::unique_ptr<RdmaGather> create_rdma_gather(const RdmaGatherConfig& config);

}  // namespace mirage::tp2_serving
