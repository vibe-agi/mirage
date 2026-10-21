// NCCL collectives of one tensor-parallel rank (world 2 or 4; shared by the
// V4-0731 harness and the V4.1 server). The ranks bootstrap over a star of
// authenticated peer links on PORT, one per follower: rank 0 creates the NCCL
// identities and sends them to every follower (hello), each follower confirms
// (ready) after its communicator exists, and finish() gathers every rank's
// close proof at rank 0, which requires that all agree. `Peer` is the
// private-link transport: the TCP expert_transport::PeerConnection or the
// RDMA expert_transport::RdmaPeer. watch() adds a fail-stop watchdog for
// serving processes (a peer's death, NCCL asynchronous errors).
//
// Reductions: world 2 keeps NCCL's all-reduce (a + b is R4). At world > 2 an
// all-reduce is R4 (r4_fold.hpp): an NCCL all-gather of every rank's partial
// into a staging buffer, then the ordered fold, so the result is defined by
// rank order, not by NCCL's channels or protocol. The staging is allocated at
// construction (Rule H): world x reduce_chunk_bytes on the main communicator
// (32 MiB at world 4); larger reductions run in chunks of reduce_chunk_bytes
// per rank. Include only in targets built with NCCL.
#pragma once

#include "r4_fold.hpp"
#include "tp2_link.hpp"
#include "tp_world.hpp"

#include <nccl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace mirage::tp2_serving {

// Bootstrap frames carry at most two NCCL identities; their header declares
// one token and six routes (the historical hello layout).
inline constexpr wire::FrameLimits spmd_bootstrap_limits{2 * sizeof(ncclUniqueId), 6, 1};

// Per-rank bytes of one R4 chunk (world > 2): 2^21 FP32 or 2^22 BF16
// elements, covering every decode reduction (the largest, the layer-20
// Indexer score all-reduce at 1M context, is 2^20 BF16 elements) in one chunk.
inline constexpr std::size_t spmd_reduce_chunk_bytes = std::size_t{8} << 20;

// Rank 0's connects to the listening followers: fail at once (the caller
// starts the followers first), or retry until the activation deadline (a
// follower may still be starting; the transport itself never retries).
enum class ConnectRetry : std::uint8_t { none, until_deadline };

namespace detail {

inline void nccl(ncclResult_t status, const char* why) {
  if (status != ncclSuccess)
    throw std::runtime_error(std::string(why) + ": " + ncclGetErrorString(status));
}

inline void require(bool condition, const char* why) {
  if (!condition) throw std::runtime_error(why);
}
inline void require(bool condition, const std::string& why) {
  if (!condition) throw std::runtime_error(why);
}

template <class Peer>
std::unique_ptr<Peer> connect_once(bool server, const EndpointConfig& config,
                                   wire::Deadline deadline, const std::atomic_bool& cancelled,
                                   wire::FrameLimits limits) {
  if constexpr (std::is_constructible_v<Peer, bool, const wire::PeerEndpoint&, wire::Deadline,
                                        const std::atomic_bool&>) {
    static_cast<void>(limits);
    return std::make_unique<Peer>(server, config.endpoint, deadline, cancelled);
  } else {
    return std::make_unique<Peer>(server, config.endpoint.local_ip, config.endpoint.peer_ip,
                                  config.endpoint.port, limits, deadline, cancelled);
  }
}

template <class Peer>
std::unique_ptr<Peer> connect_peer(bool server, const EndpointConfig& config,
                                   wire::Deadline deadline, const std::atomic_bool& cancelled,
                                   wire::FrameLimits limits, ConnectRetry retry) {
  for (;;) {
    try {
      return connect_once<Peer>(server, config, deadline, cancelled, limits);
    } catch (const std::exception&) {
      if (server || retry == ConnectRetry::none ||
          std::chrono::steady_clock::now() >= deadline || cancelled.load())
        throw;
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
  }
}

template <class Peer>
void send_frame(Peer& peer, const EndpointConfig& config, const wire::FrameHeader& header,
                std::span<const std::byte> payload, wire::FrameLimits limits,
                wire::Deadline deadline, const std::atomic_bool& cancelled) {
  wire::IoStatus status{};
  if constexpr (requires { peer.fd(); })
    status = wire::send_frame(peer.fd(), config.key, header, payload, limits, deadline, cancelled);
  else
    status = peer.send(config.key, header, payload, deadline, cancelled);
  require(status == wire::IoStatus::success, "TP2 bootstrap send failed");
}

template <class Peer>
wire::ReceivedFrame receive_frame(Peer& peer, const EndpointConfig& config,
                                  std::span<std::byte> payload, wire::FrameLimits limits,
                                  wire::Deadline deadline, const std::atomic_bool& cancelled) {
  wire::ReceivedFrame result;
  if constexpr (requires { peer.fd(); })
    result = wire::receive_frame(peer.fd(), config.key, payload, limits, deadline, cancelled);
  else
    result = peer.receive(config.key, payload, deadline, cancelled);
  require(result.status == wire::IoStatus::success, "TP2 bootstrap receive failed");
  return result;
}

inline wire::FrameHeader bootstrap_frame(wire::MessageKind kind, const EndpointConfig& config,
                                         std::uint64_t sequence, std::uint64_t position,
                                         bool data) {
  return {kind, config.deployment, config.connection, sequence, 0, position, 1, 0, 0,
          data ? 1U : 0U, data ? 6U : 0U, wire::RemoteStatus::success};
}

}  // namespace detail

template <class Peer>
class SpmdCollective final {
 public:
  // `links`: star_links() of this rank: on rank 0 the endpoint of every
  // follower (index f - 1 for rank f), on a follower the one to rank 0.
  // `world`: 2 or 4 (MIRAGE_V41_TP_WORLD). `side`: also create a second
  // communicator for side-stream exchanges. `device`: the R4 staging and fold
  // (cuda_reduction_device(); required at world > 2, unused at world 2).
  // `limits`: the Peer's frame capacity (an RdmaPeer registers it).
  // `retry`: whether rank 0 retries its connects to the listening followers.
  SpmdCollective(std::vector<EndpointConfig> links, std::uint32_t rank, std::uint32_t world,
                 bool side, const ReductionDevice* device,
                 wire::FrameLimits limits = spmd_bootstrap_limits,
                 ConnectRetry retry = ConnectRetry::none)
      : links_(std::move(links)), rank_(rank), world_(world), side_(side), limits_(limits),
        device_(device) {
    detail::require(admitted_tp_world(world_) && rank_ < world_ &&
                        links_.size() == (rank_ == 0 ? world_ - 1 : 1U),
                    "TP SPMD collective world/rank/links differ");
    detail::require(world_ == 2 || (device_ != nullptr && device_->complete()),
                    "TP SPMD collective at world > 2 needs the R4 reduction device");
    // Followers listen; rank 0 reaches them in rank order.
    for (const auto& link : links_)
      peers_.push_back(detail::connect_peer<Peer>(rank_ != 0, link, activation_deadline(), cancelled_,
                                                  limits_, retry));
    // ids[1] is the side communicator's identity (every rank sees the same flag).
    std::array<ncclUniqueId, 2> ids{};
    const std::size_t count = side_ ? 2 : 1;
    const auto bytes = std::span(reinterpret_cast<std::byte*>(ids.data()),
                                 count * sizeof(ncclUniqueId));
    if (rank_ == 0) {
      for (std::size_t index = 0; index < count; ++index)
        detail::nccl(ncclGetUniqueId(&ids[index]), "create TP2 SPMD NCCL identity");
      // Every follower holds the identities before any rank enters init.
      for (std::size_t index = 0; index < peers_.size(); ++index)
        detail::send_frame(*peers_[index], links_[index], hello(index), bytes, limits_,
                           activation_deadline(), cancelled_);
    } else {
      const auto received = detail::receive_frame(*peers_[0], links_[0], bytes, limits_,
                                                  activation_deadline(), cancelled_);
      detail::require(received.header == hello(0) && received.payload_bytes == bytes.size(),
                      "TP2 SPMD NCCL identity differs");
    }
    detail::nccl(ncclCommInitRank(&comm_, static_cast<int>(world_), ids[0], static_cast<int>(rank_)),
                 "initialize TP2 SPMD NCCL rank");
    if (side_)
      detail::nccl(ncclCommInitRank(&side_comm_, static_cast<int>(world_), ids[1],
                                    static_cast<int>(rank_)),
                   "initialize TP2 SPMD side NCCL rank");
    if (world_ > 2) {
      staging_.reset(device_->create(world_ * spmd_reduce_chunk_bytes));
      staging_.get_deleter().device = device_;
      detail::require(staging_ != nullptr, "TP SPMD R4 staging allocation failed");
    }
    if (rank_ != 0) {
      detail::send_frame(*peers_[0], links_[0], ready(0), {}, limits_, activation_deadline(), cancelled_);
    } else {
      for (std::size_t index = 0; index < peers_.size(); ++index) {
        const auto received = detail::receive_frame(*peers_[index], links_[index], {}, limits_,
                                                    activation_deadline(), cancelled_);
        detail::require(received.header == ready(index) && received.payload_bytes == 0,
                        "TP2 SPMD peer readiness of " + rank_name(index) + " differs");
      }
    }
  }

  // The pair (world 2): one endpoint, the historical constructor.
  SpmdCollective(EndpointConfig config, std::uint32_t rank, bool side,
                 wire::FrameLimits limits = spmd_bootstrap_limits,
                 ConnectRetry retry = ConnectRetry::none, std::uint32_t world = kPairTpWorld)
      : SpmdCollective(std::vector<EndpointConfig>{std::move(config)}, rank, world, side, nullptr,
                       limits, retry) {}

  ~SpmdCollective() {
    stop_watch();
    // Destruction, like transport use and ledger reads, belongs to the owner.
    if(std::this_thread::get_id()!=owner_thread_) std::terminate();
    close_peers();
    // The staging (after its last fold) is released by its owner; an aborted
    // communicator's kernels have exited.
    if (aborted_.load()) return;
    if (side_comm_ && ncclCommDestroy(side_comm_) != ncclSuccess) std::terminate();
    if (comm_ && ncclCommDestroy(comm_) != ncclSuccess) std::terminate();
  }
  SpmdCollective(const SpmdCollective&) = delete;
  SpmdCollective& operator=(const SpmdCollective&) = delete;

  // After a local failure: aborts both communicators so a peer blocked in a
  // collective fails too; the collective is unusable afterwards. Idempotent;
  // stops the watchdog first.
  void abort() noexcept {
    stop_watch();
    abort_communicators();
    // An external abort only signals cancellation/NCCL; the owner retires
    // transport on its next abort/destruction, never concurrently with I/O.
    if(std::this_thread::get_id()==owner_thread_) close_peers();
  }

  // Fail-stop watchdog until finish(), abort() or destruction: every `period`
  // it checks both communicators for an NCCL asynchronous error (e.g. a peer
  // died inside a collective) and the bootstrap links, idle between the
  // handshake and finish(), for a peer's close (its process exited or
  // aborted). Rank 0 watches every follower, a follower rank 0; a follower's
  // death therefore fails rank 0, whose exit fails every other follower. On
  // the first failure it calls `failed` with the reason on the watchdog
  // thread (report it, arm the exit) and then aborts both communicators, so a
  // thread blocked in a collective returns.
  void watch(std::function<void(const std::string&)> failed,
             std::chrono::milliseconds period = std::chrono::milliseconds(100)) {
    detail::require(static_cast<bool>(failed) && !watchdog_.joinable() && !finished_ &&
                        !aborted_.load(),
                    "TP2 SPMD watchdog differs");
    watchdog_ = std::thread([this, failed = std::move(failed), period] {
      std::unique_lock lock(watch_mutex_);
      while (!watch_changed_.wait_for(lock, period, [this] { return stop_watch_; })) {
        lock.unlock();
        if (const auto why = failure(); !why.empty()) {
          failed(why);
          abort_communicators();
          return;
        }
        lock.lock();
      }
    });
  }

  // Owner-thread metadata observation; watchdog/external abort cannot retire
  // a peer. RDMA metadata is the first link's (the pipeline's world 2 pair).
  [[nodiscard]] std::size_t registered_bytes() const noexcept {
    std::size_t total = 0;
    if constexpr(requires(const Peer& p) { p.registered_bytes(); })
      for (const auto& peer : peers_) total += peer->registered_bytes();
    return total;
  }
  [[nodiscard]] const char* device_name() const noexcept {
    if constexpr(requires(const Peer& p) { p.device_name(); }) return peers_[0]->device_name();
    else return "";
  }
  [[nodiscard]] std::uint8_t port_number() const noexcept {
    if constexpr(requires(const Peer& p) { p.port_number(); }) return peers_[0]->port_number();
    else return 0;
  }
  [[nodiscard]] std::uint8_t gid_index() const noexcept {
    if constexpr(requires(const Peer& p) { p.gid_index(); }) return peers_[0]->gid_index();
    else return 0;
  }
  [[nodiscard]] bool side() const noexcept { return side_comm_ != nullptr && !aborted_.load(); }
  [[nodiscard]] std::uint32_t rank() const noexcept { return rank_; }
  [[nodiscard]] std::uint32_t world() const noexcept { return world_; }
  // Device bytes this collective allocated for R4 (0 at world 2), for Rule H.
  [[nodiscard]] std::size_t staging_bytes() const noexcept {
    return world_ > 2 ? world_ * spmd_reduce_chunk_bytes : 0;
  }

  // R4 sum of every rank's `count` elements (in place when input == output;
  // otherwise the buffers must not overlap).
  [[nodiscard]] bool all_reduce_fp32(const void* input, void* output, std::size_t count,
                                     void* stream) noexcept {
    if (world_ == 2)
      return usable() && input && output && count && stream &&
             ncclAllReduce(input, output, count, ncclFloat32, ncclSum, comm_,
                           reinterpret_cast<cudaStream_t>(stream)) == ncclSuccess;
    return ordered_reduce(input, output, count, ncclFloat32, 4, device_->fold_fp32, stream);
  }

  [[nodiscard]] bool all_reduce_bf16(const void* input, void* output, std::size_t count,
                                     void* stream) noexcept {
    if (world_ == 2)
      return usable() && input && output && count && stream &&
             ncclAllReduce(input, output, count, ncclBfloat16, ncclSum, comm_,
                           reinterpret_cast<cudaStream_t>(stream)) == ncclSuccess;
    return ordered_reduce(input, output, count, ncclBfloat16, 2, device_->fold_bf16, stream);
  }

  // Out-of-place (or in place: input == output + rank * count) all-gather on
  // the main communicator: output receives world * count floats in rank order.
  [[nodiscard]] bool all_gather_fp32(const void* input, void* output, std::size_t count,
                                     void* stream) noexcept {
    return usable() && input && output && count && stream &&
           ncclAllGather(input, output, count, ncclFloat32, comm_,
                         reinterpret_cast<cudaStream_t>(stream)) == ncclSuccess;
  }

  // Every rank's output receives the root's `bytes` input bytes (in place
  // when input == output; a non-root input is not read and may be null).
  [[nodiscard]] bool broadcast_bytes(const void* input, void* output, std::size_t bytes,
                                     std::uint32_t root, void* stream) noexcept {
    return usable() && output && bytes && stream && root < world_ && (input || rank_ != root) &&
           ncclBroadcast(rank_ == root ? input : output, output, bytes, ncclUint8,
                         static_cast<int>(root), comm_,
                         reinterpret_cast<cudaStream_t>(stream)) == ncclSuccess;
  }

  // In-place all-gathers (NCCL: send == recv + rank * count) as one group on
  // the side communicator.
  [[nodiscard]] bool side_all_gather_fp32(void* const* outputs, const std::size_t* counts,
                                          std::size_t count, void* stream) noexcept {
    if (!side() || !outputs || !counts || !count || !stream ||
        ncclGroupStart() != ncclSuccess)
      return false;
    bool ok = true;
    for (std::size_t index = 0; index < count && ok; ++index) {
      auto* output = static_cast<float*>(outputs[index]);
      ok = output && counts[index] &&
           ncclAllGather(output + rank_ * counts[index], output, counts[index], ncclFloat32,
                         side_comm_, reinterpret_cast<cudaStream_t>(stream)) == ncclSuccess;
    }
    return ncclGroupEnd() == ncclSuccess && ok;
  }

  // Every rank's `proof` (e.g. a digest of the tokens or the step count) is
  // compared at rank 0, which requires that all agree: rank 0 sends its proof
  // to every follower, each follower answers with its own and then checks
  // rank 0's, and rank 0 checks every answer (naming the first rank that
  // differs).
  void finish(std::uint64_t proof) {
    // The close exchange runs on the watched bootstrap links.
    stop_watch();
    detail::require(!finished_, "TP2 SPMD collective already closed");
    detail::require(!aborted_.load(), "TP2 SPMD collective was aborted");
    if (rank_ == 0) {
      for (std::size_t index = 0; index < peers_.size(); ++index)
        detail::send_frame(*peers_[index], links_[index], close(index, proof), {}, limits_,
                           frame_deadline(), cancelled_);
      std::string disagreement;
      for (std::size_t index = 0; index < peers_.size(); ++index) {
        const auto closed = detail::receive_frame(*peers_[index], links_[index], {}, limits_,
                                                  frame_deadline(), cancelled_);
        auto expected = close(index, closed.header.position);
        if (!(closed.header == expected) || closed.payload_bytes != 0)
          throw std::runtime_error("TP2 SPMD close of " + rank_name(index) + " differs");
        if (closed.header.position != proof && disagreement.empty())
          disagreement = "TP2 SPMD peer proof differs: " + rank_name(index) + " closed with " +
                         std::to_string(closed.header.position) + ", rank 0 with " +
                         std::to_string(proof);
      }
      detail::require(disagreement.empty(), disagreement);
    } else {
      const auto incoming = detail::receive_frame(*peers_[0], links_[0], {}, limits_, frame_deadline(),
                                                  cancelled_);
      detail::send_frame(*peers_[0], links_[0], close(0, proof), {}, limits_, frame_deadline(), cancelled_);
      detail::require(incoming.header == close(0, proof) && incoming.payload_bytes == 0,
                      "TP2 SPMD leader proof differs");
    }
    close_peers();
    finished_ = true;
  }

  // C hooks (opaque = this) for Plugin ActivationInputs.
  static bool reduce_fp32(void* opaque, const void* input, void* output, std::size_t count,
                          void* stream) noexcept {
    return opaque && static_cast<SpmdCollective*>(opaque)->all_reduce_fp32(input, output, count,
                                                                            stream);
  }
  static bool reduce_bf16(void* opaque, const void* input, void* output, std::size_t count,
                          void* stream) noexcept {
    return opaque && static_cast<SpmdCollective*>(opaque)->all_reduce_bf16(input, output, count,
                                                                            stream);
  }
  static bool gather_fp32(void* opaque, const void* input, void* output, std::size_t count,
                          void* stream) noexcept {
    return opaque && static_cast<SpmdCollective*>(opaque)->all_gather_fp32(input, output, count,
                                                                            stream);
  }
  static bool broadcast(void* opaque, const void* input, void* output, std::size_t bytes,
                        std::uint32_t root, void* stream) noexcept {
    return opaque && static_cast<SpmdCollective*>(opaque)->broadcast_bytes(input, output, bytes,
                                                                            root, stream);
  }
  static bool side_gather_fp32(void* opaque, void* const* outputs, const std::size_t* counts,
                               std::size_t count, void* stream) noexcept {
    return opaque && static_cast<SpmdCollective*>(opaque)->side_all_gather_fp32(outputs, counts,
                                                                                 count, stream);
  }

 private:
  // The communicators are never cleared after construction (the hooks read
  // them unsynchronized); `aborted_` gates every use instead.
  [[nodiscard]] bool usable() const noexcept { return comm_ != nullptr && !aborted_.load(); }

  // R4 at world > 2, chunked to the staging: per chunk an all-gather of every
  // rank's elements into the staging (rank r's at r * n) and the ordered fold
  // into the output. In place is exact: chunk k's fold writes only the
  // elements chunk k's all-gather already read.
  bool ordered_reduce(const void* input, void* output, std::size_t count, ncclDataType_t type,
                      std::size_t element,
                      bool (*fold)(void*, void*, std::size_t, std::uint32_t, void*) noexcept,
                      void* stream) noexcept {
    if (!usable() || !input || !output || !count || !stream || !staging_) return false;
    const auto* in = static_cast<const std::byte*>(input);
    auto* out = static_cast<std::byte*>(output);
    if (in != out && in < out + count * element && out < in + count * element) return false;
    const std::size_t step = spmd_reduce_chunk_bytes / element;
    for (std::size_t offset = 0; offset < count; offset += step) {
      const auto n = std::min(step, count - offset);
      void* staging = device_->acquire(staging_.get(), stream);
      if (!staging ||
          ncclAllGather(in + offset * element, staging, n, type, comm_,
                        reinterpret_cast<cudaStream_t>(stream)) != ncclSuccess ||
          !fold(staging_.get(), out + offset * element, n, world_, stream))
        return false;
    }
    return true;
  }

  // Frame identities of follower link `index` (each link has its own
  // connection identity at world > 2, star_links()).
  [[nodiscard]] wire::FrameHeader hello(std::size_t index) const {
    return detail::bootstrap_frame(wire::MessageKind::hello, links_[index], 1, 0, true);
  }
  [[nodiscard]] wire::FrameHeader ready(std::size_t index) const {
    return detail::bootstrap_frame(wire::MessageKind::ready, links_[index], 1, 0, false);
  }
  [[nodiscard]] wire::FrameHeader close(std::size_t index, std::uint64_t proof) const {
    return detail::bootstrap_frame(wire::MessageKind::close, links_[index], 2, proof, false);
  }
  [[nodiscard]] std::string rank_name(std::size_t index) const {
    return "rank " + std::to_string(rank_ == 0 ? index + 1 : 0);
  }

  void close_peers() noexcept {
    for (auto& peer : peers_) peer->close();
  }

  // First caller only (watchdog thread, a failing rank thread, a hook owner).
  // This path must not touch peer storage: the owner may be observing its
  // allocation ledger or using a transport that prohibits concurrent close.
  void abort_communicators() noexcept {
    cancelled_.store(true,std::memory_order_release);
    if (aborted_.exchange(true)) return;
    if (side_comm_) static_cast<void>(ncclCommAbort(side_comm_));
    if (comm_) static_cast<void>(ncclCommAbort(comm_));
  }

  void stop_watch() noexcept {
    {
      const std::lock_guard lock(watch_mutex_);
      stop_watch_ = true;
    }
    watch_changed_.notify_all();
    if (watchdog_.joinable() && watchdog_.get_id() != std::this_thread::get_id())
      watchdog_.join();
  }

  // The watchdog's checks; empty while every rank is healthy.
  [[nodiscard]] std::string failure() {
    for (auto* comm : {comm_, side_comm_}) {
      ncclResult_t state = ncclSuccess;
      if (comm == nullptr || ncclCommGetAsyncError(comm, &state) != ncclSuccess ||
          state == ncclSuccess || state == ncclInProgress)
        continue;
      std::string why = std::string("NCCL asynchronous error: ") + ncclGetErrorString(state);
      if (const char* last = ncclGetLastError(comm); last && *last)
        why += std::string(" (") + last + ")";
      return why;
    }
    if constexpr (requires(Peer& p) { p.fd(); }) {
      for (std::size_t index = 0; index < peers_.size(); ++index)
        if (peer_closed(peers_[index]->fd())) {
          if (world_ == 2) return "the peer rank closed the TP2 link (its process ended)";
          return rank_name(index) + " closed its TP link (its process ended)";
        }
    }
    return {};
  }

  const std::thread::id owner_thread_{std::this_thread::get_id()};
  std::vector<EndpointConfig> links_;
  std::uint32_t rank_{};
  std::uint32_t world_{2};
  bool side_{};
  wire::FrameLimits limits_{};
  const ReductionDevice* device_{};
  std::atomic_bool cancelled_{false};
  std::vector<std::unique_ptr<Peer>> peers_;
  ncclComm_t comm_{}, side_comm_{};
  struct ReleaseStaging final {
    const ReductionDevice* device{};
    void operator()(void* staging) const noexcept { if (device && staging) device->destroy(staging); }
  };
  std::unique_ptr<void, ReleaseStaging> staging_;
  bool finished_{};
  std::atomic_bool aborted_{false};
  std::mutex watch_mutex_;
  std::condition_variable watch_changed_;
  bool stop_watch_{};
  std::thread watchdog_;
};

}  // namespace mirage::tp2_serving
