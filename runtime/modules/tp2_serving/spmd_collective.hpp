// NCCL collectives of one TP2 rank (shared by the V4-0731 harness and the
// V4.1 server). The pair bootstraps over an authenticated peer link on PORT:
// rank 0 creates the NCCL identities and sends them (hello), rank 1 confirms
// (ready) after its communicator exists, and finish() exchanges a close proof
// that both ranks must agree on. `Peer` is the private-link transport: the
// TCP expert_transport::PeerConnection or the RDMA expert_transport::RdmaPeer.
// watch() adds a fail-stop watchdog for serving processes (peer death, NCCL
// asynchronous errors). Include only in targets built with NCCL.
#pragma once

#include "tp2_link.hpp"

#include <nccl.h>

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

namespace mirage::tp2_serving {

// Bootstrap frames carry at most two NCCL identities; their header declares
// one token and six routes (the historical hello layout).
inline constexpr wire::FrameLimits spmd_bootstrap_limits{2 * sizeof(ncclUniqueId), 6, 1};

// Rank 0's connect to the listening rank 1: fail at once (the caller starts
// rank 1 first), or retry until the activation deadline (rank 1 may still be
// starting; the transport itself never retries).
enum class ConnectRetry : std::uint8_t { none, until_deadline };

namespace detail {

inline void nccl(ncclResult_t status, const char* why) {
  if (status != ncclSuccess)
    throw std::runtime_error(std::string(why) + ": " + ncclGetErrorString(status));
}

inline void require(bool condition, const char* why) {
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
  // `world`: from MIRAGE_V41_TP_WORLD (serve admits 2 until R1). Bootstrap and
  // SessionLink remain a single peer until R1; ncclCommInitRank uses `world`.
  // `side`: also create a second communicator for side-stream exchanges.
  // `limits`: the Peer's frame capacity (an RdmaPeer registers it).
  // `retry`: whether rank 0 retries its connect to the listening rank 1.
  SpmdCollective(EndpointConfig config, std::uint32_t rank, bool side,
                 wire::FrameLimits limits = spmd_bootstrap_limits,
                 ConnectRetry retry = ConnectRetry::none,
                 std::uint32_t world = 2)
      : config_(std::move(config)), rank_(rank), world_(world), side_(side),
        limits_(limits),
        peer_(detail::connect_peer<Peer>(rank == 1, config_, activation_deadline(), cancelled_,
                                         limits_, retry)) {
    detail::require(world_ >= 2 && (world_ % 2) == 0 && rank_ < world_,
                    "TP2 SPMD collective world/rank differs");
    // ids[1] is the side communicator's identity (both ranks see the same flag).
    std::array<ncclUniqueId, 2> ids{};
    const std::size_t count = side_ ? 2 : 1;
    const auto bytes = std::span(reinterpret_cast<std::byte*>(ids.data()),
                                 count * sizeof(ncclUniqueId));
    const auto hello = detail::bootstrap_frame(wire::MessageKind::hello, config_, 1, 0, true);
    if (rank_ == 0) {
      for (std::size_t index = 0; index < count; ++index)
        detail::nccl(ncclGetUniqueId(&ids[index]), "create TP2 SPMD NCCL identity");
      detail::send_frame(*peer_, config_, hello, bytes, limits_, activation_deadline(),
                         cancelled_);
    } else {
      const auto received = detail::receive_frame(*peer_, config_, bytes, limits_,
                                                  activation_deadline(), cancelled_);
      detail::require(received.header == hello && received.payload_bytes == bytes.size(),
                      "TP2 SPMD NCCL identity differs");
    }
    detail::nccl(ncclCommInitRank(&comm_, static_cast<int>(world_), ids[0], static_cast<int>(rank_)),
                 "initialize TP2 SPMD NCCL rank");
    if (side_)
      detail::nccl(ncclCommInitRank(&side_comm_, static_cast<int>(world_), ids[1],
                                    static_cast<int>(rank_)),
                   "initialize TP2 SPMD side NCCL rank");
    const auto ready = detail::bootstrap_frame(wire::MessageKind::ready, config_, 1, 0, false);
    if (rank_ == 1) {
      detail::send_frame(*peer_, config_, ready, {}, limits_, activation_deadline(), cancelled_);
    } else {
      const auto received = detail::receive_frame(*peer_, config_, {}, limits_,
                                                  activation_deadline(), cancelled_);
      detail::require(received.header == ready && received.payload_bytes == 0,
                      "TP2 SPMD peer readiness differs");
    }
  }

  ~SpmdCollective() {
    stop_watch();
    // Destruction, like transport use and ledger reads, belongs to the owner.
    if(std::this_thread::get_id()!=owner_thread_) std::terminate();
    peer_->close();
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
    if(std::this_thread::get_id()==owner_thread_) peer_->close();
  }

  // Fail-stop watchdog until finish(), abort() or destruction: every `period`
  // it checks both communicators for an NCCL asynchronous error (e.g. the peer
  // died inside a collective) and the bootstrap link, idle between the
  // handshake and finish(), for the peer's close (the peer process exited or
  // aborted). On the first failure it calls `failed` with the reason on the
  // watchdog thread (report it, arm the exit) and then aborts both
  // communicators, so a thread blocked in a collective returns.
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

  // Owner-thread metadata observation; watchdog/external abort cannot retire peer.
  [[nodiscard]] std::size_t registered_bytes() const noexcept {
    if constexpr(requires { peer_->registered_bytes(); }) return peer_->registered_bytes();
    else return 0;
  }
  [[nodiscard]] const char* device_name() const noexcept {
    if constexpr(requires { peer_->device_name(); }) return peer_->device_name();
    else return "";
  }
  [[nodiscard]] std::uint8_t port_number() const noexcept {
    if constexpr(requires { peer_->port_number(); }) return peer_->port_number();
    else return 0;
  }
  [[nodiscard]] std::uint8_t gid_index() const noexcept {
    if constexpr(requires { peer_->gid_index(); }) return peer_->gid_index();
    else return 0;
  }
  [[nodiscard]] bool side() const noexcept { return side_comm_ != nullptr && !aborted_.load(); }
  [[nodiscard]] std::uint32_t rank() const noexcept { return rank_; }
  [[nodiscard]] std::uint32_t world() const noexcept { return world_; }

  [[nodiscard]] bool all_reduce_fp32(const void* input, void* output, std::size_t count,
                                     void* stream) noexcept {
    return usable() && input && output && count && stream &&
           ncclAllReduce(input, output, count, ncclFloat32, ncclSum, comm_,
                         reinterpret_cast<cudaStream_t>(stream)) == ncclSuccess;
  }

  [[nodiscard]] bool all_reduce_bf16(const void* input, void* output, std::size_t count,
                                     void* stream) noexcept {
    return usable() && input && output && count && stream &&
           ncclAllReduce(input, output, count, ncclBfloat16, ncclSum, comm_,
                         reinterpret_cast<cudaStream_t>(stream)) == ncclSuccess;
  }

  // Out-of-place (or in place: input == output + rank * count) all-gather on
  // the main communicator.
  [[nodiscard]] bool all_gather_fp32(const void* input, void* output, std::size_t count,
                                     void* stream) noexcept {
    return usable() && input && output && count && stream &&
           ncclAllGather(input, output, count, ncclFloat32, comm_,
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

  // Both ranks exchange `proof` (e.g. a digest of the tokens or the step
  // count) and require that it matches.
  void finish(std::uint64_t proof) {
    // The close exchange runs on the watched bootstrap link.
    stop_watch();
    detail::require(!finished_, "TP2 SPMD collective already closed");
    detail::require(!aborted_.load(), "TP2 SPMD collective was aborted");
    const auto close = detail::bootstrap_frame(wire::MessageKind::close, config_, 2, proof, false);
    if (rank_ == 0) {
      detail::send_frame(*peer_, config_, close, {}, limits_, frame_deadline(), cancelled_);
      const auto closed = detail::receive_frame(*peer_, config_, {}, limits_, frame_deadline(),
                                                cancelled_);
      detail::require(closed.header == close && closed.payload_bytes == 0,
                      "TP2 SPMD peer proof differs");
    } else {
      const auto incoming = detail::receive_frame(*peer_, config_, {}, limits_, frame_deadline(),
                                                  cancelled_);
      detail::require(incoming.header == close && incoming.payload_bytes == 0,
                      "TP2 SPMD leader proof differs");
      detail::send_frame(*peer_, config_, close, {}, limits_, frame_deadline(), cancelled_);
    }
    peer_->close();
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
  static bool side_gather_fp32(void* opaque, void* const* outputs, const std::size_t* counts,
                               std::size_t count, void* stream) noexcept {
    return opaque && static_cast<SpmdCollective*>(opaque)->side_all_gather_fp32(outputs, counts,
                                                                                 count, stream);
  }

 private:
  // The communicators are never cleared after construction (the hooks read
  // them unsynchronized); `aborted_` gates every use instead.
  [[nodiscard]] bool usable() const noexcept { return comm_ != nullptr && !aborted_.load(); }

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

  // The watchdog's checks; empty while the pair is healthy.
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
    if constexpr (requires { peer_->fd(); }) {
      if (peer_closed(peer_->fd())) return "the peer rank closed the TP2 link (its process ended)";
    }
    return {};
  }

  const std::thread::id owner_thread_{std::this_thread::get_id()};
  EndpointConfig config_;
  std::uint32_t rank_{};
  std::uint32_t world_{2};
  bool side_{};
  wire::FrameLimits limits_{};
  std::atomic_bool cancelled_{false};
  std::unique_ptr<Peer> peer_;
  ncclComm_t comm_{}, side_comm_{};
  bool finished_{};
  std::atomic_bool aborted_{false};
  std::mutex watch_mutex_;
  std::condition_variable watch_changed_;
  bool stop_watch_{};
  std::thread watchdog_;
};

}  // namespace mirage::tp2_serving
