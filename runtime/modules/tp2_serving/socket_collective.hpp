// NCCL-free collectives of one tensor-parallel rank process (module A3 of
// docs/plans/2026-10-27-tp-world-n.md: several TP4 rank processes share one
// GPU, which NCCL refuses). Same hooks, same semantics and the same bits as
// SpmdCollective at world 4:
//   - all-gather: exact bytes, rank order;
//   - all-reduce: R4 (r4_fold.hpp), the ordered fold of every rank's partial
//     gathered into the R4 staging [world][n], run by the SAME device fold
//     (ReductionDevice::fold_*) on the SAME layout as SpmdCollective, chunked
//     by the same spmd_reduce_chunk_bytes per rank;
//   - broadcast: the root's bytes;
//   - side all-gather: the same in-place gathers, one after another.
// Transport: a star relay over authenticated TCP. Every follower sends its
// chunk to rank 0, which assembles the [world][n] table and sends the whole
// table to every follower, so every rank folds (or copies) byte-identical
// gathered input in rank order. Same host: loopback; across hosts: the ring
// addresses of the --cluster links. Each link has two connections: the
// bootstrap link (PORT: hello, ready, close proof; idle in between, watched
// for a peer's close like SpmdCollective's) and a data link (PORT + 2, its
// own identity collective_mode_connection(link, "socket-data")). PORT + 1
// stays the session control link (SessionLink).
//
// Every call is synchronous on the host: the caller's stream is drained into
// pinned staging, the exchange runs on the calling thread, the result is
// uploaded on the stream (the fold stays stream-ordered). Calls are therefore
// not capturable: inside a stream capture every hook returns false (the serve
// refuses MIRAGE_V41_WINDOW_GRAPH=all with this transport; paged ranks have
// no Windows). Slow but exact: these topologies are NVMe-bound.
//
// Construction allocates everything (device R4 staging world x 8 MiB, the
// same as SpmdCollective; pinned host staging (world + 1) x 8 MiB) and does
// not touch the network, so the caller can measure its Rule H collectives
// term before any sibling process connects; connect() then forms the group.
#pragma once

#include "r4_fold.hpp"
#include "tp2_link.hpp"
#include "tp_bootstrap.hpp"
#include "tp_world.hpp"

#if __has_include(<cuda.h>)
#include <cuda.h>
#define MIRAGE_TP_SOCKET_CUDA 1
#endif

#include <sys/socket.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace mirage::tp2_serving {

// MIRAGE_V41_COLLECTIVE: "nccl" (unset or empty: the default, today's path)
// or "socket" (this file). Anything else is refused.
enum class CollectiveTransport : std::uint8_t { nccl, socket };
[[nodiscard]] inline CollectiveTransport collective_transport_from_environment(
    const char* value = std::getenv("MIRAGE_V41_COLLECTIVE")) {
  if (value == nullptr || *value == '\0' || std::string_view(value) == "nccl") return CollectiveTransport::nccl;
  if (std::string_view(value) == "socket") return CollectiveTransport::socket;
  throw std::runtime_error("MIRAGE_V41_COLLECTIVE must be nccl (default) or socket, got \"" + std::string(value) +
                           "\"");
}

// Per-rank bytes of one exchange round; equals spmd_reduce_chunk_bytes (the
// serve static_asserts it), so an all-reduce folds the same chunks.
inline constexpr std::size_t socket_chunk_bytes = std::size_t{8} << 20;
// The data connection of a link listens on the link's PORT + 2.
inline constexpr std::uint16_t socket_data_port_offset = 2;
// Bootstrap frames carry no payload; the hello's position is this word
// ("SOCKET" v1 with the chunk size), checked by every follower.
inline constexpr std::uint64_t socket_collective_word = 0x534f434b45540000ULL | (socket_chunk_bytes >> 20);
inline constexpr wire::FrameLimits socket_bootstrap_limits{0, 6, 1};

// Host-addressable buffers ("device" pointers are host pointers): CPU tests.
struct HostSocketMemory final {
  static void* allocate(std::size_t bytes) { return ::operator new(bytes); }
  static void release(void* memory) noexcept { ::operator delete(memory); }
  static bool download(void* host, const void* device, std::size_t bytes, void*) noexcept {
    std::memcpy(host, device, bytes);
    return true;
  }
  static bool upload(void* device, const void* host, std::size_t bytes, void*) noexcept {
    std::memcpy(device, host, bytes);
    return true;
  }
  static bool drain(void*) noexcept { return true; }
  static bool capturing(void*) noexcept { return false; }
};

#if defined(MIRAGE_TP_SOCKET_CUDA)
// Pinned staging on the process's context (current at construction).
struct CudaSocketMemory final {
  static void* allocate(std::size_t bytes) {
    void* host{};
    if (cuMemHostAlloc(&host, bytes, 0) != CUDA_SUCCESS)
      throw std::runtime_error("TP socket collective pinned staging allocation failed");
    return host;
  }
  static void release(void* memory) noexcept { static_cast<void>(cuMemFreeHost(memory)); }
  // Drains the stream: the bytes are this rank's partial as of the call.
  static bool download(void* host, const void* device, std::size_t bytes, void* stream) noexcept {
    return cuMemcpyDtoHAsync(host, reinterpret_cast<CUdeviceptr>(device), bytes, static_cast<CUstream>(stream)) ==
               CUDA_SUCCESS &&
           cuStreamSynchronize(static_cast<CUstream>(stream)) == CUDA_SUCCESS;
  }
  // Stream-ordered: kernels this rank enqueues next read the result.
  static bool upload(void* device, const void* host, std::size_t bytes, void* stream) noexcept {
    return cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(device), host, bytes, static_cast<CUstream>(stream)) ==
           CUDA_SUCCESS;
  }
  // The host staging may be rewritten once its uploads completed.
  static bool drain(void* stream) noexcept {
    return cuStreamSynchronize(static_cast<CUstream>(stream)) == CUDA_SUCCESS;
  }
  static bool capturing(void* stream) noexcept {
    CUstreamCaptureStatus status = CU_STREAM_CAPTURE_STATUS_NONE;
    return cuStreamIsCapturing(static_cast<CUstream>(stream), &status) != CUDA_SUCCESS ||
           status != CU_STREAM_CAPTURE_STATUS_NONE;
  }
};
#endif

template <class Peer, class Memory>
class BasicSocketCollective final {
 public:
  // `links`: star_links() of this rank (rank 0: one per follower, index f - 1
  // for rank f; a follower: its link to rank 0), with the group identity the
  // caller derived (the serve folds collective_mode_connection(.., "socket")).
  // `device`: the R4 staging and fold (cuda_reduction_device() in the serve,
  // host_reduction_device() in CPU tests). `retry`: rank 0 retries its
  // connects until the activation deadline. Allocates only; see connect().
  BasicSocketCollective(std::vector<EndpointConfig> links, std::uint32_t rank, std::uint32_t world,
                        const ReductionDevice* device, ConnectRetry retry = ConnectRetry::none)
      : links_(std::move(links)), rank_(rank), world_(world), device_(device), retry_(retry) {
    detail::require(admitted_tp_world(world_) && rank_ < world_ &&
                        links_.size() == (rank_ == 0 ? world_ - 1 : 1U),
                    "TP socket collective world/rank/links differ");
    detail::require(device_ != nullptr && device_->complete(), "TP socket collective needs the R4 reduction device");
    for (const auto& link : links_) {
      detail::require(link.endpoint.port <= 65535 - socket_data_port_offset,
                      "TP socket collective data port (PORT + 2) is outside 1024..65535");
      auto data = link;
      data.endpoint.port = static_cast<std::uint16_t>(link.endpoint.port + socket_data_port_offset);
      data.connection = collective_mode_connection(link.connection, "socket-data");
      data_links_.push_back(std::move(data));
    }
    staging_.reset(device_->create(world_ * socket_chunk_bytes));
    staging_.get_deleter().device = device_;
    detail::require(staging_ != nullptr, "TP socket collective R4 staging allocation failed");
    table_.reset(static_cast<std::byte*>(Memory::allocate(world_ * socket_chunk_bytes)));
    own_.reset(static_cast<std::byte*>(Memory::allocate(socket_chunk_bytes)));
  }
  BasicSocketCollective(const BasicSocketCollective&) = delete;
  BasicSocketCollective& operator=(const BasicSocketCollective&) = delete;

  ~BasicSocketCollective() {
    stop_watch();
    if (std::this_thread::get_id() != owner_thread_) std::terminate();
    close_peers();
  }

  // Forms the group: followers listen on PORT then PORT + 2; rank 0 reaches
  // them in rank order (retrying per `retry`), sends the hello (the transport
  // word) and collects every follower's ready. Owner thread, once.
  void connect() {
    detail::require(std::this_thread::get_id() == owner_thread_ && peers_.empty() && !aborted_.load(),
                    "TP socket collective connect differs");
    const auto deadline = activation_deadline();
    for (std::size_t index = 0; index < links_.size(); ++index) {
      peers_.push_back(detail::connect_peer<Peer>(rank_ != 0, links_[index], deadline, cancelled_,
                                                  socket_bootstrap_limits, retry_));
      data_.push_back(detail::connect_peer<Peer>(rank_ != 0, data_links_[index], deadline, cancelled_,
                                                 data_limits(), retry_));
    }
    if (rank_ == 0) {
      for (std::size_t index = 0; index < peers_.size(); ++index)
        detail::send_frame(*peers_[index], links_[index], hello(index), {}, socket_bootstrap_limits, deadline,
                           cancelled_);
      for (std::size_t index = 0; index < peers_.size(); ++index) {
        const auto received = detail::receive_frame(*peers_[index], links_[index], {}, socket_bootstrap_limits,
                                                    deadline, cancelled_);
        detail::require(received.header == ready(index) && received.payload_bytes == 0,
                        "TP socket collective readiness of " + rank_name(index) + " differs");
      }
    } else {
      const auto received =
          detail::receive_frame(*peers_[0], links_[0], {}, socket_bootstrap_limits, deadline, cancelled_);
      detail::require(received.header.position == socket_collective_word,
                      "TP socket collective transport differs from rank 0's (MIRAGE_V41_COLLECTIVE)");
      detail::require(received.header == hello(0) && received.payload_bytes == 0,
                      "TP socket collective hello differs");
      detail::send_frame(*peers_[0], links_[0], ready(0), {}, socket_bootstrap_limits, deadline, cancelled_);
    }
    connected_.store(true);
  }

  // After a local failure: every current and later call fails, a peer blocked
  // in a call fails once this rank's links close. Idempotent.
  void abort() noexcept {
    stop_watch();
    cancel();
    if (std::this_thread::get_id() == owner_thread_) {
      const std::unique_lock lock(call_mutex_, std::try_to_lock);
      if (lock.owns_lock()) close_peers();
    }
  }

  // Fail-stop watchdog until finish(), abort() or destruction: every
  // `period` the idle bootstrap links are probed for a peer's close (rank 0
  // watches every follower, a follower rank 0). On the first failure it calls
  // `failed` on the watchdog thread and cancels every call.
  void watch(std::function<void(const std::string&)> failed,
             std::chrono::milliseconds period = std::chrono::milliseconds(100)) {
    detail::require(static_cast<bool>(failed) && connected_ && !watchdog_.joinable() && !finished_ &&
                        !aborted_.load(),
                    "TP socket collective watchdog differs");
    watchdog_ = std::thread([this, failed = std::move(failed), period] {
      std::unique_lock lock(watch_mutex_);
      while (!watch_changed_.wait_for(lock, period, [this] { return stop_watch_; })) {
        lock.unlock();
        if (const auto why = failure(); !why.empty()) {
          failed(why);
          cancel();
          return;
        }
        lock.lock();
      }
    });
  }

  [[nodiscard]] std::uint32_t rank() const noexcept { return rank_; }
  [[nodiscard]] std::uint32_t world() const noexcept { return world_; }
  // Device bytes of the R4 staging (SpmdCollective's, for Rule H).
  [[nodiscard]] std::size_t staging_bytes() const noexcept { return world_ * socket_chunk_bytes; }
  // Pinned host staging bytes (they lower MemAvailable; the collectives term covers them).
  [[nodiscard]] std::size_t pinned_bytes() const noexcept { return (world_ + 1) * socket_chunk_bytes; }
  [[nodiscard]] std::uint64_t calls() const noexcept { return calls_.load(); }

  [[nodiscard]] bool all_reduce_fp32(const void* input, void* output, std::size_t count, void* stream) noexcept {
    return guarded([&] { return reduce(input, output, count, Kind::sum_fp32, 4, device_->fold_fp32, stream); });
  }
  [[nodiscard]] bool all_reduce_bf16(const void* input, void* output, std::size_t count, void* stream) noexcept {
    return guarded([&] { return reduce(input, output, count, Kind::sum_bf16, 2, device_->fold_bf16, stream); });
  }
  // Out-of-place or in place (input == output + rank * count): output
  // receives world * count floats in rank order.
  [[nodiscard]] bool all_gather_fp32(const void* input, void* output, std::size_t count, void* stream) noexcept {
    return guarded([&] { return gather(input, static_cast<float*>(output), count, stream); });
  }
  // Every rank's output receives the root's `bytes` input bytes (in place
  // when input == output; a non-root input is not read and may be null).
  [[nodiscard]] bool broadcast_bytes(const void* input, void* output, std::size_t bytes, std::uint32_t root,
                                     void* stream) noexcept {
    return guarded([&] { return broadcast_impl(input, static_cast<std::byte*>(output), bytes, root, stream); });
  }
  // SpmdCollective's side-communicator group: in-place gathers, one after another.
  [[nodiscard]] bool side_all_gather_fp32(void* const* outputs, const std::size_t* counts, std::size_t count,
                                          void* stream) noexcept {
    if (!outputs || !counts || !count) return false;
    for (std::size_t index = 0; index < count; ++index) {
      auto* output = static_cast<float*>(outputs[index]);
      if (!output || !counts[index] || !all_gather_fp32(output + rank_ * counts[index], output, counts[index], stream))
        return false;
    }
    return true;
  }

  // SpmdCollective::finish: every rank's proof is compared at rank 0 on the
  // bootstrap links; then every link closes.
  void finish(std::uint64_t proof) {
    stop_watch();
    detail::require(!finished_ && connected_, "TP socket collective already closed or never connected");
    detail::require(!aborted_.load(), "TP socket collective was aborted");
    const std::lock_guard lock(call_mutex_);
    if (rank_ == 0) {
      for (std::size_t index = 0; index < peers_.size(); ++index)
        detail::send_frame(*peers_[index], links_[index], close(index, proof), {}, socket_bootstrap_limits,
                           frame_deadline(), cancelled_);
      std::string disagreement;
      for (std::size_t index = 0; index < peers_.size(); ++index) {
        const auto closed = detail::receive_frame(*peers_[index], links_[index], {}, socket_bootstrap_limits,
                                                  frame_deadline(), cancelled_);
        if (!(closed.header == close(index, closed.header.position)) || closed.payload_bytes != 0)
          throw std::runtime_error("TP socket collective close of " + rank_name(index) + " differs");
        if (closed.header.position != proof && disagreement.empty())
          disagreement = "TP socket collective peer proof differs: " + rank_name(index) + " closed with " +
                         std::to_string(closed.header.position) + ", rank 0 with " + std::to_string(proof);
      }
      detail::require(disagreement.empty(), disagreement);
    } else {
      const auto incoming = detail::receive_frame(*peers_[0], links_[0], {}, socket_bootstrap_limits,
                                                  frame_deadline(), cancelled_);
      detail::send_frame(*peers_[0], links_[0], close(0, proof), {}, socket_bootstrap_limits, frame_deadline(),
                         cancelled_);
      detail::require(incoming.header == close(0, proof) && incoming.payload_bytes == 0,
                      "TP socket collective leader proof differs");
    }
    close_peers();
    finished_ = true;
  }

  // C hooks (opaque = this), SpmdCollective's signatures.
  static bool reduce_fp32(void* opaque, const void* input, void* output, std::size_t count, void* stream) noexcept {
    return opaque && static_cast<BasicSocketCollective*>(opaque)->all_reduce_fp32(input, output, count, stream);
  }
  static bool reduce_bf16(void* opaque, const void* input, void* output, std::size_t count, void* stream) noexcept {
    return opaque && static_cast<BasicSocketCollective*>(opaque)->all_reduce_bf16(input, output, count, stream);
  }
  static bool gather_fp32(void* opaque, const void* input, void* output, std::size_t count, void* stream) noexcept {
    return opaque && static_cast<BasicSocketCollective*>(opaque)->all_gather_fp32(input, output, count, stream);
  }
  static bool broadcast(void* opaque, const void* input, void* output, std::size_t bytes, std::uint32_t root,
                        void* stream) noexcept {
    return opaque &&
           static_cast<BasicSocketCollective*>(opaque)->broadcast_bytes(input, output, bytes, root, stream);
  }
  static bool side_gather_fp32(void* opaque, void* const* outputs, const std::size_t* counts, std::size_t count,
                               void* stream) noexcept {
    return opaque &&
           static_cast<BasicSocketCollective*>(opaque)->side_all_gather_fp32(outputs, counts, count, stream);
  }

 private:
  enum class Kind : std::uint32_t { sum_fp32 = 1, sum_bf16 = 2, gather_fp32 = 3, broadcast = 4 };
  struct Shape final {
    Kind kind{};
    std::uint64_t count{};   // the call's elements (bytes for a broadcast)
    std::uint64_t offset{};  // this round's first element
    std::uint64_t n{};       // this round's elements
    std::uint32_t root{};
    std::size_t element{};
  };

  // Every hook: one call at a time (one reader and writer per connection
  // direction), not inside a capture, fail-closed on any error.
  template <class Body>
  bool guarded(Body&& body) noexcept {
    try {
      const std::lock_guard lock(call_mutex_);
      if (!usable()) return false;
      if (!body()) {
        cancel();
        return false;
      }
      ++calls_;
      return true;
    } catch (...) {
      cancel();
      return false;
    }
  }
  [[nodiscard]] bool usable() const noexcept { return connected_ && !finished_ && !aborted_.load(); }

  bool reduce(const void* input, void* output, std::size_t count, Kind kind, std::size_t element,
              bool (*fold)(void*, void*, std::size_t, std::uint32_t, void*) noexcept, void* stream) {
    if (!input || !output || !count || !stream || Memory::capturing(stream)) return false;
    const auto* in = static_cast<const std::byte*>(input);
    auto* out = static_cast<std::byte*>(output);
    if (in != out && in < out + count * element && out < in + count * element) return false;
    const auto sequence = next_sequence();
    const std::size_t step = socket_chunk_bytes / element;
    for (std::size_t offset = 0; offset < count; offset += step) {
      const auto n = std::min(step, count - offset);
      const Shape shape{kind, count, offset, n, 0, element};
      if (!Memory::download(contribution(), in + offset * element, n * element, stream)) return false;
      exchange(sequence, shape);
      // The device fold of the gathered [world][n] table, as SpmdCollective's
      // ordered_reduce runs it on NCCL's all-gather output.
      void* staging = device_->acquire(staging_.get(), stream);
      if (!staging || !Memory::upload(staging, table_.get(), world_ * n * element, stream) ||
          !Memory::drain(stream) || !fold(staging_.get(), out + offset * element, n, world_, stream))
        return false;
    }
    return true;
  }

  bool gather(const void* input, float* output, std::size_t count, void* stream) {
    if (!input || !output || !count || !stream || Memory::capturing(stream)) return false;
    const auto* in = static_cast<const float*>(input);
    // In place only as NCCL admits it: input == output + rank * count.
    if (in != output + rank_ * count && reinterpret_cast<const std::byte*>(in) <
                                            reinterpret_cast<const std::byte*>(output + world_ * count) &&
        reinterpret_cast<const std::byte*>(output) < reinterpret_cast<const std::byte*>(in + count))
      return false;
    const auto sequence = next_sequence();
    const std::size_t step = socket_chunk_bytes / sizeof(float);
    for (std::size_t offset = 0; offset < count; offset += step) {
      const auto n = std::min(step, count - offset);
      const Shape shape{Kind::gather_fp32, count, offset, n, 0, sizeof(float)};
      if (!Memory::download(contribution(), in + offset, n * sizeof(float), stream)) return false;
      exchange(sequence, shape);
      for (std::uint32_t part = 0; part < world_; ++part)
        if (!Memory::upload(output + part * count + offset, table_.get() + part * n * sizeof(float),
                            n * sizeof(float), stream))
          return false;
      if (!Memory::drain(stream)) return false;
    }
    return true;
  }

  bool broadcast_impl(const void* input, std::byte* output, std::size_t bytes, std::uint32_t root, void* stream) {
    if (!output || !bytes || !stream || root >= world_ || (!input && rank_ == root) || Memory::capturing(stream))
      return false;
    const auto* in = static_cast<const std::byte*>(input);
    const auto sequence = next_sequence();
    for (std::size_t offset = 0; offset < bytes; offset += socket_chunk_bytes) {
      const auto n = std::min(socket_chunk_bytes, bytes - offset);
      const Shape shape{Kind::broadcast, bytes, offset, n, root, 1};
      if (rank_ == root && !Memory::download(contribution(), in + offset, n, stream)) return false;
      exchange(sequence, shape);
      if (!Memory::upload(output + offset, table_.get(), n, stream) || !Memory::drain(stream)) return false;
    }
    return true;
  }

  // Where this rank's round input goes: rank 0 assembles in table slot 0 (a
  // broadcast's bytes at the table's start), a follower stages it apart.
  [[nodiscard]] std::byte* contribution() noexcept { return rank_ == 0 ? table_.get() : own_.get(); }
  [[nodiscard]] std::uint64_t next_sequence() noexcept { return ++sequence_; }

  // One round. Afterwards table_ holds, on every rank, the same bytes: the
  // [world][n] partials in rank order, or the root's n broadcast bytes.
  void exchange(std::uint64_t sequence, const Shape& shape) {
    const auto deadline = data_deadline();
    const auto part = shape.n * shape.element;
    const bool broadcast = shape.kind == Kind::broadcast;
    const auto result_bytes = broadcast ? part : world_ * part;
    if (rank_ == 0) {
      for (std::size_t index = 0; index < data_.size(); ++index) {
        const auto follower = static_cast<std::uint32_t>(index + 1);
        const bool contributes = !broadcast || follower == shape.root;
        const auto into = std::span(broadcast ? table_.get() : table_.get() + follower * part, contributes ? part : 0);
        const auto received = detail::receive_frame(*data_[index], data_links_[index], into, data_limits(), deadline,
                                                    cancelled_);
        detail::require(received.header == frame(wire::MessageKind::execute, index, sequence, shape) &&
                            received.payload_bytes == into.size(),
                        "TP socket collective call of " + rank_name(index) +
                            " differs (kind, count, root or call order)");
      }
      for (std::size_t index = 0; index < data_.size(); ++index)
        detail::send_frame(*data_[index], data_links_[index], frame(wire::MessageKind::result, index, sequence, shape),
                           std::span<const std::byte>(table_.get(), result_bytes), data_limits(), deadline,
                           cancelled_);
      return;
    }
    const bool contributes = !broadcast || rank_ == shape.root;
    detail::send_frame(*data_[0], data_links_[0], frame(wire::MessageKind::execute, 0, sequence, shape),
                       std::span<const std::byte>(own_.get(), contributes ? part : 0), data_limits(), deadline,
                       cancelled_);
    const auto received = detail::receive_frame(*data_[0], data_links_[0], std::span(table_.get(), result_bytes),
                                                data_limits(), deadline, cancelled_);
    detail::require(received.header == frame(wire::MessageKind::result, 0, sequence, shape) &&
                        received.payload_bytes == result_bytes,
                    "TP socket collective result of rank 0 differs");
    // Rank 0 relays this rank's own bytes back unchanged.
    detail::require(std::memcmp(broadcast ? table_.get() : table_.get() + rank_ * part, own_.get(),
                                contributes ? part : 0) == 0,
                    "TP socket collective relayed partial differs");
  }

  // Data frame identity: the call (sequence), its total count (session_id),
  // the round's offset (position), kind (owner), root (node) and elements
  // (domain, <= 2^23); the link identity binds the group and the world.
  [[nodiscard]] wire::FrameHeader frame(wire::MessageKind kind, std::size_t index, std::uint64_t sequence,
                                        const Shape& shape) const {
    return {kind, data_links_[index].deployment, data_links_[index].connection, sequence, shape.count,
            shape.offset, static_cast<std::uint32_t>(shape.kind), shape.root,
            static_cast<std::uint32_t>(shape.n), 0, 0, wire::RemoteStatus::success};
  }
  [[nodiscard]] wire::FrameLimits data_limits() const noexcept { return {world_ * socket_chunk_bytes, 0, 0}; }
  // A call waits for the slowest rank: at least the per-frame 300 s, and the
  // activation deadline (MIRAGE_TP2_ACTIVATION_DEADLINE_S) where that is
  // longer (the first call after activations that differ in length).
  [[nodiscard]] static wire::Deadline data_deadline() { return std::max(frame_deadline(), activation_deadline()); }

  [[nodiscard]] wire::FrameHeader hello(std::size_t index) const {
    return detail::bootstrap_frame(wire::MessageKind::hello, links_[index], 1, socket_collective_word, false);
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

  // Any thread: fails this rank's calls and shuts the data connections down
  // (the fds stay owned and open until close_peers), so a peer blocked in a
  // call fails at once instead of at its deadline.
  void cancel() noexcept {
    cancelled_.store(true, std::memory_order_release);
    if (aborted_.exchange(true) || !connected_.load()) return;
    if constexpr (requires(Peer& p) { p.fd(); })
      for (const auto& peer : data_) static_cast<void>(::shutdown(peer->fd(), SHUT_RDWR));
  }
  void close_peers() noexcept {
    for (auto& peer : peers_) peer->close();
    for (auto& peer : data_) peer->close();
  }
  void stop_watch() noexcept {
    {
      const std::lock_guard lock(watch_mutex_);
      stop_watch_ = true;
    }
    watch_changed_.notify_all();
    if (watchdog_.joinable() && watchdog_.get_id() != std::this_thread::get_id()) watchdog_.join();
  }
  [[nodiscard]] std::string failure() const {
    if constexpr (requires(Peer& p) { p.fd(); }) {
      for (std::size_t index = 0; index < peers_.size(); ++index)
        if (peer_closed(peers_[index]->fd())) return rank_name(index) + " closed its TP link (its process ended)";
    }
    return {};
  }

  struct ReleaseStaging final {
    const ReductionDevice* device{};
    void operator()(void* staging) const noexcept {
      if (device && staging) device->destroy(staging);
    }
  };
  struct ReleaseHost final {
    void operator()(std::byte* memory) const noexcept {
      if (memory) Memory::release(memory);
    }
  };

  const std::thread::id owner_thread_{std::this_thread::get_id()};
  std::vector<EndpointConfig> links_, data_links_;
  std::uint32_t rank_{};
  std::uint32_t world_{4};
  const ReductionDevice* device_{};
  ConnectRetry retry_{ConnectRetry::none};
  std::atomic_bool cancelled_{false};
  std::atomic_bool aborted_{false};
  std::vector<std::unique_ptr<Peer>> peers_, data_;
  std::unique_ptr<void, ReleaseStaging> staging_;
  std::unique_ptr<std::byte, ReleaseHost> table_, own_;
  std::mutex call_mutex_;
  std::uint64_t sequence_{1000};
  std::atomic<std::uint64_t> calls_{};
  std::atomic_bool connected_{false};
  bool finished_{};
  std::mutex watch_mutex_;
  std::condition_variable watch_changed_;
  bool stop_watch_{};
  std::thread watchdog_;
};

#if defined(MIRAGE_TP_SOCKET_CUDA)
template <class Peer>
using SocketCollective = BasicSocketCollective<Peer, CudaSocketMemory>;
#endif
template <class Peer>
using HostSocketCollective = BasicSocketCollective<Peer, HostSocketMemory>;

}  // namespace mirage::tp2_serving
