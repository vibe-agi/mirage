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
//
// Shared-memory mode (MIRAGE_V41_COLLECTIVE=shm, module S2; shm_collective.hpp):
// the same calls, rounds, chunking, [world][n] table and device fold, but the
// ranks on one host exchange a round through their shared segments (each rank
// writes its part into its own segment, publishes the round and its shape,
// and reads its co-located peers' parts from theirs); ranks on other hosts are
// reached hierarchically: each host's leader (its lowest rank) assembles its
// host's parts, the remote leaders exchange them with rank 0 over the data
// links (one frame each way per round: the host's parts to rank 0, the other
// hosts' parts back), and the leader publishes the assembled table to its
// host. Rank 0 sends the host plan in its
// hello. Construction then creates this rank's segment (2 x world x 8 MiB,
// instead of the pinned host staging) and registers it with Memory (pinned
// for the copies when the platform admits it; plain mapped memory otherwise:
// the same bytes either way). Every shared wait has a timeout slice and
// re-checks the abort flags, the awaited peer's liveness and the TCP links,
// so a dead peer or a disagreeing call fails every rank within seconds.
//
// The download/upload seam (Memory) is where a CUDA IPC variant would plug
// in (device slots instead of host slots; see the S2 section of the plan);
// on GB10 both are copies within the same DRAM.
#pragma once

#include "r4_fold.hpp"
#include "shm_collective.hpp"
#include "tp2_link.hpp"
#include "tp_bootstrap.hpp"
#include "tp_world.hpp"

#if __has_include(<cuda.h>)
#include <cuda.h>
#define MIRAGE_TP_SOCKET_CUDA 1
#endif

#include <sys/socket.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace mirage::tp2_serving {

// MIRAGE_V41_COLLECTIVE: "nccl" (unset or empty: the default, today's path),
// "socket" (this file over TCP only) or "shm" (this file, shared memory
// between the ranks of one host, TCP between hosts). Anything else is refused.
enum class CollectiveTransport : std::uint8_t { nccl, socket, shm };
[[nodiscard]] inline CollectiveTransport collective_transport_from_environment(
    const char* value = std::getenv("MIRAGE_V41_COLLECTIVE")) {
  if (value == nullptr || *value == '\0' || std::string_view(value) == "nccl") return CollectiveTransport::nccl;
  if (std::string_view(value) == "socket") return CollectiveTransport::socket;
  if (std::string_view(value) == "shm") return CollectiveTransport::shm;
  throw std::runtime_error("MIRAGE_V41_COLLECTIVE must be nccl (default), socket or shm, got \"" +
                           std::string(value) + "\"");
}
[[nodiscard]] constexpr std::string_view collective_transport_name(CollectiveTransport transport) noexcept {
  return transport == CollectiveTransport::shm ? "shm" : transport == CollectiveTransport::socket ? "socket" : "nccl";
}

// Per-rank bytes of one exchange round; equals spmd_reduce_chunk_bytes (the
// serve static_asserts it), so an all-reduce folds the same chunks.
inline constexpr std::size_t socket_chunk_bytes = std::size_t{8} << 20;
// The data connection of a link listens on the link's PORT + 2.
inline constexpr std::uint16_t socket_data_port_offset = 2;
// Bootstrap frames carry no payload; the hello's position is this word
// ("SOCKET" v1 with the chunk size), checked by every follower.
inline constexpr std::uint64_t socket_collective_word = 0x534f434b45540000ULL | (socket_chunk_bytes >> 20);
// Shared-memory mode's hello word ("SHMCOL" v1 with the chunk size); its
// session_id carries rank 0's ShmHostPlan code.
inline constexpr std::uint64_t shm_collective_word = 0x53484d434f4c0000ULL | (socket_chunk_bytes >> 20);

// Shared-memory mode (MIRAGE_V41_COLLECTIVE=shm) of BasicSocketCollective.
struct ShmCollectiveOptions final {
  // The group's wire identity, the same on every rank (the serve: the
  // --cluster connection after its transforms, before star_links); names the
  // segments together with the links' key and deployment.
  wire::Digest group{};
  // Rank 0: the host plan it sends in its hello (shm_plan_from_links in the
  // serve). Followers: empty (they run rank 0's plan).
  std::optional<ShmHostPlan> plan;
  // Followers: refuse a plan that contradicts this rank's own link (its link
  // to rank 0 is a loopback pair exactly when it shares rank 0's host). Off
  // only in tests that emulate several hosts on one.
  bool check_follower_link{true};
};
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
  // Shared segments need no registration for host copies.
  static bool register_host(void*, std::size_t) noexcept { return true; }
  static void unregister_host(void*) noexcept {}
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
  // Pins a shared segment's mapping for the DMA copies (false: the copies
  // run from plain mapped memory, the same bytes, slower).
  static bool register_host(void* memory, std::size_t bytes) noexcept {
    return cuMemHostRegister(memory, bytes, CU_MEMHOSTREGISTER_PORTABLE) == CUDA_SUCCESS;
  }
  static void unregister_host(void* memory) noexcept { static_cast<void>(cuMemHostUnregister(memory)); }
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
  // `shm`: shared-memory mode (see ShmCollectiveOptions); creates this
  // rank's segment here (before any connect).
  BasicSocketCollective(std::vector<EndpointConfig> links, std::uint32_t rank, std::uint32_t world,
                        const ReductionDevice* device, ConnectRetry retry = ConnectRetry::none,
                        std::optional<ShmCollectiveOptions> shm = std::nullopt)
      : links_(std::move(links)), rank_(rank), world_(world), device_(device), retry_(retry), shm_(std::move(shm)) {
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
    stats_.label = "rank=" + std::to_string(rank_) + " transport=" + (shm_ ? "shm" : "socket");
    staging_.reset(device_->create(world_ * socket_chunk_bytes));
    staging_.get_deleter().device = device_;
    detail::require(staging_ != nullptr, "TP socket collective R4 staging allocation failed");
    if (shm_) {
      detail::require(world_ <= ShmHostPlan{}.host.size(), "TP shm collective world differs");
      detail::require(rank_ == 0 ? shm_->plan.has_value() && shm_->plan->valid() && shm_->plan->world == world_
                                 : !shm_->plan.has_value(),
                      "TP shm collective: rank 0 (only) brings the host plan");
      own_segment_ = ShmSegment::create(segment_digest(rank_), world_, rank_, socket_chunk_bytes);
      registered_[rank_] = Memory::register_host(own_segment_.base(), own_segment_.bytes());
      segments_[rank_] = &own_segment_;
      return;
    }
    table_.reset(static_cast<std::byte*>(Memory::allocate(world_ * socket_chunk_bytes)));
    own_.reset(static_cast<std::byte*>(Memory::allocate(socket_chunk_bytes)));
  }
  BasicSocketCollective(const BasicSocketCollective&) = delete;
  BasicSocketCollective& operator=(const BasicSocketCollective&) = delete;

  ~BasicSocketCollective() {
    stop_watch();
    if (std::this_thread::get_id() != owner_thread_) std::terminate();
    close_peers();
    for (std::uint32_t part = 0; part < world_; ++part)
      if (segments_[part] != nullptr && registered_[part]) Memory::unregister_host(segments_[part]->base());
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
      if (shm_) plan_ = *shm_->plan;
      for (std::size_t index = 0; index < peers_.size(); ++index)
        detail::send_frame(*peers_[index], links_[index], hello(index), {}, socket_bootstrap_limits, deadline,
                           cancelled_);
      if (shm_) open_host_segments();
      for (std::size_t index = 0; index < peers_.size(); ++index) {
        const auto received = detail::receive_frame(*peers_[index], links_[index], {}, socket_bootstrap_limits,
                                                    deadline, cancelled_);
        detail::require(received.header == ready(index) && received.payload_bytes == 0,
                        "TP socket collective readiness of " + rank_name(index) + " differs");
      }
    } else {
      const auto received =
          detail::receive_frame(*peers_[0], links_[0], {}, socket_bootstrap_limits, deadline, cancelled_);
      detail::require(received.header.position == (shm_ ? shm_collective_word : socket_collective_word),
                      "TP socket collective transport differs from rank 0's (MIRAGE_V41_COLLECTIVE)");
      if (shm_) {
        const auto plan = ShmHostPlan::decode(received.header.session_id);
        detail::require(plan && plan->world == world_, "TP shm collective host plan of rank 0 differs");
        detail::require(!shm_->check_follower_link || shm_plan_admits_follower(*plan, rank_, links_[0]),
                        "TP shm collective: rank 0's host plan " + plan->describe() + " places rank " +
                            std::to_string(rank_) + (plan->same_host(0, rank_) ? " on" : " off") +
                            " rank 0's host, but this rank's link to rank 0 says otherwise");
        plan_ = *plan;
      }
      detail::require(received.header == hello(0) && received.payload_bytes == 0,
                      "TP socket collective hello differs");
      if (shm_) open_host_segments();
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
  // Pinned host staging bytes (they lower MemAvailable; the collectives term
  // covers them); in shared-memory mode the own segment's bytes instead.
  [[nodiscard]] std::size_t pinned_bytes() const noexcept {
    return shm_ ? own_segment_.bytes() : (world_ + 1) * socket_chunk_bytes;
  }
  [[nodiscard]] CollectiveTransport transport() const noexcept {
    return shm_ ? CollectiveTransport::shm : CollectiveTransport::socket;
  }
  // Shared-memory mode, after connect(): the host plan every rank runs.
  [[nodiscard]] const ShmHostPlan& plan() const noexcept { return plan_; }
  // Shared-memory mode: this rank's segment name (tests; never logged).
  [[nodiscard]] const std::string& segment_name() const noexcept { return own_segment_.name(); }
  // One line for the log: plan, segment bytes, registrations.
  [[nodiscard]] std::string describe() const {
    if (!shm_) return "transport=socket";
    std::uint32_t mapped = 0, registered = 0;
    for (std::uint32_t part = 0; part < world_; ++part) {
      mapped += segments_[part] != nullptr ? 1U : 0U;
      registered += segments_[part] != nullptr && registered_[part] ? 1U : 0U;
    }
    return "transport=shm plan=" + (connected_ ? plan_.describe() : std::string("(before connect)")) +
           " segment_bytes=" + std::to_string(own_segment_.bytes()) + " segments_mapped=" + std::to_string(mapped) +
           " registered=" + std::to_string(registered) + "/" + std::to_string(mapped) +
           (registered == mapped ? "" : " (unregistered: copies from plain mapped memory)");
  }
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
      const auto start = std::chrono::steady_clock::now();
      if (!body()) {
        cancel();
        return false;
      }
      ++calls_;
      stats_.add_call(start);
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
      if (!timed_download(contribution(shape), in + offset * element, n * element, stream)) return false;
      exchange(sequence, shape);
      // The device fold of the gathered [world][n] table, as SpmdCollective's
      // ordered_reduce runs it on NCCL's all-gather output.
      void* staging = device_->acquire(staging_.get(), stream);
      if (!staging || !upload_table(static_cast<std::byte*>(staging), n * element, stream) ||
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
      if (!timed_download(contribution(shape), in + offset, n * sizeof(float), stream)) return false;
      exchange(sequence, shape);
      for (std::uint32_t part = 0; part < world_; ++part)
        if (!Memory::upload(output + part * count + offset, view_[part], n * sizeof(float), stream)) return false;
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
      if (rank_ == root && !timed_download(contribution(shape), in + offset, n, stream)) return false;
      exchange(sequence, shape);
      if (!Memory::upload(output + offset, view_[root], n, stream) || !Memory::drain(stream)) return false;
    }
    return true;
  }

  // Where this rank's round input goes. TCP: rank 0 assembles in table slot 0
  // (a broadcast's bytes at the table's start), a follower stages it apart.
  // Shared memory: this rank's part of the next round's table in its own
  // segment (a broadcast root's bytes at root x n, like every part).
  [[nodiscard]] std::byte* contribution(const Shape& shape) noexcept {
    if (shm_) return own_segment_.table((round_ + 1) & 1U) + rank_ * shape.n * shape.element;
    return rank_ == 0 ? table_.get() : own_.get();
  }
  [[nodiscard]] std::uint64_t next_sequence() noexcept { return ++sequence_; }
  bool timed_download(void* host, const void* device, std::size_t bytes, void* stream) noexcept {
    const auto start = std::chrono::steady_clock::now();
    const bool ok = Memory::download(host, device, bytes, stream);
    stats_.download_ns += CallStats::since(start);
    return ok;
  }

  // MIRAGE_V41_COLLECTIVE_STATS=N (N > 0): every N successful calls one line
  // on stderr with the mean host time per call of the last N: download (the
  // stream drain: this rank's own GPU work plus the copy), exchange (the
  // transport, including the wait for the slowest rank) and the rest
  // (uploads, fold enqueue, drains). Owner thread; two clock reads per phase.
  struct CallStats final {
    std::uint64_t every{[] {
      const char* text = std::getenv("MIRAGE_V41_COLLECTIVE_STATS");
      return text == nullptr ? 0ULL : std::strtoull(text, nullptr, 10);
    }()};
    std::uint64_t calls{}, download_ns{}, exchange_ns{}, total_ns{};
    std::string label;
    static std::uint64_t since(std::chrono::steady_clock::time_point start) noexcept {
      return static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
    }
    void add_call(std::chrono::steady_clock::time_point start) {
      total_ns += since(start);
      if (every == 0 || ++calls < every) return;
      const double n = static_cast<double>(calls) * 1000.0;
      char line[256];
      std::snprintf(line, sizeof(line),
                    "[tp-collective] %s calls=%llu per_call_us download=%.1f exchange=%.1f upload_fold=%.1f "
                    "total=%.1f\n",
                    label.c_str(), static_cast<unsigned long long>(calls), download_ns / n, exchange_ns / n,
                    (total_ns - std::min(total_ns, download_ns + exchange_ns)) / n, total_ns / n);
      std::fputs(line, stderr);
      calls = download_ns = exchange_ns = total_ns = 0;
    }
  };

  // The round's [world][n] table into the R4 staging, one copy per run of
  // parts that are contiguous in host memory (TCP: the whole table at once).
  bool upload_table(std::byte* staging, std::size_t part, void* stream) noexcept {
    for (std::uint32_t first = 0; first < world_;) {
      std::uint32_t run = 1;
      while (first + run < world_ && view_[first + run] == view_[first] + run * part) ++run;
      if (!Memory::upload(staging + first * part, view_[first], run * part, stream)) return false;
      first += run;
    }
    return true;
  }

  // One round. Afterwards view_[q] holds, on every rank, the same bytes: rank
  // q's n partials (view_[root]: the root's n broadcast bytes).
  void exchange(std::uint64_t sequence, const Shape& shape) {
    const auto start = std::chrono::steady_clock::now();
    if (shm_) {
      exchange_shm(sequence, shape);
      stats_.exchange_ns += CallStats::since(start);
      return;
    }
    exchange_tcp(sequence, shape);
    stats_.exchange_ns += CallStats::since(start);
    const auto part = shape.n * shape.element;
    for (std::uint32_t q = 0; q < world_; ++q) view_[q] = table_.get() + (shape.kind == Kind::broadcast ? 0 : q * part);
  }

  void exchange_tcp(std::uint64_t sequence, const Shape& shape) {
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

  // ---- Shared-memory rounds ------------------------------------------------
  // Round r uses the tables of parity r & 1 (double buffering): a rank writes
  // round r + 2 only after every rank it shares data with published round
  // r + 1, i.e. finished reading round r (calls are synchronous, so a rank
  // publishes r + 1 only after its round-r uploads drained).
  void exchange_shm(std::uint64_t sequence, const Shape& shape) {
    using Header = shm_detail::Header;
    const auto round = ++round_;
    const std::uint32_t parity = round & 1U;
    const auto part = shape.n * shape.element;
    const bool broadcast = shape.kind == Kind::broadcast;
    const shm_detail::RoundShape mine{sequence, shape.count, shape.offset, shape.n, static_cast<std::uint32_t>(shape.kind),
                                      shape.root, shape.element};
    auto* own = own_segment_.header();
    own->shape[parity] = mine;
    own->arrived.store(round, std::memory_order_release);
    shm_detail::futex_wake(own->arrived);
    const auto deadline = data_deadline();
    const auto first = plan_.first(rank_), last = plan_.last(rank_);
    if (plan_.single_host() || rank_ == first) {
      for (auto q = first; q <= last; ++q) {
        if (q == rank_) continue;
        await(q, &Header::arrived, round, deadline);
        detail::require(segments_[q]->header()->shape[parity] == mine,
                        "TP shm collective call of rank " + std::to_string(q) +
                            " differs (kind, count, root or call order)");
      }
    }
    if (plan_.single_host()) {
      for (std::uint32_t q = 0; q < world_; ++q) view_[q] = segments_[q]->table(parity) + q * part;
    } else if (rank_ == first) {
      // Host leader: assemble this host's parts, exchange with the other
      // hosts over TCP, publish the whole table to this host.
      auto* table = own_segment_.table(parity);
      for (auto q = first; q <= last; ++q)
        if (q != rank_ && (!broadcast || q == shape.root))
          std::memcpy(table + q * part, segments_[q]->table(parity) + q * part, part);
      if (rank_ == 0)
        exchange_hosts(sequence, shape, parity, part, deadline);
      else
        exchange_with_rank0(sequence, shape, parity, part, deadline);
      own->complete.store(round, std::memory_order_release);
      shm_detail::futex_wake(own->complete);
      for (std::uint32_t q = 0; q < world_; ++q) view_[q] = table + q * part;
    } else {
      await(first, &Header::complete, round, deadline);
      for (std::uint32_t q = 0; q < world_; ++q) view_[q] = segments_[first]->table(parity) + q * part;
    }
    // Every co-located peer has mapped this segment by now (each opens its
    // host's segments before its first round): the name can go.
    if (own_segment_.linked()) own_segment_.unlink();
  }

  // Rank 0 as its host's leader: each other host's leader sends its host's
  // parts (a broadcast: the root's bytes if the root runs there) and gets
  // back exactly what its host lacks: the parts of every other host in rank
  // order (a broadcast: the root's bytes if the root runs elsewhere), so each
  // part crosses each host boundary once per direction.
  void exchange_hosts(std::uint64_t sequence, const Shape& shape, std::uint32_t parity, std::size_t part,
                      wire::Deadline deadline) {
    const bool broadcast = shape.kind == Kind::broadcast;
    auto* table = own_segment_.table(parity);
    for (auto leader = plan_.last(0) + 1; leader < world_; leader = plan_.last(leader) + 1) {
      const std::size_t index = leader - 1;
      const bool root_here = broadcast && plan_.same_host(leader, shape.root);
      const auto into = broadcast ? std::span(table + shape.root * part, root_here ? part : 0)
                                  : std::span(table + leader * part, plan_.size(leader) * part);
      const auto received =
          detail::receive_frame(*data_[index], data_links_[index], into, data_limits(), deadline, cancelled_);
      detail::require(received.header == frame(wire::MessageKind::execute, index, sequence, shape) &&
                          received.payload_bytes == into.size(),
                      "TP shm collective call of " + rank_name(index) + "'s host differs (kind, count, root or call order)");
    }
    for (auto leader = plan_.last(0) + 1; leader < world_; leader = plan_.last(leader) + 1) {
      const std::size_t index = leader - 1;
      const auto last = plan_.last(leader);
      std::span<const std::byte> result;
      if (broadcast) {
        result = {table + shape.root * part, plan_.same_host(leader, shape.root) ? 0 : part};
      } else if (last + 1 == world_) {
        result = {table, leader * part};  // the parts before this host: one run
      } else {
        // Two runs around this host's parts: contiguous in the other parity's
        // table (free: this host's ranks finished the previous round).
        auto* scratch = own_segment_.table(parity ^ 1U);
        std::memcpy(scratch, table, leader * part);
        std::memcpy(scratch + leader * part, table + (last + 1) * part, (world_ - last - 1) * part);
        result = {scratch, (world_ - plan_.size(leader)) * part};
      }
      detail::send_frame(*data_[index], data_links_[index], frame(wire::MessageKind::result, index, sequence, shape),
                         result, data_limits(), deadline, cancelled_);
    }
  }

  // Another host's leader: its host's parts to rank 0, the other hosts' parts
  // back into place (two runs around this host's parts go through the other
  // parity's table, free as above).
  void exchange_with_rank0(std::uint64_t sequence, const Shape& shape, std::uint32_t parity, std::size_t part,
                           wire::Deadline deadline) {
    const bool broadcast = shape.kind == Kind::broadcast;
    auto* table = own_segment_.table(parity);
    const auto first = plan_.first(rank_), last = plan_.last(rank_);
    const bool root_here = broadcast && plan_.same_host(rank_, shape.root);
    const auto payload = broadcast ? std::span<const std::byte>(table + shape.root * part, root_here ? part : 0)
                                   : std::span<const std::byte>(table + first * part, plan_.size(rank_) * part);
    detail::send_frame(*data_[0], data_links_[0], frame(wire::MessageKind::execute, 0, sequence, shape), payload,
                       data_limits(), deadline, cancelled_);
    const bool split = !broadcast && last + 1 != world_;
    auto* scratch = own_segment_.table(parity ^ 1U);
    const auto into = broadcast ? std::span(table + shape.root * part, root_here ? 0 : part)
                      : split   ? std::span(scratch, (world_ - plan_.size(rank_)) * part)
                                : std::span(table, first * part);
    const auto received =
        detail::receive_frame(*data_[0], data_links_[0], into, data_limits(), deadline, cancelled_);
    detail::require(received.header == frame(wire::MessageKind::result, 0, sequence, shape) &&
                        received.payload_bytes == into.size(),
                    "TP shm collective result of rank 0 differs");
    if (split) {
      std::memcpy(table, scratch, first * part);
      std::memcpy(table + (last + 1) * part, scratch + first * part, (world_ - last - 1) * part);
    }
  }

  // Waits until rank q's `word` reached `round`: a short spin, then futex
  // waits of one slice each; between slices it fails on a cancel, any
  // co-located rank's abort, q's death (its alive mutex), a closed TCP link
  // and the data deadline. Never blocks unboundedly.
  void await(std::uint32_t q, std::atomic<std::uint32_t> shm_detail::Header::*word, std::uint32_t round,
             wire::Deadline deadline) {
    auto& segment = *segments_[q];
    auto& value = segment.header()->*word;
    const auto spin_until = std::chrono::steady_clock::now() + shm_spin;
    for (std::uint32_t spins = 0;; ++spins) {
      if (shm_detail::reached(value.load(std::memory_order_acquire), round)) return;
      shm_detail::cpu_relax();
      if ((spins & 63U) == 63U && std::chrono::steady_clock::now() >= spin_until) break;
    }
    for (;;) {
      const auto seen = value.load(std::memory_order_acquire);
      if (shm_detail::reached(seen, round)) return;
      detail::require(!cancelled_.load(std::memory_order_acquire), "TP shm collective cancelled");
      for (std::uint32_t peer = 0; peer < world_; ++peer)
        detail::require(peer == rank_ || segments_[peer] == nullptr ||
                            segments_[peer]->header()->abort.load(std::memory_order_acquire) == 0,
                        "TP shm collective: rank " + std::to_string(peer) + " failed its call");
      detail::require(segment.owner_alive(), "TP shm collective: rank " + std::to_string(q) +
                                                 " ended (its process exited) while this rank waited for it");
      if (const auto why = link_failure(); !why.empty()) throw std::runtime_error(why);
      detail::require(std::chrono::steady_clock::now() < deadline,
                      "TP shm collective timed out waiting for rank " + std::to_string(q));
      shm_detail::futex_wait(value, seen, shm_slice);
    }
  }
  [[nodiscard]] std::string link_failure() const {
    auto why = failure();
    if constexpr (requires(Peer& p) { p.fd(); }) {
      for (std::size_t index = 0; why.empty() && index < data_.size(); ++index)
        if (peer_closed(data_[index]->fd())) why = rank_name(index) + " closed its TP data link";
    }
    return why;
  }
  [[nodiscard]] wire::Digest segment_digest(std::uint32_t rank) const {
    return shm_segment_digest(links_[0].key, links_[0].deployment, shm_->group, world_, rank);
  }
  // This host's other ranks' segments (they exist: every rank creates its own
  // before its first TCP connect, and this runs after all of them).
  void open_host_segments() {
    for (auto q = plan_.first(rank_); q <= plan_.last(rank_); ++q) {
      if (q == rank_) continue;
      peer_segments_[q] = ShmSegment::open(segment_digest(q), world_, q, socket_chunk_bytes);
      segments_[q] = &peer_segments_[q];
      registered_[q] = Memory::register_host(segments_[q]->base(), segments_[q]->bytes());
    }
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
    if (!shm_) return detail::bootstrap_frame(wire::MessageKind::hello, links_[index], 1, socket_collective_word, false);
    auto header = detail::bootstrap_frame(wire::MessageKind::hello, links_[index], 1, shm_collective_word, false);
    header.session_id = plan_.code();
    return header;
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
    if (shm_) {
      own_segment_.header()->abort.store(1, std::memory_order_release);
      for (auto* segment : segments_)
        if (segment != nullptr) segment->wake_all();
    }
    if constexpr (requires(Peer& p) { p.fd(); })
      for (const auto& peer : data_) static_cast<void>(::shutdown(peer->fd(), SHUT_RDWR));
  }
  void close_peers() noexcept {
    own_segment_.unlink();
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
  std::optional<ShmCollectiveOptions> shm_;
  std::atomic_bool cancelled_{false};
  std::atomic_bool aborted_{false};
  std::vector<std::unique_ptr<Peer>> peers_, data_;
  std::unique_ptr<void, ReleaseStaging> staging_;
  std::unique_ptr<std::byte, ReleaseHost> table_, own_;
  // Shared-memory mode: the plan, this rank's segment, its host's other
  // segments (segments_[q]: rank q's, null for other hosts), registrations.
  ShmHostPlan plan_{};
  ShmSegment own_segment_;
  std::array<ShmSegment, 8> peer_segments_;
  std::array<ShmSegment*, 8> segments_{};
  std::array<bool, 8> registered_{};
  std::uint32_t round_{};
  // The current round's parts (exchange()).
  std::array<const std::byte*, 8> view_{};
  std::mutex call_mutex_;
  std::uint64_t sequence_{1000};
  std::atomic<std::uint64_t> calls_{};
  CallStats stats_{};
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
