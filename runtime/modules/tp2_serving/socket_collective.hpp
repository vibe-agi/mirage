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
// host. Rank 0 sends the host plan in its hello. Construction then creates
// this rank's segment (2 x world x 8 MiB,
// instead of the pinned host staging) and registers it with Memory (pinned
// for the copies when the platform admits it; plain mapped memory otherwise:
// the same bytes either way). Every shared wait has a timeout slice and
// re-checks the abort flags, the awaited peer's liveness and the TCP links,
// so a dead peer or a disagreeing call fails every rank within seconds.
//
// The download/upload seam (Memory) is where a CUDA IPC variant would plug
// in (device slots instead of host slots; see the S2 section of the plan);
// on GB10 both are copies within the same DRAM.
//
// Stream-ordered mode (MIRAGE_V41_COLLECTIVE=stream, module S4;
// stream_protocol.hpp): the shm mode's plan, segments, bootstrap, wire
// identity and failure detection, but no host wait per call. Each round is
// enqueued on the caller's stream (slot reuse wait, publish kernel, arrived
// word, waits on the co-located peers' arrived words and, across hosts, on
// the host leader's remote word, the consume kernel that checks the round's
// records and abort words and folds with r4_fold.hpp's element functions,
// consumed word) and the call returns. The segments are a ring of
// stream_slots slots of stream_chunk_bytes per rank, mapped into the device
// (StreamDevice::map; refused = the mode cannot run). A monitor thread per
// rank watches liveness (robust mutexes, abort words, TCP links) and stalls;
// on a host leader of several hosts it is also the proxy: it waits on its
// host's arrived words, exchanges the host's parts with rank 0 over the data
// link (the shm mode's frames) and publishes the other hosts' parts with the
// remote word. Any failure sets this rank's abort word and writes a release
// value into every awaited word of every co-located segment: released
// streams run their consume kernel, which sees the abort word and traps, so
// no rank ever folds a part of a failed or mismatched round.
#pragma once

#include "r4_fold.hpp"
#include "shm_collective.hpp"
#include "stream_protocol.hpp"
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
// "socket" (this file over TCP only), "shm" (this file, shared memory
// between the ranks of one host, TCP between hosts) or "stream" (the shm
// plan and segments, stream-ordered: no host wait per call). Anything else
// is refused.
enum class CollectiveTransport : std::uint8_t { nccl, socket, shm, stream };
[[nodiscard]] inline CollectiveTransport collective_transport_from_environment(
    const char* value = std::getenv("MIRAGE_V41_COLLECTIVE")) {
  if (value == nullptr || *value == '\0' || std::string_view(value) == "nccl") return CollectiveTransport::nccl;
  if (std::string_view(value) == "socket") return CollectiveTransport::socket;
  if (std::string_view(value) == "shm") return CollectiveTransport::shm;
  if (std::string_view(value) == "stream") return CollectiveTransport::stream;
  throw std::runtime_error("MIRAGE_V41_COLLECTIVE must be nccl (default), socket, shm or stream, got \"" +
                           std::string(value) + "\"");
}
[[nodiscard]] constexpr std::string_view collective_transport_name(CollectiveTransport transport) noexcept {
  return transport == CollectiveTransport::stream   ? "stream"
         : transport == CollectiveTransport::shm    ? "shm"
         : transport == CollectiveTransport::socket ? "socket"
                                                    : "nccl";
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
// Stream mode's hello word ("STRCOL" with the slot count and the slot bytes
// in MiB); its session_id carries the same ShmHostPlan code.
inline constexpr std::uint64_t stream_collective_word =
    0x535452434f4c0000ULL | (std::uint64_t{stream_slots} << 8) | (stream_chunk_bytes >> 20);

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
  // Stream mode (MIRAGE_V41_COLLECTIVE=stream): the device seam
  // (cuda_stream_device() in the serve, host_stream_device() in CPU tests).
  // Null: the synchronous shm mode.
  const StreamDevice* stream{};
  // Stream mode: a rank whose enqueued rounds make no progress for this long
  // fails (a peer that never arrives). Zero: the data deadline's span (at
  // least the per-frame 300 s and the activation deadline).
  std::chrono::milliseconds stall{0};
};
inline constexpr wire::FrameLimits socket_bootstrap_limits{0, 6, 1};
// Stream mode: the monitor's liveness / stall period, and how long a host
// leader's proxy spins on its host's arrived words before it naps 20 us
// between polls (a decode round is a few hundred microseconds of GPU work).
inline constexpr std::chrono::milliseconds stream_monitor_slice{2};
inline constexpr std::chrono::microseconds stream_proxy_spin{1000};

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
    stats_.label = "rank=" + std::to_string(rank_) +
                   " transport=" + std::string(collective_transport_name(transport()));
    staging_.reset(device_->create(world_ * socket_chunk_bytes));
    staging_.get_deleter().device = device_;
    detail::require(staging_ != nullptr, "TP socket collective R4 staging allocation failed");
    if (shm_) {
      detail::require(world_ <= ShmHostPlan{}.host.size(), "TP shm collective world differs");
      detail::require(rank_ == 0 ? shm_->plan.has_value() && shm_->plan->valid() && shm_->plan->world == world_
                                 : !shm_->plan.has_value(),
                      "TP shm collective: rank 0 (only) brings the host plan");
      if (stream_mode()) {
        detail::require(shm_->stream->complete() && world_ <= stream_max_world,
                        "TP stream collective needs a complete StreamDevice");
        own_segment_ =
            ShmSegment::create(segment_digest(rank_), world_, rank_, stream_chunk_bytes, stream_layout());
        segments_[rank_] = &own_segment_;
        map_segment(rank_);
        // The proxy's buffers (a leader of several hosts uses them; the plan
        // is known only at connect), touched here inside the Rule H window.
        proxy_table_.assign(world_ * stream_chunk_bytes, std::byte{0});
        proxy_send_.assign(world_ * stream_chunk_bytes, std::byte{0});
        stall_ = shm_->stall.count() > 0
                     ? shm_->stall
                     : std::chrono::duration_cast<std::chrono::milliseconds>(data_deadline() -
                                                                             std::chrono::steady_clock::now());
        return;
      }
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
    stop_monitor();
    close_peers();
    for (std::uint32_t part = 0; part < world_; ++part) {
      if (segments_[part] == nullptr) continue;
      if (stream_mode() && device_base_[part] != nullptr) shm_->stream->unmap(segments_[part]->base());
      if (!stream_mode() && registered_[part]) Memory::unregister_host(segments_[part]->base());
    }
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
      detail::require(received.header.position == hello_word(),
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
    if (stream_mode()) start_monitor();
  }

  // After a local failure: every current and later call fails, a peer blocked
  // in a call fails once this rank's links close. Idempotent.
  void abort() noexcept {
    stop_watch();
    cancel();
    // Stream mode: the monitor keeps releasing waits and still polls the
    // links; they close at destruction, after it stopped (cancel() already
    // shut them down, so the peers see the failure now).
    if (stream_mode()) return;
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
    if (stream_mode()) {
      const std::lock_guard lock(monitor_mutex_);
      monitor_failed_ = failed;  // the stream monitor reports through it too
    }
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
    return stream_mode() ? CollectiveTransport::stream : shm_ ? CollectiveTransport::shm : CollectiveTransport::socket;
  }
  // Stream mode: the failure the monitor saw ("" while healthy).
  [[nodiscard]] std::string stream_failure() const {
    const std::lock_guard lock(monitor_mutex_);
    return monitor_why_;
  }
  // Shared-memory mode, after connect(): the host plan every rank runs.
  [[nodiscard]] const ShmHostPlan& plan() const noexcept { return plan_; }
  // Shared-memory mode: this rank's segment name (tests; never logged).
  [[nodiscard]] const std::string& segment_name() const noexcept { return own_segment_.name(); }
  // One line for the log: plan, segment bytes, registrations.
  [[nodiscard]] std::string describe() const {
    if (!shm_) return "transport=socket";
    if (stream_mode()) {
      std::uint32_t mapped = 0;
      for (std::uint32_t part = 0; part < world_; ++part) mapped += device_base_[part] != nullptr ? 1U : 0U;
      return "transport=stream plan=" + (connected_ ? plan_.describe() : std::string("(before connect)")) +
             " segment_bytes=" + std::to_string(own_segment_.bytes()) + " slots=" + std::to_string(stream_slots) +
             " slot_bytes=" + std::to_string(stream_chunk_bytes) + " device_mapped=" + std::to_string(mapped) +
             " wait=" + shm_->stream->name + " stall_s=" + std::to_string(stall_.count() / 1000);
    }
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
    if (stream_mode()) {
      // Every enqueued round consumed (and proxied) before the links close.
      drain_stream();
      stop_monitor();
      detail::require(!aborted_.load(), "TP stream collective failed: " + stream_failure());
    }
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
    if (!input || !output || !count || !stream) return false;
    const auto* in = static_cast<const std::byte*>(input);
    auto* out = static_cast<std::byte*>(output);
    if (in != out && in < out + count * element && out < in + count * element) return false;
    if (stream_mode()) return stream_call(kind, in, out, count, element, 0, stream);
    if (Memory::capturing(stream)) return false;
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
    if (!input || !output || !count || !stream) return false;
    const auto* in = static_cast<const float*>(input);
    // In place only as NCCL admits it: input == output + rank * count.
    if (in != output + rank_ * count && reinterpret_cast<const std::byte*>(in) <
                                            reinterpret_cast<const std::byte*>(output + world_ * count) &&
        reinterpret_cast<const std::byte*>(output) < reinterpret_cast<const std::byte*>(in + count))
      return false;
    if (stream_mode())
      return stream_call(Kind::gather_fp32, reinterpret_cast<const std::byte*>(in),
                         reinterpret_cast<std::byte*>(output), count, sizeof(float), 0, stream);
    if (Memory::capturing(stream)) return false;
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
    if (!output || !bytes || !stream || root >= world_ || (!input && rank_ == root)) return false;
    const auto* in = static_cast<const std::byte*>(input);
    if (stream_mode()) return stream_call(Kind::broadcast, in, output, bytes, 1, root, stream);
    if (Memory::capturing(stream)) return false;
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
    // Stream mode: the host time per call is only the enqueue; the device
    // side comes from this rank's consume kernels (rounds, device wait =
    // consume start minus own publish, device clock) and the proxy (hop =
    // its TCP exchange per round).
    const StreamHeader* device{};
    const std::atomic<std::uint64_t>* hop_ns{};
    const std::atomic<std::uint64_t>* hop_rounds{};
    unsigned long long last_rounds{}, last_wait_ns{};
    std::uint64_t last_hop_ns{}, last_hop_rounds{};
    static std::uint64_t since(std::chrono::steady_clock::time_point start) noexcept {
      return static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
    }
    void add_call(std::chrono::steady_clock::time_point start) {
      total_ns += since(start);
      if (every == 0 || ++calls < every) return;
      const double n = static_cast<double>(calls) * 1000.0;
      char line[320];
      if (device != nullptr) {
        const auto rounds = std::atomic_ref<const unsigned long long>(device->stats_rounds).load(std::memory_order_relaxed);
        const auto wait = std::atomic_ref<const unsigned long long>(device->stats_wait_ns).load(std::memory_order_relaxed);
        const auto hops = hop_rounds->load(std::memory_order_relaxed), hop = hop_ns->load(std::memory_order_relaxed);
        const auto dr = rounds - last_rounds;
        const auto dh = hops - last_hop_rounds;
        std::snprintf(line, sizeof(line),
                      "[tp-collective] %s calls=%llu per_call_us enqueue=%.1f rounds=%llu device_wait_us_per_round=%.1f "
                      "hop_us_per_round=%.1f (hop rounds %llu)\n",
                      label.c_str(), static_cast<unsigned long long>(calls), total_ns / n,
                      static_cast<unsigned long long>(dr), dr ? static_cast<double>(wait - last_wait_ns) / dr / 1000.0 : 0.0,
                      dh ? static_cast<double>(hop - last_hop_ns) / dh / 1000.0 : 0.0,
                      static_cast<unsigned long long>(dh));
        last_rounds = rounds;
        last_wait_ns = wait;
        last_hop_rounds = hops;
        last_hop_ns = hop;
        std::fputs(line, stderr);
        calls = download_ns = exchange_ns = total_ns = 0;
        return;
      }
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
      if (stream_mode()) {
        peer_segments_[q] = ShmSegment::open(segment_digest(q), world_, q, stream_chunk_bytes, stream_layout());
        segments_[q] = &peer_segments_[q];
        map_segment(q);
        continue;
      }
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

  [[nodiscard]] std::uint64_t hello_word() const noexcept {
    return stream_mode() ? stream_collective_word : shm_ ? shm_collective_word : socket_collective_word;
  }
  [[nodiscard]] wire::FrameHeader hello(std::size_t index) const {
    if (!shm_) return detail::bootstrap_frame(wire::MessageKind::hello, links_[index], 1, socket_collective_word, false);
    auto header = detail::bootstrap_frame(wire::MessageKind::hello, links_[index], 1, hello_word(), false);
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
    if (stream_mode()) {
      release_waits();
      monitor_changed_.notify_all();
    }
    if constexpr (requires(Peer& p) { p.fd(); }) {
      for (const auto& peer : data_) static_cast<void>(::shutdown(peer->fd(), SHUT_RDWR));
      // Stream mode closes nothing before its monitor stopped: shutting the
      // bootstrap links down lets the peers' watchdogs see the failure now.
      if (stream_mode())
        for (const auto& peer : peers_) static_cast<void>(::shutdown(peer->fd(), SHUT_RDWR));
    }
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


  // ---- Stream-ordered rounds (module S4) ---------------------------------------
  // Round r uses ring slot r % stream_slots. A rank's stream publishes round r
  // into its slot only after every co-located rank's stream consumed round
  // r - stream_slots there (a GPU-side wait, never a host one), so the host
  // may enqueue any number of rounds ahead and on any streams: every slot's
  // words only grow, and a reader never sees a slot overwritten early.
  [[nodiscard]] bool stream_mode() const noexcept { return shm_ && shm_->stream != nullptr; }
  [[nodiscard]] static constexpr ShmLayout stream_layout() noexcept { return {stream_slots, stream_extra_bytes}; }
  [[nodiscard]] StreamHeader* stream_header(std::uint32_t q) const noexcept {
    return reinterpret_cast<StreamHeader*>(segments_[q]->extra());
  }
  // The device address of `host`, a location in rank q's segment.
  template <class T>
  [[nodiscard]] T* device(std::uint32_t q, T* host) const noexcept {
    const auto delta = reinterpret_cast<const std::byte*>(host) - static_cast<const std::byte*>(segments_[q]->base());
    return reinterpret_cast<T*>(static_cast<std::byte*>(device_base_[q]) + delta);
  }
  [[nodiscard]] static std::uint32_t load_word(const std::uint32_t& word) noexcept {
    return std::atomic_ref<std::uint32_t>(const_cast<std::uint32_t&>(word)).load(std::memory_order_acquire);
  }
  [[nodiscard]] const std::uint32_t* abort_word(std::uint32_t q) const noexcept {
    return reinterpret_cast<const std::uint32_t*>(&segments_[q]->header()->abort);
  }
  void map_segment(std::uint32_t q) {
    void* mapped = nullptr;
    detail::require(shm_->stream->map(segments_[q]->base(), segments_[q]->bytes(), &mapped) && mapped != nullptr,
                    "TP stream collective: rank " + std::to_string(q) +
                        "'s segment cannot be mapped into the device (host registration refused); "
                        "MIRAGE_V41_COLLECTIVE=shm runs without it");
    device_base_[q] = mapped;
  }
  [[nodiscard]] static StreamRecord record_of(std::uint32_t round, std::uint64_t sequence, const Shape& shape) noexcept {
    StreamRecord record{};
    record.round = round;
    record.kind = static_cast<std::uint32_t>(shape.kind);
    record.root = shape.root;
    record.element = static_cast<std::uint32_t>(shape.element);
    record.sequence = sequence;
    record.count = shape.count;
    record.offset = shape.offset;
    record.n = shape.n;
    return record;
  }
  void add_wait(StreamWaits& waits, std::uint32_t q, std::uint32_t* word, std::uint32_t value) const noexcept {
    waits.word[waits.count] = device(q, word);
    waits.value[waits.count++] = value;
  }

  bool stream_call(Kind kind, const std::byte* in, std::byte* out, std::size_t count, std::size_t element,
                   std::uint32_t root, void* stream) {
    if (shm_->stream->capturing(stream)) return false;
    const auto sequence = next_sequence();
    const std::size_t step = stream_chunk_bytes / element;
    for (std::size_t offset = 0; offset < count; offset += step)
      if (!stream_round(sequence, Shape{kind, count, offset, std::min(step, count - offset), root, element}, in, out,
                        stream))
        return false;
    return true;
  }

  bool stream_round(std::uint64_t sequence, const Shape& shape, const std::byte* in, std::byte* out, void* stream) {
    const auto round = ++round_;
    const std::uint32_t s = round % stream_slots;
    const auto part = static_cast<std::size_t>(shape.n * shape.element);
    const auto first = plan_.first(rank_), last = plan_.last(rank_);
    const auto* device_seam = shm_->stream;
    auto* own = stream_header(rank_);
    StreamWaits waits{};
    for (auto q = first; q <= last; ++q) waits.abort[waits.aborts++] = device(q, abort_word(q));
    // 1. The slot is free: every co-located rank consumed its previous round.
    if (++rounds_total_ > stream_slots) {
      for (auto q = first; q <= last; ++q) add_wait(waits, q, &stream_header(q)->consumed[s], round - stream_slots);
      if (!device_seam->wait(stream, waits)) return false;
    }
    // 2. Publish this rank's part and the round's record; 3. signal.
    const bool contributes = shape.kind != Kind::broadcast || rank_ == shape.root;
    StreamPublish publish{};
    publish.slot = device(rank_, own_segment_.table(s) + rank_ * part);
    publish.input = contributes ? in + shape.offset * shape.element : nullptr;
    publish.bytes = contributes ? part : 0;
    publish.record = device(rank_, &own->record[s]);
    publish.value = record_of(round, sequence, shape);
    if (!device_seam->publish(stream, publish) || !device_seam->write(stream, device(rank_, &own->arrived[s]), round))
      return false;
    // 4. Every co-located part arrived; across hosts, the leader's proxy
    // published the other hosts' parts.
    waits.count = 0;
    for (auto q = first; q <= last; ++q)
      if (q != rank_) add_wait(waits, q, &stream_header(q)->arrived[s], round);
    if (!plan_.single_host()) add_wait(waits, first, &stream_header(first)->remote[s], round);
    if (waits.count != 0 && !device_seam->wait(stream, waits)) return false;
    // 5. Consume (checked: abort words and every part's record); 6. release.
    StreamConsume consume{};
    consume.world = world_;
    for (std::uint32_t q = 0; q < world_; ++q) {
      const bool local = plan_.same_host(q, rank_);
      const auto holder = local ? q : first;
      consume.part[q] = device(holder, segments_[holder]->table(s) + q * part);
      consume.record[q] = local ? device(q, &stream_header(q)->record[s]) : device(first, &stream_header(first)->remote_record[s]);
    }
    consume.aborts = waits.aborts;
    for (std::uint32_t a = 0; a < waits.aborts; ++a) consume.abort[a] = waits.abort[a];
    consume.expect = publish.value;
    consume.output = out + shape.offset * shape.element;
    consume.gather_count = shape.kind == Kind::gather_fp32 ? shape.count : 0;
    consume.stats = device(rank_, &own->stats_rounds);
    consume.own = device(rank_, &own->record[s]);
    if (!device_seam->consume(stream, consume) || !device_seam->write(stream, device(rank_, &own->consumed[s]), round))
      return false;
    slot_round_[s].store(round, std::memory_order_release);
    std::atomic_ref<std::uint32_t>(own->issued).store(round, std::memory_order_release);
    issued_.store(round, std::memory_order_release);
    if (proxy_) {
      { const std::lock_guard lock(monitor_mutex_); }  // no lost wake-up between its check and its wait
      monitor_changed_.notify_all();
    }
    // Every co-located peer mapped this segment once it enqueued a round (it
    // opens its host's segments in connect()): the name can go.
    if (own_segment_.linked()) {
      bool started = true;
      for (auto q = first; q <= last && started; ++q)
        started = q == rank_ || load_word(stream_header(q)->issued) != 0;
      if (started) own_segment_.unlink();
    }
    return true;
  }

  // Rounds this rank enqueued that its stream has not consumed yet (or, on a
  // proxy, not proxied yet).
  [[nodiscard]] bool stream_pending() const noexcept {
    for (std::uint32_t s = 0; s < stream_slots; ++s)
      if (!stream_reached(load_word(stream_header(rank_)->consumed[s]), slot_round_[s].load(std::memory_order_acquire)))
        return true;
    return proxy_ && proxied_.load(std::memory_order_acquire) != issued_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint64_t progress_signature() const noexcept {
    std::uint64_t signature = proxied_.load(std::memory_order_acquire);
    for (std::uint32_t s = 0; s < stream_slots; ++s) signature = signature * 31 + load_word(stream_header(rank_)->consumed[s]);
    return signature;
  }

  // Liveness of what this rank's rounds depend on; "" while healthy. A
  // co-located peer that DIED (its robust mutex: EOWNERDEAD) fails the group;
  // one that closed normally only if it never enqueued a round this rank did.
  [[nodiscard]] std::string stream_health() {
    if (cancelled_.load(std::memory_order_acquire)) return "TP stream collective cancelled";
    const auto first = plan_.first(rank_), last = plan_.last(rank_);
    for (auto q = first; q <= last; ++q)
      if (const auto word = std::atomic_ref<const std::uint32_t>(*abort_word(q)).load(std::memory_order_acquire);
          word != 0)
        return "TP stream collective: rank " + std::to_string(q) +
               (word == 2 ? " ended (its process exited)" : " failed its call");
    for (auto q = first; q <= last; ++q) {
      if (q == rank_) continue;
      auto* h = segments_[q]->header();
      const int status = pthread_mutex_trylock(&h->alive);
      if (status == EBUSY) continue;
      if (status == 0) {
        static_cast<void>(pthread_mutex_unlock(&h->alive));
        if (stream_reached(load_word(stream_header(q)->issued), issued_.load(std::memory_order_acquire))) continue;
        return "TP stream collective: rank " + std::to_string(q) + " closed before its last round";
      }
      // EOWNERDEAD (or ENOTRECOVERABLE once a peer saw it): the process died.
      if (status == EOWNERDEAD) {
        static_cast<void>(::shm_unlink(segments_[q]->name().c_str()));
        static_cast<void>(pthread_mutex_unlock(&h->alive));
      }
      h->abort.store(2, std::memory_order_release);
      return "TP stream collective: rank " + std::to_string(q) + " ended (its process exited)";
    }
    return link_failure();
  }

  // Releases every wait of every co-located stream (after the abort word is
  // set): every word of every co-located segment jumps ahead of the newest
  // round any of them enqueued. A released consume traps on the abort word.
  void release_waits() noexcept {
    const auto first = plan_.first(rank_), last = plan_.last(rank_);
    own_segment_.header()->abort.store(1, std::memory_order_release);
    std::uint32_t newest = load_word(stream_header(rank_)->issued);
    for (auto q = first; q <= last; ++q)
      if (segments_[q] != nullptr) {
        const auto issued = load_word(stream_header(q)->issued);
        if (static_cast<std::int32_t>(issued - newest) > 0) newest = issued;
      }
    const std::uint32_t value = newest + stream_release_lead;
    for (auto q = first; q <= last; ++q) {
      if (segments_[q] == nullptr) continue;
      auto* h = stream_header(q);
      for (std::uint32_t s = 0; s < stream_slots; ++s) {
        std::atomic_ref<std::uint32_t>(h->arrived[s]).store(value, std::memory_order_release);
        std::atomic_ref<std::uint32_t>(h->consumed[s]).store(value, std::memory_order_release);
        std::atomic_ref<std::uint32_t>(h->remote[s]).store(value, std::memory_order_release);
      }
    }
  }

  void start_monitor() {
    proxy_ = !plan_.single_host() && plan_.leader(rank_);
    if (stats_.every != 0) {
      stats_.device = stream_header(rank_);
      stats_.hop_ns = &hop_ns_;
      stats_.hop_rounds = &hop_rounds_;
    }
    monitor_ = std::thread([this] { monitor_loop(); });
  }
  void stop_monitor() noexcept {
    {
      const std::lock_guard lock(monitor_mutex_);
      monitor_stop_ = true;
    }
    monitor_changed_.notify_all();
    if (monitor_.joinable() && monitor_.get_id() != std::this_thread::get_id()) monitor_.join();
  }
  void monitor_fail(const std::string& why) noexcept {
    std::function<void(const std::string&)> failed;
    try {
      const std::lock_guard lock(monitor_mutex_);
      if (monitor_why_.empty()) monitor_why_ = why;
      failed = monitor_failed_;
    } catch (...) {
    }
    cancel();
    if (failed) failed(why);
  }
  // The monitor: proxy rounds (a leader of several hosts), liveness, stalls;
  // after a failure it keeps the waits released (a co-located stream's late
  // word write must not block another stream again) until destruction.
  void monitor_loop() noexcept {
    auto progress_at = std::chrono::steady_clock::now();
    auto signature = progress_signature();
    for (;;) {
      try {
        if (!aborted_.load(std::memory_order_acquire)) {
          while (proxy_ && proxied_.load() != issued_.load(std::memory_order_acquire)) {
            proxy_round(proxied_.load() + 1);
            proxied_.store(proxied_.load() + 1, std::memory_order_release);
          }
          if (const auto why = stream_health(); !why.empty()) throw std::runtime_error(why);
          const auto now = std::chrono::steady_clock::now();
          if (const auto current = progress_signature(); current != signature || !stream_pending()) {
            signature = current;
            progress_at = now;
          } else if (now - progress_at > stall_) {
            throw std::runtime_error("TP stream collective: rank " + std::to_string(rank_) +
                                     "'s enqueued rounds made no progress for " +
                                     std::to_string(stall_.count()) + " ms (a peer never arrived)");
          }
        } else {
          release_waits();
        }
      } catch (const std::exception& error) {
        monitor_fail(error.what());
      } catch (...) {
        monitor_fail("TP stream collective monitor failed");
      }
      std::unique_lock lock(monitor_mutex_);
      if (monitor_stop_) return;
      monitor_changed_.wait_for(lock, stream_monitor_slice, [this] {
        return monitor_stop_ ||
               (proxy_ && !aborted_.load() && proxied_.load() != issued_.load(std::memory_order_acquire));
      });
      if (monitor_stop_) return;
    }
  }

  // Until `ready()`: spins (stream_proxy_spin), then naps; every millisecond
  // the health and stall checks run. Throws on a failure.
  template <class Ready>
  void spin_until(Ready ready, const std::string& what) {
    const auto start = std::chrono::steady_clock::now();
    auto check_at = start;
    for (std::uint32_t spins = 0; !ready(); ++spins) {
      if ((spins & 255U) != 255U) {
        shm_detail::cpu_relax();
        continue;
      }
      const auto now = std::chrono::steady_clock::now();
      if (now >= check_at) {
        if (const auto why = stream_health(); !why.empty()) throw std::runtime_error(why);
        if (now - start > stall_)
          throw std::runtime_error("TP stream collective: timed out waiting for " + what);
        check_at = now + std::chrono::milliseconds(1);
      }
      if (now - start > stream_proxy_spin) std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    detail::require(!cancelled_.load(std::memory_order_acquire), "TP stream collective cancelled");
  }

  // A host leader's proxy round: its host's parts (in the owners' segments,
  // published by their streams) to rank 0 and the other hosts' parts back
  // into this leader's slot, then remote[s] = round for the host's streams.
  void proxy_round(std::uint32_t round) {
    const std::uint32_t s = round % stream_slots;
    const auto first = plan_.first(rank_), last = plan_.last(rank_);
    for (auto q = first; q <= last; ++q) {
      const auto* word = &stream_header(q)->arrived[s];
      spin_until([&] { return stream_reached(load_word(*word), round); },
                 "rank " + std::to_string(q) + "'s round " + std::to_string(round));
    }
    const auto start = std::chrono::steady_clock::now();
    const auto* mine = &stream_header(rank_)->record[s];
    StreamRecord expect{};
    expect.round = stream_load(&mine->round);
    expect.kind = stream_load(&mine->kind);
    expect.root = stream_load(&mine->root);
    expect.element = stream_load(&mine->element);
    expect.sequence = stream_load(&mine->sequence);
    expect.count = stream_load(&mine->count);
    expect.offset = stream_load(&mine->offset);
    expect.n = stream_load(&mine->n);
    detail::require(expect.round == round && expect.kind >= 1 && expect.kind <= 4 &&
                        (expect.element == 1 || expect.element == 2 || expect.element == 4) &&
                        expect.n * expect.element <= stream_chunk_bytes && expect.root < world_,
                    "TP stream collective: this rank's round record differs");
    for (auto q = first; q <= last; ++q)
      detail::require(q == rank_ || stream_record_matches(&stream_header(q)->record[s], expect),
                      "TP stream collective call of rank " + std::to_string(q) +
                          " differs (kind, count, root or call order)");
    const Shape shape{static_cast<Kind>(expect.kind), expect.count, expect.offset, expect.n, expect.root,
                      expect.element};
    const auto part = static_cast<std::size_t>(expect.n * expect.element);
    // The leader slot's remote parts are free once the host consumed round -
    // slots. Implied by the arrivals above (each stream published only after
    // its own reuse wait on every co-located consumed word); kept as a check.
    if (++proxied_total_ > stream_slots)
      for (auto q = first; q <= last; ++q) {
        const auto* word = &stream_header(q)->consumed[s];
        spin_until([&] { return stream_reached(load_word(*word), round - stream_slots); },
                   "rank " + std::to_string(q) + "'s slot " + std::to_string(s));
      }
    if (rank_ == 0)
      proxy_hub(s, expect.sequence, shape, part);
    else
      proxy_leader(s, expect.sequence, shape, part);
    auto* own = stream_header(rank_);
    own->remote_record[s] = expect;
    std::atomic_thread_fence(std::memory_order_release);
    std::atomic_ref<std::uint32_t>(own->remote[s]).store(round, std::memory_order_release);
    hop_ns_.fetch_add(CallStats::since(start), std::memory_order_relaxed);
    hop_rounds_.fetch_add(1, std::memory_order_relaxed);
  }

  // Rank 0: every other host's leader sends its host's parts (a broadcast:
  // the root's bytes if the root runs there) and gets back what its host
  // lacks (the parts of every other host in rank order), as in shm mode.
  void proxy_hub(std::uint32_t s, std::uint64_t sequence, const Shape& shape, std::size_t part) {
    const bool broadcast = shape.kind == Kind::broadcast;
    const auto deadline = data_deadline();
    auto* table = proxy_table_.data();
    const auto here = plan_.last(0);
    for (std::uint32_t q = 0; q <= here; ++q)
      if (!broadcast || q == shape.root) std::memcpy(table + q * part, segments_[q]->table(s) + q * part, part);
    for (auto leader = here + 1; leader < world_; leader = plan_.last(leader) + 1) {
      const std::size_t index = leader - 1;
      const bool root_here = broadcast && plan_.same_host(leader, shape.root);
      const auto into = broadcast ? std::span(table + shape.root * part, root_here ? part : 0)
                                  : std::span(table + leader * part, plan_.size(leader) * part);
      const auto received =
          detail::receive_frame(*data_[index], data_links_[index], into, data_limits(), deadline, cancelled_);
      detail::require(received.header == frame(wire::MessageKind::execute, index, sequence, shape) &&
                          received.payload_bytes == into.size(),
                      "TP stream collective call of " + rank_name(index) +
                          "'s host differs (kind, count, root or call order)");
    }
    for (auto leader = here + 1; leader < world_; leader = plan_.last(leader) + 1) {
      const std::size_t index = leader - 1;
      const auto end = plan_.last(leader);
      std::span<const std::byte> result;
      if (broadcast) {
        result = {table + shape.root * part, plan_.same_host(leader, shape.root) ? 0 : part};
      } else {
        auto* send = proxy_send_.data();
        std::memcpy(send, table, leader * part);
        std::memcpy(send + leader * part, table + (end + 1) * part, (world_ - end - 1) * part);
        result = {send, (world_ - plan_.size(leader)) * part};
      }
      detail::send_frame(*data_[index], data_links_[index], frame(wire::MessageKind::result, index, sequence, shape),
                         result, data_limits(), deadline, cancelled_);
    }
    auto* slot = own_segment_.table(s);
    for (auto q = here + 1; q < world_; ++q)
      if (!broadcast || q == shape.root) std::memcpy(slot + q * part, table + q * part, part);
  }

  // Another host's leader: its host's parts to rank 0, the other hosts'
  // parts back into this leader's slot.
  void proxy_leader(std::uint32_t s, std::uint64_t sequence, const Shape& shape, std::size_t part) {
    const bool broadcast = shape.kind == Kind::broadcast;
    const auto deadline = data_deadline();
    const auto first = plan_.first(rank_), last = plan_.last(rank_);
    const bool root_here = broadcast && plan_.same_host(rank_, shape.root);
    auto* send = proxy_send_.data();
    std::size_t sent = 0;
    if (broadcast) {
      if (root_here) std::memcpy(send, segments_[shape.root]->table(s) + shape.root * part, sent = part);
    } else {
      for (auto q = first; q <= last; ++q) std::memcpy(send + (q - first) * part, segments_[q]->table(s) + q * part, part);
      sent = plan_.size(rank_) * part;
    }
    detail::send_frame(*data_[0], data_links_[0], frame(wire::MessageKind::execute, 0, sequence, shape),
                       std::span<const std::byte>(send, sent), data_limits(), deadline, cancelled_);
    auto* in = proxy_table_.data();
    const auto into = std::span(in, broadcast ? (root_here ? 0 : part) : (world_ - plan_.size(rank_)) * part);
    const auto received = detail::receive_frame(*data_[0], data_links_[0], into, data_limits(), deadline, cancelled_);
    detail::require(received.header == frame(wire::MessageKind::result, 0, sequence, shape) &&
                        received.payload_bytes == into.size(),
                    "TP stream collective result of rank 0 differs");
    auto* slot = own_segment_.table(s);
    if (broadcast) {
      if (!root_here) std::memcpy(slot + shape.root * part, in, part);
      return;
    }
    for (std::uint32_t q = 0; q < first; ++q) std::memcpy(slot + q * part, in + q * part, part);
    for (auto q = last + 1; q < world_; ++q) std::memcpy(slot + q * part, in + (q - plan_.size(rank_)) * part, part);
  }

  // finish(): every enqueued round consumed and proxied (or a failure).
  void drain_stream() {
    const auto start = std::chrono::steady_clock::now();
    auto signature = progress_signature();
    auto progress_at = start;
    while (stream_pending()) {
      detail::require(!aborted_.load(), "TP stream collective failed: " + stream_failure());
      const auto now = std::chrono::steady_clock::now();
      if (const auto current = progress_signature(); current != signature) {
        signature = current;
        progress_at = now;
      }
      detail::require(now - progress_at <= stall_, "TP stream collective: the last rounds made no progress");
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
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
  // Stream mode (S4): device addresses of the mapped segments, the newest
  // round of each slot, this rank's newest enqueued round, the proxy's
  // progress and buffers, the monitor and its hop statistics.
  std::array<void*, 8> device_base_{};
  std::array<std::atomic<std::uint32_t>, stream_slots> slot_round_{};
  std::uint64_t rounds_total_{}, proxied_total_{};
  std::atomic<std::uint32_t> issued_{}, proxied_{};
  bool proxy_{};
  std::chrono::milliseconds stall_{0};
  std::vector<std::byte> proxy_table_, proxy_send_;
  std::atomic<std::uint64_t> hop_ns_{}, hop_rounds_{};
  mutable std::mutex monitor_mutex_;
  std::condition_variable monitor_changed_;
  bool monitor_stop_{};
  std::function<void(const std::string&)> monitor_failed_;
  std::string monitor_why_;
  std::thread monitor_;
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
