#pragma once
#include "../../../modules/expert_transport/peer_connection.hpp"
#include "../../../modules/tp2_serving/memory_guard.hpp"
#include "../../../modules/tp2_serving/resident_joint_protocol.hpp"
#include "pipeline_protocol.hpp"
#include <stop_token>

namespace mirage::experiments::deepseek_v41::serve {
// The native watcher's decision is shared with its deterministic shutdown
// interleaving fixture; the probe observes liveness but never retires peers.
template<class Probe>
bool pipeline_peer_failed(std::stop_token stop,const std::atomic_bool& closing,Probe&& probe) {
  if(stop.stop_requested() || closing.load(std::memory_order_acquire)) return false;
  const bool closed=probe();
  // CLOSE publishes closing before responding. A probe that overlaps that
  // exchange must observe shutdown again before committing irreversible failure.
  return closed && !stop.stop_requested() && !closing.load(std::memory_order_acquire);
}
class PipelinePeer {
 public:
  virtual ~PipelinePeer() = default;
  virtual pipeline_wire::IoStatus send(const pipeline_wire::Digest&,
                                       const pipeline_wire::FrameHeader&,
                                       std::span<const std::byte>,
                                       pipeline_wire::Deadline,
                                       const std::atomic_bool&) noexcept = 0;
  virtual pipeline_wire::ReceivedFrame receive(
      const pipeline_wire::Digest&, std::span<std::byte>,
      pipeline_wire::Deadline, const std::atomic_bool&) noexcept = 0;
  // Owner-thread idle wait. No frame parsing, allocation or authentication here.
  virtual pipeline_wire::IoStatus wait_receive(const std::atomic_bool&) noexcept = 0;
  virtual void close() noexcept = 0;
  // Actual separate transport-owned TX+RX allocations; never registration of
  // the caller body span a second time. TCP reports zero.
  virtual std::size_t registered_bytes() const noexcept = 0;
};
// Borrowed socket/connection: abort shuts down both directions; owner closes
// FD.
class SocketPipelinePeer final : public PipelinePeer {
 public:
  explicit SocketPipelinePeer(int fd);
  explicit SocketPipelinePeer(pipeline_wire::PeerConnection& peer)
      : SocketPipelinePeer(peer.fd()) {}
  pipeline_wire::IoStatus send(const pipeline_wire::Digest&,
                               const pipeline_wire::FrameHeader&,
                               std::span<const std::byte>,
                               pipeline_wire::Deadline,
                               const std::atomic_bool&) noexcept override;
  pipeline_wire::ReceivedFrame receive(
      const pipeline_wire::Digest&, std::span<std::byte>,
      pipeline_wire::Deadline, const std::atomic_bool&) noexcept override;
  pipeline_wire::IoStatus wait_receive(const std::atomic_bool&) noexcept override;
  void close() noexcept override;
  std::size_t registered_bytes() const noexcept override { return 0; }

 private:
  int fd_;
};
// Instantiate with expert_transport::RdmaPeer in RDMA-enabled builds. Reuses
// its authenticated codec, owned TX/RX allocations, device closure and NIC
// retirement.
template <class Peer>
class RegisteredPipelinePeer final : public PipelinePeer {
 public:
  explicit RegisteredPipelinePeer(Peer& peer) : peer_(peer) {}
  pipeline_wire::IoStatus send(const pipeline_wire::Digest& k,
                               const pipeline_wire::FrameHeader& h,
                               std::span<const std::byte> b,
                               pipeline_wire::Deadline d,
                               const std::atomic_bool& c) noexcept override {
    return peer_.send(k, h, b, d, c);
  }
  pipeline_wire::ReceivedFrame receive(
      const pipeline_wire::Digest& k, std::span<std::byte> b,
      pipeline_wire::Deadline d, const std::atomic_bool& c) noexcept override {
    return peer_.receive(k, b, d, c);
  }
  pipeline_wire::IoStatus wait_receive(const std::atomic_bool& c) noexcept override { return peer_.wait_receive(c); }
  void close() noexcept override { peer_.close(); }
  std::size_t registered_bytes() const noexcept override {
    return peer_.registered_bytes();
  }

 private:
  Peer& peer_;
};
struct PipelineConnection {
  pipeline_wire::Digest authentication_key{}, target{}, connection_nonce{},
      contract{};
  std::uint32_t tp_rank{};
  std::chrono::milliseconds operation_timeout{30000}, shutdown_timeout{1000};
  // The stage's TP world (2: TP2 x PP2; 4: module A2's TP4 stages).
  std::uint32_t tp_world{2};
};
// Consumer-side bounded framing. receive() authenticates and validates the full
// request before returning a view; respond() accepts exactly its matching
// reply. Views alias the body and expire at respond()/the next receive(). The
// stage loop additionally validates WorkerTransaction/bank state and TP
// agreement.
class PipelineWorkerChannel final {
 public:
  PipelineWorkerChannel(PipelinePeer&, std::span<std::byte>, PipelineConnection,
                        const std::atomic_bool&);
  ~PipelineWorkerChannel();
  PipelineWorkerChannel(const PipelineWorkerChannel&) = delete;
  PipelineWorkerChannel& operator=(const PipelineWorkerChannel&) = delete;
  Message receive(bool idle = false);
  pipeline_wire::Deadline active_deadline() const {
    if(!pending_ || failed_ || closed_) throw std::logic_error("pipeline has no active request deadline");
    return deadline_;
  }
  void respond(Message);
  void abort() noexcept;
  std::size_t registered_bytes() const noexcept {
    return peer_.registered_bytes();
  }

 private:
  void require(bool);
  PipelinePeer& peer_;
  std::span<std::byte> body_;
  PipelineConnection config_;
  const std::atomic_bool& cancelled_;
  pipeline_wire::FrameHeader header_{};
  Descriptor descriptor_{};
  pipeline_wire::Deadline deadline_{};
  std::uint64_t sequence_{};
  bool pending_{}, failed_{}, closed_{};
};
// One synchronous outstanding operation/lane. Construct before readiness with
// a pinned caller body allocation >= pipeline_body_capacity (no frame
// allocation). Activation supplies a pipeline-domain target and fresh shared
// connection nonce. Peer, body and cancellation flag outlive the link. Before
// readiness, exchange HEALTH and SELECT the admitted initial bank; compare that
// authenticated completion digest with local inventory. No completion is valid
// before an authenticated mutation/work reply. No reconnect continues a link.
class PipelineLink final {
 public:
  PipelineLink(PipelinePeer&, std::span<std::byte>, PipelineConnection,
               const std::atomic_bool&);
  ~PipelineLink();
  PipelineLink(const PipelineLink&) = delete;
  PipelineLink& operator=(const PipelineLink&) = delete;
  void begin_prefill(PipelineKey, std::uint32_t,
                     std::span<const CheckpointTarget>);
  void send_boundary(const BoundaryPart&);
  PipelineCompletion end_prefill(PipelineKey);
  PipelineCompletion decode(const BoundaryPart&, std::int64_t token, bool want);
  std::int64_t draw(PipelineKey, const mirage::tp2_serving::SamplingWords&);
  PipelineCompletion mutate(const PipelineMutation&);
  mirage::tp2_serving::MemoryGuard::Snapshot health();
  const PipelineCompletion& last_completion() const;
  std::size_t registered_bytes() const noexcept {
    return peer_.registered_bytes();
  }
  void shutdown();
  void abort() noexcept;

 private:
  Message exchange(Message, std::chrono::milliseconds);
  Message command(Operation, PipelineKey);
  PipelineCompletion finish(const Message&, std::uint64_t, bool token_allowed);
  void require(bool);
  PipelinePeer& peer_;
  std::span<std::byte> body_;
  PipelineConnection config_;
  const std::atomic_bool& cancelled_;
  WorkerTransaction transaction_;
  PipelineCompletion last_{};
  bool valid_last_{}, drawable_{}, failed_{}, closed_{};
  std::uint64_t sequence_{}, last_transaction_{};
  std::uint32_t prefill_rows_{};
};
}  // namespace mirage::experiments::deepseek_v41::serve
