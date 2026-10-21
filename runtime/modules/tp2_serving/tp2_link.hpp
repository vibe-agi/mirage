// Two-rank (TP2) serving seams shared by the DeepSeek-V4-0731 harness and the
// DeepSeek-V4.1 server (design deepseek-v41-agent-design.md 1.4 / 3.1).
// Model-agnostic: endpoints, deadlines, and the rank-0 -> rank-1 session
// control link. The NCCL collective is spmd_collective.hpp; the session
// replay loop is session_replica.hpp.
#pragma once

#include "peer_connection.hpp"
#include "transport.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <limits>
#include <mutex>
#include <span>
#include <stdexcept>
#include <vector>

namespace mirage::tp2_serving {

namespace wire = expert_transport;

// One rank's view of the pair: private-link endpoint (PORT: the collective
// bootstrap; PORT + 1: the session control link) and the authenticated
// frame identity.
struct EndpointConfig final {
  wire::PeerEndpoint endpoint;
  wire::Digest key{}, deployment{}, connection{};
};

// Parses the harness's --cluster LOCAL_IP PEER_IP PORT KEY DEPLOYMENT
// CONNECTION arguments (KEY is a path; its bytes are never printed).
[[nodiscard]] EndpointConfig endpoint_config(const char* local, const char* peer,
                                             const char* encoded_port, const char* key,
                                             const char* deployment,
                                             const char* connection);

// Absolute deadline for the pair's activation handshake (peer connect, NCCL
// identity exchange, readiness): MIRAGE_TP2_ACTIVATION_DEADLINE_S seconds
// from now (default 300; both ranks may start up to that far apart, e.g. a
// slow Resident load after large file writes).
[[nodiscard]] std::chrono::seconds activation_timeout();
[[nodiscard]] wire::Deadline activation_deadline();
// Per-frame deadline of an already established link (300 s, unchanged).
[[nodiscard]] wire::Deadline frame_deadline();

// Non-blocking probe of a connection that carries no traffic in the current
// phase (e.g. the collective's bootstrap link between handshake and close):
// true once the peer closed or reset it (EOF, hang-up, socket error); unread
// data alone is not a closure.
[[nodiscard]] bool peer_closed(int fd) noexcept;

// ---- Session control link ---------------------------------------------------
// Rank 0 serves the protocol-v2 session engine and sends every state change
// to rank 1 before applying it itself; rank 1 replays the commands so both
// ranks stay in collective lockstep. The header position is rank 0's
// position before the command; rank 1 checks it for every command but RESET.
// Opcodes: RESET (values: slot; flag session_full_reset after a failed step),
// RUN (one token), TRUNCATE (values: the checkpoint position restored, 0 = the
// slot emptied; the engine's replay follows as RUN/CHUNK), CLOSE, CHUNK (a
// state-only prefill chunk: values = its tokens), CHECKPOINT (values: the
// checkpoint kind; snapshot the active slot at this position), SELECT
// (values: the slot that runs next).
// MODEL (64): a model-defined command; the payload belongs to the model's
// replica hooks. PREFILL (128): a layer-major prefill of a prompt body with
// the checkpoints wanted inside it: values = [K, (position, kind) x K,
// tokens...]. FORK (256): values = [target, source, position]: the target
// slot becomes the active slot holding the source's state at its checkpoint
// at `position` (0: the target is emptied); the engine's replay follows.
// VERIFY (512): a speculative verify forward (speculation.hpp): values = [w,
// d_0 .. d_{w-1}, (last drawn token: flag session_check_greedy), (three
// sampling words: flag session_sample)]; its rows stay provisional. COMMIT
// (1024): values = [e, t_0 .. t_{e-1}]: keep the verify's rows 0 .. e-1 (rank 1
// checks e against its own acceptance bound and the drawn tokens). HEALTH
// (2048): no payload; HEALTH_REPLY (4096), rank 1 -> 0, has exactly three
// words [available_bytes, refuse_0_or_1, cancel_0_or_1], flags=0, same position.
inline constexpr std::uint32_t session_reset = 1, session_run = 2, session_truncate = 3,
                               session_close = 4, session_chunk = 8,
                               session_checkpoint = 16, session_select = 32,
                               session_model = 64, session_prefill = 128, session_fork = 256,
                               session_verify = 512, session_commit = 1024,
                               session_health = 2048, session_health_reply = 4096,
                               session_bank_command = 8192, session_bank_hello = 16384,
                               session_bank_hello_reply = 32768,
                               session_joint_run = 65536, session_joint_reply = 131072,
                               session_joint_ready = 262144,
                               session_command_complete = 524288,
                               session_pipeline_agree = 1048576, session_pipeline_agreed = 2097152;
// Model-private 128-byte descriptor preceded by version1. Header position is
// the agreement sequence; this is independent of generic command completion.
inline constexpr std::size_t session_pipeline_agreement_words = 17;
// v1, command sequence/opcode, active slot, 4 x (generation, position,
// capacity), final drawn token. Existing reply layouts are unchanged.
inline constexpr std::size_t session_command_complete_words = 17;
// Authenticated domain: forward frames retain their word count; replies use
// a distinct direction bit plus the exact word count.
inline constexpr std::uint32_t session_reply_domain = 1U << 31;
// MODEL flags reserved for per-request statistics (counters of the serving
// layer; model extensions use other flags; empty payload):
// session_stats_begin: each rank snapshots its counters (a request starts);
// session_stats_end: the request ended; both ranks then join one small
// all-gather of their counters (rank 0 reports them on `done`).
inline constexpr std::uint32_t session_stats_begin = 1U << 16, session_stats_end = 1U << 17;
// session_reset flag: rank 0's session failed; both ranks zero every buffer.
inline constexpr std::uint32_t session_full_reset = 1;
// session_run flags. session_sample: the values end with three sampling words.
inline constexpr std::uint32_t session_want_greedy = 1, session_check_greedy = 2,
                               session_sample = 4;
// A frame holds up to 16384 values (128 KiB): a whole prefill chunk. Longer
// commands (send_long) span frames; every frame but the last carries
// session_continued in its flags.
inline constexpr std::size_t session_max_values = 16384;
inline constexpr std::uint32_t session_continued = 1U << 31;

struct Command final {
  std::uint32_t opcode{}, flags{};
  std::uint64_t position{};
  std::vector<std::int64_t> values;
};

class ControlLink {
 public:
  virtual ~ControlLink() = default;
  // Rank 0 only.
  virtual void send(std::uint32_t opcode, std::uint32_t flags, std::uint64_t position,
                    std::span<const std::int64_t> values) = 0;
  // Rank 1 only: blocks (idle-cheap) until rank 0's next command.
  virtual Command receive() = 0;
  // Rank 1 -> rank 0; health and bank startup share the existing reader.
  virtual void reply(std::uint32_t opcode, std::uint32_t flags, std::uint64_t position,
                     std::span<const std::int64_t> values) = 0;
  virtual Command receive_reply() = 0;
  // Active protocol work must retain its caller's absolute deadline. Legacy
  // adapters remain source compatible but cannot silently erase that bound.
  virtual void send_until(std::uint32_t,std::uint32_t,std::uint64_t,
                          std::span<const std::int64_t>,wire::Deadline) {
    throw std::logic_error("control link has no bounded send");
  }
  virtual Command receive_until(wire::Deadline) {
    throw std::logic_error("control link has no bounded receive");
  }
  virtual void reply_until(std::uint32_t,std::uint32_t,std::uint64_t,
                           std::span<const std::int64_t>,wire::Deadline) {
    throw std::logic_error("control link has no bounded reply");
  }
  virtual Command receive_reply_until(wire::Deadline) {
    throw std::logic_error("control link has no bounded reply receive");
  }
  // Legacy adapters may leave this empty. Completion-enabled owners must
  // provide fail-stop through command_abort as well as transport shutdown.
  virtual void abort() noexcept {}
};

// Multi-frame commands of any length (rank 0) and their reassembly (rank 1;
// a single-frame command passes through unchanged). Each fragment and the
// aggregate are bounded before insertion; continued fragments cannot be empty.
void send_long(ControlLink& link, std::uint32_t opcode, std::uint32_t flags,
               std::uint64_t position, std::span<const std::int64_t> values);
[[nodiscard]] Command receive_long(ControlLink& link,
                                   std::size_t max_values = std::numeric_limits<std::size_t>::max());

// Authenticated TCP control link on PORT + 1 of the private interconnect.
// Rank 1 listens; rank 0 retries until rank 1 has finished its own
// activation and reached accept (up to 30 minutes).
class SessionLink final : public ControlLink {
 public:
  SessionLink(const EndpointConfig& config, std::uint32_t rank);
  [[nodiscard]] bool peer_closed() const noexcept;
  void send_until(std::uint32_t,std::uint32_t,std::uint64_t,std::span<const std::int64_t>,wire::Deadline) override;
  Command receive_until(wire::Deadline) override;
  void reply_until(std::uint32_t,std::uint32_t,std::uint64_t,std::span<const std::int64_t>,wire::Deadline) override;
  Command receive_reply_until(wire::Deadline) override;
  void send(std::uint32_t opcode, std::uint32_t flags, std::uint64_t position,
            std::span<const std::int64_t> values) override;
  Command receive() override;
  void reply(std::uint32_t opcode, std::uint32_t flags, std::uint64_t position,
             std::span<const std::int64_t> values) override;
  Command receive_reply() override;
  void abort() noexcept override;

 private:
  // Host tests borrow an already connected TCP fd; the fixture owns its lifetime.
  // Production construction always performs PeerConnection endpoint validation.
  friend struct SessionLinkTestAccess;
  SessionLink(const EndpointConfig& config, std::uint32_t rank, int connected_fd);
  std::unique_ptr<wire::PeerConnection> connect();
  [[nodiscard]] wire::FrameHeader header(std::uint64_t sequence, std::uint32_t opcode,
                                         std::uint32_t flags, std::uint64_t position,
                                         std::size_t count) const;

  EndpointConfig config_;
  std::uint32_t rank_{};
  std::atomic_bool cancelled_{false};
  std::unique_ptr<wire::PeerConnection> connection_;
  int fd_{-1};
  std::uint64_t sequence_{16};
  std::uint64_t reply_sequence_{16};
  std::vector<std::int64_t> receive_buffer_ = std::vector<std::int64_t>(session_max_values);
};

// In-process control link between two rank threads of one process (the
// single-GPU TP2 emulation used while the second host is unavailable). Same
// command stream and checks as SessionLink, no network.
class LoopbackLink final {
 public:
  class End final : public ControlLink {
   public:
    End(LoopbackLink& owner, std::uint32_t rank) : owner_(owner), rank_(rank) {}
    void send(std::uint32_t opcode, std::uint32_t flags, std::uint64_t position,
              std::span<const std::int64_t> values) override;
    Command receive() override;
    void reply(std::uint32_t opcode, std::uint32_t flags, std::uint64_t position,
               std::span<const std::int64_t> values) override;
    Command receive_reply() override;
    void abort() noexcept override { owner_.abort(); }

   private:
    LoopbackLink& owner_;
    std::uint32_t rank_;
  };

  [[nodiscard]] End& end(std::uint32_t rank) { return rank == 0 ? leader_ : follower_; }
  // Unblocks either direction with a failure.
  void abort() noexcept;

 private:
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<Command> queue_, replies_;
  bool aborted_{};
  End leader_{*this, 0}, follower_{*this, 1};
};

}  // namespace mirage::tp2_serving
