// Tensor-parallel serving seams shared by the DeepSeek-V4-0731 harness and the
// DeepSeek-V4.1 server (design deepseek-v41-agent-design.md 1.4 / 3.1).
// Model-agnostic: endpoints, deadlines, and the session control plane: rank 0
// (the leader) sends every command to each follower (ranks 1 .. world-1) over
// one link per follower (a star; world 2 is the historical 0 -> 1 pair). The
// NCCL collective is spmd_collective.hpp; the session replay loop is
// session_replica.hpp.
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
#include <string_view>
#include <vector>

namespace mirage::tp2_serving {

namespace wire = expert_transport;

// One link of the star (rank 0 <-> one follower) as this rank sees it:
// private-link endpoint (PORT: the collective bootstrap; PORT + 1: the
// session control link) and the authenticated frame identity. The physical
// path is the operator's: a follower's address may be routed through a
// neighbour host.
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

// The star's links as this rank uses them: rank 0 holds one endpoint per
// follower (index f - 1 for rank f), a follower the one to rank 0. Parses the
// --cluster LOCAL_IP[,..] PEER_IP[,..] PORT[,..] KEY DEPLOYMENT CONNECTION
// arguments: the three lists have equal length (one entry: the pair form).
[[nodiscard]] std::vector<EndpointConfig> cluster_endpoints(const char* locals, const char* peers,
                                                            const char* encoded_ports, const char* key,
                                                            const char* deployment,
                                                            const char* connection);
// Binds parsed endpoints (after any connection transform of the caller) to
// world/rank: rank 0 needs world - 1 endpoints, a follower 1. At world 2 the
// pair keeps its connection identity unchanged; at world > 2 each link's
// identity is star_connection(base, world, follower), so a frame of one link
// never authenticates on another.
[[nodiscard]] std::vector<EndpointConfig> star_links(std::vector<EndpointConfig> endpoints,
                                                     std::uint32_t world, std::uint32_t rank);
// SHA-256("mirage.tp.star.v1" || base || world (u32 BE) || follower (u32 BE)).
[[nodiscard]] wire::Digest star_connection(const wire::Digest& base, std::uint32_t world,
                                           std::uint32_t follower);
// SHA-256("mirage.tp.collective-mode.v1" || base || mode): the identity of a
// link whose collectives run over another transport than NCCL (module A3:
// mode "socket" for the group, "socket-data" for a socket collective's data
// connection), so a group whose ranks disagree on the transport fails at
// connect. The NCCL path keeps `base` (no call).
[[nodiscard]] wire::Digest collective_mode_connection(const wire::Digest& base, std::string_view mode);
// SHA-256("mirage.tp.shm-segment.v1" || key || deployment || group || world
// (u32 BE) || rank (u32 BE)): the name and tag of rank `rank`'s shared-memory
// segment (shm_collective.hpp). `group` is the group's wire identity (the
// same on every rank); the secret key keeps the name unpredictable, so it is
// never logged.
[[nodiscard]] wire::Digest shm_segment_digest(const wire::Digest& key, const wire::Digest& deployment,
                                              const wire::Digest& group, std::uint32_t world, std::uint32_t rank);

// Absolute deadline for the ranks' activation handshake (peer connect, NCCL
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
                               session_pipeline_agree = 1048576, session_pipeline_agreed = 2097152,
                               session_joint_verify = 4194304, session_joint_commit = 8388608;
// J1 (resident banks with the joint_verify feature only; resident_protocol.hpp):
// JOINT_VERIFY (4194304, flag session_draft): ONE verify forward over the rows
// of n = 2..8 banks at their own positions (bank b's rows: its next input,
// then its DSpark drafts); values = [n, then per bank: slot, rows, check
// (0/1), the bank's last drawn token or -1, sample (0/1), 3 sampling words
// (0 without), the rows' inputs]; every bank's rows stay provisional.
// JOINT_COMMIT (8388608, flag session_draft): values = [n, then per bank (the
// JOINT_VERIFY's order): slot, e, t_0 .. t_{e-1}]: bank b keeps rows 0 .. e-1
// (every follower checks e against its own acceptance bound and the drawn
// tokens), then every rank runs the draft step of each bank over its kept rows.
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
// session_draft (resident banks with the dspark feature only): on RUN, PREFILL
// and COMMIT, every rank runs the DSpark draft step over the rows this frame
// committed once its state update is done; on VERIFY, the inputs d_1 .. d_{w-1}
// are the drafter's tokens and every follower checks them against its own
// (docs/plans/deepseek-v41-dspark-drafter.md §5.1, §5.5).
inline constexpr std::uint32_t session_draft = 8;
// session_redraft (COMMIT with session_draft, banks with the draft_ahead
// feature only; resident_protocol.hpp): every rank ran the draft step of the
// preceding DSpark VERIFY early over its `bound` accepted rows (M14); this
// COMMIT keeps fewer rows, so every rank restores the drafter rows that step
// overwrote and drafts again over the e kept rows. Rank 0 sets it, every
// follower checks it against its own early step before any collective.
inline constexpr std::uint32_t session_redraft = 16;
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
  // Leader side: the number of followers whose replies arrive on this link
  // (world - 1); each command reaches all of them. receive_reply_from(f) is
  // follower f + 1's next reply (f < followers()).
  [[nodiscard]] virtual std::size_t followers() const noexcept { return 1; }
  virtual Command receive_reply_from(std::size_t follower) {
    if (follower != 0) throw std::logic_error("control link has one follower");
    return receive_reply();
  }
  // Rank 0 only: to every follower.
  virtual void send(std::uint32_t opcode, std::uint32_t flags, std::uint64_t position,
                    std::span<const std::int64_t> values) = 0;
  // Followers only: blocks (idle-cheap) until rank 0's next command.
  virtual Command receive() = 0;
  // Followers only (G1, docs/plans/deepseek-v41-g1-go-word.md): true when
  // receive() would return a command, or fail, without blocking longer than
  // `wait`; false when nothing arrived. Legacy adapters say true (receive
  // blocks as before).
  virtual bool pending(std::chrono::milliseconds) { return true; }
  // Follower -> rank 0; health and bank startup share the existing reader.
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
  // Leader side, bounded: follower f + 1's next reply (the pipeline's TP4
  // stage agreement reads every follower of its stage star).
  virtual Command receive_reply_from_until(std::size_t follower, wire::Deadline deadline) {
    if (follower != 0) throw std::logic_error("control link has one follower");
    return receive_reply_until(deadline);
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

// Authenticated TCP control link on PORT + 1 of the private interconnect,
// between rank 0 and one follower. The follower (rank != 0) listens; rank 0
// retries until the follower has finished its own activation and reached
// accept (up to 30 minutes).
class SessionLink final : public ControlLink {
 public:
  SessionLink(const EndpointConfig& config, std::uint32_t rank);
  bool pending(std::chrono::milliseconds wait) override;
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

// Rank 0's control plane at any world: one SessionLink per follower (index
// f - 1 for rank f). A command goes to every follower in rank order; replies
// are read per follower (receive_reply_from). Any failed link aborts all, so
// one follower's death fails the leader and, through it, every follower.
class SessionStar final : public ControlLink {
 public:
  explicit SessionStar(std::vector<std::unique_ptr<SessionLink>> links);
  // Connects to every follower endpoint (star_links on rank 0).
  explicit SessionStar(std::span<const EndpointConfig> followers);
  [[nodiscard]] std::size_t followers() const noexcept override { return links_.size(); }
  // True once any follower's link closed (its process ended).
  [[nodiscard]] bool peer_closed() const noexcept;
  void send_until(std::uint32_t,std::uint32_t,std::uint64_t,std::span<const std::int64_t>,wire::Deadline) override;
  void send(std::uint32_t opcode, std::uint32_t flags, std::uint64_t position,
            std::span<const std::int64_t> values) override;
  Command receive() override;
  void reply(std::uint32_t opcode, std::uint32_t flags, std::uint64_t position,
             std::span<const std::int64_t> values) override;
  // The single follower's reply (world 2 only; use receive_reply_from).
  Command receive_reply() override;
  Command receive_reply_until(wire::Deadline) override;
  Command receive_reply_from(std::size_t follower) override;
  Command receive_reply_from_until(std::size_t follower, wire::Deadline) override;
  void abort() noexcept override;

 private:
  std::vector<std::unique_ptr<SessionLink>> links_;
};

// In-process control plane between the rank threads of one process (the
// single-GPU emulation, host tests): rank 0's end sends every command to each
// follower's queue; follower f replies on its own queue. Same command stream
// and checks as SessionStar, no network.
class LoopbackLink final {
 public:
  explicit LoopbackLink(std::uint32_t world = 2);
  class End final : public ControlLink {
   public:
    End(LoopbackLink& owner, std::uint32_t rank) : owner_(owner), rank_(rank) {}
    [[nodiscard]] std::size_t followers() const noexcept override;
    Command receive_reply_from(std::size_t follower) override;
    void send(std::uint32_t opcode, std::uint32_t flags, std::uint64_t position,
              std::span<const std::int64_t> values) override;
    Command receive() override;
    bool pending(std::chrono::milliseconds wait) override;
    void reply(std::uint32_t opcode, std::uint32_t flags, std::uint64_t position,
               std::span<const std::int64_t> values) override;
    Command receive_reply() override;
    void abort() noexcept override { owner_.abort(); }

   private:
    LoopbackLink& owner_;
    std::uint32_t rank_;
  };

  [[nodiscard]] End& end(std::uint32_t rank);
  [[nodiscard]] std::uint32_t world() const noexcept { return world_; }
  // Unblocks every direction with a failure.
  void abort() noexcept;

 private:
  std::uint32_t world_;
  std::mutex mutex_;
  std::condition_variable ready_;
  // Per follower f (rank f + 1): rank 0's commands and f's replies.
  std::vector<std::deque<Command>> queues_, replies_;
  bool aborted_{};
  std::deque<End> ends_;
};

}  // namespace mirage::tp2_serving
