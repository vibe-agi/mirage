#pragma once

// Sessionful token backend (protocol v2) for agent serving.
//
// The v1 service (token_backend_service.hpp) runs every request from position
// zero. Agent CLIs resend the whole conversation on every turn, so v2 keeps a
// committed token history per persistent model session ("slot") and lets the
// frontend keep the longest common prefix: a request names how many history
// tokens to keep (`keep`, verified by a digest), appends the prompt suffix,
// and decodes (greedy, or sampled with the request's optional generic
// `sampling` parameters). Rolling back to `keep` asks the model to truncate in
// place; it may restore an earlier snapshot of its own (the engine replays the
// kept tokens after it) or reset (the engine replays the whole kept prefix).
//
// The wire format (one JSON object per line) is documented in
// runtime/services/deepseek_v41_agent/src/session_backend.rs and
// docs/plans/deepseek-v4-0731-serving.md. This module owns only the
// model-independent algorithm and transport; targets implement SlotModel.

#include "joint_decode.hpp"
#include <nlohmann/json_fwd.hpp>
#include <variant>

#include <atomic>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace mirage::model_service {

// Why the engine names a rollback point (SlotModel::mark_rollback_point).
enum class RollbackHint : std::uint8_t {
  // The history before a request's final prompt token: a retried or
  // re-rendered last turn resumes there.
  turn,
  // A message boundary other conversations are likely to share (the frontend
  // names the end of the system/tools block and of the first user message);
  // worth keeping longer than turn points.
  shared_prefix,
};

// One persistent model session. Implementations own device state (and, for
// tensor-parallel targets, keep peer ranks in lockstep); the engine owns the
// committed history. All calls come from one thread.
class SlotModel {
 public:
  virtual ~SlotModel() = default;
  [[nodiscard]] virtual std::optional<JointStateSnapshot> joint_state() const { return std::nullopt; }
  [[nodiscard]] virtual JointExecutor* joint_executor() const noexcept { return nullptr; }
  [[nodiscard]] virtual std::uint64_t max_positions() const = 0;
  // Largest token count accepted by one run() (1 = scalar prefill).
  [[nodiscard]] virtual std::size_t max_run_tokens() const { return 1; }
  // Discard all state; the next run() starts at position zero.
  virtual void reset() = 0;
  // Roll the state back to (at most) `position`, called only with `position`
  // below the committed history length, or equal to it after a run-ahead
  // step the request never consumed left the state one position past it
  // (SessionEngine::run_ahead). Return the length R <= `position` of
  // the history prefix the state holds afterwards: R == position for an exact
  // in-place truncation; R < position when the target restored an earlier
  // snapshot of its own, and the engine then replays history[R, position)
  // through run() (state only, chunked, cancellable, with progress). The
  // default resets (R = 0), i.e. recompute from the start.
  [[nodiscard]] virtual std::uint64_t truncate(std::uint64_t position) {
    static_cast<void>(position);
    reset();
    return 0;
  }
  // Rollback hints. After truncate()/fork_from() and before the replay of the
  // kept prefix and the prompt suffix run (K1c), the engine names history
  // lengths at or above the restored length that later requests are likely to
  // roll back to:
  // the frontend's shared-prefix boundaries (GenerateCommand::rollback_points)
  // and the length just before the final prompt token (`turn`). A target that
  // snapshots state may keep one where a run passes the position (the V4
  // target splits its prefill there).
  virtual void mark_rollback_point(std::uint64_t position, RollbackHint kind) {
    static_cast<void>(position);
    static_cast<void>(kind);
  }
  // True when the target lost this slot's state behind the engine's back (for
  // example a failure while another slot sharing its device state ran). The
  // engine then resets the slot and recomputes the kept prefix from its
  // committed history, so the request still succeeds.
  [[nodiscard]] virtual bool state_lost() const { return false; }
  // Run `tokens` at the current position. With `want_greedy`, return the
  // token following the last input (greedy, or drawn with the parameters of
  // the last set_sampling()); otherwise the target may skip terminal output
  // work (state-only prefill) and the return value is unused.
  virtual std::int64_t run(std::span<const std::int64_t> tokens,
                           bool want_greedy) = 0;
  // D3: true when run({feed}, true) right now would return a token the target
  // already computed (a speculative verify's accepted row) without a forward;
  // the engine then serves it within the same advance (AdvanceBudget::
  // max_output_tokens). Must not change any state. The default: never.
  [[nodiscard]] virtual bool output_ready(std::int64_t feed) const {
    static_cast<void>(feed);
    return false;
  }
  // Whether run() can draw with non-greedy SamplingParams (advertised as
  // backend_ready "sampling"; requests that sample are rejected otherwise).
  [[nodiscard]] virtual bool supports_sampling() const { return false; }
  // Parameters for the tokens run() returns until the next call; the engine
  // restores it at admission and whenever execution switches requests, before
  // any model work. Uninterrupted advances retain the same parameters.
  // May throw RequestRejected only for admission refusal before any state or
  // sampling mutation; the engine preserves history and allows a fresh retry.
  // Other failures require recovery, including errors after partial mutation.
  virtual void set_sampling(const SamplingParams& sampling) { static_cast<void>(sampling); }
  // The running request's stop rule, right before every run() that wants a
  // token: from this run's result on, the engine emits at most `remaining`
  // more tokens (>= 1) and stops at the first result in `eos_ids` (never fed
  // back). A target that computes rows ahead of the history (speculative
  // verify) may use it to bound what it keeps across another request's work;
  // the span is valid only during the call. The default ignores it.
  virtual void set_stop_rule(std::span<const std::int64_t> eos_ids, std::size_t remaining) {
    static_cast<void>(eos_ids);
    static_cast<void>(remaining);
  }
  // The engine retired the slot's running request (done, cancelled, failed or
  // recovered): no run of it follows. A target computing rows ahead for a
  // concurrently decoding request (J1 joint verify) stops treating it as one.
  // Must not throw; the default does nothing.
  virtual void end_request() noexcept {}
  // Whether fork_from() starts this slot from another slot's state instead of
  // recomputing (advertised as backend_ready "fork" when every slot does; the
  // frontend asks for forks only then).
  [[nodiscard]] virtual bool supports_fork() const { return false; }
  // Make this slot hold the first `position` tokens of `source`'s history
  // (another slot of the same model, whose state is not lost), discarding its
  // own. Return the length R <= `position` of the source's history prefix the
  // state holds afterwards; the engine replays the source's history[R,
  // position) through run(). The default resets (R = 0): recompute.
  [[nodiscard]] virtual std::uint64_t fork_from(SlotModel& source, std::uint64_t position) {
    static_cast<void>(source);
    static_cast<void>(position);
    reset();
    return 0;
  }
  // Media input (SessionBackendInfo::media): whether a prompt token at or above the vocabulary is an input this
  // model accepts (an identity token of media it registered). SessionEngine::begin asks it for every such `append`
  // token; a true answer may also record that the request will use it (the model keeps that media until
  // end_request()). Never asked for vocabulary tokens, EOS ids or generated tokens, which stay vocabulary-only.
  // The default accepts none: a request with such a token is rejected exactly as before.
  [[nodiscard]] virtual bool accepts_input_token(std::int64_t token) {
    static_cast<void>(token);
    return false;
  }
};

// Optional media input (cursor stdio, schema 3; SessionBackendInfo::media). The frontend writes a payload file
// MediaCapability::dir/<sha256> and sends `media_put` with its description; the backend reads and verifies it and
// answers the identity tokens' base (media_ack) or refuses it (media_rejected).
struct MediaPut final {
  std::string sha256, format;
  std::uint32_t tokens{}, height{}, width{};
  std::array<std::uint32_t, 3> grid_thw{};
  std::uint64_t bytes{};
};
struct MediaAck final {
  // Row r of the item is the prompt token identity_base + base + r.
  std::uint64_t base{};
  std::uint32_t tokens{};
  // The backend already held this item (no file was read).
  bool cached{};
};
struct MediaCapability final {
  std::vector<std::string> formats;
  std::uint64_t max_tokens_per_item{};
  // Identity tokens are identity_base + base + row (> every vocabulary id, < 2^32).
  std::uint64_t identity_base{};
  // Random per backend lifetime; a frontend that sees another epoch drops what it knows of the backend's media.
  std::uint64_t epoch{};
  // Where the frontend writes payload files (the backend derives the file name from the sha256, never from a path).
  std::string dir;
  // Throws RequestRejected for a refused item (nothing changed: media_rejected); any other exception is fatal.
  std::function<MediaAck(const MediaPut&)> put;
};

enum class SessionStopReason { eos, max_new_tokens, cancelled };

struct GenerateCommand final {
  std::string request_id;
  std::size_t slot{};
  std::size_t keep{};
  std::uint64_t keep_digest{};
  std::vector<std::int64_t> append;
  std::vector<std::int64_t> eos_ids;
  std::size_t max_new_tokens{};
  SamplingParams sampling{};
  // Optional (protocol v2 "rollback_points"): absolute history positions of
  // message boundaries other conversations are likely to share. Positions
  // outside the prompt suffix this request runs are ignored.
  std::vector<std::uint64_t> rollback_points{};
  // Optional (protocol v2 "fork_from"): `keep` and `keep_digest` name a prefix
  // of this other slot's history, which replaces the slot's own
  // (SlotModel::fork_from); the request then continues from it.
  std::optional<std::size_t> fork_from{};
};

struct GenerateResult final {
  SessionStopReason stop{};
  // Committed history length: prompt plus every generated token fed back.
  std::size_t position{};
  // Kept tokens that were not recomputed.
  std::size_t reused{};
  std::uint64_t digest{};
  std::size_t forward_steps{};
  std::size_t completion_tokens{};
};

struct GenerateObserver final {
  std::function<void(std::size_t reused, std::size_t position)> prefilled;
  std::function<void(std::size_t position)> progress;
  // Returns false when the sink failed; generation then stops as cancelled.
  std::function<bool(std::int64_t token)> token;
  // After validation and set_sampling admission, before prompt/history mutation.
  // A request cancelled before model work still admits once, without calling
  // set_sampling, so request begin/end accounting remains balanced.
  std::function<void()> admitted{};
};

// A request the engine refused before touching model state (bad digest,
// capacity, vocabulary). The slot history is unchanged.
class RequestRejected final : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// FNV-1a 64 over little-endian uint32 token ids (matches the Rust frontend).
inline constexpr std::uint64_t history_digest_seed = 0xcbf29ce484222325ULL;
[[nodiscard]] std::uint64_t history_digest_push(std::uint64_t digest,
                                                std::int64_t token) noexcept;

using RequestCursorId = std::uint64_t;

struct AdvanceBudget final {
  std::size_t max_input_tokens{256};
  bool yield_before_draw{false};
  // D3 multi-token advances: after the step's token, up to max_output_tokens - 1
  // more tokens the model serves without a forward (SlotModel::output_ready) are
  // emitted in the same advance, each through the very run()/commit/emit of a
  // separate advance (identical token stream, stops and cancel points); 1 = one
  // token per advance (the protocol default).
  std::size_t max_output_tokens{1};
};

struct JointCursorResult final {
  RequestCursorId cursor{};
  std::optional<GenerateResult> terminal;
  std::optional<JointCursorAuthority> next;
};

struct JointAdvanceResult final {
  std::array<JointCursorResult, max_joint_rows> rows{};
  std::size_t count{};
};

class SessionEngine final {
 public:
  SessionEngine(std::vector<SlotModel*> slots, std::uint64_t vocab_size);

  // All cursor operations, including cancel(), run on the engine's calling
  // thread. Use advance's atomic flag for cancellation from another thread.
  // begin validates and owns a copy, leases the destination and any fork
  // source, and performs no model mutation or observer calls.
  RequestCursorId begin(const GenerateCommand& command);
  // At most one run and one output; nullopt means yielded. Completion retires
  // the ID. Invalid IDs/budgets throw RequestRejected without side effects.
  // Sampling-admission RequestRejected retires without requiring recovery;
  // other failures retire the cursor and require recover() before slot reuse.
  std::optional<GenerateResult> advance(RequestCursorId id, AdvanceBudget budget,
                                        const GenerateObserver& observer,
                                        const std::atomic_bool& cancel);
  // Marks an active cursor; unknown/retired IDs are harmless. The next advance
  // returns cancelled without new model work and releases its leases.
  void cancel(RequestCursorId id);
  // After a yielded decode step (the caller has written its events): run the
  // emitted pending feed now, so the next advance answers from the sampled
  // token while the caller's peer turns around. The feed is committed only
  // when that advance consumes it: until then the committed history, position
  // and digest are the yield's, so a cancel reports exactly that snapshot (the
  // model has computed one position past it; the next request's truncate
  // restores the kept prefix as after any cancel). Only the steady decode
  // state qualifies (prepared, replay and prompt consumed, a pending feed,
  // this cursor's sampling admitted, no cancel, no recovery pending, no joint
  // executor); otherwise nothing runs. Returns whether a step ran. A model
  // failure retires the cursor and marks the slot for recovery, as in advance.
  bool run_ahead(RequestCursorId id);
  [[nodiscard]] std::optional<JointCursorAuthority> joint_authority(RequestCursorId id) const;
  JointAdvanceResult advance_joint(std::span<const JointCursorRef> refs, JointExecutor& executor,
                                  std::span<const GenerateObserver> observers,
                                  const std::atomic_bool& cancel);

  // Throws RequestRejected (slot untouched) or any model error (slot state
  // unknown; call recover()).
  GenerateResult generate(const GenerateCommand& command,
                          const GenerateObserver& observer,
                          const std::atomic_bool& cancel);
  // Invalidate the slot's cursor and uncaptured forks, then reset. A failed
  // reset leaves the slot unavailable until recovery succeeds.
  void recover(std::size_t slot);

  [[nodiscard]] std::size_t slot_count() const noexcept { return slots_.size(); }
  // Every slot supports non-greedy sampling.
  [[nodiscard]] bool supports_sampling() const;
  // Every slot forks from another slot's state (SlotModel::supports_fork).
  [[nodiscard]] bool supports_fork() const;
  [[nodiscard]] std::span<const std::int64_t> history(std::size_t slot) const;
  [[nodiscard]] std::uint64_t digest(std::size_t slot) const;
  [[nodiscard]] bool needs_recovery(std::size_t slot) const;

 private:
  struct History final {
    std::vector<std::int64_t> tokens;
    std::vector<std::uint64_t> digests{history_digest_seed};
    void truncate(std::size_t length);
    void push(std::int64_t token);
    void reserve_input(std::uint64_t max_positions);
  };
  struct Cursor final {
    GenerateCommand command;
    GenerateResult result;
    std::uint64_t revision{1};
    std::vector<std::int64_t> replay;
    std::size_t replay_offset{}, append_offset{};
    // A sampled token has not been emitted; a pending feed has been emitted
    // exactly once but is not yet part of committed history.
    std::optional<std::int64_t> sampled, pending_feed;
    // run_ahead ran the pending feed's step; the feed stays uncommitted (and
    // the yielded position/digest unchanged) until the next advance consumes
    // it, so a cancel in between reports the snapshot the peer holds.
    bool fed_ahead{};
    bool prepared{}, admitted{}, hints_marked{}, prefilled{}, cancelled{}, source_leased{};
    std::chrono::steady_clock::time_point reported{std::chrono::steady_clock::now()};
  };
  friend struct JointSessionEngineTestAccess;
  void commit_inputs(Cursor& cursor, std::span<const std::int64_t> tokens);
  GenerateResult finish(RequestCursorId id, SessionStopReason stop);
  std::optional<GenerateResult> emit_output(RequestCursorId id, const GenerateObserver& observer,
                                             const std::atomic_bool& cancel);
  void poison_joint(JointExecutor& executor) noexcept;
  void release_source(Cursor& cursor) noexcept;
  void retire(RequestCursorId id) noexcept;

  std::vector<SlotModel*> slots_;
  std::vector<History> histories_;
  std::unordered_map<RequestCursorId, Cursor> cursors_;
  std::vector<RequestCursorId> writers_;
  std::vector<std::size_t> readers_;
  std::vector<bool> needs_recovery_;
  // The slot's model ran a run-ahead feed its request never consumed (the
  // request ended, e.g. cancelled, after the yield): the next request on the
  // slot truncates to its kept prefix even when that is the whole history.
  std::vector<bool> ran_ahead_;
  RequestCursorId next_cursor_{1}, sampling_cursor_{};
  std::uint64_t vocab_size_{};
};

struct SessionBackendInfo final {
  std::string model_id;
  std::uint64_t vocab_size{};
  std::vector<std::uint64_t> slot_positions;
  // Advertised as backend_ready "rollback": "exact" when every slot rolls back
  // in place (SlotModel::truncate keeps the state up to the kept prefix or a
  // bounded replay below it), "recompute" when rollback resets and replays.
  bool exact_rollback{};
  std::size_t prefill_chunk{1};
  // The cursor service runs a yielded decode cursor one step ahead
  // (SessionEngine::run_ahead) before reading the next command.
  bool run_ahead_decode{};
  // D3 (cursor stdio, schema 3 only): advertise "max_output_tokens": N (2..32) and
  // accept it on every advance; the engine then emits up to N tokens per advance
  // when the model already holds them (AdvanceBudget::max_output_tokens). 0: off
  // (the capability object is byte-identical to before).
  std::size_t max_output_tokens{};
  // Optional (cursor stdio): called right after a command's events are
  // written, before run-ahead and before the next command is read. A backend
  // runs work it deferred past the write here (e.g. the V4.1 replica's early
  // draft step, SessionReplica::flush_deferred); it may throw (fatal).
  std::function<void()> after_write{};
  // Optional: called with the running request's cancel flag right before the
  // engine starts it and with nullptr once it finished, so a backend guard can
  // cancel it (e.g. Memory Rule H4); the request then ends as "cancelled".
  std::function<void(std::atomic_bool* cancel)> watch_request{};
  // Optional per-request statistics (counters only, nothing per token):
  // request_begin(id) runs after admission, before prompt/history mutation,
  // request_stats(id) right after it finished with `done`; a JSON object it
  // returns rides on that `done` as "stats" (empty or not an object: none).
  // Neither may throw; a failed request (`error`) carries no statistics.
  std::function<void(std::string_view request_id)> request_begin{};
  std::function<std::string(std::string_view request_id)> request_stats{};
  // Ordered replicas cannot recover from a protocol/model failure locally.
  // Non-mutating RequestRejected admission refusals remain request errors.
  bool fatal_model_errors{false};
  // Optional immutable target identity.  Native target backends populate this
  // for the readiness contract; legacy backends leave it empty.
  struct PairProvenance final {
    std::uint32_t schema_version{};
    std::string kind, model_id, source_revision, kernel_id, target_sm, code_arch;
    std::string overlay_sha256, quantization_id, build_id, layout_sha256, served_model;
    std::array<std::string, 2> package_sha256{}, activation_sha256{};
    std::uint64_t block_bytes{}, workspace_bytes_per_token{};
    std::optional<std::string> release_build_id{};
    std::optional<std::string> architecture_profile{}, composition_sha256{}, source_layout_sha256{};
    void validate_release_identity() const;
  };
  struct PipelineRankProvenance final {
    std::uint32_t global_rank{}, stage{}, tp_rank{}, layer_begin{}, layer_end{};
    std::string node, composition_sha256, package_sha256, activation_sha256, profile_sha256, subset_sha256;
  };
  struct PipelinePerformancePolicy final {
    std::uint32_t joint_decode{}, quantum{}, duty_percent{};
    bool speculation{}, lookahead{}, prefill_overlap{}, paired_gathered_quant{};
    std::string prefill_mode;
  };
  struct PipelineProvenance final {
    std::uint32_t schema_version{};
    std::string kind, architecture_profile, execution_profile, model_id, source_revision, served_model;
    std::string composition_sha256, source_lock_sha256, source_layout_sha256, overlay_manifest_sha256,
        kernel_layout_sha256, target_sha256, release_build_id, topology_sha256, performance_sha256, transport_sha256;
    PipelinePerformancePolicy performance_policy;
    std::array<PipelineRankProvenance,4> ranks;
  };
  using Provenance = std::variant<PairProvenance,PipelineProvenance>;
  std::optional<Provenance> provenance{};
  // Optional (cursor stdio, schema 3): advertise capabilities.media and accept `media_put`. Absent (the default),
  // the capability object, the operations and the token checks are byte-identical to before.
  std::optional<MediaCapability> media{};
};

// One typed serializer for both readiness protocols. The pipeline reader is a
// strict projection reader; admission of the actual retained target stays native.
nlohmann::json provenance_json(const SessionBackendInfo::Provenance&);
SessionBackendInfo::PipelineProvenance pipeline_provenance_from_json(const nlohmann::json&);

// Serve protocol v2 on `input`/`output`. Requests run strictly in order on
// the calling thread (which must own the model's device context). A reader
// thread accepts `cancel` lines while a request runs. Returns after input EOF
// once every accepted request has finished.
void serve_session_stdio(SessionEngine& engine, const SessionBackendInfo& info,
                         std::istream& input, std::ostream& output);

}  // namespace mirage::model_service
